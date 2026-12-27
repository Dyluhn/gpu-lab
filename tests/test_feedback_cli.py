"""Exercise the command boundary with fake sysfs, guard and HIP. No real driver calls."""

import json
import shlex
from types import SimpleNamespace

import pytest
from test_feedback_devices import topology

from gpu_lab.feedback import cli, session
from gpu_lab.feedback.session import load_object, reserve, save
from gpu_lab.feedback.sweep import for_device
from gpu_lab.tuning.search_space import load_search_space


@pytest.fixture
def lab(tmp_path, monkeypatch, capsys):
    cards = topology(tmp_path / "sys")
    card = cards[1]
    monkeypatch.setattr(cli, "discover", lambda: cards)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1")
    for name in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        monkeypatch.delenv(name, raising=False)

    def worker(name):
        path = tmp_path / name
        path.write_text("this file must never execute: " + name)
        path.chmod(0o700)
        return path

    output = tmp_path / "new result"
    baseline = worker("original worker")
    candidate = worker("candidate")
    settings = SimpleNamespace(
        card=card,
        launched=[],
        output=output,
        baseline=baseline,
        candidate=candidate,
        probe={"visible": 1, "pci": card.pci, "hip": 123, "local": 0},
        change=None,
    )
    settings.argv = [
        "run",
        "--device",
        "1",
        "--baseline",
        str(baseline),
        "--candidate",
        str(candidate),
        "--out",
        str(output),
        "--arg=--configuration",
    ]

    def fake_execute(command, env, folder, timeout):
        assert env["ROCR_VISIBLE_DEVICES"] == card.selector
        assert env["GPU_LAB_EXPECT_PCI"] == card.pci
        assert command[:2] == [str(cli.ROOT / "bin/gpu-guard"), "run"]
        assert next(c for c in command if c.startswith(card.card + "="))
        assert timeout == 180
        args = command[command.index("--") + 1 :]
        settings.launched.append((folder.name, args))
        if folder.name == "identity":
            save(folder / "stdout.log", settings.probe)
            return 0
        assert args[0] in (str(baseline), str(candidate))
        assert args[1:] == ["--configuration"]
        sample = 10 if args[0] == str(baseline) else 8
        case = {
            "id": "layer/shape",
            "samples_us": [sample] * 3,
            "error": 0.01,
            "tolerance": 0.02,
            "reference": "independent-v1",
        }
        if settings.change:
            settings.change(folder, case)
        save(folder / "stdout.log", {"schema": 1, "pci": card.pci, "cases": [case]})
        return 0

    monkeypatch.setattr(session, "execute", fake_execute)

    def invoke(*args):
        status = cli.main(list(args or settings.argv))
        stdout, stderr = capsys.readouterr()
        assert not stderr
        return status, json.loads(stdout)

    settings.invoke = invoke
    return settings


def test_from_command_to_evidence_and_offline_readback(lab, monkeypatch):
    status, result = lab.invoke()
    assert status == 0 and result["verdict"] == "improved" and result["counts"]["faster"] == 1
    assert result["examples"][0]["change_pct"] == pytest.approx(-20)
    assert [x[0] for x in lab.launched] == ["identity", "01-baseline", "02-candidate", "03-candidate", "04-baseline"]
    assert lab.output.stat().st_mode & 0o077 == 0
    rerun = shlex.split(result["rerun"])
    assert "--out" not in rerun and str(lab.baseline) in rerun and rerun[-2:] == ["--expect-pci", lab.card.pci]
    assert "trials" not in result and "inputs" not in result
    monkeypatch.setattr(cli, "discover", lambda: pytest.fail("inspecting files should not touch the GPU"))
    status, full = lab.invoke("inspect", str(lab.output), "--full")
    assert status == 0 and len(full["trials"]) == 4 and len(full["history"]) == 5
    assert lab.invoke("inspect", result["result"]) == (0, result)
    assert lab.card.selector not in json.dumps(full)


def test_dry_run_does_not_probe_or_write(lab):
    status, plan = lab.invoke(*lab.argv, "--dry-run")
    assert status == 0 and plan["verdict"] == "planned" and not lab.launched and not lab.output.exists()
    assert len(plan["commands"]) == 4 and plan["commands"][1][0] == str(lab.candidate)
    assert "--dry-run" not in plan["rerun"]


def test_refuses_wrong_pci_inherited_masks_and_existing_directory(lab, monkeypatch):
    assert lab.invoke(*lab.argv, "--expect-pci", "0000:01:00.0")[0] == 2
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    assert lab.invoke()[0] == 2
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")
    lab.output.mkdir()
    sentinel = lab.output / "result.json"
    sentinel.write_text("keep me")
    assert lab.invoke()[0] == 2 and sentinel.read_text() == "keep me"
    assert not lab.launched


def test_refuses_busy_lock_before_driver_initialization(lab):
    with reserve(lab.card):
        status, result = lab.invoke()
    assert status == 2 and "reserved" in result["reason"] and not lab.launched
    assert load_object(lab.output / "result.json")["verdict"] == "error"


def test_visible_card_mismatch_stops_before_work(lab):
    lab.probe["pci"] = "0000:01:00.0"
    status, result = lab.invoke()
    assert status == 2 and "HIP" in result["reason"] and len(lab.launched) == 1


def test_guard_alert_error_even_when_worker_exits_cleanly(lab):
    lab.change = lambda folder, _: (folder / "ALERT").write_text("mock alert")
    status, result = lab.invoke()
    assert status == 2 and "guard stopped" in result["reason"] and len(lab.launched) == 2


def test_wrong_answer_stops_future_trials(lab):
    def broken(folder, case):
        if folder.name.endswith("candidate"):
            case.update(error=2.0, samples_us=[])

    lab.change = broken
    status, result = lab.invoke()
    assert status == 1 and result["verdict"] == "failed" and len(lab.launched) == 3
    assert "error 2.0" in result["reason"]


def test_identical_files_cannot_win_even_with_strong_timing_shift(lab):
    lab.candidate.write_bytes(lab.baseline.read_bytes())
    status, result = lab.invoke()
    assert status == 3 and result["verdict"] == "inconclusive"
    assert result["timing_verdict"] == "improved" and result["control"] == "identical artifacts"


def test_retargeted_symlink_refused(tmp_path):
    for name in ("a", "b"):
        (tmp_path / name).write_text("same bytes")
    alias = tmp_path / "plugin"
    alias.symlink_to("a")
    records = {"plugin": session.file_record(alias)}
    cli.check_inputs(records)
    alias.unlink()
    alias.symlink_to("b")
    with pytest.raises(ValueError, match="plugin changed"):
        cli.check_inputs(records)


def test_input_changed_while_running(lab):
    lab.change = lambda *_: lab.candidate.write_text("mutated")
    status, result = lab.invoke()
    assert status == 2 and "candidate changed" in result["reason"]


def test_interruption_preserves_provenance_and_releases_locks(lab):
    def interrupt(*_):
        raise KeyboardInterrupt

    lab.change = interrupt
    assert lab.invoke()[0] == 130
    data = load_object(lab.output / "result.json")
    assert data["verdict"] == "interrupted" and len(data["history"]) == 2
    with reserve(lab.card):
        pass


def test_insufficient_pairs_are_inconclusive(lab):
    status, result = lab.invoke(*lab.argv, "--pairs", "1")
    assert status == 3 and result["verdict"] == "inconclusive"


@pytest.mark.parametrize("text", ['{"case":{"time":12,"time":2}}', "[]", '{"x":NaN}', '{"x":1e500}'])
def test_reject_ambiguous_json(tmp_path, text):
    source = tmp_path / "bad.json"
    source.write_text(text)
    with pytest.raises(ValueError):
        load_object(source)


def test_tuning_binds_arch_and_rejects_conflicting_targets():
    from dataclasses import replace

    space = load_search_space(cli.ROOT / "tuning/fixtures/vector_add.json")
    assert "--offload-arch=gfx1200" in for_device(space, "gfx1200").compile_command
    for arg in ("--offload-arch=native", "--amdgpu-target=gfx1201", "--offload-arch=gfx1201"):
        with pytest.raises(ValueError, match="conflicting"):
            for_device(replace(space, compile_command=(*space.compile_command, arg)), "gfx1200")
    with pytest.raises(ValueError, match="compiler"):
        for_device(replace(space, compile_command=("sh", "anything")), "gfx1200")


def test_tune_dry_run_only_enumerates_valid_variants(lab):
    argv = [
        "tune",
        "--device",
        "1",
        "--space",
        str(cli.ROOT / "tuning/fixtures/vector_add.json"),
        "--runner",
        str(lab.baseline),
        "--out",
        str(lab.output),
        "--dry-run",
        "--arg={BLOCK_SIZE}",
    ]
    status, plan = lab.invoke(*argv, "--baseline-id", "candidate_0001")
    assert status == 0 and len(plan["variants"]) == 2
    assert plan["rejected"][0]["id"] == "candidate_0004" and plan["commands"]["candidate_0002"][-1] == "64"
    assert lab.invoke(*argv, "--baseline-id", "candidate_0004")[0] == 2
    assert lab.invoke(*argv, "--baseline-id", "candidate_0001", "--arg={TYPO}")[0] == 2
    assert not lab.output.exists() and not lab.launched


def test_simulated_two_rank_pipeline(lab, monkeypatch):
    cards = session.discover(lab.card.root)
    ordered = list(reversed(cards))
    ids = ",".join(c.pci for c in ordered)
    mask = ",".join(c.selector for c in ordered)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1")

    def multi(command, env, folder, timeout):
        assert env["ROCR_VISIBLE_DEVICES"] == mask and env["GPU_LAB_EXPECT_PCI"] == ids
        assert command.count("--vram-limit") == 2
        for card in cards:
            assert any(arg.startswith(card.card + "=") for arg in command)
            with pytest.raises(ValueError, match="reserved"), reserve(card):
                pytest.fail("a selected card was not reserved")
        if folder.name == "identity":
            output = {"pci": ids, "visible": 2, "local": [0, 1], "hip": 123}
        else:
            output = {
                "schema": 1,
                "pci": ids,
                "cases": [
                    {"id": "sharded", "reference": "host", "samples_us": [10, 10, 10], "error": 0, "tolerance": 0}
                ],
            }
        save(folder / "stdout.log", output)
        return 0

    monkeypatch.setattr(session, "execute", multi)
    status, data = lab.invoke("run", "--device", "1,0", "--baseline", str(lab.baseline), "--out", str(lab.output))
    assert status == 0 and data["ordinal"] == [1, 0] and data["pci"] == ids
    full = load_object(lab.output / "result.json")
    assert full["identity"]["visible"] == 2 and list(full["history"][1]["before"]) == ids.split(",")
    assert shlex.split(data["rerun"])[-2:] == ["--expect-pci", ids]


def test_deny_group_if_parent_only_allows_one(lab):
    argv = ["probe", "--device", "1,0", "--out", str(lab.output)]
    status, data = lab.invoke(*argv)
    assert status == 2 and "outside" in data["reason"] and not lab.launched
    assert not lab.output.exists()


def test_kernel_build_does_not_guess_which_gpu_to_use(lab):
    argv = [
        "tune",
        "--device",
        "0,1",
        "--space",
        str(cli.ROOT / "tuning/fixtures/vector_add.json"),
        "--runner",
        str(lab.baseline),
        "--baseline-id",
        "candidate_0001",
        "--out",
        str(lab.output),
    ]
    status, data = lab.invoke(*argv)
    assert status == 2 and "single" in data["reason"] and not lab.launched


def test_summary_recomputes_results_and_rejects_incompatible_evidence(lab):
    assert lab.invoke()[0] == 0
    first = lab.output / "result.json"
    second = lab.output.parent / "second.json"
    command = ("summarize", str(first), str(second), "--full")
    data = load_object(first)
    save(second, data)
    assert "duplicate" in lab.invoke(*command)[1]["reason"]
    data.update(started="other run", elapsed_s=30)
    save(second, data)
    status, correct = lab.invoke(*command)
    assert status == 0 and correct["verdict"] == "improved" and correct["runs"] == 2
    assert correct["durations"]["elapsed_s"]["p95"] == 30
    assert correct["cases"][0]["observations"] == {"faster": 2}
    data["inputs"]["candidate"]["sha256"] = "1" * 64
    save(second, data)
    assert "inputs" in lab.invoke(*command)[1]["reason"]
    data["cases"][0]["candidate_us"] /= 2
    save(second, data)
    assert "disagrees" in lab.invoke(*command)[1]["reason"]


def test_summary_does_not_discard_failure(lab):
    assert lab.invoke()[0] == 0
    data = load_object(lab.output / "result.json")
    data.update(verdict="failed", started="another run")
    failed = lab.output.parent / "failure.json"
    save(failed, data)
    status, response = lab.invoke("summarize", str(lab.output), str(failed))
    assert status == 2 and "failed" in response["reason"]
