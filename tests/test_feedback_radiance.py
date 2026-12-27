"""Portable CPU controls for the engine-specific adapters."""

import json
import struct
from types import SimpleNamespace

import pytest

from gpu_lab.radiance.feedback import CORRECTNESS, filters, focus, overlay, parse, verify_loader
from gpu_lab.radiance.feedback_build import recipes
from gpu_lab.radiance.feedback_impact import ranked
from gpu_lab.radiance.feedback_model import capture_result, config, diagnose, thermal_check
from gpu_lab.radiance.feedback_profile import rank_profile
from gpu_lab.radiance.feedback_quality import compare_rows, reference_files, scores
from gpu_lab.radiance.feedback_reuse import ir_key
from gpu_lab.radiance.op_floors import HEADER


def table(name, header, row):
    return f"## {name}\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + row + "\n"


LOG = """1 checked, 1 passed, 0 failed, 0 skipped, 0 diverged, 2 capped. worst rel_l2 = 1.200e-05
memory: 1 case(s) ran inside guarded allocations, 0 wrote outside one
"""
REPORT = (
    table(
        "Correctness",
        CORRECTNESS,
        "| `new_op` | `fast` | test | device | `n=32 M=2` | - | 1 | ok | 1.2e-05 | 1e-03 |",
    )
    + "\n"
)
REPORT += table(
    "Speed",
    HEADER,
    "| `new_op` | `fast` | test | `n=32 M=2` | 4.23 | - | 4 | 5 | 8 | 0.9 | 3000 | 1.00 MiB |  |",
).replace(
    "## Speed\n",
    "## Speed\n> cold: inputs of 4.00 MiB or more\n"
    "> launch floor: 2.21 us a launch back to back in a batch, given here\n",
)


def replay(report=REPORT, log=LOG, library="test", code=0):
    return parse(report, log, code, "baseline", "new_op", library, "fixture-hash")


def test_replay_proves_kernel_and_geometry():
    t = replay()
    assert t.cases[0].us == 4.23 and t.cases[0].uncertainty_pct == 0.9
    assert t.cases[0].details["checks"] == 1 and t.evidence["capped"] == 2
    assert focus(t, filters(["M=2", "kernel=fast"])).cases
    assert focus(replay(), {"M": "4"}).gaps
    assert replay(library="other").gaps
    with pytest.raises(ValueError, match="distinct"):
        filters(["M=2", "M=3"])
    with pytest.raises(ValueError, match="unique"):
        replay(REPORT.replace("M=2", "M=4", 1))


def test_reference_memory_and_missing_data_fail_closed():
    assert replay("", LOG.replace("0 failed", "1 failed"), code=1).failures
    assert replay("", LOG.replace("0 wrote", "1 wrote")).failures
    assert replay("", LOG.replace("0 skipped", "1 skipped")).gaps
    budget = (
        LOG.replace("0 skipped", "1 skipped") + "  one case needs 270 MiB over the 256 MiB budget -- raise --max-bytes"
    )
    assert "--max-mib" in replay("", budget).gaps[0]
    assert replay("", LOG.replace("1 case(s)", "0 case(s)")).gaps
    assert replay("", LOG.replace("2 capped.", "2 capped, 1 stale."), code=1).gaps
    assert replay(REPORT.replace("| 8 | 0.9", "| 1 | -")).cases[0].uncertainty_pct is None
    for report, log in [
        (REPORT + REPORT, LOG),
        (REPORT, LOG + LOG),
        (REPORT, "no memory evidence"),
        (REPORT.replace("1.2e-05", "NaN"), LOG),
        (REPORT.replace("1 | ok", "3 | ok"), LOG),
    ]:
        with pytest.raises(ValueError):
            replay(report, log)
    with pytest.raises(ValueError):
        replay(code=1)


def test_candidate_overlay_and_actual_loader_path(tmp_path):
    home = tmp_path / "home"
    kernels = home / "kernels"
    kernels.mkdir(parents=True)
    for name in ("libref", "libtest"):
        (kernels / (name + ".so")).write_text("baseline")
    (home / "cache").mkdir()
    candidate = tmp_path / "edited.so"
    candidate.write_text("edited")
    dest = tmp_path / "overlay"
    overlay(home, candidate, "libtest", dest)
    lib = dest / "kernels/libtest.so"
    assert lib.resolve() == candidate and (kernels / lib.name).read_text() == "baseline"
    assert (dest / "kernels/libref.so").read_text() == "baseline" and not (dest / "cache").exists()
    log = (
        f"I device: AQL backend, 1 device(s) [0:gfx1201]\nD loader.cpp:64  plugin 1: libtest 0.1 ({lib}) -- 3 kernels\n"
    )
    verify_loader(log, "libtest", candidate, "gfx1201")
    with pytest.raises(ValueError, match="loading"):
        verify_loader(log, "libtest", kernels / lib.name, "gfx1201")
    with pytest.raises(ValueError, match="device"):
        verify_loader(log, "libtest", candidate, "gfx1200")


def test_memory_guards_cover_all_device_rows_even_with_host_checks():
    host = "| `new_op` | `cpu` | libavx | host | `n=32 M=2` | - | 2 | ok | 0 | 1e-03 |"
    report = REPORT.replace("| `new_op`", host + "\n| `new_op`", 1)
    log = LOG.replace("1 checked, 1 passed", "3 checked, 3 passed")
    trial = replay(report, log)
    assert not trial.failures and not trial.gaps and len(trial.cases) == 1
    assert trial.evidence["host_checks"] == 2 and trial.evidence["device_checks"] == 1
    assert replay(report, log.replace("1 case(s)", "2 case(s)")).gaps
    assert replay(
        report.replace("1 | ok", "2 | ok"),
        log.replace("3 checked, 3 passed", "4 checked, 4 passed"),
    ).gaps
    assert replay(report.replace("1.2e-05", "1.2e-01"), log).failures
    mixed = report.replace("| host |", "| device |")
    assert "different library" in replay(mixed, log.replace("1 case(s)", "3 case(s)")).gaps[0]


def profile(tick, rank=1):
    return f"""per-op timing, rank {rank}. With extra barriers.
      calls     total ms   us/call  site  join us    wait us  op / geometry
  {tick}  {2 * tick}.000  2000.0 dev  - 0.05 new_op n=4 group=32  #1 x
  {tick}  {tick}.000    1000.0 dev  - 0.00 small n=1  #2 y
  {tick}  {5 * tick}.000  5000.0 host 0.03 0.2 transfer n=2  #3 z
 total {8 * tick}.000 (waited {tick}.000 ms besides)
"""


def test_cumulative_ranks_and_mapping(tmp_path):
    log = tmp_path / "events"
    log.write_text(profile(2) + profile(4, 0) + profile(12))
    with pytest.raises(ValueError, match="select"):
        rank_profile(log, None, 10)
    r = rank_profile(log, 1, 4)
    assert r["device_ms"] == 30 and r["host_ms"] == 50 and r["waited_ms"] == 10
    assert r["top"][0]["calls"] == 10 and r["top"][0]["hottest"] == "n=4 group=32"
    src = tmp_path / "plugin.hip"
    src.write_text('extern "C" int implementation(int x) { return x; }\nextern "C" int other(int x);')
    (tmp_path / "lib_rows.cpp").write_text(
        'ROW_DEV("unused", "new_op", "uses implementation", other),\n'
        'ROW_DEV_NOTUNE("actual", "small", "foo", implementation, nullptr),\n'
    )
    result = ranked(log, 1, 2, src)
    assert [row["op"] for row in result["top"]] == ["small"]
    assert result["top"][0]["registrations"][0]["symbols"] == ["implementation"]
    log.write_text(profile(3) + profile(1))
    with pytest.raises(ValueError, match="reset"):
        rank_profile(log, 1, 10)
    log.write_text(profile(2).split(" total 16.")[0])
    with pytest.raises(ValueError, match="incomplete"):
        rank_profile(log, 1, 10)


def test_recording_does_not_imply_validation(tmp_path):
    fixture = tmp_path / "sample.rkb"
    fixture.write_bytes(b"fixture")
    log = LOG + f"recorded 1 case(s) to {fixture}\n"
    assert capture_result(log, fixture)["verdict"] == "recorded"
    assert capture_result(log.replace("0 skipped", "1 skipped"), fixture)["verdict"] == "incomplete"
    assert capture_result(log.replace("recorded 1", "recorded 0"), fixture)["verdict"] == "incomplete"


def test_compiler_recipes_isolate_outputs(tmp_path):
    obj = "lib/CMakeFiles/k.hip.o"
    compile_rule = f"clang++ --offload-arch=gfx1201 -MT {obj} -MF {obj}.d -o {obj} -x hip -c /src/k.hip\n"
    link = f": && clang++ --offload-arch=gfx1201 -shared --hip-link -o radiance_home/kernels/lib.so {obj} b.o && :"
    build, out, edit = tmp_path / "build", tmp_path / "out", tmp_path / "k.hip"
    cmds, source, orig = recipes(compile_rule + link, build, "lib", edit, out)
    assert source.name == edit.name and orig == build / obj
    assert str(build / "b.o") in cmds["link"]
    assert str(orig) in cmds["verify"] and str(orig) not in cmds["link"]
    assert f"-ffile-prefix-map={out / 'source'}=/src" in cmds["compile"]
    for cmd in cmds.values():
        assert cmd[cmd.index("-o") + 1].startswith(str(out) + "/")
    for case in (
        compile_rule + compile_rule + link,
        compile_rule + link.replace("gfx1201", "native"),
        compile_rule + link.replace("clang++", "env clang++"),
        compile_rule + link.replace(obj, "other.o"),
    ):
        with pytest.raises(ValueError):
            recipes(case, build, "lib", edit, out)


def test_reuse_only_ignores_inline_asm_offsets():
    ir = (
        b'target triple = "amdgcn-amd-amdhsa"\ndefine amdgpu_kernel void @f() {\n'
        b' call void asm sideeffect "x", ""(), !srcloc !1\n}\n!1 = !{i64 321}\n'
    )
    assert ir_key(ir) == ir_key(ir.replace(b"321", b"52"))
    assert ir_key(ir) != ir_key(ir.replace(b'"x"', b'"y"'))
    shared = ir + b"!5 = !{!1}\n"
    assert ir_key(shared) != ir_key(shared.replace(b"321", b"52"))
    # !10 must not inflate the count of !1 references and hide another use.
    collision = shared + b'call void asm "x", ""(), !srcloc !10\n!10 = !{i64 55}\n'
    assert ir_key(collision) != ir_key(collision.replace(b"321", b"52"))
    unrelated = ir + b" call void @g(), !srcloc !1\n"
    assert ir_key(unrelated) != ir_key(unrelated.replace(b"321", b"52"))
    with pytest.raises(ValueError):
        ir_key(b"host program")


def test_score_files_and_drift(tmp_path):
    ref = tmp_path / "ref"
    ref.mkdir()
    meta = {
        "format": "radiance-kld-1",
        "rows": 2,
        "n_vocab": 3,
        "top": 1,
        "docs": [{"tokens": 3, "row0": 0, "score_from": 0}],
        "model": "teacher",
    }
    (ref / "kld.json").write_text(json.dumps(meta))
    for name, size in [
        ("rows.f32", 16),
        ("logp.f16", 12),
        ("top.bin", 16),
        ("tokens.i32", 12),
    ]:
        (ref / name).write_bytes(bytes(size))
    assert reference_files(ref)[1]["positions"] == 2
    (ref / "logp.f16").write_bytes(b"x")
    with pytest.raises(ValueError, match="size mismatch"):
        reference_files(ref)
    report = tmp_path / "metrics.json"
    data = {
        "all": {
            "positions": 2,
            "top1_agreement": 0.5,
            "kld": {"mean": 0.125, "p99": 0.2475},
            "ppl": {"ratio": 1.6487212707},
        }
    }
    report.write_text(json.dumps(data))
    rows = struct.pack("<8f", 0, 2, 1, 1, 0.25, 1, 1, 0)
    (tmp_path / "metrics.json.rows").write_bytes(rows)
    assert scores(report, 2)[0]["mean_kl"] == 0.125
    assert compare_rows(rows, rows)["verdict"] == "identical_scores"
    other = rows[:16] + struct.pack("<4f", 0.5, 2, 1, 1)
    result = compare_rows(rows, other)
    assert result["verdict"] == "failed" and result["first_difference"] == 1
    with pytest.raises(ValueError, match="reference changed"):
        compare_rows(rows, rows[:16] + struct.pack("<4f", 0.25, 1, 2, 0))
    (tmp_path / "metrics.json.rows").write_bytes(other)
    with pytest.raises(ValueError, match="agree"):
        scores(report, 2)
    (tmp_path / "metrics.json.rows").write_bytes(rows[:16])
    with pytest.raises(ValueError, match="wrong number"):
        scores(report, 2)


def test_model_config_constrained_to_local_rank(tmp_path):
    path = tmp_path / "config.yaml"
    (tmp_path / "kernels").mkdir()
    (tmp_path / "kernels/libref.so").touch()
    model = tmp_path / "weights"
    model.touch()
    src = {
        "server": {"radiance-home": str(tmp_path), "port": 9999},
        "cards": [0],
        "models": {"name": {"tp": 1, "model": str(model)}},
    }
    path.write_text(json.dumps(src))
    cfg, home, weights = config(path)
    assert "port" not in cfg["server"] and weights == model and home == tmp_path
    for change in ({"tp": 2}, {"kld-out": "result"}, {"cards": [1]}, {"diagnose": "x"}):
        changed = {**src, "models": {"name": {**src["models"]["name"], **change}}}
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError):
            config(path)
    path.write_text(json.dumps(dict(src, cards=[0, 1])))
    with pytest.raises(ValueError):
        config(path)


def diagnostic():
    def run(n=1):
        return {
            "requests": {
                "count": n,
                "ok": n,
                "cached_prompt_tokens": 0,
                "outputs": [[1, 2, 3] for _ in range(n)],
                "stream_tok_s": {"p50": 100},
                "ttft_ms": {"p50": 25},
            },
            "counters": {"ms_per_decode_step": 10},
        }

    return {
        "workload": {"runs": 3, "tokens": 3, "fingerprint": "same"},
        "engine": {"tp": 1, "devices": [{}], "backend": "device"},
        "thermal": {"cards": [{"bdf": "0000:01:00.0"}]},
        "verdict": "valid",
        "problems": [],
        "warnings": [],
        "stability": {"verdict": "stable"},
        "categories": [{"category": "algebra", "prompts": 1, "runs": [run() for _ in range(3)]}],
        "concurrency": [{"streams": 1, "runs": [run() for _ in range(3)]}],
        "prefill": [{"requested_tokens": 512, "runs": [run() for _ in range(3)]}],
        "interference": {
            "streams": 2,
            "runs": [{"phase": run(3), "arrival_ttft_ms": 22} for _ in range(3)],
        },
    }


def test_diagnose_refuses_busy_or_cached_and_wrong_card():
    args = SimpleNamespace(runs=3, tokens=3, concurrency=[1], prefill=[512])
    data = diagnostic()
    thermal_check(data, "0000:01:00.0")
    with pytest.raises(ValueError, match="PCI"):
        thermal_check(data, "0000:02:00.0")
    trial = diagnose(data, "baseline", args)
    assert [case.us for case in trial.cases] == [10000, 10000, 25000, 22000]
    args.concurrency = [1, 2]
    assert diagnose(data, "baseline", args).gaps
    data["concurrency"][0]["runs"][1]["requests"]["cached_prompt_tokens"] = 1
    with pytest.raises(ValueError, match="cached"):
        diagnose(data, "baseline", args)
    data["warnings"].append("--profile-ops is on")
    with pytest.raises(ValueError, match="profile"):
        diagnose(data, "baseline", args)


def test_arrival_scheduling_keeps_long_requests(tmp_path):
    from gpu_lab.feedback.session import save
    from gpu_lab.radiance.feedback_arrival import breakdown, observations
    from gpu_lab.radiance.feedback_parity import check_reports

    data = diagnostic()
    assert observations(data) == []
    for entry, size, steps, ms in zip(
        data["interference"]["runs"],
        [506, 510, 511],
        [1, 1, 2],
        [22, 23, 46],
        strict=True,
    ):
        entry["phase"]["requests"]["prompt_tokens"] = [12, 12, size]
        entry["phase"]["counters"]["steps_mixed"] = steps
        entry["arrival_ttft_ms"] = ms
    args = SimpleNamespace(runs=3, tokens=3, concurrency=[1], prefill=[512])
    trial = diagnose(data, "baseline", args)
    assert trial.cases[-1].details["samples_us"] == [22000, 23000, 46000]
    details = breakdown(trial.evidence["arrivals"], 512)
    assert details["configured_batch_tokens"] == 512
    assert details["mixed_step_counts_vary"] and "--prefill" in details["next_check"]
    assert [g["ttft_ms_median"] for g in details["groups"]] == [22.5, 46]
    assert details["groups"][1]["prompt_tokens_range"] == [511, 511]
    path = tmp_path / "report.json"
    save(path, data)
    parity = check_reports(path, path)
    assert parity["verdict"] == "identical_tokens"
    assert sum(g["observations"] for g in parity["arrival_scheduling"]["groups"]) == 6
    entry["phase"]["requests"]["prompt_tokens"] = [511]
    with pytest.raises(ValueError, match="invalid arrivals"):
        observations(data)


def test_single_stream_missing_arrival_is_coverage_gap():
    args = SimpleNamespace(runs=3, tokens=3, concurrency=[1], prefill=[512])
    data = diagnostic()
    data["interference"] = None
    trial = diagnose(data, "baseline", args)
    assert trial.gaps == ["missing arrival interference measurement"]


def test_separate_cancellation_differences():
    from gpu_lab.radiance.feedback_parity import compare_outputs

    a, b = diagnostic(), diagnostic()
    early, other, late = b["interference"]["runs"][0]["phase"]["requests"]["outputs"]
    early.append(42)
    other[1] = 3
    result = compare_outputs(a, b)
    assert result["fixed_requests"] == 12 and result["background_requests"] == 6
    assert result["background_length_changes"] == result["background_prefix_mismatches"] == 1
    assert not result["fixed_mismatches"] and result["first_background_change"]["token_index"] == 1
    late.pop()
    assert compare_outputs(a, b)["fixed_mismatches"] == 1
    b["workload"]["fingerprint"] = "different"
    with pytest.raises(ValueError, match="fingerprints"):
        compare_outputs(a, b)


def test_explicit_tensor_parallel_config_and_report(tmp_path):
    (tmp_path / "kernels").mkdir()
    (tmp_path / "kernels/libref.so").touch()
    (tmp_path / "weights").touch()
    path = tmp_path / "offline.yaml"
    src = {
        "server": {"radiance-home": str(tmp_path)},
        "cards": [0, 1],
        "models": {"name": {"tp": 2, "model": str(tmp_path / "weights")}},
    }
    path.write_text(json.dumps(src))
    assert config(path, 2)[0]["cards"] == [0, 1]
    with pytest.raises(ValueError):
        config(path)
    path.write_text(json.dumps(dict(src, cards=[1, 0])))
    with pytest.raises(ValueError):
        config(path, 2)
    log = "I device: AQL backend, 2 device(s) [0:gfx1201 1:gfx1200]\n"
    verify_loader(log, None, None, "gfx1201,gfx1200")
    with pytest.raises(ValueError, match="order"):
        verify_loader(log, None, None, "gfx1200,gfx1201")
    data = diagnostic()
    data["engine"].update(tp=2, devices=[{"rank": 0}, {"rank": 1}])
    data["thermal"]["cards"].append({"bdf": "0000:02:00.0"})
    thermal_check(data, "0000:02:00.0,0000:01:00.0")
    data["thermal"]["cards"].pop()
    with pytest.raises(ValueError, match="PCI"):
        thermal_check(data, "0000:02:00.0,0000:01:00.0")


@pytest.mark.parametrize("src", ["cards: [0]\ncards: [1]\n", "cards: [0\n", "models: [wrong]\n"])
def test_invalid_or_ambiguous_model_yaml(tmp_path, src):
    path = tmp_path / "bad.yaml"
    path.write_text(src)
    with pytest.raises(ValueError):
        config(path)


def test_reference_origin_distinguishes_batch_settings_and_corrupt_files(tmp_path):
    from gpu_lab.radiance.feedback_quality import compare_origin, teacher_identity, write_origin

    teacher = {"model": "a", "tp": 1, "max-num-seqs": 1, "kv-cache-dtype": "bf16"}
    weights = {"edge_sha256": "sample", "bytes": 200}
    runtime = {"runtime": {"sha256": "abc"}, "kernels/backend.so": {"sha256": "def"}}
    refs = {"reference/tokens.i32": {"sha256": "123"}}
    pci = "0000:01:00.0"
    identity = teacher_identity(teacher, runtime, weights, pci)
    assert compare_origin(tmp_path, dict(refs), identity)["status"] == "unknown"
    write_origin(tmp_path, refs, identity)
    assert compare_origin(tmp_path, dict(refs), identity)["status"] == "matching"
    current = teacher_identity({**teacher, "max-num-seqs": 8}, runtime, weights, pci)
    changed = compare_origin(tmp_path, dict(refs), current)
    assert changed["status"] == "different"
    assert changed["teacher_settings"]["max-num-seqs"] == 1
    assert changed["baseline_settings"]["max-num-seqs"] == 8
    with pytest.raises(ValueError, match="hash"):
        compare_origin(tmp_path, {"reference/tokens.i32": {"sha256": "changed"}}, identity)


def test_coverage_failure_names_the_actual_obstacle(tmp_path):
    for reason in (
        "operand missing",
        "no oracle exists for this operation",
        "shape refused",
    ):
        log = f"skipped\n  test_op  ({reason}) x1\n" + LOG.replace("0 skipped", "1 skipped")
        log += f"recorded 0 case(s) to {tmp_path}/blank.rkb\n"
        result = capture_result(log, tmp_path / "blank.rkb")
        assert result["verdict"] == "incomplete" and reason in result["reason"]
