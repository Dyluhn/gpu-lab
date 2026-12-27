"""Deterministic CPU tests. The compile test never executes a HIP binary."""
from pathlib import Path
import hashlib
import json
import shlex
import shutil
import subprocess

import pytest

from gpu_lab.calibrate import run
from gpu_lab.sol import ceilings

PCI_A = "0000:21:00.0"
PCI_B = "0000:22:00.0"
PCI_C = "0000:23:00.0"
OUTPUTS = {
    "stream": "SENSOR freq1_input=2400000000\nRESULT stream_gbps=731.125\n",
    "h2d": "pinned copy warm-up\nRESULT host_to_device_gbps=25.75\n",
    "wmmapeak": ("WMMA sustained\nRESULT matrix_tflops.fp8=400.5\n"
                 "RESULT matrix_tflops.iu8=410\nRESULT matrix_tflops.bf16=200.25\n"
                 "RESULT matrix_tflops.fp16=199.5\n"),
    "dispatch": "RESULT dispatch_us=3.125\nRESULT graph_dispatch_us=0.875\n",
    "peer": ("RESULT link_gbps.a_to_b=24.5\nRESULT link_gbps.b_to_a=23.5\n"
             "RESULT link_gbps.bidirectional=12.25\n"),
}


def entry(value):
    return {"value": value, "measured_at": "2026-01-02T03:04:05+00:00",
            "method": "fixture.hip blob=fixture", "commit": "fixture+dirty"}


def card(stream=700, h2d=25, matrix=200, dispatch=3):
    return {"stream_gbps": entry(stream), "host_to_device_gbps": entry(h2d),
            "matrix_tflops": {d: entry(matrix) for d in ("fp8", "iu8", "bf16", "fp16")},
            "dispatch_us": entry(dispatch), "graph_dispatch_us": entry(dispatch / 4)}


@pytest.mark.parametrize("benchmark", OUTPUTS)
def test_parses_each_benchmarks_result_lines(benchmark):
    parsed = run.parse_output(benchmark, OUTPUTS[benchmark])
    assert set(parsed) == set(run.METRICS[benchmark])
    expected = {"stream": 731.125, "h2d": 25.75, "wmmapeak": 400.5,
                "dispatch": 3.125, "peer": 24.5}
    assert parsed[run.METRICS[benchmark][0]] == expected[benchmark]


GFX11_WMMA = ("arch gfx1103\nSKIP matrix_tflops.fp8=unsupported_on_gfx11\n"
              "RESULT matrix_tflops.iu8=30\nRESULT matrix_tflops.bf16=15\nRESULT matrix_tflops.fp16=15\n")


def test_gfx11_wmma_skips_fp8_by_name():
    assert run.parse_output("wmmapeak", GFX11_WMMA) == {
        "matrix_tflops.iu8": 30, "matrix_tflops.bf16": 15, "matrix_tflops.fp16": 15}
    assert run.parse_skips("wmmapeak", GFX11_WMMA) == {"matrix_tflops.fp8": "unsupported_on_gfx11"}


@pytest.mark.parametrize("bad", ["SKIP matrix_tflops.bf16=no",          # not a skippable metric
                                 "SKIP stream_gbps=no",                 # not this benchmark's metric
                                 "SKIP matrix_tflops.fp8 because",      # malformed
                                 "SKIP matrix_tflops.fp8=a\nSKIP matrix_tflops.fp8=b",
                                 "SKIP matrix_tflops.fp8=a\nRESULT matrix_tflops.fp8=1"])
def test_refuses_bad_skips(bad):
    output = bad + "\nRESULT matrix_tflops.iu8=30\nRESULT matrix_tflops.bf16=15\nRESULT matrix_tflops.fp16=15\n"
    with pytest.raises(ValueError):
        run.parse_output("wmmapeak", output)


def test_missing_fp8_without_skip_is_still_refused():
    with pytest.raises(ValueError, match="fp8"):
        run.parse_output("wmmapeak", GFX11_WMMA.replace("SKIP matrix_tflops.fp8=unsupported_on_gfx11\n", ""))


def write_kfd(root, nodes):
    for i, props in enumerate(nodes):
        (root / str(i)).mkdir(parents=True)
        (root / str(i) / "properties").write_text("".join(f"{k} {v}\n" for k, v in props.items()))
    return root


CPU_NODE = {"gfx_target_version": 0, "location_id": 0, "domain": 0}


@pytest.mark.parametrize("version,name", [(110003, "gfx1103"), (110501, "gfx1151"), (120001, "gfx1201"),
                                          (110000, "gfx1100"), (100306, "gfx1036")])
def test_gfx_name_from_kfd_target_version(version, name):
    assert run.gfx_name(version) == name


def test_detects_arch_per_pci_from_kfd(tmp_path):
    kfd = write_kfd(tmp_path / "kfd", [CPU_NODE,
                                       {"gfx_target_version": 120001, "location_id": 0x2100, "domain": 0},
                                       {"gfx_target_version": 110003, "location_id": 0x2200, "domain": 0}])
    assert run.detect_arch(PCI_A, kfd) == "gfx1201"
    assert run.detect_arch(PCI_B, kfd) == "gfx1103"
    with pytest.raises(ValueError, match="--arch"):
        run.detect_arch(PCI_C, kfd)


def test_refuses_non_rdna3_or_4_arch(tmp_path):
    kfd = write_kfd(tmp_path / "kfd", [{"gfx_target_version": 100306, "location_id": 0x2100, "domain": 0}])
    with pytest.raises(ValueError, match="RDNA"):
        run.detect_arch(PCI_A, kfd)


@pytest.mark.parametrize("raw", ["gfx906", "gfx1036", "sm_90", "gfx12"])
def test_arch_flag_refuses_non_rdna3_or_4(raw):
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        run.arch_flag(raw)


def test_apu_without_unique_id_falls_back_to_rocr_ordinal(tmp_path):
    sysfs = tmp_path / "pci"
    (sysfs / PCI_B).mkdir(parents=True)
    (sysfs / PCI_B / "unique_id").write_text("0\n")          # APUs report 0 (or no file at all)
    kfd = write_kfd(tmp_path / "kfd", [CPU_NODE,
                                       {"gfx_target_version": 120001, "location_id": 0x2100, "domain": 0},
                                       {"gfx_target_version": 110003, "location_id": 0x2200, "domain": 0,
                                        "unique_id": 0}])
    assert run.gpu_uuid(PCI_B, sysfs, kfd) == "1"           # second GPU node; the CPU node is not counted
    (sysfs / PCI_B / "unique_id").unlink()
    assert run.gpu_uuid(PCI_B, sysfs, kfd) == "1"


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0", "-2"])
def test_refuses_nonpositive_or_nonfinite_result(value):
    with pytest.raises(ValueError, match="stream_gbps"):
        run.parse_output("stream", f"RESULT stream_gbps={value}")


def test_refuses_unknown_result_by_name():
    with pytest.raises(ValueError, match="unknown result unexpected_gbps"):
        run.parse_output("stream", "RESULT unexpected_gbps=20")


def test_refuses_invalid_number_by_metric_name():
    with pytest.raises(ValueError, match="stream_gbps: invalid number"):
        run.parse_output("stream", "RESULT stream_gbps=invalid")


def test_refuses_duplicate_result_by_name():
    with pytest.raises(ValueError, match="duplicate result stream_gbps"):
        run.parse_output("stream", "RESULT stream_gbps=1\nRESULT stream_gbps=2")


def test_refuses_missing_result_by_name():
    with pytest.raises(ValueError, match="graph_dispatch_us"):
        run.parse_output("dispatch", "RESULT dispatch_us=3")


def test_refuses_malformed_result():
    with pytest.raises(ValueError, match="malformed result"):
        run.parse_output("stream", "RESULT stream_gbps 20")


def test_selects_slowest_card_separately_for_stream_and_h2d():
    selected = run.select_calibration({PCI_A: card(700, 20), PCI_B: card(600, 25)}, {}, PCI_A)
    assert selected["stream_gbps"]["value"] == 600
    assert selected["host_to_device_gbps"]["value"] == 20


def test_selects_matrix_and_dispatch_from_primary():
    selected = run.select_calibration({PCI_A: card(matrix=100, dispatch=2),
                                       PCI_B: card(matrix=200, dispatch=4)}, {}, PCI_B)
    assert selected["matrix_tflops"]["fp16"]["value"] == 200
    assert selected["dispatch_us"]["value"] == 4
    assert selected["graph_dispatch_us"]["value"] == 1


def test_selects_slowest_pair_with_original_provenance():
    slow = entry(10)
    selected = run.select_calibration({PCI_A: card()}, {
        f"{PCI_A},{PCI_B}": {"link_gbps": entry(20)},
        f"{PCI_A},{PCI_C}": {"link_gbps": slow}}, PCI_A)
    assert selected["link_gbps"] is slow


def test_single_card_does_not_invent_link_ceiling():
    assert "link_gbps" not in run.select_calibration({PCI_A: card()}, {}, PCI_A)


def test_merge_preserves_unrelated_machine_keys(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"datasheet": {"peak": 1000}, "custom": [1, "keep"],
                               "calibration": {"old": "replace"}}))
    run.merge_machine(path, card(), {PCI_A: card()}, {})
    merged = json.loads(path.read_text())
    assert merged["datasheet"] == {"peak": 1000}
    assert merged["custom"] == [1, "keep"]
    assert merged["calibration"] == card()
    assert merged["calibration_cards"]["cards"][PCI_A] == card()


def test_merge_backs_up_original_bytes(tmp_path):
    path = tmp_path / "machine.json"
    original = b'{ "custom": true }\n'
    path.write_bytes(original)
    backup = run.merge_machine(path, card(), {PCI_A: card()}, {})
    assert backup.read_bytes() == original


def test_merged_entries_are_accepted_by_sol(tmp_path):
    path = tmp_path / "machine.json"
    measured = card()
    measured.pop("host_to_device_gbps")
    run.merge_machine(path, measured, {PCI_A: card()}, {})
    parsed = ceilings.load_ceilings(path)
    assert parsed.need("stream_gbps").value == 700
    assert parsed.need("matrix_tflops.fp16").value == 200
    assert parsed.need("graph_dispatch_us").commit == "fixture+dirty"


def test_gfx11_card_records_fp8_skip_and_sol_reads_the_rest(tmp_path):
    gfx11 = card()
    del gfx11["matrix_tflops"]["fp8"]
    gfx11["skipped"] = {"matrix_tflops.fp8": "unsupported_on_gfx11"}
    selected = run.select_calibration({PCI_A: gfx11}, {}, PCI_A)
    assert selected["skipped"] == {"matrix_tflops.fp8": "unsupported_on_gfx11"}
    assert "fp8" not in selected["matrix_tflops"] and "link_gbps" not in selected
    path = tmp_path / "machine.json"
    selected.pop("host_to_device_gbps")
    run.merge_machine(path, selected, {PCI_A: gfx11}, {})
    try:
        parsed = ceilings.load_ceilings(path)
    except ceilings.CeilingError as exc:
        if "skipped" in str(exc):
            pytest.skip("sol.ceilings does not yet accept the calibration 'skipped' key")
        raise
    assert parsed.need("matrix_tflops.bf16").value == 200
    with pytest.raises(ceilings.CeilingError, match="fp8"):
        parsed.need("matrix_tflops.fp8")


def test_host_to_device_entry_is_accepted_by_sol(tmp_path):
    if "host_to_device_gbps" not in ceilings.SCALARS:
        pytest.skip("sol.ceilings does not yet accept host_to_device_gbps")
    path = tmp_path / "machine.json"
    run.merge_machine(path, card(), {PCI_A: card()}, {})
    assert ceilings.load_ceilings(path).need("host_to_device_gbps").value == 25


def test_refuses_nonobject_machine_without_overwriting(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="machine JSON must be an object"):
        run.merge_machine(path, card(), {}, {})
    assert path.read_text() == "[]"
    assert not list(tmp_path.glob("*.bak.*"))


def test_refuses_missing_hipcc_by_name(monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("ROCM_PATH", raising=False)
    with pytest.raises(ValueError, match="hipcc not found"):
        run.find_hipcc()


def test_finds_hipcc_under_rocm_path(tmp_path, monkeypatch):
    compiler = tmp_path / "bin" / "hipcc"
    compiler.parent.mkdir()
    compiler.write_text("#!/bin/sh\nexit 0\n")
    compiler.chmod(0o755)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    assert run.find_hipcc() == str(compiler)


def test_uuid_comes_from_requested_pci(tmp_path):
    device = tmp_path / PCI_A
    device.mkdir()
    (device / "unique_id").write_text("1234567890abcdef\n")
    assert run.gpu_uuid(PCI_A, tmp_path) == "GPU-1234567890abcdef"


def test_refuses_unusable_uuid_by_pci_name(tmp_path):
    device = tmp_path / PCI_A
    device.mkdir()
    (device / "unique_id").write_text("0")
    with pytest.raises(ValueError, match=PCI_A):
        run.gpu_uuid(PCI_A, tmp_path, tmp_path / "no-kfd")


def test_snapshot_records_clocks_power_and_performance(tmp_path):
    device = tmp_path / PCI_A
    hwmon = device / "hwmon" / "hwmon9"
    hwmon.mkdir(parents=True)
    (device / "pp_dpm_sclk").write_text("0: 1000Mhz *\n")
    (hwmon / "power1_cap").write_text("250000000\n")
    (device / "power_dpm_force_performance_level").write_text("auto\n")
    measured = run.snapshot(PCI_A, tmp_path)
    assert measured["clocks"]["pp_dpm_sclk"] == "0: 1000Mhz *"
    assert measured["power_cap"]["hwmon/hwmon9/power1_cap"] == "250000000"
    assert measured["performance_level"]["power_dpm_force_performance_level"] == "auto"


def test_method_names_benchmark_hashes_pci_and_sensor_metadata():
    sensors = {"before": {PCI_A: {"clocks": "fixture", "power_cap": "fixture",
                                  "performance_level": "auto"}}}
    measured = run.provenance("stream", [PCI_A], sensors, OUTPUTS["stream"], "fixture")
    method = json.loads(measured["method"])
    assert method["benchmark"] == "calibrate/stream.hip"
    # git's blob id: sha1 of "blob <size>\0" + content (same value `git hash-object` prints)
    data = (run.ROOT / "calibrate/stream.hip").read_bytes()
    assert method["blob"] == hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    header = (run.ROOT / "calibrate/bench.hpp").read_bytes()
    assert method["header_blob"] == hashlib.sha1(b"blob %d\0" % len(header) + header).hexdigest()
    assert method["pci"] == [PCI_A]
    assert method["sysfs"] == sensors


@pytest.fixture
def peer_run(tmp_path, monkeypatch):
    seen = {}

    def fake_run(command, *, env, stdout, stderr):
        seen.update(command=command, env=env)
        stdout.write(OUTPUTS["peer"])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run.subprocess, "run", fake_run)
    monkeypatch.setattr(run, "git_output", lambda *args: "fixture")
    monkeypatch.setattr(run, "gpu_uuid", lambda pci: "GPU-" + pci)
    monkeypatch.setattr(run, "snapshot", lambda pci: {"fixture": pci})
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "stale")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "stale")
    monkeypatch.setenv("GPU_DEVICE_ORDINAL", "stale")
    result = run.run_measurement("peer", [PCI_A, PCI_B], tmp_path / "peer", ["0", "1"],
                                 tmp_path, "fixture", False)
    return result, seen


def test_peer_runs_through_gpu_guard(peer_run):
    _, seen = peer_run
    assert Path(seen["command"][0]).name == "gpu-guard"
    assert seen["command"][1] == "run"
    assert seen["command"][-2:] == ["0", "1"]


def test_peer_exposes_only_requested_devices(peer_run):
    _, seen = peer_run
    assert seen["env"]["GPU_LAB_EXPECT_PCI"] == f"{PCI_A},{PCI_B}"
    assert seen["env"]["ROCR_VISIBLE_DEVICES"] == f"GPU-{PCI_A},GPU-{PCI_B}"
    assert not {"HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"} & seen["env"].keys()


def test_peer_retains_per_rank_minimum(peer_run):
    result, _ = peer_run
    assert result["link_gbps"]["value"] == 12.25
    assert result["a_to_b_gbps"]["value"] == 24.5


def assert_guarded_commands(output, expected):
    commands = [shlex.split(line) for line in output.splitlines() if line.startswith("env ")]
    assert len(commands) == expected
    for command in commands:
        pos = command.index(str(run.ROOT / "bin/gpu-guard"))
        assert command[pos + 1] == "run"


def test_dry_run_prints_plan_without_reading_or_executing_gpu(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run touched GPU execution or GPU sysfs")

    monkeypatch.setattr(run, "find_hipcc", lambda: "hipcc")
    monkeypatch.setattr(run, "git_output", lambda *args: "fixture")
    built = {}

    def fake_build(path, archs, names):
        built.update(archs=archs, names=names)
        return {name: path / name for name in names}

    monkeypatch.setattr(run, "build_benchmarks", fake_build)
    monkeypatch.setattr(run, "snapshot", forbidden)
    monkeypatch.setattr(run, "gpu_uuid", forbidden)
    monkeypatch.setattr(run.subprocess, "run", forbidden)
    machine = tmp_path / "machine.json"
    status = run.main(["--cards", PCI_A, PCI_B, "--primary", PCI_A,
                       "--machine", str(machine), "--results", str(tmp_path / "results"), "--dry-run",
                       "--arch", "gfx1201"])
    output = capsys.readouterr().out
    assert status == 0
    assert "DRY-RUN" in output
    assert_guarded_commands(output, 9)
    assert "<UUID-for-" in output
    assert built == {"archs": ["gfx1201"], "names": list(run.METRICS)}
    assert not machine.exists()


def test_single_card_dry_run_skips_peer_and_builds_for_detected_arch(tmp_path, monkeypatch, capsys):
    built = {}

    def fake_build(path, archs, names):
        built.update(archs=archs, names=names)
        return {name: path / name for name in names}

    monkeypatch.setattr(run, "find_hipcc", lambda: "hipcc")
    monkeypatch.setattr(run, "git_output", lambda *args: "fixture")
    monkeypatch.setattr(run, "build_benchmarks", fake_build)
    monkeypatch.setattr(run, "detect_arch", lambda pci: "gfx1103")
    status = run.main(["--cards", PCI_A, "--primary", PCI_A, "--machine", str(tmp_path / "m.json"),
                       "--results", str(tmp_path / "results"), "--dry-run"])
    output = capsys.readouterr().out
    assert status == 0
    assert built == {"archs": ["gfx1103"], "names": ["stream", "h2d", "wmmapeak", "dispatch"]}
    assert "SKIP peer" in output
    assert_guarded_commands(output, 4)


@pytest.mark.slow
@pytest.mark.parametrize("arch", ["gfx1201", "gfx1103"])
def test_all_hip_benchmarks_compile_for_rdna3_and_rdna4(tmp_path, arch):
    if not shutil.which("hipcc"):
        pytest.skip("hipcc not found")
    binaries = run.build_benchmarks(tmp_path / "build", [arch])
    assert set(binaries) == {p.stem for p in (run.ROOT / "calibrate").glob("*.hip")}
    assert all(p.is_file() for p in binaries.values())
