"""CPU-only device admission, full native ABI calls and subprocess smoke tests."""

from __future__ import annotations

import ctypes as c
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from gpu_lab import cli
from gpu_lab.feedback import cli as feedback
from gpu_lab.feedback.devices import discover, select, select_group
from gpu_lab.feedback.session import Session, load_object, verify_machine
from gpu_lab.guard.gpu_guard import KernelMonitor, VramMonitor
from gpu_lab.hardware import native, pinning, telemetry, validation
from gpu_lab.workflow.plan import check_selection

PCI = {"nvidia": "0000:04:00.0", "intel": "0000:05:00.0"}
UUID = "GPU-01234567-89ab-cdef-0123-456789abcdef"


def topology(root):
    for bus, vendor, device in ((4, "10de", "2684"), (5, "8086", "e20b"), (6, "8086", "3760")):
        path = root / f"bus/pci/devices/0000:0{bus}:00.0"
        path.mkdir(parents=True)
        for name, value in [
            ("vendor", vendor),
            ("device", device),
            ("class", "030200" if bus != 6 else "020000"),
        ]:
            (path / name).write_text(f"0x{value}\n")
        if bus == 5:
            (path / "drm/card3").mkdir(parents=True)
            (path / "drm/renderD129").mkdir()
    return discover(root)


@pytest.fixture(scope="session")
def libdir(tmp_path_factory):
    if not shutil.which("cc") or c.sizeof(c.c_void_p) != 8:
        pytest.skip("native driver tests require a C compiler and 64-bit pointers")
    path = tmp_path_factory.mktemp("simulated drivers")
    obj = path / "mock.so"
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Werror",
            Path(__file__).parent / "fixtures/driver.c",
            "-o",
            obj,
        ],
        check=True,
    )
    for name in ("libcuda.so.1", "libnvidia-ml.so.1", "libze_loader.so.1"):
        (path / name).symlink_to(obj)
    (path / "journalctl").symlink_to(shutil.which("true"))
    return path


@pytest.fixture
def simulated(tmp_path, monkeypatch, libdir):
    cards = topology(tmp_path)
    for key in (
        "CUDA_VISIBLE_DEVICES",
        "SYCL_DEVICE_FILTER",
        "ZE_DEVICE_FILTER",
        "ZE_AFFINITY_MASK",
        *pinning.INTEL_ORDER,
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TEST_MOCK_DRIVER", "1")
    monkeypatch.setenv("LD_LIBRARY_PATH", str(libdir))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", f"{libdir}:{os.environ['PATH']}")
    monkeypatch.setattr(telemetry, "library", lambda name: c.CDLL(str(libdir / name)))
    monkeypatch.setattr(feedback, "discover", lambda **kw: discover(tmp_path, **kw))
    return {d.backend: d for d in cards}


def test_discovery_passive_ambiguous_and_display(tmp_path, monkeypatch):
    assert discover(tmp_path) == []
    cards = topology(tmp_path)
    assert [d.backend for d in cards] == ["nvidia", "intel"]
    assert [d.ordinal for d in cards] == [0, 0]
    assert all(d.public()["used_bytes"] is None for d in cards)
    assert not cards[0].card
    assert discover(tmp_path, backend="amd") == []
    assert select(discover(tmp_path, backend="intel"), "0") == cards[1]
    assert select(cards, cards[0].pci) == cards[0]
    with pytest.raises(ValueError, match="no unique"):
        select(cards, "0")
    with pytest.raises(ValueError, match="single GPU"):
        select_group(cards, ",".join(PCI.values()))
    connector = tmp_path / "class/drm/card3-DP-1/status"
    connector.parent.mkdir(parents=True)
    connector.write_text("connected\n")
    with pytest.raises(ValueError, match="displays"):
        select(cards, cards[1].pci)
    connector.unlink()
    (cards[1].path / "drm/renderD129").rmdir()
    with pytest.raises(ValueError, match="render"):
        select(discover(tmp_path), cards[1].pci)


@pytest.mark.parametrize(
    ("backend", "key", "value"),
    [
        ("intel", "ZE_AFFINITY_MASK", "0"),
        ("intel", "ONEAPI_DEVICE_SELECTOR", "level_zero:0"),
        ("intel", "SYCL_DEVICE_FILTER", "cuda"),
        ("intel", "ZE_FLAT_DEVICE_HIERARCHY", "FLAT"),
        ("nvidia", "CUDA_VISIBLE_DEVICES", ""),
        ("nvidia", "CUDA_VISIBLE_DEVICES", "0,1"),
    ],
)
def test_reject_ambiguous_masks(backend, key, value):
    with pytest.raises(ValueError, match=key):
        pinning.check_parent(backend, {key: value})


def test_nvidia_mask_cannot_expand(simulated):
    with pytest.raises(ValueError, match="outside"):
        pinning.bind("nvidia", PCI["nvidia"], {"CUDA_VISIBLE_DEVICES": "GPU-other"}, 5)
    env = pinning.bind("nvidia", PCI["nvidia"], {"CUDA_VISIBLE_DEVICES": UUID}, 5)
    assert env["CUDA_VISIBLE_DEVICES"] == UUID
    assert UUID not in json.dumps(simulated["nvidia"].public(live=True))


@pytest.mark.parametrize("backend", PCI)
@pytest.mark.parametrize("flag", ("TEST_BUSY", "TEST_CLIENT", "TEST_FULL", "TEST_MEMORY_ERROR"))
def test_block_busy_missing(simulated, monkeypatch, backend, flag):
    gpu = simulated[backend]
    assert gpu.ready(512)["used_bytes"] == 16384
    monkeypatch.setenv(flag, "1")
    with pytest.raises(ValueError, match="in use|failed"):
        gpu.ready(512)


@pytest.mark.parametrize(
    ("backend", "flag", "expected"),
    [
        ("nvidia", "TEST_ACTIVE", "active display"),
        ("nvidia", "TEST_MIG", "MIG"),
        ("intel", "TEST_SHARED", "dedicated local"),
        ("intel", "TEST_NO_PERF", "zesEngineGetActivity failed"),
    ],
)
def test_admission_fail_closed(simulated, monkeypatch, backend, flag, expected):
    monkeypatch.setenv(flag, "1")
    with pytest.raises(ValueError, match=expected):
        simulated[backend].ready(512)


def test_monitor_missing_and_faults():
    def fail(_key):
        raise ValueError("counter lost")

    assert "counter lost" in VramMonitor(custom_reader=fail).check_limits({"pci": 9})[0]
    messages = ["NVRM: Xid (PCI:0000:04:00): 79", "xe 0000:05:00.0: GT reset", "i915 GPU HANG"]
    assert KernelMonitor(custom_reader=lambda _s: "\n".join(messages)).check_faults("now") == messages


def test_level_zero_lp64_layouts():
    if c.sizeof(c.c_void_p) != 8:
        pytest.skip("LP64 driver binding")
    for struct, field, size, offset in (
        (native.DeviceProperties, "uuid", 368, 96),
        (native.DriverProperties, "version", 40, 32),
        (native.Pci, "domain", 56, 16),
        (telemetry.MemProperties, "location", 48, 28),
        (telemetry.MemState, "free", 40, 24),
        (telemetry.ProcessState, "engines", 48, 40),
        (telemetry.EngineProperties, "subdeviceId", 32, 24),
        (telemetry.EngineStats, "timestamp", 16, 8),
    ):
        assert c.sizeof(struct) == size and getattr(struct, field).offset == offset


def test_plan_checks_and_amd_specific_commands(simulated, tmp_path, capsys):
    check_selection({"backend": "intel", "device": "0"})
    for backend in ("unknown", "intel", "nvidia"):
        with pytest.raises(ValueError):
            check_selection({"backend": backend, "device": "0,1"})
    path = tmp_path / "absent"
    for backend, pci in PCI.items():
        assert (
            cli.main(["verify", "--backend", backend, "--device", "0", "--out", str(path), "--dry-run"]) == 0
        )
        result = json.loads(capsys.readouterr().out)
        assert result["verdict"] == "planned" and result["pci"] == pci and not path.exists()
        assert (
            cli.main(
                [
                    "feedback",
                    "tune",
                    "--backend",
                    backend,
                    "--device",
                    "0",
                    "--runner",
                    "worker",
                    "--space",
                    "x",
                    "--baseline-id",
                    "y",
                    "--dry-run",
                ]
            )
            == 2
        )
        assert "AMD HIP" in capsys.readouterr().out


@pytest.mark.slow
@pytest.mark.parametrize("backend", PCI)
def test_real_guard_and_runtime_processes(simulated, backend, tmp_path, capsys):
    out = tmp_path / "with spaces"
    rc = cli.main(["verify", "--probe-only", "--backend", backend, "--device", "0", "--out", str(out)])
    result = json.loads(capsys.readouterr().out)
    assert rc == 0, result
    assert result["verdict"] == "verified" and result["level"] == "identity"
    validation_file = Path(result["validation"])
    public = load_object(validation_file)
    assert public["arch"] == {"nvidia": "sm_89", "intel": "intel-e20b"}[backend]
    assert public["level"] == "identity" and "metrics" not in public
    for value in (PCI[backend], UUID, str(tmp_path), "runtime_key", "device_key", "kernel"):
        assert value not in validation_file.read_text()
    assert UUID not in (out / "result.json").read_text()
    assert (out / "identity/invocation.json").is_file()


@pytest.mark.slow
@pytest.mark.parametrize("backend", PCI)
@pytest.mark.parametrize("flag", ("TEST_WRONG", "TEST_EXTRA"))
def test_driver_disagreement_stops_before_worker(simulated, backend, flag, tmp_path, monkeypatch):
    monkeypatch.setenv(flag, "1")
    session = Session(simulated[backend], tmp_path, 512, 10)
    with pytest.raises(ValueError, match="identity exited|exactly one|expected"):
        session.probe()
    with pytest.raises(ValueError, match="confirmed"):
        session.run("work", ["false"])
    assert not (tmp_path / "work").exists()


@pytest.mark.slow
@pytest.mark.parametrize("backend", PCI)
def test_guarded_local_engine_and_no_prompt_artifacts(simulated, backend, tmp_path, monkeypatch, capsys):
    from gpu_lab.engines import guarded

    monkeypatch.setattr(guarded, "discover", lambda **kw: discover(tmp_path, **kw))
    profile = tmp_path / "engine.toml"
    profile.write_text('schema = 1\nprotocol = "stdio"\ncommand = ["$python", "local adapter.py"]\n')
    (tmp_path / "local adapter.py").write_text("""
import json, os, sys
if os.environ['GPU_LAB_BACKEND'] == 'nvidia':
    assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
else:
    assert os.environ['ZE_AFFINITY_MASK'] == '1'
assert os.environ['GPU_LAB_EXPECT_PCI'].startswith('0000:0')
for row in sys.stdin:
    request = json.loads(row)
    assert request['input'] == 'private input'
    print(json.dumps(dict(id=request['id'], output='private reply', output_tokens=4)), flush=True)
""")
    out = tmp_path / "guarded engine"
    code = cli.main(
        [
            "engine",
            "--device",
            "0",
            "--backend",
            backend,
            "--profile",
            str(profile),
            "--prompt",
            "private input",
            "--repeat",
            "3",
            "--out",
            str(out),
            "--json",
        ]
    )
    data = json.loads(capsys.readouterr().out)
    assert code == 0, data
    assert data["device"]["pci"] == PCI[backend] and data["metrics"]["output_tokens"] == 12
    for f in out.rglob("*"):
        if f.is_file():
            assert all(term not in f.read_text() for term in ["private input", "private reply", UUID])


@pytest.mark.slow
@pytest.mark.parametrize("backend", PCI)
def test_full_validation_profile_and_stale_runtime(simulated, backend, tmp_path, capsys, monkeypatch):
    # Stand-in for the optional external PyTorch environment. Use the real
    # probe against the fake driver in the masked, guarded child.
    interpreter = tmp_path / "external framework"
    interpreter.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, runpy, sys
probe = runpy.run_path(os.environ['GPU_LAB_NATIVE'])
identity = probe['identify'](os.environ['GPU_LAB_BACKEND'], os.environ['GPU_LAB_EXPECT_PCI'])
assert identity['runtime_key'] == os.environ['GPU_LAB_RUNTIME_KEY']
assert sys.argv[1] == '-I' and sys.argv[2].endswith('torch_check.py')
result = dict(schema=1, torch='mock SDK / private path', identity=identity,
              checks={'vector_add':4099,'matmul':[37,19,43]})
if len(sys.argv) == 4:
    assert sys.argv[3] == '0.01'
    timing = dict(seconds=0.02, batches=9, repeats=1, min_s=0.01, max_s=0.03)
    result['measurements'] = {k:dict(value=1.25, timing=timing, method='fake')
                              for k in ['stream_gbps','host_to_device_gbps','dispatch_us','matrix_tflops.fp16']}
print(json.dumps(result))
"""
    )
    interpreter.chmod(0o700)
    monkeypatch.setenv("GPU_LAB_TORCH_PYTHON", str(interpreter))
    out = tmp_path / "validation"
    rc = cli.main(
        ["verify", "--performance", "--device", PCI[backend], "--out", str(out), "--seconds", "0.01"]
    )
    data = json.loads(capsys.readouterr().out)
    assert rc == 0, data
    shared = load_object(out / "validation.json")
    assert shared["level"] == "performance"
    assert shared["checks"] == validation.CHECKS
    assert set(shared["metrics"]) == validation.REQUIRED
    assert all(
        s not in json.dumps(shared) for s in ("private path", PCI[backend], "kernel", UUID, str(tmp_path))
    )
    machine = out / "machine.json"
    obj = load_object(machine)
    assert "graph_dispatch_us" in obj["calibration"]["skipped"]
    assert "matrix_tflops.bf16" in obj["calibration"]["skipped"]
    identity = obj["feedback_identity"]
    verify_machine(machine, identity)
    for key in (validation.API[backend], "runtime_key", "device_key"):
        with pytest.raises(ValueError, match="stale"):
            verify_machine(machine, {**identity, key: "changed"})


def test_export_uses_explicit_fields_and_levels():
    identity = {"backend": "amd", "arch": "gfx1201", "hip": 7000000, "pci": "private", "other": "private"}
    report = validation.public_report(identity, tested=True)
    assert report["level"] == "runtime" and report["checks"] == validation.CHECKS
    assert "private" not in json.dumps(report)
    with pytest.raises(ValueError):
        validation.public_report({**identity, "arch": "gfx1201-private"})
    with pytest.raises(ValueError):
        validation.public_report(identity, machine={})
    with pytest.raises(ValueError):
        validation.public_report(identity, tested=True, machine={})


def test_lost_amd_counter_is_a_breach(tmp_path):
    errors = VramMonitor(tmp_path).check_limits({"card9": 1024})
    assert errors and "monitor failed" in errors[0]


@pytest.mark.slow
def test_frozen_torch_answers_on_cpu():
    from gpu_lab.hardware.torch_check import known_answers

    torch = pytest.importorskip("torch")
    assert known_answers(torch, torch.device("cpu")) == validation.CHECKS
