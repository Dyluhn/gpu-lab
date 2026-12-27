"""Offline planner and object checks. CI also builds actual vendor binaries."""

from __future__ import annotations

import json
import struct

import pytest

from gpu_lab import cli
from gpu_lab.hardware import compiler, objects
from gpu_lab.workflow.plan import load


@pytest.mark.parametrize("backend", ["amd", "intel", "nvidia"])
def test_plan_uses_tuning_fixture_without_writes(backend, capsys, tmp_path):
    out = tmp_path / "output"
    assert cli.main(["compile", "--backend", backend, "--out", str(out), "--dry-run", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert not out.exists() and report["blocks"] == [32, 64, 128]
    assert report["targets"] == list(compiler.TARGETS[backend])
    assert report["verdict"] == "planned" and not report["runtime_tested"]


@pytest.mark.parametrize(
    "extra",
    [
        ["--kernel", "foo"],
        ["--blocks", "0"],
        ["--blocks", "32", "32"],
        ["--target", "dg2", "--target", "dg2"],
        ["--target", "../invalid"],
    ],
)
def test_bad_arguments_fail_before_compiler(extra, tmp_path, capsys):
    out = tmp_path / "output"
    assert cli.main(["compile", "--backend", "intel", "--out", str(out), *extra, "--json"]) == 2
    assert not out.exists() and json.loads(capsys.readouterr().out)["verdict"] == "error"


def test_missing_tool_leaves_error_and_never_reuses_a_build(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("CLANG", str(tmp_path / "absent"))
    out = tmp_path / "build"
    args = ["compile", "--backend", "amd", "--out", str(out), "--json"]
    assert cli.main(args) == 2
    result = json.loads(capsys.readouterr().out)
    saved = (out / "result.json").read_bytes()
    assert result == json.loads(saved) and not result["results"] and "compiler versions" in result["reason"]
    assert cli.main(args) == 2 and (out / "result.json").read_bytes() == saved


def fake_elf(machine):
    data = bytearray(64)
    data[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<H", data, 18, machine)
    return data


@pytest.mark.parametrize("argument", ("machine", "block", "target", "kernel"))
def test_nvidia_identity_and_bounds_must_match(argument):
    raw = fake_elf(190)
    header = (
        "64-bit ELF: type=ET_EXEC, ABI=8, sm=80, toolkit=13.5\n"
        "Attribute: EIATTR_MAX_THREADS\nFormat: EIFMT_SVAL\nValue: 0x20 0x1 0x1\n"
    )
    usage = "Function vector_add:\n"
    args = [raw, header, usage, "sm_80", "vector_add", 32]
    objects.nvidia(*args)
    index, wrong = {
        "machine": (0, fake_elf(205)),
        "block": (5, 64),
        "target": (3, "sm_89"),
        "kernel": (4, "different"),
    }[argument]
    args[index] = wrong
    with pytest.raises(ValueError):
        objects.nvidia(*args)


def test_decode_intel_product_note_only_from_compatibility_section():
    note = struct.pack("<III8sI", 8, 4, 6, b"IntelGT\0", (12 << 22) | (55 << 14) | 8)
    assert objects.intel_ip(note) == "12.55.8"
    for bad in (note + note, note[:11], note[:-1], note.replace(b"IntelGT", b"Unknown")):
        with pytest.raises(ValueError):
            objects.intel_ip(bad)
    with pytest.raises(ValueError, match="section table"):
        objects.sections(fake_elf(205))


def test_require_amd_target_from_metadata():
    notes = """AMDGPU Metadata: ---
amdhsa.target: amdgcn-amd-amdhsa--gfx1100
amdhsa.kernels:
  - .name: vector_add
    .reqd_workgroup_size: [32, 1, 1]
...
"""
    raw = fake_elf(224)
    objects.amd(raw, notes, "gfx1100", "vector_add", 32)
    with pytest.raises(ValueError, match="target"):
        objects.amd(raw, notes, "gfx1201", "vector_add", 32)


def test_offline_and_live_workflow_preflight(tmp_path):
    path = tmp_path / "gpu-lab.toml"
    path.write_text("""
schema = 1
[steps.build]
tool = "compile"
backend = "nvidia"
targets = ["sm_89", "sm_90"]
blocks = [32, 64]
[steps.check]
tool = "verify"
backend = "intel"
device = "1"
expect_pci = "0000:04:00.0"
probe_only = true
""")
    first, second = load(path, tmp_path / "runs").steps
    assert "--target=sm_89" in first.argv and "--target=sm_90" in first.argv
    assert "--blocks" in first.argv and "--probe-only" in second.argv
    path.write_text(path.read_text() + "\nperformance = true\n")
    with pytest.raises(ValueError, match="cannot be combined"):
        load(path, tmp_path / "runs")
