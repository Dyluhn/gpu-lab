"""Unit tests for LDS limit enforcement and VGPR inspection on ROCm objects."""

from pathlib import Path
import os
import tempfile
import pytest

pytest.importorskip("yaml", reason="PyYAML not installed")

from gpu_lab.safety.lds_check import check_object, find_readobj_tool

@pytest.fixture
def real_so():
    value = os.environ.get("GPU_LAB_LDS_SO")
    if not value or not Path(value).is_file():
        pytest.skip("GPU_LAB_LDS_SO not set")
    if not find_readobj_tool():
        pytest.skip("llvm-readobj not installed")
    return Path(value)


def test_real_gfx1201_object_inspection(real_so):
    """Real compiled gfx1201 kernel library produces valid inspection and passes LDS limit."""
    assert real_so.is_file(), f"Expected compiled kernel object at {real_so}"

    report = check_object(real_so)
    assert report.status == "PASS"
    assert "gfx1201" in report.target
    assert report.kernel_count > 0
    assert report.error is None

    # Verify kernel properties
    for k in report.kernels:
        assert k.vgpr_count > 0
        assert k.static_lds_bytes <= 65536
        assert k.total_lds_bytes <= 65536
        assert k.passed is True
        assert k.reason == "OK"


def test_dynamic_lds_violation(real_so):
    """Specifying dynamic LDS exceeding 64 KiB fails with violation status."""
    report = check_object(real_so, dynamic_lds=70000)
    assert report.status == "FAIL"
    assert any(k.passed is False for k in report.kernels)

    failed_kernels = [k for k in report.kernels if not k.passed]
    assert len(failed_kernels) > 0
    for fk in failed_kernels:
        assert fk.total_lds_bytes > report.max_allowed_lds == 65536
        assert "64 KiB" in fk.reason and "per-workgroup limit" in fk.reason


def test_non_rdna_or_host_object():
    """Host x86 objects lacking AMDGPU offload fatbins report metadata error, not zero usage."""
    host_binary = Path("/usr/bin/ls")
    if not host_binary.is_file():
        host_binary = Path("/usr/bin/sh")

    report = check_object(host_binary)
    assert report.status == "ERROR"
    assert report.error is not None
    assert "No AMDGPU code object" in report.error or "non-RDNA" in report.error


def test_corrupted_object_unreadable():
    """Corrupted / truncated files report unreadable metadata error, not zero usage."""
    with tempfile.NamedTemporaryFile() as tf:
        tf.write(b"NOT_AN_ELF_CORRUPTED_HEADER_DATA")
        tf.flush()

        report = check_object(tf.name)
        assert report.status == "ERROR"
        assert report.error is not None
        assert "unreadable metadata" in report.error


def test_all_compiled_bitrate_kernels(real_so):
    """Verify all compiled bitrates 2-8 pass LDS checks for gfx1201."""
    so_files = list(real_so.parent.glob("exl3_moe_b*_*.so"))
    assert len(so_files) >= 7, f"Expected at least 7 compiled kernel objects, found {len(so_files)}"

    for so in so_files:
        report = check_object(so)
        assert report.status == "PASS", f"Kernel {so.name} failed inspection: {report.error}"
        assert "gfx1201" in report.target
        assert report.kernel_count > 0
        for k in report.kernels:
            assert k.total_lds_bytes <= 65536
            assert k.passed is True


@pytest.mark.parametrize("directory", ["bin", "llvm/bin"])
def test_readobj_rocm_path_fallback(tmp_path, monkeypatch, directory):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    executable = tmp_path / "rocm" / directory / "llvm-readobj"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    assert find_readobj_tool() == str(executable)


def test_missing_readobj_startup_refusal(tmp_path, monkeypatch, capsys):
    from gpu_lab.safety.lds_check import main
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.delenv("ROCM_PATH", raising=False)
    assert main([str(tmp_path / "object.so")]) != 0
    message = capsys.readouterr().err
    assert "llvm-readobj" in message
    assert "PATH" in message
    assert "$ROCM_PATH/bin" in message
    assert "$ROCM_PATH/llvm/bin" in message
