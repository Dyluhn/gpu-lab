"""ATT command construction requires an explicit kernel filter and portable paths."""
from pathlib import Path

import pytest

from gpu_lab.trace.att_helper import build_att_capture_command, load_trace_decoder


def test_omitting_kernel_filter_is_refused():
    with pytest.raises(TypeError, match="kernel_regex"):
        build_att_capture_command(command=["engine"], out_dir="reports")


@pytest.mark.parametrize("kernel_filter", ["", " "])
def test_empty_kernel_filter_is_refused(kernel_filter):
    with pytest.raises(ValueError, match="kernel_regex filter"):
        build_att_capture_command(command=["engine"], out_dir="reports", kernel_regex=kernel_filter)


def test_att_command_wraps_explicit_command_and_filter(tmp_path):
    decoder = tmp_path / "libdecoder.so"
    decoder.touch()
    command = ["engine", "--model", "model path"]
    result = build_att_capture_command(command, str(tmp_path), "gemm.*", decoder_lib_path=decoder)
    assert Path(result[0]).name == "gpu-guard"
    assert result[1:5] == ["run", "--", "rocprofv3", "--att"]
    assert result[result.index("--kernel-include-regex") + 1] == "gemm.*"
    assert result[-len(command):] == command


def test_decoder_path_is_required(monkeypatch):
    monkeypatch.delenv("GPU_LAB_TRACE_DECODER_LIB", raising=False)
    with pytest.raises(ValueError, match="GPU_LAB_TRACE_DECODER_LIB"):
        load_trace_decoder()


def test_missing_decoder_library_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="rocprof-trace-decoder"):
        load_trace_decoder(tmp_path / "missing.so")
