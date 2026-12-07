#!/usr/bin/env python3
"""Build guarded ATT commands with an explicit kernel filter and decoder library.

Set GPU_LAB_TRACE_DECODER_LIB or pass decoder_lib_path/lib_path explicitly.
"""
import ctypes
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


def decoder_path(lib_path: Optional[Path] = None) -> Path:
    value = lib_path or os.environ.get("GPU_LAB_TRACE_DECODER_LIB")
    if not value:
        raise ValueError("decoder library requires lib_path or GPU_LAB_TRACE_DECODER_LIB")
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"rocprof-trace-decoder library not found: {path}")
    return path


def load_trace_decoder(lib_path: Optional[Path] = None) -> ctypes.CDLL:
    """Load the configured decoder and bind its CPU introspection APIs."""
    lib = ctypes.CDLL(str(decoder_path(lib_path)))
    lib.rocprof_trace_decoder_get_info_string.argtypes = [ctypes.c_uint32]
    lib.rocprof_trace_decoder_get_info_string.restype = ctypes.c_char_p
    lib.rocprof_trace_decoder_get_status_string.argtypes = [ctypes.c_uint32]
    lib.rocprof_trace_decoder_get_status_string.restype = ctypes.c_char_p
    return lib


def get_decoder_metadata(lib: Optional[ctypes.CDLL] = None) -> Dict[str, Any]:
    """Retrieve decoder info and status strings without initializing a GPU."""
    if lib is None:
        lib = load_trace_decoder()
    return {
        "library_path": str(lib._name),
        "info_strings": {i: s.decode() for i in range(5) if (s := lib.rocprof_trace_decoder_get_info_string(i))},
        "status_strings": {i: s.decode() for i in range(6) if (s := lib.rocprof_trace_decoder_get_status_string(i))},
    }


def build_att_capture_command(
    command: List[str],
    out_dir: str,
    kernel_regex: str,
    target_cu: int = 1,
    buffer_size: str = "384MB",
    decoder_lib_path: Optional[Path] = None,
    gpu_guard_path: Optional[Path] = None,
) -> List[str]:
    """Construct a guarded rocprofv3 ATT command; refuse empty filters."""
    if not kernel_regex or not kernel_regex.strip():
        raise ValueError("kernel_regex filter is required")
    if not command:
        raise ValueError("command is required")
    lib_p = decoder_path(decoder_lib_path)
    guard = gpu_guard_path or Path(__file__).resolve().parent.parent / "bin" / "gpu-guard"
    return [str(guard), "run", "--", "rocprofv3", "--att", "--att-library-path", str(lib_p.parent),
            "--att-target-cu", str(target_cu), "--att-simd-select", "0xF", "--att-buffer-size", buffer_size,
            "--att-shader-engine-mask", "0x1", "--kernel-include-regex", kernel_regex,
            "-d", out_dir, "-o", "att_trace", "--", *command]
