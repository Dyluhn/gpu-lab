"""Compile one CUDA source file to native code without loading the CUDA driver."""

from __future__ import annotations

import ctypes as c
import os
import sys
from pathlib import Path


def library():
    for name in (
        [os.environ["NVRTC_LIBRARY"]]
        if "NVRTC_LIBRARY" in os.environ
        else ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"]
    ):
        try:
            return c.CDLL(name)
        except OSError:
            continue
    raise ValueError("NVRTC missing. Set NVRTC_LIBRARY or add the CUDA compiler libraries to LD_LIBRARY_PATH")


def build(source, target, block, output):
    lib = library()
    lib.nvrtcGetErrorString.restype = c.c_char_p

    def check(rc):
        if rc:
            raise ValueError(lib.nvrtcGetErrorString(rc).decode(errors="replace"))

    program = c.c_void_p()
    code = Path(source).read_bytes()
    if b"\x00" in code:
        raise ValueError("embedded NUL in CUDA source")
    check(lib.nvrtcCreateProgram(c.byref(program), code, b"kernel.cu", 0, None, None))
    try:
        flags = (c.c_char_p * 2)(f"--gpu-architecture={target}".encode(), f"-DBLOCK_SIZE={block}".encode())
        status = lib.nvrtcCompileProgram(program, len(flags), flags)
        length = c.c_size_t()
        check(lib.nvrtcGetProgramLogSize(program, c.byref(length)))
        log = c.create_string_buffer(length.value)
        check(lib.nvrtcGetProgramLog(program, log))
        if log.value:
            print(log.value.decode(errors="replace"))
        check(status)
        check(lib.nvrtcGetCUBINSize(program, c.byref(length)))
        cubin = c.create_string_buffer(length.value)
        check(lib.nvrtcGetCUBIN(program, cubin))
        Path(output).write_bytes(cubin.raw)
    finally:
        check(lib.nvrtcDestroyProgram(c.byref(program)))


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--version"]:
            major, minor = c.c_int(), c.c_int()
            if library().nvrtcVersion(c.byref(major), c.byref(minor)):
                raise ValueError("NVRTC version query failed")
            print(f"{major.value}.{minor.value}")
        else:
            build(*sys.argv[1:])
    except (OSError, AttributeError, ValueError) as exc:
        sys.exit(str(exc))
