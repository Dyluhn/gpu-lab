"""Coverage of HIP libraries built by linking more than one translation unit."""

import hashlib
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import pytest

pytest.importorskip("yaml")
from gpu_lab.safety.lds_check import (
    check_object,
    extract_device_code_objects,
    find_readobj_tool,
    parse_llvm_readobj_notes,
)

MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
TRIPLE = b"hipv4-amdgcn-amd-amdhsa--gfx1201"


def bundle(*objects):
    # Include the zero-sized host entry emitted by hipcc.
    index = [(b"host-x86_64", b"")] + [(TRIPLE, data) for data in objects]
    pos = 32 + sum(24 + len(name) for name, _ in index)
    header = MAGIC + struct.pack("<Q", len(index))
    for name, data in index:
        header += struct.pack("<QQQ", pos, len(data), len(name)) + name
        pos += len(data)
    return header + b"".join(objects)


def compressed(raw, version=3, method=0, size=None):
    payload = zlib.compress(raw)
    fields = struct.Struct("<4sHHII8s" if version == 2 else "<4sHHQQ8s")
    checksum = hashlib.md5(raw, usedforsecurity=False).digest()[:8]
    return (
        fields.pack(
            b"CCOB",
            version,
            method,
            fields.size + len(payload),
            size or len(raw),
            checksum,
        )
        + payload
    )


def test_mixed_compression_and_alignment(tmp_path, monkeypatch):
    fake_notes(monkeypatch)
    data = compressed(bundle(b"1024"), 2) + bytes(32) + bundle(b"2048") + bytes(7) + compressed(bundle(b"65536"))
    obj = tmp_path / "mixed.bin"
    obj.write_bytes(data)
    report = check_object(obj, readobj_bin="llvm-readobj", max_lds=60000)
    assert report.status == "FAIL"
    assert [k.static_lds_bytes for k in report.kernels] == [1024, 2048, 65536]


def test_corrupt_compressed_units_cannot_pass(tmp_path, monkeypatch):
    fake_notes(monkeypatch)
    data = bytearray(compressed(bundle(b"1024")))
    data[24] ^= 1
    bad = (
        b"CCOB",
        data[:20],
        data,
        data[:-1],
        compressed(bundle(b"1"), version=1),
        compressed(bundle(b"1"), method=3),
        compressed(bundle(b"1"), size=40),
        compressed(bundle(b"1"), size=1024**3),
        compressed(compressed(bundle(b"1"))),
        compressed(bundle(b"1")) + b"junk",
    )
    for item in bad:
        path = tmp_path / "corrupt.bin"
        path.write_bytes(bundle(b"1024") + item)
        report = check_object(path, readobj_bin="llvm-readobj")
        assert report.status == "ERROR" and report.kernel_count == 0


@pytest.mark.parametrize("padding", [0, 13, 4095])
def test_following_bundles_and_padding(padding):
    first = b"embedded " + MAGIC
    data = bundle(first, b"other") + bytes(padding) + bundle(b"last") + bytes(11)
    assert [payload for _, payload in extract_device_code_objects(data)] == [
        first,
        b"other",
        b"last",
    ]


def fake_notes(monkeypatch):
    def run(args, **kwargs):
        raw = Path(args[-1]).read_bytes()
        if raw == b"unreadable":
            return subprocess.CompletedProcess(args, 1, "", "cannot inspect")
        notes = (
            "---\namdhsa.target: amdgcn-amd-amdhsa--gfx1201\namdhsa.kernels:\n"
            f"  - .name: tile{int(raw)}\n    .group_segment_fixed_size: {int(raw)}\n...\n"
        )
        return subprocess.CompletedProcess(args, 0, notes, "")

    monkeypatch.setattr(subprocess, "run", run)


@pytest.mark.parametrize("meta", ["{}", "{.group_segment_fixed_size: -1}", "{.group_segment_fixed_size: 1.5}"])
def test_unknown_lds_is_not_zero(meta):
    with pytest.raises(ValueError, match="group_segment_fixed_size"):
        parse_llvm_readobj_notes(f"---\namdhsa.kernels: [{meta}]\n...")


def test_negative_allowance_cannot_hide_a_violation(tmp_path, monkeypatch):
    fake_notes(monkeypatch)
    obj = tmp_path / "oversize.bin"
    obj.write_bytes(bundle(b"65537"))
    assert check_object(obj, dynamic_lds=-1, readobj_bin="llvm-readobj").status == "ERROR"


def test_override_catches_second_bundle(tmp_path, monkeypatch):
    fake_notes(monkeypatch)
    obj = tmp_path / "two.bin"
    obj.write_bytes(bundle(b"1024") + bytes(16) + bundle(b"65536"))
    assert check_object(obj, readobj_bin="llvm-readobj").status == "PASS"
    report = check_object(obj, max_lds=60000, readobj_bin="llvm-readobj")
    assert report.status == "FAIL"
    assert [k.passed for k in report.kernels] == [True, False]


@pytest.mark.parametrize(
    "data",
    [
        bundle(b"1024", b"unreadable"),
        bundle(b"1024") + bundle(b"unreadable"),
        bundle(b"1024") + bundle(b"65536")[:-1],
        bundle(b"1024") + MAGIC,
        bundle(b"1024") + b"unexpected",
    ],
    ids=[
        "one-bad-object",
        "one-bad-bundle",
        "truncated",
        "short-header",
        "trailing-data",
    ],
)
def test_partial_inspection_cannot_pass(tmp_path, monkeypatch, data):
    fake_notes(monkeypatch)
    obj = tmp_path / "partial.bin"
    obj.write_bytes(data)
    report = check_object(obj, readobj_bin="llvm-readobj")
    assert report.status == "ERROR" and report.error


@pytest.mark.slow
@pytest.mark.parametrize("compress", [False, True])
def test_linked_hip_units(tmp_path, compress):
    hipcc = shutil.which("hipcc")
    if not hipcc or not find_readobj_tool():
        pytest.skip("hipcc or llvm-readobj not found")
    sources = []
    for name, size in (("first", 256), ("second", 10240)):
        path = tmp_path / f"{name}.hip"
        path.write_text(f"""
#include <hip/hip_runtime.h>
__global__ void {name}(float* out) {{
    __shared__ float lds[{size}];
    lds[threadIdx.x] = (float)threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = lds[(threadIdx.x + 1) % {size}];
}}
""")
        sources.append(str(path))
    binary = tmp_path / "two.so"
    flags = ["--offload-compress"] if compress else []
    subprocess.run(
        [
            hipcc,
            "-O2",
            "--offload-arch=gfx1201",
            *flags,
            "-shared",
            "-fPIC",
            *sources,
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
    )
    if compress:
        assert b"CCOB" in binary.read_bytes()
    report = check_object(binary, max_lds=32768)
    assert report.status == "FAIL"
    assert sorted(k.static_lds_bytes for k in report.kernels) == [1024, 40960]
