#!/usr/bin/env python3
"""LDS (Local Data Share) & VGPR Object Checker for ROCm / AMDGPU code objects.

Inspects compiled RDNA 3 (gfx11xx) and RDNA 4 (gfx12xx) kernels in shared libraries (.so),
executables, code objects (.co) or object files (.o) using llvm-readobj's AMDGPU metadata notes.
Enforces the per-workgroup LDS limit of the code object's own target (64 KiB on gfx10/11/12) and
reports VGPRs, SGPRs, spills and scratch per kernel.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

MAX_LDS_BYTES = 65536  # 64 KiB per workgroup: the limit on every RDNA generation (gfx10, gfx11, gfx12)
LDS_LIMIT_BY_FAMILY = {"gfx10": 65536, "gfx11": 65536, "gfx12": 65536}


def lds_limit_for(target: str) -> int:
    """Per-workgroup LDS bytes for a target string such as 'amdgcn-amd-amdhsa--gfx1103'."""
    match = re.search(r"gfx(\d+)[0-9a-f]{2}", target or "")
    if match:
        return LDS_LIMIT_BY_FAMILY.get(f"gfx{match.group(1)}", MAX_LDS_BYTES)
    return MAX_LDS_BYTES


def find_readobj_tool() -> str | None:
    """Locate llvm-readobj on PATH or under the configured ROCm root."""
    which_bin = shutil.which("llvm-readobj")
    if which_bin:
        return which_bin
    rocm_path = os.environ.get("ROCM_PATH")
    if rocm_path:
        for directory in ("bin", "llvm/bin"):
            candidate = Path(rocm_path) / directory / "llvm-readobj"
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


def missing_readobj_message() -> str:
    return (
        "llvm-readobj not found: searched PATH and $ROCM_PATH/bin / $ROCM_PATH/llvm/bin (ROCM_PATH="
        + os.environ.get("ROCM_PATH", "unset")
        + ")"
    )


@dataclass
class KernelMetadata:
    symbol: str
    name: str
    target: str
    static_lds_bytes: int
    dynamic_lds_bytes: int
    total_lds_bytes: int
    vgpr_count: int
    passed: bool
    reason: str
    sgpr_count: int = 0
    vgpr_spill_count: int = 0
    sgpr_spill_count: int = 0
    private_segment_bytes: int = 0  # scratch per work-item; non-zero usually means spills or a stack


@dataclass
class ObjectReport:
    object_path: str
    target: str
    status: str  # "PASS", "FAIL", "ERROR"
    max_allowed_lds: int
    dynamic_lds_specified: int
    kernel_count: int
    error: str | None
    kernels: list[KernelMetadata]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_elf_section(file_bytes: bytes, section_name: str) -> tuple[int, int] | None:
    """Find offset and size of an ELF section."""
    if len(file_bytes) < 64 or file_bytes[:4] != b"\x7fELF":
        return None
    is_64 = file_bytes[4] == 2
    try:
        e_shoff = struct.unpack("<Q" if is_64 else "<I", file_bytes[40:48] if is_64 else file_bytes[32:36])[0]
        e_shentsize = struct.unpack("<H", file_bytes[58:60] if is_64 else file_bytes[46:48])[0]
        e_shnum = struct.unpack("<H", file_bytes[60:62] if is_64 else file_bytes[48:50])[0]
        e_shstrndx = struct.unpack("<H", file_bytes[62:64] if is_64 else file_bytes[50:52])[0]

        shstr_hdr = file_bytes[e_shoff + e_shstrndx * e_shentsize : e_shoff + (e_shstrndx + 1) * e_shentsize]
        shstr_offset = struct.unpack("<Q" if is_64 else "<I", shstr_hdr[24:32] if is_64 else shstr_hdr[16:20])[0]
        shstr_size = struct.unpack("<Q" if is_64 else "<I", shstr_hdr[32:40] if is_64 else shstr_hdr[20:24])[0]
        shstrtab = file_bytes[shstr_offset : shstr_offset + shstr_size]

        for i in range(e_shnum):
            hdr = file_bytes[e_shoff + i * e_shentsize : e_shoff + (i + 1) * e_shentsize]
            sh_name_idx = struct.unpack("<I", hdr[0:4])[0]
            name = shstrtab[sh_name_idx:].split(b"\x00", 1)[0].decode("latin1", errors="replace")
            if name == section_name:
                sh_offset = struct.unpack("<Q" if is_64 else "<I", hdr[24:32] if is_64 else hdr[16:20])[0]
                sh_size = struct.unpack("<Q" if is_64 else "<I", hdr[32:40] if is_64 else hdr[20:24])[0]
                return sh_offset, sh_size
    except struct.error:
        return None
    return None


_BUNDLE = b"__CLANG_OFFLOAD_BUNDLE__"
_COMPRESSED = b"CCOB"


def _zstd_frame(payload: bytes, size: int) -> bytes:
    """Use Linux libzstd with a bounded destination, without needing a Python package."""
    try:
        lib = ctypes.CDLL("libzstd.so.1")
        frame_size = lib.ZSTD_findFrameCompressedSize
        decompress = lib.ZSTD_decompress
    except (OSError, AttributeError) as exc:
        raise ValueError("compressed HIP bundle needs libzstd.so.1 with frame support") from exc
    frame_size.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    frame_size.restype = ctypes.c_size_t
    decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    decompress.restype = ctypes.c_size_t
    if frame_size(payload, len(payload)) != len(payload):
        raise ValueError("invalid or trailing zstd data in compressed HIP bundle")
    dst = ctypes.create_string_buffer(size)
    if decompress(dst, size, payload, len(payload)) != size:
        raise ValueError("failed to decompress zstd HIP bundle at its declared size")
    return dst.raw


def _unpack_bundle(data: bytes, pos: int) -> tuple[bytes, int]:
    # Clang Offload Bundler, "Compression and Decompression". Version 1 lacks
    # the total size needed to advance reliably through a linked HIP section.
    if len(data) - pos < 8:
        raise ValueError(f"truncated compressed HIP bundle at offset {pos}")
    version, method = struct.unpack_from("<HH", data, pos + 4)
    if version not in (2, 3):
        raise ValueError(f"unsupported compressed HIP bundle version {version}")
    fmt = struct.Struct("<II8s" if version == 2 else "<QQ8s")
    start = pos + 8 + fmt.size
    if start > len(data):
        raise ValueError(f"truncated compressed HIP bundle header at offset {pos}")
    total, size, checksum = fmt.unpack_from(data, pos + 8)
    end = pos + total
    if start >= end or end > len(data) or not 32 <= size <= 512 * 1024**2:
        raise ValueError("invalid compressed HIP bundle size or unpacked unit exceeds 512 MiB")
    payload = data[start:end]
    if method == 0:
        stream = zlib.decompressobj()
        try:
            raw = stream.decompress(payload, size + 1)
        except zlib.error as exc:
            raise ValueError("failed to decompress zlib HIP bundle") from exc
        if not stream.eof or stream.unused_data or len(raw) != size:
            raise ValueError("invalid zlib HIP bundle size or trailing data")
    elif method == 1:
        raw = _zstd_frame(payload, size)
    else:
        raise ValueError(f"unknown HIP bundle compression method {method}")
    if hashlib.md5(raw, usedforsecurity=False).digest()[:8] != checksum:
        raise ValueError("compressed HIP bundle checksum mismatch")
    return raw, end


def extract_device_code_objects(file_bytes: bytes) -> list[tuple[str, bytes]]:
    """Extract (triple, code_object_bytes) from a file (fatbin bundle or raw ELF)."""
    # 1. Check if the file is already a raw AMDGPU code object ELF
    if len(file_bytes) >= 20 and file_bytes[:4] == b"\x7fELF":
        # Check machine (e_machine at offset 18, uint16)
        machine = struct.unpack("<H", file_bytes[18:20])[0]
        if machine == 224:  # EM_AMDGPU
            return [("raw-amdgpu", file_bytes)]

    # 2. Look for .hip_fatbin section
    fatbin_info = find_elf_section(file_bytes, ".hip_fatbin")
    if not fatbin_info:
        # Check if the file itself starts with __CLANG_OFFLOAD_BUNDLE__
        if file_bytes.startswith((_BUNDLE, _COMPRESSED)):
            fatbin_bytes = file_bytes
        else:
            return []
    else:
        sec_offset, sec_size = fatbin_info
        if sec_offset + sec_size > len(file_bytes):
            raise ValueError("truncated .hip_fatbin section")
        fatbin_bytes = file_bytes[sec_offset : sec_offset + sec_size]

    return _bundle_objects(fatbin_bytes)


def _bundle_objects(fatbin_bytes: bytes, *, allow_compression: bool = True) -> list[tuple[str, bytes]]:
    # The linker concatenates independently aligned bundles, one per HIP translation
    # unit. Offsets are relative to that bundle's header, not to the ELF section.
    results: list[tuple[str, bytes]] = []
    pos = 0
    size = len(fatbin_bytes)
    while pos < size:
        if allow_compression and fatbin_bytes.startswith(_COMPRESSED, pos):
            raw, pos = _unpack_bundle(fatbin_bytes, pos)
            results.extend(_bundle_objects(raw, allow_compression=False))
            while pos < size and fatbin_bytes[pos] == 0:
                pos += 1
            continue
        if not fatbin_bytes.startswith(_BUNDLE, pos) or size - pos < 32:
            raise ValueError(f"invalid HIP bundle header at offset {pos}")
        count = struct.unpack_from("<Q", fatbin_bytes, pos + 24)[0]
        cursor = pos + 32
        entries = []
        for _ in range(count):
            if size - cursor < 24:
                raise ValueError(f"truncated HIP bundle descriptor at offset {cursor}")
            start, length, name_len = struct.unpack_from("<QQQ", fatbin_bytes, cursor)
            cursor += 24
            if name_len > size - cursor:
                raise ValueError(f"truncated HIP bundle target at offset {cursor}")
            triple = fatbin_bytes[cursor : cursor + name_len].decode("ascii", errors="replace")
            cursor += name_len
            if length:
                entries.append((triple, pos + start, pos + start + length))

        end = cursor
        for triple, first, last in entries:
            if first < cursor or last > size:
                raise ValueError(f"invalid HIP object range for {triple} at offset {pos}")
            if not triple.startswith("host-"):
                results.append((triple, fatbin_bytes[first:last]))
            end = max(end, last)

        # Only alignment padding may occur between bundles. Never search through
        # object payloads for magic or silently skip an unrecognized trailing unit.
        pos = end
        while pos < size and fatbin_bytes[pos] == 0:
            pos += 1
    return results


def parse_llvm_readobj_notes(readobj_output: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse YAML metadata output from llvm-readobj --notes."""
    # Find YAML start marker
    marker = "AMDGPU Metadata: ---"
    idx = readobj_output.find(marker)
    if idx == -1:
        # Try finding standard YAML marker
        idx = readobj_output.find("---")
        if idx == -1:
            raise ValueError("No AMDGPU metadata block found in object notes")

    yaml_text = readobj_output[idx:].split("...", 1)[0]
    yaml_text = yaml_text.removeprefix("AMDGPU Metadata: ")

    data = yaml.load(yaml_text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if not isinstance(data, dict):
        raise TypeError("Parsed metadata is not a valid mapping")

    target = data.get("amdhsa.target", "")
    kernels_data = data.get("amdhsa.kernels", [])
    if not kernels_data and ".kernels" in data:
        kernels_data = data[".kernels"]

    if not isinstance(target, str) or not isinstance(kernels_data, list):
        raise TypeError("Invalid AMDGPU target or kernel list")
    for kernel in kernels_data:
        if not isinstance(kernel, dict):
            raise TypeError("Invalid AMDGPU kernel entry")
        for field in (
            "group_segment_fixed_size",
            "vgpr_count",
            "sgpr_count",
            "vgpr_spill_count",
            "sgpr_spill_count",
            "private_segment_fixed_size",
        ):
            default = None if field == "group_segment_fixed_size" else 0
            value = kernel.get("." + field, kernel.get(field, default))
            if type(value) is not int or value < 0:
                raise ValueError(f"Missing or invalid kernel metadata field {field}")
    return target, kernels_data


def check_object(
    object_path: Path | str,
    dynamic_lds: int = 0,
    max_lds: int | None = None,
    readobj_bin: str | None = None,
) -> ObjectReport:
    """Inspect an object file and enforce LDS and metadata constraints.
    max_lds=None uses each code object's own target limit (lds_limit_for)."""
    explicit_limit = max_lds
    max_lds = MAX_LDS_BYTES if max_lds is None else max_lds
    path = Path(object_path)
    if type(dynamic_lds) is not int or dynamic_lds < 0 or type(max_lds) is not int or max_lds <= 0:
        return ObjectReport(
            object_path=str(path),
            target="unknown",
            status="ERROR",
            max_allowed_lds=max_lds,
            dynamic_lds_specified=dynamic_lds,
            kernel_count=0,
            error="Expected a nonnegative dynamic LDS amount and a positive limit",
            kernels=[],
        )
    if not path.is_file():
        return ObjectReport(
            object_path=str(path),
            target="unknown",
            status="ERROR",
            max_allowed_lds=max_lds,
            dynamic_lds_specified=dynamic_lds,
            kernel_count=0,
            error=f"File not found: {path}",
            kernels=[],
        )

    try:
        raw_bytes = path.read_bytes()
    except OSError as e:
        return ObjectReport(
            object_path=str(path),
            target="unknown",
            status="ERROR",
            max_allowed_lds=max_lds,
            dynamic_lds_specified=dynamic_lds,
            kernel_count=0,
            error=f"Could not read file: {e}",
            kernels=[],
        )

    if not raw_bytes.startswith((b"\x7fELF", _BUNDLE, _COMPRESSED)):
        return ObjectReport(
            object_path=str(path),
            target="unknown",
            status="ERROR",
            max_allowed_lds=max_lds,
            dynamic_lds_specified=dynamic_lds,
            kernel_count=0,
            error="File is not a valid ELF binary or offload bundle (unreadable metadata)",
            kernels=[],
        )

    try:
        code_objects = extract_device_code_objects(raw_bytes)
    except ValueError as exc:
        return ObjectReport(
            object_path=str(path),
            target="unknown",
            status="ERROR",
            max_allowed_lds=max_lds,
            dynamic_lds_specified=dynamic_lds,
            kernel_count=0,
            error=str(exc),
            kernels=[],
        )
    if not code_objects:
        # File is an ELF (e.g. host x86 binary) with no AMDGPU device bundles
        return ObjectReport(
            object_path=str(path),
            target="non-amdgpu",
            status="ERROR",
            max_allowed_lds=max_lds,
            dynamic_lds_specified=dynamic_lds,
            kernel_count=0,
            error="No AMDGPU code object or .hip_fatbin bundle found in ELF (non-RDNA/host object)",
            kernels=[],
        )

    readobj = readobj_bin or find_readobj_tool()
    if not readobj:
        return ObjectReport(
            object_path=str(path),
            target="unknown",
            status="ERROR",
            max_allowed_lds=max_lds,
            dynamic_lds_specified=dynamic_lds,
            kernel_count=0,
            error=missing_readobj_message(),
            kernels=[],
        )

    all_kernels: list[KernelMetadata] = []
    overall_target = ""
    had_error = False
    error_msg = None

    for triple, co_data in code_objects:
        with tempfile.NamedTemporaryFile(suffix=".co") as tf:
            tf.write(co_data)
            tf.flush()
            res = subprocess.run([readobj, "--notes", tf.name], capture_output=True, text=True, check=False)
            if res.returncode != 0:
                had_error = True
                error_msg = f"llvm-readobj failed on code object ({triple}): {res.stderr.strip()}"
                continue

            try:
                target, kernels_data = parse_llvm_readobj_notes(res.stdout)
                overall_target = target or triple
            except (ValueError, TypeError, yaml.YAMLError) as e:
                had_error = True
                error_msg = f"Failed to parse AMDHSA metadata for ({triple}): {e}"
                continue

            limit = explicit_limit if explicit_limit is not None else lds_limit_for(overall_target)
            max_lds = limit
            for k in kernels_data:
                sym = k.get(".symbol") or k.get("symbol") or k.get(".name") or "unknown"
                name = k.get(".name") or k.get("name") or sym
                static_lds = int(k.get(".group_segment_fixed_size") or k.get("group_segment_fixed_size") or 0)
                vgpr = int(k.get(".vgpr_count") or k.get("vgpr_count") or 0)
                total_lds = static_lds + dynamic_lds

                if total_lds > limit:
                    passed = False
                    reason = (
                        f"LDS violation: {total_lds} bytes exceeds the {limit // 1024} KiB "
                        f"per-workgroup limit of {overall_target} ({limit} bytes)"
                    )
                else:
                    passed = True
                    reason = "OK"

                all_kernels.append(
                    KernelMetadata(
                        symbol=sym,
                        name=name,
                        target=overall_target,
                        static_lds_bytes=static_lds,
                        dynamic_lds_bytes=dynamic_lds,
                        total_lds_bytes=total_lds,
                        vgpr_count=vgpr,
                        passed=passed,
                        reason=reason,
                        sgpr_count=int(k.get(".sgpr_count") or 0),
                        vgpr_spill_count=int(k.get(".vgpr_spill_count") or 0),
                        sgpr_spill_count=int(k.get(".sgpr_spill_count") or 0),
                        private_segment_bytes=int(k.get(".private_segment_fixed_size") or 0),
                    )
                )

    if had_error or not all_kernels:
        return ObjectReport(
            object_path=str(path),
            target=overall_target or "unknown",
            status="ERROR",
            max_allowed_lds=max_lds,
            dynamic_lds_specified=dynamic_lds,
            kernel_count=len(all_kernels),
            error=error_msg or "No kernels found in AMDHSA metadata",
            kernels=all_kernels,
        )

    # Determine overall status
    any_failed = any(not km.passed for km in all_kernels)
    status = "FAIL" if any_failed else "PASS"

    return ObjectReport(
        object_path=str(path),
        target=overall_target,
        status=status,
        max_allowed_lds=max_lds,
        dynamic_lds_specified=dynamic_lds,
        kernel_count=len(all_kernels),
        error=None,
        kernels=all_kernels,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpu-lab lds",
        description="Enforce the per-workgroup LDS limit and report VGPRs, SGPRs and "
        "spills of RDNA 3 / RDNA 4 kernels in ROCm objects"
    )
    parser.add_argument("object_path", help="Path to .so, .co, or .o file")
    parser.add_argument("--dynamic-lds", type=int, default=0, help="Dynamic LDS allocation in bytes")
    parser.add_argument(
        "--max-lds",
        type=int,
        default=None,
        help="Override the LDS limit in bytes (default: the target's own, 65536 on gfx10/11/12)",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    args = parser.parse_args(argv)
    readobj = find_readobj_tool()
    if not readobj:
        print(missing_readobj_message(), file=sys.stderr)
        return 2
    report = check_object(args.object_path, dynamic_lds=args.dynamic_lds, max_lds=args.max_lds, readobj_bin=readobj)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"Object: {report.object_path}")
        print(f"Target: {report.target}")
        print(f"Status: {report.status}")
        print(f"Dynamic LDS: {report.dynamic_lds_specified} bytes | Max LDS Limit: {report.max_allowed_lds} bytes")
        print(f"Kernels Found: {report.kernel_count}")
        if report.error:
            print(f"Error: {report.error}")
        print("-" * 80)
        for k in report.kernels:
            print(f"Kernel: {k.name}")
            print(f"  Symbol: {k.symbol}")
            print(
                f"  Static LDS: {k.static_lds_bytes} B | Dynamic: {k.dynamic_lds_bytes} B | Total: {k.total_lds_bytes} B"
            )
            print(
                f"  VGPRs: {k.vgpr_count} | SGPRs: {k.sgpr_count} | Spills: {k.vgpr_spill_count} VGPR, "
                f"{k.sgpr_spill_count} SGPR | Scratch: {k.private_segment_bytes} B"
            )
            print(f"  Result: {'PASS' if k.passed else 'FAIL'} ({k.reason})")

    if report.status == "PASS":
        return 0
    elif report.status == "FAIL":
        return 1
    else:
        return 2


if __name__ == "__main__":
    sys.exit(main())
