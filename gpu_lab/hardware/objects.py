"""Check vendor output metadata independently of the requested compiler flags."""

from __future__ import annotations

import re
import struct

import yaml


def require(condition, message):
    if not condition:
        raise ValueError(message)


def elf(raw, machine):
    require(len(raw) >= 64 and raw[:6] == b"\x7fELF\x02\x01", "expected a 64-bit little-endian ELF")
    require(int.from_bytes(raw[18:20], "little") == machine, "ELF machine disagrees with backend")


def sections(raw):
    """Locate IntelGT notes and kernel metadata in a little-endian ELF64 object."""
    offset = struct.unpack_from("<Q", raw, 40)[0]
    stride, count, names = struct.unpack_from("<HHH", raw, 58)
    require(stride == 64 and names < count and offset + count * stride <= len(raw), "invalid section table")

    def section(index):
        start, size = struct.unpack_from("<QQ", raw, offset + index * stride + 24)
        require(start + size <= len(raw), "truncated ELF section")
        return raw[start : start + size]

    strings = section(names)
    result = {}
    for index in range(count):
        pos = struct.unpack_from("<I", raw, offset + index * stride)[0]
        end = strings.find(b"\x00", pos)
        require(end != -1, "invalid ELF section name")
        name = strings[pos:end].decode("ascii")
        if name in (".note.intelgt.compat", ".ze_info") or name.startswith(".text."):
            require(name not in result, "ambiguous ELF section")
            result[name] = section(index)
    return result


def intel_ip(notes):
    offset = 0
    versions = []
    while offset < len(notes):
        require(offset + 12 <= len(notes), "truncated IntelGT note")
        name_size, size, kind = struct.unpack_from("<III", notes, offset)
        offset += 12
        name = notes[offset : offset + name_size]
        offset += (name_size + 3) & ~3
        require(offset + size <= len(notes), "invalid IntelGT note")
        if name == b"IntelGT\x00" and kind == 6 and size == 4:
            versions.append(struct.unpack_from("<I", notes, offset)[0])
        offset += (size + 3) & ~3
    require(len(versions) == 1, "expected one IntelGT product configuration")
    value = versions[0]
    return f"{value >> 22}.{(value >> 14) & 0xFF}.{value & 0x3FFF}"


def intel(raw, spv, ids, validation, name, block):
    elf(raw, 205)
    require(spv[:4] == b"\x03\x02\x23\x07", "missing SPIR-V module")
    require(
        "Binary is VALID" in validation and f"Kernel #0 named {name}:" in validation,
        "ocloc did not validate the expected kernel",
    )
    data = sections(raw)
    require(data.get(f".text.{name}"), "missing Intel kernel instructions")
    ip = intel_ip(data.get(".note.intelgt.compat", b""))
    require(ip in ids.split(), f"unexpected Intel product configuration {ip}")
    meta = yaml.safe_load(data[".ze_info"].rstrip(b"\x00"))
    kernels = meta["kernels"]
    require(len(kernels) == 1 and kernels[0]["name"] == name, "unexpected Intel kernel metadata")
    require(
        kernels[0]["execution_env"]["required_work_group_size"] == [block, 1, 1], "wrong Intel group size"
    )
    return ip


def nvidia(raw, header, usage, target, name, block):
    elf(raw, 190)
    require(re.search(rf"\bsm={target[3:]},", header.strip().splitlines()[0]), "wrong CUDA target")
    require(re.findall(r"\bFunction\s+(\S+):", usage) == [name], "wrong CUDA kernel")
    bounds = re.findall(r"EIATTR_MAX_THREADS\s+Format:\s+\S+\s+Value:\s+(0x\w+)\s+(0x\w+)\s+(0x\w+)", header)
    require(len(bounds) == 1 and [int(x, 16) for x in bounds[0]] == [block, 1, 1], "wrong CUDA launch bounds")


def amd(raw, notes, target, name, block):
    elf(raw, 224)
    match = re.search(r"AMDGPU Metadata:\s*(---.*?\n\.\.\.)", notes, re.DOTALL)
    require(match, "missing AMDGPU metadata")
    meta = yaml.safe_load(match.group(1))
    require(meta["amdhsa.target"].split(":")[0].endswith("-" + target), "wrong AMDGPU target")
    kernels = meta["amdhsa.kernels"]
    require(len(kernels) == 1 and kernels[0][".name"] == name, "wrong AMDGPU kernel")
    require(kernels[0][".reqd_workgroup_size"] == [block, 1, 1], "wrong AMDGPU group size")
