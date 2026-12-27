"""Opt-in reuse for dispatch edits, with proof from both compiler passes."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from gpu_lab.feedback.session import digest
from gpu_lab.safety.lds_check import find_elf_section


def ir_key(ir: bytes):
    """Hash textual device IR, excluding only source offsets for inline asm diagnostics.

    Keep all instructions, globals, attributes and other metadata. Drop a source
    location only when *every* reference to its numeric node is an inline-asm
    srcloc attachment. An offset can move after an unrelated host edit.
    """
    if b'target triple = "amdgcn-amd-amdhsa"' not in ir or b"amdgpu_kernel" not in ir:
        raise ValueError("compiler did not emit AMDGPU kernel IR")
    ids = Counter(re.findall(rb"^[^;\n]*?\b(?:call|invoke)\b[^\n]*?\basm\b[^\n]*?!srcloc !(\d+)\b", ir, re.MULTILINE))
    references = Counter(re.findall(rb"!(\d+)\b", ir))

    def normalize(m):
        n = m[1]
        if n in ids and ids[n] == references[n] - 1:
            return b"!" + n + b" = !{asm source locations}"
        return m[0]

    stripped = re.sub(rb"^!(\d+) = !\{i64 \d+(?:, i64 \d+)*\}$", normalize, ir, flags=re.MULTILINE)
    return hashlib.sha256(stripped).hexdigest()


def dependencies(build, original, obj, env):
    res = subprocess.run(
        ["ninja", "-C", str(build), "-t", "deps", str(obj.relative_to(build))],
        env=env,
        timeout=30,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = res.stdout.strip().splitlines()
    if res.returncode or not lines or not lines[0].endswith("(VALID)"):
        raise ValueError("need a valid Ninja dependency record to reuse device code")
    paths = [build / s.strip() for s in lines[1:]]
    if original not in paths or f"#deps {len(paths)}," not in lines[0]:
        raise ValueError("incomplete Ninja dependency record")
    stamp = obj.stat().st_mtime_ns
    if any(not p.is_file() or p.stat().st_mtime_ns > stamp for p in paths):
        raise ValueError("a dependency is missing or newer than the HIP object. Rebuild from source")
    return [(p, p.stat().st_mtime_ns, p.stat().st_ctime_ns, p.stat().st_size) for p in [obj, *paths]]


def fatbin(obj):
    buf = obj.read_bytes()
    section = find_elf_section(buf, ".hip_fatbin")
    if not section or not section[1] or sum(section) > len(buf):
        raise ValueError("missing or invalid .hip_fatbin")
    start, size = section
    return buf[start : start + size]


def reuse(build, original, obj, out, cmds, execute, env):
    """One target, unchanged device IR, and an independently reproduced baseline object."""
    compile_cmd = cmds["compile"]
    if len([s for s in compile_cmd if s.startswith("--offload-arch=")]) != 1:
        raise ValueError("device reuse requires a single explicit target")
    source = Path(compile_cmd[compile_cmd.index("-c") + 1])
    snapshot = dependencies(build, original, obj, env)

    def step(label, src, output, flags):
        cmd = [*compile_cmd, *flags]
        cmd[cmd.index("-c") + 1] = str(src)
        cmd[cmd.index("-o") + 1] = str(output)
        cmds[label] = cmd
        execute(label)

    with TemporaryDirectory(dir=out) as work:
        root = Path(work)
        # The same source name, flags and output path on both sides prevent
        # compiler-generated identifiers from turning a match into a miss.
        keys = []
        for label, path in (("original-ir", original), ("edited-ir", source)):
            same = root / source.name
            shutil.copyfile(path, same)
            ir = root / "device.ll"
            step(label, same, ir, ["--offload-device-only", "-S", "-emit-llvm", "-Xclang", "-disable-llvm-passes"])
            keys.append(ir_key(ir.read_bytes()))
            ir.unlink()
        if keys[0] != keys[1]:
            raise ValueError("device IR changed. Run a full build without --reuse-device")
        bundle = root / "device.hipfb"
        bundle.write_bytes(fatbin(obj))
        flags = ["--offload-host-only", "-Xclang", "-fcuda-include-gpubinary", "-Xclang", str(bundle)]
        verify = root / "verify.o"
        step("verify-host", original, verify, flags)
        if digest(verify) != digest(obj):
            raise ValueError("host compilation did not reproduce the original object, refusing reuse")
        edited = Path(compile_cmd[compile_cmd.index("-o") + 1])
        step("compile-host", source, edited, flags)
        if fatbin(edited) != bundle.read_bytes() or dependencies(build, original, obj, env) != snapshot:
            raise ValueError("device code or a dependency changed while building")
        return {
            "device_ir_sha256": keys[0],
            "device_binary_sha256": digest(bundle),
            "verified_original_object_sha256": digest(obj),
            "checked_dependencies": len(snapshot) - 1,
        }
