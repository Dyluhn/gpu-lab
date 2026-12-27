"""Incremental rebuild of one HIP file from an existing trusted Radiance Ninja build.

Read Ninja's recipes without executing its graph. Pin the original object set by
relinking it and demanding the same baseline bytes. All outputs go in a fresh
directory. Refuse unknown layouts instead of trying a build in the original tree.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from gpu_lab.feedback.session import digest, file_record, save
from gpu_lab.safety.lds_check import check_object


def replace_arg(cmd: list[str], flag: str, value: Path):
    if cmd.count(flag) != 1 or cmd[-1] == flag:
        raise ValueError(f"expected exactly one {flag} in Ninja recipe")
    old = cmd[cmd.index(flag) + 1]
    cmd[cmd.index(flag) + 1] = str(value)
    return old


def recipes(text: str, build: Path, library: str, edit: Path, out: Path):
    """Support the direct CMake HIP compile and link rules, not arbitrary shell scripts."""
    target = f"radiance_home/kernels/{library}.so"
    source = out / "source" / edit.name
    candidates, links = [], []
    for line in text.splitlines():
        if edit.name not in line and target not in line:
            continue
        words = shlex.split(line)
        if words[:2] == [":", "&&"] and words[-2:] == ["&&", ":"]:
            words = words[2:-2]
        if "-c" in words and "-o" in words and Path(words[words.index("-c") + 1]).name == edit.name:
            candidates.append(words)
        elif "-o" in words and words[words.index("-o") + 1] == target:
            links.append(words)
    if len(candidates) != 1 or len(links) != 1:
        raise ValueError(f"expected one HIP compile for {edit.name} and a link for {target}")
    compile_cmd, link = candidates[0], links[0]
    for cmd in (compile_cmd, link):
        if Path(cmd[0]).name not in ("clang++", "amdclang++") or any(
            token in {"&&", "|", ";", ">", ">>", "<", "||"} or token.startswith("@") for token in cmd
        ):
            raise ValueError("need a direct Clang HIP recipe, no shell actions or response files")
    targets = [[s for s in cmd if s.startswith("--offload-arch=")] for cmd in (compile_cmd, link)]
    if (
        not targets[0]
        or targets[0] != targets[1]
        or any(not re.fullmatch(r"--offload-arch=gfx[a-f0-9]+", t) for t in targets[0])
    ):
        raise ValueError("the build must explicitly specify matching GPU targets")
    obj = out / (edit.name + ".o")
    original = (build / replace_arg(compile_cmd, "-c", source)).resolve()
    old = replace_arg(compile_cmd, "-o", obj)
    replace_arg(compile_cmd, "-MT", obj)
    replace_arg(compile_cmd, "-MF", out / "compile.d")
    # Preserve the original source name in __FILE__ and debug information. If
    # Clang bakes a per-run directory into the object, even the link order of
    # unrelated strings and the library build ID can vary between identical edits.
    compile_cmd.extend(["-iquote", str(original.parent), f"-ffile-prefix-map={source.parent}={original.parent}"])
    if link.count(old) != 1 or "-shared" not in link or "--hip-link" not in link:
        raise ValueError("the old object must occur exactly once in the shared library HIP link")
    for i, token in enumerate(link):
        if token.startswith("--dependency-file="):
            link[i] = "--dependency-file=" + str(out / "link.d")
        elif token.endswith((".o", ".a")):
            link[i] = str(build / token)
    original_obj = build / old
    replace_arg(link, "-o", out / "baseline.so")
    changed = list(link)
    changed[changed.index(str(original_obj))] = str(obj)
    replace_arg(changed, "-o", out / (library + ".so"))
    return {"compile": compile_cmd, "verify": link, "link": changed}, original, original_obj


def static_check(obj: Path, out: Path, name: str):
    report = check_object(obj)
    save(out / (name + ".json"), report.to_dict())
    if report.status != "PASS":
        why = report.error or next(k.reason for k in report.kernels if not k.passed)
        raise ValueError(f"{obj.name}: {why}")
    return {
        "kernels": report.kernel_count,
        "targets": sorted({k.target for k in report.kernels}),
        "max_lds_bytes": max(k.total_lds_bytes for k in report.kernels),
        "max_vgpr": max(k.vgpr_count for k in report.kernels),
        "max_scratch_bytes": max(k.private_segment_bytes for k in report.kernels),
        "spilled": sum(bool(k.vgpr_spill_count or k.sgpr_spill_count) for k in report.kernels),
    }


def link_inputs(command):
    """An object changing between the two link steps invalidates the paired build."""
    stamps = {}
    for arg in command:
        if not arg.endswith((".o", ".a")):
            continue
        path = Path(arg).resolve(strict=True)
        st = path.stat()
        stamps[arg] = (str(path), st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns)
    if not stamps:
        raise ValueError("missing baseline object list")
    return stamps


def build_library(args):
    started = time.monotonic()
    library = args.library
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", library) or library == "libref":
        raise ValueError("specify a device library name without .so")
    build, edit, out = args.build.resolve(strict=True), args.edit.resolve(strict=True), args.out.resolve()
    if not edit.is_file() or edit.suffix != ".hip":
        raise ValueError("--edit must be a single .hip file with the same name as the source")
    if args.out.is_symlink() or out.exists() or out.is_relative_to(build):
        raise ValueError("choose a new output directory outside the original build")
    baseline = file_record(build / "radiance_home" / "kernels" / (library + ".so"))
    env = dict(os.environ, ROCR_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
    listing = subprocess.run(
        ["ninja", "-C", str(build), "-t", "commands", library + ".so"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    if listing.returncode:
        raise ValueError("could not read Ninja build commands: " + listing.stderr.strip()[:500])
    cmds, original, obj = recipes(listing.stdout, build, library, edit, out)
    expected = getattr(args, "expected_arch", None)
    if expected and f"--offload-arch={expected}" not in cmds["compile"]:
        raise ValueError(f"the Ninja recipe is missing the requested device target {expected}")
    info = {
        "schema": 1,
        "action": "radiance-build",
        "baseline": baseline,
        "edit": file_record(edit),
        "source": file_record(original),
        "commands": cmds,
        "output": str(out),
    }
    if args.dry_run:
        return dict(info, verdict="planned")
    out.mkdir(mode=0o700, parents=True)
    (out / "source").mkdir()
    shutil.copyfile(edit, out / "source" / edit.name)
    save(out / "build.json", info)
    steps = {}

    def execute(step):
        start = time.monotonic()
        log = out / (step + ".log")
        with log.open("wb") as stream:
            result = subprocess.run(
                cmds[step], cwd=out, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=180, check=False
            )
        steps[step] = round(time.monotonic() - start, 4)
        if result.returncode:
            lines = log.read_text(errors="replace").splitlines()
            first = next((line for line in lines if "error:" in line), "compiler returned a nonzero status")
            raise ValueError(f"{step} failed: {first[:360]} (see {log})")

    try:
        linked = link_inputs(cmds["verify"])
        info["original_objects"] = len(linked)
        if args.reuse_device:
            from gpu_lab.radiance.feedback_reuse import reuse

            info["reuse"] = reuse(build, original, obj, out, cmds, execute, env)
        else:
            execute("compile")
        info["before"] = static_check(obj, out, "original-resources")
        info["after"] = static_check(out / (edit.name + ".o"), out, "edited-resources")
        execute("verify")
        if digest(out / "baseline.so") != baseline["sha256"]:
            raise ValueError("relinking the original objects did not reproduce the baseline library")
        (out / "baseline.so").unlink()
        execute("link")
        if link_inputs(cmds["verify"]) != linked or file_record(original) != info["source"]:
            raise ValueError("a baseline source or link input changed during the build")
        if digest(out / "source" / edit.name) != info["edit"]["sha256"] or file_record(edit) != info["edit"]:
            raise ValueError("the edit changed during compilation")
        if file_record(build / "radiance_home" / "kernels" / (library + ".so")) != baseline:
            raise ValueError("the baseline changed during compilation")
        info["artifact"] = file_record(out / (library + ".so"))
        info["verdict"] = "built"
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        info.update(verdict="error", reason=str(exc))
    info.update(steps_s=steps, elapsed_s=round(time.monotonic() - started, 4))
    save(out / "build.json", info)
    return {k: v for k, v in info.items() if k not in {"commands", "edit", "source", "baseline"}}
