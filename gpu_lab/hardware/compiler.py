"""Build and inspect a single-kernel fixture for multiple GPUs on a CPU-only host."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

import yaml

from gpu_lab.feedback.session import save
from gpu_lab.hardware import BACKENDS, objects
from gpu_lab.paths import ROOT
from gpu_lab.tuning.search_space import enumerate_search_space, load_search_space

TARGETS = {
    "amd": ("gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1200", "gfx1201"),
    "nvidia": tuple(f"sm_{n}" for n in (75, 80, 86, 87, 88, 89, 90, 100, 103, 107, 110, 120, 121)),
    "intel": ("dg1", "dg2", "dg2-g11", "dg2-g12", "bmg", "bmg-g31", "pvc"),
}
PATTERNS = {"amd": r"gfx[0-9]{3,4}[a-f]?", "nvidia": r"sm_[0-9]{2,3}", "intel": r"[a-z][a-z0-9-]{1,31}"}
SUFFIXES = {"amd": ".co", "nvidia": ".cubin", "intel": ".bin"}
FIXTURE = ROOT / "tuning/fixtures/vector_add.json"


def tool(name):
    return os.environ.get(name.upper().replace("-", "_").replace(".", "_"), name)


def invoke(directory, *argv):
    result = subprocess.run(
        argv,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        errors="replace",
        cwd=directory,
        timeout=120,
    )
    if result.returncode:
        raise ValueError(f"{Path(argv[0]).name} exited {result.returncode} ({result.stdout.strip()[:1200]})")
    return result.stdout


def build(directory, source, backend, target, kernel, block):
    """The work directory is new. No stale or unchecked object can count as a pass."""
    stem = f"{kernel}-{target}-{block}"
    path = directory / (stem + SUFFIXES[backend])
    notices = []
    detail = {}
    if backend == "nvidia":
        compiler = Path(__file__).with_name("nvrtc.py")
        output = invoke(directory, sys.executable, "-I", compiler, source, target, str(block), path)
        header = invoke(directory, tool("cuobjdump"), "--dump-elf", path)
        usage = invoke(directory, tool("cuobjdump"), "--dump-resource-usage", path)
        raw = path.read_bytes()
        objects.nvidia(raw, header, usage, target, kernel, block)
        audit = header.strip().splitlines()[0] + "\n" + usage
    elif backend == "intel":
        ocloc = tool("ocloc")
        ids = invoke(directory, ocloc, "ids", target)
        # ocloc can split paths at spaces. Pass filenames relative to the isolated build.
        output = invoke(
            directory,
            ocloc,
            "compile",
            "-file",
            source.name,
            "-device",
            target,
            "-options",
            f"-DBLOCK_SIZE={block}",
            "-output",
            stem,
            "-output_no_suffix",
        )
        audit = invoke(directory, ocloc, "validate", "-file", path.name)
        raw = path.read_bytes()
        spv = path.with_suffix(".spv").read_bytes()
        detail["ip"] = objects.intel(raw, spv, ids, audit, kernel, block)
        detail["spirv_sha256"] = hashlib.sha256(spv).hexdigest()
        if "Validator detected potential problems" in audit:
            notices.extend(
                line.strip()
                for line in audit.split("potential problems", 1)[1].split("Binary is VALID")[0].splitlines()
                if line.strip(" :")
            )
    else:
        obj = path.with_suffix(".o")
        output = invoke(
            directory,
            tool("clang"),
            "--target=amdgcn-amd-amdhsa",
            "-mcpu=" + target,
            "-x",
            "cl",
            "-cl-std=CL2.0",
            "-nogpulib",
            "-O3",
            "-DGPU_LAB_AMD",
            f"-DBLOCK_SIZE={block}",
            "-c",
            source.name,
            "-o",
            obj.name,
        )
        output += invoke(directory, tool("ld.lld"), "-shared", "--no-undefined", obj.name, "-o", path.name)
        audit = invoke(directory, tool("llvm-readobj"), "--notes", path.name)
        raw = path.read_bytes()
        objects.amd(raw, audit, target, kernel, block)
    notices.extend(line.strip() for line in output.splitlines() if "warning" in line.lower())
    path.with_suffix(".txt").write_text(output + "\n" + audit)
    return {
        "target": target,
        "block_size": block,
        "binary": path.name,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "notices": notices,
        **detail,
    }


def plan(args):
    targets = args.target or TARGETS[args.backend]
    if len(targets) != len(set(targets)) or not all(re.fullmatch(PATTERNS[args.backend], t) for t in targets):
        raise ValueError(f"expected unique {args.backend} targets such as {TARGETS[args.backend][0]}")
    if (args.kernel is None) != (args.source is None):
        raise ValueError("provide both --source and --kernel to check a custom kernel")
    kernel = args.kernel or "vector_add"
    if not re.fullmatch(r"[a-zA-Z_]\w{0,127}", kernel, re.ASCII):
        raise ValueError("expected a kernel identifier")
    suffix = ".cu" if args.backend == "nvidia" else ".cl"
    source = args.source or FIXTURE.with_suffix(suffix)
    raw = source.read_bytes()
    if b"\x00" in raw or not raw.strip():
        raise ValueError("expected a nonempty text source file")
    candidates, _ = enumerate_search_space(load_search_space(FIXTURE))
    blocks = args.blocks or [c.parameters["BLOCK_SIZE"] for c in candidates]
    if not all(1 <= n <= 1024 for n in blocks) or len(blocks) != len(set(blocks)):
        raise ValueError("expected distinct block sizes from 1 to 1024")
    info = {
        "schema": 1,
        "backend": args.backend,
        "targets": list(targets),
        "blocks": blocks,
        "kernel": kernel,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "runtime_tested": False,
    }
    return info, raw, suffix


def versions(backend, directory):
    if backend == "nvidia":
        return {
            "nvrtc": invoke(
                directory, sys.executable, "-I", Path(__file__).with_name("nvrtc.py"), "--version"
            ).strip(),
            "cuobjdump": invoke(directory, tool("cuobjdump"), "--version").strip().splitlines()[-1],
        }
    if backend == "intel":
        return {"ocloc": invoke(directory, tool("ocloc"), "--version").strip()}
    return {
        name: invoke(directory, tool(name), "--version").strip().splitlines()[0]
        for name in ("clang", "ld.lld", "llvm-readobj")
    }


def execute(args):
    report, raw, suffix = plan(args)
    if args.dry_run:
        return dict(report, verdict="planned")
    directory = (args.out or Path("runs/compile") / uuid.uuid4().hex[:12]).absolute()
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    source = directory / ("kernel" + suffix)
    source.write_bytes(raw)
    results = []
    report.update(results=results, report=str(directory / "result.json"))
    stage = "compiler versions"
    try:
        report["tools"] = versions(args.backend, directory)
        for target in report["targets"]:
            for block in report["blocks"]:
                stage = f"{target}, BLOCK_SIZE={block}"
                results.append(build(directory, source, args.backend, target, report["kernel"], block))
    except (
        ValueError,
        OSError,
        subprocess.TimeoutExpired,
        yaml.YAMLError,
        KeyError,
        TypeError,
        IndexError,
    ) as exc:
        report.update(verdict="error", reason=f"{stage}: {exc}")
    else:
        report.update(verdict="compiled")
    save(directory / "result.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gpu-lab compile", description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--target", action="append", help="target such as gfx1201, sm_89 or dg2 (repeatable)")
    parser.add_argument(
        "--blocks", nargs="+", type=int, help="workgroup sizes (default from the tuning fixture)"
    )
    parser.add_argument(
        "--source", type=Path, help="trusted, self-contained source (.cu for NVIDIA, .cl otherwise)"
    )
    parser.add_argument("--kernel", help="single kernel with explicit BLOCK_SIZE launch bounds or group size")
    parser.add_argument(
        "--out", type=Path, help="new directory for objects, compiler notices and result.json"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="list targets and workgroup sizes without building"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = execute(args)
    except (OSError, ValueError) as exc:
        report = {"schema": 1, "verdict": "error", "reason": str(exc)}
    if args.json:
        print(json.dumps(report))
    elif report["verdict"] == "error":
        print("gpu-lab compile: " + report["reason"], file=sys.stderr)
    elif args.dry_run:
        print(args.backend, ", ".join(report["targets"]), "blocks", *report["blocks"])
    else:
        print(
            f"Compiled and inspected {len(report['results'])} objects without GPU execution. {report['report']}"
        )
        for notice in sorted({n for obj in report["results"] for n in obj["notices"]}):
            print("  " + notice)
    return 2 if report["verdict"] == "error" else 0
