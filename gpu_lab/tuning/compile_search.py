# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""Enumerate a supplied kernel space and optionally compile and check its objects."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from gpu_lab.safety.lds_check import check_object
from gpu_lab.tuning.manifest import CompileVariantResult, SearchSpaceManifest
from gpu_lab.tuning.search_space import KernelCandidate, SearchSpace, enumerate_search_space, load_search_space


def compile_and_check_variant(space: SearchSpace, candidate: KernelCandidate, build_dir: Path, *,
                              env=None, timeout=None, target=None) -> CompileVariantResult:
    """Compile an argv template without a shell, then fail closed on LDS inspection."""
    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    output = build_dir / f"{candidate.candidate_id}.o"
    fields = {**candidate.parameters, "source": str(space.source), "output": str(output)}
    command = [arg.format_map(fields) for arg in space.compile_command]
    if not shutil.which(command[0]):
        raise FileNotFoundError(f"compiler not found: {command[0]}")
    # Never inspect an old object after a failed or incomplete compilation.
    output.unlink(missing_ok=True)
    result = subprocess.run(command, capture_output=True, text=True, env=env, timeout=timeout, check=False)
    if result.returncode:
        return CompileVariantResult(candidate.candidate_id, candidate.parameters, str(output),
                                    "FAIL", 0, "NOT_CHECKED", result.stderr.strip() or result.stdout.strip())
    report = check_object(output, dynamic_lds=space.dynamic_lds_bytes, max_lds=space.max_lds_bytes)
    accepted = report.status == "PASS" and report.kernel_count > 0
    error = None if accepted else report.error or "LDS check failed or kernel metadata missing"
    if accepted and target and any(k.target.split("--")[-1].split(":")[0] != target for k in report.kernels):
        accepted, error = False, f"unexpected device code, expected {target}"
    return CompileVariantResult(candidate.candidate_id, candidate.parameters, str(output),
                                "PASS" if accepted else "FAIL",
                                max((kernel.total_lds_bytes for kernel in report.kernels), default=0), report.status, error)


def build_manifest(space_path: Path | str, output_path: Path | str, compile_variants: bool = False,
                   build_dir: Path | None = None) -> SearchSpaceManifest:
    """Write a manifest for exactly the supplied search space."""
    space = load_search_space(space_path)
    valid, rejected = enumerate_search_space(space)
    compiled = []
    if compile_variants:
        for candidate in valid:
            compiled.append(compile_and_check_variant(space, candidate, build_dir or Path(output_path).parent / "variants").to_dict())
    manifest = SearchSpaceManifest(
        statistics={"total_configurations": len(valid) + len(rejected), "valid_configurations": len(valid),
                    "rejected_configurations": len(rejected), "compiled_variants": len(compiled)},
        constraints=space.constraints, compiled_variants=compiled,
        valid_candidates=[c.to_dict() for c in valid],
        rejected_candidates=[{**c.to_dict(), "reason": reason} for c, reason in rejected],
    )
    manifest.save(output_path)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="gpu-lab tune", description=__doc__)
    parser.add_argument("--space", required=True, type=Path, help="Kernel search-space JSON")
    parser.add_argument("--output", required=True, type=Path, help="Manifest destination")
    parser.add_argument("--json", action="store_true", help="also print the manifest on stdout")
    parser.add_argument("--compile", action="store_true", dest="compile_variants")
    parser.add_argument("--build-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = build_manifest(args.space, args.output, args.compile_variants, args.build_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest.to_dict(), allow_nan=False) if args.json else f"Wrote {args.output}: {manifest.statistics}")
    return int(any(result["compile_status"] != "PASS" for result in manifest.compiled_variants))


if __name__ == "__main__":
    raise SystemExit(main())
