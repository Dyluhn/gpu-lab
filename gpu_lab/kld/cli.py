# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
# Compare explicit EXL3 models (exllamav3 model_diff), two OpenAI-compatible servers, or two saved logprob files.
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import BadZipFile

from gpu_lab.kld.compare import build_model_diff_command, build_qbench_yaml, parse_model_diff_log
from gpu_lab.kld.openai_backend import Server, api_key_from_env, compare_servers, load_prompts
from gpu_lab.kld.scoring import KLDError, score_saved


def emit(result: dict, out_json: str | None) -> None:
    rendered = json.dumps(result, indent=2, allow_nan=False)
    if out_json:
        out = Path(out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n")
    else:
        print(rendered)


def run_openai(parser, args) -> int:
    for flag, value in (("--candidate-url", args.candidate_url), ("--reference-url", args.reference_url)):
        if not value:
            parser.error(f"{flag} is required for --backend openai")
    try:
        key = api_key_from_env(args.api_key_env)
        reference = Server("reference", args.reference_url, args.reference_model, key, args.timeout)
        candidate = Server("candidate", args.candidate_url, args.candidate_model, key, args.timeout)
        result = compare_servers(reference, candidate, load_prompts(args.prompts), top_k=args.top_k,
                                 max_tokens=args.max_tokens, save_stem=args.save_logprobs)
    except (KLDError, OSError) as exc:
        print(f"gpu-lab kld: {exc}", file=sys.stderr)
        return 2
    emit(result, args.out_json)
    return 0


def run_saved(parser, args) -> int:
    for flag, value in (("--candidate-logprobs", args.candidate_logprobs),
                        ("--reference-logprobs", args.reference_logprobs)):
        if not value:
            parser.error(f"{flag} is required for --backend saved")
    try:
        result = score_saved(args.reference_logprobs, args.candidate_logprobs)
    except (OSError, ValueError, OverflowError, EOFError, BadZipFile) as exc:
        print(f"gpu-lab kld: {exc}", file=sys.stderr)
        return 2
    emit(result, args.out_json)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gpu-lab kld",
        description="Compare explicit EXL3 models (exllamav3), two OpenAI-compatible servers (openai), or two "
                    "saved logprob files (saved). See kld/README.md.")
    parser.add_argument("--backend", choices=("exllamav3", "openai", "saved"), default="exllamav3",
                        help="exllamav3: model_diff on two EXL3 directories (default); openai: prompt logprobs from "
                             "two servers; saved: two saved JSONL or .npz files")
    parser.add_argument("--candidate", "-c", help="exllamav3: candidate EXL3 model directory")
    parser.add_argument("--reference", "-r", help="exllamav3: reference EXL3 model directory (required)")
    openai = parser.add_argument_group("--backend openai")
    openai.add_argument("--candidate-url", help="candidate server base URL, e.g. http://127.0.0.1:8001")
    openai.add_argument("--reference-url", help="reference server base URL, e.g. http://127.0.0.1:8000")
    openai.add_argument("--candidate-model", help="model name on the candidate server (default: its only model)")
    openai.add_argument("--reference-model", help="model name on the reference server (default: its only model)")
    openai.add_argument("--api-key-env", metavar="NAME",
                        help="environment variable holding a bearer token for both servers (never pass a key "
                             "on the command line)")
    openai.add_argument("--prompts", help="prompt file: .jsonl (strings or {\"prompt\": ...}) or one prompt per "
                                          "line (default: a small built-in set)")
    openai.add_argument("--top-k", type=int, default=20, help="logprobs per position to request (default 20)")
    openai.add_argument("--max-tokens", type=int, choices=(0, 1), default=0,
                        help="tokens to generate after the echoed prompt (default 0; use 1 for a server that "
                             "refuses 0); only prompt positions are scored")
    openai.add_argument("--timeout", type=float, default=120.0, help="seconds per request (default 120)")
    openai.add_argument("--save-logprobs", metavar="STEM",
                        help="also write STEM.reference.jsonl and STEM.candidate.jsonl for --backend saved")
    saved = parser.add_argument_group("--backend saved")
    saved.add_argument("--candidate-logprobs", metavar="FILE", help="candidate's saved .jsonl (top-K) or .npz")
    saved.add_argument("--reference-logprobs", metavar="FILE", help="reference's saved .jsonl (top-K) or .npz")
    parser.add_argument("--python", dest="python_bin", help="Interpreter; or GPU_LAB_PYTHON")
    parser.add_argument("--engine-dir", help="EXL3 evaluator source; see kld/README.md for environment variable")
    parser.add_argument("--rocm-lib", help="ROCm library directory; or GPU_LAB_ROCM_LIB")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--no-reconstruct", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--parse-log")
    parser.add_argument("--generate-qbench")
    parser.add_argument("--out-json")
    parser.add_argument("--job-name", default="kld-eval")
    args = parser.parse_args(argv)
    if args.backend == "openai":
        return run_openai(parser, args)
    if args.backend == "saved":
        return run_saved(parser, args)
    if not args.reference:
        parser.error("--reference is required for --backend exllamav3")
    try:
        if args.parse_log:
            result = parse_model_diff_log(Path(args.parse_log).read_text(), args.candidate or "candidate", args.reference)
            emit(result, args.out_json)
            return 0
        if not args.candidate:
            parser.error("--candidate is required")
        if args.generate_qbench:
            out = Path(args.generate_qbench)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(build_qbench_yaml(args.candidate, reference_model=args.reference, rows=args.rows, length=args.length))
            return 0
        info = build_model_diff_command(
            args.candidate, args.reference, rows=args.rows, length=args.length, device=args.device,
            batch_size=args.batch_size, no_reconstruct=args.no_reconstruct, job_name=args.job_name,
            python_bin=args.python_bin, engine_dir=args.engine_dir, rocm_lib=args.rocm_lib,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(info, indent=2))
        return 0
    if os.environ.get("GPU_LAB_ALLOW_KLD_GPU") != "1":
        parser.error("GPU execution requires GPU_LAB_ALLOW_KLD_GPU=1; inspect with --dry-run first")
    env = os.environ.copy()
    env.update(info["env"])
    return subprocess.run(info["command"], env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
