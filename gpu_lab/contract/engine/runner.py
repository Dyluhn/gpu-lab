"""gpu-lab contract: measure an OpenAI-compatible server against a serving contract, or merge results.

  gpu-lab contract run --url URL --model ID --contract FILE --out DIR
      [--config config.json --machine machine.json --compute-dtype D [--tp N] [--bits CLASS=N ...]]
      [--spec-depth N] [--max-num-seqs N] [--max-model-len N] [--metrics-map FILE] [--only CHECK ...]
  gpu-lab contract verdict R1.json [R2.json ...] [--out MERGED.json]

The checkout shortcut bin/gpu-lab-contract run accepts the same options.

It never starts a server. Exit 0 pass, 1 fail, 3 incomplete, 2 usage or a server that does not answer at start.
Progress goes to stderr, one line per measured point and per judged cell; DIR/result.json is rewritten after
every check, so a run that dies keeps what it measured."""
from __future__ import annotations

import argparse
import json
import math
import secrets
import subprocess
import sys
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from gpu_lab.contract.engine import checks_correct, checks_features, checks_perf, checks_soak, spec
from gpu_lab.contract.engine.client import Client, RequestError
from gpu_lab.contract.engine.env import COMPLETIONS, Env, Facts
from gpu_lab.contract.engine.floors import Projection, SolError, make_floor, model_edges
from gpu_lab.contract.engine.metrics import MetricsError, MetricsReader, load_map
from gpu_lab.contract.engine.prompts import Prompts
from gpu_lab.contract.engine.verdict import EXIT_CODES, USAGE_EXIT, Cell, MergeError, counts, merge, verdict
from gpu_lab.modelshape import load_shape
from gpu_lab.sol.ceilings import load_ceilings
from gpu_lab.sol.cli import given_bits, parse_bits

from gpu_lab import __version__
from gpu_lab.paths import ROOT

REQUEST_TIMEOUT_S = 900   # one request; a long prefill on a big model is tens of seconds
START_TIMEOUT_S = 10      # /v1/models at start
PROBE_TIMEOUT_S = 300     # the first completions may wait for warm-up
CHECK_FNS = {"determinism": checks_correct.determinism, "invariance": checks_correct.invariance,
             "preemption": checks_correct.preemption,
             "cache": checks_correct.cache, "cancel": checks_correct.cancel, "decode": checks_perf.decode,
             "context": checks_perf.context, "prefill": checks_perf.prefill, "soak": checks_soak.soak}


class StartError(Exception):
    """The server cannot be measured at all: it does not answer, or does not serve the model."""


def log(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _probe_ignore_eos(client: Client, model: str) -> bool:
    body = {"model": model, "prompt": "Hello", "max_tokens": 1, "temperature": 0.0, "ignore_eos": True}
    try:
        client.post_json(COMPLETIONS, body, timeout=PROBE_TIMEOUT_S)
        return True
    except RequestError as e:
        if e.status in (400, 422):
            return False
        raise StartError(f"a one-token completion failed: {e}") from None


def connect(url: str, model: str, contract: spec.Contract, *, max_model_len: int | None = None,
            max_num_seqs: int | None = None, spec_depth: int = 0, floor=None, edges=None, mapping=None,
            vocab_size: int | None = None, log=log, run_id: str | None = None,
            timeout: float = REQUEST_TIMEOUT_S) -> Env:
    """Ask the server what it serves, probe length forcing and token-id prompts, and build the Env."""
    client = Client(url, timeout=timeout)
    try:
        models = client.get_json("/v1/models", timeout=START_TIMEOUT_S)
    except RequestError as e:
        raise StartError(f"the server at {url} does not answer: {e}") from None
    entries = [m for m in models.get("data") or [] if isinstance(m, dict)]
    entry = next((m for m in entries if m.get("id") == model), None)
    if entry is None:
        served = ", ".join(str(m.get("id")) for m in entries) or "none"
        raise StartError(f"model {model!r} is not served at {url} (served: {served})")
    if max_model_len is None and isinstance(entry.get("max_model_len"), int) and entry["max_model_len"] > 0:
        max_model_len = entry["max_model_len"]
    facts = Facts(max_model_len, max_num_seqs, spec_depth, _probe_ignore_eos(client, model))

    def count(prompt):
        body = {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0.0}
        value = (client.post_json(COMPLETIONS, body, timeout=PROBE_TIMEOUT_S).get("usage") or {}).get("prompt_tokens")
        return value if isinstance(value, int) else None

    try:
        prompts = Prompts.probe(count, vocab_size)
    except RequestError as e:
        raise StartError(f"probing prompts failed: {e}") from None
    return Env(client, model, facts, prompts, features=contract.engine.features or (), floor=floor,
               metrics=MetricsReader(client, mapping or load_map()), edges=edges, log=log,
               run_id=run_id or secrets.token_hex(4))


def _run_one(env: Env, contract: spec.Contract, name: str, section) -> list[Cell]:
    try:
        if name == "features":
            return checks_features.features(env, section)
        if name == "spec":
            return checks_perf.spec(env, section, contract.engine.decode)
        return CHECK_FNS[name](env, section)
    except Exception as e:  # noqa: BLE001 - a crash must fail loudly, never read as a pass or lose earlier cells
        return [Cell(name, "*", "runner", "fail", reason=f"the check crashed: {e!r}",
                     evidence={"traceback": traceback.format_exc()[-2000:]})]


def run_checks(env: Env, contract: spec.Contract, only=None, on_check=None) -> list[Cell]:
    """Every check in spec.CHECKS order. An absent section is untested (spec, or a check the file lists as
    not_in_tier: not asked for); one left out by --only is untested too."""
    cells: list[Cell] = []
    for name in spec.CHECKS:
        section = getattr(contract.engine, name)
        if section is None:
            new = [] if name in spec.OPTIONAL_CHECKS + contract.not_in_tier else [
                Cell(name, "*", "*", "untested", reason=f"engine.{name} is absent from the contract (a run of a "
                     "contract that has it covers it when the results are merged)")]
        elif only and name not in only:
            new = [Cell(name, "*", "*", "untested", reason="not selected (--only)")]
        else:
            env.log(f"== {name}")
            new = _run_one(env, contract, name, section)
        for cell in new:
            env.log(cell.line())
        cells += new
        if on_check:
            on_check(cells)
    return cells


def runner_commit() -> str:
    if not (ROOT / ".git").exists():
        return f"gpu-lab {__version__}"
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "gpu_lab", "contract"],
                               capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if head.returncode:
        return "unknown"
    return head.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")


def result(header: dict, cells: list[Cell]) -> dict:
    return {**header, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cells": [c.to_dict() for c in cells], "counts": counts(cells), "verdict": verdict(cells)}


def _sol(args, contract: spec.Contract):
    if args.tp < 1 or args.spec_depth < 0:
        raise ValueError("--tp must be positive and --spec-depth nonnegative")
    if args.machine and not args.config:
        raise ValueError("--machine needs --config")
    floor = None
    if args.config and args.machine:
        if not args.compute_dtype:
            raise ValueError("--compute-dtype is required with --config and --machine (the matrix_tflops ceiling "
                             "the matmuls run at, e.g. fp16)")
        if args.card and args.tp > 1:
            raise ValueError("--card is for a single-card server: a tensor-parallel step waits on its slowest rank, "
                             "so it is judged at the slowest-card calibration")
        floor = make_floor(args.config, args.machine, given_bits(args.bits), args.compute_dtype, args.tp, card=args.card)
    projection = None
    if args.project_link_gbps is not None:
        if floor is None or args.tp < 2:
            raise ValueError("--project-link-gbps needs --config, --machine and --tp 2 or more: it re-prices the "
                             "card-to-card link a tensor-parallel server's all-reduce crosses")
        if not math.isfinite(args.project_link_gbps) or args.project_link_gbps <= 0:
            raise ValueError(f"--project-link-gbps {args.project_link_gbps}: must be positive")
        projection = Projection(make_floor(args.config, args.machine, given_bits(args.bits), args.compute_dtype, args.tp,
                                           link_gbps=args.project_link_gbps),
                                args.project_link_gbps, load_ceilings(args.machine).need("link_gbps").value)
    edges = model_edges(args.config) if args.config else None
    vocab = load_shape(args.config).vocab_size if args.config else None
    return floor, projection, edges, vocab


def preset(value: str, folder: str, suffix: str) -> str:
    """A bare preset name always selects the shipped file. Use ./NAME for a local file."""
    if value and "/" not in value:
        candidate = ROOT / "contract" / folder / (value + suffix)
        if candidate.is_file():
            return str(candidate)
    return value


def inputs(args):
    """Validate the local inputs without contacting a server."""
    contract = spec.load(preset(args.contract, "contracts", ".yaml"))
    floor, projection, edges, vocab = _sol(args, contract)
    mapping = load_map(preset(args.metrics_map, "metrics_maps", ".json"))
    return contract, floor, projection, edges, vocab, mapping


def cmd_run(args) -> int:
    try:
        contract, floor, projection, edges, vocab, mapping = inputs(args)
        env = connect(args.url, args.model, contract, max_model_len=args.max_model_len,
                      max_num_seqs=args.max_num_seqs, spec_depth=args.spec_depth, floor=floor, edges=edges,
                      mapping=mapping, vocab_size=vocab)
        env.projection = projection
    except (spec.SpecError, MetricsError, StartError, ValueError, OSError, *SolError) as e:
        log(f"gpu-lab contract: {e}")
        return USAGE_EXIT
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    header = {"contract": {"name": contract.name, "tier": contract.tier, "sha256": contract.sha256,
                           "path": contract.path},
              "runner_commit": runner_commit(), "url": args.url, "model": args.model,
              "server": {**asdict(env.facts), "prompts": env.prompts.describe(), "run_id": env.run_id},
              "sol": None if floor is None else {"config": args.config, "machine": args.machine, "tp": args.tp,
                                                 "bits": given_bits(args.bits), "compute_dtype": args.compute_dtype,
                                                 "project_link_gbps": args.project_link_gbps},
              "metrics_map": args.metrics_map,
              "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    log(f"gpu-lab contract: {contract.name} against {args.model} at {args.url}; {env.facts}; prompts "
        f"{env.prompts.mode}")

    def write(cells: list[Cell]) -> None:
        (out / "result.json").write_text(json.dumps(result(header, cells), indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")

    cells = run_checks(env, contract, args.only, on_check=write)
    final = verdict(cells)
    log(f"verdict: {final} {counts(cells)}")
    if args.json:
        print((out / "result.json").read_text(encoding="utf-8"), end="")
    else:
        print(f"{final} {out / 'result.json'}")
    return EXIT_CODES[final]


def cmd_verdict(args) -> int:
    results = []
    for path in args.results:
        try:
            results.append((path, json.loads(Path(path).read_text(encoding="utf-8"))))
        except (OSError, ValueError) as e:
            log(f"gpu-lab contract verdict: {path}: {e}")
            return USAGE_EXIT
    try:
        cells = merge(results)
    except MergeError as e:
        log(f"gpu-lab contract verdict: {e}")
        return USAGE_EXIT
    final = verdict(cells)
    merged = {"sources": [{"path": path, "contract": r.get("contract")} for path, r in results],
                  "cells": [c.to_dict() for c in cells], "counts": counts(cells), "verdict": final}
    if args.json:
        print(json.dumps(merged, ensure_ascii=False))
    else:
        for cell in cells:
            if cell.status != "pass":
                print(cell.line())
        print(f"verdict: {final} {counts(cells)}")
    if args.out:
        Path(args.out).write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return EXIT_CODES[final]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gpu-lab contract", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="measure a server against a contract")
    run.add_argument("--url", required=True, help="the server's root, e.g. http://127.0.0.1:8000")
    run.add_argument("--model", required=True, help="the model id the server serves (/v1/models)")
    run.add_argument("--contract", required=True, help="fast, full, soak or a contract YAML file")
    run.add_argument("--out", required=True, help="directory for result.json")
    run.add_argument("--config", help="the model's config.json: SOL floors (with --machine) and context edges")
    run.add_argument("--machine", help="machine JSON whose calibration block holds measured ceilings")
    run.add_argument("--tp", type=int, default=1, help="tensor-parallel ranks (default 1)")
    run.add_argument("--card", help="PCI address of a single-card server's card: its own calibration_cards entry, not "
                                     "the slowest card's calibration, prices the floor")
    run.add_argument("--bits", type=parse_bits, nargs="+", action="extend", default=[], metavar="CLASS=N",
                     help="bits per weight for a tensor class, as gpu-lab sol takes them")
    run.add_argument("--compute-dtype", help="which matrix_tflops ceiling the matmuls run at, e.g. fp16")
    run.add_argument("--project-link-gbps", type=float,
                     help="judge a TP server's steps as if its card-to-card link ran at this many GB/s: each step's "
                          "link bytes are re-priced from the measured link_gbps to this, and floors with it")
    run.add_argument("--spec-depth", type=int, default=0, help="draft tokens per step; > 0 runs the spec check")
    run.add_argument("--max-num-seqs", type=int, help="the server's max-num-seqs (the decode `max` point)")
    run.add_argument("--max-model-len", type=int, help="the server's max model length (default: /v1/models)")
    run.add_argument("--metrics-map", help="vllm, llamacpp, radiance, minimal_http_only or a JSON map")
    run.add_argument("--only", nargs="+", choices=spec.CHECKS, help="run these checks; the rest are untested")
    run.add_argument("--json", action="store_true", help="also print the full result on stdout")
    run.set_defaults(func=cmd_run)
    merge_p = sub.add_parser("verdict", help="merge result.json files and print the verdict")
    merge_p.add_argument("results", nargs="+")
    merge_p.add_argument("--out", help="write the merged result (sources, cells, counts, verdict) here as JSON")
    merge_p.add_argument("--json", action="store_true", help="print the merged result as JSON")
    merge_p.set_defaults(func=cmd_verdict)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
