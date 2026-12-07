"""sol-model: the speed-of-light floor of one decode or prefill step, from a config.json and measured ceilings."""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from dataclasses import asdict

from modelshape import (ShapeError, ShapeWarning, load_family_module, load_shape, mtp_params, ngram_table_params,
                        total_params)
from sol.ceilings import CeilingError, load_ceilings
from sol.model import CLASSES, DEFAULT_BITS, Floors, Workload, WorkloadError, bits_per_class, sol


def _bits(text: str) -> list[tuple[str, float]]:
    """One --bits word: CLASS=N or a comma-separated list of them (experts=3.15,attention=8). N may be fractional."""
    pairs = []
    for item in text.split(","):
        name, _, value = item.strip().partition("=")
        try:
            bits = float(value)
        except ValueError:  # also catches a missing "=", which leaves value empty
            raise argparse.ArgumentTypeError(f"--bits {item!r}: expected class=N") from None
        if name not in CLASSES:
            raise argparse.ArgumentTypeError(f"--bits {item!r}: unknown tensor class {name!r} "
                                             f"(known: {', '.join(CLASSES)})")
        if not math.isfinite(bits) or bits <= 0:
            raise argparse.ArgumentTypeError(f"--bits {item!r}: bits must be a finite positive number")
        pairs.append((name, bits))
    return pairs


def given_bits(groups: list[list[tuple[str, float]]]) -> dict[str, float]:
    """The --bits words as one mapping; a class given twice is refused rather than silently overwritten."""
    given: dict[str, float] = {}
    for name, bits in (pair for group in groups for pair in group):
        if name in given:
            raise WorkloadError(f"--bits gives {name} twice ({given[name]:g} and {bits:g})")
        given[name] = bits
    return given


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sol-model", description=__doc__)
    p.add_argument("--config", required=True, help="the model's Hugging Face config.json")
    p.add_argument("--machine", required=True, help="machine JSON whose `calibration` block holds measured ceilings")
    p.add_argument("--phase", required=True, choices=("decode", "prefill"))
    p.add_argument("--batch", required=True, type=int, help="sequences in the step")
    p.add_argument("--context", required=True, type=int,
                   help="tokens the last query of each sequence sees, this step's tokens included")
    p.add_argument("--chunk", type=int, help="prefill: new tokens per sequence this step (default: the context)")
    p.add_argument("--tp", type=int, default=1, help="tensor-parallel ranks (default 1)")
    p.add_argument("--compute-dtype", required=True, help="which matrix_tflops ceiling the matmuls run at, e.g. fp16")
    p.add_argument("--bits", type=_bits, nargs="+", action="extend", default=[], metavar="CLASS=N[,CLASS=N...]",
                   help=f"bits per element for a tensor class ({', '.join(CLASSES)}), fractional allowed, e.g. "
                        f"experts=3.15,attention=8; default {DEFAULT_BITS}")
    p.add_argument("--spec-depth", type=int, default=0, metavar="N",
                   help="decode with speculative verify: N drafted tokens per sequence, so the step multiplies "
                        "(N + 1) x batch rows and computes logits for each (default 0: plain decode)")
    p.add_argument("--step-ms", type=float, help="a measured step time to compare the floor with")
    p.add_argument("--dispatches", type=int, help="kernel dispatches in the step, for the dispatch floor")
    p.add_argument("--graph", action="store_true", help="the dispatches are replayed from a graph")
    p.add_argument("--json", action="store_true")
    p.add_argument("--family-module", action="append", default=[], metavar="PATH_OR_MODULE",
                   help="a Python file or dotted module that calls modelshape.register_family(), imported before the "
                        "config is parsed (repeatable); see docs/ADDING_A_MODEL.md")
    p.add_argument("--best-effort", action="store_true",
                   help="warn about config keys no parser understands instead of refusing them, and parse an unknown "
                        "llama-style model_type as a generic dense decoder; the count may be wrong")
    return p


def _si(n: float, unit: str) -> str:
    for prefix, scale in (("T", 1e12), ("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= scale:
            return f"{n / scale:.3f} {prefix}{unit}"
    return f"{n:.0f} {unit}"


def _short_method(method: str) -> str:
    """calibrate writes `method` as a JSON object (benchmark, cards, sensors...); print only what identifies it."""
    try:
        m = json.loads(method)
    except ValueError:
        return method
    if not isinstance(m, dict):
        return method
    return " ".join(str(x) for x in (m.get("benchmark"), ",".join(m.get("pci") or [])) if x)


def report(shape, w: Workload, bits: dict[str, float], f: Floors) -> str:
    kinds = {}
    for layer in shape.layers:
        kind = "none" if layer.attention is None else layer.attention.kind
        kinds[kind] = kinds.get(kind, 0) + 1
    table = sum(ngram_table_params(layer.ngram) for layer in shape.layers)
    lines = [
        f"model_type {shape.model_type}: {len(shape.layers)} layers "
        f"({', '.join(f'{n} {k}' for k, n in kinds.items())}), {total_params(shape) / 1e9:.3f}B params"
        + (f" ({table / 1e9:.3f}B of them an n-gram table in host memory)" if table else "")
        + (f", MTP {mtp_params(shape) / 1e9:.3f}B not in the step" if shape.mtp_layers else "")
        + (", vision tower not counted" if shape.vision_tower else ""),
        f"{w.phase}: batch {w.batch}, context {w.context}, chunk {w.chunk}, tp {w.tp}, matmuls at {w.compute_dtype}"
        + (f", speculative verify of {w.spec_depth} drafts ({w.batch * w.chunk} rows)" if w.spec_depth else "") + "; "
        f"bits {' '.join(f'{k}={v:g}' for k, v in bits.items())}",
        "per rank:",
        f"  weights   {_si(sum(f.weight_bytes.values()), 'B'):>14} {f.weights_ms:10.3f} ms   "
        + " ".join(f"{k} {_si(v, 'B')}" for k, v in f.weight_bytes.items() if v),
        f"  kv/state  {_si(sum(f.cache_bytes.values()), 'B'):>14} {f.cache_ms:10.3f} ms   "
        + " ".join(f"{k} {_si(v, 'B')}" for k, v in f.cache_bytes.items() if v),
        f"  matmul    {_si(f.matmul_flops, 'FLOP'):>14} {f.matmul_ms:10.3f} ms",
        f"  attention {_si(f.attention_flops, 'FLOP'):>14} {f.attention_ms:10.3f} ms",
    ]
    if f.indexer_flops:
        lines.append(f"  indexer   {_si(f.indexer_flops, 'FLOP'):>14} {f.indexer_ms:10.3f} ms   "
                     "scoring the key history")
    lines.append(f"  link      {_si(f.link_bytes, 'B'):>14} {f.link_ms:10.3f} ms")
    if f.host_bytes:
        lines.append(f"  host      {_si(f.host_bytes, 'B'):>14} {f.host_ms:10.3f} ms   n-gram rows, host to card")
    if f.dispatch_ms is not None:
        lines.append(f"  dispatch  {w.dispatches:>11} x  {f.dispatch_ms:10.3f} ms")
    if f.distinct_experts is not None:
        lines.append(f"  experts read per MoE layer (expected): {f.distinct_experts:.2f}")
    lines.append(f"floor {f.floor_ms:.3f} ms, {f.bound}-bound")
    if f.floor_over_measured is not None:
        lines.append(f"measured {w.step_ms:.3f} ms: the floor is {f.floor_over_measured:.1%} of it")
        if f.floor_over_measured > 1:
            lines.append("  the floor is above the measured time: a ceiling, the bits or the workload is wrong")
    lines.append("ceilings (calibration):")
    lines += [f"  {name} = {m.value:g} (measured {m.measured_at[:16]}, {_short_method(m.method)}, commit {m.commit[:12]})"
              for name, m in f.ceilings.items()]
    lines.append("assumptions:")
    lines += [f"  - {a}" for a in f.assumptions]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    chunk = args.chunk if args.chunk is not None else (args.context if args.phase == "prefill"
                                                       else 1 + max(args.spec_depth, 0))
    w = Workload(phase=args.phase, batch=args.batch, context=args.context, compute_dtype=args.compute_dtype,
                 chunk=chunk, tp=args.tp, dispatches=args.dispatches, graph=args.graph, step_ms=args.step_ms,
                 spec_depth=args.spec_depth)
    try:
        given = given_bits(args.bits)
        for module in args.family_module:
            load_family_module(module)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ShapeWarning)
            shape = load_shape(args.config, best_effort=args.best_effort)
        for warning in caught:
            print(f"sol-model: warning: {warning.message}", file=sys.stderr)
        floors = sol(shape, given, load_ceilings(args.machine), w)
    except (ShapeError, CeilingError, WorkloadError) as e:
        print(f"sol-model: {e}", file=sys.stderr)
        return 2
    bits = bits_per_class(given)
    if args.json:
        print(json.dumps({"model_type": shape.model_type, "workload": asdict(w), "bits": bits,
                          "floors": asdict(floors)}, indent=2))
    else:
        print(report(shape, w, bits, floors))
    return 0


if __name__ == "__main__":
    sys.exit(main())
