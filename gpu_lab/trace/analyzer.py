#!/usr/bin/env python3
"""Analyze GPU trace time shares and exact busy/idle interval unions."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from gpu_lab.paths import ROOT

DEFAULT_CATEGORIES = ROOT / "trace/categories.json"
CATEGORIES_DIR = ROOT / "trace/categories"


def available_presets() -> List[str]:
    """Return sorted names of shipped category presets in trace/categories/."""
    if not CATEGORIES_DIR.is_dir():
        return []
    return sorted(p.stem for p in CATEGORIES_DIR.glob("*.json"))


def resolve_categories_path(spec: Union[str, Path]) -> Path:
    """Resolve a categories file path or a bare preset name (e.g. 'generic_hip')."""
    raw = str(spec)
    path = Path(spec)
    if raw in available_presets():
        return CATEGORIES_DIR / f"{raw}.json"
    if path.is_file():
        return path
    if raw.endswith(".json") and raw[:-5] in available_presets():
        return CATEGORIES_DIR / raw
    presets = available_presets()
    hint = f" (available presets: {', '.join(presets)})" if presets else ""
    raise ValueError(f"categories file or preset not found: {spec}{hint}")


def load_categories(path: Union[str, Path] = DEFAULT_CATEGORIES) -> List[Tuple[str, str]]:
    """Load ordered [class, regex] rules from a JSON file or shipped preset name; the first matching rule wins."""
    resolved = resolve_categories_path(path)
    try:
        rules = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{resolved}: cannot read categories JSON ({e})") from None
    if not isinstance(rules, list) or not rules:
        raise ValueError(f"{resolved}: categories must be a nonempty list of [class, regex] rules")
    validated: List[Tuple[str, str]] = []
    for idx, rule in enumerate(rules):
        if not isinstance(rule, list) or len(rule) != 2 or not all(isinstance(x, str) and x for x in rule):
            raise ValueError(f"{resolved}: rule {idx}: categories requires [class, regex] string pairs")
        try:
            re.compile(rule[1])
        except re.error as e:
            raise ValueError(f"{resolved}: rule {idx} ({rule[0]!r}): invalid regex {rule[1]!r}: {e}") from None
        validated.append((rule[0], rule[1]))
    return validated


def categorize(name: str, categories=None) -> str:
    """Classify a kernel or transfer using the supplied rules."""
    for cat, rx in load_categories() if categories is None else categories:
        if re.search(rx, name, re.IGNORECASE):
            return cat
    return "other"


def union_ns(intervals: List[Tuple[int, int]]) -> int:
    """Compute exact union of [start, end] nanosecond intervals."""
    if not intervals:
        return 0
    sorted_iv = sorted(intervals, key=lambda x: x[0])
    tot = 0
    cur_s, cur_e = sorted_iv[0]
    for s, e in sorted_iv[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            tot += cur_e - cur_s
            cur_s, cur_e = s, e
    tot += cur_e - cur_s
    return tot


def col_val(row: Dict[str, Any], *candidate_names: str) -> Any:
    """Case-insensitive column lookup in CSV dictionary row."""
    lower_map = {k.lower(): k for k in row}
    for name in candidate_names:
        if name.lower() in lower_map:
            return row[lower_map[name.lower()]]
    raise KeyError(f"None of {candidate_names} found in row keys: {list(row.keys())}")


def load_csv_events(files: List[Union[str, Path]], kind: str = "kernel") -> List[Tuple[int, int, str]]:
    """Load events from CSV files as (start_ns, end_ns, name)."""
    events = []
    for f in files:
        with open(f, mode="r", newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                if None in r or None in r.values():
                    raise ValueError(f"{f}:{reader.line_num}: malformed CSV row")
                s = int(col_val(r, "start_timestamp", "start_ts", "ts"))
                e = int(col_val(r, "end_timestamp", "end_ts"))
                if kind == "kernel":
                    name = str(col_val(r, "kernel_name", "name"))
                else:
                    direction = str(r.get("Direction", r.get("direction", "")))
                    name = f"memcpy {direction}".strip()
                if e <= s or s < 0 or not name.strip():
                    raise ValueError(f"{f}:{reader.line_num}: invalid interval {s}..{e} or empty name")
                events.append((s, e, name))
    return sorted(events, key=lambda x: x[0])


def analyze_events(
    events: List[Tuple[int, int, str]],
    steps: Optional[int] = None,
    rank: Optional[int] = None,
    top_k: int = 20,
    categories=None,
) -> Dict[str, Any]:
    """Perform core span, union busy, overlap, and category analysis on nanosecond events."""
    if not events:
        return {"records": 0, "span_ms": 0.0, "busy_ms": 0.0, "busy_pct": 0.0}

    categories = load_categories() if categories is None else categories
    s0 = min(s for s, _, _ in events)
    s1 = max(e for _, e, _ in events)
    span_ns = s1 - s0

    all_ivs = [(s, e) for s, e, _ in events]
    busy_ns = union_ns(all_ivs)
    sum_durations_ns = sum(e - s for s, e in all_ivs)
    overlap_ns = sum_durations_ns - busy_ns
    idle_ns = max(0, span_ns - busy_ns)

    cats: Dict[str, List[Tuple[int, int]]] = {}
    per_kernel_dur: Dict[str, int] = {}

    for s, e, n in events:
        c = categorize(n, categories)
        cats.setdefault(c, []).append((s, e))
        per_kernel_dur[n] = per_kernel_dur.get(n, 0) + (e - s)

    categories_ms = {c: union_ns(ivs) / 1e6 for c, ivs in sorted(cats.items())}
    top_kernels = sorted(((n, dur / 1e6) for n, dur in per_kernel_dur.items()), key=lambda x: -x[1])[:top_k]

    busy_pct = (100.0 * busy_ns / span_ns) if span_ns > 0 else 0.0

    res: Dict[str, Any] = {
        "records": len(events),
        "span_ms": span_ns / 1e6,
        "busy_ms": busy_ns / 1e6,
        "sum_durations_ms": sum_durations_ns / 1e6,
        "overlap_ms": overlap_ns / 1e6,
        "idle_gaps_ms": idle_ns / 1e6,
        "busy_pct": busy_pct,
        "categories_ms": categories_ms,
        "top_kernels_ms": top_kernels,
    }

    if rank is not None:
        res["rank"] = rank

    if steps and steps > 0:
        res["steps"] = steps
        res["per_step_ms"] = {
            "step": (span_ns / 1e6) / steps,
            "busy": (busy_ns / 1e6) / steps,
            "idle": (idle_ns / 1e6) / steps,
            **{c: t / steps for c, t in categories_ms.items()},
        }

    return res


def analyze_rocprof_csv_dir(
    trace_dir: Union[str, Path],
    copies_file: Optional[Union[str, Path]] = None,
    steps: Optional[int] = None,
    categories=None,
) -> Dict[str, Any]:
    """Analyze a rocprofv3 CSV directory containing rank subdirs or flat CSVs."""
    p = Path(trace_dir)
    rank_dirs = sorted([d for d in p.glob("rank*") if d.is_dir()])

    if rank_dirs:
        # Multi-rank directory
        ranks_output = {}
        for rd in rank_dirs:
            # Extract rank number
            m = re.search(r"rank(\d+)", rd.name)
            rn = int(m.group(1)) if m else None

            k_files = list(rd.glob("*kernel_trace.csv"))
            c_files = list(rd.glob("*memory_copy_trace.csv"))
            if not k_files:
                raise FileNotFoundError(f"No kernel_trace.csv found in {rd}")

            ev = load_csv_events(k_files, "kernel")
            if not ev:
                raise ValueError(f"No kernel events in {rd}")
            if c_files:
                ev = sorted(ev + load_csv_events(c_files, "copy"), key=lambda x: x[0])

            key = str(rn if rn is not None else rd.name)
            if key in ranks_output:
                raise ValueError(f"Ambiguous rank {key} in {p}. Supply one folder per rank")
            ranks_output[key] = analyze_events(ev, steps=steps, rank=rn, categories=categories)

        return {
            "format": "rocprofv3_csv_multirank",
            "ranks": ranks_output,
            "source_dir": str(p),
        }
    else:
        # Flat directory or single file
        k_files = [p] if p.is_file() else list(p.glob("*kernel_trace.csv"))
        c_files = [Path(copies_file)] if copies_file else list(p.glob("*memory_copy_trace.csv")) if p.is_dir() else []

        if not k_files:
            raise FileNotFoundError(f"No kernel_trace.csv found in {trace_dir}")

        ev = load_csv_events(k_files, "kernel")
        if not ev:
            raise ValueError(f"No kernel events in {trace_dir}")
        if c_files:
            ev = sorted(ev + load_csv_events(c_files, "copy"), key=lambda x: x[0])

        single_res = analyze_events(ev, steps=steps, categories=categories)
        return {
            "format": "rocprofv3_csv",
            "results": single_res,
            "source_files": [str(f) for f in k_files + c_files],
        }


def analyze_rocprof_json_file(json_file: Union[str, Path], categories=None) -> Dict[str, Any]:
    """Analyze a rocprofiler-sdk *_results.json file using TraceLens parser."""
    from TraceLens.util import RocprofParser

    jp = Path(json_file)
    data = RocprofParser.load_rocprof_data(str(jp))
    kernel_events = RocprofParser.extract_kernel_events(data)
    memory_events = RocprofParser.extract_memory_events(data)
    metadata = RocprofParser.get_metadata(data)

    ev = []
    for ke in kernel_events:
        ev.append((ke["ts"], ke["ts"] + ke["dur"], ke["name"]))
    for me in memory_events:
        op = me.get("operation", "copy")
        ev.append((me["ts"], me["ts"] + me["dur"], f"memcpy {op}"))

    ev = sorted(ev, key=lambda x: x[0])
    res = analyze_events(ev, categories=categories)
    res["format"] = "rocprofv3_json"
    res["pid"] = metadata.get("pid")
    res["source_file"] = str(jp)
    return res


def analyze_torch_traces(
    rank0_file: Union[str, Path],
    rank1_file: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Analyze one or two actual PyTorch Kineto ranks using HTA."""
    from hta.trace_analysis import TraceAnalysis

    files = {0: str(Path(rank0_file).resolve(strict=True))}
    if rank1_file is not None:
        if Path(rank1_file).samefile(rank0_file):
            raise ValueError("rank traces must be distinct files")
        files[1] = str(Path(rank1_file).resolve(strict=True))
    analyzer = TraceAnalysis(trace_files=files)
    breakdown = analyzer.get_gpu_kernel_breakdown(visualize=False)
    type_df = breakdown[0].set_index("kernel_type")["sum"].to_dict()
    kernel_df = breakdown[1]

    overlap_us = type_df.get("COMPUTATION overlapping MEMORY", 0.0)

    return {
        "format": "torch_kineto_hta",
        "ranks": list(files),
        "kernel_types_us": type_df,
        "concurrent_overlap_us": overlap_us,
        **{f"rank{rank}_kernels_us": kernel_df[kernel_df["rank"] == rank].set_index("name")["sum (us)"].to_dict()
           for rank in files},
    }


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in {"capture", "probe"}:
        from gpu_lab.trace import control

        return (control.capture if argv[0] == "capture" else control.probe)(argv[1:])
    if argv and argv[0] == "analyze":
        argv = argv[1:]
    parser = argparse.ArgumentParser(
        prog="gpu-lab trace",
        description="Analyze GPU activity and overlap from a saved trace.",
        epilog="See 'gpu-lab trace capture --help' for recording and 'gpu-lab trace probe --help' for counters.",
    )
    parser.add_argument("path", help="Path to trace CSV/JSON file or directory")
    parser.add_argument(
        "--categories",
        default=str(DEFAULT_CATEGORIES),
        help="Ordered category rules JSON path or preset name (e.g. generic_hip, radiance, vllm)",
    )
    parser.add_argument("--copies", help="Optional memory_copy_trace.csv path")
    parser.add_argument("--rank1-trace", help="Optional second rank trace for multi-rank torch profiling")
    parser.add_argument("--steps", type=int, help="Decode step count for per-step averaging")
    parser.add_argument("--format", choices=["auto", "csv", "json", "torch"], default="auto")
    parser.add_argument("--output", help="Write analysis report as JSON to this path")

    args = parser.parse_args(argv)
    try:
        categories = load_categories(args.categories)
    except ValueError as e:
        print(f"gpu-lab trace: {e}", file=sys.stderr)
        return 2
    target = Path(args.path)
    if not target.exists():
        parser.error(f"trace not found: {target}")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")

    fmt = args.format
    if fmt == "auto":
        if target.is_file():
            if "torch" in target.name or args.rank1_trace:
                fmt = "torch"
            elif target.name.endswith(".json"):
                fmt = "json"
            else:
                fmt = "csv"
        elif target.is_dir():
            if (target / "torch").exists():
                target = target / "torch"
                fmt = "torch"
            elif (target / "rank0_trace.json").exists() or list(target.glob("*torch*.json")):
                fmt = "torch"
            elif (target / "rocprof").exists():
                target = target / "rocprof"
                fmt = "csv"
            elif any(target.glob("*kernel_trace.csv")) or any(target.glob("rank*/*kernel_trace.csv")):
                fmt = "csv"
            elif results := sorted(target.glob("*results.json*")):
                fmt = "json"
                target = results[0]
            else:
                fmt = "csv"

    try:
        if fmt == "csv":
            report = analyze_rocprof_csv_dir(target, copies_file=args.copies, steps=args.steps, categories=categories)
        elif fmt == "json":
            report = analyze_rocprof_json_file(target, categories=categories)
        elif fmt == "torch":
            if args.rank1_trace:
                r0 = target
                r1 = Path(args.rank1_trace)
            elif target.is_dir():
                r0 = target / "rank0_trace.json"
                r1 = target / "rank1_trace.json" if (target / "rank1_trace.json").is_file() else None
            else:
                r0, r1 = target, None
            report = analyze_torch_traces(r0, r1)
        else:
            raise ValueError(f"Unsupported format: {fmt}")
    except ImportError as e:
        hint = " (rocprofv3 CSVs need neither: --format csv)" if fmt != "csv" else ""
        print(f"gpu-lab trace: the {fmt} reader needs an optional tool that is not installed: {e.name or e}; "
              f"install it with `uv sync --group trace`{hint}", file=sys.stderr)
        return 2

    except (OSError, ValueError, KeyError, csv.Error) as e:
        print(f"gpu-lab trace: {e}", file=sys.stderr)
        return 2

    print(json.dumps(report, indent=2, allow_nan=False))

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote analysis report to {out_p}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
