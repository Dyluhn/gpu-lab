"""Rank one device's recorded work without double-counting overlapping intervals."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from gpu_lab.trace.analyzer import categorize, col_val, load_categories, union_ns


def read_intervals(path: Path, agent: str | None = None):
    events = []
    ids = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if None in row or None in row.values():
                raise ValueError("malformed CSV row")
            device = next((row[k] for k in row if k.lower() in {"agent_id", "device_id"}), None)
            ids.add(device)
            if agent is not None and device != agent:
                continue
            start = int(col_val(row, "start_timestamp", "start_ts", "ts"))
            end = int(col_val(row, "end_timestamp", "end_ts"))
            name = col_val(row, "kernel_name", "name").strip()
            events.append((start, end, name))
    if len(ids) > 1 and agent is None:
        raise ValueError("multiple device IDs in trace, select one with --agent")
    if not events:
        raise ValueError("no matching kernel events in the CSV")
    return events, agent if agent is not None else ids.pop()


def rank_intervals(events, limit=10):
    if not events:
        raise ValueError("trace contains no events")
    edges, windows = [], defaultdict(list)
    for start, end, name in events:
        if end <= start or start < 0 or not name:
            raise ValueError(f"invalid kernel interval {start}..{end} for {name!r}")
        edges.extend([(start, 1, name), (end, -1, name)])
        windows[name].append((start, end))
    edges.sort()
    prev = edges[0][0]
    exclusive, active = Counter(), Counter()
    busy = overlap = 0
    for t, change, name in edges:
        dt = t - prev
        if active:
            busy += dt
            if len(active) == 1:
                exclusive[next(iter(active))] += dt
            else:
                overlap += dt
        active[name] += change
        if not active[name]:
            del active[name]
        prev = t
    span = edges[-1][0] - edges[0][0]
    cats = load_categories()
    rows = [
        {
            "kernel": k,
            "category": categorize(k, cats),
            "calls": len(v),
            "active_ms": union_ns(v) / 1e6,
            "exclusive_ms": exclusive[k] / 1e6,
            "exclusive_pct_busy": 100 * exclusive[k] / busy,
        }
        for k, v in windows.items()
    ]
    rows.sort(key=lambda row: (-row["exclusive_ms"], -row["active_ms"], row["kernel"]))
    return {
        "metric": "exclusive time with only this kernel name active in the supplied intervals",
        "events": len(events),
        "kernels": len(rows),
        "span_ms": span / 1e6,
        "busy_ms": busy / 1e6,
        "idle_ms": (span - busy) / 1e6,
        "mixed_ms": overlap / 1e6,
        "top": rows[:limit],
    }


def rank(args):
    if not 1 <= args.top <= 10000:
        raise ValueError("--top must be in 1..10000")
    if args.format == "radiance":
        if args.agent is not None:
            raise ValueError("--agent applies to rocprof-csv")
        from gpu_lab.radiance.feedback_impact import ranked

        result = ranked(args.trace, args.rank, args.top, args.source, args.registry)
    else:
        if args.rank is not None or args.source or args.registry:
            raise ValueError("--rank, --source and --registry apply to radiance")
        events, agent = read_intervals(args.trace, args.agent)
        result = dict(rank_intervals(events, args.top), agent=agent)
    return {"schema": 1, "action": "rank", "format": args.format, **result}
