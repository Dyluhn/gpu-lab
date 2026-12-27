"""Parse the cumulative per-rank tables from Radiance profile-ops.

A profiled run has extra barriers. Rank its operations for investigation and
use a separate unprofiled run for throughput. Never merge ranks or host clocks.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

HEADER = re.compile(r"^per-op timing, rank ([0-9]+)\.")
ROW = re.compile(
    r"\s+(\d+)\s+(\d+\.\d+)\s+[\d.]+\s+(dev|host)\s+(?:-|[\d.]+)\s+(?:-|[\d.]+)"
    r"\s+(\w+)\s+(.*?)\s+#(\d+)(?:\s+.*)?"
)
TOTAL = re.compile(r"\s+total\s+([\d.]+)\s+\(waited ([\d.]+) ms besides\)\s*")


def read_profiles(lines):
    """Refuse truncated dumps and reset counters, including concatenated runs."""
    dumps = defaultdict(list)
    rank, rows = None, None
    for lineno, line in enumerate(lines, 1):
        line = line.rstrip()
        if match := HEADER.match(line):
            if rank is not None:
                raise ValueError(f"line {lineno}: nested or unfinished profile")
            rank = int(match[1])
        elif rank is not None:
            if rows is None:
                if line.split() == [
                    "calls",
                    "total",
                    "ms",
                    "us/call",
                    "site",
                    "join",
                    "us",
                    "wait",
                    "us",
                    "op",
                    "/",
                    "geometry",
                ]:
                    rows = {}
                continue
            if total := TOTAL.fullmatch(line):
                if not rows:
                    raise ValueError("empty profile")
                reported = round(1000 * float(total[1]))
                if abs(reported - sum(row[-1] for row in rows.values())) > (len(rows) + 1) / 2 + 1:
                    raise ValueError(f"line {lineno}: profile rows do not add up to reported total")
                dumps[rank].append((rows, float(total[2])))
                rank, rows = None, None
                continue
            m = ROW.fullmatch(line)
            if not m or m[6] in rows:
                raise ValueError(f"line {lineno}: missing, duplicate or invalid profile row")
            calls, ms, site, op, geometry, index = m.groups()
            rows[index] = (site, op, " ".join(geometry.split()), int(calls), round(1000 * float(ms)))
    if rank is not None or not dumps:
        raise ValueError("no complete per-op profile or incomplete final table")
    return dumps


def rank_profile(path: Path, rank: int | None, limit: int | None):
    with path.open(encoding="utf8", errors="replace") as stream:
        dumps = read_profiles(stream)
    if rank is None:
        if len(dumps) != 1:
            raise ValueError(f"select one --rank from {sorted(dumps)}")
        rank = next(iter(dumps))
    if rank not in dumps:
        raise ValueError(f"rank {rank} absent from profile")
    tables = dumps[rank]
    prev, waited = {}, 0.0
    for rows, delay in tables:
        if not rows.keys() >= prev.keys() or delay < waited:
            raise ValueError("profile lost rows or reset counters")
        for k, before in prev.items():
            after = rows[k]
            if (
                before[:3] != after[:3]
                or after[3] < before[3]
                or after[4] < before[4]
                or (after[3] == before[3] and after[4] != before[4])
            ):
                raise ValueError(f"op #{k} changed identity or counters reset")
        prev, waited = rows, delay
    first, start_wait = tables[0] if len(tables) > 1 else ({}, 0.0)
    detail = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for k, (site, op, geom, calls, us) in prev.items():
        if k in first:
            calls -= first[k][3]
            us -= first[k][4]
        if calls:
            amounts = detail[(site, op)][geom]
            amounts[0] += calls
            amounts[1] += us
    ranked = {"dev": [], "host": []}
    totals = {"dev": 0, "host": 0}
    for (site, op), cases in detail.items():
        shapes = sorted(cases.items(), key=lambda item: (-item[1][1], item[0]))
        calls = sum(c for c, _ in cases.values())
        us = sum(t for _, t in cases.values())
        totals[site] += us
        ranked[site].append(
            {
                "op": op,
                "calls": calls,
                "us_per_call": us / calls,
                "ms": us / 1000,
                "geometries": len(cases),
                "hottest": shapes[0][0],
                "hottest_ms": shapes[0][1][1] / 1000,
            }
        )
    if not totals["dev"]:
        raise ValueError("no timed device activity between profile snapshots")
    for site, entries in ranked.items():
        entries.sort(key=lambda r: (-r["ms"], r["op"]))
        for row in entries:
            row["pct_of_site"] = (100000 * row["ms"] / totals[site]) if totals[site] else None
    return {
        "rank": rank,
        "snapshots": len(tables),
        "window": "last minus first" if first else "cumulative since start, includes cold costs",
        "metric": "summed profiled op time by site, includes synchronization effects",
        "device_ms": totals["dev"] / 1000,
        "host_ms": totals["host"] / 1000,
        "waited_ms": round(waited - start_wait, 3),
        "operations": len(ranked["dev"]),
        "top": ranked["dev"][:limit],
        "host_top": ranked["host"][:limit],
    }
