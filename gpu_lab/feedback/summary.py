"""Offline repeatability check. Never pool mismatched commands, cards, artifacts or case sets."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from statistics import median

from gpu_lab.feedback.judge import Case, Trial, judge
from gpu_lab.feedback.session import load_object


def distribution(values):
    values = sorted(values)
    if not values or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("expected nonnegative finite durations")
    return {
        "median": median(values),
        "p95": values[math.ceil(0.95 * len(values)) - 1],
        "min": values[0],
        "max": values[-1],
    }


def signature(record):
    """The saved rerun excludes its single-use destination and pins the device order."""
    if (
        record.get("schema") != 1
        or record.get("action") not in ("radiance", "run")
        or not record.get("rerun")
        or not record.get("identity")
        or "candidate" not in record.get("inputs", {})
    ):
        raise ValueError("expected completed paired feedback run or radiance results")
    files = {k: v["sha256"] for k, v in record["inputs"].items()}
    if not all(len(h) == 64 and set(h) <= set("0123456789abcdef") for h in files.values()):
        raise ValueError("invalid artifact digest")
    return {
        "command": record["rerun"],
        "action": record["action"],
        "inputs": files,
        "hardware": record["identity"],
        "op": record.get("op"),
        "where": record.get("where"),
        "library": record.get("library"),
        "margin": record["margin_pct"],
        "pairs": record["pairs"],
        "control": record.get("control"),
    }


def checked_rows(record):
    """Recompute decisions from the stored trials, including the per-run uncertainty ranges."""
    trials = []
    for item in record["trials"]:
        trial = Trial(**{**item, "cases": [Case(**c) for c in item["cases"]]})
        if record["action"] == "radiance":
            counts = trial.evidence
            guarded = counts["guarded"]
            if (
                guarded <= 0
                or guarded + counts.get("host_checks", 0) != counts["checked"]
                or counts["passed"] != counts["checked"]
                or any(counts[k] for k in ("overruns", "failed", "diverged", "skipped", "stale", "unserved", "vacuous"))
            ):
                raise ValueError("incomplete device checks in a repeated measurement")
        trials.append(trial)
    computed = judge(trials, record["pairs"], True, record["margin_pct"])
    if (
        computed["verdict"] != record.get("timing_verdict", record["verdict"])
        or computed["cases"] != record["cases"]
        or not computed["cases"]
    ):
        raise ValueError("saved timing decision disagrees with trial evidence")
    return {row["case"]: row for row in computed["cases"]}, {c.key: c.reference for c in trials[0].cases}


def summarize(paths: list[Path]):
    records, measurements, seen = [], [], set()
    expected, reference = {}, {}
    for path in paths:
        data = load_object(path / "result.json" if path.is_dir() else path)
        if data.get("verdict") not in {"within_margin", "improved", "regressed", "inconclusive"}:
            raise ValueError(f"{path} is not a completed comparison ({data.get('verdict')}). Inspect this run first")
        if data["started"] in seen:
            raise ValueError(f"duplicate run at {path}")
        seen.add(data["started"])
        current = signature(data)
        rows, refs = checked_rows(data)
        if expected:
            differences = [key for key in expected if expected[key] != current[key]]
            if differences or refs != reference:
                why = ", ".join(differences) or "cases or references"
                raise ValueError(f"incompatible measurement at {path}: {why}")
        else:
            expected, reference = current, refs
        records.append(data)
        measurements.append(rows)
    if len(records) < 2:
        raise ValueError("supply at least two distinct comparisons")
    cases = []
    for key in measurements[0]:
        rows = [run[key] for run in measurements]
        statuses = Counter(r["status"] for r in rows)
        # One slowdown warrants review. A case must be faster every time to count as a win.
        if statuses["slower"]:
            status = "slower"
        elif len(statuses) == 1:
            status = rows[0]["status"]
        else:
            status = "inconclusive"
        changes = [r["change_pct"] for r in rows]
        cases.append(
            {
                "case": key,
                "status": status,
                "observations": dict(statuses),
                "baseline_us": median(r["baseline_us"] for r in rows),
                "candidate_us": median(r["candidate_us"] for r in rows),
                "change_pct": median(changes),
                "range_pct": [min(changes), max(changes)],
            }
        )
    priority = ["slower", "inconclusive", "faster", "within_margin"]
    cases.sort(key=lambda r: (priority.index(r["status"]), -abs(r["change_pct"])))
    verdicts = Counter(r["verdict"] for r in records)
    counts = Counter(r["status"] for r in cases)
    baseline = "baseline" if expected["action"] == "run" else str(expected["library"]) + ".so"
    identical = expected["inputs"][baseline] == expected["inputs"]["candidate"]
    if identical and (counts["slower"] or counts["faster"]):
        verdict, reason = "inconclusive", "identical artifacts showed a shift in timing"
    elif counts["slower"]:
        verdict, reason = "regressed", "at least one repeated comparison showed a slowdown"
    elif counts["inconclusive"] or verdicts["inconclusive"]:
        verdict, reason = "inconclusive", "a timing range overlaps a boundary or the outcomes varied across runs"
    elif counts["faster"]:
        verdict, reason = "improved", "the same cases improved every time and all others stayed inside the margin"
    else:
        verdict, reason = "within_margin", "every repeated comparison stayed inside the margin"
    durations = {"elapsed_s": distribution(r["elapsed_s"] for r in records)}
    if all("lock_s" in r for r in records):
        durations["lock_s"] = distribution(r["lock_s"] for r in records)
    if all("build" in r for r in records):
        durations["build_s"] = distribution(r["build"]["elapsed_s"] for r in records)
    return {
        "schema": 1,
        "action": "summarize",
        "verdict": verdict,
        "reason": reason,
        "scope": "same measured cases only",
        "runs": len(records),
        "pci": expected["hardware"]["pci"],
        "pairs_per_run": expected["pairs"],
        "margin_pct": expected["margin"],
        "verdicts": dict(verdicts),
        "counts": dict(counts),
        "durations": durations,
        "percentile_method": "nearest rank",
        "cases": cases,
        "rerun": expected["command"],
        "identical_artifacts": identical,
    }
