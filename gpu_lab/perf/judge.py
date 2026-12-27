"""Exact decisions over paired observations. Positive change always means better."""

from __future__ import annotations

from fractions import Fraction
from statistics import median

from gpu_lab.feedback.judge import order
from gpu_lab.perf.suite import (
    digest,
    fields,
    integer,
    metrics,
    positive,
    require,
    thresholds,
    validate_policy,
)


def exact(x):
    return Fraction(str(x))


def gain(value, higher):
    return (value - 1) * (100 if higher else -100)


def validate_trial(suite, name, row, pair, arm):
    """Reject invalid observations before spending more time on a different input."""
    w = suite.workloads[name]
    fields(row, {"workload", "pair", "arm", "metrics", "oracle", "error", "conditions"}, name=name)
    integer(row["pair"], 1, suite.cfg["pairs"], "pair")
    require(
        row["workload"] == name and row["pair"] == pair and row["arm"] == arm,
        f"{name} needs interleaved alternating pairs in order",
    )
    require(row["oracle"] == w["oracle"], f"{name} correctness reference changed")
    require(digest(row["conditions"]) == digest(w["conditions"]), f"{name} workload conditions changed")
    positive(row["error"], f"{name} error", zero=True)
    fields(row["metrics"], metrics(w), name=f"{name} metrics")
    for k, v in row["metrics"].items():
        positive(v, f"{name}.{k}")


def pairs_for(suite, name, trials, count):
    """Validate the entire import before any execution, even if both arms made the same mistake."""
    expected = order(count, True)
    require(len(trials) == len(expected), f"{name} needs {count} complete pairs")
    paired = []
    for i, (row, arm) in enumerate(zip(trials, expected, strict=True)):
        validate_trial(suite, name, row, i // 2 + 1, arm)
        if i % 2 == 0:
            paired.append({})
        paired[-1][arm] = row
    return paired


def assess_metric(plan, name, metric, pairs, previous):
    """A strong result on one metric cannot offset a weak result on another."""
    cfg = plan["workloads"][name]
    higher = plan["directions"][metric] == "higher"
    target = name in plan["targets"] and metric == cfg["metric"]
    baseline = [exact(p["baseline"]["metrics"][metric]) for p in pairs]
    candidate = [exact(p["candidate"]["metrics"][metric]) for p in pairs]
    ratios = [c / b for c, b in zip(candidate, baseline, strict=True)]
    key = name + "." + metric
    old = previous.get(key)
    anchor = exact(old["best"]) if old else Fraction(1)
    origin = exact(old["baseline"]) if old else median(baseline)
    base_shift = abs(median(baseline) / origin - 1) * 100
    pick = max if higher else min
    require(anchor == pick(anchor, 1), "best ratio is weaker than the reference")
    absolute = exact(old["absolute"]) if old else None
    if absolute is not None:
        require(absolute > 0 and absolute == pick(origin, absolute), "best median is weaker than the reference")
    # A slower reference can inflate a relative gain even inside the allowed
    # drift range. Require improvement over actual accepted medians as well.
    relative = [gain(r / anchor, higher) for r in ratios]
    changes = (
        [min(delta, gain(value / absolute, higher)) for value, delta in zip(candidate, relative, strict=True)]
        if absolute is not None
        else relative
    )
    low, high = min(changes), max(changes)
    minimum, loss = thresholds(plan, name, metric)
    floor = -exact(loss)
    need = exact(minimum) if target else floor
    if base_shift > exact(plan["max_drift_pct"]):
        status = "drift"
    elif high < floor:
        status = "regression"
    elif low < floor:
        status = "unstable"
    elif low >= need:
        status = "gain" if target else "protected"
    elif high < need:
        status = "shortfall"
    else:
        status = "unstable"
    # Monotone per-measurement anchors prevent compounding small losses across winners.
    binding = pick(b * anchor for b in baseline)
    if absolute is not None:
        binding = pick(binding, absolute)
    budget = binding * (1 + (need if higher else -need) / 100)
    best = pick(anchor, median(ratios))
    next_absolute = pick(absolute or origin, median(candidate))
    return {
        "key": key,
        "workload": name,
        "metric": metric,
        "direction": "higher" if higher else "lower",
        "target": target,
        "status": status,
        "baseline": float(median(baseline)),
        "baseline_exact": str(median(baseline)),
        "candidate": float(median(candidate)),
        "candidate_exact": str(median(candidate)),
        "reference_gain_pct": float(gain(median(ratios), higher)),
        "gain_pct": float(median(changes)),
        "worst_pct": float(low),
        "best_pct": float(high),
        "required_pct": float(need),
        "shortfall_pct": float(max(0, need - low)),
        "drift_pct": float(base_shift),
        "anchor_ratio": str(anchor),
        "initial_baseline": str(origin),
        "pair_ratios": [str(r) for r in ratios],
        "pair_gains_pct": [float(delta) for delta in changes],
        "relative_gain_pct": float(median(relative)),
        "absolute_anchor": str(absolute) if absolute is not None else None,
        "budget_exact": str(budget),
        "budget": float(budget),
        "next_absolute": str(next_absolute),
        "next_best": str(best),
    }


def assess_workload(plan, name, pairs, anchors):
    w = plan["workloads"][name]
    errors = [row["error"] for p in pairs for row in p.values()]
    largest = max(errors)
    quality = {
        "workload": name,
        "max_error": largest,
        "limit": w["max_error"],
        "passed": exact(largest) <= exact(w["max_error"]),
    }
    # Keep incorrect raw observations for diagnosis, but never turn them into gains.
    rows = [assess_metric(plan, name, m, pairs, anchors) for m in metrics(w)] if quality["passed"] else []
    return quality, rows


HINTS = {
    "regression": "Restore this protected metric before chasing a larger gain elsewhere.",
    "unstable": "Pairs straddle a limit. Inspect run order, load and individual samples.",
    "drift": "Baseline moved beyond the allowed drift. Recheck the machine and immutable build.",
    "shortfall": "This required workload missed its gain. Profile it alongside the faster workloads.",
}


def decision(plan, rows, checks, *, screen):
    validate_policy(plan)
    require(
        plan["targets"] and plan["targets"] == plan["goals"][plan["goal"]], "inconsistent performance targets"
    )
    failures = [q for q in checks if not q["passed"]]
    if failures:
        bad = failures[0]
        return "incorrect", 1, f"{bad['workload']} failed the correctness check", "Fix correctness first.", bad
    for status, code in (("drift", 3), ("regression", 1), ("unstable", 3), ("shortfall", 1)):
        if blocked := [r for r in rows if r["status"] == status]:
            row = max(blocked, key=lambda r: r["drift_pct"] if status == "drift" else r["shortfall_pct"])
            why = (
                f"baseline drift {row['drift_pct']:.3g}% exceeds {plan['max_drift_pct']}%"
                if status == "drift"
                else f"worst pair {row['worst_pct']:+.3g}% needs {row['required_pct']:+.3g}%"
            )
            blocker = {k: row[k] for k in ("workload", "metric", "status", "shortfall_pct", "drift_pct")}
            return status, code, f"{row['key']} {why}", HINTS[status], blocker
    if screen:
        return (
            "screened",
            0,
            "Selected diagnostic comparisons passed.",
            "Run a fresh full check to qualify.",
            None,
        )
    expected = {name + "." + metric for name, w in plan["workloads"].items() for metric in metrics(w)}
    require({r["key"] for r in rows} == expected and len(rows) == len(expected), "metric coverage changed")
    require(all(r["status"] in {"gain", "protected"} for r in rows), "unsupported performance outcome")
    require(
        {q["workload"] for q in checks} == set(plan["workloads"]) and len(checks) == len(plan["workloads"]),
        "missing workload coverage",
    )
    require({r["workload"] for r in rows if r["target"]} == set(plan["targets"]), "missing target coverage")
    require(all(len(r["pair_ratios"]) == plan["pairs"] for r in rows), "missing measured pairs")
    return (
        "improved",
        0,
        "All requested gains and protections held in every pair.",
        "Review the recorded evidence.",
        None,
    )
