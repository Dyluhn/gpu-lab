"""Pure, engine-independent judgments. Latency changes are signed, lower is better."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from statistics import median


@dataclass(frozen=True)
class Case:
    key: str
    us: float | None
    reference: str
    uncertainty_pct: float | None = None
    kernel: str = ""
    library: str = ""
    details: dict = field(default_factory=dict)


@dataclass
class Trial:
    arm: str
    cases: list[Case]
    failures: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)

    def as_record(self):
        return asdict(self)


def order(pairs: int, compare: bool):
    """Keep the baseline first in pair one and reverse every other pair to expose order effects."""
    if not compare:
        return ["baseline"]
    return [arm for i in range(pairs) for arm in (("candidate", "baseline") if i % 2 else ("baseline", "candidate"))]


def _row(key: str, base: list[Case], candidate: list[Case], margin: float):
    changes, bounds = [], []
    for a, b in zip(base, candidate, strict=True):
        ratio = b.us / a.us
        changes.append((ratio - 1) * 100)
        # Envelope of the reported per-run ranges, NOT a confidence interval for the difference.
        if a.uncertainty_pct is None or b.uncertainty_pct is None:
            continue
        a_err, b_err = a.uncertainty_pct / 100, b.uncertainty_pct / 100
        if 0 <= a_err < 1 and 0 <= b_err < 1:
            bounds.append(
                ((ratio * (1 - b_err) / (1 + a_err) - 1) * 100, (ratio * (1 + b_err) / (1 - a_err) - 1) * 100)
            )
    result = {
        "case": key,
        "baseline_us": median(c.us for c in base),
        "candidate_us": median(c.us for c in candidate),
        "change_pct": median(changes),
        "pairs_pct": changes,
        "status": "inconclusive",
        "baseline_kernel": base[0].kernel,
        "candidate_kernel": candidate[0].kernel,
    }
    if len(bounds) == len(changes):
        low, high = min(v[0] for v in bounds), max(v[1] for v in bounds)
        result["envelope_pct"] = [low, high]
        if len(bounds) >= 2:
            if low > margin:
                result["status"] = "slower"
            elif high < -margin:
                result["status"] = "faster"
            elif low >= -margin and high <= margin:
                result["status"] = "within_margin"
    return result


def _problem(status, reasons):
    return {"verdict": status, "reason": reasons[0], "issues": reasons, "cases": []}


def judge(trials: list[Trial], pairs: int, compare: bool, margin: float) -> dict:
    """Never turn missing coverage, a failed reference or an uncertain timing into a win."""
    if not math.isfinite(margin) or not 0 < margin < 100 or not 1 <= pairs <= 50:
        raise ValueError("need 1..50 pairs and a finite margin between 0 and 100 percent")
    failures = [f"{t.arm}: {why}" for t in trials for why in t.failures]
    if failures:
        return _problem("failed", failures)
    gaps = [f"{t.arm}: {why}" for t in trials for why in t.gaps]
    if gaps:
        return _problem("incomplete", gaps)
    if [t.arm for t in trials] != order(pairs, compare):
        return _problem("incomplete", ["missing or misordered trials"])
    indexed = []
    for trial in trials:
        by_key = {c.key: c for c in trial.cases}
        if not by_key or len(by_key) != len(trial.cases):
            return _problem("incomplete", [f"{trial.arm}: no cases or duplicate case IDs"])
        if indexed and by_key.keys() != indexed[0].keys():
            diff = sorted(by_key.keys() ^ indexed[0].keys())
            return _problem("incomplete", [f"{trial.arm}: coverage changed at {k}" for k in diff])
        for key, c in by_key.items():
            if not c.reference or (indexed and indexed[0][key].reference != c.reference):
                return _problem("incomplete", [f"reference or tolerance changed for {key}"])
            if c.us is None or not math.isfinite(c.us) or c.us <= 0:
                return _problem("incomplete", [f"no valid device time for {key}"])
        indexed.append(by_key)
    if not compare:
        cases = [
            {
                "case": c.key,
                "baseline_us": c.us,
                "uncertainty_pct": c.uncertainty_pct,
                "library": c.library,
                "kernel": c.kernel,
            }
            for c in trials[0].cases
        ]
        return {
            "verdict": "checked",
            "reason": "reference checks passed, baseline only",
            "cases": sorted(cases, key=lambda x: -x["baseline_us"]),
        }
    rows = []
    for key in indexed[0]:
        sets = [[d[key] for d, t in zip(indexed, trials) if t.arm == arm] for arm in ("baseline", "candidate")]
        rows.append(_row(key, *sets, margin))
    statuses = ("slower", "inconclusive", "faster", "within_margin")
    counts = {s: sum(row["status"] == s for row in rows) for s in statuses}
    rows.sort(key=lambda r: (statuses.index(r["status"]), -abs(r["change_pct"])))
    if counts["slower"]:
        verdict, reason = "regressed", f"{counts['slower']} case(s) exceeded the slowdown margin"
    elif counts["inconclusive"]:
        verdict, reason = "inconclusive", "not enough pairs or overlapping timing ranges"
    elif counts["faster"]:
        verdict, reason = "improved", "faster cases and all others inside the margin"
    else:
        verdict, reason = "within_margin", "all paired timing ranges inside the margin"
    return {
        "verdict": verdict,
        "reason": reason,
        "cases": rows,
        "counts": counts,
        "margin_pct": margin,
        "pairs": pairs,
        "metric": "100 * (candidate_us / baseline_us - 1), negative is faster",
    }
