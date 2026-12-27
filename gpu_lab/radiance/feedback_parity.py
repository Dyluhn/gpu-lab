"""Compare fixed outputs separately from timing-dependent cancellations."""

from __future__ import annotations

from pathlib import Path

from gpu_lab.feedback.session import load_object
from gpu_lab.radiance.feedback_arrival import breakdown, observations


def output_index(report):
    outputs = {}
    for section, field in (
        ("categories", "category"),
        ("concurrency", "streams"),
        ("prefill", "requested_tokens"),
        ("interference", "streams"),
    ):
        groups = report[section]
        arrival = section == "interference"
        if arrival:
            groups = [groups] if groups else []
        for point in groups:
            for i, entry in enumerate(point.get("runs", []), 1):
                run = entry["phase"] if arrival else entry
                answers = run["requests"]["outputs"]
                if arrival and len(answers) != point["streams"] + 1:
                    raise ValueError("expected background streams plus exactly one arrival")
                for j, tokens in enumerate(answers):
                    if not tokens or not all(type(t) is int and t >= 0 for t in tokens):
                        raise ValueError("missing or invalid diagnostic token IDs")
                    early = arrival and j < point["streams"]
                    key = (section, point[field], i, j + 1, early)
                    if key in outputs:
                        raise ValueError(f"duplicate diagnostic request in {section}")
                    outputs[key] = tokens
    if not outputs:
        raise ValueError("no request tokens in diagnostic report")
    return outputs


def compare_outputs(first, other):
    """An extra token at cancellation and a divergence in the common prefix are distinct events."""
    fp = first["workload"]["fingerprint"]
    if not fp or fp != other["workload"]["fingerprint"]:
        raise ValueError("diagnostic workload fingerprints differ")
    a, b = output_index(first), output_index(other)
    if a.keys() != b.keys():
        raise ValueError("missing or additional diagnostic requests")
    result = {
        "fixed_requests": 0,
        "fixed_mismatches": 0,
        "background_requests": 0,
        "background_length_changes": 0,
        "background_prefix_mismatches": 0,
    }
    for key, x in a.items():
        section, point, run, stream, early = key
        result["background_requests" if early else "fixed_requests"] += 1
        if x == b[key]:
            continue
        y = b[key]
        if early and len(x) != len(y):
            result["background_length_changes"] += 1
        mismatch = next((i for i, (u, v) in enumerate(zip(x, y, strict=False)) if u != v), None)
        if early and mismatch is None:
            continue
        field = "background_prefix_mismatches" if early else "fixed_mismatches"
        result[field] += 1
        result.setdefault(
            "first_background_change" if early else "first_fixed_change",
            {
                "section": section,
                "point": point,
                "run": run,
                "stream": stream,
                "token_index": mismatch if mismatch is not None else min(len(x), len(y)),
                "baseline_length": len(x),
                "other_length": len(y),
            },
        )
    return result


def check_reports(a: Path, b: Path):
    reports = [load_object(p) for p in (a, b)]
    if any(r.get("verdict") != "valid" or r.get("problems") for r in reports):
        raise ValueError("need two valid diagnostic reports")
    diff = compare_outputs(*reports)
    arrivals = [observations(report) for report in reports]
    if all(arrivals):
        diff["arrival_scheduling"] = breakdown(arrivals[0] + arrivals[1])
    if diff["fixed_mismatches"]:
        verdict = "failed"
    elif diff["background_prefix_mismatches"] or diff["background_length_changes"]:
        verdict = "inconclusive"
    else:
        verdict = "identical_tokens"
    return {"schema": 1, "action": "radiance-parity", "verdict": verdict, **diff}
