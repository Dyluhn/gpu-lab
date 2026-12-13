"""Describe scheduling differences in Radiance's prompt arrival test without changing verdicts."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import median


def observations(report):
    """Use actual prompt sizes and measured mixed steps, not the requested prefill length."""
    interference = report.get("interference") or {}
    streams = interference.get("streams")
    rows = []
    for i, item in enumerate(interference.get("runs", []), 1):
        phase = item["phase"]
        prompts = phase["requests"].get("prompt_tokens")
        steps = phase.get("counters", {}).get("steps_mixed")
        ttft = item.get("arrival_ttft_ms")
        if prompts is None or steps is None or ttft is None:
            # Older reports may have output IDs and latency without this optional telemetry.
            return []
        if (
            type(streams) is not int
            or streams < 1
            or not isinstance(prompts, list)
            or len(prompts) != streams + 1
            or type(prompts[-1]) is not int
            or prompts[-1] < 1
            or type(steps) is not int
            or steps < 0
            or type(ttft) not in (float, int)
            or not math.isfinite(ttft)
            or ttft <= 0
        ):
            raise ValueError("invalid arrivals in diagnostic report")
        rows.append(
            {
                "run": i,
                "streams": streams,
                "prompt_tokens": prompts[-1],
                "mixed_steps": steps,
                "ttft_ms": ttft,
            }
        )
    return rows


def breakdown(samples, budget=None):
    """Describe every observation. Never discard a slow sample or adjust the original comparison."""
    groups = defaultdict(list)
    for row in samples:
        groups[row["streams"], row["mixed_steps"]].append(row)
    if not groups:
        return None
    result = {
        "groups": [],
        "mixed_step_counts_vary": len({steps for _, steps in groups}) > 1,
    }
    if type(budget) is int and budget > 0:
        result["configured_batch_tokens"] = budget
    for (streams, steps), rows in sorted(groups.items()):
        times = [s["ttft_ms"] for s in rows]
        sizes = [s["prompt_tokens"] for s in rows]
        result["groups"].append(
            {
                "background_streams": streams,
                "mixed_steps": steps,
                "observations": len(times),
                "prompt_tokens_range": [min(sizes), max(sizes)],
                "ttft_ms_median": round(median(times), 4),
                "ttft_ms_range": [min(times), max(times)],
            }
        )
    if result["mixed_step_counts_vary"]:
        result["next_check"] = (
            "Arrival runs have different numbers of mixed steps. Compare actual prompt lengths with "
            "the batch limit and active streams. Run a separate shorter --prefill control and keep this test."
        )
    return result
