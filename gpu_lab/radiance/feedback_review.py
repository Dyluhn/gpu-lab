"""Join saved kernel, score and engine results without promoting any artifact."""

from __future__ import annotations

from pathlib import Path

from gpu_lab.feedback.session import load_object
from gpu_lab.feedback.summary import checked_rows


def read_result(path: Path, mode):
    data = load_object(path / "result.json" if path.is_dir() else path)
    action = "radiance-model" if mode else "radiance"
    if (
        data.get("schema") != 1
        or data.get("action") != action
        or data.get("mode") != mode
        or not data.get("library")
        or not data.get("identity")
        or "candidate" not in data.get("inputs", {})
    ):
        raise ValueError(f"expected a paired {mode or 'kernel replay'} result in {path}")
    return data


def verify_identity(replay, score, bench):
    library = replay["library"]
    baseline = replay["inputs"][library + ".so"]["sha256"]
    candidate = replay["inputs"]["candidate"]["sha256"]
    if not baseline or not candidate or baseline == candidate:
        raise ValueError("need a distinct candidate for an end-to-end review")
    for run in (score, bench):
        files = run["inputs"]
        if (
            run["library"] != library
            or files["candidate"]["sha256"] != candidate
            or files["kernels/" + library + ".so"]["sha256"] != baseline
        ):
            raise ValueError("the runs use different libraries or candidate bytes")
        if run["identity"] != replay["identity"]:
            raise ValueError("the hardware or driver identities differ")
        for key, item in replay["inputs"].items():
            if key.endswith(".so") and files["kernels/" + key]["sha256"] != item["sha256"]:
                raise ValueError(f"{key} differs between kernel and model trials")
    if not score.get("model_file") or score["model_file"] != bench["model_file"]:
        raise ValueError("model file identity differs between score and bench")
    if any(k not in score["inputs"] for k in ("config", "runtime")):
        raise ValueError("missing offline configuration or runtime identity")

    def inputs(run):
        return {
            k: v["sha256"]
            for k, v in run["inputs"].items()
            if k in {"config", "runtime", "machine"} or k.endswith(".so")
        }

    if inputs(score) != inputs(bench):
        raise ValueError("runtime, config, calibration or plugin mismatch between score and bench")
    return candidate


def review(replay_path, score_path, bench_path):
    replay = read_result(replay_path, None)
    score = read_result(score_path, "score")
    bench = read_result(bench_path, "bench")
    candidate = verify_identity(replay, score, bench)
    results = {"replay": replay, "score": score, "bench": bench}
    output = {
        "schema": 1,
        "action": "radiance-review",
        "library": replay["library"],
        "candidate_sha256": candidate,
        "scope": "recorded cases, score positions and offline diagnostic workload only",
        "checks": {k: v["verdict"] for k, v in results.items()},
        "pci": replay["identity"]["pci"],
        "reference_vs_baseline": score.get("reference_vs_baseline", {"status": "unknown"}),
        "positions": score.get("candidate", {}).get("positions"),
        "score_changes": score.get("different_positions"),
        "stability": bench.get("stability"),
        "kernel_cases": replay.get("counts"),
        "engine_cases": bench.get("counts"),
    }
    for status in ("failed", "regressed", "error", "interrupted", "incomplete"):
        for label, run in results.items():
            if run["verdict"] == status:
                return dict(output, verdict=status, reason=f"{label}: {run.get('reason', status)}")
    if score["verdict"] != "identical_scores" or score.get("different_positions") != 0:
        return dict(output, verdict="incomplete", reason="missing parity check on score records")
    if (
        not score["candidate"].get("scores_sha256")
        or score["candidate"] != score["baseline"]
        or not output["positions"]
        or output["positions"] != score["reference"]["positions"]
    ):
        raise ValueError("score result contradicts its recorded metrics")
    if replay.get("where"):
        return dict(output, verdict="incomplete", reason="repeat kernel timing without --where for broader coverage")
    checked_rows(replay)
    parity = bench.get("parity", [])
    if (
        not parity
        or len(parity) + 1 != len(bench["trials"])
        or any(not d["fixed_requests"] or d["fixed_mismatches"] for d in parity)
    ):
        return dict(output, verdict="incomplete", reason="missing or inconsistent fixed-output parity evidence")
    output["fixed_requests_per_comparison"] = min(d["fixed_requests"] for d in parity)
    output["variable_background"] = any(
        d["background_length_changes"] or d["background_prefix_mismatches"] for d in parity
    )
    if bench.get("arrival_scheduling"):
        output["arrival_scheduling"] = bench["arrival_scheduling"]
    if len(bench.get("stability", [])) != len(bench["trials"]):
        return dict(output, verdict="incomplete", reason="missing timing stability evidence")
    for label, run in (("bench", bench), ("replay", replay)):
        if run["verdict"] not in {"improved", "within_margin"}:
            return dict(output, verdict="inconclusive", reason=f"{label}: {run['reason']}")
    if output["variable_background"] or any(v != "stable" for v in bench["stability"]):
        return dict(output, verdict="inconclusive", reason="variable background output or unstable measurements")
    checked_rows(bench)
    reason = (
        "measured improvement on the offline workload with identical score records"
        if bench["verdict"] == "improved"
        else "the offline workload stayed inside the margin"
    )
    return dict(output, verdict=bench["verdict"], reason=reason)
