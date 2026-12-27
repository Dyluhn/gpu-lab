"""End-to-end review refuses unrelated evidence and never promotes a partial pass."""

from copy import deepcopy

import pytest

from gpu_lab.feedback.judge import Case, Trial, judge, order
from gpu_lab.feedback.session import save
from gpu_lab.radiance.feedback_review import review


def panel():
    inputs = {"candidate": {"sha256": "b"}, "test.so": {"sha256": "a"}}
    common = {"schema": 1, "library": "test", "identity": {"pci": "0000:01:00.0"}}
    trials = []
    for arm in order(2, True):
        trial = Trial(arm, [Case("case", 10 if arm == "baseline" else 8, "oracle", 1)])
        trial.evidence = {
            "checked": 1,
            "passed": 1,
            "guarded": 1,
            "overruns": 0,
            "failed": 0,
            "diverged": 0,
            "skipped": 0,
            "stale": 0,
            "unserved": 0,
            "vacuous": 0,
        }
        trials.append(trial)
    decision = judge(trials, 2, True, 2)
    records = [t.as_record() for t in trials]
    replay = dict(common, inputs=inputs, action="radiance", trials=records, **decision)
    engine = dict(
        common,
        action="radiance-model",
        model_file={"edge_sha256": "weights"},
        inputs={
            "kernels/test.so": inputs["test.so"],
            "candidate": inputs["candidate"],
            "runtime": {"sha256": "runtime"},
            "config": {"sha256": "single"},
        },
    )
    result = {"positions": 10, "scores_sha256": "score"}
    score = dict(
        engine,
        mode="score",
        baseline=result,
        candidate=result,
        different_positions=0,
        reference={"positions": 10},
        verdict="identical_scores",
    )
    parity = {
        "fixed_requests": 4,
        "fixed_mismatches": 0,
        "background_length_changes": 0,
        "background_prefix_mismatches": 0,
    }
    bench = dict(engine, mode="bench", trials=records, stability=["stable"] * 4, parity=[parity] * 3, **decision)
    return {key: deepcopy(value) for key, value in zip(("replay", "score", "bench"), (replay, score, bench))}


def run_review(directory, reports):
    paths = [directory / f"{key}.json" for key in ("replay", "score", "bench")]
    for path in paths:
        save(path, reports[path.stem])
    return review(*paths)


def test_offline_review_requires_every_gate(tmp_path):
    reports = panel()
    assert run_review(tmp_path, reports)["verdict"] == "improved"
    reports["bench"]["parity"][0]["background_prefix_mismatches"] = 1
    assert run_review(tmp_path, reports)["verdict"] == "inconclusive"
    reports["bench"]["parity"][0]["background_prefix_mismatches"] = 0
    reports["bench"]["stability"][1] = "UNSTABLE"
    assert run_review(tmp_path, reports)["verdict"] == "inconclusive"
    reports["replay"]["where"] = {"M": 4}
    assert run_review(tmp_path, reports)["verdict"] == "incomplete"
    reports["score"]["verdict"] = "failed"
    assert run_review(tmp_path, reports)["verdict"] == "failed"


@pytest.mark.parametrize(
    ("stage", "key"), [("bench", "candidate"), ("score", "kernels/test.so"), ("score", "runtime"), ("bench", "config")]
)
def test_review_does_not_join_incompatible_artifacts(tmp_path, stage, key):
    reports = panel()
    reports[stage]["inputs"][key]["sha256"] = "other"
    with pytest.raises(ValueError):
        run_review(tmp_path, reports)


def test_review_rejects_unrelated_hardware_and_model(tmp_path):
    reports = panel()
    reports["score"]["identity"]["pci"] = "0000:02:00.0"
    with pytest.raises(ValueError, match="hardware"):
        run_review(tmp_path, reports)
    reports = panel()
    reports["bench"]["model_file"] = {"edge_sha256": "other"}
    with pytest.raises(ValueError, match="model"):
        run_review(tmp_path, reports)
