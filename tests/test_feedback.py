"""CPU controls for worker input, paired verdicts and interval attribution."""

import math

import pytest

from gpu_lab.feedback.judge import Case, Trial, judge, order
from gpu_lab.feedback.rank import rank_intervals, read_intervals
from gpu_lab.feedback.worker import parse_worker

PCI = "0000:01:00.0"


def sample(**changes):
    case = {
        "id": "unknown/op x512",
        "samples_us": [2.0, 2.01, 1.99],
        "reference": "oracle/v1",
        "error": 0,
        "tolerance": 0,
    }
    case.update(changes)
    return {"schema": 1, "pci": PCI, "cases": [case]}


@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf, True, "1", None])
def test_worker_invalid_time(value):
    with pytest.raises(ValueError, match="positive finite"):
        parse_worker(sample(samples_us=[1, value]), PCI, "candidate")


@pytest.mark.parametrize(
    "change",
    [
        {"error": -1},
        {"error": math.nan},
        {"tolerance": math.inf},
        {"id": ""},
        {"reference": None},
        {"unchecked": True},
        {"samples_us": []},
    ],
)
def test_bad_worker_case(change):
    with pytest.raises(ValueError):
        parse_worker(sample(**change), PCI, "candidate")


def test_worker_identity_and_coverage():
    data = sample()
    with pytest.raises(ValueError, match="selected PCI"):
        parse_worker(data, "0000:02:00.0", "baseline")
    with pytest.raises(ValueError, match="schema"):
        parse_worker(dict(data, schema=True), PCI, "baseline")
    with pytest.raises(ValueError, match="unexpected"):
        parse_worker(dict(data, passed=True), PCI, "baseline")
    with pytest.raises(ValueError, match="unique"):
        parse_worker(dict(data, cases=data["cases"] * 2), PCI, "baseline")
    trial = parse_worker(data, PCI, "baseline")
    assert trial.cases[0].us == 2 and trial.cases[0].uncertainty_pct == pytest.approx(0.5)
    assert judge([trial], 1, False, 2)["verdict"] == "checked"
    gapped = parse_worker(dict(data, gaps=["host fallback"]), PCI, "baseline")
    assert judge([gapped], 1, False, 2)["verdict"] == "incomplete"
    empty = parse_worker(dict(data, cases=[]), PCI, "baseline")
    assert judge([empty], 1, False, 2)["verdict"] == "incomplete"
    fail = parse_worker(sample(error=0.001, samples_us=[]), PCI, "candidate")
    assert judge([trial, fail], 2, True, 2)["verdict"] == "failed"


def runs(us=80, error=0.1, pairs=2):
    return [Trial(arm, [Case("x", 100 if arm == "baseline" else us, "oracle", error)]) for arm in order(pairs, True)]


def test_order_and_negative_controls():
    assert order(2, True) == ["baseline", "candidate", "candidate", "baseline"]
    assert judge(runs()[:3], 2, True, 2)["verdict"] == "incomplete"
    assert judge(runs()[1:], 2, True, 2)["verdict"] == "incomplete"
    assert judge(runs(pairs=1), 1, True, 2)["verdict"] == "inconclusive"
    for count, margin in [(0, 1), (500, 1), (1, 100), (1, math.nan), (1, 0)]:
        with pytest.raises(ValueError):
            judge([], count, True, margin)


@pytest.mark.parametrize(
    "us,error,expected",
    [
        (50, 2, "improved"),
        (120, 2, "regressed"),
        (101, 0.1, "within_margin"),
        (100, 2, "inconclusive"),
        (80, None, "inconclusive"),
        (50, 101, "inconclusive"),
        (math.inf, 0, "incomplete"),
        (None, 0, "incomplete"),
    ],
)
def test_paired_decisions(us, error, expected):
    assert judge(runs(us, error), 2, True, 2)["verdict"] == expected


def test_reversal_missing_or_moved_reference():
    rows = runs()
    rows[2].cases[0] = Case("x", 120, "oracle", 0.1)
    assert judge(rows, 2, True, 2)["verdict"] == "inconclusive"
    for case in [Case("x", 60, "different", 0), Case("missing", 60, "oracle", 0)]:
        rows[1].cases[0] = case
        assert judge(rows, 2, True, 2)["verdict"] == "incomplete"
    rows = runs()
    rows[0].cases *= 2
    assert judge(rows, 2, True, 2)["verdict"] == "incomplete"


def test_one_slowdown_blocks_a_win():
    trials = runs()
    for t in trials:
        t.cases.append(Case("y", 120 if t.arm == "candidate" else 100, "oracle", 0.2))
    result = judge(trials, 2, True, 2)
    assert result["verdict"] == "regressed"
    assert result["counts"]["faster"] == result["counts"]["slower"] == 1
    assert result["cases"][0]["case"] == "y"


def test_rank_handles_same_name_overlap_without_double_count():
    events = [(3, 10, "X"), (0, 6, "X"), (8, 12, "Y"), (14, 18, "Z")]
    ranked = rank_intervals(events)
    assert ranked["busy_ms"] == 16 / 1e6 and ranked["idle_ms"] == 2 / 1e6
    assert ranked["mixed_ms"] == 2 / 1e6
    assert [r["kernel"] for r in ranked["top"]] == ["X", "Z", "Y"]
    assert ranked["top"][0]["active_ms"] == 10 / 1e6
    assert ranked["top"][0]["exclusive_ms"] == 8 / 1e6
    assert ranked["top"][0]["exclusive_pct_busy"] == 50
    with pytest.raises(ValueError):
        rank_intervals([(4, 1, "x")])


def test_csv_refuses_device_mixture(tmp_path):
    path = tmp_path / "trace.csv"
    path.write_text("Start_Timestamp,End_Timestamp,Kernel_Name,Agent_Id\n1,3,x,4\n2,5,y,6\n")
    with pytest.raises(ValueError, match="multiple"):
        read_intervals(path)
    with pytest.raises(ValueError, match="no matching"):
        read_intervals(path, "7")
    assert read_intervals(path, "6") == ([(2, 5, "y")], "6")
