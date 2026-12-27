"""The judging rules on hand-computed cases: efficiency floor (and a floor above the measurement), the cliff rule,
throughput drop, ratio bars, the overall verdict, merging results and the exit codes."""
from __future__ import annotations

import json

import pytest

from gpu_lab.contract.engine import runner
from gpu_lab.contract.engine.verdict import (FLOOR_ABOVE, Cell, MergeError, at_least, at_most, cliff_cells, drop_cells,
                                     efficiency_cell, merge, verdict)


def statuses(cells):
    return [(c.point, c.status) for c in cells]


def test_cliff_fails_the_edge_where_efficiency_drops_too_far():
    # 0.95 -> 0.93 drops 0.02, 0.93 -> 0.70 drops 0.23 > 0.10, 0.70 -> 0.91 is a rise
    series = [("C=1", 0.95, ""), ("C=2", 0.93, ""), ("C=3", 0.70, ""), ("C=4", 0.91, "")]
    cells = cliff_cells("decode", series, 0.10)
    assert statuses(cells) == [("C=2", "pass"), ("C=3", "fail"), ("C=4", "pass")]
    assert cells[1].value == pytest.approx(0.23)
    assert cells[1].evidence["from"] == "C=2" and "0.230 from C=2" in cells[1].reason


def test_the_live_spec_series_fires_the_cliff_from_4_to_8():
    # radiance 2.1.0, 27B, depth 3 (2026-11-18): 0.758, 0.729, 0.699, 0.671, 0.554 at C 1, 2, 3, 4, 8
    series = [(f"C={c}", e, "") for c, e in ((1, 0.758), (2, 0.729), (3, 0.699), (4, 0.671), (8, 0.554))]
    cells = cliff_cells("spec", series, 0.10)
    assert statuses(cells) == [("C=2", "pass"), ("C=3", "pass"), ("C=4", "pass"), ("C=8", "fail")]
    assert cells[-1].value == pytest.approx(0.117)


def test_cliff_at_exactly_the_bar_passes():
    cells = cliff_cells("decode", [("a", 0.9, ""), ("b", 0.8, "")], 0.10)   # 0.9 - 0.8 = 0.0999...98
    assert statuses(cells) == [("b", "pass")]


def test_cliff_compares_with_the_nearest_measured_point():
    series = [("C=1", 0.95, ""), ("C=2", None, "request failed"), ("C=3", 0.80, "")]
    cells = cliff_cells("decode", series, 0.10)
    assert statuses(cells) == [("C=2", "skip"), ("C=3", "fail")]
    assert cells[0].reason == "request failed" and cells[1].evidence["from"] == "C=1"


def test_cliff_without_any_efficiency_is_skipped():
    cells = cliff_cells("decode", [("a", None, "no SOL"), ("b", None, "no SOL")], 0.1)
    assert statuses(cells) == [("b", "skip")]


def test_throughput_may_not_fall_more_than_the_drop():
    # 100 -> 120 rises; 120 -> 115 is x0.958 (>= 0.95); 115 -> 108 is x0.939 (< 0.95)
    series = [("C=1", 100.0, ""), ("C=2", 120.0, ""), ("C=3", 115.0, ""), ("C=4", 108.0, "")]
    cells = drop_cells("decode", series, 0.05)
    assert statuses(cells) == [("C=2", "pass"), ("C=3", "pass"), ("C=4", "fail")]
    assert cells[2].value == pytest.approx(108 / 115)


def test_efficiency_floor():
    assert efficiency_cell("decode", "C=1", 0.80, 0.80).status == "pass"
    assert efficiency_cell("decode", "C=1", 0.79, 0.80).status == "fail"
    skipped = efficiency_cell("decode", "C=1", None, 0.80, "no SOL inputs")
    assert (skipped.status, skipped.reason) == ("skip", "no SOL inputs")


def test_efficiency_above_one_fails_because_the_instrument_is_wrong():
    cell = efficiency_cell("decode", "C=1", 1.02, 0.80)
    assert (cell.status, cell.reason) == ("fail", FLOOR_ABOVE)


def test_at_least_bar():
    assert at_least("decode", "C=1", "graph_replay", 1.0, 1.0).status == "pass"
    cell = at_least("decode", "C=1", "graph_replay", 0.99, 1.0)
    assert (cell.status, cell.bar) == ("fail", ">= 1.0")
    assert at_least("decode", "C=1", "graph_replay", None, 1.0, "no steps").status == "skip"


def test_p99_over_p50_bar():
    assert at_most("decode", "C=1", "p99_over_p50", 3.0, 3.0).status == "pass"
    assert at_most("decode", "C=1", "p99_over_p50", 3.01, 3.0).status == "fail"
    assert at_most("decode", "C=1", "p99_over_p50", None, 3.0, "no gaps").status == "skip"


def cell(status, point="C=1", rule="efficiency"):
    return Cell("decode", point, rule, status)


def test_verdict_fail_beats_incomplete_beats_pass():
    assert verdict([cell("pass"), cell("pass", "C=2")]) == "pass"
    assert verdict([cell("pass"), cell("skip", "C=2")]) == "incomplete"
    assert verdict([cell("pass"), cell("untested", "C=2")]) == "incomplete"
    assert verdict([cell("skip"), cell("fail", "C=2")]) == "fail"
    assert verdict([]) == "incomplete"


def result(cells, sha="abc"):
    return {"contract": {"name": "full", "sha256": sha}, "cells": [c.to_dict() for c in cells]}


def test_merge_pass_in_one_run_and_skip_in_another_passes():
    off = result([cell("pass", "C=1"), cell("skip", "C=1", "spec")])
    on = result([cell("skip", "C=1"), cell("pass", "C=1", "spec")])
    merged = merge([("off", off), ("on", on)])
    assert {(c.rule, c.status) for c in merged} == {("efficiency", "pass"), ("spec", "pass")}
    assert verdict(merged) == "pass"


def test_merge_a_failure_anywhere_fails():
    merged = merge([("a", result([cell("pass")])), ("b", result([cell("fail")]))])
    assert verdict(merged) == "fail" and merged[0].evidence["from_result"] == "b"


def test_merge_untested_everywhere_is_incomplete():
    merged = merge([("a", result([cell("untested")])), ("b", result([cell("skip")]))])
    assert [c.status for c in merged] == ["untested"] and verdict(merged) == "incomplete"


def test_merge_a_check_left_out_of_one_run_is_covered_by_another():
    whole = Cell("cancel", "*", "*", "untested", reason="not selected (--only)")
    merged = merge([("a", result([whole])), ("b", result([Cell("cancel", "round=1", "settle", "pass")]))])
    assert [(c.point, c.status) for c in merged] == [("round=1", "pass")]
    assert verdict(merge([("a", result([whole])), ("b", result([whole]))])) == "incomplete"


def test_merge_refuses_a_check_measured_under_different_contracts():
    with pytest.raises(MergeError, match="decode was measured under different contract files"):
        merge([("a", result([cell("pass")], "abc")), ("b", result([cell("pass")], "def"))])
    with pytest.raises(MergeError, match="not a contract result"):
        merge([("a", {"cells": "nope"})])


def test_merge_a_tier_file_covers_the_check_the_other_leaves_out():
    soak_left_out = Cell("soak", "*", "*", "untested", reason="engine.soak is absent from the contract")
    decode_left_out = Cell("decode", "*", "*", "untested", reason="engine.decode is absent from the contract")
    full = result([cell("pass"), soak_left_out], "full")
    soak = result([decode_left_out, Cell("soak", "run", "errors", "pass")], "soak")
    assert verdict(merge([("full", full)])) == "incomplete"
    merged = merge([("full", full), ("soak", soak)])
    assert sorted((c.check, c.status) for c in merged) == [("decode", "pass"), ("soak", "pass")]
    assert verdict(merged) == "pass"


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_verdict_command_writes_the_merged_result(tmp_path):
    full = write(tmp_path, "full.json", result([cell("pass"), Cell("soak", "*", "*", "untested")], "f"))
    soak = write(tmp_path, "soak.json", result([Cell("decode", "*", "*", "untested"),
                                                Cell("soak", "run", "errors", "fail")], "s"))
    out = tmp_path / "merged.json"
    assert runner.main(["verdict", full, soak, "--out", str(out)]) == 1
    merged = json.loads(out.read_text(encoding="utf-8"))
    assert merged["sources"] == [{"path": full, "contract": {"name": "full", "sha256": "f"}},
                                 {"path": soak, "contract": {"name": "full", "sha256": "s"}}]
    assert (merged["verdict"], merged["counts"]["fail"], merged["counts"]["pass"]) == ("fail", 1, 1)
    assert {(c["check"], c["status"]) for c in merged["cells"]} == {("decode", "pass"), ("soak", "fail")}


def test_verdict_command_exit_codes(tmp_path, capsys):
    ok, bad, half = (write(tmp_path, n, result(c)) for n, c in
                     (("ok.json", [cell("pass")]), ("bad.json", [cell("fail")]), ("half.json", [cell("skip")])))
    assert runner.main(["verdict", ok]) == 0
    assert runner.main(["verdict", ok, bad]) == 1
    assert runner.main(["verdict", half]) == 3
    assert runner.main(["verdict", ok, half]) == 0
    other = write(tmp_path, "other.json", result([cell("pass")], sha="def"))
    assert runner.main(["verdict", ok, other]) == 2
    assert runner.main(["verdict", str(tmp_path / "absent.json")]) == 2
    assert "verdict: pass" in capsys.readouterr().out
