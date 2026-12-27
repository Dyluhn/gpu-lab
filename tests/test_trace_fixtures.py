"""Local trace fixtures and optional TraceLens/HTA integration checks."""
import json
import math
from pathlib import Path

import pytest

from gpu_lab.trace.analyzer import analyze_rocprof_csv_dir, analyze_rocprof_json_file, analyze_torch_traces, union_ns

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "trace" / "fixtures"


@pytest.mark.parametrize("rank", ["0", "1"])
def test_csv_fixtures_match_analytical_ground_truth(rank):
    expected = json.loads((FIXTURES_DIR / "expected_answers.json").read_text())["ranks"][rank]
    result = analyze_rocprof_csv_dir(FIXTURES_DIR / "rocprof")["ranks"][rank]
    for field in ("span_ms", "busy_ms", "busy_pct"):
        assert math.isclose(result[field], expected[field], rel_tol=1e-8)
    assert result["idle_gaps_ms"] == expected["idle_ms"]
    for category, duration in expected["categories_ms"].items():
        assert result["categories_ms"].get(category, 0) == duration


def test_interval_union_avoids_overlap_inflation():
    intervals = [(10050, 10250), (10350, 11150), (11200, 12200), (12300, 14300),
                 (14300, 14800), (14800, 14950), (11800, 12400)]
    assert union_ns(intervals) == 4750
    assert sum(end - start for start, end in intervals) == 5250


@pytest.mark.parametrize("rank", ["0", "1"])
def test_rocprof_json_parses_with_tracelens(rank):
    pytest.importorskip("TraceLens", reason="TraceLens not installed")
    result = analyze_rocprof_json_file(FIXTURES_DIR / "rocprof" / f"rank{rank}" / f"rank{rank}_results.json")
    expected = json.loads((FIXTURES_DIR / "expected_answers.json").read_text())["ranks"][rank]
    assert result["busy_ms"] == expected["busy_ms"]


def test_torch_fixtures_parse_with_tracelens():
    pytest.importorskip("TraceLens", reason="TraceLens not installed")
    from TraceLens.util import PftraceParser
    data = PftraceParser.load_pftrace_data(str(FIXTURES_DIR / "torch" / "rank0_trace.json"))
    assert len(PftraceParser.get_events(data)) == 14


def test_torch_fixtures_overlap_with_hta():
    pytest.importorskip("hta", reason="hta not installed")
    result = analyze_torch_traces(FIXTURES_DIR / "torch" / "rank0_trace.json", FIXTURES_DIR / "torch" / "rank1_trace.json")
    assert math.isclose(result["concurrent_overlap_us"], 500, abs_tol=1)
    assert result["rank1_kernels_us"]["expert_gemm_kernel"] == 2000
