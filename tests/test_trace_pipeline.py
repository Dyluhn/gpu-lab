"""Generic trace categories, busy/idle reporting and command-line capture tests."""
import csv
import json
import shlex
from pathlib import Path
import subprocess
import sys

import pytest

from gpu_lab.trace.analyzer import analyze_events, analyze_rocprof_csv_dir, categorize, load_categories

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "trace" / "fixtures"
TRACE_STEP_SH = ROOT / "trace" / "trace_step.sh"


@pytest.mark.parametrize("fixture", sorted((FIXTURES_DIR / "engines").glob("*.csv")), ids=lambda p: p.stem)
def test_engine_kernel_names_classify_with_under_five_percent_other_time(fixture):
    rows = list(csv.DictReader(fixture.open()))
    total = other = 0
    for row in rows:
        category = categorize(row["Kernel_Name"])
        assert category == row["Expected_Category"]
        duration = int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
        total += duration
        if category == "other":
            other += duration
    assert other / total < 0.05


def test_categories_file_contains_generic_operation_classes():
    assert {name for name, _ in load_categories()} == {
        "gemm", "attention", "moe", "linear-attention/recurrent", "norm-elementwise",
        "collective", "copy-memset", "sampling", "other",
    }


def test_categories_override_applies_to_cli(tmp_path):
    categories = tmp_path / "categories.json"
    categories.write_text(json.dumps([["custom", ".*"]]))
    proc = subprocess.run([str(ROOT / "bin" / "trace-analyze"), str(FIXTURES_DIR / "rocprof"),
                           "--categories", str(categories)], capture_output=True, text=True, check=True)
    assert set(json.loads(proc.stdout)["ranks"]["1"]["categories_ms"]) == {"custom"}


def test_unknown_kernel_remains_other():
    assert categorize("unclassified_kernel") == "other"


def test_rank_busy_report_has_no_experiment_verdict():
    result = analyze_events([(0, 10, "gemm"), (5, 15, "gemm"), (20, 25, "memcpy")], rank=1)
    assert result["busy_ms"] == 20 / 1e6
    assert result["idle_gaps_ms"] == 5 / 1e6
    assert result["busy_pct"] == 80
    assert "h9_evaluation" not in result


def test_per_step_time_is_averaged():
    result = analyze_events([(0, 2000000, "gemm")], steps=2)
    assert result["per_step_ms"]["gemm"] == 1


def test_trace_step_analyzes_csv():
    proc = subprocess.run([str(TRACE_STEP_SH), "analyze", str(FIXTURES_DIR / "rocprof")],
                          capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout)["ranks"]["1"]["busy_ms"] == 4.75


def test_trace_capture_requires_target_command(tmp_path):
    proc = subprocess.run([str(TRACE_STEP_SH), "capture", "--out-dir", str(tmp_path)], capture_output=True, text=True)
    assert proc.returncode != 0
    assert "target command" in proc.stderr


def test_trace_capture_dry_run_preserves_command_arguments(tmp_path):
    proc = subprocess.run([str(TRACE_STEP_SH), "capture", "--out-dir", str(tmp_path), "--dry-run", "--",
                           "some-engine", "--model", "model with spaces"], capture_output=True, text=True, check=True)
    command = shlex.split(proc.stdout.split("Dry run: ", 1)[1])
    assert command[:4] == [str(ROOT / "bin/gpu-guard"), "run", "--", "rocprofv3"]
    assert command[-3:] == ["some-engine", "--model", "model with spaces"]


def test_guidellm_requires_model():
    proc = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "run_guidellm.py"),
                           "--endpoint", "http://localhost/v1", "--output-dir", "reports", "--dry-run"],
                          capture_output=True, text=True)
    assert proc.returncode != 0
    assert "model is required" in proc.stderr


def test_guidellm_uses_explicit_target_and_output(tmp_path):
    proc = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "run_guidellm.py"),
                           "--model", "test-model", "--endpoint", "http://localhost/v1",
                           "--output-dir", str(tmp_path), "--dry-run"], capture_output=True, text=True, check=True)
    assert "--model test-model" in proc.stdout
    assert f"--output-path {tmp_path}" in proc.stdout
