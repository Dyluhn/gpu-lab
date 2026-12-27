"""End-to-end checks of scope, order, promotion, failed trials and score drift."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gpu_lab.cli import main
from gpu_lab.perf import compare, proof, store
from gpu_lab.perf.suite import load
from gpu_lab.workflow.cli import initialize


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "many workloads"
    initialize(folder, "performance")
    return folder


@pytest.fixture
def data(project):
    return json.loads((project / "candidate.json").read_bytes())


def set_metric(data, workload, metric, value, arm="candidate"):
    for row in data["trials"]:
        if row["workload"] == workload and row["arm"] == arm:
            row["metrics"][metric] = value


def invoke(capsys, *args, code=0):
    assert main(list(map(str, args)) + ["--json"]) == code
    captured = capsys.readouterr()
    assert not captured.err
    return json.loads(captured.out)


def test_screen_isolated_even_on_same_source(project, data, capsys):
    store_path = project / "runs/performance"
    plan = invoke(capsys, "perf", "plan", project)
    assert plan["suite_sha256"] == data["suite_sha256"]
    candidate = project / "candidate.json"
    planned = invoke(capsys, "perf", "check", project, "--candidate", candidate, "--dry-run")
    assert planned["selected"] == list(plan["workloads"]) and not store_path.exists()
    result = invoke(capsys, "perf", "screen", project, "--candidate", candidate, "--only", "single")
    assert not result["promoted"] and result["verdict"] == "screened" and not result["report"]
    assert result["untested"] == ["busy", "prompt", "draft", "image"]
    assert len(result["rows"][0]["pair_ratios"]) == 1
    assert not (store_path / "state.json").exists() and not (store_path / "report.html").exists()
    assert "Screen only" in (Path(result["directory"]) / "report.html").read_text()
    with pytest.raises(ValueError, match="screen"):
        compare(project, data, only=["single"])
    subset = dict(data, trials=data["trials"][:2])
    with pytest.raises(ValueError, match="complete pairs"):
        compare(project, subset)
    assert compare(project, subset, only=["single"], screen=True)["verdict"] == "screened"
    assert not (store_path / "state.json").exists()


@pytest.mark.parametrize(
    "goal,workload,metric,value,expected",
    [
        ("interactive", "busy", "step_ms", 1.58, "shortfall"),
        ("interactive", "prompt", "step_ms", 3.25, "regression"),
        ("interactive", "single", "p95_ms", 96, "regression"),
        ("ingestion", "single", "step_ms", 1.25, "regression"),
        ("drafting", "image", "images_per_s", 18, "regression"),
        ("drafting", "image", "p95_ms", 209, "regression"),
        ("multimodal", "draft", "tokens_per_s", 220, "regression"),
        ("mixed", "image", "images_per_s", 22.5, "shortfall"),
    ],
)
def test_independent_goals_no_cancellation(project, data, goal, workload, metric, value, expected):
    set_metric(data, "draft", "tokens_per_s", 271)
    set_metric(data, "prompt", "step_ms", 2.8)
    set_metric(data, "image", "images_per_s", 30)
    set_metric(data, workload, metric, value)
    r = compare(project, data, goal=goal)
    assert (r["verdict"], r["exit_code"]) == (expected, 1)
    assert f"{workload}.{metric}" in r["reason"]
    assert len(r["rows"]) == 8 and len(r["checks"]) == 5 and not r["promoted"]
    assert not (project / "runs/performance/report.html").exists()


def test_correctness_precedes_speed_and_stops_early(project, data):
    data["trials"][1]["error"] = 1
    events = []
    r = compare(project, data, emit=lambda event, **_: events.append(event))
    assert r["verdict"] == "incorrect" and not r["report"]
    assert r["untested"] == ["busy", "prompt", "draft", "image"]
    assert events == ["start", "trial", "trial", "pair", "workload"]
    assert not (project / "runs/performance/state.json").exists()


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "more",
        "duplicate",
        "order",
        "workload",
        "pair",
        "metric",
        "ref",
        "shape",
        "extra",
        "zero",
        "bool",
        "wrong_hash",
        "error",
    ],
)
def test_bad_evidence_never_publishes(project, data, bad):
    first = data["trials"][0]
    if bad == "missing":
        data["trials"].pop()
    if bad == "more":
        data["trials"].append(first)
    if bad == "duplicate":
        data["trials"][2] = data["trials"][1]
    if bad == "order":
        data["trials"][0:2] = reversed(data["trials"][0:2])
    if bad == "workload":
        first["workload"] = "surprise"
    if bad == "pair":
        first["pair"] = True
    if bad == "metric":
        first["metrics"].pop("p95_ms")
    if bad == "ref":
        first["oracle"] = "new oracle"
    if bad == "shape":
        first["conditions"]["concurrency"] = True
    if bad == "extra":
        first["passed"] = True
    if bad == "zero":
        first["metrics"]["step_ms"] = 0
    if bad == "bool":
        first["metrics"]["step_ms"] = True
    if bad == "wrong_hash":
        data["suite_sha256"] = "0" * 64
    if bad == "error":
        first["error"] = -0.5
    with pytest.raises(ValueError):
        compare(project, data)
    assert not (project / "runs").exists()


def test_report_stable_across_losses_then_updated_and_recoverable(project, data, capsys):
    root = project / "runs/performance"
    new = compare(project, data)
    assert new["verdict"] == "improved" and new["promoted"]
    board = root / "report.html"
    original = board.read_bytes()
    original_attempt = Path(new["directory"]) / "report.html"
    snapshot = original_attempt.read_bytes()
    assert b"Synthetic example" in original and b"Alternative floors" in original
    assert b"<script" not in original and b"Content-Security-Policy" in original
    assert compare(project, data)["verdict"] == "shortfall"
    assert board.read_bytes() == original
    assert not compare(project, data, screen=True)["promoted"]
    assert board.read_bytes() == original
    set_metric(data, "single", "step_ms", 0.87)
    set_metric(data, "busy", "step_ms", 1.29)
    data["candidate"] = 'v3 <script> & "q"'
    update = compare(project, data)
    assert update["promoted"] and update["previous"] == new["attempt"]
    second = board.read_bytes()
    assert second != original and original_attempt.read_bytes() == snapshot
    assert b"v3 &lt;script&gt;" in second and b"<script" not in second
    assert all(event["attempt"].encode() in second for event in (new, update))
    board.write_text("interrupted update")
    result = invoke(capsys, "perf", "status", project)
    assert len(result["history"]) == 2 and result["candidate"] == data["candidate"]
    assert board.read_bytes() == second
    Path(update["directory"], "measurements.json").write_text("{}")
    with pytest.raises(ValueError, match="measurements changed"):
        compare(project, data)
    assert board.read_bytes() == second


def test_baseline_slowdown_inside_drift_budget_cannot_fake_a_gain(project, data):
    assert compare(project, data)["promoted"]
    set_metric(data, "single", "step_ms", 1.17, "baseline")
    set_metric(data, "busy", "step_ms", 1.65, "baseline")
    result = compare(project, data)
    assert result["verdict"] == "shortfall"
    assert result["rows"][0]["relative_gain_pct"] > 3
    assert abs(result["rows"][0]["gain_pct"]) < 0.01
    set_metric(data, "busy", "step_ms", 1.99, "baseline")
    assert compare(project, data)["verdict"] == "drift"


def test_prior_wins_prevent_cumulative_losses(project, data):
    set_metric(data, "prompt", "step_ms", 2.5)
    assert compare(project, data)["promoted"]
    for i in (1, 2):
        set_metric(data, "prompt", "step_ms", 2.5 + i * 0.02)
        set_metric(data, "single", "step_ms", 0.94 - i * 0.06)
        set_metric(data, "busy", "step_ms", 1.40 - i * 0.1)
        r = compare(project, data)
        assert r["verdict"] == ("improved" if i == 1 else "regression")
    assert "prompt.step_ms" in r["reason"]


def test_mixed_pairs_do_not_qualify(project, data):
    data["trials"][1]["metrics"]["step_ms"] = 1.2
    r = compare(project, data)
    assert r["verdict"] == "unstable" and r["exit_code"] == 3
    assert r["rows"][0]["gain_pct"] > 10 and r["rows"][0]["worst_pct"] < -5


def test_changed_scope_refused_after_first_attempt(project, data):
    set_metric(data, "busy", "step_ms", 1.58)
    assert compare(project, data)["verdict"] == "shortfall"
    path = project / "performance.toml"
    path.write_text(path.read_text().replace('["single", "busy"]', '["single"]'))
    data["suite_sha256"] = load(project).sha
    with pytest.raises(ValueError, match="contract changed"):
        compare(project, data)
    assert compare(project, data, root=project / "other")["promoted"]


def test_lean_required_fails_closed(project, data, monkeypatch):
    def broken(_):
        raise ValueError("Lean unavailable")

    monkeypatch.setattr(proof, "verify", broken)
    path = project / "performance.toml"
    path.write_text(path.read_text().replace("# require_lean", "require_lean"))
    data["suite_sha256"] = load(project).sha
    r = compare(project, data)
    assert r["verdict"] == "error" and r["proof"]["status"] == "unverified" and not r["report"]
    assert compare(project, data, screen=True)["verdict"] == "screened"


def test_store_writer_is_exclusive(project, data):
    with store.locked(project / "runs/performance"), pytest.raises(ValueError, match="busy"):
        compare(project, data)
    assert compare(project, data)["promoted"]


def test_workflow_includes_a_portable_snapshot(tmp_path, project, capsys):
    out = tmp_path / "check"
    result = invoke(capsys, "run", project, "--out", out)
    assert result["steps"][0]["metrics"]["achieved"] == 2
    assert "steps/compare/report.html" in (out / "report.html").read_text()
    assert (out / "steps/compare/measurements.json").is_file()
    assert result == invoke(capsys, "report", out)
    failed = invoke(capsys, "run", project, "--out", tmp_path / "check2", code=1)
    assert failed["steps"][0]["metrics"]["performance"] == "shortfall"
    workflow = project / "gpu-lab.toml"
    workflow.write_text(workflow.read_text() + '\n[steps.after]\ntool="probe"\ndevice="0"\n')
    assert "after every" in invoke(capsys, "run", project, "--dry-run", code=2)["reason"]


def test_events_and_brief_format(project, capsys):
    args = ["perf", "screen", str(project), "--candidate", str(project / "candidate.json"), "--only", "busy"]
    assert main(args + ["--events"]) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["event"] for e in events] == ["start", "trial", "trial", "pair", "workload", "result"]
    assert events[3]["gain_pct"]["step_ms"] > 0
    assert main(args + ["--brief"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["metrics"] == events[-1]["metrics"]
    assert "single" in info["untested"] and "rows" not in info


def test_observers_cannot_change_evidence_or_decisions(project, data):
    set_metric(data, "image", "images_per_s", 15)

    def observer(event, **payload):
        if event == "start":
            payload["workloads"].clear()
            set_metric(data, "image", "images_per_s", 9999)
        elif event == "trial":
            payload["metrics"].clear()
        elif event == "workload":
            for row in payload["rows"]:
                row["status"] = "gain" if row["target"] else "protected"

    result = compare(project, data, emit=observer)
    assert result["verdict"] == "regression" and not result["promoted"]
    assert next(r["candidate"] for r in result["rows"] if r["key"] == "image.images_per_s") == 15
    assert result["untested"] == []


def test_drift_takes_priority_across_metrics(project, data):
    assert compare(project, data)["promoted"]
    set_metric(data, "busy", "step_ms", 2.0)
    set_metric(data, "image", "images_per_s", 40, "baseline")
    result = compare(project, data)
    assert result["verdict"] == "drift" and result["exit_code"] == 3
    assert "regression" in {row["status"] for row in result["rows"]}
    assert result["promoted"] is False


def test_custom_workflow_store_is_project_relative_and_persistent(project, tmp_path, capsys):
    path = project / "gpu-lab.toml"
    path.write_text(path.read_text() + '\nstore = "../shared history"\n')
    invoke(capsys, "run", project, "--out", tmp_path / "test")
    stable = tmp_path / "shared history/report.html"
    assert stable.is_file() and not (project / "runs/performance").exists()
    first = stable.read_bytes()
    invoke(capsys, "run", project, "--out", tmp_path / "test2", code=1)
    assert stable.read_bytes() == first
