"""Exercise the actual optional kernel checker, including deliberately false claims."""

from __future__ import annotations

import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from gpu_lab.cli import main
from gpu_lab.perf import compare, proof
from gpu_lab.perf.suite import load
from gpu_lab.workflow.cli import initialize


@pytest.fixture(scope="module", autouse=True)
def lean():
    try:
        binary = proof.lean_binary()
        version = subprocess.check_output([binary, "--short-version"], text=True, timeout=10)
        if version.strip() != proof.VERSION:
            raise ValueError("version mismatch")
    except (ValueError, OSError, subprocess.SubprocessError):
        if os.environ.get("GPU_LAB_REQUIRE_LEAN") == "1":
            raise
        pytest.skip(f"optional Lean {proof.VERSION} not installed")
    return binary


@pytest.fixture
def project(tmp_path):
    initialize(tmp_path, "performance")
    return tmp_path


def refuted(source, lean, tmp_path):
    p = subprocess.run(
        [lean, "-DwarningAsError=true", "--stdin"],
        input=source,
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p.returncode and "proved that the proposition" in p.stdout and "is false" in p.stdout, p.stdout


def test_lean_checks_costs_and_ranking_before_execution(project, capsys, lean):
    models = load(project).models
    path = project / "verified plan.lean"
    assert main(["perf", "plan", str(project), "--save", str(path), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["proof"]["theorem"] == proof.MODEL_THEOREM
    assert data["proof"]["axioms"] == ["propext", "Quot.sound"]
    assert path.read_text() == proof.model_program(models)
    assert not (project / "runs").exists()
    changed = deepcopy(models)
    changed["prompt"]["current"]["floor_exact"] = "1"
    refuted(proof.model_program(changed), lean, project)
    wrong = deepcopy(models)
    wrong["single"]["alternatives"].reverse()
    refuted(proof.model_program(wrong), lean, project)


def test_lean_replays_policy_from_raw_evidence(project, capsys, lean):
    path = project / "candidate.json"
    data = json.loads(path.read_text())
    data["candidate"] = "bad\u0022 #eval 1"
    result = compare(project, data, lean=True)
    assert result["verdict"] == "improved" and result["proof"]["theorem"] == proof.THEOREM
    folder = Path(result["directory"])
    source = (folder / "Performance.lean").read_text()
    assert "#eval" not in source and "sorry" not in source
    assert main(["perf", "prove", str(project), "--save", str(project / "Replay.lean"), "--json"]) == 0
    replay = json.loads(capsys.readouterr().out)
    assert replay["proof"] == result["proof"]
    assert (project / "Replay.lean").read_text() == source

    raw = json.loads((folder / "measurements.json").read_text())
    for name, arm, key, value in (
        ("busy", "candidate", "step_ms", 1.58),  # one flat target
        ("image", "candidate", "images_per_s", 20),  # protected higher-is-better metric
        ("draft", "baseline", "error", 1),  # failed correctness on the other arm
        ("single", "candidate", "p95_ms", 94),  # tail regression on a target
    ):
        edited = deepcopy(raw)
        sample = edited[name][0][arm]
        (sample if key == "error" else sample["metrics"])[key] = value
        refuted(proof.program(result["plan"], edited, {}, result["estimates"]), lean, project)
    history = json.loads((project / "runs/performance/state.json").read_text())
    refuted(proof.program(result["plan"], raw, history["anchors"], result["estimates"]), lean, project)
    for trial in data["trials"]:
        if trial["workload"] in ("single", "busy") and trial["arm"] == "candidate":
            trial["metrics"]["step_ms"] *= 0.9
    data["candidate"] = "third build"
    assert compare(project, data, lean=True)["promoted"]


def test_lean_binds_model_to_observations_and_initial_reference(project, lean):
    """A consistent but misattributed floor calculation must not certify a different run."""
    result = compare(project, project / "candidate.json")
    raw = json.loads((Path(result["directory"]) / "measurements.json").read_text())
    plan = result["plan"]
    for field in ("measured_exact", "budget_exact"):
        changed = deepcopy(result["estimates"])
        changed[0][field] = "10"
        refuted(proof.program(plan, raw, {}, changed), lean, project)
    # The same successful pairs, now against historical marks. No change
    # other than the initial reference is needed to trigger a drift rejection.
    anchors = {
        r["key"]: {"baseline": r["initial_baseline"], "best": "1", "absolute": r["initial_baseline"]}
        for r in result["rows"]
    }
    proof.verify(proof.program(plan, raw, anchors, []))
    anchors["single.step_ms"]["baseline"] = "2"
    refuted(proof.program(plan, raw, anchors, []), lean, project)
    anchors["single.step_ms"].update(baseline="1.12", best="1.1")
    refuted(proof.program(plan, raw, anchors, []), lean, project)
