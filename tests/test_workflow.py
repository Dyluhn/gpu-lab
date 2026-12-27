"""Workflow controls use real, isolated commands and local fixtures. No GPU work."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from gpu_lab.cli import main
from gpu_lab.contract.engine.fake_server import FakeServer
from gpu_lab.feedback.session import load_object
from gpu_lab.paths import ROOT
from gpu_lab.workflow import execute, plan
from gpu_lab.workflow.cli import initialize
from gpu_lab.workflow.results import check_limits, describe, read_report

TEMPLATES = ROOT / "examples/workflows"
FIXTURES = TEMPLATES / "demo/fixtures"


def project(tmp_path, body):
    path = tmp_path / "project.toml"
    path.write_text("schema = 1\n" + body, encoding="utf-8")
    return path


def call(capsys, *args, code=0):
    status = main([*map(str, args), "--json"])
    out, err = capsys.readouterr()
    assert status == code, (out, err)
    assert not err
    return json.loads(out)


@pytest.mark.parametrize("template", ["kernel", "server", "demo", "model", "performance", "comparison"])
def test_init_and_dry_run_are_portable_and_never_launch(template, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(execute, "invoke", lambda *a: pytest.fail("dry run launched a command"))
    folder = tmp_path / "project with spaces"
    created = call(capsys, "init", folder, "--template", template)
    path = Path(created["project"])
    assert path.is_file() and (folder / ".gitignore").read_text().strip() == "runs/"
    if template == "kernel":
        assert os.access(folder / "torch_worker.py", os.X_OK)
    if template in ("model", "kernel"):
        assert "gpu-lab devices" in call(capsys, "run", path, "--dry-run", code=2)["reason"]
        path.write_text(path.read_text().replace("REPLACE_WITH_PCI_ADDRESS", "0000:01:00.0"))
    if template == "model":
        assert "config.json" in call(capsys, "run", path, "--dry-run", code=2)["reason"]
        (folder / "config.json").write_bytes((FIXTURES / "config.json").read_bytes())
    before = sorted(tmp_path.rglob("*"))
    planned = call(capsys, "run", path, "--dry-run")
    assert planned["verdict"] == "planned" and all(s["command"][0] == "gpu-lab" for s in planned["steps"])
    assert sorted(tmp_path.rglob("*")) == before
    assert "new or empty" in call(capsys, "init", folder, code=2)["reason"]


def test_existing_output_and_symlink_are_refused(tmp_path, capsys):
    (tmp_path / "run.json").write_text("existing data")
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    for path in (tmp_path, alias):
        assert "already exists" in call(capsys, "demo", "--out", path, code=2)["reason"]
    assert (tmp_path / "run.json").read_text() == "existing data"


@pytest.mark.parametrize(
    "body,match",
    [
        ("", "one or more"),
        ("[steps.x]\ntool='shell'", "expected tool"),
        ("[steps.'../escape']\ntool='tune'", "alphanumeric"),
        ("[steps.foo]\ntool='trace'\npath='unknown'\nmisspelled=20", "misspelled"),
        ("[steps.foo]\ntool='trace'\npath='unknown'\nlimits={max_step_ms=1}", "step count"),
        ("[steps.foo]\ntool='trace'\npath='unknown'\nsteps=true", "integer"),
        ("[steps.foo]\ntool='trace'\npath='unknown'\nlimits={min_busy_pct=101}", "range"),
        ("[steps.x]\ntool='probe'\ndevice=0", "string"),
        ("[steps.x]\ntool='calibrate'\ndevice='0'\nseconds=nan", "finite"),
        ("[steps.x]\ntool='feedback'\ndevice='1'\nbaseline='foo'\nargs='bad'", "array"),
        ("[steps.x]\ntool='feedback'\ndevice='1'\nbaseline='foo'\npairs=51", "pairs"),
        ("[steps.x]\ntool='feedback'\ndevice='1'\nbaseline='foo'\nlimits={lower=0}", "lower"),
        ("[steps.x]\ntool='sol'\nphase='prefill'\nbatch=2\ncontext=512", "missing"),
        ("[model]\nbits={bogus=4}\n[steps.x]\ntool='sol'", "bogus"),
        (
            "[steps.x]\ntool='contract'\nurl='http://user:pass@localhost'\nmodel='a'\ncontract='fast'",
            "credentials",
        ),
        (
            "[steps.x]\ntool='contract'\nurl='http://localhost'\nmodel='a'\ncontract='fast'\nonly=['oops']",
            "unknown check",
        ),
        (
            "[steps.x]\ntool='contract'\nurl='http://localhost'\nmodel='a'\ncontract='fast'\nmachine='@missing'",
            "earlier",
        ),
    ],
)
def test_invalid_project_is_rejected_before_any_work(body, match, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(execute, "invoke", lambda *a: pytest.fail("bad project executed"))
    dest = tmp_path / "unused"
    result = call(capsys, "run", project(tmp_path, body), "--out", dest, code=2)
    assert match in result["reason"] and not dest.exists()


def test_validate_every_step_before_any_work(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(execute, "invoke", lambda *a: pytest.fail("a later step is invalid"))
    dest = tmp_path / "unused"
    path = initialize(tmp_path / "lab", "demo")
    path.write_text(path.read_text() + "\n[steps.last]\ntool='trace'\npath='does-not-exist.csv'\n")
    assert "steps.last" in call(capsys, "run", path, "--out", dest, code=2)["reason"]
    assert not dest.exists()


def test_guarded_calibration_reference_and_pins(tmp_path, capsys):
    address = "0000:01:00.0"
    path = project(
        tmp_path,
        f"""
[model]
config = "{FIXTURES / "config.json"}"
machine = "@measure"
compute_dtype = "fp16"
[steps.measure]
tool = "calibrate"
device = "1"
expect_pci = "{address}"
lock = ["shared.lock"]
[steps.decode]
tool = "sol"
phase = "decode"
batch = 1
context = 512
""",
    )
    result = call(capsys, "run", path, "--dry-run", "--out", tmp_path / "run")
    first, second = [row["command"] for row in result["steps"]]
    assert first[:2] == ["gpu-lab", "calibrate"]
    assert f"--expect-pci={address}" in first and f"--lock={tmp_path / 'shared.lock'}" in first
    assert f"--machine={tmp_path / 'run/steps/measure/results/machine.json'}" in second
    assert not (tmp_path / "run").exists()


def test_disallow_unrecognized_schema(tmp_path):
    path = tmp_path / "gpu-lab.toml"
    path.write_text("schema=true")
    with pytest.raises(ValueError, match="schema = 1"):
        plan.load(path, tmp_path / "unused")


def test_feedback_args_are_literal_argv_and_paths_follow_project(tmp_path, capsys):
    path = project(
        tmp_path,
        """
[steps.x]
tool = "feedback"
device = "1"
runner = "runner file"
baseline = "base file"
args = ["two words", "--flag=literal", "$(never-run)"]
""",
    )
    (tmp_path / "runner file").touch(mode=0o700)
    (tmp_path / "base file").touch()
    args = call(capsys, "run", path, "--dry-run")["steps"][0]["command"]
    assert args[:3] == ["gpu-lab", "feedback", "run"]
    assert f"--runner={tmp_path / 'runner file'}" in args and f"--baseline={tmp_path / 'base file'}" in args
    assert args[-3:] == ["--arg=two words", "--arg=--flag=literal", "--arg=$(never-run)"]


def test_demo_end_to_end_and_readback(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    data = call(capsys, "demo", "--out", "report with spaces")
    assert data["synthetic"] and data["verdict"] == "pass"
    out = Path(data["directory"])
    assert out.stat().st_mode & 0o077 == 0
    assert (out / "report.md").is_file()
    assert read_report(out) == load_object(out / "run.json")
    for row in data["steps"]:
        assert (out / row["result"]).is_file()
        folder = out / "steps" / row["name"]
        assert load_object(folder / "invocation.json")["argv"][0] == "gpu-lab"
        assert row["verdict"] == "pass"
        assert all(rule["passed"] for rule in row["checks"])
    decode, prefill, trace, quality = data["steps"]
    assert decode["metrics"]["bound"] == "memory" and prefill["metrics"]["bound"] == "compute"
    assert trace["metrics"]["step_ms"] == pytest.approx(1.45)
    assert trace["metrics"]["busy_pct"] == pytest.approx(500 / 5.8)
    assert quality["metrics"]["positions"] == 4 and quality["metrics"]["method"] == "topk_approx"
    monkeypatch.setattr(execute, "invoke", lambda *a: pytest.fail("report must not rerun a workload"))
    assert call(capsys, "report", out / "run.json") == data
    assert main(["report", str(out), "--markdown"]) == 0
    assert capsys.readouterr().out == (out / "report.md").read_text()


def test_rule_failure_stops_preserves_evidence_and_propagates(tmp_path, capsys):
    path = initialize(tmp_path / "lab", "demo")
    path.write_text(path.read_text().replace("min_busy_pct = 80", "min_busy_pct = 99"))
    out = tmp_path / "run"
    result = call(capsys, "run", path.parent, "--out", out, code=1)
    assert [row["verdict"] for row in result["steps"]] == ["pass", "pass", "fail", "not_run"]
    assert not (out / "steps/quality").exists()
    assert (out / result["steps"][2]["result"]).is_file()
    assert "min_busy_pct" in result["steps"][2]["detail"]
    assert call(capsys, "report", out, code=1) == result


def test_tool_error_has_evidence_and_an_actionable_reason(tmp_path, capsys):
    path = project(tmp_path, "[steps.test]\ntool='trace'\npath='empty.csv'")
    (tmp_path / "empty.csv").touch()
    out = tmp_path / "out"
    result = call(capsys, "run", path, "--out", out, code=2)
    assert result["verdict"] == "error" and "No kernel events" in result["steps"][0]["detail"]
    assert "No kernel events" in (out / "steps/test/stderr.log").read_text()


def test_no_silent_pass_on_bad_or_missing_measurements(tmp_path):
    with pytest.raises(ValueError, match="no finite"):
        check_limits({}, {"max_kld_mean": 0.1})
    with pytest.raises(ValueError, match="no finite"):
        check_limits({"busy_pct": float("nan")}, {"min_busy_pct": 70})
    with pytest.raises(ValueError, match="kernel events"):
        describe("trace", {"ranks": {}})
    assert check_limits({"kld_mean": 0.1}, {"max_kld_mean": 0.1})[0]["passed"]
    ranks = {
        "ranks": {
            "0": {"records": 2, "busy_pct": 90, "per_step_ms": {"step": 10}},
            "1": {"records": 3, "busy_pct": 95, "per_step_ms": {"step": 12}},
        }
    }
    metrics, _ = describe("trace", ranks)
    assert metrics == {"records": 5, "busy_pct": 90, "step_ms": 12, "ranks": 2}


def test_tuning_enumeration_is_offline(tmp_path, capsys):
    path = project(
        tmp_path,
        f"""
[steps.variants]
tool = "tune"
space = "{ROOT / "tuning/fixtures/vector_add.json"}"
limits = {{ min_valid_configurations = 3 }}
""",
    )
    data = call(capsys, "run", path, "--out", tmp_path / "out")
    assert data["steps"][0]["metrics"]["valid_configurations"] == 3
    assert data["steps"][0]["metrics"]["compiled_variants"] == 0


def test_interrupt_stops_the_workflow_and_records_130(tmp_path, capsys, monkeypatch):
    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(execute, "invoke", interrupt)
    data = call(capsys, "demo", "--out", tmp_path / "out", code=130)
    assert data["verdict"] == "interrupted" and data["steps"][1]["verdict"] == "not_run"
    assert call(capsys, "report", data["directory"], code=130) == data


@pytest.mark.parametrize(
    "fault,only,code", [(None, False, 0), ("chat_404", False, 1), ("nondeterministic", False, 1), (None, True, 3)]
)
@pytest.mark.slow
def test_server_template_controls(tmp_path, capsys, fault, only, code):
    path = initialize(tmp_path / "api", "server")
    with FakeServer([fault] if fault else []) as server:
        body = path.read_text().replace("http://127.0.0.1:8000", server.url)
        path.write_text(body + ('\nonly = ["features"]' if only else ""))
        result = call(capsys, "run", path, "--out", tmp_path / "out", code=code)
    step = result["steps"][0]
    assert step["verdict"] == {0: "pass", 1: "fail", 3: "incomplete"}[code]
    assert step["metrics"]["fail"] > 0 if fault else step["metrics"]["fail"] == 0
    assert step["result"] == "steps/api/results/result.json"
    assert call(capsys, "report", tmp_path / "out", code=code) == result


def test_reports_escape_project_names_and_keep_logs_separate(tmp_path, capsys):
    project = initialize(tmp_path / "lab", "demo")
    title = "![report](https://example.com/i) | <script>alert(1)</script>"
    project.write_text(project.read_text().replace("Inference walkthrough", title))
    out = tmp_path / "runs"
    result = call(capsys, "run", project, "--out", out)
    assert main(["report", str(out), "--html"]) == 0
    html = capsys.readouterr().out
    assert html == (out / "report.html").read_text()
    assert "Synthetic example" in html and html.count("<details") == len(result["steps"])
    assert "<script" not in html and "&lt;script&gt;" in html and "default-src 'none'" in html
    assert "Top-K" in html and "P99" in html
    md = (out / "report.md").read_text()
    assert "<script" not in md and "![report]" not in md
    log = out / "steps/quality/stdout.log"
    native = out / "steps/quality/result.json"
    assert native.read_bytes() == log.read_bytes()
    assert not native.samefile(log)


def test_report_refuses_inconsistent_or_unfinished_runs(tmp_path, capsys):
    out = tmp_path / "run"
    call(capsys, "demo", "--out", out)
    original = (out / "run.json").read_text()
    for scope, changes in [
        (None, {"exit_code": None, "verdict": "running"}),
        (None, {"name": 42}),
        (None, {"verdict": "fail", "exit_code": 1}),
        (None, {"kind": "something-else"}),
        (0, {"result": "https://example.com/report"}),
        (0, {"name": "../escape"}),
        (0, {"metrics": {}}),
        (0, {"verdict": "not_run"}),
        (3, {"checks": ["bogus"]}),
        (3, {"checks": [{"name": "max_kld_mean", "limit": 0, "value": 0, "passed": True}]}),
    ]:
        data = json.loads(original)
        (data if scope is None else data["steps"][scope]).update(changes)
        (out / "run.json").write_text(json.dumps(data))
        assert call(capsys, "report", out, code=2)["verdict"] == "error"


def test_floor_above_observation_fails_even_without_limits(tmp_path, capsys):
    path = initialize(tmp_path / "lab", "demo")
    path.write_text(path.read_text().replace("context = 4096", "context = 4096\nstep_ms = 0.01"))
    result = call(capsys, "run", path, "--out", tmp_path / "out", code=1)
    first = result["steps"][0]
    assert first["metrics"]["floor_over_measured"] > 1
    assert "Floor exceeds measurement" in first["detail"]
    assert all(s["verdict"] == "not_run" for s in result["steps"][1:])


@pytest.mark.parametrize(
    "selection,reason",
    [
        ("device='0,0'", "distinct"),
        ("device='0,1'\nexpect_pci='0000:01:00.0'", "one address"),
        ("device='0000:01:00.0'\nexpect_pci='0000:02:00.0'", "disagree"),
        ("device='choose later'", "gpu-lab devices"),
    ],
)
def test_invalid_device_arguments_are_rejected_offline(tmp_path, capsys, selection, reason):
    path = project(tmp_path, "[steps.identity]\ntool='probe'\n" + selection)
    assert reason in call(capsys, "run", path, "--dry-run", code=2)["reason"]


def test_missing_native_result_is_a_workflow_error(tmp_path, capsys, monkeypatch):
    def empty(_step, _root, folder):
        (folder / "stdout.log").touch()
        return 0

    monkeypatch.setattr(execute, "invoke", empty)
    result = call(capsys, "demo", "--out", tmp_path / "out", code=2)
    assert "without a result" in result["steps"][0]["detail"]


def test_empty_tuning_space_is_incomplete(tmp_path, capsys):
    data = load_object(ROOT / "tuning/fixtures/vector_add.json")
    data["source"] = str(ROOT / "tuning/fixtures/vector_add.hip")
    data["constraints"] = ["BLOCK_SIZE < 1"]
    (tmp_path / "space.json").write_text(json.dumps(data))
    path = project(tmp_path, "[steps.configs]\ntool='tune'\nspace='space.json'")
    result = call(capsys, "run", path, "--out", tmp_path / "out", code=3)
    assert result["steps"][0]["verdict"] == "incomplete"


def test_guarded_baseline_must_be_executable_when_no_runner(tmp_path, capsys):
    (tmp_path / "data").touch()
    path = project(tmp_path, "[steps.test]\ntool='feedback'\ndevice='0'\nbaseline='data'")
    assert "executable worker" in call(capsys, "run", path, "--dry-run", code=2)["reason"]


def test_preflight_rejects_bad_contract_and_mixed_quality_inputs(tmp_path, capsys):
    (tmp_path / "r.npz").touch()
    (tmp_path / "c.jsonl").touch()
    path = project(tmp_path, "[steps.quality]\ntool='kld'\nreference='r.npz'\ncandidate='c.jsonl'")
    assert "two JSONL" in call(capsys, "run", path, "--dry-run", code=2)["reason"]
    (tmp_path / "bad.yaml").write_text("not: a contract")
    path = project(
        tmp_path, "[steps.api]\ntool='contract'\nurl='http://localhost'\nmodel='toy'\ncontract='bad.yaml'"
    )
    assert "steps.api" in call(capsys, "run", path, "--dry-run", code=2)["reason"]


def test_model_step_consumes_profile_from_earlier_calibration(tmp_path, monkeypatch, capsys):
    """Stand in for the hardware only. The downstream SOL subprocess is real."""
    path = initialize(tmp_path / "project", "model")
    path.write_text(path.read_text().replace("REPLACE_WITH_PCI_ADDRESS", "0000:01:00.0"))
    (path.parent / "config.json").write_bytes((FIXTURES / "config.json").read_bytes())
    invoke = execute.invoke

    def offline(step, root, folder):
        if step.tool != "calibrate":
            return invoke(step, root, folder)
        output = folder / "results"
        output.mkdir()
        assert step.argv[0] == "calibrate" and str(output) in step.argv
        (output / "machine.json").write_bytes((FIXTURES / "machine.json").read_bytes())
        (output / "result.json").write_text(json.dumps({"verdict": "measured", "stream_gbps": 500.0}))
        return 0

    monkeypatch.setattr(execute, "invoke", offline)
    data = call(capsys, "run", path, "--out", tmp_path / "run")
    measurement, estimate = data["steps"]
    assert measurement["metrics"]["stream_gbps"] == 500
    assert estimate["verdict"] == "pass" and estimate["metrics"]["bound"] == "memory"
    assert estimate["metrics"]["context"] == 4096
    assert estimate["metrics"]["floor_ms"] == estimate["metrics"]["memory_ms"]


def test_contract_failure_summary_identifies_check_without_including_request():
    counts = {"pass": 4, "fail": 1, "skip": 0, "untested": 0}
    cell = {"status": "fail", "check": "features", "point": "chat", "rule": "answers", "reason": "private request"}
    metrics, detail = describe("contract", {"counts": counts, "cells": [cell]})
    assert metrics == counts
    assert "features / chat / answers" in detail and "private request" not in detail


@pytest.mark.slow
def test_process_termination_preserves_results_and_stops_child(tmp_path):
    """A cancelled CI job must not leave the server check running or claim it passed."""
    import socket
    import subprocess
    import sys

    # The child's first HTTP request blocks until the supervisor cancels it.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(10)
        port = listener.getsockname()[1]
        path = initialize(tmp_path / "server", "server")
        path.write_text(path.read_text().replace(":8000", f":{port}"))
        out = tmp_path / "run"
        command = [sys.executable, "-m", "gpu_lab", "run", str(path), "--out", str(out), "--json"]
        with subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as process:
            try:
                conn, _ = listener.accept()
                with conn:
                    conn.settimeout(10)
                    request = b""
                    while b"\r\n\r\n" not in request:
                        packet = conn.recv(4096)
                        assert packet
                        request += packet
                    assert request.startswith(b"GET /v1/models")
                    process.terminate()
                    stdout, stderr = process.communicate(timeout=10)
                    assert process.returncode == 130, (stdout, stderr)
                    assert json.loads(stdout)["verdict"] == "interrupted"
                    assert read_report(out)["exit_code"] == 130
                    assert (out / "report.html").is_file()
                    assert conn.recv(4096) == b""
            finally:
                if process.poll() is None:
                    process.terminate()
