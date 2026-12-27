"""Validate the agent's offline entry points and the installed examples."""

import json
from pathlib import Path

import pytest

from gpu_lab.cli import main
from gpu_lab.guide import sections
from gpu_lab.paths import ROOT
from gpu_lab.perf import proof
from gpu_lab.workflow.cli import initialize


def test_handbook_topics_are_discoverable_and_match_source(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["guide", "--list", "--json"]) == 0
    index = json.loads(capsys.readouterr().out)["sections"]
    assert set(index) == set(sections())
    assert {"loop", "coverage", "decisions", "diagnosis", "review", "performance"} <= set(index)
    for topic, heading in index.items():
        assert main(["guide", topic, "--json"]) == 0
        body = json.loads(capsys.readouterr().out)["sections"]
        assert set(body) == {topic} and body[topic].startswith(("# " + heading, "## " + heading))
    assert main(["guide"]) == 0
    assert capsys.readouterr().out.strip() == (ROOT / "AGENTS.md").read_text().strip()
    assert not list(tmp_path.iterdir())


def test_doctor_requires_pinned_lean_only_on_request(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("ELAN_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    assert main(["doctor", "--require", "lean", "--json"]) == 2
    data = json.loads(capsys.readouterr().out)
    assert data["missing"] == ["lean"] and proof.VERSION in data["checks"]["lean"]["detail"]
    assert main(["doctor", "--json"]) == 0
    assert not json.loads(capsys.readouterr().out)["missing"]


def test_elan_proxy_is_never_invoked_to_install_a_toolchain(tmp_path, monkeypatch):
    exe = tmp_path / "elan"
    exe.write_text("#!/bin/sh\nexit 1\n")
    exe.chmod(0o700)
    (tmp_path / "lean").hardlink_to(exe)
    monkeypatch.setenv("ELAN_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ValueError, match="required"):
        proof.lean_binary()


@pytest.mark.slow
def test_comparison_template_uses_real_adapters_and_does_not_rely_on_winning(tmp_path, capsys):
    initialize(tmp_path, "comparison")
    code = main(["perf", "check", str(tmp_path), "--candidate", str(tmp_path / "candidate.toml"), "--json"])
    result = json.loads(capsys.readouterr().out)
    assert code in (0, 1, 3) and result["verdict"] != "incorrect"
    assert len(result["checks"]) == 2 and all(q["passed"] for q in result["checks"])
    assert len(result["rows"]) == 5 and len(result["rows"][0]["pair_ratios"]) == 4
    directory = Path(result["directory"])
    assert len(list((directory / "engine").glob("*/*/result.json"))) == 16
    assert "Client timings on synthetic cases" in (directory / "report.html").read_text()
