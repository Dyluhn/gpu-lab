"""The runner end to end against the fake server: a whole contract with spec off and on merges to pass; the CLI
writes result.json and exits by the verdict; usage errors and a server that does not answer exit 2."""
from __future__ import annotations

import json
import os
import socket
import subprocess
from pathlib import Path

import pytest

from gpu_lab.contract.engine import runner, spec
from gpu_lab.contract.engine.fake_model import Timing
from gpu_lab.contract.engine.fake_server import FakeServer
from gpu_lab.contract.engine.floors import model_edges
from gpu_lab.contract.engine.metrics import load_map
from gpu_lab.contract.engine.verdict import merge, verdict

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "contract"
CONTRACT_FILE = FIXTURES / "test.yaml"
CONTRACT = spec.load(CONTRACT_FILE)


def stub_floor(t: Timing):
    def floor(phase, batch, context, chunk):
        if phase == "decode":
            return {"floor_ms": 0.9 * t.decode_ms(batch)}
        return {"floor_ms": 0.9 * (t.prefill_ms(context) if chunk == context else t.decode_ms(batch * chunk))}
    return floor


@pytest.fixture
def server():
    started = []

    def start(*faults, **kw):
        s = FakeServer(faults, max_model_len=1024, max_num_seqs=6, **kw)
        started.append(s)
        s.start()
        return s

    yield start
    for s in started:
        s.stop()


def run_all(server, spec_depth=0, only=None, **kw) -> dict:
    # 10 ms steps: a one-token prefill is one step, and with 5 ms ones a few ms of HTTP and scheduler jitter on a busy
    # host took it under the 0.5 bar about 1 run in 10 (2026-11-19, load 5)
    s = server(spec_depth=spec_depth, timing=Timing(base_ms=10.0), **kw)
    env = runner.connect(s.url, "toy", CONTRACT, max_num_seqs=6, spec_depth=spec_depth, floor=stub_floor(s.timing),
                         edges=model_edges(FIXTURES / "tiny-config.json"), log=lambda line: None,
                         mapping=load_map(FIXTURES / "fake-metrics.json"))   # its step and graph counters
    cells = runner.run_checks(env, CONTRACT, only=only)
    return {"contract": {"sha256": CONTRACT.sha256}, "cells": [c.to_dict() for c in cells]}


@pytest.mark.slow
def test_whole_contract_spec_off_and_on_and_short_of_kv_merge_to_pass(server):
    off, on = run_all(server), run_all(server, spec_depth=2, only=["spec"])
    kv = run_all(server, only=["preemption"], kv_blocks=30)   # prompts sized to fit 30 blocks, outgrow it decoding
    for name, result in (("off", off), ("on", on), ("small kv", kv)):
        failures = [c for c in result["cells"] if c["status"] == "fail"]
        assert failures == [], f"{name}: {failures}"
    assert {c["point"] for c in off["cells"] if c["status"] == "skip"} == {"C=1", "C=2"}   # the spec cells
    assert {(c["check"], c["rule"]) for c in off["cells"] if c["status"] == "untested"} == {
        ("preemption", "tokens"), ("preemption", "logprob_delta"), ("preemption", "preempted")}   # KV too large
    assert verdict(merge([("off", off), ("on", on)])) == "incomplete"
    merged = merge([("off", off), ("on", on), ("small kv", kv)])
    assert verdict(merged) == "pass", [c.line() for c in merged if c.status != "pass"]


@pytest.mark.slow
def test_cli_run_writes_result_and_exits_by_verdict(server, tmp_path, capsys):
    s = server()
    out = tmp_path / "out"
    code = runner.main(["run", "--url", s.url, "--model", "toy", "--contract", str(CONTRACT_FILE), "--out",
                        str(out), "--only", "features", "--config", str(FIXTURES / "tiny-config.json")])
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert code == 3 and result["verdict"] == "incomplete"
    assert result["contract"]["sha256"] == CONTRACT.sha256 and result["model"] == "toy"
    assert result["server"]["max_model_len"] == 1024 and result["server"]["ignore_eos"] is True
    assert {c["status"] for c in result["cells"] if c["check"] == "features"} == {"pass"}
    assert {c["status"] for c in result["cells"] if c["check"] != "features"} == {"untested"}
    assert set(result["cells"][0]) == {"check", "point", "rule", "status", "value", "bar", "reason", "evidence"}
    assert capsys.readouterr().out.startswith("incomplete ")
    assert runner.main(["verdict", str(out / "result.json")]) == 3


@pytest.mark.slow
def test_cli_run_fails_on_a_broken_feature(server, tmp_path):
    s = server("chat_404")
    code = runner.main(["run", "--url", s.url, "--model", "toy", "--contract", str(CONTRACT_FILE), "--out",
                        str(tmp_path), "--only", "features"])
    assert code == 1


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.parametrize("extra, message", [
    (["--machine", "m.json"], "--machine needs --config"),
    (["--config", str(FIXTURES / "tiny-config.json"), "--machine", str(ROOT / "tests" / "fixtures" / "machine" /
                                                                       "machine.json")], "--compute-dtype is required"),
    (["--metrics-map", str(CONTRACT_FILE)], "cannot read the metrics map"),
    (["--project-link-gbps", "27.5"], "--project-link-gbps needs --config, --machine and --tp 2"),
    (["--config", str(FIXTURES / "tiny-config.json"), "--machine", str(ROOT / "tests" / "fixtures" / "machine" /
      "machine.json"), "--compute-dtype", "fp16", "--project-link-gbps", "27.5"], "--tp 2 or more"),
    (["--config", str(FIXTURES / "tiny-config.json"), "--machine", str(ROOT / "tests" / "fixtures" / "machine" /
      "machine.json"), "--compute-dtype", "fp16", "--tp", "2", "--card", "0000:aa:00.0"],
     "--card is for a single-card server"),
])
def test_cli_usage_errors_exit_2(server, tmp_path, capsys, extra, message):
    s = server()
    code = runner.main(["run", "--url", s.url, "--model", "toy", "--contract", str(CONTRACT_FILE), "--out",
                        str(tmp_path), *extra])
    assert code == 2 and message in capsys.readouterr().err


def test_cli_exits_2_when_the_server_does_not_answer_or_lacks_the_model(server, tmp_path, capsys):
    args = ["--contract", str(CONTRACT_FILE), "--out", str(tmp_path)]
    assert runner.main(["run", "--url", f"http://127.0.0.1:{free_port()}", "--model", "toy", *args]) == 2
    assert "does not answer" in capsys.readouterr().err
    assert runner.main(["run", "--url", server().url, "--model", "other", *args]) == 2
    assert "not served" in capsys.readouterr().err
    assert runner.main(["run", "--url", "localhost:8000", "--model", "toy", *args]) == 2
    bad = tmp_path / "bad.yaml"
    bad.write_text("contract: 2\n", encoding="utf-8")
    assert runner.main(["run", "--url", server().url, "--model", "toy", "--contract", str(bad), "--out",
                        str(tmp_path)]) == 2


def test_wrapper_runs_the_runner_through_a_symlink(tmp_path):
    link = tmp_path / "gpu-lab-contract"
    link.symlink_to(ROOT / "bin" / "gpu-lab-contract")
    env = {k: v for k, v in os.environ.items() if k != "GPU_LAB_PYTHON"}
    done = subprocess.run([str(link), "--help"], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert done.returncode == 0 and "gpu-lab-contract run" in done.stdout
