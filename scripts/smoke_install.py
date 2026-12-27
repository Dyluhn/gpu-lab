"""Check a built GPU Lab installation outside the checkout, with no GPU or remote server.

python -m pip install dist/*.whl
python -I scripts/smoke_install.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
import tempfile
import trace
from importlib.metadata import version
from pathlib import Path

import modelshape
from gpu_lab import __version__
from gpu_lab.cli import MODULES
from gpu_lab.contract.engine.fake_server import FakeServer
from gpu_lab.engines import evaluate
from gpu_lab.modelshape import register_family
from gpu_lab.paths import PACKAGE, ROOT


def smoke(work: Path):
    assert ROOT == PACKAGE and ROOT.parent.name in {"site-packages", "dist-packages"}, ROOT
    assert version("gpu-lab") == __version__
    assert modelshape.register_family is register_family
    assert evaluate(lambda r: sum(r["input"]), [{"input": [1, 2], "expected": 3}])["exit_code"] == 0
    assert hasattr(trace, "Trace"), "standard library trace module was shadowed"
    assert (ROOT / "trace/counter_probe.hip").is_file()
    assert (ROOT / "radiance/harness/tools/gates/speed/run_pass.sh").is_file()
    assert (ROOT / "radiance/harness/tools/gates/speed/contract_step.py").is_file()
    assert len(list((ROOT / "calibrate").glob("*.hip"))) >= 5
    lab = Path(sysconfig.get_path("scripts")) / "gpu-lab"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPU_LAB_", "PYTHON"))}
    env.update(PATH="/usr/bin:/bin", PYTHONNOUSERSITE="1", HOME=str(work))

    def run(*args, code=0, exe=lab):
        proc = subprocess.run(
            [exe, *args], check=False, cwd=work, text=True, capture_output=True, env=env, timeout=30
        )
        assert proc.returncode == code, (proc.args, proc.returncode, proc.stdout, proc.stderr)
        return proc.stdout

    assert run("--version") == run("-I", "-m", "gpu_lab", "--version", exe=sys.executable)
    assert json.loads(run("doctor", "--json"))["missing"] == []
    for name in MODULES:
        assert f"gpu-lab {name}" in run(name, "--help")
    env["GPU_LAB_CLI_PYTHON"] = sys.executable
    for helper in (ROOT / "bin").iterdir():
        assert "usage:" in run("--help", exe=helper).lower()
    assert "usage:" in run("--help", exe=ROOT / "trace/trace_step.sh")
    assert "usage:" in run(ROOT / "radiance/kernel_contract.py", "--help", exe=sys.executable)

    # Project files must not shadow the installed package when a step starts.
    project = work / "my project"
    run("init", project)
    (project / "gpu_lab.py").write_text("raise RuntimeError('wrong module')")
    dry = json.loads(run("run", project, "--dry-run", "--out", "result", "--json"))
    assert dry["verdict"] == "planned" and not (work / "result").exists()
    data = json.loads(run("run", project, "--out", "result", "--json"))
    assert data["synthetic"] and data["verdict"] == "pass" and len(data["steps"]) == 4
    assert data == json.loads(run("report", "result/run.json", "--json"))
    assert run("report", "result", "--html") == (work / "result/report.html").read_text()
    assert run("report", "result", "--markdown") == (work / "result/report.md").read_text()
    run("demo", "--out", "result", code=2)
    run("demo", "--out", "example")
    plan = project / "gpu-lab.toml"
    plan.write_text(plan.read_text().replace("min_busy_pct = 80", "min_busy_pct = 99"))
    failed = json.loads(run("run", plan, "--out", "failed", "--json", code=1))
    assert failed["steps"][-1]["verdict"] == "not_run"
    run("report", "failed", "--markdown", code=1)

    assert "gpu-lab perf screen" in run("guide", "loop")
    assert "performance.toml" in run("guide", "performance")
    run("init", "local-comparison", "--template", "comparison")
    assert "gpu-lab perf check" in run("run", "local-comparison", "--dry-run")
    run("init", "perf-example", "--template", "performance")
    assert (PACKAGE / "perf/Performance.lean").is_file()
    trial = ["perf-example", "--candidate", "perf-example/candidate.json"]
    screen = json.loads(run("perf", "screen", *trial, "--only", "single", "--brief"))
    assert screen["verdict"] == "screened" and not screen["promoted"]
    assert json.loads(run("run", "perf-example", "--json"))["verdict"] == "pass"
    status = json.loads(run("perf", "status", "perf-example", "--json"))
    assert status["verdict"] == "improved" and "Accepted improvements" in Path(status["report"]).read_text()
    run("perf", "check", *trial, "--json", code=1)

    run("init", "kernel", "--template", "kernel")
    assert os.access(work / "kernel/torch_worker.py", os.X_OK)
    for backend in ("amd", "nvidia", "intel"):
        plan = json.loads(run("compile", "--backend", backend, "--dry-run", "--json"))
        assert plan["targets"] and plan["blocks"] == [32, 64, 128] and not plan["runtime_tested"]
    for template in ("python", "engine", "openai", "http", "ollama"):
        run("init", template, "--template", template)
        assert "gpu-lab engine" in run("run", template, "--dry-run")
        if template in {"python", "engine"}:
            result = json.loads(run("run", template, "--json"))
            assert result["verdict"] == "pass" and result["steps"][0]["metrics"]["assertions"] >= 6
    run("init", "model", "--template", "model")
    run("init", "server", "--template", "server")
    plan = work / "server/gpu-lab.toml"
    with FakeServer() as server:
        result = json.loads(run("engine", "--url", server.url, "--model", "toy", "--stream",
                                "--prompt", "sample", "--max-tokens", "4", "--json"))
        assert result["metrics"]["output_tokens"] == 4 and "first_chunk_p95_ms" in result["metrics"]
        plan.write_text(plan.read_text().replace("http://127.0.0.1:8000", server.url))
        result = json.loads(run("run", plan, "--json"))
        assert result["verdict"] == "pass" and result["steps"][0]["metrics"]["pass"] > 0

    print(f"GPU Lab {__version__} installed on Python {sys.version.split()[0]} passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="gpu lab ") as tmp:
        smoke(Path(tmp))
