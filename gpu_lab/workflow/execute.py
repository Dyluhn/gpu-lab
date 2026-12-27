"""Run checked steps sequentially in the same environment as the calling CLI."""

from __future__ import annotations

import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from gpu_lab import __version__
from gpu_lab.feedback.session import save
from gpu_lab.paths import PACKAGE
from gpu_lab.workflow.html_report import html_report
from gpu_lab.workflow.plan import Plan, Step
from gpu_lab.workflow.results import markdown, summarize


def invoke(step: Step, root: Path, folder: Path) -> int:
    # Start a fresh interpreter per step to keep optional libraries, CLI state
    # and stdout separate. -P prevents imports from the workflow directory.
    command = [sys.executable, "-BP", str(PACKAGE / "__main__.py"), *step.argv]
    with (folder / "stdout.log").open("xb") as stdout, (folder / "stderr.log").open("xb") as stderr:
        process = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
        try:
            code = process.wait()
        except KeyboardInterrupt:
            # Feedback handles SIGTERM by releasing its owned workload and locks.
            if process.poll() is None:
                process.terminate()
                process.wait()
            raise
        return 130 if code in (-signal.SIGTERM, -signal.SIGINT) else code


def execute(plan: Plan, out: Path, *, quiet: bool = False) -> dict:
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = [{"name": step.name, "tool": step.tool, "verdict": "not_run"} for step in plan.steps]
    data = {
        "schema": 1,
        "kind": "gpu-lab-run",
        "version": __version__,
        "name": plan.title,
        "synthetic": plan.synthetic,
        "workflow_sha256": plan.digest,
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "steps": rows,
        "verdict": "running",
        "exit_code": None,
    }
    save(out / "run.json", data)
    start = time.monotonic()
    for i, (step, row) in enumerate(zip(plan.steps, rows, strict=True), 1):
        if not quiet and len(rows) > 1:
            print(f"[{i}/{len(rows)}] {step.name} ({step.tool})", file=sys.stderr, flush=True)
        then = time.monotonic()
        try:
            folder = out / step.folder
            folder.mkdir(mode=0o700, parents=True)
            save(folder / "invocation.json", {"argv": ["gpu-lab", *step.argv], "cwd": str(plan.path.parent)})
            row["verdict"] = "running"
            save(out / "run.json", data)
            code = invoke(step, plan.path.parent, folder)
            row.update(summarize(step, out, code))
        except KeyboardInterrupt:
            row.update(verdict="interrupted", detail="interrupted before completion", exit_code=130)
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            row.update(verdict="error", detail=str(exc), exit_code=2)
        row["elapsed_s"] = round(time.monotonic() - then, 4)
        save(out / "run.json", data)
        if row["exit_code"]:
            break
    data.update(verdict=row["verdict"], exit_code=row["exit_code"], elapsed_s=round(time.monotonic() - start, 4))
    save(out / "run.json", data)
    (out / "report.md").write_text(markdown(data), encoding="utf-8")
    (out / "report.html").write_text(html_report(data), encoding="utf-8")
    return data
