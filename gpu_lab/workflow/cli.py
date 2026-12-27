"""Project commands for the unified CLI."""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import signal
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from gpu_lab.paths import ROOT
from gpu_lab.workflow.execute import execute
from gpu_lab.workflow.html_report import html_report
from gpu_lab.workflow.plan import load
from gpu_lab.workflow.results import markdown, plain, read_report

TEMPLATES = ROOT / "examples/workflows"
TEMPLATE_FILES = {
    "demo": (
        "fixtures/config.json",
        "fixtures/machine.json",
        "fixtures/kernel_trace.csv",
        "fixtures/reference.jsonl",
        "fixtures/candidate.jsonl",
    ),
    "comparison": ("performance.toml", "reference.toml", "candidate.toml", "reference.py", "candidate.py",
                   "point.jsonl", "batch.jsonl"),
    "performance": ("performance.toml", "candidate.json", "machine.json", "config.json"),
    "model": (),
    "server": ("smoke.yaml",),
    "kernel": (),
    "engine": ("engine.toml", "cases.jsonl", "adapter.py"),
    "python": ("engine.toml", "cases.jsonl", "predict.py"),
    **{name: ("engine.toml", "cases.jsonl") for name in ("openai", "ollama", "http")},
}
DIRECTIONS = {
    "comparison": "Time two CPU classifiers, then replace reference.toml, candidate.toml and the cases.",
    "performance": "Edit performance.toml to define your goals. Try gpu-lab perf plan for calibrated alternatives.",
    "model": "Set the GPU address from 'gpu-lab devices' and supply your model's config.json.",
    "server": "Set the URL and model ID for a server you control.",
    "kernel": "Review the worker and select an idle GPU. Use python3 with ROCm, CUDA or XPU PyTorch.",
    "engine": "Try the local classifier, then replace adapter.py and cases.jsonl with your own.",
    "python": "Replace predict() with your SDK call and set its interpreter in engine.toml.",
    "openai": "Set your OpenAI-compatible server URL and model in engine.toml. Review cases.jsonl.",
    "ollama": "Name a model you have already installed in engine.toml. Review cases.jsonl.",
    "http": "Map your API's request and response fields in engine.toml. Review cases.jsonl.",
}
DESCRIPTIONS = {
    "init": "Copy an editable example into a new or empty directory.",
    "demo": "Run the bundled synthetic walkthrough offline. No GPU, network or model downloads.",
    "run": "Validate and run a trusted GPU Lab project. Relative input paths use the project directory.",
    "report": "Read a finished run offline and return its original exit status.",
}


def parser(command):
    p = argparse.ArgumentParser(prog=f"gpu-lab {command}", description=DESCRIPTIONS[command], allow_abbrev=False)
    if command == "init":
        p.add_argument("directory", nargs="?", type=Path, default=Path("gpu-lab-example"))
        p.add_argument(
            "--template",
            choices=tuple(TEMPLATE_FILES),
            default="demo",
            help="demo, performance checks, a local engine, OpenAI chat, Ollama, custom HTTP, a contract, GPU calibration or a worker",
        )
    if command == "run":
        p.add_argument(
            "project",
            nargs="?",
            type=Path,
            default=Path("gpu-lab.toml"),
            help="a TOML file or a directory containing gpu-lab.toml",
        )
    if command in {"run", "demo"}:
        p.add_argument("--out", type=Path, help="new directory, relative to cwd (default runs/<unique-id>)")
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="check the plan without writing, contacting a server or running workers",
        )
    if command == "report":
        p.add_argument("path", type=Path, help="run directory or run.json")
        formats = p.add_mutually_exclusive_group()
        formats.add_argument("--html", action="store_true", help="emit a self-contained browser report")
        formats.add_argument("--markdown", action="store_true", help="emit a Markdown table for a CI summary")
    else:
        formats = p
    formats.add_argument("--json", action="store_true", help="write one JSON object to stdout")
    return p


def initialize(directory, template):
    if directory.is_symlink() or directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError(f"{directory} must be new or empty")
    source = TEMPLATES / template
    files = {Path(name): source / name for name in ("gpu-lab.toml", *TEMPLATE_FILES[template])}
    if template == "kernel":
        files.update(
            {
                Path(name): ROOT / "examples/feedback" / name
                for name in ("torch_worker.py", "separate.py", "joined.py")
            }
        )
    for path in files.values():
        if not path.is_file():
            raise ValueError(f"missing {template} template file in installation: {path.name}")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for relative, path in files.items():
        dest = directory / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if dest.name == "torch_worker.py":
            dest.chmod(0o700)
    with (directory / ".gitignore").open("x", encoding="utf-8") as stream:
        stream.write("runs/\n")
    return directory / "gpu-lab.toml"


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


def run(command, args):
    if command == "init":
        path = initialize(args.directory, args.template)
        if args.json:
            print(json.dumps({"schema": 1, "project": str(path), "template": args.template}))
        else:
            print(f"Created {path}")
            if args.template != "demo":
                print(DIRECTIONS[args.template])
            print(f"  cd {shlex.quote(str(args.directory))}\n  gpu-lab run --dry-run\n  gpu-lab run")
        return 0
    if command == "report":
        data = read_report(args.path)
        out = args.path if args.path.is_dir() else args.path.parent
        if args.markdown or args.html:
            print(html_report(data) if args.html else markdown(data), end="")
            return data["exit_code"]
    else:
        path = TEMPLATES / "demo/gpu-lab.toml" if command == "demo" else args.project
        if path.is_dir():
            path /= "gpu-lab.toml"
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
        out = (args.out or Path("runs") / stamp).absolute()
        if out.exists() or out.is_symlink():
            raise ValueError(f"{out} already exists. Use a new --out directory")
        plan = load(path, out)
        if args.dry_run:
            steps = [{"name": s.name, "command": ["gpu-lab", *s.argv], "limits": s.limits} for s in plan.steps]
            if args.json:
                print(json.dumps({"schema": 1, "verdict": "planned", "directory": str(out), "steps": steps}))
            else:
                print(f"{plan.title}   DRY RUN\nWorking directory {plan.path.parent}")
                for step in steps:
                    print(f"  {step['name']}  {shlex.join(step['command'])}")
                    if step["limits"]:
                        print("    " + "  ".join(f"{k}={v:g}" for k, v in step["limits"].items()))
            return 0
        previous = signal.signal(signal.SIGTERM, interrupt)
        try:
            data = execute(plan, out, quiet=args.json)
        finally:
            signal.signal(signal.SIGTERM, previous)
    if args.json:
        print(json.dumps({**data, "directory": str(out.absolute())}, allow_nan=False))
    else:
        print(plain(data))
        print(f"\nReport  {out / 'report.html'}\nText    {out / 'report.md'}\nJSON    {out / 'run.json'}")
    return data["exit_code"]


def main(command, argv):
    args = parser(command).parse_args(argv)
    try:
        return run(command, args)
    except (OSError, ValueError, OverflowError, KeyError, TypeError) as e:
        if args.json:
            print(json.dumps({"schema": 1, "verdict": "error", "exit_code": 2, "reason": str(e)}))
        else:
            print(f"gpu-lab {command}: {e}", file=sys.stderr)
        return 2
