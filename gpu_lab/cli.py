"""One command for GPU Lab. Import only the selected tool and keep its exit status."""

from __future__ import annotations

import argparse
import difflib
import os
import signal
import sys
from importlib import import_module

from gpu_lab import __version__

# Module paths are fixed here. No user input is used as an import name.
COMMANDS = {
    "Get started": {
        "guide": ("guide", "Read the offline agent handbook, checks and performance recipes"),
        "doctor": ("doctor", "Check the installation and optional GPU tools"),
        "demo": ("workflow.cli", "Run a small offline example with synthetic data"),
        "init": ("workflow.cli", "Create an editable workflow in a new directory"),
        "run": ("workflow.cli", "Run a project file and save the evidence for each step"),
        "report": ("workflow.cli", "Read a saved workflow report without repeating work"),
    },
    "Measure and analyze": {
        "perf": ("perf.cli", "Screen an edit, locate modeled gaps and protect performance across workloads"),
        "devices": ("doctor", "List AMD, NVIDIA and Intel GPUs and their PCI addresses"),
        "verify": ("feedback.cli", "Check one GPU and write an optional-to-share validation report"),
        "calibrate": ("feedback.cli", "Measure an idle GPU and save a new machine profile"),
        "sol": ("sol.cli", "Estimate the latency floor for one decode or prefill step"),
        "trace": ("trace.analyzer", "Analyze traces, capture rocprof data or build a probe"),
        "kld": ("kld.cli", "Compare log probabilities from files or models"),
        "engine": ("engines.cli", "Test inference through HTTP, a command or a persistent adapter"),
        "contract": ("contract.engine.runner", "Test a running server or merge verdicts"),
        "benchmark": ("guidellm", "Drive a serving benchmark through GuideLLM"),
    },
    "Develop and test kernels": {
        "compile": ("hardware.compiler", "Compile and inspect AMD, CUDA or Intel kernels without a GPU"),
        "feedback": ("feedback.cli", "Probe, calibrate, compare and review guarded workloads"),
        "tune": ("tuning.compile_search", "Enumerate or compile a kernel search space"),
        "lds": ("safety.lds_check", "Check an AMD object for LDS usage, registers and spills"),
        "guard": ("guard.gpu_guard", "Run or monitor a job with a GPU watchdog"),
        "safe-exit": ("safety.gpu_exit", "Stop a process you own with a grace period"),
    },
    "Radiance adapter": {
        "radiance": ("radiance.gpulab", "Run release-specific speed, A/B, KL and contract tests"),
        "queue": ("radiance.workqueue", "Process build and GPU requests for trusted worktrees"),
    },
}
MODULES = {name: module for group in COMMANDS.values() for name, (module, _) in group.items()}
LEGACY_RADIANCE = {"speed", "ab", "kl", "kernels", "compare", "--dry-run", "--machine"}


def parser() -> argparse.ArgumentParser:
    sections = [
        title + "\n" + "\n".join(f"  {name:12} {description}" for name, (_, description) in group.items())
        for title, group in COMMANDS.items()
    ]
    return argparse.ArgumentParser(
        prog="gpu-lab",
        usage="gpu-lab COMMAND [OPTIONS]",
        description="Measure and test GPU inference workloads.\n\n" + "\n\n".join(sections),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Try 'gpu-lab demo' without a GPU. Use 'gpu-lab COMMAND --help' for options.",
        allow_abbrev=False,
    )


def dispatch(command: str, args: list[str]) -> int:
    # Before 0.4 the top-level program was the Radiance adapter. Its global flags
    # precede the command. The standalone serving contract has verb subcommands.
    if (
        command in LEGACY_RADIANCE
        or command.startswith("--machine=")
        or (
            command == "contract"
            and args
            and args[0].startswith("-")
            and any(arg == "--release" or arg.startswith("--release=") for arg in args)
        )
    ):
        args = [command, *args]
        command = "radiance"
    module = MODULES.get(command)
    if command == "calibrate" and args[:1] == ["raw"]:
        module, args = "calibrate.run", args[1:]
    if command == "rdna4-exit":
        module = "safety.rdna4_exit"
    if module is None:
        match = difflib.get_close_matches(command, MODULES, n=1)
        hint = f" Did you mean '{match[0]}'?" if match else " See 'gpu-lab --help'."
        print(f"gpu-lab: unknown command {command!r}.{hint}", file=sys.stderr)
        return 2
    tool = import_module(f"gpu_lab.{module}")
    if module == "workflow.cli":
        return tool.main(command, args)
    if command == "devices":
        return tool.devices(args)
    if module == "feedback.cli":
        # Keep the guarded worker group's cleanup path on a supervisor's SIGTERM.
        previous = signal.signal(signal.SIGTERM, tool.interrupt)
        try:
            if command == "calibrate":
                return tool.main(["calibrate", *args], standalone_calibration=True)
            if command == "verify":
                return tool.main(["verify", *args])
            return tool.main(args)
        finally:
            signal.signal(signal.SIGTERM, previous)
    return tool.main(args)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = parser()
    root.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    if not args:
        root.print_help()
        return 0
    if args[0] in {"-h", "--help", "-V", "--version"}:
        root.parse_args(args)
    if args[0] == "help":
        if len(args) == 1:
            root.print_help()
            return 0
        args = [*args[1:], "--help"]
    # Nested launchers must use the same interpreter in an isolated tool install,
    # even when the caller hasn't activated the environment.
    previous = os.environ.get("GPU_LAB_CLI_PYTHON")
    os.environ["GPU_LAB_CLI_PYTHON"] = sys.executable
    try:
        return dispatch(args[0], args[1:])
    except KeyboardInterrupt:
        print("gpu-lab: interrupted", file=sys.stderr)
        return 130
    except (OSError, ValueError) as exc:
        print(f"gpu-lab {args[0]}: {exc}", file=sys.stderr)
        return 2
    except ModuleNotFoundError as exc:
        if exc.name != "yaml":
            raise
        print("gpu-lab: PyYAML is required. Install GPU Lab or run 'uv sync' in the checkout.", file=sys.stderr)
        return 2
    finally:
        if previous is None:
            os.environ.pop("GPU_LAB_CLI_PYTHON", None)
        else:
            os.environ["GPU_LAB_CLI_PYTHON"] = previous
