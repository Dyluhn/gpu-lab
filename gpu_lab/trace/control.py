"""Capture a workload or compile the counter validation probe."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from gpu_lab.calibrate.run import arch_flag, detect_arch, find_hipcc, pci_address
from gpu_lab.paths import ROOT


def guard() -> str:
    return os.environ.get("GPU_GUARD") or str(ROOT / "bin/gpu-guard")


def capture(argv):
    parser = argparse.ArgumentParser(
        prog="gpu-lab trace capture",
        description="Preview a guarded rocprofv3 invocation. Use --live to execute an explicitly selected workload.",
        allow_abbrev=False,
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--dry-run", action="store_true", help="print the plan (default)")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="target command after --")
    args = parser.parse_args(argv)
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        parser.error("capture requires a target command after --")
    capture_cmd = [
        guard(),
        "run",
        "--",
        "rocprofv3",
        "--kernel-trace",
        "--memory-copy-trace",
        "--output-format",
        "csv,json",
        "-d",
        str(args.out_dir),
        "--",
        *cmd,
    ]
    if args.live:
        os.execvp(capture_cmd[0], capture_cmd)
    print("Dry run: " + shlex.join(capture_cmd))
    return 0


def probe(argv):
    parser = argparse.ArgumentParser(
        prog="gpu-lab trace probe", description="Compile a known-answer counter probe and print how to run it."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arch", type=arch_flag)
    parser.add_argument("--pci", type=pci_address)
    args = parser.parse_args(argv)
    if not (args.arch or args.pci):
        parser.error("probe requires --arch gfxNNNN or --pci DDDD:BB:SS.F")
    arch = args.arch or detect_arch(args.pci)
    if args.pci:
        try:
            level = (
                (Path("/sys/bus/pci/devices") / args.pci / "power_dpm_force_performance_level").read_text().strip()
            )
        except OSError:
            level = "unavailable"
        if level != "profile_standard":
            print(f"WARNING: {args.pci} performance level {level}. L2/TCC counters may read low.", file=sys.stderr)
    compiler = find_hipcc()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target = args.out_dir / "counter_probe"
    rc = subprocess.run(
        [compiler, "-O2", f"--offload-arch={arch}", ROOT / "trace/counter_probe.hip", "-o", target], check=False
    )
    if rc.returncode:
        return rc.returncode
    print(f"Built {target} for {arch}")
    print("Run with one card visible")
    print(
        shlex.join(
            [
                guard(),
                "run",
                "--",
                "rocprofv3",
                "--pmc",
                "SQ_WAVES",
                "GRBM_COUNT",
                "GRBM_GUI_ACTIVE",
                "-d",
                str(args.out_dir / "pmc"),
                "-o",
                "p",
                "--output-format",
                "csv",
                "--",
                str(target.absolute()),
            ]
        )
    )
    print("Expect SQ_WAVES = 131072. APUs and iGPUs may expose fewer counters.")
    return 0
