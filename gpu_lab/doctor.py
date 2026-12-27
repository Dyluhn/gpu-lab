"""Check the application and optional tools without loading the GPU runtime."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil

from gpu_lab import __version__
from gpu_lab.calibrate.run import find_hipcc
from gpu_lab.feedback.devices import discover
from gpu_lab.paths import PACKAGE, ROOT

MODULES = {
    "numpy": ("numpy", "full-vocabulary NPZ scoring", "install numpy alongside GPU Lab"),
    "tracelens": ("TraceLens", "rocprof JSON", "use the trace dependency group"),
    "hta": ("hta", "PyTorch traces", "use the trace dependency group"),
}
PROGRAMS = {"rocprofv3": "trace capture", "guidellm": "HTTP load generation"}
CAPABILITIES = ("hipcc", "kfd", "lds", *MODULES, *PROGRAMS)


def diagnose() -> dict:
    checks = {}

    def add(key, ok, detail):
        checks[key] = {"available": bool(ok), "detail": detail}

    yaml = importlib.util.find_spec("yaml")
    add("pyyaml", yaml, "installed" if yaml else "install PyYAML in the same Python environment")
    required = (
        "contract/contracts/fast.yaml",
        "contract/metrics_maps/vllm.json",
        "trace/categories/generic_hip.json",
        "calibrate/bench.hpp",
        "calibrate/stream.hip",
        "bin/gpu-lab",
        "bin/gpu-guard",
    )
    missing = [file for file in required if not (ROOT / file).is_file()]
    if not (PACKAGE / "workflow/report.css").is_file():
        missing.append("workflow/report.css")
    add("resources", not missing, f"missing {', '.join(missing)}" if missing else "presets and helpers installed")
    if yaml:
        from gpu_lab.safety.lds_check import find_readobj_tool

        readobj = find_readobj_tool()
        add("lds", readobj, readobj or "set ROCM_PATH or put llvm-readobj on PATH")
    try:
        add("hipcc", True, find_hipcc())
    except ValueError as exc:
        add("hipcc", False, str(exc))
    try:
        devices = discover()
        summary = ", ".join(f"{d.ordinal} {d.arch}" + (" (display)" if d.connectors() else "") for d in devices)
        accessible = os.access("/dev/kfd", os.R_OK | os.W_OK)
        if not accessible:
            summary = (summary + ", " if summary else "") + "no read/write access to /dev/kfd"
        add("kfd", devices and accessible, summary or "no AMD GPU nodes")
    except (OSError, KeyError, ValueError) as exc:
        add("kfd", False, str(exc))
    for key, (module, purpose, install) in MODULES.items():
        found = importlib.util.find_spec(module)
        add(key, found, purpose if found else f"{purpose} ({install})")
    for key, purpose in PROGRAMS.items():
        program = shutil.which(key)
        add(key, program, program or f"{purpose} (put {key} on PATH)")
    return {"schema": 1, "version": __version__, "python": platform.python_version(), "checks": checks}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gpu-lab doctor", description=__doc__)
    parser.add_argument("--json", action="store_true", help="print machine-readable checks")
    parser.add_argument(
        "--require",
        action="append",
        default=[],
        choices=CAPABILITIES,
        help="also require this capability (repeatable)",
    )
    args = parser.parse_args(argv)
    result = diagnose()
    required = {"pyyaml", "resources", *args.require}
    result["missing"] = sorted(key for key in required if not result["checks"].get(key, {}).get("available"))
    if args.json:
        print(json.dumps(result))
    else:
        print(f"GPU Lab {__version__}   Python {result['python']}")
        for key, check in result["checks"].items():
            status = "ok" if check["available"] else "missing" if key in required else "optional"
            print(f"  {key:10} {status:9} {check['detail']}")
        if not result["missing"]:
            print("\nCore tools are ready. Try 'gpu-lab demo'.")
        print("GPU availability and HIP device identity are checked separately by 'gpu-lab feedback probe'.")
    return 2 if result["missing"] else 0


def devices(argv):
    parser = argparse.ArgumentParser(
        prog="gpu-lab devices", description="Read AMD device topology without loading HIP."
    )
    parser.add_argument("--json", action="store_true", help="include hardware identity and PCI links")
    args = parser.parse_args(argv)
    try:
        rows = [device.public() for device in discover()]
    except (KeyError, ValueError, OSError) as exc:
        if args.json:
            print(json.dumps({"schema": 1, "verdict": "error", "reason": str(exc)}))
            return 2
        raise ValueError(f"{exc}. Local GPU work needs Linux AMD KFD. Try 'gpu-lab demo' offline.") from exc
    if args.json:
        print(json.dumps({"schema": 1, "devices": rows}))
    elif not rows:
        print("No AMD GPUs found. Try 'gpu-lab demo' offline.")
    else:
        print("KFD   PCI address   Target    DRM       VRAM used    Busy    Connected displays")
        for row in rows:
            used = row["used_bytes"]
            memory = f"{used / 2**20:,.0f} MiB" if used is not None else "unknown"
            busy = f"{row['busy_pct']}%" if row["busy_pct"] is not None else "?"
            displays = ", ".join(row["connectors"]) or "none"
            print(
                f"{row['ordinal']:<5} {row['pci']:<13} {row['arch']:<9} {row['card']:<7} "
                f"{memory:>11}    {busy:>4}    {displays}"
            )
        print("\nChoose a free, non-display GPU. Check it with 'gpu-lab feedback probe --device PCI'.")
    return 0
