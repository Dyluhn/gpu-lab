"""Run optional framework checks and export only an explicit allow-list of evidence."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

from gpu_lab import __version__
from gpu_lab.calibrate.run import put_metric, select_calibration, source_version
from gpu_lab.feedback.session import calibrate, digest, load_object, save
from gpu_lab.sol.ceilings import parse_calibration

WORKER = Path(__file__).with_name("torch_check.py")
CHECKS = {"vector_add": 4099, "matmul": [37, 19, 43]}
REQUIRED = {"stream_gbps", "host_to_device_gbps", "dispatch_us", "matrix_tflops.fp16"}
OPTIONAL = {"matrix_tflops.bf16"}
API = {"amd": "hip", "nvidia": "cuda", "intel": "level_zero"}
ARCH = {"amd": r"gfx(?:11|12)[0-9a-f]{2}", "nvidia": r"sm_[0-9]{2,3}", "intel": r"intel-[0-9a-f]{4}"}


def torch_check(session, seconds=None):
    interpreter = os.environ.get("GPU_LAB_TORCH_PYTHON") or shutil.which("python3") or sys.executable
    args = [interpreter, "-I", WORKER]
    if seconds is not None:
        args.append(str(seconds))
    folder = session.run("measure" if seconds is not None else "correctness", args)
    result = load_object(folder / "stdout.log")
    identity = result.get("identity", {})
    if (
        result.get("schema") != 1
        or result.get("checks") != CHECKS
        or not isinstance(result.get("torch"), str)
    ):
        raise ValueError("missing known-answer checks")
    fields = ["pci", "visible", API[session.backend]]
    if session.backend != "amd":
        fields.extend(["backend", "runtime_key", "arch"])
    if any(identity.get(key) != session.identity[key] for key in fields):
        raise ValueError("worker and runtime probe reported different devices")
    return result


def torch_profile(session, seconds):
    result = torch_check(session, seconds)
    records = result.get("measurements")
    if not isinstance(records, dict) or not REQUIRED <= records.keys() <= REQUIRED | OPTIONAL:
        raise ValueError("missing or unexpected PyTorch measurements")
    card = {"skipped": {"graph_dispatch_us": "graph replay is outside the eager PyTorch calibration"}}
    if "matrix_tflops.bf16" not in records:
        card["skipped"]["matrix_tflops.bf16"] = "runtime did not confirm native bf16 support"
    commit = source_version()
    source = digest(WORKER)
    stamp = datetime.now(UTC).isoformat()
    for name, row in records.items():
        timing = row["timing"]
        if not (
            type(timing["batches"]) is int
            and timing["batches"] >= 9
            and type(timing["repeats"]) is int
            and timing["repeats"] >= 1
            and 0 < timing["min_s"] <= timing["seconds"] <= timing["max_s"]
            and math.isfinite(timing["max_s"])
            and isinstance(row["method"], str)
            and row["method"]
        ):
            raise ValueError(f"{name}: invalid measurement evidence")
        method = json.dumps(
            {
                "measurement": row["method"],
                "statistic": "median synchronized wall time per operation",
                "torch": result["torch"],
                "backend": session.backend,
                "worker_sha256": source,
                **timing,
            },
            sort_keys=True,
        )
        put_metric(
            card, name, {"value": row["value"], "method": method, "commit": commit, "measured_at": stamp}
        )
    parse_calibration({"calibration": card})
    cards = {session.pci: card}
    return {
        "calibration_cards": {"cards": cards, "pairs": {}},
        "calibration": select_calibration(cards, {}, session.pci),
    }


def public_report(identity, *, tested=False, machine=None):
    """No copied dictionaries, paths, addresses, user data, IDs, logs or external uploads."""
    backend = identity["backend"]
    api = API[backend]
    arch = identity["arch"]
    if not re.fullmatch(ARCH[backend], arch) or type(identity[api]) is not int or identity[api] <= 0:
        raise ValueError("unexpected architecture or driver API version")
    report = {
        "schema": 1,
        "gpu_lab": __version__,
        "backend": backend,
        "arch": arch,
        "api": api,
        "api_version": identity[api],
        "level": "identity",
    }
    if tested:
        report.update(level="runtime", checks=dict(CHECKS))
    if machine is not None:
        if not tested:
            raise ValueError("performance evidence requires known-answer checks")
        measured = parse_calibration(machine)
        names = REQUIRED | OPTIONAL | {"graph_dispatch_us", "matrix_tflops.fp8"}
        metrics = {k: v.value for k, v in measured.values.items() if k in names}
        if not REQUIRED <= metrics.keys():
            raise ValueError("incomplete performance record")
        report.update(
            level="performance", metrics=metrics, method="hip" if backend == "amd" else "torch-eager"
        )
    return report


def verify(session, args):
    if len(session.devices) != 1:
        raise ValueError("verify requires one physical GPU")
    if not args.probe_only:
        torch_check(session)
    machine = None
    if args.performance:
        calibrate(session, args.seconds)
        machine = load_object(session.out / "machine.json")
    report = public_report(session.identity, tested=not args.probe_only, machine=machine)
    path = session.out / "validation.json"
    save(path, report)
    return {"verdict": "verified", "level": report["level"], "validation": str(path)}
