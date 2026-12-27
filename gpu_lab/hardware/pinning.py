"""Resolve one physical PCI address to a narrow runtime mask under reservation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from gpu_lab.hardware.telemetry import monitor

PROBE = Path(__file__).with_name("native.py")
INTEL_ORDER = {
    "ZE_ENABLE_PCI_ID_DEVICE_ORDER": "1",
    "ZE_FLAT_DEVICE_HIERARCHY": "COMPOSITE",
    "ONEAPI_DEVICE_SELECTOR": "level_zero:gpu",
}


def check_parent(backend, parent):
    if backend == "nvidia":
        if "CUDA_VISIBLE_DEVICES" in parent and any(
            not token.startswith("GPU-") for token in parent["CUDA_VISIBLE_DEVICES"].split(",")
        ):
            raise ValueError("use full GPU UUIDs in inherited CUDA_VISIBLE_DEVICES for PCI selection")
    elif backend == "intel":
        for key in ("ZE_AFFINITY_MASK", "SYCL_DEVICE_FILTER", "ZE_DEVICE_FILTER", *INTEL_ORDER):
            if key in parent and parent[key] != INTEL_ORDER.get(key):
                raise ValueError(f"ambiguous inherited {key} for Intel PCI selection")
    else:
        raise ValueError(f"unknown hardware backend {backend}")


def bind(backend, pci, parent, timeout):
    check_parent(backend, parent)
    env = dict(parent, GPU_LAB_EXPECT_PCI=pci, GPU_LAB_BACKEND=backend)
    if backend == "nvidia":
        with monitor(backend, pci) as reader:
            uuid = reader.selector()
        if uuid not in parent.get("CUDA_VISIBLE_DEVICES", uuid).split(","):
            raise ValueError(f"{pci} is outside inherited CUDA_VISIBLE_DEVICES")
        env.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID")
        return env
    env.update(INTEL_ORDER)
    # The Level Zero loader caches masks on initialization. Resolve in a short-lived
    # process, then verify again in a fresh masked process under the GPU guard.
    result = subprocess.run(
        [sys.executable, "-I", PROBE, "resolve-intel"],
        env=env,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
        capture_output=True,
        timeout=timeout,
    )
    if result.returncode:
        raise ValueError(f"Level Zero enumeration failed: {result.stderr.strip()[:300]}")
    rows = json.loads(result.stdout)
    matches = [i for i, row in enumerate(rows) if row["pci"] == pci]
    if len(matches) != 1:
        raise ValueError(f"Level Zero could not uniquely resolve {pci}")
    index = matches[0]
    if rows[index]["integrated"]:
        raise ValueError("guarded Intel jobs require a discrete GPU")
    env["ZE_AFFINITY_MASK"] = str(index)
    return env
