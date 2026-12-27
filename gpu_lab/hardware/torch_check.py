"""Isolated optional worker for known-answer tests and empirical GPU calibration.

Invoked with a backend-enabled PyTorch interpreter, which need not contain GPU Lab.
Only this file and the example PyTorch worker import the optional framework.
"""

from __future__ import annotations

import json
import math
import runpy
import sys
import time
from pathlib import Path
from statistics import median


def known_answers(torch, device):
    # Integer-valued floats, odd vector length, non-square matrix. All sums are
    # exactly representable. Independent host results use integer arithmetic.
    a = (torch.arange(4099) % 29) - 14
    b = (torch.arange(4099) % 17) - 8
    x, y = a[: 37 * 19].reshape(37, 19), b[: 19 * 43].reshape(19, 43)
    vector = a.float().to(device) + b.float().to(device)
    matrix = x.float().to(device) @ y.float().to(device)
    for name, actual, expected in (("vector_add", vector, a + b), ("matmul", matrix, x @ y)):
        if actual.device != device or not torch.equal(actual.cpu(), expected.float()):
            raise ValueError(f"{name} disagrees with the CPU reference")
    return {"vector_add": 4099, "matmul": [37, 19, 43]}


def timed(operation, sync, repeats, seconds=0):
    """Return per-operation wall times in seconds with a synchronized batch boundary."""
    for _ in range(3):
        operation()
    sync()
    samples = []
    until = time.perf_counter() + seconds
    while len(samples) < 9 or time.perf_counter() < until:
        start = time.perf_counter_ns()
        for _ in range(repeats):
            operation()
        sync()
        elapsed = (time.perf_counter_ns() - start) * 1e-9 / repeats
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("nonpositive or invalid timer reading")
        samples.append(elapsed)
    return {
        "seconds": median(samples),
        "batches": len(samples),
        "repeats": repeats,
        "min_s": min(samples),
        "max_s": max(samples),
    }


def measure(torch, api, device, seconds):
    gen = torch.Generator().manual_seed(714)
    result = {}

    def record(name, operation, repeats, work, method, duration=0):
        timing = timed(operation, api.synchronize, repeats, duration)
        value = work / timing["seconds"] if work else timing["seconds"] * 1e6
        result[name] = {"value": value, "method": method, "timing": timing}

    # Each buffer is larger than the last-level caches on the target families.
    size = 256 * 2**20
    source = torch.randint(256, (size,), dtype=torch.uint8, generator=gen)
    a, b = source.to(device), torch.empty_like(source, device=device)
    record("stream_gbps", lambda: b.copy_(a), 8, 2 * size / 1e9, "256 MiB device copy, read plus write")
    if not torch.equal(b.cpu(), source):
        raise ValueError("device copy verification failed")
    host = source[: 32 * 2**20].pin_memory()
    if not host.is_pinned():
        raise ValueError("pinned host memory unavailable")
    dest = a[: host.numel()]
    dest.zero_()
    record(
        "host_to_device_gbps",
        lambda dest=dest, host=host: dest.copy_(host, non_blocking=True),
        4,
        host.numel() / 1e9,
        "32 MiB pinned host to device copy",
    )
    if not torch.equal(dest.cpu(), host):
        raise ValueError("host transfer verification failed")
    del a, b, dest, host, source

    x = torch.zeros(1, device=device, dtype=torch.float32)
    record("dispatch_us", lambda: x.add_(1), 512, None, "eager one-element add, host submission and drain")
    if x.item() != 3 + 512 * 9:
        raise ValueError("dispatch verification failed")

    dtypes = {"fp16": torch.float16}
    if hasattr(api, "is_bf16_supported"):
        try:
            if api.is_bf16_supported(including_emulation=False):
                dtypes["bf16"] = torch.bfloat16
        except TypeError:
            pass  # Older runtimes cannot distinguish emulation.
    for label, dtype in dtypes.items():
        n = 4096
        left, right = [torch.randint(-1, 2, (n, n), dtype=torch.int8, generator=gen) for _ in range(2)]
        reference = left[:32].float() @ right[:, :32].float()
        a, b = left.to(dtype=dtype, device=device), right.to(dtype=dtype, device=device)
        out = torch.empty_like(a)

        def matmul(a=a, b=b, out=out):
            torch.mm(a, b, out=out)

        record(
            "matrix_tflops." + label,
            matmul,
            8,
            2 * n**3 / 1e12,
            f"4096 square {label} torch.mm, 2*n^3 FLOPs",
            seconds,
        )
        if not torch.equal(out[:32, :32].cpu(), reference.to(dtype)) or not torch.isfinite(out).all().item():
            raise ValueError(f"{label} matrix verification failed")
    return result


def main():
    try:
        import torch
    except ImportError as exc:
        raise ValueError("set GPU_LAB_TORCH_PYTHON to a Python with GPU-enabled PyTorch") from exc
    native = runpy.run_path(str(Path(__file__).with_name("native.py")))
    identity, api, device = native["torch_device"](torch)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        record = {
            "schema": 1,
            "identity": identity,
            "torch": str(torch.__version__),
            "checks": known_answers(torch, device),
        }
        if len(sys.argv) > 1:
            record["measurements"] = measure(torch, api, device, float(sys.argv[1]))
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as error:
        sys.exit(f"error: {error}")
