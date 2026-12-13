#!/usr/bin/env python3
"""Optional PyTorch/ROCm worker. Load a trusted Python block, use an independent CPU oracle."""

import ctypes
import json
import os
import runpy
import sys
from pathlib import Path

# Verify the device in this process before creating tensors. Local HIP device 0
# is the sole card the parent selected, independent of its physical ordinal.
expected = os.environ["GPU_LAB_EXPECT_PCI"]
hip = ctypes.CDLL("libamdhip64.so")
count = ctypes.c_int()
pci = ctypes.create_string_buffer(64)
if (
    hip.hipGetDeviceCount(ctypes.byref(count))
    or count.value != 1
    or hip.hipDeviceGetPCIBusId(pci, len(pci), 0)
    or pci.value.decode().lower() != expected
):
    sys.exit("unexpected HIP visibility")

import torch
import torch.nn.functional as F


def measure(block, rows):
    # Build identical host inputs for both arms. Any new block with the same
    # interface can be tried without teaching GPU Lab its architecture.
    gen = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, 512, generator=gen)
    w = torch.randn(1024, 512, generator=gen) / 32
    a, b = (x.double() @ w.double().T).chunk(2, dim=-1)
    answer = F.silu(a) * b
    inputs = x.cuda(), w.cuda()
    output = block(*inputs)
    if output.device.type != "cuda" or output.shape != answer.shape:
        raise ValueError("expected one GPU output with the reference shape")
    error = (output.cpu().double() - answer).abs().max().item()
    result = {
        "id": f"gated-projection/rows={rows}",
        "reference": "cpu-f64-v1/abs-max",
        "error": error,
        "tolerance": 5e-5,
        "samples_us": [],
    }
    if error > result["tolerance"]:
        return result
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    # Batch launches to amortize the cost of event timestamps. This is device
    # time between events and includes idle gaps if Python fails to feed the GPU.
    repeats = 64
    for batch in range(-4, 9):
        start.record()
        for _ in range(repeats):
            block(*inputs)
        end.record()
        end.synchronize()
        if batch >= 0:
            result["samples_us"].append(start.elapsed_time(end) * 1000 / repeats)
    return result


def main():
    if not torch.version.hip or torch.cuda.device_count() != 1:
        sys.exit("need ROCm PyTorch with exactly one visible device")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    block = runpy.run_path(str(Path(sys.argv[1]).resolve(strict=True)))["forward"]
    with torch.inference_mode():
        cases = [measure(block, n) for n in (1, 128, 512)]
    print(json.dumps({"schema": 1, "pci": pci.value.decode().lower(), "cases": cases}, allow_nan=False))


if __name__ == "__main__":
    main()
