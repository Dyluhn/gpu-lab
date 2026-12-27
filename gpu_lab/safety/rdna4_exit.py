"""Backward-compatible names for safety.gpu_exit (the helper is not RDNA 4 specific).

`bin/rdna4-exit` and `from safety.rdna4_exit import rdna4_safe_exit` keep working; new code should use
`bin/gpu-safe-exit` and `safety.gpu_exit.gpu_safe_exit`.
"""
from __future__ import annotations

import sys

from gpu_lab.safety.gpu_exit import enable_hip_launch_blocking, gpu_safe_exit, gpu_warmup_matmul, main as _main, terminate

rdna4_safe_exit = gpu_safe_exit
rdna4_warmup_matmul = gpu_warmup_matmul

__all__ = ["enable_hip_launch_blocking", "rdna4_safe_exit", "rdna4_warmup_matmul", "gpu_safe_exit",
           "gpu_warmup_matmul", "terminate"]


def main(argv=None) -> int:
    return _main(argv, prog="rdna4-exit")


if __name__ == "__main__":
    sys.exit(main())
