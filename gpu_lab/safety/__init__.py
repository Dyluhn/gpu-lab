"""Safety helpers for RDNA 3 / RDNA 4 execution and process termination."""
from gpu_lab.safety.gpu_exit import (
    enable_hip_launch_blocking,
    gpu_safe_exit,
    gpu_warmup_matmul,
)
from gpu_lab.safety.rdna4_exit import rdna4_safe_exit, rdna4_warmup_matmul

__all__ = [
    "enable_hip_launch_blocking",
    "gpu_safe_exit",
    "gpu_warmup_matmul",
    "rdna4_safe_exit",
    "rdna4_warmup_matmul",
]
