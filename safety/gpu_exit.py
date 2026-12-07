"""GPU exit helper and process teardown for RDNA 3 (gfx11) and RDNA 4 (gfx12).

Provides the clean exit sequence used to avoid kernel hangs / MES timeouts on consumer RDNA
cards and APUs when a GPU process terminates. Nothing in it is specific to one ISA.

Sequence:
1. synchronize
2. release owned tensors
3. garbage collect
4. empty cache
5. synchronize
6. sleep 1.5 seconds
7. os._exit

Merely importing this module does not touch a GPU or modify global execution mode.

The CLI (`bin/gpu-safe-exit --pid PID`) terminates a running GPU process: SIGTERM, a grace period,
SIGKILL only if it is still alive, then a driver settle delay. `--dry-run` prints the plan only.
"""

from __future__ import annotations

import gc
import os
import sys
import time
from typing import Any, Callable, Sequence


def enable_hip_launch_blocking() -> None:
    """Opt-in helper to enable synchronous HIP launch debugging.
    
    Must NOT be enabled by default on import.
    """
    os.environ["HIP_LAUNCH_BLOCKING"] = "1"


def gpu_warmup_matmul(
    m: int = 1024,
    n: int = 1024,
    k: int = 1024,
    device: str = "cuda",
    matmul_fn: Callable[[int, int, int, str], Any] | None = None,
) -> Any:
    """Optional warmup matmul for driver / pipeline initialization.
    
    Only executes when explicitly called; never on module import.
    """
    if matmul_fn is not None:
        return matmul_fn(m, n, k, device)

    # Lazy import to ensure zero GPU touch on module import
    import torch

    a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    b = torch.randn(k, n, device=device, dtype=torch.bfloat16)
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    return c


def gpu_safe_exit(
    owned_tensors: list[Any] | dict[Any, Any] | None = None,
    cleanup_fn: Callable[[], None] | None = None,
    exit_code: int = 0,
    sync_fn: Callable[[], None] | None = None,
    empty_cache_fn: Callable[[], None] | None = None,
    gc_collect_fn: Callable[[], int] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    exit_fn: Callable[[int], None] | None = None,
) -> None:
    """Execute the clean exit sequence (RDNA 3 and RDNA 4).

    Args:
        owned_tensors: Container (list or dict) containing caller tensor references
                       that will be mutated / cleared in-place.
        cleanup_fn: Optional extra callback to release references before gc.
        exit_code: Process exit code to pass to exit_fn (default 0).
        sync_fn: Injectable GPU synchronize callable (defaults to torch.cuda.synchronize).
        empty_cache_fn: Injectable memory release callable (defaults to torch.cuda.empty_cache).
        gc_collect_fn: Injectable garbage collection callable (defaults to gc.collect).
        sleep_fn: Injectable sleep callable (defaults to time.sleep).
        exit_fn: Injectable exit callable (defaults to os._exit).
    """
    # Fallback to default runtime implementations if not injected
    if sync_fn is None:
        def _default_sync() -> None:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass
        sync_fn = _default_sync

    if empty_cache_fn is None:
        def _default_empty_cache() -> None:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        empty_cache_fn = _default_empty_cache

    if gc_collect_fn is None:
        gc_collect_fn = gc.collect

    if sleep_fn is None:
        sleep_fn = time.sleep

    if exit_fn is None:
        exit_fn = os._exit

    # 1. Synchronize in-flight work
    sync_fn()

    # 2. Release owned tensor references
    if owned_tensors is not None:
        if isinstance(owned_tensors, list):
            owned_tensors.clear()
        elif isinstance(owned_tensors, dict):
            owned_tensors.clear()
    if cleanup_fn is not None:
        cleanup_fn()

    # 3. Garbage collection
    gc_collect_fn()

    # 4. Empty CUDA / HIP memory cache
    empty_cache_fn()

    # 5. Second synchronize to ensure driver deallocations finish
    sync_fn()

    # 6. Driver settle delay (1.5 seconds)
    sleep_fn(1.5)

    # 7. Low-level immediate process termination
    exit_fn(exit_code)


def terminate(pid: int, timeout: float = 5.0, settle: float = 1.5, dry_run: bool = False,
              sleep_fn: Callable[[float], None] = time.sleep) -> str:
    """SIGTERM, wait up to `timeout`, SIGKILL if still alive, then the settle delay.
    Returns one of: "absent", "terminated", "killed", "dry-run"."""
    import signal
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return "absent"
    if dry_run:
        return "dry-run"
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        sleep_fn(0.1)
        if not _alive(pid):
            sleep_fn(settle)
            return "terminated"
    os.kill(pid, signal.SIGKILL)
    while _alive(pid):
        sleep_fn(0.05)
    sleep_fn(settle)
    return "killed"


def _alive(pid: int) -> bool:
    """True while `pid` exists and is not a zombie (a zombie holds no GPU context)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def main(argv: Sequence[str] | None = None, prog: str = "gpu-safe-exit") -> int:
    import argparse
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Terminate a GPU process cleanly (RDNA 3 / RDNA 4): SIGTERM, grace period, "
                    "SIGKILL only if needed, then a driver settle delay.",
    )
    parser.add_argument("--pid", type=int, help="Target process PID to terminate cleanly")
    parser.add_argument("--timeout", type=float, default=5.0, help="Grace period before SIGKILL (seconds)")
    parser.add_argument("--settle", type=float, default=1.5, help="Driver settle delay after exit (seconds)")
    parser.add_argument("--dry-run", action="store_true", help="Report what would be done; send no signal")
    args = parser.parse_args(argv)
    if not args.pid:
        parser.print_help()
        return 0 if args.dry_run else 2
    if args.timeout < 0 or args.settle < 0:
        parser.error("--timeout and --settle must be non-negative")
    try:
        outcome = terminate(args.pid, args.timeout, args.settle, args.dry_run)
    except PermissionError:
        print(f"{prog}: no permission to signal process {args.pid}", file=sys.stderr)
        return 2
    messages = {
        "absent": f"Process {args.pid} does not exist.",
        "dry-run": f"DRY-RUN: would SIGTERM {args.pid}, wait {args.timeout}s, SIGKILL if alive, settle {args.settle}s",
        "terminated": f"Process {args.pid} terminated cleanly after SIGTERM; settle {args.settle}s observed.",
        "killed": f"Process {args.pid} ignored SIGTERM for {args.timeout}s; SIGKILL sent; settle {args.settle}s observed.",
    }
    print(messages[outcome])
    return 1 if outcome == "absent" else 0


if __name__ == "__main__":
    sys.exit(main())
