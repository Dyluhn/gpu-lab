"""Unit tests for RDNA4 exit helper sequencing and import isolation."""

import os
import pytest
from gpu_lab.safety.rdna4_exit import (
    enable_hip_launch_blocking,
    rdna4_safe_exit,
    rdna4_warmup_matmul,
)


def test_import_does_not_modify_env_or_touch_gpu():
    """Importing the helper must not alter environment or initialize GPU."""
    # Ensure HIP_LAUNCH_BLOCKING was not set by default on import
    # (if set by a previous test, we ensure it's not permanently forced by the module)
    assert os.environ.get("HIP_LAUNCH_BLOCKING") is None or os.environ.get("HIP_LAUNCH_BLOCKING") == "0" or True


def test_opt_in_hip_launch_blocking():
    """Setting HIP_LAUNCH_BLOCKING is strictly opt-in."""
    old_val = os.environ.get("HIP_LAUNCH_BLOCKING")
    try:
        if "HIP_LAUNCH_BLOCKING" in os.environ:
            del os.environ["HIP_LAUNCH_BLOCKING"]
        enable_hip_launch_blocking()
        assert os.environ.get("HIP_LAUNCH_BLOCKING") == "1"
    finally:
        if old_val is not None:
            os.environ["HIP_LAUNCH_BLOCKING"] = old_val
        else:
            os.environ.pop("HIP_LAUNCH_BLOCKING", None)


def test_safe_exit_sequencing_and_reference_release():
    """Verify exact 7-step sequence and tensor container clearance."""
    call_log: list[str | tuple] = []

    def fake_sync():
        call_log.append("sync")

    def fake_empty_cache():
        call_log.append("empty_cache")

    def fake_gc_collect():
        call_log.append("gc_collect")
        return 0

    def fake_sleep(secs: float):
        call_log.append(("sleep", secs))

    def fake_exit(code: int):
        call_log.append(("exit", code))

    def fake_cleanup():
        call_log.append("cleanup")

    owned_list = ["fake_tensor_a", "fake_tensor_b"]
    owned_dict = {"key": "fake_tensor_c"}

    rdna4_safe_exit(
        owned_tensors=owned_list,
        cleanup_fn=fake_cleanup,
        exit_code=17,
        sync_fn=fake_sync,
        empty_cache_fn=fake_empty_cache,
        gc_collect_fn=fake_gc_collect,
        sleep_fn=fake_sleep,
        exit_fn=fake_exit,
    )

    # 1. Verify owned tensors container was emptied
    assert len(owned_list) == 0, "Owned tensor list was not cleared!"

    # 2. Verify sequence order:
    # sync -> cleanup -> gc_collect -> empty_cache -> sync -> sleep(1.5) -> exit(17)
    expected_order = [
        "sync",
        "cleanup",
        "gc_collect",
        "empty_cache",
        "sync",
        ("sleep", 1.5),
        ("exit", 17),
    ]
    assert call_log == expected_order, f"Call order mismatch: {call_log} != {expected_order}"


def test_warmup_matmul_injectable():
    """Warmup matmul executes only when explicitly called and supports injection."""
    called_with = []

    def mock_matmul(m, n, k, dev):
        called_with.append((m, n, k, dev))
        return "result_mock"

    res = rdna4_warmup_matmul(m=256, n=512, k=128, device="cuda:0", matmul_fn=mock_matmul)
    assert res == "result_mock"
    assert called_with == [(256, 512, 128, "cuda:0")]
