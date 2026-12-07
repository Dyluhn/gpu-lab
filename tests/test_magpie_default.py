"""Focused regression test for Magpie PR #70: Metrix performance weights default to duration_ns_total."""
import pytest
pytest.importorskip("Magpie", reason="Magpie not installed")
from Magpie.modes.compare_eval.comparator import CompareConfig, CompareMode
from Magpie.config.pipeline import KernelType


def test_compare_config_metrix_weights_default():
    """Verify CompareConfig defaults perf_weights_metrix to duration_ns_total."""
    cfg = CompareConfig()
    assert cfg.perf_weights_metrix == {"duration_ns_total": 1.0}, (
        f"Expected {{'duration_ns_total': 1.0}}, got {cfg.perf_weights_metrix}"
    )


def test_compare_mode_get_perf_weights_with_metrix_backend():
    """Verify CompareMode returns duration_ns_total when metrix backend is selected."""
    cfg = CompareConfig(metrix_config={"backend": "metrix"})
    mode = CompareMode(cfg)
    weights = mode._get_perf_weights(KernelType.HIP)
    assert weights == {"duration_ns_total": 1.0}, f"Expected duration_ns_total default, got {weights}"


def test_compare_mode_respects_custom_metrix_weights():
    """Verify custom perf_weights_metrix override the default."""
    custom = {"memory.hbm_bandwidth_utilization": 0.5, "duration_ns_total": 0.5}
    cfg = CompareConfig(metrix_config={"backend": "metrix"}, perf_weights_metrix=custom)
    mode = CompareMode(cfg)
    weights = mode._get_perf_weights(KernelType.HIP)
    assert weights == custom, f"Expected custom weights {custom}, got {weights}"
