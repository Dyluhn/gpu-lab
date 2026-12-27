"""Tests for trace/categories/ presets, preset resolution, and --categories validation."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from gpu_lab.trace.analyzer import available_presets, categorize, load_categories, main, resolve_categories_path

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES_DIR = ROOT / "trace" / "categories"
FIXTURES_DIR = ROOT / "trace" / "fixtures"
EXPECTED_PRESETS = ("generic_hip", "radiance", "vllm")


def test_available_presets_lists_shipped_files():
    assert available_presets() == sorted(EXPECTED_PRESETS)


@pytest.mark.parametrize("preset", EXPECTED_PRESETS)
def test_every_preset_loads_by_name_and_path(preset):
    by_name = load_categories(preset)
    by_path = load_categories(CATEGORIES_DIR / f"{preset}.json")
    assert by_name == by_path
    assert len(by_name) >= 2
    assert by_name[-1][0] == "other"


def test_radiance_preset_matches_default_categories():
    assert load_categories("radiance") == load_categories()


def test_generic_hip_contains_expected_classes():
    classes = {name for name, _ in load_categories("generic_hip")}
    assert classes == {"gemm", "attention", "moe", "norm", "collective", "elementwise", "memcpy", "other"}


@pytest.mark.parametrize("kernel, expected", [
    ("Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_M", "gemm"),
    ("rocblas_sgemm_strided_batched", "gemm"),
    ("ck::tensor_operation::device::GridwiseGemm_xdl_cshuffle", "gemm"),
    ("triton_mm_0", "gemm"),
    ("wvSplitK_hf_sml_", "gemm"),
    ("paged_attention_v2_kernel", "attention"),
    ("ck_tile::FmhaFwdKernel", "attention"),
    ("aotriton::v2::flash::attn_fwd", "attention"),
    ("reshape_and_cache_flash_kernel", "attention"),
    ("fused_moe_kernel", "moe"),
    ("ck_moe_stage1_gemm_bf16", "moe"),
    ("topk_softmax", "moe"),
    ("triton_poi_fused_add_rms_norm_0", "norm"),
    ("fused_add_rms_norm_kernel", "norm"),
    ("at::native::vectorized_layer_norm_kernel", "norm"),
    ("ck::DeviceNormalization", "norm"),
    ("rcclDevKernel_AllReduce_Sum_f16_RING_LL", "collective"),
    ("cross_device_reduce_1stage", "collective"),
    ("silu_and_mul_kernel", "elementwise"),
    ("at::native::vectorized_elementwise_kernel", "elementwise"),
    ("triton_red_fused_sum_0", "elementwise"),
    ("dynamic_scaled_fp8_quant_kernel", "elementwise"),
    ("hipMemcpyAsync", "memcpy"),
    ("Memcpy HtoD", "memcpy"),
    ("__amd_rocclr_batchMemOp", "memcpy"),
    ("unclassified_custom_kernel", "other"),
])
def test_generic_hip_categorizes_representative_kernels(kernel, expected):
    rules = load_categories("generic_hip")
    assert categorize(kernel, rules) == expected


@pytest.mark.parametrize("kernel, expected", [
    ("triton_flash_attention_fwd", "attention"),
    ("_attn_fwd", "attention"),
    ("paged_attention_v2_kernel", "attention"),
    ("fused_moe_kernel", "moe"),
    ("topk_softmax", "moe"),
    ("triton_poi_fused_add_rms_norm_0", "norm"),
    ("rcclDevKernel_AllReduce_Sum_f16_RING_LL", "collective"),
    ("Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_M", "gemm"),
    ("wvSplitK_hf_sml_", "gemm"),
    ("triton_mm_0", "gemm"),
    ("silu_and_mul_kernel", "elementwise"),
    ("Memcpy HtoD", "copy-memset"),
    ("unclassified_kernel", "other"),
])
def test_vllm_preset_categorizes_vllm_rocm_kernels(kernel, expected):
    rules = load_categories("vllm")
    assert categorize(kernel, rules) == expected


def test_cli_accepts_bare_preset_name():
    proc = subprocess.run(
        [str(ROOT / "bin" / "trace-analyze"), str(FIXTURES_DIR / "rocprof"), "--categories", "generic_hip"],
        capture_output=True, text=True, check=True,
    )
    report = json.loads(proc.stdout)
    rank1_cats = set(report["ranks"]["1"]["categories_ms"])
    assert rank1_cats <= {"gemm", "attention", "moe", "norm", "collective", "elementwise", "memcpy", "other"}
    assert "gemm" in rank1_cats or "moe" in rank1_cats


@pytest.mark.parametrize("payload, match", [
    ("{not valid json", "cannot read categories JSON"),
    ("{}", "nonempty list"),
    ("[]", "nonempty list"),
    ('[["only_one"]]', "rule 0"),
    ('[["gemm", ""]]', "rule 0"),
    ('[["gemm", 123]]', "rule 0"),
    ('[["bad", "[unclosed"]]', "invalid regex"),
])
def test_bad_categories_file_raises_clear_error(tmp_path, payload, match):
    bad = tmp_path / "bad.json"
    bad.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_categories(bad)


def test_missing_preset_raises_clear_error():
    with pytest.raises(ValueError, match="not found.*generic_hip"):
        resolve_categories_path("does_not_exist")


def test_cli_bad_categories_exits_2_with_clean_stderr(tmp_path, capsys):
    bad = tmp_path / "bad_regex.json"
    bad.write_text(json.dumps([["broken", "("]]), encoding="utf-8")
    code = main([str(FIXTURES_DIR / "rocprof"), "--categories", str(bad)])
    err = capsys.readouterr().err
    assert code == 2
    assert "invalid regex" in err
    assert "Traceback" not in err
