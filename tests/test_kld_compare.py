# SPDX-License-Identifier: Apache-2.0
"""Fixture-based EXL3 metadata, explicit runtime paths, command and log checks."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from gpu_lab.kld.config import ENGINE_DIR_ENV, ModelCompatibilityError, validate_reference_model
from gpu_lab.kld.compare import build_model_diff_command, build_qbench_yaml, parse_model_diff_log

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "bin" / "kld-compare"
FIXTURES = ROOT / "kld" / "fixtures"

SAMPLE_MODEL_DIFF_LOG = """
 -- Loaded model config
    Architecture: FixtureForCausalLM
 -- Created model instances:
 -- Loaded tokenizer
    Vocab size: 248077
 -- model.language_model.embed_tokens               rfn_err: 0.000000   max_diff/norm: 0.000000   sqnr:  99.000000   cos_err: 0.000000
 -- model.language_model.layers.0                   rfn_err: 0.015420   max_diff/norm: 0.042100   sqnr:  28.450120   cos_err: 0.000210
 -- model.language_model.layers.1                   rfn_err: 0.018930   max_diff/norm: 0.051200   sqnr:  26.120300   cos_err: 0.000340
 -- A perplexity: 14.28512345
 -- B perplexity: 13.91234567
 -- A label in top-K:
      K = 1: 0.6540
      K = 2: 0.7620
      K = 3: 0.8150
      K = 4: 0.8490
      K = 5: 0.8710
 -- B label in top-K:
      K = 1: 0.6610
      K = 2: 0.7680
      K = 3: 0.8210
      K = 4: 0.8530
      K = 5: 0.8750
 -- Top-K agreement, A vs B:
      K = 1: 0.8920
      K = 2: 0.9340
      K = 3: 0.9560
      K = 4: 0.9680
      K = 5: 0.9750
 -- KL divergence (A, B):  0.03456789
 -- KL divergence (B, A):  0.03219876
 -- KL divergence (A, B), per-token: median 0.00812345   p90 0.07654321
 -- KL divergence (A, B), by reference confidence:
      B top-prob [0.00, 0.25):   4.8% of tokens   mean 0.089123   median 0.045120
      B top-prob [0.25, 0.50):  12.3% of tokens   mean 0.051234   median 0.023450
      B top-prob [0.50, 0.75):  24.5% of tokens   mean 0.029876   median 0.011234
      B top-prob [0.75, 0.95):  38.1% of tokens   mean 0.015432   median 0.005432
      B top-prob [0.95, 1.01):  20.3% of tokens   mean 0.004321   median 0.001234
"""


@pytest.fixture
def reference():
    return FIXTURES / "reference"


@pytest.fixture
def runtime(tmp_path):
    engine = tmp_path / "evaluator"
    (engine / "eval").mkdir(parents=True)
    (engine / "eval" / "model_diff.py").write_text("# fixture evaluator")
    rocm = tmp_path / "rocm"
    rocm.mkdir()
    return {"python_bin": sys.executable, "engine_dir": str(engine), "rocm_lib": str(rocm)}


@pytest.mark.parametrize("name,architecture,bits", [("reference", "DenseFixture", 5.25), ("separate_quant", "ExpertFixture", 3.5)])
def test_reference_model_metadata_and_validation(name, architecture, bits):
    metadata = validate_reference_model(FIXTURES / name)
    assert metadata["architecture"] == architecture
    assert metadata["bits"] == bits
    assert metadata["quantization_config"]["quant_method"] == "exl3"


def test_no_default_reference_model():
    with pytest.raises(ModelCompatibilityError, match="reference_model.*required"):
        validate_reference_model()


def test_no_default_reference_for_command():
    with pytest.raises(ModelCompatibilityError, match="reference_model.*required"):
        build_model_diff_command("candidate")


def test_no_default_reference_in_cli():
    result = subprocess.run([str(CLI), "--candidate", "candidate", "--dry-run"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "--reference" in result.stderr


@pytest.mark.parametrize("builder", [build_qbench_yaml, parse_model_diff_log])
def test_no_default_reference_for_auxiliary_modes(builder):
    with pytest.raises(ModelCompatibilityError, match="reference_model.*required"):
        builder("candidate")


def test_missing_reference_directory_is_refused(tmp_path):
    with pytest.raises(ModelCompatibilityError, match="does not exist"):
        validate_reference_model(tmp_path / "missing")


def test_missing_config_is_refused(tmp_path):
    with pytest.raises(ModelCompatibilityError, match="missing config.json"):
        validate_reference_model(tmp_path)


def test_non_exl3_format_is_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "other"}}))
    with pytest.raises(ModelCompatibilityError, match="quant_method"):
        validate_reference_model(tmp_path)


def test_missing_runtime_path_names_env_var(reference, monkeypatch):
    for name in ("GPU_LAB_PYTHON", ENGINE_DIR_ENV, "GPU_LAB_ROCM_LIB"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="GPU_LAB_PYTHON"):
        build_model_diff_command(reference, reference)


@pytest.mark.parametrize("key,env_name", [("python_bin", "GPU_LAB_PYTHON"), ("engine_dir", ENGINE_DIR_ENV), ("rocm_lib", "GPU_LAB_ROCM_LIB")])
def test_invalid_runtime_path_is_refused_by_name(reference, runtime, key, env_name, tmp_path):
    runtime[key] = str(tmp_path / "missing")
    with pytest.raises(ValueError, match=env_name):
        build_model_diff_command(reference, reference, **runtime)


def test_build_model_diff_command(reference, runtime):
    result = build_model_diff_command(reference, reference, rows=20, length=1024,
                                      device=1, batch_size=2, no_reconstruct=True, **runtime)
    command = result["command"]
    assert command[0].endswith("gpu-guard")
    assert command[command.index("-ma") + 1] == str(reference)
    assert command[command.index("-mb") + 1] == str(reference)
    assert command[command.index("-r") + 1] == "20"
    assert command[-1] == "-nr"
    assert runtime["rocm_lib"] in result["env"]["LD_LIBRARY_PATH"]
    assert result["reference_metadata"]["bits"] == 5.25


def test_runtime_paths_can_come_from_environment(reference, runtime, monkeypatch):
    for key, env_name in [("python_bin", "GPU_LAB_PYTHON"), ("engine_dir", ENGINE_DIR_ENV), ("rocm_lib", "GPU_LAB_ROCM_LIB")]:
        monkeypatch.setenv(env_name, runtime[key])
    result = build_model_diff_command(reference, reference, wrap_gpu_guard=False)
    assert result["command"][0] == runtime["python_bin"]


def test_qbench_uses_explicit_reference(reference):
    document = yaml.safe_load(build_qbench_yaml("candidate", candidate_label='label "quoted"', reference_model=reference))
    assert document["tokenizer"]["source"] == str(reference)
    assert document["models"][0]["source"] == str(reference)
    assert document["models"][1]["label"] == 'label "quoted"'


def test_parse_model_diff_metrics(reference):
    parsed = parse_model_diff_log(SAMPLE_MODEL_DIFF_LOG, reference_model=reference)
    assert parsed["a_perplexity"] == 14.28512345
    assert parsed["b_perplexity"] == 13.91234567
    assert parsed["kl_div_ab"] == 0.03456789
    assert parsed["kl_div_ba"] == 0.03219876
    assert parsed["kl_per_token_median"] == 0.00812345
    assert parsed["kl_per_token_p90"] == 0.07654321
    assert parsed["topk_agreement"][1] == 0.8920
    assert len(parsed["confidence_buckets"]) == 5
    assert len(parsed["layer_metrics"]) == 3


def test_parse_model_diff_metadata_comes_from_reference(reference):
    parsed = parse_model_diff_log("", reference_model=reference)
    assert parsed["reference_metadata"]["bits"] == 5.25
    assert "selected quantized reference" in parsed["relative_notice"]


def test_cli_dry_run_checks_configured_paths(reference, runtime):
    result = subprocess.run([str(CLI), "--candidate", str(reference), "--reference", str(reference),
                             "--python", runtime["python_bin"], "--engine-dir", runtime["engine_dir"],
                             "--rocm-lib", runtime["rocm_lib"], "--dry-run"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["reference_metadata"]["bits"] == 5.25


def test_cli_parse_log_needs_no_runtime_paths(reference, tmp_path):
    log = tmp_path / "model_diff.log"
    log.write_text(SAMPLE_MODEL_DIFF_LOG)
    result = subprocess.run([str(CLI), "--reference", str(reference), "--parse-log", str(log)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["kl_div_ab"] == 0.03456789
