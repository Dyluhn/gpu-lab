# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""Command generator, configuration builder, and output parser for quantization comparisons."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

import shlex

from .config import ENGINE_NAME, runtime_paths, validate_reference_model


def build_model_diff_command(
    candidate_model: str | Path,
    reference_model: str | Path | None = None,
    rows: int = 10,
    length: int = 2048,
    device: int = 0,
    batch_size: int = 1,
    no_reconstruct: bool = False,
    output_log: str | Path | None = None,
    wrap_gpu_guard: bool = True,
    job_name: str = "kld-eval",
    python_bin: str | Path | None = None,
    engine_dir: str | Path | None = None,
    rocm_lib: str | Path | None = None,
) -> dict[str, Any]:
    """Build a checked model_diff command for two explicitly selected EXL3 models."""
    metadata = validate_reference_model(reference_model)
    validate_reference_model(candidate_model)
    paths = runtime_paths(python_bin, engine_dir, rocm_lib)
    model_diff_py = Path(paths["engine_dir"]) / "eval" / "model_diff.py"
    cmd_args = [
        paths["python"],
        str(model_diff_py),
        "-ma", str(candidate_model),
        "-mb", str(reference_model),
        "-r", str(rows),
        "-l", str(length),
        "-d", str(device),
        "-bsz", str(batch_size),
    ]

    if no_reconstruct:
        cmd_args.append("-nr")

    repo_root = Path(__file__).resolve().parent.parent
    gpu_guard_bin = repo_root / "bin" / "gpu-guard"

    full_cmd = []
    if wrap_gpu_guard:
        full_cmd.extend([
            str(gpu_guard_bin),
            "run",
            "--job-name", job_name,
            "--",
        ])
    full_cmd.extend(cmd_args)

    env = {
        "LD_LIBRARY_PATH": f"{paths['rocm_lib']}:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(":"),
        "PYTHONPATH": f"{paths['engine_dir']}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
    }

    return {
        "command": full_cmd,
        "command_str": shlex.join(full_cmd),
        "env": env,
        "candidate_model": str(candidate_model),
        "reference_model": str(reference_model),
        "reference_is_quantized": True,
        "reference_type": "EXL3",
        "reference_metadata": metadata,
        "output_log": str(output_log) if output_log else None,
        "rows": rows,
        "length": length,
    }


def build_qbench_yaml(
    candidate_model: str | Path,
    candidate_label: str = "Candidate",
    reference_model: str | Path | None = None,
    output_dir: str | Path = "reports/kld/qbench",
    rows: int = 10,
    length: int = 2048,
    dataset: str = "wiki2",
) -> str:
    """Generate YAML project configuration for the EXL3 evaluator qbench.py.

    Args:
        candidate_model: Path to candidate model directory.
        candidate_label: Label for candidate in plots and reports.
        reference_model: Path to reference model directory.
        output_dir: Output directory for logit cache and result plots.
        rows: Number of test rows.
        length: Tokens per row.
        dataset: Test dataset (default 'wiki2').

    Returns:
        YAML string ready to be written to a project file.
    """
    validate_reference_model(reference_model)
    out_path = Path(output_dir)
    cache_dir = out_path / "_logit_cache"

    yaml_lines = [
        f'title: "EXL3 Quantization Comparison"',
        "",
        "test_data:",
        f"  source: {dataset}",
        f"  rows: {rows}",
        f"  length: {length}",
        f"  stride: {length}",
        "",
        "tokenizer:",
        f"  source: {json.dumps(str(reference_model))}",
        "  template: false",
        "",
        "logit_cache:",
        f"  dir: {cache_dir}",
        "  max_size_gb: 20",
        "",
        "models:",
        '  - label: "Reference EXL3"',
        "    group: reference",
        f"    engine: {ENGINE_NAME}",
        f"    source: {json.dumps(str(reference_model))}",
        "",
        f"  - label: {json.dumps(candidate_label)}",
        "    group: candidate",
        f"    engine: {ENGINE_NAME}",
        f"    source: {json.dumps(str(candidate_model))}",
        "",
        "output:",
        f"  results: {out_path / 'qbench_results.json'}",
        f"  plot_kld: {out_path / 'qbench_kld.png'}",
        f"  plot_ppl: {out_path / 'qbench_ppl.png'}",
        "",
    ]
    return "\n".join(yaml_lines)


def parse_model_diff_log(
    log_text: str,
    candidate_model: str | Path = "candidate",
    reference_model: str | Path | None = None,
) -> dict[str, Any]:
    """Parse stdout from model_diff.py to extract metrics and relative comparison results.

    Args:
        log_text: Raw stdout text produced by model_diff.py.
        candidate_model: Path or identifier of candidate model.
        reference_model: Path or identifier of reference model.

    Returns:
        dict containing parsed perplexity, KLD, top-k stats, and explicit relative notice.
    """
    metadata = validate_reference_model(reference_model)
    results: dict[str, Any] = {
        "candidate_model": str(candidate_model),
        "reference_model": str(reference_model),
        "reference_is_quantized": True,
        "reference_metadata": metadata,
        "relative_notice": (
            "KLD and agreement metrics are calculated strictly RELATIVE to the "
            "selected quantized reference model."
        ),
        "a_perplexity": None,
        "b_perplexity": None,
        "kl_div_ab": None,
        "kl_div_ba": None,
        "kl_per_token_median": None,
        "kl_per_token_p90": None,
        "topk_agreement": {},
        "confidence_buckets": [],
        "layer_metrics": [],
    }

    # Match perplexity
    m_ppl_a = re.search(r"-- A perplexity:\s+([0-9.]+)", log_text)
    if m_ppl_a:
        results["a_perplexity"] = float(m_ppl_a.group(1))

    m_ppl_b = re.search(r"-- B perplexity:\s+([0-9.]+)", log_text)
    if m_ppl_b:
        results["b_perplexity"] = float(m_ppl_b.group(1))

    # Match KL divergence
    m_kl_ab = re.search(r"-- KL divergence \(A, B\):\s+([0-9.]+)", log_text)
    if m_kl_ab:
        results["kl_div_ab"] = float(m_kl_ab.group(1))

    m_kl_ba = re.search(r"-- KL divergence \(B, A\):\s+([0-9.]+)", log_text)
    if m_kl_ba:
        results["kl_div_ba"] = float(m_kl_ba.group(1))

    # Match per-token median / p90
    m_tok = re.search(
        r"-- KL divergence \(A, B\), per-token:\s+median\s+([0-9.]+)\s+p90\s+([0-9.]+)",
        log_text,
    )
    if m_tok:
        results["kl_per_token_median"] = float(m_tok.group(1))
        results["kl_per_token_p90"] = float(m_tok.group(2))

    # Match Top-K agreement
    # Look for block:
    # -- Top-K agreement, A vs B:
    #      K = 1: 0.8523
    agreement_section = re.search(
        r"-- Top-K agreement, A vs B:(.*?)(?:-- KL divergence|$)",
        log_text,
        re.DOTALL,
    )
    if agreement_section:
        for line in agreement_section.group(1).splitlines():
            m_k = re.search(r"K\s*=\s*(\d+):\s+([0-9.]+)", line)
            if m_k:
                k_val = int(m_k.group(1))
                agree_val = float(m_k.group(2))
                results["topk_agreement"][k_val] = agree_val

    # Match confidence buckets:
    # B top-prob [0.00, 0.25):   5.2% of tokens   mean 0.123456   median 0.098765
    for m_bucket in re.finditer(
        r"B top-prob\s+\[([0-9.]+),\s+([0-9.]+)\):\s+([0-9.]+)%\s+of tokens\s+mean\s+([0-9.]+)\s+median\s+([0-9.]+)",
        log_text,
    ):
        results["confidence_buckets"].append({
            "range": [float(m_bucket.group(1)), float(m_bucket.group(2))],
            "pct_tokens": float(m_bucket.group(3)),
            "mean_kld": float(m_bucket.group(4)),
            "median_kld": float(m_bucket.group(5)),
        })

    # Match layer metrics:
    # -- model.layers.0 ... rfn_err: 0.012345   max_diff/norm: 0.054321   sqnr: 25.123456   cos_err: 0.000123
    for m_layer in re.finditer(
        r"--\s+([\w\.\-]+)\s+rfn_err:\s+([0-9.]+)\s+max_diff/norm:\s+([0-9.]+)\s+sqnr:\s+([0-9.\-]+)\s+cos_err:\s+([0-9.]+)",
        log_text,
    ):
        results["layer_metrics"].append({
            "module": m_layer.group(1).strip(),
            "rfn_err": float(m_layer.group(2)),
            "max_diff_norm": float(m_layer.group(3)),
            "sqnr": float(m_layer.group(4)),
            "cos_err": float(m_layer.group(5)),
        })

    return results
