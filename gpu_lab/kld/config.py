# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""Validate explicit EXL3 models and runtime paths (see README.md)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any

ENGINE_NAME = "exllamav3"   # the library whose model_diff does the comparison (EXL3 format only)
ENGINE_DIR_ENV = "GPU_LAB_EXLLAMAV3_DIR"


class ModelCompatibilityError(ValueError):
    """A model lacks the configuration required by the EXL3 comparison tool."""


def validate_reference_model(model_dir: str | Path | None = None) -> dict[str, Any]:
    """Read metadata from config.json and its embedded or separate quantization config."""
    if not model_dir:
        raise ModelCompatibilityError("reference_model (--reference) is required")
    path = Path(model_dir)
    if not path.is_dir():
        raise ModelCompatibilityError(f"Reference model directory does not exist: {path}")
    config = path / "config.json"
    if not config.is_file():
        raise ModelCompatibilityError(f"Reference model is missing config.json: {config}")
    cfg = json.loads(config.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ModelCompatibilityError("Reference config.json must contain a mapping")
    qcfg = cfg.get("quantization_config")
    if qcfg is None:
        quant_file = path / "quantization_config.json"
        if not quant_file.is_file():
            raise ModelCompatibilityError(f"Reference model is missing quantization_config: {quant_file}")
        qcfg = json.loads(quant_file.read_text(encoding="utf-8"))
    if not isinstance(qcfg, dict) or qcfg.get("quant_method") != "exl3":
        raise ModelCompatibilityError("Reference quantization_config.quant_method must be 'exl3'")
    architectures = cfg.get("architectures", [])
    return {
        "path": str(path),
        "architecture": architectures[0] if architectures else None,
        "architectures": architectures,
        "model_type": cfg.get("model_type"),
        "bits": qcfg.get("bits"),
        "quantization_config": qcfg,
        "relative_to_quantized": True,
    }


def runtime_paths(python_bin=None, engine_dir=None, rocm_lib=None) -> dict[str, str]:
    """Resolve explicitly configured paths and refuse missing settings by name."""
    values = {
        "python": (python_bin or os.environ.get("GPU_LAB_PYTHON"), "GPU_LAB_PYTHON", "--python"),
        "engine_dir": (engine_dir or os.environ.get(ENGINE_DIR_ENV), ENGINE_DIR_ENV, "--engine-dir"),
        "rocm_lib": (rocm_lib or os.environ.get("GPU_LAB_ROCM_LIB"), "GPU_LAB_ROCM_LIB", "--rocm-lib"),
    }
    result = {}
    for key, (value, env_name, flag) in values.items():
        if not value:
            raise ValueError(f"{flag} or {env_name} is required")
        if key == "python":
            resolved = shutil.which(str(value))
            if not resolved:
                raise ValueError(f"{env_name} ({flag}) executable not found: {value}")
            result[key] = resolved
        else:
            path = Path(value).resolve()
            if not path.is_dir():
                raise ValueError(f"{env_name} ({flag}) directory not found: {path}")
            if key == "engine_dir" and not (path / "eval" / "model_diff.py").is_file():
                raise ValueError(f"{env_name} ({flag}) is missing eval/model_diff.py: {path}")
            result[key] = str(path)
    return result
