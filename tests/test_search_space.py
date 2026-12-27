"""Deterministic data-driven tuning checks, with optional HIP compilation."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from gpu_lab.tuning.compile_search import build_manifest, compile_and_check_variant
from gpu_lab.tuning.manifest import SearchSpaceManifest
from gpu_lab.tuning.search_space import enumerate_search_space, load_search_space

ROOT = Path(__file__).resolve().parent.parent
SPACE = ROOT / "tuning" / "fixtures" / "vector_add.json"


def test_toy_space_loads_source_relative_to_file():
    space = load_search_space(SPACE)
    assert space.source == SPACE.with_name("vector_add.hip")
    assert space.parameters == {"BLOCK_SIZE": [32, 64, 128, 2048]}


def test_toy_space_enumerates_valid_and_rejected_block_sizes():
    valid, rejected = enumerate_search_space(load_search_space(SPACE))
    assert [candidate.parameters["BLOCK_SIZE"] for candidate in valid] == [32, 64, 128]
    assert [candidate.parameters["BLOCK_SIZE"] for candidate, _ in rejected] == [2048]
    assert rejected[0][1] == "BLOCK_SIZE <= 1024"


def test_manifest_roundtrips_without_compiler(tmp_path):
    output = tmp_path / "manifest.json"
    manifest = build_manifest(SPACE, output)
    assert SearchSpaceManifest.load(output).to_dict() == manifest.to_dict()
    assert manifest.statistics == {"total_configurations": 4, "valid_configurations": 3,
                                   "rejected_configurations": 1, "compiled_variants": 0}
    assert manifest.compiled_variants == []


@pytest.mark.parametrize("expression,reason", [("UNKNOWN < 10", "UNKNOWN"), ("BLOCK_SIZE.bit_length()", "unsupported"), ("__import__('os')", "unsupported")])
def test_invalid_constraint_is_refused(expression, reason, tmp_path):
    data = json.loads(SPACE.read_text())
    data["source"] = str(SPACE.with_name("vector_add.hip"))
    data["constraints"] = [expression]
    path = tmp_path / "space.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=reason):
        load_search_space(path)


def test_missing_source_is_refused(tmp_path):
    data = json.loads(SPACE.read_text())
    data["source"] = "missing.hip"
    path = tmp_path / "space.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="kernel source not found"):
        load_search_space(path)


def test_unknown_compile_placeholder_is_refused(tmp_path):
    data = json.loads(SPACE.read_text())
    data["source"] = str(SPACE.with_name("vector_add.hip"))
    data["compile_command"].append("{unknown}")
    path = tmp_path / "space.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="placeholder: unknown"):
        load_search_space(path)


def test_lds_checker_failure_rejects_compiled_variant(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import gpu_lab.tuning.compile_search as module
    space = load_search_space(SPACE)
    candidate = enumerate_search_space(space)[0][0]
    monkeypatch.setattr(module.shutil, "which", lambda _: "fake-compiler")
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))
    calls = []

    def reject_object(path, dynamic_lds, max_lds):
        calls.append((dynamic_lds, max_lds))
        return SimpleNamespace(status="FAIL", kernel_count=1, kernels=[], error="LDS exceeded")

    monkeypatch.setattr(module, "check_object", reject_object)
    result = compile_and_check_variant(space, candidate, tmp_path)
    assert result.compile_status == "FAIL"
    assert result.error_message == "LDS exceeded"
    assert calls == [(space.dynamic_lds_bytes, space.max_lds_bytes)]


def test_tune_search_wrapper_enumerates_space(tmp_path):
    output = tmp_path / "manifest.json"
    result = subprocess.run([str(ROOT / "bin" / "tune-search"), "--space", str(SPACE), "--output", str(output)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())["statistics"]["valid_configurations"] == 3


def test_toy_kernel_compiles_and_passes_lds_check(tmp_path):
    if not shutil.which("hipcc"):
        pytest.skip("hipcc not found")
    space = load_search_space(SPACE)
    candidate = enumerate_search_space(space)[0][0]
    result = compile_and_check_variant(space, candidate, tmp_path)
    assert result.compile_status == "PASS", result.error_message
    assert result.lds_status == "PASS"
    assert Path(result.output_object).is_file()
