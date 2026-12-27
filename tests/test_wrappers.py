"""Wrappers resolve PATH symlinks and choose the project Python consistently."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
WRAPPERS = {
    "gpu-lab": [], "gpu-lab-queue": ["queue"], "sol-model": ["sol"], "kld-compare": ["kld"],
    "gpu-lab-contract": ["contract"], "gpu-lab-calibrate": ["calibrate", "raw"], "trace-analyze": ["trace"],
    "tune-search": ["tune"], "gpu-safe-exit": ["safe-exit"], "rdna4-exit": ["rdna4-exit"],
    "gpu-guard": ["guard"], "lds-check": ["lds"],
}


def fake_python(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('#!/bin/sh\nprintf "%s\\n" "$0" "$@"\n')
    path.chmod(0o755)
    return path


def invoke(link, env):
    return subprocess.run([str(link), "--help"], env=env, capture_output=True, text=True)


@pytest.fixture(params=WRAPPERS)
def wrapper(request, tmp_path):
    # A separate repo lets us create or omit .venv without changing the real one.
    repo = tmp_path / "project with spaces"
    shutil.copytree(ROOT / "bin", repo / "bin")
    script = repo / "bin" / request.param
    link = tmp_path / request.param
    link.symlink_to(script)
    env = os.environ.copy()
    env.pop("GPU_LAB_PYTHON", None)
    return request.param, repo, link, env


def assert_arguments(name, repo, result):
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()[1:]
    assert args == ["-BP", str(repo / "gpu_lab" / "__main__.py"), *WRAPPERS[name], "--help"]


def test_python_override_through_symlink(wrapper, tmp_path):
    name, repo, link, env = wrapper
    fake_python(repo / ".venv" / "bin" / "python3")
    override = fake_python(tmp_path / "override python")
    env["GPU_LAB_PYTHON"] = str(override)
    result = invoke(link, env)
    assert_arguments(name, repo, result)
    assert Path(result.stdout.splitlines()[0]) == override


def test_project_venv_through_symlink(wrapper, tmp_path):
    name, repo, link, env = wrapper
    python = fake_python(repo / ".venv" / "bin" / "python3")
    competing = fake_python(tmp_path / "path" / "python3")
    env["PATH"] = str(competing.parent) + os.pathsep + env["PATH"]
    result = invoke(link, env)
    assert_arguments(name, repo, result)
    assert Path(result.stdout.splitlines()[0]).resolve() == python


@pytest.mark.parametrize("nonexecutable_venv", [False, True])
def test_python_path_fallback_through_symlink(wrapper, tmp_path, nonexecutable_venv):
    name, repo, link, env = wrapper
    if nonexecutable_venv:
        fake_python(repo / ".venv" / "bin" / "python3").chmod(0o644)
    python = fake_python(tmp_path / "path" / "python3")
    env["PATH"] = str(python.parent) + os.pathsep + env["PATH"]
    result = invoke(link, env)
    assert_arguments(name, repo, result)
    assert Path(result.stdout.splitlines()[0]) == python


@pytest.mark.parametrize("name", WRAPPERS)
def test_real_help_through_symlink(name, tmp_path):
    link = tmp_path / name
    link.symlink_to(ROOT / "bin" / name)
    env = os.environ.copy()
    env["GPU_LAB_PYTHON"] = sys.executable
    result = subprocess.run([str(link), "--help"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
    expected = " ".join(["gpu-lab", *WRAPPERS[name]]) if name != "rdna4-exit" else "rdna4-exit"
    assert expected in result.stdout
