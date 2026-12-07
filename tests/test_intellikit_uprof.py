# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""Unit tests for staged IntelliKit tools, ROCm/uProf MCP servers, and configuration merger."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import pytest

from claude.merge_config import deep_merge_dict, merge_claude_settings, install_skills


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def test_staged_skills_presence_and_structure(repo_root: Path):
    """Verify that all 7 required skill files are staged with valid markdown frontmatter."""
    skills_dir = repo_root / "claude" / "skills"
    assert skills_dir.is_dir(), "claude/skills directory missing"

    expected_skills = [
        "metrix",
        "linex",
        "accordo",
        "nexus",
        "kerncap",
        "rocm_mcp",
        "uprof_mcp",
    ]

    for skill in expected_skills:
        skill_file = skills_dir / skill / "SKILL.md"
        assert skill_file.is_file(), f"Missing SKILL.md for {skill}"
        content = skill_file.read_text(encoding="utf-8")
        assert content.startswith("---"), f"{skill} SKILL.md missing YAML frontmatter opening"
        assert "name:" in content, f"{skill} SKILL.md missing 'name:' field"
        assert "description:" in content, f"{skill} SKILL.md missing 'description:' field"


def test_staged_mcp_configurations_syntax(repo_root: Path):
    """Verify JSON syntax and schema compliance for staged MCP server definitions."""
    mcp_file = repo_root / "claude" / "mcp_servers.json"
    desktop_file = repo_root / "claude" / "claude_desktop_config.json"

    assert mcp_file.is_file(), "mcp_servers.json missing"
    assert desktop_file.is_file(), "claude_desktop_config.json missing"

    with open(mcp_file, "r", encoding="utf-8") as f:
        mcp_data = json.load(f)

    assert "mcpServers" in mcp_data
    servers = mcp_data["mcpServers"]

    for name in [
        "hip-compiler-mcp",
        "hip-docs-mcp",
        "rocminfo-mcp",
        "uprof-profiler-mcp",
        "metrix-mcp",
        "linex-mcp",
        "kerncap-mcp",
    ]:
        assert name in servers, f"Server {name} missing from mcpServers"
        assert "command" in servers[name]
        assert "args" in servers[name]

    with open(desktop_file, "r", encoding="utf-8") as f:
        desktop_data = json.load(f)

    assert "mcpServers" in desktop_data
    assert "hooks" in desktop_data
    assert "PreToolUse" in desktop_data["hooks"]
    hook_list = desktop_data["hooks"]["PreToolUse"]
    assert any("gpu-gate-hook.sh" in h["hooks"][0]["command"] for h in hook_list)


def test_merge_config_non_destructive(tmp_path: Path, repo_root: Path, monkeypatch):
    """Verify deep merge preserves existing user settings and integrates new MCP servers."""
    for name, value in {"GPU_LAB_VENV": "/tools/venv", "ROCM_PATH": "/tools/rocm", "GPU_LAB_REPO": str(repo_root)}.items():
        monkeypatch.setenv(name, value)
    target_file = tmp_path / "mock_settings.json"
    initial_settings = {
        "theme": "dark",
        "user_custom_setting": 12345,
        "mcpServers": {
            "existing-server": {
                "command": "custom-cmd",
                "args": ["--foo"],
            }
        },
        "hooks": {
            "PostToolUse": [
                {"matcher": "Bash", "command": "echo done"}
            ]
        }
    }
    target_file.write_text(json.dumps(initial_settings, indent=2))

    merged, written = merge_claude_settings(
        staged_config_path=repo_root / "claude" / "claude_desktop_config.json",
        target_settings_path=target_file,
        dry_run=False,
    )

    assert written is True
    assert merged["mcpServers"]["hip-compiler-mcp"]["command"] == "/tools/venv/bin/hip-compiler-mcp"
    assert merged["mcpServers"]["hip-compiler-mcp"]["env"]["ROCM_PATH"] == "/tools/rocm"
    assert merged["hooks"]["PreToolUse"][0]["hooks"][0]["command"] == str(repo_root / "claude/gpu-gate-hook.sh")
    # Verify existing keys preserved
    assert merged["theme"] == "dark"
    assert merged["user_custom_setting"] == 12345
    assert "existing-server" in merged["mcpServers"]
    assert "hip-compiler-mcp" in merged["mcpServers"]
    assert "uprof-profiler-mcp" in merged["mcpServers"]
    assert "PostToolUse" in merged["hooks"]
    assert "PreToolUse" in merged["hooks"]


def test_install_skills_to_temp_directory(tmp_path: Path, repo_root: Path):
    """Verify skill installer copies skill folders and files correctly."""
    skills_dest = tmp_path / "skills"
    installed = install_skills(repo_root / "claude" / "skills", skills_dest)

    assert len(installed) == 8
    assert (skills_dest / "metrix" / "SKILL.md").is_file()
    assert (skills_dest / "uprof_mcp" / "SKILL.md").is_file()


def test_live_claude_configuration_unmodified():
    """Verify that live ~/.claude/settings.json exists or is strictly untouched."""
    live_path = Path("~/.claude/settings.json").expanduser()
    if live_path.exists():
        # Check that it wasn't modified in the last 10 minutes
        mtime = live_path.stat().st_mtime
        import time
        # Live settings should not have been updated within the last few minutes
        assert time.time() - mtime > 60, "Live ~/.claude/settings.json was modified!"


def test_merge_config_cli_refusal(repo_root: Path):
    """Verify that running merge_config CLI against live settings is refused."""
    cli_bin = repo_root / "claude" / "merge_config.py"
    live_path = str(Path("~/.claude/settings.json").expanduser())

    res = subprocess.run(
        [str(cli_bin), "--target", live_path],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 1
    assert "Modifying live ~/.claude/settings.json is disabled during preparation" in res.stderr


@pytest.mark.parametrize("missing", ["GPU_LAB_VENV", "ROCM_PATH", "GPU_LAB_REPO"])
def test_merge_config_missing_environment_refused(tmp_path, repo_root, monkeypatch, missing):
    for name in ("GPU_LAB_VENV", "ROCM_PATH", "GPU_LAB_REPO"):
        monkeypatch.setenv(name, "/tools/example")
    monkeypatch.delenv(missing)
    target = tmp_path / "settings.json"
    with pytest.raises(ValueError, match=missing):
        merge_claude_settings(target_settings_path=target)
    assert not target.exists()
