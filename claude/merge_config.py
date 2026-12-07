#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""Non-destructive configuration merger for Claude Desktop and Claude Code CLI.

Safely merges staged MCP servers and safety hooks into a target settings file
without clobbering existing user configuration.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
from pathlib import Path
import shutil
import sys
from typing import Any

CLAUDE_DIR = Path(__file__).resolve().parent
STAGED_CONFIG_PATH = CLAUDE_DIR / "claude_desktop_config.json"
STAGED_SKILLS_DIR = CLAUDE_DIR / "skills"


def deep_merge_dict(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge update into base without overwriting unrelated keys."""
    res = copy.deepcopy(base)
    for k, v in update.items():
        if k in res and isinstance(res[k], dict) and isinstance(v, dict):
            res[k] = deep_merge_dict(res[k], v)
        elif k in res and isinstance(res[k], list) and isinstance(v, list):
            # For lists of hooks or items, append non-duplicate entries
            res_list = copy.deepcopy(res[k])
            for item in v:
                if item not in res_list:
                    res_list.append(item)
            res[k] = res_list
        else:
            res[k] = copy.deepcopy(v)
    return res


def substitute_environment(value: Any) -> Any:
    """Expand staged placeholders, refusing unresolved environment variables."""
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            if not os.environ.get(name):
                raise ValueError(f"Required environment variable {name} is unset")
            return os.environ[name]
        return re.sub(r"\$\{(GPU_LAB_VENV|ROCM_PATH|GPU_LAB_REPO)\}", replace, value)
    if isinstance(value, dict):
        return {key: substitute_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [substitute_environment(item) for item in value]
    return value


def install_skills(source_dir: Path, target_dir: Path) -> list[str]:
    """Copy staged skill folders to the target skills directory."""
    target_dir.mkdir(parents=True, exist_ok=True)
    installed = []
    for skill_path in source_dir.iterdir():
        if skill_path.is_dir() and (skill_path / "SKILL.md").is_file():
            dest = target_dir / skill_path.name
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(skill_path / "SKILL.md", dest / "SKILL.md")
            installed.append(str(dest / "SKILL.md"))
    return installed


def merge_claude_settings(
    staged_config_path: Path = STAGED_CONFIG_PATH,
    target_settings_path: Path | None = None,
    dry_run: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Merge staged MCP servers and hooks into the target settings file.

    Returns:
        tuple of (merged_dict, was_written)
    """
    with open(staged_config_path, "r", encoding="utf-8") as f:
        staged_data = substitute_environment(json.load(f))

    existing_data: dict[str, Any] = {}
    if target_settings_path and target_settings_path.is_file():
        with open(target_settings_path, "r", encoding="utf-8") as f:
            try:
                existing_data = json.load(f)
            except json.JSONDecodeError:
                existing_data = {}

    merged_data = deep_merge_dict(existing_data, staged_data)

    if dry_run or not target_settings_path:
        return merged_data, False

    target_settings_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_settings_path, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, indent=2)

    return merged_data, True


def main():
    parser = argparse.ArgumentParser(
        description="Merge staged Claude MCP servers and hooks into settings file"
    )
    parser.add_argument(
        "--target",
        "-t",
        type=str,
        help="Path to target settings.json (e.g. ~/.claude/settings.json)",
    )
    parser.add_argument(
        "--skills-target",
        type=str,
        help="Path to target skills directory (e.g. ~/.claude/skills)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Output merged JSON to stdout without modifying files",
    )
    parser.add_argument(
        "--force-live",
        action="store_true",
        help="Explicitly permit writing to live user directory ~/.claude/",
    )

    args = parser.parse_args()

    # Safety guard against accidental modification of live configuration
    if args.target:
        resolved_target = Path(args.target).resolve()
        live_settings = Path("~/.claude/settings.json").expanduser().resolve()
        if resolved_target == live_settings and not args.force_live and not args.dry_run:
            print(
                "ERROR: Modifying live ~/.claude/settings.json is disabled during preparation.\n"
                "To preview changes, use --dry-run.\n"
                "To merge into a temporary file, specify --target /tmp/test-settings.json.",
                file=sys.stderr,
            )
            sys.exit(1)

    target_path = Path(args.target) if args.target else None
    try:
        merged, written = merge_claude_settings(
            staged_config_path=STAGED_CONFIG_PATH,
            target_settings_path=target_path,
            dry_run=args.dry_run,
        )
    except ValueError as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    if args.skills_target and not args.dry_run:
        skills_path = Path(args.skills_target)
        installed = install_skills(STAGED_SKILLS_DIR, skills_path)
        print(f"Installed {len(installed)} skills to {skills_path}:")
        for s in installed:
            print(f"  - {s}")

    if args.dry_run or not written:
        print(json.dumps(merged, indent=2))
    else:
        print(f"Successfully merged configuration to {target_path}")


if __name__ == "__main__":
    main()
