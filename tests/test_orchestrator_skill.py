# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""The staged gpu-lab skill must load (frontmatter) and every command it names must exist."""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILL = (ROOT / "claude" / "skills" / "gpu-lab" / "SKILL.md").read_text(encoding="utf-8")


def test_skill_has_frontmatter():
    assert SKILL.startswith("---\nname: gpu-lab\ndescription: ")


def test_every_command_the_skill_names_exists_and_is_executable():
    named = sorted(set(re.findall(r"bin/([a-z0-9-]+)", SKILL)))
    missing = [n for n in named if not os.access(ROOT / "bin" / n, os.X_OK)]
    assert named and missing == [], f"skill names missing commands: {missing}"


def test_every_doc_the_skill_points_at_exists():
    docs = sorted(set(re.findall(r"`([a-z/]+(?:README|TOOLS)\.md)`", SKILL)))
    missing = [d for d in docs if not (ROOT / d).is_file()]
    assert docs and missing == [], f"skill points at missing docs: {missing}"
