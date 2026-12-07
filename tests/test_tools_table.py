# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""TOOLS.md must agree with what is actually in the repo: every command in bin/ and every pinned external tool."""
from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = (ROOT / "TOOLS.md").read_text(encoding="utf-8")


def test_every_bin_command_is_documented():
    missing = [p.name for p in sorted((ROOT / "bin").iterdir()) if f"`bin/{p.name}`" not in TOOLS]
    assert missing == [], f"bin/ commands missing from TOOLS.md: {missing}"


def test_every_pinned_tool_version_is_documented():
    # pytest/PyYAML/torch rows are combined; each pinned version string must appear somewhere in TOOLS.md.
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    direct = {"kernel-tuner", "guidellm", "pytest", "pyyaml", "traceinsight", "metrix", "linex"}
    versions = {p["name"]: p["version"] for p in lock["package"] if p["name"] in direct}
    missing = {name: v for name, v in versions.items() if v not in TOOLS}
    assert missing == {}, f"pinned versions not in TOOLS.md: {missing}"
