#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""Refuse a tree that carries one person's machine or credentials: home and mount paths, personal and host
names, private IPv4 addresses, e-mail addresses, GPU serial UUIDs and token-shaped secrets.

    python3 scripts/check_privacy.py            # every git-tracked file (or every file, outside git)
    python3 scripts/check_privacy.py PATH ...   # only these files or directories

Prints file:line: rule: text for each hit and exits 1 if there is any, 0 if none. Binary files are skipped. This
file is the one place the patterns live, so it does not scan itself. CI runs it on every push."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()

# Placeholders that documentation and tests may use.
ALLOWED = (
    re.compile(r"/home/(user|runner|you|USER|\$USER|<[^>]*>)\b"),
    re.compile(r"[A-Za-z0-9._%+-]+@(example\.(com|org)|users\.noreply\.github\.com)\b"),
    re.compile(r"GPU-(1234567890abcdef|0{16}|<[^>]*>)"),
    re.compile(r"GPU-01234567-89ab-cdef-0123-456789abcdef\b"),  # synthetic driver fixture
)

RULES = (
    ("home-path", re.compile(r"(?<![\w.-])(/var)?/home/[A-Za-z0-9_.-]+|(?<![\w.-])/Users/[A-Za-z0-9_.-]+")),
    ("mount-path", re.compile(r"/var/mnt/|/run/media/|/mnt/[A-Za-z0-9_-]+-storage")),
    ("personal-term", re.compile(r"\b(dylan\w*|johnston)\b", re.I)),
    ("machine-term", re.compile(r"models-boot|qwen-storage|\bcrucial\w*|\bblackbox\b|\bCT ?110\b|AI-Work", re.I)),
    ("private-ip", re.compile(r"\b(10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}"
                              r"|172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
    ("gpu-serial", re.compile(r"\bGPU-(?:[0-9a-f]{16}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\b", re.I)),
    ("secret", re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|\bsk-[A-Za-z0-9_-]{20,}"
                          r"|\bhf_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}\b|\bxox[abps]-[A-Za-z0-9-]{10,}"
                          r"|-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)


def scan_text(text: str) -> list[tuple[int, str, str]]:
    """(line number, rule, matched text) for every hit not covered by an allowed placeholder."""
    hits = []
    for number, line in enumerate(text.splitlines(), 1):
        masked = line
        for allowed in ALLOWED:
            masked = allowed.sub(lambda m: "_" * len(m.group(0)), masked)
        for rule, pattern in RULES:
            for match in pattern.finditer(masked):
                hits.append((number, rule, match.group(0)))
    return hits


def tracked_files(root: Path) -> list[Path]:
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout
        return [root / name for name in out.decode().split("\0") if name]
    except (OSError, subprocess.CalledProcessError):
        return [p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts]


def expand(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        files.extend(sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path])
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="*", type=Path, help="files or directories (default: the git-tracked tree)")
    args = parser.parse_args(argv)
    files = expand(args.paths) if args.paths else tracked_files(ROOT)
    total = 0
    for path in files:
        if path.resolve() == SELF or path.is_symlink() or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue   # binary
        for number, rule, text in scan_text(data.decode("utf-8", errors="replace")):
            resolved = path.resolve()
            shown = resolved.relative_to(ROOT) if resolved.is_relative_to(ROOT) else path
            print(f"{shown}:{number}: {rule}: {text}")
            total += 1
    print(f"check_privacy: {total} hit(s) in {len(files)} file(s)", file=sys.stderr)
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
