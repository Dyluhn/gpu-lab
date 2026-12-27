"""Advisory source-to-op matches for Radiance registration macros.

Never infer test coverage from these matches. A translation unit can affect
several kernels, and an indirect call through a helper may have no direct row.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

# Definitions that expose a translation unit to a plugin row. Do not treat
# forward declarations as definitions.
EXPORT = re.compile(r'extern\s+"C"\s+[\w\s*:]+?\s+(\w+)\s*\([^;{}]*\)\s*\{')
ROW = re.compile(r'^\s*ROW_DEV\w*\s*\(\s*"([^"]+)"\s*,\s*"(\w+)"\s*,', re.MULTILINE)
LITERALS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:[^"\\]|\\.)*"', re.DOTALL)


def source_ops(source: Path, registry: Path | None):
    source = source.resolve(strict=True)
    funcs = set(EXPORT.findall(re.sub(r"//[^\n]*|/\*.*?\*/", "", source.read_text(), flags=re.DOTALL)))
    files = [registry] if registry else sorted(source.parent.glob("*_rows.cpp"))
    if not funcs or not files:
        raise ValueError("no direct exported functions or row file. Supply --registry or rank without --source")
    rows = defaultdict(list)
    for path in files:
        text = path.read_text()
        for m in ROW.finditer(text):
            # Stop at the closing parenthesis of this macro even if a row
            # contains nested function calls or quoted descriptions.
            start = m.end()
            end = text.find("\n\n", start)
            args = LITERALS.sub("", text[start : end if end != -1 else None])
            depth = 1
            for index, c in enumerate(args):
                depth += (c == "(") - (c == ")")
                if depth == 0:
                    break
            if depth:
                continue
            if matched := sorted(funcs.intersection(re.findall(r"\b\w+\b", args[:index]))):
                rows[m[2]].append(
                    {
                        "kernel": m[1],
                        "symbols": matched,
                        "file": path.name,
                        "line": text.count("\n", 0, m.start(1)) + 1,
                    }
                )
    if not rows:
        raise ValueError("no direct device registration for that file. Rank without --source to inspect all ops")
    return dict(rows)


def ranked(path, rank, top, source=None, registry=None):
    from gpu_lab.radiance.feedback_profile import rank_profile

    if registry and not source:
        raise ValueError("--registry needs --source")
    mappings = source_ops(source, registry) if source else None
    result = rank_profile(path, rank, top if not mappings else None)
    if mappings:
        matched = [dict(r, registrations=mappings[r["op"]]) for r in result["top"] if r["op"] in mappings]
        result["source_match"] = {
            "file": source.name,
            "registered_ops": len(mappings),
            "profiled_ops": len(matched),
            "basis": "direct symbols in device registration rows, advisory only",
        }
        result["top"] = matched[:top]
        result.pop("host_top")
        if not matched:
            result.update(verdict="incomplete", reason="no directly linked operations executed in that profile")
    return result
