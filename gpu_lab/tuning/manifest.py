# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""Portable serialization of enumerated candidates and compilation results."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

MANIFEST_FORMAT = "kernel-search-space"
MANIFEST_VERSION = 2


@dataclass
class CompileVariantResult:
    variant_id: str
    parameters: dict[str, Any]
    output_object: str
    compile_status: str
    lds_bytes: int
    lds_status: str
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchSpaceManifest:
    format: str = MANIFEST_FORMAT
    version: int = MANIFEST_VERSION
    statistics: dict[str, int] = field(default_factory=dict)
    constraints: list[str] = field(default_factory=list)
    compiled_variants: list[dict[str, Any]] = field(default_factory=list)
    valid_candidates: list[dict[str, Any]] = field(default_factory=list)
    rejected_candidates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str) -> SearchSpaceManifest:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
