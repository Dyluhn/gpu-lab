# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""Load finite kernel parameter spaces and evaluate simple arithmetic constraints."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import re
import string
from typing import Any


@dataclass(frozen=True)
class SearchSpace:
    source: Path
    compile_command: list[str]
    parameters: dict[str, list[int | float | str]]
    constraints: list[str]
    max_lds_bytes: int
    dynamic_lds_bytes: int


@dataclass(frozen=True)
class KernelCandidate:
    candidate_id: str
    parameters: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"candidate_id": self.candidate_id, "parameters": self.parameters}


def validate_expression(expression: str, names: set[str]) -> ast.Expression:
    """Allow arithmetic, comparisons and Boolean operators; never calls or attributes."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid constraint expression: {expression}") from exc
    allowed = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not,
               ast.USub, ast.UAdd, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
               ast.FloorDiv, ast.Mod, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
               ast.Gt, ast.GtE, ast.Name, ast.Load, ast.Constant)
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"unsupported constraint expression: {expression}")
        if isinstance(node, ast.Name) and node.id not in names:
            raise ValueError(f"unknown constraint parameter: {node.id}")
    return tree


def load_search_space(path: str | Path) -> SearchSpace:
    """Read a JSON space; relative source paths are resolved against the space file."""
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("search space must be a JSON object")
    required = {"source", "compile_command", "parameters", "constraints", "max_lds_bytes", "dynamic_lds_bytes"}
    for name in sorted(required):
        if name not in data:
            raise ValueError(f"search space requires {name}")
    unknown = data.keys() - required
    if unknown:
        raise ValueError(f"unknown search space field: {sorted(unknown)[0]}")
    source = (path.parent / data["source"]).resolve()
    if not source.is_file():
        raise ValueError(f"kernel source not found: {source}")
    parameters = data["parameters"]
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("parameters must be a nonempty mapping")
    for name, values in parameters.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or name in {"source", "output"}:
            raise ValueError(f"invalid parameter name: {name}")
        if not isinstance(values, list) or not values or any(type(v) not in (int, float, str) for v in values):
            raise ValueError(f"parameter {name} requires a nonempty list of scalar values")
    command = data["compile_command"]
    if not isinstance(command, list) or not command or any(not isinstance(arg, str) for arg in command):
        raise ValueError("compile_command must be a nonempty argv list")
    fields = set()
    for arg in command:
        for _, name, spec, conversion in string.Formatter().parse(arg):
            if name is None:
                continue
            if name not in {*parameters, "source", "output"} or spec or conversion:
                raise ValueError(f"unknown or unsupported compile placeholder: {name}")
            fields.add(name)
    for name in {"source", "output"}:
        if name not in fields:
            raise ValueError(f"compile_command requires {{{name}}}")
    constraints = data["constraints"]
    if not isinstance(constraints, list) or any(not isinstance(expr, str) for expr in constraints):
        raise ValueError("constraints must be a list of expressions")
    for expression in constraints:
        validate_expression(expression, set(parameters))
    for name in ("max_lds_bytes", "dynamic_lds_bytes"):
        if type(data[name]) is not int or data[name] < (1 if name == "max_lds_bytes" else 0):
            raise ValueError(f"{name} must be a {'positive' if name == 'max_lds_bytes' else 'nonnegative'} integer")
    return SearchSpace(source, command, parameters, constraints, data["max_lds_bytes"], data["dynamic_lds_bytes"])


def evaluate_constraints(candidate: KernelCandidate, space: SearchSpace) -> tuple[bool, str | None]:
    """Return the first failed expression as the rejection reason."""
    for expression in space.constraints:
        tree = validate_expression(expression, set(space.parameters))
        try:
            accepted = eval(compile(tree, "<constraint>", "eval"), {"__builtins__": {}}, candidate.parameters)
        except (ArithmeticError, TypeError) as exc:
            raise ValueError(f"invalid constraint {expression}: {exc}") from exc
        if not accepted:
            return False, expression
    return True, None


def enumerate_search_space(space: SearchSpace) -> tuple[list[KernelCandidate], list[tuple[KernelCandidate, str]]]:
    """Enumerate in data-file order and partition valid and rejected candidates."""
    valid, rejected = [], []
    for index, values in enumerate(itertools.product(*space.parameters.values()), 1):
        candidate = KernelCandidate(f"candidate_{index:04d}", dict(zip(space.parameters, values)))
        ok, reason = evaluate_constraints(candidate, space)
        if ok:
            valid.append(candidate)
        else:
            rejected.append((candidate, reason))
    return valid, rejected
