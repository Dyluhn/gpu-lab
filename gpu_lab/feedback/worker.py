"""Protocol for trusted local programs, independent of the engine and model."""

from __future__ import annotations

import json
import math
import os
from statistics import median

from gpu_lab.feedback.judge import Case, Trial
from gpu_lab.feedback.session import file_record, load_object


def _number(x) -> bool:
    return type(x) in (int, float) and math.isfinite(x)


def _text(x) -> bool:
    return isinstance(x, str) and 0 < len(x.strip()) <= 1024


def parse_worker(payload: dict, pci: str, arm: str) -> Trial:
    """A case must compare against an external answer. No unqualified 'passed': true."""
    if not isinstance(payload, dict) or type(payload.get("schema")) is not int or payload["schema"] != 1:
        raise ValueError("expected worker schema 1")
    if payload.get("pci") != pci:
        raise ValueError(f"worker must report the selected PCI address {pci}")
    if set(payload) - {"schema", "pci", "cases", "gaps"}:
        raise ValueError("unexpected worker fields")
    gaps = payload.get("gaps", [])
    if not isinstance(gaps, list) or not all(_text(gap) for gap in gaps):
        raise ValueError("expected a list of coverage gaps")
    trial = Trial(arm, [], gaps=gaps)
    cases = payload.get("cases")
    if "cases" not in payload or not isinstance(cases, list):
        raise ValueError("expected an array of worker cases")
    seen = set()
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"id", "samples_us", "reference", "error", "tolerance"}:
            raise ValueError("expected case fields id, samples_us, reference, error and tolerance")
        key = case["id"]
        if not _text(key) or key in seen or not _text(case["reference"]):
            raise ValueError("case IDs must be unique, with a non-empty reference")
        seen.add(key)
        err, limit = case["error"], case["tolerance"]
        if not all(_number(v) and v >= 0 for v in (err, limit)):
            raise ValueError(f"{key}: invalid error or tolerance")
        if err > limit:
            trial.failures.append(f"{key}: error {err} exceeds tolerance {limit}")
            continue
        values = case["samples_us"]
        if not isinstance(values, list) or not values or not all(_number(v) and v > 0 for v in values):
            raise ValueError(f"{key}: samples_us must contain positive finite times")
        us = median(values)
        # Use the full observed spread. A single timing gives no uncertainty information.
        spread = max(abs(v - us) for v in values) * 100 / us if len(values) >= 3 else None
        oracle = json.dumps([case["reference"], float(limit)])
        trial.cases.append(
            Case(
                key,
                us,
                oracle,
                spread,
                details={
                    "sample_count": len(values),
                    "error": err,
                    "tolerance": limit,
                    "reference": case["reference"],
                },
            )
        )
    if not cases:
        trial.gaps.append("worker returned no cases")
    return trial


class Worker:
    def __init__(self, args):
        self.runner = args.runner.resolve(strict=True) if args.runner else None
        self.args = args.arg
        self.arms = {"baseline": args.baseline.resolve(strict=True)}
        if args.candidate:
            self.arms["candidate"] = args.candidate.resolve(strict=True)
        for path in [self.runner] if self.runner else self.arms.values():
            if not path.is_file() or not os.access(path, os.X_OK):
                raise ValueError(f"{path} is not an executable worker")
        self.files = {k: file_record(v) for k, v in self.arms.items()}
        if self.runner:
            self.files["runner"] = file_record(self.runner)

    def argv(self, arm, label):
        return ([str(self.runner)] if self.runner else []) + [str(self.arms[arm]), *self.args]

    def measure(self, session, label, arm):
        folder = session.run(label, self.argv(arm, label))
        result = load_object(folder / "stdout.log")
        return parse_worker(result, session.pci, arm)
