"""Measured machine ceilings, read from the `calibration` block of a machine JSON file.

SOL reads `calibration`; single-card kernel benchmarks explicitly select `calibration_cards.cards[PCI]`.
A `datasheet` block of vendor peaks may sit beside it for people to compare against; SOL never reads it, because a floor computed from a peak no kernel reaches turns real
headroom into unexplained "overhead".

calibration = {
  "stream_gbps":       ENTRY,             one card's sustained read bandwidth (the slowest card, if they differ)
  "matrix_tflops":     {"<dtype>": ENTRY}, dense matrix throughput per input dtype
  "dispatch_us":       ENTRY,             fixed cost of one kernel dispatch
  "graph_dispatch_us": ENTRY,             the same under graph replay
  "link_gbps":         ENTRY,             card-to-card bandwidth one rank sees in a collective
  "host_to_device_gbps": ENTRY,           host-memory-to-card bandwidth one rank sees (for tables kept on the host)
  "skipped":           {"<metric>": "<reason>"}, optional: metrics calibrate could not measure on this card, e.g.
                       {"matrix_tflops.fp8": "unsupported_on_gfx11"} (RDNA 3 has no fp8 WMMA)
}
ENTRY = {"value": <positive number>, "measured_at": "...", "method": "...", "commit": "..."}
A skipped metric is still absent: SOL refuses to use it, and the refusal carries calibrate's reason.
Keys starting with "_" are comments.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

PROVENANCE = ("measured_at", "method", "commit")
SCALARS = ("stream_gbps", "dispatch_us", "graph_dispatch_us", "link_gbps", "host_to_device_gbps")


class CeilingError(ValueError):
    """A ceiling SOL needs is missing or has no provenance."""


@dataclass(frozen=True)
class Measured:
    value: float
    measured_at: str
    method: str
    commit: str


@dataclass(frozen=True)
class Ceilings:
    values: dict[str, Measured]  # "stream_gbps", "matrix_tflops.fp16", ...
    skipped: dict[str, str] = field(default_factory=dict)  # metric -> why calibrate could not measure it

    def need(self, name: str, why: str = "") -> Measured:
        if name not in self.values:
            if name in self.skipped:
                raise CeilingError(f"{name} not in calibration: calibrate skipped it ({self.skipped[name]})"
                                   + (f"; {why}" if why else ""))
            raise CeilingError(f"{name} not in calibration; run calibrate" + (f" ({why})" if why else ""))
        return self.values[name]


def _measured(name: str, entry) -> Measured:
    if not isinstance(entry, dict):
        raise CeilingError(f"calibration {name}: expected an object with value, {', '.join(PROVENANCE)}")
    value = entry.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise CeilingError(f"calibration {name}: value {value!r} must be a positive number")
    for key in PROVENANCE:
        if not isinstance(entry.get(key), str) or not entry[key]:
            raise CeilingError(f"calibration {name} has no '{key}'; a ceiling without provenance is not used")
    return Measured(float(value), entry["measured_at"], entry["method"], entry["commit"])


METRIC = re.compile(r"matrix_tflops\.[A-Za-z0-9_]+")


def _skipped(entry) -> dict[str, str]:
    """calibration.skipped: metric name -> the reason calibrate could not measure it."""
    if not isinstance(entry, dict):
        raise CeilingError("calibration skipped must map each metric name to a reason string")
    for metric, reason in entry.items():
        if not isinstance(metric, str) or not (metric in SCALARS or METRIC.fullmatch(metric)):
            raise CeilingError(f"calibration skipped: {metric!r} is not a metric name "
                               f"(matrix_tflops.<dtype> or one of {', '.join(SCALARS)})")
        if not isinstance(reason, str) or not reason:
            raise CeilingError(f"calibration skipped {metric}: the reason must be a non-empty string")
    return dict(entry)


def parse_calibration(machine: dict) -> Ceilings:
    """Every other key of the machine file belongs to other tools and is ignored."""
    calibration = machine.get("calibration", {})
    if not isinstance(calibration, dict):
        raise CeilingError("calibration must be an object")
    values, skipped = {}, {}
    for name, entry in calibration.items():
        if name.startswith("_"):
            continue
        if name == "skipped":
            skipped = _skipped(entry)
        elif name in SCALARS:
            values[name] = _measured(name, entry)
        elif name == "matrix_tflops" and isinstance(entry, dict):
            for dtype, sub in entry.items():
                values[f"matrix_tflops.{dtype}"] = _measured(f"matrix_tflops.{dtype}", sub)
        elif name == "matrix_tflops":
            raise CeilingError("calibration matrix_tflops must map each dtype to an entry")
        else:
            raise CeilingError(f"calibration key '{name}' is not known "
                               f"(known: matrix_tflops, {', '.join(SCALARS)}, skipped)")
    both = sorted(set(values) & set(skipped))
    if both:
        raise CeilingError(f"calibration has {both[0]} both measured and skipped")
    return Ceilings(values, skipped)


def card_ceilings(machine: dict, pci: str) -> Ceilings:
    """One benchmark card's measured entries; never fall back to the TP calibration."""
    records = machine.get("calibration_cards")
    cards = records.get("cards") if isinstance(records, dict) else None
    if not isinstance(cards, dict) or pci not in cards:
        raise CeilingError(f"calibration_cards.cards[{pci!r}] not found; run calibrate for this card")
    try:
        return parse_calibration({"calibration": cards[pci]})
    except CeilingError as exc:
        raise CeilingError(f"card {pci}: {exc}") from exc


def load_ceilings(path: str | Path, card: str | None = None) -> Ceilings:
    with open(path, encoding="utf-8") as f:
        machine = json.load(f)
    if not isinstance(machine, dict):
        raise CeilingError(f"{path}: a machine file must be a JSON object")
    return card_ceilings(machine, card) if card is not None else parse_calibration(machine)
