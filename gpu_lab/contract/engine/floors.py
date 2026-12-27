"""The SOL adapter: floor(phase, batch, context, chunk) from a config.json and measured ceilings -- the floor and
what bounds it -- and the model's context edges (sliding windows, the sparse-attention budget, the native context
before RoPE scaling).

Checks take the floor function as an argument; without SOL inputs it is None and efficiency cells are skipped."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from gpu_lab.modelshape import GQA, ShapeError, load_shape
from gpu_lab.sol.ceilings import CeilingError, Ceilings, Measured, load_ceilings
from gpu_lab.sol.model import Workload, WorkloadError, sol

FloorFn = Callable[[str, int, int, int], dict]   # floor_parts() of the workload
SolError = (ShapeError, CeilingError, WorkloadError)
NO_SOL = "no SOL inputs (--config/--machine)"


def floor_parts(f) -> dict:
    """The floor and what bounds it, for an efficiency cell's evidence. floor_serial_ms is the floor if the engine
    cannot overlap its collectives and host transfers with the memory or compute phase: evidence only, the verdict
    judges floor_ms."""
    return {"floor_ms": f.floor_ms, "bound": f.bound, "memory_ms": f.memory_ms, "compute_ms": f.compute_ms,
            "link_ms": f.link_ms, "link_bytes": f.link_bytes, "host_ms": f.host_ms, "dispatch_ms": f.dispatch_ms,
            "floor_serial_ms": max(f.memory_ms, f.compute_ms) + f.link_ms + f.host_ms}


def make_floor(config: str | Path, machine: str | Path, bits: dict[str, float], compute_dtype: str,
               tp: int = 1, link_gbps: float | None = None, card: str | None = None) -> FloorFn:
    """Raises ShapeError, CeilingError or WorkloadError now, not after an hour of measuring. link_gbps replaces the
    measured card-to-card ceiling with a stated one (a projection: Projection below). card: a single-card server's
    PCI address, whose own calibration_cards entry replaces the slowest-card calibration."""
    shape, ceilings = load_shape(config), load_ceilings(machine, card=card)
    if link_gbps is not None:
        ceilings = Ceilings({**ceilings.values, "link_gbps": Measured(
            link_gbps, "not measured", f"stated link of {link_gbps} GB/s (--project-link-gbps)", "projection")},
            ceilings.skipped)

    def floor(phase: str, batch: int, context: int, chunk: int = 1) -> dict:
        w = Workload(phase=phase, batch=batch, context=context, compute_dtype=compute_dtype, chunk=chunk, tp=tp)
        return floor_parts(sol(shape, bits, ceilings, w))

    floor("decode", 1, 1, 1)
    return floor


def native_context(config: dict) -> int | None:
    """original_max_position_embeddings of the RoPE scaling block, when there is one that says it."""
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    for key in ("rope_scaling", "rope_parameters"):
        block = text.get(key)
        if isinstance(block, dict) and isinstance(block.get("original_max_position_embeddings"), int):
            return block["original_max_position_embeddings"]
    return None


def model_edges(config: str | Path) -> list[tuple[int, str]]:
    """(depth, why) for every edge -1/0/+1, sorted by depth, depths below 1 left out."""
    shape = load_shape(config)
    edges: set[tuple[int, str]] = set()

    def around(at: int, what: str) -> None:
        edges.update((at + d, f"{what} {d:+d}" if d else what) for d in (-1, 0, 1))

    for window in {layer.attention.window for layer in shape.layers
                   if isinstance(layer.attention, GQA) and layer.attention.window}:
        around(window, f"sliding window {window}")
    for indexer in {layer.indexer for layer in shape.layers if layer.indexer is not None}:
        around(indexer.dense_up_to, f"sparse-attention KV stops growing at {indexer.dense_up_to}")
    with open(config, encoding="utf-8") as f:
        native = native_context(json.load(f))
    if native:
        around(native, f"native context {native} before RoPE scaling")
    return sorted(e for e in edges if e[0] >= 1)


@dataclass(frozen=True)
class Projection:
    """A tensor-parallel server judged as if its cards had a faster link. The measured step keeps everything but the
    link: projected = measured - bytes / here_gbps + bytes / gbps, the bytes being what the server counted over the
    window (the SOL model's when it counts none), judged against the floor priced at `gbps`. It assumes the
    all-reduce is serial with compute and runs at the measured link ceiling here; where it overlaps compute the
    projection over-corrects, and a projected step under the floor is reported as such, never judged."""
    floor: FloorFn        # make_floor(..., link_gbps=gbps)
    gbps: float
    here_gbps: float      # the measured link ceiling (calibration link_gbps)

    def judge(self, parts: dict, phase: str, batch: int, context: int, chunk: int, measured_ms: float,
              link_bytes: float | None) -> tuple[float | None, dict, str]:
        moved = parts["link_bytes"] if link_bytes is None else link_bytes
        projected = measured_ms - moved / (self.here_gbps * 1e6) + moved / (self.gbps * 1e6)
        there = self.floor(phase, batch, context, chunk)
        evidence = {"projected": {"link_gbps": self.gbps, "here_link_gbps": self.here_gbps, "link_bytes": moved,
                                  "link_bytes_from": "the server's counter" if link_bytes is not None else "SOL",
                                  "projected_ms": projected, **{k: there[k] for k in ("floor_ms", "bound", "link_ms")}}}
        if projected <= there["floor_ms"]:
            return None, evidence, (f"projected step {projected:.3f} ms is not above the floor at {self.gbps} GB/s "
                                    f"({there['floor_ms']:.3f} ms): the all-reduce overlaps compute here, so taking "
                                    "its whole time out over-corrects")
        return there["floor_ms"] / projected, evidence, ""
