"""What every check gets: the client, the model id, the server facts, prompt builders, the SOL floor function, the
metrics reader, the model's context edges and a progress printer. Request bodies are built here, so every check
sends the same length forcing and greedy settings."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from gpu_lab.contract.engine.client import Client, Stream
from gpu_lab.contract.engine.floors import NO_SOL, FloorFn, Projection
from gpu_lab.contract.engine.metrics import MetricsReader
from gpu_lab.contract.engine.prompts import Prompts

SPEC_ON = "spec decoding is on (--spec-depth): plain decode steps are judged in a run without it"
SPEC_OFF = "spec decoding is off: run with --spec-depth N against a server that drafts N tokens"
COMPLETIONS, CHAT = "/v1/completions", "/v1/chat/completions"


@dataclass(frozen=True)
class Facts:
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    spec_depth: int = 0
    ignore_eos: bool = False   # the server took ignore_eos, so every request is length-forced


def _quiet(line: str) -> None:
    pass


@dataclass
class Env:
    client: Client
    model: str
    facts: Facts
    prompts: Prompts
    features: tuple = ()               # the contract's feature list (determinism's seeded half needs "seed")
    floor: FloorFn | None = None
    projection: Projection | None = None   # a TP server judged at a stated link (floors.Projection)
    metrics: MetricsReader | None = None
    edges: list | None = None          # [(depth, why)] from config.json; None without --config
    log: Callable[[str], None] = _quiet
    run_id: str = "run"

    def nonce(self, tag: str) -> str:
        return f"{self.run_id}/{tag}"

    def body(self, prompt, max_tokens: int, stream: bool = False, **extra) -> dict:
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0}
        return self._finish(body, stream, extra)

    def chat_body(self, messages: list[dict], max_tokens: int, stream: bool = False, **extra) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0}
        return self._finish(body, stream, extra)

    def _finish(self, body: dict, stream: bool, extra: dict) -> dict:
        if self.facts.ignore_eos:
            body["ignore_eos"] = True
        if stream:
            body.update(stream=True, stream_options={"include_usage": True})
        body.update(extra)
        return body

    def complete(self, prompt, max_tokens: int, **extra) -> dict:
        return self.client.post_json(COMPLETIONS, self.body(prompt, max_tokens, **extra))

    def stream(self, prompt, max_tokens: int, extra: dict | None = None, **client_kw) -> Stream:
        return self.client.stream(COMPLETIONS, self.body(prompt, max_tokens, stream=True, **(extra or {})),
                                  **client_kw)

    def efficiency(self, phase: str, batch: int, context: int, chunk: int, measured_ms: float,
                   link_bytes: float | None = None) -> tuple[float | None, dict, str]:
        """(floor / measured or None, evidence, why None). With a projection, floor at the stated link over the
        projected step; link_bytes is what the server moved over the link in the measured step, when it says."""
        if self.floor is None:
            return None, {}, NO_SOL
        parts = self.floor(phase, batch, context, chunk)   # floor_ms and what bounds it (floors.floor_parts)
        workload = {"phase": phase, "batch": batch, "context": context, "chunk": chunk}
        evidence = {**parts, "measured_ms": measured_ms, "sol_workload": workload}
        if self.projection is None:
            return parts["floor_ms"] / measured_ms, evidence, ""
        eff, projected, why = self.projection.judge(parts, phase, batch, context, chunk, measured_ms, link_bytes)
        return eff, {**evidence, **projected}, why

    def read_metrics(self) -> dict | None:
        return None if self.metrics is None else self.metrics.read()
