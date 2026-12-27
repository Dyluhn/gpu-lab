"""Measurement helpers: requests started together, token counts of concurrent streams, percentiles, the decode
window (README: starts when every request has produced warm_tokens, ends when the first one finishes) and step
time from the engine's decode-step counters."""
from __future__ import annotations

import math
import statistics
import threading
from dataclasses import dataclass

from gpu_lab.contract.engine.client import Stream

START_TIMEOUT_S = 60


class NoSample(Exception):
    """A point without a measurement: status 'fail' (the server misbehaved) or 'skip' (it cannot be measured)."""

    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status, self.reason = status, reason


def concurrency(point, facts) -> int:
    """A contract's C (an int, or "max" = the server's max-num-seqs); a C the server cannot run together is a skip."""
    if point == "max":
        if facts.max_num_seqs is None:
            raise NoSample("skip", "the server's max-num-seqs is not known (--max-num-seqs)")
        return facts.max_num_seqs
    if facts.max_num_seqs is not None and point > facts.max_num_seqs:
        raise NoSample("skip", f"C={point} is above the server's max-num-seqs {facts.max_num_seqs}")
    return point


def percentile(values: list[float], q: float) -> float:
    """Nearest rank."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def median(values: list[float]) -> float:
    return statistics.median(values)


class Parallel:
    """Callables on threads released together by a barrier. join() gives results in order, with the exception a
    callable raised in place of its result."""

    def __init__(self, fns: list):
        self.results: list = [None] * len(fns)
        barrier = threading.Barrier(len(fns))

        def run(i, fn):
            try:
                barrier.wait(timeout=START_TIMEOUT_S)
                self.results[i] = fn()
            except Exception as e:  # noqa: BLE001 - handed back to the caller, who reports it
                self.results[i] = e

        self.threads = [threading.Thread(target=run, args=(i, fn), daemon=True) for i, fn in enumerate(fns)]
        for t in self.threads:
            t.start()

    def join(self) -> list:
        for t in self.threads:
            t.join()
        return self.results


def parallel(fns: list) -> list:
    return Parallel(fns).join()


def first_error(results: list) -> str | None:
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            return f"request {i} of {len(results)}: {r}"
    return None


class Tracker:
    """Token counts of concurrent streams, so the main thread can act when all are warm or one has finished."""

    def __init__(self, n: int):
        self.counts, self.done = [0] * n, [False] * n
        self.cond = threading.Condition()

    def on_chunk(self, i: int):
        def update(stream: Stream) -> None:
            with self.cond:
                self.counts[i] = stream.chunk_tokens()
                self.cond.notify_all()
        return update

    def finish(self, i: int, fn):
        def run():
            try:
                return fn()
            finally:
                with self.cond:
                    self.done[i] = True
                    self.cond.notify_all()
        return run

    def wait(self, predicate, timeout: float) -> bool:
        with self.cond:
            return self.cond.wait_for(lambda: predicate(self.counts, self.done), timeout)


@dataclass
class Window:
    t0: float
    t1: float
    tok_s: float
    median_gap_ms: float
    p99_over_p50: float
    worst_request: int
    mid_tokens: float          # mean tokens each request had produced at the window's midpoint
    tokens_per_chunk: float
    gaps: int

    def evidence(self) -> dict:
        return {"window_s": self.t1 - self.t0, "tok_s": self.tok_s, "median_gap_ms": self.median_gap_ms,
                "p99_over_p50": self.p99_over_p50, "worst_request": self.worst_request, "gaps": self.gaps,
                "tokens_per_chunk": self.tokens_per_chunk, "mid_tokens": self.mid_tokens}


def _scale(s: Stream) -> float:
    """Tokens a chunk stands for: usage.completion_tokens over the chunk count when usage says (spec decoding
    sends several tokens a chunk), else what the chunks' logprobs said, else one."""
    counted = s.chunk_tokens()
    reported = (s.usage or {}).get("completion_tokens")
    return reported / counted if isinstance(reported, int) and reported > 0 and counted else 1.0


def decode_window(streams: list[Stream], warm: int) -> Window | str:
    """The window over concurrent streams, or why there is none."""
    scales = [_scale(s) for s in streams]
    starts = []
    for i, (s, k) in enumerate(zip(streams, scales)):
        total, t_warm = 0.0, None
        for ch in s.chunks:
            total += ch.tokens * k
            if t_warm is None and total >= warm:
                t_warm = ch.t
        if t_warm is None or len(s.chunks) < 3:
            return f"request {i} produced {total:.0f} tokens ({s.finish_reason=}), too few past warm_tokens {warm}"
        starts.append(t_warm)
    t0, t1 = max(starts), min(s.chunks[-1].t for s in streams)
    if t1 <= t0:
        return "no window: a request finished before every request had produced warm_tokens"
    tokens = sum(ch.tokens * k for s, k in zip(streams, scales) for ch in s.chunks if t0 < ch.t <= t1)
    gaps = [[(b.t - a.t) * 1e3 for a, b in zip(s.chunks, s.chunks[1:]) if a.t >= t0 and b.t <= t1]
            for s in streams]
    ratios = [percentile(g, 0.99) / median(g) if len(g) >= 2 and median(g) > 0 else None for g in gaps]
    measured = [r for r in ratios if r is not None]
    every = [g for row in gaps for g in row]
    if len(every) < 2 or not measured:
        return f"no window: {len(every)} inter-token gaps inside it"
    mid = (t0 + t1) / 2
    mid_tokens = sum(sum(ch.tokens * k for ch in s.chunks if ch.t <= mid)
                     for s, k in zip(streams, scales)) / len(streams)
    worst = max(range(len(ratios)), key=lambda i: -1 if ratios[i] is None else ratios[i])
    per_chunk = (sum(ch.tokens * k for s, k in zip(streams, scales) for ch in s.chunks)
                 / sum(len(s.chunks) for s in streams))
    return Window(t0, t1, tokens / (t1 - t0), median(every), max(measured), worst, mid_tokens, per_chunk,
                  len(every))


def delta(before: dict | None, after: dict | None, name: str) -> float | None:
    """A metric's change between two reads; None when either read lacks it."""
    if not before or not after or before.get(name) is None or after.get(name) is None:
        return None
    return after[name] - before[name]


def counter_step_ms(before: dict | None, after: dict | None, seconds: float) -> float | None:
    """Mean decode step from the metrics map's decode_steps (and decode_step_seconds, when named)."""
    if not before or not after or before.get("decode_steps") is None or after.get("decode_steps") is None:
        return None
    steps = after["decode_steps"] - before["decode_steps"]
    if steps <= 0:
        return None
    if before.get("decode_step_seconds") is not None and after.get("decode_step_seconds") is not None:
        seconds = after["decode_step_seconds"] - before["decode_step_seconds"]
    return seconds / steps * 1e3


def gaps_ms(s: Stream, skip_first: bool = True) -> list[float]:
    """Inter-chunk gaps of one stream; the first chunk (the prefill's) is left out by default."""
    chunks = s.chunks[1:] if skip_first else s.chunks
    return [(b.t - a.t) * 1e3 for a, b in zip(chunks, chunks[1:])]
