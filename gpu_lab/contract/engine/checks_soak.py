"""Soak (contract/README.md): closed-loop mixed load for duration_s, cut into windows. The last window's throughput
and inter-token latency against the first's, KV growth at steady state, errors, stuck requests, and a greedy probe
before and after.

The first and the last window each run on their own right after an idle server (the start, or a drain), so both
ramp up alike and compare like with like; the windows between run as one stretch. A drain follows each stretch: no
request in flight, then the running and waiting gauges at 0 within settle_s. Every window replays the same request
sequence: the shapes (prompt_tokens x tokens) in one fixed round-robin order, restarting at each window, so a
window's mix does not depend on chance. Every request is distinct (its own suffix); about one in SHARE_EVERY starts
with one of SHARED_PREFIXES prefixes, a different shape each round, so the prefix cache is hit at every length."""
from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field

from gpu_lab.contract.engine.checks_correct import differs, first_choice, settle
from gpu_lab.contract.engine.client import RequestError, Stream
from gpu_lab.contract.engine.env import Env
from gpu_lab.contract.engine.measure import median
from gpu_lab.contract.engine.prompts import PromptError
from gpu_lab.contract.engine.verdict import Cell, at_least, at_most

SUFFIX_TOKENS = 8           # a request's own tokens after its prefix (spec.py: prompt_tokens >= 16)
SHARED_PREFIXES, SHARE_EVERY = 4, 3
PROBE = ("The old lighthouse keeper climbed the spiral stairs every evening at dusk to light the lamp. One night, "
         "as a storm rolled in from the sea, he noticed a small boat struggling against the waves, and")
PROBE_TOKENS = 32           # a natural continuation, so the greedy text before and after the soak means something
FINISHED = ("stop", "length")
ERRORS_KEPT = 3             # failed requests quoted in the errors cell
BACKOFF_S = 0.05            # after a failed request, so a server that refuses everything is not hammered


@dataclass
class Window:
    start: float
    end: float
    tokens: float = 0.0
    gaps: list = field(default_factory=list)   # inter-token gaps (ms) that ended inside the window
    started: int = 0                           # requests sent in it: the next one takes this place in the sequence

    def tok_s(self) -> float:
        return self.tokens / (self.end - self.start)

    def p50(self) -> float | None:
        return median(self.gaps) if self.gaps else None


class Load:
    """`concurrency` workers, each sending the next request of the mix as soon as its last one ended."""

    def __init__(self, env: Env, sec):
        self.env, self.sec = env, sec
        self.lock = threading.Lock()
        self.next = self.requests = self.errors = 0
        self.failed: list[str] = []
        self.windows: list[Window] = []
        self.shapes = list(itertools.product(sec.prompt_tokens, sec.tokens))

    def prompt(self, j: int, k: int) -> tuple:
        """Request j of the run, the k-th of its window: (prompt, max_tokens). Its shape is the k-th of the fixed
        round-robin; it shares a prefix when (k + its round) % SHARE_EVERY == 0, so the shapes that do shift each
        round."""
        length, tokens = self.shapes[k % len(self.shapes)]
        shared = (k + k // len(self.shapes)) % SHARE_EVERY == 0
        head = f"soak-prefix{k % SHARED_PREFIXES}" if shared else f"soak{j}"
        p, nonce = self.env.prompts, self.env.nonce
        return p.exact(length - SUFFIX_TOKENS, nonce(head)) + p.suffix(nonce(f"soak{j}"), SUFFIX_TOKENS), tokens

    def fold(self, s: Stream) -> None:
        """The stream's newest chunk into the window it arrived in (chunks during a drain count nowhere). The
        first gap, out of the prefill, is left out as in decode."""
        chunk = s.chunks[-1]
        gap = (chunk.t - s.chunks[-2].t) * 1e3 if len(s.chunks) >= 3 else None
        with self.lock:
            w = next((w for w in reversed(self.windows) if w.start <= chunk.t < w.end), None)
            if w is not None:
                w.tokens += chunk.tokens
                if gap is not None:
                    w.gaps.append(gap)

    def worker(self, until: float) -> None:
        while time.monotonic() < until:
            with self.lock:
                now = time.monotonic()
                w = next((w for w in self.windows if w.start <= now < w.end), self.windows[-1])
                j, k = self.next, w.started
                self.next, w.started = j + 1, k + 1
            prompt, tokens = self.prompt(j, k)
            try:
                s = self.env.stream(prompt, tokens, on_chunk=self.fold)
                bad = None if s.finish_reason in FINISHED else f"request {j} ended with {s.finish_reason!r}"
            except RequestError as e:
                bad = f"request {j}: {e}"
            with self.lock:
                self.requests += 1
                self.errors += bad is not None
                if bad and len(self.failed) < ERRORS_KEPT:
                    self.failed.append(bad)
            if bad:
                time.sleep(BACKOFF_S)

    def stretch(self, count: int, seconds: float) -> None:
        """`count` windows back to back under full load, a progress line as each ends; returns once every request
        has ended."""
        start, first = time.monotonic(), len(self.windows) + 1
        with self.lock:
            self.windows += [Window(start + i * seconds, start + (i + 1) * seconds) for i in range(count)]
        threads = [threading.Thread(target=self.worker, args=(start + count * seconds,), daemon=True)
                   for _ in range(self.sec.concurrency)]
        for t in threads:
            t.start()
        for k, w in enumerate(self.windows[-count:], first):
            time.sleep(max(0.0, w.end - time.monotonic()))
            p50 = w.p50()
            self.env.log(f"soak window {k}/{self.sec.windows}: {w.tok_s():.1f} tok/s, p50 inter-token "
                         f"{'none' if p50 is None else f'{p50:.2f} ms'}; {self.requests} requests, {self.errors} "
                         "failed so far")
        for t in threads:
            t.join()


RULES = (("run", "errors"), ("first/last", "throughput"), ("first/last", "itl_p50"), ("last_drains", "kv_growth"),
         ("probe", "same_output"))


def soak(env: Env, sec) -> list[Cell]:
    def every(status: str, reason: str) -> list[Cell]:
        return [Cell("soak", point, rule, status, reason=reason) for point, rule in RULES]

    limit, load = env.facts.max_model_len, Load(env, sec)
    if limit is not None and max(sec.prompt_tokens) + max(sec.tokens) > limit:
        return every("skip", f"{max(sec.prompt_tokens)} prompt + {max(sec.tokens)} new tokens exceed the server's "
                             f"max model length {limit}")
    try:
        for length in sec.prompt_tokens:
            env.prompts.exact(length - SUFFIX_TOKENS, env.nonce("soak-check"))
        before = first_choice(env.complete(PROBE, PROBE_TOKENS))[0]
    except PromptError as e:
        return every("skip", str(e))
    except RequestError as e:
        return every("fail", f"the probe before the soak: {e}")
    seconds, drains = sec.duration_s / sec.windows, []
    for count in [1] + ([sec.windows - 2] if sec.windows > 2 else []) + [1]:
        load.stretch(count, seconds)
        drains.append(_drain(env, sec, len(load.windows)))
    cells = [_errors(load), *_drift(load, sec), *(cell for cell, _ in drains), _kv_growth(sec, drains)]
    return cells + [_probe(env, before)]


def _drain(env: Env, sec, after: int) -> tuple[Cell, float | None]:
    """The settle cell after window `after`, and the KV usage once drained (None when it did not drain)."""
    point = f"drain={after}"
    if env.metrics is None or not (env.metrics.has("running") and env.metrics.has("waiting")):
        return Cell("soak", point, "settle", "skip", reason="the metrics map names no running/waiting gauges"), None
    took, seen = settle(env, sec.settle_s)
    if took is None:
        return Cell("soak", point, "settle", "fail", bar=f"<= {sec.settle_s} s", evidence=seen,
                    reason=f"requests stuck: running/waiting did not reach 0 within {sec.settle_s} s of the last "
                           f"request ending: {seen}"), None
    env.log(f"soak drain after window {after}: settled in {took:.2f} s, KV usage {seen.get('kv_usage')}")
    return Cell("soak", point, "settle", "pass", took, f"<= {sec.settle_s} s", evidence=seen), seen.get("kv_usage")


def _errors(load: Load) -> Cell:
    evidence = {"requests": load.requests, "failed": load.errors, "first_failures": load.failed}
    if load.requests == 0:
        return Cell("soak", "run", "errors", "fail", reason="no request ended in the whole soak", evidence=evidence)
    ok = load.errors == 0
    reason = "" if ok else (f"{load.errors} of {load.requests} requests failed or ended without stop/length: "
                            f"{'; '.join(load.failed)}")
    return Cell("soak", "run", "errors", "pass" if ok else "fail", load.errors, "== 0", reason, evidence)


def _drift(load: Load, sec) -> list[Cell]:
    first, last = load.windows[0], load.windows[-1]
    evidence = {"tok_s": [w.tok_s() for w in load.windows], "p50_itl_ms": [w.p50() for w in load.windows]}
    ratio = last.tok_s() / first.tok_s() if first.tokens else None
    throughput = at_least("soak", "first/last", "throughput", ratio, 1 - sec.max_throughput_drift,
                          "no tokens came back in the first window", evidence, status_if_missing="fail")
    p1, p2 = first.p50(), last.p50()
    itl = at_most("soak", "first/last", "itl_p50", p2 / p1 if p1 and p2 else None, 1 + sec.max_itl_drift,
                  "no inter-token gaps in the first or the last window", evidence)
    return [throughput, itl]


def _kv_growth(sec, drains: list) -> Cell:
    """KV usage after the last drain minus after the one before it, both after most of the run: a prefix cache
    that keeps finished requests' blocks (and counts them as used) fills, then plateaus, which is no leak; a leak
    keeps growing through the last window. Every drain's usage is in the evidence."""
    before, last = drains[-2][1], drains[-1][1]
    evidence = {"kv_usage_after_drains": {cell.point: kv for cell, kv in drains}}
    if before is None or last is None:
        return Cell("soak", "last_drains", "kv_growth", "skip", evidence=evidence,
                    reason="no KV usage after a drain (it did not drain, or the map names no kv_usage gauge)")
    return at_most("soak", "last_drains", "kv_growth", last - before, sec.max_kv_growth, evidence=evidence)


def _probe(env: Env, before: str) -> Cell:
    try:
        after = first_choice(env.complete(PROBE, PROBE_TOKENS))[0]
    except RequestError as e:
        return Cell("soak", "probe", "same_output", "fail", reason=f"the probe after the soak: {e}")
    same = after == before and bool(before)
    return Cell("soak", "probe", "same_output", "pass" if same else "fail", bar="identical text",
                reason="" if same else f"the greedy probe changed over the soak: {differs(before, after)}",
                evidence={"before": before, "after": after})
