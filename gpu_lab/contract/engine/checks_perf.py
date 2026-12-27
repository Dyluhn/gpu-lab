"""Performance checks (contract/README.md, "How each check measures and judges"): decode across concurrency, the
spec-decode verify step, decode at context depths, prefill at awkward lengths, and inter-token latency beside a
prefill. Each check measures every point first, then judges the points by the rules in verdict.py."""
from __future__ import annotations

import threading
import time

from gpu_lab.contract.engine.client import RequestError, Stream
from gpu_lab.contract.engine.env import SPEC_OFF, SPEC_ON, Env
from gpu_lab.contract.engine.measure import (NoSample, Parallel, Tracker, concurrency, counter_step_ms, decode_window, delta,
                                     first_error, gaps_ms, median)
from gpu_lab.contract.engine.prompts import PromptError
from gpu_lab.contract.engine.verdict import Cell, at_least, at_most, cliff_cells, drop_cells, efficiency_cell

BESIDE_WARM, BESIDE_BASELINE, BESIDE_AFTER = 8, 16, 4   # decoder tokens: left out, before the prefill, after it
DECODER_PROMPT = 64


def _fits(env: Env, prompt: int, tokens: int, what: str) -> None:
    limit = env.facts.max_model_len
    if limit is not None and prompt + tokens > limit:
        raise NoSample("skip", f"{what}: {prompt} prompt + {tokens} new tokens exceed the server's max model "
                               f"length {limit}")


def _ended_early(env: Env) -> str:
    """With ignore_eos accepted, a request that ends early broke length forcing; without it, it cannot be helped."""
    return "fail" if env.facts.ignore_eos else "skip"


def _counters(env: Env) -> dict | None:
    if env.metrics is None or not env.metrics.has("decode_steps"):
        return None
    try:
        return env.metrics.read()
    except RequestError as e:
        env.log(f"  /metrics unreadable, step time from inter-token gaps: {e}")
        return None


def _prompt_length(s: Stream, want: int) -> None:
    got = (s.usage or {}).get("prompt_tokens")
    if got is not None and got != want:
        raise NoSample("skip", f"the prompt came out {got} tokens, not {want}")


def measure_decode(env: Env, c: int, prompt_tokens: int, tokens: int, warm: int) -> dict:
    """C streams with distinct prompts started together; the window and step time over them. With spec decoding a
    step emits up to depth + 1 tokens, so a request decodes (depth + 1) x tokens and the window opens after
    (depth + 1) x warm tokens: the same steps as a run without it (else early requests finish before late ones are
    warm). The tracker counts chunks, one a step."""
    k = env.facts.spec_depth + 1
    _fits(env, prompt_tokens, tokens * k, f"C={c}")
    prompts = [env.prompts.distinct(i, c, prompt_tokens) for i in range(c)]
    tracker = Tracker(c)
    run = Parallel([tracker.finish(i, lambda i=i: env.stream(prompts[i], tokens * k, on_chunk=tracker.on_chunk(i)))
                    for i in range(c)])
    before = after = None
    if env.metrics is not None and env.metrics.has("decode_steps"):
        # The first chunk can be a single prefill token even with speculative decoding.
        start = max(1, warm + int(k > 1))
        # Reading after a stream finishes includes steps at *lower* concurrency. Leave
        # room for the HTTP round trip, then verify both reads against the actual window.
        stop = tokens - max(1, min(8, (tokens - warm) // 4))
        if tracker.wait(lambda counts, done: min(counts) >= start or any(done), env.client.timeout):
            read_start = time.monotonic()
            before, t_before = _counters(env), time.monotonic()
        if before and tracker.wait(lambda counts, done: max(counts) >= stop or any(done), env.client.timeout):
            after, t_after = _counters(env), time.monotonic()
    results = run.join()
    error = first_error(results)
    if error:
        raise NoSample("fail", error)
    window = decode_window(results, warm * k)
    if isinstance(window, str):
        raise NoSample(_ended_early(env), window)
    counters, step = {}, None
    if before and after:
        if read_start < window.t0 or t_after > window.t1:
            counters["counter_note"] = "counter read outside the shared decode window"
            after = None
        else:
            counters["counter_window_s"] = t_after - t_before
            step = counter_step_ms(before, after, counters["counter_window_s"])
    used = [(s.usage or {}).get("prompt_tokens") for s in results]
    prompt = sum(used) / c if all(isinstance(u, int) for u in used) else float(prompt_tokens)
    return {"c": c, "step_ms": step or window.median_gap_ms,
            "step_from": "decode-step counter" if step else "median inter-token gap",
            "context": round(prompt + window.mid_tokens), "prompt_tokens": prompt, **window.evidence(), **counters,
            "decode_steps_counted": delta(before, after, "decode_steps"),
            **{f"{k}_counted": delta(before, after, k)
               for k in ("graph_steps", "graph_recorded", "graph_passes", "link_bytes")}}


def _judge_decode(env: Env, rows: list, sec) -> list[Cell]:
    cells, effs, tps = [], [], []
    for point, s, err in rows:
        if s is None:
            cells += [Cell("decode", point, rule, err.status, reason=err.reason)
                      for rule in ("efficiency", "p99_over_p50")]
            effs.append((point, None, f"no measurement at {point}"))
            tps.append((point, None, f"no measurement at {point}"))
            continue
        if env.facts.spec_depth:
            eff, ev, why = None, {}, SPEC_ON
        else:
            eff, ev, why = env.efficiency("decode", s["c"], s["context"], 1, s["step_ms"], _link_a_step(s))
        cells.append(efficiency_cell("decode", point, eff, sec.min_efficiency, why, {**s, **ev}))
        cells.append(at_most("decode", point, "p99_over_p50", s["p99_over_p50"], sec.p99_over_p50, evidence=s))
        effs.append((point, eff, why))
        tps.append((point, _tok_s(s, ev), ""))
    return (cells + cliff_cells("decode", effs, sec.cliff_points) + drop_cells("decode", tps, sec.throughput_drop)
            + _graph_cells(env, rows, sec.graph))


def _link_a_step(s: dict) -> float | None:
    """Bytes the server sent over the card-to-card link a step in the window, when it counts them."""
    moved, steps = s.get("link_bytes_counted"), s.get("decode_steps_counted")
    return moved / steps if moved is not None and steps else None


def _tok_s(s: dict, ev: dict) -> float:
    """The window's aggregate tok/s, at the projected step when the efficiency was projected (floors.Projection)."""
    projected = (ev.get("projected") or {}).get("projected_ms")
    return s["tok_s"] * s["step_ms"] / projected if projected else s["tok_s"]


def _graph_cells(env: Env, rows: list, sec) -> list[Cell]:
    """Per C, two rules over the window's decode steps (or passes: graph_passes, when the engine counts those):
    graph_replay, the share that ran a recorded graph, replayed or being recorded (engines often fall back to eager
    launch at some batch sizes); graph_rerecord, the share that was recording it (a graph recorded again every step
    passes graph_replay and replays nothing). Without the counters: one untested cell each, never a pass."""
    def have(key: str) -> bool:
        return env.metrics is not None and env.metrics.has(key)

    measured = [s for _, s, _ in rows if s is not None]
    missing = [k for k in ("graph_steps", "decode_steps") if not have(k)]
    if not missing and measured and all(
        s["graph_steps_counted"] is None and "counter_note" not in s for s in measured
    ):
        missing = ["graph_steps"]   # mapped, but the server exports no such series
    if missing:
        why = (f"no graph-replay counter: the metrics map key {' and '.join(missing)} names no series this server "
               "exports, so eager fallback at some C cannot be seen")
        return [Cell("decode", "*", "graph_replay", "untested", bar=f">= {sec.min_fraction}", reason=why),
                Cell("decode", "*", "graph_rerecord", "untested", bar=f"<= {sec.max_recorded}", reason=why)]
    unit = "graph_passes" if have("graph_passes") else "decode_steps"
    noun = "passes" if unit == "graph_passes" else "steps"
    none = f"no decode {noun} counted in the window"
    recording = have("graph_recorded")
    cells = [] if recording else [Cell(
        "decode", "*", "graph_rerecord", "untested", bar=f"<= {sec.max_recorded}",
        reason="no graph-recording counter (metrics map key graph_recorded): a graph recorded again every step "
               "would pass graph_replay unseen")]
    for point, s, err in rows:
        if s is None:
            cells += [Cell("decode", point, rule, err.status, reason=err.reason)
                      for rule in ("graph_replay", "graph_rerecord")[:1 + recording]]
            continue
        replayed, recorded, total = s["graph_steps_counted"], s["graph_recorded_counted"], s[f"{unit}_counted"]
        evidence = {"replayed": replayed, "recorded": recorded, unit: total}
        on_graph = None if replayed is None else replayed + (recorded or 0)
        fraction = on_graph / total if on_graph is not None and total else None
        reason = s.get("counter_note", none)
        cell = at_least("decode", point, "graph_replay", fraction, sec.min_fraction, reason, evidence)
        if cell.status == "fail":
            cell.reason = f"{total - on_graph:.0f} of {total:.0f} decode {noun} ran eagerly, not on a recorded graph"
        cells.append(cell)
        if recording:
            share = recorded / total if recorded is not None and total else None
            cells.append(at_most("decode", point, "graph_rerecord", share, sec.max_recorded, reason, evidence))
    return cells


def decode(env: Env, sec) -> list[Cell]:
    rows = []
    for p in sec.concurrency:
        point = f"C={p}"
        try:
            s = measure_decode(env, concurrency(p, env.facts), sec.prompt_tokens, sec.tokens, sec.warm_tokens)
            env.log(f"decode {point}: {s['tok_s']:.1f} tok/s, step {s['step_ms']:.3f} ms ({s['step_from']}), "
                    f"p99/p50 {s['p99_over_p50']:.2f}")
            rows.append((point, s, None))
        except NoSample as e:
            env.log(f"decode {point}: {e.status}: {e.reason}")
            rows.append((point, None, e))
    return _judge_decode(env, rows, sec)


def _drafts(env: Env) -> dict | None:
    if env.metrics is None or not (env.metrics.has("draft_tokens") and env.metrics.has("draft_accepted")):
        return None
    try:
        return env.metrics.read()
    except RequestError:
        return None


def _acceptance(before: dict | None, after: dict | None) -> float | None:
    """Accepted over proposed draft tokens across the cell, when the metrics map names both counters."""
    if not before or not after or None in (before["draft_tokens"], after["draft_tokens"], before["draft_accepted"],
                                           after["draft_accepted"]):
        return None
    proposed = after["draft_tokens"] - before["draft_tokens"]
    return (after["draft_accepted"] - before["draft_accepted"]) / proposed if proposed > 0 else None


def spec(env: Env, sec, decode_sec) -> list[Cell]:
    points = [(p, f"C={p}") for p in sec.concurrency]
    if env.facts.spec_depth <= 0:
        return _judge_spec(env, [(point, None, NoSample("skip", SPEC_OFF)) for _, point in points], sec)
    if decode_sec is None:
        return [Cell("spec", point, "efficiency", "untested", reason="spec measures like decode and takes "
                     "prompt_tokens, tokens and warm_tokens from engine.decode, which is absent")
                for _, point in points]
    rows = []
    for p, point in points:
        try:
            c = concurrency(p, env.facts)
            drafts = _drafts(env)
            s = measure_decode(env, c, decode_sec.prompt_tokens, decode_sec.tokens, decode_sec.warm_tokens)
            s["draft_acceptance"] = _acceptance(drafts, _drafts(env))
            env.log(f"spec {point}: {s['tok_s']:.1f} tok/s, verify step {s['step_ms']:.3f} ms, "
                    f"{s['tokens_per_chunk']:.2f} tokens a step")
            rows.append((point, s, None))
        except NoSample as e:
            env.log(f"spec {point}: {e.status}: {e.reason}")
            rows.append((point, None, e))
    return _judge_spec(env, rows, sec)


def _judge_spec(env: Env, rows: list, sec) -> list[Cell]:
    """Efficiency of the verify step (C sequences, depth + 1 new tokens each) per C, then the neighbour rules decode
    has: the cliff between neighbouring C and the throughput drop going up in C."""
    depth, cells, effs, tps = env.facts.spec_depth, [], [], []
    for point, s, err in rows:
        if s is None:
            cells.append(Cell("spec", point, "efficiency", err.status, reason=err.reason))
            effs.append((point, None, err.reason))
            tps.append((point, None, err.reason))
            continue
        eff, ev, why = env.efficiency("prefill", s["c"], s["context"] + depth, depth + 1, s["step_ms"],
                                      _link_a_step(s))
        cells.append(efficiency_cell("spec", point, eff, sec.min_efficiency, why, {**s, **ev, "depth": depth}))
        effs.append((point, eff, why))
        tps.append((point, _tok_s(s, ev), ""))
    return cells + cliff_cells("spec", effs, sec.cliff_points) + drop_cells("spec", tps, sec.throughput_drop)


def _depth_points(env: Env, sec) -> tuple[list[list], list[Cell]]:
    """[point, depth or None, why no depth, edge labels], sorted by depth; and a cell when edges cannot be had."""
    limit, points, cells = env.facts.max_model_len, [], []
    for x in sec.lengths:
        if x != "max":
            points.append([f"depth={x}", x, "", []])
        elif limit is None:
            points.append(["depth=max", None, "the server's max model length is not known", []])
        else:
            points.append(["depth=max", limit - sec.tokens, "", ["max model length - tokens"]])
    if sec.model_edges and env.edges is None:
        cells.append(Cell("context", "model_edges", "efficiency", "skip",
                          reason="model edges come from config.json (--config)"))
    for depth, why in (env.edges or []) if sec.model_edges else []:
        same = next((p for p in points if p[1] == depth), None)
        if same:
            same[3].append(why)
        else:
            points.append([f"depth={depth}", depth, "", [why]])
    points.sort(key=lambda p: (p[1] is None, p[1] or 0))
    return points, cells


def measure_depth(env: Env, depth: int, tokens: int) -> dict:
    """One sequence with a prompt of exactly `depth` tokens, decoding `tokens`."""
    _fits(env, depth, tokens, f"depth {depth}")
    try:
        prompt = env.prompts.exact(depth, env.nonce(f"context{depth}"))
    except PromptError as e:
        raise NoSample("skip", str(e)) from None
    before = _counters(env)
    try:
        s = env.stream(prompt, tokens)
    except RequestError as e:
        raise NoSample("fail", str(e)) from None
    after = _counters(env)
    _prompt_length(s, depth)
    gaps = gaps_ms(s)
    if len(gaps) < 2:
        raise NoSample(_ended_early(env), f"{len(s.chunks)} chunks came back ({s.finish_reason=})")
    step = counter_step_ms(before, after, s.chunks[-1].t - s.chunks[0].t)
    return {"depth": depth, "step_ms": step or median(gaps),
            "step_from": "decode-step counter" if step else "median inter-token gap",
            "context": depth + tokens // 2, "gaps": len(gaps), "ttft_ms": (s.ttft or 0) * 1e3,
            "decode_steps_counted": delta(before, after, "decode_steps"),
            "link_bytes_counted": delta(before, after, "link_bytes")}


def context(env: Env, sec) -> list[Cell]:
    points, cells = _depth_points(env, sec)
    effs = []
    for point, depth, why, labels in points:
        try:
            if depth is None:
                raise NoSample("skip", why)
            s = measure_depth(env, depth, sec.tokens)
        except NoSample as e:
            env.log(f"context {point}: {e.status}: {e.reason}")
            cells.append(Cell("context", point, "efficiency", e.status, reason=e.reason, evidence={"edges": labels}))
            effs.append((point, None, f"no measurement at {point}"))
            continue
        if env.facts.spec_depth:
            eff, ev, why = None, {}, SPEC_ON
        else:
            eff, ev, why = env.efficiency("decode", 1, s["context"], 1, s["step_ms"], _link_a_step(s))
        env.log(f"context {point}: step {s['step_ms']:.3f} ms ({s['step_from']})")
        cells.append(efficiency_cell("context", point, eff, sec.min_efficiency, why, {**s, **ev, "edges": labels}))
        effs.append((point, eff, why))
    return cells + cliff_cells("context", effs, sec.cliff_points)


def measure_prefill(env: Env, length: int) -> dict:
    """One cold request of exactly `length` tokens, max_tokens 1; prefill time = TTFT."""
    _fits(env, length, 1, f"length {length}")
    try:
        prompt = env.prompts.exact(length, env.nonce(f"prefill{length}"))
    except PromptError as e:
        raise NoSample("skip", str(e)) from None
    before = _counters(env)
    try:
        s = env.stream(prompt, 1)
    except RequestError as e:
        raise NoSample("fail", str(e)) from None
    after = _counters(env)
    _prompt_length(s, length)
    cached = ((s.usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached:
        raise NoSample("skip", f"the prefix cache answered {cached} of {length} tokens: not a cold prefill")
    if s.ttft is None:
        raise NoSample("fail", "no token came back")
    return {"length": length, "ttft_ms": s.ttft * 1e3, "link_bytes_counted": delta(before, after, "link_bytes")}


def prefill(env: Env, sec) -> list[Cell]:
    cells, effs = [], []
    for length in sec.lengths:
        point = f"length={length}"
        try:
            s = measure_prefill(env, length)
        except NoSample as e:
            env.log(f"prefill {point}: {e.status}: {e.reason}")
            cells.append(Cell("prefill", point, "efficiency", e.status, reason=e.reason))
            effs.append((point, None, f"no measurement at {point}"))
            continue
        eff, ev, why = env.efficiency("prefill", 1, length, length, s["ttft_ms"], s["link_bytes_counted"])
        env.log(f"prefill {point}: TTFT {s['ttft_ms']:.2f} ms")
        cells.append(efficiency_cell("prefill", point, eff, sec.min_efficiency, why, {**s, **ev}))
        effs.append((point, eff, why))
    cells += cliff_cells("prefill", effs, sec.cliff_points)
    if sec.beside_decode is not None:
        cells.append(beside_decode(env, sec.beside_decode))
    return cells


def beside_decode(env: Env, b) -> Cell:
    try:
        ratio, evidence = _measure_beside(env, b)
    except NoSample as e:
        env.log(f"prefill beside_decode: {e.status}: {e.reason}")
        return Cell("prefill", "beside_decode", "itl_ratio", e.status, reason=e.reason)
    env.log(f"prefill beside_decode: decoders' median gap x{ratio:.2f} during the prefill")
    return at_most("prefill", "beside_decode", "itl_ratio", ratio, b.max_itl_ratio, evidence=evidence)


def _split_gaps(decoders: list[Stream], t_send: float, t_first: float) -> tuple[list[float], float | None, int]:
    """Decoder gaps (ms) after warm-up that ended before the prefill was sent; and the gap a decoder saw while the
    prefill ran (send to its first token): each overlapping gap weighted by how much of it falls inside, so one
    long stall is not outvoted by the ordinary gaps at the window's edges."""
    before, weighted, inside, count = [], 0.0, 0.0, 0
    for r in decoders:
        for a, z in zip(r.chunks[BESIDE_WARM:], r.chunks[BESIDE_WARM + 1:]):
            gap = (z.t - a.t) * 1e3
            if z.t <= t_send:
                before.append(gap)
            elif a.t < t_first:
                overlap = min(z.t, t_first) - max(a.t, t_send)
                weighted, inside, count = weighted + overlap * gap, inside + overlap, count + 1
    return before, (weighted / inside if inside > 0 else None), count


def _measure_beside(env: Env, b) -> tuple[float, dict]:
    """`decoders` streams decode; once each has a baseline, one cold prefill of prompt_tokens is sent. The ratio is
    the decoders' inter-token gap while the prefill ran (see _split_gaps) over their median gap before it."""
    _fits(env, b.prompt_tokens, 1, "the prefill")
    limit = env.facts.max_model_len
    budget = 8192 if limit is None else min(8192, limit - 2 * DECODER_PROMPT)
    try:
        big = env.prompts.exact(b.prompt_tokens, env.nonce("beside"))
    except PromptError as e:
        raise NoSample("skip", str(e)) from None
    prompts = [env.prompts.distinct(i, b.decoders, DECODER_PROMPT) for i in range(b.decoders)]
    stop, tracker, timeout = threading.Event(), Tracker(b.decoders), env.client.timeout
    run = Parallel([tracker.finish(i, lambda i=i: env.stream(prompts[i], budget, on_chunk=tracker.on_chunk(i),
                                                              until=stop)) for i in range(b.decoders)])
    try:
        if not tracker.wait(lambda c, d: all(n >= BESIDE_WARM + BESIDE_BASELINE for n in c) or any(d), timeout):
            raise NoSample("fail", f"the decoders did not reach {BESIDE_WARM + BESIDE_BASELINE} tokens")
        if any(tracker.done):
            raise NoSample(_ended_early(env), "a decoder ended before the prefill was sent")
        try:
            s = env.stream(big, 1)
        except RequestError as e:
            raise NoSample("fail", str(e)) from None
        marks = list(tracker.counts)
        tracker.wait(lambda c, d: all(n >= m + BESIDE_AFTER for n, m in zip(c, marks)) or any(d), timeout)
    finally:
        stop.set()
        results = run.join()
    error = first_error(results)
    if error:
        raise NoSample("fail", error)
    _prompt_length(s, b.prompt_tokens)
    if s.t_first is None:
        raise NoSample("fail", "the prefill returned no token")
    before, during, count = _split_gaps(results, s.t_send, s.t_first)
    if not before or during is None or median(before) <= 0:
        raise NoSample(_ended_early(env), f"{len(before)} gaps before the prefill, {count} during it")
    return during / median(before), {"median_gap_before_ms": median(before), "gap_during_ms": during,
                                     "gaps_during": count, "prefill_ttft_ms": s.ttft * 1e3, "decoders": b.decoders}
