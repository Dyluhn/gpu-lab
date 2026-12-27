"""Correctness checks (contract/README.md): the prefix cache hits, is fast and gives the same answer; greedy output in
a batch of every contract size equals output alone, and so does output recomputed after a preemption; repeated
requests are identical; cancelled streams free everything."""
from __future__ import annotations

import time

from gpu_lab.contract.engine.client import RequestError, Stream, token_logprobs
from gpu_lab.contract.engine.env import Env
from gpu_lab.contract.engine.measure import NoSample, concurrency, delta, first_error, parallel
from gpu_lab.contract.engine.prompts import PromptError
from gpu_lab.contract.engine.verdict import Cell, at_most

CACHE_TOKENS = 32        # greedy tokens compared between a cold request and its repeat
SUFFIX_TOKENS = 8
SHORT_PROMPT = 64        # tokens in the prompts of invariance, determinism and cancel
CANCEL_AFTER = 3         # chunks a cancelled stream reads before it is dropped
POLL_S = 0.05
SEED, TEMPERATURE = 1234, 0.8


def _cached(s: Stream) -> int | None:
    details = (s.usage or {}).get("prompt_tokens_details")
    return details.get("cached_tokens") if isinstance(details, dict) else None


def differs(a: str, b: str) -> str:
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return f"first difference at character {i}: {a[i:i + 40]!r} vs {b[i:i + 40]!r}"


def cache(env: Env, sec) -> list[Cell]:
    point = f"prefix={sec.prefix_tokens}"
    rules = ("hit", "ttft_ratio", "same_output") + (("evict_same_output",) if sec.evict_prefixes else ())
    try:
        prefix = env.prompts.exact(sec.prefix_tokens, env.nonce("cache"))
        a, b = (env.prompts.suffix(env.nonce(f"cache-{x}"), SUFFIX_TOKENS) for x in "ab")
        cells = _cache_cells(env, sec, point, prefix, a, b)
    except PromptError as e:
        return [Cell("cache", point, rule, "skip", reason=str(e)) for rule in rules]
    except RequestError as e:
        return [Cell("cache", point, rule, "fail", reason=str(e)) for rule in rules]
    if sec.evict_prefixes:
        cells.append(_evict_cell(env, sec, point, prefix, a, cells[-1].evidence.get("cold_text")))
    return cells


def _cache_cells(env: Env, sec, point: str, prefix, a, b) -> list[Cell]:
    cold = env.stream(prefix + a, CACHE_TOKENS)
    m1 = _metrics(env)
    hit = env.stream(prefix + b, CACHE_TOKENS)
    m2 = _metrics(env)
    again = env.stream(prefix + a, CACHE_TOKENS)
    cached, counter = _cached(hit), delta(m1, m2, "prefix_hits")
    evidence = {"cached_tokens": cached, "prefix_hit_counter_delta": counter, "cold_cached_tokens": _cached(cold)}
    if cached is None and counter is None:
        hit_cell = Cell("cache", point, "hit", "skip", reason="the server reports neither "
                        "usage.prompt_tokens_details.cached_tokens nor a prefix-hit counter", evidence=evidence)
    else:
        ok = (cached or 0) > 0 or (counter or 0) > 0
        hit_cell = Cell("cache", point, "hit", "pass" if ok else "fail", cached if cached is not None else counter,
                        "> 0", "" if ok else "the same prefix again was not served from the cache", evidence)
    ttft = {"cold_ttft_ms": (cold.ttft or 0) * 1e3, "hit_ttft_ms": (hit.ttft or 0) * 1e3}
    if _cached(cold):
        ttft_cell = Cell("cache", point, "ttft_ratio", "skip", reason=f"the cold request already hit the cache "
                         f"({_cached(cold)} tokens), so it is not a cold baseline", evidence=ttft)
    elif not cold.ttft or hit.ttft is None:
        ttft_cell = Cell("cache", point, "ttft_ratio", "fail", reason="a request returned no token", evidence=ttft)
    else:
        ttft_cell = at_most("cache", point, "ttft_ratio", hit.ttft / cold.ttft, sec.max_hit_ttft_ratio,
                            evidence=ttft)
    same = again.text == cold.text and bool(cold.text)
    output = Cell("cache", point, "same_output", "pass" if same else "fail", bar="identical text",
                  reason="" if same else f"the repeat after a hit differs: {differs(cold.text, again.text)}",
                  evidence={"cold_text": cold.text, "repeat_text": again.text, "repeat_cached": _cached(again)})
    return [hit_cell, ttft_cell, output]


def _metrics(env: Env) -> dict | None:
    if env.metrics is None or not env.metrics.has("prefix_hits"):
        return None
    try:
        return env.metrics.read()
    except RequestError:
        return None


def _evict_cell(env: Env, sec, point: str, prefix, a, cold_text: str) -> Cell:
    """evict_prefixes distinct prefixes, then the first prompt again: still the cold output."""
    try:
        for i in range(sec.evict_prefixes):
            env.stream(env.prompts.exact(sec.prefix_tokens, env.nonce(f"evict{i}")) + a, 1)
        later = env.stream(prefix + a, CACHE_TOKENS)
    except (RequestError, PromptError) as e:
        return Cell("cache", point, "evict_same_output", "fail", reason=str(e))
    same = later.text == cold_text
    return Cell("cache", point, "evict_same_output", "pass" if same else "fail", bar="identical text",
                reason="" if same else f"after {sec.evict_prefixes} other prefixes the output differs: "
                                       f"{differs(cold_text, later.text)}",
                evidence={"evict_prefixes": sec.evict_prefixes, "text": later.text, "cached": _cached(later)})


def first_choice(resp: dict) -> tuple[str, list]:
    choice = (resp.get("choices") or [{}])[0]
    return choice.get("text") or "", token_logprobs(choice.get("logprobs"))


def invariance(env: Env, sec) -> list[Cell]:
    """At each prompt length, one prompt alone, then inside a batch of each contract size (the same distinct
    prompts, the first n of them). Without prompt_tokens: one short prompt, points batch=N; with it, batch=N,prompt=L
    (batch variance grows with context)."""
    if sec.prompt_tokens is None:
        return _invariance_at(env, sec, SHORT_PROMPT, "")
    return [cell for length in sec.prompt_tokens for cell in _invariance_at(env, sec, length, f",prompt={length}")]


def _invariance_at(env: Env, sec, length: int, suffix: str) -> list[Cell]:
    rules, sizes, limit = ("tokens", "logprob_delta"), [], env.facts.max_model_len
    for b in sec.batch:
        try:
            if limit is not None and length + sec.tokens > limit:
                raise NoSample("skip", f"{length} prompt + {sec.tokens} new tokens exceed the server's max model "
                                       f"length {limit}")
            sizes.append((f"batch={b}{suffix}", concurrency(b, env.facts), None))
        except NoSample as e:
            sizes.append((f"batch={b}{suffix}", 0, e))
    largest = max(n for _, n, _ in sizes) or 2
    prompts = [env.prompts.distinct(i, largest, length) for i in range(largest)]
    try:
        alone = [env.complete(p, sec.tokens, logprobs=2) for p in prompts]
    except RequestError as e:
        return [Cell("invariance", point, r, "fail", reason=f"alone: {e}") for point, _, _ in sizes for r in rules]
    cells = []
    for point, n, skipped in sizes:
        if skipped:
            cells += [Cell("invariance", point, r, skipped.status, reason=skipped.reason) for r in rules]
            continue
        results = parallel([lambda p=p: env.complete(p, sec.tokens, logprobs=2) for p in prompts[:n]])
        error = first_error(results)
        if error:
            cells += [Cell("invariance", point, r, "fail", reason=f"in the batch: {error}") for r in rules]
            continue
        cells += worst_of("invariance", point, [same_greedy("invariance", point, sec, solo, r, "batch")
                                                for solo, r in zip(alone, results)])
    return cells


def worst_of(check: str, point: str, per_request: list[list[Cell]]) -> list[Cell]:
    """One tokens and one logprob_delta cell for a batch from every request's own pair: a request that fails fails
    the cell (the first such named), else a skip stands, else a pass; logprob_delta's value is the worst request's.
    Every request is compared: on 2026-11-19 the first request of a batch of 32 matched alone where the fourth
    diverged (radiance 2.1.0, 27B)."""
    out = []
    for k, rule in enumerate(("tokens", "logprob_delta")):
        group = [cells[k] for cells in per_request]
        values = [c.value for c in group if isinstance(c.value, float)]
        bad = next(((i, c) for i, c in enumerate(group) if c.status == "fail"), None)
        pick = bad[1] if bad else next((c for c in group if c.status != "pass"), group[0])
        worst = max(values) if values else pick.value
        reason = f"request {bad[0] + 1} of {len(group)}: {bad[1].reason}" if bad else pick.reason
        evidence = {"requests": len(group), "failed": [i + 1 for i, c in enumerate(group) if c.status == "fail"],
                    "per_request": [c.evidence for c in group]}
        out.append(Cell(check, point, rule, pick.status, worst, pick.bar, reason, evidence))
    return out


def same_greedy(check: str, point: str, bars, alone: dict, other: dict, label: str) -> list[Cell]:
    """Cells tokens and logprob_delta: one prompt's greedy output alone vs beside others (invariance, preemption),
    by the tie-aware rule (_judge_invariance), or by exact text when the server returns no logprobs."""
    (a_text, a_lp), (o_text, o_lp) = first_choice(alone), first_choice(other)
    if not a_lp or not o_lp:
        same = a_text == o_text
        return [Cell(check, point, "tokens", "pass" if same else "fail", bar="identical (no logprobs)",
                     reason="" if same else f"no logprobs to explain it: {differs(a_text, o_text)}"),
                Cell(check, point, "logprob_delta", "skip", reason="the server returned no logprobs")]
    return _judge_invariance(point, bars, a_lp, o_lp, check, label)


def preemption(env: Env, sec) -> list[Cell]:
    """Each request alone, then all at once on a server whose KV cannot hold them together: every request's output
    equals its solo output by the invariance rule (with preemption's own bars: plain batch variance at long context
    must not fail it before any recompute happens), and the preemption counter moved."""
    points, rules = [f"request={i + 1}" for i in range(sec.requests)], ("tokens", "logprob_delta")
    length, sizing, refused = _preemption_size(env, sec)

    def every(status: str, reason: str) -> list[Cell]:
        return [Cell("preemption", p, r, status, reason=reason, evidence=sizing) for p in points for r in rules] + [
            Cell("preemption", f"requests={sec.requests}", "preempted", status, reason=reason, evidence=sizing)]

    if refused:
        return every(*refused)
    try:
        prompts = [env.prompts.exact(length, env.nonce(f"preempt{i}")) for i in range(sec.requests)]
        alone = [env.complete(p, sec.tokens, logprobs=2) for p in prompts]
    except PromptError as e:
        return every("skip", str(e))
    except RequestError as e:
        return every("fail", f"alone: {e}")
    before = _read(env)
    together = parallel([lambda p=p: env.complete(p, sec.tokens, logprobs=2) for p in prompts])
    after, cells = _read(env), []
    for point, solo, r in zip(points, alone, together):
        if isinstance(r, Exception):
            cells += [Cell("preemption", point, rule, "fail", reason=f"all at once: {r}") for rule in rules]
        else:
            cells += same_greedy("preemption", point, sec, solo, r, "concurrent")
    return cells + [_preempted(sec, length, before, after, sizing)]


def _preemption_size(env: Env, sec) -> tuple[int, dict, tuple | None]:
    """Prompt tokens a request, the sizing evidence, and (status, reason) when the check cannot run here. With the
    server's KV capacity known, prompts are sized so all of them fit at admission and decoding overflows the KV by
    about requests x tokens / 2; a server holding more than max_kv_tokens is not the small-KV variant this is for."""
    capacity, limit = (_read(env) or {}).get("kv_capacity_tokens"), env.facts.max_model_len
    sizing = {"kv_capacity_tokens": capacity, "max_kv_tokens": sec.max_kv_tokens, "requests": sec.requests,
              "tokens": sec.tokens}
    length = sec.prompt_tokens
    if capacity is not None and capacity > sec.max_kv_tokens:
        return length, sizing, ("untested", f"the server holds {capacity:.0f} tokens of KV, more than max_kv_tokens "
                                            f"{sec.max_kv_tokens}: gpu-lab contract runs this check on a small-KV "
                                            "variant (its -kv pass)")
    if capacity is not None:
        length = int((capacity - sec.requests * sec.tokens / 2) // sec.requests)
        length = max(16, length if limit is None else min(length, limit - sec.tokens))
    sizing.update(prompt_tokens=length, sized_from="kv_capacity_tokens" if capacity is not None else "the contract")
    if limit is not None and length + sec.tokens > limit:
        return length, sizing, ("skip", f"{length} prompt + {sec.tokens} new tokens exceed the server's max model "
                                        f"length {limit}")
    return length, sizing, None


def _read(env: Env) -> dict | None:
    try:
        return None if env.metrics is None else env.metrics.read()
    except RequestError:
        return None


def _preempted(sec, length: int, before: dict | None, after: dict | None, sizing: dict) -> Cell:
    """The preemption counter moved while the requests ran together. A run that never preempted exercised no
    recompute: untested, never a pass."""
    point, moved = f"requests={sec.requests}", delta(before, after, "preemptions")
    evidence = {**sizing, "preemptions": moved}
    if moved is None:
        return Cell("preemption", point, "preempted", "untested", bar="> 0", evidence=evidence,
                    reason="no preemption counter to read (metrics map key preemptions, or the server exports none)")
    if moved > 0:
        return Cell("preemption", point, "preempted", "pass", moved, "> 0", evidence=evidence)
    reason = (f"no request was preempted while {sec.requests} requests of {length} + {sec.tokens} tokens ran "
              f"together, so recompute was not exercised: run against a server whose KV holds between "
              f"{sec.requests * length} and {sec.requests * (length + sec.tokens)} tokens")
    return Cell("preemption", point, "preempted", "untested", moved, "> 0", reason, evidence)


def _gap(top: list) -> float | None:
    return top[0][1] - top[1][1] if len(top) >= 2 else None


def _judge_invariance(point: str, sec, solo: list, batch: list, check: str = "invariance",
                      label: str = "batch") -> list[Cell]:
    """Equal tokens pass; else only a divergence where both runs' top two are within tie_nats, with chosen-token
    logprobs within max_logprob_delta over the common prefix. `batch` is the other run, named `label`."""
    n = min(len(solo), len(batch))
    diverge = next((i for i in range(n) if solo[i][0] != batch[i][0]), None)
    if diverge is None and len(solo) != len(batch):
        diverge = n
    common = n if diverge is None else diverge
    deltas = [abs(solo[i][1] - batch[i][1]) for i in range(common)
              if solo[i][1] is not None and batch[i][1] is not None]
    evidence = {"tokens": n, "diverged_at": diverge}
    if diverge is None:
        tokens = Cell(check, point, "tokens", "pass", bar="identical greedy tokens", evidence=evidence)
    else:
        gaps = [_gap(solo[diverge][2]) if diverge < len(solo) else None,
                _gap(batch[diverge][2]) if diverge < len(batch) else None]
        tie = all(g is not None and g <= sec.tie_nats for g in gaps)
        evidence.update(top2_gap_alone=gaps[0], top2_gap_batch=gaps[1],
                        alone=solo[diverge][0] if diverge < len(solo) else None,
                        batch=batch[diverge][0] if diverge < len(batch) else None)
        shown = ["none" if g is None else f"{g:.3f}" for g in gaps]
        reason = "" if tie else (f"greedy output diverged at token {diverge} where the top two candidates are "
                                 f"{shown[0]} (alone) and {shown[1]} ({label}) nats apart, more than {sec.tie_nats}")
        tokens = Cell(check, point, "tokens", "pass" if tie else "fail", bar=f"tie <= {sec.tie_nats}",
                      reason=reason, evidence=evidence)
    worst = max(deltas) if deltas else None
    delta = at_most(check, point, "logprob_delta", worst, sec.max_logprob_delta,
                    missing="no chosen-token logprobs over the common prefix", evidence={"compared": len(deltas)})
    return [tokens, delta]


def determinism(env: Env, sec) -> list[Cell]:
    prompt = env.prompts.distinct(0, 1, SHORT_PROMPT)
    cells = [_repeats(env, f"repeats={sec.repeats}", "greedy_identical", prompt, sec.tokens, sec.repeats, {})]
    if "seed" in env.features:
        cells.append(_repeats(env, "seed", "seeded_identical", prompt, sec.tokens, 2,
                              {"temperature": TEMPERATURE, "seed": SEED}))
    return cells


def _repeats(env: Env, point: str, rule: str, prompt: str, tokens: int, times: int, extra: dict) -> Cell:
    try:
        texts = [first_choice(env.complete(prompt, tokens, **extra))[0] for _ in range(times)]
    except RequestError as e:
        return Cell("determinism", point, rule, "fail", reason=str(e))
    odd = next((t for t in texts if t != texts[0]), None)
    if odd is None and texts[0]:
        return Cell("determinism", point, rule, "pass", bar="identical text", evidence={"text": texts[0]})
    reason = "empty output" if odd is None else f"{times} identical requests: {differs(texts[0], odd)}"
    return Cell("determinism", point, rule, "fail", bar="identical text", reason=reason, evidence={"texts": texts})


def cancel(env: Env, sec) -> list[Cell]:
    if env.metrics is None or not (env.metrics.has("running") and env.metrics.has("waiting")):
        return [Cell("cancel", "rounds", "settle", "skip", reason="the metrics map names no running/waiting gauges")]
    limit = env.facts.max_model_len
    budget = 2048 if limit is None else max(16, min(2048, limit - 2 * SHORT_PROMPT))
    prompts = [env.prompts.distinct(i, sec.streams, SHORT_PROMPT) for i in range(sec.streams)]
    cells, kv = [], []
    for r in range(1, sec.rounds + 1):
        results = parallel([lambda p=p: env.stream(p, budget, close_after=CANCEL_AFTER) for p in prompts])
        error = first_error(results)
        took, seen = settle(env, sec.settle_s)
        point = f"round={r}"
        if error:
            cells.append(Cell("cancel", point, "settle", "fail", reason=error))
        elif took is None:
            cells.append(Cell("cancel", point, "settle", "fail", bar=f"<= {sec.settle_s} s", evidence=seen,
                              reason=f"running/waiting did not reach 0 within {sec.settle_s} s after "
                                     f"{sec.streams} streams were dropped: {seen}"))
        else:
            cells.append(Cell("cancel", point, "settle", "pass", took, f"<= {sec.settle_s} s", evidence=seen))
        kv.append(seen.get("kv_usage"))
        env.log(f"cancel {point}: settled in {took:.2f} s" if took is not None else f"cancel {point}: not settled")
    cells.append(_kv_cell(sec, kv))
    cells.append(_alive_cell(env, prompts[0]))
    return cells


def settle(env: Env, settle_s: float) -> tuple[float | None, dict]:
    """Seconds until the server's running and waiting gauges both read 0 (None past settle_s), and the last read."""
    start, seen = time.monotonic(), {}
    while True:
        try:
            seen = env.metrics.read()
        except RequestError as e:
            seen = {"error": str(e)}
        if seen.get("running") == 0 and seen.get("waiting") == 0:
            return time.monotonic() - start, seen
        if seen.get("running") is None and "error" not in seen:
            return None, {**seen, "error": "the server exports no running gauge under the mapped name"}
        if time.monotonic() - start > settle_s:
            return None, seen
        time.sleep(POLL_S)


def _kv_cell(sec, kv: list) -> Cell:
    point = f"rounds={sec.rounds}"
    if any(v is None for v in kv):
        return Cell("cancel", point, "kv_growth", "skip", reason="no KV usage gauge under the mapped name",
                    evidence={"kv_usage": kv})
    growth = kv[-1] - kv[0]
    return at_most("cancel", point, "kv_growth", growth, 0.0, evidence={"kv_usage": kv})


def _alive_cell(env: Env, prompt: str) -> Cell:
    try:
        text = first_choice(env.complete(prompt, 4))[0]
    except RequestError as e:
        return Cell("cancel", "after", "alive", "fail", reason=f"the server stopped answering: {e}")
    return Cell("cancel", "after", "alive", "pass" if text else "fail", reason="" if text else "an empty answer")
