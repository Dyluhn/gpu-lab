"""The fake server's toy model and engine: deterministic tokens, a block prefix cache, timed steps and one switch
per failure the contract exists to catch (fake_server.py serves it over HTTP).

Tokens are whitespace words; a token-id prompt maps id i to VOCAB[i % len(VOCAB)]. The next token is a hash of a
salt and the last four tokens, and its made-up logprobs put the top two candidates 0.6 nats apart. A prompt that
mentions Japanese draws from multibyte words. One engine thread runs steps like a batching server: each step
prefills up to `chunk` tokens of each new request and decodes one token (spec_depth + 1 with spec decoding) of
each running one (with a prefill_budget, at most that many prefill tokens a step across new requests, in arrival
order, so concurrent requests start decoding staggered), and sleeps base_ms + row_ms x decode rows +
prefill_token_ms x prefill tokens. Its KV holds kv_blocks blocks of BLOCK tokens: a request waits for room,
and past it the newest running request is preempted and recomputed."""
from __future__ import annotations

import hashlib
import math
import queue
import random
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass

VOCAB = (
    "river", "stone", "light", "north", "garden", "silver", "window", "market", "harbor", "lantern", "forest",
    "valley", "copper", "meadow", "signal", "engine", "paper", "violet", "bridge", "candle", "orbit", "thunder",
    "pepper", "marble", "falcon", "island", "ladder", "mirror", "saddle", "tunnel", "velvet", "winter", "anchor",
    "basket", "cobalt", "desert", "ember", "feather", "glacier", "hollow",
)
JAPANESE = ("こんにちは", "世界", "日本語", "東京", "ありがとう", "猫", "犬", "桜", "山", "川", "空", "海", "朝", "駅",
            "天気")
BLOCK = 16
STALL_EVERY, STALL_MS = 10, 60.0
SLOWDOWN_MS_PER_S = 4.0     # slowdown: every step this much slower per second the engine has run
CACHE_FILL_S = 1.0          # kv_cache_fill: finished requests' blocks stay counted as used for this long, then no more
EXTRA_MAX_TOKENS = 5        # ignore_max_tokens generates this many more
LINK_BYTES_A_ROW = 4096     # a decode row's card-to-card bytes, counted as a tensor-parallel engine's all-reduce
FLAGS = frozenset({
    "cache_off", "cache_wrong", "evict_wrong", "batch_variant", "stall", "ignore_stop", "ignore_max_tokens", "n_one",
    "no_logprobs", "bad_utf8", "no_usage", "chat_404", "seed_ignored", "nondeterministic", "leak_on_cancel",
    "kv_leak", "no_json_schema", "no_tools", "itl_beside_prefill", "no_token_ids", "no_ignore_eos",
    "stream_drop", "empty_text", "preempt_wrong", "no_preempt", "no_graph_counter", "stuck_request", "kv_leak_done",
    "slowdown", "kv_cache_fill", "graph_rerecord", "batch_variant_not_first",
})
VALUED = frozenset({"slow_at", "prefill_slow_at", "slow_from_depth", "batch_variant_from", "graph_fallback_at",
                    "error_every", "batch_variant_past"})


def parse_faults(names) -> dict:
    """["cache_off", "slow_at=4"] -> {"cache_off": True, "slow_at": 4}; an unknown switch is refused."""
    out = {}
    for name in names:
        key, eq, value = name.partition("=")
        if key in VALUED and value.isdigit():
            out[key] = int(value)
        elif key in FLAGS and not eq:
            out[key] = True
        else:
            known = sorted(FLAGS) + [f"{v}=N" for v in sorted(VALUED)]
            raise ValueError(f"unknown fault {name!r} (known: {', '.join(known)})")
    return out


@dataclass(frozen=True)
class Timing:
    base_ms: float = 2.0
    row_ms: float = 0.5
    prefill_token_ms: float = 0.01
    chunk: int = 64
    prefill_budget: int = 0      # prefill tokens a step across all new requests; 0 = each request its chunk

    def decode_ms(self, rows: int) -> float:
        return self.base_ms + self.row_ms * rows

    def prefill_ms(self, length: int) -> float:
        """A lone cold prefill: one step per chunk."""
        return math.ceil(length / self.chunk) * self.base_ms + self.prefill_token_ms * length


def _hash(*parts: str) -> int:
    return int.from_bytes(hashlib.blake2b("\x1f".join(parts).encode(), digest_size=8).digest(), "big")


def candidates(context: list[str], salt: str, vocab: tuple) -> list[tuple[str, float]]:
    """Five distinct next tokens, best first, with logprobs 0.6 nats apart at the top."""
    h = _hash(salt, *context[-4:])
    best = -0.05 - (h >> 40) % 100 / 1000
    return [(vocab[(h + 7 * i) % len(vocab)], best if i == 0 else best - 0.2 - 0.4 * i) for i in range(5)]


def instance(schema: dict):
    """A deterministic value matching a small JSON schema (objects, enums, strings, numbers, booleans, arrays)."""
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "object":
        return {k: instance(v) for k, v in (schema.get("properties") or {}).items()}
    if kind == "array":
        return [instance(schema.get("items") or {})]
    return {"string": "harbor", "integer": 7, "number": 1.5, "boolean": True}.get(kind)


class Seq:
    """One generation: the engine thread fills it, the HTTP thread reads its events."""

    def __init__(self, prompt: list[str], max_tokens: int, temperature: float = 0.0, seed: int | None = None,
                 stop: tuple = (), logprobs: int | None = None):
        self.prompt, self.max_tokens, self.temperature = prompt, max_tokens, temperature
        self.stop, self.logprobs = stop, logprobs
        self.rng = random.Random(seed) if seed is not None else random.Random()
        self.japanese = any("japanese" in word.lower() for word in prompt)
        self.out: list[str] = []
        self.entries: list = []        # (token text, logprob, [(candidate, logprob)])
        self.raw, self.text = "", ""   # all generated text; what is emitted (cut at a stop string)
        self.cut: int | None = None    # where a stop string starts in raw
        self.events: queue.Queue = queue.Queue()
        self.done = threading.Event()
        self.finish: str | None = None
        self.keys: list[str] = []
        self.cached = self.prefilled = 0
        self.salt, self.cancelled = "", False

    def blocks(self) -> int:
        return math.ceil((self.prefilled + len(self.out)) / BLOCK)


def block_keys(tokens: list[str]) -> list[str]:
    """Chained digests: key i covers tokens[:BLOCK * (i + 1)]."""
    keys, h = [], hashlib.blake2b(digest_size=16)
    for i in range(len(tokens) // BLOCK):
        h.update("\x1f".join(tokens[i * BLOCK:(i + 1) * BLOCK]).encode() + b"\x1e")
        keys.append(h.copy().hexdigest())
    return keys


class Engine:
    def __init__(self, faults: dict, timing: Timing, max_model_len: int, max_num_seqs: int, spec_depth: int = 0,
                 cache_blocks: int = 4096, kv_blocks: int = 8192):
        self.faults, self.timing, self.max_model_len = faults, timing, max_model_len
        self.max_num_seqs, self.spec_depth = max_num_seqs, spec_depth
        self.cache_blocks, self.kv_blocks = cache_blocks, kv_blocks
        self.cond = threading.Condition()
        self.waiting: deque[Seq] = deque()
        self.active: list[Seq] = []
        self.leaked: list[Seq] = []
        self.leaked_blocks = 0
        self.cache: OrderedDict[str, bool] = OrderedDict()
        self.evicted: set[str] = set()
        self.counters = dict.fromkeys(("prefix_queries", "prefix_hits", "generation_tokens", "decode_steps",
                                       "draft_tokens", "draft_accepted", "preemptions", "graph_steps",
                                       "graph_recorded", "link_bytes"), 0)
        self.decode_seconds, self.steps, self.born = 0.0, 0, time.monotonic()
        self.rng = random.Random(1)
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="fake-engine", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self.cond:
            self.cond.notify_all()
        self.thread.join(timeout=5)

    def submit(self, seq: Seq) -> None:
        with self.cond:
            self.waiting.append(seq)
            self.cond.notify_all()

    def cancel(self, seq: Seq) -> None:
        with self.cond:
            seq.cancelled = True

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self.cond:
                self._admit()
                self._preempt()
                batch = list(self.active)
                if not batch:
                    self.cond.wait(0.05)
                    continue
            self._step(batch)

    def _admit(self) -> None:
        while self.waiting and len(self.active) < self.max_num_seqs:
            seq = self.waiting[0]
            if not seq.cancelled and not self._room(seq):
                break
            self.waiting.popleft()
            if not seq.cancelled:
                self._lookup(seq)
                self.active.append(seq)

    def _used(self) -> int:
        return sum(s.blocks() for s in self.active + self.leaked) + self.leaked_blocks

    def _room(self, seq: Seq) -> bool:
        """KV blocks for its prompt and what it generated before a preemption (always, on an idle engine)."""
        need = math.ceil((len(seq.prompt) + len(seq.out)) / BLOCK)
        return "no_preempt" in self.faults or not self.active or self._used() + need <= self.kv_blocks

    def _preempt(self) -> None:
        """Past the toy KV capacity the newest running sequence goes back to the queue, to be recomputed from its
        prompt (the toy's next token depends on the text only, so a correct recompute repeats the output)."""
        while "no_preempt" not in self.faults and len(self.active) > 1 and self._used() > self.kv_blocks:
            seq = self.active.pop()
            seq.prefilled = 0
            seq.salt += "|preempted" if "preempt_wrong" in self.faults else ""
            self.waiting.appendleft(seq)
            self.counters["preemptions"] += 1

    def _lookup(self, seq: Seq) -> None:
        seq.keys = block_keys(seq.prompt)
        self.counters["prefix_queries"] += len(seq.prompt)
        if "cache_off" in self.faults:
            return
        hit = 0
        for key in seq.keys[:(len(seq.prompt) - 1) // BLOCK]:   # the last token is always computed
            if key not in self.cache:
                break
            self.cache.move_to_end(key)
            hit += 1
        seq.cached = seq.prefilled = hit * BLOCK
        self.counters["prefix_hits"] += seq.cached
        if seq.cached and "cache_wrong" in self.faults:
            seq.salt += "|hit"
        if "evict_wrong" in self.faults and any(k in self.evicted for k in seq.keys):
            seq.salt += "|evicted"

    def _insert(self, seq: Seq) -> None:
        if "cache_off" in self.faults:
            return
        for key in seq.keys:
            self.cache[key] = True
            self.cache.move_to_end(key)
        while len(self.cache) > self.cache_blocks:
            self.evicted.add(self.cache.popitem(last=False)[0])

    def _step_ms(self, prefill: dict, decode: list[Seq]) -> float:
        t, f = self.timing, self.faults
        ms = t.decode_ms(len(decode) * (self.spec_depth + 1)) + t.prefill_token_ms * sum(prefill.values())
        if decode and f.get("slow_at") == len(decode):
            ms *= 2
        if any(len(s.prompt) == f.get("prefill_slow_at") for s in prefill):
            ms *= 2
        if "slow_from_depth" in f and any(len(s.prompt) >= f["slow_from_depth"] for s in decode):
            ms *= 2
        self.steps += 1
        if "stall" in f and self.steps % STALL_EVERY == 0:
            ms += STALL_MS
        if "slowdown" in f:
            ms += SLOWDOWN_MS_PER_S * (time.monotonic() - self.born)
        return ms

    def _step(self, batch: list[Seq]) -> None:
        prefill = {s: len(s.prompt) - s.prefilled for s in batch if s.prefilled < len(s.prompt) and not s.cancelled}
        if "itl_beside_prefill" not in self.faults:
            prefill = {s: min(n, self.timing.chunk) for s, n in prefill.items()}
        if self.timing.prefill_budget:
            left, budgeted = self.timing.prefill_budget, {}
            for s, n in prefill.items():
                if left > 0:
                    budgeted[s] = min(n, left)
                    left -= budgeted[s]
            prefill = budgeted
        decode = [s for s in batch if s.prefilled >= len(s.prompt) and not s.cancelled]
        ms = self._step_ms(prefill, decode)
        time.sleep(ms / 1e3)
        with self.cond:
            for s, n in prefill.items():
                s.prefilled += n
                if s.prefilled >= len(s.prompt):
                    self._insert(s)
                    self._emit(s, 1, len(decode))
            for s in decode:
                self._emit(s, self.spec_depth + 1, len(decode))
            if decode:
                self.counters["decode_steps"] += 1
                eager, rerecord = self.faults.get("graph_fallback_at") == len(decode), "graph_rerecord" in self.faults
                self.counters["graph_steps"] += not eager and not rerecord
                self.counters["graph_recorded"] += not eager and rerecord
                self.counters["link_bytes"] += LINK_BYTES_A_ROW * len(decode)
                self.decode_seconds += ms / 1e3
                self.counters["draft_tokens"] += self.spec_depth * len(decode)
                self.counters["draft_accepted"] += self.spec_depth * len(decode)
            self._reap()

    def _reap(self) -> None:
        for s in [s for s in self.active if s.finish or s.cancelled]:
            self.active.remove(s)
            if s.cancelled and "leak_on_cancel" in self.faults:
                self.leaked.append(s)
            elif s.cancelled and "kv_leak" in self.faults:
                self.leaked_blocks += s.blocks()
            elif s.finish and "stuck_request" in self.faults and not self.leaked:   # one, still "running"
                self.leaked.append(s)
            elif s.finish and "kv_leak_done" in self.faults:
                self.leaked_blocks += s.blocks()
            elif s.finish and "kv_cache_fill" in self.faults and time.monotonic() - self.born < CACHE_FILL_S:
                self.leaked_blocks += s.blocks()   # a prefix cache counted as used: it fills, then plateaus
            s.done.set()

    def _next(self, s: Seq, rows: int) -> tuple[str, float, list]:
        f = self.faults
        variant = (("batch_variant" in f and rows > 1) or rows >= f.get("batch_variant_from", rows + 1)
                   or (rows > 1 and len(s.prompt) + len(s.out) > f.get("batch_variant_past", math.inf))
                   or ("batch_variant_not_first" in f and rows > 1 and s.prompt[:2] != ["Request", "1"]))
        salt = s.salt + ("|batch" if variant else "")
        cands = candidates((s.prompt[-4:] + s.out)[-4:], salt, JAPANESE if s.japanese else VOCAB)
        if "nondeterministic" in f and self.rng.random() < 0.5:
            pick = self.rng.randrange(1, len(cands))
        elif s.temperature > 0:
            pick = s.rng.choices(range(len(cands)), [math.exp(lp / s.temperature) for _, lp in cands])[0]
        else:
            pick = 0
        token, logprob = cands[pick]
        top = [(" " + t, lp) for t, lp in cands[:s.logprobs or 0]]
        if s.logprobs is not None and pick >= s.logprobs:
            top.append((" " + token, logprob))
        return token, logprob, top

    def _emit(self, s: Seq, count: int, rows: int) -> None:
        new, limit = [], s.max_tokens + (EXTRA_MAX_TOKENS if "ignore_max_tokens" in self.faults else 0)
        for _ in range(count):
            if s.finish:
                break
            token, logprob, top = self._next(s, rows)
            s.out.append(token)
            new.append((" " + token, logprob, top))
            s.raw += " " + token
            hits = [s.raw.find(x) for x in s.stop if x and x in s.raw]
            if hits and "ignore_stop" not in self.faults:
                s.cut, s.finish = min(hits), "stop"
            elif len(s.out) >= limit or len(s.prompt) + len(s.out) >= self.max_model_len:
                s.finish = "length"
        full = s.raw if s.cut is None else s.raw[:s.cut]
        delta, s.text = full[len(s.text):], full
        s.entries.extend(new)
        self.counters["generation_tokens"] += len(new)
        s.events.put((new, delta, s.finish))

    def stats(self) -> dict:
        """radiance's /stats `passes` and `link` blocks, from the same counters: a decode step is one pass, played
        when it replayed its graph, recorded when it recorded it, issued unkeyed (eagerly) otherwise."""
        with self.cond:
            c = dict(self.counters)
        played, recorded = c["graph_steps"], c["graph_recorded"]
        return {"passes": {"played": played, "recorded": recorded, "audited": 0,
                           "issued_unkeyed": c["decode_steps"] - played - recorded, "issued_refused": 0,
                           "issued_first": 0},
                "link": {"world": 2, "ar_bytes": c["link_bytes"]}}

    def metrics_text(self, model: str) -> str:
        with self.cond:
            running, waiting = len(self.active) + len(self.leaked), len(self.waiting)
            used = self._used()
            c, seconds = dict(self.counters), self.decode_seconds
        label = f'{{model_name="{model}"}}'
        lines = [
            ("vllm:num_requests_running", "gauge", running), ("vllm:num_requests_waiting", "gauge", waiting),
            ("vllm:kv_cache_usage_perc", "gauge", min(1.0, used / self.kv_blocks)),
            ("vllm:prefix_cache_queries_total", "counter", c["prefix_queries"]),
            ("vllm:prefix_cache_hits_total", "counter", c["prefix_hits"]),
            ("vllm:generation_tokens_total", "counter", c["generation_tokens"]),
            ("vllm:num_preemptions_total", "counter", c["preemptions"]),
            ("fake:kv_cache_max_tokens", "gauge", self.kv_blocks * BLOCK),
            ("fake:decode_steps_total", "counter", c["decode_steps"]),
            ("fake:decode_step_seconds_total", "counter", seconds),
            ("fake:draft_tokens_total", "counter", c["draft_tokens"]),
            ("fake:draft_accepted_total", "counter", c["draft_accepted"]),
        ]
        if "no_graph_counter" not in self.faults:
            lines += [("fake:graph_steps_total", "counter", c["graph_steps"]),
                      ("fake:graph_recorded_total", "counter", c["graph_recorded"])]
        return "".join(f"# TYPE {name} {kind}\n{name}{label} {value}\n" for name, kind, value in lines)
