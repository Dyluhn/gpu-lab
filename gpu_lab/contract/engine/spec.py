"""The contract file (contract/README.md, "The contract file") into frozen dataclasses.

A key this module does not know, a missing key in a present section, or a value of the wrong type is refused with
its path (engine.decode.cliff_points), because a misspelled bar must not silently become no bar. A section absent
from `engine` is None: the runner reports its cells untested, unless `not_in_tier` lists it (that tier does not ask
for it; another tier's file measures it). `kernel` may be left out (an engine-only tier)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml

SCHEMA = 1
TIERS = ("fast", "full", "soak")
FEATURES = ("completions", "chat", "max_tokens", "stop", "n", "logprobs", "chat_logprobs", "seed", "stream",
            "stream_usage", "utf8", "json_schema", "tools")
CHECKS = ("features", "determinism", "invariance", "preemption", "cache", "decode", "spec", "context", "prefill",
          "cancel", "soak")
OPTIONAL_CHECKS = ("spec",)  # absent = not asked for, rather than untested


class SpecError(ValueError):
    """The contract file is not one this runner can read exactly."""


@dataclass(frozen=True)
class Graph:
    min_fraction: float      # of a window's decode steps that ran a recorded device graph (replayed or recording)
    max_recorded: float      # of them that recorded (or first saw) it: a graph recorded every step replays nothing


@dataclass(frozen=True)
class Decode:
    concurrency: tuple       # ints and "max" (the server's max-num-seqs)
    prompt_tokens: int
    tokens: int
    warm_tokens: int
    min_efficiency: float
    cliff_points: float
    throughput_drop: float
    p99_over_p50: float
    graph: Graph


@dataclass(frozen=True)
class Spec:
    concurrency: tuple
    min_efficiency: float
    cliff_points: float
    throughput_drop: float


@dataclass(frozen=True)
class Context:
    lengths: tuple           # ints and "max" (the server's max model length)
    model_edges: bool
    tokens: int
    min_efficiency: float
    cliff_points: float


@dataclass(frozen=True)
class BesideDecode:
    decoders: int
    prompt_tokens: int
    max_itl_ratio: float


@dataclass(frozen=True)
class Prefill:
    lengths: tuple
    min_efficiency: float
    cliff_points: float
    beside_decode: BesideDecode | None


@dataclass(frozen=True)
class Cache:
    prefix_tokens: int
    max_hit_ttft_ratio: float
    evict_prefixes: int


@dataclass(frozen=True)
class Invariance:
    batch: tuple             # batch sizes >= 2 and "max"; a single int is read as a list of one
    tokens: int
    tie_nats: float
    max_logprob_delta: float
    prompt_tokens: tuple | None   # prompt lengths; None: one short prompt (checks_correct.SHORT_PROMPT)


@dataclass(frozen=True)
class Preemption:
    requests: int
    prompt_tokens: int       # a request's prompt when the server does not say its KV capacity
    tokens: int
    tie_nats: float
    max_logprob_delta: float
    max_kv_tokens: int       # a server holding more KV is not the small-KV variant: its cells are untested


@dataclass(frozen=True)
class Determinism:
    repeats: int
    tokens: int


@dataclass(frozen=True)
class Cancel:
    streams: int
    rounds: int
    settle_s: float


@dataclass(frozen=True)
class Soak:
    duration_s: float
    concurrency: int
    prompt_tokens: tuple     # each >= 16: a request's own 8-token suffix follows a prefix (checks_soak.py)
    tokens: tuple
    windows: int
    max_throughput_drift: float
    max_itl_drift: float
    max_kv_growth: float
    settle_s: float


@dataclass(frozen=True)
class Engine:
    features: tuple | None
    determinism: Determinism | None
    invariance: Invariance | None
    preemption: Preemption | None
    cache: Cache | None
    decode: Decode | None
    spec: Spec | None
    context: Context | None
    prefill: Prefill | None
    cancel: Cancel | None
    soak: Soak | None


@dataclass(frozen=True)
class Kernel:
    m_points: tuple
    spec_concurrency: tuple
    min_efficiency: float
    bench_flush_mib: int


@dataclass(frozen=True)
class Contract:
    name: str
    tier: str
    engine: Engine
    kernel: Kernel | None    # None: an engine-only tier (soak.yaml); the kernel layer refuses it
    not_in_tier: tuple = ()  # checks this tier does not ask for (another tier's file measures them)
    sha256: str = ""
    path: str = ""


class _Optional:
    """A key that may be left out (its value is then None)."""

    def __init__(self, check):
        self.check = check


def _int(minimum: int):
    def check(value, path):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise SpecError(f"{path}: expected an integer >= {minimum}, got {value!r}")
        return value
    return check


def _number(value, path):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise SpecError(f"{path}: expected a number >= 0, got {value!r}")
    return float(value)


def _positive(value, path):
    if _number(value, path) <= 0:
        raise SpecError(f"{path}: expected a number > 0, got {value!r}")
    return float(value)


def _efficiency(value, path):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise SpecError(f"{path}: expected a number in (0, 1], got {value!r}")
    return float(value)


def _bool(value, path):
    if not isinstance(value, bool):
        raise SpecError(f"{path}: expected true or false, got {value!r}")
    return value


def _text(choices: tuple[str, ...] | None = None):
    def check(value, path):
        if not isinstance(value, str) or not value or (choices and value not in choices):
            wanted = f"one of {', '.join(choices)}" if choices else "a non-empty string"
            raise SpecError(f"{path}: expected {wanted}, got {value!r}")
        return value
    return check


def _points(allow_max: bool, minimum: int = 1):
    def check(value, path):
        if not isinstance(value, list) or not value:
            raise SpecError(f"{path}: expected a non-empty list, got {value!r}")
        out = []
        for i, item in enumerate(value):
            if allow_max and item == "max":
                out.append("max")
            elif item == "max":
                raise SpecError(f"{path}[{i}]: 'max' is not allowed here")
            else:
                out.append(_int(minimum)(item, f"{path}[{i}]"))
        if len(set(out)) != len(out):
            raise SpecError(f"{path}: a point is listed twice")
        return tuple(out)
    return check


def _batches(value, path):
    """invariance.batch: a list of batch sizes (each >= 2, or max), or one int as before."""
    sizes = _points(True)([value] if isinstance(value, int) and not isinstance(value, bool) else value, path)
    for i, size in enumerate(sizes):
        if size == 1:
            raise SpecError(f"{path}[{i}]: a batch of 1 is the solo run; expected an integer >= 2 or 'max'")
    return sizes


def _features(value, path):
    if not isinstance(value, list) or not value:
        raise SpecError(f"{path}: expected a non-empty list of features, got {value!r}")
    for i, name in enumerate(value):
        if name not in FEATURES:
            raise SpecError(f"{path}[{i}]: unknown feature {name!r} (known: {', '.join(FEATURES)})")
    if len(set(value)) != len(value):
        raise SpecError(f"{path}: a feature is listed twice")
    return tuple(value)


def _checks(value, path):
    if not isinstance(value, list) or not value:
        raise SpecError(f"{path}: expected a non-empty list of checks, got {value!r}")
    for i, name in enumerate(value):
        if name not in CHECKS:
            raise SpecError(f"{path}[{i}]: unknown check {name!r} (known: {', '.join(CHECKS)})")
    if len(set(value)) != len(value):
        raise SpecError(f"{path}: a check is listed twice")
    return tuple(value)


def _section(cls, kinds: dict):
    def check(value, path):
        if not isinstance(value, dict):
            raise SpecError(f"{path}: expected a mapping, got {value!r}")
        for key in value:
            if key not in kinds:
                raise SpecError(f"{path}.{key}: unknown key (known: {', '.join(kinds)})")
        values = {}
        for key, kind in kinds.items():
            optional = isinstance(kind, _Optional)
            if key not in value:
                if not optional:
                    raise SpecError(f"{path}.{key}: missing")
                values[key] = None
                continue
            values[key] = (kind.check if optional else kind)(value[key], f"{path}.{key}")
        return cls(**values)
    return check


_DECODE = _section(Decode, {
    "concurrency": _points(True), "prompt_tokens": _int(1), "tokens": _int(1), "warm_tokens": _int(0),
    "min_efficiency": _number, "cliff_points": _number, "throughput_drop": _number, "p99_over_p50": _number,
    "graph": _section(Graph, {"min_fraction": _number, "max_recorded": _number})})
_ENGINE = _section(Engine, {
    "decode": _Optional(_DECODE),
    "spec": _Optional(_section(Spec, {"concurrency": _points(True), "min_efficiency": _number,
                                      "cliff_points": _number, "throughput_drop": _number})),
    "context": _Optional(_section(Context, {
        "lengths": _points(True), "model_edges": _bool, "tokens": _int(1), "min_efficiency": _number,
        "cliff_points": _number})),
    "prefill": _Optional(_section(Prefill, {
        "lengths": _points(False), "min_efficiency": _number, "cliff_points": _number,
        "beside_decode": _Optional(_section(BesideDecode, {
            "decoders": _int(1), "prompt_tokens": _int(1), "max_itl_ratio": _number}))})),
    "cache": _Optional(_section(Cache, {
        "prefix_tokens": _int(1), "max_hit_ttft_ratio": _number, "evict_prefixes": _int(0)})),
    "invariance": _Optional(_section(Invariance, {
        "batch": _batches, "tokens": _int(1), "tie_nats": _number, "max_logprob_delta": _number,
        "prompt_tokens": _Optional(_points(False))})),
    "preemption": _Optional(_section(Preemption, {
        "requests": _int(2), "prompt_tokens": _int(1), "tokens": _int(1), "tie_nats": _number,
        "max_logprob_delta": _number, "max_kv_tokens": _int(1)})),
    "determinism": _Optional(_section(Determinism, {"repeats": _int(2), "tokens": _int(1)})),
    "features": _Optional(_features),
    "cancel": _Optional(_section(Cancel, {"streams": _int(1), "rounds": _int(1), "settle_s": _number})),
    "soak": _Optional(_section(Soak, {
        "duration_s": _positive, "concurrency": _int(1), "prompt_tokens": _points(False, 16),
        "tokens": _points(False), "windows": _int(2), "max_throughput_drift": _number, "max_itl_drift": _number,
        "max_kv_growth": _number, "settle_s": _number})),
})
_KERNEL = _section(Kernel, {"m_points": _points(False), "spec_concurrency": _points(False),
                           "min_efficiency": _efficiency, "bench_flush_mib": _int(1)})
_TOP = {"contract": None, "name": _text(), "tier": _text(TIERS), "engine": _ENGINE, "kernel": _Optional(_KERNEL),
        "not_in_tier": _Optional(_checks)}


def parse(raw, sha256: str = "", path: str = "") -> Contract:
    if not isinstance(raw, dict):
        raise SpecError(f"{path or 'contract'}: expected a mapping at the top level")
    version = raw.get("contract")
    if isinstance(version, bool) or version != SCHEMA:
        raise SpecError(f"contract: schema version {version!r} is not supported; this runner reads contract: {SCHEMA}")
    for key in raw:
        if key not in _TOP:
            raise SpecError(f"{key}: unknown key (known: {', '.join(_TOP)})")
    for key, kind in _TOP.items():
        if key not in raw and not isinstance(kind, _Optional):
            raise SpecError(f"{key}: missing")
    engine = _ENGINE(raw["engine"], "engine")
    if engine.decode and engine.decode.warm_tokens + 2 > engine.decode.tokens:
        raise SpecError("engine.decode.warm_tokens: must leave at least 2 tokens of window below tokens")
    elsewhere = _checks(raw["not_in_tier"], "not_in_tier") if "not_in_tier" in raw else ()
    for name in elsewhere:
        if getattr(engine, name) is not None:
            raise SpecError(f"not_in_tier: {name} has a section in engine; a check is in this tier or not")
    return Contract(name=_text()(raw["name"], "name"), tier=_text(TIERS)(raw["tier"], "tier"), engine=engine,
                    kernel=_KERNEL(raw["kernel"], "kernel") if "kernel" in raw else None, not_in_tier=elsewhere,
                    sha256=sha256, path=path)


def load(path: str | Path) -> Contract:
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise SpecError(f"{path}: cannot read the contract ({e.strerror})") from None
    try:
        raw = yaml.safe_load(data)
    except yaml.YAMLError as e:
        raise SpecError(f"{path}: not YAML: {e}") from None
    return parse(raw, hashlib.sha256(data).hexdigest(), str(path))
