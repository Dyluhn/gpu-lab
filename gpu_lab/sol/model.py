"""Speed-of-light floor for one decode or prefill step of any ModelShape on measured ceilings.

Pure functions of (shape, bits per tensor class, ceilings, workload). Every number is per tensor-parallel rank:
ranks run side by side and the step ends when the slowest one does.

Tensor classes: attention (projections, their norms and the layer norms), dense_mlp (MLP weights every token
uses: dense MLPs, shared experts), router (a MoE's gates), experts (routed experts), embedding (looked-up rows),
head (output projection and final norm), hyper_connections (the connections and final mixer of a widened residual
stream), indexer (sparse-attention indexer projections), ple (an n-gram embedding's projections into the stream),
ngram (n-gram table rows, gathered in host memory), kv (attention caches), state (recurrent state of
linear-attention layers). REPLICATED classes are whole on every tensor-parallel rank, and so is their compute.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite

from gpu_lab.modelshape import (GQA, MLA, GatedDeltaNet, Indexer, Layer, ModelShape, MoE, attention_params,
                        connection_params, every_token_mlp_params, expert_params, hyper_params, indexer_params,
                        ple_params, router_params)
from gpu_lab.sol.ceilings import CeilingError, Ceilings, Measured

WEIGHT_CLASSES = ("attention", "dense_mlp", "router", "experts", "embedding", "head", "hyper_connections", "indexer",
                  "ple")  # read from card memory
CLASSES = WEIGHT_CLASSES + ("ngram", "kv", "state")  # ngram rows come from host memory; kv and state are caches
REPLICATED = frozenset({"router", "hyper_connections", "indexer", "ple"})
DEFAULT_BITS = 16
BLOCK_KEY_BYTES = 2        # an indexer's block keys are 16-bit whatever the KV cache's bits
ACTIVATION_BYTES = 2       # hidden activations cross the link as 16-bit values
ALLREDUCES_PER_LAYER = 2   # one after attention, one after the MLP

ASSUMPTIONS = (
    "each weight, cache entry and recurrent state is read once per step; recurrent state is also written back",
    "MoE routing is uniform: N tokens in a step touch E*(1-(1-k/E)^N) distinct experts per MoE layer",
    "memory, compute, link, host transfer and dispatch overlap perfectly, so the floor is the largest",
    "tensor parallel splits weights, heads and FLOPs evenly, except that router, hyper_connections, indexer and "
    "ple weights and their FLOPs, indexer block keys, an MLA latent cache and gathered n-gram rows are whole on "
    "every rank, and KV heads fewer than ranks are replicated",
    f"collectives: {ALLREDUCES_PER_LAYER} ring allreduces of 16-bit hidden activations per layer; a vocab-parallel "
    "embedding's own allreduce (radiance 2.1.0 has one: 129 a step on a 64-layer model) is left out, so the link "
    "floor stays a lower bound for an engine that replicates the embedding",
    "MLA attention runs in the weight-absorbed form over the latent cache",
    "linear attention costs 6*k_head_dim*v_head_dim FLOPs per value head per token",
    "an indexed attention layer reads the keys its last query keeps (exact at decode; a lower bound for a "
    "prefill chunk, whose queries keep different blocks), and each query scores every complete block at "
    "2*heads*head_dim FLOPs",
    "n-gram rows are gathered in host memory and cross to every rank once per token, overlapped with the rest",
    "logits only for each sequence's last token",
    "MTP layers are not part of the step",
)
LAST_TOKEN_LOGITS = "logits only for each sequence's last token"
SPEC_VERIFY = ("speculative verify: each sequence checks spec_depth drafted tokens plus one, so the step multiplies "
               "(spec_depth + 1) x batch rows and computes logits for every one of them; drafting (an MTP head or a "
               "draft model) is not part of the step")


class WorkloadError(ValueError):
    """The workload or bits make no sense for a step."""


@dataclass(frozen=True)
class Workload:
    phase: str                     # "decode" or "prefill"
    batch: int                     # sequences in the step
    context: int                   # tokens the last query of each sequence sees, this step's included
    compute_dtype: str             # which matrix_tflops ceiling applies
    chunk: int = 1                 # new tokens per sequence this step; decode is 1
    tp: int = 1
    dispatches: int | None = None  # kernel dispatches in the step, for the dispatch floor
    graph: bool = False            # those dispatches are replayed from a graph
    step_ms: float | None = None   # a measured step to compare the floor with
    spec_depth: int = 0            # decode with speculative verify: drafted tokens per sequence, chunk = depth + 1


def workload_from_options(options: dict) -> Workload:
    """Apply the same defaults to a CLI request and a project preflight."""
    chunk, depth = options.get("chunk"), options.get("spec_depth", 0)
    if chunk is None:
        chunk = options["context"] if options["phase"] == "prefill" else 1 + max(depth, 0)
    return Workload(phase=options["phase"], batch=options["batch"], context=options["context"],
                    compute_dtype=options["compute_dtype"], chunk=chunk, tp=options.get("tp", 1),
                    dispatches=options.get("dispatches"), graph=options.get("graph", False),
                    step_ms=options.get("step_ms"), spec_depth=depth)


@dataclass(frozen=True)
class Floors:
    weight_bytes: dict[str, float]  # per tensor class read from card memory
    cache_bytes: dict[str, float]   # per attention kind: full, sliding, mla, linear, and indexer block_keys
    link_bytes: float
    host_bytes: float               # gathered from host memory into the card
    matmul_flops: float
    attention_flops: float
    indexer_flops: float            # indexer scoring of the key history
    distinct_experts: float | None  # expected per MoE layer
    weights_ms: float
    cache_ms: float
    memory_ms: float
    matmul_ms: float
    attention_ms: float
    indexer_ms: float
    compute_ms: float
    link_ms: float
    host_ms: float
    dispatch_ms: float | None
    floor_ms: float
    bound: str                      # memory, compute, link, host or dispatch
    floor_over_measured: float | None
    ceilings: dict[str, Measured]   # the ones this result used
    assumptions: tuple[str, ...]


def check_workload(w: Workload) -> None:
    if w.phase not in ("decode", "prefill"):
        raise WorkloadError(f"phase {w.phase!r}: expected decode or prefill")
    for name in ("batch", "context", "chunk", "tp"):
        if getattr(w, name) < 1:
            raise WorkloadError(f"{name} {getattr(w, name)} must be at least 1")
    if w.spec_depth < 0:
        raise WorkloadError(f"spec_depth {w.spec_depth} must not be negative")
    if w.spec_depth and w.phase != "decode":
        raise WorkloadError("spec_depth is a decode step's speculative verify; a prefill chunk has no drafts")
    if w.phase == "decode" and w.chunk != 1 + w.spec_depth:
        if not w.spec_depth:
            raise WorkloadError(f"decode takes one new token per sequence, not chunk {w.chunk}")
        raise WorkloadError(f"a speculative decode step verifies spec_depth + 1 = {w.spec_depth + 1} tokens per "
                            f"sequence, not chunk {w.chunk}")
    if w.chunk > w.context:
        raise WorkloadError(f"chunk {w.chunk} exceeds context {w.context}; context counts the chunk")
    if w.dispatches is not None and w.dispatches < 0:
        raise WorkloadError(f"dispatches {w.dispatches} must not be negative")
    if w.step_ms is not None and (not isfinite(w.step_ms) or w.step_ms <= 0):
        raise WorkloadError(f"step_ms {w.step_ms} must be positive")


def bits_per_class(given: dict[str, float]) -> dict[str, float]:
    """Every class's bits per element, DEFAULT_BITS where not given. Bits may be fractional (a mixed-precision
    average, e.g. experts=3.15); they must be finite and positive."""
    unknown = sorted(set(given) - set(CLASSES))
    if unknown:
        raise WorkloadError(f"unknown tensor class {unknown[0]!r} (known: {', '.join(CLASSES)})")
    for name, bits in given.items():
        if isinstance(bits, bool) or not isinstance(bits, (int, float)) or not isfinite(bits) or not bits > 0:
            raise WorkloadError(f"bits for {name} must be a finite positive number, not {bits!r}")
    return {name: float(given.get(name, DEFAULT_BITS)) for name in CLASSES}


def distinct_experts(n_experts: int, top_k: int, tokens: int) -> float:
    return n_experts * (1 - (1 - top_k / n_experts) ** tokens)


def _every_token_params(layer: Layer, hidden: int) -> dict[str, int]:
    """The layer's weights that every token of the step multiplies by, per tensor class; routed experts apart."""
    router = router_params(layer.mlp, hidden)
    return {"attention": attention_params(layer.attention, hidden) + layer.n_norms * hidden,
            "dense_mlp": every_token_mlp_params(layer.mlp, hidden) - router, "router": router,
            "hyper_connections": hyper_params(layer, hidden), "indexer": indexer_params(layer.indexer, hidden),
            "ple": ple_params(layer.ngram, hidden)}


def _final_mixer_params(shape: ModelShape) -> int:
    return 0 if shape.head_mixer is None else connection_params(shape.head_mixer, shape.hidden_size, inject=False)


def weight_bytes(shape: ModelShape, bits: dict[str, float], w: Workload) -> dict[str, float]:
    hidden, tokens = shape.hidden_size, w.batch * w.chunk
    params = dict.fromkeys(WEIGHT_CLASSES, 0.0)
    for layer in shape.layers:
        for name, count in _every_token_params(layer, hidden).items():
            params[name] += count
        if isinstance(layer.mlp, MoE):
            params["experts"] += (distinct_experts(layer.mlp.n_experts, layer.mlp.top_k, tokens)
                                  * expert_params(layer.mlp, hidden))
    params["embedding"] = min(tokens, shape.vocab_size) * hidden
    # a tied head still reads the whole table; a final mixer, where there is one, takes the final norm's place
    params["head"] = shape.vocab_size * hidden + (0 if shape.head_mixer else hidden)
    params["hyper_connections"] += _final_mixer_params(shape)
    return {name: count * bits[name] / 8 / (1 if name in REPLICATED else w.tp) for name, count in params.items()}


def indexed_keys(context: int, indexer: Indexer) -> int:
    """Keys one query with `context` visible tokens attends to: its best budget // ratio complete blocks and the
    incomplete tail. That is every key up to indexer.dense_up_to tokens, and at most that many after."""
    ratio = indexer.compress_ratio
    return min(context // ratio, indexer.budget // ratio) * ratio + context % ratio


def cache_bytes(shape: ModelShape, bits: dict[str, float], w: Workload) -> dict[str, float]:
    per_sequence = dict.fromkeys(("full", "sliding", "mla", "linear", "block_keys"), 0.0)
    for layer in shape.layers:
        attention, index = layer.attention, layer.indexer
        if isinstance(attention, GQA):
            if index is not None:  # the last query's selection, and every block key (ASSUMPTIONS)
                seen = indexed_keys(w.context, index)
                per_sequence["block_keys"] += (w.context // index.compress_ratio * index.n_kv_heads * index.head_dim
                                               * BLOCK_KEY_BYTES)
            elif attention.window is None:
                seen = w.context
            else:  # a chunk's queries together see their own tokens plus window - 1 before the first
                seen = min(w.context, w.chunk + attention.window - 1)
            per_sequence[attention.kind] += (2 * ceil(attention.n_kv_heads / w.tp) * attention.head_dim * seen
                                             * bits["kv"] / 8)
        elif isinstance(attention, MLA):
            per_sequence["mla"] += (attention.kv_lora_rank + attention.qk_rope_head_dim) * w.context * bits["kv"] / 8
        elif isinstance(attention, GatedDeltaNet):
            per_sequence["linear"] += 2 * attention.state_elements / w.tp * bits["state"] / 8
        elif attention is not None:
            raise TypeError(f"no cache rule for {attention!r}")
    return {kind: size * w.batch for kind, size in per_sequence.items()}


def keys_seen(context: int, chunk: int, window: int | None) -> int:
    """Sum over the step's query positions (the chunk ends at `context`) of the keys each one attends to."""
    first = context - chunk + 1
    if window is None or window >= context:
        return chunk * (first + context) // 2
    if first > window:
        return chunk * window
    return (first + window) * (window - first + 1) // 2 + (context - window) * window


def _mod_sum(n: int, ratio: int) -> int:
    """Sum of c % ratio for c = 0 .. n - 1."""
    return n // ratio * (ratio * (ratio - 1) // 2) + (n % ratio) * (n % ratio - 1) // 2


def indexed_keys_seen(context: int, chunk: int, indexer: Indexer) -> int:
    """keys_seen for an indexed layer: the sum of indexed_keys over the step's query positions."""
    first, dense_last = context - chunk + 1, min(context, indexer.dense_up_to)
    dense = keys_seen(dense_last, dense_last - first + 1, None) if first <= dense_last else 0
    sparse_first = max(first, indexer.dense_up_to + 1)
    if sparse_first > context:
        return dense
    tails = _mod_sum(context + 1, indexer.compress_ratio) - _mod_sum(sparse_first, indexer.compress_ratio)
    return dense + (context - sparse_first + 1) * indexer.budget + tails


def blocks_scored(context: int, chunk: int, ratio: int) -> int:
    """Sum over the step's query positions of the complete blocks each one scores: c // ratio at position c."""
    tails = _mod_sum(context + 1, ratio) - _mod_sum(context - chunk + 1, ratio)
    return (keys_seen(context, chunk, None) - tails) // ratio


def matmul_flops(shape: ModelShape, w: Workload) -> float:
    """Replicated classes multiply whole on every rank; everything else, logits included, splits across ranks."""
    hidden, sharded, replicated = shape.hidden_size, 0, 0
    for layer in shape.layers:
        parts = _every_token_params(layer, hidden)
        whole = sum(parts[name] for name in REPLICATED)
        sharded += sum(parts.values()) - whole
        replicated += whole
        if isinstance(layer.mlp, MoE):
            sharded += layer.mlp.top_k * expert_params(layer.mlp, hidden)
    # logits for each sequence's last token, or for every verified token of a speculative decode step
    rows_with_logits = w.batch * (1 + w.spec_depth)
    tokens, logits = w.batch * w.chunk, rows_with_logits * shape.vocab_size * hidden
    mixer = rows_with_logits * _final_mixer_params(shape)  # in front of the head, so the same rows
    return 2 * ((tokens * sharded + logits) / w.tp + tokens * replicated + mixer)


def attention_flops(shape: ModelShape, w: Workload) -> float:
    total = 0.0
    for layer in shape.layers:
        attention = layer.attention
        if isinstance(attention, GQA):
            keys = (keys_seen(w.context, w.chunk, attention.window) if layer.indexer is None
                    else indexed_keys_seen(w.context, w.chunk, layer.indexer))
            total += 4 * attention.n_heads * attention.head_dim * keys
        elif isinstance(attention, MLA):
            per_key = 2 * (attention.kv_lora_rank + attention.qk_rope_head_dim) + 2 * attention.kv_lora_rank
            total += attention.n_heads * per_key * keys_seen(w.context, w.chunk, None)
        elif isinstance(attention, GatedDeltaNet):
            total += 6 * attention.n_v_heads * attention.k_head_dim * attention.v_head_dim * w.chunk
        elif attention is not None:
            raise TypeError(f"no FLOP rule for {attention!r}")
    return total * w.batch / w.tp


def indexer_flops(shape: ModelShape, w: Workload) -> float:
    """Each query dots every complete block key before it with each indexer head; whole on every rank."""
    return w.batch * sum(2 * layer.indexer.n_heads * layer.indexer.head_dim
                         * blocks_scored(w.context, w.chunk, layer.indexer.compress_ratio)
                         for layer in shape.layers if layer.indexer is not None)


def link_bytes(shape: ModelShape, w: Workload) -> float:
    """A ring allreduce moves 2*(tp-1)/tp of the message through each rank's link."""
    message = w.batch * w.chunk * shape.hidden_size * ACTIVATION_BYTES
    return len(shape.layers) * ALLREDUCES_PER_LAYER * 2 * (w.tp - 1) / w.tp * message


def host_bytes(shape: ModelShape, bits: dict[str, float], w: Workload) -> float:
    """Each token gathers one n-gram row per hash head from host memory, and every rank needs them all."""
    row_elements = sum(layer.ngram.heads * layer.ngram.row_dim for layer in shape.layers if layer.ngram is not None)
    return w.batch * w.chunk * row_elements * bits["ngram"] / 8


def compute_ceiling(ceilings: Ceilings, dtype: str) -> Measured:
    """The matrix ceiling for `dtype`, or an error listing the dtypes this machine has (RDNA 3 has no fp8 WMMA, so
    its calibration has no matrix_tflops.fp8)."""
    key = f"matrix_tflops.{dtype}"
    if key not in ceilings.values:
        available = ", ".join(k.partition(".")[2] for k in ceilings.values if k.startswith("matrix_tflops.")) \
            or "none"
        if key in ceilings.skipped:  # calibrate tried and recorded why it could not measure it
            raise CeilingError(f"{dtype} not calibrated on this machine (skipped: {ceilings.skipped[key]}); "
                               f"available: {available} (pick an available compute dtype)")
        raise CeilingError(f"{dtype} not calibrated on this machine; available: {available} "
                           f"({key} not in calibration; run calibrate, or pick an available compute dtype)")
    return ceilings.values[key]


def assumptions(shape: ModelShape, w: Workload) -> tuple[str, ...]:
    if not w.spec_depth:
        return ASSUMPTIONS + shape.assumed
    return tuple(SPEC_VERIFY if a == LAST_TOKEN_LOGITS else a for a in ASSUMPTIONS) + shape.assumed


def sol(shape: ModelShape, bits: dict[str, float], ceilings: Ceilings, w: Workload) -> Floors:
    check_workload(w)
    bits = bits_per_class(bits)
    used = {"stream_gbps": ceilings.need("stream_gbps"),
            f"matrix_tflops.{w.compute_dtype}": compute_ceiling(ceilings, w.compute_dtype)}
    weights, cache = weight_bytes(shape, bits, w), cache_bytes(shape, bits, w)
    matmul, attention, indexer = matmul_flops(shape, w), attention_flops(shape, w), indexer_flops(shape, w)
    stream_bps = used["stream_gbps"].value * 1e9
    flops_per_s = used[f"matrix_tflops.{w.compute_dtype}"].value * 1e12
    weights_ms, cache_ms = sum(weights.values()) / stream_bps * 1e3, sum(cache.values()) / stream_bps * 1e3
    matmul_ms, attention_ms = matmul / flops_per_s * 1e3, attention / flops_per_s * 1e3
    indexer_ms = indexer / flops_per_s * 1e3

    link, link_ms = link_bytes(shape, w), 0.0
    if w.tp > 1:
        used["link_gbps"] = ceilings.need("link_gbps", f"tp {w.tp} prices its allreduces with it; tp 1 does not")
        link_ms = link / (used["link_gbps"].value * 1e9) * 1e3
    host, host_ms = host_bytes(shape, bits, w), 0.0
    if host:
        used["host_to_device_gbps"] = ceilings.need("host_to_device_gbps")
        host_ms = host / (used["host_to_device_gbps"].value * 1e9) * 1e3
    dispatch_ms = None
    if w.dispatches is not None:
        name = "graph_dispatch_us" if w.graph else "dispatch_us"
        used[name] = ceilings.need(name)
        dispatch_ms = w.dispatches * used[name].value / 1e3

    candidates = {"memory": weights_ms + cache_ms, "compute": matmul_ms + attention_ms + indexer_ms,
                  "link": link_ms, "host": host_ms, "dispatch": dispatch_ms or 0.0}
    bound = max(candidates, key=candidates.get)
    moe = next((layer.mlp for layer in shape.layers if isinstance(layer.mlp, MoE)), None)
    return Floors(
        weight_bytes=weights, cache_bytes=cache, link_bytes=link, host_bytes=host, matmul_flops=matmul,
        attention_flops=attention, indexer_flops=indexer,
        distinct_experts=None if moe is None else distinct_experts(moe.n_experts, moe.top_k, w.batch * w.chunk),
        weights_ms=weights_ms, cache_ms=cache_ms, memory_ms=candidates["memory"], matmul_ms=matmul_ms,
        attention_ms=attention_ms, indexer_ms=indexer_ms, compute_ms=candidates["compute"], link_ms=link_ms,
        host_ms=host_ms, dispatch_ms=dispatch_ms, floor_ms=candidates[bound], bound=bound,
        floor_over_measured=None if w.step_ms is None else candidates[bound] / w.step_ms,
        ceilings=used, assumptions=assumptions(shape, w))
