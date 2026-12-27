"""config.json -> ModelShape, with each family's key names mapped explicitly.

A family is a model_type listed in FAMILIES (or WRAPPERS, for multimodal configs whose language model sits under
text_config). Its parser reads the keys that set the shape. Every other key must be one known not to change it;
anything else is refused by name, because an unread key can add tensors and a wrong parameter count looks
exactly like a right one. Supported means a fixture under tests/fixtures/configs matches its published count.

Code outside this file adds a family with register_family() (see docs/ADDING_A_MODEL.md). parse_config(...,
best_effort=True) turns the unread-key refusal into a ShapeWarning, and parses an unknown model_type that looks like
a plain llama-style decoder with the generic dense parser; both are recorded in ModelShape.assumed.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import importlib.util
import json
import sys
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from math import isqrt
from pathlib import Path

from gpu_lab.modelshape.shape import (GQA, MLA, DenseMLP, GatedDeltaNet, HyperConnections, Indexer, Layer, ModelShape, MoE,
                              NGramEmbedding, connection_params)


class ShapeError(ValueError):
    """config.json does not describe a shape this module can state exactly."""


class ShapeWarning(UserWarning):
    """Best-effort parsing ignored something that strict parsing refuses; the count may be wrong."""


# Set by parse_config(best_effort=True) to a list that collects what strict parsing would have refused.
_BEST_EFFORT: ContextVar[list[str] | None] = ContextVar("modelshape_best_effort", default=None)


# Keys that never change a tensor's shape anywhere: ids, dtypes, versions, init and dropout, norm epsilon,
# activation choice, rope and position settings, router loss terms, and the weight storage format (bits per
# tensor class are a separate input to SOL; quantization scales are not model parameters).
NEUTRAL = frozenset({
    "architectures", "model_type", "_name_or_path", "transformers_version", "torch_dtype", "dtype", "auto_map",
    "bos_token_id", "eos_token_id", "pad_token_id", "initializer_range", "use_cache", "attention_dropout",
    "hidden_act", "hidden_activation", "rms_norm_eps", "rope_theta", "rope_scaling", "rope_parameters",
    "max_position_embeddings", "output_router_logits", "router_aux_loss_coef", "quantization_config",
})


class ConfigKeys:
    """One config.json section; remembers which keys the family parser read. A parser reads every key that sets
    the shape through these methods; whatever it leaves unread must be listed as known not to change the shape."""

    def __init__(self, raw: dict, model_type: str):
        self.raw = dict(raw)
        self.model_type = model_type
        self.read: set[str] = set()
        self.assumed: list[str] = []

    def get(self, key: str):
        if key not in self.raw:
            raise ShapeError(f"{self.model_type}: config.json has no '{key}', which sets the shape")
        self.read.add(key)
        return self.raw[key]

    def integer(self, key: str, minimum: int = 1, optional: bool = False) -> int | None:
        value = self.get(key)
        if value is None and optional:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            null = " or null" if optional else ""
            raise ShapeError(f"{self.model_type}: '{key}' = {value!r}; expected an integer >= {minimum}{null}")
        return value

    def integers(self, key: str) -> list[int]:
        value = self.get(key)
        if not isinstance(value, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
            raise ShapeError(f"{self.model_type}: '{key}' = {value!r}; expected a list of integers")
        return value

    def flag(self, key: str) -> bool:
        value = self.get(key)
        if not isinstance(value, bool):
            raise ShapeError(f"{self.model_type}: '{key}' = {value!r}; expected true or false")
        return value

    def false(self, key: str) -> None:
        """A switch whose true side is not implemented."""
        if self.flag(key):
            raise ShapeError(f"{self.model_type}: '{key}' = true is not implemented")

    def null(self, key: str) -> None:
        """A key that sets nothing when absent or null (e.g. an MoE size on a dense model); any value is refused."""
        if key in self.raw:
            self.read.add(key)
            if self.raw[key] is not None:
                raise ShapeError(f"{self.model_type}: '{key}' = {self.raw[key]!r} is not implemented (only null)")

    def assume(self, key: str, value, why: str) -> None:
        """Fill an absent key the way the family's own config class does, and say so in the shape."""
        if key not in self.raw:
            self.raw[key] = value
            self.assumed.append(f"{key}={value!r} (absent from config.json; {why})")

    def refuse_unread(self, neutral: frozenset[str]) -> None:
        unread = [key for key in self.raw if key not in self.read and key not in NEUTRAL and key not in neutral]
        if not unread:
            return
        lenient = _BEST_EFFORT.get()
        if lenient is None:
            raise ShapeError(f"config key '{unread[0]}' (model_type {self.model_type}) is not understood and may "
                             "change the shape; refusing rather than guessing")
        lenient.append(f"config keys {', '.join(repr(k) for k in unread)} (model_type {self.model_type}) are not "
                       "understood and were ignored; they may change the shape, so the count may be wrong")


_Keys = ConfigKeys  # the name the built-in parsers use


def make_shape(c: ConfigKeys, layers: Sequence[Layer], mtp_layers: Sequence[Layer] = (), mtp_extra: int = 0,
               head_mixer: HyperConnections | None = None) -> ModelShape:
    """The ModelShape of a parsed section: reads vocab_size, hidden_size and tie_word_embeddings itself."""
    return ModelShape(
        model_type=c.model_type, vocab_size=c.integer("vocab_size"), hidden_size=c.integer("hidden_size"),
        tied_embeddings=c.flag("tie_word_embeddings"), layers=tuple(layers), mtp_layers=tuple(mtp_layers),
        mtp_extra_params=mtp_extra, head_mixer=head_mixer, vision_tower=False, assumed=tuple(c.assumed))


_shape = make_shape


def _gqa(c: _Keys, qk_norm: bool, window: int | None = None, output_gate: bool = False) -> GQA:
    return GQA(c.integer("num_attention_heads"), c.integer("num_key_value_heads"), c.integer("head_dim"),
               window, output_gate, qk_norm)


def _derive_head_dim(c: _Keys) -> None:
    hidden, heads = c.integer("hidden_size"), c.integer("num_attention_heads")
    if hidden % heads:
        raise ShapeError(f"{c.model_type}: no head_dim and hidden_size {hidden} is not a multiple of "
                         f"num_attention_heads {heads}")
    c.assume("head_dim", hidden // heads, "the config class derives hidden_size // num_attention_heads")


def _layer_kinds(c: _Keys, kinds: dict[str, object]) -> list:
    """layer_types lists one attention kind per layer."""
    names = c.get("layer_types")
    n_layers = c.integer("num_hidden_layers")
    if not isinstance(names, list) or len(names) != n_layers:
        raise ShapeError(f"{c.model_type}: layer_types must list {n_layers} entries (num_hidden_layers)")
    for name in names:
        if name not in kinds:
            raise ShapeError(f"{c.model_type}: layer type '{name}' in layer_types is not implemented")
    return [kinds[name] for name in names]


def _dense_full_attention(c: _Keys) -> ModelShape:
    """Every layer: full GQA and a dense MLP."""
    c.false("attention_bias")
    c.false("mlp_bias")
    _derive_head_dim(c)
    layer = Layer(_gqa(c, qk_norm=False), DenseMLP(c.integer("intermediate_size")), n_norms=2)
    return _shape(c, [layer] * c.integer("num_hidden_layers"))


def _all_moe(c: _Keys) -> ModelShape:
    """Every layer: GQA (sliding when sliding_window is set) and a top-k MoE with no shared expert."""
    _derive_head_dim(c)
    window = c.integer("sliding_window", optional=True)
    moe = MoE(c.integer("num_local_experts"), c.integer("num_experts_per_tok"), c.integer("intermediate_size"),
              shared_intermediate=0, shared_gate=False, router_bias=False)
    layer = Layer(_gqa(c, qk_norm=False, window=window), moe, n_norms=2)
    return _shape(c, [layer] * c.integer("num_hidden_layers"))


def _sparse_step_moe(c: _Keys) -> ModelShape:
    """GQA with q/k norms. Layer i is MoE when (i + 1) % decoder_sparse_step == 0 and i is not in
    mlp_only_layers; otherwise it is dense."""
    c.false("attention_bias")
    c.false("use_sliding_window")
    attention = _gqa(c, qk_norm=True)
    moe = MoE(c.integer("num_experts"), c.integer("num_experts_per_tok"), c.integer("moe_intermediate_size"),
              shared_intermediate=0, shared_gate=False, router_bias=False)
    dense = DenseMLP(c.integer("intermediate_size"))
    step, dense_only = c.integer("decoder_sparse_step"), set(c.integers("mlp_only_layers"))
    layers = [Layer(attention, moe if i not in dense_only and (i + 1) % step == 0 else dense, n_norms=2)
              for i in range(c.integer("num_hidden_layers"))]
    return _shape(c, layers)


def _mla_moe(c: _Keys) -> ModelShape:
    """MLA everywhere. Layer i is MoE (routed plus shared experts) when i >= first_k_dense_replace and
    i % moe_layer_freq == 0. Each of num_nextn_predict_layers MTP modules is one more decoder layer, numbered
    after the main ones, plus a 2h -> h projection and three norms; it shares the embedding and head."""
    c.false("attention_bias")
    attention = MLA(c.integer("num_attention_heads"), c.integer("q_lora_rank", optional=True),
                    c.integer("kv_lora_rank"), c.integer("qk_rope_head_dim"), c.integer("qk_nope_head_dim"),
                    c.integer("v_head_dim"))
    if c.get("topk_method") != "noaux_tc":  # the only routing whose extra tensor (a per-expert bias) is verified
        raise ShapeError(f"{c.model_type}: topk_method {c.raw['topk_method']!r} is not implemented")
    expert = c.integer("moe_intermediate_size")
    moe = MoE(c.integer("n_routed_experts"), c.integer("num_experts_per_tok"), expert,
              shared_intermediate=c.integer("n_shared_experts") * expert, shared_gate=False, router_bias=True)
    dense = DenseMLP(c.integer("intermediate_size"))
    first_moe, every = c.integer("first_k_dense_replace", minimum=0), c.integer("moe_layer_freq")

    def layer(i: int) -> Layer:
        return Layer(attention, moe if i >= first_moe and i % every == 0 else dense, n_norms=2)

    n_layers, n_mtp, hidden = (c.integer("num_hidden_layers"), c.integer("num_nextn_predict_layers", minimum=0),
                               c.integer("hidden_size"))
    mtp = [layer(n_layers + j) for j in range(n_mtp)]
    return _shape(c, [layer(i) for i in range(n_layers)], mtp, n_mtp * (2 * hidden * hidden + 3 * hidden))


def _sliding_pattern(c: _Keys) -> ModelShape:
    """GQA with q/k norms and four norms per layer (pre and post, around attention and MLP). Layer i is
    full attention when (i + 1) % sliding_window_pattern == 0, else sliding."""
    c.false("attention_bias")
    full = _gqa(c, qk_norm=True)
    sliding = _gqa(c, qk_norm=True, window=c.integer("sliding_window"))
    every = c.integer("sliding_window_pattern")
    kinds = [full if (i + 1) % every == 0 else sliding for i in range(c.integer("num_hidden_layers"))]
    mlp = DenseMLP(c.integer("intermediate_size"))
    return _shape(c, [Layer(attention, mlp, n_norms=4) for attention in kinds])


def _hybrid_kinds(c: _Keys, full: GQA) -> list:
    """layer_types picks Gated DeltaNet or `full` per layer, and every full_attention_interval-th layer must be
    the full one."""
    linear = GatedDeltaNet(c.integer("linear_num_key_heads"), c.integer("linear_num_value_heads"),
                           c.integer("linear_key_head_dim"), c.integer("linear_value_head_dim"),
                           c.integer("linear_conv_kernel_dim"))
    kinds = _layer_kinds(c, {"linear_attention": linear, "full_attention": full})
    every = c.integer("full_attention_interval")
    if [k is full for k in kinds] != [(i + 1) % every == 0 for i in range(len(kinds))]:
        raise ShapeError(f"{c.model_type}: layer_types disagrees with full_attention_interval {every}")
    return kinds


def _mtp_layer_count(c: _Keys) -> int:
    c.false("mtp_use_dedicated_embeddings")
    n_mtp = c.integer("mtp_num_hidden_layers", minimum=0)
    if n_mtp > 1:  # the checkpoint layout is verified for one MTP layer only
        raise ShapeError(f"{c.model_type}: mtp_num_hidden_layers = {n_mtp} is not implemented (only 0 or 1)")
    return n_mtp


def _linear_hybrid(c: _Keys, mlp: DenseMLP | MoE) -> ModelShape:
    """Gated DeltaNet and full GQA (q/k norms, optional output gate) layers. mtp_num_hidden_layers MTP layers
    (full attention, same MLP) sit behind one 2h -> h projection and three norms, sharing the embedding and head."""
    c.false("attention_bias")
    full = _gqa(c, qk_norm=True, output_gate=c.flag("attn_output_gate"))
    kinds = _hybrid_kinds(c, full)
    n_mtp, hidden = _mtp_layer_count(c), c.integer("hidden_size")
    mtp = [Layer(full, mlp, n_norms=2)] * n_mtp
    return _shape(c, [Layer(kind, mlp, n_norms=2) for kind in kinds], mtp,
                  n_mtp * (2 * hidden * hidden + 3 * hidden))


def _linear_hybrid_dense(c: _Keys) -> ModelShape:
    return _linear_hybrid(c, DenseMLP(c.integer("intermediate_size")))


def _shared_expert_moe(c: _Keys) -> MoE:
    return MoE(c.integer("num_experts"), c.integer("num_experts_per_tok"), c.integer("moe_intermediate_size"),
               shared_intermediate=c.integer("shared_expert_intermediate_size"), shared_gate=True,
               router_bias=False)


def _linear_hybrid_moe(c: _Keys) -> ModelShape:
    """Every layer MoE with one gated shared expert."""
    if c.integers("mlp_only_layers"):
        raise ShapeError(f"{c.model_type}: a non-empty mlp_only_layers is not implemented")
    return _linear_hybrid(c, _shared_expert_moe(c))


def _indexer(c: _Keys) -> Indexer:
    indexer = Indexer(c.integer("indexer_n_heads"), c.integer("indexer_kv_heads"), c.integer("indexer_head_dim"),
                      c.integer("indexer_budget"), c.integer("indexer_compress_ratio"))
    if indexer.n_kv_heads != 1:  # the only value a checkpoint has verified
        raise ShapeError(f"{c.model_type}: indexer_kv_heads = {indexer.n_kv_heads} is not implemented (only 1)")
    if indexer.budget % indexer.compress_ratio:
        raise ShapeError(f"{c.model_type}: indexer_budget {indexer.budget} is not a whole number of "
                         f"indexer_compress_ratio {indexer.compress_ratio}-token blocks")
    return indexer


def _ngram_table_rows(base: int, heads: int, divisor: int) -> int:
    """Hash head i's vocabulary is the i-th prime from `base` up; the table holds them all, padded to a multiple
    of `divisor`."""
    primes, candidate = [], base
    while len(primes) < heads:
        if all(candidate % d for d in range(2, isqrt(candidate) + 1)):
            primes.append(candidate)
        candidate += 1
    return -(-sum(primes) // divisor) * divisor


def _ngram_embedding(c: _Keys, hyper: HyperConnections) -> tuple[int, NGramEmbedding]:
    """(layer index, embedding). ple_layer_ids is one-indexed. Each n-gram size from 2 to ngram_size has
    heads_per_ngram hash heads."""
    ids, n_layers = c.integers("ple_layer_ids"), c.integer("num_hidden_layers")
    if len(ids) != 1 or not 1 <= ids[0] <= n_layers:
        raise ShapeError(f"{c.model_type}: ple_layer_ids = {ids!r} is not implemented (only one of 1..{n_layers})")
    heads = (c.integer("ngram_size", minimum=2) - 1) * c.integer("heads_per_ngram")
    embed_dim = c.integer("ple_embed_dim")
    if embed_dim % heads:
        raise ShapeError(f"{c.model_type}: ple_embed_dim {embed_dim} does not split into {heads} n-gram heads")
    rows = _ngram_table_rows(c.integer("ngram_vocab_size_base", minimum=2), heads,
                             c.integer("make_ngram_vocab_size_divisible_by"))
    return ids[0] - 1, NGramEmbedding(heads, rows, embed_dim, c.integer("ple_conv_kernel_size"),
                                      hyper.streams * c.integer("hidden_size"))


def _check_mtp_block(c: _Keys, n_mtp: int) -> None:
    """The nested mtp block restates the MTP layers: n_mtp full-attention layers of the hybrid kind."""
    block = c.get("mtp")
    mtp = _Keys(block if isinstance(block, dict) else {}, f"{c.model_type} mtp")
    if (mtp.integer("num_hidden_layers", minimum=0) != n_mtp or mtp.get("layer_types") != ["full_attention"] * n_mtp
            or not mtp.flag("hybrid")):
        raise ShapeError(f"{c.model_type}: only an mtp block of {n_mtp} full_attention layers "
                         "(mtp_num_hidden_layers) with hybrid true is implemented")
    # which main layer's hidden state feeds the MTP head (null: the last); it moves no tensor
    mtp.refuse_unread(frozenset({"mtp_use_hidden_state_from_layer"}))


def _hyper_hybrid_moe(c: _Keys) -> ModelShape:
    """The MoE hybrid plus three parts. Hyper-connections replace every layer norm and the final norm. Each full
    attention layer has an indexer. One layer adds hashed n-gram embeddings. The MTP layer (indexed full
    attention, MoE, two connections) sits behind two h -> h projections (hidden state, embedding), their norms
    (the hidden one stream-wide) and its own mixer, sharing the embedding and head."""
    c.false("attention_bias")
    c.assume("attn_output_gate", True, "the checkpoint's q_proj is 2 * num_attention_heads * head_dim rows")
    hidden, hyper = c.integer("hidden_size"), HyperConnections(c.integer("hc_count"), c.integer("hc_lowrank"))
    full, indexer = _gqa(c, qk_norm=True, output_gate=c.flag("attn_output_gate")), _indexer(c)
    moe, (ple_layer, ngram) = _shared_expert_moe(c), _ngram_embedding(c, hyper)
    layers = [Layer(kind, moe, n_norms=0, hyper=hyper, indexer=indexer if kind is full else None,
                    ngram=ngram if i == ple_layer else None) for i, kind in enumerate(_hybrid_kinds(c, full))]
    n_mtp = _mtp_layer_count(c)
    _check_mtp_block(c, n_mtp)
    glue = 2 * hidden * hidden + hyper.streams * hidden + hidden + connection_params(hyper, hidden, inject=False)
    mtp = [Layer(full, moe, n_norms=0, hyper=hyper, indexer=indexer)] * n_mtp
    return _shape(c, layers, mtp, n_mtp * glue, head_mixer=hyper)


def _sliding_or_full_dense(c: _Keys) -> ModelShape:
    """Every layer: GQA (sliding when sliding_window is set) and a dense MLP. The config class has no bias switch;
    no projection has a bias."""
    _derive_head_dim(c)
    attention = _gqa(c, qk_norm=False, window=c.integer("sliding_window", optional=True))
    layer = Layer(attention, DenseMLP(c.integer("intermediate_size")), n_norms=2)
    return _shape(c, [layer] * c.integer("num_hidden_layers"))


def _gemma4(c: _Keys) -> ModelShape:
    """q/k norms, four norms and one scalar (layer_scalar) per layer. Sliding layers: num_key_value_heads heads of
    head_dim, with v_proj. Full layers: num_global_key_value_heads heads of global_head_dim, values from k_proj
    (attention_k_eq_v). With enable_moe_block a routed MoE runs beside the dense MLP (which counts as its shared
    expert here) with a scaled router and three more norms. Per-layer inputs and kv sharing are not implemented."""
    c.false("attention_bias")
    if not c.flag("attention_k_eq_v"):  # the full layers' kv layout is verified with k = v only
        raise ShapeError(f"{c.model_type}: attention_k_eq_v = false is not implemented")
    if c.integer("hidden_size_per_layer_input", minimum=0):
        raise ShapeError(f"{c.model_type}: per-layer inputs (hidden_size_per_layer_input > 0) are not implemented")
    c.get("vocab_size_per_layer_input")  # sizes only the per-layer input table, which is absent (checked above)
    if c.integer("num_kv_shared_layers", minimum=0):
        raise ShapeError(f"{c.model_type}: num_kv_shared_layers > 0 is not implemented")
    c.flag("use_double_wide_mlp")  # widens only the MLPs of kv-shared layers, and there are none (checked above)
    heads = c.integer("num_attention_heads")
    sliding = GQA(heads, c.integer("num_key_value_heads"), c.integer("head_dim"), c.integer("sliding_window"),
                  output_gate=False, qk_norm=True)
    full = GQA(heads, c.integer("num_global_key_value_heads"), c.integer("global_head_dim"), None,
               output_gate=False, qk_norm=True, k_eq_v=True)
    kinds = _layer_kinds(c, {"sliding_attention": sliding, "full_attention": full})
    if kinds[-1] is not full:  # the config class would silently turn the last layer into a full one
        raise ShapeError(f"{c.model_type}: the last entry of layer_types must be full_attention")
    dense = c.integer("intermediate_size")
    c.null("expert_intermediate_size")  # not a config class field; null where a published config carries it
    if c.flag("enable_moe_block"):
        mlp = MoE(c.integer("num_experts"), c.integer("top_k_experts"), c.integer("moe_intermediate_size"),
                  shared_intermediate=dense, shared_gate=False, router_bias=False, router_scales=True)
        norms = 7
    else:
        for key in ("num_experts", "top_k_experts", "moe_intermediate_size"):
            c.null(key)
        mlp, norms = DenseMLP(dense), 4
    return _shape(c, [Layer(kind, mlp, n_norms=norms, scalars=1) for kind in kinds])


_BAILING_LAYOUTS = ("BailingMoeForCausalLM", "BailingMoeV2ForCausalLM")


def _bailing_moe(c: _Keys) -> ModelShape:
    """Ling. Two layouts share this model_type; architectures names which. Both: fused GQA, layer i is MoE (routed
    plus num_shared_experts * moe_intermediate_size of shared expert) when i >= first_k_dense_replace, else dense.
    V2 adds q/k norms (use_qk_norm) and a per-expert routing bias."""
    names = c.get("architectures")
    layout = names[0] if isinstance(names, list) and len(names) == 1 else None
    if layout not in _BAILING_LAYOUTS:
        raise ShapeError(f"{c.model_type}: architectures {names!r} is not one of the verified layouts "
                         f"{', '.join(_BAILING_LAYOUTS)}")
    c.false("use_qkv_bias")
    c.false("use_bias")
    if "use_rmsnorm" in c.raw and not c.flag("use_rmsnorm"):  # the reference code has RMSNorm (no bias) only
        raise ShapeError(f"{c.model_type}: use_rmsnorm = false is not implemented")
    _derive_head_dim(c)
    expert = c.integer("moe_intermediate_size")
    if layout == "BailingMoeV2ForCausalLM":
        c.assume("num_nextn_predict_layers", 0, "the BailingMoeV2 config class default")
        if c.integer("num_nextn_predict_layers", minimum=0):
            raise ShapeError(f"{c.model_type}: num_nextn_predict_layers > 0 is not implemented")
        if not c.flag("moe_router_enable_expert_bias"):  # verified with the bias on; the buffer exists either way
            raise ShapeError(f"{c.model_type}: moe_router_enable_expert_bias = false is not implemented")
        qk_norm, router_bias = c.flag("use_qk_norm"), True
        shared_size = None  # absent from some V2 configs (Ling-1T); the reference code never reads it
        if "moe_shared_expert_intermediate_size" in c.raw:
            shared_size = c.integer("moe_shared_expert_intermediate_size", optional=True)
        if shared_size is not None and shared_size != expert:
            raise ShapeError(f"{c.model_type}: moe_shared_expert_intermediate_size {shared_size!r} differs from "
                             f"moe_intermediate_size {expert}; the reference code sizes the shared expert from "
                             "moe_intermediate_size, so which one the checkpoint uses is ambiguous")
    else:
        c.false("use_sliding_window")
        qk_norm, router_bias = False, False
    n_shared = c.integer("num_shared_experts", minimum=0, optional=True) or 0
    moe = MoE(c.integer("num_experts"), c.integer("num_experts_per_tok"), expert,
              shared_intermediate=n_shared * expert, shared_gate=False, router_bias=router_bias)
    dense, first_moe = DenseMLP(c.integer("intermediate_size")), c.integer("first_k_dense_replace", minimum=0)
    attention = _gqa(c, qk_norm=qk_norm)
    return _shape(c, [Layer(attention, moe if i >= first_moe else dense, n_norms=2)
                      for i in range(c.integer("num_hidden_layers"))])


def _generic_dense(c: _Keys) -> ModelShape:
    """Best effort only: a llama-style decoder (full GQA, gated dense MLP, two norms per layer) from its standard
    keys, filling the rest the way LlamaConfig does."""
    c.assume("num_key_value_heads", c.integer("num_attention_heads"), "generic dense: as many as attention heads")
    c.assume("tie_word_embeddings", False, "generic dense: LlamaConfig's default")
    for key in ("attention_bias", "mlp_bias"):
        if key in c.raw:
            c.false(key)
    _derive_head_dim(c)
    layer = Layer(_gqa(c, qk_norm=False), DenseMLP(c.integer("intermediate_size")), n_norms=2)
    return _shape(c, [layer] * c.integer("num_hidden_layers"))


_GENERIC_DENSE_KEYS = ("hidden_size", "num_hidden_layers", "intermediate_size", "num_attention_heads", "vocab_size")

# model_type -> (parser, family keys known not to change the shape, defaults for keys the config class fills in
# when config.json leaves them out). Each default is recorded in ModelShape.assumed.
FAMILIES = {
    "llama": (_dense_full_attention, frozenset({"pretraining_tp"}), {}),
    "mixtral": (_all_moe, frozenset(), {}),
    # sliding_window and max_window_layers do nothing while use_sliding_window is false, which is checked
    "qwen3_moe": (_sparse_step_moe, frozenset({"sliding_window", "max_window_layers", "norm_topk_prob"}), {}),
    # num_key_value_heads is unused by MLA: every head reads the one shared latent
    "deepseek_v3": (_mla_moe, frozenset({"num_key_value_heads", "n_group", "topk_group", "routed_scaling_factor",
                                         "scoring_func", "norm_topk_prob", "ep_size"}), {}),
    "gemma3_text": (_sliding_pattern, frozenset({"query_pre_attn_scalar"}),
                    {"vocab_size": 262208, "tie_word_embeddings": True, "attention_bias": False,
                     "sliding_window_pattern": 6}),
    # mamba_ssm_dtype is the recurrent state's runtime dtype (SOL's "state" bits); output_gate_type the norm's gate
    "qwen3_5_text": (_linear_hybrid_dense, frozenset({"mamba_ssm_dtype", "output_gate_type",
                                                      "partial_rotary_factor"}), {}),
    "qwen3_5_moe_text": (_linear_hybrid_moe, frozenset({"mamba_ssm_dtype", "output_gate_type",
                                                        "partial_rotary_factor"}), {}),
    # split_ngram_parts is how many equal row shards the n-gram table is stored in
    "qwen4_exp_text": (_hyper_hybrid_moe, frozenset({"mamba_ssm_dtype", "output_gate_type", "partial_rotary_factor",
                                                     "split_ngram_parts"}), {}),
    "qwen4_moe_text": (_hyper_hybrid_moe, frozenset({"mamba_ssm_dtype", "output_gate_type", "partial_rotary_factor",
                                                     "split_ngram_parts"}), {}),
    "mistral": (_sliding_or_full_dense, frozenset(), {}),
    # final_logit_softcapping squashes logits; use_bidirectional_attention changes the mask around image tokens
    "gemma4_text": (_gemma4, frozenset({"final_logit_softcapping", "use_bidirectional_attention"}), {}),
    # routing (groups, scaling, score function and its dtype), rotary share, dropouts, MTP loss weight; V1's
    # norm_head normalizes the head's rows at run time, and sliding_window, max_window_layers do nothing while
    # use_sliding_window is false (checked for V1; V2's reference code has no sliding window)
    "bailing_moe": (_bailing_moe, frozenset({"n_group", "topk_group", "routed_scaling_factor", "score_function",
                                             "router_dtype", "norm_topk_prob", "norm_softmax", "partial_rotary_factor",
                                             "embedding_dropout", "output_dropout", "mtp_loss_scaling_factor",
                                             "norm_head", "sliding_window", "max_window_layers", "pretraining_tp"}),
                    {}),
}

# Multimodal model_type -> (its text_config model_type, wrapper keys known not to change the language model).
WRAPPERS = {
    "gemma3": ("gemma3_text", frozenset({"boi_token_index", "eoi_token_index", "image_token_index",
                                         "mm_tokens_per_image"})),
    "qwen3_5": ("qwen3_5_text", frozenset({"image_token_id", "video_token_id", "vision_start_token_id",
                                           "vision_end_token_id", "language_model_only"})),
    "qwen3_5_moe": ("qwen3_5_moe_text", frozenset({"image_token_id", "video_token_id", "vision_start_token_id",
                                                   "vision_end_token_id", "language_model_only"})),
    "qwen4_exp": ("qwen4_exp_text", frozenset({"image_token_id", "video_token_id", "vision_start_token_id",
                                               "vision_end_token_id", "language_model_only"})),
    "qwen4_moe": ("qwen4_moe_text", frozenset({"image_token_id", "video_token_id", "vision_start_token_id",
                                               "vision_end_token_id", "language_model_only"})),
    "gemma4": ("gemma4_text", frozenset({"audio_token_id", "boa_token_id", "boi_token_id", "eoa_token_id",
                                         "eoa_token_index", "eoi_token_id", "image_token_id", "video_token_id",
                                         "vision_soft_tokens_per_image"})),
}


def _check_architectures(config: dict, model_type: str) -> None:
    """The head shape assumes a language-model head; a classifier or encoder head would be different tensors."""
    names = config.get("architectures")
    if names is None:
        return
    if (not isinstance(names, list) or len(names) != 1
            or not str(names[0]).endswith(("ForCausalLM", "ForConditionalGeneration"))):
        raise ShapeError(f"{model_type}: architectures {names!r} is not one causal-LM or conditional-generation "
                         "model; only a language-model head is implemented")


def _supported() -> str:
    return ", ".join(sorted([*FAMILIES, *WRAPPERS]))


def _parse_family(raw: dict, model_type: str, vision_tower: bool) -> ModelShape:
    if model_type not in FAMILIES:
        raise ShapeError(f"unsupported architecture: model_type '{model_type}' (supported: {_supported()})")
    parse, neutral, defaults = FAMILIES[model_type]
    c = _Keys(raw, model_type)
    for key, value in defaults.items():
        c.assume(key, value, f"the {model_type} config class default")
    shape = parse(c)
    c.refuse_unread(neutral)
    return dataclasses.replace(shape, vision_tower=vision_tower)


def _parse_wrapper(config: dict, model_type: str) -> ModelShape:
    text_type, neutral = WRAPPERS[model_type]
    wrapper = _Keys(config, model_type)
    text = wrapper.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") != text_type:
        raise ShapeError(f"{model_type}: text_config must be a {text_type} config")
    text = dict(text)
    if "tie_word_embeddings" in config:  # the head lives in the wrapper, so its setting wins only if they agree
        tie = wrapper.flag("tie_word_embeddings")
        if text.setdefault("tie_word_embeddings", tie) != tie:
            raise ShapeError(f"{model_type}: tie_word_embeddings differs between the top level and text_config")
    vision_tower = config.get("vision_config") is not None
    for key, value in config.items():  # a null sub-model config (e.g. audio_config) means there is no such tower
        if key.endswith("_config") and value is None:
            wrapper.read.add(key)
    if vision_tower:
        wrapper.get("vision_config")
    wrapper.refuse_unread(neutral)
    return _parse_family(text, text_type, vision_tower)


def _parse(config: dict, best_effort: bool) -> ModelShape:
    model_type = config.get("model_type")
    if not isinstance(model_type, str):
        raise ShapeError("config.json has no model_type, so its key names cannot be mapped")
    _check_architectures(config, model_type)
    if model_type in WRAPPERS:
        return _parse_wrapper(config, model_type)
    if model_type in FAMILIES or not best_effort:
        return _parse_family(config, model_type, vision_tower=False)
    missing = [key for key in _GENERIC_DENSE_KEYS if key not in config]
    if missing:
        raise ShapeError(f"unsupported architecture: model_type '{model_type}' (supported: {_supported()}); "
                         f"best effort cannot treat it as a generic dense decoder without {', '.join(missing)}")
    _BEST_EFFORT.get().append(f"model_type '{model_type}' is not a known family; it was parsed as a generic "
                              "llama-style dense decoder (full GQA, gated dense MLP), which may be the wrong shape")
    c = _Keys(config, model_type)
    shape = _generic_dense(c)
    c.refuse_unread(frozenset())
    return shape


def parse_config(config: dict, *, best_effort: bool = False) -> ModelShape:
    """A parsed config.json (dict) -> ModelShape, or ShapeError naming what is not understood.

    best_effort=True: config keys no parser understands are ignored with a ShapeWarning instead of refused, and an
    unknown model_type with the standard dense keys is parsed as a generic llama-style decoder, also with a
    ShapeWarning. Either is recorded in ModelShape.assumed. Everything else is still refused."""
    if not isinstance(config, dict):
        raise ShapeError("config.json must be a JSON object")
    notes: list[str] | None = [] if best_effort else None
    token = _BEST_EFFORT.set(notes)
    try:
        shape = _parse(config, best_effort)
    finally:
        _BEST_EFFORT.reset(token)
    if not notes:
        return shape
    for note in notes:
        warnings.warn(f"best effort: {note}", ShapeWarning, stacklevel=2)
    return dataclasses.replace(shape, assumed=shape.assumed + tuple(f"best effort: {note}" for note in notes))


def load_shape(path: str | Path, *, best_effort: bool = False) -> ModelShape:
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ShapeError(f"{path}: config.json must be a JSON object")
    return parse_config(config, best_effort=best_effort)


Parser = Callable[[ConfigKeys], ModelShape]


def register_family(model_type: str, parser: Parser, known_keys: Iterable[str] = frozenset(),
                    defaults: Mapping[str, object] | None = None, *, text_wrapper: str | None = None,
                    wrapper_keys: Iterable[str] = frozenset(), replace: bool = False) -> None:
    """Add model_type to FAMILIES as (parser, known_keys, defaults), exactly like a built-in family.

    parser takes a ConfigKeys and returns make_shape(...); known_keys are config keys known not to change the
    shape; defaults fill keys the config class supplies when config.json leaves them out. text_wrapper registers a
    multimodal wrapper model_type whose text_config is a model_type config, with wrapper_keys the wrapper keys known
    not to change the language model. A model_type already registered (as a family or a wrapper) is refused
    unless replace=True."""
    if not isinstance(model_type, str) or not model_type:
        raise ValueError(f"register_family: model_type must be a non-empty string, not {model_type!r}")
    if not callable(parser):
        raise ValueError(f"register_family: parser for '{model_type}' is not callable")
    if text_wrapper is not None and (not isinstance(text_wrapper, str) or not text_wrapper
                                     or text_wrapper == model_type):
        raise ValueError(f"register_family: text_wrapper {text_wrapper!r} must be a different non-empty model_type")
    if not replace:
        taken = [name for name in (model_type, text_wrapper) if name is not None and (name in FAMILIES
                                                                                      or name in WRAPPERS)]
        if taken:
            raise ValueError(f"register_family: model_type '{taken[0]}' is already registered; pass replace=True "
                             "to override it")
    entry = (parser, frozenset(known_keys), dict(defaults or {}))
    WRAPPERS.pop(model_type, None)
    FAMILIES[model_type] = entry
    if text_wrapper is not None:
        FAMILIES.pop(text_wrapper, None)
        WRAPPERS[text_wrapper] = (model_type, frozenset(wrapper_keys))


def load_family_module(spec: str | Path):
    """Import a Python file (a path, or anything ending in .py) or a dotted module name, for the register_family()
    calls it makes. Any failure is a ShapeError naming the module."""
    path = Path(spec)
    try:
        if str(spec).endswith(".py") or path.is_file():
            if not path.is_file():
                raise FileNotFoundError(f"no such file: {spec}")
            resolved = path.resolve()
            name = f"modelshape_family_{path.stem}_{hashlib.sha1(str(resolved).encode()).hexdigest()[:8]}"
            module_spec = importlib.util.spec_from_file_location(name, resolved)
            if module_spec is None or module_spec.loader is None:
                raise ImportError(f"cannot load {spec} as a Python module")
            module = importlib.util.module_from_spec(module_spec)
            sys.modules[name] = module
            try:
                module_spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(name, None)
                raise
            return module
        return importlib.import_module(str(spec))
    except Exception as e:  # the module is someone else's code: report whatever it raised, by module
        raise ShapeError(f"family module {str(spec)!r}: {type(e).__name__}: {e}") from e
