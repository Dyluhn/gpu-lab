"""The normalized shape of a transformer and the parameter counts that follow from it.

Everything here is a pure function of the dataclasses; parsing config.json lives in families.py.
All MLPs are gated (gate, up and down matrices): every supported family uses one.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GQA:
    """Grouped-query attention, full or sliding-window. MHA and MQA are n_kv_heads = n_heads and 1."""
    n_heads: int
    n_kv_heads: int
    head_dim: int
    window: int | None      # None = every earlier token is visible
    output_gate: bool       # q_proj also emits a per-channel gate on the attention output (twice the rows)
    qk_norm: bool           # per-head RMSNorm vectors on q and k
    k_eq_v: bool = False    # no v_proj: the values are the k projection (normed apart), so one kv matrix, not two

    @property
    def kind(self) -> str:
        return "full" if self.window is None else "sliding"


@dataclass(frozen=True)
class MLA:
    """Multi-head latent attention: the cache holds one compressed latent plus a shared rope key per token."""
    n_heads: int
    q_lora_rank: int | None  # None = q is projected straight from the hidden state
    kv_lora_rank: int
    qk_rope_head_dim: int
    qk_nope_head_dim: int
    v_head_dim: int

    kind = "mla"


@dataclass(frozen=True)
class GatedDeltaNet:
    """Linear (recurrent) attention: a fixed-size state per sequence instead of a KV cache."""
    n_k_heads: int
    n_v_heads: int
    k_head_dim: int
    v_head_dim: int
    conv_kernel: int        # depthwise causal conv over q, k and v

    kind = "linear"

    @property
    def conv_dim(self) -> int:
        return 2 * self.n_k_heads * self.k_head_dim + self.n_v_heads * self.v_head_dim

    @property
    def state_elements(self) -> int:
        """Per sequence: one k_head_dim x v_head_dim matrix per value head, plus the conv's tail."""
        return self.n_v_heads * self.k_head_dim * self.v_head_dim + self.conv_dim * (self.conv_kernel - 1)


@dataclass(frozen=True)
class Indexer:
    """Sparse attention on a full-attention layer. A small projection caches one compressed key per
    compress_ratio tokens (a block key) and scores every complete block for each query; the attention then reads
    the best budget // compress_ratio blocks plus the incomplete tail. That is every key up to
    budget + compress_ratio - 1 of them, and never more."""
    n_heads: int
    n_kv_heads: int
    head_dim: int
    budget: int
    compress_ratio: int

    @property
    def dense_up_to(self) -> int:
        return self.budget + self.compress_ratio - 1


@dataclass(frozen=True)
class HyperConnections:
    """The residual stream is `streams` hidden states wide. Each block reads it through a connection (a norm over
    the whole stream and a low-rank mix down to one hidden state and back) and writes into every stream with its
    own inject gain. A final mixer, with no inject, reads the stream for the head. They replace the layer norms
    and the final norm."""
    streams: int
    lowrank: int


@dataclass(frozen=True)
class NGramEmbedding:
    """Hashed n-gram embeddings added into the stream at one layer. Each token gathers one row from each of
    `heads` hash vocabularies that share one table; the rows together are embed_dim wide and are projected into
    the stream by a key and a value projection, three stream-wide norms and a depthwise conv."""
    heads: int
    table_rows: int      # every head's vocabulary together, padded
    embed_dim: int       # one row is embed_dim // heads
    conv_kernel: int
    stream_width: int    # the hyper-connection stream it writes: streams * hidden

    @property
    def row_dim(self) -> int:
        return self.embed_dim // self.heads


@dataclass(frozen=True)
class DenseMLP:
    intermediate: int


@dataclass(frozen=True)
class MoE:
    n_experts: int
    top_k: int
    expert_intermediate: int
    shared_intermediate: int  # all shared experts together; 0 = none
    shared_gate: bool         # a hidden -> 1 sigmoid gate scales the shared expert's output
    router_bias: bool         # a per-expert bias added to routing scores
    router_scales: bool = False  # a per-channel scale on the router's input and a per-expert scale on its weights


@dataclass(frozen=True)
class Layer:
    attention: GQA | MLA | GatedDeltaNet | None  # None = this layer has no attention
    mlp: DenseMLP | MoE
    n_norms: int                            # hidden-sized norm vectors in the layer
    hyper: HyperConnections | None = None   # its attention and its MLP each sit behind one connection
    indexer: Indexer | None = None          # on full GQA only
    ngram: NGramEmbedding | None = None
    scalars: int = 0                        # loose scalar weights in the layer (e.g. a residual scale)


@dataclass(frozen=True)
class ModelShape:
    model_type: str
    vocab_size: int
    hidden_size: int
    tied_embeddings: bool
    layers: tuple[Layer, ...]
    mtp_layers: tuple[Layer, ...]  # multi-token-prediction layers, not part of a normal forward pass
    mtp_extra_params: int          # MTP glue outside its layers (input projection, norms)
    head_mixer: HyperConnections | None  # the head reads the stream through a final mixer, not a final norm
    vision_tower: bool             # the checkpoint has one; it is not part of this shape
    assumed: tuple[str, ...]       # family defaults used for keys absent from config.json


def attention_params(attention: GQA | MLA | GatedDeltaNet | None, hidden: int) -> int:
    if attention is None:
        return 0
    if isinstance(attention, GQA):
        q = attention.n_heads * attention.head_dim
        kv = attention.n_kv_heads * attention.head_dim
        q_rows = 2 * q if attention.output_gate else q
        kv_matrices = 1 if attention.k_eq_v else 2
        norms = 2 * attention.head_dim if attention.qk_norm else 0
        return hidden * q_rows + kv_matrices * hidden * kv + q * hidden + norms
    if isinstance(attention, MLA):
        qk_head = attention.qk_nope_head_dim + attention.qk_rope_head_dim
        q_out = attention.n_heads * qk_head
        if attention.q_lora_rank is None:
            q = hidden * q_out
        else:  # down-projection, its norm, up-projection
            q = hidden * attention.q_lora_rank + attention.q_lora_rank + attention.q_lora_rank * q_out
        kv_up = attention.n_heads * (attention.qk_nope_head_dim + attention.v_head_dim)
        kv = (hidden * (attention.kv_lora_rank + attention.qk_rope_head_dim) + attention.kv_lora_rank
              + attention.kv_lora_rank * kv_up)
        return q + kv + attention.n_heads * attention.v_head_dim * hidden
    if isinstance(attention, GatedDeltaNet):
        value_dim = attention.n_v_heads * attention.v_head_dim
        return (hidden * attention.conv_dim            # fused q, k, v projection
                + hidden * value_dim                    # output gate projection
                + 2 * hidden * attention.n_v_heads      # per-head decay and write-strength projections
                + attention.conv_dim * attention.conv_kernel
                + 2 * attention.n_v_heads               # per-head decay constant and its bias
                + attention.v_head_dim                  # gated output norm, shared by heads
                + value_dim * hidden)
    raise TypeError(f"unknown attention {attention!r}")


def indexer_params(indexer: Indexer | None, hidden: int) -> int:
    """One projection to every indexer head (queries and keys), then a norm on each side."""
    if indexer is None:
        return 0
    return (indexer.n_heads + indexer.n_kv_heads) * indexer.head_dim * hidden + 2 * indexer.head_dim


CONNECTIONS_PER_LAYER = 2  # one in front of the attention, one in front of the MLP


def connection_params(hyper: HyperConnections, hidden: int, inject: bool = True) -> int:
    """Norm over the stream, mix down to the low rank and back up, and one inject gain row per stream."""
    width = hyper.streams * hidden
    return width + 2 * hyper.lowrank * width + (hyper.streams * width if inject else 0)


def hyper_params(layer: Layer, hidden: int) -> int:
    return 0 if layer.hyper is None else CONNECTIONS_PER_LAYER * connection_params(layer.hyper, hidden)


def ple_params(ngram: NGramEmbedding | None, hidden: int) -> int:
    """The n-gram block's projections into the stream, its three norms and its conv; the table is apart."""
    if ngram is None:
        return 0
    width = ngram.stream_width
    return width * ngram.embed_dim + hidden * ngram.embed_dim + 3 * width + width * ngram.conv_kernel


def ngram_table_params(ngram: NGramEmbedding | None) -> int:
    return 0 if ngram is None else ngram.table_rows * ngram.row_dim


def expert_params(moe: MoE, hidden: int) -> int:
    return 3 * hidden * moe.expert_intermediate


def router_params(mlp: DenseMLP | MoE, hidden: int) -> int:
    """A MoE's gates: the router (and its bias) and the shared expert's sigmoid gate. Their outputs are a few
    numbers per token that every tensor-parallel rank needs whole."""
    if isinstance(mlp, DenseMLP):
        return 0
    return (mlp.n_experts * hidden + (mlp.n_experts if mlp.router_bias else 0)
            + (hidden if mlp.shared_gate else 0) + (hidden + mlp.n_experts if mlp.router_scales else 0))


def every_token_mlp_params(mlp: DenseMLP | MoE, hidden: int) -> int:
    """MLP weights every token uses: a dense MLP, or a MoE's gates and shared experts."""
    if isinstance(mlp, DenseMLP):
        return 3 * hidden * mlp.intermediate
    return 3 * hidden * mlp.shared_intermediate + router_params(mlp, hidden)


def routed_params(mlp: DenseMLP | MoE, hidden: int) -> int:
    return mlp.n_experts * expert_params(mlp, hidden) if isinstance(mlp, MoE) else 0


def layer_params(layer: Layer, hidden: int) -> int:
    return (attention_params(layer.attention, hidden) + layer.n_norms * hidden
            + every_token_mlp_params(layer.mlp, hidden) + routed_params(layer.mlp, hidden)
            + hyper_params(layer, hidden) + indexer_params(layer.indexer, hidden)
            + ple_params(layer.ngram, hidden) + ngram_table_params(layer.ngram) + layer.scalars)


def embedding_params(shape: ModelShape) -> int:
    return shape.vocab_size * shape.hidden_size


def _final_params(shape: ModelShape) -> int:
    """The final norm, or the final mixer that takes its place when the stream has hyper-connections."""
    if shape.head_mixer is None:
        return shape.hidden_size
    return connection_params(shape.head_mixer, shape.hidden_size, inject=False)


def head_params(shape: ModelShape) -> int:
    """The output projection plus the final norm or mixer. A tied head reuses the embedding table."""
    matrix = 0 if shape.tied_embeddings else shape.vocab_size * shape.hidden_size
    return matrix + _final_params(shape)


def total_params(shape: ModelShape) -> int:
    """Main model only: no MTP layers, no vision tower."""
    layers = sum(layer_params(layer, shape.hidden_size) for layer in shape.layers)
    return embedding_params(shape) + layers + head_params(shape)


def active_params(shape: ModelShape) -> int:
    """Weights one token's forward pass multiplies by: unselected experts, the embedding table and an n-gram
    table are out (a lookup reads rows), the output head is in, tied or not."""
    hidden = shape.hidden_size
    total = shape.vocab_size * hidden + _final_params(shape)
    for layer in shape.layers:
        total += layer_params(layer, hidden) - routed_params(layer.mlp, hidden) - ngram_table_params(layer.ngram)
        if isinstance(layer.mlp, MoE):
            total += layer.mlp.top_k * expert_params(layer.mlp, hidden)
    return total


def mtp_params(shape: ModelShape) -> int:
    """MTP layers and glue; the embedding and head they share with the main model are not counted again."""
    return shape.mtp_extra_params + sum(layer_params(layer, shape.hidden_size) for layer in shape.mtp_layers)
