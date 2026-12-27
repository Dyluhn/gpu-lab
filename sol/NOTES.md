# SOL and modelshape: decisions, rejections, oracles (2026-11-17)

`gpu-lab sol --config <config.json> --machine <machine.json> --phase decode --batch 1 --context 4096 --compute-dtype fp16`
prints the per-rank floor of one step: weight bytes per tensor class, KV/state bytes per attention kind, matmul and
attention FLOPs, indexer scoring FLOPs, link bytes, host-to-card bytes, an optional dispatch floor, the bound, and
the ratio to `--step-ms`. `--json` for tools.
Nothing has a model or machine default. The calibration schema is in `gpu_lab/sol/ceilings.py`'s docstring.

## Decided

- **Shape comes from config.json only, one parser per family keyed by `model_type`** (`gpu_lab/modelshape/families.py`).
  Each parser reads the keys that set the shape; every other key must be on a list of keys known not to change it.
  An unknown key is refused by name. Strict on purpose: an unread key can add tensors, and a wrong count looks
  like a right one. Cost: a harmless new key in a future config is refused until someone lists it.
- **Supported = has a fixture whose count matches.** llama, mixtral, qwen3_moe, deepseek_v3, gemma3 (text),
  qwen3_5 dense and qwen3_5_moe hybrids, qwen4_exp (Qwen3.8-Flash-Next). Anything else:
  `unsupported architecture: model_type '<x>'`.
- **Family defaults are explicit, not silent.** Gemma-3's config.json leaves out `vocab_size`,
  `tie_word_embeddings`, `attention_bias` and `sliding_window_pattern`; transformers fills them from its config
  class. The family table carries those four values, and every one used is listed in `ModelShape.assumed` and
  printed. Llama and Mixtral omit `head_dim`; it is derived as hidden_size / heads, also recorded. The param-count
  oracle confirms vocab and tying (1.41B each); the 5:1 sliding pattern is not checked by any count.
- **Architectures check is generic**: one entry ending in `ForCausalLM` or `ForConditionalGeneration` (an LM
  head). No class names in source.
- **Counted**: main model (embedding, layers, head, final norm). MTP layers separately (`mtp_params`), sharing
  embedding and head. Vision towers not counted (`vision_tower=True`). Quantization scales are not parameters.
- **Active params** = what one token multiplies by: unselected experts out, input embedding table out (a lookup
  reads one row), head in. This is DeepSeek's published convention. Qwen's "3.3B" includes the embedding table.
- **Tensor classes**: attention (projections, their norms, layer norms), dense_mlp (dense MLPs, shared experts),
  router (a MoE's gates: router, its bias, the shared expert's sigmoid gate), experts (routed only), embedding (rows
  looked up), head (output matrix and final norm, read whole even when tied), hyper_connections, indexer, ple,
  ngram (see the qwen4_exp entry). Added **kv** and **state** classes (default 16) beyond the five in the spec:
  cache precision is a first-order lever (fp8 KV, fp32 recurrent state) and has no other place to go.
- **Replicated classes (2026-11-17, second pass)**: router, hyper_connections, indexer and ple weights are whole on
  every tensor-parallel rank (`REPLICATED` in `gpu_lab/sol/model.py`), so their bytes and their matmul FLOPs are not
  divided by TP. **This changed the router for every existing MoE family**: before, the router was in dense_mlp and
  divided by TP, which under-stated per-rank bytes at TP > 1 (Mixtral TP 2: 2 MB per rank, not 1 MB). TP 1 numbers
  are unchanged. Engines replicate the router because every rank must agree on the routing; radiance does.
- **SOL floors** (per rank): weights and caches read once per step; recurrent state also written back (it is
  rewritten every step, same size as the read). KV: full = 2*kv_heads*head_dim*L, sliding = window-capped
  (a prefill chunk sees chunk + window - 1 keys), MLA = (kv_lora_rank + rope dim)*L, whole on every rank; linear =
  fixed state. KV heads fewer than TP ranks are replicated. MoE distinct experts at N tokens =
  E*(1-(1-k/E)^N), uniform routing, stated in every result. Collectives: 2 ring allreduces of 16-bit hidden
  activations per layer. Floor = max(memory, compute, link, dispatch): perfect overlap, so a true lower bound.
- **qwen4_exp (Qwen3.8-Flash-Next), added 2026-11-17.** The MoE hybrid (Gated DeltaNet + gated full attention,
  512 experts top-10, one gated shared expert in every layer) plus three parts, each its own shape field:
  - *Hyper-connections* (`hc_count` 4, `hc_lowrank` 320): the residual stream is 4 x 2,560 = 10,240 wide. Two
    connections per layer (attention side, MLP side), each norm [hc*h] + mix down [lowrank, hc*h] + mix up
    [hc*h, lowrank] + inject [hc, hc*h]; one final mixer with no inject. No layer norms, no final norm.
  - *Indexer* on every full-attention layer: index_qk_proj [(n_heads + kv_heads)*idx_dim, h] + two idx_dim norms.
    SOL: a query attends to the best budget/ratio = 512 blocks of 4 plus the tail, so at most 2,051 keys and every
    key below that; the KV read is `min(L // 4, 512) * 4 + L % 4` tokens. Its own cache, one 16-bit 128-vector
    block key per 4 tokens per layer, is whole on every rank and grows with L. Scoring is 2*heads*idx_dim FLOPs
    per block per query, whole on every rank.
  - *N-gram embedding* on layer `ple_layer_ids` (one-indexed: [2] is layer 1). 16 hash heads ((ngram_size - 1) *
    heads_per_ngram); head i's vocabulary is the i-th prime from `ngram_vocab_size_base` up; the table is their
    sum padded to `make_ngram_vocab_size_divisible_by` (320,001,536 rows of 2,560/16 = 160), checked against the
    checkpoint's 128 shards. `split_ngram_parts` is storage only. GPU-side projections (key [hc*h, ple_dim], value
    [h, ple_dim], three hc*h norms, conv [hc*h, 4]) are class ple, replicated. The table rows are class ngram and
    live in host memory: SOL counts 16 * 160 * bits/8 bytes per token as host-to-card traffic, bounded by the new
    calibration key `host_to_device_gbps` (the name `gpu_lab/calibrate/run.py` already writes), and refuses by name when a
    model has host-side rows and the key is missing. A model without them never needs it.
  - *MTP*: one layer (indexed full attention, MoE, two connections) behind fc_hidden and fc_embedding [h, h],
    pre_fc_norm_hidden [hc*h], pre_fc_norm_embedding [h] and its own mixer. The qwen3_5 glue (2h*h + 3h) does
    not apply. The nested `mtp` block must restate 1 full_attention layer with `hybrid` true, or it is refused.
  - *Assumed*: `attn_output_gate` is absent and taken as true (recorded in `assumed`): q_proj in the checkpoint
    is 2 * 24 * 256 rows. `indexer_kv_heads` other than 1, a budget that is not whole blocks, more than one PLE
    layer, and an unknown key in `text_config` or the `mtp` block are refused by name.
  - Card-to-card collectives unchanged (2 per layer of h-wide activations; they ride in the connection's write).
- **`--compute-dtype` is required** (not in the brief's flag list): it picks which `matrix_tflops` ceiling
  applies, and defaulting it would silently pick a ceiling.
- **Ceilings**: only the `calibration` block is read. Every entry needs value, measured_at, method, commit, or it
  is refused. A missing one SOL needs is refused by name (`stream_gbps not in calibration; run calibrate`). Link
  is needed only at TP > 1, dispatch only with `--dispatches`. Unknown calibration keys are refused (typos).
- **Single-card machines and missing dtypes (2026-12-07).** A calibration without `link_gbps` (one card) runs at
  TP 1; TP > 1 is refused naming `link_gbps` and the TP. A `--compute-dtype` with no `matrix_tflops` entry is
  refused listing the calibrated ones (`fp8 not calibrated on this machine; available: iu8, bf16, fp16`): RDNA 3
  has no fp8 WMMA, so its calibration has no fp8. calibrate records why in an optional
  `calibration.skipped` (also per `calibration_cards.cards[PCI]`), e.g. `{"matrix_tflops.fp8":
  "unsupported_on_gfx11"}`; SOL validates it (metric name -> non-empty reason, never both measured and skipped),
  still treats the metric as absent, and puts the reason in the refusal (`fp8 not calibrated on this machine
  (skipped: unsupported_on_gfx11); available: iu8, bf16, fp16`). Fixture: `tests/fixtures/machine/rdna3-apu.json`
  (illustrative numbers, not measured).
- **Bits are fractional and mixed (2026-12-07).** `--bits experts=3.15,attention=8,kv=8,state=32` (comma lists,
  space-separated words, or repeated flags). Names must be one of the tensor classes above; values finite and
  positive; a class given twice is refused. Fractional bits are an average over the class (scales included).
- **Speculative verify is `--spec-depth N` (2026-12-07)**, the name `contract/` already uses: a decode step in
  which each of the batch's sequences verifies N drafted tokens plus one, M = (N + 1) x batch rows. It differs from
  a prefill chunk of N + 1 in one place: logits (and a final mixer) for every verified row, not only the last. The
  drafter's own cost (an MTP head or a draft model) is not in the step. `contract/` still prices a verify step as
  a prefill chunk of depth + 1, which leaves N x batch rows of logits out of its floor.

## Rejected

- LLM-Viewer import: deleted; the roofline is two divisions.
- Guessing key names across families (e.g. "anything called *experts*"): two families spell the same thing
  differently and one spelling means different things in two families.
- Matching exact `architectures` class names: adds model names to source for no extra safety over the suffix rule.
- (2026-11-17, superseded the same day) refusing `qwen4_exp` by name: replaced by real support, above.
- Treating the n-gram table as card memory: the served engine keeps it in host memory and gathers 16 rows a
  token, so its floor is the host-to-card link, not stream bandwidth over 102 GB of table.
- A serial (sum) floor next to the overlap floor: not requested, and the max is the only true lower bound.

## Oracles (R3)

Exact counts from `https://huggingface.co/api/models/<id>` (`safetensors.parameters`, read 2026-11-17) unless
noted. Vision and MTP splits come from summing tensor shapes in the checkpoints' safetensors headers (range
requests, header bytes only; the Qwen3.8-27B headers were read from the local copy).

| family (fixture) | computed (main + MTP) | exact | source | error |
|---|---|---|---|---|
| Llama-3.1-8B | 8,030,261,248 | 8,030,261,248 | API meta-llama/Llama-3.1-8B | 0 |
| Mixtral-8x7B | 46,702,792,704 | 46,702,792,704 | API mistralai/Mixtral-8x7B-v0.1 | 0 |
| DeepSeek-V3 | 671,026,419,200 + 11,610,068,224 | 682,636,487,424 | API 684,489,845,504 minus MTP's stored copies of embedding and head (2 * 129,280 * 7,168) | 0 |
| Qwen3-30B-A3B | 30,532,122,624 | 30,532,122,624 | API Qwen/Qwen3-30B-A3B | 0 |
| Gemma-3 27B (text) | 27,009,346,304 | 27,009,346,304 | API 27,432,406,640 minus vision_tower 416,866,032 and projector 6,194,304 (headers) | 0 |
| Qwen3.8-27B (dense hybrid) | 26,895,998,464 + 424,699,392 | 27,320,697,856 | local index total_size 55,562,855,904 B / 2 = API 27,781,427,952, minus visual 460,730,096 (headers) | 0 |
| Qwen3.5-35B-A3B (MoE hybrid) | 34,660,610,688 + 844,640,768 | 35,505,251,456 | API 35,951,822,704 minus visual 446,571,248 (headers) | 0 |
| Qwen3.8-Flash-Next (qwen4_exp) | 176,943,899,520 + 2,607,150,848 | 179,551,050,368 | API BF16 179,999,981,424 (+ I64 35) minus visual 448,931,056 (131 headers, rev 812d96e1); local EXL3 headers: same text count | 0 |
| qwen4exp-mini (radiance test checkpoint) | 256,521,024 + 15,615,232 | 272,136,256 | local `models/rad/test/mini-qwen4exp/ckpt/model.safetensors` header: BF16 272,136,256 (+ I64 35) | 0 |

- DeepSeek-V3 FP8 scales: the checkpoint has F32 `weight_scale_inv` tensors (~41.5M values). The API leaves
  them out: its F32 total, 15,104, is exactly the 59 x 256 routing biases. So no adjustment was needed.
- Active params: DeepSeek-V3 36,625,618,432 vs README_WEIGHTS.md "36.6B (including 0.9B for the output Head)":
  0.07%. Qwen3-30B-A3B 3,353,032,704 with the embedding table vs model card "3.3B": that agrees only if Qwen
  truncates (rounding gives 3.4B). The test asserts 3.3B <= x < 3.4B. A 2-digit figure cannot support a 0.5% check.
- Flash-Next per component, against the same HF headers: hyper-connections 640,624,640, indexer 19,663,872,
  n-gram table 51,200,245,760, other PLE 32,839,680, MTP 2,607,150,848, all exact. The 35 I64 values (3 hash
  multipliers, 16 head offsets, 16 head vocabulary sizes) are hash constants, not weights, and are not counted.
- Flash-Next, the local EXL3 count (180,110,557,475 = text 179,551,050,368 + I64 35 + vision 559,507,072) differs
  from the API only in the vision tower, by 110,576,016 = 27 blocks x 4,095,408. That EXL3 build keeps a fused
  bf16 `attn.qkv` [3,456, 1,152] + bias beside the split quantized q/k/v (3,984,768 a block) and pads the vision
  MLP from 4,304 to 4,352 (fc1 48 * 1,152 + 48, fc2 1,152 * 48 = 110,640 a block). The text model agrees exactly.
- Flash-Next's README: "125B with 6B activated, plus 51B n-gram embedding and 4B MTP". Ours: 125.74B main without
  the table, 51.20B table, 2.61B MTP (3.88B if its shared embedding and head are counted, which "4B" suggests).
  Active (head in, embedding and table out) is 6.67B, 6.04B with the head out too; a one-digit figure supports no
  check, so there is no active-params test for it.
- DeepSeek's README says the MTP module is "11.5B unique"; we count 11.61B. The gap is the 0.10B eh_proj, which the
  checkpoint total includes. The checkpoint total agrees exactly.

Fixture provenance (git blob id of config.json, equal to upstream): llama-3.1-8b cccf055d (identical in the gated
meta-llama repo and NousResearch's mirror), mixtral-8x7b de132a80, deepseek-v3 aec35a75, qwen3-30b-a3b 2703739b,
gemma-3-27b-it 11752a47 (identical in gated google and context-labs mirror), qwen3.8-27b 706cebd7,
qwen3.5-35b-a3b 2fd92bfc, qwen3.8-flash-next 491017e9 (equal to upstream at revision 812d96e1, re-checked
2026-11-17). qwen4exp-mini 93cf7a4a is radiance's local test checkpoint's config.json, copied byte for byte.

## SOL oracles for qwen4_exp (R6; hand arithmetic in `tests/test_sol_model.py`)

Flash-Next fixture, decode, batch 1, all classes 16 bits, fixture machine (host to device 20 GB/s).

| quantity | value | what it shows |
|---|---|---|
| weight bytes, L 4,096, TP 1 | 13,342,595,840 | every card-resident weight but the unrouted experts (no final norm; mixer instead) |
| weight bytes, TP 2 | 7,427,463,552 | sharded 5,915,132,288 params halve, replicated 756,165,632 do not |
| hyper_connections bytes, TP 1 and TP 2 | 1,281,249,280 both | replicated |
| Mixtral router bytes, TP 2 | 2,097,152 | the router fix for existing MoE families |
| full-attention KV, L 2,051 | 50,405,376 | dense up to budget + ratio - 1 |
| full-attention KV, L 1,000,000 | 50,331,648 | capped: 2,048 keys (512 blocks, no tail) |
| block keys, L 1,000,000, TP 1 and TP 2 | 768,000,000 both | grows with L; whole on every rank |
| indexer scoring, L 4,096 | 12,582,912 FLOPs | 1,024 blocks * 2 * 4 heads * 128 * 12 layers |
| attention FLOPs, L 1,000,000 | 773,849,088 | indexed layers stop growing; linear layers fixed |
| n-gram host bytes per token | 5,120 (2,560 at 8 bits) | 16 rows * 160 * 2 bytes |
| host floor | 0.000256 ms | 5,120 B / 20 GB/s |
| Llama without `host_to_device_gbps` | runs, host 0 ms | negative control: no host-side component, no need |

## Open

- Indexed attention in a prefill chunk: the KV read is counted as the last query's selection (exact at decode, a
  lower bound in prefill, where queries keep different blocks and the union is data-dependent). The indexer's
  rolling tail (at most 3 raw 128-vectors per layer per sequence) is not counted.
- Host-side n-gram gather: only the host-to-card bytes are bounded. The host's own random reads of 16 rows of
  320 bytes a token are not, and ranks behind one shared host link would contend; `host_to_device_gbps` is
  what one rank sees.
- Per-layer norm vectors (and q/k norms) under TP are still divided by TP like the rest of the attention class;
  engines replicate them. They are hidden- or head-sized: a few MB per rank at most on the fixtures, against GBs
  of weights. Flash-Next has no layer norms (its connection norms are replicated).
- The per-class bits are averages. Per-tensor sizes from the quantized artifact are spec open question 6.
- Not counted in the floor: KV writes for new tokens, logits gather under TP, the embedding allreduce, norm and
  activation FLOPs. All are small next to what is counted, and leaving them out keeps the floor a lower bound.
