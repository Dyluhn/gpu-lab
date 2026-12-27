# The serving contract

To check a running server, use `gpu-lab contract run`. The presets `fast`,
`full` and `soak` ship with the package, along with `vllm`, `llamacpp`,
`radiance` and `minimal_http_only` metrics maps. You can also pass file paths.
For an editable, small API check, see the [server workflow](../docs/WORKFLOWS.md#contract).

```sh
gpu-lab contract run --url http://127.0.0.1:8000 --model MODEL_ID \
  --contract fast --metrics-map vllm --out runs/fast --json
```

Add `--config`, `--machine` and `--compute-dtype` for the efficiency checks.
A run with missing coverage can return `3`. The separate `gpu-lab radiance contract`
command manages release-specific server passes.

A kernel or engine change is not done until it holds at every operating point a serving engine is assumed to
handle, not only the one it was tuned at. This directory makes that a gate: a contract file lists the points and the
bars, a runner measures each point against a live OpenAI-compatible server, and a verdict is computed by rule.
Nothing here needs a person to remember to look at C=4.

## Why (the failures this exists to make impossible)

| what kept happening | the requirement | the check |
|---|---|---|
| C=1 fast, C=4 slow: a kernel tuned at one batch size drops to another tile, the reference library or no graph at the next | every C from 1 to 8, then 12/16/24/32/max, each judged against its own speed-of-light floor, every decode step replaying a recorded graph | `decode` cells: efficiency >= floor, the **cliff rule** between neighbours, `graph_replay` |
| prefix caching on in the config, never hit (or hit and wrong) | a repeated prefix hits, is fast, and gives the same answer | `cache` |
| fluent but drifting output only at concurrency (cross-request KV leaks, M-dependent numerics) | a sequence's greedy output in a batch of every contract size equals its output alone | `invariance` |
| long contexts fall off a different path (split-K counts, page edges, windows, sparse-attention budget, RoPE past native length) | decode holds its efficiency at every depth, edges included | `context` cells, model edges from config.json |
| odd prompt lengths, the last partial chunk, prefill starting at an offset | prefill correct and efficient at awkward lengths | `prefill` cells, `cache` (a hit prefills from an offset) |
| decoders stall while a long prefill runs | bounded inter-token latency beside a prefill | `prefill.beside_decode` |
| fast paths that only implement greedy | the standard request features work | `features` |
| a mean that hides a 6 s stall | p99 inter-token latency per cell | `decode.p99_over_p50` |
| an engine short of KV preempts and recomputes a request wrongly, or errors or hangs instead of preempting | output recomputed after a preemption equals output alone | `preemption` (against a small-KV server variant) |
| a cancelled request leaks its KV; "C=4 gets worse over a session" | cancel frees everything | `cancel` |
| slow over hours: throughput and latency drift, KV that never comes back, requests that stick or start failing | half an hour of mixed load holds its first window's speed, drains clean and answers the same | `soak` (`soak.yaml`) |
| a check that cannot fail looks exactly like coverage | every check has a control that makes it fail | `tests/test_contract_controls.py`, against `fake_server.py` |

## Layers

- **Engine layer** (`gpu_lab/contract/engine/`, engine-agnostic): `gpu-lab contract` talks to any OpenAI-compatible
  server over HTTP. It does not start servers. Engine-specific metric names come from a metrics map file
  (default: the vLLM names, which radiance also exports).
- **Kernel layer** (`radiance/kernel_contract.py`, radiance-only): runs rad-kbench at the contract's batch sizes and
  checks every resolved kernel: no failures, no out-of-bounds writes, no case that fell back to the reference library
  on the card, and a passing device case at every served contract batch size for each swept op and key (`M` or
  `q_len`). A **not-served** size has no coverage cell and is listed in `result.json` under `not_served`, with its
  op, key, value, why and evidence. There are two rules: the run at exactly `--max-tok N` ran the op but its largest
  value was below N (a declared band cap, `why: band`); or every case at the size was an oracle refusal and none
  ran on the device (`why: reference refused`). Without this evidence a missing size stays `untested`; the runner
  repeats rad-kbench with `--max-tok N` for sizes still untested. A largest `M` equal to S x (spec depth + 1) is
  ambiguous: the declaration at S sequences can cap row-per-sequence ops even when a server with more sequences
  serves larger batches. Larger sizes stay `untested`, with a reason asking for `--max-seqs`.
  `gpu-lab radiance kernels --max-seqs N` forwards the sequence count on every run when explicitly given; its default is 8,
  stock rad-kbench 2.1.0's fixed value, which is not forwarded. `--tp N` (default 1, forwarded only above 1) declares
  rank 0's shard shapes for N-card tensor parallelism on the selected benchmark card. Both require positive integers
  and a patched rad-kbench; stock rejects the flags and the gate reports a crash. The result records both values
  under `kbench`. `--overlay DIR` mounts each regular file under DIR's required, nonempty `opt/radiance/` read-only
  at the matching container path; a missing or empty overlay is refused before any lock. `overlay.json` beside
  the result records its path and each mounted file's sha256. Offline `radiance/kernel_contract.py judge` accepts
  `--max-seqs`, `--spec-depth`, `--machine PATH`, and `--card PCI` and infers max_tok from `maxtok-N.txt` filenames only.
  It reads the Speed table from each stdout file's sibling `.md` report. Missing reports leave that run's
  device speed cells `untested` (`no --bench report`); malformed Speed evidence is refused with its line number.
  Per-row invariance (row i of an M-row call equals that row alone) is not a kernel cell: rad-kbench cannot compare
  one row across M, so it is judged end to end by the engine layer's `invariance` check at every contract batch size.
- **Wiring** (`gpu_lab/radiance/gpulab.py`): `gpu-lab radiance contract` starts radiance through the speed-pass harness (same locks,
  hygiene, clocks and kernel-log verdict as a speed pass) and runs the engine layer as the pass's only step. On a
  2.x release one command runs every server variant a tier needs and exits with their merged verdict ("Tiers").

## The contract file

`contract/contracts/full.yaml` (release gate), `fast.yaml` (every change) and `soak.yaml` (the soak tier: only the
`soak` section, no `kernel`). Keys, all required unless marked:

- `contract: 1` (schema version; any other is refused), `name`, `tier` (`fast` | `full` | `soak`).
- `not_in_tier` (optional): checks this tier does not ask for because another tier's file measures them (fast:
  `[soak]`). A listed check has no section; an unknown name, or a listed check that has one, is refused.
- `engine.decode`: `concurrency` (ints and the word `max` = the server's max-num-seqs), `prompt_tokens`, `tokens`,
  `warm_tokens`, `min_efficiency`, `cliff_points`, `throughput_drop`, `p99_over_p50`,
  `graph: {min_fraction, max_recorded}`.
- `engine.spec` (optional): `concurrency`, `min_efficiency`, `cliff_points`, `throughput_drop`. Run only when the
  runner is given `--spec-depth N > 0`.
- `engine.context`: `lengths` (ints and `max` = the server's max model length), `model_edges` (bool), `tokens`,
  `min_efficiency`, `cliff_points`.
- `engine.prefill`: `lengths`, `min_efficiency`, `cliff_points`, `beside_decode` (optional: `decoders`,
  `prompt_tokens`, `max_itl_ratio`).
- `engine.cache`: `prefix_tokens`, `max_hit_ttft_ratio`, `evict_prefixes`.
- `engine.invariance`: `batch` (a list of batch sizes >= 2 and `max`; one int reads as a list of one),
  `prompt_tokens` (optional list of prompt lengths), `tokens`, `tie_nats`, `max_logprob_delta`.
- `engine.preemption`: `requests`, `prompt_tokens`, `tokens`, `tie_nats`, `max_logprob_delta`, `max_kv_tokens`.
- `engine.determinism`: `repeats`, `tokens`.
- `engine.features`: a list from `completions chat max_tokens stop n logprobs chat_logprobs seed stream stream_usage
  utf8 json_schema tools`.
- `engine.cancel`: `streams`, `rounds`, `settle_s`.
- `engine.soak`: `duration_s`, `concurrency`, `prompt_tokens` (each >= 16), `tokens`, `windows` (>= 2),
  `max_throughput_drift`, `max_itl_drift`, `max_kv_growth`, `settle_s`. Only `soak.yaml` has it. Fast lists it under
  `not_in_tier`; full leaves it out, so full alone is `incomplete` until merged with a soak run.
- `kernel` (optional: an engine-only tier leaves it out, and the kernel layer refuses that file): `m_points`,
  `spec_concurrency`, `min_efficiency` (a number in `(0, 1]`), `bench_flush_mib` (a positive integer).
  Fast and full both require efficiency >= 0.6 and use a 256 MiB rotation footprint.


Every kernel run adds `--bench --bench-flush 256 --report <out>/<name>.md`, including the base and
`maxtok-N` runs. Speed is a separate cell for each device case at a contract `M` or `q_len`, identified by
op, size, kernel and operands. Repeated cases use the median device time across runs. Host rows have no speed
cell. The floor in microseconds is `max(launch_floor_us, bytes / (stream_gbps * 1000),
flops / (matrix_tflops * 1000000))`; efficiency is floor / device time. The launch floor is the least
back-to-back value any of the gate's runs reports (one 27B gate's 15 runs read 2.19-2.23 us; a run's own could sit
above a kernel timed in another). Stream and matrix ceilings come only from the benchmark card's measured entries at
`calibration_cards.cards[PCI]` in the machine JSON, validated by `sol.ceilings`. Evidence records the card's PCI,
each used ceiling's value and measurement date. The top-level `calibration.stream_gbps` is the slowest card's
bandwidth, appropriate for a tensor-parallel step waiting on its slowest rank; a kernel on a faster single card
must use that card's own ceiling. There is no fallback to the top-level calibration. The serving runner's `--card
PCI` does the same for a single-card server (refused with `--tp` 2 or more).
`gpu-lab radiance kernels` passes `--machine PATH --card PCI` when the machine file declares `kernel_card`; without
that explicit PCI selection it passes neither, since a visibility index alone cannot establish the mapping.
Direct `run` and `judge` require both options for speed. Missing card measurements, a required ceiling,
`--card`, or `--machine` leaves every speed cell untested. The selected card must supply `stream_gbps`,
`matrix_tflops.iu8`, and `matrix_tflops.bf16`. A cell never passes without a modelled floor.

An efficiency above `1 + max(ci_pct, 1) / 100` fails with the serving gate's `FLOOR_ABOVE` reason: the time is
below the physical floor beyond the case's own interval and the 1% a ceiling's own measurement carries (calibrate
records a median, not its spread; rad-kbench prints intervals to 0.1%). Otherwise efficiency below
`min_efficiency` fails, except where the floor is bytes-only (a compute term not modelled): such a floor is a
lower bound, so it can show a kernel is fast (pass) but not that one is slow (untested, with the efficiency in
the reason). The rest pass. Evidence includes device time, interval, launch floor, floor and winning bound
(launch/bytes/compute), bytes and their source, FLOP count, used ceilings and measurement dates, and notes.
The existing verdict order remains fail > incomplete > pass.

The byte and compute rules are deliberately limited (storage widths: bf16/f16 2, f32 4, i8/fp8 1 byte;
unknown widths stay untested):

| Op | Bytes source | Compute term |
|---|---|---|
| `embed_lookup` | model: `M*n_embd*width(dtype) + 4*M` (rows read and ids; the M written rows are a small output a cache absorbs) | none |
| `gather_rows` | model: `M*n*width(dtype) + 4*M` | none |
| `gemm_nt_q` | operands | `2*M*N*K`, `i8a8*` uses measured `matrix_tflops.iu8`; other dtypes untested |
| `gemm_nt`, `gemm_nt_bias` | operands | `2*M*N*K` at bf16; other dtypes untested |
| `logits_gemm` | operands | `2*M*n_vocab*n_embd` at the faster of bf16 and iu8 (a head may be stored quantised) |
| `attn_paged` | operands | none below the bf16 matrix/stream ridge (`gqa*q_len*4/(2*width(kv_dtype))` FLOP/byte); at or above it the floor is bytes-only, a lower bound, because the cases' context lengths are absent |
| `add`, `cast`, `rmsnorm`, `layernorm`, `gdn_gated_rmsnorm`, `qk_norm_rope_gate`, `rope_table`, `sample_argmax`, `sample_pick`, `sample_minp`, `sample_topp`, `sample_xtc` | operands (full read/write once) | none: elementwise/reduction |
| `gdn_chunk_scan`, `gdn_kkt_solve`, `attn_dense` | operands | not modelled: bytes-only lower bound |
| `rmsnorm_had_quant_i8g`, `gated_had_quant_i8g`, `gate_had_quant_i8g`, `had_quant_act_i8g`, `gdn_conv_prep`, `sample_topk`, `sample_logprobs`, `sample_typical`, `sample_dry`, `sample_ngram_ban`, `sample_merge_topk` | operands | not modelled (OPS.md specifies butterflies, convolution, selection/sorting or history searches): bytes-only lower bound |
| `scatter_rows`, `kv_store` | no byte model for the part of the table touched | untested |
| any other op | no floor rule | untested |

Before those models, a device row with no time is untested with its note, and any `restore` note makes it
untested: in-place operands are restored before each launch and stay in the cache, so the time is not a memory
time. Missing operands or required geometry also stays untested, with the op and reason.

`operands` is allocated bytes, not necessarily bytes touched: an embedding/gather reads selected rows, so using
the whole allocated table would invent an impossible floor. Dense ops use the reported allocation only where
the rule assumes every operand is read or written in full once. rad-kbench rotates weights and every input of `--bench-flush` MiB / 32 or more over copies spanning the flush, so
those come from memory; smaller inputs stay warm, as the previous op leaves them. The contracts use 256 MiB
(rad-kbench's default): inputs of 8 MiB or more are read cold. A larger flush raises that threshold with it (at
1024 MiB, 32 MiB), and on the 27B a 1024 MiB run left `sample_argmax`'s 30 MiB of logits in cache, 2.5x faster
than its floor; the weights were cold at either size (the largest GEMM took 266.6 us at both). A row whose
floor is bytes-bound on operands totalling less than the report's threshold may read them from cache, so its
floor may be above the true one: it fails below the bar but is never passed or failed as faster than its floor
(untested). The 171.40 MiB / 266.58 us fixture row was compared with the wrong, slowest-card
629.272129 GB/s ceiling, giving a 285.61 us floor and efficiency 1.0714. Using its card's 673.740669 GB/s
ceiling gives a 266.76 us floor and efficiency 1.000669, inside the 1% tolerance: the kernel runs at its card's
ceiling and passes. The regression records both results; it does not infer a cache problem. Restored operands remain untested regardless of flush.

Any section absent from `engine` is not run and is reported as one `untested` cell, which another run's cells of
that check cover when the results are merged (`spec`, being optional, and a check listed in `not_in_tier` are simply
not asked for); `soak.yaml` leaves out every check but soak, so alone it is `incomplete` and merged with full's
result it is covered; a key the runner does not know, a missing key in a present section and a value of the wrong type are
refused by their path, e.g. `engine.decode.cliff_pointz` (a misspelled bar must not silently become "no bar"). The
engine layer validates `kernel` but does not run it; that is the kernel layer's.

## How each check measures and judges

Every check returns cells. A cell is one rule judged at one point (`decode`, `C=4`, `cliff`). Its `status` is one of
`pass`, `fail`, `skip` (could not run, with a reason) or `untested` (the contract asks for it, nothing here measured
it, with a reason). A skipped or untested cell is never counted as passed. A request the server refuses or a check
that crashes is a `fail` with the request and the answer in the reason.

An efficiency cell's evidence says what bounds its floor: `floor_ms`, `bound` (memory, compute, link, host or
dispatch), the component times `memory_ms`, `compute_ms`, `link_ms`, `host_ms`, `dispatch_ms`, and `floor_serial_ms`
= max(memory, compute) + link + host, the floor if the engine cannot overlap its collectives and host transfers with
the rest (evidence only: the rule judges `floor_ms`). A two-card prefill behind a slow link reads as `bound: link`.

**A tensor-parallel server judged at a stated link** (`--project-link-gbps G`; gpu-lab radiance contract passes it for a TP
pass from the machine file's `project_link_gbps`). Every efficiency cell then judges a projected step: measured -
B / link_gbps + B / G, where B is what the server says it moved over the link in that step (metrics map
`link_bytes`, rank 0's all-reduce bytes; the SOL model's link bytes when it says nothing), link_gbps the measured
ceiling; against the floor priced at G. Throughput cells use the same projected step. The evidence keeps both: the
cell's `measured_ms` and floor at the measured link, and `projected` (`projected_ms`, the floor, bound and link time
at G, B and where it came from). It assumes the all-reduce is serial with compute and runs at the measured ceiling.
Where it overlaps compute, taking its whole time out over-corrects: a projected step not above the floor at G is
`skip`, saying so, never a pass. What it cannot say: whether the engine's all-reduce kernel itself reaches G on a
link that fast; that needs a run on one.

Neighbours, for the cliff and throughput rules, are consecutive points in the contract's order (context: in depth
order, edges included); a point with no value is compared past, to the nearest earlier point that has one. A point
past what the server was configured for (C above its max-num-seqs, a depth past its max model length) is `skip`, so a
server configured smaller than the contract asks is `incomplete`, never `pass`.

Length forcing: at start the runner sends one request with `ignore_eos: true`. If the server takes it, every request
carries it and a request that still ends early is a `fail`; if the server refuses the key (400/422), requests rely on
a long-generation prompt and an early end is a `skip`. `result.json` records which (`server.ignore_eos`).

Exact-length prompts: a list of token ids as `prompt` when the server takes one (probed at start), else text of
corpus words that are one token each, after measuring once how many tokens the server adds (a BOS) and checking that
the count grows by one a word. Either way each request's `usage.prompt_tokens` must equal the length, or the cell is
`skip`. The first tokens are chosen by a per-run nonce, so prompts share no cache block unless a check means them to.

- **decode**: for each C, C streaming completions with distinct prompts of `prompt_tokens`, greedy, `tokens` each,
  `ignore_eos`-style length forcing where the server allows it (else a prompt that does not end early). The window
  starts when every request has produced `warm_tokens` and ends when the first request finishes. Per cell: aggregate
  tok/s in the window (a chunk counts as usage.completion_tokens over the chunk count, so a spec step's several tokens
  count); each request's inter-token gaps, p50 and p99 (the cell holds the worst request's ratio); step time = the
  engine's decode-step counter delta within the window when the metrics map names one (`decode_steps`, and
  `decode_step_seconds` if exported), else the median inter-token gap. The closing counter read starts
  one to eight chunks early so that the server can respond while all streams are active. Each JSON route
  is fetched once per snapshot. If either read falls outside the shared window, GPU Lab discards the
  deltas, uses the median gap for timing and marks mapped graph checks as skipped. Throughput and gap
  statistics still use the full window. Efficiency = SOL decode floor
  (batch C, context = prompt + midpoint of the window) / step time, when `--config` and `--machine` are given; without
  them efficiency and cliff cells are `skip` ("no SOL inputs (--config/--machine)"). Rules: efficiency >=
  `min_efficiency`, and an efficiency above 1 fails ("floor above measured: a ceiling, the bits or the workload is
  wrong"); between neighbouring cells efficiency drops by at most `cliff_points`; aggregate tok/s does not fall by
  more than `throughput_drop`; p99/p50 <= `p99_over_p50`; `graph_replay`: of the decode steps the engine counted in
  the window (metrics map `decode_steps`, or `graph_passes` when the engine counts passes, per rank and drafts
  included), the share that ran a recorded device graph, replayed (`graph_steps`) or being recorded
  (`graph_recorded`), is >= `graph.min_fraction` (an engine that falls back to eager launch at some C is slow there
  and nowhere else); `graph_rerecord`: the share that was recording is <= `graph.max_recorded` (a graph recorded
  again every step passes `graph_replay` and replays nothing). Without the counters (not mapped, or the server
  exports no such series) each rule is one `untested` cell at point `*` naming the missing key, never a pass. A C above the server's max-num-seqs is `skip`; `max`
  without `--max-num-seqs` is `skip`. In a run with `--spec-depth`, decode and context efficiency and cliff cells
  are `skip`: plain decode steps are judged in the run without it, and the two results are merged. A spec step
  emits up to depth + 1 tokens, so there each request decodes (depth + 1) x `tokens` and the window opens after
  (depth + 1) x `warm_tokens`: the same steps as a run without it (else at high C the first requests finish before
  the last are warm). p99/p50 and throughput are still judged with spec on (gaps are per arrival; a stalled verify
  step shows there).
- **spec**: like decode at `spec.concurrency` (prompt, tokens and warm-up from `engine.decode`); the SOL floor is the
  verify step (batch C, depth+1 new tokens each, SOL's prefill phase); step time as in decode, where a chunk is one
  verify step. Then decode's neighbour rules over the spec series, from spec's own bars: efficiency drops by at
  most `cliff_points` between neighbouring C, aggregate tok/s falls by at most `throughput_drop` going up in C.
  Without `--spec-depth N > 0` its cells are `skip`.
- **context**: one sequence at each depth (a prompt of exactly that many tokens; `max` = the server's max model length
  minus `tokens`; model edges included; a depth whose prompt plus `tokens` exceeds the max model length is `skip`);
  decode `tokens`; efficiency (floor at batch 1, context = depth + tokens/2) and cliff over depth as above. Model edges
  (from `--config`; without it one `skip` cell): for every sliding window W, W-1/W/W+1; for a sparse-attention indexer,
  the depth where the KV a query reads stops growing (modelshape's `dense_up_to` = budget + compress_ratio - 1, which
  is B+3 for blocks of 4) -1/0/+1; the native context before RoPE scaling (`original_max_position_embeddings` of the
  rope scaling block; never guessed when the config does not state it) -1/0/+1. The cell is the median of `tokens`
  steps that start at the depth, so an effect confined to the one step that crosses an edge does not move it; the
  edges catch paths that differ from the edge on, and requests that fail there.
- **prefill**: one request per length, max_tokens 1, the prefix cache defeated by distinct first tokens (a request
  that reports cached tokens anyway is `skip`). Prefill time = TTFT (the first token comes out of the last prefill
  step); efficiency = SOL prefill floor (batch 1, context = chunk = the length) / TTFT; cliff over the lengths in the
  contract's order. **beside_decode**: `decoders` streams decoding; once each has 8 warm-up and 16 baseline tokens,
  one cold `prompt_tokens` prefill; the decoders' inter-token gap while the prefill runs (send to its first token)
  over their median gap before it must be <= `max_itl_ratio`. The gap while it runs is time-weighted (each gap
  overlapping the prefill counts by how much of it falls inside): a median there would let the ordinary gaps at the
  window's edges outvote the one long stall of an unchunked prefill, the failure this exists to catch.
- **cache**: a cold request with a `prefix_tokens` prefix and an 8-token suffix, then the same prefix with a new
  suffix, then the cold request exactly again, each decoding 32 greedy tokens. Cells: `hit` (the second request
  reports `usage.prompt_tokens_details.cached_tokens > 0`, or the metrics map's prefix-hit counter moved; `skip` if
  the server reports neither); `ttft_ratio` = TTFT(second) / TTFT(cold) <= `max_hit_ttft_ratio`; `same_output`: the
  repeat's greedy text equals the cold one's (a hit prefills from an offset; offset bugs show here). With
  `evict_prefixes`, that many distinct prefixes are sent, then the first prompt again: `evict_same_output`.
- **invariance**: at each prompt length, every prompt alone (greedy, `tokens`, logprobs with the top 2) then, for
  each size in `batch`, a batch of that many distinct prompts of that length sent together, each request compared
  with itself alone (comparing only the first missed a batch of 32 whose fourth request diverged, radiance 2.1.0,
  2026-11-19). Without `prompt_tokens` the one length is 64 and the points are `batch=N`; with it,
  `batch=N,prompt=L` for every size and length (batch variance grows with context). A batch's cell fails if any of
  its requests does (the first one named; `failed` lists them all), and `logprob_delta` is the worst request's. A size above the server's max-num-seqs, or a length past its max model length, is `skip`;
  `max` is its max-num-seqs. Equal tokens: pass. Otherwise pass only if, at the first divergence, both runs' top
  two candidates are within `tie_nats`, and the chosen-token logprobs agree within `max_logprob_delta` over the common
  prefix. Cells `tokens` and `logprob_delta`. Without logprobs from the server: `tokens` by exact text equality and
  `logprob_delta` is `skip`.
- **preemption**: `requests` distinct prompts of exactly L tokens (greedy, `tokens`, logprobs with the top 2), each
  alone, then all at once. It sizes itself: when the metrics map's `kv_capacity_tokens` reads C, L = (C - requests x
  tokens / 2) / requests (capped so L + tokens fits the max model length, at least 16), so every prompt fits at
  admission and decoding overflows the KV by about requests x tokens / 2; a server holding more than
  `max_kv_tokens` is not the small-KV variant this is for and every cell is `untested` (gpu-lab radiance contract runs it in
  its `-kv` pass); with C unknown, L = `prompt_tokens`. The sizing is in each cell's evidence. Cells per request
  (`request=N`): `tokens` and `logprob_delta`, its output together against its output alone by invariance's rule with
  preemption's own `tie_nats` and `max_logprob_delta` (the contracts set invariance's). A request that errors (or
  times out: an engine that hangs instead of preempting) is a `fail`. Cell `preempted` (`requests=N`): the `preemptions` counter moved
  while they ran together; if it did not, nothing was recomputed and the cell is `untested` (never a pass), with the
  KV budget that would preempt (between requests x L and requests x (L + tokens)).
  The comparison is with the request alone, so it judges a recompute apart from batching only on an engine whose
  output in a batch equals its output alone (invariance passes at that shape). Where invariance fails, read the
  request cells beside it: they fail for the same reason before any recompute is judged. The prompts are short
  (`max_kv_tokens` 8192 keeps L under ~900; gpu-lab's `-kv` pass holds about 2,048 tokens of KV, which sizes L to a
  few hundred) because batch variance grows with context. radiance 2.1.0 on the 27B (2026-11-19,
  with 292-token prompts and 2 preemptions all 8 outputs matched alone token
  for token, deltas up to 0.155; the same 8 prompts together with nothing preempted diverged in one request, deltas
  up to 0.36; 32 requests of 64-token prompts, nothing preempted, diverged in one, 16 of 30 deltas above 0.05.
- **determinism**: the same greedy request `repeats` times gives identical text; a seeded request at temperature 0.8
  twice gives identical text (when `seed` is a required feature).
- **features**: one known-answer request each; one that cannot be judged (no usage to count, an output without
  multibyte characters, no stop string that occurs once) is `skip`. `completions`/`chat`: 200 with content.
  `max_tokens`: completion_tokens never above max_tokens, and equal to it when finish_reason is `length`. `stop`: a
  stop string taken from the greedy output's middle truncates there with finish_reason `stop`. `n`: n=2 returns 2
  choices. `logprobs`/`chat_logprobs`: one entry per generated token, top-k of the asked size. `seed`: as determinism. `stream`: concatenated deltas equal the non-streamed text.
  `stream_usage`: the last chunk carries usage when asked. `utf8`: a prompt that elicits multibyte output streams
  without U+FFFD and equals the non-streamed text. `json_schema`: `response_format` json_schema output parses and
  matches. `tools`: a forced tool call (`tool_choice` naming the function) returns parseable arguments that match its
  parameters. Chat features use `/v1/chat/completions`, the rest `/v1/completions`.
- **cancel**: `streams` streams opened, each closed after 3 chunks, `rounds` times. After each round the server's
  running and waiting requests (metrics map `running`, `waiting`) reach 0 within `settle_s`, and its KV usage
  (`kv_usage`) after the last round is no higher than after the first (no growth per round). A request after the last
  round still answers.
- **soak**: `concurrency` streaming requests in flight for `duration_s`, closed loop (each that ends is replaced by
  the next of the sequence), cut into `windows` windows. Every window replays the same request sequence: the shapes
  (`prompt_tokens` x `tokens`) in one fixed round-robin order, restarting at each window, so the first and the last
  window carry the same mix (a random draw per window swung the 27B between 137 and 189 tok/s). Every prompt is
  distinct (its own 8-token suffix); about one in three starts with one of 4 shared prefixes, a different shape each
  round, so the prefix cache hits at every length. The first window and the last each run alone right after an idle
  server, so they ramp up alike; the ones between run as one stretch. After each stretch, a drain: every request has
  ended and the running and waiting gauges reach 0 within `settle_s` (cell `drain=K settle`; else `fail`, "requests
  stuck"). Cells: `run errors` (every request answered 200 and finished with stop or length; the first few failures
  quoted); `first/last throughput` (aggregate tok/s of the last window over the first's >= 1 -
  `max_throughput_drift`; tokens as streamed, one a chunk without logprobs, the same unit in both); `first/last
  itl_p50` (p50 inter-token gap of the last window over the first's <= 1 + `max_itl_drift`); `last_drains kv_growth`
  (`kv_usage` after the last drain minus after the one before it <= `max_kv_growth`: both come after most of the
  run, so a prefix cache that counts its retained blocks as used and fills, then plateaus, passes, as radiance's did
  on the 27B: 0.45, 0.75, 0.75 after drains 1, 5 and 6, while a leak keeps growing through the last window; every
  drain's usage is in the evidence); `probe same_output` (a greedy continuation of a short prose passage before the
  soak and after the last drain give the same text). A progress line is printed as each window ends.

The metrics map is a JSON file (`--metrics-map`) from canonical names to the server's series, optionally with a label
filter: `{"decode_steps": "engine:steps_decode_total", "kv_usage": {"series": "vllm:kv_cache_usage_perc", "labels":
{"engine": "0"}}, "prefix_hits": null}`. Defaults are vLLM's: `running`, `waiting`, `kv_usage`, `prefix_hits`,
`prefix_queries`, `generation_tokens`, `preemptions`; `decode_steps`, `decode_step_seconds`, `draft_tokens`,
`draft_accepted`, `kv_capacity_tokens` (tokens of context the KV holds), `graph_steps` (decode steps that
replayed a recorded graph), `graph_recorded` (those recording it), `graph_passes` (all of them, when the unit is not
`decode_steps`) and `link_bytes` (bytes rank 0 sent over the card-to-card link) have no default. Several matching
series are summed (`kv_usage`: the largest). An entry `{"json": "/stats", "sum": ["passes.played", ...]}` reads a
JSON page of the server instead and sums the dotted fields (radiance keeps its pass and link counters in /stats);
each page is fetched once a read. An unknown name is refused.

### Metrics map presets

Ready-made presets live in `contract/metrics_maps/` and are passed via `--metrics-map`:

| preset | engine | what it maps |
|---|---|---|
| `contract/metrics_maps/vllm.json` | vLLM | Explicit form of the built-in vLLM defaults (`vllm:*`) plus vLLM v1 speculative-decoding counters (`draft_tokens`, `draft_accepted`); unsupported optional counters are `null`. |
| `contract/metrics_maps/radiance.json` | radiance | Same mapping as `radiance/metrics-map.json`: vLLM defaults plus `radiance:*` decode-step, draft, and KV-capacity counters, and `/stats` JSON sums for graph replay/recording. |
| `contract/metrics_maps/llamacpp.json` | llama.cpp (`llama-server --metrics`) | `llamacpp:requests_processing`, `llamacpp:requests_deferred`, `llamacpp:kv_cache_usage_ratio`, and `llamacpp:tokens_predicted_total`; unexported defaults (`prefix_hits`, `prefix_queries`, `preemptions`) and optional counters are `null`. |
| `contract/metrics_maps/minimal_http_only.json` | Any OpenAI-compatible HTTP server without `/metrics` | Every canonical metric is `null`. When no entry maps to a Prometheus series, `MetricsReader` never fetches `/metrics`; checks that need gauges or counters report `skip` (e.g. `cancel` settle, `soak` drain/KV growth, `cache.hit` if `cached_tokens` is also absent) or `untested` (`decode` graph replay, `preemption.preempted`) instead of failing. |

**Writing your own map**: start from `minimal_http_only.json` (so unexported vLLM defaults do not stay active) and fill in the canonical keys your server exports: a Prometheus series name (`"myengine:running"`), a label-filtered series (`{"series": "...", "labels": {"engine": "0"}}`), a JSON endpoint sum (`{"json": "/stats", "sum": ["a.b", ...]}`), or `null`. Keys starting with `_` are ignored as comments; any other unknown key is refused on load.

**Machine calibration templates**: `contract/machine.single.example.json` (single GPU or APU, no `link_gbps`) and `contract/machine.tp2.example.json` (dual GPU with `link_gbps` and per-card `calibration_cards`) show the schema `--machine` expects. Populate the profile with measurements from `gpu-lab calibrate` before using it.

## Results and verdict

`--out DIR` gets `result.json`, rewritten after every check: the contract name and hash, the runner's commit, the
server URL, model id, the server facts it ran with (max model length, max-num-seqs, spec depth, whether `ignore_eos`
was taken, the prompt mode), the SOL inputs, every cell (`check`, `point`, `rule`, `status`, `value`, `bar`,
`reason`, `evidence`) and the verdict. Verdict: `fail` if any cell failed; else `incomplete` if any cell the contract
asks for was skipped or untested (or there are none); else `pass`. Exit 0 pass, 1 fail, 3 incomplete, 2 usage or a
server that does not answer at start. `gpu-lab contract verdict R1.json R2.json ... [--out MERGED.json]`
(`--out` writes the merged result: the source paths and their contracts' names and hashes, the cells, the counts and
the verdict) merges passes run against
different server variants (for example spec off and spec on): per (`check`, `point`, `rule`), a cell passed in one
and skipped in another counts as passed; a failure anywhere is a failure; a check left out of one run (`--only`) is
covered by another run's cells of that check. Results of different contract files merge only when each check is
measured under one of them (full.yaml and soak.yaml: each leaves out what the other measures); a check measured under
two (fast's decode and full's: different points and bars) is refused.

## Controls

`gpu_lab/contract/engine/fake_server.py` (model and switches in `fake_model.py`) is a stdlib OpenAI-compatible server with a
deterministic toy model, a batching engine loop whose step time grows with its rows, a block prefix cache, and one
switch per failure the contract exists to catch: prefix cache off (`cache_off`), wrong output on a hit
(`cache_wrong`), wrong output after an eviction (`evict_wrong`), batch-dependent output (`batch_variant`, from
batch N on: `batch_variant_from=N`, or only past a context of L tokens: `batch_variant_past=L`), wrong output after a preemption (`preempt_wrong`), an engine that never preempts
(`no_preempt`; the toy KV holds `kv_blocks` blocks, a request waits for room and past it the newest running one is
preempted and recomputed; it exports its capacity, so preemption sizes its prompts against it), eager launch at one C (`graph_fallback_at=C`; the fake counts graph steps, in /metrics and, as radiance does,
in /stats passes), a graph recorded again every step (`graph_rerecord`), a server that exports no graph counter
(`no_graph_counter`), a slow step
at one C (`slow_at=C`), slow decode from one prompt length on (`slow_from_depth=D`), a slow prefill at one length
(`prefill_slow_at=L`), decoders stalled by a prefill (`itl_beside_prefill`), a stall (`stall`), ignored stop strings,
ignored max_tokens, n ignored, no logprobs, broken UTF-8 in the stream (`bad_utf8`), a dropped stream chunk, empty
completions, missing usage, a 404 chat endpoint, an ignored seed, nondeterministic greedy, requests left running after
a cancel (`leak_on_cancel`), KV that grows per cancelled request (`kv_leak`), json_schema and tools ignored; for
the soak, KV that grows per finished request (`kv_leak_done`), KV that fills like a prefix cache and plateaus
(`kv_cache_fill`: must pass), steps that slow down with time (`slowdown`), every
Nth streamed request answered 500 (`error_every=N`) and one request left running after it ended (`stuck_request`);
and two
modes that exercise the fallbacks (`no_token_ids`, `no_ignore_eos`). A per-step prefill budget
(`Timing.prefill_budget`) staggers when concurrent requests start decoding. Each check is tested twice: against the clean
fake (must pass) and against its switch (must fail, naming the cell and rule). No control, no verdict.

## Tiers

- **fast** (`fast.yaml` plus the kernel layer at its batch sizes): minutes; every kernel or engine change.
- **full** (`full.yaml`, spec on and off, both tensor-parallel layouts, plus the soak): before a release.
- **soak** (`soak.yaml`): half an hour of mixed load watching for drift, KV growth, errors and stuck requests. Full
  leaves its section out, so full is `incomplete` until a soak run's result is merged in.

One command per tier (radiance 2.x, `gpu-lab radiance contract --contract fast|full`) runs every server variant the contract
needs inside one GPU session, each configuration written and checked with `radiance --check` before any lock:

| pass | when | what |
|---|---|---|
| `<label>` | always (if any check is left for it) | every selected check except those moved below, at draft depth 0 |
| `<label>-kv` | the contract has `preemption` and it is selected | `--only preemption` with 2,048 tokens of KV (short prompts: see preemption above): radiance gives the KV cache whatever VRAM is left, so the card reserve moves by the KV bytes the main pass measured beyond that (`radiance:kv_cache_max_bytes` / `_tokens` at ready). Those bytes include a hybrid model's fixed recurrent state for every sequence slot, which radiance names only when it refuses a share too small for it; gpu-lab then runs the pass once more as `<label>-kv2`, sized for it plus 16 MiB (the 27B: 2.29 GiB at 32 sequences). `--flex.kv.max-tokens` does not cap KV on a one-model server, and a cap from the model's size cannot know what a card already holds |
| `<label>-spec<N>` | `--spec-depth N` > 0 | `--only spec decode` at `num-speculative-tokens N` |
| `<label>-soak` | the contract's tier is full | `soak.yaml` |

`--only` narrows every pass. A pass that is not valid ends the command with that pass named. The exit is the merged
verdict (`gpu-lab contract verdict ... --out <label>/contract/merged.json`, which lists each pass's result). A
release ships when the kernel layer's `full` run and `gpu-lab radiance contract --contract full --spec-depth N` both exit 0;
another shipped draft depth M adds `--spec-depth M --only spec decode`, merged with the first.

## First live runs (2026-11-18, radiance 2.1.0, Qwen3.8-27B 8-bit, TP2)

| tier | time | verdict | what failed |
|---|---|---|---|
| kernels fast | 6 min | incomplete, 0 failures | 6 ops have no reference kernel and are never compared (2,461 of 3,501 cases) |
| kernels full | 15 min | incomplete, 0 failures | the same 6 ops; sampling and logits at M 33/64/65 never run; the reference refuses one linear-attention op from M=17 |
| engine fast | 47 s | fail | prefill cliff 1 -> 65 tokens (checker faults in chat and utf8 since fixed) |
| engine full | 9 min | fail | decode efficiency 0.76/0.70/0.65 at C=16/24/32 (bar 0.80); prefill from 63 tokens up at 45-51% of its floor vs 79-81% at 1-7; decoders 15x slower beside a 24K prefill (bar 1.5x) |
| full gate, one command (2026-11-19) | 53 min, 4 passes | fail: 179 pass, 25 fail, 1 untested | as above, plus spec efficiency 0.58/0.44/0.32 at C=8/16/32 (bar 0.60), invariance at 4,000-token prompts 0.21-0.27 at batch 6/24/32, preemption confounded by that; soak and the small-KV pass clean |

The two structured-output failures of the first full run were the runner's (a 64-token budget, which a reasoning
model spends thinking); with room to finish, json_schema and forced tool calls pass on the same server.

## Not covered yet (stated, not silently missing)

Layout equality is measured with `gpu-lab kl` against a reference recorded in the other layout, not by the runner:
on the 27B, TP1 against the TP2 reference is mean KL 7.9e-4, top-1 98.47%, about what KV i8 vs bf16 costs (1.2e-3);
the gate records it, it has no bar (no higher-precision reference of the 27B to say which layout is right).
Graph-replay coverage is measured only where the engine exports a graph-step counter: radiance 2.1.0's are in
/stats `passes`, not /metrics (radiance/metrics-map.json reads them there).
