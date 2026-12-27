# GPU Lab for Radiance

Use `gpu-lab radiance --help` for the release adapter. Existing top-level
shortcuts still work. The adapter can start servers and stop and restore the
user services listed in your machine configuration. Review that configuration
before use. `gpu-lab contract run` checks an existing server over HTTP.

For Radiance 2.9 kernel edits and offline model checks, see
[`gpu-lab feedback`](../docs/FEEDBACK.md#radiance-from-a-hip-edit).
That path accepts an explicit local runtime, GPU and fixture or model YAML. It needs no release registry entry.

One speed pass, a quick A/B, a KL score and a comparison for any radiance release, under one GPU-hygiene wrapper.
It knows radiance, not any plugin or model: dense, MoE, whatever the release serves. Setup: copy
[`machine.example.json`](machine.example.json) to `~/.config/gpu-lab/machine.json` and fill it in; put `bin/gpu-lab` on PATH. Tests (no GPU,
no Docker), from the repo root: `python3 -m unittest discover -s radiance -p 'test_*.py'` (and
`python3 -m pytest -q radiance/test_accept.py`).

```sh
gpu-lab radiance speed --release 1.7.0 --model M.rad --profile P [--home PLUGIN_HOME] --label L --mode full|mtp [--extra "--flags"]
gpu-lab radiance ab --release 1.7.0 --profile P --mode full --arm base=BASE.rad --arm ours=OURS.rad@PLUGIN_HOME --extra 'ours=--gpu-headroom-mib 3072'
gpu-lab radiance kl --release 1.7.0 --model M.rad --profile P [--home PLUGIN_HOME] --ref REF --label L [--extra "--gpu-headroom-mib 3072"]
gpu-lab radiance speed --release 1.7.0 --model M.rad --flags "--tp 1 --max-num-seqs 16" --label L   # flags whole, no profile
gpu-lab radiance speed --release 2.1.0 --model M.rad --profile tp2:ENTRY --label L --mode full --extra "--gpu-headroom-mib 3072"
gpu-lab radiance compare RUN_DIR RUN_DIR ...        # speed passes;  gpu-lab radiance compare A.json B.json  # KL reports
```

- `full` = MTP off: ident, decode at C=1/2/3/4/8 with a distinct prompt per sequence, prefill 8K/24K, prefill beside 4
  decoders, TTFT at 1 and 8. `mtp` = the release's speculation on: ident, decode at C=1/8/16. One pass each (the quick
  tier); for a claim, repeat in reversed order and judge with labbook.
- **The server flags are never a default.** `--profile P` (required for `speed` and `kl` unless `--flags` gives the
  flags whole; always for `ab`) takes the production command of the release's own `deploy/compose/<P>.yaml`, minus
  what a run sets itself (`--model`, `--host`, `--port`, `--api-key`, `--api-key-env`). `kl` also drops what
  radiance's KL mode refuses or forces off (speculation, prefix cache). A profile the release does not have is
  refused by name, with the profiles it has, before any lock is taken. Expert placement, host pools and the like are
  whatever the profile says; nothing assumes MoE. For radiance 2.x a profile is `FLEET:ENTRY` (below).
- The machine config's `stop_user_services` that are running are stopped for a run and started again after it; one
  that was not running stays off.
- The release commit comes from `releases.json`, checked against a worktree of your radiance clone.
- Results: `<results>/<YYYYMMDD>/<label>/` (speed) and `kl-<label>.json` (KL), with the harness's provenance files.
  `summarize.py` / `compare` show expert share, expert-slab slots and expert residency only when the model has an
  expert plane; a dense model's pass simply has no such rows.
- The harness (`harness/tools/gates/speed/`) and KL tools (`kld/`) come from radiance-exl3 (Apache-2.0). `run_pass.sh`
  takes the release from `RADIANCE_PIN` and requires `SPEED_FLAGS` (or `SPEED_CONFIG`, below); `kld_score.sh`
  requires `KLD_IMAGE` and `KLD_FLAGS` (or `KLD_CONFIG`). Neither has a built-in flag set any more.
- **Ident and cstep2 answers are checked.** radiance's `ident.sh` hashes each reply's content without looking at the
  reply: a server answering 404 (radiance 2.x, for a model id the configuration does not name) gave six identical
  hashes of `null`, a silent false pass. `run_pass.sh` runs `ident.sh` and cstep2 under `checked_run.py`, which
  records every request the script makes (a `curl` shim on PATH; the script runs unchanged) and fails the step unless
  each answered 200, with content where the reply was kept. This protects 1.x passes too.
- `pass.json` records `cstep2_levels` (the levels cstep2 ran, in order); `summarize.py` assigns the server's
  per-request log lines to levels by them (full mode runs 1 2 3 4 8, mtp 1 8 16). A pass from before the field falls
  back to the order of its cstep2 output, less the levels it found busy. Sizes in the startup report are read in the
  unit radiance printed (B to TiB: "already held 1.25 GiB" over 1 GiB, an expert share under 1 GiB in MiB).

## The serving contract (`gpu-lab radiance contract`, `gpu-lab radiance kernels`)

`contract/README.md` says what the contract checks and why. Here, how radiance runs it:

```sh
gpu-lab radiance kernels --release 2.1.0 --model M.rad --contract fast --label L --env ROCR_VISIBLE_DEVICES=1
gpu-lab radiance contract --release 2.1.0 --model M.rad --profile tp2:ENTRY --contract fast|full --label L \
    --config config.json --compute-dtype iu8 --bits attention=8 dense_mlp=8 kv=8 [--spec-depth 3]
```

- `kernels` runs rad-kbench from the release image on the one card `--env` selects (refused without one, before any
  lock), once as is and once more per contract batch size still untested, with `--max-tok M` (which makes M the top
  point of the band holding it). Coverage requires a passing device case at every contract size for each op and
  key (`M` or `q_len`) that was swept. A size is **not served** and has no coverage cell when the run at that exact
  max_tok ran the op but its largest value was smaller (a declared band cap), or every case at that size was an
  oracle refusal with no device case. `result.json` lists these under `not_served`, with `why` and the evidence;
  they are not requested again. Missing cases without either kind of evidence remain `untested`.
- A largest `M` equal to `S x (depth + 1)` is ambiguous: rad-kbench's declaration at S sequences can limit
  row-per-sequence ops even though a server with more sequences serves larger batches. Larger sizes stay
  `untested`, with a reason asking for `--max-seqs`. The default S is 8, stock rad-kbench 2.1.0's fixed value;
  `--max-seqs N` explicitly forwards the flag on every run, even when N is 8. `--tp N` (default 1, forwarded only
  above 1) declares rank 0's shard shapes for an N-card tensor-parallel deployment, still benchmarking on one card.
  Both take positive integers and need a patched rad-kbench; stock rejects these flags, reported as a crash.
  `--spec-depth N` supplies the draft depth to both rad-kbench and the gate. Results record `kbench.max_seqs` and
  `kbench.tp`.
- `--overlay DIR` uses patched files without replacing the image: DIR must contain `opt/radiance/` with at least
  one file. Every regular file below it is mounted read-only at its matching absolute container path. A missing or
  empty overlay is refused by name before any lock. `overlay.json` beside the result records the overlay path and
  each mounted file's sha256. Results are in `<results>/<YYYYMMDD>/kernels-<label>/result.json` beside each run's
  output (`base.txt`, `maxtok-M.txt`). Offline `radiance/kernel_contract.py judge` infers max_tok only from a file
  named `maxtok-M.txt`; give it the run's `--spec-depth` and `--max-seqs` (default 8). rad-kbench's own "0 failed"
  counts checked cases only: a kernel with no reference (`no libref kernel`) is never compared, and stays `untested`.
- `--kv-cache-dtype bf16|i8` declares at the served KV cache width (rad-kbench's default is bf16, so attention and
  kv_store at an i8 cache are otherwise never run). A case whose selected kernel refuses the operands rad-kbench
  built (`FAIL <lib>/<kernel> refused the geometry it was selected for: ...`) is a failed device case, never a
  refusal that reads as not served.
- Kernel speed is judged separately at the same contract sizes: every invocation adds `--bench`,
  `--bench-flush 256` (the contract's `kernel.bench_flush_mib`), and `--report <out>/<name>.md`.
  `gpu-lab radiance kernels` forwards `--machine PATH --card PCI` from the machine file's explicit `kernel_card`.
  Without that PCI selection it forwards neither; it cannot map a visibility index by guessing.
  Direct `kernel_contract.py run` and `judge` require both options for speed. Ceilings come from
  `calibration_cards.cards[PCI]`, with the PCI and each used measurement's date recorded in evidence.
  The top-level stream calibration is the slowest card's, suitable for TP steps waiting on their slowest rank;
  a single-card kernel must use the benchmark card's own ceilings. There is no top-level fallback.
  Offline judge reads each `.txt` file's sibling `.md`. No report, machine, card, or required measured ceiling
  leaves speed `untested`; malformed Speed evidence is refused with its source line.
  The floor is the maximum of the report's back-to-back launch floor, modelled bytes / measured stream bandwidth,
  and modelled FLOP / measured matrix throughput. Efficiency = floor / device time must reach
  `kernel.min_efficiency` (0.6 in fast and full); above 1 plus the larger of the case's ±% interval and 1%
  fails `FLOOR_ABOVE`. A bytes-only floor (compute term not modelled) is a lower bound: it passes a fast kernel
  and leaves a slow one untested.
  Repeated cases use median device time. Evidence records the winning bound, bytes/source, FLOP, launch floor,
  measurement interval, notes, and ceiling values/dates. The stderr summary includes speed pass/fail/untested counts.
- The [kernel rule table](../contract/README.md) uses touched-row byte models for embedding/gather, full operands
  for modelled dense ops, matrix terms for GEMMs, and a bf16 matrix/stream ridge test for paged attention.
  Attention whose arithmetic intensity reaches that ridge gets a bytes-only floor: case context lengths are absent.
  Restored in-place operands stay cached and are untested, as are untimed rows, gathers/scatters without a byte
  model, and unknown dtypes/ops. OPS.md puts Hadamard butterflies, convolution preparation, sorting/selection
  sampling and history searches outside the simple elementwise/reduction rules, so those ops get bytes-only floors.
  Host rows have no speed cell. Nothing without a floor passes.
  The flush is 256 MiB: rad-kbench reads inputs of flush / 32 or more cold, so a larger flush leaves more of them
  in cache (contract/README.md); a bytes floor on operands under that threshold only proves a kernel slow. The
  fixture's apparent excess bandwidth came from the slowest card's ceiling, not the flush (266.6 us at 256 and 1024).
  Its own card's ceiling reduces efficiency from 1.0714 to 1.000669, inside the 1% tolerance, so it passes.
- `contract` runs speed passes whose only step is `bin/gpu-lab-contract` against the pass's server: the same locks,
  hygiene, clocks and kernel-log verdict. On 2.x it is one command per tier, every server variant in one GPU session:
  the main pass `<label>`; `<label>-kv` for preemption, with 2,048 tokens of KV (so its prompts stay a few hundred
  tokens long, where batch variance cannot hide a bad recompute): radiance gives the KV cache
  whatever VRAM is left, so the card reserve (`gpu-headroom-mib`, or `gpu-memory-mib` if the profile states that)
  moves by the KV bytes the main pass measured (`radiance:kv_cache_max_bytes` / `_tokens` at ready) beyond 2,048
  tokens, and the check sizes its prompts to what is left. Measured 2026-11-18: `--flex.kv.max-tokens` does not cap
  KV on a one-model server (capacity stayed 897,616 tokens), and a cap from the model's size cannot know what a card
  already holds (the display card's 1.95 GiB of desktop left `gpu-memory-mib` = model / tp + 1 GiB 0 B of KV);
  `<label>-spec<N>` with `--spec-depth N` (spec and decode; the main pass runs at depth 0); `<label>-soak` after
  `--contract full` (half an hour). Each pass's server takes `max-num-seqs` and `max-model-len` from its own
  settings, so a `max` point means its limit. `metrics-map.json` names radiance's step, draft and KV-capacity series
  for the runner, and reads its graph-replay and link counters from /stats (`passes`, `link.ar_bytes`). A TP pass
  is judged at the machine file's `project_link_gbps` when it states one (`--project-link-gbps` overrides): the
  measured link's time is swapped for that link's (contract/README.md).
  `--overlay DIR` mounts every file under DIR/opt/radiance read-only over the release image in each pass and in
  its `--check` (a patched build: the same tree `gpu-lab radiance kernels --overlay` takes); run_pass.sh records each file's
  sha256 in the pass's provenance.txt, and `<label>/overlay.json` lists them. A TP1 pass whose `--env` selects one card
  is priced at the machine file's `kernel_card` (`--card`): that card's own calibration, not the slowest card's,
  which the top-level calibration holds for TP steps (on the R9700 pair 673.7 against 629.3 GB/s). Results:
  `<results>/<YYYYMMDD>/<label>[-kv|-specN|-soak]/contract/result.json`, merged into
  `<results>/<YYYYMMDD>/<label>/contract/merged.json`. The exit is the merged verdict (0 pass, 1 fail, 3
  incomplete), or a pass's own when it is not valid. A dotted flag (`--flex.kv.min-tokens N`) sets a nested model
  key.

## Releases

`releases.json` holds, per radiance tag: the tag's commit, the plugin ABI (`RAD_ABI_VERSION` in `abi/rad_abi.h` at
the tag) and the image (`stilldeadcode/radiance:<tag>`, checked as published on Docker Hub). Entries are read from
the release source (the codeberg tags API and raw files at the tag, or a clone), never typed. No image digest is
stored: the harness records the digest of the image it actually ran. Known: 1.6.0, 1.7.0, 1.9.0 to 1.17.0, 2.0.0,
2.1.0 (ABI 40).

### Radiance 2.x: a one-model YAML file per run

Radiance 2.0.0 and later take their settings only from a YAML file (`radiance --config FILE`; any other flag exits
2) and ship fleet files (`deploy/compose/tp1.radiance.yaml`, `tp2.radiance.yaml`, many models each) instead of one
compose file per model. Their entries carry `"yaml_config_only": true`; for them:

- **A profile is a fleet entry** (owner decision 2026-11-17): `--profile tp2:ENTRY` is `models.ENTRY` of the release's
  `deploy/compose/tp2.radiance.yaml`, merged over that file's `defaults:`, plus its `memory:` block (an entry that
  states either half of the card pair, `gpu-memory-mib` / `gpu-headroom-mib`, replaces the block's pair, as radiance
  does). The fleet's `server:` block and the entry's fleet keys (`aliases`, `priority`, `pin`, `ttl`) are not used.
  A fleet or entry the release lacks is refused by name, with the ones it has. 1.x keeps `--profile <name>` as before.
- **One dict per run**: the profile (or `--flags` converted), then the mode's settings, then `--extra` (from the
  queue: the setup's extra, then the request's), a later key replacing an earlier one: radiance refuses a key given
  twice, so gpu-lab merges. Flags become keys: the name without dashes, a switch `true`, a repeated `--lora` /
  `--allow-host` / `--trusted-proxy` a list, `-v`/`-vv` `server.log: debug|trace`; server and memory keys go under
  their level. Refused by name: a flag in the release's `removed_flags` (2.x: `--prefix-cache-host-mib`,
  `--prefix-cache-disk-mib`, `--prefix-cache-dir`, `--attn-prefill-fp8`), `--served-model-name`, and what a run sets
  itself (`--model`, `--host`, `--port`, `--api-key*`, `--kld-ref`/`-out`/`-record`, `--aliases`).
- **The file**: one model, `m` with alias `q` (the ids radiance's `ident.sh` and `cstep2.sh` ask for; requests with
  no model go to the only one), `model: /models/<file name>`, `server.host`/`port` from the harness (0.0.0.0:8100),
  `memory` from the profile unless overridden, `scheduler.stuck-exit: 60s` only where the release has it
  (`"stuck_exit": true`: 2.1.0; 2.0.0 refuses the key). A KL run gets `kld-ref: /data/ref`,
  `kld-out: /data/out/kl-<label>.json`, `num-speculative-tokens: 0` and no prefix-cache keys, and no `server:`.
  A profile's `disk-tier` is pointed at the pass's fresh `/kvcache`.
- **Checked before anything is held**: the file is run through the release image's own
  `radiance --config FILE --check` (`docker run --pull never --network none`, no card) before any lock is taken or
  service stopped; a refusal prints radiance's message and the file. The harnesses mount it read-only at
  `/etc/radiance/radiance.yaml` and run `--config /etc/radiance/radiance.yaml` (`SPEED_CONFIG`, `KLD_CONFIG`); the
  copy that ran is kept as `<pass>/radiance.yaml` and `kl-<label>.json.yaml`. `pass.json`'s `flags` is the file on
  one line without its model line, so A/B arms that differ only in the model file still read as the same settings.
- Not verified on a GPU yet (no Docker or card in the session that built this): that `--check` runs without
  `/dev/kfd`, and that a 2.x pass and KL score reproduce known numbers.

## Worker queue

`gpu-lab queue serve --kind build|gpu WORKTREE...` runs jobs sandboxed workers request by writing
`<worktree>/.gpu-lab/req-<id>.json`: `build`, `suites`, `kbench`, `kbench-trace`, `speed`, `kl` (the header of
`gpu_lab/radiance/workqueue.py` lists each job's fields). Its config is `~/.config/gpu-lab/queue.json` (or `$GPU_LAB_QUEUE`):

| key | what |
|---|---|
| `release`, `results` | default radiance release (a request may name another in `releases.json`); the machine config's results dir |
| `build_image`, `radiance_prefix` | toolchain image; the radiance install builds compile against: one path, or `{"<release>": "<path>"}` (a build request's `"release"`, default `release`, picks it) |
| `kernel_card`, `kernel_lock` | PCI address and lock file of `suites` / `kbench` sessions |
| `devcheck` | device-check binary, relative to the worktree (output contract in `session.sh`'s header) |
| `trace_image` | session image for `kbench-trace` (the build image plus what rocprofv3 loads) |
| `suites_script` | host command of a `suites` session |
| `kbench` | `{"<binary relative to the worktree>": {"env": {"NAME": "value"}}}`: the only binaries a kbench request may run |
| `kl_ref` | the machine config's KL reference a `kl` request scores against (required for `kl`) |
| `models`, `setups` | `{"name": "/path/M.rad"}`; `{"name": {"flags": "..." or "profile": "P", "extra": "...", "env": {}}}` |
| `priority` | worktrees whose requests run first |

A kbench request is `{"job": "kbench", "binary": "build-hip/.../bench", "args": [...]}`; a binary not listed under
`kbench`, a path outside the worktree, or one not built yet is refused by name before anything runs. A setup with no
`flags` must name a `profile` (`P`, or `FLEET:ENTRY` for 2.x). A request with a value of the wrong type (not an
object, a list where a name belongs, a non-object `env`) or a key its job does not take (a kbench `env`: its env
comes from the queue config) is refused by name; the loop never dies on one. `suites` and
`kbench` sessions run under `session.sh`, gpu-lab's own copy of the card session (lock, precheck, HIP-index proof,
clock log, kernel-log watchdog); its container name is `$GPU_LAB_CONTAINER` and `in_container.sh CMD...` runs a
command in it.

**Plugin ABI.** radiance refuses a plugin built against another ABI at start, after the GPU slot is taken. A build
compiles against its release's prefix, refuses a prefix whose `RAD_ABI_VERSION` (`abi/rad_abi.h` or
`include/radiance/rad_abi.h`) is not that release's in `releases.json`, and records `{"release", "abi"}` in
`build-hip/gpu-lab-build.json`. A `"home": "self"` `speed` or `kl` request for a release of another ABI is refused
before anything runs ("request a build with that release"). A worktree built before the record exists passes only
with a single `radiance_prefix` path whose ABI matches; with a mapping it needs a new build.

Verified 2026-10-17 on radiance 1.7.0: `gpu-lab radiance kl` on the stock baseline reproduced rows `bfe44e11...` (mean 0.053654);
`gpu-lab radiance speed --mode mtp` on it matched that morning's pass within 1-2 % (C=1 17.44 vs 17.59 ms).

`accept` is an explicit C=1 draft-acceptance pass over frozen diverse chat prompts.
Set `accept_corpus` in the machine config to the host JSONL file, then run:

```sh
python3 radiance/harness/tools/gates/speed/build_accept_corpus.py \
  --eval-prompts EVAL.json --betterbench CORPUS_V1_DIR --imatrix PROMPTS.jsonl --out CORPUS.jsonl
gpu-lab radiance speed --release 1.7.0 --model M.rad --profile P --label acceptance --mode accept
python3 radiance/harness/tools/gates/speed/accept_compare.py base=BASE_RUN ours=OURS_RUN --temp t0 --json comparison.json
```

This mode keeps drafting on with the `mtp` server flags, sends requests strictly
one at a time with 256 output tokens, and runs temperature 0 and 0.7 (three-hour
timeout each). It repeats the first 20 prompts as controls. These steps never run
under `full` / `SPEED_STEPS=all`; direct harness use requires `SPEED_STEPS=accept`
and `SPEED_ACCEPT_CORPUS`. Per-prompt records and instrument summaries are under
`steps/accept-t0.jsonl`, `accept-t0.summary.json` and the corresponding `t07` files.
Repeated controls are excluded from estimates. A quiet server is required for
counter attribution. Token-accounting mismatches and determinism changes are
reported, while request failures, zero-token answers, counter resets and failed
whole-run consistency make the step fail.

The builder fixes seed and source order, samples 40 eligible imatrix records per
category before removing duplicate prompt texts, and prints counts and SHA256.
Duplicate records can reduce the final category counts. BetterBench chat history
and imatrix system turns are preserved. The comparison matches prompt IDs across
all runs, reports pooled acceptance with a 10,000-resample prompt-bootstrap 95% CI,
paired differences, and per-category acceptance. The mean of per-prompt ratios is
secondary. `--temp t07` selects the temperature 0.7 records. `gpu-lab radiance compare` also
shows pooled acceptance and tokens/step for acceptance-only passes.
