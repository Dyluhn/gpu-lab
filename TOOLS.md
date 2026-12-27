# gpu-lab tools

Start with `gpu-lab --help`. The [workflow guide](docs/WORKFLOWS.md) explains how to
combine checks and maps every checkout launcher to its installed command.
The tables below preserve dated hardware evidence for individual commands.
`CPU-tested` means controls passed without a GPU. `GPU-verified` indicates a
dated hardware run. `GPU-unverified` means the hardware path has no such result.

The optional tools use `uv sync --python 3.12 --all-groups`. Set
`UV_PROJECT_ENVIRONMENT` to choose a different environment directory.
See [CONTRIBUTING.md](CONTRIBUTING.md) for installation by group and tests.

## Commands (`bin/`)

| command | answers | assumes | status |
|---|---|---|---|
| `bin/gpu-lab` | unified command, also installed as `gpu-lab` | Linux, Python 3.11+ and PyYAML | CLI compatibility checks and installed-wheel smoke tests |
| `gpu-lab doctor`, `gpu-lab devices` | prerequisites, PCI addresses and displays | Linux PCI, KFD and DRM inventory, optional live telemetry | CPU-tested, plus read-only AMD topology checks |
| [`gpu-lab guide`](AGENTS.md) | where should an agent start and how should it interpret a failure? | a topic name or `--list` | offline Markdown and JSON, included in the wheel |
| [`gpu-lab perf`](docs/PERFORMANCE.md) | which calculations could help and did the edit improve every required workload? | a suite, two engine profiles or paired measurements, optional Lean 4 | CPU, HTTP and installed package tests, plus positive and negative Lean controls |
| [`gpu-lab engine`](docs/ADDING_AN_ENGINE.md) | do the answers, latency and throughput meet the selected checks? | a JSON API, Python callable, command or stdio adapter | CPU and loopback tests, including streaming, assertions, SDK startup and timeouts |
| [`gpu-lab compile`](docs/HARDWARE.md#compile-without-a-gpu) | did each target and block size produce the expected kernel? | LLVM, NVIDIA NVRTC and cuobjdump, or Intel ocloc and IGC | 2026-12-27 CPU builds, 24 AMD, 39 NVIDIA, 21 Intel objects. Intel validator notices retained. |
| [`gpu-lab verify`](docs/HARDWARE.md#share-a-validation-result) | identity, known-answer execution, optional calibration and a local validation report | one idle eligible GPU and driver, GPU PyTorch for numerical checks | CPU-tested reference answers and simulated NVIDIA and Intel driver paths. Physical validation of the new command pending. |
| `gpu-lab init`, `demo`, `run`, `report` | can the same workflow and limits run locally and in CI? | trusted TOML and explicit paths | offline example, server fault controls, failure propagation and saved-report tests |
| `gpu-lab calibrate` | measure selected cards into a new profile | same selection and locks as guarded feedback | device and command controls, see the low-level builder below for hardware evidence |
| `gpu-lab benchmark` | run a specified HTTP load test | GuideLLM executable, endpoint and model ID | argument and preview tests |
| [`bin/gpu-lab feedback`](docs/FEEDBACK.md) | Did this edit run correctly and change latency beyond noise? | explicit device, trusted worker with oracle or matching Radiance 2.9 tools | CPU controls in `tests/test_feedback*.py`. The guide includes reproducible hardware checks. |
| `gpu-lab radiance` | speed, A/B, KL and acceptance passes for a radiance release | radiance 1.x by flags or `--profile P`; 2.x by a one-model YAML from `--profile tpN:ENTRY` (the release's fleet file), checked with `radiance --check` before any lock | GPU-verified 2026-11-17 on radiance 2.1.0 (27B, TP2): full speed pass valid, ident reproduced across restarts, KL 0.000000 against its own reference and 0.00117 for a bf16-KV control; 1.x flag path reaches the engine (no 1.x model left on disk to reproduce recorded numbers); `kernels` and `contract` (the serving contract, `contract/README.md`) GPU-verified 2026-11-18 |
| `bin/gpu-lab-queue` | runs build / GPU jobs that sandboxed workers request | radiance plugin worktrees; `kbench` binaries listed in the queue config; own session runner `radiance/session.sh`; a request key its job does not take is refused | GPU-verified 2026-11-17: kbench job through `session.sh` on 0000:13:00.0 (HIP index proven, watchdog clean), unlisted binary refused by name |
| `bin/gpu-guard` | is the card idle, locked and healthy before and after a job | machine config for locks | GPU-verified 2026-11-17 (every calibrate run went through it) |
| `bin/gpu-safe-exit` | how to tear a GPU process down without a driver hang: SIGTERM, grace period, SIGKILL only if needed, settle delay (`--dry-run` sends nothing) | RDNA 3 or RDNA 4; the PID of a process you own | GPU-verified 2026-12-07 on 0000:13:00.0 (gfx1201): a WMMA process at 100% busy torn down by SIGTERM in 1.6 s, VRAM back to its idle 60.0 MB exactly, the next kernel ran correctly, no amdgpu fault in the kernel log |
| `bin/rdna4-exit` | the same as `bin/gpu-safe-exit` (backward-compatible name) | as above | as above |
| `bin/lds-check` | will a kernel object exceed the LDS limit of its own target; VGPRs, SGPRs, spills and scratch per kernel | `llvm-readobj` on PATH or under `$ROCM_PATH`; gfx10/11/12 limit 64 KiB per workgroup (`--max-lds` overrides) | verified 2026-12-07 on real gfx1103 and gfx1201 objects (calibrate's `wmmapeak`: 36864 B tiles PASS; a 40960 B kernel + 32 KiB dynamic FAILs on both) |
| `bin/sol-model` | the speed-of-light floor of one decode or prefill step, per card, and what bounds it | model from `config.json` (families in `gpu_lab/modelshape/families.py`, incl. Flash-Next's hyper-connections, sparse-attention indexer and host-side n-gram table); measured ceilings from `calibration` in the machine config, never datasheet values | param counts exact for 12 families (adds Mistral, Gemma 4 dense and MoE, Qwen4 MoE, Ling `bailing_moe` V1/V2, each against the Hugging Face safetensors count); `--family-module` registers others (`docs/ADDING_A_MODEL.md`); `--best-effort` warns instead of refusing and its counts are unverified; fractional `--bits` per class, `--spec-depth`, tp=1 without `link_gbps`, a clear error when fp8 was not calibrated (RDNA 3); checked against a real pass 2026-11-17 (below) |
| `bin/gpu-lab-calibrate` | this machine's ceilings: stream GB/s, host-to-device GB/s, WMMA TFLOP/s per dtype, dispatch µs (plain and graph), card-to-card GB/s | cards given as PCI addresses; writes `calibration` and `calibration_cards` into the machine config after a backup (`calibrate/README.md`) | GPU-verified 2026-11-17 on both cards (numbers below); 2026-12-07 on 0000:13:00.0 with the ISA detected from the KFD topology (gfx1201), peer skipped for one card; against 2026-11-17: stream and H2D within 0.2%, WMMA within 1% (0.5 s windows, not the default 3 s), dispatch 4–5% lower. RDNA 3: every benchmark builds for gfx1100/gfx1103/gfx1151 and emits real `v_wmma_*_bf16/f16/iu8` (fp8 SKIPped); not yet run on an RDNA 3 card |
| `bin/trace-analyze` | where device time goes, by op class, per rank; busy vs idle | rocprofv3 CSV/JSON or a PyTorch trace; categories in `trace/categories.json` or `--categories FILE\|generic_hip\|radiance\|vllm` | CPU-tested; `trace/trace_step.sh probe` builds the counter probe for the detected ISA |
| `bin/kld-compare` | KL, perplexity and top-K agreement between two models | `--backend exllamav3` (default): EXL3 format via exllamav3's `model_diff`; `--backend openai`: any two OpenAI-compatible servers that return prompt logprobs (top-K approximation, labelled so); `--backend saved`: two saved logprob/logit files (`kld/README.md`) | exllamav3 path GPU-verified 2026-11-17 (see exllamav3 row); openai and saved backends CPU-tested against an in-process fake server |
| `bin/tune-search` | which kernel parameters to try, within the LDS limit | a search-space JSON naming a kernel source (`tuning/README.md`) | GPU-verified 2026-12-07: the `vector_add` space compiled for gfx1201 and gfx1103 (3 variants each, LDS PASS) and each gfx1201 variant ran correctly on 0000:13:00.0 via `tuning/fixtures/run_vector_add.hip` |
| `bin/gpu-lab-contract` | does a serving engine hold at every operating point (decode at each C with graph replay, spec verify, context depths, prefill lengths, prefix cache, batch invariance at every C, preemption, determinism, request features, cancel, a half-hour soak), judged by rule against SOL floors (`contract/README.md`) | any OpenAI-compatible server already running (it starts none); vLLM metric names unless `--metrics-map`; SOL floors from `--config` + `--machine` | GPU-verified 2026-11-18 on radiance 2.1.0 (27B, TP2): fast and full tiers ran end to end; decode efficiencies match the 2026-11-17 SOL check (0.95 at C=1) |

## Measured on the reference machine (2× Radeon AI PRO R9700, 2026-11-17)

Ceilings from `bin/gpu-lab-calibrate` (both cards at the AUTO power level, 330 W cap; raw logs under the results dir,
`calibrate-20261117-1624`):

| | 0000:13:00.0 | 0000:03:00.0 (display) |
|---|---|---|
| stream | 673.7 GB/s | 629.3 GB/s |
| host to device | 7.2 GB/s (Gen4 x4 upstream) | 46.5 GB/s (Gen5 x16) |
| WMMA fp8 / iu8 / bf16 / fp16 | 323.9 / 327.2 / 167.2 / 170.7 TFLOP/s | 316.7 / 319.6 / 163.0 / 166.1 |
| dispatch, plain / graph | 2.94 / 2.38 µs | 2.65 / 2.20 µs |
| card to card | 6.9 GB/s each way (bound by the x4 hop) | |

The 7% stream gap is memory clock: 0000:13:00.0 runs its memory at 1349 MHz (LACT), the display card at the stock
1258. SOL uses the slower card. Against a real pass (radiance 2.1.0, Qwen3.8-27B IQ8R RTN, TP2, decode): SOL floor
20.6 ms vs 21.64 ms measured at C=1 (95%), 21.7 vs 24.78 ms at C=8 (87.5%).

## External tools (in `.venv`, newest releases as of 2026-11-17)

| tool | used for | pinned | source |
|---|---|---|---|
| TraceLens | rocprofv3 JSON and Perfetto trace reports | v1.1.0 (git `029d12e`) | GitHub tag; PyPI's "TraceLens" is an unrelated project |
| HTA (package `traceinsight`, module `hta`) | PyTorch/Kineto trace analysis (rank skew, host gaps) | v0.6.1 | GitHub tag; PyPI is at 0.5.0 |
| Magpie | compares candidate kernel implementations | v0.3.0 + `patches/magpie-metrix-default-weights.patch` | `third_party/Magpie` checkout on the test path; upstream PR #70 still unmerged, so the patch stays |
| Metrix, Linex (IntelliKit) | counter-derived metrics; source-line stalls | v0.1.1 (prerelease) | GitHub tag; both need working counters (see below) |
| Kernel Tuner | HIP kernel autotuning | 1.6.0 | PyPI |
| GuideLLM | HTTP serving load sweeps | 0.8.1, with CPU-only torch 2.15.0 | PyPI; the default torch would pull CUDA libraries |
| pytest, PyYAML | tests; kernel metadata in `lds-check` | 9.0.3, 6.0.3 | PyPI |

## ROCm

| what | version | where |
|---|---|---|
| TheRock wheels: hipcc (HIP 7.16, AMD clang 24), rocprofv3 1.4.1, llvm-readobj, gfx1201 device libs | 10.1.0 | own env made by `envs/rocm_env_setup.sh TARGET [--with-torch]` (6.6 GB without torch; the reference environment also has torch 2.14.0+rocm10.1.0 and exllamav3's Python deps, 9.3 GB). Use it with `export ROCM_PATH=$(TARGET/bin/rocm-sdk path --root) PATH=TARGET/bin:$PATH` |
| radiance build image | 7.2.4 apt (rocprofiler-sdk 1.1.0); newest apt release | radiance upstream owns the image |

## Not in `.venv`, and why

| tool | state | newest | blocker |
|---|---|---|---|
| ROCm in the radiance build image | 7.2.4 apt (profiler SDK 1.1.0) | 7.2.4 is the newest apt release | radiance upstream owns the image |
| Kerncap (IntelliKit) | not installed | v0.1.1 | C++ HSA interceptor; builds with `hipcc` inside a ROCm environment |
| Accordo, Nexus (IntelliKit) | not installed | v0.1.1 | need `kerneldb`, which needs `libdwarf-devel`; build in a container |
| exllamav3 | `third_party/` upstream v1.6.7 + `patches/exllamav3-1.6.7-*` (the fork's gfx1201 SAD decode and the ROCm include fix, carried over) | v1.6.7 | builds with torch 2.14/ROCm 10.1 only with `CC`/`CXX` set to ROCm's clang (GCC 16's `<format>` breaks on HIP's `__noinline__` macro); GPU-verified 2026-11-17: 4B EXL3 3.0 bpw vs bf16, 10 rows, KL 0.0799, top-1 0.881. The 1.4.6 fork no longer builds on this host, so equivalence with it is not measured |
| rocprof-trace-decoder | 0.1.6 binary (the newest standalone release) | 0.2.2 exists only as source in the ROCm monorepo | needed only for ATT; build from source if 0.1.6 falls short |
| AMD uProf | not installed | n/a | download not approved |

## Hardware counters on gfx1201

**Working, with ROCm 10.1's profiler (rocprofv3 1.4.1), measured 2026-11-17 on 0000:13:00.0.** Known-answer check
`trace/counter_probe.hip` (vector add, SQ_WAVES must be N/32):

```sh
export ROCR_VISIBLE_DEVICES=1    # or GPU-<unique_id>: one card; with every GPU visible it also works and warns about the iGPU
rocprofv3 --pmc SQ_WAVES GRBM_COUNT GRBM_GUI_ACTIVE -d OUT -o p --output-format csv -- ./counter_probe
```

| case | result |
|---|---|
| one counter, one card, AUTO power level | SQ_WAVES = 131072 (exact), clean exit, no VRAM or KFD client left |
| three counters in one pass | SQ_WAVES 131072, GRBM_COUNT = GRBM_GUI_ACTIVE = 170448 |
| every GPU visible (iGPU included), kernel on device 1 | same SQ_WAVES; one warning that the iGPU has no counters |
| L2 counters (GL2C_HIT_sum, GL2C_MISS_sum) at AUTO | **0**: AUTO gates the counter clock in some blocks on RDNA3/4; needs the stable power level (`profile_standard`, root), per AMD's docs and [rocprofiler-sdk #156](https://github.com/ROCm/rocprofiler-sdk/issues/156) |
| host-trap PC sampling | **not available**: `rocprofv3-avail list --pc-sampling` lists no agent on this kernel (7.2.9-ogc) |

The 2026-10-18 failure (`std::out_of_range` in setup, then a teardown hang that left a process holding VRAM) was
with the older profiler (rocprofiler-sdk 1.1.0, ROCm 7.2.4, radiance build container). Upstream issue
[#157](https://github.com/ROCm/rocprofiler-sdk/issues/157) is still open; 1.4.1 fixes a counter-collection stall. The
same program was not re-run on 1.1.0 (that image is gone), so "fixed by the newer profiler" is the likely reading,
not a proven one. The radiance build image still ships the old profiler: use the ROCm 10.1 env for counters.
ATT on gfx1201 is trace-only (no counter streaming).
