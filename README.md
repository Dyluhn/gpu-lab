# gpu-lab

Measured-ceiling tools for LLM inference on AMD RDNA 3 and RDNA 4 GPUs and APUs.

**Testing a kernel edit?** Start with `bin/gpu-lab feedback devices` and the
[feedback guide](docs/FEEDBACK.md). Compare a change against a reference on a selected GPU,
read a compact JSON verdict and rerun the exact workload. Includes HIP and PyTorch examples,
parameter search, Radiance fixture replay and offline model checks.

gpu-lab answers four questions with numbers you measured, not datasheet values:

1. **What can this machine do?** `gpu-lab-calibrate` measures memory bandwidth, host-to-device bandwidth, sustained
   WMMA TFLOP/s per dtype, kernel dispatch latency and card-to-card bandwidth.
2. **How fast could this model run on it?** `sol-model` reads a Hugging Face `config.json` and those ceilings and gives
   the speed-of-light floor of one decode or prefill step, and what bounds it.
3. **Does my serving engine hold up?** `gpu-lab-contract` drives any OpenAI-compatible server through decode at every
   batch size, context depths, prefill lengths, prefix caching, batch invariance, preemption, determinism, request
   features and a soak, and judges each cell by rule against the floor.
4. **Is my quantized model still the same model?** `kld-compare` scores KL divergence and top-1 agreement between two
   servers, two saved logprob files, or two EXL3 checkpoints.

Plus the safety and analysis tools around them: a GPU job guard, a clean-teardown helper, an LDS/VGPR checker for
compiled kernels, a trace analyzer and a kernel parameter search.

## 60-second quickstart

```sh
git clone https://github.com/Dyluhn/gpu-lab && cd gpu-lab    # mirror: https://codeberg.org/dyluhn/gpu-lab
uv sync --group dev                     # or: python3 -m pip install pyyaml pytest
uv run python -m pytest -q              # fast CPU suite, a few seconds, no GPU needed
```

With ROCm installed (`hipcc` on `PATH`, or `ROCM_PATH` set):

```sh
lspci -D | grep -iE 'vga|display'      # find your card's PCI address, e.g. 0000:01:00.0
bin/gpu-lab-calibrate --cards 0000:01:00.0 --primary 0000:01:00.0 \
    --results runs/calib-1 --machine machine.json --dry-run     # builds for the detected ISA, prints the plan
bin/gpu-lab-calibrate --cards 0000:01:00.0 --primary 0000:01:00.0 \
    --results runs/calib-2 --machine machine.json               # measures; writes machine.json (backs it up first)

bin/sol-model --config path/to/config.json --machine machine.json \
    --phase decode --batch 1 --context 4096 --compute-dtype bf16 --bits experts=4.25,attention=8,kv=8

bin/gpu-lab-contract run --url http://127.0.0.1:8000 --model MODEL_ID \
    --contract contract/contracts/fast.yaml --out runs/contract-1 \
    --metrics-map contract/metrics_maps/vllm.json               # or llamacpp.json, radiance.json, minimal_http_only.json
```

`--dry-run` compiles the HIP benchmarks, so it also needs `hipcc`; it executes nothing on the GPU.

## Supported hardware

The ISA is read per card from the kernel's KFD topology; `--arch gfxNNNN` overrides it.

| | RDNA 4 (gfx1200, gfx1201) | RDNA 3 (gfx1100–gfx1103, gfx1150, gfx1151) |
|---|---|---|
| WMMA dtypes measured | fp8, iu8, bf16, fp16 | iu8, bf16, fp16 (no fp8 WMMA in hardware: reported as `SKIP`) |
| `gpu-lab-calibrate` | run on 2× Radeon AI PRO R9700 | every benchmark builds and emits real `v_wmma_*` instructions; not yet run on a card |
| APUs / iGPUs | n/a | `unique_id` 0 is handled (card selected by its ROCr ordinal); one card means no `peer` test and `tp=1` |
| `lds-check` | checked on real gfx1201 objects | checked on real gfx1103 objects |
| `gpu-safe-exit` | run on an R9700 | not yet run on a card (nothing in it is ISA-specific) |
| `tune-search` | compiled and run on an R9700 | compiled |

`sol-model` and `gpu-lab-contract` are hardware-agnostic: they use whatever ceilings you calibrated and whatever server
you point them at. TOOLS.md has every tool's exact verification status and the reference machine's measured numbers.

## Tools

| command | what it answers |
|---|---|
| `bin/gpu-lab-calibrate` | this machine's ceilings (stream, H2D, WMMA per dtype, dispatch, card-to-card) → `machine.json` |
| `bin/sol-model` | the speed-of-light floor of one decode/prefill step for a model on that machine, per rank, and its bound |
| `bin/gpu-lab-contract` | whether a running OpenAI-compatible server holds at every operating point (`contract/README.md`) |
| `bin/kld-compare` | KL divergence / top-1 agreement between two models (`--backend openai`, `saved` or `exllamav3`) |
| `bin/gpu-guard` | a job wrapper: card idle and healthy before and after, VRAM limits, driver-fault watch, emergency stop |
| `bin/gpu-safe-exit` | tear a GPU process down without a driver hang (`bin/rdna4-exit` is the old name) |
| `bin/lds-check` | LDS bytes per kernel against its target's limit, plus VGPRs, SGPRs, spills, scratch |
| `bin/trace-analyze` | where device time goes, by op class, from rocprofv3 or PyTorch traces (`--categories generic_hip\|vllm\|radiance\|FILE`) |
| `bin/tune-search` | which kernel parameter combinations to try within the LDS limit; optionally compiles each |
| `bin/gpu-lab`, `bin/gpu-lab-queue` | optional adapter for the radiance inference engine (`radiance/README.md`) |

## New models and new engines

- **A model architecture gpu-lab doesn't know:** `modelshape` is fail-closed — every `config.json` key must be
  understood or the model is refused by name, and every family has a fixture whose parameter count matches the
  checkpoint exactly. Register your own family without forking with `--family-module my_family.py`, or explore an
  unknown architecture with `--best-effort` (warns instead of refusing; counts unverified). See
  [docs/ADDING_A_MODEL.md](docs/ADDING_A_MODEL.md). Built in: Llama, Mixtral, Mistral, Gemma 3, Gemma 4 (dense and
  MoE), Qwen3 MoE, Qwen3.5/3.8 (dense and MoE), Qwen4 MoE and the hybrid Qwen4 experimental family, DeepSeek-V3, Ling (`bailing_moe`).
- **A serving engine:** anything that speaks the OpenAI HTTP API works with `gpu-lab-contract` and
  `kld-compare --backend openai`. A metrics map tells the contract where your engine's Prometheus counters are. See
  [docs/ADDING_AN_ENGINE.md](docs/ADDING_AN_ENGINE.md).

## Layout

```
calibrate/   HIP microbenchmarks + runner          modelshape/  config.json -> exact parameter counts
sol/         speed-of-light step model             contract/    serving contract runner, presets, fake server
kld/         KL comparison backends                trace/       trace analyzer, category presets, counter probe
safety/      gpu-safe-exit, lds-check              guard/       gpu-guard
tuning/      kernel search spaces                  radiance/    optional radiance engine adapter
claude/      optional Claude Code GPU-gate hook and MCP config (not installed by default)
third_party/ optional submodules (Magpie, exllamav3); patches/ holds the local changes applied to them
```

**Optional submodules.** Nothing in the core needs them, and a plain `git clone` leaves `third_party/` empty; the
tests that need them skip by name. For the exllamav3 KLD backend or Magpie's kernel comparison:
`git submodule update --init && scripts/apply_patches.sh`.

## Tests

```sh
uv run python -m pytest -q          # fast CPU suite (CI, every push)
uv run python -m pytest -q -m slow  # slow CPU tests: real fake-server contract rounds, hipcc builds (~75 s)
python3 -m unittest discover -s radiance -p 'test_*.py'
python3 scripts/check_privacy.py    # no personal paths, hosts, private IPs or secrets in the tree
```

Install the optional analysis tools (TraceLens, HTA, kernel_tuner, GuideLLM, IntelliKit) with `uv sync --all-groups`.
`envs/rocm_env_setup.sh` builds a ROCm environment from AMD's TheRock wheels.

## License

Apache-2.0 (LICENSE). `calibrate/wmmapeak.hip` is derived from the radiance engine; see `calibrate/NOTICE`.
Contributions welcome: CONTRIBUTING.md.
