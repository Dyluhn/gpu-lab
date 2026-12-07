---
name: gpu-lab
description: Which gpu-lab command answers which GPU performance question (speed-of-light floor, where step time goes, kernel LDS limits and tuning, EXL3 KL, radiance speed/A-B/KL passes, the serving contract that checks every concurrency, context, prompt length, cache and request feature), and the rules for running anything on a card. Works for any model architecture; radiance is the only engine it drives.
---

# gpu-lab

Read `TOOLS.md` first: each command's assumptions and how far it has been verified. Nothing in gpu-lab assumes a
model, a plugin or a machine; models come in as `config.json` or a `.rad`, machines as `machine.json`.

## Which command

| question | command |
|---|---|
| What is the floor for this step, and what bounds it? | `bin/sol-model --config C --machine M --phase decode\|prefill --batch B --context L --compute-dtype D [--tp N] [--bits experts=4 ...] [--step-ms T]` |
| Where does device time go, by op class and rank? | `bin/trace-analyze` on a rocprofv3 trace (`rocprofv3 --kernel-trace`) |
| Will this kernel fit in LDS? | `bin/lds-check <code object>` |
| Which kernel parameters to try? | `bin/tune-search --space <space.json>` (format: `tuning/README.md`) |
| Did an EXL3 quant lose quality? | `bin/kld-compare --reference R --candidate C` |
| Is a radiance build faster or worse? | `bin/gpu-lab speed\|ab\|kl --release V --profile P ...` (`radiance/README.md`) |
| A sandboxed worker needs a build or a GPU run | it writes a request; `bin/gpu-lab-queue` runs it (`radiance/README.md`) |
| Does a change hold at every C, context depth and prompt length, with caching and the standard request features? | `bin/gpu-lab kernels` (rad-kbench at the contract's batch sizes, one card) and `bin/gpu-lab contract` (the live server); any other OpenAI-compatible server: `bin/gpu-lab-contract run` (`contract/README.md`) |

## Rules for running on a card

1. Every GPU run goes through `bin/gpu-guard` (or the radiance session runner, which does the same): lock, idle
   check, timeout, clean teardown (`bin/gpu-safe-exit`), post-check. A run that skips it is not evidence.
2. Never target the card that drives the display unless told to; it is `display_card` in the machine config.
3. SOL ratios use measured ceilings only (`calibration` in the machine config, each with provenance). If one is
   missing, measure it; never fall back to a datasheet number.
4. Hardware counters work with the ROCm 10.1 profiler (rocprofv3 1.4.1) and one card visible; the radiance build
   image's older profiler crashes. L2 counters read 0 unless the card is at the stable power level. PC sampling is
   not available on this kernel. Check a setup with `trace/counter_probe.hip` (SQ_WAVES must be N/32) before
   trusting any counter (TOOLS.md, "Hardware counters").
5. A kernel or engine change is not done at one operating point: `gpu-lab kernels --contract fast` and
   `gpu-lab contract --contract fast` pass on every change; before a release, `gpu-lab kernels --contract full` and
   `gpu-lab contract --contract full --spec-depth N` (N = the shipped draft depth; another depth M adds a
   `--spec-depth M --only spec decode` run merged with it). On 2.x `gpu-lab contract` runs every server variant
   the tier needs (main, small-KV for preemption, spec, and the half-hour soak for full) and exits with their
   merged verdict. A skipped or untested cell is not a pass (contract/README.md, "Tiers").
6. `gpu-lab` passes are the quick tier (one pass per arm). A claim that one build is faster needs the passes
   repeated in reversed order and judged with paired statistics (labbook), not one quick pass.

## Setup

`uv sync --all-groups` for the Python tools; `envs/rocm_env_setup.sh TARGET` for ROCm (hipcc, rocprofv3). Tests:
`python3 -m pytest -q -rs` and `python3 -m unittest discover -s radiance -p 'test_*.py'`.
