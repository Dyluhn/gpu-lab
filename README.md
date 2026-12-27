# GPU Lab

[![CI](https://github.com/Dyluhn/gpu-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Dyluhn/gpu-lab/actions/workflows/ci.yml)
[Kernel tuning](docs/FEEDBACK.md) · [Engine adapters](docs/ADDING_AN_ENGINE.md) · [Performance](docs/PERFORMANCE.md) · [Agent handbook](AGENTS.md) · [Releases](https://github.com/Dyluhn/gpu-lab/releases)

GPU Lab is a Linux toolkit for **optimizing GPU kernels and testing inference
engines**. Use it to find expensive kernels in a trace, check an edit against
a numerical reference, and measure the effect on a full workload.

- [**Tune a kernel**](#optimize-a-gpu-kernel) — Compare tile sizes, memory
  layouts, or entire implementations with paired timings for each input shape.
- [**Test an engine**](#test-an-inference-engine) — Run the same cases
  through Python, HTTP, or a local executable.
- [**Catch regressions**](#check-for-regressions) — Choose which workloads
  must improve together and set limits on the other metrics.

## Benchmark results

Selected results from local runs on AMD Radeon AI PRO R9700 GPUs. The first
four rows measure individual kernels. The last two compare model configurations.

| Workload | Before → after | Time saved |
| --- | ---: | ---: |
| [HIP transpose](examples/feedback/transpose.hip), 4096 × 4096, 32-bit unsigned integers | 6.73 → 0.77 ms | 88.6% |
| [INT8 matrix multiply](docs/RADIANCE_RESULTS.md#int8-matrix-multiplication), M=65, N=512, K=5120 | 39.13 → 10.005 µs | 74.4% |
| [Typical sampling](docs/RADIANCE_RESULTS.md#sampling-accuracy-and-cost), 128 rows × 1,024 candidates | 649.29 → 351.21 µs | 45.9% |
| [Paged attention](docs/RADIANCE_RESULTS.md#paged-attention-with-an-int8-kv-cache), 2,048 query rows, INT8 cache | 382.22 → 254.52 µs | 33.4% |
| [Inkling 2 Mini](docs/RADIANCE_RESULTS.md#inkling-2-mini-decode), decode with fused attention and graph replay | 56.07 → 10.55 ms | 81.2% |
| [Qwen3.8 Flash Next](docs/RADIANCE_RESULTS.md#qwen38-flash-next-serving-configurations), first token, FP8/IQ4R vs. EXL3 | 156.09 → 108.66 ms | 30.4% |

The tiled INT8 kernel ran faster on **all 42 shapes** that used it, with a
median latency reduction of 12.6%. In [Qwen3.8-27B](docs/RADIANCE_RESULTS.md#qwen38-27b-prompt-processing),
the matrix and attention changes together cut time to first token from
48.1 to 44.4 ms on a 65-token prompt. Both builds still missed two efficiency
targets.

[Full results and correctness checks](docs/RADIANCE_RESULTS.md) ·
[96 matrix shapes](docs/benchmarks/iq8r-gemm.csv) ·
[59 attention cases](docs/benchmarks/int8-attention.csv)

## Try it without a GPU

Use Python 3.11 or newer on Linux. Install with [uv](https://docs.astral.sh/uv/)
and analyze the bundled synthetic trace.

```sh
uv tool install \
  https://github.com/Dyluhn/gpu-lab/releases/download/v0.6.0/gpu_lab-0.6.0-py3-none-any.whl
gpu-lab init sample --template demo
gpu-lab feedback rank sample/fixtures/kernel_trace.csv --top 3
gpu-lab run sample --out runs/demo
```

The GPU was busy for 5.0 ms of the 5.8 ms example. The matrix multiply
accounted for 2.8 ms on its own, or 56% of busy time. The ranking reports
0.4 ms of overlapping work separately. Open `runs/demo/report.html` to
inspect the trace, latency estimates, and output comparison.

<details>
<summary>Install with pip or run from a checkout</summary>

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install \
  https://github.com/Dyluhn/gpu-lab/releases/download/v0.6.0/gpu_lab-0.6.0-py3-none-any.whl
```

To use the development checkout, clone the repository and activate its environment.

```sh
git clone https://github.com/Dyluhn/gpu-lab.git
cd gpu-lab
uv sync --frozen --python 3.12 --group dev
. .venv/bin/activate
gpu-lab demo --out runs/demo
```

</details>

## Optimize a GPU kernel

### Compare two HIP kernels

The [transpose example](examples/feedback/transpose.hip) compares direct
writes with a tiled version that uses shared memory. Both check every output
element before timing.

From a checkout with ROCm and `hipcc`, run `gpu-lab devices`. Set `pci` and
`arch` below to match an idle GPU without a connected display.

```sh
pci=0000:01:00.0
arch=gfx1201
src=examples/feedback/transpose.hip
mkdir -p build
hipcc -O3 --offload-arch="$arch" "$src" -o build/plain
hipcc -O3 --offload-arch="$arch" -DTILED "$src" -o build/tiled

gpu-lab feedback run --device "$pci" --pairs 3 --margin-pct 2 \
  --baseline build/plain --candidate build/tiled --out runs/transpose
gpu-lab feedback inspect runs/transpose --full
```

Keep the baseline fixed, edit the `TILED` branch, and rebuild the candidate.
Use a fresh `--out` directory for each comparison. A negative `change_pct`
means lower latency. The verdict accounts for timing variability and the
2% margin.

[Search block sizes](docs/FEEDBACK.md#search-a-parameter-space) ·
[Write a custom benchmark worker](docs/FEEDBACK.md#connect-another-engine-or-architecture) ·
[Compile without a GPU](docs/HARDWARE.md#compile-without-a-gpu)

### Compare PyTorch implementations

Use a `python3` environment with ROCm, CUDA, or XPU PyTorch. The starter
compares two projections with one wider projection at 1, 128, and 512 rows.
Each result is checked against a CPU `float64` reference.

```sh
gpu-lab init kernels --template kernel
gpu-lab devices
# Set device in kernels/gpu-lab.toml to a free, non-display GPU's PCI address.
gpu-lab run kernels
```

Edit `forward(x, w)` in `kernels/joined.py` to try another implementation.

## Test an inference engine

For an OpenAI-compatible server, substitute the endpoint and model ID.

```sh
gpu-lab engine --url http://127.0.0.1:8000/v1 --model MODEL_ID \
  --prompt "Name a primary color." --stream --warmup 1 --repeat 10
```

For a Python model, run `gpu-lab init my-engine --template python`. Replace
`predict(request)` in `my-engine/predict.py` and put inputs and expected
answers in `my-engine/cases.jsonl`. Remove `synthetic = true` from
`my-engine/gpu-lab.toml`, then run `gpu-lab run my-engine`.

The [adapter guide](docs/ADDING_AN_ENGINE.md) covers Ollama, custom HTTP
APIs, native binaries, and persistent workers. Call
[`gpu_lab.engines.evaluate`](docs/ADDING_AN_ENGINE.md#in-process-api)
to test a model already loaded in your application.

## Check for regressions

Set the required gains, protected metrics, and tolerances in
[`performance.toml`](examples/workflows/performance/performance.toml).
This offline example uses synthetic measurements.

```sh
gpu-lab init lab --template performance
cd lab
gpu-lab perf plan
gpu-lab perf screen --candidate candidate.json --only single
gpu-lab perf check --candidate candidate.json
```

- `perf plan` estimates that memory bandwidth limits `single`. It
  [compares alternatives](docs/PERFORMANCE.md#calculate-gaps-and-compare-alternatives)
  such as packing weights and replaying a graph.
- `perf screen` checks the selected workload. Here, the 1.12 ms baseline
  sits 0.344 ms above the modeled minimum. The gap is an estimate.
- `perf check` requires both `single` and `busy` to cut step time by at
  least 3% in every pair. A loss over 1% on any of the six protected
  metrics blocks acceptance.

Each accepted improvement updates `runs/performance/report.html`. Run the
last command again to see `SHORTFALL`. The previous report stays intact.

[Download an offline report with two improvements and a regression](https://github.com/Dyluhn/gpu-lab/releases/download/v0.6.0/gpu-lab-performance-example.zip)

<details>
<summary>Preview the synthetic performance report</summary>

![Performance report with two targets, six protected metrics and a history of accepted improvements](docs/assets/performance-report.png)

</details>

For agents and CI, add `--brief` to a check for compact JSON or `--events`
for live results. Run `gpu-lab guide --list` to browse the [agent handbook](AGENTS.md)
offline. Start with `gpu-lab guide loop` for a single edit.

The [performance guide](docs/PERFORMANCE.md) covers live measurements,
estimating headroom from GPU calibration, and optional
[Lean 4 checks](docs/PERFORMANCE.md#lean-4-checks) of the arithmetic.

## Hardware support

Remote engine tests and saved traces work without a local GPU. AMD RDNA 4
has physical test results. NVIDIA CUDA and Intel Level Zero are experimental.
Both pass offline compilation and simulated driver tests. Physical testing
on NVIDIA and Intel is still pending.

Only run trusted workflows. Workers execute local code and server checks send
requests. Review logs for prompts, endpoints, and paths before sharing.

[Hardware and calibration](docs/HARDWARE.md) · [Workflows and CI](docs/WORKFLOWS.md) · [Command reference](TOOLS.md) · [Contributing](CONTRIBUTING.md)

## License

[Apache-2.0](LICENSE). The WMMA benchmark derives from Radiance. See
[calibrate/NOTICE](calibrate/NOTICE) for attribution.
