# GPU Lab

[![CI](https://github.com/Dyluhn/gpu-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Dyluhn/gpu-lab/actions/workflows/ci.yml)
[Releases](https://github.com/Dyluhn/gpu-lab/releases) · [Agent handbook](AGENTS.md) · [Performance](docs/PERFORMANCE.md) · [Workflows](docs/WORKFLOWS.md) · [Command reference](TOOLS.md) · [Contributing](CONTRIBUTING.md)

GPU Lab tests inference engines against the same inputs, expected outputs and
latency limits. Connect an HTTP server, Python model, local command or persistent
adapter. You can also estimate latency from hardware measurements, analyze
traces and compare kernel changes. Define the workloads that must improve
together and protect the rest against regressions.

Run a command on its own, or keep the steps and acceptance limits in a
`gpu-lab.toml` file alongside your project. One run gives you a browser report,
a Markdown summary, structured JSON and an exit status for CI.

[Connect an engine](docs/ADDING_AN_ENGINE.md) · [GPU support and validation](docs/HARDWARE.md)

**Hardware status** · The engine client works without a local GPU. AMD RDNA 4 has
on-card results. NVIDIA CUDA and Intel Level Zero are experimental. Their offline
compiler checks and simulated driver tests pass, with physical validation pending.

## Try it without a GPU

Use Linux and Python 3.11 or newer. The core package needs only PyYAML.
With [uv](https://docs.astral.sh/uv/), install the [release wheel](https://github.com/Dyluhn/gpu-lab/releases/tag/v0.6.0)
and run the offline demo.

```sh
uv tool install https://github.com/Dyluhn/gpu-lab/releases/download/v0.6.0/gpu_lab-0.6.0-py3-none-any.whl
gpu-lab doctor
gpu-lab demo --out runs/demo
```

<details>
<summary>Install with pip or run from a checkout</summary>

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install https://github.com/Dyluhn/gpu-lab/releases/download/v0.6.0/gpu_lab-0.6.0-py3-none-any.whl
gpu-lab --version
```

For local development, clone the repository and use the checked-in launcher.

```sh
git clone https://github.com/Dyluhn/gpu-lab.git
cd gpu-lab
uv sync --frozen --python 3.12 --group dev
bin/gpu-lab demo
```

A plain clone is enough. Optional third-party submodules are only needed for specific integrations.
</details>

Open `runs/demo/report.html` locally. Expand any step to inspect its numbers and
limits. The **synthetic example** uses a small model configuration, invented
hardware ceilings, a trace and two sets of saved token probabilities. It downloads
no model, starts no server and performs no GPU work.

![Synthetic example report showing a memory-bound decode step, a compute-bound prefill step, trace utilization and KL divergence](docs/assets/demo-report.png)

## Check an optimization

Start with an offline example. The numbers in this walkthrough are synthetic.

```sh
gpu-lab init lab --template performance
cd lab
gpu-lab perf plan
gpu-lab perf screen --candidate candidate.json --only single --brief
gpu-lab perf check --candidate candidate.json --events
gpu-lab perf status --brief
```

A screen gives quick feedback on selected workloads. A full check tests every
workload against its independent answer, compares alternating pairs, and checks
each metric against the reference and prior improvements. A win in one case
cannot offset a loss outside another case's budget.

Open **`runs/performance/report.html`**. Each accepted improvement updates this
page and adds a link to the original evidence. Repeating the same check falls
short of the new target and leaves the page intact.
[Download the offline example with two improvements](https://github.com/Dyluhn/gpu-lab/releases/download/v0.6.0/gpu-lab-performance-example.zip).

![Synthetic performance report with two targets, six protected metrics and a history of accepted improvements](docs/assets/performance-report.png)

For live CPU measurements, start with `gpu-lab init local --template comparison`
and `gpu-lab run local`. Replace the two classifiers with your engine profiles.
You can also keep models loaded with [`gpu_lab.perf.measure`](docs/PERFORMANCE.md#keep-applications-loaded)
or supply paired JSON from any language.

The [performance guide](docs/PERFORMANCE.md) covers choosing workloads, pricing
alternative calculations on a calibrated GPU and checking the arithmetic with
optional Lean 4. The [agent handbook](AGENTS.md) explains how to diagnose a
failed check and choose the next experiment. Read it offline with
`gpu-lab guide --list` and `gpu-lab guide loop`.

## Connect your inference engine

Already have the model loaded in Python? Call
[`gpu_lab.engines.evaluate`](docs/ADDING_AN_ENGINE.md#in-process-api) in
your application or test suite.

Try a Python adapter with two small numerical test cases. The starter runs offline.

```sh
gpu-lab init my-engine --template python
gpu-lab run my-engine --out runs/first-engine
```

Replace `predict(request)` in `my-engine/predict.py` with your inference call.
Load the model once at module scope. Set `interpreter` in `engine.toml` to use an
existing Python environment. Put inputs and optional expected answers in
`cases.jsonl`. Remove `synthetic = true` when using your own model and cases.

For an existing OpenAI-compatible server, supply its URL and model ID.

```sh
gpu-lab engine --url http://127.0.0.1:8000/v1 --model MODEL_ID \
  --prompt "Name a primary color." --stream --warmup 1 --repeat 10
```

The [adapter guide](docs/ADDING_AN_ENGINE.md) covers Ollama, custom JSON APIs,
streaming, native binaries and other languages. Use the same case file in two
workflow steps to compare engines. GPU Lab reports token rates only when the
engine supplies counts for every measured request.

## Make it yours

```sh
gpu-lab init my-lab
cd my-lab
# Edit gpu-lab.toml and replace the example inputs.
gpu-lab run --dry-run
gpu-lab run --out runs/first
gpu-lab report runs/first --json
```

Choose a starting point with `gpu-lab init DIRECTORY --template NAME`.

| Template | What it does | What you supply |
|---|---|---|
| [`demo`](examples/workflows/demo/gpu-lab.toml) | Models decode and prefill, analyzes a trace and compares outputs | Nothing. Replace the fixtures and remove `synthetic = true` when using real data. |
| [`performance`](examples/workflows/performance/performance.toml) | Screens edits, prices alternative calculations and records accepted gains | Offline fixtures or fresh measurements from your harness |
| [`comparison`](examples/workflows/comparison/performance.toml) | Times two local classifiers on single and batched inputs | The bundled CPU models or your engine profiles and cases |
| [`python`](examples/workflows/python/gpu-lab.toml) | Loads a Python function once and checks numerical predictions | Your SDK and callback, or use the bundled example |
| [`engine`](examples/workflows/engine/gpu-lab.toml) | Exchanges JSON Lines with a persistent program in any language | Your adapter, or use the offline classifier |
| [`openai`](examples/workflows/openai/engine.toml) · [`ollama`](examples/workflows/ollama/engine.toml) | Sends streaming prompts to a running service | URL and served model name |
| [`http`](examples/workflows/http/engine.toml) | Maps inputs to a JSON request and reads response fields | Your API schema |
| [`model`](examples/workflows/model/gpu-lab.toml) | Calibrates one GPU, then uses its measured ceilings for a decode estimate | An idle non-display GPU, [backend prerequisites](docs/HARDWARE.md) and your model's `config.json` |
| [`server`](examples/workflows/server/gpu-lab.toml) | Checks API behavior and deterministic generation over HTTP | A running server you control, its URL and model ID |
| [`kernel`](examples/workflows/kernel/gpu-lab.toml) | Compares two PyTorch implementations against an independent answer | An idle non-display GPU and ROCm, CUDA or XPU PyTorch in the worker's `python3` |

A workflow can be as small as this check on a saved rocprofv3 trace.

```toml
schema = 1
name = "Decode trace"

[steps.decode]
tool = "trace"
path = "profiles/kernel_trace.csv"
steps = 100
categories = "generic_hip"
limits = { min_busy_pct = 80, max_step_ms = 4.5 }
```

Here `steps = 100` is the number of decode steps captured in the trace. Set limits
from your baseline. A failed limit stops the run, preserves the evidence and exits
with `1`. Without `--out`, each run creates a fresh directory under `runs/`.
[See the full workflow reference and CI recipe](docs/WORKFLOWS.md).

## Work directly with a tool

Use `gpu-lab --help` to browse commands and `gpu-lab help COMMAND` for options.

| Goal | Command | Guide |
|---|---|---|
| Check the installation or find a card | `doctor`, `devices` | [Device selection](docs/HARDWARE.md) |
| Read the offline agent instructions or look up a topic | `guide`, `guide --list` | [Agent handbook](AGENTS.md) |
| Check gains, protect other workloads and find performance gaps | `perf plan`, `perf screen`, `perf check`, `perf status`, `perf prove` | [Performance guide](docs/PERFORMANCE.md) |
| Test an engine against reusable cases | `engine` | [Engine adapters](docs/ADDING_AN_ENGINE.md) |
| Compile and inspect kernels on a CPU host | `compile` | [Offline checks](docs/HARDWARE.md#compile-without-a-gpu) |
| Validate one physical GPU | `verify` | [Validation report](docs/HARDWARE.md#share-a-validation-result) |
| Measure memory, matrix throughput, links and dispatch | `calibrate` | [Hardware calibration](calibrate/README.md) |
| Estimate a step's lower bound from those measurements | `sol` | [Model assumptions](sol/NOTES.md) · [Add a model](docs/ADDING_A_MODEL.md) |
| Analyze rocprof CSV, JSON or PyTorch traces | `trace`, `trace capture`, `trace probe` | [Tracing](docs/WORKFLOWS.md#trace) |
| Score KL divergence and top-1 agreement | `kld` | [Saved files, servers and EXL3](kld/README.md) |
| Check an existing server or run GuideLLM | `contract run`, `contract verdict`, `benchmark` | [Serving contracts](contract/README.md) · [Add an engine](docs/ADDING_AN_ENGINE.md) |
| Compare workers or review saved comparisons | `feedback` | [Kernel feedback](docs/FEEDBACK.md) |
| Enumerate or compile variants and inspect objects | `tune`, `lds` | [Tuning](tuning/README.md) |
| Monitor a GPU job or stop a process you own | `guard`, `safe-exit` | [Command reference](TOOLS.md) |
| Work with a Radiance release or a trusted build queue | `radiance`, `queue` | [Radiance adapter](radiance/README.md) |

### First hardware measurement

```sh
gpu-lab doctor
gpu-lab devices
# Replace this example with a free, non-display PCI address from the list.
pci=0000:01:00.0
gpu-lab calibrate --device "$pci" --out runs/card --dry-run
gpu-lab calibrate --device "$pci" --out runs/card
gpu-lab sol --machine runs/card/machine.json --config /path/to/config.json \
  --phase decode --batch 1 --context 4096 --compute-dtype fp16
```

The guarded path checks the device, reserves it and verifies its runtime identity. It
refuses display cards and busy devices. `calibrate --dry-run` previews the selection.
The separate low-level `calibrate raw --dry-run` **compiles** the HIP benchmarks.

AMD uses ROCm with `hipcc`. The experimental NVIDIA and Intel paths support one
discrete GPU at a time and use a GPU-enabled PyTorch interpreter for calibration.
See the [support matrix](docs/HARDWARE.md) for requirements and
[TOOLS.md](TOOLS.md) for dated hardware evidence.

## Integration notes

- Only run trusted workflows. Workers execute local code and server checks send requests.
  Review logs and JSON before sharing them. They can include paths, prompts, device IDs and endpoints.
- The offline tools need no ROCm installation. Full-vocabulary NPZ scoring needs NumPy.
  Optional trace readers, counters, kernel tuning and serving tools have separate
  [Python 3.12 dependency groups](CONTRIBUTING.md#setup).
- Upgrading from 0.3? All checkout launchers in `bin/` still work. Existing Radiance
  invocations such as `gpu-lab speed` still route to the adapter. New integrations can
  use `gpu-lab radiance speed`. Python modules live under `gpu_lab`. [Migration notes](docs/WORKFLOWS.md#upgrading-from-03)
  cover extensions and command names.

## License

[Apache-2.0](LICENSE). The WMMA benchmark derives from Radiance. See
[calibrate/NOTICE](calibrate/NOTICE) for attribution.
