# GPU Lab

[![CI](https://github.com/Dyluhn/gpu-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Dyluhn/gpu-lab/actions/workflows/ci.yml)
[Releases](https://github.com/Dyluhn/gpu-lab/releases) · [Workflow guide](docs/WORKFLOWS.md) · [Command reference](TOOLS.md) · [Contributing](CONTRIBUTING.md)

GPU Lab is a command-line toolkit for testing inference workloads. Estimate a model's
latency floor, find idle time in a trace, check output quality, or test a running
OpenAI-compatible server. On AMD RDNA 3 and 4, you can also measure hardware limits
and compare kernel changes on a selected GPU.

Run a command on its own, or keep the steps and acceptance limits in a
`gpu-lab.toml` file alongside your project. One run gives you a browser report,
a Markdown summary, structured JSON and an exit status for CI.

## Try it without a GPU

Use Linux and Python 3.11 or newer. The core package needs only PyYAML.
With [uv](https://docs.astral.sh/uv/), install the [release wheel](https://github.com/Dyluhn/gpu-lab/releases/tag/v0.4.0)
and run the offline demo.

```sh
uv tool install https://github.com/Dyluhn/gpu-lab/releases/download/v0.4.0/gpu_lab-0.4.0-py3-none-any.whl
gpu-lab doctor
gpu-lab demo --out runs/demo
```

<details>
<summary>Install with pip or run from a checkout</summary>

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install https://github.com/Dyluhn/gpu-lab/releases/download/v0.4.0/gpu_lab-0.4.0-py3-none-any.whl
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
| [`model`](examples/workflows/model/gpu-lab.toml) | Calibrates one GPU, then uses its measured ceilings for a decode estimate | An idle non-display GPU, ROCm with `hipcc` and your model's `config.json` |
| [`server`](examples/workflows/server/gpu-lab.toml) | Checks API behavior and deterministic generation over HTTP | A running server you control, its URL and model ID |
| [`kernel`](examples/workflows/kernel/gpu-lab.toml) | Compares two PyTorch implementations against an independent answer | An idle non-display GPU and ROCm PyTorch available to the worker's `python3` |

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
| Check the installation or find an AMD card | `doctor`, `devices` | [Device selection](docs/FEEDBACK.md#pick-a-device) |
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
gpu-lab doctor --require kfd --require hipcc
gpu-lab devices
# Replace this example with a free, non-display PCI address from the list.
pci=0000:01:00.0
gpu-lab calibrate --device "$pci" --out runs/card --dry-run
gpu-lab calibrate --device "$pci" --out runs/card
gpu-lab sol --machine runs/card/machine.json --config /path/to/config.json \
  --phase decode --batch 1 --context 4096 --compute-dtype fp16
```

The guarded path checks the device, reserves it and verifies its HIP identity. It
refuses display cards and busy devices. `calibrate --dry-run` previews the selection.
The separate low-level `calibrate raw --dry-run` **compiles** the HIP benchmarks.

RDNA 4 has on-card validation. RDNA 3 has build and object-inspection coverage.
FP8 WMMA is skipped on RDNA 3. A single-card profile has no peer bandwidth and
supports `tp = 1`. [TOOLS.md](TOOLS.md) records hardware, dates and limitations by command.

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
