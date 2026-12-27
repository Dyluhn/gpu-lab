# GPU Lab

[![CI](https://github.com/Dyluhn/gpu-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Dyluhn/gpu-lab/actions/workflows/ci.yml)
[Releases](https://github.com/Dyluhn/gpu-lab/releases) · [Agent handbook](AGENTS.md) · [Performance](docs/PERFORMANCE.md) · [Connect an engine](docs/ADDING_AN_ENGINE.md) · [Command reference](TOOLS.md)

GPU Lab is a command-line tool for testing changes to inference engines.
I built it because one fast benchmark can fool you.

You supply the inputs and expected answers. You decide which workloads need
to get faster together and how much slowdown you can tolerate on the others.
GPU Lab checks each change against those rules and keeps a history of
improvements in a local HTML report.

## What I found while tuning Radiance

In November 2026, I ran Qwen3.8-27B on two Radeon AI PRO R9700s and used
GPU Lab to compare local builds of Radiance 2.1.0.

- After I changed the INT8 matrix multiplication and attention kernels, the
  average wait for the first token on a 65-token prompt fell from **48.1 ms
  to 44.4 ms**. That saved 7.7%, though both builds still missed two
  efficiency checks as prompts got longer.
- I dropped a different change to how attention reads cached values. One
  kernel took **nearly twice as long** in 16 of 25 runs. I never saw that
  slowdown in 25 runs without the change.
- The typical sampling kernel disagreed with the reference on **80 of
  51,200 random rows**. Matching the reference's summation order brought
  that down to nine. Matching its rounding took care of the other nine.

[See the full results and trade-offs](docs/RADIANCE_RESULTS.md).

## Try it without a GPU

You'll need Linux, Python 3.11 or newer, and [uv](https://docs.astral.sh/uv/)
or pip. The walkthrough uses synthetic measurements and runs offline after
installation. There's no model to download.

```sh
uv tool install \
  https://github.com/Dyluhn/gpu-lab/releases/download/v0.6.0/gpu_lab-0.6.0-py3-none-any.whl
gpu-lab init lab --template performance
cd lab
gpu-lab perf plan
gpu-lab perf screen --candidate candidate.json --only single
gpu-lab perf check --candidate candidate.json
```

The screen checks just `single`. The full check covers all five workloads.
In [this example](examples/workflows/performance/performance.toml), both
`single` and `busy` must cut step time by at least 3% in every pair. Each
of the other six metrics can lose at most 1%.

You should see `IMPROVED`. Open `runs/performance/report.html` to
inspect the pairs of measurements. GPU Lab updates that page each time a
change meets all your requirements.

Try running the last command again. You'll get [`SHORTFALL`](docs/PERFORMANCE.md#read-the-decision)
because the same result can't count as a second improvement. The previous
report stays intact.

[Download the offline example](https://github.com/Dyluhn/gpu-lab/releases/download/v0.6.0/gpu-lab-performance-example.zip)
to explore two accepted improvements and a regression.

<details>
<summary>Preview the report with synthetic data</summary>

![Synthetic performance report with two targets, six protected metrics and a history of accepted improvements](docs/assets/performance-report.png)

</details>

<details>
<summary>Install with pip or run from a checkout</summary>

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install \
  https://github.com/Dyluhn/gpu-lab/releases/download/v0.6.0/gpu_lab-0.6.0-py3-none-any.whl
gpu-lab --version
```

Then continue from `gpu-lab init` above. To work from a checkout instead,
clone the repository and try the bundled demo.

```sh
git clone https://github.com/Dyluhn/gpu-lab.git
cd gpu-lab
uv sync --frozen --python 3.12 --group dev
bin/gpu-lab demo
```

</details>

## Connect your inference engine

If your model runs in Python, try the starter adapter with its two bundled
test cases.

```sh
gpu-lab init my-engine --template python
gpu-lab run my-engine --out runs/first-engine
```

Replace `predict(request)` in `my-engine/predict.py` with your model call.
Put your inputs and expected answers in `my-engine/cases.jsonl`, then remove
`synthetic = true` from `my-engine/gpu-lab.toml`. Set `interpreter` in
`my-engine/engine.toml` to use your model's Python environment.

If your application already has the model loaded, call [`gpu_lab.engines.evaluate`](docs/ADDING_AN_ENGINE.md#in-process-api)
directly.

For a running OpenAI-compatible server, substitute its URL and model ID.

```sh
gpu-lab engine --url http://127.0.0.1:8000/v1 --model MODEL_ID \
  --prompt "Name a primary color." --stream --warmup 1 --repeat 10
```

The [adapter guide](docs/ADDING_AN_ENGINE.md) covers Ollama, custom HTTP
APIs, and programs written in other languages. When you have two versions
to compare, [time them on the same inputs](docs/PERFORMANCE.md#connect-a-running-engine-or-a-local-model).

## Working with an agent

Start with the [agent handbook](AGENTS.md) or run `gpu-lab guide loop`
offline. Add `--brief` to a screen for compact JSON. If a check fails,
`first_blocker` tells the agent where to look. Add `--events` to a full check
to follow the results as they arrive. Only a full check can update the history.

The [performance guide](docs/PERFORMANCE.md#calculate-gaps-and-compare-alternatives)
shows how to use your GPU measurements to estimate which calculations
could save time. Optional Lean 4 checks verify the arithmetic. You'll still
need to measure the change on your workload.

## Hardware support and guides

You can test a remote engine without a local GPU. I've run the hardware
tools on **AMD RDNA 4**. **NVIDIA CUDA** and **Intel Level Zero** are
experimental. Both pass offline compiler checks and simulated driver tests.
Testing on physical NVIDIA and Intel cards is still pending.

- [Choose a GPU and calibrate it](docs/HARDWARE.md)
- [Compare kernels and investigate slowdowns](docs/FEEDBACK.md)
- [Save a workflow in `gpu-lab.toml` or run it in CI](docs/WORKFLOWS.md)
- [Browse the commands](TOOLS.md) or [contribute](CONTRIBUTING.md)

Only run workflows you trust. Workers execute local code and server checks
send requests. Review logs and JSON for prompts, endpoints, and local paths
before sharing them.

## License

[Apache-2.0](LICENSE). The WMMA benchmark derives from Radiance. See
[calibrate/NOTICE](calibrate/NOTICE) for attribution.
