# GPU Lab workflows

[Install GPU Lab](../README.md#try-it-without-a-gpu) · [Examples](../examples/workflows) · [Use in CI](#use-in-ci) · [Migration](#upgrading-from-03)

A project is a TOML file with named steps. Keep it in version control with the
workload. Set acceptance limits before running. Each execution has a new directory
so you can compare the original measurements and diagnostics later.

## Start with a working example

```sh
gpu-lab init experiments --template demo
cd experiments
gpu-lab run --dry-run
gpu-lab run --out runs/baseline
gpu-lab report runs/baseline
```

Open `runs/baseline/report.html` to see how memory and compute time contribute
to the two latency floors. Expand the trace and quality sections to see which
checks ran. The timeline is independent of the modeled steps. All the inputs in
this example are invented.

To see a failure, change `min_busy_pct = 80` to `min_busy_pct = 99` in
`gpu-lab.toml`. Run `gpu-lab run --out runs/strict`. The sample trace is about
86.2% busy, so the timeline fails, quality is marked `not_run`, and the program
returns `1`. The baseline directory is unchanged.

## Project rules

- `schema = 1` is required. `name` defaults to the file stem. Set `synthetic = true`
  for invented inputs. The flag labels the report, it does **not** disable live work.
- Define one or more `[steps.NAME]` tables in execution order. Names use 1–64
  letters, digits, hyphens and underscores, starting with a letter or digit.
  Every step needs a `tool`. Unknown keys and tools are errors.
- Relative input paths, including locks and worker files, use the directory
  containing the TOML file. Relative `--out` paths use the directory you invoked
  GPU Lab from. Use `gpu-lab run path/to/file.toml` or `gpu-lab run path/to/project`.
  The default is `./gpu-lab.toml`. Paths are literal, without shell expansion.
- `--dry-run` validates step settings, file locations and local model and contract
  inputs, then prints the planned commands. It makes no server requests, runs no
  workers and creates no results. It cannot prove that a device is idle, that
  a server implements an API, or that every saved record will score successfully.
- Each step runs in a separate process. The first nonzero outcome stops the run.
  Thresholds are inclusive. A missing measurement cannot satisfy a limit.
- Review projects before running them. Feedback and local engine steps can execute
  programs. Compilation runs a toolchain on the supplied source. HTTP engine and
  contract steps send requests and can load a server. Use endpoints you control.
  Keep tokens and private values out of TOML, URLs and command-line arguments.

Check dependencies separately with `gpu-lab doctor`. Add repeatable `--require`
flags to make a missing capability fail a setup check, for example
`gpu-lab doctor --require numpy --require lds --json`. The checks look for
installed modules and programs without loading HIP or launching workers.

## Step reference

### Engine

Start with `gpu-lab init lab --template python` for a Python function or
`--template engine` for a long-running process. Both examples run offline.
The `openai`, `ollama` and `http` templates connect to existing servers.
See the [profile and case reference](ADDING_AN_ENGINE.md) for all protocols.

```toml
schema = 1

[steps.generate]
tool = "engine"
profile = "engine.toml"
cases = "cases.jsonl"
max_tokens = 64
warmup = 1
repeat = 5
concurrency = 1
timeout = 60
limits = { max_p95_ms = 500, min_requests_per_s = 1 }
```

Only `profile` and `cases` are required. The default is one pass, no warm-up,
one concurrent request, 64 output tokens and a 60-second timeout per request.
The adapter or server enforces the token budget. Set limits from your own
baseline. The supported keys are `max_p50_ms`, `max_p95_ms`, `max_p99_ms`,
`max_first_chunk_p95_ms`, `min_requests_per_s` and `min_tokens_per_s`.
Missing stream timings or incomplete token counts leave the corresponding
limit unmeasured and return `3`. A mismatched answer returns `1` even without
performance limits.

Use `device` with optional `backend`, `expect_pci`, `idle_mib` and `lock` for
a guarded local adapter. Only one GPU can be selected per engine step.
HTTP servers manage their own devices. The profile resolves scripts and
commands relative to its own folder. Set header values through environment
variables. Engine results contain anonymous case numbers and timings.

### Performance

Start with `gpu-lab init lab --template comparison` for two working Python
adapters or `--template performance` for saved pairs and a calibrated cost
model. Both examples work offline. Read the [performance guide](PERFORMANCE.md)
to define your workloads, thresholds, candidate and reference.

```toml
[steps.compare]
tool = "perf"
suite = "performance.toml"
candidate = "candidate.json"
# goal = "interactive"
# lean = true
# store = "runs/performance"
```

- Put this step last. Set prerequisites such as output quality, trace checks or
  service contracts before it. A failed prerequisite prevents publication.
- For a live suite, supply a candidate engine profile or a profile map as
  `candidate`. The optional `build` label identifies that revision. For paired
  data the build label comes from the JSON. All required gains and protection
  limits are defined by the suite. `goal` selects a predeclared group.
- `lean = true` requires a checked arithmetic certificate before acceptance.
  A suite that already requires Lean keeps that requirement.
- Each workflow saves the decision and a frozen HTML snapshot with links to
  measurements. A successful check also updates the history page in
  `runs/performance` beside the suite. An explicit `store` uses the project
  directory as its base. In CI, restore the same trusted store across runs.
  Keep distinct histories for different machines and reference builds.
- For quick checks between edits use `gpu-lab perf screen` directly. A screen
  cannot update history. A full comparison must improve on prior results
  even if an earlier workflow already accepted the same candidate.

### Compile

```toml
schema = 1

[steps.cuda]
tool = "compile"
backend = "nvidia"
targets = ["sm_89", "sm_90"]
blocks = [64, 128]
```

Select `amd`, `nvidia` or `intel`. Omit `targets` or `blocks` for their
[defaults](HARDWARE.md#compile-without-a-gpu). Set `source` and `kernel`
together for a custom kernel. Compilation requires the selected toolchain
and runs entirely on the host. The report records the number of objects,
targets and objects with notices. A dry run validates the source and options
without invoking compilers.

### Verify

```toml
schema = 1

[steps.check]
tool = "verify"
backend = "intel"
device = "0000:01:00.0"
probe_only = true
```

Replace the example address and choose an idle card. Remove `probe_only` to
run the numerical checks with GPU-enabled PyTorch. Set `performance = true`
to also calibrate the card. This option allows `machine = "@check"` in a
later step. The [validation report](HARDWARE.md#share-a-validation-result)
is saved under `steps/check/results/validation.json`.

### SOL

Estimate the speed-of-light latency floor per step on measured hardware. A floor
is an optimistic lower bound under the [model assumptions](../sol/NOTES.md).
The largest resource time sets it. Use a separate measurement for actual latency.

```toml
schema = 1
name = "Decode and prefill"

[model]
config = "model/config.json"
machine = "measurements/machine.json"
compute_dtype = "fp16"
tp = 1
bits = { attention = 8, dense_mlp = 8, kv = 16 }

[steps.decode]
tool = "sol"
phase = "decode"
batch = 1
context = 4096
limits = { max_floor_ms = 5.0 }

[steps.prompt]
tool = "sol"
phase = "prefill"
batch = 1
context = 4096
chunk = 512
```

- `config`, `machine` and `compute_dtype` are required for SOL. Set them per step
  or share them through `[model]`. The other shared keys are `tp`, `bits` and `card`.
  SOL and contract steps inherit the defaults. Step values replace whole fields,
  including the `bits` table.
- `compute_dtype` selects a measured matrix throughput. `bits` sets storage
  precision independently. Omitted classes use 16 bits. Fractional averages are
  allowed. See `gpu-lab sol --help` for classes.
- `tp` is the number of tensor-parallel ranks. Multiple ranks require measured
  link bandwidth. `card` selects an individual PCI calibration when `tp = 1`.
- `phase`, `batch` and `context` are required. Context includes this step's new
  tokens. Prefill defaults to `chunk = context`. Decode uses `1 + spec_depth`
  tokens, with `spec_depth` defaulting to zero. To include dispatch cost, set
  `dispatches` and optionally `graph = true` for graph replay.
- Supply `step_ms` to compare against observed latency for that exact workload.
  A floor above that time fails the workflow. Check calibration, precision and
  workload settings. `max_floor_ms` only caps the modeled floor.

### Trace

```toml
[steps.timeline]
tool = "trace"
path = "trace/kernel_trace.csv"
copies = "trace/memory_copy_trace.csv"
categories = "generic_hip"
steps = 100
limits = { min_busy_pct = 80, max_step_ms = 4.5 }
```

Use a kernel CSV with nanosecond timestamps, a rocprofv3 CSV directory or a
directory containing one `rankN/` folder per rank. `copies` adds copy events
when `path` is a single CSV. Directories discover matching copy CSVs automatically.
`categories` accepts `generic_hip`, `vllm`, `radiance` or a JSON file of ordered
[classification rules](../trace/categories/generic_hip.json).

Busy time counts overlapping intervals only once. The span goes from the first
event start to the last event end. `steps` is the number of steps captured, needed
for `max_step_ms`. For multiple ranks, limits use the smallest busy percentage and
the slowest average step. A failed limit or a high time share alone cannot
identify the cause of a regression.

The direct command also handles rocprof JSON and PyTorch traces with the
[optional trace readers](../CONTRIBUTING.md#setup).

```sh
gpu-lab trace profiles --format csv --steps 100 --categories generic_hip
gpu-lab trace capture --out-dir profiles -- ./my-worker --batch 1
gpu-lab trace probe --arch gfx1201 --out-dir runs/probe
```

Capture prints a preview. Add `--live` before `--` only after selecting an idle GPU
and reviewing the workload. The probe command compiles the counter test and prints
a command you can inspect before measuring.

### KLD

```toml
[steps.quality]
tool = "kld"
reference = "baseline.jsonl"
candidate = "candidate.jsonl"
limits = { max_kld_mean = 0.01, max_kld_p99 = 0.06, min_top1_agreement = 0.95 }
```

Compare the same prompts and token positions in two saved files. KL is measured in
nats, in the direction `reference || candidate`. Agreement is a fraction from 0 to 1.
JSONL stores top-K log probabilities. The estimate ignores mass outside the union
of the two lists and can understate full-vocabulary KL. NPZ stores full logits and
requires NumPy in GPU Lab's Python environment. With uv, add `--with numpy` to the
tool installation command. See the [file formats and live backends](../kld/README.md).

### Contract

```sh
gpu-lab init api --template server
# Set the server root URL and model ID in api/gpu-lab.toml.
gpu-lab run api --dry-run
gpu-lab run api --out runs/api
```

The bundled [smoke contract](../examples/workflows/server/smoke.yaml) checks
API features and deterministic replies only. It leaves capacity, latency and soak
testing outside its scope. A broader check might look like this.

```toml
[steps.api]
tool = "contract"
url = "http://127.0.0.1:8000"
model = "served-model-id"
contract = "fast"
metrics_map = "vllm"
max_num_seqs = 32
```

- `url`, `model` and `contract` are required. Use the server root without `/v1`,
  credentials, a query or a fragment. This step never starts or stops a server.
- Server contracts are `fast`, `full`, `soak` or your YAML path. Maps are `vllm`
  (default), `llamacpp`, `radiance`, `minimal_http_only` or a JSON path. Use
  `./fast` for a local file named like a preset.
- Supply `config` for model context edges. Add `machine` and `compute_dtype` to
  judge efficiency against the modeled floor. You can reuse `[model]`.
  Performance checks may be incomplete without calibration or server counters.
- Other options are `spec_depth`, `max_model_len`, `max_num_seqs`,
  `project_link_gbps` (multiple ranks) and `only`, an array of
  [check names](../contract/README.md). Restricting a tier with `only` can
  leave it incomplete. Inspect each cell in `steps/api/results/result.json`.
  The separate `gpu-lab contract verdict` command merges compatible results.

### Probe, calibrate and feedback

Start from `gpu-lab init my-model --template model` or `gpu-lab init my-kernel
--template kernel`. Use `gpu-lab devices` to choose a free non-display card.
The following steps can share a measured profile within a run.

```toml
schema = 1

[steps.measure]
tool = "calibrate"
device = "0000:01:00.0"
seconds = 3

[steps.test]
tool = "feedback"
device = "0000:01:00.0"
machine = "@measure"
runner = "torch_worker.py"
baseline = "separate.py"
candidate = "joined.py"
pairs = 3
margin_pct = 2
timeout = 180
```

- All three tools require `device`, a string with a full PCI address or a
  backend-local ordinal. Optional `backend` is `amd`, `nvidia` or `intel`.
  Multiple AMD devices use comma-separated values in rank order. For
  ordinal selection, pin addresses with `expect_pci`. Optional `lock` is an
  array of additional advisory lock paths. `idle_mib` defaults to 512 and
  `timeout` to 180 seconds per guarded invocation.
- `probe` checks HIP, CUDA or Level Zero identity. `calibrate` measures hardware ceilings, with
  `seconds` per matrix type. It writes `steps/measure/results/machine.json`
  for the example. `machine = "@measure"` refers to that earlier calibration
  from a SOL, contract or feedback step. Use the profile's real path across runs.
- `feedback` requires `baseline`, with optional `candidate`, `runner` and
  `args` (an array of literal arguments). Without a runner the artifacts must
  be executable workers. The runner receives the artifact as its first
  argument. See the [worker protocol](FEEDBACK.md) and
  [sample worker](../examples/feedback/torch_worker.py).
- `pairs` defaults to 2 and accepts 1–50. A comparison needs at least two
  pairs for a conclusive verdict. `margin_pct` defaults to 2. A baseline-only
  pass establishes the reference checks for those cases. Examine the native
  verdict to distinguish an improvement from performance within the margin.

### LDS and tune

```toml
[steps.resources]
tool = "lds"
path = "build/kernel.so"
dynamic_lds = 0

[steps.variants]
tool = "tune"
space = "search.json"
limits = { min_valid_configurations = 1 }
```

`lds` requires `llvm-readobj`. `dynamic_lds` and the optional `max_lds` override
use bytes. `tune` enumerates the [search space](../tuning/README.md) offline.
Its source path is relative to the search-space JSON. No valid configurations,
or no kernels to inspect, leave coverage incomplete unless an explicit check
has already failed. Use `gpu-lab tune --compile` to build trusted variants and
`gpu-lab feedback tune` to compare their performance.

## Results and exit codes

```text
runs/baseline/
  run.json                versioned summary, verdict and workflow SHA-256
  report.html             offline browser report with expandable measurements
  report.md               Markdown tables
  steps/<name>/
    invocation.json       argv and working directory
    stdout.log
    stderr.log
    result.json           or results/result.json for guarded and server steps
```

`run.json` is updated atomically at step boundaries. Each completed step has
a verdict, exit code, elapsed time and description. When native evidence is
available, `result` gives its path relative to the run directory. The workflow
digest covers the TOML bytes only. Pin versions and retain the input data
separately for reproducibility.

`gpu-lab run --json` prints one object to stdout, including the run directory.
`gpu-lab report PATH` takes a run directory or its `run.json` and returns the
saved status without running the steps. Choose `--json`, `--html` or `--markdown`.
The report itself renders offline. Keep the run directory together for relative
links to evidence. Review its contents before sharing.

| Exit | Run verdict | Meaning |
|---|---|---|
| 0 | `pass` | All requested steps and evaluated limits passed. A dry run only validates a plan. |
| 1 | `fail` | A native check or limit failed, or the floor exceeded the observed time. |
| 2 | `error` | Invalid input, missing prerequisite or execution error. Preflight errors create no run directory. |
| 3 | `incomplete` | Missing coverage or an inconclusive comparison. |
| 130 | `interrupted` | The run was interrupted. Check the last recorded step. |

## Use in CI

Commit your TOML file and trusted inputs. Pin the GPU Lab version, use a new
output directory and preserve the exit status. For GitHub Actions, these steps
belong after checkout and Python setup on a Linux runner.

```yaml
- name: Install GPU Lab
  run: python -m pip install https://github.com/Dyluhn/gpu-lab/releases/download/v0.6.0/gpu_lab-0.6.0-py3-none-any.whl
- name: Check the saved workload
  run: gpu-lab run ci/gpu-lab.toml --out runs/ci
- name: Summarize the checks
  if: always()
  run: |
    if test -f runs/ci/report.md; then
      cat runs/ci/report.md >> "$GITHUB_STEP_SUMMARY"
    fi
```

Only use publishable inputs and summaries in public jobs. Diagnostic logs and
native JSON may identify paths, prompts, endpoints and hardware. Full artifact
uploads are optional. Never execute unreviewed changes from a pull request
on a GPU runner with access to private workloads.

## Upgrading from 0.3

The installed command is `gpu-lab`. The older launchers remain in `bin/` in a
source checkout and accept their existing arguments.

| Checkout launcher | Installed command |
|---|---|
| `bin/gpu-lab` | `gpu-lab` |
| `bin/gpu-lab-calibrate` | `gpu-lab calibrate raw` |
| `bin/sol-model` | `gpu-lab sol` |
| `bin/trace-analyze` | `gpu-lab trace` |
| `bin/kld-compare` | `gpu-lab kld` |
| `bin/gpu-lab-contract` | `gpu-lab contract` |
| `bin/tune-search` | `gpu-lab tune` |
| `bin/lds-check` | `gpu-lab lds` |
| `bin/gpu-guard` | `gpu-lab guard` |
| `bin/gpu-safe-exit`, `bin/rdna4-exit` | `gpu-lab safe-exit` |
| `bin/gpu-lab-queue` | `gpu-lab queue` |

- Prefer `gpu-lab calibrate --device PCI` for a new profile. The raw builder
  keeps the earlier behavior, including compilation on `--dry-run` and support
  for updating a specified machine JSON after a backup.
- `gpu-lab speed`, `ab`, `kl`, `kernels`, `compare` and `contract --release ...`
  remain Radiance shortcuts. Use `gpu-lab radiance ...` in new integrations.
  `gpu-lab contract run` checks an already-running HTTP server.
- Python imports now start with `gpu_lab.`, for example
  `from gpu_lab.modelshape import register_family`. Existing
  `from modelshape import ...` extensions share the same registry.
  Use `python -m gpu_lab` to invoke the CLI in the current Python environment.
  Shipped Python modules no longer occupy the standard library's `trace` name.
