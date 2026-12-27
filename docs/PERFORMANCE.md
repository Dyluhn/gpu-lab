# Measuring improvements across workloads

GPU Lab can benchmark two engine profiles, call functions in an existing process
or check measurements produced by another harness. All three share the same
decision rules and the same offline report. Workload names, goals, metrics and
tolerances belong to the project.

## Five-minute walkthrough

```sh
gpu-lab init lab --template performance
cd lab
gpu-lab perf plan
gpu-lab perf screen --candidate candidate.json --only single --brief
gpu-lab perf check --candidate candidate.json --events
gpu-lab perf status --json
```

This example uses invented measurements. It makes no network requests and
requires no GPU. The check writes `runs/performance/report.html` when every
requirement passes. Refresh that file after later improvements. The page uses
embedded CSS and works offline. The dated entries link to frozen attempts.

Try the negative control after the first acceptance. Repeat the same check.
It should exit 1 with `shortfall`. The result is already recorded, so it cannot
count as another improvement. Inspect the new attempt's report, then compare
the original page. The previous win is intact.

For the same full decision inside a normal project, run `gpu-lab run` **instead
of** the first full check. Put prerequisite checks before the final step.

```toml
[steps.compare]
tool = "perf"
suite = "performance.toml"
candidate = "candidate.json"
# goal = "interactive"
# lean = true
# store = "../shared-performance-history"
```

A workflow saves a copy of the attempt report next to the step evidence.
`gpu-lab report RUN --html` links to that snapshot. The persistent page lives
under the performance project, independent of the workflow's output directory.
Set `store` in the workflow to move it to a persistent location. An explicit
workflow store is relative to `gpu-lab.toml`.

## Measure a real implementation on CPU

From a fresh directory try the local example. The generated classifiers use
synthetic inputs and perform real work. Run times depend on the system.

```sh
gpu-lab init local --template comparison
cd local
gpu-lab perf screen --candidate candidate.toml --only point --brief
gpu-lab run
```

The reference compares a sample against every class center. The candidate
uses the sorted centers to look up the two nearest neighbors. A tie goes to
the smaller center. [The cases](../examples/workflows/comparison) include
ties, out-of-range values and batches. The goal requires lower typical latency
on individual inputs and higher throughput on batches. Both protect tail
latency. Change a tie decision in `candidate.py` and rerun to see a correctness
failure that leaves the last accepted report intact.

## Choose coverage

The [example suite](../examples/workflows/performance/performance.toml) is one
possible workload matrix. Start by identifying operations affected by an edit.
Declare important subgroups separately. A metric averaged over an unrepresented
subgroup cannot protect that subgroup.

Here is a complete, smaller `performance.toml` for a custom renderer. Its goal
is higher frame rate on two shapes. It protects memory on each shape and timing
on a third path. There is no special interpretation of the names.

```toml
schema = 1
name = "Render performance"
source = "paired"
identity = { gpu = "card-a", engine = "renderer-4", driver = "r1", input_set = "images-3" }
baseline = "stable-01"
pairs = 4
goal = "render"
min_gain_pct = 3
max_regression_pct = 1
max_drift_pct = 5

[goals]
render = ["thumbnail", "poster"]
export = ["encode"]

[directions]
frames_per_s = "higher"
peak_mib = "lower"
p95_ms = "lower"

[workloads.thumbnail]
metric = "frames_per_s"
guards = ["peak_mib"]
conditions = { width = 256, quality = "high" }
oracle = "reference-pixels-v1"
max_error = 0

[workloads.poster]
metric = "frames_per_s"
guards = ["peak_mib"]
min_gain_pct = 2
limits = { peak_mib = 0 }
conditions = { width = 4096, quality = "high" }
oracle = "reference-pixels-v1"
max_error = 0

[workloads.encode]
metric = "p95_ms"
conditions = { frames = 128, codec = "lossless" }
oracle = "decoded-pixels-v2"
max_error = 0
```

- Each group under `[goals]` lists the workloads whose primary metrics must
  improve **together**. Select one with `--goal NAME` before measuring. A
  workload may belong to multiple goals. The default is `goal`.
- Every other primary metric and all `guards` are mandatory protections.
  `min_gain_pct` is a required positive improvement. Override it per workload
  if needed. `max_regression_pct` is the allowed loss for a protected metric.
  `limits` overrides this loss budget by metric. Zero permits no loss.
- Supply an even count of 2–50 pairs. Use enough pairs and repeated samples to
  represent actual variability. Each metric must be positive and finite.
  For a quantity allowed to be zero, such as a numerical error, use `max_error`
  or an independent workflow gate. Missing, negative and nonfinite evidence
  cannot qualify.
- Use short alphanumeric names with underscores or hyphens. The suite accepts
  up to 128 workloads, directions and goals each. Use strings, booleans and
  integers in the nonempty `identity` and `conditions` tables. Include relevant
  machine, engine, model, runtime and data revisions. These are declared facts.
  Keep labels public. Do not put secrets or case contents in them.
- `synthetic = true` marks a tutorial. It has no effect on execution.
  `require_lean = true` makes Lean a prerequisite for recording a win.
  The suite fingerprint covers these settings, workloads, goals, thresholds,
  identities, calibration inputs and known reference files. A changed suite
  requires a different history directory. Do not compare records from two
  different suites as though their conditions were equal.

## Connect a running engine or a local model

Use `source = "engine"` for end-to-end measurements through [engine
profiles](ADDING_AN_ENGINE.md). Here is a complete suite for two load levels.
Both use the same baseline profile. Each workload can point to a different
profile or a different case file.

```toml
schema = 1
name = "Request latency"
source = "engine"
identity = { gpu = "serving-node-a", model = "example", engine = "service-v1", cases = "sanity-v2" }
baseline = "stable-01"
pairs = 4
goal = "serving"
min_gain_pct = 3
max_regression_pct = 2

[goals]
serving = ["quiet", "loaded"]

[directions]
p50_ms = "lower"
p95_ms = "lower"
requests_per_s = "higher"

[workloads.quiet]
metric = "p50_ms"
guards = ["p95_ms", "requests_per_s"]
profile = "reference.toml"
cases = "cases.jsonl"
concurrency = 1
repeat = 20
warmup = 2
max_tokens = 64

[workloads.loaded]
metric = "p50_ms"
guards = ["p95_ms", "requests_per_s"]
profile = "reference.toml"
cases = "cases.jsonl"
concurrency = 5
repeat = 20
warmup = 5
max_tokens = 64
```

```sh
gpu-lab perf check --candidate proposed.toml --build revision-02 --dry-run
gpu-lab perf screen --candidate proposed.toml --build revision-02 --only quiet --events
gpu-lab perf check --candidate proposed.toml --build revision-02 --brief
```

The candidate can be one engine profile, or a TOML file whose `[profiles]`
table maps **every** workload to its candidate profile path. Paths in files
resolve relative to the containing file. CLI paths use the calling directory.
The `--build` label identifies a live deployment. Without it, GPU Lab uses an
abbreviated digest of profile and input files. A URL cannot identify the
revision of a remote model. Record deployment revisions separately. A full
check rejects identical profiles on a target when they share the same execution
context. A screen allows this comparison to estimate timing noise.

Live metrics include `p50_ms`, `p95_ms`, `p99_ms`, `first_chunk_p95_ms`,
`requests_per_s` and `tokens_per_s`. Every case needs `expected` or `contains`.
The client checks complete assertions and observed peak overlap, and compares
per-request output token counts when reported. A missing required metric stops
acceptance. Peak overlap establishes concurrent client calls. Server batching,
which accelerator ran and which kernels executed require server-side evidence.
Use a separate instrumented workload for these questions. A first content
chunk includes scheduling and transport time.

The same warm-up, timeout, repeat count and token budget apply to both arms.
One trial opens one engine session. Persistent Python and JSON Lines profiles
process one request at a time. For concurrent checks, use a service or a
concurrent command adapter. Configure a `[device]` table with `backend`, a full
`pci` address and optional `idle_mib` for guarded local workers. The server owns
remote devices. Use only trusted programs and authorized endpoints. With a
local guard, the detected backend, PCI address and architecture must keep
matching the reference. Record the driver, firmware, power settings and any
other deployment conditions that the client cannot observe in `identity`.

## Keep applications loaded

In Python, `measure` takes two synchronous functions and invokes them in the
specified alternating order. Each callback receives `arm`, `workload`, `pair`,
`metrics` and a copy of the expected `conditions`. Measure actual work, wait
for asynchronous device operations, check outputs independently and report
**observed** conditions. This interface leaves model loading, device ownership,
synchronization, timeout handling and input privacy with the application.

```python
from gpu_lab.perf import measure

# The application's two implementations and validation harness already exist.
def adapter(engine):
    def trial(request):
        sample = harness.measure(engine, request["workload"])
        return {
            "metrics": sample.metrics,
            "conditions": sample.observed_conditions,
            "oracle": sample.reference_id,
            "error": sample.max_error,
        }
    return trial

result = measure(
    "lab", adapter(stable), adapter(proposed), build="revision-02",
    emit=lambda event, **record: print(event, record, flush=True),
)
print(result["verdict"], result["reason"])
```

Use `screen=True, only=["thumbnail"]` for a single diagnostic pair. During a
longer comparison the callback receives `start`, `trial`, `pair`, `workload`
and, if requested and successful, `proof` events. The function returns the
final decision. The build label identifies application-managed code. Its hash
does not verify the contents of your loaded model.

## Import measurements from any language

`source = "paired"` also accepts offline JSON from a profiler, worker or
benchmark. Use `gpu-lab perf plan --json` to obtain the workload definitions,
`order` and `suite_sha256`. Use the same trusted acquisition harness on both
arms. In each pair run the two arms next to one another. Start with the
baseline in odd pairs and reverse the order in even pairs.

The following fragment shows the first observation from the renderer. A full
file must include both arms for every pair of every workload.

```json
{
  "schema": 1,
  "suite_sha256": "replace-with-the-plan-fingerprint",
  "candidate": "revision-02",
  "trials": [
    {
      "workload": "thumbnail",
      "pair": 1,
      "arm": "baseline",
      "conditions": {"width": 256, "quality": "high"},
      "oracle": "reference-pixels-v1",
      "error": 0,
      "metrics": {"frames_per_s": 70.5, "peak_mib": 380}
    }
  ]
}
```

Use `gpu-lab perf check --candidate trial.json` or
`gpu_lab.perf.compare("lab", evidence_dict)`. A complete example is in
[candidate.json](../examples/workflows/performance/candidate.json).
Each row must have the exact metric set and oracle declared for its workload.
Report the largest observed error against the independent reference. Include
evidence of any feature whose use matters as an observed condition, such as
a measured batch size, a nonzero draft count expressed as a boolean, or a
verified image path. The evaluator checks agreement with declared values.
It cannot detect an instrument that misreports them.

A screen can take just one complete pair per selected workload or the full
recording. For a full recording it evaluates the first pair only. Record fresh
measurements for the full check. Never pad a short run with duplicate samples.
The JSON reader rejects duplicate keys and limits input size to 16 MiB.
Use the Python API for a larger in-memory workload.

## Calculate gaps and compare alternatives

Use the same unit of work for a measured reference and its model. For a
calibrated language-model step, add these tables to a paired suite, using
`step_ms` as the primary metric or a guard for the modeled workload. Fill in
the actual batch size observed inside the engine. Client concurrency may differ.

```toml
[calibration]
config = "model/config.json"
machine = "runs/card/machine.json"
compute_dtype = "fp16"
engine_dtypes = ["fp16", "bf16"]
graph_replay = true

[workloads.single.model]
phase = "decode"
batch = 1
context = 4096
dispatches = 120
bits = { dense_mlp = 8, attention = 8 }

[workloads.single.variants.fused]
dispatches = 75

[workloads.single.variants.smaller_cache]
bits = { kv = 8 }
```

Use `gpu-lab calibrate` on suitable idle hardware to collect a machine profile.
The shape model uses the [same assumptions as SOL](../sol/NOTES.md). It accepts
`phase`, `batch`, `context`, `chunk`, `tp`, `spec_depth`, `bits`, `compute_dtype`,
`dispatches` and `graph`. A speculative verification step excludes draft
generation. Price that work separately. For an individual card within a
calibration with multiple cards, set `calibration.card` to its PCI address.
A single card cannot price multiple ranks.

For another computation, give the model its per-step demand directly. No model
configuration file is needed for this form. Include all relevant resources.
For example, if a renderer has a separate device `step_ms` measurement, it
could model a proposed fused implementation as follows.

```toml
[workloads.thumbnail.model]
bytes = 500000000
flops = 50000000000
dispatches = 30
host_bytes = 0
link_bytes = 0

[workloads.thumbnail.variants.reuse]
bytes = 100000000
dispatches = 15
```

The calculator divides work by calibrated throughput. It uses the largest
resource time as an optimistic floor, assuming perfect overlap. At 500 GB/s
and 100 TFLOP/s, 500 million bytes need 1 ms and 50 billion operations need
0.5 ms. If the other costs are smaller, removing four fifths of those bytes
moves the floor to 0.5 ms. Compute now limits the step. The actual runtime
can still be dominated by overhead, dependencies or a different path.

- `gpu-lab perf plan` ranks the supplied alternatives by floor, along with
  calibrated matrix types and graph replay where applicable. A declared
  `engine_dtypes` list filters matrix paths and `graph_replay = false`
  disables graph suggestions. Without those restrictions, treat all automatic
  suggestions as conditional on engine support. Compute dtype alone leaves
  stored weight and cache sizes unchanged. Model packing changes explicitly.
- `opportunities` compares identically named alternatives across workloads.
  Use one name for the same proposed change, with per-workload resource
  estimates. The report shows lower, unchanged and higher costs, missing
  coverage, and any modeled step whose floor exceeds the time budget.
  `lower_targets` counts improvements only for a `step_ms` primary metric.
  A different primary metric, a missing estimate or an inconsistent
  reference cannot supply a lower target floor. The order favors coverage of
  targets, then fewer budget misses and fewer increased costs.
- `gap_ms` is the reference median minus its modeled floor. The ratio of those
  times bounds potential speedup **if** the implementation still needs the
  specified work and cannot exceed those rates. Neither a measured ceiling
  nor a workload estimate is a universal hardware bound. If a measurement
  beats the assumed floor, the report flags the mismatch and omits headroom.
- `budget_ms` is the tightest allowed time among the measured pairs for that
  metric. For each resource above budget, `obstacles` gives the minimum
  percent of its demand to remove at the same rate. An alternative over budget
  cannot meet that time under its stated assumptions. A lower modeled floor
  can suggest an experiment. Only the actual paired results qualify for
  acceptance.
- The tool makes no automatic hardware, precision or engine changes. Check
  loss, numerical equivalence and downstream behavior before adopting a
  new calculation. The [agent handbook](../AGENTS.md) includes diagnostic
  experiments by resource type.

## Read the decision

For each metric and pair, form the ratio of candidate to baseline. For
higher-is-better metrics the gain is 100 times the ratio minus 100. For
lower-is-better metrics it is 100 minus 100 times the ratio. For later attempts,
divide the ratio by the best accepted median ratio before computing this
gain. The initial mark is 1. Also compare the actual candidate value against
the best absolute median, starting with the first complete correct reference.
Use the smaller of the relative and absolute gains whenever both marks exist.

An example shows why both comparisons matter. A 10 ms reference and a 9 ms
candidate give a 10% latency reduction. A later reference of 10.4 ms makes the
same 9 ms implementation look faster relative to the reference, even though
its absolute improvement over 9 ms is zero. It cannot earn a second win.

Every target must clear its minimum gain in **every** pair. Every protected
metric must remain within its allowed loss in **every** pair. A median alone
cannot override a failed pair. The comparison uses rational arithmetic over
the parsed numbers' decimal representations and inclusive limits. A
measurement straddling a limit is unstable. A reference median moving more
than `max_drift_pct` in either direction from the first recorded reference
blocks acceptance. The default drift allowance is 10%.

The best absolute and relative medians are retained separately per metric,
including past winners. They may come from different builds. A new win in
one area cannot repeatedly spend the same loss allowance in another. The
first complete, correct comparison pins the reference even if its candidate
misses a target. A change of machine, reference, thresholds or workload set
requires an intentionally separate `--store PATH`. Never use a store reset
to describe an existing candidate as a new gain.

This is a conservative observed-range rule. It does not estimate statistical
confidence or correct for adaptive search. For claims that must generalize,
retest on independent inputs under comparable operating conditions.

| Exit | Meaning |
|---|---|
| 0 | Requested operation succeeded. Only `check` with `promoted = true` records a new win. |
| 1 | Incorrect output, clear regression or a missed improvement requirement |
| 2 | Invalid contract, missing evidence, engine or tool error, or required proof unavailable |
| 3 | Unstable pairs or excessive reference drift |
| 130 | Interrupted |

Use `--brief` for compact JSON, `--json` for the full decision, or `--events`
for flushed JSON Lines during measurement. `metrics` in the brief output
includes the candidate median (`actual`), direction and the tightest observed
`budget`. Individual limits can differ across pairs. The decision always
checks every pair. When a model exists, `gaps` lists bottlenecks and
`modeled_path` summarizes the first alternative across workloads.

With events, consume the terminal `result` and process exit status. A
preliminary `pair` event is marked `diagnostic_only`. `correct` reports
the outcome of the oracle checks for that pair. A wrong answer stops the run
immediately and keeps the failed observation without assigning it any gain.
`first_blocker` names the failing workload and identifies the limiting metric
or the oracle error. The provisional metric
statuses use only the observations available in that pair.
`--dry-run` validates the suite and candidate without executing work or
writing a result. `--only NAME` is repeatable and restricted to screening.

## Lean 4 checks

Lean is optional. Normal screens and comparisons have no Lean dependency.
For the proof commands install the pinned [Lean 4.34.1 toolchain](https://github.com/leanprover/lean4/releases/tag/v4.34.1).
GPU Lab checks for the installed elan toolchain or a matching `lean` on PATH.
It never fetches a compiler on behalf of the benchmark.

```sh
gpu-lab doctor --require lean
gpu-lab perf plan --lean --save Costs.lean
gpu-lab perf check --candidate candidate.json --lean
gpu-lab perf prove --save Winner.lean
```

Use the full check here in place of the first full comparison in the
walkthrough. `plan --lean` checks exact resource prices and the ordering of
modeled alternatives. It needs at least one calibrated step. `check --lean`
requires a successful proof before an otherwise qualifying win can update
the report. Set `require_lean = true` in the suite before the first evaluation
to make this permanent. `prove` rebuilds the most recent accepted comparison
without rerunning the workload or changing its acceptance. A saved proof
can be replayed with Lean 4.34.1 and needs no Mathlib packages.

The [Lean source](../gpu_lab/perf/Performance.lean) checks all numeric pairs,
the encoded coverage, thresholds, reported errors and any supplied cost
models. It computes baseline drift from the middle two sorted readings and
checks that each modeled reference median and tightest time budget match
the observations for that metric. For an implementation bounded by the declared
resource rates it proves a lower bound on time and a conditional upper bound
on savings. It can rule out a budget below a necessary cost. It cannot prove
that the compiler, GPU, clock, driver or oracle behaved correctly.
Python supplies the encoding, the mapping of names to positions,
historical marks and cost inputs. Treat all these as trusted inputs.

GPU Lab uses [kernel reduction](https://lean-lang.org/doc/reference/latest/Tactic-Proofs/Tactic-Reference/)
and checks the [axiom report](https://lean-lang.org/doc/reference/latest/Axioms/).
The accepted certificate lists `propext` and `Quot.sound`. Keep third-party
data separate from executable code. The replay command regenerates numeric
declarations with the installed template. It does not run saved Lean files.

## History and portability

The default store is `runs/performance` next to `performance.toml`.
The CLI accepts `--store PATH`. Python accepts `root=Path(...)`. Use the same
persistent directory for all checks of one reference. Keep the whole directory
to preserve the links and history. The tool serializes writers with a
nonblocking lock. It writes the stable `report.html` via atomic replacement
after acceptance. `perf status` can restore a missing report from the saved
decision if a write was interrupted.

Each started attempt has a private directory with `measurements.json`,
`result.json`, `report.html` and, when required for acceptance, `Performance.lean`.
A live engine check also saves the per-arm samples. Preflight errors can occur
before an attempt exists. Checksums detect accidental changes to the current
state and latest accepted evidence. They do not authenticate benchmark data.
Keep protected CI history separate from an untrusted candidate's write access.
