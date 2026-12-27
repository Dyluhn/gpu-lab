# Fast feedback for GPU changes

Use `gpu-lab feedback` to answer three questions after an edit.

1. Did the intended device and code run?
2. Do the affected cases still agree with an independent answer?
3. Does the paired timing difference exceed both measurement variability and the chosen margin?

Choose the smallest representative case first. Check the full workload before accepting a change.
Each invocation writes its own directory. A result never replaces a baseline or changes a running deployment.

For changes that affect multiple paths, follow the worker check with a
[performance suite](PERFORMANCE.md). Use `gpu-lab perf screen` for one
diagnostic pair per selected workload and `gpu-lab perf check` for the full
decision. The suite can require gains across an entire group, protect other
metrics and keep a persistent HTML history. In that interface a positive
`gain_pct` always means better. Here a negative `change_pct` means lower time.

## Pick a device

The [hardware guide](HARDWARE.md) covers AMD, NVIDIA and Intel selection and
the current evidence for each backend. The experimental NVIDIA and Intel paths
support a single discrete GPU for `probe`, `calibrate`, `run`, and local
[engine adapters](ADDING_AN_ENGINE.md). Explicitly select a backend to
disambiguate ordinals, for example `gpu-lab feedback probe --backend intel --device 0`.

The HIP examples use Linux with the AMD KFD driver and ROCm. Set `ROCM_PATH` when HIP is outside
the standard library search path. The examples use Bash. The installed CLI works in
your project. In a checkout use `bin/gpu-lab` or activate the development environment.
For a standalone PyTorch example, run `gpu-lab init kernels --template kernel`.
Checkout examples below use paths relative to the repository root.

```bash
lab=(gpu-lab feedback)
"${lab[@]}" devices
# Replace the example address with an idle card from the listing.
pci=0000:01:00.0
card=(--device "$pci")
"${lab[@]}" probe "${card[@]}" --dry-run
"${lab[@]}" probe "${card[@]}"
"${lab[@]}" calibrate "${card[@]}" --out runs/my-card
profile=(--machine runs/my-card/machine.json)
```

`devices` reads sysfs. On AMD, a number in `--device` means a KFD ordinal. DRM card numbers can differ.
To pin both, use e.g. `--device 1 --expect-pci 0000:01:00.0`. Recheck after moving hardware.
The commands above select a single non-display card, use its hardware ID where available
and check the HIP count and PCI address in a short-lived process before starting any worker.
The program inside the [ROCr visibility mask](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/env_variables.html)
uses local device 0. It must confirm exactly one visible device and compare its bus ID with
`GPU_LAB_EXPECT_PCI` before allocating. Conflicting inherited masks stop the run.

The hardware path takes a nonblocking per-PCI advisory lock. Use repeated `--lock PATH` to coordinate
with other local job launchers. It checks active clients, busy and VRAM counters before each invocation,
runs through `gpu-guard`, and checks that the GPU settles. The default preflight allowance is 512 MiB
and the guard's VRAM ceiling is 95%. `--timeout` bounds each guarded command independently.
Busy cards stay in use by their existing owners. No waiting queue or device fallback is involved.
A timeout or interruption targets the owned process group. Check its logs before another attempt.

Run **trusted local programs and inputs only**. An environment variable selects a device.
It cannot confine malicious code or coordinate a program that ignores the lock. Compiler commands,
shared objects, build directories and Python workers are executable code. The feedback tool starts
no server. An arbitrary worker controls its own behavior.

Calibration writes a new profile and raw measurements. It skips peer tests for one card. Pass the optional
`--machine` file to require the same GPU identity, PCI path, link speed and width, kernel and runtime
version. Remeasure after a mismatch. The Radiance adapter can report a measured floor where its
operation model has sufficient coverage. Unknown operations can still be checked and timed.
See [adding an analytical model](ADDING_A_MODEL.md) when an exact theoretical bound is needed.

### Ordered GPU groups

The group path has CPU simulations. Physical multi-card validation is still open. Only use
it when you intend to use **every** listed device. For `probe`, `calibrate`, `run` and offline
model diagnostics, pass a comma-separated rank list in `--device`. Pin each entry in the same
order with `--expect-pci`. All cards must be idle, pass their individual admission checks
and be reserved together. A group's calibration includes measurements for each peer pair.
An existing mask must allow the whole group. HIP must expose exactly the requested rank order.

A group worker verifies each visible device and returns the observed PCI addresses as a single
comma-separated `pci` string in rank order. In Radiance YAML list local indices starting
at 0 and set `tp` to the group size. Choose a specific `--rank` for profiling. Individual
kernel replay, capture and tuning use a single card. They cannot measure a collective.

## Try the complete loop

Take the target from `devices` and build three examples. The tiled worker changes memory access
order. The broken worker corrupts a known element. These are compile-only commands.

```bash
arch=gfx1201  # replace with the selected device's target
mkdir -p runs/transpose
build=(hipcc -O3 --offload-arch="$arch" examples/feedback/transpose.hip)
"${build[@]}" -o runs/transpose/plain
"${build[@]}" -DTILED -o runs/transpose/tiled
"${build[@]}" -DTILED -DBROKEN -o runs/transpose/bad
run=("${lab[@]}" run "${card[@]}" "${profile[@]}")
"${run[@]}" --baseline runs/transpose/plain --candidate runs/transpose/tiled --out runs/change
"${run[@]}" --baseline runs/transpose/tiled --candidate runs/transpose/bad
"${run[@]}" --baseline runs/transpose/tiled --candidate runs/transpose/plain
"${run[@]}" --baseline runs/transpose/tiled --candidate runs/transpose/tiled
"${lab[@]}" inspect runs/change --full
```

Omit `--candidate` for a baseline check. The bad control should fail its reference check.
The reverse and identical comparisons test sensitivity to a slowdown and noise on the selected hardware.

For PyTorch, put a ROCm-enabled Python environment first on `PATH`. The example accepts two
Python files defining `forward(x, w)`. It checks three input sizes against CPU float64 results.
The repository's optional HTTP benchmark environment may contain a CPU-only torch build.

```bash
"${run[@]}" --runner examples/feedback/torch_worker.py \
  --baseline examples/feedback/separate.py --candidate examples/feedback/joined.py
```

## Connect another engine or architecture

For end-to-end inference, use [engine profiles](ADDING_AN_ENGINE.md). The
following worker protocol is for paired implementation comparisons with an
independent numerical oracle and the worker's own timing method.

Implement one executable that consumes an artifact and optional arguments. With `--runner` the
call is `runner artifact [arg ...]`, once per arm. Otherwise the artifact itself is the executable.
Use `--arg=--flag` for an argument beginning with a dash. Use identical inputs, warm-up, synchronization,
reference, tolerance and timing method in every arm. Put logs on stderr and emit one JSON object on stdout.

```json
{"schema":1,"pci":"0000:01:00.0","cases":[
  {"id":"projection/rows=128","reference":"cpu-f64-v1/max-abs","error":0.00001,
   "tolerance":0.00005,"samples_us":[42.1,42.0,42.2,42.0,42.1]}
]}
```

- Use the observed PCI address. A case ID describes the operation, geometry and input variant.
  Use a versioned reference name covering the test inputs and error metric. Change it when the oracle changes.
- Error and tolerance are finite and nonnegative. A failing case may return an empty sample list.
  Successful timings must be positive, finite microseconds. Use device events or synchronize correctly.
- List unavailable cases in the optional top-level `"gaps": ["reason"]`. Missing data cannot pass.
  Case sets, tolerance and reference must match across trials. The worker is responsible for the oracle.
- For a new serving engine, a worker can load a local model, check fixed outputs or scores and time
  a fixed sequence. Give different phases distinct IDs. Loading the model in every arm affects
  turnaround time, even if only its execution is timed.
- For an existing HIP trace, `gpu-lab feedback rank dispatch.csv --agent ID --top 5` reports
  exclusive device time and overlapping intervals separately. Use the trace's device ID.
  A time share identifies a place to investigate. It cannot establish the gain from an edit.

## Search a parameter space

```bash
hipcc -O3 --offload-arch="$arch" tuning/fixtures/run_vector_add.hip -o runs/vector-worker
"${lab[@]}" tune "${card[@]}" "${profile[@]}" \
  --space tuning/fixtures/vector_add.json --runner runs/vector-worker \
  --baseline-id candidate_0001 --arg='{BLOCK_SIZE}'
```

`tune` uses the [tuning space](../tuning/README.md) and a trusted direct HIP compiler.
It binds the target, rejects invalid configurations, checks the resulting code objects against the
LDS limit, then runs paired comparisons against one fixed baseline. Limit the search with repeated
`--variant ID`. The worker receives the object first. The tool expands `{PARAMETER}` in each `--arg`
without a shell. Inspect each variant's own verdict, especially when a sweep contains mixed results.


## Radiance from a HIP edit

Use a compatible `rad-kbench`, a baseline `radiance_home` and a recorded `.rkb` file.
The adapter understands the 2.9 report format. Supply the library's stem, including `lib` if present.
For an existing fixture, no checkpoint load is needed.

```bash
replay=("${lab[@]}" radiance "${card[@]}" "${profile[@]}" \
  --kbench "$KBench" --home "$Home" --fixture "$Fixture" --op "$Op" --library "$Library")
"${replay[@]}"
"${replay[@]}" --candidate "$Candidate"
"${replay[@]}" --build "$Build" --edit "$Edit" --where M=8
```

`--op` matches a prefix. Use `--where FIELD=VALUE` to constrain timing judgments to a geometry
field, operation (`op`) or `kernel`. Multiple terms are ANDed. Correctness and memory guards still
cover the full selected prefix. The adapter links timing to operation, geometry, kernel and library
and verifies the device and loaded plugin. It rejects missing references, out-of-bounds writes,
divergence, skips, missing timing and a requested library that never ran. Fixture inputs can be
synthetic. Recorded outputs are a correctness check on those cases. A replay does not establish
whole-model quality or speed.

`--build` is an existing trusted CMake/Ninja directory. `--edit` is one changed HIP file with
its original basename. The builder reads the existing direct Clang commands, verifies that
relinking the original objects reproduces the baseline bytes and writes all outputs into a new
directory. Use `radiance-build --build "$Build" --edit "$Edit" --library "$Library" --out runs/edited`
for a separate CPU build. It records compiler diagnostics, LDS usage, registers, scratch and
spills. The checker visits each linked HIP bundle. It accepts plain bundles and
[Clang compressed bundles](https://clang.llvm.org/docs/ClangOffloadBundler.html#compression-and-decompression)
in versions 2 and 3. A compressed unit has a 512 MiB unpacked limit. Zstandard decoding uses
Linux `libzstd.so.1`. The checker refuses unknown formats, invalid lengths and checksum failures.
Dynamic shared memory still needs a runtime limit or an explicit allowance in a tuning space.

For a dispatch-only edit try `--reuse-device`. This opt-in path requires a valid dependency
record, a reproducible host object and unchanged device IR, allowing source offsets on inline
assembly to move. It checks the embedded device image bytes. If verification fails, rebuild
without the flag. For broader edits, use a separate full build of the candidate.

### Start from a graph or trace

Use `radiance-model` for offline work. Prepare a YAML with absolute local paths.
The selected card is already mapped to local device 0. Pick capacities that fit the workload.
Use the deployment's own required plugin and memory settings. Keep modes and output paths out
of the source configuration. The adapter writes a fresh YAML for each diagnostic or KL pass.

```yaml
server:
  radiance-home: /opt/engine/radiance_home
cards: [0]
models:
  local:
    model: /models/local.rad
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: 4096
    max-num-seqs: 4
    max-num-batched-tokens: 1024
    num-speculative-tokens: 0
```

```bash
graph=("${lab[@]}" radiance-model "${card[@]}" "${profile[@]}" --config "$Config")
"${graph[@]}" profile --runtime "$Engine" --corpus "$Prompts" --out runs/site
trace=runs/site/01-baseline/stderr.log
"${lab[@]}" rank "$trace" --format radiance --source "$OriginalHip"
"${graph[@]}" capture --runtime "$KBench" --trace "$trace" --source "$OriginalHip" --out runs/shapes
"${lab[@]}" radiance "${card[@]}" "${profile[@]}" --kbench "$KBench" --home "$Home" \
  --fixture runs/shapes/model.rkb --op "$Op" --library "$Library" --candidate "$Candidate"
```

1. `profile` collects cumulative operation times. Ranking subtracts the first snapshot from the
   last when multiple dumps exist. It keeps host and device time separate. Profiling adds waits.
   Use `bench` for throughput.
2. `--source` restricts ranking to directly exported symbols found in sibling `*_rows.cpp` device
   registrations. Use `--registry FILE` to supply a separate row file. These mappings are advisory.
   Indirect registrations, helpers and templates may need an explicit `--op`.
3. `capture` picks the highest-ranked matching operation, or takes `--op PREFIX` in place of
   `--trace`. Use the returned `op` for the replay. Add `--kernels plugin:libref` for a custom
   schema. Inspect `recorded`, `skipped` and `capped`. Recording limits repeated instances per
   geometry and applies a per-case memory budget. A recording still needs a replay.
4. Reuse the fixture while the graph and inputs remain relevant. Repeat profiling and capture when
   the architecture, graph, placements or workload change.

### Confirm on the model

```bash
candidate=(--library "$Library" --candidate "$Candidate")
"${graph[@]}" record --runtime "$Engine" --corpus "$QualityPrompts" --out runs/teacher
"${graph[@]}" score --runtime "$Engine" --reference runs/teacher/reference "${candidate[@]}"
"${graph[@]}" bench --runtime "$Engine" --corpus "$Prompts" "${candidate[@]}" \
  --runs 5 --tokens 64 --concurrency 1,4 --prefill 1024 --pairs 2 --timeout 300
```

Use the engine's JSONL formats. Diagnostic entries have `category` and `prompt`.
Quality prompts for recording contain `prompt`, `source`
and an optional `score_from` token offset. An uncompressed reference requires roughly
`2 × vocabulary × scored positions` bytes for log probabilities plus metadata and top entries.
`--kld-top K` stores the top K and tail mass when full-vocabulary storage is impractical.
Choose the teacher deliberately. A reference recorded from a quantized model measures agreement
with that model. Comparing quantization quality to a higher-precision model requires recording
from that higher-precision teacher. The candidate is tested against the same saved reference as
the baseline. `identical_scores` means the per-position KL, two negative log likelihoods and
top-1 agreement records are byte-identical. Other logits and unseen prompts can still differ.

GPU Lab stores an origin manifest with new references. It pins reference file hashes, the
runtime and plugin hashes, a sampled model identity, device order and model settings. A changed
reference file fails verification. `reference_vs_baseline` reports matching, different or unknown
teacher settings. Older reference directories have unknown origin. Check that field before
interpreting absolute KL. Changing the batch settings alone can affect a comparison.

`bench` drives the local diagnostic engine with profiling off. The tool compares generated token
IDs, per-step or per-stream decode latency, prompt latency and arrival interference. Fixed request
differences fail. Background streams may be cancelled at different times during the arrival test.
The result splits length changes from changes inside the common prefix and withholds a positive
verdict when either occurs. Compare any two saved reports with
`gpu-lab feedback radiance-parity FIRST/diag/diagnose.json OTHER/diag/diagnose.json`.
When the reports include prompt sizes and mixed step counters, `arrival_scheduling` groups
time to first token by background stream count and the number of steps combining prefill
with decode. A request near the token budget can take an extra step with active streams.
If the step count varies, compare actual prompt lengths with `max-num-batched-tokens`.
Try a separate run with a shorter `--prefill` and keep both results. Every measured latency
still contributes to the original verdict.

This is an offline measurement. HTTP scheduling, live clients, long soaks, speculative paths
and other GPU configurations require their own checks.


## Find and isolate a case offline

```bash
"${lab[@]}" radiance-cases "$Home/fixtures" --trace "$trace" --top 5
"${lab[@]}" radiance-cases "$Fixture" --op "$Op" --full
"${lab[@]}" radiance-slice --fixture "$Fixture" --op "$Op" --where M=8 --limit 1 --out runs/small
```

`radiance-cases` reads RKB1 versions 4 through 6 on the CPU. It can filter by operation prefix,
profile rank and directly registered source file. `matched_name_pct` is the measured device time
attached to matching operation names. Geometry, input distribution, kernel choice and actual
execution still need checking. The index cannot validate a library.

`radiance-slice` writes `subset.rkb` with the original oracle, seeds and answers intact. It
matches an exact operation and recorded geometry parameters. Use `--dry-run` to count matches.
The optional limit keeps the first matches in file order. Replay the resulting file with `radiance`.
Unlike the replay timing filter, a slice reduces correctness coverage. Keep the original fixture.
Use `--max-cases 0` for an uncapped pass over repeated instances. The default is one per geometry.
If an operation's host implementation lives in another plugin, select it explicitly for capture
with `--oracle NAME` and include it in `--kernels`. A missing reference remains a coverage gap.


## Read the decision

The compact JSON on stdout includes the verdict, reason, representative cases, result path
and a shell-quoted rerun for a new directory. In a measured run, `elapsed_s` starts inside
the command and includes build, admission, probe, worker invocations and analysis. Measure
wall time outside the process to include shell and interpreter startup. `lock_s` is the time
spent acquiring locks. A conflict fails immediately. `build.elapsed_s` is the separate HIP build
when using `--edit`. The default destination is `runs/feedback/<unique-id>`. Explicit `--out`
directories must be new. Keep raw reports private. They can contain local paths and identifiers,
diagnostic inputs, generated tokens and model scores.

| Exit | Meaning | Action |
|---:|---|---|
| 0 | Successful within the stated scope. A plan, index, recording or baseline measurement alone cannot establish an improvement. | Check the verdict and coverage, then widen the workload. |
| 1 | Reference failure, changed score records or a measured slowdown. | Find the failing case, compare the recorded kernel and its reference and revise the change. |
| 2 | Invalid inputs, failed build or an execution problem. | Read the reason, then check device identity, guard evidence and logs. |
| 3 | Missing coverage or inconclusive results. | Fill the missing case or investigate drift with an unchanged control. |
| 130 | Interrupted. | Verify the device has settled, inspect results and rerun in a new directory. |

`--pairs 2` runs baseline, candidate, candidate, baseline. Each later pair reverses its order.
`change_pct` is the median of paired `100 × (candidate / baseline − 1)` values. Negative is faster.
Generic workers use the median device latency and the maximum deviation from the median of at
least three samples. Replay uses the engine's reported uncertainty from at least six batches.
The result's lower and upper bounds use the most conservative ratios across all pairs. This
envelope is a decision rule. It does not provide a statistical confidence level for the difference.

A case is faster only when the entire envelope is below the negative margin, slower only when
it is above the positive margin and within margin only when it fits entirely inside. The default
margin is 2%. Missing uncertainty, a single pair or a range crossing a decision boundary produces
an inconclusive result. Any slowdown blocks a win. All remaining cases must be faster or inside
the margin. Identical artifacts that show a timing shift indicate a noisy control.

```bash
gpu-lab feedback inspect runs/change
gpu-lab feedback summarize runs/repeat-1 runs/repeat-2 runs/repeat-3 --full
gpu-lab feedback radiance-review --replay runs/all-shapes --score runs/quality --bench runs/diagnose
```

`summarize` recomputes the decisions from saved paired trials. Supply at least two complete
`run` or `radiance` comparisons with the same command, cases, input digests and hardware.
A repeated win requires the same cases to improve every time. The reported p95 is the nearest-rank
observation. Small samples describe these runs only.

`radiance-review` joins a paired replay without `--where`, a paired score and a paired benchmark.
Use the same candidate, baseline library and device in all three, and the same model, configuration
and runtime in both model checks. It refuses mismatched evidence and flags unstable measurements.
Keep the full fixture for the replay. Even an unfiltered fixture only covers its recorded cases.
This command reads trusted saved results, never installs a plugin, and never writes to a live model.
The model identity checks size, inode, timestamps and hashes the edges of a large file to keep
the feedback loop short. Use a separate full-file hash for release provenance.

After a failure, inspect `result.json`, then the affected trial's `invocation.json`, `stdout.log`,
`stderr.log` and any `ALERT`. A new candidate gets a new directory, overlay and cache. Inputs
are rechecked before returning a decision. Use the same working environment when rerunning.
The command records interpreter and ROCm paths but does not capture arbitrary environment
variables or files imported by a worker. Pin those dependencies in the worker's environment.
