# GPU Lab handbook for agents

Use GPU Lab to decide whether a change helps its intended users and to find out
what to test next. Start with the smallest check that could disprove your idea.
Keep the measurement conditions and independent answer fixed while editing the
candidate. Only a complete performance check can record an accepted improvement.

For a quick reference, run `gpu-lab guide --list`, `gpu-lab guide loop` or
`gpu-lab guide decisions --json`. The [performance reference](docs/PERFORMANCE.md)
is also available offline with `gpu-lab guide performance`.

## Loop for one edit

Try this sequence in a new scratch directory. The generated input is synthetic.
It exercises the decision and reporting paths on CPU without contacting a service.

```sh
gpu-lab init lab --template performance
cd lab
gpu-lab perf plan --json
gpu-lab perf screen --candidate candidate.json --only single --brief
gpu-lab perf check --candidate candidate.json --events
gpu-lab perf status --brief
```

Open `runs/performance/report.html`. Run the same full comparison again. The
second run should miss its target because the accepted result is now the mark
to beat. Every attempt gets its own record under `runs/performance/attempts/`.

For a working adapter example, use `gpu-lab init local --template comparison`
in a new directory. Then run `gpu-lab run local`. This times two CPU classifiers
on fixed cases and exercises live client calls without any external service.

For a real edit, start in the user's existing project. Read `performance.toml`,
the engine profiles, the selected workload definitions and the current best
result. When history is empty, `perf status` reports that there is no accepted
result. A new measurement series needs a defined reference and a repeatable
way to collect both arms.

1. State one proposed change, the expected gain and the competing explanation.
   Name the measurement that would show the change made no difference.
2. Run the relevant unit tests or an independent numerical check. A faster wrong
   answer ends this attempt. Inspect the earliest mismatch before profiling.
3. Read `gpu-lab perf plan --json`. Check the suite fingerprint, the target
   workloads, the rest of the matrix and the metric directions. With calibrated
   costs, inspect which resource limits each step.
4. Change only the candidate. For a live suite, pass the candidate engine profile
   and a build ID with `--candidate new.toml --build revision-12`. For a paired
   suite, pass fresh measurements from the trusted harness. Keep a model in
   memory with `gpu_lab.perf.measure` when process startup dominates.
5. Screen the affected workload and one likely casualty using repeated
   `--only` flags. Use `--brief` to minimize context. Use `--events` for progress
   during longer runs. A screen uses one pair per selection.
6. If the change survives, run all correctness prerequisites, then a fresh
   `gpu-lab perf check` with the intended goal. A project can make this the last
   step of `gpu-lab run`. Use one route per evaluation. A second check is a new
   attempt against the updated history.
7. Read the weakest pair and the protected metrics. Give the user the report
   path, the exact scope, the largest tradeoff and any unmeasured behavior.
   Keep estimates, observed gains and checked theorems distinct.

## Coverage before speed

Build the matrix from the change's affected code paths. Ask which users share
the scheduler, cache, packing, data loader, memory allocator or dispatch path.
Include normal and boundary shapes, cold and warm states, different request
mixes and the least common features that still use shared code. A change in a
shared primitive deserves coverage beyond the benchmark that motivated it.

For example, a renderer might require both thumbnail and full-resolution frame
rate to improve. It might protect image quality, tail latency and video upload
time on a separate path. A language server might instead group several
concurrency levels and protect long contexts, streaming and multimodal cases.
These are project decisions. GPU Lab gives no workload name special treatment.

- Choose a goal before looking at timings. A goal lists the workloads whose
  **primary** metrics must all improve. Every other primary metric and every
  guard metric in the suite must stay within budget. Goals may overlap.
- Use distinct workloads when averaging would hide a regression. For example,
  split short and long prompts so a median over the mix cannot hide a loss.
  Include an independent oracle and a fixed tolerance in every workload.
- Pin the target machine, driver, engine, model, tokenizer, precision, input
  revision and relevant runtime settings in the suite identity or conditions.
  For a reviewed change to these assumptions, use a separate store and retain
  the prior report. A reduced suite cannot substantiate a full-suite claim.
- Keep the baseline code and data immutable. Store history outside the files a
  candidate edits. In CI, retain the store between jobs and control who can
  change the policy or replace measurement evidence.
- Include a negative control. Deliberately change one correct answer, omit one
  required measurement, or slow a protected path in **copied synthetic evidence**.
  Confirm that the check blocks acceptance and preserves the prior report.

## Decisions and next actions

Read the exit code and the verdict together. A zero exit from a plan, a screen
or a status query has a different meaning from a new acceptance.

| Result | What to do |
|---|---|
| `planned` | Verify inputs, scope and identity before running. No measurements were collected. |
| `screened` | A diagnostic passed. Inspect `untested` and run a complete check. |
| `improved` from check | Inspect `promoted`, `report`, `directory`, the target rows and every protected row. |
| `shortfall` | Find the targeted row with the largest shortfall. Compare work, bottlenecks and selection logic across inputs. |
| `regression` | Inspect the affected path first. Check whether a shared optimization needs a narrower dispatch condition. |
| `incorrect` | Reproduce the first failed oracle check. Verify inputs, precision, synchronization and the reference. |
| `unstable` | Pair results straddle a limit. Review individual samples, execution order, warm-up and background activity. |
| `drift` | Recheck reference build, clock state, driver and load before attributing a change to the candidate. |
| `error` or `interrupted` | Fix missing evidence or the underlying failure. A partial attempt cannot earn acceptance. |

In the compact JSON, `metrics` is keyed by workload and metric. Start with
`first_blocker`, `reason`, `next_action` and the row's `worst_pct` versus `need_pct`. Positive
gain always means better. Latency usually decreases and throughput increases.
The displayed values are rounded. For borderline results, inspect the saved
pairs and the exact decision. Compare `actual` to `budget` for the scale of
the gap, then check the worst pair against its corresponding threshold.
`actual` is a median and `budget` is the tightest of the per-pair limits.

## Diagnosis from a gap to a candidate

Use the same unit of work on both sides of a comparison. Client request time
includes scheduling, transfer and transport. A device step can be a single
token, a prefill chunk or a different operation entirely. Match the actual
batch, context, shape and number of ranks. Use `step_ms` for measured matching
steps. Keep end-to-end latency and throughput as separate protected metrics.

| Largest resource cost | First evidence to inspect | Possible experiment |
|---|---|---|
| Memory | Read volume, cache traffic, redundant materialization | Fuse a temporary or change reuse, then recheck precision |
| Compute | Actual matrix shape, dtype, occupancy, spills | Try a supported matrix path or a different tile |
| Link or host | Collective count, transfer size, dependencies | Combine transfers or stage data earlier |
| Dispatch | Kernel count, idle gaps and synchronization | Compare fewer launches or graph replay |
| No clear fit | Measurement below floor, missing counters or different units | Repair the workload description or calibration first |

Use `gpu-lab perf plan --lean` to check the supplied cost arithmetic and the
ordering of alternatives. A faster matrix unit can leave a bandwidth-bound
floor unchanged. Read `opportunities` for each alternative's
`lower_targets`, `higher`, `over_budget` and `unpriced` workloads. Check
unpriced paths separately before drawing conclusions across the whole goal. When a
floor exceeds the time budget, the reported resource deficits quantify how much
work must change at the same rates. Reducing work changes the assumptions.
An alternative with a lower floor still needs implementation and measurement.

For a trace, `gpu-lab feedback rank dispatch.csv --top 5` identifies time spent
with only that kernel name active. Inspect mixed and idle time too. Summing
overlapping durations double-counts time. Use `gpu-lab trace --help` for other
formats. Validate numerical equivalence with an independent implementation,
serving contract, or saved distributions through `gpu-lab kld` as appropriate.
Keep the strongest available baseline.

## Hardware and engines

Start with `gpu-lab doctor --json` and `gpu-lab devices --json`. Inspect live
state before any hardware work. Use a free, non-display device by full PCI
address and verify its identity in the evidence. Use the project's guarded
execution path for local GPU workers. Avoid disturbing existing services and
unrelated processes. Keep hardware timings exclusive. Do not run two speed
experiments at once on the same card.

- [Device selection and validation](docs/HARDWARE.md) describes each backend,
  compiler coverage, guard behavior and the distinction between simulated
  checks and physical validation.
- [Connecting engines](docs/ADDING_AN_ENGINE.md) covers existing APIs, local
  adapters and applications with a loaded model. Check that concurrency was
  reached, output lengths match and any required usage counters are present.
  An HTTP client cannot verify which device or internal algorithm served it.
- [Worker comparisons](docs/FEEDBACK.md) documents paired kernel timings,
  correctness workers and noise envelopes. A worker improvement is evidence
  for that case. Use a project-wide check to decide if it generalizes.
- [Workflows](docs/WORKFLOWS.md) cover independent prerequisites such as
  trace limits, KL divergence, calibration and serving contracts.

Review a candidate profile before running it. Local adapters execute programs
with your permissions. Remote adapters send case data to the specified server.
Keep authentication in environment variables. Use public labels for reports.
Do not put prompts, credentials, customer records or private file paths in
names, oracle IDs, hardware labels or measurement conditions.

## Review and handoff

For an accepted edit, report the exact comparison, observations and limitations.
Include build IDs, test inputs by stable ID, number of pairs, target gains,
weakest protected metric and any unsupported workload. Link the attempt and the
persistent report. A certificate checks specified arithmetic over supplied
values. The clock, oracle implementation, evidence collection and mapping
between the implementation and the model remain trusted inputs.

For a rejected edit, give the first blocking condition and the smallest next
experiment that could explain it. Avoid treating a noisy result as a measured
loss or changing thresholds after seeing a miss. Keep trial evidence intact.

When changing GPU Lab itself, see [Contributing](CONTRIBUTING.md). Add tests for
a valid improvement, a corrupted measurement and a regression outside the
optimization target. Run the relevant tests, check the installed wheel outside
the checkout and inspect the offline HTML at narrow and wide widths.
