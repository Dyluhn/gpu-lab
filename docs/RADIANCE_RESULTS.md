# Kernel and inference measurements

[GPU Lab](../README.md) · [GEMM data](benchmarks/iq8r-gemm.csv) · [Attention data](benchmarks/int8-attention.csv)

These results come from local builds on AMD Radeon AI PRO R9700 GPUs
(`gfx1201`) between October and December 2026. Each comparison has its own
baseline. Kernel times measure device work, decode times cover a model
step, and time to first token includes the wait at the client.

The engine patches stayed local. The [HIP transpose](../examples/feedback/transpose.hip)
and [PyTorch projection](../examples/feedback) examples are included in GPU Lab.
The synthetic walkthrough uses separate data. Percentages use the source
measurements before rounding for display.

## Standalone kernels

### Tiled transpose and joined projections

December 13 · One R9700 · Two baseline/candidate pairs · 2% margin

| Test | Baseline | Candidate | Paired time change | Verdict |
| --- | ---: | ---: | ---: | --- |
| 4096 × 4096 unsigned 32-bit transpose | 6,731.03 µs | 766.62 µs | −88.61% | Faster |
| Gated projection, 1 row | 73.94 µs | 40.36 µs | −45.42% | Faster |
| Gated projection, 128 rows | 66.22 µs | 42.71 µs | −35.50% | Faster |
| Gated projection, 512 rows | 89.36 µs | 75.89 µs | −15.07% | Inconclusive |

The transpose used a padded 32 × 32 tile in shared memory to make adjacent
threads write adjacent output elements. The worker checked every element.
Reversing the comparison detected a slowdown, corrupting one element failed
correctness, and comparing the tiled kernel with itself produced no win.

The projection combined two matrix multiplies into one wider operation.
The worker checked the outputs against a CPU `float64` reference. At 512 rows
the timing range crossed the margin, so the overall result was **inconclusive**.
[How paired timing and variability affect the verdict](FEEDBACK.md#read-the-decision)

## Radiance kernel benchmarks

### INT8 matrix multiplication

November 19–20 · Radiance 2.1.0 · Qwen3.8-27B IQ8R RTN · One R9700 running
the matrix shapes for rank 0 of a two-GPU split

The changed kernel skipped unused rows at tile boundaries, loaded the next
activation tile earlier, and split the reduction across workers for narrow
outputs. The small-row kernel stayed unchanged.

| M rows | N columns | K reduction | Baseline | Candidate | Time change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 512 | 5,120 | 39.13 µs | 10.005 µs | −74.4% |
| 128 | 512 | 5,120 | 39.70 µs | 10.455 µs | −73.7% |
| 129 | 17,408 | 5,120 | 229.86 µs | 174.390 µs | −24.1% |
| 258 | 17,408 | 5,120 | 330.84 µs | 256.240 µs | −22.5% |
| 2,048 | 17,408 | 5,120 | 1,812.83 µs | 1,758.130 µs | −3.0% |

Of 96 shapes, **42 used the edited kernel**. All 42 had lower median
latency, 26 by at least 10%. The median reduction across those 42 shapes
was 12.6%. The other 54 used the original small-row kernel.

[All 96 shapes and individual timings](benchmarks/iq8r-gemm.csv) include
five baseline reports and two candidate reports from `rad-kbench`.
Each report passed 192 reference checks. The table compares medians across
reports. These counts describe the measured shapes only.

### Paged attention with an INT8 KV cache

November 19–20 · Same model and split · Six timing runs per implementation

The decode kernel loaded a key tile in one round. The prefill kernel
scheduled its longest query tiles first. The operand size distinguishes
cases with the same number of query rows.

| Phase | Query rows | Operands | Baseline | Candidate | Time change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode | 1 | 2.03 MiB | 10.545 µs | 9.535 µs | −9.6% |
| Decode | 1 | 16.14 MiB | 38.805 µs | 37.550 µs | −3.2% |
| Prefill | 2,048 | 26.02 MiB | 382.220 µs | 254.515 µs | −33.4% |
| Prefill | 2,048 | 40.13 MiB | 3,473.690 µs | 3,355.135 µs | −3.4% |

[All 59 attention cases](benchmarks/int8-attention.csv) include the twelve
timing samples per case. The largest increase in median time was 0.77%.
The timing runs used `--timing-only`. A separate reference run checked
60 cases and passed all 60.

**Rejected variant.** Transposing the value load introduced an intermittent
slowdown on a 16-row prefill with a warm 2K cache. A slow run had a median
over 35 µs. Across several builds, 16 of 25 runs with the change crossed
that threshold, versus 0 of 25 without it. The two groups of timings
clustered around 46 and 24 µs.

### Sampling accuracy and cost

November 19 · Radiance 2.1.0 · 51,200 random rows per sampler, same seed for
each build · Kernel times at 128 rows and 1,024 candidates

The first three numeric columns count rows that disagreed with the reference.
The errors followed the same inputs when split into smaller batches.
The two fixes matched the reference's summation order, then its rounding
of logarithms and exponentials.

| Sampler | Original errors | Sum order fixed | Both fixed | Original time | Fixed time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Typical | 80 | 9 | 0 | 649.29 µs | 351.21 µs |
| Top-p | 22 | 0 | 0 | 134.77 µs | 109.09 µs |
| Pick | 10 | 1 | 0 | 126.33 µs | 97.16 µs |
| XTC | 8 | 0 | 0 | 8.25 µs | 43.88 µs |
| Min-p | 1 | 1 | 0 | 4.23 µs | 9.97 µs |

A separate sweep of sizes 1 through 128 went from 18 failing runs to zero.
Typical sampling took 45.9% less time. XTC and Min-p took longer.

### Repeated BF16 replay

December 13 · Qwen4 35B A3B Unbound v1.3 · Radiance · One R9700

Changing the dispatch for eight-row `hc_read` calls selected `ta=24` for
two cases. Each of 20 runs checked 16 recorded cases and timed the two
affected cases in baseline, candidate, candidate, baseline order.

| Case | Baseline | Candidate | Median paired change | Faster runs |
| --- | ---: | ---: | ---: | ---: |
| 8 rows, `inject=0` | 34.733 µs | 31.720 µs | −8.67% | 20/20 |
| 8 rows, `inject=1` | 34.813 µs | 31.803 µs | −8.58% | 20/20 |

Median wall time for a focused check was **8.50 s**, including startup.
In a separate three-pair comparison, both cases improved and all other 14
stayed within 2%. All 193 score records matched the quantized reference.
Whole-model timings were unstable, so the evidence supports the dispatch
change only.

## Inference benchmarks

### Inkling 2 Mini decode

November 21 · ExLlamaV3 · R1 quantization · One R9700 · Batch 1

| Implementation | Median decode step | Decode tokens/s | Prefill tokens/s |
| --- | ---: | ---: | ---: |
| PyTorch attention | 56.07 ms | 17.8 | 1,153 |
| Fused attention, eager execution | 11.65 ms | 85.8 | 1,981 |
| Fused attention, graph replay, small GEMV off | 23.68 ms | 42.2 | 1,984 |
| Fused attention, graph replay, small GEMV on | 10.55 ms | 94.8 | 1,967 |

The engine's benchmark harness ran three interleaved repetitions per
configuration with a 2,048-token prompt. Each repetition used the median
of decode steps 5–32. The table reports the median across repetitions.

- **Attention and graph replay** cut decode step time by 81.2% relative
  to the PyTorch path. Prefill throughput rose by 70.7%.
- **Graph replay** alone cut 9.5% from the fused eager step time with
  the small matrix-vector kernel (GEMV) enabled in both runs.
- **Small GEMV** cut decode time by 55.4% with graph replay held fixed.
  Prefill throughput fell by 0.8% in the same comparison.

The kernel test suite passed 82 checks. Output probabilities differed
slightly between implementations.

GPU Lab supplied the device guard and hardware calibration. Reanalyzing
the archived `rocprofv3` traces with [`gpu-lab feedback rank`](FEEDBACK.md)
confirmed 1,406 kernel launches per profiled step on the fused graph path,
with a median of 8.40 ms of GPU activity over three steps. The throughput
table uses the separate unprofiled runs.

### Qwen3.8 Flash Next serving configurations

October 19 · Radiance 1.7.0 · Two R9700s · Speculative decoding off

| Workload | FP8/IQ4R | EXL3 | Change |
| --- | ---: | ---: | ---: |
| First token, 256-token prompt, 1 request | 156.09 ms | 108.66 ms | −30.4% |
| First token, 256-token prompts, 8 concurrent requests | 1,185.70 ms | 1,119.25 ms | −5.6% |
| Prefill, 8,884 tokens | 1,575 tokens/s | 1,739 tokens/s | +10.4% |
| Prefill, 25,044 tokens | 1,641 tokens/s | 1,754 tokens/s | +6.9% |
| Prefill alongside four decoders | 1,470 tokens/s | 1,615 tokens/s | +9.9% |

These are averages of two completed GPU Lab serving runs per configuration.
First-token measurements use each run's median after warmup, with nine
requests at concurrency 1 and 32 at concurrency 8. Standalone prefill uses
each run's median of three uncached requests. The model format, kernel
library, and host memory allocation changed together. This comparison
cannot isolate the effect of a single edit.

### Qwen3.8-27B prompt processing

November 20 · Radiance 2.1.0 · IQ8R RTN · INT8 KV cache · Two R9700s

The baseline included correctness fixes. The candidate added the INT8 matrix
multiplication and attention changes. Two alternating pairs of
[`gpu-lab contract`](../contract/README.md) runs measured time to first token.

| Prompt length | Baseline 1 | Candidate 1 | Baseline 2 | Candidate 2 | Mean change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 token | 25.68 ms | 26.26 ms | 26.59 ms | 25.72 ms | −0.6% |
| 65 tokens | 47.52 ms | 43.84 ms | 48.69 ms | 45.00 ms | −7.7% |
| 2,049 tokens | 794.78 ms | 773.00 ms | 780.98 ms | 771.72 ms | −2.0% |
| 8,000 tokens | 3,054.39 ms | 2,958.97 ms | 2,999.77 ms | 2,954.20 ms | −2.3% |

The 65-token mean fell from 48.1 to 44.4 ms. At 8,000 tokens the reduction
was about 70 ms. Mean decode time per step rose by less than 0.1% at each
tested concurrency (1, 2, 3, 4 and 8). Two pairs give limited evidence for
differences that small.

**Both builds failed two efficiency checks.** The efficiency drop exceeded
15 percentage points from 1 to 65 tokens and again from 65 to 2,049 tokens.
That rule used a projected PCIe 5.0 ×8 link. The table reports observed
client times. In the broader kernel speed checks, 339 passed, 193 failed,
and 545 remained untested.

## Use these methods

[Compare two kernels](FEEDBACK.md#try-the-complete-loop) ·
[Connect an engine](ADDING_AN_ENGINE.md) ·
[Set workload coverage and regression limits](PERFORMANCE.md#choose-coverage)
