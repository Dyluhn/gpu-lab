# What I found while tuning Radiance

I used [GPU Lab](../README.md) to test local builds of Radiance 2.1.0 in
November 2026. I served Qwen3.8-27B (IQ8R RTN) with an INT8 KV cache across
[two Radeon AI PRO R9700s](../TOOLS.md). The engine patches stayed local.
These runs used the [serving and kernel checks](../contract/README.md)
before I added `gpu-lab perf`.

## A faster first token

On November 20, I compared a build with correctness fixes against the same
build with optimized INT8 matrix multiplication and attention. I ran
`gpu-lab contract` on each build twice, alternating between them. Here's how
long I waited for the first token on the actual machine.

| Prompt length | Before, run 1 | After, run 1 | Before, run 2 | After, run 2 | Change in mean time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 token | 25.68 ms | 26.26 ms | 26.59 ms | 25.72 ms | −0.6% |
| 65 tokens | 47.52 ms | 43.84 ms | 48.69 ms | 45.00 ms | −7.7% |
| 2,049 tokens | 794.78 ms | 773.00 ms | 780.98 ms | 771.72 ms | −2.0% |
| 8,000 tokens | 3,054.39 ms | 2,958.97 ms | 2,999.77 ms | 2,954.20 ms | −2.3% |

For 65 tokens, the mean fell from **48.1 to 44.4 ms**. At 8,000 tokens the
percentage was smaller, but I saved about **70 ms**. Once the reply started,
mean time per decode step went up by less than 0.1% at each concurrency I
tested (1, 2, 3, 4 and 8 requests). With only two pairs, I'd treat those
small differences cautiously.

**Both builds still failed two checks.** I had set a limit of 15 percentage
points on how far efficiency could drop between adjacent prompt lengths.
All four runs exceeded that limit going from 1 to 65 tokens and again from
65 to 2,049. For that check, GPU Lab estimated how long each prompt would
take over a PCIe 5.0 ×8 link and compared it to the modeled minimum time.
The table uses the observed time to first token. I calculated the percentages
before rounding.

## The attention change I dropped

A different way of reading the values in the attention cache looked promising
in decode. Then I timed a short prefill with 16 query rows and a warm 2K
cache in `rad-kbench`. The kernel would sometimes take about **46 µs**
instead of its usual **24 µs**.

I counted a run as slow when its median kernel time exceeded 35 µs. Across
several builds, I saw that happen **16 times in 25 runs** with the transposed
read. I saw no slow runs in **25 trials without it**. Those runs didn't
explain the cause, but they were enough for me to drop the change.

## A sampling error that looked like a batch size problem

On November 19, the first failures I saw were at 128 rows. When I split the
same inputs into smaller batches, the errors followed individual rows. That
gave me a way to test the arithmetic directly.

I compared each sampler with the reference on 51,200 random rows, using
the same seed for each build. The table counts rows where the outputs differed.

| Sampler | Original | Matched the reference's summation order | Also matched its rounding |
| --- | ---: | ---: | ---: |
| Typical | 80 | 9 | 0 |
| Top-p | 22 | 0 | 0 |
| Pick | 10 | 1 | 0 |
| XTC | 8 | 0 | 0 |
| Min-p | 1 | 1 | 0 |

I also swept sizes 1 through 128. The original build failed 18 of those
runs. The fix passed all 128. There was a cost in some cases. With 128 rows
and 1,024 candidates, a Min-p kernel launch went from 4.23 to 9.97 µs,
while typical sampling went from 649.29 to 351.21 µs.

To run a comparison on your own engine, start by
[choosing the workloads and limits](PERFORMANCE.md#choose-coverage) that
matter to your users.
