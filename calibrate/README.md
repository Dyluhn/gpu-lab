# Machine ceiling calibration

## Measure an idle card

Use `gpu-lab devices` to identify an idle card without a connected display.
Replace the example address before running.

```sh
gpu-lab calibrate --device 0000:01:00.0 --out runs/card --dry-run
gpu-lab calibrate --device 0000:01:00.0 --out runs/card
```

The preview verifies selection without a workload. The live command reserves
the card, checks runtime identity, measures the available ceilings and writes
`runs/card/machine.json`. The output directory must be new. For multiple AMD cards,
pass comma-separated addresses in rank order. See the [selection rules](../docs/FEEDBACK.md#pick-a-device)
or start a [calibration and modeling project](../examples/workflows/model/gpu-lab.toml).

AMD uses the HIP benchmarks below. The experimental NVIDIA and Intel paths
use single-card PyTorch CUDA or XPU measurements. Set `GPU_LAB_TORCH_PYTHON`
to select the framework environment. Read the [method and limitations](../docs/HARDWARE.md#interpret-calibration)
before comparing profiles.

## Low-level builder and profile updater

`gpu-lab calibrate raw` is the installed equivalent of the following checkout
command. It can update an existing machine file. Its `--dry-run` includes a build.

`bin/gpu-lab-calibrate --cards PCI [PCI ...] --primary PCI --results NEW_DIR
--machine machine.json [--seconds 3] [--arch gfxNNNN ...] [--dry-run]`

Use full PCI domain:bus:slot.function addresses. `--primary` must be listed in
`--cards`. `--results` must not exist; build logs, binaries, benchmark output,
and guard alerts go there. `hipcc` is required on PATH or at `$ROCM_PATH/bin`.
Every benchmark builds with `-O3 -std=c++17 --offload-arch=<ISA>`, where the ISA
of each card is read from the KFD topology (`/sys/class/kfd/kfd/topology/nodes/*/properties`,
`gfx_target_version` of the node whose `location_id` matches the PCI address). `--arch`
overrides detection (repeat it for a machine with mixed cards). Supported: RDNA 3
(`gfx1100`, `gfx1101`, `gfx1102`, `gfx1103` 780M/760M, `gfx1150`, `gfx1151` Strix Halo)
and RDNA 4 (`gfx1200`, `gfx1201`). Other ISAs are refused: the WMMA benchmark needs
RDNA 3 or RDNA 4.

Dry-run **builds** the HIP files and prints each planned guard command. It does not
execute HIP, create a machine JSON, or back it up; it reads only the KFD topology
(for the ISA, unless `--arch` is given). The printed `<UUID-for-PCI>` placeholders are
resolved only for an actual run. Builds do not need a visible GPU.

**Single card / APU.** With one `--cards` entry, `peer.hip` is neither built nor run
(`SKIP peer` is printed) and no `link_gbps` is written; `gpu-lab sol` then runs `tp=1`.

**RDNA 3 has no fp8 WMMA.** On gfx11 `wmmapeak` measures iu8, bf16 and fp16 and prints
`SKIP matrix_tflops.fp8=unsupported_on_gfx11`; the machine JSON records it under
`calibration.skipped` instead of inventing a number.

Actual runs isolate a card using `ROCR_VISIBLE_DEVICES=GPU-<unique_id>` and clear
inherited HIP/CUDA visibility filters. APUs and some iGPUs report `unique_id` 0 or
none; for those the card is selected by its ROCr ordinal (its index among the KFD GPU
nodes). Either way the benchmark checks the PCI address it sees before measuring. Peer tests expose just their pair. Each
binary checks that HIP reports exactly the expected PCI identities in order;
missing UUIDs, unavailable peer access, HIP errors, incomplete measurements,
unknown results, and nonpositive/nonfinite numbers refuse by name. Every GPU
command runs through `bin/gpu-guard run`. This tool never changes clocks, power
caps, or performance levels; compare printed results with your expectations.

Each measurement emits exactly one `RESULT key=number` line (decimal GB/s,
TFLOP/s, or microseconds), plus auxiliary `SENSOR pci=... name=value` lines:

| Source | Keys | Method |
| --- | --- | --- |
| `stream.hip` | `stream_gbps` | Median of 11 read-only reductions over four rotated buffers totaling 2 GiB; optional total 1–4 GiB and repetition arguments |
| `h2d.hip` | `host_to_device_gbps` | Median of 19 pinned 256 MiB host-to-device copies, including final stream synchronization |
| `wmmapeak.hip` | `matrix_tflops.fp8`, `.iu8`, `.bf16`, `.fp16` | Sustained WMMA with random rotating fragments, warm-up and timed windows at the existing power cap; fp16 rate unverified until run |
| `dispatch.hip` | `dispatch_us`, `graph_dispatch_us` | Median wall time per dependent kernel, including final sync; 10,000 kernels directly and in one captured/replayed graph |
| `peer.hip` | `link_gbps.a_to_b`, `.b_to_a`, `.bidirectional` | Median of 19 copies per direction/mode; simultaneous result is **per direction**, not the aggregate |

The positional arguments and output format are also documented at the top of
each HIP file. Repetitions exclude two warm-ups except WMMA, whose timed and
warm-up windows default to three seconds per dtype. Sensor values retain sysfs
units (Hz, microwatts) and clock-level text. Unreadable sensors are explicitly
recorded as unavailable in provenance. WMMA also samples clock and power during
its timed window, retaining its upstream human-readable summary in the log.

The driver's `calibration` block contains only SOL's scalar entries and nested
`matrix_tflops` entries. Stream and H2D use the slowest measured card. Matrix and
dispatch use the primary card. Link uses the slowest measurement across pairs
and modes, conservatively pricing one rank; a single-card run omits link.
`calibration_cards.cards` retains every card's entries;
`calibration_cards.pairs` retains `a_to_b_gbps`, `b_to_a_gbps`,
`bidirectional_gbps`, and their minimum `link_gbps` for each pair.

Every entry has `value`, UTC `measured_at`, `method`, and `commit`. `method` is a
JSON string naming the benchmark, its Git blob hash, the shared header hash,
PCI identities, the command, before/after sysfs clocks, power cap, performance level, and
runtime sensor lines. `commit` is gpu-lab HEAD, with `+dirty` if the working tree
has changes. Unrelated machine JSON keys are preserved. Existing file bytes
are backed up to `machine.json.bak.<timestamp>` before atomic replacement.

`wmmapeak.hip` is vendored from radiance 1.9.0 at commit `685ec5b`; see `NOTICE`
and the copied Apache-2.0 `LICENSE`. The other benchmarks are native gpu-lab
implementations; blockcopy was not needed for the pinned H2D measurement.
