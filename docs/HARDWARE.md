# GPU support

GPU Lab separates the host running a check from the machine serving inference.
Use [`gpu-lab engine`](ADDING_AN_ENGINE.md) with a remote endpoint on any
accelerator. That path needs no local GPU or vendor SDK. A local CLI, Python
model or JSON Lines adapter can also run on CPU, or manage its own accelerator.
Pass `--device` when you want GPU Lab to reserve and guard a local device.

## What has been checked

| Capability | AMD | NVIDIA | Intel |
|---|---|---|---|
| Offline example kernel | 8 AMDGPU targets | 13 CUDA SM targets | 7 Intel GPU targets |
| Linux inventory | KFD and DRM | PCI and optional DRM | PCI and DRM |
| Live identity | ROCm HIP | CUDA Driver API | oneAPI Level Zero |
| Load and memory | KFD and sysfs | NVML | Level Zero Sysman |
| Guarded engine and feedback | Selected RDNA 3 and 4 cards | One discrete GPU, experimental | One discrete GPU, experimental |
| Calibration | HIP benchmarks, including peer tests for groups | Single-card PyTorch CUDA | Single-card PyTorch XPU |
| Evidence in this release | Prior RDNA 4 hardware results and RDNA 3 build coverage | Offline build and simulated driver tests | Offline build and simulated driver tests |

**NVIDIA and Intel are pending physical validation.** Real driver behavior,
permissions, numerical results and throughput on these two backends remain open.
The CPU tests exercise the driver calls through test libraries, including wrong
PCI addresses, conflicting masks, unavailable counters, busy cards and failed
probes. [Dated results](../TOOLS.md) identify the AMD commands exercised on
hardware. A build for a particular target establishes that the compiler can
emit the tested kernel. It makes no claim about a model or every card in a family.

Radiance, ROCm trace capture, LDS inspection, HIP tuning via `feedback tune`,
the low-level `calibrate raw` builder and ordered multi-card measurements remain
AMD-specific. Reading saved traces, model estimates, JSONL comparisons and
reports works without a GPU.

## Compile without a GPU

`gpu-lab compile` builds the [vector addition fixture](../tuning/fixtures)
at the three block sizes accepted by its tuning space, 32, 64 and 128. A CPU
runner can inspect the native instructions, target metadata, kernel name and
launch bounds. No driver or runtime context is required.

```sh
gpu-lab compile --backend nvidia --dry-run
gpu-lab compile --backend nvidia --target sm_89 --out runs/cuda
gpu-lab compile --backend intel --target bmg --out runs/intel
gpu-lab compile --backend amd --target gfx1201 --out runs/amd
```

The preview lists the target set without needing a compiler. Repeat `--target`
to select more than one. Omitting it checks the whole default set.

| Backend | Default targets | Tools on the build host |
|---|---|---|
| AMD | `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx1150`, `gfx1151`, `gfx1200`, `gfx1201` | Clang with [AMDGPU support](https://llvm.org/docs/AMDGPUUsage.html), LLD, `llvm-readobj`. CI uses LLVM 21. |
| NVIDIA | `sm_75`, `sm_80`, `sm_86`, `sm_87`, `sm_88`, `sm_89`, `sm_90`, `sm_100`, `sm_103`, `sm_107`, `sm_110`, `sm_120`, `sm_121` | [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) with its builtins and `cuobjdump`. CI uses CUDA 13.5. |
| Intel | `dg1`, `dg2`, `dg2-g11`, `dg2-g12`, `bmg`, `bmg-g31`, `pvc` | [ocloc and IGC](https://github.com/intel/compute-runtime/releases/tag/26.44.40734.8). CI uses ocloc 26.44.40734.8 and IGC 2.43.9. |

Use `PATH` and your compiler's library path, or supply `CLANG`, `LD_LLD`,
`LLVM_READOBJ`, `NVRTC_LIBRARY`, `CUOBJDUMP` or `OCLOC` for an explicit location.
Older compiler versions may require a shorter target list.

To reproduce CI from a checkout on x86-64 Linux, use a Python with PyYAML,
Bash, curl, binutils, GNU tar, zstd, unzip and coreutils. The NVIDIA and Intel
scripts download compiler packages to a temporary directory, verify
[SHA-256 checksums](../scripts/compilers.sha256), then unpack them without
installing system packages. AMD uses the host LLVM tools. Set `PACKAGE_DIR`
to use cached archives with the filenames in the checksum list.

```sh
export GPU_LAB_PYTHON="$PWD/.venv/bin/python"
scripts/check_compilers.sh nvidia runs/cuda-ci
scripts/check_compilers.sh intel runs/intel-ci
scripts/check_compilers.sh amd runs/amd-ci
```

Each check builds twice, compares all binary digests and rejects a deliberately
invalid source. The new directory holds `result.json`, a copy of the source,
native objects and inspection logs. Intel also emits SPIR-V. The paired Intel
tools report an unhandled metrics note and metadata minor version 74 with a
decoder that knows 73. The validator accepts the binaries. The reports retain
both notices. Inspect them when changing compiler versions.

### Check your own kernel

Use a trusted, self-contained source file with one named kernel. GPU Lab defines
`BLOCK_SIZE` for you. CUDA expects an `extern "C"` kernel with
`__launch_bounds__(BLOCK_SIZE)`. OpenCL C expects
`reqd_work_group_size(BLOCK_SIZE,1,1)`. The AMD path defines `GPU_LAB_AMD`
and builds without external device libraries, so use the explicit work-item
builtins shown in the [OpenCL C example](../tuning/fixtures/vector_add.cl).

```sh
gpu-lab compile --backend nvidia --target sm_90 \
  --source my_kernel.cu --kernel my_kernel --blocks 64 128 --out runs/my-kernel
```

Builds use a fresh output directory and fail on a mismatched target, missing
kernel or incorrect group size. Inspect `result.json` for the tool versions,
hashes, notices and `runtime_tested = false`. For a broader HIP parameter space,
see [tuning](../tuning/README.md).

## Choose an idle card on Linux

```sh
gpu-lab devices
gpu-lab devices --backend nvidia --live --json
gpu-lab feedback probe --backend nvidia --device 0 --expect-pci 0000:01:00.0 --dry-run
```

Replace all example addresses with values from your own inventory. Without
`--live`, discovery reads sysfs. A label such as `nvidia-2684` is a PCI
device ID. A live CUDA probe reports the SM architecture. Unknown counters
stay unknown. `doctor --require nvidia` and `doctor --require intel` check PCI
presence. Use `feedback probe` to confirm an idle device and its driver.

Ordinals are local to each backend. AMD uses KFD order. NVIDIA and Intel use
PCI order for **selection**. Runtime order can differ. Use `--backend` to
disambiguate numbers on a mixed system, or pass the full PCI address.
`--expect-pci` additionally pins the address if you select by ordinal.

| Backend | Live prerequisites and selection |
|---|---|
| AMD | Linux AMDGPU, KFD, DRM and ROCm. HIP checks the ordered PCI addresses under `ROCR_VISIBLE_DEVICES`. Calibration requires `hipcc`. See [AMD selection](FEEDBACK.md#pick-a-device). |
| NVIDIA | The NVIDIA driver must provide `libnvidia-ml.so.1` and `libcuda.so.1`. [NVML](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) identifies a physical card by PCI address. GPU Lab pins its full UUID in `CUDA_VISIBLE_DEVICES` and verifies one device with the [CUDA driver](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__DEVICE.html). MIG and ambiguous inherited masks are unsupported. An existing UUID list must include the selected card. |
| Intel | A discrete GPU with dedicated memory, DRM and render nodes, `libze_loader.so.1`, an Intel Level Zero GPU driver and readable [Sysman](https://oneapi-src.github.io/level-zero-spec/level-zero/latest/sysman/PROG.html) memory, activity and process counters. A separate process resolves the root ordinal. GPU Lab sets `ZE_AFFINITY_MASK`, composite hierarchy, PCI ordering and `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`. A fresh probe verifies exactly one root GPU at the expected address. Conflicting filters and pre-existing affinity masks stop selection. |

GPU Lab takes an advisory lock for the selected address. It checks connected
displays, other clients, utilization and memory before work, with defaults of
5% busy and 512 MiB residual memory. The watchdog polls memory against a 95%
limit and checks kernel messages where the journal is readable. Missing required
counters stop a guarded run. No service is stopped to make room.

A mask is a request to a cooperating runtime. Use trusted adapters that respect
it. A probe proves the runtime saw the intended card, while the adapter is
responsible for actually using it. A program that falls back to CPU can still
produce valid answers. Check its own device reporting when measuring performance.

## Share a validation result

On a machine with an idle card, start with identity verification. A dry run
checks the plan without opening a runtime. `--probe-only` opens the driver
under the guard and needs no model or PyTorch.

```sh
pci=0000:01:00.0
gpu-lab verify --device "$pci" --dry-run
gpu-lab verify --device "$pci" --probe-only --out runs/identity
```

For numerical checks, point to a Python interpreter containing a compatible
ROCm, CUDA or [Intel XPU build of PyTorch](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html).
GPU Lab uses `python3` on `PATH` by default. The core package has no PyTorch
dependency. The optional serving group uses CPU PyTorch and cannot run these checks.

```sh
export GPU_LAB_TORCH_PYTHON="/path/to/gpu-environment/bin/python"
gpu-lab verify --device "$pci" --out runs/check
cat runs/check/validation.json
# Optional. This also runs the calibration workloads.
gpu-lab verify --device "$pci" --performance --out runs/measured
```

| Report level | Evidence from this invocation |
|---|---|
| `identity` | One visible device with the expected PCI address and a driver API version |
| `runtime` | Identity plus a 4,099-element addition and a 37×19 by 19×43 product matching independent CPU integer answers |
| `performance` | Runtime checks plus measured single-card calibration values |

A successful run writes a local `validation.json` with just the tool version,
backend, architecture, API version, level, check dimensions and any requested
performance metrics. It excludes PCI addresses, device UUIDs, fingerprints,
paths, usernames and raw logs. GPU Lab sends nothing to the project. To
contribute, review **only that file** and paste it into a
[GitHub issue](https://github.com/Dyluhn/gpu-lab/issues) with any context you
choose to share. Keep the rest of the directory local. Diagnostic logs and
`machine.json` contain machine-specific information. For a failed test,
review and redact the error before posting.

## Interpret calibration

`gpu-lab calibrate --device PCI --out runs/card` writes a machine profile
without creating a validation report. The profile can feed `gpu-lab sol` and
a guarded feedback comparison. A verified profile must still match the
hardware, kernel, runtime version and negotiated PCI link.

AMD uses the [HIP benchmarks](../calibrate/README.md). NVIDIA and Intel use
the optional PyTorch worker. It checks the selected runtime and known answers,
then measures synchronized wall time per operation over at least nine batches.

- `stream_gbps` counts both reads and writes for a 256 MiB device copy.
- `host_to_device_gbps` uses 32 MiB of pinned host memory.
- `dispatch_us` times batches of 512 eager, one-element additions. It includes
  framework submission and synchronization overhead.
- `matrix_tflops` uses dense 4096×4096 matrix products, with FP16 required and
  BF16 included when the framework confirms native support. The worker checks
  a sample against a CPU product and verifies finite results.

These are empirical values for the specified methods. The PyTorch and HIP
implementations measure different operations. Compare runs using the same
method. Graph replay and peer bandwidth have no measured value on the PyTorch
path. A workflow that needs a missing metric cannot infer it from a vendor peak.
