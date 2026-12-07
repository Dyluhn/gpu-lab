#!/usr/bin/env bash
# Create a ROCm environment from AMD's TheRock wheels: compiler (hipcc), runtime, profiler (rocprofv3) and the
# device libraries for one GPU target (ROCM_DEVICE, default gfx1201). PyTorch and Triton only with --with-torch.
#
#   envs/rocm_env_setup.sh TARGET_DIR [--with-torch]
#
# Versions are the newest stable on the index as of 2026-11-17 (TOOLS.md). ROCm 10.1 ships
# rocprofiler-sdk 1.4.1, which fixes a counter-collection stall; that is why gpu-lab moved off 10.0.
# Size: about 6 GB without torch, about 7 GB with it. Needs `uv` on PATH; makes no GPU calls.
set -euo pipefail

ROCM_VERSION=10.1.0
TORCH_VERSION=2.14.0+rocm10.1.0
TRITON_VERSION=3.8.0+git669b31ac.rocm10.1.0
# The device-library wheel for your card: a name under $INDEX/rocm-sdk-device-*/ (e.g. gfx1201; for RDNA 3 pick the
# gfx11 entry the index lists for your card). Override with ROCM_DEVICE=...
DEVICE=${ROCM_DEVICE:-gfx1201}
INDEX=https://stable.repo.amd.com/rocm/whl-next

TARGET_DIR=${1:?usage: $0 TARGET_DIR [--with-torch]}
WITH_TORCH=${2:-}
command -v uv >/dev/null || { echo "uv not found on PATH" >&2; exit 2; }

uv venv --python 3.12 "$TARGET_DIR"
uv pip install --python "$TARGET_DIR" \
  --find-links "$INDEX/rocm-sdk-core/" --find-links "$INDEX/rocm-sdk-devel/" \
  --find-links "$INDEX/rocm-sdk-libraries/" --find-links "$INDEX/rocm-sdk-device-$DEVICE/" --find-links "$INDEX/rocm/" \
  "rocm-sdk-core==$ROCM_VERSION" "rocm-sdk-devel==$ROCM_VERSION" "rocm-sdk-libraries==$ROCM_VERSION" \
  "rocm-sdk-device-$DEVICE==$ROCM_VERSION" "rocm==$ROCM_VERSION"

if [ "$WITH_TORCH" = "--with-torch" ]; then
  uv pip install --python "$TARGET_DIR" \
    --find-links "$INDEX/torch/" --find-links "$INDEX/triton/" --find-links "$INDEX/amd-torch-device-$DEVICE/" \
    "torch==$TORCH_VERSION" "triton==$TRITON_VERSION" "amd-torch-device-$DEVICE==$TORCH_VERSION"
fi

"$TARGET_DIR/bin/rocm-sdk" version
echo "ROCm $ROCM_VERSION environment ready at $TARGET_DIR"
