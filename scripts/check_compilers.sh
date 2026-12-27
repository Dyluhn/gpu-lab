#!/usr/bin/env bash
# CPU-only compiler smoke test. All downloaded packages stay in a temporary directory.
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^(amd|nvidia|intel)$ ]]; then
    echo 'Usage: scripts/check_compilers.sh amd|nvidia|intel NEW_OUTPUT_DIR' >&2
    exit 2
fi
backend=$1
output=$(realpath -m -- "$2")
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
python=$(command -v "${GPU_LAB_PYTHON:-python3}")
python=$(realpath -s -- "$python")
if [[ -n ${PACKAGE_DIR:-} ]]; then
    PACKAGE_DIR=$(realpath -- "$PACKAGE_DIR")
fi
if [[ -e $output || -L $output ]]; then
    echo 'Use a new output directory' >&2
    exit 2
fi
temp=$(mktemp -d)
trap 'rm -r -- "$temp"' EXIT
cd "$temp"
fetch() {
    if [[ -n ${PACKAGE_DIR:-} ]]; then
        cp -- "$PACKAGE_DIR/$1" "$1"
    else
        curl -fsSL --proto '=https' --retry 3 --max-time 240 "$2" -o "$1"
    fi
    awk -v name="$1" '$2 == name' "$root/scripts/compilers.sha256" | sha256sum -c -
}

case "$backend" in
    nvidia)
        fetch nvrtc.whl 'https://files.pythonhosted.org/packages/8e/1d/dcba3aded6bd4a14f9dea04e701681969a2fdfe59e8e5eeb3c5559dcc294/nvidia_cuda_nvrtc-13.5.79-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl'
        fetch cuobjdump.whl 'https://files.pythonhosted.org/packages/e7/48/679d1a8200cbf23d31c33c4b76c0247aed2de3c0fa54525d095b4bcb830d/nvidia_cuda_cuobjdump-13.5.76-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl'
        unzip -q nvrtc.whl -d nvrtc
        unzip -q cuobjdump.whl -d cuobj
        export CUOBJDUMP="$PWD/cuobj/nvidia/cu13/bin/cuobjdump"
        chmod u+x "$CUOBJDUMP"
        export LD_LIBRARY_PATH="$PWD/nvrtc/nvidia/cu13/lib"
        export NVRTC_LIBRARY="$LD_LIBRARY_PATH/libnvrtc.so.13"
        ;;
    intel)
        fetch intel.deb 'https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/intel-ocloc_26.44.40734.8-0_amd64.deb'
        for name in core opencl; do
            fetch "$name.deb" "https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-${name}-2_2.43.9%2B23453_amd64.deb"
        done
        mkdir intel
        for name in intel core opencl; do
            ar p "$name.deb" data.tar.zst | tar --zstd -xf - -C intel
        done
        export LD_LIBRARY_PATH="$PWD/intel/usr/local/lib:$PWD/intel/usr/lib/x86_64-linux-gnu"
        export OCLOC="$PWD/intel/usr/bin/ocloc-26.44.1"
        ;;
    amd)
        # Use the host LLVM (Clang, LLD, llvm-readobj). No HIP headers or driver required.
        ;;
esac
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
compile() {
    "$python" -I "$root/gpu_lab/__main__.py" compile --backend "$backend" "$@"
}
compile --out "$output"
compile --out "$temp/repeat" > /dev/null
"$python" -I - "$output/result.json" "$temp/repeat/result.json" <<'PY'
import json, sys
from pathlib import Path

a, b = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
assert not a["runtime_tested"] and a["verdict"] == "compiled"
assert a["blocks"] == [32, 64, 128]
assert len(a["results"]) == len(a["targets"]) * len(a["blocks"]) > 0
assert len({r["sha256"] for r in a["results"]}) == len(a["results"])
assert a["results"] == b["results"], "compiler output changed on repeat"
print(a["tools"])
print("Reproducible targets", *a["targets"])
PY
# Require a real compile failure, even after a successful build.
echo '#error intentional_invalid_kernel' > bad.src
if compile --source bad.src --kernel vector_add --out "$temp/negative" >negative.log 2>&1; then
    echo "compiler accepted an invalid source file" >&2
    exit 1
fi
grep -q intentional_invalid_kernel negative.log || { cat negative.log >&2; exit 1; }
echo "Invalid kernel rejected"
