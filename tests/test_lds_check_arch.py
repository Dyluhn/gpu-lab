"""lds-check on RDNA 3 and RDNA 4 code objects: the limit follows the object's own target."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

pytest.importorskip("yaml", reason="PyYAML not installed")

from gpu_lab.safety.lds_check import MAX_LDS_BYTES, check_object, find_readobj_tool, lds_limit_for

KERNEL = """
#include <hip/hip_runtime.h>
__global__ void tile(float* out) {
    __shared__ float lds[10240];   // 40960 B
    lds[threadIdx.x] = (float)threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = lds[(threadIdx.x + 1) % 256];
}
"""


@pytest.mark.parametrize("target,limit", [("amdgcn-amd-amdhsa--gfx1103", 65536), ("amdgcn-amd-amdhsa--gfx1151", 65536),
                                          ("amdgcn-amd-amdhsa--gfx1201", 65536), ("amdgcn-amd-amdhsa--gfx1100", 65536),
                                          ("unknown", MAX_LDS_BYTES)])
def test_limit_follows_target(target, limit):
    assert lds_limit_for(target) == limit


def hipcc():
    found = shutil.which("hipcc")
    if not found and os.environ.get("ROCM_PATH"):
        found = shutil.which(str(Path(os.environ["ROCM_PATH"]) / "bin" / "hipcc"))
    return found


@pytest.mark.slow
@pytest.mark.parametrize("arch", ["gfx1103", "gfx1201"])
def test_real_rdna3_and_rdna4_objects(tmp_path, arch):
    compiler = hipcc()
    if not compiler or not find_readobj_tool():
        pytest.skip("hipcc or llvm-readobj not found")
    source = tmp_path / "tile.hip"
    source.write_text(KERNEL)
    binary = tmp_path / f"tile.{arch}"
    subprocess.run([compiler, "-O2", f"--offload-arch={arch}", "-c", str(source), "-o", str(binary)],
                   check=True, capture_output=True)
    report = check_object(binary)
    assert report.status == "PASS" and arch in report.target
    assert report.max_allowed_lds == 65536
    (kernel,) = report.kernels
    assert kernel.static_lds_bytes == 40960
    assert kernel.vgpr_count > 0 and kernel.sgpr_count >= 0 and kernel.vgpr_spill_count == 0
    over = check_object(binary, dynamic_lds=32768)
    assert over.status == "FAIL" and "per-workgroup limit" in over.kernels[0].reason
