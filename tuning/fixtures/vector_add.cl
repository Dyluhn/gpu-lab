#ifndef BLOCK_SIZE
#error BLOCK_SIZE is required
#endif
__kernel __attribute__((reqd_work_group_size(BLOCK_SIZE,1,1)))
void vector_add(__global const float* a, __global const float* b, __global float* c, int n) {
#ifdef GPU_LAB_AMD
    // Explicit builtins keep the AMDGPU build independent of ROCm device libraries.
    int i = __builtin_amdgcn_workgroup_id_x() * BLOCK_SIZE + __builtin_amdgcn_workitem_id_x();
#else
    int i = get_global_id(0);
#endif
    if (i < n) c[i] = a[i] + b[i];
}
