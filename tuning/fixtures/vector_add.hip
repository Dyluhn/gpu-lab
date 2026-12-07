// A compile-only HIP tuning fixture; no device is initialized by the tests.
#include <hip/hip_runtime.h>
#ifndef BLOCK_SIZE
#error BLOCK_SIZE is required
#endif
extern "C" __global__ __launch_bounds__(BLOCK_SIZE)
void vector_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
