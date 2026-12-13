// Tiny worker for gpu-lab feedback run. Build with -DTILED or -DTILED -DBROKEN
// to exercise a real change in memory access order and an incorrect result.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define HIP(expr) do { \
    const hipError_t result = (expr); \
    if (result != hipSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(result)); \
        std::exit(1); \
    } \
} while (0)

constexpr int tile = 32, rows = 8, side = 4096;
static_assert(side % tile == 0 && tile % rows == 0);

__global__ void transpose(const unsigned* input, unsigned* output) {
    int x = blockIdx.x * tile + threadIdx.x;
    int y = blockIdx.y * tile + threadIdx.y;
#ifdef TILED
    __shared__ unsigned block[tile][tile + 1];
    for (int j = 0; j < tile; j += rows)
        block[threadIdx.y + j][threadIdx.x] = input[(y + j) * side + x];
    __syncthreads();
    x = blockIdx.y * tile + threadIdx.x;
    y = blockIdx.x * tile + threadIdx.y;
    for (int j = 0; j < tile; j += rows)
        output[(y + j) * side + x] = block[threadIdx.x][threadIdx.y + j];
#else
    for (int j = 0; j < tile; j += rows)
        output[x * side + y + j] = input[(y + j) * side + x];
#endif
#ifdef BROKEN
    if (!x && !y) output[0] = ~input[0];
#endif
}

int main() {
    const char* target = std::getenv("GPU_LAB_EXPECT_PCI");
    int count = 0;
    char pci[64] = {};
    HIP(hipGetDeviceCount(&count));
    if (!target || count != 1) return 2;
    HIP(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
    if (std::strcmp(pci, target) != 0) return 2;

    constexpr size_t n = side * side, bytes = n * sizeof(unsigned);
    std::vector<unsigned> host(n);
    for (size_t i = 0; i < n; ++i) host[i] = i;
    unsigned *a, *b;
    HIP(hipMalloc(&a, bytes));
    HIP(hipMalloc(&b, bytes));
    HIP(hipMemcpy(a, host.data(), bytes, hipMemcpyHostToDevice));
    HIP(hipMemset(b, 0xff, bytes));
    auto launch = [&] {
        hipLaunchKernelGGL(transpose, dim3(side / tile, side / tile), dim3(tile, rows), 0, 0, a, b);
        HIP(hipGetLastError());
    };

    // Check every element of one invocation before repeating. A missing store
    // cannot succeed by leaving a correct value from a previous iteration.
    launch();
    HIP(hipMemcpy(host.data(), b, bytes, hipMemcpyDeviceToHost));
    unsigned errors = 0;
    for (size_t i = 0; i < n; ++i)
        errors += host[i] != (i % side) * side + i / side;

    std::printf("{\"schema\":1,\"pci\":\"%s\",\"cases\":[{\"id\":\"transpose-4096-u32\","
                "\"reference\":\"row-major-iota-v1\",\"error\":%u,\"tolerance\":0,\"samples_us\":[",
                pci, errors);
    if (errors == 0) {
        hipEvent_t start, end;
        HIP(hipEventCreate(&start));
        HIP(hipEventCreate(&end));
        constexpr int repeats = 16;
        for (int batch = -8; batch < 9; ++batch) {
            HIP(hipEventRecord(start));
            for (int i = 0; i < repeats; ++i) launch();
            HIP(hipEventRecord(end));
            HIP(hipEventSynchronize(end));
            float ms;
            HIP(hipEventElapsedTime(&ms, start, end));
            if (batch >= 0) std::printf("%s%.6f", batch ? "," : "", ms * 1000 / repeats);
        }
        HIP(hipEventDestroy(start));
        HIP(hipEventDestroy(end));
    }
    HIP(hipFree(a));
    HIP(hipFree(b));
    std::puts("]}]}");
    return 0;
}
