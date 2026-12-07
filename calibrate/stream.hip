// RESULT stream_gbps=<decimal GB/s>, one line: median read-only bandwidth.
// Usage: stream [total_GiB=2] [reps=11]. Four rotated buffers total 1..4 GiB;
// each buffer alone exceeds the last-level cache. SENSOR lines report sysfs.
#include "bench.hpp"

__global__ void read_reduce(const float* __restrict__ input, float* output, size_t n) {
    float sum = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(gridDim.x) * blockDim.x) sum += input[i];
    __shared__ float sums[256];
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
        if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[blockIdx.x] = sums[0];
}

int main(int argc, char** argv) {
    const int gib = argc > 1 ? std::atoi(argv[1]) : 2;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 11;
    require(argc <= 3 && gib >= 1 && gib <= 4, "stream: total_GiB must be 1..4");
    require(reps > 0, "stream: reps must be positive");
    validate_visibility();
    HIP(hipSetDevice(0));
    print_sensors(0);
    const size_t bytes = size_t(gib) * (size_t(1) << 30) / 4;
    float* buffers[4];
    float* output;
    HIP(hipMalloc(&output, 4096 * sizeof(float)));
    for (auto& b : buffers) {
        HIP(hipMalloc(&b, bytes));
        HIP(hipMemset(b, 1, bytes));
    }
    hipEvent_t start, stop;
    HIP(hipEventCreate(&start)); HIP(hipEventCreate(&stop));
    std::vector<double> rates;
    for (int rep = -2; rep < reps; ++rep) {
        HIP(hipEventRecord(start));
        for (int i = 0; i < 4; ++i) {
            const int index = (i + rep + 4) % 4;
            hipLaunchKernelGGL(read_reduce, dim3(4096), dim3(256), 0, 0,
                               buffers[index], output, bytes / sizeof(float));
            HIP(hipGetLastError());
        }
        HIP(hipEventRecord(stop)); HIP(hipEventSynchronize(stop));
        float ms;
        HIP(hipEventElapsedTime(&ms, start, stop));
        require(ms > 0, "stream: elapsed time is zero");
        if (rep >= 0) rates.push_back(4.0 * bytes / (ms * 1e6));
    }
    std::printf("RESULT stream_gbps=%.9g\n", median(rates));
    print_sensors(0);
    for (auto b : buffers) HIP(hipFree(b));
    HIP(hipFree(output));
    HIP(hipEventDestroy(start)); HIP(hipEventDestroy(stop));
}
