// RESULT host_to_device_gbps=<decimal GB/s>, one line: median pinned H2D rate.
// Usage: h2d [MiB=256] [reps=19]. SENSOR lines report sysfs clocks and power.
#include "bench.hpp"

int main(int argc, char** argv) {
    const int mib = argc > 1 ? std::atoi(argv[1]) : 256;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 19;
    require(argc <= 3 && mib > 0, "h2d: MiB must be positive");
    require(reps > 0, "h2d: reps must be positive");
    validate_visibility();
    HIP(hipSetDevice(0));
    print_sensors(0);
    const size_t bytes = size_t(mib) << 20;
    void *host, *device;
    HIP(hipHostMalloc(&host, bytes)); HIP(hipMalloc(&device, bytes));
    std::memset(host, 1, bytes); // Fault in every pinned page before timing.
    hipStream_t stream;
    HIP(hipStreamCreate(&stream));
    std::vector<double> rates;
    for (int rep = -2; rep < reps; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        HIP(hipMemcpyAsync(device, host, bytes, hipMemcpyHostToDevice, stream));
        HIP(hipStreamSynchronize(stream));
        if (rep >= 0) rates.push_back(bytes / (elapsed(start) * 1e9));
    }
    std::printf("RESULT host_to_device_gbps=%.9g\n", median(rates));
    print_sensors(0);
    HIP(hipStreamDestroy(stream)); HIP(hipFree(device)); HIP(hipHostFree(host));
}
