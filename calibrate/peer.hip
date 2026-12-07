// RESULT link_gbps.a_to_b=<GB/s>, .b_to_a=<GB/s>, .bidirectional=<GB/s per rank>.
// Usage: peer [device_a=0] [device_b=1] [MiB=256] [reps=19]. Bidirectional rate
// is bytes in ONE direction divided by both-stream wall time, never the sum.
// Both directions use distinct buffers. SENSOR lines report both cards.
#include "bench.hpp"

int main(int argc, char** argv) {
    const int a = argc > 1 ? std::atoi(argv[1]) : 0;
    const int b = argc > 2 ? std::atoi(argv[2]) : 1;
    const int mib = argc > 3 ? std::atoi(argv[3]) : 256;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 19;
    require(argc <= 5 && a >= 0 && b >= 0 && a != b, "peer: devices must differ");
    require(mib > 0 && reps > 0, "peer: MiB and reps must be positive");
    validate_visibility();
    int can;
    HIP(hipDeviceCanAccessPeer(&can, a, b)); require(can, "peer: a cannot access b");
    HIP(hipDeviceCanAccessPeer(&can, b, a)); require(can, "peer: b cannot access a");
    const size_t bytes = size_t(mib) << 20;
    void *src_a, *dst_a, *src_b, *dst_b;
    hipStream_t sa, sb;
    HIP(hipSetDevice(a)); HIP(hipDeviceEnablePeerAccess(b, 0));
    HIP(hipMalloc(&src_a, bytes)); HIP(hipMalloc(&dst_a, bytes));
    HIP(hipMemset(src_a, 1, bytes)); HIP(hipStreamCreate(&sa)); HIP(hipDeviceSynchronize());
    HIP(hipSetDevice(b)); HIP(hipDeviceEnablePeerAccess(a, 0));
    HIP(hipMalloc(&src_b, bytes)); HIP(hipMalloc(&dst_b, bytes));
    HIP(hipMemset(src_b, 2, bytes)); HIP(hipStreamCreate(&sb)); HIP(hipDeviceSynchronize());
    print_sensors(a); print_sensors(b);
    const char* names[] = {"a_to_b", "b_to_a", "bidirectional"};
    for (int mode = 0; mode < 3; ++mode) {
        std::vector<double> rates;
        for (int rep = -2; rep < reps; ++rep) {
            const auto start = std::chrono::steady_clock::now();
            if (mode != 1) {
                HIP(hipSetDevice(a));
                HIP(hipMemcpyPeerAsync(dst_b, b, src_a, a, bytes, sa));
            }
            if (mode != 0) {
                HIP(hipSetDevice(b));
                HIP(hipMemcpyPeerAsync(dst_a, a, src_b, b, bytes, sb));
            }
            if (mode != 1) { HIP(hipSetDevice(a)); HIP(hipStreamSynchronize(sa)); }
            if (mode != 0) { HIP(hipSetDevice(b)); HIP(hipStreamSynchronize(sb)); }
            if (rep >= 0) rates.push_back(bytes / (elapsed(start) * 1e9));
        }
        std::printf("RESULT link_gbps.%s=%.9g\n", names[mode], median(rates));
    }
    print_sensors(a); print_sensors(b);
    HIP(hipSetDevice(a)); HIP(hipStreamDestroy(sa)); HIP(hipFree(src_a)); HIP(hipFree(dst_a));
    HIP(hipSetDevice(b)); HIP(hipStreamDestroy(sb)); HIP(hipFree(src_b)); HIP(hipFree(dst_b));
}
