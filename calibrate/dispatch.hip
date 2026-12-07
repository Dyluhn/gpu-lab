// RESULT dispatch_us=<microseconds> and RESULT graph_dispatch_us=<microseconds>.
// Usage: dispatch [N=10000] [reps=11]. Each is median wall time / N, including
// final sync. Graph is N dependent kernels, captured once and replayed per rep.
// SENSOR lines report sysfs clocks and power.
#include "bench.hpp"

__global__ void dependent(unsigned* value) { *value = *value * 1664525u + 1013904223u; }

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 10000;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 11;
    require(argc <= 3 && n > 0, "dispatch: N must be positive");
    require(reps > 0, "dispatch: reps must be positive");
    validate_visibility();
    HIP(hipSetDevice(0));
    print_sensors(0);
    unsigned* value;
    HIP(hipMalloc(&value, sizeof(unsigned))); HIP(hipMemset(value, 0, sizeof(unsigned)));
    hipStream_t stream;
    HIP(hipStreamCreate(&stream));
    auto launch = [&]() {
        for (int i = 0; i < n; ++i)
            hipLaunchKernelGGL(dependent, dim3(1), dim3(1), 0, stream, value);
        HIP(hipGetLastError());
    };
    std::vector<double> direct, graph_rates;
    for (int rep = -2; rep < reps; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        launch(); HIP(hipStreamSynchronize(stream));
        if (rep >= 0) direct.push_back(elapsed(start) * 1e6 / n);
    }
    hipGraph_t graph;
    hipGraphExec_t exec;
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    launch();
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int rep = -2; rep < reps; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        HIP(hipGraphLaunch(exec, stream)); HIP(hipStreamSynchronize(stream));
        if (rep >= 0) graph_rates.push_back(elapsed(start) * 1e6 / n);
    }
    std::printf("RESULT dispatch_us=%.9g\n", median(direct));
    std::printf("RESULT graph_dispatch_us=%.9g\n", median(graph_rates));
    print_sensors(0);
    HIP(hipGraphExecDestroy(exec)); HIP(hipGraphDestroy(graph));
    HIP(hipStreamDestroy(stream)); HIP(hipFree(value));
}
