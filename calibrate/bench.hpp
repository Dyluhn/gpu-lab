// Shared HIP checks and sysfs sensor reporting. No library outside HIP and C++17.
#pragma once
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define HIP(call) do { hipError_t err = (call); if (err != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(err)); \
    std::exit(1); } } while (0)

inline void require(bool ok, const char* name) {
    if (!ok) { std::fprintf(stderr, "%s\n", name); std::exit(1); }
}

inline double median(std::vector<double> v) {
    require(!v.empty(), "median: no measurements");
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}

inline double elapsed(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

inline std::string read_text(const std::filesystem::path& p) {
    std::ifstream f(p);
    std::ostringstream s;
    s << f.rdbuf();
    return f.bad() ? "" : s.str();
}

// Driver sets the expected PCI order as well as ROCR_VISIBLE_DEVICES. Refuse if
// the runtime applied a different order or inherited a second visibility filter.
inline void validate_visibility() {
    const char* expected = std::getenv("GPU_LAB_EXPECT_PCI");
    if (!expected) return;  // Standalone benchmarks can also be used manually.
    std::istringstream input(expected);
    std::string pci;
    int i = 0, count = 0;
    HIP(hipGetDeviceCount(&count));
    while (std::getline(input, pci, ',')) {
        require(i < count, "GPU_LAB_EXPECT_PCI: missing device");
        char bus[64] = {};
        HIP(hipDeviceGetPCIBusId(bus, sizeof(bus), i++));
        std::string actual(bus);
        std::transform(actual.begin(), actual.end(), actual.begin(), ::tolower);
        require(actual == pci, "GPU_LAB_EXPECT_PCI: PCI order mismatch");
    }
    require(i == count, "GPU_LAB_EXPECT_PCI: unexpected visible device");
}

// SENSOR lines are auxiliary records, separate from RESULT lines. Sysfs values
// retain their native units (Hz, microwatts, and the driver's clock-level text).
inline void print_sensors(int dev) {
    char pci[64] = {};
    HIP(hipDeviceGetPCIBusId(pci, sizeof(pci), dev));
    std::string bus(pci);
    std::transform(bus.begin(), bus.end(), bus.begin(), ::tolower);
    auto base = std::filesystem::path("/sys/bus/pci/devices") / bus;
    auto emit = [&](const std::filesystem::path& p) {
        std::string text = read_text(p);
        for (char& c : text) if (c == '\n' || c == '\r') c = ';';
        if (!text.empty()) std::printf("SENSOR pci=%s %s=%s\n", bus.c_str(),
                                      p.filename().c_str(), text.c_str());
    };
    for (const char* name : {"pp_dpm_sclk", "pp_dpm_mclk", "power_dpm_force_performance_level"})
        emit(base / name);
    std::error_code ec;
    for (auto const& hw : std::filesystem::directory_iterator(base / "hwmon", ec))
        for (const char* name : {"freq1_input", "freq2_input", "power1_average", "power1_cap"})
            emit(hw.path() / name);
}
