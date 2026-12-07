// counter_probe.hip -- known-answer check for hardware counters. N floats, 256-thread blocks, wave32, so
// SQ_WAVES must read exactly N/32 (131072 for N = 1<<22). Any RDNA 3 / RDNA 4 target:
//   trace/trace_step.sh probe [--arch gfxNNNN | --pci DDDD:BB:SS.F] --out-dir DIR
// builds it for the detected (or given) ISA and prints the rocprofv3 command.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#define CHECK(x) do { if ((x) != hipSuccess) { printf("%s failed\n", #x); return 1; } } while (0)
__global__ void vadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
int main() {
  const int n = 1 << 22;
  std::vector<float> ha(n, 1.0f), hb(n, 2.0f), hc(n, 0.0f);
  float *a, *b, *c;
  CHECK(hipMalloc(&a, n * 4));
  CHECK(hipMalloc(&b, n * 4));
  CHECK(hipMalloc(&c, n * 4));
  CHECK(hipMemcpy(a, ha.data(), n * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(b, hb.data(), n * 4, hipMemcpyHostToDevice));
  vadd<<<n / 256, 256>>>(a, b, c, n);
  CHECK(hipGetLastError());
  CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(hc.data(), c, n * 4, hipMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) if (hc[i] != 3.0f) { printf("wrong at %d: %f\n", i, hc[i]); return 1; }
  printf("vadd ok n=%d expected SQ_WAVES=%d\n", n, n / 32);
  CHECK(hipFree(a)); CHECK(hipFree(b)); CHECK(hipFree(c));
  return 0;
}
