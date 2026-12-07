// Known-answer run of a tune-search vector_add code object (built with --genco): loads the object,
// launches vector_add with the block size it was compiled for, and checks every element.
//   hipcc -O2 tuning/fixtures/run_vector_add.hip -o run_vector_add
//   ROCR_VISIBLE_DEVICES=<one card> ./run_vector_add build/candidate_0001.o 64
// Prints "vector_add ok n=... block=..." and exits 0, or names the failure and exits 1.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::printf("%s failed: %s\n", #x, hipGetErrorString(e_)); return 1; } } while (0)
int main(int argc, char** argv) {
    if (argc != 3) { std::printf("usage: %s CODE_OBJECT BLOCK_SIZE\n", argv[0]); return 2; }
    const int block = std::atoi(argv[2]);
    if (block <= 0 || block > 1024) { std::printf("BLOCK_SIZE must be 1..1024\n"); return 2; }
    const int n = (1 << 20) + 3;   // not a multiple of the block: exercises the bounds check
    std::vector<float> ha(n), hb(n), hc(n, -1.0f);
    for (int i = 0; i < n; ++i) { ha[i] = (float)i; hb[i] = 0.5f * (float)i; }
    hipModule_t module;
    hipFunction_t fn;
    CHECK(hipModuleLoad(&module, argv[1]));
    CHECK(hipModuleGetFunction(&fn, module, "vector_add"));
    float *a, *b, *c;
    CHECK(hipMalloc(&a, n * 4)); CHECK(hipMalloc(&b, n * 4)); CHECK(hipMalloc(&c, n * 4));
    CHECK(hipMemcpy(a, ha.data(), n * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(b, hb.data(), n * 4, hipMemcpyHostToDevice));
    int nn = n;
    void* args[] = {&a, &b, &c, &nn};
    CHECK(hipModuleLaunchKernel(fn, (n + block - 1) / block, 1, 1, block, 1, 1, 0, nullptr, args, nullptr));
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(hc.data(), c, n * 4, hipMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
        if (hc[i] != 1.5f * (float)i) { std::printf("wrong at %d: %f\n", i, hc[i]); return 1; }
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("vector_add ok n=%d block=%d arch=%s\n", n, block, prop.gcnArchName);
    CHECK(hipFree(a)); CHECK(hipFree(b)); CHECK(hipFree(c));
    CHECK(hipModuleUnload(module));
    return 0;
}
