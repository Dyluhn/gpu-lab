// CPU-only test doubles for the public Linux driver ABIs used by GPU Lab.
// Refuse to initialize outside the explicitly simulated pytest environment.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef uint32_t U;
typedef uint64_t L;
typedef void *H;
static int flag(const char *key) { return getenv(key) != NULL; }
static int enabled(void) { return flag("TEST_MOCK_DRIVER") ? 0 : 1; }
static int eq(const char *env, const char *value) {
    return flag(env) && strcmp(getenv(env), value) == 0;
}
#define GPU ((H)(uintptr_t)0x100001234)
#define OTHER ((H)(uintptr_t)0x100005678)
#define UUID "GPU-01234567-89ab-cdef-0123-456789abcdef"
#define TOTAL (8ULL << 30)
#define CHECK(expr) do { if (!(expr)) return 0x1234; } while (0)

int nvmlInit_v2(void) { return enabled(); }
int nvmlShutdown(void) { return 0; }
int nvmlDeviceGetHandleByPciBusId_v2(char *pci, H *dev) {
    CHECK(!strcmp(pci, "0000:04:00.0"));
    *dev = GPU;
    return 0;
}
int nvmlDeviceGetMigMode(H dev, U *current, U *pending) {
    CHECK(dev == GPU);
    *current = flag("TEST_MIG"); *pending = 0;
    return *current ? 0 : 3;
}
int nvmlDeviceGetUUID(H dev, char *s, U n) {
    CHECK(dev == GPU && n >= sizeof(UUID));
    strcpy(s, UUID);
    return 0;
}
int nvmlDeviceGetMemoryInfo(H dev, L *info) {
    CHECK(dev == GPU && !flag("TEST_MEMORY_ERROR"));
    info[0] = TOTAL;
    info[2] = flag("TEST_FULL") ? TOTAL : 16384;
    info[1] = info[0] - info[2];
    return 0;
}
int nvmlDeviceGetDisplayActive(H dev, U *display) {
    CHECK(dev == GPU); *display = flag("TEST_ACTIVE"); return 0;
}
int nvmlDeviceGetUtilizationRates(H dev, U *util) {
    CHECK(dev == GPU); *util = flag("TEST_BUSY") ? 99 : 0; return 0;
}
int nvmlDeviceGetComputeRunningProcesses_v3(H dev, U *count, H infos) {
    CHECK(dev == GPU && !infos && *count == 0); *count = flag("TEST_CLIENT"); return *count ? 7 : 0;
}
int nvmlDeviceGetGraphicsRunningProcesses_v3(H dev, U *count, H infos) {
    CHECK(dev == GPU && !infos && *count == 0); return 0;
}

int cuInit(U flags) {
    CHECK(!flags && eq("CUDA_VISIBLE_DEVICES", UUID) && eq("CUDA_DEVICE_ORDER", "PCI_BUS_ID"));
    return enabled();
}
int cuDeviceGetCount(U *n) { *n = flag("TEST_EXTRA") ? 2 : 1; return 0; }
int cuDeviceGet(int *device, int ordinal) { CHECK(!ordinal); *device = 17; return 0; }
int cuDriverGetVersion(int *version) { *version = 13000; return 0; }
int cuDeviceGetPCIBusId(char *s, int n, int device) {
    CHECK(n >= 16 && device == 17); strcpy(s, flag("TEST_WRONG") ? "0000:01:00.0" : "0000:04:00.0"); return 0;
}
int cuDeviceGetUuid_v2(unsigned char *s, int device) {
    CHECK(device == 17); memset(s, 0xcc, 16); return 0;
}
int cuDeviceGetAttribute(int *v, int key, int device) {
    CHECK(device == 17 && (key == 75 || key == 76)); *v = key == 75 ? 8 : 9; return 0;
}

// Independent offsets verified against the Level Zero v1.37.0 C headers on LP64.
#define AT(p, T, off) (*(T *)((unsigned char *)(p) + (off)))
#define HEADER(p, id) CHECK(AT(p, U, 0) == (id) && !AT(p, H, 8))
static int one(U *count, H *data) {
    if (data) { CHECK(*count == 1); data[0] = GPU; }
    *count = 1; return 0;
}
int zeInit(U flags) {
    CHECK(flags == 1 && eq("ZE_FLAT_DEVICE_HIERARCHY", "COMPOSITE")
          && eq("ZE_ENABLE_PCI_ID_DEVICE_ORDER", "1") && eq("ONEAPI_DEVICE_SELECTOR","level_zero:gpu"));
    return enabled();
}
int zeDriverGet(U *count, H *data) { return one(count, data); }
int zeDeviceGet(H driver, U *count, H *data) {
    CHECK(driver == GPU);
    if (flag("ZE_AFFINITY_MASK") && !flag("TEST_EXTRA")) {
        CHECK(eq("ZE_AFFINITY_MASK", "1"));
        return one(count, data);
    }
    // PCI order in fake sysfs intentionally differs from the driver's order.
    if (data) { CHECK(*count == 2); data[0] = OTHER; data[1] = GPU; }
    *count = 2; return 0;
}
int zeDriverGetProperties(H driver, H p) {
    HEADER(p, 1); CHECK(driver == GPU); AT(p, U, 32) = 123; return 0;
}
int zeDriverGetApiVersion(H driver, U *version) {
    CHECK(driver == GPU); *version = 0x1000a; return 0;
}
int zeDevicePciGetPropertiesExt(H d, H p) {
    HEADER(p, 0x10008); CHECK(d == GPU || d == OTHER);
    AT(p, U, 20) = d == OTHER || (flag("TEST_WRONG") && flag("ZE_AFFINITY_MASK")) ? 8 : 5;
    return 0;
}
int zeDeviceGetProperties(H d, H p) {
    HEADER(p, 3);
    AT(p, U, 16) = 1; AT(p, U, 20) = 0x8086; AT(p, U, 24) = 0xe20b;
    AT(p, U, 28) = d == OTHER || flag("TEST_INTEGRATED");
    memset((char *)p + 96, d == OTHER ? 0x55 : 0x33, 16);
    return 0;
}

int zesInit(U flags) { CHECK(flags == 1); return enabled(); }
int zesDriverGet(U *count, H *data) { return one(count, data); }
int zesDeviceGet(H driver, U *count, H *data) { CHECK(driver == GPU); return one(count, data); }
int zesDevicePciGetProperties(H d, H p) {
    HEADER(p, 2); CHECK(d == GPU); AT(p, U, 20) = 5; return 0;
}
int zesDeviceEnumMemoryModules(H d, U *n, H *data) { CHECK(d == GPU); return one(n, data); }
int zesMemoryGetProperties(H d, H p) {
    HEADER(p, 0xb); CHECK(d == GPU); AT(p, U, 28) = !flag("TEST_SHARED"); return 0;
}
int zesMemoryGetState(H d, H p) {
    HEADER(p, 0x1e); CHECK(d == GPU && !flag("TEST_MEMORY_ERROR"));
    AT(p, L, 24) = flag("TEST_FULL") ? 0 : TOTAL - 16384;
    AT(p, L, 32) = TOTAL;
    return 0;
}
int zesDeviceProcessesGetState(H d, U *count, H p) {
    CHECK(d == GPU);
    if (p) {
        HEADER(p, 0x16); CHECK(*count == 1);
        AT(p, U, 16) = flag("TEST_CLIENT") ? 0x7fffffff : (U)getpid();
    }
    *count = 1; return 0;
}
int zesDeviceEnumEngineGroups(H d, U *n, H *data) { CHECK(d == GPU); return one(n, data); }
int zesEngineGetProperties(H d, H p) { HEADER(p, 5); CHECK(d == GPU); return 0; }
int zesEngineGetActivity(H d, L *p) {
    static L ticks = 0;
    CHECK(d == GPU && !flag("TEST_NO_PERF"));
    ticks += 50000; p[0] = flag("TEST_BUSY") ? ticks : 0; p[1] = ticks;
    return 0;
}
