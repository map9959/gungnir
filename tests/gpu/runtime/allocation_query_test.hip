// Explicit opt-in leaf: actual HIP/C API evidence, not borrowed-M3 admission.
// Compile/link against a fresh private gungnir_m2 build; no CMake/default test change.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

extern "C" {
int g_init();
int g_alloc(size_t bytes, void ** result);
int g_free(void * pointer);
int g_allocation_query_v1(const void * pointer, void ** base, size_t * bytes, int * device, int * current_device);
const char * g_last_error();
}

#define REQUIRE(condition)                                                                                  \
    do {                                                                                                    \
        if (!(condition)) {                                                                                 \
            std::fprintf(stderr, "line %d: %s; native detail: %s\n", __LINE__, #condition, g_last_error()); \
            return 1;                                                                                       \
        }                                                                                                   \
    } while (0)

int main() {
    REQUIRE(g_init() == 0);
    void * pointer = nullptr;
    REQUIRE(g_alloc(4097, &pointer) == 0);
    void * base   = nullptr;
    size_t bytes  = 0;
    int    device = -1, current = -1;
    REQUIRE(g_allocation_query_v1(pointer, &base, &bytes, &device, &current) == 0);
    REQUIRE(base == pointer && bytes >= 4097 && device == 0 && current == 0);
    hipDeviceptr_t hip_base  = nullptr;
    size_t         hip_bytes = 0;
    REQUIRE(hipMemGetAddressRange(&hip_base, &hip_bytes, pointer) == hipSuccess);
    REQUIRE(base == hip_base && bytes == hip_bytes);
    const auto extent   = bytes;
    auto *     interior = static_cast<char *>(pointer) + extent - 1;
    REQUIRE(g_allocation_query_v1(interior, &base, &bytes, &device, &current) == 0);
    REQUIRE(base == pointer && bytes == extent && device == 0 && current == 0);

    // Error outputs must not retain prior successful evidence.
    REQUIRE(g_allocation_query_v1(nullptr, &base, &bytes, &device, &current) != 0);
    REQUIRE(base == nullptr && bytes == 0 && device == -1 && current == -1);
    REQUIRE(g_allocation_query_v1(pointer, nullptr, &bytes, &device, &current) != 0);
    REQUIRE(bytes == 0 && device == -1 && current == -1);
    REQUIRE(g_allocation_query_v1(pointer, &base, nullptr, &device, &current) != 0);
    REQUIRE(base == nullptr && device == -1 && current == -1);
    REQUIRE(g_allocation_query_v1(pointer, &base, &bytes, nullptr, &current) != 0);
    REQUIRE(base == nullptr && bytes == 0 && current == -1);
    REQUIRE(g_allocation_query_v1(pointer, &base, &bytes, &device, nullptr) != 0);
    REQUIRE(base == nullptr && bytes == 0 && device == -1);

    int host = 0;
    REQUIRE(g_allocation_query_v1(&host, &base, &bytes, &device, &current) != 0);
    REQUIRE(base == nullptr && bytes == 0 && device == -1 && current == -1);
    // Expected failed HIP pointer lookup can leave a last-error slot; consume it
    // deliberately between negative probes, never hide a positive-probe error.
    static_cast<void>(hipGetLastError());

    int count = 0;
    REQUIRE(hipGetDeviceCount(&count) == hipSuccess);
    if (count > 1) {
        REQUIRE(hipSetDevice(1) == hipSuccess);
        REQUIRE(g_allocation_query_v1(pointer, &base, &bytes, &device, &current) != 0);
        REQUIRE(base == nullptr && bytes == 0 && device == -1 && current == -1);
        static_cast<void>(hipGetLastError());
        REQUIRE(hipSetDevice(0) == hipSuccess);
    }
    REQUIRE(g_free(pointer) == 0);
    // Check non-device allocations one at a time; never allocate model weights.
    void * pinned = nullptr;
    REQUIRE(hipHostMalloc(&pinned, 4097) == hipSuccess);
    REQUIRE(g_allocation_query_v1(pinned, &base, &bytes, &device, &current) != 0);
    REQUIRE(base == nullptr && bytes == 0 && device == -1 && current == -1);
    static_cast<void>(hipGetLastError());
    REQUIRE(hipHostFree(pinned) == hipSuccess);
    void * managed = nullptr;
    REQUIRE(hipMallocManaged(&managed, 4097) == hipSuccess);
    REQUIRE(g_allocation_query_v1(managed, &base, &bytes, &device, &current) != 0);
    REQUIRE(base == nullptr && bytes == 0 && device == -1 && current == -1);
    static_cast<void>(hipGetLastError());
    REQUIRE(hipFree(managed) == hipSuccess);
    std::printf("allocation-query-v1: actual HIP range=%zu bytes device=0; no M3 admission\n", extent);
    return 0;
}
