#include "../../../src/runtime/cooperative_stream.hpp"

#include <cstdio>
#include <cstring>

#define HIP(call)                                                               \
    do {                                                                        \
        auto status = (call);                                                   \
        if (status != hipSuccess) {                                             \
            std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(status)); \
            return 1;                                                           \
        }                                                                       \
    } while (0)

__global__ void pulse(unsigned * count) {
    if (threadIdx.x == 0) {
        atomicAdd(count, 1u);
    }
}

int main(int argc, char ** argv) {
    const bool legacy = argc == 2 && std::strcmp(argv[1], "--legacy") == 0;
    unsigned * count  = nullptr;
    HIP(hipMalloc(&count, sizeof(unsigned)));
    HIP(hipMemset(count, 0, sizeof(unsigned)));
    hipStream_t streams[8]{};
    for (auto & stream : streams) {
        HIP(hipStreamCreate(&stream));
        pulse<<<1, 1, 0, stream>>>(count);
    }
    HIP(hipDeviceSynchronize());
    hipStream_t cooperative = nullptr;
    HIP(legacy ? hipStreamCreate(&cooperative) : gungnir::create_cooperative_stream(&cooperative));
    uint32_t default_mask[4]{}, actual_mask[4]{};
    HIP(hipExtStreamGetCUMask(nullptr, 4, default_mask));
    HIP(hipExtStreamGetCUMask(cooperative, 4, actual_mask));
    std::printf("default mask=%08x,%08x,%08x,%08x actual mask=%08x,%08x,%08x,%08x\n", default_mask[0], default_mask[1],
                default_mask[2], default_mask[3], actual_mask[0], actual_mask[1], actual_mask[2], actual_mask[3]);
    if (std::memcmp(default_mask, actual_mask, sizeof(default_mask))) {
        return 2;
    }
    void * args[] = { &count };
    for (int i = 0; i < 5000; ++i) {
        HIP(hipLaunchCooperativeKernel(reinterpret_cast<const void *>(pulse), dim3(1), dim3(64), args, 0, cooperative));
        pulse<<<1, 1, 0, streams[i % 8]>>>(count);
        HIP(hipDeviceSynchronize());
    }
    unsigned actual = 0;
    HIP(hipMemcpy(&actual, count, sizeof(actual), hipMemcpyDeviceToHost));
    HIP(hipStreamDestroy(cooperative));
    for (auto stream : streams) {
        HIP(hipStreamDestroy(stream));
    }
    HIP(hipFree(count));
    std::printf("legacy=%d count=%u expected=10008\n", legacy, actual);
    return actual == 10008 ? 0 : 1;
}
