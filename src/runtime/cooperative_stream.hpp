#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

namespace gungnir {
// ROCclr's dynamic queue pool can release a normal stream's hardware queue
// before its cooperative-launch fence reacquires it. A full-device CU mask
// gives this stream a dedicated queue without restricting the available CUs.
// The caller owns the returned stream and destroys it after its borrowers.
inline hipError_t create_cooperative_stream(hipStream_t * stream) {
    int  gpu    = 0;
    auto status = hipGetDevice(&gpu);
    if (status != hipSuccess) {
        return status;
    }
    hipDeviceProp_t properties{};
    status = hipGetDeviceProperties(&properties, gpu);
    if (status != hipSuccess) {
        return status;
    }
    if (properties.multiProcessorCount <= 0) {
        return hipErrorInvalidDevice;
    }
    const unsigned        units = properties.multiProcessorCount;
    std::vector<uint32_t> mask((units + 31) / 32, UINT32_MAX);
    if (units % 32) {
        mask.back() = (uint32_t(1) << (units % 32)) - 1;
    }
    return hipExtStreamCreateWithCUMask(stream, mask.size(), mask.data());
}
}  // namespace gungnir
