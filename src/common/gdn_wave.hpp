#pragma once

#include <hip/hip_runtime.h>

namespace gungnir {

// Preserve the FP32 recurrence's XOR tree (16, 8, 4, 2, 1) in both
// prefill and decode without routing the sums through LDS permutations.
__device__ __forceinline__ float gdn_wave_sum(float x) {
    x += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(x), 0x76543210, 0xfedcba98, false, false));
    x += __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(x), 0xfedcba98, 0x76543210, false, false));
    x += __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(x), 0x32107654, 0xba98fedc, false, false));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 15, 15, false));
    return x + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 15, 15, false));
}

}  // namespace gungnir
