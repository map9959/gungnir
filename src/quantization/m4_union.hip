// Candidate-only local compact owner. -Bsymbolic binds each caller to this
// definition instead of the first same-SONAME control dependency in the process.
#include "m4_union_kernel.hpp"

#include <climits>
#include <stdexcept>

#ifndef GUNGNIR_M4_PARALLEL_UNION
#    error "m4_union.hip must only be compiled for the parallel-union candidate"
#endif

namespace gungnir::m4 {
void compact(const int * ids, const Control * c, int experts, ExpertUnion * u, hipStream_t stream) {
    if (!ids || !c || !u || experts < 8) {
        throw std::invalid_argument("invalid M4 union arguments");
    }
    union_detail::compact_kernel<<<1, 32, 0, stream>>>(ids, c, experts, u);
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(status));
    }
}
}  // namespace gungnir::m4

// Same symbol name in each actual owner; the operator helper uses dladdr on the
// compact pointer, then a checked RTLD_NOLOAD handle for exactly that owner.
extern "C" int g_m4_compact_resources(gungnir::m4::CompactResources * out) {
    if (!out) {
        return -1;
    }
    hipFuncAttributes attributes{};
    if (hipFuncGetAttributes(&attributes, reinterpret_cast<const void *>(gungnir::m4::union_detail::compact_kernel)) !=
            hipSuccess ||
        attributes.sharedSizeBytes > INT_MAX || attributes.localSizeBytes > INT_MAX) {
        return -1;
    }
    *out = { attributes.numRegs, int(attributes.sharedSizeBytes), int(attributes.localSizeBytes),
             attributes.maxThreadsPerBlock };
    return 0;
}
