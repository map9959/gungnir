// Compile separately for each PROBE value: this is a compiler/ISA probe only,
// not a fourth benchmark candidate. See README.md for commands and observations.
#include <hip/hip_runtime.h>
#ifndef PROBE
#define PROBE 0
#endif
__global__ void probe(const int* a, const int* b, int* out) {
    int i = int(blockIdx.x * blockDim.x + threadIdx.x);
#if PROBE == 0
    out[i] = __builtin_amdgcn_sdot4(a[i], b[i], out[i], false);
#elif PROBE == 1
    out[i] = int(__builtin_amdgcn_udot4(unsigned(a[i]), unsigned(b[i]), unsigned(out[i]), false));
#elif PROBE == 2
    out[i] = __builtin_amdgcn_sudot4(false, unsigned(a[i]), true, unsigned(b[i]), out[i], false);
#else
#error Unknown PROBE
#endif
}
