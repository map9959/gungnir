// Bounded layout experiment: Q8 M3 lane partition, dot order and XOR tree.
// No integration with the default loader or cooperative decode kernel.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {
__device__ unsigned load4(const void * p) {
    unsigned v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

__global__ void quantize(const float * x, signed char * q, float * d, int groups) {
    int lane = threadIdx.x % 32, g = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (g >= groups) {
        return;
    }
    float v = x[g * 32 + lane], mx = fabsf(v);
    for (int delta = 16; delta; delta /= 2) {
        mx = fmaxf(mx, __shfl_xor(mx, delta, 32));
    }
    float scale      = mx / 127.f;
    q[g * 32 + lane] = mx == 0 ? 0 : static_cast<signed char>(roundf(v / scale));
    if (!lane) {
        d[g] = __half2float(__float2half_rn(scale));
    }
}

template <bool Packed>
__global__ __launch_bounds__(128) void matvec(const unsigned char * w,
                                              const signed char *   x,
                                              const float *         dx,
                                              float *               y,
                                              int                   rows,
                                              int                   groups) {
    int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) {
        return;
    }
    float acc = 0;
#pragma unroll 2
    for (int block = lane / 4; block < groups; block += 8) {
        size_t       index = size_t(row) * groups + block;
        const auto * codes = w + (Packed ? index * 32 : index * 34 + 2);
        const auto * scale = w + (Packed ? size_t(rows) * groups * 32 + index * 2 : index * 34);
        int          prod  = 0;
        for (int j = 0; j < 2; ++j) {
            int start = 8 * (lane % 4) + 4 * j;
            prod =
                __builtin_amdgcn_sudot4(true, load4(codes + start), true, load4(x + block * 32 + start), prod, false);
        }
        float dw = __half2float(__ushort_as_half(unsigned(scale[0]) | (unsigned(scale[1]) << 8)));
        acc += (dw * dx[block]) * float(prod);
    }
    for (int delta = 16; delta; delta /= 2) {
        acc += __shfl_xor(acc, delta, 32);
    }
    if (!lane) {
        y[row] = acc;
    }
}
}  // namespace

extern "C" int repacked_q8_run(int           packed,
                               const void *  w,
                               const float * x,
                               signed char * q,
                               float *       d,
                               float *       y,
                               int           rows,
                               int           cols,
                               hipStream_t   stream) {
    if ((packed != 0 && packed != 1) || !w || !x || !q || !d || !y || rows <= 0 || rows > 1000000 || cols <= 0 ||
        cols % 32 || cols > 65536) {
        return int(hipErrorInvalidValue);
    }
    int groups = cols / 32;
    quantize<<<(groups + 3) / 4, 128, 0, stream>>>(x, q, d, groups);
    if (packed) {
        matvec<true><<<(rows + 3) / 4, 128, 0, stream>>>(static_cast<const unsigned char *>(w), q, d, y, rows, groups);
    } else {
        matvec<false><<<(rows + 3) / 4, 128, 0, stream>>>(static_cast<const unsigned char *>(w), q, d, y, rows, groups);
    }
    return int(hipGetLastError());
}
