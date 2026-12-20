// Isolated M4 T4 WMMA arithmetic, changing only compressed weight addresses.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));

__global__ __launch_bounds__(128) void quantize(const float * x, signed char * q, float * d, int groups) {
    const int lane = threadIdx.x % 32;
    for (int group = blockIdx.x * 4 + threadIdx.x / 32; group < groups; group += gridDim.x * 4) {
        const float value   = x[group * 32 + lane];
        float       maximum = fabsf(value), total = value;
        for (int delta = 16; delta; delta /= 2) {
            maximum = fmaxf(maximum, __shfl_xor(maximum, delta, 32));
            total += __shfl_xor(total, delta, 32);
        }
        const float scale    = maximum / 127.f;
        q[group * 32 + lane] = maximum == 0.f ? 0 : int8_t(roundf(value / scale));
        if (!lane) {
            d[group]          = __half2float(__float2half_rn(scale));
            d[groups + group] = __half2float(__float2half_rn(total));
        }
    }
}

template <bool Packed>
__global__ __launch_bounds__(256) void project(const unsigned char * w,
                                               const signed char *   x,
                                               const float *         dx,
                                               float *               y,
                                               int                   rows,
                                               int                   groups) {
    const int        lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int        tile = blockIdx.x * 16, row = tile + lane % 16;
    const int        width = min(16, rows - tile);
    __shared__ float partial[8][16][16];
    float            acc[8] = {};
    for (int g = wave; g < groups; g += 8) {
        I4       loaded = {};
        unsigned dh     = 0;
        if (row < rows) {
            const auto * p =
                w + (Packed ? size_t(tile) * groups * 34 + g * width * 34 : (size_t(row) * groups + g) * 34);
            if (lane < 16) {
                const auto * s = p + (Packed ? width * 32 + lane * 2 : 0);
                dh             = unsigned(s[0]) | (unsigned(s[1]) << 8);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int    word = (lane / 16) * 4 + j;
                const auto * a    = p + (Packed ? (word * width + lane % 16) * 4 : 2 + word * 4);
                int          value;
                __builtin_memcpy(&value, a, 4);
                loaded[j] = value;
            }
        }
        const float  dw  = __half2float(__ushort_as_half(__shfl(dh, lane % 16, 32)));
        const int    col = lane % 16, t = col / 4, h = col % 4;
        const auto * xp = reinterpret_cast<const int *>(x + (t * groups + g) * 32 + h * 8);
        const int    q0 = xp[0], q1 = xp[1];
        I8           dot = {};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            I4 a = {}, b = {};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = __shfl(loaded[j], lane % 16 + half * 16, 32);
                b[j] = (h / 2 == half && j / 2 == h % 2) ? (j % 2 ? q1 : q0) : 0;
            }
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, dot, false);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = 2 * i + lane / 16;
            acc[i] += (dw * dx[(c / 4) * groups + g]) * float(dot[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        partial[wave][lane % 16][2 * i + lane / 16] = acc[i];
    }
    __syncthreads();
    for (int output = wave; output < 64; output += 8) {
        const int r = output / 4, t = output % 4;
        float     v = partial[lane / 4][r][t * 4 + lane % 4];
        for (int delta = 16; delta; delta /= 2) {
            v += __shfl_xor(v, delta, 32);
        }
        if (!lane && tile + r < rows) {
            y[size_t(t) * rows + tile + r] = v;
        }
    }
}
}  // namespace

extern "C" int repacked_wmma_run(int           packed,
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
    quantize<<<160, 128, 0, stream>>>(x, q, d, 4 * (cols / 32));
    if (packed) {
        project<true>
            <<<(rows + 15) / 16, 256, 0, stream>>>(static_cast<const unsigned char *>(w), q, d, y, rows, cols / 32);
    } else {
        project<false>
            <<<(rows + 15) / 16, 256, 0, stream>>>(static_cast<const unsigned char *>(w), q, d, y, rows, cols / 32);
    }
    return int(hipGetLastError());
}
