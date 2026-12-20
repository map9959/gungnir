#include "backend.hpp"

#include <hip/hip_fp16.h>

#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gungnir {
namespace {
void checked() {
    const auto error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(error));
    }
}

size_t product(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b) {
        throw std::invalid_argument("HIP Q8_1 size overflow");
    }
    return a * b;
}

__device__ float half_at(const unsigned char * p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
}

__global__ __launch_bounds__(128) void quantize_kernel(const float * x,
                                                       int8_t *      q,
                                                       float *       d,
                                                       float *       s,
                                                       size_t        groups) {
    const int    lane  = threadIdx.x % 32;
    const size_t group = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (group >= groups) {
        return;
    }
    const float value   = x[group * 32 + lane];
    float       maximum = fabsf(value), total = value;
    // Match ggml-cuda/quantize.cu, including the floating-point reduction tree.
    for (int delta = 16; delta; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor(maximum, delta, 32));
        total += __shfl_xor(total, delta, 32);
    }
    const float scale    = maximum / 127.f;
    q[group * 32 + lane] = maximum == 0.f ? 0 : int8_t(roundf(value / scale));
    if (!lane) {
        d[group] = __half2float(__float2half_rn(scale));
        s[group] = __half2float(__float2half_rn(total));
    }
}

template <int Type>
__global__ __launch_bounds__(128) void matvec_kernel(Matrix         w,
                                                     size_t         pitch,
                                                     const int8_t * x,
                                                     const float *  scale,
                                                     const float *  sum,
                                                     float *        y,
                                                     const int *    selected,
                                                     bool           separate) {
    (void) sum;
    const int lane = threadIdx.x % 32;
    const int row  = blockIdx.x * 4 + threadIdx.x / 32;
    const int slot = blockIdx.y;
    if (row >= w.rows) {
        return;
    }
    const int expert = selected ? selected[slot] : 0;
    if (expert < 0 || expert >= w.experts) {
        if (!lane) {
            y[size_t(slot) * w.rows + row] = NAN;
        }
        return;
    }
    const auto weights =
        static_cast<const unsigned char *>(w.data) + size_t(expert) * w.expert_stride + size_t(row) * pitch;
    const size_t  base            = separate ? size_t(slot) * (w.cols / 32) : 0;
    float         acc             = 0;
    // Arithmetic/partition derived from llama.cpp (MIT), ggml-cuda/mmvq.cu
    // and vecdotq.cuh: RDNA3.5 T=1 uses nwarps=1, VDR=2/2/2/1,
    // QI=8/32/32/32 for Q8_0/Q4_K/Q5_K/Q6_K. Each row is independent,
    // so packing four row-warps into this launch does not change its tree.
    constexpr int bytes           = Type == 8 ? 34 : Type == 12 ? 144 : Type == 13 ? 176 : 210;
    constexpr int lanes_per_block = Type == 8 ? 4 : Type == 14 ? 32 : 16;
    constexpr int block_size      = Type == 8 ? 32 : 256;
    const int     sub             = lane % lanes_per_block;
    for (int block = lane / lanes_per_block; block < w.cols / block_size; block += 32 / lanes_per_block) {
        const auto p     = weights + size_t(block) * bytes;
        float      sum_d = 0.f, sum_m = 0.f;
#pragma unroll
        for (int plane = 0; plane < (Type == 8 ? 1 : 2); ++plane) {
            const int  g          = Type == 8  ? 0 :
                                    Type == 14 ? 4 * (sub / 16) + (sub % 16) / 8 + 2 * plane :
                                                 2 * (sub / 4) + plane;
            const int  group      = block * (block_size / 32) + g;
            const auto activation = x + (base + group) * 32;
            int        dot = 0, integer_sum = 0;
#pragma unroll
            for (int j = 0; j < (Type == 14 ? 1 : 2); ++j) {
                const int start    = Type == 8 ? 8 * sub + 4 * j : Type == 14 ? 4 * (sub % 8) : 4 * (sub % 4) + 16 * j;
                unsigned  packed_w = 0, packed_x = 0;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int k = start + b;
                    int       q;
                    if constexpr (Type == 8) {
                        q = int(int8_t(p[2 + k]));
                    } else if constexpr (Type == 14) {
                        // Each 128-value half: four 32-value planes in ql/qh.
                        const int      plane = g % 4;
                        const unsigned lo    = p[(g / 4) * 64 + (plane % 2) * 32 + k];
                        const unsigned hi    = p[128 + (g / 4) * 32 + k];
                        q = int(((lo >> (4 * (plane / 2))) & 15) | (((hi >> (2 * plane)) & 3) << 4)) - 32;
                    } else {
                        q = (p[(Type == 12 ? 16 : 48) + (g / 2) * 32 + k] >> (4 * (g % 2))) & 15;
                        if constexpr (Type == 13) {
                            q |= ((p[16 + k] >> g) & 1) << 4;
                        }
                    }
                    packed_w |= unsigned(static_cast<unsigned char>(q)) << (8 * b);
                    packed_x |= unsigned(static_cast<unsigned char>(activation[k])) << (8 * b);
                    if constexpr (Type == 12 || Type == 13) {
                        integer_sum += int(activation[k]);
                    }
                }
                // gfx1151 supports independently signed operands, including signed/signed.
                dot = __builtin_amdgcn_sudot4(Type == 8 || Type == 14, packed_w, true, packed_x, dot, false);
            }
            const float dx = scale[base + group];
            if constexpr (Type == 8) {
                // vecdotq.cuh instantiates Q8_0 with float, not a half product.
                acc += (half_at(p) * dx) * float(dot);
            } else if constexpr (Type == 14) {
                // Match reference integer dot*scale before FP32 activation scaling.
                const int sc = int(int8_t(p[192 + 2 * g + (sub % 8) / 4]));
                sum_d += dx * float(dot * sc);
            } else {
                const auto s  = p + 4;
                const int  sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
                const int  mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
                // K-quant MMVQ reconstructs the integer sum instead of consuming ds.y.
                sum_d += dx * float(dot * sc);
                sum_m += dx * float(integer_sum * mn);
            }
        }
        if constexpr (Type == 14) {
            acc += half_at(p + 208) * sum_d;
        } else if constexpr (Type == 12 || Type == 13) {
            acc += half_at(p) * sum_d - half_at(p + 2) * sum_m;
        }
    }
    for (int delta = 16; delta; delta /= 2) {
        acc += __shfl_xor(acc, delta, 32);
    }
    if (!lane) {
        y[size_t(slot) * w.rows + row] = acc;
    }
}
}  // namespace

void quantize_q8_1_hip(const float * x,
                       int8_t *      quant,
                       float *       scale,
                       float *       sum,
                       int           cols,
                       int           rows,
                       hipStream_t   stream) {
    if (!x || !quant || !scale || !sum || cols <= 0 || cols % 32 || rows <= 0) {
        throw std::invalid_argument("invalid HIP Q8_1 quantization arguments");
    }
    const size_t elements = product(size_t(cols), size_t(rows));
    (void) product(elements, sizeof(float));
    const size_t groups = elements / 32;
    if ((groups + 3) / 4 > INT_MAX) {
        throw std::invalid_argument("HIP Q8_1 quantization grid too large");
    }
    quantize_kernel<<<(groups + 3) / 4, 128, 0, stream>>>(x, quant, scale, sum, groups);
    checked();
}

void matvec_q8_1_hip(Matrix         w,
                     const int8_t * x,
                     const float *  scale,
                     const float *  sum,
                     float *        y,
                     const int *    selected,
                     int            count,
                     bool           separate,
                     hipStream_t    stream) {
    if ((w.type != 8 && w.type != 12 && w.type != 13 && w.type != 14) || !w.data || !x || !scale || !sum || !y ||
        w.cols <= 0 || w.cols % (w.type == 8 ? 32 : 256) || w.rows <= 0 || w.rows > INT_MAX - 3 || w.experts <= 0 ||
        count <= 0 || count > 65535 || count > w.experts || (!selected && (count != 1 || w.experts != 1))) {
        throw std::invalid_argument("invalid HIP Q8_1 matvec arguments");
    }
    const size_t pitch        = product(size_t(w.cols / (w.type == 8 ? 32 : 256)), w.type == 8  ? 34 :
                                                                                   w.type == 12 ? 144 :
                                                                                   w.type == 13 ? 176 :
                                                                                                  210);
    const size_t matrix_bytes = product(pitch, size_t(w.rows));
    if (w.expert_stride == 0 && w.experts == 1) {
        w.expert_stride = matrix_bytes;
    }
    if (w.expert_stride < matrix_bytes) {
        throw std::invalid_argument("invalid HIP Q8_1 expert stride");
    }
    (void) product(w.expert_stride, size_t(w.experts));
    (void) product(product(size_t(w.rows), size_t(count)), sizeof(float));
    (void) product(product(size_t(w.cols), size_t(separate ? count : 1)), sizeof(float));
    const dim3 grid((w.rows + 3) / 4, count);
    switch (w.type) {
        case 8:
            matvec_kernel<8><<<grid, 128, 0, stream>>>(w, pitch, x, scale, sum, y, selected, separate);
            break;
        case 12:
            matvec_kernel<12><<<grid, 128, 0, stream>>>(w, pitch, x, scale, sum, y, selected, separate);
            break;
        case 13:
            matvec_kernel<13><<<grid, 128, 0, stream>>>(w, pitch, x, scale, sum, y, selected, separate);
            break;
        case 14:
            matvec_kernel<14><<<grid, 128, 0, stream>>>(w, pitch, x, scale, sum, y, selected, separate);
            break;
    }
    checked();
}
}  // namespace gungnir
