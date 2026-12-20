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

__device__ float half_at(const unsigned char * p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
}

__global__ __launch_bounds__(128) void quantize_kernel(const float * x,
                                                       int8_t *      quant,
                                                       float *       scale,
                                                       float *       sum,
                                                       size_t        groups) {
    const int    lane  = threadIdx.x % 32;
    const size_t group = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (group >= groups) {
        return;
    }
    const float value   = x[group * 32 + lane];
    float       maximum = fabsf(value);
    for (int delta = 16; delta; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor(maximum, delta, 32));
    }
    const float d            = maximum / 127.0f;
    const float inv          = d != 0 ? 1.0f / d : 0.0f;
    const int   q            = int(roundf(value * inv));
    quant[group * 32 + lane] = int8_t(q);
    int total                = q;
    for (int delta = 16; delta; delta /= 2) {
        total += __shfl_down(total, delta, 32);
    }
    if (!lane) {
        scale[group] = __half2float(__float2half_rn(d));
        // Vulkan rounds d and d*sum independently: do not use the stored scale here.
        sum[group]   = __half2float(__float2half_rn(d * float(total)));
    }
}

template <int Type>
__global__ __launch_bounds__(128) void expert_kernel(Matrix         w,
                                                     size_t         pitch,
                                                     const int8_t * x,
                                                     const float *  scale,
                                                     const float *  sum,
                                                     float *        y,
                                                     const int *    selected,
                                                     bool           separate) {
    const int lane = threadIdx.x % 32;
    const int row  = blockIdx.x * 4 + threadIdx.x / 32;
    const int slot = blockIdx.y;
    if (row >= w.rows) {
        return;
    }
    const int expert = selected[slot];
    if (expert < 0 || expert >= w.experts) {
        if (!lane) {
            y[size_t(slot) * w.rows + row] = NAN;
        }
        return;
    }
    const auto weights =
        static_cast<const unsigned char *>(w.data) + size_t(expert) * w.expert_stride + size_t(row) * pitch;
    const size_t input_group = separate ? size_t(slot) * (w.cols / 32) : 0;
    float        acc         = 0;
    for (int group = lane; group < w.cols / 32; group += 32) {
        const auto p          = weights + size_t(group / 8) * (Type == 12 ? 144 : 176);
        const int  g          = group % 8;
        const auto s          = p + 4;
        const int  sc         = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
        const int  mn         = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
        const auto qs         = p + (Type == 12 ? 16 : 48) + (g / 2) * 32;
        const auto activation = x + (input_group + group) * 32;
        int        dot        = 0;
        for (int j = 0; j < 32; j += 4) {
            unsigned packed_q = 0, packed_x = 0;
            for (int b = 0; b < 4; ++b) {
                unsigned q = (qs[j + b] >> ((g & 1) * 4)) & 15;
                if constexpr (Type == 13) {
                    q |= ((p[16 + j + b] >> g) & 1) << 4;
                }
                packed_q |= q << (8 * b);
                packed_x |= unsigned(static_cast<unsigned char>(activation[j + b])) << (8 * b);
            }
            dot = __builtin_amdgcn_sudot4(false, packed_q, true, packed_x, dot, false);
        }
        const float ds = (half_at(p) * float(sc)) * scale[input_group + group];
        const float ms = (half_at(p + 2) * float(mn)) * sum[input_group + group];
        acc += ds * float(dot) - ms;
    }
    for (int delta = 16; delta; delta /= 2) {
        acc += __shfl_down(acc, delta, 32);
    }
    if (!lane) {
        y[size_t(slot) * w.rows + row] = acc;
    }
}
}  // namespace

void quantize_q8_1(const float * x,
                   int8_t *      quant,
                   float *       scale,
                   float *       sum,
                   int           cols,
                   int           rows,
                   hipStream_t   stream) {
    if (!x || !quant || !scale || !sum || cols <= 0 || cols % 256 || rows <= 0) {
        throw std::invalid_argument("invalid Q8_1 quantization arguments");
    }
    const size_t groups = size_t(cols / 32) * rows;
    if ((groups + 3) / 4 > INT_MAX) {
        throw std::invalid_argument("Q8_1 quantization grid too large");
    }
    quantize_kernel<<<(groups + 3) / 4, 128, 0, stream>>>(x, quant, scale, sum, groups);
    checked();
}

void expert_matvec_q8_1(Matrix         w,
                        const int8_t * x,
                        const float *  scale,
                        const float *  sum,
                        float *        y,
                        const int *    selected,
                        int            count,
                        bool           separate,
                        hipStream_t    stream) {
    if ((w.type != 12 && w.type != 13) || !w.data || w.cols <= 0 || w.cols % 256 || w.rows <= 0 ||
        w.rows > INT_MAX - 3 || w.experts <= 0 || !x || !scale || !sum || !y || !selected || count <= 0 ||
        count > w.experts || count > 65535) {
        throw std::invalid_argument("invalid Q8_1 expert arguments");
    }
    const size_t pitch = size_t(w.cols / 256) * (w.type == 12 ? 144 : 176);
    if (w.expert_stride < pitch * size_t(w.rows) ||
        w.expert_stride > std::numeric_limits<size_t>::max() / size_t(w.experts)) {
        throw std::invalid_argument("invalid Q8_1 expert stride");
    }
    const dim3 grid((w.rows + 3) / 4, count);
    if (w.type == 12) {
        expert_kernel<12><<<grid, 128, 0, stream>>>(w, pitch, x, scale, sum, y, selected, separate);
    } else {
        expert_kernel<13><<<grid, 128, 0, stream>>>(w, pitch, x, scale, sum, y, selected, separate);
    }
    checked();
}
}  // namespace gungnir
