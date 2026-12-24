#pragma once
#include "qwen4_kernels.hpp"

namespace gungnir::qwen4 {
// Each lane keeps 16 activation bytes per consumer for the entire stripe.
// Q5_K splits K between half-waves; Q6_K walks two blocks in order.
template <int Type, int N, int Rows>
__device__ __forceinline__ void stream_rows(Matrix                 w,
                                            const int8_t *         q,
                                            const float *          d,
                                            float *                out,
                                            const m4::UnionEntry & e,
                                            int                    first) {
    using F              = m4::device::Format<Type>;
    constexpr int blocks = F::lanes / 16;
    const int     lane = threadIdx.x % 32, sub = lane % F::lanes;
    const auto *  base = static_cast<const unsigned char *>(w.data) + size_t(e.id) * w.expert_stride;

    struct Input {
        unsigned lo, hi;
        int      sum;
        float    scale;
    };

    Input x[blocks][2][N];
#pragma unroll
    for (int b = 0; b < blocks; ++b) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int g = Type == 14 ? 4 * (sub / 16) + (sub % 16) / 8 + 2 * p : 2 * (sub / 4) + p;
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const int    group = e.slot[t] * 16 + (lane / F::lanes + b) * 8 + g;
                const auto * words = reinterpret_cast<const unsigned *>(q + group * 32);
                auto &       a     = x[b][p][t];
                a.scale            = d[group];
                a.lo               = words[sub % (Type == 14 ? 8 : 4)];
                if constexpr (Type == 13) {
                    a.hi  = words[sub % 4 + 4];
                    a.sum = __builtin_amdgcn_sudot4(false, 0x01010101, true, a.lo, 0, false);
                    a.sum = __builtin_amdgcn_sudot4(false, 0x01010101, true, a.hi, a.sum, false);
                }
            }
        }
    }
#pragma unroll 1
    for (int r = 0; r < Rows; ++r) {
        const int row = first + 4 * r;
        float     acc[N]{};
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            const m4::device::Fragment<Type> f(base + (2 * row + lane / F::lanes + b) * F::bytes, sub);
            float                            sd[N]{}, sm[N]{};
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int g = Type == 14 ? 4 * (sub / 16) + (sub % 16) / 8 + 2 * p : 2 * (sub / 4) + p;
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    const auto & a = x[b][p][t];
                    if constexpr (Type == 14) {
                        int dot = __builtin_amdgcn_sudot4(true, f.packed(g, sub), true, a.lo, 0, false);
                        sd[t] += a.scale * float(dot * f.sc(g, sub));
                    } else {
                        int dot = __builtin_amdgcn_sudot4(false, f.packed(g, 0), true, a.lo, 0, false);
                        dot     = __builtin_amdgcn_sudot4(false, f.packed(g, 1), true, a.hi, dot, false);
                        sd[t] += a.scale * float(dot * f.sc(g));
                        sm[t] += a.scale * float(a.sum * f.mn(g));
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if constexpr (Type == 14) {
                    acc[t] += f.scale(208) * sd[t];
                } else {
                    acc[t] += f.scale(0) * sd[t] - f.scale(2) * sm[t];
                }
            }
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            for (int delta = 16; delta; delta /= 2) {
                acc[t] += __shfl_xor(acc[t], delta, 32);
            }
            if (!lane) {
                out[e.slot[t] * kDim + row] = acc[t];
            }
        }
    }
}

template <int Type>
__global__ __launch_bounds__(128) void stream_down(Matrix               w,
                                                   const int8_t *       q,
                                                   const float *        d,
                                                   float *              out,
                                                   const ExpertGroups * groups) {
    static_assert(Type == 13 || Type == 14);
    constexpr int Rows = kDownStripe / 4;
    if (int(blockIdx.y) >= groups->count) {
        return;
    }
    const auto e     = groups->entries[blockIdx.y];
    const int  first = blockIdx.x * (4 * Rows) + threadIdx.x / 32;
    switch (__popc(e.token_mask)) {
        case 1:
            stream_rows<Type, 1, Rows>(w, q, d, out, e, first);
            break;
        case 2:
            stream_rows<Type, 2, Rows>(w, q, d, out, e, first);
            break;
        case 3:
            stream_rows<Type, 3, Rows>(w, q, d, out, e, first);
            break;
        case 4:
            stream_rows<Type, 4, Rows>(w, q, d, out, e, first);
            break;
    }
}
}  // namespace gungnir::qwen4
