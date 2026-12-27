#pragma once
#include "qwen4_kernels.hpp"

namespace gungnir::qwen4 {
// Adjacent Q5_K planes share a pair of scale and minimum bytes.
// Decode both at once and fetch high bits at their consumer lanes.
struct DownQ5 {
    unsigned dh, lo, hi, lh, hh, scales, mins;

    __device__ DownQ5(const unsigned char * bytes, int sub) {
        using Header        = unsigned __attribute__((ext_vector_type(4), aligned(4), may_alias));
        const auto * p      = reinterpret_cast<const unsigned *>(bytes);
        const auto   h      = *reinterpret_cast<const Header *>(p);
        dh                  = h.x;
        const int      pair = sub / 4, shift = (pair % 2) * 16;
        const unsigned a = h.y >> shift, b = h.z >> shift, c = h.w >> shift;
        scales = pair < 2 ? a & 0x3f3f : (c & 0x0f0f) | ((a >> 2) & 0x3030);
        mins   = pair < 2 ? b & 0x3f3f : ((c >> 4) & 0x0f0f) | ((b >> 2) & 0x3030);
        lo     = p[12 + pair * 8 + sub % 4];
        hi     = p[16 + pair * 8 + sub % 4];
        lh     = p[4 + sub % 4] >> (pair * 2);
        hh     = p[8 + sub % 4] >> (pair * 2);
    }

    __device__ unsigned packed(int g, int j) const {
        return (((j ? hi : lo) >> (4 * (g % 2))) & 0x0f0f0f0f) | ((((j ? hh : lh) >> (g % 2)) & 0x01010101) << 4);
    }

    __device__ int sc(int g) const { return (scales >> (8 * (g % 2))) & 255; }

    __device__ int mn(int g) const { return (mins >> (8 * (g % 2))) & 255; }

    __device__ float scale(int offset) const { return __half2float(__ushort_as_half(dh >> (offset * 8))); }
};

// The Q6_K stripe's two planes per lane share one low word and one
// high word. Read those and the two signed scales at their consumer
// lanes, avoiding per-plane shuffles. Odd blocks start 2 mod 4.
struct DownQ6 {
    unsigned low, high;
    int8_t   scales[2];
    float    multiplier;

    __device__ DownQ6(const unsigned char * p, int sub) {
        low            = q4_packed_at(p + 4 * sub);
        high           = q4_packed_at(p + 128 + 4 * (sub / 16 * 8 + sub % 8));
        const auto * s = reinterpret_cast<const int8_t *>(p + 192) + sub / 16 * 8 + sub % 16 / 4;
        scales[0]      = s[0];
        scales[1]      = s[4];
        multiplier     = q4_half_at(p + 208);
    }

    __device__ unsigned packed(int g) const {
        const unsigned v = ((low >> (4 * (g / 2 % 2))) & 0x0f0f0f0f) | (((high >> (2 * (g % 4))) & 0x03030303) << 4);
        return ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
    }
};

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
            using Q5       = std::conditional_t<Rows == 8, DownQ5, m4::device::KFragment<13, true>>;
            using Fragment = std::conditional_t<Type == 14, DownQ6, Q5>;
            const Fragment f(base + (2 * row + lane / F::lanes + b) * F::bytes, sub);
            float          sd[N]{}, sm[N]{};
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int g = Type == 14 ? 4 * (sub / 16) + (sub % 16) / 8 + 2 * p : 2 * (sub / 4) + p;
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    const auto & a = x[b][p][t];
                    if constexpr (Type == 14) {
                        int dot = __builtin_amdgcn_sudot4(true, f.packed(g), true, a.lo, 0, false);
                        sd[t] += a.scale * float(dot * f.scales[p]);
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
                    acc[t] += f.multiplier * sd[t];
                } else {
                    acc[t] += f.scale(0) * sd[t] - f.scale(2) * sm[t];
                }
            }
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            if constexpr (Rows == 8) {
                acc[t] = qsa_reduce<false>(acc[t]);
            } else {
                for (int delta = 16; delta; delta /= 2) {
                    acc[t] += __shfl_xor(acc[t], delta, 32);
                }
            }
            if (!lane) {
                out[e.slot[t] * kDim + row] = acc[t];
            }
        }
    }
}

template <int Type, int Stripe = kDownStripe>
__global__ __launch_bounds__(128) void stream_down(Matrix               w,
                                                   const int8_t *       q,
                                                   const float *        d,
                                                   float *              out,
                                                   const ExpertGroups * groups) {
    static_assert(Type == 13 || Type == 14);
    constexpr int Rows = Stripe / 4;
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

template <int Type>
inline void launch_stream_down(Matrix               w,
                               const int8_t *       q,
                               const float *        d,
                               float *              out,
                               const ExpertGroups * groups,
                               int                  tokens,
                               hipStream_t          stream) {
    if (tokens == 8 || tokens == 16) {
        constexpr int stripe = 32;
        stream_down<Type, stripe><<<dim3(kDim / stripe, 8 * tokens), 128, 0, stream>>>(w, q, d, out, groups);
    } else {
        stream_down<Type><<<dim3(kDim / kDownStripe, 8 * tokens), 128, 0, stream>>>(w, q, d, out, groups);
    }
}
}  // namespace gungnir::qwen4
