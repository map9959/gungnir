#pragma once

#include "m4_quant.hpp"

// Fused paired routed expert gate/up + SiLU (native Q4_K/Q5_K, wave32 logical groups).
namespace gungnir::fusion {
template <int Type, int Consumers>
__device__ __forceinline__ void row(Matrix                 gate,
                                    Matrix                 up,
                                    const int8_t *         x,
                                    const float *          scale,
                                    float *                out,
                                    int                    tokens,
                                    const m4::UnionEntry & entry,
                                    int                    r) {
    using F           = m4::device::Format<Type>;
    const int    lane = threadIdx.x % 32, sub = lane % 16;
    const size_t pitch = 8 * F::bytes;
    const auto * gw = static_cast<const unsigned char *>(gate.data) + size_t(entry.id) * gate.expert_stride + r * pitch;
    const auto * uw = static_cast<const unsigned char *>(up.data) + size_t(entry.id) * up.expert_stride + r * pitch;
    float        ga[Consumers] = {}, ua[Consumers] = {};
    for (int block = lane / 16; block < 8; block += 2) {
        const m4::device::Fragment<Type> g(gw + block * F::bytes, sub), u(uw + block * F::bytes, sub);
        float                            gd[Consumers] = {}, gm[Consumers] = {}, ud[Consumers] = {}, um[Consumers] = {};
#pragma unroll
        for (int plane = 0; plane < 2; ++plane) {
            const int group_in_block = 2 * (sub / 4) + plane;
            const int gs = g.sc(group_in_block), gn = g.mn(group_in_block);
            const int us = u.sc(group_in_block), un = u.mn(group_in_block);
            unsigned  gp[2], upack[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                gp[j]    = g.packed(group_in_block, j);
                upack[j] = u.packed(group_in_block, j);
            }
#pragma unroll
            for (int t = 0; t < Consumers; ++t) {
                if (t < tokens && (entry.token_mask & (1u << t))) {
                    const size_t group = t * 64 + block * 8 + group_in_block;
                    int          dg = 0, du = 0, sum = 0;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const unsigned xv =
                            *reinterpret_cast<const unsigned *>(x + group * 32 + 4 * (sub % 4) + 16 * j);
                        dg  = __builtin_amdgcn_sudot4(false, gp[j], true, xv, dg, false);
                        du  = __builtin_amdgcn_sudot4(false, upack[j], true, xv, du, false);
                        sum = __builtin_amdgcn_sudot4(false, 0x01010101, true, xv, sum, false);
                    }
                    const float dx = scale[group];
                    gd[t] += dx * float(dg * gs);
                    gm[t] += dx * float(sum * gn);
                    ud[t] += dx * float(du * us);
                    um[t] += dx * float(sum * un);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Consumers; ++t) {
            if (t < tokens && (entry.token_mask & (1u << t))) {
                ga[t] += g.scale(0) * gd[t] - g.scale(2) * gm[t];
                ua[t] += u.scale(0) * ud[t] - u.scale(2) * um[t];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Consumers; ++t) {
        if (t < tokens && (entry.token_mask & (1u << t))) {
            for (int delta = 16; delta; delta /= 2) {
                ga[t] += __shfl_xor(ga[t], delta, 32);
                ua[t] += __shfl_xor(ua[t], delta, 32);
            }
            if (!lane) {
                out[(t * 8 + entry.slot[t]) * 512 + r] = (ga[t] / (1.0f + expf(-ga[t]))) * ua[t];
            }
        }
    }
}

template <int Type>
__global__ __launch_bounds__(128) void paired(Matrix                  gate,
                                              Matrix                  up,
                                              const int8_t *          x,
                                              const float *           scale,
                                              float *                 out,
                                              const m4::Control *     c,
                                              const m4::ExpertUnion * map) {
    const int tokens = m4::device::ready(c);
    if (!tokens || map->error) {
        return;
    }
    for (int task = blockIdx.x * 4 + threadIdx.x / 32; task < map->count * 512; task += gridDim.x * 4) {
        const auto & entry = map->entries[task / 512];
        if (entry.token_mask && !(entry.token_mask & (entry.token_mask - 1))) {
            const int      t   = __ffs(entry.token_mask) - 1;
            m4::UnionEntry one = entry;
            one.token_mask     = 1;
            one.slot[0]        = entry.slot[t];
            row<Type, 1>(gate, up, x + t * 2048, scale + t * 64, out + t * 4096, 1, one, task % 512);
        } else {
            row<Type, 4>(gate, up, x, scale, out, tokens, entry, task % 512);
        }
    }
}

inline void launch(Matrix                  gate,
                   Matrix                  up,
                   const int8_t *          x,
                   const float *           scale,
                   float *                 out,
                   const m4::Control *     c,
                   const m4::ExpertUnion * map,
                   hipStream_t             stream = nullptr) {
    if (gate.type == 12) {
        paired<12><<<320, 128, 0, stream>>>(gate, up, x, scale, out, c, map);
    } else {
        paired<13><<<320, 128, 0, stream>>>(gate, up, x, scale, out, c, map);
    }
}
}  // namespace gungnir::fusion
