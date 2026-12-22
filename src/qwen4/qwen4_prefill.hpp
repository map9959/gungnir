#pragma once

#include "qwen4_kernels.hpp"

namespace gungnir::qwen4 {

// Project 128 tokens by 128 rows. Assign all projections for a given
// (token, channel) to one wave so the epilogue can consume FP32 accumulators
// directly. HC groups four 32-row strips; shared gate/up groups two 64-row strips.
template <int Type, bool HC>
__global__ __launch_bounds__(256) void gated_prefill(Matrix w,
                                                     Matrix up,
                                                     const uint16_t * __restrict__ x,
                                                     const uint16_t * __restrict__ xn,
                                                     uint16_t * __restrict__ out,
                                                     int tokens) {
    using namespace prefill_fast;
    constexpr int       groups   = HC ? kHC : 2;
    constexpr int       width    = 128 / groups;
    constexpr int       cols     = HC ? kHCLowRank : kDim;
    constexpr int       channels = HC ? kDim : 512;
    constexpr int       tiles    = 8 / groups;
    __shared__ uint16_t ws[2][128][40], xs[2][128][40];
    const int           tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int           row = tid / 2, half = tid % 2, group = row / width;
    const int           m = blockIdx.y * 128, n = blockIdx.x * width;
    const int           wm = (wave / (width / 16)) * tiles * 16, wn = (wave % (width / 16)) * 16;
    // The loader adds tid / 2. Subtract the strip offset before selecting
    // each HC stream or switching from the gate matrix to the up matrix.
    const int           first              = n + group * ((HC ? channels : 0) - width);
    const auto *        data               = static_cast<const unsigned char *>(!HC && group ? up.data : w.data);
    F8                  acc[tiles][groups] = {};
    auto                load               = [&](int k, int buf) __attribute__((always_inline)) {
        load_w_tile_rx32_bf16<Type, 128>(data, cols, groups * channels, first, k, ws[buf]);
        const int t = m + row;
        *reinterpret_cast<B16 *>(&xs[buf][row][half * 16]) =
            t < tokens ? *reinterpret_cast<const B16 *>(x + t * cols + k + half * 16) : B16{};
    };
    auto compute = [&](int buf) __attribute__((always_inline)) {
#pragma unroll
        for (int k = 0; k < 32; k += 16) {
            B16 a[groups], b[tiles];
#pragma unroll
            for (int g = 0; g < groups; ++g) {
                a[g] = *reinterpret_cast<const B16 *>(&ws[buf][g * width + wn + (lane & 15)][k]);
            }
#pragma unroll
            for (int i = 0; i < tiles; ++i) {
                b[i] = *reinterpret_cast<const B16 *>(&xs[buf][wm + 16 * i + (lane & 15)][k]);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < tiles; ++i) {
#pragma unroll
                for (int g = 0; g < groups; ++g) {
                    acc[i][g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[i], a[g], acc[i][g]);
                }
            }
        }
    };
    load(0, 0);
    __syncthreads();
    int buf = 0;
#pragma unroll 1
    for (int k = 32; k < cols; k += 32) {
        load(k, buf ^ 1);
        __builtin_amdgcn_sched_barrier(0);
        compute(buf);
        __syncthreads();
        buf ^= 1;
    }
    compute(buf);
    const int c = n + wn + (lane & 15);
#pragma unroll
    for (int i = 0; i < tiles; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = m + wm + i * 16 + 2 * j + (lane >> 4);
            if (t < tokens) {
                float y = 0;
                if constexpr (HC) {
#pragma unroll
                    for (int g = 0; g < groups; ++g) {
                        float v = __uint_as_float(uint32_t(xn[t * kHCDim + g * kDim + c]) << 16);
                        y       = fmaf(v, 1.f / (1.f + expf(-acc[i][g][j])), y);
                    }
                    y *= 0.25f;
                } else {
                    float gate = acc[i][0][j];
                    y          = (gate / (1.f + expf(-gate))) * acc[i][1][j];
                }
                out[t * channels + c] = f32_to_bf16_rne(y);
            }
        }
    }
}
}  // namespace gungnir::qwen4
