#pragma once

#include "qwen4_kernels.hpp"

namespace gungnir::qwen4 {

__global__ void narrow_router(Matrix w, const uint16_t * x, float * y, int tokens) {
    using namespace prefill_fast;
    const int    lane    = threadIdx.x;
    const int    col     = blockIdx.x * 16 + (lane & 15);
    const int    row     = blockIdx.y * 16;
    const int    t       = min(row + (lane & 15), tokens - 1);
    const auto * weights = static_cast<const B16 *>(w.data) + col * (kDim / 16);
    const auto * values  = reinterpret_cast<const B16 *>(x) + t * (kDim / 16);
    F8           acc{};
#pragma unroll 4
    for (int i = 0; i < kDim / 16; ++i) {
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(values[i], weights[i], acc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = row + 2 * i + (lane >> 4);
        if (m < tokens) {
            y[m * 256 + col] = acc[i];
        }
    }
}

// Long K, few output tiles: pipeline independent reads and exchange
// each 16-element half with its peer instead of staging through LDS.
template <int Type, int K> __global__ void narrow_quant(Matrix w, const uint16_t * x, float * y, int tokens) {
    using namespace prefill_fast;
    static_assert((Type == 8 || Type == 13) && K % 256 == 0);
    constexpr int stride  = Type == 8 ? (K / 32) * 34 : (K / 256) * 176;
    const int     lane    = threadIdx.x;
    const int     col     = blockIdx.x * 16 + (lane & 15);
    const int     row     = blockIdx.y * 16;
    const int     t       = row + (lane & 15);
    const auto *  weights = static_cast<const unsigned char *>(w.data) + size_t(min(col, w.rows - 1)) * stride;
    const auto *  values  = reinterpret_cast<const B16 *>(x + size_t(t < tokens ? t : 0) * K);
    F8            acc{};
    auto          consume = [&](const U32x8 & own, int group) __attribute__((always_inline)) {
        U32x8 lo, hi;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto other = __shfl_xor(own.v[i], 16);
            lo.v[i]          = lane < 16 ? own.v[i] : other;
            hi.v[i]          = lane < 16 ? other : own.v[i];
        }
        const auto * v = values + group * 2;
        acc            = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v[0], __builtin_bit_cast(B16, lo), acc);
        acc            = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v[1], __builtin_bit_cast(B16, hi), acc);
    };
    if constexpr (Type == 8) {
#pragma unroll 4
        for (int g = 0; g < K / 32; ++g) {
            consume(load_decode_q8_16_bf16(weights, g, lane >> 4), g);
        }
    } else {
        // The eight groups share one Q5_K header and high-bit plane.
#pragma unroll 1
        for (int sb = 0; sb < K / 256; ++sb) {
            uint4 hdr, high, pkts[4];
            load_qk_sb_reg<13>(weights, sb, lane >> 4, hdr, high, pkts);
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                consume(decode_qk16_bf16<13, false, 128>(hdr, high, pkts, g / 2, g & 1), sb * 8 + g);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = row + 2 * i + (lane >> 4);
        if (m < tokens && col < w.rows) {
            y[size_t(m) * w.rows + col] = acc[i];
        }
    }
}

// One block owns a token. Reuse the FP32 sum across all four HC streams,
// keeping the same two float4 fragments per lane as hc_combine_norm_quant.
// For a deferred pair the first call only emits normalized X. The second
// repeats the attention FMA before injecting the FFN result, saving one
// four-stream residual write at the cost of rereading the block output.
template <bool Routed = true, bool Replay = false, int Width = 32>
__global__ __launch_bounds__(1024) void routed_hc_prefill(float * __restrict__ residual,
                                                          const float * __restrict__ shared,
                                                          const float * __restrict__ inject,
                                                          const float * __restrict__ norm,
                                                          uint16_t * __restrict__ x,
                                                          int tokens,
                                                          const uint16_t * __restrict__ experts,
                                                          const float * __restrict__ weights,
                                                          float eps,
                                                          const float * __restrict__ prev        = nullptr,
                                                          const float * __restrict__ prev_inject = nullptr) {
    using prefill_fast::pack_bf16x2_rne;
    static_assert(kDim == 2048 && kHC == 4);
    const int         t = blockIdx.x, g = threadIdx.x / 256, tid = threadIdx.x % 256, wave = tid / 32, lane = tid % 32;
    __shared__ float  sums[kHC][8];
    __shared__ float4 block[512];
    float4            values[2];
    if (Routed && g == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int    c = tid + j * 256;
            const float4 r = reinterpret_cast<const float4 *>(shared)[t * 512 + c];
            float4       a{};
#pragma unroll
            for (int rank = 0; rank < 8; ++rank) {
                const int   row = t * 8 + rank;
                const uint2 u   = reinterpret_cast<const uint2 *>(experts)[row * 512 + c];
                const float w   = weights[row];
                a.x             = fmaf(__uint_as_float(u.x << 16), w, a.x);
                a.y             = fmaf(__uint_as_float(u.x & 0xffff0000u), w, a.y);
                a.z             = fmaf(__uint_as_float(u.y << 16), w, a.z);
                a.w             = fmaf(__uint_as_float(u.y & 0xffff0000u), w, a.w);
            }
            block[c] = make_float4(r.x + a.x, r.y + a.y, r.z + a.z, r.w + a.w);
        }
    }
    if constexpr (Routed) {
        __syncthreads();
    }
    const float w  = 2.f / (1.f + expf(-inject[t * kHC + g]));
    float       ss = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        auto * p = reinterpret_cast<float4 *>(residual) + (t * kHC + g) * 512 + tid + j * 256;
        float4 a = *p;
        if constexpr (Replay) {
            const float  k = 2.f / (1.f + expf(-prev_inject[t * kHC + g]));
            const float4 r = reinterpret_cast<const float4 *>(prev)[t * 512 + tid + j * 256];
            a.x            = fmaf(k, r.x, a.x);
            a.y            = fmaf(k, r.y, a.y);
            a.z            = fmaf(k, r.z, a.z);
            a.w            = fmaf(k, r.w, a.w);
        }
        const float4 b =
            Routed ? block[tid + j * 256] : reinterpret_cast<const float4 *>(shared)[t * 512 + tid + j * 256];
        a.x       = fmaf(w, b.x, a.x);
        a.y       = fmaf(w, b.y, a.y);
        a.z       = fmaf(w, b.z, a.z);
        a.w       = fmaf(w, b.w, a.w);
        values[j] = a;
        if constexpr (Routed) {
            *p = a;
        }
        ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss))));
    }
    ss = q4_wave_sum(ss);
    if (lane == 0) {
        sums[g][wave] = ss;
    }
    __syncthreads();
    if (wave == 0) {
        const float total = q4_wave_sum(lane < 8 ? sums[g][lane] : 0.f);
        if (lane == 0) {
            sums[g][0] = rsqrtf(total / float(kDim) + eps);
        }
    }
    __syncthreads();
    const float inv = sums[g][0];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int    c                                                      = g * 512 + tid + j * 256;
        const float4 w                                                      = reinterpret_cast<const float4 *>(norm)[c];
        const float4 a                                                      = values[j];
        reinterpret_cast<uint2 *>(x)[hc_packed_index<Width>(t, 4 * c, tokens) / 4] = make_uint2(
            pack_bf16x2_rne(a.x * inv * w.x, a.y * inv * w.y), pack_bf16x2_rne(a.z * inv * w.z, a.w * inv * w.w));
    }
}

// Long HC projections reuse the same weights for dozens of token tiles.
// Convert once into the unused gate buffer, in K32-major order.
template <int K, int N>
__global__ void hc_expand_q8(const unsigned char * __restrict__ w, uint16_t * __restrict__ out) {
    using namespace prefill_fast;
    static_assert(K % 32 == 0 && (K / 32 * N) % 256 == 0);
    const int    i = blockIdx.x * 256 + threadIdx.x;
    const auto * p = w + i * 34;
    uint16_t     scale;
    std::memcpy(&scale, p, 2);
    const float d   = __half2float(__ushort_as_half(scale));
    auto *      dst = reinterpret_cast<uint32_t *>(out + ((i % (K / 32)) * N + i / (K / 32)) * 32);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        dst[j] = pack_bf16x2_rne(d * float(int8_t(p[2 + j * 2])), d * float(int8_t(p[3 + j * 2])));
    }
}

// Two threads load each row. Each wave owns B/2 tokens by 32 columns;
// the last block may have partial tiles on both axes. Clamp loads to a
// valid row and discard the corresponding outputs in the epilogue.
template <int B, int K, int N, bool Packed = false, bool Expanded = false, int Width = 32>
__global__ __launch_bounds__(B * 2) void q8_projection(const unsigned char * __restrict__ w,
                                                       const uint16_t * __restrict__ x,
                                                       float * __restrict__ y,
                                                       int tokens) {
    using namespace prefill_fast;
    static_assert(B % 32 == 0 && K % 32 == 0);
    constexpr int       MT = B / 32;
    __shared__ uint16_t ws[B][40], xs[B][40];
    const int           tid = threadIdx.x, lane = tid % 32, wave = tid / 32, row = tid / 2, half = tid % 2;
    const int           m = blockIdx.y * B, n = blockIdx.x * B;
    const int           wm = (wave % 2) * (B / 2), wn = (wave / 2) * 32;
    const int           wr         = min(n + row, N - 1);
    const int           xr         = min(m + row, tokens - 1);
    F8                  acc[MT][2] = {};
    auto                compute    = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int k = 0; k < 32; k += 16) {
            B16 a[2], b[MT];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                a[j] = *reinterpret_cast<const B16 *>(&ws[wn + j * 16 + (lane % 16)][k]);
            }
#pragma unroll
            for (int i = 0; i < MT; i++) {
                b[i] = *reinterpret_cast<const B16 *>(&xs[wm + i * 16 + (lane % 16)][k]);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < MT; i++)
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[i], a[j], acc[i][j]);
                }
        }
    };
    // Issue the next Q8 and activation loads before consuming the previous
    // tile. Wait for all waves to finish reading before reusing the LDS.
#pragma unroll 1
    for (int k = 0; k < K; k += 32) {
        B16      weight;
        uint32_t q[4];
        uint16_t scale;
        if constexpr (Expanded) {
            weight = *reinterpret_cast<const B16 *>(reinterpret_cast<const uint16_t *>(w) + (k / 32 * N + wr) * 32 +
                                                    half * 16);
        } else {
            const auto * p = w + (wr * (K / 32) + k / 32) * 34;
            std::memcpy(q, p + 2 + half * 16, 16);
            std::memcpy(&scale, p, 2);
        }
        const int offset = Packed ? hc_packed_index<Width>(xr, k, tokens) : xr * K + k;
        const B16 v      = *reinterpret_cast<const B16 *>(x + offset + half * 16);
        __builtin_amdgcn_sched_barrier(0);
        if (k) {
            compute();
            __syncthreads();
        }
        *reinterpret_cast<B16 *>(&xs[row][half * 16]) = v;
        if constexpr (Expanded) {
            *reinterpret_cast<B16 *>(&ws[row][half * 16]) = weight;
        } else {
            const float d  = __half2float(__ushort_as_half(scale));
            auto *      wd = reinterpret_cast<uint32_t *>(&ws[row][half * 16]);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                uint32_t u    = q[i];
                wd[i * 2]     = pack_bf16x2_rne(d * float(int8_t(u)), d * float(int8_t(u >> 8)));
                wd[i * 2 + 1] = pack_bf16x2_rne(d * float(int8_t(u >> 16)), d * float(int8_t(u >> 24)));
            }
        }
        __syncthreads();
    }
    compute();
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int col = n + wn + 16 * j + lane % 16;
        if (col < N)
#pragma unroll
            for (int i = 0; i < MT; i++)
#pragma unroll
                for (int r = 0; r < 8; r++) {
                    const int t = m + wm + 16 * i + 2 * r + lane / 16;
                    if (t < tokens) {
                        y[t * N + col] = acc[i][j][r];
                    }
                }
    }
}

// One wave owns 16 tokens of either beta or alpha. Both operands
// arrive as K32 tiles; each half-wave reads the same WMMA fragments.
__global__ __launch_bounds__(32) void project_beta_alpha(const uint16_t * __restrict__ weights,
                                                         const uint16_t * __restrict__ x,
                                                         float * __restrict__ beta,
                                                         float * __restrict__ alpha,
                                                         int rows) {
    using namespace prefill_fast;
    const int lane = threadIdx.x, col = lane % 16, first = blockIdx.y * 16;
    const int t      = min(first + col, rows - 1);
    const int n      = blockIdx.x * 32 + col;
    F8        acc[2] = {};
#pragma unroll 2
    for (int k = 0; k < kDim; k += 32) {
        const auto * a = reinterpret_cast<const B16 *>(x + k * rows + t * 32);
        const auto * b = reinterpret_cast<const B16 *>(weights + k * 64 + n * 32);
#pragma unroll
        for (int u = 0; u < 2; u++) {
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[u], b[u], acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[u], b[32 + u], acc[1]);
        }
    }
    auto * dst = blockIdx.x ? alpha : beta;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const int row = first + 2 * e + lane / 16;
        if (row < rows) {
            dst[row * 32 + col]      = acc[0][e];
            dst[row * 32 + col + 16] = acc[1][e];
        }
    }
}

// Short HC prompts: one wave per 16 tokens, four 16-feature weight
// strips per CTA. Retain all four gates for the ordered FP32 collapse.
__global__ __launch_bounds__(128) void hc_short_prefill(Matrix           w,
                                                        const uint16_t * x,
                                                        const uint16_t * xn,
                                                        uint16_t *       out,
                                                        int              tokens) {
    using namespace prefill_fast;
    __shared__ uint16_t ws[64][40], xs[64][40];
    const int           tid = threadIdx.x, lane = tid & 31, row = tid / 2, half = tid % 2;
    const int           base = 16 * blockIdx.x, wave = tid / 32;
    const int           first    = base + (row / 16) * (kDim - 16);
    F8                  acc[kHC] = {};
#pragma unroll 1
    for (int k = 0; k < kHCLowRank; k += 32) {
        load_w_tile_rx32_bf16<8, 64>(static_cast<const unsigned char *>(w.data), kHCLowRank, kHCDim, first, k, ws);
        *reinterpret_cast<B16 *>(&xs[row][half * 16]) =
            row < tokens ? *reinterpret_cast<const B16 *>(x + row * kHCLowRank + k + half * 16) : B16{};
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 32; h += 16) {
            const B16 b = *reinterpret_cast<const B16 *>(&xs[wave * 16 + (lane & 15)][h]);
#pragma unroll
            for (int s = 0; s < kHC; s++) {
                const B16 a = *reinterpret_cast<const B16 *>(&ws[s * 16 + (lane & 15)][h]);
                acc[s]      = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a, acc[s]);
            }
        }
        __syncthreads();
    }
    const int c = base + (lane & 15);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int t = wave * 16 + 2 * i + lane / 16;
        if (t < tokens) {
            float sum = 0;
#pragma unroll
            for (int s = 0; s < kHC; s++) {
                float v = __uint_as_float(uint32_t(xn[t * kHCDim + s * kDim + c]) << 16);
                sum     = fmaf(v, 1.f / (1.f + expf(-acc[s][i])), sum);
            }
            out[t * kDim + c] = f32_to_bf16_rne(0.25f * sum);
        }
    }
}

// Project 128 tokens by 128 rows. Assign all projections for a given
// (token, channel) to one wave so the epilogue can consume FP32 accumulators
// directly. HC groups four 32-row strips; shared gate/up groups two 64-row strips.
template <int Type, bool HC, bool Packed = false, bool Full = false, bool PackedOutput = false, int Width = 32>
__global__ __launch_bounds__(256) void gated_prefill(Matrix w,
                                                     Matrix up,
                                                     const uint16_t * __restrict__ x,
                                                     const uint16_t * __restrict__ xn,
                                                     uint16_t * __restrict__ out,
                                                     int tokens) {
    using namespace prefill_fast;
    constexpr int groups   = HC ? kHC : 2;
    constexpr int width    = 128 / groups;
    constexpr int cols     = HC ? kHCLowRank : kDim;
    constexpr int channels = HC ? kDim : 512;
    constexpr int tiles    = 8 / groups;
    // Full packed HC tiles can afford a second barrier to halve LDS.
    static_assert(!Full || (Packed && HC));
    constexpr int       buffers = Full ? 1 : 2;
    __shared__ uint16_t ws[buffers][128][40], xs[buffers][128][40];
    const int           tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int           row = tid / 2, half = tid % 2, group = row / width;
    // K128 runs complete tiles first, then at most one partial tile.
    static_assert(Width == 32 || (Width == 128 && Packed && HC));
    constexpr bool      vector_gate = Width == 128 && Full;
    const int           m           = Width == 128 && !Full ? tokens / 128 * 128 : blockIdx.y * 128;
    const int           n           = blockIdx.x * width;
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
            Full || t < tokens ? *reinterpret_cast<const B16 *>(x + t * cols + k + half * 16) : B16{};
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
                    if constexpr (vector_gate) {
                        acc[i][g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[g], b[i], acc[i][g]);
                    } else {
                        acc[i][g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[i], a[g], acc[i][g]);
                    }
                }
            }
        }
    };
    load(0, 0);
    __syncthreads();
    int buf = 0;
#pragma unroll 1
    for (int k = 32; k < cols; k += 32) {
        if constexpr (!Full) {
            load(k, buf ^ 1);
        }
        __builtin_amdgcn_sched_barrier(0);
        compute(buf);
        __syncthreads();
        if constexpr (Full) {
            load(k, 0);
            __syncthreads();
        } else {
            buf ^= 1;
        }
    }
    compute(buf);
    if constexpr (vector_gate) {
        // Transposed WMMA assigns even and odd channels of the same
        // token to lanes 16 apart. Read X in contiguous 16-channel strips.
#pragma unroll
        for (int i = 0; i < tiles; ++i) {
            const int t = m + wm + 16 * i + lane % 16, c = n + wn;
            B16       u[groups];
#pragma unroll
            for (int g = 0; g < groups; ++g) {
                u[g] = *reinterpret_cast<const B16 *>(xn + hc_packed_index<Width>(t, g * kDim + c, tokens));
            }
            uint16_t r[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float y = 0;
#pragma unroll
                for (int g = 0; g < groups; ++g) {
                    const auto v = lane < 16 ? u[g][2 * j] : u[g][2 * j + 1];
                    y            = fmaf(__uint_as_float(uint32_t(v) << 16), 1.f / (1.f + expf(-acc[i][g][j])), y);
                }
                r[j] = f32_to_bf16_rne(y * .25f);
            }
            // Exchange halves so each lane stores eight adjacent channels.
            uint32_t z[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned v     = r[j] | (unsigned(r[j + 4]) << 16);
                unsigned other = __shfl_xor(v, 16);
                z[j]           = lane < 16 ? ((v & 65535) | (other << 16)) : ((v & 0xffff0000) | (other >> 16));
            }
            const int dst = PackedOutput ? hc_packed_index(t, c, tokens) : t * kDim + c;
            *reinterpret_cast<uint4 *>(out + dst + lane / 16 * 8) = make_uint4(z[0], z[1], z[2], z[3]);
        }
        return;
    }
    const int c = n + wn + (lane & 15);
#pragma unroll
    for (int i = 0; i < tiles; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = m + wm + i * 16 + 2 * j + (lane >> 4);
            if (Full || t < tokens) {
                float y = 0;
                if constexpr (HC) {
#pragma unroll
                    for (int g = 0; g < groups; ++g) {
                        int idx = Packed ? hc_packed_index<Width>(t, g * kDim + c, tokens) : t * kHCDim + g * kDim + c;
                        float v   = __uint_as_float(uint32_t(xn[idx]) << 16);
                        y         = fmaf(v, 1.f / (1.f + expf(-acc[i][g][j])), y);
                    }
                    y *= 0.25f;
                } else {
                    float gate = acc[i][0][j];
                    y          = (gate / (1.f + expf(-gate))) * acc[i][1][j];
                }
                const int dst = PackedOutput ? (c / 32 * tokens + t) * 32 + c % 32 : t * channels + c;
                out[dst]      = f32_to_bf16_rne(y);
            }
        }
    }
}

template <bool PackedOutput>
inline void expanded_hc_gate(Matrix           up,
                             const uint16_t * lo,
                             const uint16_t * xn,
                             uint16_t *       mixed,
                             int              tokens,
                             hipStream_t      stream) {
    gated_prefill<8, true, true, true, PackedOutput, 128>
        <<<dim3(kDim / 32, tokens / 128), 256, 0, stream>>>(up, {}, lo, xn, mixed, tokens);
    if (tokens % 128) {
        gated_prefill<8, true, true, false, PackedOutput, 128>
            <<<dim3(kDim / 32, 1), 256, 0, stream>>>(up, {}, lo, xn, mixed, tokens);
    }
}
}  // namespace gungnir::qwen4
