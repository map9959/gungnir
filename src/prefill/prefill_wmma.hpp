#pragma once

#include "backend.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace gungnir::prefill_fast {

using B16 = unsigned short __attribute__((ext_vector_type(16)));
using F8  = float __attribute__((ext_vector_type(8)));
using I4  = int __attribute__((ext_vector_type(4)));
using I8  = int __attribute__((ext_vector_type(8)));

inline constexpr int MaxBlockRows = 2048;
inline constexpr int MaxExperts   = 256;
inline constexpr int TopK         = 8;
inline constexpr int MaxPairs     = MaxBlockRows * TopK; // 16384
inline constexpr int MaxMoETiles  = MaxExperts + MaxPairs / 32; // <= 768

struct MoETile {
    uint16_t expert;
    uint16_t start; // offset into sorted_consumers
    uint16_t count; // 1..MoETileM
    uint16_t pad;
};

struct MoERouting {
    int     counts[MaxExperts];
    int     offsets[MaxExperts + 1];
    int     cursors[MaxExperts];
    int     sorted_consumers[MaxPairs]; // original row * 8 + slot
    int     num_tiles;
    MoETile tiles[MaxMoETiles];
};

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    const uint32_t u = __float_as_uint(x);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float fp16_at(const unsigned char * p) {
    uint16_t bits;
    std::memcpy(&bits, p, 2);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t load_u32(const unsigned char * p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ B16 load_b16_lds(const uint16_t * row_ptr) {
    B16           v;
    const uint2 * p = reinterpret_cast<const uint2 *>(row_ptr);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint2 u = p[i];
        v[4 * i + 0]  = static_cast<uint16_t>(u.x & 0xFFFFu);
        v[4 * i + 1]  = static_cast<uint16_t>(u.x >> 16);
        v[4 * i + 2]  = static_cast<uint16_t>(u.y & 0xFFFFu);
        v[4 * i + 3]  = static_cast<uint16_t>(u.y >> 16);
    }
    return v;
}

// Load 16 contiguous int8 values from an 8-byte-aligned LDS row via 2 conflict-free ds_read_b64 loads.
__device__ __forceinline__ I4 load_i4_lds(const int8_t * row_ptr) {
    const uint2 * p = reinterpret_cast<const uint2 *>(row_ptr);
    const uint2   a = p[0];
    const uint2   b = p[1];
    I4            v;
    v[0] = int(a.x);
    v[1] = int(a.y);
    v[2] = int(b.x);
    v[3] = int(b.y);
    return v;
}

// ============================================================================
// Native RDNA 3.5 INT8 WMMA Dense Q8_0 GEMM:
// Y[tokens, w.rows] = Q8_1(X)[tokens, w.cols] * Q8_0(W)[w.rows, w.cols]^T
// Tile: BN=64 x BM=64, BK=32 (1 exact Q8_0/Q8_1 block!), 4 waves (128 threads, 2x2 wave grid).
// Zero weight dequantization! Only 5.6 KiB LDS -> 4+ CTAs/CU and 2x WMMA TOPS vs BF16!
// ============================================================================
__global__ __launch_bounds__(128) void dense_q8_int8_wmma_64x64(Matrix         w,
                                                                const int8_t * x_q8,
                                                                const float *  x_scale,
                                                                float *        y,
                                                                int            tokens) {
    // Stride 40 bytes = 10 dwords -> 8-byte aligned, (r * 10) % 32 gives 16 distinct even banks (0 conflicts!).
    __shared__ int8_t w_tile[64][40];
    __shared__ int8_t x_tile[64][40];
    __shared__ float  w_sc[64];
    __shared__ float  x_sc[64];

    const int row0   = int(blockIdx.x) * 64;
    const int tok0   = int(blockIdx.y) * 64;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wave   = tid >> 5;
    const int wn     = wave & 1;  // 0..1 -> N [wn*32 .. wn*32+31]
    const int wm     = wave >> 1; // 0..1 -> M [wm*32 .. wm*32+31]
    const int groups = w.cols >> 5;

    float acc[2][2][8] = {};

    const unsigned char * w_base = static_cast<const unsigned char *>(w.data);
    // 128 threads: tid 0..63 load 64 weight blocks (32B + scale each); tid 64..127 load 64 activation blocks!
    const int r64 = tid & 63;

    for (int g = 0; g < groups; ++g) {
        if (tid < 64) {
            const int row = row0 + r64;
            uint2 *   wd  = reinterpret_cast<uint2 *>(&w_tile[r64][0]);
            if (row < w.rows) {
                const unsigned char * p = w_base + (size_t(row) * groups + g) * 34;
                w_sc[r64]               = fp16_at(p);
                uint32_t u[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    u[i] = load_u32(p + 2 + i * 4);
                }
                wd[0] = make_uint2(u[0], u[1]);
                wd[1] = make_uint2(u[2], u[3]);
                wd[2] = make_uint2(u[4], u[5]);
                wd[3] = make_uint2(u[6], u[7]);
            } else {
                w_sc[r64] = 0.0f;
                wd[0]     = make_uint2(0, 0);
                wd[1]     = make_uint2(0, 0);
                wd[2]     = make_uint2(0, 0);
                wd[3]     = make_uint2(0, 0);
            }
        } else {
            const int tok = tok0 + r64;
            uint4 *   xd  = reinterpret_cast<uint4 *>(&x_tile[r64][0]);
            if (tok < tokens) {
                x_sc[r64]      = x_scale[size_t(tok) * groups + g];
                const uint4 * xs = reinterpret_cast<const uint4 *>(x_q8 + (size_t(tok) * groups + g) * 32);
                xd[0]          = xs[0];
                xd[1]          = xs[1];
            } else {
                x_sc[r64] = 0.0f;
                xd[0]     = make_uint4(0, 0, 0, 0);
                xd[1]     = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 2 INT8 WMMA K-steps (k=0..15 and k=16..31) per 32-elem block.
        const int n_lane = lane & 15;
        I8        d00 = {}, d01 = {}, d10 = {}, d11 = {};
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            I4 a0 = load_i4_lds(&w_tile[wn * 32 + 0 + n_lane][ks]);
            I4 a1 = load_i4_lds(&w_tile[wn * 32 + 16 + n_lane][ks]);
            I4 b0 = load_i4_lds(&x_tile[wm * 32 + 0 + n_lane][ks]);
            I4 b1 = load_i4_lds(&x_tile[wm * 32 + 16 + n_lane][ks]);

            d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a0, d00, false);
            d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0, true, a1, d01, false);
            d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a0, d10, false);
            d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1, true, a1, d11, false);
        }

        const float dw0    = w_sc[wn * 32 + 0 + n_lane];
        const float dw1    = w_sc[wn * 32 + 16 + n_lane];
        const int   m_half = lane >> 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dx0 = x_sc[wm * 32 + 0 + 2 * i + m_half];
            const float dx1 = x_sc[wm * 32 + 16 + 2 * i + m_half];
            acc[0][0][i]    = fmaf(dw0 * dx0, float(d00[i]), acc[0][0][i]);
            acc[0][1][i]    = fmaf(dw1 * dx0, float(d01[i]), acc[0][1][i]);
            acc[1][0][i]    = fmaf(dw0 * dx1, float(d10[i]), acc[1][0][i]);
            acc[1][1][i]    = fmaf(dw1 * dx1, float(d11[i]), acc[1][1][i]);
        }
        __syncthreads();
    }

    const int n_lane = lane & 15;
    const int m_half = lane >> 4;
#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int out_n = row0 + wn * 32 + tn * 16 + n_lane;
            if (out_n < w.rows) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int out_m = tok0 + wm * 32 + tm * 16 + 2 * i + m_half;
                    if (out_m < tokens) {
                        y[size_t(out_m) * w.rows + out_n] = acc[tm][tn][i];
                    }
                }
            }
        }
    }
}

// Fast fused F32 -> Q8_0 activation quantizer (1 wave32 per 32-elem group -> 4 groups per 128-thread CTA).
__global__ void quantize_q8_fast_kernel(const float * x, int8_t * q, float * scale, int total_groups) {
    const int g    = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (g >= total_groups) {
        return;
    }
    const float v = x[size_t(g) * 32 + lane];
    float       a = fabsf(v);
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        a = fmaxf(a, __shfl_xor(a, m, 32));
    }
    const float d   = a / 127.0f;
    const float inv = d > 0.0f ? (127.0f / a) : 0.0f;
    q[size_t(g) * 32 + lane] = static_cast<int8_t>(lrintf(v * inv));
    if (lane == 0) {
        scale[g] = d;
    }
}

// ============================================================================
// BF16 Weight Dequantizer (for Q4_K / Q5_K / Q6_K / F32)
// ============================================================================
template <int Type>
__device__ __forceinline__ void load_w_tile_64x64(const unsigned char * base_ptr,
                                                  int                   cols,
                                                  int                   total_rows,
                                                  int                   row0,
                                                  int                   k0,
                                                  int                   tid128,
                                                  uint16_t              w_tile[64][68]) {
    const int r   = tid128 >> 1;
    const int g2  = tid128 & 1;
    const int row = row0 + r;
    uint2 *   dst = reinterpret_cast<uint2 *>(&w_tile[r][g2 * 32]);

    if (row >= total_rows) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = make_uint2(0, 0);
        }
        return;
    }

    if constexpr (Type == 8) {
        const size_t          blk_idx = size_t(row) * (cols / 32) + (k0 / 32) + g2;
        const unsigned char * p       = base_ptr + blk_idx * 34;
        const float           d       = fp16_at(p);
        const unsigned char * qs      = p + 2;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w  = load_u32(qs + i * 4);
            const uint32_t b0 = f32_to_bf16(d * float(int8_t(w & 0xFFu)));
            const uint32_t b1 = f32_to_bf16(d * float(int8_t((w >> 8) & 0xFFu)));
            const uint32_t b2 = f32_to_bf16(d * float(int8_t((w >> 16) & 0xFFu)));
            const uint32_t b3 = f32_to_bf16(d * float(int8_t((w >> 24) & 0xFFu)));
            dst[i]            = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
    } else if constexpr (Type == 12) {
        const int             sb = k0 >> 8;
        const int             g  = ((k0 & 255) >> 5) + g2;
        const unsigned char * p  = base_ptr + (size_t(row) * (cols / 256) + sb) * 144;
        const float           d  = fp16_at(p);
        const float           dm = fp16_at(p + 2);
        const unsigned char * s  = p + 4;
        const int             sc = g < 4 ? (s[g] & 63) : ((s[g + 4] & 15) | ((s[g - 4] >> 6) << 4));
        const int             mn = g < 4 ? (s[g + 4] & 63) : ((s[g + 4] >> 4) | ((s[g] >> 6) << 4));
        const float           ds = d * float(sc);
        const float           mm = -(dm * float(mn));
        const unsigned char * q  = p + 16 + (g >> 1) * 32;
        const int             sh = (g & 1) * 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w  = load_u32(q + i * 4);
            const uint32_t b0 = f32_to_bf16(fmaf(ds, float((w >> sh) & 15u), mm));
            const uint32_t b1 = f32_to_bf16(fmaf(ds, float((w >> (8 + sh)) & 15u), mm));
            const uint32_t b2 = f32_to_bf16(fmaf(ds, float((w >> (16 + sh)) & 15u), mm));
            const uint32_t b3 = f32_to_bf16(fmaf(ds, float((w >> (24 + sh)) & 15u), mm));
            dst[i]            = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
    } else if constexpr (Type == 13) {
        const int             sb = k0 >> 8;
        const int             g  = ((k0 & 255) >> 5) + g2;
        const unsigned char * p  = base_ptr + (size_t(row) * (cols / 256) + sb) * 176;
        const float           d  = fp16_at(p);
        const float           dm = fp16_at(p + 2);
        const unsigned char * s  = p + 4;
        const int             sc = g < 4 ? (s[g] & 63) : ((s[g + 4] & 15) | ((s[g - 4] >> 6) << 4));
        const int             mn = g < 4 ? (s[g + 4] & 63) : ((s[g + 4] >> 4) | ((s[g] >> 6) << 4));
        const float           ds = d * float(sc);
        const float           mm = -(dm * float(mn));
        const unsigned char * qh = p + 16;
        const unsigned char * qs = p + 48 + (g >> 1) * 32;
        const int             sh = (g & 1) * 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t lo = load_u32(qs + i * 4);
            const uint32_t hi = load_u32(qh + i * 4);
            const int      q0 = int((lo >> sh) & 15u) | (int((hi >> g) & 1u) << 4);
            const int      q1 = int((lo >> (8 + sh)) & 15u) | (int((hi >> (8 + g)) & 1u) << 4);
            const int      q2 = int((lo >> (16 + sh)) & 15u) | (int((hi >> (16 + g)) & 1u) << 4);
            const int      q3 = int((lo >> (24 + sh)) & 15u) | (int((hi >> (24 + g)) & 1u) << 4);
            const uint32_t b0 = f32_to_bf16(fmaf(ds, float(q0), mm));
            const uint32_t b1 = f32_to_bf16(fmaf(ds, float(q1), mm));
            const uint32_t b2 = f32_to_bf16(fmaf(ds, float(q2), mm));
            const uint32_t b3 = f32_to_bf16(fmaf(ds, float(q3), mm));
            dst[i]            = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
    } else if constexpr (Type == 14) {
        const int             sb    = k0 >> 8;
        const int             g     = ((k0 & 255) >> 5) + g2;
        const int             h     = g >> 2;
        const int             plane = g & 3;
        const unsigned char * p     = base_ptr + (size_t(row) * (cols / 256) + sb) * 210;
        const float           d     = fp16_at(p + 208);
        const int8_t *        scs   = reinterpret_cast<const int8_t *>(p + 192);
        const float           ds0   = d * float(scs[g * 2 + 0]);
        const float           ds1   = d * float(scs[g * 2 + 1]);
        const unsigned char * ql    = p + h * 64 + (plane & 1) * 32;
        const unsigned char * qh    = p + 128 + h * 32;
        const int             sh_l  = (plane >> 1) * 4;
        const int             sh_h  = 2 * plane;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float    ds = (i < 4) ? ds0 : ds1;
            const uint32_t lo = load_u32(ql + i * 4);
            const uint32_t hi = load_u32(qh + i * 4);
            const int      q0 = (int((lo >> sh_l) & 15u) | (int((hi >> sh_h) & 3u) << 4)) - 32;
            const int      q1 = (int((lo >> (8 + sh_l)) & 15u) | (int((hi >> (8 + sh_h)) & 3u) << 4)) - 32;
            const int      q2 = (int((lo >> (16 + sh_l)) & 15u) | (int((hi >> (16 + sh_h)) & 3u) << 4)) - 32;
            const int      q3 = (int((lo >> (24 + sh_l)) & 15u) | (int((hi >> (24 + sh_h)) & 3u) << 4)) - 32;
            const uint32_t b0 = f32_to_bf16(ds * float(q0));
            const uint32_t b1 = f32_to_bf16(ds * float(q1));
            const uint32_t b2 = f32_to_bf16(ds * float(q2));
            const uint32_t b3 = f32_to_bf16(ds * float(q3));
            dst[i]            = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
    } else {
        const float * p = reinterpret_cast<const float *>(base_ptr) + size_t(row) * cols + k0 + g2 * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4   f4 = reinterpret_cast<const float4 *>(p)[i];
            const uint32_t b0 = f32_to_bf16(f4.x);
            const uint32_t b1 = f32_to_bf16(f4.y);
            const uint32_t b2 = f32_to_bf16(f4.z);
            const uint32_t b3 = f32_to_bf16(f4.w);
            dst[i]            = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
    }
}

// ============================================================================
// Dense BF16 WMMA GEMM (64x64, 4 waves, 17.4 KiB LDS -> 3 CTAs/CU)
// Used for F32 Router/Alpha/Beta and Q4_K/Q5_K/Q6_K dense tests.
// ============================================================================
template <int Type>
__global__ __launch_bounds__(128) void dense_wmma_64x64(Matrix           w,
                                                        const uint16_t * x_bf16,
                                                        float *          y,
                                                        int              tokens) {
    __shared__ uint16_t w_tile[64][68];
    __shared__ uint16_t x_tile[64][68];

    const int row0 = int(blockIdx.x) * 64;
    const int tok0 = int(blockIdx.y) * 64;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wn   = wave & 1;
    const int wm   = wave >> 1;

    F8 acc[2][2] = {};

    const unsigned char * w_base = static_cast<const unsigned char *>(w.data);
    for (int k0 = 0; k0 < w.cols; k0 += 64) {
        load_w_tile_64x64<Type>(w_base, w.cols, w.rows, row0, k0, tid, w_tile);

        const int r   = tid >> 1;
        const int g2  = tid & 1;
        const int tok = tok0 + r;
        uint4 *   xd  = reinterpret_cast<uint4 *>(&x_tile[r][g2 * 32]);
        if (tok < tokens) {
            const uint4 * xs = reinterpret_cast<const uint4 *>(x_bf16 + size_t(tok) * w.cols + k0 + g2 * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xd[i] = xs[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xd[i] = make_uint4(0, 0, 0, 0);
            }
        }

        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            B16 a0 = load_b16_lds(&w_tile[wn * 32 + 0 + (lane & 15)][ks]);
            B16 a1 = load_b16_lds(&w_tile[wn * 32 + 16 + (lane & 15)][ks]);
            B16 b0 = load_b16_lds(&x_tile[wm * 32 + 0 + (lane & 15)][ks]);
            B16 b1 = load_b16_lds(&x_tile[wm * 32 + 16 + (lane & 15)][ks]);

            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a1, acc[1][1]);
        }
        __syncthreads();
    }

    const int n_lane = lane & 15;
    const int m_half = lane >> 4;
#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int out_n = row0 + wn * 32 + tn * 16 + n_lane;
            if (out_n < w.rows) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int out_m = tok0 + wm * 32 + tm * 16 + 2 * i + m_half;
                    if (out_m < tokens) {
                        y[size_t(out_m) * w.rows + out_n] = acc[tm][tn][i];
                    }
                }
            }
        }
    }
}

// ============================================================================
// Routed MoE GEMM (BM=32 for n<=512 where experts average ~16 tokens -> 13 KiB LDS = 4 CTAs/CU).
template <int Type, bool SeparateInputs>
__global__ __launch_bounds__(128) void moe_wmma_64x32(Matrix             w,
                                                      const uint16_t *   x_bf16,
                                                      float *            y,
                                                      const MoERouting * routing) {
    const int tile_idx = int(blockIdx.y);
    if (tile_idx >= routing->num_tiles) {
        return;
    }
    const MoETile tile = routing->tiles[tile_idx];
    const int     row0 = int(blockIdx.x) * 64;
    const int     tid  = threadIdx.x;
    const int     lane = tid & 31;
    const int     wave = tid >> 5;
    const int     wn   = wave & 1;
    const int     wm   = wave >> 1;

    __shared__ uint16_t w_tile[64][68];
    __shared__ uint16_t x_tile[32][68];
    __shared__ int      cons_ids[32];

    if (tid < 32) {
        cons_ids[tid] = (tid < tile.count) ? routing->sorted_consumers[tile.start + tid] : -1;
    }
    __syncthreads();

    F8 acc0 = {}, acc1 = {};
    const unsigned char * w_base = static_cast<const unsigned char *>(w.data) + size_t(tile.expert) * w.expert_stride;

    for (int k0 = 0; k0 < w.cols; k0 += 64) {
        load_w_tile_64x64<Type>(w_base, w.cols, w.rows, row0, k0, tid, w_tile);

        const int c_row = tid >> 2;
        const int c_qtr = tid & 3;
        const int cid   = cons_ids[c_row];
        uint4 *   xd    = reinterpret_cast<uint4 *>(&x_tile[c_row][c_qtr * 16]);
        if (cid >= 0) {
            const int     in_row = SeparateInputs ? cid : (cid >> 3);
            const uint4 * xs     = reinterpret_cast<const uint4 *>(x_bf16 + size_t(in_row) * w.cols + k0 + c_qtr * 16);
            xd[0]                = xs[0];
            xd[1]                = xs[1];
        } else {
            xd[0] = make_uint4(0, 0, 0, 0);
            xd[1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            B16 a0 = load_b16_lds(&w_tile[wn * 32 + 0 + (lane & 15)][ks]);
            B16 a1 = load_b16_lds(&w_tile[wn * 32 + 16 + (lane & 15)][ks]);
            B16 b0 = load_b16_lds(&x_tile[wm * 16 + (lane & 15)][ks]);
            acc0   = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc0);
            acc1   = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a1, acc1);
        }
        __syncthreads();
    }

    const int n_lane = lane & 15;
    const int m_half = lane >> 4;
    const int out_n0 = row0 + wn * 32 + n_lane;
    const int out_n1 = out_n0 + 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int cid = cons_ids[wm * 16 + 2 * i + m_half];
        if (cid >= 0) {
            if (out_n0 < w.rows) y[size_t(cid) * w.rows + out_n0] = acc0[i];
            if (out_n1 < w.rows) y[size_t(cid) * w.rows + out_n1] = acc1[i];
        }
    }
}

// Routed MoE GEMM over compact active tiles:
// Tile: BN=64 output channels x BM=64 consumers, BK=64, 4 waves (128 threads, 2x2 wave grid)
// Matches ub=2048 (~64 consumers/expert) with 17.4 KiB LDS -> 3 CTAs/CU!
// ============================================================================
template <int Type, bool SeparateInputs>
__global__ __launch_bounds__(128) void moe_wmma_64x64(Matrix             w,
                                                      const uint16_t *   x_bf16,
                                                      float *            y,
                                                      const MoERouting * routing) {
    const int tile_idx = int(blockIdx.y);
    if (tile_idx >= routing->num_tiles) {
        return;
    }
    const MoETile tile = routing->tiles[tile_idx];
    const int     row0 = int(blockIdx.x) * 64;
    const int     tid  = threadIdx.x;
    const int     lane = tid & 31;
    const int     wave = tid >> 5;
    const int     wn   = wave & 1;
    const int     wm   = wave >> 1;

    __shared__ uint16_t w_tile[64][68];
    __shared__ uint16_t x_tile[64][68];
    __shared__ int      cons_ids[64];

    if (tid < 64) {
        cons_ids[tid] = (tid < tile.count) ? routing->sorted_consumers[tile.start + tid] : -1;
    }
    __syncthreads();

    F8 acc[2][2] = {};
    const unsigned char * w_base = static_cast<const unsigned char *>(w.data) + size_t(tile.expert) * w.expert_stride;

    for (int k0 = 0; k0 < w.cols; k0 += 64) {
        load_w_tile_64x64<Type>(w_base, w.cols, w.rows, row0, k0, tid, w_tile);

        const int c_row = tid >> 1; // 0..63
        const int c_g2  = tid & 1;  // 0..1 (32 bf16 = 4 uint4)
        const int cid   = cons_ids[c_row];
        uint4 *   xd    = reinterpret_cast<uint4 *>(&x_tile[c_row][c_g2 * 32]);
        if (cid >= 0) {
            const int     in_row = SeparateInputs ? cid : (cid >> 3);
            const uint4 * xs     = reinterpret_cast<const uint4 *>(x_bf16 + size_t(in_row) * w.cols + k0 + c_g2 * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xd[i] = xs[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xd[i] = make_uint4(0, 0, 0, 0);
            }
        }

        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            B16 a0 = load_b16_lds(&w_tile[wn * 32 + 0 + (lane & 15)][ks]);
            B16 a1 = load_b16_lds(&w_tile[wn * 32 + 16 + (lane & 15)][ks]);
            B16 b0 = load_b16_lds(&x_tile[wm * 32 + 0 + (lane & 15)][ks]);
            B16 b1 = load_b16_lds(&x_tile[wm * 32 + 16 + (lane & 15)][ks]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a1, acc[1][1]);
        }
        __syncthreads();
    }

    const int n_lane = lane & 15;
    const int m_half = lane >> 4;
#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int out_n = row0 + wn * 32 + tn * 16 + n_lane;
            if (out_n < w.rows) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int cid = cons_ids[wm * 32 + tm * 16 + 2 * i + m_half];
                    if (cid >= 0) {
                        y[size_t(cid) * w.rows + out_n] = acc[tm][tn][i];
                    }
                }
            }
        }
    }
}

// ============================================================================
// Batched Auxiliary Kernels
// ============================================================================

__global__ void f32_to_bf16_vec_kernel(const float * src, uint16_t * dst, int count4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count4) {
        const float4   f = reinterpret_cast<const float4 *>(src)[i];
        const uint32_t a = f32_to_bf16(f.x) | (uint32_t(f32_to_bf16(f.y)) << 16);
        const uint32_t b = f32_to_bf16(f.z) | (uint32_t(f32_to_bf16(f.w)) << 16);
        reinterpret_cast<uint2 *>(dst)[i] = make_uint2(a, b);
    }
}

__global__ void silu_mul_to_bf16_kernel(const float * gate, const float * up, uint16_t * out_bf16, int count4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count4) {
        const float4   g  = reinterpret_cast<const float4 *>(gate)[i];
        const float4   u  = reinterpret_cast<const float4 *>(up)[i];
        const float    y0 = (g.x / (1.0f + expf(-g.x))) * u.x;
        const float    y1 = (g.y / (1.0f + expf(-g.y))) * u.y;
        const float    y2 = (g.z / (1.0f + expf(-g.z))) * u.z;
        const float    y3 = (g.w / (1.0f + expf(-g.w))) * u.w;
        const uint32_t a  = f32_to_bf16(y0) | (uint32_t(f32_to_bf16(y1)) << 16);
        const uint32_t b  = f32_to_bf16(y2) | (uint32_t(f32_to_bf16(y3)) << 16);
        reinterpret_cast<uint2 *>(out_bf16)[i] = make_uint2(a, b);
    }
}

// Fused RMSNorm -> F32 + BF16 + Q8_0 in a SINGLE pass!
__global__ void norm_to_all_kernel(const float * x,
                                   const float * w,
                                   float *       y_f32,
                                   uint16_t *    y_bf16,
                                   int8_t *      y_q8,
                                   float *       y_q8_scale) {
    __shared__ float scratch[32];
    const int        i = threadIdx.x, lane = i & 31, wave = i >> 5;
    const size_t     base = size_t(blockIdx.x) * 2048;
    const float      a = x[base + i], b = x[base + i + 1024];
    float            sum = fmaf(a, a, 0.f);
    sum                  = fmaf(b, b, sum);
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        sum += __shfl_xor(sum, d, 32);
    }
    if (!lane) {
        scratch[wave] = sum;
    }
    __syncthreads();
    sum = scratch[lane];
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        sum += __shfl_xor(sum, d, 32);
    }
    const float sc = rsqrtf(sum / 2048.f + 1.e-6f);
    const float r0 = (sc * a) * w[i];
    const float r1 = (sc * b) * w[i + 1024];
    if (y_f32) {
        y_f32[base + i]        = r0;
        y_f32[base + i + 1024] = r1;
    }
    if (y_bf16) {
        y_bf16[base + i]        = f32_to_bf16(r0);
        y_bf16[base + i + 1024] = f32_to_bf16(r1);
    }
    if (y_q8) {
        float m0 = fabsf(r0), m1 = fabsf(r1);
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            m0 = fmaxf(m0, __shfl_xor(m0, d, 32));
            m1 = fmaxf(m1, __shfl_xor(m1, d, 32));
        }
        const float d0   = m0 / 127.0f;
        const float d1   = m1 / 127.0f;
        const float inv0 = d0 > 0.0f ? (127.0f / m0) : 0.0f;
        const float inv1 = d1 > 0.0f ? (127.0f / m1) : 0.0f;
        y_q8[base + i]        = static_cast<int8_t>(lrintf(r0 * inv0));
        y_q8[base + i + 1024] = static_cast<int8_t>(lrintf(r1 * inv1));
        if (!lane) {
            y_q8_scale[size_t(blockIdx.x) * 64 + wave]      = d0;
            y_q8_scale[size_t(blockIdx.x) * 64 + wave + 32] = d1;
        }
    }
}

__global__ void route_topk_batch_kernel(const float * logits, int * ids, float * weights) {
    const int row  = blockIdx.x;
    const int lane = threadIdx.x;
    logits += size_t(row) * 256;
    ids += size_t(row) * 8;
    weights += size_t(row) * 8;

    float vals[8];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = logits[lane + i * 32];
        mx      = fmaxf(mx, vals[i]);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, m, 32));
    }
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = expf(vals[i] - mx);
        sum += vals[i];
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        sum += __shfl_xor(sum, m, 32);
    }
    const float inv = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] *= inv;
    }

    float sel_sum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float best = -INFINITY;
        int   id   = INT_MAX;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + i * 32;
            if (vals[i] > best || (vals[i] == best && e < id)) {
                best = vals[i];
                id   = e;
            }
        }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor(best, m, 32);
            const int   oi = __shfl_xor(id, m, 32);
            if (ob > best || (ob == best && oi < id)) {
                best = ob;
                id   = oi;
            }
        }
        if ((id & 31) == lane) {
            sel_sum += best;
            vals[id >> 5] = -INFINITY;
        }
        if (lane == 0) {
            ids[k]     = id;
            weights[k] = best;
        }
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        sel_sum += __shfl_xor(sel_sum, m, 32);
    }
    const float renorm = 1.0f / fmaxf(sel_sum, 6.103515625e-5f);
    if (lane < 8) {
        weights[lane] *= renorm;
    }
}

__global__ void moe_build_routing_kernel(const int * ids, int rows, MoERouting * r, int tile_m = 64) {
    const int tid   = threadIdx.x;
    const int pairs = rows * TopK;

    __shared__ int counts[MaxExperts];
    counts[tid] = 0;
    __syncthreads();

    for (int i = tid; i < pairs; i += 256) {
        const int e = ids[i];
        if (e >= 0 && e < MaxExperts) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int sum   = 0;
        int tiles = 0;
        for (int e = 0; e < MaxExperts; ++e) {
            const int c   = counts[e];
            r->counts[e]  = c;
            r->offsets[e] = sum;
            r->cursors[e] = sum;
            for (int m = 0; m < c; m += tile_m) {
                const int cnt     = (c - m < tile_m) ? (c - m) : tile_m;
                r->tiles[tiles++] = MoETile{ static_cast<uint16_t>(e), static_cast<uint16_t>(sum + m),
                                             static_cast<uint16_t>(cnt), 0 };
            }
            sum += c;
        }
        r->offsets[MaxExperts] = sum;
        r->num_tiles           = tiles;
    }
    __syncthreads();

    for (int i = tid; i < pairs; i += 256) {
        const int e = ids[i];
        if (e >= 0 && e < MaxExperts) {
            const int dst            = atomicAdd(&r->cursors[e], 1);
            r->sorted_consumers[dst] = i;
        }
    }
}

__global__ void combine_experts_batch_kernel(float *       residual,
                                             const float * eo,
                                             const float * weights,
                                             const float * shared_out,
                                             const float * shared_gate) {
    const int i   = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (i >= 2048) {
        return;
    }
    const float * e_row = eo + size_t(row) * 8 * 2048 + i;
    const float * w_row = weights + size_t(row) * 8;
    float         acc   = e_row[0] * w_row[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) {
        acc = fmaf(e_row[size_t(k) * 2048], w_row[k], acc);
    }
    const float sig = 1.0f / (1.0f + expf(-shared_gate[row]));
    acc             = fmaf(shared_out[size_t(row) * 2048 + i], sig, acc);
    residual[size_t(row) * 2048 + i] += acc;
}

// ============================================================================
// Host Launch Helpers
// ============================================================================

inline void cast_f32_to_bf16(const float * src, uint16_t * dst, int count, hipStream_t stream = nullptr) {
    const int n4 = count / 4;
    f32_to_bf16_vec_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(src, dst, n4);
}

inline void quantize_f32_to_q8(const float * src, int8_t * q, float * scale, int count, hipStream_t stream = nullptr) {
    const int groups = count / 32;
    quantize_q8_fast_kernel<<<(groups + 3) / 4, 128, 0, stream>>>(src, q, scale, groups);
}

inline void silu_mul_to_bf16(const float * gate, const float * up, uint16_t * dst, int count,
                             hipStream_t stream = nullptr) {
    const int n4 = count / 4;
    silu_mul_to_bf16_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(gate, up, dst, n4);
}

inline void norm_to_all(const float * x,
                        const float * w,
                        float *       y_f32,
                        uint16_t *    y_bf16,
                        int8_t *      y_q8,
                        float *       y_q8_scale,
                        int           rows,
                        hipStream_t   stream = nullptr) {
    norm_to_all_kernel<<<rows, 1024, 0, stream>>>(x, w, y_f32, y_bf16, y_q8, y_q8_scale);
}

inline void dense_q8_int8_gemm(Matrix         w,
                               const int8_t * x_q8,
                               const float *  x_scale,
                               float *        y,
                               int            tokens,
                               hipStream_t    stream = nullptr) {
    const dim3 grid((w.rows + 63) / 64, (tokens + 63) / 64);
    dense_q8_int8_wmma_64x64<<<grid, 128, 0, stream>>>(w, x_q8, x_scale, y, tokens);
}

inline void dense_gemm_bf16(Matrix w, const uint16_t * x_bf16, float * y, int tokens, hipStream_t stream = nullptr) {
    const dim3 grid((w.rows + 63) / 64, (tokens + 63) / 64);
    switch (w.type) {
        case 0:  dense_wmma_64x64<0><<<grid, 128, 0, stream>>>(w, x_bf16, y, tokens); break;
        case 8:  dense_wmma_64x64<8><<<grid, 128, 0, stream>>>(w, x_bf16, y, tokens); break;
        case 12: dense_wmma_64x64<12><<<grid, 128, 0, stream>>>(w, x_bf16, y, tokens); break;
        case 13: dense_wmma_64x64<13><<<grid, 128, 0, stream>>>(w, x_bf16, y, tokens); break;
        case 14: dense_wmma_64x64<14><<<grid, 128, 0, stream>>>(w, x_bf16, y, tokens); break;
        default: throw std::invalid_argument("unsupported prefill_fast dense matrix type");
    }
}

inline void moe_gemm_bf16(Matrix w, const uint16_t * x_bf16, float * y, const MoERouting * routing, int max_tiles,
                          bool separate_inputs, int tile_m = 64, hipStream_t stream = nullptr) {
    const dim3 grid((w.rows + 63) / 64, max_tiles);
    if (tile_m <= 32) {
        if (separate_inputs) {
            switch (w.type) {
                case 8:  moe_wmma_64x32<8, true><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
                case 12: moe_wmma_64x32<12, true><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
                case 13: moe_wmma_64x32<13, true><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
                case 14: moe_wmma_64x32<14, true><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
                default: throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
            }
        } else {
            switch (w.type) {
                case 8:  moe_wmma_64x32<8, false><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
                case 12: moe_wmma_64x32<12, false><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
                case 13: moe_wmma_64x32<13, false><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
                case 14: moe_wmma_64x32<14, false><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
                default: throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
            }
        }
        return;
    }
    if (separate_inputs) {
        switch (w.type) {
            case 8:  moe_wmma_64x64<8, true><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
            case 12: moe_wmma_64x64<12, true><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
            case 13: moe_wmma_64x64<13, true><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
            case 14: moe_wmma_64x64<14, true><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
            default: throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
        }
    } else {
        switch (w.type) {
            case 8:  moe_wmma_64x64<8, false><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
            case 12: moe_wmma_64x64<12, false><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
            case 13: moe_wmma_64x64<13, false><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
            case 14: moe_wmma_64x64<14, false><<<grid, 128, 0, stream>>>(w, x_bf16, y, routing); break;
            default: throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
        }
    }
}

}  // namespace gungnir::prefill_fast
