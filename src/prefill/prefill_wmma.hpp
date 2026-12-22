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

using B16 = short __attribute__((ext_vector_type(16)));
using F8  = float __attribute__((ext_vector_type(8)));

inline constexpr int MaxBlockRows = 4096;
inline constexpr int MaxExperts   = 256;
inline constexpr int TopK         = 8;
inline constexpr int MaxPairs     = MaxBlockRows * TopK;         // 32768
inline constexpr int MaxMoETiles  = MaxExperts + MaxPairs / 32;  // <= 1280

struct MoETile {
    uint16_t expert;
    uint16_t start;
    uint16_t count;
    uint16_t pad;
};

struct MoERouting {
    int     counts[MaxExperts];
    int     offsets[MaxExperts + 1];
    int     cursors[MaxExperts];
    int     sorted_consumers[MaxPairs];
    int     num_tiles;
    MoETile tiles[MaxMoETiles];
};

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2_rne(float a, float b) {
    uint32_t ua = __float_as_uint(a);
    uint32_t ub = __float_as_uint(b);
    ua += 0x7FFFu + ((ua >> 16) & 1u);
    ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

__device__ __forceinline__ float fp16_at(const unsigned char * p) {
    uint16_t bits;
    std::memcpy(&bits, p, 2);
    return __half2float(__ushort_as_half(bits));
}

// ============================================================================
// BF16 Dequantizers (16-byte aligned LDS layout -> direct B16 loads, 0 shifts!)
// ============================================================================

// Dequantize one Rows x 32 weight tile into w_s[Rows][40] (2 threads/row, 16 weights/thread).
template <int Type, int Rows>
__device__ __forceinline__ void load_w_tile_rx32_bf16(const unsigned char * __restrict__ base_ptr,
                                                      int      cols,
                                                      int      total_rows,
                                                      int      row0,
                                                      int      k0,
                                                      uint16_t w_s[Rows][40]) {
    const int  tid  = threadIdx.x;
    const int  r    = tid >> 1;  // 0..Rows-1
    const int  half = tid & 1;   // 0 or 1 (0..15 or 16..31)
    const int  row  = row0 + r;
    uint32_t * dst  = reinterpret_cast<uint32_t *>(&w_s[r][half * 16]);

    if (row >= total_rows) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = 0u;
        }
        return;
    }

    if constexpr (Type == 100) {
        // MQ4: contiguous 144-byte 256-elem superblock ([16B: 8 x fp16 scales] + [128B: 8 x 16B packed 4-bit blocks])!
        const int             sb = k0 >> 8, g = (k0 & 255) >> 5;
        const unsigned char * p    = base_ptr + (size_t(row) * (cols >> 8) + sb) * 144;
        const float           d    = fp16_at(p + g * 2);
        const uint4           q4   = *reinterpret_cast<const uint4 *>(p + 16 + g * 16);
        const uint32_t        u[4] = { q4.x, q4.y, q4.z, q4.w };
        const int             sh   = half * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = u[i];
            dst[2 * i + 0] =
                pack_bf16x2_rne(d * float(int((v >> sh) & 15u) - 8), d * float(int((v >> (8 + sh)) & 15u) - 8));
            dst[2 * i + 1] =
                pack_bf16x2_rne(d * float(int((v >> (16 + sh)) & 15u) - 8), d * float(int((v >> (24 + sh)) & 15u) - 8));
        }
    } else if constexpr (Type == 101) {
        // RQ8: contiguous 272-byte 256-elem superblock ([16B: 8 x fp16 scales] + [256B: 8 x 32B int8 blocks])!
        const int             sb = k0 >> 8, g = (k0 & 255) >> 5;
        const unsigned char * p    = base_ptr + (size_t(row) * (cols >> 8) + sb) * 272;
        const float           d    = fp16_at(p + g * 2);
        const uint4           q4   = *reinterpret_cast<const uint4 *>(p + 16 + g * 32 + half * 16);
        const uint32_t        u[4] = { q4.x, q4.y, q4.z, q4.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = u[i];
            dst[2 * i + 0]   = pack_bf16x2_rne(d * float(int8_t(v & 0xFFu)), d * float(int8_t((v >> 8) & 0xFFu)));
            dst[2 * i + 1] =
                pack_bf16x2_rne(d * float(int8_t((v >> 16) & 0xFFu)), d * float(int8_t((v >> 24) & 0xFFu)));
        }
    } else if constexpr (Type == 8) {
        const size_t          blk = size_t(row) * (cols >> 5) + (k0 >> 5);
        const unsigned char * p   = base_ptr + blk * 34;
        const float           d   = fp16_at(p);
        uint32_t              u[4];
        std::memcpy(u, p + 2 + half * 16, 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = u[i];
            dst[2 * i + 0]   = pack_bf16x2_rne(d * float(int8_t(v & 0xFFu)), d * float(int8_t((v >> 8) & 0xFFu)));
            dst[2 * i + 1] =
                pack_bf16x2_rne(d * float(int8_t((v >> 16) & 0xFFu)), d * float(int8_t((v >> 24) & 0xFFu)));
        }
    } else if constexpr (Type == 12) {
        const int             sb = k0 >> 8, g = (k0 & 255) >> 5;
        const unsigned char * p   = base_ptr + (size_t(row) * (cols >> 8) + sb) * 144;
        const uint4           hdr = *reinterpret_cast<const uint4 *>(p);
        const float           d   = __half2float(__ushort_as_half(uint16_t(hdr.x & 0xFFFFu)));
        const float           dm  = __half2float(__ushort_as_half(uint16_t(hdr.x >> 16)));
        const uint32_t        sc  = (g < 4) ? ((hdr.y >> (g * 8)) & 63u) :
                                              (((hdr.w >> ((g - 4) * 8)) & 15u) | (((hdr.y >> ((g - 4) * 8 + 6)) & 3u) << 4));
        const uint32_t        mn  = (g < 4) ?
                                        ((hdr.z >> (g * 8)) & 63u) :
                                        (((hdr.w >> ((g - 4) * 8 + 4)) & 15u) | (((hdr.z >> ((g - 4) * 8 + 6)) & 3u) << 4));
        const float           ds = d * float(sc), mm = -(dm * float(mn));
        const int             sh   = (g & 1) * 4;
        const uint4           q0   = *reinterpret_cast<const uint4 *>(p + 16 + (g >> 1) * 32 + half * 16);
        const uint32_t        u[4] = { q0.x, q0.y, q0.z, q0.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = u[i];
            dst[2 * i + 0] =
                pack_bf16x2_rne(fmaf(ds, float((v >> sh) & 15u), mm), fmaf(ds, float((v >> (8 + sh)) & 15u), mm));
            dst[2 * i + 1] = pack_bf16x2_rne(fmaf(ds, float((v >> (16 + sh)) & 15u), mm),
                                             fmaf(ds, float((v >> (24 + sh)) & 15u), mm));
        }
    } else if constexpr (Type == 13) {
        const int             sb = k0 >> 8, g = (k0 & 255) >> 5;
        const unsigned char * p   = base_ptr + (size_t(row) * (cols >> 8) + sb) * 176;
        const uint4           hdr = *reinterpret_cast<const uint4 *>(p);
        const float           d   = __half2float(__ushort_as_half(uint16_t(hdr.x & 0xFFFFu)));
        const float           dm  = __half2float(__ushort_as_half(uint16_t(hdr.x >> 16)));
        const uint32_t        sc  = (g < 4) ? ((hdr.y >> (g * 8)) & 63u) :
                                              (((hdr.w >> ((g - 4) * 8)) & 15u) | (((hdr.y >> ((g - 4) * 8 + 6)) & 3u) << 4));
        const uint32_t        mn  = (g < 4) ?
                                        ((hdr.z >> (g * 8)) & 63u) :
                                        (((hdr.w >> ((g - 4) * 8 + 4)) & 15u) | (((hdr.z >> ((g - 4) * 8 + 6)) & 3u) << 4));
        const float           ds = d * float(sc), mm = -(dm * float(mn));
        const int             sh    = (g & 1) * 4;
        const uint4           ql    = *reinterpret_cast<const uint4 *>(p + 48 + (g >> 1) * 32 + half * 16);
        const uint4           qh    = *reinterpret_cast<const uint4 *>(p + 16 + half * 16);
        const uint32_t        lo[4] = { ql.x, ql.y, ql.z, ql.w };
        const uint32_t        hi[4] = { qh.x, qh.y, qh.z, qh.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t l = lo[i], h = hi[i];
            const int      q0 = int((l >> sh) & 15u) | (int((h >> g) & 1u) << 4);
            const int      q1 = int((l >> (8 + sh)) & 15u) | (int((h >> (8 + g)) & 1u) << 4);
            const int      q2 = int((l >> (16 + sh)) & 15u) | (int((h >> (16 + g)) & 1u) << 4);
            const int      q3 = int((l >> (24 + sh)) & 15u) | (int((h >> (24 + g)) & 1u) << 4);
            dst[2 * i + 0]    = pack_bf16x2_rne(fmaf(ds, float(q0), mm), fmaf(ds, float(q1), mm));
            dst[2 * i + 1]    = pack_bf16x2_rne(fmaf(ds, float(q2), mm), fmaf(ds, float(q3), mm));
        }
    } else if constexpr (Type == 14) {
        const int             sb = k0 >> 8, g = (k0 & 255) >> 5, hblk = g >> 2, plane = g & 3;
        const unsigned char * p    = base_ptr + (size_t(row) * (cols >> 8) + sb) * 210;
        const float           d    = fp16_at(p + 208);
        const float           ds   = d * float(reinterpret_cast<const int8_t *>(p + 192)[g * 2 + half]);
        const int             sh_l = (plane >> 1) * 4, sh_h = 2 * plane;
        uint32_t              lo[4], hi[4];
        std::memcpy(lo, p + hblk * 64 + (plane & 1) * 32 + half * 16, 16);
        std::memcpy(hi, p + 128 + hblk * 32 + half * 16, 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t l = lo[i], h = hi[i];
            const int      q0 = (int((l >> sh_l) & 15u) | (int((h >> sh_h) & 3u) << 4)) - 32;
            const int      q1 = (int((l >> (8 + sh_l)) & 15u) | (int((h >> (8 + sh_h)) & 3u) << 4)) - 32;
            const int      q2 = (int((l >> (16 + sh_l)) & 15u) | (int((h >> (16 + sh_h)) & 3u) << 4)) - 32;
            const int      q3 = (int((l >> (24 + sh_l)) & 15u) | (int((h >> (24 + sh_h)) & 3u) << 4)) - 32;
            dst[2 * i + 0]    = pack_bf16x2_rne(ds * float(q0), ds * float(q1));
            dst[2 * i + 1]    = pack_bf16x2_rne(ds * float(q2), ds * float(q3));
        }
    } else if constexpr (Type == 30) {
        // Native BF16 weight: direct 32-byte coalesced copy into LDS (0 dequant ALU!)
        const uint4 * src = reinterpret_cast<const uint4 *>(reinterpret_cast<const uint16_t *>(base_ptr) +
                                                            size_t(row) * cols + k0 + half * 16);
        uint4 *       d4  = reinterpret_cast<uint4 *>(dst);
        d4[0]             = src[0];
        d4[1]             = src[1];
    } else {
        const float * p = reinterpret_cast<const float *>(base_ptr) + size_t(row) * cols + k0 + half * 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = reinterpret_cast<const float4 *>(p)[i];
            dst[2 * i + 0] = pack_bf16x2_rne(f.x, f.y);
            dst[2 * i + 1] = pack_bf16x2_rne(f.z, f.w);
        }
    }
}

// Fast BK=64 BF16 dequantizer for one 64x64 weight tile into w_s[64][72] (128 threads: 1 thread = 32 weights).
template <int Type>
__device__ __forceinline__ void load_w_tile_64x64_bf16(const unsigned char * __restrict__ base_ptr,
                                                       int      cols,
                                                       int      total_rows,
                                                       int      row0,
                                                       int      k0,
                                                       uint16_t w_s[64][72]) {
    const int  tid = threadIdx.x;
    const int  r64 = tid >> 1;  // 0..63
    const int  g2  = tid & 1;   // 0 or 1 (which 32-elem half of BK=64)
    const int  row = row0 + r64;
    uint32_t * dst = reinterpret_cast<uint32_t *>(&w_s[r64][g2 * 32]);

    if (row >= total_rows) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            dst[i] = 0u;
        }
        return;
    }

    if constexpr (Type == 8) {
        const size_t          blk = size_t(row) * (cols >> 5) + (k0 >> 5) + g2;
        const unsigned char * p   = base_ptr + blk * 34;
        const float           d   = fp16_at(p);
        uint32_t              u[8];
        std::memcpy(u, p + 2, 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = u[i];
            dst[2 * i + 0]   = pack_bf16x2_rne(d * float(int8_t(v & 0xFFu)), d * float(int8_t((v >> 8) & 0xFFu)));
            dst[2 * i + 1] =
                pack_bf16x2_rne(d * float(int8_t((v >> 16) & 0xFFu)), d * float(int8_t((v >> 24) & 0xFFu)));
        }
    } else if constexpr (Type == 12) {
        const int             sb = k0 >> 8, g = ((k0 & 255) >> 5) + g2;
        const unsigned char * p = base_ptr + (size_t(row) * (cols >> 8) + sb) * 144;
        const float           d = fp16_at(p), dm = fp16_at(p + 2);
        const unsigned char * s  = p + 4;
        const int             sc = g < 4 ? (s[g] & 63) : ((s[g + 4] & 15) | ((s[g - 4] >> 6) << 4));
        const int             mn = g < 4 ? (s[g + 4] & 63) : ((s[g + 4] >> 4) | ((s[g] >> 6) << 4));
        const float           ds = d * float(sc), mm = -(dm * float(mn));
        const int             sh = (g & 1) * 4;
        uint32_t              u[8];
        std::memcpy(u, p + 16 + (g >> 1) * 32, 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = u[i];
            dst[2 * i + 0] =
                pack_bf16x2_rne(fmaf(ds, float((v >> sh) & 15u), mm), fmaf(ds, float((v >> (8 + sh)) & 15u), mm));
            dst[2 * i + 1] = pack_bf16x2_rne(fmaf(ds, float((v >> (16 + sh)) & 15u), mm),
                                             fmaf(ds, float((v >> (24 + sh)) & 15u), mm));
        }
    } else if constexpr (Type == 13) {
        const int             sb = k0 >> 8, g = ((k0 & 255) >> 5) + g2;
        const unsigned char * p = base_ptr + (size_t(row) * (cols >> 8) + sb) * 176;
        const float           d = fp16_at(p), dm = fp16_at(p + 2);
        const unsigned char * s  = p + 4;
        const int             sc = g < 4 ? (s[g] & 63) : ((s[g + 4] & 15) | ((s[g - 4] >> 6) << 4));
        const int             mn = g < 4 ? (s[g + 4] & 63) : ((s[g + 4] >> 4) | ((s[g] >> 6) << 4));
        const float           ds = d * float(sc), mm = -(dm * float(mn));
        const int             sh = (g & 1) * 4;
        uint32_t              lo[8], hi[8];
        std::memcpy(lo, p + 48 + (g >> 1) * 32, 32);
        std::memcpy(hi, p + 16, 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t l = lo[i], h = hi[i];
            const int      q0 = int((l >> sh) & 15u) | (int((h >> g) & 1u) << 4);
            const int      q1 = int((l >> (8 + sh)) & 15u) | (int((h >> (8 + g)) & 1u) << 4);
            const int      q2 = int((l >> (16 + sh)) & 15u) | (int((h >> (16 + g)) & 1u) << 4);
            const int      q3 = int((l >> (24 + sh)) & 15u) | (int((h >> (24 + g)) & 1u) << 4);
            dst[2 * i + 0]    = pack_bf16x2_rne(fmaf(ds, float(q0), mm), fmaf(ds, float(q1), mm));
            dst[2 * i + 1]    = pack_bf16x2_rne(fmaf(ds, float(q2), mm), fmaf(ds, float(q3), mm));
        }
    } else if constexpr (Type == 14) {
        const int             sb = k0 >> 8, g = ((k0 & 255) >> 5) + g2, hblk = g >> 2, plane = g & 3;
        const unsigned char * p    = base_ptr + (size_t(row) * (cols >> 8) + sb) * 210;
        const float           d    = fp16_at(p + 208);
        const int8_t *        scs  = reinterpret_cast<const int8_t *>(p + 192);
        const float           ds0  = d * float(scs[g * 2 + 0]);
        const float           ds1  = d * float(scs[g * 2 + 1]);
        const int             sh_l = (plane >> 1) * 4, sh_h = 2 * plane;
        uint32_t              lo[8], hi[8];
        std::memcpy(lo, p + hblk * 64 + (plane & 1) * 32, 32);
        std::memcpy(hi, p + 128 + hblk * 32, 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float    ds = (i < 4) ? ds0 : ds1;
            const uint32_t l = lo[i], h = hi[i];
            const int      q0 = (int((l >> sh_l) & 15u) | (int((h >> sh_h) & 3u) << 4)) - 32;
            const int      q1 = (int((l >> (8 + sh_l)) & 15u) | (int((h >> (8 + sh_h)) & 3u) << 4)) - 32;
            const int      q2 = (int((l >> (16 + sh_l)) & 15u) | (int((h >> (16 + sh_h)) & 3u) << 4)) - 32;
            const int      q3 = (int((l >> (24 + sh_l)) & 15u) | (int((h >> (24 + sh_h)) & 3u) << 4)) - 32;
            dst[2 * i + 0]    = pack_bf16x2_rne(ds * float(q0), ds * float(q1));
            dst[2 * i + 1]    = pack_bf16x2_rne(ds * float(q2), ds * float(q3));
        }
    } else {
        const float * p = reinterpret_cast<const float *>(base_ptr) + size_t(row) * cols + k0 + g2 * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = reinterpret_cast<const float4 *>(p)[i];
            dst[2 * i + 0] = pack_bf16x2_rne(f.x, f.y);
            dst[2 * i + 1] = pack_bf16x2_rne(f.z, f.w);
        }
    }
}

// ============================================================================
// High-Throughput BF16 WMMA Dense GEMM:
//   - 128x128 (8 waves, 20 KiB LDS, W=8 N-major L2 swizzle -> ~35 TFLOPS on gfx1151)
//   - 64x64   (4 waves, 10 KiB LDS, for small N < 512 or tokens <= 64)
// Epilogue Mode:
//   0 = store y[m, n] = acc
//   1 = residual add y[m, n] += acc
//   2 = gated residual add y[m, n] += acc * sigmoid(gate[m])
//   3 = gated store (128x128 only)
// ============================================================================
template <int Type, int Epilogue, bool Prefetch = false, bool PackedX = false>
__global__ __launch_bounds__(256) void dense_bf16_wmma_128x128(Matrix w,
                                                               const uint16_t * __restrict__ x_bf16,
                                                               float * __restrict__ y,
                                                               const float * __restrict__ gate,
                                                               int tokens) {
    // Q8 register prefetch needs only one LDS stage (20 KiB).
    __shared__ uint16_t w_s[Prefetch ? 1 : 2][128][40];
    __shared__ uint16_t x_s[Prefetch ? 1 : 2][128][40];

    // 2D MALL/L2-aware block swizzle:
    //   - For K>=4096 (X=32MB at M=4096), tile M in chunks of MH=16 (<=16MB X fits in 32MiB MALL) and W=4 (~2.2MB W in L2).
    //   - For K<=2048 (X<=16MB even at M=4096), keep MH=32 so W is streamed ONCE across all 4096 tokens with W=8!
    const int W     = (w.cols >= 4096) ? 4 : 8;
    const int MH    = (w.cols >= 4096) ? 16 : 32;
    const int gn    = int(gridDim.x);
    const int gm    = int(gridDim.y);
    const int lin   = int(blockIdx.y) * gn + int(blockIdx.x);
    const int m_blk = lin / (MH * gn);
    const int m_rem = lin - m_blk * (MH * gn);
    const int m_h   = min(MH, gm - m_blk * MH);
    const int n_grp = m_rem / (W * m_h);
    const int n_rem = m_rem - n_grp * (W * m_h);
    const int ww    = min(W, gn - n_grp * W);
    const int bn    = n_grp * W + (n_rem % ww);
    const int bm    = m_blk * MH + (n_rem / ww);

    const int n0   = bn * 128;
    const int m0   = bm * 128;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wn   = wave & 3;
    const int wm   = wave >> 2;

    F8 acc[4][2] = {};

    const unsigned char * w_base = static_cast<const unsigned char *>(w.data);
    const int             r128   = tid >> 1;
    const int             half   = tid & 1;
    const int             tok    = m0 + r128;
    const int             l16    = lane & 15;

    auto load_stage = [&](int k0, int buf) __attribute__((always_inline)) {
        load_w_tile_rx32_bf16<Type, 128>(w_base, w.cols, w.rows, n0, k0, w_s[buf]);
        uint4 * xd = reinterpret_cast<uint4 *>(&x_s[buf][r128][half * 16]);
        if (tok < tokens) {
            const uint4 * xs = reinterpret_cast<const uint4 *>(x_bf16 + size_t(tok) * w.cols + k0 + half * 16);
            xd[0]            = xs[0];
            xd[1]            = xs[1];
        } else {
            xd[0] = make_uint4(0, 0, 0, 0);
            xd[1] = make_uint4(0, 0, 0, 0);
        }
    };

    auto compute_stage = [&](int buf) __attribute__((always_inline)) {
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const B16 a0 = *reinterpret_cast<const B16 *>(&w_s[buf][wn * 32 + 0 + l16][ks]);
            const B16 a1 = *reinterpret_cast<const B16 *>(&w_s[buf][wn * 32 + 16 + l16][ks]);
            const B16 b0 = *reinterpret_cast<const B16 *>(&x_s[buf][wm * 64 + 0 + l16][ks]);
            const B16 b1 = *reinterpret_cast<const B16 *>(&x_s[buf][wm * 64 + 16 + l16][ks]);
            const B16 b2 = *reinterpret_cast<const B16 *>(&x_s[buf][wm * 64 + 32 + l16][ks]);
            const B16 b3 = *reinterpret_cast<const B16 *>(&x_s[buf][wm * 64 + 48 + l16][ks]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a1, acc[1][1]);
            acc[2][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, a0, acc[2][0]);
            acc[2][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b2, a1, acc[2][1]);
            acc[3][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, a0, acc[3][0]);
            acc[3][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b3, a1, acc[3][1]);
        }
    };

    // PackedX stores contiguous [K/32][tokens][32] tiles from the GDN scan.
    static_assert(!PackedX || Prefetch);
    if constexpr (Prefetch) {
        static_assert(Type == 8);
        // Clamp inactive rows so VMEM can issue without divergent branches.
        // The epilogue discards all outputs that depend on those rows.
        const auto * wp = w_base + size_t(min(n0 + r128, w.rows - 1)) * (w.cols >> 5) * 34;
        const auto * xp = x_bf16 + size_t(min(tok, tokens - 1)) * (PackedX ? 32 : w.cols) + half * 16;
        auto *       xd = reinterpret_cast<uint4 *>(&x_s[0][r128][half * 16]);
        auto *       wd = reinterpret_cast<uint32_t *>(&w_s[0][r128][half * 16]);
        for (int k = 0; k < w.cols; k += 32) {
            const auto * p = wp + (k >> 5) * 34;
            uint32_t     q[4];
            std::memcpy(q, p + 2 + half * 16, 16);
            uint16_t scale;
            std::memcpy(&scale, p, 2);
            const auto * xs = reinterpret_cast<const uint4 *>(xp + size_t(k) * (PackedX ? tokens : 1));
            const uint4  x0 = xs[0], x1 = xs[1];
            __builtin_amdgcn_sched_barrier(0);
            if (k != 0) {
                compute_stage(0);
                __syncthreads();
            }
            xd[0]         = x0;
            xd[1]         = x1;
            const float d = __half2float(__ushort_as_half(scale));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v = q[i];
                wd[2 * i]        = pack_bf16x2_rne(d * float(int8_t(v)), d * float(int8_t(v >> 8)));
                wd[2 * i + 1]    = pack_bf16x2_rne(d * float(int8_t(v >> 16)), d * float(int8_t(v >> 24)));
            }
            __syncthreads();
        }
        compute_stage(0);
    } else {
        int buf = 0;
        load_stage(0, 0);
        __syncthreads();
        for (int k0 = 32; k0 < w.cols; k0 += 32) {
            const int next = buf ^ 1;
            load_stage(k0, next);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf);
            __syncthreads();
            buf = next;
        }
        compute_stage(buf);
    }

    const int n_lane = lane & 15;
    const int m_half = lane >> 4;
#pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_m = m0 + wm * 64 + tm * 16 + 2 * i + m_half;
            if (out_m < tokens) {
                float sig = 1.0f;
                if constexpr (Epilogue == 2 || Epilogue == 3) {
                    sig = 1.0f / (1.0f + expf(-gate[out_m]));
                }
#pragma unroll
                for (int tn = 0; tn < 2; ++tn) {
                    const int out_n = n0 + wn * 32 + tn * 16 + n_lane;
                    if (out_n < w.rows) {
                        const size_t pos = size_t(out_m) * w.rows + out_n;
                        if constexpr (Epilogue == 0) {
                            y[pos] = acc[tm][tn][i];
                        } else if constexpr (Epilogue == 1) {
                            y[pos] += acc[tm][tn][i];
                        } else if constexpr (Epilogue == 3) {
                            y[pos] = acc[tm][tn][i] * sig;
                        } else {
                            y[pos] += acc[tm][tn][i] * sig;
                        }
                    }
                }
            }
        }
    }
}

template <int Type, int Epilogue>
__global__ __launch_bounds__(128) void dense_bf16_wmma_64x64(Matrix w,
                                                             const uint16_t * __restrict__ x_bf16,
                                                             float * __restrict__ y,
                                                             const float * __restrict__ gate,
                                                             int tokens) {
    __shared__ uint16_t w_s[64][40];
    __shared__ uint16_t x_s[64][40];

    // W=4 N-major swizzle so small-N matrices (Router N=256) stay 100% in L2 across all M tiles!
    constexpr int         W   = 4;
    const int             gn  = int(gridDim.x);
    const int             gm  = int(gridDim.y);
    const int             idx = int(blockIdx.y) * gn + int(blockIdx.x);
    const int             grp = idx / (W * gm);
    const int             rem = idx - grp * (W * gm);
    const int             ww  = min(W, gn - grp * W);
    const int             n0  = (grp * W + (rem % ww)) * 64;
    const int             m0  = (rem / ww) * 64;
    const int             tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int             wn = wave & 1, wm = wave >> 1;
    F8                    acc[2][2] = {};
    const unsigned char * w_base    = static_cast<const unsigned char *>(w.data);
    const int             r64 = tid >> 1, half = tid & 1, tok = m0 + r64, l16 = lane & 15;

    for (int k0 = 0; k0 < w.cols; k0 += 32) {
        load_w_tile_rx32_bf16<Type, 64>(w_base, w.cols, w.rows, n0, k0, w_s);
        uint4 * xd = reinterpret_cast<uint4 *>(&x_s[r64][half * 16]);
        if (tok < tokens) {
            const uint4 * xs = reinterpret_cast<const uint4 *>(x_bf16 + size_t(tok) * w.cols + k0 + half * 16);
            xd[0]            = xs[0];
            xd[1]            = xs[1];
        } else {
            xd[0] = make_uint4(0, 0, 0, 0);
            xd[1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const B16 a0 = *reinterpret_cast<const B16 *>(&w_s[wn * 32 + 0 + l16][ks]);
            const B16 a1 = *reinterpret_cast<const B16 *>(&w_s[wn * 32 + 16 + l16][ks]);
            const B16 b0 = *reinterpret_cast<const B16 *>(&x_s[wm * 32 + 0 + l16][ks]);
            const B16 b1 = *reinterpret_cast<const B16 *>(&x_s[wm * 32 + 16 + l16][ks]);
            acc[0][0]    = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a0, acc[0][0]);
            acc[0][1]    = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, a1, acc[0][1]);
            acc[1][0]    = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a0, acc[1][0]);
            acc[1][1]    = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, a1, acc[1][1]);
        }
        __syncthreads();
    }
    const int n_lane = lane & 15, m_half = lane >> 4;
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int out_n = n0 + wn * 32 + tn * 16 + n_lane;
            if (out_n < w.rows)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int out_m = m0 + wm * 32 + tm * 16 + 2 * i + m_half;
                    if (out_m < tokens) {
                        const size_t pos = size_t(out_m) * w.rows + out_n;
                        if constexpr (Epilogue == 0) {
                            y[pos] = acc[tm][tn][i];
                        } else if constexpr (Epilogue == 1) {
                            y[pos] += acc[tm][tn][i];
                        } else {
                            const float sig = 1.0f / (1.0f + expf(-gate[out_m]));
                            y[pos] += acc[tm][tn][i] * sig;
                        }
                    }
                }
        }
}

// Split-wave fused Routed MoE Gate + Up + SiLU*Mul -> BF16 (BN=64, BM=32/64, BK=64, 256 threads = 8 waves).
//   - Waves 0..3 (tid 0..127) load Gate W[64][64] into u.w.wg and accumulate acc_g[MTiles][2] (16-32 VGPRs)
//   - Waves 4..7 (tid 128..255) load Up W[64][64] into u.w.wu and accumulate acc_u[MTiles][2] (16-32 VGPRs)
//   - All 256 threads cooperatively load X[BM][64] ONCE!
//   - Only 2 __syncthreads() per K=64, 27.6 KiB LDS -> 2 CTAs/CU, zero register spills!
template <int Type, int BM>
__global__ __launch_bounds__(256, 2) void moe_gate_up_silu_bf16_64(Matrix w_gate,
                                                                   Matrix w_up,
                                                                   const uint16_t * __restrict__ x_bf16,
                                                                   uint16_t * __restrict__ ea_bf16,
                                                                   const MoERouting * routing) {
    static_assert(BM == 32 || BM == 64);
    const int tile_idx = int(blockIdx.y);
    if (tile_idx >= routing->num_tiles) {
        return;
    }
    const MoETile tile = routing->tiles[tile_idx];
    const int     n0 = int(blockIdx.x) * 64, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int     is_up = wave >> 2;  // 0 = gate (waves 0..3), 1 = up (waves 4..7)
    const int     lw    = wave & 3;
    const int     wn    = lw & 1;
    const int     wm    = lw >> 1;

    __shared__ union {
        struct {
            uint16_t wg[64][72];
            uint16_t wu[64][72];
        } w;

        float g_buf[BM][68];
    } u;

    __shared__ uint16_t x_s[BM][72];
    __shared__ int      cons_ids[BM];
    if (tid < BM) {
        cons_ids[tid] = (tid < tile.count) ? routing->sorted_consumers[tile.start + tid] : -1;
    }
    __syncthreads();

    constexpr int         MTiles         = BM / 32;
    F8                    acc[MTiles][2] = {};
    const unsigned char * w_base         = static_cast<const unsigned char *>(is_up ? w_up.data : w_gate.data) +
                                   size_t(tile.expert) * w_gate.expert_stride;
    const int ltid = tid & 127;
    const int r64  = ltid >> 1;
    const int g2   = ltid & 1;
    const int row  = n0 + r64;
    const int l16  = lane & 15;

    auto compute_bk64 = [&](int k0) {
        if constexpr (BM == 32) {
            const int r = tid >> 3, q8 = tid & 7, cid = cons_ids[r];
            uint4 *   xd = reinterpret_cast<uint4 *>(&x_s[r][q8 * 8]);
            *xd = (cid >= 0) ? *reinterpret_cast<const uint4 *>(x_bf16 + size_t(cid >> 3) * w_gate.cols + k0 + q8 * 8) :
                               make_uint4(0, 0, 0, 0);
        } else {
            const int r = tid >> 2, q4 = tid & 3, cid = cons_ids[r];
            uint4 *   xd = reinterpret_cast<uint4 *>(&x_s[r][q4 * 16]);
            if (cid >= 0) {
                const uint4 * xs =
                    reinterpret_cast<const uint4 *>(x_bf16 + size_t(cid >> 3) * w_gate.cols + k0 + q4 * 16);
                xd[0] = xs[0];
                xd[1] = xs[1];
            } else {
                xd[0] = make_uint4(0, 0, 0, 0);
                xd[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const uint16_t(*my_w)[72] = is_up ? u.w.wu : u.w.wg;
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const B16 a0 = *reinterpret_cast<const B16 *>(&my_w[wn * 32 + 0 + l16][ks]);
            const B16 a1 = *reinterpret_cast<const B16 *>(&my_w[wn * 32 + 16 + l16][ks]);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int tm = 0; tm < MTiles; ++tm) {
                const B16 b = *reinterpret_cast<const B16 *>(&x_s[wm * (BM / 2) + tm * 16 + l16][ks]);
                acc[tm][0]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a0, acc[tm][0]);
                acc[tm][1]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a1, acc[tm][1]);
            }
        }
        __syncthreads();
    };

    if constexpr (Type == 12 || Type == 13 || Type == 14) {
        // 256-elem superblock outer loop with 16-byte aligned uint4 header & quant loads (Q4_K=144B, Q5_K=176B)!
        const int    nsbs  = w_gate.cols >> 8;
        const size_t sb_sz = (Type == 12) ? 144 : (Type == 13) ? 176 : 210;
        for (int sb = 0; sb < nsbs; ++sb) {
            const unsigned char * p  = w_base + (size_t(row) * nsbs + sb) * sb_sz;
            float                 d  = 0.f;
            float                 dm = 0.f;
            uint32_t              s0 = 0, s1 = 0, s2 = 0;
            if (row < w_gate.rows) {
                if constexpr (Type == 14) {
                    d = fp16_at(p + 208);
                } else {
                    const uint4 hdr = *reinterpret_cast<const uint4 *>(p);
                    d               = __half2float(__ushort_as_half(uint16_t(hdr.x & 0xFFFFu)));
                    dm              = __half2float(__ushort_as_half(uint16_t(hdr.x >> 16)));
                    s0              = hdr.y;
                    s1              = hdr.z;
                    s2              = hdr.w;
                }
            }
#pragma nounroll
            for (int sub = 0; sub < 4; ++sub) {
                const int  k0  = sb * 256 + sub * 64;
                const int  g   = sub * 2 + g2;
                uint32_t * dst = reinterpret_cast<uint32_t *>(&(is_up ? u.w.wu : u.w.wg)[r64][g2 * 32]);
                if (row < w_gate.rows) {
                    if constexpr (Type == 12) {
                        const uint32_t sc =
                            (g < 4) ? ((s0 >> (g * 8)) & 63u) :
                                      (((s2 >> ((g - 4) * 8)) & 15u) | (((s0 >> ((g - 4) * 8 + 6)) & 3u) << 4));
                        const uint32_t mn =
                            (g < 4) ? ((s1 >> (g * 8)) & 63u) :
                                      (((s2 >> ((g - 4) * 8 + 4)) & 15u) | (((s1 >> ((g - 4) * 8 + 6)) & 3u) << 4));
                        const float    ds = d * float(sc), mm = -(dm * float(mn));
                        const int      sh = g2 * 4;
                        const uint4 *  qp = reinterpret_cast<const uint4 *>(p + 16 + sub * 32);
                        const uint4    q0 = qp[0], q1 = qp[1];
                        const uint32_t qv[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t v = qv[i];
                            dst[2 * i + 0]   = pack_bf16x2_rne(fmaf(ds, float((v >> sh) & 15u), mm),
                                                               fmaf(ds, float((v >> (8 + sh)) & 15u), mm));
                            dst[2 * i + 1]   = pack_bf16x2_rne(fmaf(ds, float((v >> (16 + sh)) & 15u), mm),
                                                               fmaf(ds, float((v >> (24 + sh)) & 15u), mm));
                        }
                    } else if constexpr (Type == 13) {
                        const uint32_t sc =
                            (g < 4) ? ((s0 >> (g * 8)) & 63u) :
                                      (((s2 >> ((g - 4) * 8)) & 15u) | (((s0 >> ((g - 4) * 8 + 6)) & 3u) << 4));
                        const uint32_t mn =
                            (g < 4) ? ((s1 >> (g * 8)) & 63u) :
                                      (((s2 >> ((g - 4) * 8 + 4)) & 15u) | (((s1 >> ((g - 4) * 8 + 6)) & 3u) << 4));
                        const float    ds = d * float(sc), mm = -(dm * float(mn));
                        const int      sh = g2 * 4;
                        const uint4 *  lp = reinterpret_cast<const uint4 *>(p + 48 + sub * 32);
                        const uint4 *  hp = reinterpret_cast<const uint4 *>(p + 16);
                        const uint4    l0 = lp[0], l1 = lp[1], h0 = hp[0], h1 = hp[1];
                        const uint32_t lo[8] = { l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w };
                        const uint32_t hi[8] = { h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w };
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t l = lo[i], h = hi[i];
                            const int      q0 = int((l >> sh) & 15u) | (int((h >> g) & 1u) << 4);
                            const int      q1 = int((l >> (8 + sh)) & 15u) | (int((h >> (8 + g)) & 1u) << 4);
                            const int      q2 = int((l >> (16 + sh)) & 15u) | (int((h >> (16 + g)) & 1u) << 4);
                            const int      q3 = int((l >> (24 + sh)) & 15u) | (int((h >> (24 + g)) & 1u) << 4);
                            dst[2 * i + 0]    = pack_bf16x2_rne(fmaf(ds, float(q0), mm), fmaf(ds, float(q1), mm));
                            dst[2 * i + 1]    = pack_bf16x2_rne(fmaf(ds, float(q2), mm), fmaf(ds, float(q3), mm));
                        }
                    } else {
                        const int      hblk = g >> 2, plane = g & 3;
                        const int8_t * scs = reinterpret_cast<const int8_t *>(p + 192);
                        const float    ds0 = d * float(scs[g * 2 + 0]), ds1 = d * float(scs[g * 2 + 1]);
                        const int      sh_l = (plane >> 1) * 4, sh_h = 2 * plane;
                        uint32_t       lo[8], hi[8];
                        std::memcpy(lo, p + hblk * 64 + (plane & 1) * 32, 32);
                        std::memcpy(hi, p + 128 + hblk * 32, 32);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float    ds = (i < 4) ? ds0 : ds1;
                            const uint32_t l = lo[i], h = hi[i];
                            const int      q0 = (int((l >> sh_l) & 15u) | (int((h >> sh_h) & 3u) << 4)) - 32;
                            const int q1   = (int((l >> (8 + sh_l)) & 15u) | (int((h >> (8 + sh_h)) & 3u) << 4)) - 32;
                            const int q2   = (int((l >> (16 + sh_l)) & 15u) | (int((h >> (16 + sh_h)) & 3u) << 4)) - 32;
                            const int q3   = (int((l >> (24 + sh_l)) & 15u) | (int((h >> (24 + sh_h)) & 3u) << 4)) - 32;
                            dst[2 * i + 0] = pack_bf16x2_rne(ds * float(q0), ds * float(q1));
                            dst[2 * i + 1] = pack_bf16x2_rne(ds * float(q2), ds * float(q3));
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        dst[i] = 0u;
                    }
                }
                compute_bk64(k0);
            }
        }
    } else {
        for (int k0 = 0; k0 < w_gate.cols; k0 += 64) {
            uint32_t * dst = reinterpret_cast<uint32_t *>(&(is_up ? u.w.wu : u.w.wg)[r64][g2 * 32]);
            if (row < w_gate.rows) {
                const unsigned char * p = w_base + (size_t(row) * (w_gate.cols >> 5) + (k0 >> 5) + g2) * 34;
                const float           d = fp16_at(p);
                uint32_t              qv[8];
                std::memcpy(qv, p + 2, 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t v = qv[i];
                    dst[2 * i + 0] = pack_bf16x2_rne(d * float(int8_t(v & 0xFFu)), d * float(int8_t((v >> 8) & 0xFFu)));
                    dst[2 * i + 1] =
                        pack_bf16x2_rne(d * float(int8_t((v >> 16) & 0xFFu)), d * float(int8_t((v >> 24) & 0xFFu)));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dst[i] = 0u;
                }
            }
            compute_bk64(k0);
        }
    }

    const int n_lane = lane & 15, m_half = lane >> 4;
    if (!is_up) {
#pragma unroll
        for (int tm = 0; tm < MTiles; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int ln = wn * 32 + tn * 16 + n_lane;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    u.g_buf[wm * (BM / 2) + tm * 16 + 2 * i + m_half][ln] = acc[tm][tn][i];
                }
            }
    }
    __syncthreads();
    if (is_up) {
#pragma unroll
        for (int tm = 0; tm < MTiles; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int ln    = wn * 32 + tn * 16 + n_lane;
                const int out_n = n0 + ln;
                if (out_n < w_gate.rows)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int lm  = wm * (BM / 2) + tm * 16 + 2 * i + m_half;
                        const int cid = cons_ids[lm];
                        if (cid >= 0) {
                            const float g = u.g_buf[lm][ln];
                            ea_bf16[size_t(cid) * w_gate.rows + out_n] =
                                f32_to_bf16_rne((g / (1.0f + expf(-g))) * acc[tm][tn][i]);
                        }
                    }
            }
    }
}

// ============================================================================
// High-Speed BN=128 x BM=32/64 BK=64 BF16 WMMA Routed MoE Down -> BF16 (256 threads, 2 CTAs/CU!)
// Halves X reads vs BN=64 and halves eo DRAM write traffic (2.68 GB vs 5.37 GB, zero atomic stalls!).
// ============================================================================
template <int Type, int BM>
__global__ __launch_bounds__(256, 2) void moe_down_bf16_128_bk64(Matrix w,
                                                                 const uint16_t * __restrict__ x_bf16,
                                                                 uint16_t * __restrict__ eo_bf16,
                                                                 const MoERouting * routing) {
    static_assert(BM == 32 || BM == 64);
    const int tile_idx = int(blockIdx.y);
    if (tile_idx >= routing->num_tiles) {
        return;
    }
    const MoETile tile = routing->tiles[tile_idx];
    const int     n0 = int(blockIdx.x) * 128, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int     wn = wave & 3, wm = wave >> 2;

    __shared__ uint16_t w_s[128][72];
    __shared__ uint16_t x_s[BM][72];
    __shared__ int      cons_ids[BM];
    if (tid < BM) {
        cons_ids[tid] = (tid < tile.count) ? routing->sorted_consumers[tile.start + tid] : -1;
    }
    __syncthreads();

    constexpr int         MTiles         = BM / 32;
    F8                    acc[MTiles][2] = {};
    const unsigned char * w_base = static_cast<const unsigned char *>(w.data) + size_t(tile.expert) * w.expert_stride;
    const int             r128   = tid >> 1;
    const int             g2     = tid & 1;
    const int             row    = n0 + r128;
    const int             l16    = lane & 15;

    auto compute_down_bk64 = [&](int k0) {
        if constexpr (BM == 32) {
            const int r = tid >> 3, q8 = tid & 7, cid = cons_ids[r];
            uint4 *   xd = reinterpret_cast<uint4 *>(&x_s[r][q8 * 8]);
            *xd          = (cid >= 0) ? *reinterpret_cast<const uint4 *>(x_bf16 + size_t(cid) * w.cols + k0 + q8 * 8) :
                                        make_uint4(0, 0, 0, 0);
        } else {
            const int r = tid >> 2, q4 = tid & 3, cid = cons_ids[r];
            uint4 *   xd = reinterpret_cast<uint4 *>(&x_s[r][q4 * 16]);
            if (cid >= 0) {
                const uint4 * xs = reinterpret_cast<const uint4 *>(x_bf16 + size_t(cid) * w.cols + k0 + q4 * 16);
                xd[0]            = xs[0];
                xd[1]            = xs[1];
            } else {
                xd[0] = make_uint4(0, 0, 0, 0);
                xd[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const B16 a0 = *reinterpret_cast<const B16 *>(&w_s[wn * 32 + 0 + l16][ks]);
            const B16 a1 = *reinterpret_cast<const B16 *>(&w_s[wn * 32 + 16 + l16][ks]);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int tm = 0; tm < MTiles; ++tm) {
                const B16 b = *reinterpret_cast<const B16 *>(&x_s[wm * (BM / 2) + tm * 16 + l16][ks]);
                acc[tm][0]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a0, acc[tm][0]);
                acc[tm][1]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a1, acc[tm][1]);
            }
        }
        __syncthreads();
    };

    if constexpr (Type == 12 || Type == 13 || Type == 14) {
        const int    nsbs  = w.cols >> 8;
        const size_t sb_sz = (Type == 12) ? 144 : (Type == 13) ? 176 : 210;
        for (int sb = 0; sb < nsbs; ++sb) {
            const unsigned char * p  = w_base + (size_t(row) * nsbs + sb) * sb_sz;
            float                 d  = 0.f;
            float                 dm = 0.f;
            uint32_t              s0 = 0, s1 = 0, s2 = 0;
            if (row < w.rows) {
                if constexpr (Type == 14) {
                    d = fp16_at(p + 208);
                } else {
                    const uint4 hdr = *reinterpret_cast<const uint4 *>(p);
                    d               = __half2float(__ushort_as_half(uint16_t(hdr.x & 0xFFFFu)));
                    dm              = __half2float(__ushort_as_half(uint16_t(hdr.x >> 16)));
                    s0              = hdr.y;
                    s1              = hdr.z;
                    s2              = hdr.w;
                }
            }
#pragma nounroll
            for (int sub = 0; sub < 4; ++sub) {
                const int  k0  = sb * 256 + sub * 64;
                const int  g   = sub * 2 + g2;
                uint32_t * dst = reinterpret_cast<uint32_t *>(&w_s[r128][g2 * 32]);
                if (row < w.rows) {
                    if constexpr (Type == 12) {
                        const uint32_t sc =
                            (g < 4) ? ((s0 >> (g * 8)) & 63u) :
                                      (((s2 >> ((g - 4) * 8)) & 15u) | (((s0 >> ((g - 4) * 8 + 6)) & 3u) << 4));
                        const uint32_t mn =
                            (g < 4) ? ((s1 >> (g * 8)) & 63u) :
                                      (((s2 >> ((g - 4) * 8 + 4)) & 15u) | (((s1 >> ((g - 4) * 8 + 6)) & 3u) << 4));
                        const float    ds = d * float(sc), mm = -(dm * float(mn));
                        const int      sh = g2 * 4;
                        const uint4 *  qp = reinterpret_cast<const uint4 *>(p + 16 + sub * 32);
                        const uint4    q0 = qp[0], q1 = qp[1];
                        const uint32_t u[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t v = u[i];
                            dst[2 * i + 0]   = pack_bf16x2_rne(fmaf(ds, float((v >> sh) & 15u), mm),
                                                               fmaf(ds, float((v >> (8 + sh)) & 15u), mm));
                            dst[2 * i + 1]   = pack_bf16x2_rne(fmaf(ds, float((v >> (16 + sh)) & 15u), mm),
                                                               fmaf(ds, float((v >> (24 + sh)) & 15u), mm));
                        }
                    } else if constexpr (Type == 13) {
                        const uint32_t sc =
                            (g < 4) ? ((s0 >> (g * 8)) & 63u) :
                                      (((s2 >> ((g - 4) * 8)) & 15u) | (((s0 >> ((g - 4) * 8 + 6)) & 3u) << 4));
                        const uint32_t mn =
                            (g < 4) ? ((s1 >> (g * 8)) & 63u) :
                                      (((s2 >> ((g - 4) * 8 + 4)) & 15u) | (((s1 >> ((g - 4) * 8 + 6)) & 3u) << 4));
                        const float    ds = d * float(sc), mm = -(dm * float(mn));
                        const int      sh = g2 * 4;
                        const uint4 *  lp = reinterpret_cast<const uint4 *>(p + 48 + sub * 32);
                        const uint4 *  hp = reinterpret_cast<const uint4 *>(p + 16);
                        const uint4    l0 = lp[0], l1 = lp[1], h0 = hp[0], h1 = hp[1];
                        const uint32_t lo[8] = { l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w };
                        const uint32_t hi[8] = { h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w };
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t l = lo[i], h = hi[i];
                            const int      q0 = int((l >> sh) & 15u) | (int((h >> g) & 1u) << 4);
                            const int      q1 = int((l >> (8 + sh)) & 15u) | (int((h >> (8 + g)) & 1u) << 4);
                            const int      q2 = int((l >> (16 + sh)) & 15u) | (int((h >> (16 + g)) & 1u) << 4);
                            const int      q3 = int((l >> (24 + sh)) & 15u) | (int((h >> (24 + g)) & 1u) << 4);
                            dst[2 * i + 0]    = pack_bf16x2_rne(fmaf(ds, float(q0), mm), fmaf(ds, float(q1), mm));
                            dst[2 * i + 1]    = pack_bf16x2_rne(fmaf(ds, float(q2), mm), fmaf(ds, float(q3), mm));
                        }
                    } else {
                        const int      hblk = g >> 2, plane = g & 3;
                        const int8_t * scs = reinterpret_cast<const int8_t *>(p + 192);
                        const float    ds0 = d * float(scs[g * 2 + 0]), ds1 = d * float(scs[g * 2 + 1]);
                        const int      sh_l = (plane >> 1) * 4, sh_h = 2 * plane;
                        uint32_t       lo[8], hi[8];
                        std::memcpy(lo, p + hblk * 64 + (plane & 1) * 32, 32);
                        std::memcpy(hi, p + 128 + hblk * 32, 32);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float    ds = (i < 4) ? ds0 : ds1;
                            const uint32_t l = lo[i], h = hi[i];
                            const int      q0 = (int((l >> sh_l) & 15u) | (int((h >> sh_h) & 3u) << 4)) - 32;
                            const int q1   = (int((l >> (8 + sh_l)) & 15u) | (int((h >> (8 + sh_h)) & 3u) << 4)) - 32;
                            const int q2   = (int((l >> (16 + sh_l)) & 15u) | (int((h >> (16 + sh_h)) & 3u) << 4)) - 32;
                            const int q3   = (int((l >> (24 + sh_l)) & 15u) | (int((h >> (24 + sh_h)) & 3u) << 4)) - 32;
                            dst[2 * i + 0] = pack_bf16x2_rne(ds * float(q0), ds * float(q1));
                            dst[2 * i + 1] = pack_bf16x2_rne(ds * float(q2), ds * float(q3));
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        dst[i] = 0u;
                    }
                }
                compute_down_bk64(k0);
            }
        }
    } else {
        for (int k0 = 0; k0 < w.cols; k0 += 64) {
            uint32_t * dst = reinterpret_cast<uint32_t *>(&w_s[r128][g2 * 32]);
            if (row < w.rows) {
                const unsigned char * p = w_base + (size_t(row) * (w.cols >> 5) + (k0 >> 5) + g2) * 34;
                const float           d = fp16_at(p);
                uint32_t              u[8];
                std::memcpy(u, p + 2, 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t v = u[i];
                    dst[2 * i + 0] = pack_bf16x2_rne(d * float(int8_t(v & 0xFFu)), d * float(int8_t((v >> 8) & 0xFFu)));
                    dst[2 * i + 1] =
                        pack_bf16x2_rne(d * float(int8_t((v >> 16) & 0xFFu)), d * float(int8_t((v >> 24) & 0xFFu)));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dst[i] = 0u;
                }
            }
            compute_down_bk64(k0);
        }
    }
    const int n_lane = lane & 15, m_half = lane >> 4;
#pragma unroll
    for (int tm = 0; tm < MTiles; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int out_n = n0 + wn * 32 + tn * 16 + n_lane;
            if (out_n < w.rows)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int cid = cons_ids[wm * (BM / 2) + tm * 16 + 2 * i + m_half];
                    if (cid >= 0) {
                        eo_bf16[size_t(cid) * w.rows + out_n] = f32_to_bf16_rne(acc[tm][tn][i]);
                    }
                }
        }
}

[[maybe_unused]] static __global__ void combine_bf16_vec_kernel(float * __restrict__ residual,
                                                                const uint16_t * __restrict__ eo_bf16,
                                                                const float * __restrict__ weights,
                                                                int rows) {
    const int i8  = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (i8 >= 256 || row >= rows) {
        return;
    }
    const float * w_row  = weights + size_t(row) * 8;
    float         acc[8] = {};
    const uint4 * base   = reinterpret_cast<const uint4 *>(eo_bf16 + size_t(row) * 8 * 2048 + i8 * 8);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float    w    = w_row[k];
        const uint4    u    = base[size_t(k) * 256];
        const uint32_t v[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[2 * j + 0] = fmaf(__uint_as_float((v[j] & 0xFFFFu) << 16), w, acc[2 * j + 0]);
            acc[2 * j + 1] = fmaf(__uint_as_float(v[j] & 0xFFFF0000u), w, acc[2 * j + 1]);
        }
    }
    float4 * rp = reinterpret_cast<float4 *>(residual + size_t(row) * 2048 + i8 * 8);
    float4   r0 = rp[0], r1 = rp[1];
    r0.x += acc[0];
    r0.y += acc[1];
    r0.z += acc[2];
    r0.w += acc[3];
    r1.x += acc[4];
    r1.y += acc[5];
    r1.z += acc[6];
    r1.w += acc[7];
    rp[0] = r0;
    rp[1] = r1;
}

// ============================================================================
// High-Speed BK=64 BF16 WMMA Routed MoE GEMM (BN=64 x BM=32/64, 128 threads)
//   - AccumResidual == false: writes y[cid * N + out_n] = acc (unit tests / standalone)
//   - AccumResidual == true : weighted atomicAdd into residual[(cid>>3) * N + out_n]
//     (eliminates 5.37 GB fb->eo write + 5.37 GB combine_experts read = ~50 ms saved!)
// ============================================================================
template <int Type, bool SeparateInputs, bool AccumResidual, int BM>
__global__ __launch_bounds__(128) void moe_bf16_wmma_64_bk64(Matrix w,
                                                             const uint16_t * __restrict__ x_bf16,
                                                             float * __restrict__ y,
                                                             const float * __restrict__ weights,
                                                             const MoERouting * routing) {
    static_assert(BM == 32 || BM == 64);
    const int tile_idx = int(blockIdx.y);
    if (tile_idx >= routing->num_tiles) {
        return;
    }
    const MoETile tile = routing->tiles[tile_idx];
    const int     n0 = int(blockIdx.x) * 64, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int     wn = wave & 1, wm = wave >> 1;

    __shared__ uint16_t w_s[64][72];
    __shared__ uint16_t x_s[BM][72];
    __shared__ int      cons_ids[BM];
    __shared__ float    cons_w[BM];
    if (tid < BM) {
        const int cid = (tid < tile.count) ? routing->sorted_consumers[tile.start + tid] : -1;
        cons_ids[tid] = cid;
        if constexpr (AccumResidual) {
            cons_w[tid] = (cid >= 0) ? weights[cid] : 0.0f;
        }
    }
    __syncthreads();

    constexpr int         MTiles         = BM / 32;
    F8                    acc[MTiles][2] = {};
    const unsigned char * w_base = static_cast<const unsigned char *>(w.data) + size_t(tile.expert) * w.expert_stride;
    const int             l16    = lane & 15;

    for (int k0 = 0; k0 < w.cols; k0 += 64) {
        load_w_tile_64x64_bf16<Type>(w_base, w.cols, w.rows, n0, k0, w_s);
        if constexpr (BM == 32) {
            const int r = tid >> 2, q4 = tid & 3, cid = cons_ids[r];
            uint4 *   xd = reinterpret_cast<uint4 *>(&x_s[r][q4 * 16]);
            if (cid >= 0) {
                const int     in_row = SeparateInputs ? cid : (cid >> 3);
                const uint4 * xs     = reinterpret_cast<const uint4 *>(x_bf16 + size_t(in_row) * w.cols + k0 + q4 * 16);
                xd[0]                = xs[0];
                xd[1]                = xs[1];
            } else {
                xd[0] = make_uint4(0, 0, 0, 0);
                xd[1] = make_uint4(0, 0, 0, 0);
            }
        } else {
            const int r = tid >> 1, g2 = tid & 1, cid = cons_ids[r];
            uint4 *   xd = reinterpret_cast<uint4 *>(&x_s[r][g2 * 32]);
            if (cid >= 0) {
                const int     in_row = SeparateInputs ? cid : (cid >> 3);
                const uint4 * xs     = reinterpret_cast<const uint4 *>(x_bf16 + size_t(in_row) * w.cols + k0 + g2 * 32);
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
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const B16 a0 = *reinterpret_cast<const B16 *>(&w_s[wn * 32 + 0 + l16][ks]);
            const B16 a1 = *reinterpret_cast<const B16 *>(&w_s[wn * 32 + 16 + l16][ks]);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int tm = 0; tm < MTiles; ++tm) {
                const B16 b = *reinterpret_cast<const B16 *>(&x_s[wm * (BM / 2) + tm * 16 + l16][ks]);
                acc[tm][0]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a0, acc[tm][0]);
                acc[tm][1]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a1, acc[tm][1]);
            }
        }
        __syncthreads();
    }
    const int n_lane = lane & 15, m_half = lane >> 4;
#pragma unroll
    for (int tm = 0; tm < MTiles; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int out_n = n0 + wn * 32 + tn * 16 + n_lane;
            if (out_n < w.rows)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int slot = wm * (BM / 2) + tm * 16 + 2 * i + m_half;
                    const int cid  = cons_ids[slot];
                    if (cid >= 0) {
                        if constexpr (AccumResidual) {
                            atomicAdd(&y[size_t(cid >> 3) * w.rows + out_n], acc[tm][tn][i] * cons_w[slot]);
                        } else {
                            y[size_t(cid) * w.rows + out_n] = acc[tm][tn][i];
                        }
                    }
                }
        }
}

// ============================================================================
// Batched Auxiliary Kernels (BF16 activation path)
// ============================================================================

static __global__ void f32_to_bf16_vec_kernel(const float * src, uint16_t * dst, int count4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count4) {
        const float4 f  = reinterpret_cast<const float4 *>(src)[i];
        uint32_t *   dp = reinterpret_cast<uint32_t *>(dst) + size_t(i) * 2;
        dp[0]           = pack_bf16x2_rne(f.x, f.y);
        dp[1]           = pack_bf16x2_rne(f.z, f.w);
    }
}

static __global__ void silu_mul_to_bf16_kernel(const float * gate, const float * up, uint16_t * out_bf16, int count4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count4) {
        const float4 g  = reinterpret_cast<const float4 *>(gate)[i];
        const float4 u  = reinterpret_cast<const float4 *>(up)[i];
        const float  y0 = (g.x / (1.0f + expf(-g.x))) * u.x;
        const float  y1 = (g.y / (1.0f + expf(-g.y))) * u.y;
        const float  y2 = (g.z / (1.0f + expf(-g.z))) * u.z;
        const float  y3 = (g.w / (1.0f + expf(-g.w))) * u.w;
        uint32_t *   dp = reinterpret_cast<uint32_t *>(out_bf16) + size_t(i) * 2;
        dp[0]           = pack_bf16x2_rne(y0, y1);
        dp[1]           = pack_bf16x2_rne(y2, y3);
    }
}

static __global__ __launch_bounds__(256) void norm_to_bf16_kernel(const float * __restrict__ x,
                                                                  const float * __restrict__ w,
                                                                  float * __restrict__ y_f32,
                                                                  uint16_t * __restrict__ y_bf16) {
    __shared__ float scratch[8];
    const int        tid  = int(threadIdx.x);
    const int        lane = tid & 31;
    const int        wave = tid >> 5;
    const size_t     base = size_t(blockIdx.x) * 2048;
    const float4     a    = reinterpret_cast<const float4 *>(x + base)[tid];
    const float4     b    = reinterpret_cast<const float4 *>(x + base)[tid + 256];
    float            sum  = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, a.w * a.w)));
    sum                   = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, sum))));
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        sum += __shfl_xor(sum, d, 32);
    }
    if (!lane) {
        scratch[wave] = sum;
    }
    __syncthreads();
    sum = (lane < 8) ? scratch[lane] : 0.f;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        sum += __shfl_xor(sum, d, 32);
    }
    const float  sc = rsqrtf(sum / 2048.f + 1.e-6f);
    const float4 wa = reinterpret_cast<const float4 *>(w)[tid];
    const float4 wb = reinterpret_cast<const float4 *>(w)[tid + 256];
    const float4 ra = make_float4((sc * a.x) * wa.x, (sc * a.y) * wa.y, (sc * a.z) * wa.z, (sc * a.w) * wa.w);
    const float4 rb = make_float4((sc * b.x) * wb.x, (sc * b.y) * wb.y, (sc * b.z) * wb.z, (sc * b.w) * wb.w);
    if (y_f32) {
        reinterpret_cast<float4 *>(y_f32 + base)[tid]       = ra;
        reinterpret_cast<float4 *>(y_f32 + base)[tid + 256] = rb;
    }
    if (y_bf16) {
        uint2 * bp    = reinterpret_cast<uint2 *>(y_bf16 + base);
        bp[tid]       = make_uint2(pack_bf16x2_rne(ra.x, ra.y), pack_bf16x2_rne(ra.z, ra.w));
        bp[tid + 256] = make_uint2(pack_bf16x2_rne(rb.x, rb.y), pack_bf16x2_rne(rb.z, rb.w));
    }
}

[[maybe_unused]] static __global__ void route_topk_batch_kernel(const float * logits, int * ids, float * weights) {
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

// Fast 1-wave-per-token dot product for SharedRouter (N=1, K=2048, F32 weights x BF16 activations).
// Eliminates launching 64x64 WMMA with 63 zero-padded rows!
static __global__ __launch_bounds__(256) void shared_router_dot_kernel(const float * __restrict__ w,
                                                                       const uint16_t * __restrict__ x_bf16,
                                                                       float * __restrict__ out,
                                                                       int tokens) {
    const int tok  = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (tok >= tokens) {
        return;
    }
    const uint4 *  xp  = reinterpret_cast<const uint4 *>(x_bf16 + size_t(tok) * 2048);
    const float4 * wp  = reinterpret_cast<const float4 *>(w);
    float          acc = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int    idx = it * 32 + lane;
        const uint4  xv  = xp[idx];
        const float4 w0  = wp[idx * 2 + 0];
        const float4 w1  = wp[idx * 2 + 1];
        acc              = fmaf(__uint_as_float((xv.x & 0xFFFFu) << 16), w0.x, acc);
        acc              = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), w0.y, acc);
        acc              = fmaf(__uint_as_float((xv.y & 0xFFFFu) << 16), w0.z, acc);
        acc              = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), w0.w, acc);
        acc              = fmaf(__uint_as_float((xv.z & 0xFFFFu) << 16), w1.x, acc);
        acc              = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), w1.y, acc);
        acc              = fmaf(__uint_as_float((xv.w & 0xFFFFu) << 16), w1.z, acc);
        acc              = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), w1.w, acc);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        acc += __shfl_xor(acc, m, 32);
    }
    if (lane == 0) {
        out[tok] = acc;
    }
}

[[maybe_unused]] static __global__ void moe_build_routing_kernel(const int *  ids,
                                                                 int          rows,
                                                                 MoERouting * r,
                                                                 int          tile_m = 64) {
    const int tid   = threadIdx.x;
    const int pairs = rows * TopK;

    __shared__ int counts[MaxExperts];
    __shared__ int cursors[MaxExperts];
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
            cursors[e]    = sum;
            for (int m = 0; m < c; m += tile_m) {
                const int cnt = (c - m < tile_m) ? (c - m) : tile_m;
                r->tiles[tiles++] =
                    MoETile{ static_cast<uint16_t>(e), static_cast<uint16_t>(sum + m), static_cast<uint16_t>(cnt), 0 };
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
            const int dst            = atomicAdd(&cursors[e], 1);
            r->sorted_consumers[dst] = i;
        }
    }
}

// ============================================================================
// Host Launch Helpers
// ============================================================================

inline void cast_f32_to_bf16(const float * src, uint16_t * dst, int count, hipStream_t stream = nullptr) {
    const int n4 = count / 4;
    f32_to_bf16_vec_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(src, dst, n4);
}

inline void silu_mul_to_bf16(const float * gate,
                             const float * up,
                             uint16_t *    dst,
                             int           count,
                             hipStream_t   stream = nullptr) {
    const int n4 = count / 4;
    silu_mul_to_bf16_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(gate, up, dst, n4);
}

inline void norm_to_bf16(const float * x,
                         const float * w,
                         float *       y_f32,
                         uint16_t *    y_bf16,
                         int           rows,
                         hipStream_t   stream = nullptr) {
    norm_to_bf16_kernel<<<rows, 256, 0, stream>>>(x, w, y_f32, y_bf16);
}

template <int Epilogue = 0>
inline void dense_gemm_bf16(Matrix           w,
                            const uint16_t * x_bf16,
                            float *          y,
                            int              tokens,
                            const float *    gate   = nullptr,
                            hipStream_t      stream = nullptr) {
    if constexpr (Epilogue == 0) {
        if (w.type == 0 && w.rows == 1 && w.cols == 2048) {
            shared_router_dot_kernel<<<(tokens + 7) / 8, 256, 0, stream>>>(static_cast<const float *>(w.data), x_bf16,
                                                                           y, tokens);
            return;
        }
    }
    if (w.rows < 512 || tokens <= 64) {
        const dim3 grid((w.rows + 63) / 64, (tokens + 63) / 64);
        switch (w.type) {
            case 0:
                dense_bf16_wmma_64x64<0, Epilogue><<<grid, 128, 0, stream>>>(w, x_bf16, y, gate, tokens);
                break;
            case 8:
                dense_bf16_wmma_64x64<8, Epilogue><<<grid, 128, 0, stream>>>(w, x_bf16, y, gate, tokens);
                break;
            case 100:
                dense_bf16_wmma_64x64<100, Epilogue><<<grid, 128, 0, stream>>>(w, x_bf16, y, gate, tokens);
                break;
            case 101:
                dense_bf16_wmma_64x64<101, Epilogue><<<grid, 128, 0, stream>>>(w, x_bf16, y, gate, tokens);
                break;
            case 12:
                dense_bf16_wmma_64x64<12, Epilogue><<<grid, 128, 0, stream>>>(w, x_bf16, y, gate, tokens);
                break;
            case 13:
                dense_bf16_wmma_64x64<13, Epilogue><<<grid, 128, 0, stream>>>(w, x_bf16, y, gate, tokens);
                break;
            case 14:
                dense_bf16_wmma_64x64<14, Epilogue><<<grid, 128, 0, stream>>>(w, x_bf16, y, gate, tokens);
                break;
            default:
                throw std::invalid_argument("unsupported prefill_fast dense matrix type");
        }
        return;
    }
    const dim3 grid((w.rows + 127) / 128, (tokens + 127) / 128);
    switch (w.type) {
        case 0:
            dense_bf16_wmma_128x128<0, Epilogue><<<grid, 256, 0, stream>>>(w, x_bf16, y, gate, tokens);
            break;
        case 8:
            dense_bf16_wmma_128x128<8, Epilogue><<<grid, 256, 0, stream>>>(w, x_bf16, y, gate, tokens);
            break;
        case 100:
            dense_bf16_wmma_128x128<100, Epilogue><<<grid, 256, 0, stream>>>(w, x_bf16, y, gate, tokens);
            break;
        case 101:
            dense_bf16_wmma_128x128<101, Epilogue><<<grid, 256, 0, stream>>>(w, x_bf16, y, gate, tokens);
            break;
        case 12:
            dense_bf16_wmma_128x128<12, Epilogue><<<grid, 256, 0, stream>>>(w, x_bf16, y, gate, tokens);
            break;
        case 13:
            dense_bf16_wmma_128x128<13, Epilogue><<<grid, 256, 0, stream>>>(w, x_bf16, y, gate, tokens);
            break;
        case 14:
            dense_bf16_wmma_128x128<14, Epilogue><<<grid, 256, 0, stream>>>(w, x_bf16, y, gate, tokens);
            break;
        default:
            throw std::invalid_argument("unsupported prefill_fast dense matrix type");
    }
}

inline void moe_gate_up_silu_bf16(Matrix             w_gate,
                                  Matrix             w_up,
                                  const uint16_t *   x_bf16,
                                  uint16_t *         ea_bf16,
                                  const MoERouting * routing,
                                  int                max_tiles,
                                  int                tile_m = 64,
                                  hipStream_t        stream = nullptr) {
    if (w_gate.type != w_up.type) {
        throw std::invalid_argument("mismatched ExpertGate/ExpertUp matrix types");
    }
    const dim3 grid((w_gate.rows + 63) / 64, max_tiles);
    if (tile_m <= 32) {
        switch (w_gate.type) {
            case 8:
                moe_gate_up_silu_bf16_64<8, 32><<<grid, 256, 0, stream>>>(w_gate, w_up, x_bf16, ea_bf16, routing);
                break;
            case 12:
                moe_gate_up_silu_bf16_64<12, 32><<<grid, 256, 0, stream>>>(w_gate, w_up, x_bf16, ea_bf16, routing);
                break;
            case 13:
                moe_gate_up_silu_bf16_64<13, 32><<<grid, 256, 0, stream>>>(w_gate, w_up, x_bf16, ea_bf16, routing);
                break;
            case 14:
                moe_gate_up_silu_bf16_64<14, 32><<<grid, 256, 0, stream>>>(w_gate, w_up, x_bf16, ea_bf16, routing);
                break;
            default:
                throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
        }
        return;
    }
    switch (w_gate.type) {
        case 8:
            moe_gate_up_silu_bf16_64<8, 64><<<grid, 256, 0, stream>>>(w_gate, w_up, x_bf16, ea_bf16, routing);
            break;
        case 12:
            moe_gate_up_silu_bf16_64<12, 64><<<grid, 256, 0, stream>>>(w_gate, w_up, x_bf16, ea_bf16, routing);
            break;
        case 13:
            moe_gate_up_silu_bf16_64<13, 64><<<grid, 256, 0, stream>>>(w_gate, w_up, x_bf16, ea_bf16, routing);
            break;
        case 14:
            moe_gate_up_silu_bf16_64<14, 64><<<grid, 256, 0, stream>>>(w_gate, w_up, x_bf16, ea_bf16, routing);
            break;
        default:
            throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
    }
}

inline void moe_down_to_bf16(Matrix             w,
                             const uint16_t *   x_bf16,
                             uint16_t *         eo_bf16,
                             const MoERouting * routing,
                             int                max_tiles,
                             int                tile_m = 64,
                             hipStream_t        stream = nullptr) {
    const dim3 grid((w.rows + 127) / 128, max_tiles);
    if (tile_m <= 32) {
        switch (w.type) {
            case 8:
                moe_down_bf16_128_bk64<8, 32><<<grid, 256, 0, stream>>>(w, x_bf16, eo_bf16, routing);
                break;
            case 12:
                moe_down_bf16_128_bk64<12, 32><<<grid, 256, 0, stream>>>(w, x_bf16, eo_bf16, routing);
                break;
            case 13:
                moe_down_bf16_128_bk64<13, 32><<<grid, 256, 0, stream>>>(w, x_bf16, eo_bf16, routing);
                break;
            case 14:
                moe_down_bf16_128_bk64<14, 32><<<grid, 256, 0, stream>>>(w, x_bf16, eo_bf16, routing);
                break;
            default:
                throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
        }
        return;
    }
    switch (w.type) {
        case 8:
            moe_down_bf16_128_bk64<8, 64><<<grid, 256, 0, stream>>>(w, x_bf16, eo_bf16, routing);
            break;
        case 12:
            moe_down_bf16_128_bk64<12, 64><<<grid, 256, 0, stream>>>(w, x_bf16, eo_bf16, routing);
            break;
        case 13:
            moe_down_bf16_128_bk64<13, 64><<<grid, 256, 0, stream>>>(w, x_bf16, eo_bf16, routing);
            break;
        case 14:
            moe_down_bf16_128_bk64<14, 64><<<grid, 256, 0, stream>>>(w, x_bf16, eo_bf16, routing);
            break;
        default:
            throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
    }
}

template <bool AccumResidual = false>
inline void moe_gemm_bf16(Matrix             w,
                          const uint16_t *   x_bf16,
                          float *            y,
                          const float *      weights,
                          const MoERouting * routing,
                          int                max_tiles,
                          bool               separate_inputs,
                          int                tile_m = 64,
                          hipStream_t        stream = nullptr) {
    const dim3 grid((w.rows + 63) / 64, max_tiles);
    if (tile_m <= 32) {
        if (separate_inputs) {
            switch (w.type) {
                case 8:
                    moe_bf16_wmma_64_bk64<8, true, AccumResidual, 32>
                        <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                    break;
                case 12:
                    moe_bf16_wmma_64_bk64<12, true, AccumResidual, 32>
                        <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                    break;
                case 13:
                    moe_bf16_wmma_64_bk64<13, true, AccumResidual, 32>
                        <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                    break;
                case 14:
                    moe_bf16_wmma_64_bk64<14, true, AccumResidual, 32>
                        <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                    break;
                default:
                    throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
            }
        } else {
            switch (w.type) {
                case 8:
                    moe_bf16_wmma_64_bk64<8, false, AccumResidual, 32>
                        <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                    break;
                case 12:
                    moe_bf16_wmma_64_bk64<12, false, AccumResidual, 32>
                        <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                    break;
                case 13:
                    moe_bf16_wmma_64_bk64<13, false, AccumResidual, 32>
                        <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                    break;
                case 14:
                    moe_bf16_wmma_64_bk64<14, false, AccumResidual, 32>
                        <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                    break;
                default:
                    throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
            }
        }
        return;
    }
    if (separate_inputs) {
        switch (w.type) {
            case 8:
                moe_bf16_wmma_64_bk64<8, true, AccumResidual, 64>
                    <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                break;
            case 12:
                moe_bf16_wmma_64_bk64<12, true, AccumResidual, 64>
                    <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                break;
            case 13:
                moe_bf16_wmma_64_bk64<13, true, AccumResidual, 64>
                    <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                break;
            case 14:
                moe_bf16_wmma_64_bk64<14, true, AccumResidual, 64>
                    <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                break;
            default:
                throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
        }
    } else {
        switch (w.type) {
            case 8:
                moe_bf16_wmma_64_bk64<8, false, AccumResidual, 64>
                    <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                break;
            case 12:
                moe_bf16_wmma_64_bk64<12, false, AccumResidual, 64>
                    <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                break;
            case 13:
                moe_bf16_wmma_64_bk64<13, false, AccumResidual, 64>
                    <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                break;
            case 14:
                moe_bf16_wmma_64_bk64<14, false, AccumResidual, 64>
                    <<<grid, 128, 0, stream>>>(w, x_bf16, y, weights, routing);
                break;
            default:
                throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
        }
    }
}

}  // namespace gungnir::prefill_fast
