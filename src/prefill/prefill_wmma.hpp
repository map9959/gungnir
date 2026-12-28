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
#include <type_traits>

namespace gungnir::prefill_fast {

using B16 = short __attribute__((ext_vector_type(16)));
using F8  = float __attribute__((ext_vector_type(8)));

struct U32x8 {
    uint32_t v[8];
};

struct U4x2 {
    uint4 lo;
    uint4 hi;
};

inline constexpr int MaxBlockRows = 8192;
inline constexpr int MaxExperts   = 256;
inline constexpr int TopK         = 8;
inline constexpr int MaxPairs     = MaxBlockRows * TopK;
inline constexpr int MaxMoETiles  = MaxExperts + MaxPairs / 32;
// Only nonempty tiles store a start. The one-past-end offset stays in int.
static_assert(MaxPairs - 1 <= 65535);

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

// Temporary [K/32][row][32] tiles, consumed only by the packed WMMA path.
// Two threads convert one native Q8 block with the same RNE as inline decode.
// A paired tile alternates 16 gate and 16 up channels so that each wave
// can apply SwiGLU directly to its two FP32 accumulators.
template <bool Paired = false> static __global__ void pack_q8_weight_tiles(Matrix w, uint16_t * dst, Matrix up) {
    const int    t = blockIdx.x * 256 + threadIdx.x, r = (t / 2) % w.rows, k = t / (2 * w.rows), h = t & 1;
    const int    row = Paired ? (r / 32) * 16 + r % 16 : r;
    const auto * p =
        static_cast<const unsigned char *>(Paired && (r & 16) ? up.data : w.data) + (row * (w.cols / 32) + k) * 34;
    uint16_t     scale;
    std::memcpy(&scale, p, 2);
    const float d = __half2float(__ushort_as_half(scale));
    uint32_t    q[4], a[8];
    std::memcpy(q, p + 2 + h * 16, 16);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t v = q[i];
        a[2 * i]         = pack_bf16x2_rne(d * float(int8_t(v)), d * float(int8_t(v >> 8)));
        a[2 * i + 1]     = pack_bf16x2_rne(d * float(int8_t(v >> 16)), d * float(int8_t(v >> 24)));
    }
    std::memcpy(dst + t * 16, a, sizeof(a));
}

static __global__ void pack_activation_tiles(const uint16_t * x, uint16_t * dst, int tokens, int cols) {
    const int t = blockIdx.x * 256 + threadIdx.x, m = t / (cols / 8), k = t % (cols / 8);
    if (m < tokens) {
        reinterpret_cast<uint4 *>(dst)[(k / 4 * tokens + m) * 4 + k % 4] = reinterpret_cast<const uint4 *>(x)[t];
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
//   4 = paired packed gate/up -> BF16 SwiGLU
// ============================================================================
template <int  Type,
          int  Epilogue,
          bool Prefetch    = false,
          bool PackedX     = false,
          int  TileM       = 128,
          bool EarlyDecode = false,
          bool PackedW     = false>
__global__ __launch_bounds__(256) void dense_bf16_wmma_128x128(
    Matrix w,
    const uint16_t * __restrict__ x_bf16,
    std::conditional_t<Epilogue == 4, uint16_t, float> * __restrict__ y,
    const float * __restrict__ gate,
    int tokens) {
    // Q8 register prefetch needs only one LDS stage (20 KiB).
    __shared__ uint16_t w_s[Prefetch ? 1 : 2][128][40];
    static_assert(TileM == 128 || (TileM == 64 && Prefetch));
    static_assert(!EarlyDecode || (Prefetch && TileM == 128));
    constexpr int       WaveM = TileM / 2;
    __shared__ uint16_t x_s[Prefetch ? 1 : 2][TileM][40];

    // 2D MALL/L2-aware block swizzle:
    //   - For K>=4096 (X=32MB at M=4096), tile M in chunks of MH=16 (<=16MB X fits in 32MiB MALL) and W=4 (~2.2MB W in L2).
    //   - For K<=2048 (X<=16MB even at M=4096), keep MH=32 so W is streamed ONCE across all 4096 tokens with W=8!
    const int W     = (w.cols >= 4096) ? 4 : 8;
    const int MH    = (w.cols >= 4096 ? 2048 : 4096) / TileM;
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
    const int m0   = bm * TileM;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wn   = wave & 3;
    const int wm   = wave >> 2;

    F8 acc[WaveM / 16][2] = {};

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
            B16       b[WaveM / 16];
#pragma unroll
            for (int tm = 0; tm < WaveM / 16; ++tm) {
                b[tm] = *reinterpret_cast<const B16 *>(&x_s[buf][wm * WaveM + tm * 16 + l16][ks]);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int tm = 0; tm < WaveM / 16; ++tm) {
                acc[tm][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[tm], a0, acc[tm][0]);
                acc[tm][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[tm], a1, acc[tm][1]);
            }
        }
    };

    // PackedX stores contiguous [K/32][tokens][32] tiles from the GDN scan.
    static_assert(!PackedX || Prefetch);
    if constexpr (PackedW) {
        static_assert(Prefetch && PackedX && TileM == 128 && (Epilogue == 0 || Epilogue == 3 || Epilogue == 4) &&
                      Type == 30);
        // All N tiles are complete. Clamp only the final token tile, whose
        // excess rows are discarded in the epilogue.
        const auto * wp = reinterpret_cast<const uint4 *>(w_base) + (n0 + r128) * 4 + half * 2;
        const auto * xp = reinterpret_cast<const uint4 *>(x_bf16) + min(tok, tokens - 1) * 4 + half * 2;
        auto *       xd = reinterpret_cast<uint4 *>(&x_s[0][r128][half * 16]);
        auto *       wd = reinterpret_cast<uint4 *>(&w_s[0][r128][half * 16]);
        for (int k = 0; k < w.cols; k += 32) {
            const int   wi = (k / 8) * w.rows, xi = (k / 8) * tokens;
            const uint4 a = wp[wi], b = wp[wi + 1], c = xp[xi], d = xp[xi + 1];
            __builtin_amdgcn_sched_barrier(0);
            if (k != 0) {
                compute_stage(0);
                __syncthreads();
            }
            xd[0] = c;
            xd[1] = d;
            wd[0] = a;
            wd[1] = b;
            __syncthreads();
        }
        compute_stage(0);
    } else if constexpr (Prefetch) {
        static_assert(Type == 8);
        // Clamp inactive rows so VMEM can issue without divergent branches.
        // The epilogue discards all outputs that depend on those rows.
        const auto *  wp    = w_base + size_t(min(n0 + r128, w.rows - 1)) * (w.cols >> 5) * 34;
        // Share each activation row across four loaders on the smaller tile.
        constexpr int LoadX = TileM * 32 / 256;
        const int     xr = tid / (32 / LoadX), xc = tid % (32 / LoadX) * LoadX;
        const auto *  xp = x_bf16 + size_t(min(m0 + xr, tokens - 1)) * (PackedX ? 32 : w.cols) + xc;
        auto *        xd = reinterpret_cast<uint4 *>(&x_s[0][xr][xc]);
        auto *        wd = reinterpret_cast<uint32_t *>(&w_s[0][r128][half * 16]);
        for (int k = 0; k < w.cols; k += 32) {
            const auto * p = wp + (k >> 5) * 34;
            uint32_t     q[4];
            std::memcpy(q, p + 2 + half * 16, 16);
            uint16_t scale;
            std::memcpy(&scale, p, 2);
            const auto * xs = reinterpret_cast<const uint4 *>(xp + size_t(k) * (PackedX ? tokens : 1));
            const uint4  x0 = xs[0];
            uint4        x1;
            if constexpr (LoadX == 16) {
                x1 = xs[1];
            }
            __builtin_amdgcn_sched_barrier(0);
            if (k != 0) {
                compute_stage(0);
                if constexpr (!EarlyDecode) {
                    __syncthreads();
                }
            }
            if constexpr (!EarlyDecode) {
                xd[0] = x0;
                if constexpr (LoadX == 16) {
                    xd[1] = x1;
                }
            }
            uint32_t    decoded[8];
            auto *      dst = EarlyDecode ? decoded : wd;
            const float d   = __half2float(__ushort_as_half(scale));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v = q[i];
                dst[2 * i]       = pack_bf16x2_rne(d * float(int8_t(v)), d * float(int8_t(v >> 8)));
                dst[2 * i + 1]   = pack_bf16x2_rne(d * float(int8_t(v >> 16)), d * float(int8_t(v >> 24)));
            }
            if constexpr (EarlyDecode) {
                // Finish conversion before the LDS reuse barrier. The previous
                // tile is still live until every wave has consumed it.
                __builtin_amdgcn_sched_barrier(0);
                if (k != 0) {
                    __syncthreads();
                }
                xd[0] = x0;
                xd[1] = x1;
                std::memcpy(wd, decoded, sizeof(decoded));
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
    for (int tm = 0; tm < WaveM / 16; ++tm) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int out_m = m0 + wm * WaveM + tm * 16 + 2 * i + m_half;
            if (out_m < tokens) {
                float sig = 1.0f;
                if constexpr (Epilogue == 2 || Epilogue == 3) {
                    sig = 1.0f / (1.0f + expf(-gate[out_m]));
                }
#pragma unroll
                for (int tn = 0; tn < 2; ++tn) {
                    const int out_n = n0 + wn * 32 + tn * 16 + n_lane;
                    if (PackedW || out_n < w.rows) {
                        const size_t pos = size_t(out_m) * w.rows + out_n;
                        if constexpr (Epilogue == 4) {
                            static_assert(PackedW);
                            if (tn == 0) {
                                const float g = acc[tm][0][i];
                                y[out_m * (w.rows / 2) + n0 / 2 + wn * 16 + n_lane] =
                                    f32_to_bf16_rne((g / (1.f + expf(-g))) * acc[tm][1][i]);
                            }
                        } else if constexpr (Epilogue == 0) {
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

// X is already in K32 tiles and stays live through shared gate/up.
inline void packed_router(Matrix w, const uint16_t * x, uint16_t * weights, float * y, int tokens, hipStream_t stream) {
    pack_activation_tiles<<<256, 256, 0, stream>>>(static_cast<const uint16_t *>(w.data), weights, 256, 2048);
    w.data = weights;
    dense_bf16_wmma_128x128<30, 0, true, true, 128, false, true>
        <<<dim3(2, (tokens + 127) / 128), 256, 0, stream>>>(w, x, y, nullptr, tokens);
}

// Both Q8 matrices are [512, 2048]. Expand next to the packed input
// or into separate scratch when HC wrote K32 tiles directly.
inline void shared_packed_q8(Matrix           gate,
                             Matrix           up,
                             const uint16_t * x,
                             uint16_t *       weights,
                             uint16_t *       out,
                             int              tokens,
                             hipStream_t      stream) {
    gate.rows *= 2;
    pack_q8_weight_tiles<true><<<512, 256, 0, stream>>>(gate, weights, up);
    gate.data = weights;
    gate.type = 30;
    dense_bf16_wmma_128x128<30, 4, true, true, 128, false, true>
        <<<dim3(8, (tokens + 127) / 128), 256, 0, stream>>>(gate, x, out, nullptr, tokens);
}

// Reuse the shared gate/up scratch for [2048, 512] shared down.
inline void shared_down_packed_q8(Matrix           down,
                                  const uint16_t * x,
                                  uint16_t *       scratch,
                                  float *          out,
                                  const float *    router,
                                  int              tokens,
                                  hipStream_t      stream) {
    uint16_t * weights = scratch + tokens * 512;
    pack_q8_weight_tiles<<<256, 256, 0, stream>>>(down, weights, Matrix{});
    pack_activation_tiles<<<(tokens + 3) / 4, 256, 0, stream>>>(x, scratch, tokens, 512);
    down.data = weights;
    down.type = 30;
    dense_bf16_wmma_128x128<30, 3, true, true, 128, false, true>
        <<<dim3(16, (tokens + 127) / 128), 256, 0, stream>>>(down, scratch, out, router, tokens);
}

// Native row-major BF16, K=2048. The 256-column router only has two
// column tiles at 128x128. Use 32x64 for more independent CTAs, and
// 64x128 on the 512-column indexer to amortize the activation reads.
template <int Rows>
__global__ __launch_bounds__(Rows / 2) void dense_narrow_bf16(Matrix w,
                                                              const uint16_t * __restrict__ x,
                                                              float * __restrict__ y,
                                                              int tokens) {
    static_assert(Rows == 256 || Rows == 512);
    using Vec       = unsigned __attribute__((ext_vector_type(4)));
    constexpr int M = Rows / 8, N = Rows / 4, WaveM = M / 2, Threads = Rows / 2;
    constexpr int Stride = 2048 / 8;
    // Each thread loads one K8 vector of X and two of W. The two LDS
    // stages allow the next tile to be written without a reuse barrier.
    static_assert(Threads == 4 * M && N == 2 * M);
    const int    m = blockIdx.y * M, n = blockIdx.x * N;
    const int    tid = threadIdx.x, lane = tid % 16, wm = tid / 32 / (N / 32) * WaveM, wn = tid / 32 % (N / 32) * 32;
    const auto * xp = reinterpret_cast<const Vec *>(x) + min(m + tid / 4, tokens - 1) * Stride + tid % 4;
    const auto * wp = reinterpret_cast<const Vec *>(w.data) + (n + tid / 4) * Stride + tid % 4;
    F8           acc[WaveM / 16][2] = {};
    // The 80-byte pitch preserves Vec alignment, but odd rows need
    // unaligned B16 reads (a full fragment is 32 bytes).
    alignas(16) __shared__ uint16_t tile[2][M + N][40];
    auto                compute = [&](int s) __attribute__((always_inline)) {
#pragma unroll
        for (int u = 0; u < 32; u += 16) {
            B16 a[WaveM / 16], b[2];
#pragma unroll
            for (int i = 0; i < WaveM / 16; i++) {
                __builtin_memcpy(&a[i], &tile[s][wm + i * 16 + lane][u], sizeof(B16));
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
                __builtin_memcpy(&b[j], &tile[s][M + wn + j * 16 + lane][u], sizeof(B16));
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < WaveM / 16; i++) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[j], acc[i][j]);
                }
            }
        }
    };
#pragma unroll 1
    for (int k = 0; k < w.cols; k += 32) {
        const Vec v[3] = { xp[k / 8], wp[k / 8], wp[M * Stride + k / 8] };
        __builtin_amdgcn_sched_barrier(0);
        const int stage = k / 32 % 2;
        if (k) {
            compute(stage ^ 1);
        }
#pragma unroll
        for (int i = 0; i < 3; i++) {
            __builtin_memcpy(&tile[stage][i * M + tid / 4][tid % 4 * 8], &v[i], sizeof(Vec));
        }
        __syncthreads();
    }
    compute(1);
#pragma unroll
    for (int i = 0; i < WaveM / 16; i++) {
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int t = m + wm + i * 16 + e * 2 + tid / 16 % 2;
            if (t < tokens) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    y[t * Rows + n + wn + j * 16 + lane] = acc[i][j][e];
                }
            }
        }
    }
}

// Four 64x64 waves share two K32 weight stages. Read X directly and
// prefetch the next weights into registers while computing this tile.
using PackedK8 = unsigned __attribute__((ext_vector_type(4)));

template <int N, int K>
__global__ __launch_bounds__(128) void dense_packed_64x64(const PackedK8 * w,
                                                          const PackedK8 * x,
                                                          float *          y,
                                                          int              tokens) {
    constexpr int width = N == 2048 ? 16 : 8;
    static_assert(N % (width * 128) == 0);
    // Work in bands of 16 token tiles; truncate the final band.
    const int           linear = blockIdx.x + gridDim.x * blockIdx.y;
    const int           band   = linear / (16 * gridDim.x);
    const int           h      = min(16, int(gridDim.y) - band * 16);
    const int           r      = linear % (16 * gridDim.x);
    const int           n      = (r / (width * h) * width + r % width) * 128;
    const int           m      = (band * 16 + r % (width * h) / width) * 128;
    const int           tid = threadIdx.x, lane = tid % 16, wm = tid / 64 * 64, wn = tid / 32 % 2 * 64;
    F8                  acc[4][4] = {};
    __shared__ PackedK8 tile[2][128][5];
    PackedK8            gw[4];
    auto                fetch = [&](int k) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            gw[i] = w[(k * N + n) * 4 + i * 128 + tid];
        }
    };
    auto write = [&](int k) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int p               = i * 128 + tid;
            tile[k % 2][p / 4][p % 4] = gw[i];
        }
    };
    fetch(0);
    write(0);
    __syncthreads();
#pragma unroll 1
    for (int k = 0; k < K / 32; k++) {
        // Repeat the last valid load to keep a uniform pipeline.
        fetch(min(k + 1, K / 32 - 1));
#pragma unroll
        for (int u = 0; u < 2; u++) {
            B16 a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int t = min(m + wm + i * 16 + lane, tokens - 1);
                for (int z = 0; z < 2; z++) {
                    reinterpret_cast<PackedK8 *>(&a[i])[z] = x[(k * tokens + t) * 4 + 2 * u + z];
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                for (int z = 0; z < 2; z++) {
                    reinterpret_cast<PackedK8 *>(&b[j])[z] = tile[k % 2][wn + j * 16 + lane][2 * u + z];
                }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[j], acc[i][j]);
                }
            }
        }
        write(k + 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int t = m + wm + i * 16 + e * 2 + tid / 16 % 2;
            if (t < tokens) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    y[t * N + n + wn + j * 16 + lane] = acc[i][j][e];
                }
            }
        }
    }
}

inline constexpr int kPackedQ8Rows = 1024;

// Requires N divisible by 128 and K divisible by 32. Scratch sizes in BF16
// elements: N*K for the weights and tokens*K for the packed input.
inline void project_packed_q8(Matrix           w,
                              const uint16_t * packed_x,
                              uint16_t *       weight_tiles,
                              float *          y,
                              int              tokens,
                              hipStream_t      stream) {
    pack_q8_weight_tiles<<<w.rows * w.cols / 4096, 256, 0, stream>>>(w, weight_tiles, Matrix{});
    const dim3 grid(w.rows / 128, (tokens + 127) / 128);
    if ((tokens >= kPackedQ8Rows && tokens <= 6144) || (tokens >= 7936 && tokens <= 8192)) {
        const auto * weights = reinterpret_cast<const PackedK8 *>(weight_tiles);
        const auto * x       = reinterpret_cast<const PackedK8 *>(packed_x);
        if (w.cols == 2048 && w.rows == 8192) {
            dense_packed_64x64<8192, 2048><<<grid, 128, 0, stream>>>(weights, x, y, tokens);
            return;
        }
        if (w.cols == 2048 && w.rows == 4096) {
            dense_packed_64x64<4096, 2048><<<grid, 128, 0, stream>>>(weights, x, y, tokens);
            return;
        }
        if (w.cols == 4096 && w.rows == 2048) {
            dense_packed_64x64<2048, 4096><<<grid, 128, 0, stream>>>(weights, x, y, tokens);
            return;
        }
    }
    w.data = weight_tiles;
    w.type = 30;
    dense_bf16_wmma_128x128<30, 0, true, true, 128, false, true>
        <<<grid, 256, 0, stream>>>(w, packed_x, y, nullptr, tokens);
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

// Adjacent lanes take disjoint 16-byte halves of a packed K=64 slice.
// Each expands both nibble planes into corresponding 16-value WMMA fragments.
template <int Type>
__device__ __forceinline__ void routed_k64_fragments(const unsigned char * p,
                                                     int                   sub,
                                                     int                   half,
                                                     float                 d,
                                                     float                 dm,
                                                     uint32_t              s0,
                                                     uint32_t              s1,
                                                     uint32_t              s2,
                                                     uint16_t *            row) {
    const uint4 l = reinterpret_cast<const uint4 *>(p + (Type == 12 ? 16 : 48) + sub * 32)[half];
    uint4       h = {};
    if constexpr (Type == 13) {
        h = reinterpret_cast<const uint4 *>(p + 16)[half];
    }
    const uint32_t lo[] = { l.x, l.y, l.z, l.w }, hi[] = { h.x, h.y, h.z, h.w };
#pragma unroll
    for (int plane = 0; plane < 2; ++plane) {
        const int      g     = 2 * sub + plane;
        const int      shift = (g & 3) * 8;
        const uint32_t a = s0 >> shift, b = s1 >> shift, c = s2 >> shift;
        const float    ds  = d * float(g < 4 ? a & 63u : (c & 15u) | ((a >> 2) & 48u));
        const float    mm  = -(dm * float(g < 4 ? b & 63u : ((c >> 4) & 15u) | ((b >> 2) & 48u)));
        uint32_t *     dst = reinterpret_cast<uint32_t *>(row + 32 * plane + 16 * half);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t q = (lo[i] >> (plane * 4)) & 0x0f0f0f0fu;
            if constexpr (Type == 13) {
                q |= ((hi[i] >> g) & 0x01010101u) << 4;
            }
            dst[2 * i]     = pack_bf16x2_rne(fmaf(ds, float(q & 255u), mm), fmaf(ds, float((q >> 8) & 255u), mm));
            dst[2 * i + 1] = pack_bf16x2_rne(fmaf(ds, float((q >> 16) & 255u), mm), fmaf(ds, float(q >> 24), mm));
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
                    if constexpr (Type == 12 || Type == 13) {
                        routed_k64_fragments<Type>(p, sub, g2, d, dm, s0, s1, s2, (is_up ? u.w.wu : u.w.wg)[r64]);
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
                    if constexpr (Type == 12 || Type == 13) {
                        routed_k64_fragments<Type>(p, sub, g2, d, dm, s0, s1, s2, w_s[r128]);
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

// Each half-wave decodes one K16 fragment. For lhs=W, WMMA reads even
// channels from half 0 and odd channels from half 1. XORing the load index
// with channel parity puts the low K16 first, then xor16 supplies the high K16.
__device__ __forceinline__ B16 make_b16(uint4 lo, uint4 hi) {
    return __builtin_bit_cast(B16, U4x2{ lo, hi });
}

__device__ __forceinline__ uint4 load_u4_unaligned(const unsigned char * p) {
    uint4 v;
    std::memcpy(&v, p, 16);
    return v;
}

__device__ __forceinline__ void frag_pair_nocnd(const U32x8 & own, B16 & w0, B16 & w1) {
    U32x8 peer;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        peer.v[i] = __shfl_xor(own.v[i], 16, 32);
    }
    w0 = __builtin_bit_cast(B16, own);
    w1 = __builtin_bit_cast(B16, peer);
}

// Load one K256 Q4_K (144 B) or Q5_K (176 B) superblock slice for half-wave fc_w in {0, 1}.
template <int Type>
__device__ __forceinline__ void load_qk_sb_reg(const unsigned char * __restrict__ row_ptr,
                                               int     sb,
                                               int     fc_w,
                                               uint4 & hdr,
                                               uint4 & high,
                                               uint4   pkts[4]) {
    constexpr size_t      kSbBytes = (Type == 13) ? 176 : 144;
    const unsigned char * p        = row_ptr + size_t(sb) * kSbBytes;
    hdr                            = *reinterpret_cast<const uint4 *>(p);
    if constexpr (Type == 13) {
        high = *reinterpret_cast<const uint4 *>(p + 16 + fc_w * 16);
    } else {
        high = make_uint4(0, 0, 0, 0);
    }
    const unsigned char * q_base = p + ((Type == 13) ? 48 : 16) + fc_w * 16;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        pkts[st] = *reinterpret_cast<const uint4 *>(q_base + st * 32);
    }
}

// Decode 16 BF16 weights for Q4_K (Type=12) or Q5_K (Type=13) sub-block (stage in 0..3, part in 0..1).
template <int Type, bool GateUp, int BM>
__device__ __forceinline__ U32x8 decode_qk16_bf16(uint4 hdr, uint4 high, const uint4 pkts[4], int stage, int part) {
    const int      g     = stage * 2 + part;
    const float    d     = __half2float(__ushort_as_half(uint16_t(hdr.x & 0xFFFFu)));
    const float    dm    = __half2float(__ushort_as_half(uint16_t(hdr.x >> 16)));
    const int      shift = (g & 3) * 8;
    const uint32_t a     = hdr.y >> shift;
    const uint32_t b     = hdr.z >> shift;
    const uint32_t c     = hdr.w >> shift;
    const uint32_t sc    = (g < 4) ? (a & 63u) : ((c & 15u) | ((a >> 2) & 48u));
    const uint32_t mn    = (g < 4) ? (b & 63u) : (((c >> 4) & 15u) | ((b >> 2) & 48u));
    const float    ds = d * float(sc), mm = -dm * float(mn);
    const uint4    pkt   = pkts[stage];
    const uint32_t lo[4] = { pkt.x, pkt.y, pkt.z, pkt.w };
    const uint32_t hi[4] = { high.x, high.y, high.z, high.w };
    const int      nsh   = part * 4;
    const auto     pack  = [](float a, float b) __attribute__((always_inline)) {
        if constexpr (!GateUp && BM != 160) {
            return pack_bf16x2_rne(a, b);
        }
        uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
        ua += 0x7fffu + ((ua >> 16) & 1u);
        ub += 0x7fffu + ((ub >> 16) & 1u);
        // Concatenate the high halfwords after the same RNE bias.
        return uint32_t(__builtin_amdgcn_perm(ub, ua, 0x07060302));
    };
    U32x8 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t q = (lo[i] >> nsh) & 0x0f0f0f0fu;
        if constexpr (Type == 13) {
            q |= ((hi[i] >> g) & 0x01010101u) << 4;
        }
        if constexpr (GateUp) {
            // Keep one masked word for four v_cvt_f32_ubyte instructions.
            asm("" : "+v"(q));
        }
        out.v[2 * i]     = pack(fmaf(ds, float(q & 255u), mm), fmaf(ds, float((q >> 8) & 255u), mm));
        out.v[2 * i + 1] = pack(fmaf(ds, float((q >> 16) & 255u), mm), fmaf(ds, float(q >> 24), mm));
    }
    return out;
}

// Load one 128-element half of a Q6_K superblock (210 B) for half-wave fc_w in {0, 1} (15 weight VGPRs/lane).
__device__ __forceinline__ void load_q6k_half128_reg(const unsigned char * __restrict__ sb_ptr,
                                                     int     h128,
                                                     int     fc_w,
                                                     uint4 & ql0,
                                                     uint4 & ql1,
                                                     uint4 & qh,
                                                     uint2 & sc8,
                                                     float & d) {
    const unsigned char * ql_base = sb_ptr + h128 * 64 + fc_w * 16;
    ql0                           = load_u4_unaligned(ql_base);
    ql1                           = load_u4_unaligned(ql_base + 32);
    qh                            = load_u4_unaligned(sb_ptr + 128 + h128 * 32 + fc_w * 16);
    std::memcpy(&sc8, sb_ptr + 192 + h128 * 8, 8);
    d = fp16_at(sb_ptr + 208);
}

// Decode 16 BF16 weights for group j in 0..3 inside a Q6_K 128-element half for half-wave fc_w in {0, 1}.
__device__ __forceinline__ U32x8
decode_q6k16_bf16(uint4 ql0, uint4 ql1, uint4 qh, uint2 sc8, float d, int j, int fc_w) {
    const uint4    ql_w    = (j & 1) ? ql1 : ql0;
    const uint32_t ql_a[4] = { ql_w.x, ql_w.y, ql_w.z, ql_w.w };
    const uint32_t qh_a[4] = { qh.x, qh.y, qh.z, qh.w };
    const int      sh_l    = (j >> 1) * 4;
    const int      sh_h    = j * 2;
    const int      sc_idx  = j * 2 + fc_w;
    const uint32_t sc_word = (sc_idx < 4) ? sc8.x : sc8.y;
    const int8_t   sc_i8   = static_cast<int8_t>((sc_word >> ((sc_idx & 3) * 8)) & 0xFFu);
    const float    ds      = d * float(sc_i8);
    U32x8          out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = (ql_a[i] >> sh_l) & 0x0f0f0f0fu;
        const uint32_t hi = ((qh_a[i] >> sh_h) & 0x03030303u) << 4;
        const uint32_t q  = lo | hi;
        out.v[2 * i]      = pack_bf16x2_rne(ds * float(int(q & 255u) - 32), ds * float(int((q >> 8) & 255u) - 32));
        out.v[2 * i + 1]  = pack_bf16x2_rne(ds * float(int((q >> 16) & 255u) - 32), ds * float(int(q >> 24) - 32));
    }
    return out;
}

// Decode 16 BF16 weights from one Q8_0 32-element block (34 B) for half-wave fc_w in {0, 1}.
__device__ __forceinline__ U32x8 load_decode_q8_16_bf16(const unsigned char * __restrict__ row_ptr, int blk, int fc_w) {
    const unsigned char * p     = row_ptr + size_t(blk) * 34;
    const float           ds    = fp16_at(p);
    const uint4           q     = load_u4_unaligned(p + 2 + fc_w * 16);
    const uint32_t        qa[4] = { q.x, q.y, q.z, q.w };
    U32x8                 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = qa[i];
        out.v[2 * i]     = pack_bf16x2_rne(ds * float(int8_t(q)), ds * float(int8_t(q >> 8)));
        out.v[2 * i + 1] = pack_bf16x2_rne(ds * float(int8_t(q >> 16)), ds * float(int8_t(q >> 24)));
    }
    return out;
}

// BK=64. Each wave owns eight gate/up pairs or 16 down channels.
// Weights stay in registers; the epilogue reuses activation LDS for scatter.
template <int Type, bool GateUp, int BM, bool PackedX = false>
__global__ __launch_bounds__(256, 2) void moe_bf16_regstream(Matrix w,
                                                             Matrix w_up,
                                                             const uint16_t * __restrict__ x,
                                                             uint16_t * __restrict__ out,
                                                             const MoERouting * routing,
                                                             int                tokens = 0) {
    static_assert(!PackedX || GateUp);
    static_assert(BM == 128 || BM == 160);
    constexpr int Loads = BM / 32, Frags = BM / 16;
    const int     tile_idx = int(blockIdx.y);
    if (tile_idx >= routing->num_tiles) {
        return;
    }
    const MoETile tile = routing->tiles[tile_idx];
    const int     live = int(tile.count);
    const int     n0   = int(blockIdx.x) * (GateUp ? 64 : 128);
    const int     tid  = int(threadIdx.x);
    const int     wave = tid >> 5;
    const int     lane = tid & 31;

    const int  lane_col  = lane & 15;
    const int  half      = lane >> 4;
    const bool gate_lane = (lane_col < 8);
    const int  sub_m     = lane_col & 7;
    const int  c_half    = sub_m & 1;
    const int  c_lo      = sub_m >> 1;
    const int  ch_in_w   = c_half * 4 + c_lo;
    const int  fc_w      = half ^ (lane_col & 1);
    const int  w_base    = wave * (GateUp ? 8 : 16);
    const int  row_ch    = n0 + w_base + (GateUp ? ch_in_w : lane_col);
    const int  safe_ch   = (row_ch < w.rows) ? row_ch : (w.rows - 1);

    const int row_base = tid >> 3;  // 0..31
    const int chunk    = tid & 7;   // 0..7
    const int local_k  = chunk * 8;

    __shared__ union alignas(16) {
        uint16_t op_v[8][BM + 1][8];
        uint16_t result[GateUp ? BM : 64][GateUp ? 72 : 136];
    } u;

    int rids[Loads];
#pragma unroll
    for (int rd = 0; rd < Loads; ++rd) {
        const int row = rd * 32 + row_base;
        const int sr  = (row < live) ? row : 0;
        rids[rd]      = routing->sorted_consumers[tile.start + sr];
    }

    const int cols       = w.cols;
    const int k64_groups = cols >> 6;
    auto      read_x     = [&](int tok, int group) __attribute__((always_inline)) {
        const size_t offset = PackedX ? (size_t(2 * group + chunk / 4) * tokens + tok) * 32 + local_k % 32 :
                                                 size_t(tok) * cols + group * 64 + local_k;
        return *reinterpret_cast<const uint4 *>(x + offset);
    };
    uint4     qd[Loads];
#pragma unroll
    for (int rd = 0; rd < Loads; ++rd) {
        if (rd * 32 < live) {
            const int tok = rids[rd] >> (GateUp ? 3 : 0);
            qd[rd]        = read_x(tok, 0);
        } else {
            qd[rd] = make_uint4(0, 0, 0, 0);
        }
    }

    const unsigned char * w_base_ptr = static_cast<const unsigned char *>(!GateUp || gate_lane ? w.data : w_up.data) +
                                       size_t(tile.expert) * w.expert_stride;
    constexpr size_t      kSbBytes   = (Type == 12) ? 144 : (Type == 13) ? 176 : (Type == 14) ? 210 : 34;
    const size_t          row_stride = (Type == 8) ? (size_t(cols >> 5) * 34) : (size_t(cols >> 8) * kSbBytes);
    const unsigned char * w_row_ptr  = w_base_ptr + size_t(safe_ch) * row_stride;

    F8 acc[Frags] = {};

    auto publish_x = [&](const uint4 cur[Loads]) __attribute__((always_inline)) {
#pragma unroll
        for (int rd = 0; rd < Loads; ++rd) {
            if (rd * 32 < live) {
                const int row                                      = rd * 32 + row_base;
                *reinterpret_cast<uint4 *>(&u.op_v[chunk][row][0]) = cur[rd];
            }
        }
        __syncthreads();
    };

    auto prefetch_x = [&](int ngrp, uint4 next_qd[Loads]) __attribute__((always_inline)) {
        if (ngrp < k64_groups) {
#pragma unroll
            for (int rd = 0; rd < Loads; ++rd) {
                if (rd * 32 < live) {
                    const int tok = rids[rd] >> (GateUp ? 3 : 0);
                    next_qd[rd]   = read_x(tok, ngrp);
                }
            }
        }
    };

    auto mma_b32 = [&](const U32x8 & packed, int b32) __attribute__((always_inline)) {
        B16 w0, w1;
        frag_pair_nocnd(packed, w0, w1);
        const int fc = b32 * 4;
#pragma unroll
        for (int frag = 0; frag < Frags; ++frag) {
            __builtin_amdgcn_sched_barrier(0);
            if (frag * 16 < live) {
                const int   row = frag * 16 + lane_col;
                const uint4 q0  = *reinterpret_cast<const uint4 *>(&u.op_v[fc + 0][row][0]);
                const uint4 q1  = *reinterpret_cast<const uint4 *>(&u.op_v[fc + 1][row][0]);
                const uint4 q2  = *reinterpret_cast<const uint4 *>(&u.op_v[fc + 2][row][0]);
                const uint4 q3  = *reinterpret_cast<const uint4 *>(&u.op_v[fc + 3][row][0]);
                const B16   x0  = make_b16(q0, q1);
                const B16   x1  = make_b16(q2, q3);
                acc[frag]       = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(w0, x0, acc[frag]);
                acc[frag]       = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(w1, x1, acc[frag]);
            }
        }
    };

    if constexpr (Type == 12 || Type == 13) {
        const int nsbs = cols >> 8;
#pragma unroll 1
        for (int sb = 0; sb < nsbs; ++sb) {
            uint4 hdr, high, pkts[4];
            load_qk_sb_reg<Type>(w_row_ptr, sb, fc_w, hdr, high, pkts);
#pragma unroll
            for (int stage = 0; stage < 4; ++stage) {
                publish_x(qd);
                const U32x8 n0_pre        = decode_qk16_bf16<Type, GateUp, BM>(hdr, high, pkts, stage, 0);
                uint4       refill[Loads] = {};
                prefetch_x(sb * 4 + stage + 1, refill);
                mma_b32(n0_pre, 0);
                const U32x8 n1 = decode_qk16_bf16<Type, GateUp, BM>(hdr, high, pkts, stage, 1);
                mma_b32(n1, 1);
                __syncthreads();
#pragma unroll
                for (int rd = 0; rd < Loads; ++rd) {
                    qd[rd] = refill[rd];
                }
            }
        }
    } else if constexpr (Type == 14) {
        const int nsbs = cols >> 8;
#pragma unroll 1
        for (int sb = 0; sb < nsbs; ++sb) {
            const unsigned char * sb_ptr = w_row_ptr + size_t(sb) * 210;
#pragma unroll
            for (int h128 = 0; h128 < 2; ++h128) {
                uint4 ql0, ql1, qh;
                uint2 sc8;
                float d;
                load_q6k_half128_reg(sb_ptr, h128, fc_w, ql0, ql1, qh, sc8, d);
#pragma unroll
                for (int st = 0; st < 2; ++st) {
                    publish_x(qd);
                    const U32x8 n0_pre        = decode_q6k16_bf16(ql0, ql1, qh, sc8, d, st * 2 + 0, fc_w);
                    uint4       refill[Loads] = {};
                    prefetch_x(sb * 4 + h128 * 2 + st + 1, refill);
                    mma_b32(n0_pre, 0);
                    const U32x8 n1 = decode_q6k16_bf16(ql0, ql1, qh, sc8, d, st * 2 + 1, fc_w);
                    mma_b32(n1, 1);
                    __syncthreads();
#pragma unroll
                    for (int rd = 0; rd < Loads; ++rd) {
                        qd[rd] = refill[rd];
                    }
                }
            }
        }
    } else {
#pragma unroll 1
        for (int grp = 0; grp < k64_groups; ++grp) {
            publish_x(qd);
            const U32x8 n0_pre        = load_decode_q8_16_bf16(w_row_ptr, grp * 2 + 0, fc_w);
            uint4       refill[Loads] = {};
            prefetch_x(grp + 1, refill);
            mma_b32(n0_pre, 0);
            const U32x8 n1 = load_decode_q8_16_bf16(w_row_ptr, grp * 2 + 1, fc_w);
            mma_b32(n1, 1);
            __syncthreads();
#pragma unroll
            for (int rd = 0; rd < Loads; ++rd) {
                qd[rd] = refill[rd];
            }
        }
    }

    if constexpr (GateUp) {
        // Epilogue: in-lane SwiGLU (0 shuffles, 32/32 active lanes) -> direct BF16 hidden in u.result
        const int ch_h = w_base + half * 4;
#pragma unroll
        for (int frag = 0; frag < Frags; ++frag) {
            if (frag * 16 < live) {
                const int row = frag * 16 + lane_col;
                uint16_t  out4[4];
#pragma unroll
                for (int el = 0; el < 4; ++el) {
                    const float gv = acc[frag][el];
                    const float uv = acc[frag][el + 4];
                    out4[el]       = f32_to_bf16_rne((gv / (1.0f + expf(-gv))) * uv);
                }
                *reinterpret_cast<uint2 *>(&u.result[row][ch_h]) = *reinterpret_cast<const uint2 *>(out4);
            }
        }
        __syncthreads();

        const int oco  = chunk * 8;
        const int ocol = n0 + oco;
        if (ocol + 8 <= w.rows) {
#pragma unroll
            for (int rd = 0; rd < Loads; ++rd) {
                const int row = rd * 32 + row_base;
                if (row < live) {
                    *reinterpret_cast<uint4 *>(out + size_t(rids[rd]) * w.rows + ocol) =
                        *reinterpret_cast<const uint4 *>(&u.result[row][oco]);
                }
            }
        }
    } else {
        // Scatter in groups of at most 64 rows, reusing the LDS arena.
        const int och  = tid & 15;
        const int orb  = tid >> 4;
        const int oco  = och * 8;
        const int ocol = n0 + oco;
#pragma unroll
        for (int ho = 0; ho < (BM + 63) / 64; ++ho) {
            const int hrb = ho * 64;
            if (hrb < live) {
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int frag = ho * 4 + sub;
                    if (frag < Frags && frag * 16 < live) {
                        const int sr = sub * 16 + lane_col;
#pragma unroll
                        for (int el = 0; el < 8; ++el) {
                            const int cl     = w_base + 2 * el + half;
                            u.result[sr][cl] = f32_to_bf16_rne(acc[frag][el]);
                        }
                    }
                }
                int erids[4];
#pragma unroll
                for (int rd = 0; rd < 4; ++rd) {
                    const int row  = hrb + rd * 16 + orb;
                    const int srow = (row < live) ? row : 0;
                    erids[rd]      = routing->sorted_consumers[tile.start + srow];
                }
                __syncthreads();
                if (ocol + 8 <= w.rows) {
#pragma unroll
                    for (int rd = 0; rd < 4; ++rd) {
                        const int sr  = rd * 16 + orb;
                        const int row = hrb + sr;
                        if (row < live) {
                            *reinterpret_cast<uint4 *>(out + size_t(erids[rd]) * w.rows + ocol) =
                                *reinterpret_cast<const uint4 *>(&u.result[sr][oco]);
                        }
                    }
                }
                if ((ho + 1) * 64 < live) {
                    __syncthreads();
                }
            }
        }
    }
}

template <int BM>
inline void launch_packed_gate_up(Matrix             w,
                                  Matrix             up,
                                  const uint16_t *   x,
                                  uint16_t *         out,
                                  const MoERouting * routing,
                                  int                tiles,
                                  int                tokens,
                                  hipStream_t        stream) {
    const dim3 grid((w.rows + 63) / 64, tiles);
    if (w.type == 12) {
        moe_bf16_regstream<12, true, BM, true><<<grid, 256, 0, stream>>>(w, up, x, out, routing, tokens);
    } else if (w.type == 13) {
        moe_bf16_regstream<13, true, BM, true><<<grid, 256, 0, stream>>>(w, up, x, out, routing, tokens);
    } else {
        throw std::invalid_argument("unsupported packed gate/up matrix type");
    }
}

template <bool GateUp, int BM = 128>
inline void launch_moe_regstream(Matrix             w,
                                 Matrix             up,
                                 const uint16_t *   x,
                                 uint16_t *         out,
                                 const MoERouting * routing,
                                 int                tiles,
                                 hipStream_t        stream = nullptr) {
    constexpr int bn = GateUp ? 64 : 128;
    const dim3    grid((w.rows + bn - 1) / bn, tiles);
    switch (w.type) {
        case 8:
            moe_bf16_regstream<8, GateUp, BM><<<grid, 256, 0, stream>>>(w, up, x, out, routing);
            break;
        case 12:
            moe_bf16_regstream<12, GateUp, BM><<<grid, 256, 0, stream>>>(w, up, x, out, routing);
            break;
        case 13:
            moe_bf16_regstream<13, GateUp, BM><<<grid, 256, 0, stream>>>(w, up, x, out, routing);
            break;
        case 14:
            moe_bf16_regstream<14, GateUp, BM><<<grid, 256, 0, stream>>>(w, up, x, out, routing);
            break;
        default:
            throw std::invalid_argument("unsupported prefill_fast MoE matrix type");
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

// Fast 1-wave-per-token dot product for BF16-exact SharedRouter (N=1, K=2048, BF16 weights x BF16 activations).
// Bit-exact with shared_router_dot_kernel when F32 weights have zero low 16 bits, at half the weight traffic.
static __global__ __launch_bounds__(256) void shared_router_dot_bf16_kernel(const uint16_t * __restrict__ w,
                                                                            const uint16_t * __restrict__ x_bf16,
                                                                            float * __restrict__ out,
                                                                            int  tokens,
                                                                            bool packed = false) {
    const int tok  = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (tok >= tokens) {
        return;
    }
    const uint4 * xp  = reinterpret_cast<const uint4 *>(x_bf16);
    const uint4 * wp  = reinterpret_cast<const uint4 *>(w);
    float         acc = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int   idx = it * 32 + lane;
        const uint4 xv  = xp[packed ? (idx / 4 * tokens + tok) * 4 + idx % 4 : tok * 256 + idx];
        const uint4 wv  = wp[idx];
        acc             = fmaf(__uint_as_float((xv.x & 0xFFFFu) << 16), __uint_as_float(wv.x << 16), acc);
        acc             = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), __uint_as_float(wv.x & 0xFFFF0000u), acc);
        acc             = fmaf(__uint_as_float((xv.y & 0xFFFFu) << 16), __uint_as_float(wv.y << 16), acc);
        acc             = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), __uint_as_float(wv.y & 0xFFFF0000u), acc);
        acc             = fmaf(__uint_as_float((xv.z & 0xFFFFu) << 16), __uint_as_float(wv.z << 16), acc);
        acc             = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), __uint_as_float(wv.z & 0xFFFF0000u), acc);
        acc             = fmaf(__uint_as_float((xv.w & 0xFFFFu) << 16), __uint_as_float(wv.w << 16), acc);
        acc             = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), __uint_as_float(wv.w & 0xFFFF0000u), acc);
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

    // Prefix both offsets in expert order so every expert's full tiles and
    // tail stay adjacent. One lane per expert, eight wave32 subtotals.
    __shared__ int wave_rows[MaxExperts / 32], wave_tiles[MaxExperts / 32];
    const int      c    = counts[tid];
    const int      n    = (c + tile_m - 1) / tile_m;
    const int      lane = tid & 31, wave = tid >> 5;
    int            rows_end = c, tiles_end = n;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        const int a = __shfl_up(rows_end, step, 32), b = __shfl_up(tiles_end, step, 32);
        if (lane >= step) {
            rows_end += a;
            tiles_end += b;
        }
    }
    if (lane == 31) {
        wave_rows[wave]  = rows_end;
        wave_tiles[wave] = tiles_end;
    }
    __syncthreads();
    for (int j = 0; j < wave; ++j) {
        rows_end += wave_rows[j];
        tiles_end += wave_tiles[j];
    }
    if (tid == MaxExperts - 1) {
        r->offsets[MaxExperts] = rows_end;
        r->num_tiles           = tiles_end;
    }
    const int start = rows_end - c;
    r->counts[tid]  = c;
    r->offsets[tid] = start;
    cursors[tid]    = start;
    for (int j = 0; j < n; ++j) {
        const int m   = j * tile_m;
        const int cnt = c - m < tile_m ? c - m : tile_m;
        r->tiles[tiles_end - n + j] =
            MoETile{ static_cast<uint16_t>(tid), static_cast<uint16_t>(start + m), static_cast<uint16_t>(cnt), 0 };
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
        if (w.type == 30 && w.rows == 1 && w.cols == 2048) {
            shared_router_dot_bf16_kernel<<<(tokens + 7) / 8, 256, 0, stream>>>(static_cast<const uint16_t *>(w.data),
                                                                                x_bf16, y, tokens);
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
