#pragma once

#include "backend.hpp"
#include "m4_quant.hpp"
#include "prefill_wmma.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace gungnir::qwen4 {

// ============================================================================
// Constants & Helpers
// ============================================================================
inline constexpr int kDim        = 2048;
inline constexpr int kMaxARRows  = 16;
inline constexpr int kHC         = 4;
inline constexpr int kHCDim      = kDim * kHC;        // 8192
inline constexpr int kHCLowRank  = 256;
inline constexpr int kHCDownRows = kHCLowRank + kHC;  // 260
inline constexpr int kIdxHeads   = 4;
inline constexpr int kIdxDim     = 128;
inline constexpr int kQSARatio   = 4;
inline constexpr int kQSATopK    = 2048;
inline constexpr int kQSAMaxBlks = kQSATopK / kQSARatio;  // 512

// Exact GGML IQ4_NL (type = 20) 16-entry non-linear quantization table.
__device__ __constant__ inline constexpr int8_t kIQ4NLDev[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                                                                  1,    13,   25,  38,  53,  69,  89,  113 };
inline constexpr int8_t kIQ4NLHost[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

inline float fp16_bits_to_f32_host(uint16_t h) {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t       bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void dequant_iq4nl_row_host(const uint8_t * src, float * dst, int cols) {
    const int nblocks = cols >> 5;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t * p = src + size_t(b) * 18;
        uint16_t        hb;
        std::memcpy(&hb, p, 2);
        const float d = fp16_bits_to_f32_host(hb);
        float *     o = dst + size_t(b) * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = p[2 + j];
            o[j]            = d * float(kIQ4NLHost[q & 0x0Fu]);
            o[j + 16]       = d * float(kIQ4NLHost[q >> 4]);
        }
    }
}

__device__ __forceinline__ float q4_half_at(const unsigned char * p) {
    uint16_t bits;
    __builtin_memcpy(&bits, p, 2);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ unsigned q4_packed_at(const void * p) {
    unsigned v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ float q4_wave_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        v += __shfl_xor(v, m, 32);
    }
    return v;
}

__device__ __forceinline__ float q4_wave_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        v = fmaxf(v, __shfl_xor(v, m, 32));
    }
    return v;
}

// ============================================================================
// 1. Embedding + Hyper-Connection Stream Initialization (IQ4_NL / Q8_0 / F32)
// ============================================================================
// Embeds `tokens` token IDs and broadcasts each 2048-dim vector across all 4 HC streams [T, 4, 2048].
// If broadcast_hc == false, writes [T, 2048] (used by MTP nextn.enorm).
template <bool BroadcastHC>
__global__ __launch_bounds__(256) void embed_init_kernel(Matrix emb_w,
                                                         const int32_t * __restrict__ tokens,
                                                         float * __restrict__ out,
                                                         int n_tokens) {
    const int tok_idx = int(blockIdx.y);
    if (tok_idx >= n_tokens) {
        return;
    }
    const int tok = tokens[tok_idx];
    const int d   = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (d >= kDim) {
        return;
    }
    float val = 0.0f;
    if (emb_w.type == 20) {
        // IQ4_NL: 32 elems / 18 bytes
        const int             blk = d >> 5;
        const int             rem = d & 31;
        const unsigned char * p =
            static_cast<const unsigned char *>(emb_w.data) + (size_t(tok) * (kDim >> 5) + blk) * 18;
        const float   scale = q4_half_at(p);
        const uint8_t byte  = p[2 + (rem & 15)];
        const int     nib   = (rem < 16) ? (byte & 0x0Fu) : (byte >> 4);
        val                 = scale * float(kIQ4NLDev[nib]);
    } else if (emb_w.type == 8) {
        const int             blk = d >> 5;
        const int             rem = d & 31;
        const unsigned char * p =
            static_cast<const unsigned char *>(emb_w.data) + (size_t(tok) * (kDim >> 5) + blk) * 34;
        val = q4_half_at(p) * float(int8_t(p[2 + rem]));
    } else {
        val = static_cast<const float *>(emb_w.data)[size_t(tok) * kDim + d];
    }

    if constexpr (BroadcastHC) {
#pragma unroll
        for (int s = 0; s < kHC; ++s) {
            out[size_t(tok_idx) * kHCDim + s * kDim + d] = val;
        }
    } else {
        out[size_t(tok_idx) * kDim + d] = val;
    }
}

// ============================================================================
// 2. Hyper-Connection Kernels (Grouped RMSNorm, Down+Inject, Fused Up+Collapse, Combine)
// ============================================================================

// Grouped RMSNorm over [T, 4, 2048]: each stream s in 0..3 is normed independently over 2048 dims,
// multiplied by w_norm[s * 2048 + d], written to `xn [T, 8192]`, AND simultaneously quantized to
// Q8_1 (`xn_q8`, `xn_d`) and/or BF16 (`xn_bf16`).
// Grid: dim3(4, T), Block: 256 threads (8 waves, 8 elems/thread = 256-dim per wave, 1 wave/256 -> 8 Q8 groups/wave!).
__global__ __launch_bounds__(256) void hc_grouped_norm_quant_kernel(const float * __restrict__ res_hc,
                                                                    const float * __restrict__ w_norm,
                                                                    float * __restrict__ xn,
                                                                    int8_t * __restrict__ xn_q8,
                                                                    float * __restrict__ xn_d,
                                                                    uint16_t * __restrict__ xn_bf16,
                                                                    int   n_tokens,
                                                                    float eps) {
    __shared__ float smem[8];
    const int        s = int(blockIdx.x);  // 0..3
    const int        t = int(blockIdx.y);  // 0..T-1
    if (t >= n_tokens) {
        return;
    }
    const int     tid  = int(threadIdx.x);
    const int     wave = tid >> 5;
    const int     lane = tid & 31;
    const size_t  base = size_t(t) * kHCDim + size_t(s) * kDim;
    const float * xp   = res_hc + base;
    const float * wp   = w_norm + size_t(s) * kDim;

    // 8 contiguous 32-element groups per wave (each lane owns 1 elem per group -> zero cross-lane shuffle needed for Q8!)
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int   idx = (wave * 8 + i) * 32 + lane;
        const float v   = xp[idx];
        vals[i]         = v;
        ss              = fmaf(v, v, ss);
    }
    ss = q4_wave_sum(ss);
    if (lane == 0) {
        smem[wave] = ss;
    }
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot       = q4_wave_sum(tot);
        if (lane == 0) {
            smem[0] = rsqrtf(tot / float(kDim) + eps);
        }
    }
    __syncthreads();
    const float inv = smem[0];

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int    g   = wave * 8 + i;
        const int    idx = g * 32 + lane;
        const float  v   = (vals[i] * inv) * wp[idx];
        const size_t pos = base + idx;
        if (xn) {
            xn[pos] = v;
        }
        if (xn_bf16) {
            xn_bf16[pos] = prefill_fast::f32_to_bf16_rne(v);
        }
        if (xn_q8) {
            const float mx = q4_wave_max(fabsf(v));
            const float d  = mx / 127.0f;
            xn_q8[pos]     = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(v / d));
            if (lane == 0) {
                xn_d[(size_t(t) * kHCDim + size_t(s) * kDim) / 32 + g] = __half2float(__float2half_rn(d));
            }
        }
    }
}

// Fused HC combine + next sub-block grouped RMSNorm + Q8_1/BF16 quantize!
// res_hc[t, s, d] += (2 * sigmoid(inject[t, s])) * block_out[t, d], then grouped RMSNorm + quantize.
__global__ __launch_bounds__(256) void hc_combine_norm_quant_kernel(float * __restrict__ res_hc,
                                                                    const float * __restrict__ block_out,
                                                                    const float * __restrict__ inject,
                                                                    const float * __restrict__ w_norm,
                                                                    float * __restrict__ xn,
                                                                    int8_t * __restrict__ xn_q8,
                                                                    float * __restrict__ xn_d,
                                                                    uint16_t * __restrict__ xn_bf16,
                                                                    int   n_tokens,
                                                                    float eps) {
    __shared__ float smem[8];
    const int        s = int(blockIdx.x);
    const int        t = int(blockIdx.y);
    if (t >= n_tokens) {
        return;
    }
    const int     tid   = int(threadIdx.x);
    const int     wave  = tid >> 5;
    const int     lane  = tid & 31;
    const size_t  base  = size_t(t) * kHCDim + size_t(s) * kDim;
    const float * bo    = block_out + size_t(t) * kDim;
    const float   w_inj = 2.0f / (1.0f + expf(-inject[size_t(t) * kHC + s]));

    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int   idx    = (wave * 8 + i) * 32 + lane;
        const float v      = fmaf(w_inj, bo[idx], res_hc[base + idx]);
        res_hc[base + idx] = v;
        vals[i]            = v;
        ss                 = fmaf(v, v, ss);
    }
    if (!w_norm) {
        return;
    }
    ss = q4_wave_sum(ss);
    if (lane == 0) {
        smem[wave] = ss;
    }
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot       = q4_wave_sum(tot);
        if (lane == 0) {
            smem[0] = rsqrtf(tot / float(kDim) + eps);
        }
    }
    __syncthreads();
    const float   inv = smem[0];
    const float * wp  = w_norm + size_t(s) * kDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int    g   = wave * 8 + i;
        const int    idx = g * 32 + lane;
        const float  v   = (vals[i] * inv) * wp[idx];
        const size_t pos = base + idx;
        if (xn) {
            xn[pos] = v;
        }
        if (xn_bf16) {
            xn_bf16[pos] = prefill_fast::f32_to_bf16_rne(v);
        }
        if (xn_q8) {
            const float mx = q4_wave_max(fabsf(v));
            const float d  = mx / 127.0f;
            xn_q8[pos]     = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(v / d));
            if (lane == 0) {
                xn_d[(size_t(t) * kHCDim + size_t(s) * kDim) / 32 + g] = __half2float(__float2half_rn(d));
            }
        }
    }
}

// Post-process hc_down_inject [T, stride] (stride=260 if has_inject else 256):
//   lo[t, 0..255] = silu(0.25f * in[t, 0..255]) -> quantized to Q8_1 (lo_q8, lo_d) and/or BF16 (lo_bf16)
//   inject[t, 0..3] = 0.25f * in[t, 256..259] (if inject != nullptr)
__global__ __launch_bounds__(256) void hc_down_post_kernel(const float * __restrict__ lo_inject,
                                                           int8_t * __restrict__ lo_q8,
                                                           float * __restrict__ lo_d,
                                                           uint16_t * __restrict__ lo_bf16,
                                                           float * __restrict__ inject,
                                                           int stride,
                                                           int n_tokens) {
    const int t = int(blockIdx.x);
    if (t >= n_tokens) {
        return;
    }
    const int     tid  = int(threadIdx.x);  // 0..255
    const int     wave = tid >> 5;          // 0..7 (8 groups of 32)
    const int     lane = tid & 31;
    const float * src  = lo_inject + size_t(t) * stride;
    const float   x    = 0.25f * src[tid];
    const float   v    = x / (1.0f + expf(-x));
    if (lo_bf16) {
        lo_bf16[size_t(t) * kHCLowRank + tid] = prefill_fast::f32_to_bf16_rne(v);
    }
    if (lo_q8) {
        const float mx                      = q4_wave_max(fabsf(v));
        const float d                       = mx / 127.0f;
        lo_q8[size_t(t) * kHCLowRank + tid] = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(v / d));
        if (lane == 0) {
            lo_d[size_t(t) * 8 + wave] = __half2float(__float2half_rn(d));
        }
    }
    if (inject && tid < kHC) {
        inject[size_t(t) * kHC + tid] = 0.25f * src[kHCLowRank + tid];
    }
}

// Prefill fused HC pre-gate collapse:
//   mixed[t, d] = 0.25f * sum_{s=0..3} xn[t, s*2048 + d] * sigmoid(gate[t, s*2048 + d])
__global__ __launch_bounds__(256) void hc_pre_gated_kernel(const float * __restrict__ xn,
                                                           const float * __restrict__ gate,
                                                           float * __restrict__ mixed,
                                                           uint16_t * __restrict__ mixed_bf16,
                                                           int n_tokens) {
    const int d = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (d >= kDim || t >= n_tokens) {
        return;
    }
    const size_t base = size_t(t) * kHCDim + d;
    float        acc  = 0.0f;
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const size_t p = base + size_t(s) * kDim;
        const float  g = 1.0f / (1.0f + expf(-gate[p]));
        acc            = fmaf(xn[p], g, acc);
    }
    const float out = 0.25f * acc;
    if (mixed) {
        mixed[size_t(t) * kDim + d] = out;
    }
    if (mixed_bf16) {
        mixed_bf16[size_t(t) * kDim + d] = prefill_fast::f32_to_bf16_rne(out);
    }
}

// Ultra-fast DECODE fused hc_up (256 -> 8192) + sigmoid(gate)*xn + mean_4 -> mixed [T, 2048]!
// Eliminates the 8192-float gate DRAM round-trip completely!
// Caches lo_q8 [T, 256] + lo_d [T, 8] in LDS (<= 1.2 KiB); each wave owns 1 output dim `d` across all 4 streams!
// Grid: 256 blocks (2048 / 8 waves = 256 CTAs), Block: 256 threads (8 waves).
template <int Type>
__global__ __launch_bounds__(256) void hc_up_collapse_decode_kernel(Matrix w_up,
                                                                    const int8_t * __restrict__ lo_q8,
                                                                    const float * __restrict__ lo_d,
                                                                    const float * __restrict__ xn,
                                                                    float * __restrict__ mixed,
                                                                    int n_tokens) {
    __shared__ int8_t s_q8[4][256];
    __shared__ float  s_d[4][8];
    const int         first = 4 * int(blockIdx.y);
    n_tokens                = min(4, n_tokens - first);
    lo_q8 += first * kHCLowRank;
    lo_d += first * (kHCLowRank / 32);
    xn += first * kHCDim;
    mixed += first * kDim;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d    = int(blockIdx.x) * 8 + wave;

    for (int t = 0; t < n_tokens; ++t) {
        s_q8[t][tid] = lo_q8[size_t(t) * 256 + tid];
        if (tid < 8) {
            s_d[t][tid] = lo_d[size_t(t) * 8 + tid];
        }
    }
    __syncthreads();
    if (d >= kDim) {
        return;
    }

    float     sum_t[4] = {};
    const int g        = lane >> 2;  // 0..7 (all 8 groups of K=256 fit in 1 single wave!)
    const int sub      = lane & 3;   // 0..3

#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const int row   = s * kDim + d;
        float     gt[4] = {};
        if constexpr (Type == 100) {
            // Contiguous 144-byte MQ4 superblock (K=256 is 1 superblock!)
            const unsigned char * p   = static_cast<const unsigned char *>(w_up.data) + size_t(row) * 144;
            const unsigned        hd  = (lane < 4) ? reinterpret_cast<const unsigned *>(p)[lane] : 0u;
            const unsigned        sc2 = __shfl(hd, g >> 1, 32);
            const float    dw   = __half2float(__ushort_as_half(uint16_t((g & 1) ? (sc2 >> 16) : (sc2 & 0xFFFFu))));
            const unsigned word = reinterpret_cast<const unsigned *>(p + 16)[lane];
            const unsigned lo   = (((word & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            const unsigned hi   = ((((word >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_tokens) {
                    const unsigned xv_lo = q4_packed_at(&s_q8[t][g * 32 + 4 * sub]);
                    const unsigned xv_hi = q4_packed_at(&s_q8[t][g * 32 + 16 + 4 * sub]);
                    int            dot   = __builtin_amdgcn_sudot4(true, lo, true, xv_lo, 0, false);
                    dot                  = __builtin_amdgcn_sudot4(true, hi, true, xv_hi, dot, false);
                    gt[t]                = (dw * s_d[t][g]) * float(dot);
                }
            }
        } else if constexpr (Type == 101) {
            const unsigned char * p   = static_cast<const unsigned char *>(w_up.data) + size_t(row) * 272;
            const unsigned        hd  = (lane < 4) ? reinterpret_cast<const unsigned *>(p)[lane] : 0u;
            const unsigned        sc2 = __shfl(hd, g >> 1, 32);
            const float dw = __half2float(__ushort_as_half(uint16_t((g & 1) ? (sc2 >> 16) : (sc2 & 0xFFFFu))));
            const uint2 q2 = reinterpret_cast<const uint2 *>(p + 16)[lane];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_tokens) {
                    const unsigned xv0 = q4_packed_at(&s_q8[t][g * 32 + 8 * sub]);
                    const unsigned xv1 = q4_packed_at(&s_q8[t][g * 32 + 8 * sub + 4]);
                    int            dot = __builtin_amdgcn_sudot4(true, q2.x, true, xv0, 0, false);
                    dot                = __builtin_amdgcn_sudot4(true, q2.y, true, xv1, dot, false);
                    gt[t]              = (dw * s_d[t][g]) * float(dot);
                }
            }
        } else if constexpr (Type == 8) {
            const unsigned char * p  = static_cast<const unsigned char *>(w_up.data) + (size_t(row) * 8 + g) * 34;
            const float           dw = q4_half_at(p);
            const unsigned        q0 = q4_packed_at(p + 2 + 8 * sub);
            const unsigned        q1 = q4_packed_at(p + 2 + 8 * sub + 4);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_tokens) {
                    const unsigned xv0 = q4_packed_at(&s_q8[t][g * 32 + 8 * sub]);
                    const unsigned xv1 = q4_packed_at(&s_q8[t][g * 32 + 8 * sub + 4]);
                    int            dot = __builtin_amdgcn_sudot4(true, q0, true, xv0, 0, false);
                    dot                = __builtin_amdgcn_sudot4(true, q1, true, xv1, dot, false);
                    gt[t]              = (dw * s_d[t][g]) * float(dot);
                }
            }
        } else {
            // Q4_K (12) / Q5_K (13) single 256-elem superblock (used by blk.40 MTP!)
            const size_t          sb_sz = (Type == 12) ? 144 : 176;
            const unsigned char * p     = static_cast<const unsigned char *>(w_up.data) + size_t(row) * sb_sz;
            const float           d_sb  = q4_half_at(p);
            const float           dm_sb = q4_half_at(p + 2);
            const unsigned char * scs   = p + 4;
            const int             sc    = (g < 4) ? (scs[g] & 63) : ((scs[g + 4] & 15) | ((scs[g - 4] >> 6) << 4));
            const int             mn    = (g < 4) ? (scs[g + 4] & 63) : ((scs[g + 4] >> 4) | ((scs[g] >> 6) << 4));
            const float           ds = d_sb * float(sc), mm = -(dm_sb * float(mn));
            const int             sh = (g & 1) * 4;
            const unsigned char * qp = p + (Type == 12 ? 16 : 48) + (g >> 1) * 32 + 8 * sub;
            const unsigned        w0 = q4_packed_at(qp);
            const unsigned        w1 = q4_packed_at(qp + 4);
            unsigned              q0 = (w0 >> sh) & 0x0F0F0F0Fu;
            unsigned              q1 = (w1 >> sh) & 0x0F0F0F0Fu;
            if constexpr (Type == 13) {
                const unsigned char * hp = p + 16 + 8 * sub;
                q0 |= ((q4_packed_at(hp) >> g) & 0x01010101u) << 4;
                q1 |= ((q4_packed_at(hp + 4) >> g) & 0x01010101u) << 4;
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_tokens) {
                    const unsigned xv0 = q4_packed_at(&s_q8[t][g * 32 + 8 * sub]);
                    const unsigned xv1 = q4_packed_at(&s_q8[t][g * 32 + 8 * sub + 4]);
                    int            dot = __builtin_amdgcn_sudot4(false, q0, true, xv0, 0, false);
                    dot                = __builtin_amdgcn_sudot4(false, q1, true, xv1, dot, false);
                    int isum           = __builtin_amdgcn_sudot4(false, 0x01010101u, true, xv0, 0, false);
                    isum               = __builtin_amdgcn_sudot4(false, 0x01010101u, true, xv1, isum, false);
                    gt[t]              = (ds * float(dot) + mm * float(isum)) * s_d[t][g];
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n_tokens) {
                const float gsum = q4_wave_sum(gt[t]);
                if (lane == 0) {
                    const float sig = 1.0f / (1.0f + expf(-gsum));
                    sum_t[t]        = fmaf(xn[size_t(t) * kHCDim + size_t(s) * kDim + d], sig, sum_t[t]);
                }
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n_tokens) {
                mixed[size_t(t) * kDim + d] = 0.25f * sum_t[t];
            }
        }
    }
}

// 4-Way Split-K hc_down_inject (K=8192, N=260 or 256): 260 CTAs x 4 waves = 1,040 waves (saturates all 40 CUs!).
// Grid: dim3(rows, 1), Block: 128 threads (4 waves = 4 K-splits of 2048 cols each!), writes partial[4][T][rows] -> LDS reduce!
// WAIT: even better — ALL 4 K-splits for 1 row live in the SAME 128-thread CTA (4 waves = 2048 cols/wave),
// reducing directly in LDS with ZERO global partial buffer and ZERO second kernel launch!!
// Grid: rows (260 or 256 CTAs = 6.5 CTAs/CU = 26 waves/CU -> 100% CU saturation!), Block: 128 threads (4 waves).
template <int Type>
__global__ __launch_bounds__(128) void hc_down_splitk_kernel(Matrix w,
                                                             const int8_t * __restrict__ x_q8,
                                                             const float * __restrict__ x_d,
                                                             float * __restrict__ out,
                                                             int n_tokens) {
    __shared__ float sm[4][4];  // [wave][t]
    const int        first = 4 * int(blockIdx.y);
    n_tokens               = min(4, n_tokens - first);
    x_q8 += first * kHCDim;
    x_d += first * (kHCDim / 32);
    out += first * w.rows;
    const int row = int(blockIdx.x);
    if (row >= w.rows) {
        return;
    }
    const int wave   = int(threadIdx.x) >> 5;  // 0..3 (each wave processes 2048 cols = 8 superblocks!)
    const int lane   = int(threadIdx.x) & 31;
    const int g      = lane >> 2;              // 0..7
    const int sub    = lane & 3;               // 0..3
    const int sb_beg = wave * 8;               // 8 superblocks of 256 = 2048 cols per wave (total 32 sbs = 8192 cols!)
    const int sb_end = sb_beg + 8;
    const int groups = kHCDim >> 5;            // 256

    float acc[4] = {};
    if constexpr (Type == 100) {
        const unsigned char * rptr = static_cast<const unsigned char *>(w.data) + size_t(row) * 32 * 144;
#pragma unroll 2
        for (int sb = sb_beg; sb < sb_end; ++sb) {
            const unsigned char * p   = rptr + size_t(sb) * 144;
            const unsigned        hd  = (lane < 4) ? reinterpret_cast<const unsigned *>(p)[lane] : 0u;
            const unsigned        sc2 = __shfl(hd, g >> 1, 32);
            const float    dw   = __half2float(__ushort_as_half(uint16_t((g & 1) ? (sc2 >> 16) : (sc2 & 0xFFFFu))));
            const unsigned word = reinterpret_cast<const unsigned *>(p + 16)[lane];
            const unsigned lo   = (((word & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            const unsigned hi   = ((((word >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            const int      blk  = sb * 8 + g;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_tokens) {
                    const size_t   grp   = size_t(t) * groups + blk;
                    const unsigned xv_lo = q4_packed_at(x_q8 + grp * 32 + 4 * sub);
                    const unsigned xv_hi = q4_packed_at(x_q8 + grp * 32 + 16 + 4 * sub);
                    int            dot   = __builtin_amdgcn_sudot4(true, lo, true, xv_lo, 0, false);
                    dot                  = __builtin_amdgcn_sudot4(true, hi, true, xv_hi, dot, false);
                    acc[t] += (dw * x_d[grp]) * float(dot);
                }
            }
        }
    } else if constexpr (Type == 101) {
        const unsigned char * rptr = static_cast<const unsigned char *>(w.data) + size_t(row) * 32 * 272;
#pragma unroll 2
        for (int sb = sb_beg; sb < sb_end; ++sb) {
            const unsigned char * p   = rptr + size_t(sb) * 272;
            const unsigned        hd  = (lane < 4) ? reinterpret_cast<const unsigned *>(p)[lane] : 0u;
            const unsigned        sc2 = __shfl(hd, g >> 1, 32);
            const float dw  = __half2float(__ushort_as_half(uint16_t((g & 1) ? (sc2 >> 16) : (sc2 & 0xFFFFu))));
            const uint2 q2  = reinterpret_cast<const uint2 *>(p + 16)[lane];
            const int   blk = sb * 8 + g;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_tokens) {
                    const size_t   grp = size_t(t) * groups + blk;
                    const unsigned xv0 = q4_packed_at(x_q8 + grp * 32 + 8 * sub);
                    const unsigned xv1 = q4_packed_at(x_q8 + grp * 32 + 8 * sub + 4);
                    int            dot = __builtin_amdgcn_sudot4(true, q2.x, true, xv0, 0, false);
                    dot                = __builtin_amdgcn_sudot4(true, q2.y, true, xv1, dot, false);
                    acc[t] += (dw * x_d[grp]) * float(dot);
                }
            }
        }
    } else {
        // Native Q8_0 (34B / 32 elems)
        const unsigned char * rptr = static_cast<const unsigned char *>(w.data) + size_t(row) * groups * 34;
#pragma unroll 2
        for (int blk = sb_beg * 8 + g; blk < sb_end * 8; blk += 8) {
            const unsigned char * p  = rptr + size_t(blk) * 34;
            const float           dw = q4_half_at(p);
            const unsigned        q0 = q4_packed_at(p + 2 + 8 * sub);
            const unsigned        q1 = q4_packed_at(p + 2 + 8 * sub + 4);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_tokens) {
                    const size_t   grp = size_t(t) * groups + blk;
                    const unsigned xv0 = q4_packed_at(x_q8 + grp * 32 + 8 * sub);
                    const unsigned xv1 = q4_packed_at(x_q8 + grp * 32 + 8 * sub + 4);
                    int            dot = __builtin_amdgcn_sudot4(true, q0, true, xv0, 0, false);
                    dot                = __builtin_amdgcn_sudot4(true, q1, true, xv1, dot, false);
                    acc[t] += (dw * x_d[grp]) * float(dot);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < n_tokens) {
            const float s = q4_wave_sum(acc[t]);
            if (lane == 0) {
                sm[wave][t] = s;
            }
        }
    }
    __syncthreads();
    if (wave == 0 && lane < n_tokens) {
        out[size_t(lane) * w.rows + row] = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
    }
}

// Fused SharedGate + SharedUp + SiLU + Q8_1 quantization in ONE launch (K=2048, N=512, T=1..4)!
// Grid: 16 blocks (512 / 32 = 16 groups of 32 output rows!), Block: 256 threads (8 waves, 4 rows/wave -> 1 CTA = 1 Q8 group of 32 rows!).
// Each CTA computes 32 contiguous output rows (1 exact Q8_1 group!) and quantizes directly in LDS with ZERO intermediate DRAM!
template <int Type>
__global__ __launch_bounds__(256) void qwen4_shared_gu_silu_quant_kernel(Matrix wg,
                                                                         Matrix wu,
                                                                         const int8_t * __restrict__ x_q8,
                                                                         const float * __restrict__ x_d,
                                                                         int8_t * __restrict__ out_q8,
                                                                         float * __restrict__ out_d,
                                                                         int n_tokens) {
    __shared__ float sm_val[4][32];  // [t][row_in_group]
    const int        first = 4 * int(blockIdx.y);
    n_tokens               = min(4, n_tokens - first);
    x_q8 += first * kDim;
    x_d += first * (kDim / 32);
    out_q8 += first * 512;
    out_d += first * 16;
    const int grp_row = int(blockIdx.x);        // 0..15 (output Q8 group of 32 rows)
    const int wave    = int(threadIdx.x) >> 5;  // 0..7
    const int lane    = int(threadIdx.x) & 31;
    const int g       = lane >> 2;              // 0..7
    const int sub     = lane & 3;               // 0..3
    const int groups  = kDim >> 5;              // 64

    for (int r_off = wave; r_off < 32; r_off += 8) {
        const int row   = grp_row * 32 + r_off;
        float     ga[4] = {};
        float     ua[4] = {};
        if constexpr (Type == 100) {
            const unsigned char * gr = static_cast<const unsigned char *>(wg.data) + size_t(row) * 8 * 144;
            const unsigned char * ur = static_cast<const unsigned char *>(wu.data) + size_t(row) * 8 * 144;
#pragma unroll 2
            for (int sb = 0; sb < 8; ++sb) {
                const unsigned char * gp  = gr + size_t(sb) * 144;
                const unsigned char * up  = ur + size_t(sb) * 144;
                const unsigned        ghd = (lane < 4) ? reinterpret_cast<const unsigned *>(gp)[lane] : 0u;
                const unsigned        uhd = (lane < 4) ? reinterpret_cast<const unsigned *>(up)[lane] : 0u;
                const unsigned        gs2 = __shfl(ghd, g >> 1, 32);
                const unsigned        us2 = __shfl(uhd, g >> 1, 32);
                const float    dg  = __half2float(__ushort_as_half(uint16_t((g & 1) ? (gs2 >> 16) : (gs2 & 0xFFFFu))));
                const float    du  = __half2float(__ushort_as_half(uint16_t((g & 1) ? (us2 >> 16) : (us2 & 0xFFFFu))));
                const unsigned gw  = reinterpret_cast<const unsigned *>(gp + 16)[lane];
                const unsigned uw  = reinterpret_cast<const unsigned *>(up + 16)[lane];
                const unsigned glo = (((gw & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                const unsigned ghi = ((((gw >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                const unsigned ulo = (((uw & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                const unsigned uhi = ((((uw >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                const int      blk = sb * 8 + g;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_tokens) {
                        const size_t   grp   = size_t(t) * groups + blk;
                        const unsigned xv_lo = q4_packed_at(x_q8 + grp * 32 + 4 * sub);
                        const unsigned xv_hi = q4_packed_at(x_q8 + grp * 32 + 16 + 4 * sub);
                        int            dotg  = __builtin_amdgcn_sudot4(true, glo, true, xv_lo, 0, false);
                        dotg                 = __builtin_amdgcn_sudot4(true, ghi, true, xv_hi, dotg, false);
                        int dotu             = __builtin_amdgcn_sudot4(true, ulo, true, xv_lo, 0, false);
                        dotu                 = __builtin_amdgcn_sudot4(true, uhi, true, xv_hi, dotu, false);
                        const float dx       = x_d[grp];
                        ga[t] += (dg * dx) * float(dotg);
                        ua[t] += (du * dx) * float(dotu);
                    }
                }
            }
        } else if constexpr (Type == 101) {
            const unsigned char * gr = static_cast<const unsigned char *>(wg.data) + size_t(row) * 8 * 272;
            const unsigned char * ur = static_cast<const unsigned char *>(wu.data) + size_t(row) * 8 * 272;
#pragma unroll 2
            for (int sb = 0; sb < 8; ++sb) {
                const unsigned char * gp  = gr + size_t(sb) * 272;
                const unsigned char * up  = ur + size_t(sb) * 272;
                const unsigned        ghd = (lane < 4) ? reinterpret_cast<const unsigned *>(gp)[lane] : 0u;
                const unsigned        uhd = (lane < 4) ? reinterpret_cast<const unsigned *>(up)[lane] : 0u;
                const unsigned        gs2 = __shfl(ghd, g >> 1, 32);
                const unsigned        us2 = __shfl(uhd, g >> 1, 32);
                const float dg  = __half2float(__ushort_as_half(uint16_t((g & 1) ? (gs2 >> 16) : (gs2 & 0xFFFFu))));
                const float du  = __half2float(__ushort_as_half(uint16_t((g & 1) ? (us2 >> 16) : (us2 & 0xFFFFu))));
                const uint2 gq  = reinterpret_cast<const uint2 *>(gp + 16)[lane];
                const uint2 uq  = reinterpret_cast<const uint2 *>(up + 16)[lane];
                const int   blk = sb * 8 + g;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_tokens) {
                        const size_t   grp  = size_t(t) * groups + blk;
                        const unsigned xv0  = q4_packed_at(x_q8 + grp * 32 + 8 * sub);
                        const unsigned xv1  = q4_packed_at(x_q8 + grp * 32 + 8 * sub + 4);
                        int            dotg = __builtin_amdgcn_sudot4(true, gq.x, true, xv0, 0, false);
                        dotg                = __builtin_amdgcn_sudot4(true, gq.y, true, xv1, dotg, false);
                        int dotu            = __builtin_amdgcn_sudot4(true, uq.x, true, xv0, 0, false);
                        dotu                = __builtin_amdgcn_sudot4(true, uq.y, true, xv1, dotu, false);
                        const float dx      = x_d[grp];
                        ga[t] += (dg * dx) * float(dotg);
                        ua[t] += (du * dx) * float(dotu);
                    }
                }
            }
        } else {
            const unsigned char * gr = static_cast<const unsigned char *>(wg.data) + size_t(row) * groups * 34;
            const unsigned char * ur = static_cast<const unsigned char *>(wu.data) + size_t(row) * groups * 34;
#pragma unroll 2
            for (int blk = g; blk < groups; blk += 8) {
                const unsigned char * gp  = gr + size_t(blk) * 34;
                const unsigned char * up  = ur + size_t(blk) * 34;
                const float           dg  = q4_half_at(gp);
                const float           du  = q4_half_at(up);
                const unsigned        gq0 = q4_packed_at(gp + 2 + 8 * sub);
                const unsigned        gq1 = q4_packed_at(gp + 2 + 8 * sub + 4);
                const unsigned        uq0 = q4_packed_at(up + 2 + 8 * sub);
                const unsigned        uq1 = q4_packed_at(up + 2 + 8 * sub + 4);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n_tokens) {
                        const size_t   grp  = size_t(t) * groups + blk;
                        const unsigned xv0  = q4_packed_at(x_q8 + grp * 32 + 8 * sub);
                        const unsigned xv1  = q4_packed_at(x_q8 + grp * 32 + 8 * sub + 4);
                        int            dotg = __builtin_amdgcn_sudot4(true, gq0, true, xv0, 0, false);
                        dotg                = __builtin_amdgcn_sudot4(true, gq1, true, xv1, dotg, false);
                        int dotu            = __builtin_amdgcn_sudot4(true, uq0, true, xv0, 0, false);
                        dotu                = __builtin_amdgcn_sudot4(true, uq1, true, xv1, dotu, false);
                        const float dx      = x_d[grp];
                        ga[t] += (dg * dx) * float(dotg);
                        ua[t] += (du * dx) * float(dotu);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n_tokens) {
                const float gv = q4_wave_sum(ga[t]);
                const float uv = q4_wave_sum(ua[t]);
                if (lane == 0) {
                    sm_val[t][r_off] = (gv / (1.0f + expf(-gv))) * uv;
                }
            }
        }
    }
    __syncthreads();
    // Wave `t` (t < n_tokens) quantizes all 32 values of group `grp_row` directly to Q8_1!
    if (wave < n_tokens) {
        const float v                                    = sm_val[wave][lane];
        const float mx                                   = q4_wave_max(fabsf(v));
        const float d                                    = mx / 127.0f;
        out_q8[size_t(wave) * 512 + grp_row * 32 + lane] = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(v / d));
        if (lane == 0) {
            out_d[size_t(wave) * 16 + grp_row] = __half2float(__float2half_rn(d));
        }
    }
}

// ============================================================================
// 3. BF16 Matrix-Vector Projection (four tokens per grid.y tile for PLE and QSA)
// ============================================================================
// Coalesced uint4 BF16 loads (8 BF16s per lane x 32 lanes = 256 cols/iter!).
// Grid: ((rows + 3) / 4, (n_tokens + 3) / 4), Block: 128 (4 waves/CTA).
__global__ __launch_bounds__(128) void bf16_matvec_kernel(Matrix w,
                                                          const float * __restrict__ x,
                                                          float * __restrict__ y,
                                                          int n_tokens) {
    const int first = int(blockIdx.y) * 4;
    x += first * w.cols;
    y += first * w.rows;
    n_tokens -= first;
    const int row  = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= w.rows) {
        return;
    }
    const uint16_t * wr     = static_cast<const uint16_t *>(w.data) + size_t(row) * w.cols;
    float            acc[4] = {};
    for (int k = lane * 8; k < w.cols; k += 256) {
        const uint4    u    = *reinterpret_cast<const uint4 *>(wr + k);
        const uint32_t v[4] = { u.x, u.y, u.z, u.w };
        float          wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf[2 * j + 0] = __uint_as_float((v[j] & 0xFFFFu) << 16);
            wf[2 * j + 1] = __uint_as_float(v[j] & 0xFFFF0000u);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n_tokens) {
                const float4 * xp = reinterpret_cast<const float4 *>(x + size_t(t) * w.cols + k);
                const float4   x0 = xp[0], x1 = xp[1];
                acc[t] = fmaf(wf[0], x0.x, acc[t]);
                acc[t] = fmaf(wf[1], x0.y, acc[t]);
                acc[t] = fmaf(wf[2], x0.z, acc[t]);
                acc[t] = fmaf(wf[3], x0.w, acc[t]);
                acc[t] = fmaf(wf[4], x1.x, acc[t]);
                acc[t] = fmaf(wf[5], x1.y, acc[t]);
                acc[t] = fmaf(wf[6], x1.z, acc[t]);
                acc[t] = fmaf(wf[7], x1.w, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < n_tokens) {
            const float sum = q4_wave_sum(acc[t]);
            if (lane == 0) {
                y[size_t(t) * w.rows + row] = sum;
            }
        }
    }
}

// ============================================================================
// 4. PLE / Engram Fused GPU Kernels (blk.1)
// ============================================================================
// Step A: Grouped RMSNorm on key [T, 4, 2048] & res_hc [T, 4, 2048] -> signed-sqrt sigmoid gate
//         -> gated[t, s, d] = value[t, d] * gate[t, s] -> grouped RMSNorm -> normed[t, s, d].
// Grid: dim3(4, T), Block: 256 threads.
__global__ __launch_bounds__(256) void ple_gate_norm_kernel(const float * __restrict__ key,
                                                            const float * __restrict__ value,
                                                            const float * __restrict__ res_hc,
                                                            const float * __restrict__ norm_key,
                                                            const float * __restrict__ norm_query,
                                                            const float * __restrict__ norm_conv,
                                                            float * __restrict__ gated_out,
                                                            float * __restrict__ normed_out,
                                                            int   n_tokens,
                                                            float eps) {
    __shared__ float sk[8], sq[8], sdot[8], sg[8];
    const int        s = int(blockIdx.x);
    const int        t = int(blockIdx.y);
    if (t >= n_tokens) {
        return;
    }
    const int     tid  = int(threadIdx.x);
    const int     wave = tid >> 5;
    const int     lane = tid & 31;
    const size_t  base = size_t(t) * kHCDim + size_t(s) * kDim;
    const float * kp   = key + base;
    const float * qp   = res_hc + base;

    float kv[8], qv[8];
    float ssk = 0.0f, ssq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = (wave * 8 + i) * 32 + lane;
        kv[i]         = kp[idx];
        qv[i]         = qp[idx];
        ssk           = fmaf(kv[i], kv[i], ssk);
        ssq           = fmaf(qv[i], qv[i], ssq);
    }
    ssk = q4_wave_sum(ssk);
    ssq = q4_wave_sum(ssq);
    if (lane == 0) {
        sk[wave] = ssk;
        sq[wave] = ssq;
    }
    __syncthreads();
    if (wave == 0) {
        float tk = (lane < 8) ? sk[lane] : 0.0f;
        float tq = (lane < 8) ? sq[lane] : 0.0f;
        tk       = q4_wave_sum(tk);
        tq       = q4_wave_sum(tq);
        if (lane == 0) {
            sk[0] = rsqrtf(tk / float(kDim) + eps);
            sq[0] = rsqrtf(tq / float(kDim) + eps);
        }
    }
    __syncthreads();
    const float   inv_k = sk[0], inv_q = sq[0];
    const float * wnk = norm_key + size_t(s) * kDim;
    const float * wnq = norm_query + size_t(s) * kDim;
    float         dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = (wave * 8 + i) * 32 + lane;
        dot           = fmaf((kv[i] * inv_k) * wnk[idx], (qv[i] * inv_q) * wnq[idx], dot);
    }
    dot = q4_wave_sum(dot);
    if (lane == 0) {
        sdot[wave] = dot;
    }
    __syncthreads();
    if (wave == 0) {
        float td = (lane < 8) ? sdot[lane] : 0.0f;
        td       = q4_wave_sum(td);
        if (lane == 0) {
            const float sc  = td * (1.0f / sqrtf(float(kDim)));
            const float sgn = (sc > 0.0f) ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
            const float mag = sqrtf(fmaxf(fabsf(sc), 1.0e-6f));
            sdot[0]         = 1.0f / (1.0f + expf(-(sgn * mag)));
        }
    }
    __syncthreads();
    const float   gate = sdot[0];
    const float * vp   = value + size_t(t) * kDim;
    float         gv[8];
    float         ssg = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int   idx       = (wave * 8 + i) * 32 + lane;
        const float gval      = vp[idx] * gate;
        gv[i]                 = gval;
        gated_out[base + idx] = gval;
        ssg                   = fmaf(gval, gval, ssg);
    }
    ssg = q4_wave_sum(ssg);
    if (lane == 0) {
        sg[wave] = ssg;
    }
    __syncthreads();
    if (wave == 0) {
        float tg = (lane < 8) ? sg[lane] : 0.0f;
        tg       = q4_wave_sum(tg);
        if (lane == 0) {
            sg[0] = rsqrtf(tg / float(kDim) + eps);
        }
    }
    __syncthreads();
    const float   inv_g = sg[0];
    const float * wnc   = norm_conv + size_t(s) * kDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx          = (wave * 8 + i) * 32 + lane;
        normed_out[base + idx] = (gv[i] * inv_g) * wnc[idx];
    }
}

// Step B: Dilated causal depthwise conv1d (kernel=4, dilation=3, history=9) + SiLU + residual add into res_hc!
// Optional `hist_snap` [3][9][8192] saves exact post-token histories for t=0,1,2 (zero-replay MTP rollback!).
__global__ __launch_bounds__(256) void ple_dilated_conv_add_kernel(const float * __restrict__ normed,
                                                                   const float * __restrict__ gated,
                                                                   const __half * __restrict__ w_conv,
                                                                   float * __restrict__ ple_hist,
                                                                   float * __restrict__ ple_hist_snap,
                                                                   float * __restrict__ res_hc,
                                                                   int  n_tokens,
                                                                   bool update_hist) {
    const int ch = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (ch >= kHCDim) {
        return;
    }
    const float w0 = __half2float(w_conv[size_t(ch) * 4 + 0]);
    const float w1 = __half2float(w_conv[size_t(ch) * 4 + 1]);
    const float w2 = __half2float(w_conv[size_t(ch) * 4 + 2]);
    const float w3 = __half2float(w_conv[size_t(ch) * 4 + 3]);

    // Ring window of last 9 values in registers!
    float h[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        h[i] = ple_hist[size_t(i) * kHCDim + ch];
    }

    for (int t = 0; t < n_tokens; ++t) {
        const size_t pos = size_t(t) * kHCDim + ch;
        const float  cur = normed[pos];
        // tap 0 = t-9 (h[0]), tap 1 = t-6 (h[3]), tap 2 = t-3 (h[6]), tap 3 = t (cur)
        float        c   = fmaf(w0, h[0], fmaf(w1, h[3], fmaf(w2, h[6], w3 * cur)));
        c                = c / (1.0f + expf(-c));  // silu
        res_hc[pos] += gated[pos] + c;

        // Shift window by 1
        h[0] = h[1];
        h[1] = h[2];
        h[2] = h[3];
        h[3] = h[4];
        h[4] = h[5];
        h[5] = h[6];
        h[6] = h[7];
        h[7] = h[8];
        h[8] = cur;
        if (ple_hist_snap && t < 3 && t + 1 < n_tokens) {
            float * dst = ple_hist_snap + size_t(t) * 9 * kHCDim;
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                dst[size_t(i) * kHCDim + ch] = h[i];
            }
        }
    }
    if (update_hist) {
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            ple_hist[size_t(i) * kHCDim + ch] = h[i];
        }
    }
}

// ============================================================================
// 5. Qwen 4 GDN Decode (2-Kernel Fused with SIGMOID(z) Output Gate + O(1) Snapshots!)
// ============================================================================
// Kernel 1: Conv1d (width=4) + SiLU + L2-norm Q/K for T=1..4 tokens (reads from qkv_gate [T, 12288] rows 0..8191).
// Optional `conv_snap` [3][8192*3] saves post-token conv history for t=0,1,2 (zero-replay MTP rollback!).
// Grid: 64 blocks (8192 / 128), Block: 128 threads.
// A second grid dimension addresses independent histories. In this specialization
// each CTA sees exactly one token and never writes a speculative snapshot.
struct GDNHistories {
    float * rows[kMaxARRows];
};

template <typename History>
__global__ __launch_bounds__(128) void qwen4_gdn_conv_norm_kernel(const float * __restrict__ qkv_gate,
                                                                  const float * __restrict__ conv_w,
                                                                  History history,
                                                                  float * __restrict__ conv_snap,
                                                                  float * __restrict__ conv_out,
                                                                  int   n_tokens,
                                                                  bool  update_hist,
                                                                  float eps) {
    float * conv_hist;
    if constexpr (std::is_same_v<History, GDNHistories>) {
        const int r = int(blockIdx.y);
        conv_hist   = history.rows[r];
        qkv_gate += r * 12288;
        conv_out += r * 8192;
        conv_snap = nullptr;
        n_tokens  = 1;
    } else {
        conv_hist = history;
    }
    const int ch = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (ch >= 8192) {
        return;
    }
    const float w0 = conv_w[size_t(ch) * 4 + 0];
    const float w1 = conv_w[size_t(ch) * 4 + 1];
    const float w2 = conv_w[size_t(ch) * 4 + 2];
    const float w3 = conv_w[size_t(ch) * 4 + 3];
    float       h0 = conv_hist[size_t(ch) * 3 + 0];
    float       h1 = conv_hist[size_t(ch) * 3 + 1];
    float       h2 = conv_hist[size_t(ch) * 3 + 2];

    float vals[4];
    for (int t = 0; t < n_tokens; ++t) {
        const float x = qkv_gate[size_t(t) * 12288 + ch];
        float       c = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        vals[t]       = c / (1.0f + expf(-c));
        h0            = h1;
        h1            = h2;
        h2            = x;
        if (conv_snap && t < 3 && t + 1 < n_tokens) {
            float * sd = conv_snap + size_t(t) * 8192 * 3 + size_t(ch) * 3;
            sd[0]      = h0;
            sd[1]      = h1;
            sd[2]      = h2;
        }
    }
    if (update_hist) {
        conv_hist[size_t(ch) * 3 + 0] = h0;
        conv_hist[size_t(ch) * 3 + 1] = h1;
        conv_hist[size_t(ch) * 3 + 2] = h2;
    }

    // L2-normalize Q (0..2047) and K (2048..4095) per 128-dim head inside the 128-thread CTA!
    if (ch < 4096) {
        __shared__ float sm[4];
        const int        lane = int(threadIdx.x) & 31;
        const int        wave = int(threadIdx.x) >> 5;
        for (int t = 0; t < n_tokens; ++t) {
            float ss = q4_wave_sum(vals[t] * vals[t]);
            if (lane == 0) {
                sm[wave] = ss;
            }
            __syncthreads();
            const float tot                 = sm[0] + sm[1] + sm[2] + sm[3];
            const float inv                 = rsqrtf(tot + eps);
            // Q heads (ch < 2048) also carry 1/sqrt(128) scale.
            const float sc                  = (ch < 2048) ? (inv * (1.0f / sqrtf(128.0f))) : inv;
            conv_out[size_t(t) * 8192 + ch] = vals[t] * sc;
            __syncthreads();
        }
    } else {
        for (int t = 0; t < n_tokens; ++t) {
            conv_out[size_t(t) * 8192 + ch] = vals[t];
        }
    }
}

// Prefill and sequential verification use [head, value, key]. Switch to
// [head, key, value] once on entry to independent decode. Each CTA owns
// both halves of a symmetric tile pair, so the transpose is its own inverse.
__global__ void transpose_gdn_state(float * state) {
    const int i = blockIdx.x, j = blockIdx.y;
    if (i > j) {
        return;
    }
    __shared__ float a[32][33], b[32][33];
    const int        x = threadIdx.x, y = threadIdx.y;
    float *          p = state + blockIdx.z * 128 * 128 + i * 32 * 128 + j * 32;
    float *          q = state + blockIdx.z * 128 * 128 + j * 32 * 128 + i * 32;
#pragma unroll
    for (int k = y; k < 32; k += 8) {
        a[k][x] = p[k * 128 + x];
        if (i != j) {
            b[k][x] = q[k * 128 + x];
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = y; k < 32; k += 8) {
        q[k * 128 + x] = a[x][k];
        if (i != j) {
            p[k * 128 + x] = b[x][k];
        }
    }
}

// One wave per router row. Keep the two sums in their original order so
// parallel selection cannot perturb expert weights at a quantization boundary.
__global__ void qwen4_route_kernel(const float * logits, int * ids, float * weights) {
    const int        lane = threadIdx.x, row = blockIdx.x;
    __shared__ float p[256];
    float            values[8], mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        values[i] = logits[row * 256 + 32 * i + lane];
        mx        = fmaxf(mx, values[i]);
    }
    mx = q4_wave_max(mx);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        values[i]        = expf(values[i] - mx);
        p[32 * i + lane] = values[i];
    }
    __syncthreads();
    float sum = 0.f;
    if (!lane) {
#pragma unroll 16
        for (int i = 0; i < 256; ++i) {
            sum += p[i];
        }
    }
    const float inv = 1.f / __shfl(sum, 0, 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // Keep IDs in range and distinct even for a nonfinite router row.
        // Propagate invalid weights to the output for finiteness checks.
        values[i] = isfinite(inv) ? values[i] * inv : 0.f;
    }
    float norm = 0.f, selected = 0.f;
    for (int k = 0; k < 8; ++k) {
        float best = -1.f;
        int   id   = 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (values[i] > best) {
                best = values[i];
                id   = 32 * i + lane;
            }
        }
        const float local = best;
        best              = q4_wave_max(local);
        // Pick the lowest expert index among equal probabilities.
        int winner        = local == best ? id : 256;
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            winner = min(winner, __shfl_xor(winner, m, 32));
        }
        if (lane == k) {
            ids[row * 8 + k] = winner;
            selected         = best;
        }
        norm += best;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (32 * i + lane == winner) {
                values[i] = -1.f;
            }
        }
    }
    if (lane < 8) {
        weights[row * 8 + lane] = selected * (norm > 0.f ? 1.f / norm : NAN);
    }
}

struct ExpertGroups {
    int            count;
    m4::UnionEntry entries[kMaxARRows * 8];
};

__global__ void router_projection(Matrix w, const float * x, float * out, int rows) {
    __shared__ float scratch[32];
    const int        first = 4 * int(blockIdx.y);
    m4::device::f32_row_task(w, x + first * kDim, out + first * 256, min(4, rows - first), blockIdx.x, 256, scratch);
}

// Group up to four assignments to an expert across the full batch. The
// atomic order affects only scheduling: each result goes to its original
// (token, rank) and the final weighted sum retains rank order.
__global__ void group_experts(const int * ids, int rows, ExpertGroups * groups) {
    __shared__ int counts[256], indices[256][4], total;
    const int      i = threadIdx.x;
    counts[i]        = 0;
    if (!i) {
        total = 0;
    }
    __syncthreads();
    const bool active = i < rows * 8;
    const int  expert = active ? ids[i] : 0;
    const int  rank   = active ? atomicAdd(counts + expert, 1) : 0;
    __syncthreads();
    if (active && rank % 4 == 0) {
        indices[expert][rank / 4] = atomicAdd(&total, 1);
    }
    __syncthreads();
    if (!i) {
        groups->count = total;
    }
    if (active) {
        auto & entry = groups->entries[indices[expert][rank / 4]];
        if (rank % 4 == 0) {
            entry.id         = expert;
            entry.token_mask = (1u << min(4, counts[expert] - rank)) - 1;
        }
        entry.slot[rank % 4] = i;
    }
}

template <int Type, bool Down>
__global__ __launch_bounds__(128) void grouped_projection(Matrix               w,
                                                          const int8_t *       q,
                                                          const float *        d,
                                                          float *              out,
                                                          const ExpertGroups * groups) {
    constexpr int rows = Down ? 2048 : 512;
    w.rows             = rows;
    w.cols             = Down ? 512 : 2048;
    for (int task = blockIdx.x * 4 + threadIdx.x / 32; task < groups->count * rows; task += gridDim.x * 4) {
        const auto * entry = &groups->entries[task / rows];
        const int    n     = __popc(entry->token_mask);
        if (n == 1) {
            m4::device::row_task<Type, false, 1, true>(w, q, d, out, 1, entry, Down, task % rows);
        } else if (n == 2) {
            m4::device::row_task<Type, false, 2, true>(w, q, d, out, 2, entry, Down, task % rows);
        } else {
            m4::device::row_task<Type, false, 4, true>(w, q, d, out, n, entry, Down, task % rows);
        }
    }
}

// Kernel 2: GDN Recurrence + RMSNorm + SIGMOID(z) gate + Q8_1 quantize (for ssm_out)!
// Optional `state_snap` [3][32*128*128] saves post-token state for t=0,1,2 (zero-replay MTP rollback!).
// Grid: 32 blocks (1 per value head), Block: 128 threads (1 thread per V dim).
template <typename History>
__global__ __launch_bounds__(128) void qwen4_gdn_recur_sigmoid_quant_kernel(const float * __restrict__ conv_out,
                                                                            const float * __restrict__ qkv_gate,
                                                                            const float * __restrict__ beta_alpha,
                                                                            const float * __restrict__ dt_bias,
                                                                            const float * __restrict__ decay_a,
                                                                            const float * __restrict__ ssm_norm,
                                                                            History history,
                                                                            float * __restrict__ state_snap,
                                                                            int8_t * __restrict__ out_q8,
                                                                            float * __restrict__ out_d,
                                                                            int   n_tokens,
                                                                            bool  update_state,
                                                                            float eps) {
    float * state;
    if constexpr (std::is_same_v<History, GDNHistories>) {
        const int r = int(blockIdx.y);
        state       = history.rows[r];
        conv_out += r * 8192;
        qkv_gate += r * 12288;
        beta_alpha += r * 64;
        out_q8 += r * 4096;
        out_d += r * 128;
        state_snap = nullptr;
        n_tokens   = 1;
    } else {
        state = history;
    }
    __shared__ float q_s[128], k_s[128], sm_rms[4];
    const int        h    = int(blockIdx.x);   // 0..31
    const int        kh   = h & 15;            // 0..15 (16 key heads repeated across 32 value heads: h % 16)
    const int        v    = int(threadIdx.x);  // 0..127
    const int        wave = v >> 5;
    const int        lane = v & 31;

    constexpr bool independent = std::is_same_v<History, GDNHistories>;
    constexpr int  stride      = independent ? 128 : 1;
    float *        srow        = state + size_t(h) * 128 * 128 + (independent ? v : v * 128);
    float          sreg[128];
#pragma unroll
    for (int d = 0; d < 128; ++d) {
        sreg[d] = srow[d * stride];
    }

    const float nw = ssm_norm[v];
    const float db = dt_bias[h];
    const float da = decay_a[h];

    for (int t = 0; t < n_tokens; ++t) {
        q_s[v] = conv_out[size_t(t) * 8192 + kh * 128 + v];
        k_s[v] = conv_out[size_t(t) * 8192 + 2048 + kh * 128 + v];
        __syncthreads();

        const float beta_raw  = beta_alpha[size_t(t) * 64 + h];
        const float alpha_raw = beta_alpha[size_t(t) * 64 + 32 + h];
        const float b         = 1.0f / (1.0f + expf(-beta_raw));
        const float a_in      = alpha_raw + db;
        const float sp        = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
        const float g         = expf(sp * da);

        float sk = 0.0f;
#pragma unroll
        for (int d = 0; d < 128; ++d) {
            sreg[d] *= g;
            sk = fmaf(sreg[d], k_s[d], sk);
        }
        const float v_in  = conv_out[size_t(t) * 8192 + 4096 + h * 128 + v];
        const float delta = b * (v_in - sk);
        float       sq    = 0.0f;
#pragma unroll
        for (int d = 0; d < 128; ++d) {
            sreg[d] = fmaf(delta, k_s[d], sreg[d]);
            sq      = fmaf(sreg[d], q_s[d], sq);
        }

        if (state_snap && t < 3 && t + 1 < n_tokens) {
            float * sd = state_snap + size_t(t) * 32 * 128 * 128 + (size_t(h) * 128 + v) * 128;
#pragma unroll
            for (int d = 0; d < 128; ++d) {
                sd[d] = sreg[d];
            }
        }

        // Per-head RMSNorm across 128 V-dims + SIGMOID(z) gate (Qwen 4 difference!) + Q8_1 quantize!
        float ss = q4_wave_sum(sq * sq);
        if (lane == 0) {
            sm_rms[wave] = ss;
        }
        __syncthreads();
        const float inv = rsqrtf((sm_rms[0] + sm_rms[1] + sm_rms[2] + sm_rms[3]) / 128.0f + eps);
        const float zv  = qkv_gate[size_t(t) * 12288 + 8192 + h * 128 + v];
        const float out = ((sq * inv) * nw) * (1.0f / (1.0f + expf(-zv)));

        const float mx                         = q4_wave_max(fabsf(out));
        const float d_q                        = mx / 127.0f;
        out_q8[size_t(t) * 4096 + h * 128 + v] = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(out / d_q));
        if (lane == 0) {
            out_d[size_t(t) * 128 + h * 4 + wave] = __half2float(__float2half_rn(d_q));
        }
        __syncthreads();
    }

    if (update_state) {
#pragma unroll
        for (int d = 0; d < 128; ++d) {
            srow[d * stride] = sreg[d];
        }
    }
}

// ============================================================================
// 6. Full Attention Helpers + QSA Sparse Indexer (compress_ratio=4, top_k=2048)
// ============================================================================

// Store raw indexer keys [T, 128] into per-layer FP16 cache [capacity, 128] (device-parameterized base_pos for HIP Graphs!).
struct IndexCaches {
    __half * rows[kMaxARRows];
};

__global__ void store_index_rows(const float * keys, IndexCaches caches, const int * positions) {
    const int row = blockIdx.x, d = threadIdx.x;
    caches.rows[row][size_t(positions[row]) * kIdxDim + d] = __float2half_rn(keys[row * kIdxDim + d]);
}

__global__ __launch_bounds__(128) void qsa_store_k_dev_kernel(const float * __restrict__ idx_k,
                                                              __half * __restrict__ idx_k_cache,
                                                              const int * __restrict__ d_base_pos,
                                                              int n_tokens) {
    const int d = int(threadIdx.x);
    const int t = int(blockIdx.x);
    if (t >= n_tokens || d >= kIdxDim) {
        return;
    }
    const int base_pos                              = *d_base_pos;
    idx_k_cache[size_t(base_pos + t) * kIdxDim + d] = __float2half_rn(idx_k[size_t(t) * kIdxDim + d]);
}

// Store raw indexer keys [T, 128] into per-layer FP16 cache [capacity, 128].
__global__ __launch_bounds__(128) void qsa_store_k_kernel(const float * __restrict__ idx_k,
                                                          __half * __restrict__ idx_k_cache,
                                                          int base_pos,
                                                          int n_tokens) {
    const int d = int(threadIdx.x);
    const int t = int(blockIdx.x);
    if (t >= n_tokens || d >= kIdxDim) {
        return;
    }
    idx_k_cache[size_t(base_pos + t) * kIdxDim + d] = __float2half_rn(idx_k[size_t(t) * kIdxDim + d]);
}

// Pool 4 consecutive indexer keys -> RMSNorm (indexer.k_norm) -> RoPE (rope_dim=64) at block position b*4.
// Grid: n_blocks, Block: 128 threads.
__global__ __launch_bounds__(128) void qsa_pool_norm_rope_kernel(const __half * __restrict__ idx_k_cache,
                                                                 const float * __restrict__ k_norm,
                                                                 __half * __restrict__ k_blk_cache,
                                                                 int   first_blk,
                                                                 int   n_blks,
                                                                 float freq_base,
                                                                 float eps) {
    __shared__ float sm[4], vec[128];
    const int        b = first_blk + int(blockIdx.x);
    if (int(blockIdx.x) >= n_blks) {
        return;
    }
    const int d    = int(threadIdx.x);
    const int wave = d >> 5;
    const int lane = d & 31;
    const int p0   = b * kQSARatio;
    float     v    = 0.25f * (__half2float(idx_k_cache[size_t(p0 + 0) * kIdxDim + d]) +
                       __half2float(idx_k_cache[size_t(p0 + 1) * kIdxDim + d]) +
                       __half2float(idx_k_cache[size_t(p0 + 2) * kIdxDim + d]) +
                       __half2float(idx_k_cache[size_t(p0 + 3) * kIdxDim + d]));
    float     ss   = q4_wave_sum(v * v);
    if (lane == 0) {
        sm[wave] = ss;
    }
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(kIdxDim) + eps);
    vec[d]          = (v * inv) * k_norm[d];
    __syncthreads();

    float out = vec[d];
    if (d < 64) {
        // NeoX-style IMRoPE on dims 0..63 (pair d and d+32 for d<32, matches Qwen3.5/4!)
        const int   pair  = (d < 32) ? d : (d - 32);
        const float theta = float(p0) * powf(freq_base, -float(2 * pair) / 64.0f);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = vec[pair], x1 = vec[pair + 32];
        out = (d < 32) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    k_blk_cache[size_t(b) * kIdxDim + d] = __float2half_rn(out);
}

// Norm + RoPE indexer queries [T, 4, 128] in place.
// Grid: dim3(4, T), Block: 128 threads.
__global__ __launch_bounds__(128) void qsa_norm_rope_q_kernel(float * __restrict__ idx_q,
                                                              const float * __restrict__ q_norm,
                                                              int   base_pos,
                                                              int   n_tokens,
                                                              float freq_base,
                                                              float eps) {
    __shared__ float sm[4], vec[128];
    const int        h = int(blockIdx.x);
    const int        t = int(blockIdx.y);
    if (t >= n_tokens) {
        return;
    }
    const int   d    = int(threadIdx.x);
    const int   wave = d >> 5;
    const int   lane = d & 31;
    float *     qp   = idx_q + (size_t(t) * kIdxHeads + h) * kIdxDim;
    const float v    = qp[d];
    float       ss   = q4_wave_sum(v * v);
    if (lane == 0) {
        sm[wave] = ss;
    }
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(kIdxDim) + eps);
    vec[d]          = (v * inv) * q_norm[d];
    __syncthreads();

    float out = vec[d];
    if (d < 64) {
        const int   pair  = (d < 32) ? d : (d - 32);
        const float theta = float(base_pos + t) * powf(freq_base, -float(2 * pair) / 64.0f);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = vec[pair], x1 = vec[pair + 32];
        out = (d < 32) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    qp[d] = out;
}

// Score all complete causal blocks b < (pos+1)/4: score[t, b] = sum_{h=0..3} max(0, dot(q[t, h], k_blk[b])).
// Grid: dim3((n_blks + 3) / 4, T), Block: 128 (4 waves = 4 blocks/CTA).
__global__ __launch_bounds__(128) void qsa_score_blocks_kernel(const float * __restrict__ idx_q,
                                                               const __half * __restrict__ k_blk_cache,
                                                               float * __restrict__ scores,
                                                               int base_pos,
                                                               int n_tokens,
                                                               int n_blks) {
    const int b    = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int t    = int(blockIdx.y);
    const int lane = int(threadIdx.x) & 31;
    if (t >= n_tokens || b >= n_blks) {
        return;
    }
    const int pos = base_pos + t;
    if ((b + 1) * kQSARatio > pos + 1) {
        if (lane == 0) {
            scores[size_t(t) * n_blks + b] = -INFINITY;
        }
        return;
    }
    const __half * kb = k_blk_cache + size_t(b) * kIdxDim;
    float          k4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        k4[i] = __half2float(kb[lane * 4 + i]);
    }
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 qv = *reinterpret_cast<const float4 *>(idx_q + (size_t(t) * kIdxHeads + h) * kIdxDim + lane * 4);
        float        d  = fmaf(qv.x, k4[0], fmaf(qv.y, k4[1], fmaf(qv.z, k4[2], qv.w * k4[3])));
        d               = q4_wave_sum(d);
        if (lane == 0) {
            total += fmaxf(d, 0.0f);
        }
    }
    if (lane == 0) {
        scores[size_t(t) * n_blks + b] = total;
    }
}

// Select top-512 complete blocks per query token -> expand to <= 2051 selected KV indices!
// Grid: T, Block: 256 threads. Uses iterative bitonic/threshold selection in LDS for fast O(N) top-512.
__global__ __launch_bounds__(256) void qsa_select_topk_kernel(const float * __restrict__ scores,
                                                              int32_t * __restrict__ sel_kv,
                                                              int32_t * __restrict__ sel_counts,
                                                              int base_pos,
                                                              int n_tokens,
                                                              int n_blks) {
    const int t = int(blockIdx.x);
    if (t >= n_tokens) {
        return;
    }
    const int pos      = base_pos + t;
    const int complete = (pos + 1) / kQSARatio;
    const int tail_len = (pos + 1) - complete * kQSARatio;
    int32_t * out      = sel_kv + size_t(t) * (kQSATopK + kQSARatio);

    if (complete <= kQSAMaxBlks) {
        const int total = pos + 1;
        for (int i = int(threadIdx.x); i < total; i += 256) {
            out[i] = i;
        }
        if (threadIdx.x == 0) {
            sel_counts[t] = total;
        }
        return;
    }

    // Scores are sums of positive parts. Their unsigned float bits preserve
    // order, including adjacent floats and large gaps. Find the exact kth key.
    __shared__ int counts[8];
    __shared__ int total_selected;
    const float *  sc   = scores + size_t(t) * n_blks;
    const int      tid  = int(threadIdx.x);
    const int      wave = tid >> 5;
    const int      lane = tid & 31;

    uint32_t threshold = 0;
    for (int bit = 30; bit >= 0; --bit) {
        const auto mid = threshold | (1u << bit);
        int        c   = 0;
        for (int b = tid; b < complete; b += 256) {
            c += __float_as_uint(sc[b]) >= mid;
        }
        for (int m = 16; m; m >>= 1) {
            c += __shfl_xor(c, m, 32);
        }
        if (!lane) {
            counts[wave] = c;
        }
        __syncthreads();
        int total = 0;
        for (int w = 0; w < 8; ++w) {
            total += counts[w];
        }
        if (total >= kQSAMaxBlks) {
            threshold = mid;
        }
        __syncthreads();
    }
    // Emit in stable block order, then fill ties by ascending block ID.
    // Atomic reservations made both ties and the softmax reduction order
    // depend on wave scheduling when another sequence joined the batch.
    if (!tid) {
        total_selected = 0;
    }
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        for (int base = 0; base < complete; base += 256) {
            const int  b = base + tid;
            const bool take =
                b < complete && (pass == 0 ? __float_as_uint(sc[b]) > threshold : __float_as_uint(sc[b]) == threshold);
            const unsigned mask = unsigned(__ballot(take));
            if (!lane) {
                counts[wave] = __popc(mask);
            }
            __syncthreads();
            if (!tid) {
                for (int w = 0; w < 8; ++w) {
                    const int offset = total_selected;
                    total_selected += counts[w];
                    counts[w] = offset;
                }
            }
            __syncthreads();
            const int slot = counts[wave] + __popc(mask & ((1u << lane) - 1));
            if (take && slot < kQSAMaxBlks) {
                for (int j = 0; j < kQSARatio; ++j) {
                    out[slot * kQSARatio + j] = b * kQSARatio + j;
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        const int n_b = min(total_selected, kQSAMaxBlks);
        for (int j = 0; j < tail_len; ++j) {
            out[n_b * 4 + j] = complete * 4 + j;
        }
        sel_counts[t] = n_b * 4 + tail_len;
    }
}

// High-Speed GQA-8x-Reuse Sparse Attention over selected KV indices `sel_kv [T, <=2051]`!
// 1 CTA = 1 KV head x 8 GQA query heads x 1 token (8 waves, 1 wave per query head, 8 dims/lane in registers!).
// Tiles 4 KV tokens into LDS (4 KiB) with 100% coalesced loads -> 8x less KV DRAM BW + 8x fewer barriers!
// Grid: dim3(2, T), Block: 256 threads (8 waves).
__global__ __launch_bounds__(256) void qsa_sparse_gqa_kernel(const float * __restrict__ q_all,
                                                             const __half * __restrict__ kc,
                                                             const __half * __restrict__ vc,
                                                             const int32_t * __restrict__ sel_kv,
                                                             const int32_t * __restrict__ sel_counts,
                                                             float * __restrict__ out,
                                                             int  capacity,
                                                             int  n_tokens,
                                                             bool kv_q8) {
    __shared__ float ks[4][256];
    __shared__ float vs[4][256];

    const int kvh = int(blockIdx.x);  // 0..1
    const int t   = int(blockIdx.y);  // 0..T-1
    if (t >= n_tokens) {
        return;
    }
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;  // 0..7 -> query head h = kvh*8 + wave
    const int lane = tid & 31;  // owns dims [lane*8 .. lane*8+7]
    const int qh   = kvh * 8 + wave;

    const float4 * qp = reinterpret_cast<const float4 *>(q_all + (size_t(t) * 16 + qh) * 256 + lane * 8);
    const float4   q0 = qp[0], q1 = qp[1];
    float          q[8] = { q0.x * 0.0625f, q0.y * 0.0625f, q0.z * 0.0625f, q0.w * 0.0625f,
                            q1.x * 0.0625f, q1.y * 0.0625f, q1.z * 0.0625f, q1.w * 0.0625f };

    const int32_t * idxs  = sel_kv + size_t(t) * (kQSATopK + kQSARatio);
    const int       count = sel_counts[t];

    const __half *        kh_f16 = kc + size_t(kvh) * capacity * 256;
    const __half *        vh_f16 = vc + size_t(kvh) * capacity * 256;
    const unsigned char * kh_q8  = reinterpret_cast<const unsigned char *>(kc) + size_t(kvh) * capacity * 272;
    const unsigned char * vh_q8  = reinterpret_cast<const unsigned char *>(vc) + size_t(kvh) * capacity * 272;

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float o[8]  = {};

    for (int base = 0; base < count; base += 4) {
        const int lim = min(4, count - base);
        // All 256 threads cooperatively load `lim` KV tokens (1 thread = 1 dim per token -> 100% coalesced!)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < lim) {
                const int pos = idxs[base + j];
                if (kv_q8) {
                    const unsigned char * kp = kh_q8 + size_t(pos) * 272 + (tid >> 5) * 34;
                    const unsigned char * vp = vh_q8 + size_t(pos) * 272 + (tid >> 5) * 34;
                    ks[j][tid]               = q4_half_at(kp) * float(int8_t(kp[2 + (tid & 31)]));
                    vs[j][tid]               = q4_half_at(vp) * float(int8_t(vp[2 + (tid & 31)]));
                } else {
                    ks[j][tid] = __half2float(kh_f16[size_t(pos) * 256 + tid]);
                    vs[j][tid] = __half2float(vh_f16[size_t(pos) * 256 + tid]);
                }
            }
        }
        __syncthreads();

        // Each wave independently computes all 4 KV tokens with ZERO cross-wave sync!
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < lim) {
                const float4 * kp = reinterpret_cast<const float4 *>(&ks[j][lane * 8]);
                const float4 * vp = reinterpret_cast<const float4 *>(&vs[j][lane * 8]);
                const float4   k0 = kp[0], k1 = kp[1];
                float          dot = fmaf(q[0], k0.x, fmaf(q[1], k0.y, fmaf(q[2], k0.z, q[3] * k0.w)));
                dot                = fmaf(q[4], k1.x, fmaf(q[5], k1.y, fmaf(q[6], k1.z, fmaf(q[7], k1.w, dot))));
                const float  score = q4_wave_sum(dot);
                const float  m_new = fmaxf(m_run, score);
                const float  alpha = expf(m_run - m_new);
                const float  beta  = expf(score - m_new);
                const float4 v0 = vp[0], v1 = vp[1];
                o[0]  = fmaf(o[0], alpha, beta * v0.x);
                o[1]  = fmaf(o[1], alpha, beta * v0.y);
                o[2]  = fmaf(o[2], alpha, beta * v0.z);
                o[3]  = fmaf(o[3], alpha, beta * v0.w);
                o[4]  = fmaf(o[4], alpha, beta * v1.x);
                o[5]  = fmaf(o[5], alpha, beta * v1.y);
                o[6]  = fmaf(o[6], alpha, beta * v1.z);
                o[7]  = fmaf(o[7], alpha, beta * v1.w);
                l_run = fmaf(l_run, alpha, beta);
                m_run = m_new;
            }
        }
        __syncthreads();
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float4 *    op    = reinterpret_cast<float4 *>(out + (size_t(t) * 16 + qh) * 256 + lane * 8);
    op[0]             = make_float4(o[0] * inv_l, o[1] * inv_l, o[2] * inv_l, o[3] * inv_l);
    op[1]             = make_float4(o[4] * inv_l, o[5] * inv_l, o[6] * inv_l, o[7] * inv_l);
}

// Fused Q/K RMSNorm + IMRoPE (rope_dim=64) + KV cache store + gate split for Qwen 4 full attention!
// q_full [T, 8192] holds interleaved [q_h (256) | gate_h (256)] for h=0..15.
// Grid: dim3(18, T) (0..15 = Q heads, 16..17 = K/V heads), Block: 256 threads.
__global__ __launch_bounds__(256) void qwen4_attn_prep_kv_kernel(const float * __restrict__ q_full,
                                                                 const float * __restrict__ k_raw,
                                                                 const float * __restrict__ v_raw,
                                                                 const float * __restrict__ q_norm,
                                                                 const float * __restrict__ k_norm,
                                                                 float * __restrict__ q_out,
                                                                 float * __restrict__ gate_out,
                                                                 void * __restrict__ kc,
                                                                 void * __restrict__ vc,
                                                                 int   base_pos,
                                                                 int   capacity,
                                                                 int   n_tokens,
                                                                 bool  kv_q8,
                                                                 float freq_base,
                                                                 float eps) {
    __shared__ float sm[8], vec[256];
    const int        blk = int(blockIdx.x);  // 0..15 Q, 16..17 K/V
    const int        t   = int(blockIdx.y);
    if (t >= n_tokens) {
        return;
    }
    const int d    = int(threadIdx.x);
    const int wave = d >> 5;
    const int lane = d & 31;
    const int pos  = base_pos + t;

    if (blk < 16) {
        const float * qp                           = q_full + size_t(t) * 8192 + size_t(blk * 2) * 256;
        const float   v                            = qp[d];
        gate_out[(size_t(t) * 16 + blk) * 256 + d] = qp[256 + d];
        float ss                                   = q4_wave_sum(v * v);
        if (lane == 0) {
            sm[wave] = ss;
        }
        __syncthreads();
        const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7]) / 256.0f + eps);
        vec[d]          = (v * inv) * q_norm[d];
        __syncthreads();
        float out = vec[d];
        if (d < 64) {
            const int   pair  = (d < 32) ? d : (d - 32);
            const float theta = float(pos) * powf(freq_base, -float(2 * pair) / 64.0f);
            const float cs = cosf(theta), sn = sinf(theta);
            const float x0 = vec[pair], x1 = vec[pair + 32];
            out = (d < 32) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
        q_out[(size_t(t) * 16 + blk) * 256 + d] = out;
    } else {
        const int     kvh = blk - 16;
        const float * kp  = k_raw + (size_t(t) * 2 + kvh) * 256;
        const float * vp  = v_raw + (size_t(t) * 2 + kvh) * 256;
        const float   kv  = kp[d];
        float         ss  = q4_wave_sum(kv * kv);
        if (lane == 0) {
            sm[wave] = ss;
        }
        __syncthreads();
        const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7]) / 256.0f + eps);
        vec[d]          = (kv * inv) * k_norm[d];
        __syncthreads();
        float kout = vec[d];
        if (d < 64) {
            const int   pair  = (d < 32) ? d : (d - 32);
            const float theta = float(pos) * powf(freq_base, -float(2 * pair) / 64.0f);
            const float cs = cosf(theta), sn = sinf(theta);
            const float x0 = vec[pair], x1 = vec[pair + 32];
            kout = (d < 32) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
        const float vout = vp[d];
        if (kv_q8) {
            unsigned char * kdst = static_cast<unsigned char *>(kc) + (size_t(kvh) * capacity + pos) * 272 + wave * 34;
            unsigned char * vdst = static_cast<unsigned char *>(vc) + (size_t(kvh) * capacity + pos) * 272 + wave * 34;
            const float     kmx  = q4_wave_max(fabsf(kout));
            const float     kd   = kmx / 127.0f;
            kdst[2 + lane]       = static_cast<unsigned char>((kmx == 0.0f) ? 0 : int8_t(roundf(kout / kd)));
            if (lane == 0) {
                const uint16_t hb = __half_as_ushort(__float2half_rn(kd));
                kdst[0]           = static_cast<unsigned char>(hb & 0xFFu);
                kdst[1]           = static_cast<unsigned char>(hb >> 8);
            }
            const float vmx = q4_wave_max(fabsf(vout));
            const float vd  = vmx / 127.0f;
            vdst[2 + lane]  = static_cast<unsigned char>((vmx == 0.0f) ? 0 : int8_t(roundf(vout / vd)));
            if (lane == 0) {
                const uint16_t hb = __half_as_ushort(__float2half_rn(vd));
                vdst[0]           = static_cast<unsigned char>(hb & 0xFFu);
                vdst[1]           = static_cast<unsigned char>(hb >> 8);
            }
        } else {
            static_cast<__half *>(kc)[(size_t(kvh) * capacity + pos) * 256 + d] = __float2half_rn(kout);
            static_cast<__half *>(vc)[(size_t(kvh) * capacity + pos) * 256 + d] = __float2half_rn(vout);
        }
    }
}

// Apply sigmoid(gate) to attention output [T, 4096] -> quantize to Q8_1 (and/or BF16)!
__global__ __launch_bounds__(256) void qwen4_attn_gate_quant_kernel(const float * __restrict__ attn_out,
                                                                    const float * __restrict__ gate,
                                                                    int8_t * __restrict__ out_q8,
                                                                    float * __restrict__ out_d,
                                                                    uint16_t * __restrict__ out_bf16,
                                                                    int n_tokens) {
    const int grp  = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);  // 0..127 (4096 / 32)
    const int t    = int(blockIdx.y);
    const int lane = int(threadIdx.x) & 31;
    if (t >= n_tokens || grp >= 128) {
        return;
    }
    const size_t pos = size_t(t) * 4096 + grp * 32 + lane;
    const float  v   = attn_out[pos] * (1.0f / (1.0f + expf(-gate[pos])));
    if (out_bf16) {
        out_bf16[pos] = prefill_fast::f32_to_bf16_rne(v);
    }
    if (out_q8) {
        const float mx = q4_wave_max(fabsf(v));
        const float d  = mx / 127.0f;
        out_q8[pos]    = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(v / d));
        if (lane == 0) {
            out_d[size_t(t) * 128 + grp] = __half2float(__float2half_rn(d));
        }
    }
}

// ============================================================================
// 7. Fast GPU Argmax (248,320 logits or draft shortlist)
// ============================================================================
__global__ __launch_bounds__(256) void qwen4_argmax_stage1_kernel(const float * __restrict__ logits,
                                                                  float * __restrict__ part_val,
                                                                  int32_t * __restrict__ part_idx,
                                                                  int n) {
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    const int          tid  = int(threadIdx.x);
    const int          wave = tid >> 5;
    const int          lane = tid & 31;

    float   mx = -INFINITY;
    int32_t id = 0;
    for (int i = int(blockIdx.x) * 256 + tid; i < n; i += int(gridDim.x) * 256) {
        const float v = logits[i];
        if (v > mx) {
            mx = v;
            id = i;
        }
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        const float   ov = __shfl_xor(mx, m, 32);
        const int32_t oi = __shfl_xor(id, m, 32);
        if (ov > mx || (ov == mx && oi < id)) {
            mx = ov;
            id = oi;
        }
    }
    if (lane == 0) {
        sv[wave] = mx;
        si[wave] = id;
    }
    __syncthreads();
    if (wave == 0) {
        mx = (lane < 8) ? sv[lane] : -INFINITY;
        id = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int m = 4; m; m >>= 1) {
            const float   ov = __shfl_xor(mx, m, 32);
            const int32_t oi = __shfl_xor(id, m, 32);
            if (ov > mx || (ov == mx && oi < id)) {
                mx = ov;
                id = oi;
            }
        }
        if (lane == 0) {
            part_val[blockIdx.x] = mx;
            part_idx[blockIdx.x] = id;
        }
    }
}

__global__ __launch_bounds__(256) void qwen4_argmax_stage2_kernel(const float * __restrict__ part_val,
                                                                  const int32_t * __restrict__ part_idx,
                                                                  int32_t * __restrict__ out_id,
                                                                  int n_parts) {
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    const int          tid  = int(threadIdx.x);
    const int          wave = tid >> 5;
    const int          lane = tid & 31;
    float              mx   = -INFINITY;
    int32_t            id   = 0;
    for (int i = tid; i < n_parts; i += 256) {
        const float   v = part_val[i];
        const int32_t k = part_idx[i];
        if (v > mx || (v == mx && k < id)) {
            mx = v;
            id = k;
        }
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        const float   ov = __shfl_xor(mx, m, 32);
        const int32_t oi = __shfl_xor(id, m, 32);
        if (ov > mx || (ov == mx && oi < id)) {
            mx = ov;
            id = oi;
        }
    }
    if (lane == 0) {
        sv[wave] = mx;
        si[wave] = id;
    }
    __syncthreads();
    if (wave == 0) {
        mx = (lane < 8) ? sv[lane] : -INFINITY;
        id = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int m = 4; m; m >>= 1) {
            const float   ov = __shfl_xor(mx, m, 32);
            const int32_t oi = __shfl_xor(id, m, 32);
            if (ov > mx || (ov == mx && oi < id)) {
                mx = ov;
                id = oi;
            }
        }
        if (lane == 0) {
            *out_id = id;
        }
    }
}

// Store K (RMSNorm + IMRoPE) and V into per-layer KV cache (FP16 or Q8_0), skipping Q/gate.
// Used for blk.40 MTP prompt prefill and graphed full-acceptance KV catch-up.
// Grid: dim3(2, T), Block: 256 threads.
template <bool DevPos>
__global__ __launch_bounds__(256) void qwen4_kv_store_only_kernel(const float * __restrict__ k_raw,
                                                                  const float * __restrict__ v_raw,
                                                                  const float * __restrict__ k_norm,
                                                                  void * __restrict__ kc,
                                                                  void * __restrict__ vc,
                                                                  int base_pos_arg,
                                                                  const int * __restrict__ d_base_pos,
                                                                  int   capacity,
                                                                  int   n_tokens,
                                                                  bool  kv_q8,
                                                                  float freq_base,
                                                                  float eps) {
    __shared__ float sm[8], vec[256];
    const int        kvh = int(blockIdx.x);
    const int        t   = int(blockIdx.y);
    if (t >= n_tokens) {
        return;
    }
    const int     d        = int(threadIdx.x);
    const int     wave     = d >> 5;
    const int     lane     = d & 31;
    const int     base_pos = DevPos ? *d_base_pos : base_pos_arg;
    const int     pos      = base_pos + t;
    const float * kp       = k_raw + (size_t(t) * 2 + kvh) * 256;
    const float * vp       = v_raw + (size_t(t) * 2 + kvh) * 256;
    const float   kv       = kp[d];
    float         ss       = q4_wave_sum(kv * kv);
    if (lane == 0) {
        sm[wave] = ss;
    }
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7]) / 256.0f + eps);
    vec[d]          = (kv * inv) * k_norm[d];
    __syncthreads();
    float kout = vec[d];
    if (d < 64) {
        const int   pair  = (d < 32) ? d : (d - 32);
        const float theta = float(pos) * powf(freq_base, -float(2 * pair) / 64.0f);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = vec[pair], x1 = vec[pair + 32];
        kout = (d < 32) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    const float vout = vp[d];
    if (kv_q8) {
        unsigned char * kdst = static_cast<unsigned char *>(kc) + (size_t(kvh) * capacity + pos) * 272 + wave * 34;
        unsigned char * vdst = static_cast<unsigned char *>(vc) + (size_t(kvh) * capacity + pos) * 272 + wave * 34;
        const float     kmx  = q4_wave_max(fabsf(kout));
        const float     kd   = kmx / 127.0f;
        kdst[2 + lane]       = static_cast<unsigned char>((kmx == 0.0f) ? 0 : int8_t(roundf(kout / kd)));
        if (lane == 0) {
            const uint16_t hb = __half_as_ushort(__float2half_rn(kd));
            kdst[0]           = static_cast<unsigned char>(hb & 0xFFu);
            kdst[1]           = static_cast<unsigned char>(hb >> 8);
        }
        const float vmx = q4_wave_max(fabsf(vout));
        const float vd  = vmx / 127.0f;
        vdst[2 + lane]  = static_cast<unsigned char>((vmx == 0.0f) ? 0 : int8_t(roundf(vout / vd)));
        if (lane == 0) {
            const uint16_t hb = __half_as_ushort(__float2half_rn(vd));
            vdst[0]           = static_cast<unsigned char>(hb & 0xFFu);
            vdst[1]           = static_cast<unsigned char>(hb >> 8);
        }
    } else {
        static_cast<__half *>(kc)[(size_t(kvh) * capacity + pos) * 256 + d] = __float2half_rn(kout);
        static_cast<__half *>(vc)[(size_t(kvh) * capacity + pos) * 256 + d] = __float2half_rn(vout);
    }
}

struct SnapshotTable {
    float * conv[30];
    float * conv_bak[30];
    float * gdn[30];
    float * gdn_bak[30];
    float * ple;
    float * ple_bak;
    int     n_gdn;
};

// Restore all 30 GDN states, conv histories, and optional PLE conv history in one vectorized launch.
// Grid: dim3(64, n_gdn + (ple ? 1 : 0)), Block: 256.
__global__ __launch_bounds__(256) void qwen4_restore_snapshot_kernel(SnapshotTable tab, int row) {
    const int layer = int(blockIdx.y);
    const int tid   = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int step  = int(gridDim.x) * 256;
    if (layer < tab.n_gdn) {
        constexpr int kGdnVec  = (32 * 128 * 128) / 4;
        constexpr int kConvVec = (8192 * 3) / 4;
        auto *        g_dst    = reinterpret_cast<float4 *>(tab.gdn[layer]);
        const auto *  g_src    = reinterpret_cast<const float4 *>(tab.gdn_bak[layer] + size_t(row) * 32 * 128 * 128);
        for (int i = tid; i < kGdnVec; i += step) {
            g_dst[i] = g_src[i];
        }
        auto *       c_dst = reinterpret_cast<float4 *>(tab.conv[layer]);
        const auto * c_src = reinterpret_cast<const float4 *>(tab.conv_bak[layer] + size_t(row) * 8192 * 3);
        for (int i = tid; i < kConvVec; i += step) {
            c_dst[i] = c_src[i];
        }
    } else if (tab.ple && tab.ple_bak) {
        constexpr int kPleVec = (9 * kHCDim) / 4;
        auto *        p_dst   = reinterpret_cast<float4 *>(tab.ple);
        const auto *  p_src   = reinterpret_cast<const float4 *>(tab.ple_bak + size_t(row) * 9 * kHCDim);
        for (int i = tid; i < kPleVec; i += step) {
            p_dst[i] = p_src[i];
        }
    }
}

// Prefill MTP input prep: RMSNorm(emb[m], enorm) + grouped RMSNorm(h[m], hnorm[s]) -> BF16 [M*4, 4096].
// When use_prev is true (base_pos > 0), m==0 reads prev_h and m>0 reads trunk_h[m-1].
// When use_prev is false (base_pos == 0), m reads trunk_h[m] (paired with tokens[m+1]).
// Grid: dim3(kHC, M), Block: 256.
__global__ __launch_bounds__(256) void qwen4_mtp_eh_prep_prefill_kernel(const float * __restrict__ emb,
                                                                        const float * __restrict__ prev_h,
                                                                        const float * __restrict__ trunk_h,
                                                                        const float * __restrict__ enorm,
                                                                        const float * __restrict__ hnorm,
                                                                        uint16_t * __restrict__ eh_bf16,
                                                                        int   m_count,
                                                                        bool  use_prev,
                                                                        float eps) {
    __shared__ float se[8], sh[8];
    const int        s = int(blockIdx.x);
    const int        m = int(blockIdx.y);
    if (m >= m_count) {
        return;
    }
    const int     tid  = int(threadIdx.x);
    const int     wave = tid >> 5;
    const int     lane = tid & 31;
    const float * ep   = emb + size_t(m) * kDim;
    const float * hp   = (use_prev && m == 0) ? (prev_h + size_t(s) * kDim) :
                                                (trunk_h + size_t(m - (use_prev ? 1 : 0)) * kHCDim + size_t(s) * kDim);

    float ev[8], hv[8];
    float sse = 0.0f, ssh = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = (wave * 8 + i) * 32 + lane;
        ev[i]         = ep[idx];
        hv[i]         = hp[idx];
        sse           = fmaf(ev[i], ev[i], sse);
        ssh           = fmaf(hv[i], hv[i], ssh);
    }
    sse = q4_wave_sum(sse);
    ssh = q4_wave_sum(ssh);
    if (lane == 0) {
        se[wave] = sse;
        sh[wave] = ssh;
    }
    __syncthreads();
    if (wave == 0) {
        float te = (lane < 8) ? se[lane] : 0.0f;
        float th = (lane < 8) ? sh[lane] : 0.0f;
        te       = q4_wave_sum(te);
        th       = q4_wave_sum(th);
        if (lane == 0) {
            se[0] = rsqrtf(te / float(kDim) + eps);
            sh[0] = rsqrtf(th / float(kDim) + eps);
        }
    }
    __syncthreads();
    const float   inv_e = se[0], inv_h = sh[0];
    const float * hnw = hnorm + size_t(s) * kDim;
    uint16_t *    dst = eh_bf16 + (size_t(m) * kHC + s) * 4096;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int   idx = (wave * 8 + i) * 32 + lane;
        const float e   = (ev[i] * inv_e) * enorm[idx];
        const float h   = (hv[i] * inv_h) * hnw[idx];
        dst[idx]        = prefill_fast::f32_to_bf16_rne(e);
        dst[2048 + idx] = prefill_fast::f32_to_bf16_rne(h);
    }
}

// ============================================================================
// 8. Qwen 4 MTP (blk.40) Input Preparation Kernel
// ============================================================================
// Computes grouped RMSNorm(res_hc, hnorm) + RMSNorm(emb, enorm) -> concat [e_norm | h_norm[s]] [4, 4096]
// quantized directly to Q8_1 (eh_q8, eh_d) for nextn.eh_proj [2048, 4096]!
// Grid: 4 (streams s=0..3), Block: 256.
__global__ __launch_bounds__(256) void qwen4_mtp_eh_prep_kernel(const float * __restrict__ emb,
                                                                const float * __restrict__ res_hc,
                                                                const float * __restrict__ enorm,
                                                                const float * __restrict__ hnorm,
                                                                int8_t * __restrict__ eh_q8,
                                                                float * __restrict__ eh_d,
                                                                float eps) {
    __shared__ float se[8], sh[8];
    const int        s    = int(blockIdx.x);
    const int        tid  = int(threadIdx.x);
    const int        wave = tid >> 5;
    const int        lane = tid & 31;

    float ev[8], hv[8];
    float sse = 0.0f, ssh = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = (wave * 8 + i) * 32 + lane;
        ev[i]         = emb[idx];
        hv[i]         = res_hc[size_t(s) * kDim + idx];
        sse           = fmaf(ev[i], ev[i], sse);
        ssh           = fmaf(hv[i], hv[i], ssh);
    }
    sse = q4_wave_sum(sse);
    ssh = q4_wave_sum(ssh);
    if (lane == 0) {
        se[wave] = sse;
        sh[wave] = ssh;
    }
    __syncthreads();
    if (wave == 0) {
        float te = (lane < 8) ? se[lane] : 0.0f;
        float th = (lane < 8) ? sh[lane] : 0.0f;
        te       = q4_wave_sum(te);
        th       = q4_wave_sum(th);
        if (lane == 0) {
            se[0] = rsqrtf(te / float(kDim) + eps);
            sh[0] = rsqrtf(th / float(kDim) + eps);
        }
    }
    __syncthreads();
    const float   inv_e = se[0], inv_h = sh[0];
    const float * hnw = hnorm + size_t(s) * kDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int   g                 = wave * 8 + i;
        const int   idx               = g * 32 + lane;
        const float e                 = (ev[i] * inv_e) * enorm[idx];
        const float h                 = (hv[i] * inv_h) * hnw[idx];
        // Quantize e into [s, 0..2047]
        const float mxe               = q4_wave_max(fabsf(e));
        const float de                = mxe / 127.0f;
        eh_q8[size_t(s) * 4096 + idx] = (mxe == 0.0f) ? int8_t(0) : int8_t(roundf(e / de));
        if (lane == 0) {
            eh_d[size_t(s) * 128 + g] = __half2float(__float2half_rn(de));
        }
        // Quantize h into [s, 2048..4095]
        const float mxh                      = q4_wave_max(fabsf(h));
        const float dh                       = mxh / 127.0f;
        eh_q8[size_t(s) * 4096 + 2048 + idx] = (mxh == 0.0f) ? int8_t(0) : int8_t(roundf(h / dh));
        if (lane == 0) {
            eh_d[size_t(s) * 128 + 64 + g] = __half2float(__float2half_rn(dh));
        }
    }
}

}  // namespace gungnir::qwen4
