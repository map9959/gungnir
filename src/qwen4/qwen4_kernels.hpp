#pragma once

#include "backend.hpp"
#include "gdn_wave.hpp"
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
inline constexpr int kQsaSplits  = 20;
inline constexpr int kQSAMaxBlks = kQSATopK / kQSARatio;  // 512

// Deferred GDN ring constants (30 GDN layers, 8-slot FP32 ring per slot, lazy flush at rc >= 5).
inline constexpr int    kGdnLayers           = 30;
inline constexpr int    kGdnRingCap          = 8;
inline constexpr int    kGdnLazyFlushMin     = 5;
inline constexpr size_t kGdnStateLayerFloats = size_t(32) * 128 * 128;
inline constexpr size_t kConvHistLayerFloats = size_t(8192) * 3;
inline constexpr size_t kRingKLayerFloats    = size_t(kGdnRingCap) * 16 * 128;
inline constexpr size_t kRingVLayerFloats    = size_t(kGdnRingCap) * 32 * 128;
inline constexpr size_t kRingGBLayerFloats   = size_t(kGdnRingCap) * 64;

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

template <bool Max> __device__ __forceinline__ float qsa_reduce(float x);

// Decode: each eight-lane group owns one Q8 block. Stage residuals so the
// first eight waves can reproduce the original strided FMA chains and XOR
// tree. Keep the four values and weights in registers for quantization.
template <bool Combine, bool Replay = Combine>
__global__ __launch_bounds__(512) void hc_decode_norm_kernel(float * __restrict__ res_hc,
                                                             const float * __restrict__ block_out,
                                                             const float * __restrict__ inject,
                                                             const float * __restrict__ w_norm,
                                                             float * __restrict__ norm,
                                                             int8_t * __restrict__ xn_q8,
                                                             float * __restrict__ xn_d,
                                                             float eps,
                                                             float * __restrict__ snapshot = nullptr) {
    using Vec = float __attribute__((ext_vector_type(4)));
    __shared__ float tile[kDim];
    __shared__ float partial[8];
    const int        t = blockIdx.y, s = blockIdx.x, stream = t * kHC + s;
    const int        tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int        pos = stream * kDim + tid * 4;
    Vec              values, weights;
    __builtin_memcpy(&values, res_hc + pos, sizeof(Vec));
    __builtin_memcpy(&weights, w_norm + s * kDim + tid * 4, sizeof(Vec));
    if constexpr (Combine) {
        const float gain = 2.0f / (1.0f + expf(-inject[stream]));
        Vec         update;
        __builtin_memcpy(&update, block_out + t * kDim + tid * 4, sizeof(Vec));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            values[i] = fmaf(gain, update[i], values[i]);
        }
        // Final heads publish every verification row directly to the hidden-state bank.
        __builtin_memcpy((snapshot ? snapshot : res_hc) + pos, &values, sizeof(Vec));
    }
    __builtin_memcpy(tile + tid * 4, &values, sizeof(Vec));
    __syncthreads();
    if (wave < 8) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = tile[wave * 256 + 32 * i + lane];
            ss            = fmaf(v, v, ss);
        }
        ss = qsa_reduce<false>(ss);
        if (lane == 0) {
            partial[wave] = ss;
        }
    }
    __syncthreads();
    const float total = qsa_reduce<false>(lane < 8 ? partial[lane] : 0.0f);
    const float inv   = rsqrtf(total / float(kDim) + eps);
    values            = (values * inv) * weights;
    // Narrow Q8 combine replays normalization at collapse. Other paths
    // must materialize the complete FP32 input instead.
    if constexpr (Replay) {
        if (tid == 0) {
            norm[stream] = inv;
        }
    } else {
        __builtin_memcpy(norm + pos, &values, sizeof(Vec));
    }
    // Preserve the XOR 16,8,4,2,1 max tree: the low two column bits
    // now index registers, the next three index lanes in the group.
    Vec m;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float x = fabsf(values[i]);
        x       = fmaxf(
            x, __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(x), 0x32107654, 0xba98fedc, false, false)));
        x    = fmaxf(x, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 15, 15, false)));
        m[i] = fmaxf(x, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 15, 15, false)));
    }
    const float mx     = fmaxf(fmaxf(m[0], m[2]), fmaxf(m[1], m[3]));
    const float d      = mx / 127.0f;
    uint32_t    packed = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int8_t q = mx == 0.0f ? int8_t(0) : int8_t(roundf(values[i] / d));
        packed |= uint32_t(uint8_t(q)) << (8 * i);
    }
    __builtin_memcpy(xn_q8 + pos, &packed, sizeof(packed));
    if (lane % 8 == 0) {
        xn_d[pos / 32] = __half2float(__float2half_rn(d));
    }
}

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

// Group four consecutive K steps per token for expanded HC projections.
inline constexpr int kHCExpandRows = prefill_fast::kPackedQ8Rows;

template <int Width = 32> __host__ __device__ constexpr int hc_packed_index(int t, int c, int tokens) {
    return ((c / Width) * tokens + t) * Width + c % Width;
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
                                                                    float eps,
                                                                    bool  packed                 = false,
                                                                    float * __restrict__ inv_rms = nullptr) {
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

    // Prefill fast path (xn_q8 == nullptr): 128-bit float4 coalesced loads/stores (4x fewer memory ops!).
    if (!xn_q8) {
        auto *       rh4 = reinterpret_cast<float4 *>(res_hc + base);
        const auto * bo4 = reinterpret_cast<const float4 *>(bo);
        float4       v0  = rh4[tid];
        float4       v1  = rh4[tid + 256];
        const float4 b0  = bo4[tid];
        const float4 b1  = bo4[tid + 256];
        v0.x             = fmaf(w_inj, b0.x, v0.x);
        v0.y             = fmaf(w_inj, b0.y, v0.y);
        v0.z             = fmaf(w_inj, b0.z, v0.z);
        v0.w             = fmaf(w_inj, b0.w, v0.w);
        v1.x             = fmaf(w_inj, b1.x, v1.x);
        v1.y             = fmaf(w_inj, b1.y, v1.y);
        v1.z             = fmaf(w_inj, b1.z, v1.z);
        v1.w             = fmaf(w_inj, b1.w, v1.w);
        rh4[tid]         = v0;
        rh4[tid + 256]   = v1;
        if (!w_norm) {
            return;
        }
        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss       = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        ss       = q4_wave_sum(ss);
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
        const float  inv = smem[0];
        const auto * wp4 = reinterpret_cast<const float4 *>(w_norm + size_t(s) * kDim);
        const float4 w0  = wp4[tid];
        const float4 w1  = wp4[tid + 256];
        const float4 o0 =
            make_float4((v0.x * inv) * w0.x, (v0.y * inv) * w0.y, (v0.z * inv) * w0.z, (v0.w * inv) * w0.w);
        const float4 o1 =
            make_float4((v1.x * inv) * w1.x, (v1.y * inv) * w1.y, (v1.z * inv) * w1.z, (v1.w * inv) * w1.w);
        if (xn) {
            auto * xn4     = reinterpret_cast<float4 *>(xn + base);
            xn4[tid]       = o0;
            xn4[tid + 256] = o1;
        }
        if (xn_bf16) {
            auto *         xb2 = reinterpret_cast<uint2 *>(xn_bf16 + base);
            const uint32_t a0 =
                uint32_t(prefill_fast::f32_to_bf16_rne(o0.x)) | (uint32_t(prefill_fast::f32_to_bf16_rne(o0.y)) << 16);
            const uint32_t a1 =
                uint32_t(prefill_fast::f32_to_bf16_rne(o0.z)) | (uint32_t(prefill_fast::f32_to_bf16_rne(o0.w)) << 16);
            const uint32_t c0 =
                uint32_t(prefill_fast::f32_to_bf16_rne(o1.x)) | (uint32_t(prefill_fast::f32_to_bf16_rne(o1.y)) << 16);
            const uint32_t c1 =
                uint32_t(prefill_fast::f32_to_bf16_rne(o1.z)) | (uint32_t(prefill_fast::f32_to_bf16_rne(o1.w)) << 16);
            if (packed) {
                auto *    dst                                   = reinterpret_cast<uint2 *>(xn_bf16);
                const int c                                     = s * kDim + tid * 4;
                const int offset =
                    n_tokens >= kHCExpandRows ? hc_packed_index<128>(t, c, n_tokens) : hc_packed_index(t, c, n_tokens);
                dst[offset / 4]                  = make_uint2(a0, a1);
                dst[offset / 4 + 256 * n_tokens] = make_uint2(c0, c1);
            } else {
                xb2[tid]       = make_uint2(a0, a1);
                xb2[tid + 256] = make_uint2(c0, c1);
            }
        }
        return;
    }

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
    // Narrow Q8 verification replays the two multiplies during collapse.
    if (inv_rms && tid == 0) {
        inv_rms[t * kHC + s] = inv;
    }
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

// Prefill fused HC pre-gate collapse (float4 vectorized: 4x fewer memory instructions!):
//   mixed[t, d] = 0.25f * sum_{s=0..3} xn[t, s*2048 + d] * sigmoid(gate[t, s*2048 + d])
// Grid: dim3(kDim / 1024, n_tokens) = dim3(2, n_tokens), Block: 256 threads (each thread handles 4 contiguous floats).
__global__ __launch_bounds__(256) void hc_pre_gated_kernel(const float * __restrict__ xn,
                                                           const float * __restrict__ gate,
                                                           float * __restrict__ mixed,
                                                           uint16_t * __restrict__ mixed_bf16,
                                                           int n_tokens) {
    const int d4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int d  = d4 * 4;
    const int t  = int(blockIdx.y);
    if (d >= kDim || t >= n_tokens) {
        return;
    }
    const size_t base4 = (size_t(t) * kHCDim) / 4 + d4;
    const auto * xn4   = reinterpret_cast<const float4 *>(xn);
    const auto * gt4   = reinterpret_cast<const float4 *>(gate);
    float        a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const size_t p4 = base4 + size_t(s) * (kDim / 4);
        const float4 xv = xn4[p4];
        const float4 gv = gt4[p4];
        a0              = fmaf(xv.x, 1.0f / (1.0f + expf(-gv.x)), a0);
        a1              = fmaf(xv.y, 1.0f / (1.0f + expf(-gv.y)), a1);
        a2              = fmaf(xv.z, 1.0f / (1.0f + expf(-gv.z)), a2);
        a3              = fmaf(xv.w, 1.0f / (1.0f + expf(-gv.w)), a3);
    }
    const float4 out = make_float4(0.25f * a0, 0.25f * a1, 0.25f * a2, 0.25f * a3);
    if (mixed) {
        reinterpret_cast<float4 *>(mixed)[size_t(t) * (kDim / 4) + d4] = out;
    }
    if (mixed_bf16) {
        const uint32_t b01 =
            uint32_t(prefill_fast::f32_to_bf16_rne(out.x)) | (uint32_t(prefill_fast::f32_to_bf16_rne(out.y)) << 16);
        const uint32_t b23 =
            uint32_t(prefill_fast::f32_to_bf16_rne(out.z)) | (uint32_t(prefill_fast::f32_to_bf16_rne(out.w)) << 16);
        reinterpret_cast<uint2 *>(mixed_bf16)[size_t(t) * (kDim / 4) + d4] = make_uint2(b01, b23);
    }
}

// Prefill fused HC pre-gate collapse reading BF16 xn_bf16 (2x less memory traffic, zero FP32 mixed write!):
//   mixed_bf16[t, d] = bf16(0.25f * sum_{s=0..3} f32(xn_bf16[t, s*2048 + d]) * sigmoid(gate[t, s*2048 + d]))
// Grid: dim3(kDim / 1024, n_tokens) = dim3(2, n_tokens), Block: 256 threads (each thread handles 4 contiguous dims).
__global__ __launch_bounds__(256) void hc_pre_gated_bf16_kernel(const uint16_t * __restrict__ xn_bf16,
                                                                const float * __restrict__ gate,
                                                                uint16_t * __restrict__ mixed_bf16,
                                                                int n_tokens) {
    const int d4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int d  = d4 * 4;
    const int t  = int(blockIdx.y);
    if (d >= kDim || t >= n_tokens) {
        return;
    }
    const size_t base4 = (size_t(t) * kHCDim) / 4 + d4;
    const auto * xn2   = reinterpret_cast<const uint2 *>(xn_bf16);
    const auto * gt4   = reinterpret_cast<const float4 *>(gate);
    float        a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
        const size_t p4 = base4 + size_t(s) * (kDim / 4);
        const uint2  xu = xn2[p4];
        const float4 gv = gt4[p4];
        const float  x0 = __uint_as_float((xu.x & 0xFFFFu) << 16);
        const float  x1 = __uint_as_float(xu.x & 0xFFFF0000u);
        const float  x2 = __uint_as_float((xu.y & 0xFFFFu) << 16);
        const float  x3 = __uint_as_float(xu.y & 0xFFFF0000u);
        a0              = fmaf(x0, 1.0f / (1.0f + expf(-gv.x)), a0);
        a1              = fmaf(x1, 1.0f / (1.0f + expf(-gv.y)), a1);
        a2              = fmaf(x2, 1.0f / (1.0f + expf(-gv.z)), a2);
        a3              = fmaf(x3, 1.0f / (1.0f + expf(-gv.w)), a3);
    }
    const uint32_t b01 = uint32_t(prefill_fast::f32_to_bf16_rne(0.25f * a0)) |
                         (uint32_t(prefill_fast::f32_to_bf16_rne(0.25f * a1)) << 16);
    const uint32_t b23 = uint32_t(prefill_fast::f32_to_bf16_rne(0.25f * a2)) |
                         (uint32_t(prefill_fast::f32_to_bf16_rne(0.25f * a3)) << 16);
    reinterpret_cast<uint2 *>(mixed_bf16)[size_t(t) * (kDim / 4) + d4] = make_uint2(b01, b23);
}

// Draft Q5_K: each lane consumes eight contiguous codes in four groups.
// Match the generic four-row kernel's dot FMA, then round the activation
// scale product separately before the first butterfly addition.
__device__ __forceinline__ float hc_draft_partial(const unsigned char * p, int g, int off, uint2 x, float scale) {
#pragma clang fp                 contract(off)
    const auto * scs = p + 4;
    const int    sc  = g < 4 ? scs[g] & 63 : (scs[g + 4] & 15) | ((scs[g - 4] >> 6) << 4);
    const int    mn  = g < 4 ? scs[g + 4] & 63 : (scs[g + 4] >> 4) | ((scs[g] >> 6) << 4);
    const float  dw = q4_half_at(p) * float(sc), dm = -q4_half_at(p + 2) * float(mn);
    uint2        high, low;
    __builtin_memcpy(&high, p + 16 + off, sizeof(high));
    __builtin_memcpy(&low, p + 48 + (g / 2) * 32 + off, sizeof(low));
    const int      shift = 4 * (g % 2);
    const unsigned a     = ((low.x >> shift) & 0x0f0f0f0fu) | (((high.x >> g) & 0x01010101u) << 4);
    const unsigned b     = ((low.y >> shift) & 0x0f0f0f0fu) | (((high.y >> g) & 0x01010101u) << 4);
    int            dot   = __builtin_amdgcn_sudot4(false, a, true, x.x, 0, false);
    dot                  = __builtin_amdgcn_sudot4(false, b, true, x.y, dot, false);
    int sum              = __builtin_amdgcn_sudot4(false, 0x01010101u, true, x.x, 0, false);
    sum                  = __builtin_amdgcn_sudot4(false, 0x01010101u, true, x.y, sum, false);
    return fmaf(dw, float(dot), dm * float(sum)) * scale;
                }

// One CTA owns one 32-column output group. Recompute the small down epilogue
// locally so that no grid barrier or global low-rank Q8 buffer is needed.
template <int Rows, bool DraftQ5 = false>
__global__ __launch_bounds__(256) void hc_post_up_q8_kernel(Matrix        up,
                                                            const float * lo,
                                                            int           stride,
                                                            float *       inject,
                                                            const float * xn_or_res,
                                                            float *       mixed,
                                                            int8_t *      mixed_q8,
                                                            float *       mixed_d,
                                                            const float * w_norm  = nullptr,
                                                            const float * inv_rms = nullptr) {
#pragma clang fp                       contract(off)
    __shared__ int8_t q[Rows][kHCLowRank];
    __shared__ float  scales[Rows][8];
    __shared__ float  gates[Rows][kHC][32];
    const int         tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int         base = blockIdx.x * 32;
                      #pragma unroll
    for (int t = 0; t < Rows; ++t) {
        const float x  = 0.25f * lo[t * stride + tid];
        const float v  = x / (1.0f + expf(-x));
        const float mx = qsa_reduce<true>(fabsf(v));
        const float d  = mx / 127.0f;
        q[t][tid]      = mx == 0.0f ? 0 : int8_t(roundf(v / d));
        if (lane == 0) {
            scales[t][wave] = __half2float(__float2half_rn(d));
        }
        if (inject && base == 0 && tid < kHC) {
            inject[t * kHC + tid] = 0.25f * lo[t * stride + kHCLowRank + tid];
        }
    }
    __syncthreads();
    // Four columns per wave. Fold the XOR-16 and XOR-8 stages of q4_wave_sum
    // locally, leaving only intra-octet shuffles. Preserve FP32 rounding at
    // every tree node, including the separate scale and dot products.
    const int col = wave * 4 + lane / 8;
    const int off = 8 * (lane % 4);
    // Every stream uses the same four Q8 slices. Load them once from LDS
    // and keep the stream loop rolled to bound the live weight registers.
    uint2     act[Rows][4];
    float     scale[Rows][4];
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int g = (lane / 4) % 2 + 2 * i;
            __builtin_memcpy(&act[t][i], &q[t][g * 32 + off], sizeof(uint2));
            scale[t][i] = scales[t][g];
        }
    }
#pragma clang loop unroll(disable)
    for (int s = 0; s < kHC; ++s) {
        const int row = s * kDim + base + col;
        float     partial[Rows][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int g = (lane / 4) % 2 + 2 * i;
            if constexpr (DraftQ5) {
                const auto * p = static_cast<const unsigned char *>(up.data) + row * 176;
#pragma unroll
                for (int t = 0; t < Rows; ++t) {
                    partial[t][i] = hc_draft_partial(p, g, off, act[t][i], scale[t][i]);
                }
            } else {
                const auto *   p  = static_cast<const unsigned char *>(up.data) + (row * 8 + g) * 34;
                const float    dw = q4_half_at(p);
                const unsigned a = q4_packed_at(p + 2 + off), b = q4_packed_at(p + 6 + off);
#pragma unroll
                for (int t = 0; t < Rows; ++t) {
                    int dot       = __builtin_amdgcn_sudot4(true, a, true, act[t][i].x, 0, false);
                    dot           = __builtin_amdgcn_sudot4(true, b, true, act[t][i].y, dot, false);
                    partial[t][i] = (dw * scale[t][i]) * float(dot);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const auto & p    = partial[t];
            float        gate = (p[0] + p[2]) + (p[1] + p[3]);
            // Same XOR 4, 2, 1 subtree without LDS permutes.
            gate += __int_as_float(
                __builtin_amdgcn_permlane16(0, __float_as_int(gate), 0x32107654, 0xba98fedc, false, false));
            gate += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(gate), 0x4e, 15, 15, false));
            gate += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(gate), 0xb1, 15, 15, false));
            if (lane % 8 == 0) {
                gates[t][s][col] = gate;
            }
        }
    }
    // Only the gates depend on the other waves. Issue the independent
    // residual and normalization reads together before waiting for them.
    float res[kHC], norm[kHC], rms[kHC];
    if (wave < Rows) {
#pragma unroll
        for (int s = 0; s < kHC; ++s) {
            res[s] = xn_or_res[wave * kHCDim + s * kDim + base + lane];
        }
        if (w_norm) {
#pragma unroll
            for (int s = 0; s < kHC; ++s) {
                norm[s] = w_norm[s * kDim + base + lane];
                rms[s]  = inv_rms[wave * kHC + s];
            }
        }
    }
    __syncthreads();
    // One lane per output for coalesced residual reads and mixed Q8 groups.
    if (wave < Rows) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < kHC; ++s) {
            const float sig = 1.0f / (1.0f + expf(-gates[wave][s][lane]));
            float       x   = res[s];
            if (w_norm) {
                x = (x * rms[s]) * norm[s];
            }
            sum = fmaf(x, sig, sum);
        }
        const int   idx = wave * kDim + base + lane;
        const float v   = 0.25f * sum;
        if (mixed) {
            mixed[idx] = v;
        }
        const float mx = qsa_reduce<true>(fabsf(v));
        const float d  = mx / 127.0f;
        mixed_q8[idx]  = mx == 0.0f ? 0 : int8_t(roundf(v / d));
        if (lane == 0) {
            mixed_d[idx / 32] = __half2float(__float2half_rn(d));
        }
    }
}

// Ultra-fast DECODE fused hc_up (256 -> 8192) + sigmoid(gate)*xn + mean_4 -> mixed [T, 2048]!
// Ultra-fast DECODE fused hc_up (256 -> 8192) + sigmoid(gate)*xn + mean_4 -> mixed + Q8_1 (mixed_q8, mixed_d)!
// Eliminates both the 8192-float gate DRAM round-trip AND the separate qwen4_quant_f32_kernel launch!
// Grid: dim3(kDim / 32, tiles) = dim3(64, tiles), Block: 256 threads (8 waves x 4 dims = 32 dims = 1 Q8_1 group!).
template <int Type, int MaxT = 4>
__global__ __launch_bounds__(256) void hc_up_collapse_decode_kernel(Matrix w_up,
                                                                    const int8_t * __restrict__ lo_q8,
                                                                    const float * __restrict__ lo_d,
                                                                    const float * __restrict__ xn,
                                                                    float * __restrict__ mixed,
                                                                    int8_t * __restrict__ mixed_q8,
                                                                    float * __restrict__ mixed_d,
                                                                    int n_tokens) {
    __shared__ int8_t s_q8[MaxT][256];
    __shared__ float  s_d[MaxT][8];
    __shared__ float  sm_out[MaxT][32];
    const int         first = MaxT * int(blockIdx.y);
    n_tokens                = min(MaxT, n_tokens - first);
    lo_q8 += first * kHCLowRank;
    lo_d += first * (kHCLowRank / 32);
    xn += first * kHCDim;
    mixed += first * kDim;
    if (mixed_q8) {
        mixed_q8 += first * kDim;
        mixed_d += first * (kDim / 32);
    }

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int grp  = int(blockIdx.x);  // 0..63 (32 contiguous output dims)
    const int d0   = grp * 32;

    for (int t = 0; t < n_tokens; ++t) {
        s_q8[t][tid] = lo_q8[size_t(t) * 256 + tid];
        if (tid < 8) {
            s_d[t][tid] = lo_d[size_t(t) * 8 + tid];
        }
    }
    __syncthreads();

    const int g   = lane >> 2;  // 0..7 (all 8 groups of K=256 fit in 1 single wave!)
    const int sub = lane & 3;   // 0..3

    for (int di = 0; di < 4; ++di) {
        const int d_in        = wave * 4 + di;
        const int d           = d0 + d_in;
        float     sum_t[MaxT] = {};
#pragma unroll
        for (int s = 0; s < kHC; ++s) {
            const int row      = s * kDim + d;
            float     gt[MaxT] = {};
            if constexpr (Type == 100) {
                const unsigned char * p   = static_cast<const unsigned char *>(w_up.data) + size_t(row) * 144;
                const unsigned        hd  = (lane < 4) ? reinterpret_cast<const unsigned *>(p)[lane] : 0u;
                const unsigned        sc2 = __shfl(hd, g >> 1, 32);
                const float    dw   = __half2float(__ushort_as_half(uint16_t((g & 1) ? (sc2 >> 16) : (sc2 & 0xFFFFu))));
                const unsigned word = reinterpret_cast<const unsigned *>(p + 16)[lane];
                const unsigned lo   = (((word & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                const unsigned hi   = ((((word >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                for (int t = 0; t < n_tokens; ++t) {
                    const unsigned xv_lo = q4_packed_at(&s_q8[t][g * 32 + 4 * sub]);
                    const unsigned xv_hi = q4_packed_at(&s_q8[t][g * 32 + 16 + 4 * sub]);
                    int            dot   = __builtin_amdgcn_sudot4(true, lo, true, xv_lo, 0, false);
                    dot                  = __builtin_amdgcn_sudot4(true, hi, true, xv_hi, dot, false);
                    gt[t]                = (dw * s_d[t][g]) * float(dot);
                }
            } else if constexpr (Type == 101) {
                const unsigned char * p   = static_cast<const unsigned char *>(w_up.data) + size_t(row) * 272;
                const unsigned        hd  = (lane < 4) ? reinterpret_cast<const unsigned *>(p)[lane] : 0u;
                const unsigned        sc2 = __shfl(hd, g >> 1, 32);
                const float dw = __half2float(__ushort_as_half(uint16_t((g & 1) ? (sc2 >> 16) : (sc2 & 0xFFFFu))));
                const uint2 q2 = reinterpret_cast<const uint2 *>(p + 16)[lane];
                for (int t = 0; t < n_tokens; ++t) {
                    const unsigned xv0 = q4_packed_at(&s_q8[t][g * 32 + 8 * sub]);
                    const unsigned xv1 = q4_packed_at(&s_q8[t][g * 32 + 8 * sub + 4]);
                    int            dot = __builtin_amdgcn_sudot4(true, q2.x, true, xv0, 0, false);
                    dot                = __builtin_amdgcn_sudot4(true, q2.y, true, xv1, dot, false);
                    gt[t]              = (dw * s_d[t][g]) * float(dot);
                }
            } else if constexpr (Type == 8) {
                const unsigned char * p  = static_cast<const unsigned char *>(w_up.data) + (size_t(row) * 8 + g) * 34;
                const float           dw = q4_half_at(p);
                uint64_t              qw;
                std::memcpy(&qw, p + 2 + 8 * sub, 8);
                const unsigned q0 = unsigned(qw & 0xFFFFFFFFull);
                const unsigned q1 = unsigned(qw >> 32);
                for (int t = 0; t < n_tokens; ++t) {
                    const unsigned xv0 = q4_packed_at(&s_q8[t][g * 32 + 8 * sub]);
                    const unsigned xv1 = q4_packed_at(&s_q8[t][g * 32 + 8 * sub + 4]);
                    int            dot = __builtin_amdgcn_sudot4(true, q0, true, xv0, 0, false);
                    dot                = __builtin_amdgcn_sudot4(true, q1, true, xv1, dot, false);
                    gt[t]              = (dw * s_d[t][g]) * float(dot);
                }
            } else {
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
                for (int t = 0; t < n_tokens; ++t) {
                    const unsigned xv0 = q4_packed_at(&s_q8[t][g * 32 + 8 * sub]);
                    const unsigned xv1 = q4_packed_at(&s_q8[t][g * 32 + 8 * sub + 4]);
                    int            dot = __builtin_amdgcn_sudot4(false, q0, true, xv0, 0, false);
                    dot                = __builtin_amdgcn_sudot4(false, q1, true, xv1, dot, false);
                    int isum           = __builtin_amdgcn_sudot4(false, 0x01010101u, true, xv0, 0, false);
                    isum               = __builtin_amdgcn_sudot4(false, 0x01010101u, true, xv1, isum, false);
                    gt[t]              = (ds * float(dot) + mm * float(isum)) * s_d[t][g];
                }
            }
            for (int t = 0; t < n_tokens; ++t) {
                const float gsum = q4_wave_sum(gt[t]);
                if (lane == 0) {
                    const float sig = 1.0f / (1.0f + expf(-gsum));
                    sum_t[t]        = fmaf(xn[size_t(t) * kHCDim + size_t(s) * kDim + d], sig, sum_t[t]);
                }
            }
        }
        if (lane == 0) {
            for (int t = 0; t < n_tokens; ++t) {
                sm_out[t][d_in] = 0.25f * sum_t[t];
            }
        }
    }
    __syncthreads();

    for (int t = wave; t < n_tokens; t += 8) {
        const float v                       = sm_out[t][lane];
        mixed[size_t(t) * kDim + d0 + lane] = v;
        if (mixed_q8) {
            const float mx                         = q4_wave_max(fabsf(v));
            const float dq                         = mx / 127.0f;
            mixed_q8[size_t(t) * kDim + d0 + lane] = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(v / dq));
            if (lane == 0) {
                mixed_d[size_t(t) * (kDim / 32) + grp] = __half2float(__float2half_rn(dq));
            }
        }
    }
}

// 4-Way Split-K hc_down_inject (K=8192, N=260 or 256): 260 CTAs x 4 waves = 1,040 waves (saturates all 40 CUs!).
// Grid: dim3(rows, 1), Block: 128 threads (4 waves = 4 K-splits of 2048 cols each!), writes partial[4][T][rows] -> LDS reduce!
// WAIT: even better — ALL 4 K-splits for 1 row live in the SAME 128-thread CTA (4 waves = 2048 cols/wave),
// reducing directly in LDS with ZERO global partial buffer and ZERO second kernel launch!!
// Grid: rows (260 or 256 CTAs = 6.5 CTAs/CU = 26 waves/CU -> 100% CU saturation!), Block: 128 threads (4 waves).
// 1-Barrier 4-Wave-per-Stream Block-Diagonal WMMA 16x16x16 INT8 fused hc_up (256 -> 8192) +
// sigmoid(gate) * xn + mean_4 -> mixed + Q8_1 (mixed_q8, mixed_d) for T=5..16!
// Grid: 64 CTAs (kDim/32 = 64 Q8_1 groups -> weights w_up read ONCE from DRAM/MALL).
// Block: 256 threads (2 half-CTAs x 4 waves; 1 wave per HC stream per 16-feature half).
// Each wave owns full K = 256 in 2 half-block passes (hh=0: sub-blocks 0,1; hh=1: sub-blocks 2,3),
// packing 8 tokens x 2 sub-blocks block-diagonally into each 16x16x16 INT8 WMMA, preserving exact
// 0-ULP XOR-tree reduction matching hc_post_up_q8_kernel / hc_up_collapse_decode_kernel,
// bank-conflict-free XOR-swizzled LDS (4 KiB for MaxT=8, 8 KiB for MaxT=16), 0 scratch,
// and ONE single __syncthreads() per call (down from 65!).
using Q4WmmaI4 = int __attribute__((ext_vector_type(4)));
using Q4WmmaI8 = int __attribute__((ext_vector_type(8)));

template <int Type, int MaxT = 8, int FixedRows = 0>
__global__ __launch_bounds__(256) void hc_up_collapse_wmma_kernel(Matrix w_up,
                                                                  const int8_t * __restrict__ lo_q8,
                                                                  const float * __restrict__ lo_d,
                                                                  const float * __restrict__ xn,
                                                                  float * __restrict__ mixed,
                                                                  int8_t * __restrict__ mixed_q8,
                                                                  float * __restrict__ mixed_d,
                                                                  int n_tokens) {
#pragma clang fp                       contract(off)
    static_assert(Type == 8 || Type == 100 || Type == 101);
    static_assert(MaxT == 8 || MaxT == 16);
    constexpr bool Full   = FixedRows != 0;
    constexpr bool paired = FixedRows > 8;
    static_assert(!Full || (MaxT == 8 && (FixedRows == 8 || FixedRows == 12 || FixedRows == 16)));
    // Adjacent blocks read the same weight tile. Both process eight valid
    // rows; at width 12 only the first block publishes the four shared rows.
    const int second = paired ? int(blockIdx.x) % 2 : 0;
    if constexpr (paired) {
        const int first = second * (FixedRows - MaxT);
        lo_q8 += first * kHCLowRank;
        lo_d += first * (kHCLowRank / 32);
        xn += first * kHCDim;
        if (mixed) {
            mixed += first * kDim;
        }
        if (mixed_q8) {
            mixed_q8 += first * kDim;
            mixed_d += first * (kDim / 32);
        }
    }
    if constexpr (Full) {
        n_tokens = MaxT;
    }

    // [stream][token][feature ^ ((token & 1) * 16)] -> 4 KiB (MaxT=8) / 8 KiB (MaxT=16), 0 bank conflicts.
    __shared__ float s_sig[kHC][MaxT][32];

    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 5;   // 0..7
    const int half   = wave >> 2;  // 0..1 (16 features per half-CTA)
    const int stream = wave & 3;   // 0..3 (1 wave per HC stream)
    const int lane   = tid & 31;
    const int col    = lane & 15;  // 0..15 (feature in half-CTA; 0..7 = h0/2, 8..15 = h1/3)
    const int plane = lane >> 4;  // 0..1 (even vs odd token row; K-half for MaxT=16 zero-dup load)
    const int grp     = int(blockIdx.x) / (paired ? 2 : 1);
    const int d0      = grp * 32;
    const int d       = d0 + half * 16 + col;
    const int row     = stream * kDim + d;
    const int last_t  = n_tokens - 1;
    const int col_hi  = col >> 3;
    const int tok_raw = col & 7;
    const int swiz    = (half * 16 + col) ^ (plane * 16);

    const auto * wdata = static_cast<const unsigned char *>(w_up.data);

    uint4 sc_pack = {};
    if constexpr (Type == 100) {
        sc_pack = reinterpret_cast<const uint4 *>(wdata + size_t(row) * 144)[0];
    } else if constexpr (Type == 101) {
        sc_pack = reinterpret_cast<const uint4 *>(wdata + size_t(row) * 272)[0];
    }

    auto load_half_blk = [&](int g, int hh, Q4WmmaI4 & w_out, float & dw_out) __attribute__((always_inline)) {
        if constexpr (Type == 8) {
            const auto * p = wdata + (size_t(row) * 8 + g) * 34;
            uint16_t     hb;
            std::memcpy(&hb, p, 2);
            dw_out = __half2float(__ushort_as_half(hb));
            uint4 v;
            std::memcpy(&v, p + 2 + hh * 16, 16);
            w_out = Q4WmmaI4{ int(v.x), int(v.y), int(v.z), int(v.w) };
        } else if constexpr (Type == 101) {
            const auto * p = wdata + size_t(row) * 272;
            const uint4  v = reinterpret_cast<const uint4 *>(p + 16)[2 * g + hh];
            w_out          = Q4WmmaI4{ int(v.x), int(v.y), int(v.z), int(v.w) };
            const unsigned sc_word = (g < 2) ? sc_pack.x : (g < 4) ? sc_pack.y : (g < 6) ? sc_pack.z : sc_pack.w;
            dw_out = __half2float(__ushort_as_half(uint16_t((g & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu))));
        } else {
            const auto *   p   = wdata + size_t(row) * 144;
            const uint2    v   = reinterpret_cast<const uint2 *>(p + 16 + g * 16)[hh];
            const unsigned lo0 = v.x & 0x0F0F0F0Fu;
            const unsigned hi0 = (v.x >> 4) & 0x0F0F0F0Fu;
            const unsigned lo1 = v.y & 0x0F0F0F0Fu;
            const unsigned hi1 = (v.y >> 4) & 0x0F0F0F0Fu;
            w_out              = Q4WmmaI4{
                int(((lo0 | 0x80808080u) - 0x08080808u) ^ 0x80808080u),
                int(((hi0 | 0x80808080u) - 0x08080808u) ^ 0x80808080u),
                int(((lo1 | 0x80808080u) - 0x08080808u) ^ 0x80808080u),
                int(((hi1 | 0x80808080u) - 0x08080808u) ^ 0x80808080u),
            };
            const unsigned sc_word = (g < 2) ? sc_pack.x : (g < 4) ? sc_pack.y : (g < 6) ? sc_pack.z : sc_pack.w;
            dw_out = __half2float(__ushort_as_half(uint16_t((g & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu))));
        }
    };

    if constexpr (MaxT == 8) {
        // MaxT=8 (C4 width 5..8): 2-pass over hh=0..1 with zero weight shuffles, 16 WMMAs/wave, 4 KiB LDS.
        const int      tok_in = (tok_raw < last_t) ? tok_raw : last_t;
        const int8_t * lo_row = lo_q8 + size_t(tok_in) * kHCLowRank;
        float          s02[4] = {}, s13[4] = {};

        // Expose both K halves together on a full eight-token tile.
        constexpr int unroll = Full ? 2 : 1;
#pragma unroll unroll
        for (int hh = 0; hh < 2; ++hh) {
            auto eval_half = [&](int g, const Q4WmmaI4 & a, float dwc, float o0[4], float o1[4])
                __attribute__((always_inline)) {
                Q4WmmaI4 b;
                if constexpr (Type == 100) {
                    const int widx = 2 * hh + col_hi;
                    const int xlo  = reinterpret_cast<const int *>(lo_row + g * 32)[widx];
                    const int xhi  = reinterpret_cast<const int *>(lo_row + g * 32 + 16)[widx];
                    b              = col_hi ? Q4WmmaI4{ 0, 0, xlo, xhi } : Q4WmmaI4{ xlo, xhi, 0, 0 };
                } else {
                    const uint2 xv = reinterpret_cast<const uint2 *>(lo_row + g * 32 + hh * 16 + col_hi * 8)[0];
                    b = col_hi ? Q4WmmaI4{ 0, 0, int(xv.x), int(xv.y) } : Q4WmmaI4{ int(xv.x), int(xv.y), 0, 0 };
                }
                const Q4WmmaI8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, Q4WmmaI8{}, false);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int   t  = 2 * i + plane;
                    const int   ts = (t < last_t) ? t : last_t;
                    const float sc = dwc * lo_d[size_t(ts) * 8 + g];
                    o0[i]          = sc * float(dot[i]);
                    o1[i]          = sc * float(dot[4 + i]);
                }
            };

            Q4WmmaI4 w0, w1, w2, w3, w4, w5, w6, w7;
            float    dw0, dw1, dw2, dw3, dw4, dw5, dw6, dw7;
            load_half_blk(0, hh, w0, dw0);
            load_half_blk(1, hh, w1, dw1);
            load_half_blk(2, hh, w2, dw2);
            load_half_blk(3, hh, w3, dw3);
            load_half_blk(4, hh, w4, dw4);
            load_half_blk(5, hh, w5, dw5);
            load_half_blk(6, hh, w6, dw6);
            load_half_blk(7, hh, w7, dw7);

            float a0[4], a1[4], b0[4], b1[4], e0[4], e1[4], o0[4], o1[4];
            eval_half(0, w0, dw0, a0, a1);
            eval_half(4, w4, dw4, b0, b1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                e0[i] = a0[i] + b0[i];
                e1[i] = a1[i] + b1[i];
            }
            eval_half(2, w2, dw2, a0, a1);
            eval_half(6, w6, dw6, b0, b1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                e0[i] = e0[i] + (a0[i] + b0[i]);
                e1[i] = e1[i] + (a1[i] + b1[i]);
            }
            eval_half(1, w1, dw1, a0, a1);
            eval_half(5, w5, dw5, b0, b1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o0[i] = a0[i] + b0[i];
                o1[i] = a1[i] + b1[i];
            }
            eval_half(3, w3, dw3, a0, a1);
            eval_half(7, w7, dw7, b0, b1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sub0 = e0[i] + (o0[i] + (a0[i] + b0[i]));
                const float sub1 = e1[i] + (o1[i] + (a1[i] + b1[i]));
                if (hh == 0) {
                    s02[i] = sub0;
                    s13[i] = sub1;
                } else {
                    s02[i] = s02[i] + sub0;
                    s13[i] = s13[i] + sub1;
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_sig[stream][2 * i + plane][swiz] = 1.0f / (1.0f + expf(-(s02[i] + s13[i])));
        }
    } else {
        // MaxT=16 (widths 9..16): zero-duplicate half-wave load ONCE into w[0..7] (plane=0 reads hh=0,
        // plane=1 reads hh=1) and reuse registers across both 8-token halves (1x DRAM weight traffic!).
        Q4WmmaI4 w[8];
        float    dw[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            load_half_blk(g, plane, w[g], dw[g]);
        }

#pragma nounroll
        for (int th = 0; th < 2; ++th) {
            const int      t_base = th * 8;
            const int      tok_in = (t_base + tok_raw < last_t) ? (t_base + tok_raw) : last_t;
            const int8_t * lo_row = lo_q8 + size_t(tok_in) * kHCLowRank;
            float          s02[4] = {}, s13[4] = {};

            auto eval_h = [&](int g, int hh, const Q4WmmaI4 & wg, float o0[4], float o1[4])
                __attribute__((always_inline)) {
                Q4WmmaI4 wp;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wp[j] = __shfl_xor(wg[j], 16, 32);
                }
                const Q4WmmaI4 a = ((plane ^ hh) == 0) ? wg : wp;
                Q4WmmaI4       b;
                if constexpr (Type == 100) {
                    const int widx = 2 * hh + col_hi;
                    const int xlo  = reinterpret_cast<const int *>(lo_row + g * 32)[widx];
                    const int xhi  = reinterpret_cast<const int *>(lo_row + g * 32 + 16)[widx];
                    b              = col_hi ? Q4WmmaI4{ 0, 0, xlo, xhi } : Q4WmmaI4{ xlo, xhi, 0, 0 };
                } else {
                    const uint2 xv = reinterpret_cast<const uint2 *>(lo_row + g * 32 + hh * 16 + col_hi * 8)[0];
                    b = col_hi ? Q4WmmaI4{ 0, 0, int(xv.x), int(xv.y) } : Q4WmmaI4{ int(xv.x), int(xv.y), 0, 0 };
                }
                const Q4WmmaI8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, Q4WmmaI8{}, false);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int   t  = t_base + 2 * i + plane;
                    const int   ts = (t < last_t) ? t : last_t;
                    const float sc = dw[g] * lo_d[size_t(ts) * 8 + g];
                    o0[i]          = sc * float(dot[i]);
                    o1[i]          = sc * float(dot[4 + i]);
                }
            };

#pragma nounroll
            for (int hh = 0; hh < 2; ++hh) {
                float a0[4], a1[4], b0[4], b1[4], e0[4], e1[4], o0[4], o1[4];
                eval_h(0, hh, w[0], a0, a1);
                eval_h(4, hh, w[4], b0, b1);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    e0[i] = a0[i] + b0[i];
                    e1[i] = a1[i] + b1[i];
                }
                eval_h(2, hh, w[2], a0, a1);
                eval_h(6, hh, w[6], b0, b1);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    e0[i] = e0[i] + (a0[i] + b0[i]);
                    e1[i] = e1[i] + (a1[i] + b1[i]);
                }
                eval_h(1, hh, w[1], a0, a1);
                eval_h(5, hh, w[5], b0, b1);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o0[i] = a0[i] + b0[i];
                    o1[i] = a1[i] + b1[i];
                }
                eval_h(3, hh, w[3], a0, a1);
                eval_h(7, hh, w[7], b0, b1);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float sub0 = e0[i] + (o0[i] + (a0[i] + b0[i]));
                    const float sub1 = e1[i] + (o1[i] + (a1[i] + b1[i]));
                    if (hh == 0) {
                        s02[i] = sub0;
                        s13[i] = sub1;
                    } else {
                        s02[i] = s02[i] + sub0;
                        s13[i] = s13[i] + sub1;
                    }
                }
            }

#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_sig[stream][t_base + 2 * i + plane][swiz] = 1.0f / (1.0f + expf(-(s02[i] + s13[i])));
            }
        }
    }

    __syncthreads();

    // Epilogue: all 8 waves collapse 4 streams with exact fmaf(xn, sig, sum)
    // (128B coalesced xn loads) + write mixed + fused Q8_1 quant.
    for (int t = wave; t < n_tokens; t += 8) {
        if (second && t < 16 - FixedRows) {
            continue;
        }
        const int sc  = lane ^ ((t & 1) * 16);
        float     sum = 0.0f;
#pragma unroll
        for (int s = 0; s < kHC; ++s) {
            const float sig = s_sig[s][t][sc];
            const float x   = xn[size_t(t) * kHCDim + size_t(s) * kDim + d0 + lane];
            sum             = fmaf(x, sig, sum);
        }
        const float v = 0.25f * sum;
        if (mixed) {
            mixed[size_t(t) * kDim + d0 + lane] = v;
        }
        if (mixed_q8) {
            const float mx                         = Full ? qsa_reduce<true>(fabsf(v)) : q4_wave_max(fabsf(v));
            const float dq                         = mx / 127.0f;
            mixed_q8[size_t(t) * kDim + d0 + lane] = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(v / dq));
            if (lane == 0) {
                mixed_d[size_t(t) * (kDim / 32) + grp] = __half2float(__float2half_rn(dq));
            }
        }
    }
}

// Native Q5_K draft projections. Each wave processes a complete output row.
// Keep the per-plane integer products, scale/minimum sums, block order and
// final XOR reduction of m4::device::row_task, with no dynamic token mask.
template <int K, int Streams, int Begin, int End, int Unroll>
__device__ __forceinline__ void draft_q5_accumulate(Matrix         w,
                                                    const int8_t * x,
                                                    const float *  d,
                                                    int            row,
                                                    float (&acc)[Streams]) {
    using F            = m4::device::Format<13>;
    const int     lane = threadIdx.x % 32, sub = lane % 16;
    constexpr int blocks = K / F::block;
#pragma unroll Unroll
    for (int i = Begin; i < End; ++i) {
        const int                             block = i * 2 + lane / 16;
        const m4::device::KFragment<13, true> f(
            static_cast<const unsigned char *>(w.data) + (row * blocks + block) * F::bytes, sub);
        float sd[Streams] = {}, sm[Streams] = {};
#pragma unroll
        for (int plane = 0; plane < 2; ++plane) {
            const int g = 2 * (sub / 4) + plane;
#pragma unroll
            for (int t = 0; t < Streams; ++t) {
                const int    group = t * K / 32 + block * 8 + g;
                const auto * in    = reinterpret_cast<const unsigned *>(x + group * 32) + sub % 4;
                int          dot   = __builtin_amdgcn_sudot4(false, f.packed(g, 0), true, in[0], 0, false);
                dot                = __builtin_amdgcn_sudot4(false, f.packed(g, 1), true, in[4], dot, false);
                int sum            = __builtin_amdgcn_sudot4(false, 0x01010101u, true, in[0], 0, false);
                sum                = __builtin_amdgcn_sudot4(false, 0x01010101u, true, in[4], sum, false);
                sd[t] += d[group] * float(dot * f.sc(g));
                sm[t] += d[group] * float(sum * f.mn(g));
            }
        }
#pragma unroll
        for (int t = 0; t < Streams; ++t) {
            acc[t] += f.scale(0) * sd[t] - f.scale(2) * sm[t];
        }
    }
}

// Join projections sharing one input (Q/K/V, K/V or gate/up). The loader
// checks all matrix shapes; output row counts are multiples of four.
template <int K, int Parts = 1, int Slots = 1>
__global__ __launch_bounds__(128) void draft_q5_kernel(const int8_t * x,
                                                       const float *  d,
                                                       Matrix         w,
                                                       float *        out,
                                                       Matrix         b = {},
                                                       float *        y = nullptr,
                                                       Matrix         c = {},
                                                       float *        z = nullptr) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if constexpr (Parts >= 2) {
        if (row >= w.rows) {
            row -= w.rows;
            w   = b;
            out = y;
            if constexpr (Parts == 3) {
                if (row >= w.rows) {
                    row -= w.rows;
                    w   = c;
                    out = z;
                }
            }
        }
    }
    float acc[Slots] = {};
    draft_q5_accumulate<K, Slots, 0, K / 512, 1>(w, x, d, row, acc);
#pragma unroll
    for (int t = 0; t < Slots; ++t) {
        const float v = q4_wave_sum(acc[t]);
        if (threadIdx.x % 32 == 0) {
            out[t * w.rows + row] = v;
        }
    }
}

// qwen4_mtp_eh_prep_kernel repeats the same normalized embedding in
// columns [0,2048) of every stream. Copy its unreduced lane accumulator
// before consuming each distinct hidden half, preserving the full K order.
template <bool Packed = false>
__global__ __launch_bounds__(128) void draft_eh_q5_kernel(Matrix w, const int8_t * x, const float * d, float * out) {
    if constexpr (Packed) {
        x += blockIdx.y * kHC * 4096;
        d += blockIdx.y * kHC * 128;
        out += blockIdx.y * kHCDim;
    }
    const int row  = blockIdx.x * 4 + threadIdx.x / 32;
    float     e[1] = {};
    draft_q5_accumulate<4096, 1, 0, 4, 2>(w, x, d, row, e);
    float acc[kHC];
#pragma unroll
    for (int t = 0; t < kHC; ++t) {
        acc[t] = e[0];
    }
    draft_q5_accumulate<4096, kHC, 4, 8, 2>(w, x, d, row, acc);
#pragma unroll
    for (int t = 0; t < kHC; ++t) {
        const float v = q4_wave_sum(acc[t]);
        if (threadIdx.x % 32 == 0) {
            out[t * kDim + row] = v;
        }
    }
}

// The Q5_K draft down projection has only 256 or 260 rows. Give each
// wave one complete row and overlap four iterations of the K loop. Keep
// the scale/minimum sums and accumulation order of m4::device::row_task.
__global__ __launch_bounds__(128) void hc_draft_down_q5_kernel(Matrix         w,
                                                               const int8_t * x,
                                                               const float *  d,
                                                               float *        out) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= w.rows) {
        return;
    }
    const int lane = threadIdx.x % 32, sub = lane % 16;
    using F              = m4::device::Format<13>;
    constexpr int blocks = kHCDim / F::block;
    float         acc    = 0;
#pragma unroll 4
    for (int i = 0; i < blocks / 2; ++i) {
        const int                             block = i * 2 + lane / 16;
        const m4::device::KFragment<13, true> f(
            static_cast<const unsigned char *>(w.data) + (row * blocks + block) * F::bytes, sub);
        float sd = 0, sm = 0;
#pragma unroll
        for (int plane = 0; plane < 2; ++plane) {
            const int    g     = 2 * (sub / 4) + plane;
            const int    group = block * 8 + g;
            const auto * in    = reinterpret_cast<const unsigned *>(x + group * 32) + sub % 4;
            int          dot   = __builtin_amdgcn_sudot4(false, f.packed(g, 0), true, in[0], 0, false);
            dot                = __builtin_amdgcn_sudot4(false, f.packed(g, 1), true, in[4], dot, false);
            int sum            = __builtin_amdgcn_sudot4(false, 0x01010101u, true, in[0], 0, false);
            sum                = __builtin_amdgcn_sudot4(false, 0x01010101u, true, in[4], sum, false);
            sd += d[group] * float(dot * f.sc(g));
            sm += d[group] * float(sum * f.mn(g));
        }
        acc += f.scale(0) * sd - f.scale(2) * sm;
    }
    acc = q4_wave_sum(acc);
    if (!lane) {
        out[row] = acc;
    }
}

// Fold tokens into the lanes vacated by the XOR tree. For eight tokens,
// masks 16/8/4 leave token t in lanes 4*t..4*t+3. Four tokens need just
// masks 16/8. Finish the remaining masks within each group in both cases.
template <int N> __device__ __forceinline__ void hc_fold_tokens(float * acc, float * partial, int lane) {
    static_assert(N == 4 || N == 8);
    constexpr int group = 32 / N;
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        const int half = m / group;
#pragma unroll
        for (int t = 0; t < 8; t++) {
            if (t >= (half ? half : 1)) {
                continue;
            }
            const float a = acc[t], b = acc[t + half];
            // Select the partner token before exchanging lanes. When half
            // reaches zero both inputs are the same token.
            int         other = __float_as_int((lane & m) ? a : b);
            if (m == 16) {
                other = __builtin_amdgcn_permlanex16(0, other, 0x76543210, 0xfedcba98, false, false);
            }
            if (m == 8) {
                other = __builtin_amdgcn_mov_dpp(other, 0x128, 15, 15, false);
            }
            if (m == 4) {
                other = __builtin_amdgcn_permlane16(0, other, 0x32107654, 0xba98fedc, false, false);
            }
            if (m == 2) {
                other = __builtin_amdgcn_mov_dpp(other, 0x4e, 15, 15, false);
            }
            if (m == 1) {
                other = __builtin_amdgcn_mov_dpp(other, 0xb1, 15, 15, false);
            }
            acc[t] = ((lane & m) ? b : a) + __int_as_float(other);
        }
    }
    if (lane % group == 0) {
        partial[lane / group] = acc[0];
    }
}

// Full native Q8 tiles. At 16 tokens, split into two groups of eight
// and reuse each activation load for a pair of adjacent weight rows.
template <int Rows>
__global__ __launch_bounds__(128) void hc_down_folded_kernel(Matrix w,
                                                             const int8_t * __restrict__ x,
                                                             const float * __restrict__ scale,
                                                             float * __restrict__ out) {
    static_assert(Rows == 8 || Rows == 12 || Rows == 16);
    constexpr int    R = Rows == 16 ? 2 : 1, T = Rows == 16 ? 8 : Rows;
    __shared__ float partial[R][4][T];
    const int        row = blockIdx.x * R, lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int        first = blockIdx.y * T;
    x += first * kHCDim;
    scale += first * (kHCDim / 32);
    out += first * w.rows;
    float acc[R][T] = {};
#pragma nounroll
    for (int j = 0; j < 8; j++) {
        const int blk = wave * 64 + j * 8 + lane / 4;
        uint2     qw[R];
        float     dw[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const auto * p = static_cast<const unsigned char *>(w.data) + ((row + r) * 256 + blk) * 34;
            dw[r]          = q4_half_at(p);
            std::memcpy(&qw[r], p + 2 + 8 * (lane % 4), 8);
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            const int   g = t * 256 + blk;
            const uint2 v = reinterpret_cast<const uint2 *>(x)[g * 4 + lane % 4];
#pragma unroll
            for (int r = 0; r < R; r++) {
                int dot = __builtin_amdgcn_sudot4(true, qw[r].x, true, v.x, 0, false);
                dot     = __builtin_amdgcn_sudot4(true, qw[r].y, true, v.y, dot, false);
                acc[r][t] += (dw[r] * scale[g]) * float(dot);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        hc_fold_tokens<8>(acc[r], partial[r][wave], lane);
        if constexpr (T == 12) {
            hc_fold_tokens<4>(acc[r] + 8, partial[r][wave] + 8, lane);
        }
    }
    __syncthreads();
    if (threadIdx.x < R * T) {
        const int r = threadIdx.x / T, t = threadIdx.x % T;
        out[t * w.rows + row + r] = partial[r][0][t] + partial[r][1][t] + partial[r][2][t] + partial[r][3][t];
    }
}
// Full tiles expose all token accumulators to the compiler. The caller
// launches n_tokens / MaxT y tiles, or two overlapping tiles for Tail.
template <int Type, int MaxT = 4, bool Full = false, bool Tail = false>
__global__ __launch_bounds__(128) void hc_down_splitk_kernel(Matrix w,
                                                             const int8_t * __restrict__ x_q8,
                                                             const float * __restrict__ x_d,
                                                             float * __restrict__ out,
                                                             int n_tokens) {
    __shared__ float sm[4][MaxT];  // [wave][t]
    constexpr bool   narrow = Type == 8 && Full && MaxT <= 4;
    // A short final tile ends at the last valid token. Suppress stores
    // for rows already produced by blockIdx.y == 0.
    static_assert(!Tail || (Full && Type == 8 && MaxT == 8));
    const int tile  = MaxT * int(blockIdx.y);
    const int first = Tail ? min(tile, n_tokens - MaxT) : tile;
    n_tokens        = Full ? MaxT : min(MaxT, n_tokens - first);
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

    float acc[MaxT] = {};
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
            for (int t = 0; t < n_tokens; ++t) {
                const size_t   grp   = size_t(t) * groups + blk;
                const unsigned xv_lo = q4_packed_at(x_q8 + grp * 32 + 4 * sub);
                const unsigned xv_hi = q4_packed_at(x_q8 + grp * 32 + 16 + 4 * sub);
                int            dot   = __builtin_amdgcn_sudot4(true, lo, true, xv_lo, 0, false);
                dot                  = __builtin_amdgcn_sudot4(true, hi, true, xv_hi, dot, false);
                acc[t] += (dw * x_d[grp]) * float(dot);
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
            for (int t = 0; t < n_tokens; ++t) {
                const size_t   grp = size_t(t) * groups + blk;
                const unsigned xv0 = q4_packed_at(x_q8 + grp * 32 + 8 * sub);
                const unsigned xv1 = q4_packed_at(x_q8 + grp * 32 + 8 * sub + 4);
                int            dot = __builtin_amdgcn_sudot4(true, q2.x, true, xv0, 0, false);
                dot                = __builtin_amdgcn_sudot4(true, q2.y, true, xv1, dot, false);
                acc[t] += (dw * x_d[grp]) * float(dot);
            }
        }
    } else {
        // Native Q8_0 (34B / 32 elems)
        const unsigned char * rptr = static_cast<const unsigned char *>(w.data) + size_t(row) * groups * 34;
        // Narrow full tiles already expose independent dots across tokens.
        constexpr int         steps = narrow ? 1 : 2;
#pragma unroll steps
        for (int blk = sb_beg * 8 + g; blk < sb_end * 8; blk += 8) {
            const unsigned char * p  = rptr + size_t(blk) * 34;
            const float           dw = q4_half_at(p);
            uint64_t              qw;
            std::memcpy(&qw, p + 2 + 8 * sub, 8);
            const unsigned q0 = unsigned(qw & 0xFFFFFFFFull);
            const unsigned q1 = unsigned(qw >> 32);
            for (int t = 0; t < n_tokens; ++t) {
                const size_t   grp = size_t(t) * groups + blk;
                const unsigned xv0 = q4_packed_at(x_q8 + grp * 32 + 8 * sub);
                const unsigned xv1 = q4_packed_at(x_q8 + grp * 32 + 8 * sub + 4);
                int            dot = __builtin_amdgcn_sudot4(true, q0, true, xv0, 0, false);
                dot                = __builtin_amdgcn_sudot4(true, q1, true, xv1, dot, false);
                acc[t] += (dw * x_d[grp]) * float(dot);
            }
        }
    }
    for (int t = 0; t < n_tokens; ++t) {
        const float s = narrow ? qsa_reduce<false>(acc[t]) : q4_wave_sum(acc[t]);
        if (lane == 0) {
            sm[wave][t] = s;
        }
    }
    __syncthreads();
    if (wave == 0 && lane < n_tokens && (!Tail || first + lane >= tile)) {
        out[size_t(lane) * w.rows + row] = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
    }
}

// High-occupancy T=1 SharedGate + SharedUp + SiLU*Mul (128 CTAs x 128 threads = 1 row/wave, 0 LDS, ~22 VGPRs!).
// Eliminates the 60% CU under-utilization of 16-CTA qwen4_shared_gu_silu_quant_kernel at T=1.
template <int Type>
__global__ __launch_bounds__(128) void qwen4_shared_gu_silu_t1_kernel(Matrix wg,
                                                                      Matrix wu,
                                                                      const int8_t * __restrict__ x_q8,
                                                                      const float * __restrict__ x_d,
                                                                      float * __restrict__ out) {
    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row  = int(blockIdx.x) * 4 + wave;
    if (row >= 512) {
        return;
    }
    const int g   = lane >> 2;
    const int sub = lane & 3;
    float     ga = 0.0f, ua = 0.0f;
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
            const unsigned xlo = q4_packed_at(x_q8 + blk * 32 + 4 * sub);
            const unsigned xhi = q4_packed_at(x_q8 + blk * 32 + 16 + 4 * sub);
            int            dgv = __builtin_amdgcn_sudot4(true, glo, true, xlo, 0, false);
            dgv                = __builtin_amdgcn_sudot4(true, ghi, true, xhi, dgv, false);
            int duv            = __builtin_amdgcn_sudot4(true, ulo, true, xlo, 0, false);
            duv                = __builtin_amdgcn_sudot4(true, uhi, true, xhi, duv, false);
            const float dx     = x_d[blk];
            ga += (dg * dx) * float(dgv);
            ua += (du * dx) * float(duv);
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
            const float    dg  = __half2float(__ushort_as_half(uint16_t((g & 1) ? (gs2 >> 16) : (gs2 & 0xFFFFu))));
            const float    du  = __half2float(__ushort_as_half(uint16_t((g & 1) ? (us2 >> 16) : (us2 & 0xFFFFu))));
            const uint2    gq  = reinterpret_cast<const uint2 *>(gp + 16)[lane];
            const uint2    uq  = reinterpret_cast<const uint2 *>(up + 16)[lane];
            const int      blk = sb * 8 + g;
            const unsigned xv0 = q4_packed_at(x_q8 + blk * 32 + 8 * sub);
            const unsigned xv1 = q4_packed_at(x_q8 + blk * 32 + 8 * sub + 4);
            int            dgv = __builtin_amdgcn_sudot4(true, gq.x, true, xv0, 0, false);
            dgv                = __builtin_amdgcn_sudot4(true, gq.y, true, xv1, dgv, false);
            int duv            = __builtin_amdgcn_sudot4(true, uq.x, true, xv0, 0, false);
            duv                = __builtin_amdgcn_sudot4(true, uq.y, true, xv1, duv, false);
            const float dx     = x_d[blk];
            ga += (dg * dx) * float(dgv);
            ua += (du * dx) * float(duv);
        }
    } else {
        const unsigned char * gr = static_cast<const unsigned char *>(wg.data) + size_t(row) * 64 * 34;
        const unsigned char * ur = static_cast<const unsigned char *>(wu.data) + size_t(row) * 64 * 34;
#pragma unroll 2
        for (int blk = g; blk < 64; blk += 8) {
            const unsigned char * gp = gr + size_t(blk) * 34;
            const unsigned char * up = ur + size_t(blk) * 34;
            const float           dg = q4_half_at(gp);
            const float           du = q4_half_at(up);
            uint64_t              gw, uw;
            std::memcpy(&gw, gp + 2 + 8 * sub, 8);
            std::memcpy(&uw, up + 2 + 8 * sub, 8);
            const unsigned xv0 = q4_packed_at(x_q8 + blk * 32 + 8 * sub);
            const unsigned xv1 = q4_packed_at(x_q8 + blk * 32 + 8 * sub + 4);
            int            dgv = __builtin_amdgcn_sudot4(true, unsigned(gw), true, xv0, 0, false);
            dgv                = __builtin_amdgcn_sudot4(true, unsigned(gw >> 32), true, xv1, dgv, false);
            int duv            = __builtin_amdgcn_sudot4(true, unsigned(uw), true, xv0, 0, false);
            duv                = __builtin_amdgcn_sudot4(true, unsigned(uw >> 32), true, xv1, duv, false);
            const float dx     = x_d[blk];
            ga += (dg * dx) * float(dgv);
            ua += (du * dx) * float(duv);
        }
    }
    const float gv = q4_wave_sum(ga);
    const float uv = q4_wave_sum(ua);
    if (lane == 0) {
        out[row] = (gv / (1.0f + expf(-gv))) * uv;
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

// High-occupancy 128-CTA SharedGate + SharedUp + SiLU*Mul + atomic-epilogue Q8_1 quant (K=2048, N=512, T=1..16).
// Grid: 128 CTAs x 128 threads (4 waves/CTA = 4 rows/CTA -> 3.2 CTAs/CU on 40-CU gfx1151, eliminating
// 16-CTA CU starvation at T=2..4 and 3-launch 32-CTA overhead at T=5..16).
// Each CTA writes its 4 F32 rows to `d_sg[t * 512 + row]`, releases to GL2, and atomically increments
// `d_done[grp]` (one counter per 32-row Q8_1 group, 8 CTAs/group). The 8th CTA resets `d_done[grp] = 0`
// and quantizes the 32 L2-hot values directly to `(out_q8, out_d)` in the same launch (0-ULP exact).
template <int Type, int MaxT, bool ExactT, int ChunkT, int Waves>
__device__ __forceinline__ void shared_gu_block(int    block,
                                                Matrix wg,
                                                Matrix wu,
                                                const int8_t * __restrict__ x_q8,
                                                const float * __restrict__ x_d,
                                                float * __restrict__ d_sg,
                                                int8_t * __restrict__ out_q8,
                                                float * __restrict__ out_d,
                                                int * __restrict__ d_done,
                                                int n_tokens) {
    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row  = block * Waves + wave;
    const int g    = lane >> 2;
    const int sub  = lane & 3;
    const int nt   = ExactT ? MaxT : n_tokens;

    float ga[MaxT] = {};
    float ua[MaxT] = {};

    auto run_chunks = [&](auto && eval_token) {
        constexpr int FirstCount = (MaxT > ChunkT) ? ChunkT : MaxT;
#pragma unroll
        for (int t = 0; t < FirstCount; ++t) {
            if (ExactT || t < nt) {
                eval_token(t);
            }
        }
        if constexpr (MaxT > ChunkT) {
            if (ExactT || ChunkT < nt) {
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int t = ChunkT; t < MaxT; ++t) {
                    if (ExactT || t < nt) {
                        eval_token(t);
                    }
                }
            }
        }
    };

    if constexpr (Type == 100) {
        const unsigned char * gr = static_cast<const unsigned char *>(wg.data) + size_t(row) * 8 * 144;
        const unsigned char * ur = static_cast<const unsigned char *>(wu.data) + size_t(row) * 8 * 144;
#pragma unroll 1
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
            run_chunks([&](int t) {
                const size_t   grp   = size_t(t) * 64 + blk;
                const unsigned xv_lo = q4_packed_at(x_q8 + grp * 32 + 4 * sub);
                const unsigned xv_hi = q4_packed_at(x_q8 + grp * 32 + 16 + 4 * sub);
                int            dotg  = __builtin_amdgcn_sudot4(true, glo, true, xv_lo, 0, false);
                dotg                 = __builtin_amdgcn_sudot4(true, ghi, true, xv_hi, dotg, false);
                int dotu             = __builtin_amdgcn_sudot4(true, ulo, true, xv_lo, 0, false);
                dotu                 = __builtin_amdgcn_sudot4(true, uhi, true, xv_hi, dotu, false);
                const float dx       = x_d[grp];
                ga[t] += (dg * dx) * float(dotg);
                ua[t] += (du * dx) * float(dotu);
            });
        }
    } else if constexpr (Type == 101) {
        const unsigned char * gr = static_cast<const unsigned char *>(wg.data) + size_t(row) * 8 * 272;
        const unsigned char * ur = static_cast<const unsigned char *>(wu.data) + size_t(row) * 8 * 272;
#pragma unroll 1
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
            run_chunks([&](int t) {
                const size_t   grp  = size_t(t) * 64 + blk;
                const uint64_t xv   = *reinterpret_cast<const uint64_t *>(x_q8 + grp * 32 + 8 * sub);
                const unsigned xv0  = unsigned(xv);
                const unsigned xv1  = unsigned(xv >> 32);
                int            dotg = __builtin_amdgcn_sudot4(true, gq.x, true, xv0, 0, false);
                dotg                = __builtin_amdgcn_sudot4(true, gq.y, true, xv1, dotg, false);
                int dotu            = __builtin_amdgcn_sudot4(true, uq.x, true, xv0, 0, false);
                dotu                = __builtin_amdgcn_sudot4(true, uq.y, true, xv1, dotu, false);
                const float dx      = x_d[grp];
                ga[t] += (dg * dx) * float(dotg);
                ua[t] += (du * dx) * float(dotu);
            });
        }
    } else {
        const unsigned char * gr = static_cast<const unsigned char *>(wg.data) + size_t(row) * 64 * 34;
        const unsigned char * ur = static_cast<const unsigned char *>(wu.data) + size_t(row) * 64 * 34;
#pragma unroll 1
        for (int blk = g; blk < 64; blk += 8) {
            const unsigned char * gp = gr + size_t(blk) * 34;
            const unsigned char * up = ur + size_t(blk) * 34;
            const float           dg = q4_half_at(gp);
            const float           du = q4_half_at(up);
            const unsigned        g0 = q4_packed_at(gp + 2 + 8 * sub);
            const unsigned        g1 = q4_packed_at(gp + 2 + 8 * sub + 4);
            const unsigned        u0 = q4_packed_at(up + 2 + 8 * sub);
            const unsigned        u1 = q4_packed_at(up + 2 + 8 * sub + 4);
            run_chunks([&](int t) {
                const size_t   grp  = size_t(t) * 64 + blk;
                const uint64_t xv   = *reinterpret_cast<const uint64_t *>(x_q8 + grp * 32 + 8 * sub);
                const unsigned xv0  = unsigned(xv);
                const unsigned xv1  = unsigned(xv >> 32);
                int            dotg = __builtin_amdgcn_sudot4(true, g0, true, xv0, 0, false);
                dotg                = __builtin_amdgcn_sudot4(true, g1, true, xv1, dotg, false);
                int dotu            = __builtin_amdgcn_sudot4(true, u0, true, xv0, 0, false);
                dotu                = __builtin_amdgcn_sudot4(true, u1, true, xv1, dotu, false);
                const float dx      = x_d[grp];
                ga[t] += (dg * dx) * float(dotg);
                ua[t] += (du * dx) * float(dotu);
            });
        }
    }

#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        if (ExactT || t < nt) {
            const float gv = Waves == 8 ? qsa_reduce<false>(ga[t]) : q4_wave_sum(ga[t]);
            const float uv = Waves == 8 ? qsa_reduce<false>(ua[t]) : q4_wave_sum(ua[t]);
            if (lane == 0) {
                d_sg[size_t(t) * 512 + row] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
    }

    const int grp = row >> 5;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ int s_last;
    __syncthreads();
    if (threadIdx.x == 0) {
        const int old = __hip_atomic_fetch_add(&d_done[grp], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last        = (old == 32 / Waves - 1);
        if (s_last) {
            __hip_atomic_store(&d_done[grp], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    if (s_last) {
        for (int t = wave; t < nt; t += Waves) {
            const size_t   pos  = size_t(t) * 512 + grp * 32 + lane;
            const uint32_t bits = __hip_atomic_load(reinterpret_cast<const uint32_t *>(d_sg + pos), __ATOMIC_RELAXED,
                                                    __HIP_MEMORY_SCOPE_AGENT);
            const float    v    = __uint_as_float(bits);
            const float    mx   = Waves == 8 ? qsa_reduce<true>(fabsf(v)) : q4_wave_max(fabsf(v));
            const float    d    = mx / 127.0f;
            out_q8[pos]         = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(v / d));
            if (lane == 0) {
                out_d[size_t(t) * 16 + grp] = __half2float(__float2half_rn(d));
            }
        }
    }
}

template <int Type, int MaxT, bool ExactT = true, int ChunkT = (MaxT > 12 ? 8 : MaxT)>
__global__ __launch_bounds__(128) void qwen4_shared_gu_silu_128cta_kernel(Matrix         wg,
                                                                          Matrix         wu,
                                                                          const int8_t * x,
                                                                          const float *  d,
                                                                          float *        sg,
                                                                          int8_t *       out,
                                                                          float *        scale,
                                                                          int *          done,
                                                                          int            n) {
    shared_gu_block<Type, MaxT, ExactT, ChunkT, 4>(blockIdx.x, wg, wu, x, d, sg, out, scale, done, n);
}

template <int Type>
inline void launch_shared_gu_silu_128cta(Matrix         wg,
                                         Matrix         wu,
                                         const int8_t * x_q8,
                                         const float *  x_d,
                                         float *        d_sg,
                                         int8_t *       out_q8,
                                         float *        out_d,
                                         int *          d_done,
                                         int            n_tokens,
                                         hipStream_t    stream) {
    switch (n_tokens) {
        case 1:
            qwen4_shared_gu_silu_128cta_kernel<Type, 1, true>
                <<<128, 128, 0, stream>>>(wg, wu, x_q8, x_d, d_sg, out_q8, out_d, d_done, 1);
            break;
        case 2:
            qwen4_shared_gu_silu_128cta_kernel<Type, 2, true>
                <<<128, 128, 0, stream>>>(wg, wu, x_q8, x_d, d_sg, out_q8, out_d, d_done, 2);
            break;
        case 3:
            qwen4_shared_gu_silu_128cta_kernel<Type, 3, true>
                <<<128, 128, 0, stream>>>(wg, wu, x_q8, x_d, d_sg, out_q8, out_d, d_done, 3);
            break;
        case 4:
            qwen4_shared_gu_silu_128cta_kernel<Type, 4, true>
                <<<128, 128, 0, stream>>>(wg, wu, x_q8, x_d, d_sg, out_q8, out_d, d_done, 4);
            break;
        case 5:
        case 6:
        case 7:
            qwen4_shared_gu_silu_128cta_kernel<Type, 8, false>
                <<<128, 128, 0, stream>>>(wg, wu, x_q8, x_d, d_sg, out_q8, out_d, d_done, n_tokens);
            break;
        case 8:
            qwen4_shared_gu_silu_128cta_kernel<Type, 8, true>
                <<<128, 128, 0, stream>>>(wg, wu, x_q8, x_d, d_sg, out_q8, out_d, d_done, 8);
            break;
        case 9:
        case 10:
        case 11:
            qwen4_shared_gu_silu_128cta_kernel<Type, 12, false>
                <<<128, 128, 0, stream>>>(wg, wu, x_q8, x_d, d_sg, out_q8, out_d, d_done, n_tokens);
            break;
        case 12:
            qwen4_shared_gu_silu_128cta_kernel<Type, 12, true>
                <<<128, 128, 0, stream>>>(wg, wu, x_q8, x_d, d_sg, out_q8, out_d, d_done, 12);
            break;
        case 13:
        case 14:
        case 15:
            qwen4_shared_gu_silu_128cta_kernel<Type, 16, false>
                <<<128, 128, 0, stream>>>(wg, wu, x_q8, x_d, d_sg, out_q8, out_d, d_done, n_tokens);
            break;
        default:
            qwen4_shared_gu_silu_128cta_kernel<Type, 16, true>
                <<<128, 128, 0, stream>>>(wg, wu, x_q8, x_d, d_sg, out_q8, out_d, d_done, 16);
            break;
    }
}

// ============================================================================
// 3. BF16 Matrix-Vector Projection (PLE key/value and QSA indexer K/Q)
// ============================================================================
// Reference scalar BF16 matvec (used as fallback for non-256-multiple K and
// as the accuracy reference in unit tests).
template <int MaxT = 4>
__global__ __launch_bounds__(128) void bf16_matvec_kernel(Matrix w,
                                                          const float * __restrict__ x,
                                                          float * __restrict__ y,
                                                          int n_tokens) {
    const int first = int(blockIdx.y) * MaxT;
    x += first * w.cols;
    y += first * w.rows;
    n_tokens       = min(MaxT, n_tokens - first);
    const int row  = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= w.rows) {
        return;
    }
    const uint16_t * wr        = static_cast<const uint16_t *>(w.data) + size_t(row) * w.cols;
    float            acc[MaxT] = {};
    for (int k = lane * 8; k < w.cols; k += 256) {
        const uint4    u    = *reinterpret_cast<const uint4 *>(wr + k);
        const uint32_t v[4] = { u.x, u.y, u.z, u.w };
        float          wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf[2 * j + 0] = __uint_as_float((v[j] & 0xFFFFu) << 16);
            wf[2 * j + 1] = __uint_as_float(v[j] & 0xFFFF0000u);
        }
        for (int t = 0; t < n_tokens; ++t) {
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
    for (int t = 0; t < n_tokens; ++t) {
        const float sum = q4_wave_sum(acc[t]);
        if (lane == 0) {
            y[size_t(t) * w.rows + row] = sum;
        }
    }
}

// Coalesced Split-K=8 LDS-staged BF16->FP32 projection for K=2048 (PLE key/value
// and QSA indexer K/Q) across widths T=1..16.
// Phase 1 streams RowsPerWG rows of 2048 BF16 weights into LDS via 100%-coalesced
// 4 KiB/row DRAM bursts (4 waves x 2 slices for RowsPerWG=4 in 16 KiB LDS; 8 waves
// x 1 slice for RowsPerWG=8 in 32 KiB LDS). Phase 2 assigns one row per wave and
// executes the exact same k=sl*256+lane*8 FMA order and wave reduction as
// bf16_matvec_kernel (0-ULP bitwise identical across widths 1..16 while sharing
// L1D activation loads across all waves in the workgroup).
template <int T, int RowsPerWG>
__global__ __launch_bounds__(RowsPerWG * 32, RowsPerWG == 4 ? 4 : 2) void
bf16_lds_exact_kernel(Matrix w, const float * __restrict__ x, float * __restrict__ y) {
    static_assert(RowsPerWG == 4 || RowsPerWG == 8);
    const int row_base = int(blockIdx.x) * RowsPerWG;
    if (row_base >= w.rows) {
        return;
    }
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) uint16_t smem_w[RowsPerWG][kDim];
    const uint16_t *                w_ptr = static_cast<const uint16_t *>(w.data);
    if constexpr (RowsPerWG == 4) {
        const int k0 = wave * 256 + lane * 8;
        const int k1 = (wave + 4) * 256 + lane * 8;
        uint4     wv0[4], wv1[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int gr = min(row_base + r, w.rows - 1);
            wv0[r]       = *reinterpret_cast<const uint4 *>(w_ptr + size_t(gr) * kDim + k0);
            wv1[r]       = *reinterpret_cast<const uint4 *>(w_ptr + size_t(gr) * kDim + k1);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            *reinterpret_cast<uint4 *>(&smem_w[r][k0]) = wv0[r];
            *reinterpret_cast<uint4 *>(&smem_w[r][k1]) = wv1[r];
        }
    } else {
        const int k_ld = wave * 256 + lane * 8;
        uint4     wv[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gr = min(row_base + r, w.rows - 1);
            wv[r]        = *reinterpret_cast<const uint4 *>(w_ptr + size_t(gr) * kDim + k_ld);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            *reinterpret_cast<uint4 *>(&smem_w[r][k_ld]) = wv[r];
        }
    }
    __syncthreads();

    const int row = row_base + wave;
    if (row >= w.rows) {
        return;
    }

    float acc[T] = {};
    auto  step   = [&](int sl) {
        const int      k    = sl * 256 + lane * 8;
        const uint4    u    = *reinterpret_cast<const uint4 *>(&smem_w[wave][k]);
        const uint32_t v[4] = { u.x, u.y, u.z, u.w };
        float          wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf[2 * j + 0] = __uint_as_float((v[j] & 0xFFFFu) << 16);
            wf[2 * j + 1] = __uint_as_float(v[j] & 0xFFFF0000u);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 * xp = reinterpret_cast<const float4 *>(x + size_t(t) * kDim + k);
            const float4   x0 = xp[0], x1 = xp[1];
            float          a = acc[t];
            a                = fmaf(wf[0], x0.x, a);
            a                = fmaf(wf[1], x0.y, a);
            a                = fmaf(wf[2], x0.z, a);
            a                = fmaf(wf[3], x0.w, a);
            a                = fmaf(wf[4], x1.x, a);
            a                = fmaf(wf[5], x1.y, a);
            a                = fmaf(wf[6], x1.z, a);
            a                = fmaf(wf[7], x1.w, a);
            acc[t]           = a;
        }
    };
    if constexpr (T <= 3) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
            step(sl);
        }
    } else {
#pragma unroll 1
        for (int sl = 0; sl < 8; ++sl) {
            step(sl);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = q4_wave_sum(acc[t]);
        if (lane == 0) {
            y[size_t(t) * w.rows + row] = sum;
        }
    }
}

template <int T> inline void launch_bf16_lds_exact(Matrix w, const float * x, float * out, hipStream_t stream) {
    if constexpr (T <= 8) {
        bf16_lds_exact_kernel<T, 4><<<(w.rows + 3) / 4, 128, 0, stream>>>(w, x, out);
    } else {
        bf16_lds_exact_kernel<T, 8><<<(w.rows + 7) / 8, 256, 0, stream>>>(w, x, out);
    }
}

inline void dispatch_bf16_projection(Matrix w, const float * x, float * out, int rows, hipStream_t stream) {
    if (rows <= 0) {
        return;
    }
    if (w.cols == kDim) {
        for (int off = 0; off < rows; off += 16) {
            const int     n  = (rows - off < 16) ? (rows - off) : 16;
            const float * xr = x + size_t(off) * kDim;
            float *       yr = out + size_t(off) * w.rows;
            switch (n) {
                case 1:
                    launch_bf16_lds_exact<1>(w, xr, yr, stream);
                    break;
                case 2:
                    launch_bf16_lds_exact<2>(w, xr, yr, stream);
                    break;
                case 3:
                    launch_bf16_lds_exact<3>(w, xr, yr, stream);
                    break;
                case 4:
                    launch_bf16_lds_exact<4>(w, xr, yr, stream);
                    break;
                case 5:
                    launch_bf16_lds_exact<5>(w, xr, yr, stream);
                    break;
                case 6:
                    launch_bf16_lds_exact<6>(w, xr, yr, stream);
                    break;
                case 7:
                    launch_bf16_lds_exact<7>(w, xr, yr, stream);
                    break;
                case 8:
                    launch_bf16_lds_exact<8>(w, xr, yr, stream);
                    break;
                case 9:
                    launch_bf16_lds_exact<9>(w, xr, yr, stream);
                    break;
                case 10:
                    launch_bf16_lds_exact<10>(w, xr, yr, stream);
                    break;
                case 11:
                    launch_bf16_lds_exact<11>(w, xr, yr, stream);
                    break;
                case 12:
                    launch_bf16_lds_exact<12>(w, xr, yr, stream);
                    break;
                case 13:
                    launch_bf16_lds_exact<13>(w, xr, yr, stream);
                    break;
                case 14:
                    launch_bf16_lds_exact<14>(w, xr, yr, stream);
                    break;
                case 15:
                    launch_bf16_lds_exact<15>(w, xr, yr, stream);
                    break;
                default:
                    launch_bf16_lds_exact<16>(w, xr, yr, stream);
                    break;
            }
        }
        return;
    }
    if (rows > 4 && rows <= 16) {
        bf16_matvec_kernel<16><<<dim3((w.rows + 3) / 4, 1), 128, 0, stream>>>(w, x, out, rows);
        return;
    }
    bf16_matvec_kernel<4><<<dim3((w.rows + 3) / 4, (rows + 3) / 4), 128, 0, stream>>>(w, x, out, rows);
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
// Optional history snapshots [n_tokens-1][9][8192] for speculative rollback.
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
        if (ple_hist_snap && t + 1 < n_tokens) {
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
// Optional `conv_snap` [n_tokens-1][8192*3] stores post-token convolution history.
// Grid: 64 blocks (8192 / 128), Block: 128 threads.
// A second grid dimension addresses independent histories. In this specialization
// each CTA sees exactly one token and never writes a speculative snapshot.
struct GDNRingRef {
    float * ring_k   = nullptr;  // [kGdnRingCap, 16, 128]
    float * ring_v   = nullptr;  // [kGdnRingCap, 32, 128] verified FP32 delta
    float * ring_gb  = nullptr;  // [kGdnRingCap, 64] ([0..31]=g, [32..63] unused)
    int *   ring_cnt = nullptr;  // [32]
};

struct GDNHistories {
    float * rows[kMaxARRows]{};
    float * ring_k[kMaxARRows]{};
    float * ring_v[kMaxARRows]{};
    float * ring_gb[kMaxARRows]{};
    int *   ring_cnt[kMaxARRows]{};
};

struct GDNMultiSpan {
    float * conv_hist[kMaxARRows]{};
    float * gdn_state[kMaxARRows]{};
    float * ring_k[kMaxARRows]{};
    float * ring_v[kMaxARRows]{};
    float * ring_gb[kMaxARRows]{};
    int *   ring_cnt[kMaxARRows]{};
    int     row_offset[kMaxARRows]{};
    int     rows[kMaxARRows]{};
};

template <int Width = 4, typename History>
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
        qkv_gate += size_t(r) * 12288;
        conv_out += size_t(r) * 8192;
        conv_snap = nullptr;
        n_tokens  = 1;
    } else if constexpr (std::is_same_v<History, GDNMultiSpan>) {
        const int sp  = int(blockIdx.y);
        const int off = history.row_offset[sp];
        conv_hist     = history.conv_hist[sp];
        qkv_gate += size_t(off) * 12288;
        conv_out += size_t(off) * 8192;
        conv_snap   = nullptr;
        n_tokens    = history.rows[sp];
        update_hist = false;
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

    float vals[Width];
    for (int t = 0; t < n_tokens; ++t) {
        const float x = qkv_gate[size_t(t) * 12288 + ch];
        float       c = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        vals[t]       = c / (1.0f + expf(-c));
        h0            = h1;
        h1            = h2;
        h2            = x;
        if (conv_snap && t + 1 < n_tokens) {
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
template <bool GlobalLoadCoherent = false>
__device__ __forceinline__ void route_wave_impl(const float * logits,
                                                int *         ids,
                                                float *       weights,
                                                float *       p,
                                                int           row,
                                                bool          active) {
    const int lane = int(threadIdx.x) & 31;
    float     values[8], mx = -INFINITY;
    if (active) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = row * 256 + 32 * i + lane;
            values[i]     = GlobalLoadCoherent ? __hip_atomic_load(const_cast<float *>(logits + idx), __ATOMIC_RELAXED,
                                                                   __HIP_MEMORY_SCOPE_AGENT) :
                                                 logits[idx];
            mx            = fmaxf(mx, values[i]);
        }
        mx = q4_wave_max(mx);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            values[i]        = expf(values[i] - mx);
            p[32 * i + lane] = values[i];
        }
    }
    __syncthreads();
    if (!active) {
        return;
    }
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

__device__ __forceinline__ void route_wave(const float * logits, int * ids, float * weights, float * p, int row) {
    route_wave_impl<false>(logits, ids, weights, p, row, true);
}

__global__ void qwen4_route_kernel(const float * logits, int * ids, float * weights) {
    __shared__ float p[256];
    route_wave(logits, ids, weights, p, blockIdx.x);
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
__device__ __forceinline__ void group_rows_with_scratch(const int *    ids,
                                                        int            rows,
                                                        ExpertGroups * groups,
                                                        int *          counts,
                                                        int (*indices)[4],
                                                        int * total) {
    const int i = int(threadIdx.x);
    for (int j = i; j < 256; j += int(blockDim.x)) {
        counts[j] = 0;
    }
    if (!i) {
        *total = 0;
    }
    __syncthreads();
    const bool active = i < rows * 8;
    const int  expert = active ? ids[i] : 0;
    const int  rank   = active ? atomicAdd(counts + expert, 1) : 0;
    __syncthreads();
    // Reserve all groups for a popular expert together so consecutive
    // grid rows can reuse its projections (up to four groups at width 16).
    const bool adjacent = rows == 8 || rows == 16;
    if (adjacent) {
        if (active && rank == 0) {
            indices[expert][0] = atomicAdd(total, (counts[expert] + 3) / 4);
        }
    } else if (active && rank % 4 == 0) {
        indices[expert][rank / 4] = atomicAdd(total, 1);
    }
    __syncthreads();
    if (!i) {
        groups->count = *total;
    }
    if (active) {
        const int index = adjacent ? indices[expert][0] + rank / 4 : indices[expert][rank / 4];
        auto &    entry = groups->entries[index];
        if (rank % 4 == 0) {
            entry.id         = expert;
            entry.token_mask = (1u << min(4, counts[expert] - rank)) - 1;
        }
        entry.slot[rank % 4] = i;
    }
}

__device__ __forceinline__ void group_rows(const int * ids, int rows, ExpertGroups * groups) {
    __shared__ int counts[256], indices[256][4], total;
    group_rows_with_scratch(ids, rows, groups, counts, indices, &total);
}

__global__ void group_experts(const int * ids, int rows, ExpertGroups * groups) {
    group_rows(ids, rows, groups);
}

// One wave per row. All waves participate in both selection and grouping.
__global__ void route_and_group(const float * logits, int * ids, float * weights, ExpertGroups * groups) {
    __shared__ float p[8][256];
    __shared__ int   selected[8 * 8];
    const int        row = threadIdx.x / 32;
    route_wave(logits, selected, weights, p[row], row);
    __syncthreads();
    if (threadIdx.x < blockDim.x / 4) {
        ids[threadIdx.x] = selected[threadIdx.x];
    }
    group_rows(selected, blockDim.x / 32, groups);
}

// GPU IQ4_NL dequant for PLE embeddings: [n_rows, head_dim] from raw packed IQ4_NL bytes (7x smaller H2D DMA!).
// Grid: n_rows, Block: 32 (1 wave handles 1 head_dim row; works for head_dim = 128 or 256).
__global__ __launch_bounds__(32) void qwen4_ple_dequant_iq4nl_kernel(const uint8_t * __restrict__ raw,
                                                                     float * __restrict__ out_f32,
                                                                     uint16_t * __restrict__ out_bf16,
                                                                     int head_dim,
                                                                     int n_rows) {
    const int row = int(blockIdx.x);
    if (row >= n_rows) {
        return;
    }
    const int       lane    = int(threadIdx.x);
    const int       nblocks = head_dim >> 5;
    const uint8_t * src     = raw + size_t(row) * size_t(nblocks) * 18;
    float *         dst_f   = out_f32 + size_t(row) * head_dim;
    uint16_t *      dst_b   = out_bf16 ? (out_bf16 + size_t(row) * head_dim) : nullptr;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t * p   = src + size_t(b) * 18;
        const float     d   = q4_half_at(p);
        const uint8_t   q   = p[2 + (lane & 15)];
        const int       q4  = (lane < 16) ? int(q & 0x0Fu) : int(q >> 4);
        const float     v   = d * float(kIQ4NLDev[q4]);
        const int       idx = b * 32 + lane;
        dst_f[idx]          = v;
        if (dst_b) {
            dst_b[idx] = prefill_fast::f32_to_bf16_rne(v);
        }
    }
}

// Fast float4 fused Router [256, 2048] + Shared Router [1, 2048] projection (257 CTAs x 128 threads).
// MaxT=4 for T<=4, MaxT=16 for T=5..16 (reads 2.1 MB router weights ONCE instead of 4x!).
template <int MaxT = 4>
__global__ __launch_bounds__(128) void qwen4_router_shared_f32_kernel(Matrix w_router,
                                                                      const float * __restrict__ w_shared,
                                                                      const float * __restrict__ x,
                                                                      float * __restrict__ out_router,
                                                                      float * __restrict__ out_shared,
                                                                      int n_tokens) {
    __shared__ float sm[MaxT][4];
    const int        first = MaxT * int(blockIdx.y);
    n_tokens               = min(MaxT, n_tokens - first);
    x += size_t(first) * kDim;
    out_router += size_t(first) * 256;
    out_shared += first;

    const int    row  = int(blockIdx.x);
    const int    tid  = int(threadIdx.x);
    const int    wave = tid >> 5;
    const int    lane = tid & 31;
    const auto * wp4  = reinterpret_cast<const float4 *>(
        row < 256 ? (static_cast<const float *>(w_router.data) + size_t(row) * kDim) : w_shared);

    float acc[MaxT] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int    c4 = tid + i * 128;  // 4 * 128 = 512 float4s = 2048 floats!
        const float4 wv = wp4[c4];
        for (int t = 0; t < n_tokens; ++t) {
            const float4 xv = reinterpret_cast<const float4 *>(x + size_t(t) * kDim)[c4];
            acc[t]          = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
        }
    }
    for (int t = 0; t < n_tokens; ++t) {
        const float ws = q4_wave_sum(acc[t]);
        if (lane == 0) {
            sm[t][wave] = ws;
        }
    }
    __syncthreads();
    if (tid < n_tokens) {
        const float tot = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
        if (row < 256) {
            out_router[size_t(tid) * 256 + row] = tot;
        } else {
            out_shared[tid] = tot;
        }
    }
}

// Verify that every F32 element has zero low 16 mantissa bits (0-ULP BF16-exact).
inline bool qwen4_is_f32_bf16_exact(const float * data, size_t count) {
    const auto * bits = reinterpret_cast<const uint32_t *>(data);
    for (size_t i = 0; i < count; ++i) {
        if ((bits[i] & 0xFFFFu) != 0u) {
            return false;
        }
    }
    return true;
}

// Exact F32 -> BF16 truncation for verified zero-low-16-bit F32 weights (0-ULP lossless).
inline void qwen4_pack_f32_to_bf16_exact(const float * src, uint16_t * dst, size_t count) {
    const auto * bits = reinterpret_cast<const uint32_t *>(src);
    for (size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<uint16_t>(bits[i] >> 16);
    }
}

// Verify both router [256, 2048] and shared_router [1, 2048] F32 tensors on host; if both are
// BF16-exact (or already BF16), pack any F32 tensor in-place in device memory to GGML_TYPE_BF16 (30).
// Falls back safely leaving both tensors untouched as F32 if either tensor has any non-zero low 16 bits.
inline bool qwen4_try_pack_router_bf16_inplace(Matrix &      router,
                                               const float * router_host,
                                               Matrix &      shared_router,
                                               const float * shared_host,
                                               uint16_t *    host_scratch = nullptr) {
    constexpr int    kTypeF32  = 0;
    constexpr int    kTypeBF16 = 30;
    constexpr size_t kRouterN  = size_t(256) * kDim;
    constexpr size_t kSharedN  = size_t(kDim);

    if (router.cols != kDim || router.rows != 256 || shared_router.cols != kDim || shared_router.rows != 1) {
        return false;
    }
    const bool r_already = (router.type == kTypeBF16);
    const bool s_already = (shared_router.type == kTypeBF16);
    if (!r_already && (router.type != kTypeF32 || !router_host)) {
        return false;
    }
    if (!s_already && (shared_router.type != kTypeF32 || !shared_host)) {
        return false;
    }
    if (!r_already && !qwen4_is_f32_bf16_exact(router_host, kRouterN)) {
        return false;
    }
    if (!s_already && !qwen4_is_f32_bf16_exact(shared_host, kSharedN)) {
        return false;
    }

    uint16_t * local_buf = host_scratch;
    uint16_t * owned_buf = nullptr;
    if (!local_buf && (!r_already || !s_already)) {
        owned_buf = new uint16_t[kRouterN];
        local_buf = owned_buf;
    }

    bool ok = true;
    if (!r_already) {
        qwen4_pack_f32_to_bf16_exact(router_host, local_buf, kRouterN);
        if (hipMemcpy(const_cast<void *>(router.data), local_buf, kRouterN * sizeof(uint16_t), hipMemcpyHostToDevice) !=
            hipSuccess) {
            ok = false;
        }
    }
    if (ok && !s_already) {
        qwen4_pack_f32_to_bf16_exact(shared_host, local_buf, kSharedN);
        if (hipMemcpy(const_cast<void *>(shared_router.data), local_buf, kSharedN * sizeof(uint16_t),
                      hipMemcpyHostToDevice) != hipSuccess) {
            ok = false;
        }
    }
    delete[] owned_buf;
    if (!ok) {
        return false;
    }

    router.type                 = kTypeBF16;
    router.expert_stride        = kRouterN * sizeof(uint16_t);
    shared_router.type          = kTypeBF16;
    shared_router.expert_stride = kSharedN * sizeof(uint16_t);
    return true;
}

// Fused 0-ULP exact BF16 router [256, 2048] + shared gate [1, 2048] + top-8 (+ optional ExpertGroups).
// Reads BF16 weights (half the DRAM traffic of F32), issues all 4 coalesced 256 B/wave uint2 loads
// back-to-back up front (kept purely in VGPRs, 0 scratch spills), unpacks bit-exact to FP32, and
// accumulates in the identical 128-thread FMA + wave-sum tree as qwen4_router_shared_f32_kernel.
// The last-arriving workgroup (agent-scoped ACQ_REL atomic counter, self-resetting for HIP graphs)
// runs bit-exact route_wave (+ group_rows when DoGroup=true) directly on L2-hot router logits.
// BlockThreads=256 (129 WGs, 8 waves) serves T<=8 in 1 epilogue pass; BlockThreads=512 (65 WGs,
// 16 waves) serves T=9..16 in 1 epilogue pass.
template <int MaxT, bool ExactT, bool DoGroup, int BlockThreads, bool Joined>
__device__ __forceinline__ void router_bf16_block(Matrix w_router,
                                                  Matrix w_shared,
                                                  const float * __restrict__ x,
                                                  float * __restrict__ out_router,
                                                  float * __restrict__ out_shared,
                                                  int * __restrict__ out_ids,
                                                  float * __restrict__ out_weights,
                                                  ExpertGroups * __restrict__ groups,
                                                  uint32_t * __restrict__ done_counter,
                                                  int n_tokens) {
    constexpr int kHalfsPerWG = BlockThreads / 128;
    constexpr int kWaves      = BlockThreads / 32;
    constexpr int kEpWaves    = (MaxT < kWaves) ? MaxT : kWaves;

    union SharedScratch {
        float sm[kHalfsPerWG][MaxT][4];
        float p[kEpWaves][256];

        struct {
            int counts[DoGroup ? 256 : 1];
            int indices[DoGroup ? 256 : 1][4];
            int total;
        } grp;
    };

    __shared__ SharedScratch scratch;
    __shared__ int           selected[DoGroup ? (kMaxARRows * 8) : 1];
    __shared__ bool          is_last;

    const int tid    = int(threadIdx.x);
    const int half   = tid >> 7;
    const int tid128 = tid & 127;
    const int wave   = tid128 >> 5;
    const int lane   = tid128 & 31;
    const int row    = int(blockIdx.x) * kHalfsPerWG + half;
    const int T      = ExactT ? MaxT : n_tokens;

    if (row < 257) {
        const auto *  w_r = static_cast<const uint16_t *>(w_router.data);
        const auto *  w_s = static_cast<const uint16_t *>(w_shared.data);
        const uint2 * wp2 = reinterpret_cast<const uint2 *>((row < 256) ? (w_r + size_t(row) * kDim) : w_s);
        // Issue all 4 coalesced 256 B/wave DRAM loads back-to-back up front (kept purely in VGPRs, 0 scratch).
        const uint2   w0  = wp2[tid128 + 0 * 128];
        const uint2   w1  = wp2[tid128 + 1 * 128];
        const uint2   w2  = wp2[tid128 + 2 * 128];
        const uint2   w3  = wp2[tid128 + 3 * 128];

        float acc[MaxT] = {};
#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            const uint2 wi = (i == 0) ? w0 : (i == 1) ? w1 : (i == 2) ? w2 : w3;
            const float f0 = __uint_as_float(wi.x << 16);
            const float f1 = __uint_as_float(wi.x & 0xFFFF0000u);
            const float f2 = __uint_as_float(wi.y << 16);
            const float f3 = __uint_as_float(wi.y & 0xFFFF0000u);
            const int   c4 = tid128 + i * 128;
#pragma unroll
            for (int t = 0; t < MaxT; ++t) {
                if constexpr (!ExactT) {
                    if (t < T) {
                        const float4 xv = reinterpret_cast<const float4 *>(x + size_t(t) * kDim)[c4];
                        acc[t]          = fmaf(f0, xv.x, fmaf(f1, xv.y, fmaf(f2, xv.z, fmaf(f3, xv.w, acc[t]))));
                    }
                } else {
                    const float4 xv = reinterpret_cast<const float4 *>(x + size_t(t) * kDim)[c4];
                    acc[t]          = fmaf(f0, xv.x, fmaf(f1, xv.y, fmaf(f2, xv.z, fmaf(f3, xv.w, acc[t]))));
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MaxT; ++t) {
            if constexpr (!ExactT) {
                if (t < T) {
                    const float ws = Joined ? qsa_reduce<false>(acc[t]) : q4_wave_sum(acc[t]);
                    if (lane == 0) {
                        scratch.sm[half][t][wave] = ws;
                    }
                }
            } else {
                const float ws = Joined ? qsa_reduce<false>(acc[t]) : q4_wave_sum(acc[t]);
                if (lane == 0) {
                    scratch.sm[half][t][wave] = ws;
                }
            }
        }
    }
    __syncthreads();
    if (row < 257 && tid128 < T) {
        const float tot = (scratch.sm[half][tid128][0] + scratch.sm[half][tid128][1]) +
                          (scratch.sm[half][tid128][2] + scratch.sm[half][tid128][3]);
        if (row < 256) {
            out_router[size_t(tid128) * 256 + row] = tot;
        } else {
            out_shared[tid128] = tot;
        }
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (tid == 0) {
        const uint32_t arrived =
            __hip_atomic_fetch_add(done_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        is_last = (arrived == uint32_t((257 + kHalfsPerWG - 1) / kHalfsPerWG));
        if (is_last) {
            __hip_atomic_store(done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    if (!is_last) {
        return;
    }

    const int ep_wave = tid >> 5;
    int *     id_dst  = DoGroup ? selected : out_ids;
    for (int base = 0; base < T; base += kWaves) {
        const int  ep_row = base + ep_wave;
        const bool active = ep_row < T;
        float *    p_slot = scratch.p[(ep_wave < kEpWaves) ? ep_wave : 0];
        route_wave_impl<true>(out_router, id_dst, out_weights, p_slot, ep_row, active);
        if (base + kWaves < T) {
            __syncthreads();
        }
    }
    if constexpr (DoGroup) {
        __syncthreads();
        if (tid < T * 8) {
            out_ids[tid] = selected[tid];
        }
        group_rows_with_scratch(selected, T, groups, scratch.grp.counts, scratch.grp.indices, &scratch.grp.total);
    }
}

template <int MaxT, bool ExactT, bool DoGroup, int BlockThreads = 256>
__global__ __launch_bounds__(BlockThreads) void qwen4_router_bf16_fused_kernel(Matrix         r,
                                                                               Matrix         h,
                                                                               const float *  x,
                                                                               float *        logits,
                                                                               float *        gate,
                                                                               int *          ids,
                                                                               float *        weights,
                                                                               ExpertGroups * groups,
                                                                               uint32_t *     done,
                                                                               int            n) {
    router_bf16_block<MaxT, ExactT, DoGroup, BlockThreads, false>(r, h, x, logits, gate, ids, weights, groups, done, n);
}

// Put router blocks first so the last one's routing tail can overlap
// shared gate/up. Both sets publish independently; no block waits for another.
template <int T>
__global__ __launch_bounds__(256) void qwen4_router_shared_q8_kernel(Matrix         r,
                                                                     Matrix         h,
                                                                     Matrix         g,
                                                                     Matrix         u,
                                                                     const float *  x,
                                                                     const int8_t * q,
                                                                     const float *  d,
                                                                     float *        logits,
                                                                     float *        gate,
                                                                     int *          ids,
                                                                     float *        weights,
                                                                     ExpertGroups * groups,
                                                                     uint32_t *     done,
                                                                     float *        sg,
                                                                     int8_t *       out,
                                                                     float *        scale,
                                                                     int *          sh_done) {
    static_assert((T >= 1 && T <= 4) || T == 8);
    if (blockIdx.x < 129) {
        // A single row consumes the selected IDs directly, without grouping.
        router_bf16_block<T, true, (T > 1), 256, true>(r, h, x, logits, gate, ids, weights, groups, done, T);
    } else {
        shared_gu_block<8, T, true, T, 8>(blockIdx.x - 129, g, u, q, d, sg, out, scale, sh_done, T);
    }
}

template <bool DoGroup>
inline void launch_qwen4_router_bf16_fused(Matrix         w_router,
                                           Matrix         w_shared,
                                           const float *  x,
                                           float *        out_router,
                                           float *        out_shared,
                                           int *          out_ids,
                                           float *        out_weights,
                                           ExpertGroups * groups,
                                           uint32_t *     done_counter,
                                           int            n_tokens,
                                           hipStream_t    stream) {
    constexpr int kGrid256 = (257 + 1) / 2;  // 129 WGs x 256t (2 rows/WG, 8-wave epilogue for T<=8)
    constexpr int kGrid512 = (257 + 3) / 4;  //  65 WGs x 512t (4 rows/WG, 16-wave epilogue for T=9..16)
    switch (n_tokens) {
        case 1:
            qwen4_router_bf16_fused_kernel<1, true, DoGroup, 256><<<kGrid256, 256, 0, stream>>>(
                w_router, w_shared, x, out_router, out_shared, out_ids, out_weights, groups, done_counter, 1);
            break;
        case 2:
            qwen4_router_bf16_fused_kernel<2, true, DoGroup, 256><<<kGrid256, 256, 0, stream>>>(
                w_router, w_shared, x, out_router, out_shared, out_ids, out_weights, groups, done_counter, 2);
            break;
        case 3:
            qwen4_router_bf16_fused_kernel<3, true, DoGroup, 256><<<kGrid256, 256, 0, stream>>>(
                w_router, w_shared, x, out_router, out_shared, out_ids, out_weights, groups, done_counter, 3);
            break;
        case 4:
            qwen4_router_bf16_fused_kernel<4, true, DoGroup, 256><<<kGrid256, 256, 0, stream>>>(
                w_router, w_shared, x, out_router, out_shared, out_ids, out_weights, groups, done_counter, 4);
            break;
        case 8:
            qwen4_router_bf16_fused_kernel<8, true, DoGroup, 256><<<kGrid256, 256, 0, stream>>>(
                w_router, w_shared, x, out_router, out_shared, out_ids, out_weights, groups, done_counter, 8);
            break;
        case 12:
            qwen4_router_bf16_fused_kernel<12, true, DoGroup, 512><<<kGrid512, 512, 0, stream>>>(
                w_router, w_shared, x, out_router, out_shared, out_ids, out_weights, groups, done_counter, 12);
            break;
        case 16:
            qwen4_router_bf16_fused_kernel<16, true, DoGroup, 512><<<kGrid512, 512, 0, stream>>>(
                w_router, w_shared, x, out_router, out_shared, out_ids, out_weights, groups, done_counter, 16);
            break;
        default:
            if (n_tokens <= 8) {
                qwen4_router_bf16_fused_kernel<8, false, DoGroup, 256>
                    <<<kGrid256, 256, 0, stream>>>(w_router, w_shared, x, out_router, out_shared, out_ids, out_weights,
                                                   groups, done_counter, n_tokens);
            } else {
                qwen4_router_bf16_fused_kernel<16, false, DoGroup, 512>
                    <<<kGrid512, 512, 0, stream>>>(w_router, w_shared, x, out_router, out_shared, out_ids, out_weights,
                                                   groups, done_counter, n_tokens);
            }
            break;
    }
}

// Retain the highest-scoring token per tail bucket of the previous verified
// distribution. One wave handles a bucket; the final bucket may be short.
__global__ void qwen4_draft_ids(const float * logits, int32_t * ids, int prefix, int vocab) {
    int lane   = threadIdx.x % 32;
    int bucket = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int begin  = prefix + bucket * 32;
    if (begin >= vocab) {
        return;
    }
    int   id = begin + lane;
    float v  = id < vocab ? logits[id] : -INFINITY;
    for (int m = 16; m; m >>= 1) {
        float ov = __shfl_xor(v, m, 32);
        int   oi = __shfl_xor(id, m, 32);
        if (ov > v || (ov == v && oi < id)) {
            v  = ov;
            id = oi;
        }
    }
    if (!lane) {
        ids[bucket] = id;
    }
}

// Keep the same plane, block and wave reduction order for every narrow head.
template <int T>
__device__ __forceinline__ void q6k_score(Matrix w, int row, const int8_t * x_q8, const float * x_d, float (&acc)[T]) {
    const int             lane     = int(threadIdx.x) & 31;
    const int             n_blocks = w.cols >> 8;
    const int             groups   = w.cols >> 5;
    const unsigned char * row_ptr  = static_cast<const unsigned char *>(w.data) + size_t(row) * n_blocks * 210;

    for (int blk = 0; blk < n_blocks; ++blk) {
        const unsigned char * p = row_ptr + size_t(blk) * 210;
        // Each lane owns the same low word for both planes. Adjacent
        // groups of eight lanes share high bits; let the coalescer handle
        // duplicate addresses instead of shuffling across the wave.
        uint32_t              ql, qh;
        uint16_t              dh16;
        std::memcpy(&ql, p + size_t(lane) * 4, 4);
        std::memcpy(&qh, p + 128 + (lane / 16 * 8 + lane % 8) * 4, 4);
        std::memcpy(&dh16, p + 208, 2);
        const float d     = __half2float(__ushort_as_half(dh16));
        float       sd[T] = {};
#pragma unroll
        for (int plane = 0; plane < 2; ++plane) {
            const int      g     = 4 * (lane / 16) + (lane % 16) / 8 + 2 * plane;
            const int      idx   = 2 * g + (lane % 8) / 4;
            const int      sc    = int(int8_t(p[192 + idx]));
            const unsigned v     = ((ql >> (4 * plane)) & 0x0f0f0f0fu) | (((qh >> (2 * (g % 4))) & 0x03030303u) << 4);
            const unsigned pack  = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            const int      start = 4 * (lane % 8);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const size_t   group = size_t(t) * groups + blk * 8 + g;
                const unsigned xv    = *reinterpret_cast<const unsigned *>(x_q8 + group * 32 + start);
                const int      dot   = __builtin_amdgcn_sudot4(true, pack, true, xv, 0, false);
                sd[t] += x_d[group] * float(dot * sc);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] += d * sd[t];
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = q4_wave_sum(acc[t]);
    }
}

// Each recent token is one additional part in the compact MTP reduction.
// Padding must contribute neither a winner nor probability mass.
__global__ void recent_draft_parts(Matrix          w,
                                   const int8_t *  q,
                                   const float *   d,
                                   const int32_t * ids,
                                   float *         scores,
                                   float *         sums) {
    const int  i     = blockIdx.x * 4 + threadIdx.x / 32;
    const int  id    = ids[i];
    const bool valid = id >= 0 && id < w.rows;
    float      score[1]{};
    if (valid) {
        q6k_score(w, id, q, d, score);
    }
    if (threadIdx.x % 32 == 0) {
        scores[i] = valid ? score[0] : -INFINITY;
        sums[i]   = valid ? 1.f : 0.f;
    }
}

template <int T, bool Gather = false, bool Screen = false, bool CheckId = false>
__global__ __launch_bounds__(128) void qwen4_q6k_gemv_kernel(Matrix w,
                                                             const int8_t * __restrict__ x_q8,
                                                             const float * __restrict__ x_d,
                                                             float * __restrict__ out,
                                                             const int32_t * ids    = nullptr,
                                                             int             prefix = 0,
                                                             const uint8_t * open   = nullptr) {
    const int lane = int(threadIdx.x) & 31;
    const int row  = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (row >= w.rows) {
        return;
    }
    if constexpr (Screen) {
        if (!open[row]) {
            if (lane == 0) {
                for (int t = 0; t < T; ++t) {
                    out[t * w.rows + row] = -INFINITY;
                }
            }
            return;
        }
    }
    float     sum[T] = {};
    const int id     = Gather && row >= prefix ? ids[row - prefix] : row;
    if constexpr (CheckId) {
        // DFlash2 can return a vocabulary-size sentinel for a missing
        // candidate. Other gathers may use a reduced output row count.
        if (id < 0 || id >= w.rows) {
            return;
        }
    }
    q6k_score(w, id, x_q8, x_d, sum);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (lane == 0) {
            out[size_t(t) * w.rows + row] = sum[t];
        }
    }
}

// List order varies across waves. Resolve ties by original ID at both stages.
template <int T>
__global__ __launch_bounds__(128) void q6k_greedy_parts(Matrix          w,
                                                        const int8_t *  q,
                                                        const float *   d,
                                                        float *         pv,
                                                        int32_t *       pi,
                                                        const int32_t * list) {
    const int part  = blockIdx.x * 4 + threadIdx.x / 32;
    const int parts = gridDim.x * 4;
    float     best[T];
    int       id[T] = {};
#pragma unroll
    for (int t = 0; t < T; ++t) {
        best[t] = -INFINITY;
    }
    const int count = list[0];
    for (int pos = part; pos < count; pos += parts) {
        const int row    = list[pos + 1];
        float     sum[T] = {};
        q6k_score(w, row, q, d, sum);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (sum[t] > best[t] || (sum[t] == best[t] && row < id[t])) {
                best[t] = sum[t];
                id[t]   = row;
            }
        }
    }
    if (threadIdx.x % 32 == 0) {
        for (int t = 0; t < T; ++t) {
            pv[t * parts + part] = best[t];
            pi[t * parts + part] = id[t];
        }
    }
}

using Q6kU16x4 = uint16_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint64_t q6k_ld8(const unsigned char * p) {
    const Q6kU16x4 v = *reinterpret_cast<const Q6kU16x4 *>(p);
    uint64_t       out;
    std::memcpy(&out, &v, 8);
    return out;
}

__device__ __forceinline__ uint16_t q6k_ld2(const unsigned char * p) {
    return *reinterpret_cast<const uint16_t *>(p);
}

__device__ __forceinline__ uint2 q6k_decode8_i8(uint64_t ql, uint64_t qh, int sh_l, int sh_h) {
    const uint32_t ql0 = uint32_t(ql);
    const uint32_t ql1 = uint32_t(ql >> 32);
    const uint32_t qh0 = uint32_t(qh);
    const uint32_t qh1 = uint32_t(qh >> 32);
    const uint32_t v0  = ((ql0 >> sh_l) & 0x0F0F0F0Fu) | (((qh0 >> sh_h) & 0x03030303u) << 4);
    const uint32_t v1  = ((ql1 >> sh_l) & 0x0F0F0F0Fu) | (((qh1 >> sh_h) & 0x03030303u) << 4);
    uint2          res;
    res.x = ((v0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
    res.y = ((v1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
    return res;
}

struct Q6kHalfRaw {
    uint64_t ql0_0, ql1_0, qhv_0;
    uint64_t ql0_1, ql1_1, qhv_1;
    uint16_t sc2_0, dh_0;
    uint16_t sc2_1, dh_1;
};

__device__ __forceinline__ Q6kHalfRaw
q6k_load_half_pair(const unsigned char * r_ptr0, const unsigned char * r_ptr1, int step, int quad8, int sc_idx0) {
    const int             sb      = step >> 1;
    const int             h       = step & 1;
    const size_t          sb_off  = size_t(sb) * 210;
    const int             ql0_off = (h << 6) + quad8;
    const int             ql1_off = ql0_off + 32;
    const int             qh_off  = 128 + (h << 5) + quad8;
    const int             sc_off  = 192 + (h << 3) + sc_idx0;
    const unsigned char * p0      = r_ptr0 + sb_off;
    const unsigned char * p1      = r_ptr1 + sb_off;
    Q6kHalfRaw            r;
    r.ql0_0 = q6k_ld8(p0 + ql0_off);
    r.ql1_0 = q6k_ld8(p0 + ql1_off);
    r.qhv_0 = q6k_ld8(p0 + qh_off);
    r.sc2_0 = q6k_ld2(p0 + sc_off);
    r.dh_0  = q6k_ld2(p0 + 208);

    r.ql0_1 = q6k_ld8(p1 + ql0_off);
    r.ql1_1 = q6k_ld8(p1 + ql1_off);
    r.qhv_1 = q6k_ld8(p1 + qh_off);
    r.sc2_1 = q6k_ld2(p1 + sc_off);
    r.dh_1  = q6k_ld2(p1 + 208);
    return r;
}

// 2-wave/WG (64 threads, 32 vocab rows/WG, zero split-K) cooperative 4-lane/row LDS-staged
// Q6_K INT8 WMMA wide projection for T >= 5. Double-buffered across half-superblocks (1 barrier/half-SB,
// same integer inputs as narrow GEMV, with a distinct FP32 accumulation order).
// Grid: ((w.rows + 31) / 32, (n_tokens + 15) / 16), Block: 64.
template <bool Wide16 = true, bool Gather = false>
__global__ __launch_bounds__(64) void qwen4_q6k_wmma_kernel(Matrix w,
                                                            const int8_t * __restrict__ x_q8,
                                                            const float * __restrict__ x_d,
                                                            float * __restrict__ out,
                                                            int             n_tokens,
                                                            const int32_t * ids   = nullptr,
                                                            const int32_t * count = nullptr) {
    if constexpr (Gather) {
        if (count) {
            w.rows = *count;
        }
        if (int(blockIdx.x) * 32 >= w.rows) {
            return;
        }
    }
    const int n_blocks = w.cols >> 8;
    if (w.rows <= 0 || n_tokens <= 0 || n_blocks <= 0) {
        return;
    }

    constexpr int                 kRowsPerWG = 32;
    constexpr int                 kAcc       = Wide16 ? 8 : 4;
    alignas(16) __shared__ int8_t lds_b[2][kRowsPerWG][144];
    alignas(16) __shared__ float  lds_sc[2][kRowsPerWG][9];
    alignas(16) __shared__ float  lds_xd[2][16][5];

    const int    tid       = int(threadIdx.x);
    const int    lane      = tid & 31;
    const int    wave      = tid >> 5;
    const int    r_sub     = lane >> 2;
    const int    quad      = lane & 3;
    const int    quad8     = quad << 3;
    const int    sc_idx0   = quad << 1;
    const int    sc_idx1   = sc_idx0 + 1;
    const int    hw        = lane >> 4;
    const int    col       = lane & 15;
    const int    w_row0    = wave << 4;
    const int    w_col     = w_row0 + col;
    const int    n_base    = int(blockIdx.x) * kRowsPerWG + w_row0;
    const int    out_col   = n_base + col;
    const int    t_base    = int(blockIdx.y) * 16;
    const int    t_safe    = (t_base + col < n_tokens) ? (t_base + col) : 0;
    const int    n_steps   = n_blocks << 1;
    const int    groups    = w.cols >> 5;
    const size_t row_bytes = size_t(n_blocks) * 210;

    const int             g_row0 = (n_base + r_sub < w.rows) ? (n_base + r_sub) : (w.rows - 1);
    const int             g_row1 = (n_base + r_sub + 8 < w.rows) ? (n_base + r_sub + 8) : (w.rows - 1);
    const auto *          w_base = static_cast<const unsigned char *>(w.data);
    const unsigned char * r_ptr0 = w_base + size_t(Gather ? ids[g_row0] : g_row0) * row_bytes;
    const unsigned char * r_ptr1 = w_base + size_t(Gather ? ids[g_row1] : g_row1) * row_bytes;
    const int8_t *        x_row  = x_q8 + size_t(t_safe) * w.cols;
    const int             lr0    = w_row0 + r_sub;
    const int             lr1    = lr0 + 8;
    const int             xt     = tid >> 2;
    const int             xg     = tid & 3;

    auto unpack_to_buf = [&](int buf, int step, const Q6kHalfRaw & raw) {
        const int grp0      = step << 2;
        lds_xd[buf][xt][xg] = (t_base + xt < n_tokens) ? x_d[size_t(t_base + xt) * groups + grp0 + xg] : 0.0f;

        const float df_0                                         = __half2float(__ushort_as_half(raw.dh_0));
        lds_sc[buf][lr0][sc_idx0]                                = float(int8_t(raw.sc2_0 & 0xFFu)) * df_0;
        lds_sc[buf][lr0][sc_idx1]                                = float(int8_t(raw.sc2_0 >> 8)) * df_0;
        *reinterpret_cast<uint2 *>(&lds_b[buf][lr0][quad8 + 0])  = q6k_decode8_i8(raw.ql0_0, raw.qhv_0, 0, 0);
        *reinterpret_cast<uint2 *>(&lds_b[buf][lr0][quad8 + 32]) = q6k_decode8_i8(raw.ql1_0, raw.qhv_0, 0, 2);
        *reinterpret_cast<uint2 *>(&lds_b[buf][lr0][quad8 + 64]) = q6k_decode8_i8(raw.ql0_0, raw.qhv_0, 4, 4);
        *reinterpret_cast<uint2 *>(&lds_b[buf][lr0][quad8 + 96]) = q6k_decode8_i8(raw.ql1_0, raw.qhv_0, 4, 6);

        const float df_1                                         = __half2float(__ushort_as_half(raw.dh_1));
        lds_sc[buf][lr1][sc_idx0]                                = float(int8_t(raw.sc2_1 & 0xFFu)) * df_1;
        lds_sc[buf][lr1][sc_idx1]                                = float(int8_t(raw.sc2_1 >> 8)) * df_1;
        *reinterpret_cast<uint2 *>(&lds_b[buf][lr1][quad8 + 0])  = q6k_decode8_i8(raw.ql0_1, raw.qhv_1, 0, 0);
        *reinterpret_cast<uint2 *>(&lds_b[buf][lr1][quad8 + 32]) = q6k_decode8_i8(raw.ql1_1, raw.qhv_1, 0, 2);
        *reinterpret_cast<uint2 *>(&lds_b[buf][lr1][quad8 + 64]) = q6k_decode8_i8(raw.ql0_1, raw.qhv_1, 4, 4);
        *reinterpret_cast<uint2 *>(&lds_b[buf][lr1][quad8 + 96]) = q6k_decode8_i8(raw.ql1_1, raw.qhv_1, 4, 6);
    };

    float acc[kAcc]   = {};
    auto  compute_buf = [&](int buf, int step) {
        const int k_half = step << 7;
#pragma unroll 1
        for (int g2 = 0; g2 < 4; ++g2) {
            const int      k0   = k_half + (g2 << 5);
            const Q4WmmaI4 b0   = *reinterpret_cast<const Q4WmmaI4 *>(&lds_b[buf][w_col][g2 * 32]);
            const Q4WmmaI4 b1   = *reinterpret_cast<const Q4WmmaI4 *>(&lds_b[buf][w_col][g2 * 32 + 16]);
            const Q4WmmaI4 a0   = *reinterpret_cast<const Q4WmmaI4 *>(x_row + k0);
            const Q4WmmaI4 a1   = *reinterpret_cast<const Q4WmmaI4 *>(x_row + k0 + 16);
            const Q4WmmaI8 dot0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, Q4WmmaI8{}, false);
            const Q4WmmaI8 dot1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, Q4WmmaI8{}, false);
            const float    sc0  = lds_sc[buf][w_col][g2 * 2];
            const float    sc1  = lds_sc[buf][w_col][g2 * 2 + 1];
#pragma unroll
            for (int i = 0; i < kAcc; ++i) {
                const float xd  = lds_xd[buf][2 * i + hw][g2];
                const float sum = fmaf(float(dot0[i]), sc0, float(dot1[i]) * sc1);
                acc[i]          = fmaf(xd, sum, acc[i]);
            }
        }
    };

    Q6kHalfRaw cur = q6k_load_half_pair(r_ptr0, r_ptr1, 0, quad8, sc_idx0);
    unpack_to_buf(0, 0, cur);
#pragma unroll 1
    for (int step = 0; step < n_steps - 1; ++step) {
        const int buf      = step & 1;
        const int next_buf = buf ^ 1;
        __syncthreads();
        const Q6kHalfRaw next = q6k_load_half_pair(r_ptr0, r_ptr1, step + 1, quad8, sc_idx0);
        compute_buf(buf, step);
        unpack_to_buf(next_buf, step + 1, next);
    }
    __syncthreads();
    compute_buf((n_steps - 1) & 1, n_steps - 1);

    if (out_col < w.rows) {
#pragma unroll
        for (int i = 0; i < kAcc; ++i) {
            const int tok = t_base + 2 * i + hw;
            if (tok < n_tokens) {
                out[size_t(tok) * w.rows + out_col] = acc[i];
            }
        }
    }
}

inline void dispatch_q6k_wmma(Matrix         w,
                              const int8_t * x_q8,
                              const float *  x_d,
                              float *        out,
                              int            n_tokens,
                              hipStream_t    stream) {
    const dim3 grid((w.rows + 31) / 32, (n_tokens + 15) / 16);
    if (n_tokens <= 8) {
        qwen4_q6k_wmma_kernel<false><<<grid, 64, 0, stream>>>(w, x_q8, x_d, out, n_tokens);
    } else {
        qwen4_q6k_wmma_kernel<true><<<grid, 64, 0, stream>>>(w, x_q8, x_d, out, n_tokens);
    }
}

template <int T, bool Combine>
__device__ __forceinline__ void q4_q8_gemv_row(int    row,
                                               Matrix w,
                                               const int8_t * __restrict__ x_q8,
                                               const float * __restrict__ x_d,
                                               float *       out,
                                               const float * eo      = nullptr,
                                               const float * weights = nullptr,
                                               const float * gate    = nullptr);

// Native GDN and attention output: 2048 complete rows of 128 Q8_0 blocks.
// Each quartet reads the same scale directly, avoiding a masked load and
// broadcast. Keep the 16 dependent FP32 updates in the generic lane order.
template <int T>
__global__ __launch_bounds__(32) void qwen4_output_q8_kernel(const uint8_t * __restrict__ w,
                                                             const int8_t * __restrict__ x,
                                                             const float * __restrict__ d,
                                                             float * out) {
    const int row  = blockIdx.x;
    const int lane = threadIdx.x, sub = lane % 4;
    float     acc[T] = {};
#pragma unroll 1
    for (int j = 0; j < 16; ++j) {
        const int    g     = j * 8 + lane / 4;
        const auto * block = w + (row * 128 + g) * 34;
        uint16_t     h;
        int2         weight;
        std::memcpy(&h, block, 2);
        std::memcpy(&weight, block + 2 + sub * 8, 8);
        const float dw = __half2float(__ushort_as_half(h));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int b = t * 128 + g;
            int2      input;
            std::memcpy(&input, x + b * 32 + sub * 8, 8);
            int dot = __builtin_amdgcn_sudot4(true, weight.x, true, input.x, 0, false);
            dot     = __builtin_amdgcn_sudot4(true, weight.y, true, input.y, dot, false);
            acc[t]  = fmaf(dw * d[b], float(dot), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = qsa_reduce<false>(acc[t]);
        if (!lane) {
            out[t * kDim + row] = sum;
        }
    }
}

// Native GDN and QKV inputs have 64 complete Q8 groups per row. Issue pairs
// of iterations independently; keep each lane's eight FMAs in group order.
template <int T>
__device__ __forceinline__ void q4_q8_input_row(const void * data,
                                                int          row,
                                                int          rows,
                                                const int8_t * __restrict__ x,
                                                const float * __restrict__ d,
                                                float * out) {
    constexpr int groups = kDim / 32;
    const int     lane   = threadIdx.x & 31;
    const int     sub    = lane & 3;
    const auto *  base   = static_cast<const unsigned char *>(data) + row * groups * 34;
    float         acc[T] = {};
#pragma unroll 2
    for (int i = 0; i < groups; i += 8) {
        const int    g   = i + lane / 4;
        const auto * blk = base + g * 34;
        // Let the four lanes load the same scale without masking or shuffling.
        uint16_t     h;
        uint64_t     w;
        std::memcpy(&h, blk, 2);
        std::memcpy(&w, blk + 2 + sub * 8, 8);
        const float dw = __half2float(__ushort_as_half(h));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int idx = t * groups + g;
            uint64_t  v;
            std::memcpy(&v, x + idx * 32 + sub * 8, 8);
            int dot = __builtin_amdgcn_sudot4(true, int(w), true, int(v), 0, false);
            dot     = __builtin_amdgcn_sudot4(true, int(w >> 32), true, int(v >> 32), dot, false);
            acc[t]  = fmaf(dw * d[idx], float(dot), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = q4_wave_sum(acc[t]);
        if (!lane) {
            out[t * rows + row] = sum;
        }
    }
}

// Deferred solo verification: each of the first 64 blocks owns one complete
// Q/K/V head. Keep projections in LDS through the convolution handoff, but
// also publish the raw rows for prefix commit. Gate and beta/alpha need no
// convolution and keep their usual one-wave-per-row traversal.
template <int T>
__global__ __launch_bounds__(512) void qwen4_gdn_verify_q8_kernel(const void * weights,
                                                                  const void * ba,
                                                                  const int8_t * __restrict__ x,
                                                                  const float * __restrict__ d,
                                                                  const float * __restrict__ conv_w,
                                                                  const float * __restrict__ history,
                                                                  float * __restrict__ out,
                                                                  float * __restrict__ aux,
                                                                  float * __restrict__ conv,
                                                                  float eps) {
    constexpr int waves = 16;
    const int     tid = threadIdx.x, lane = tid % 32, wave = tid / 32, head = blockIdx.x;
    if (head >= 64) {
        const int  row  = (head - 64) * waves + 8192 + wave;
        const bool tail = row >= 12288;
        q4_q8_input_row<T>(tail ? ba : weights, tail ? row - 12288 : row, tail ? 64 : 12288, x, d, tail ? aux : out);
        return;
    }
    const auto *     base = static_cast<const unsigned char *>(weights);
    __shared__ float raw[T][128];
    // Each wave covers eight channels. Reuse each activation load twice
    // without extending the live ranges across all eight accumulators.
#pragma unroll 1
    for (int j = 0; j < 128; j += 2 * waves) {
        const int row       = head * 128 + j + wave;
        float     acc[T][2] = {};
#pragma unroll 1
        for (int i = 0; i < 64; i += 8) {
            const int g = i + lane / 4;
            int2      input[T];
            float     scale[T];
#pragma unroll
            for (int t = 0; t < T; t++) {
                const int idx = t * 64 + g;
                std::memcpy(&input[t], x + idx * 32 + 8 * (lane % 4), 8);
                scale[t] = d[idx];
            }
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const auto * block = base + ((row + r * waves) * 64 + g) * 34;
                const float  dw    = q4_half_at(block);
                int2         q;
                std::memcpy(&q, block + 2 + 8 * (lane % 4), 8);
#pragma unroll
                for (int t = 0; t < T; t++) {
                    int dot   = __builtin_amdgcn_sudot4(true, q.x, true, input[t].x, 0, false);
                    dot       = __builtin_amdgcn_sudot4(true, q.y, true, input[t].y, dot, false);
                    acc[t][r] = fmaf(dw * scale[t], float(dot), acc[t][r]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const float v = qsa_reduce<false>(acc[t][r]);
                if (!lane) {
                    raw[t][j + r * waves + wave] = v;
                }
            }
        }
    }
    __syncthreads();
    __shared__ float sm[T][4];
    float            vals[T];
    const int        ch = head * 128 + tid;
    if (tid < 128) {
        float  h0 = history[ch * 3], h1 = history[ch * 3 + 1], h2 = history[ch * 3 + 2];
        float4 w;
        std::memcpy(&w, conv_w + ch * 4, sizeof(w));
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float v       = raw[t][tid];
            out[t * 12288 + ch] = v;
            const float c       = fmaf(w.x, h0, fmaf(w.y, h1, fmaf(w.z, h2, w.w * v)));
            vals[t]             = c / (1.f + expf(-c));
            h0                  = h1;
            h1                  = h2;
            h2                  = v;
            const float ss      = qsa_reduce<false>(vals[t] * vals[t]);
            if (!lane) {
                sm[t][wave] = ss;
            }
        }
    }
    __syncthreads();
    if (tid < 128) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float inv     = rsqrtf(sm[t][0] + sm[t][1] + sm[t][2] + sm[t][3] + eps);
            const float scale   = head < 16 ? inv * (1.f / sqrtf(128.f)) : head < 32 ? inv : 1.f;
            conv[t * 8192 + ch] = vals[t] * scale;
        }
    }
}

// Append K and V to Q's grid. All three consume the same quantized activation.
template <int T>
__global__ __launch_bounds__(128) void qwen4_qkv_gemv_kernel(Matrix         q,
                                                             Matrix         k,
                                                             Matrix         v,
                                                             const int8_t * x,
                                                             const float *  d,
                                                             float *        oq,
                                                             float *        ok,
                                                             float *        ov) {
    const int  row   = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const bool kv    = blockIdx.x >= 8192 / 4;
    const bool value = blockIdx.x >= 8704 / 4;
    q4_q8_input_row<T>(value ? v.data :
                       kv    ? k.data :
                               q.data,
                       row - (value ? 8704 :
                              kv    ? 8192 :
                                      0),
                       kv ? 512 : 8192, x, d,
                       value ? ov :
                       kv    ? ok :
                               oq);
}

template <int T, bool GDN = false, bool Combine = false>
__global__ __launch_bounds__(Combine ? 256 : 128) void qwen4_q8_gemv_kernel(Matrix w,
                                                                            const int8_t * __restrict__ x_q8,
                                                                            const float * __restrict__ x_d,
                                                                            float *       out,
                                                                            Matrix        ba      = {},
                                                                            float *       aux     = nullptr,
                                                                            const float * eo      = nullptr,
                                                                            const float * weights = nullptr,
                                                                            const float * gate    = nullptr) {
    static_assert(!Combine || (!GDN && T >= 2 && T <= 4));
    const int wave = int(threadIdx.x) >> 5;
    int       row  = int(blockIdx.x) * (Combine ? 8 : 4) + wave;
    if constexpr (GDN) {
        const bool tail = blockIdx.x >= 12288 / 4;
        q4_q8_input_row<T>(tail ? ba.data : w.data, tail ? row - 12288 : row, tail ? 64 : 12288, x_q8, x_d,
                           tail ? aux : out);
    } else {
        q4_q8_gemv_row<T, Combine>(row, w, x_q8, x_d, out, eo, weights, gate);
    }
}

template <int T, bool Combine>
__device__ __forceinline__ void q4_q8_gemv_row(int    row,
                                               Matrix w,
                                               const int8_t * __restrict__ x_q8,
                                               const float * __restrict__ x_d,
                                               float *       out,
                                               const float * eo,
                                               const float * weights,
                                               const float * gate) {
    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    if (row >= w.rows) {
        return;
    }
    const int             groups  = Combine ? 16 : w.cols >> 5;
    const int             g_sub   = lane >> 2;  // 0..7
    const int             sub     = lane & 3;   // 0..3
    const unsigned char * row_ptr = static_cast<const unsigned char *>(w.data) + size_t(row) * groups * 34;

    float acc[T] = {};
    for (int g0 = 0; g0 < groups; g0 += 8) {
        const int g = g0 + g_sub;
        if (g < groups) {
            const unsigned char * blk = row_ptr + size_t(g) * 34;
            float dw;
            if constexpr (Combine) {
                dw = q4_half_at(blk);
            } else {
                uint16_t hb = 0;
                if (sub == 0) {
                    std::memcpy(&hb, blk, 2);
                }
                dw = __half2float(__ushort_as_half(uint16_t(__shfl(int(hb), g_sub * 4, 32))));
            }
            uint64_t    qw;
            std::memcpy(&qw, blk + 2 + sub * 8, 8);
            const int w0 = int(qw & 0xFFFFFFFFull);
            const int w1 = int(qw >> 32);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int * xp  = reinterpret_cast<const int *>(x_q8 + (size_t(t) * groups + g) * 32 + sub * 8);
                int         dot = __builtin_amdgcn_sudot4(true, w0, true, xp[0], 0, false);
                dot             = __builtin_amdgcn_sudot4(true, w1, true, xp[1], dot, false);
                acc[t]          = fmaf(dw * x_d[size_t(t) * groups + g], float(dot), acc[t]);
            }
        }
    }
    if constexpr (Combine) {
        // Exactly eight complete rows per CTA. Transpose the wave sums so
        // each token wave reads contiguous routed channels in rank order.
        __shared__ float shared[T][8];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float sum = qsa_reduce<false>(acc[t]);
            if (!lane) {
                shared[t][wave] = sum;
            }
        }
        __syncthreads();
        if (wave < T && lane < 8) {
            const int d   = int(blockIdx.x) * 8 + lane;
            float     sum = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sum = fmaf(eo[(wave * 8 + k) * kDim + d], weights[wave * 8 + k], sum);
            }
            out[wave * kDim + d] = fmaf(shared[wave][lane], 1.f / (1.f + expf(-gate[wave])), sum);
        }
    } else {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float sum = q4_wave_sum(acc[t]);
            if (lane == 0) {
                out[size_t(t) * w.rows + row] = sum;
            }
        }
    }
}

// Bit-exact K-quant dot helper returning per-consumer register accumulators (zero DRAM write).
template <int Type, int Consumers, bool Packed>
__device__ __forceinline__ void q4_kquant_dot_reg(Matrix         w,
                                                  const int8_t * x,
                                                  const float *  scale,
                                                  int            tokens,
                                                  int            expert_id,
                                                  unsigned       mask,
                                                  const int *    slots,
                                                  bool           separate,
                                                  int            row,
                                                  float (&acc)[Consumers]) {
    using F            = m4::device::Format<Type>;
    const int    lane  = int(threadIdx.x) & 31;
    const int    sub   = lane % F::lanes;
    const size_t pitch = size_t(w.cols / F::block) * F::bytes;
    const auto * weights =
        static_cast<const unsigned char *>(w.data) + size_t(expert_id) * w.expert_stride + size_t(row) * pitch;
#pragma unroll
    for (int t = 0; t < Consumers; ++t) {
        acc[t] = 0.0f;
    }
    for (int block = lane / F::lanes; block < w.cols / F::block; block += 32 / F::lanes) {
        const m4::device::Fragment<Type> f(weights + size_t(block) * F::bytes, sub);
        const float                      d             = f.scale(Type == 14 ? 208 : 0);
        const float                      dm            = (Type == 12 || Type == 13) ? f.scale(2) : 0.0f;
        float                            sd[Consumers] = {}, sm[Consumers] = {};
#pragma unroll
        for (int plane = 0; plane < 2; ++plane) {
            const int g         = Type == 14 ? 4 * (sub / 16) + (sub % 16) / 8 + 2 * plane : 2 * (sub / 4) + plane;
            unsigned  packed[2] = {};
            int       sc = 0, mn = 0;
            if constexpr (Type == 14) {
                sc = f.sc(g, sub);
            } else {
                sc = f.sc(g);
                mn = f.mn(g);
            }
#pragma unroll
            for (int j = 0; j < (Type == 14 ? 1 : 2); ++j) {
                if constexpr (Type == 14) {
                    packed[j] = f.packed(g, sub);
                } else {
                    packed[j] = f.packed(g, j);
                }
            }
#pragma unroll
            for (int t = 0; t < Consumers; ++t) {
                if (t < tokens && (mask & (1u << t))) {
                    const int input = Packed ? (separate ? slots[t] : slots[t] / 8) : (separate ? t * 8 + slots[t] : t);
                    const size_t base  = size_t(input) * (w.cols / 32);
                    const size_t group = base + block * (F::block / 32) + g;
                    int          dot = 0, sum = 0;
#pragma unroll
                    for (int j = 0; j < (Type == 14 ? 1 : 2); ++j) {
                        const int      start = Type == 14 ? 4 * (sub % 8) : 4 * (sub % 4) + 16 * j;
                        const unsigned xv    = *reinterpret_cast<const unsigned *>(x + group * 32 + start);
                        dot                  = __builtin_amdgcn_sudot4(Type == 14, packed[j], true, xv, dot, false);
                        if constexpr (Type == 12 || Type == 13) {
                            sum = __builtin_amdgcn_sudot4(false, 0x01010101, true, xv, sum, false);
                        }
                    }
                    const float dx = scale[group];
                    sd[t] += dx * float(dot * sc);
                    if constexpr (Type != 14) {
                        sm[t] += dx * float(sum * mn);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Consumers; ++t) {
            if (t < tokens && (mask & (1u << t))) {
                if constexpr (Type == 14) {
                    acc[t] += d * sd[t];
                } else {
                    acc[t] += d * sd[t] - dm * sm[t];
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Consumers; ++t) {
        if (t < tokens && (mask & (1u << t))) {
            acc[t] = q4_wave_sum(acc[t]);
        }
    }
}

// Interleaved T=1 Gate+Up K-quant dot: loads x_q8/x_d ONCE per superblock and overlaps gate+up VMEM!
template <int Type>
__device__ __forceinline__ void q4_kquant_pair_dot_t1(Matrix         wg,
                                                      Matrix         wu,
                                                      const int8_t * x,
                                                      const float *  scale,
                                                      int            expert_id,
                                                      int            row,
                                                      float &        g_out,
                                                      float &        u_out) {
    using F            = m4::device::Format<Type>;
    const int    lane  = int(threadIdx.x) & 31;
    const int    sub   = lane % F::lanes;
    const size_t pitch = size_t(wg.cols / F::block) * F::bytes;
    const auto * pg =
        static_cast<const unsigned char *>(wg.data) + size_t(expert_id) * wg.expert_stride + size_t(row) * pitch;
    const auto * pu =
        static_cast<const unsigned char *>(wu.data) + size_t(expert_id) * wu.expert_stride + size_t(row) * pitch;
    float ga = 0.0f, ua = 0.0f;
    for (int block = lane / F::lanes; block < wg.cols / F::block; block += 32 / F::lanes) {
        const m4::device::Fragment<Type> fg(pg + size_t(block) * F::bytes, sub);
        const m4::device::Fragment<Type> fu(pu + size_t(block) * F::bytes, sub);
        const float                      dg  = fg.scale(Type == 14 ? 208 : 0);
        const float                      du  = fu.scale(Type == 14 ? 208 : 0);
        const float                      dmg = (Type == 12 || Type == 13) ? fg.scale(2) : 0.0f;
        const float                      dmu = (Type == 12 || Type == 13) ? fu.scale(2) : 0.0f;
        float                            sdg = 0.0f, smg = 0.0f, sdu = 0.0f, smu = 0.0f;
#pragma unroll
        for (int plane = 0; plane < 2; ++plane) {
            const int    g     = Type == 14 ? 4 * (sub / 16) + (sub % 16) / 8 + 2 * plane : 2 * (sub / 4) + plane;
            const size_t group = size_t(block) * (F::block / 32) + g;
            const float  dx    = scale[group];
            int          dotg = 0, dotu = 0, sumx = 0;
#pragma unroll
            for (int j = 0; j < (Type == 14 ? 1 : 2); ++j) {
                const int      start = Type == 14 ? 4 * (sub % 8) : 4 * (sub % 4) + 16 * j;
                const unsigned xv    = *reinterpret_cast<const unsigned *>(x + group * 32 + start);
                const unsigned pkg   = (Type == 14) ? fg.packed(g, sub) : fg.packed(g, j);
                const unsigned pku   = (Type == 14) ? fu.packed(g, sub) : fu.packed(g, j);
                dotg                 = __builtin_amdgcn_sudot4(Type == 14, pkg, true, xv, dotg, false);
                dotu                 = __builtin_amdgcn_sudot4(Type == 14, pku, true, xv, dotu, false);
                if constexpr (Type == 12 || Type == 13) {
                    sumx = __builtin_amdgcn_sudot4(false, 0x01010101, true, xv, sumx, false);
                }
            }
            if constexpr (Type == 14) {
                sdg += dx * float(dotg * fg.sc(g, sub));
                sdu += dx * float(dotu * fu.sc(g, sub));
            } else {
                sdg += dx * float(dotg * fg.sc(g));
                smg += dx * float(sumx * fg.mn(g));
                sdu += dx * float(dotu * fu.sc(g));
                smu += dx * float(sumx * fu.mn(g));
            }
        }
        if constexpr (Type == 14) {
            ga += dg * sdg;
            ua += du * sdu;
        } else {
            ga += dg * sdg - dmg * smg;
            ua += du * sdu - dmu * smu;
        }
    }
    g_out = q4_wave_sum(ga);
    u_out = q4_wave_sum(ua);
}

// One lane's Q8 contribution to a Q4_K/Q5_K plane. Keep the integer sum
// separate: folding the scale into it would move a rounding boundary.
struct alignas(16) RoutedInput {
    unsigned lo, hi;
    int      sum;
    float    scale;
};

template <int Type, int N>
__device__ __forceinline__ void routed_staged_dot(Matrix              w,
                                                  int                 expert,
                                                  int                 row,
                                                  const RoutedInput * inputs,
                                                  float *             acc) {
    using F = m4::device::Format<Type>;
    static_assert(F::lanes == 16 && F::block == 256);
    const int    lane = threadIdx.x & 31;
    const int    sub  = lane & 15;
    const auto * p = static_cast<const unsigned char *>(w.data) + size_t(expert) * w.expert_stride + row * 8 * F::bytes;
#pragma unroll
    for (int t = 0; t < N; ++t) {
        acc[t] = 0;
    }
#pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        const m4::device::Fragment<Type> f(p + (2 * b + lane / 16) * F::bytes, sub);
        float                            sd[N] = {}, sm[N] = {};
#pragma unroll
        for (int plane = 0; plane < 2; ++plane) {
            const int      g  = 2 * (sub / 4) + plane;
            const unsigned lo = f.packed(g, 0), hi = f.packed(g, 1);
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const auto v   = inputs[t * 256 + plane * 128 + b * 32 + lane];
                int        dot = __builtin_amdgcn_sudot4(false, lo, true, v.lo, 0, false);
                dot            = __builtin_amdgcn_sudot4(false, hi, true, v.hi, dot, false);
                sd[t] += v.scale * float(dot * f.sc(g));
                sm[t] += v.scale * float(v.sum * f.mn(g));
            }
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            acc[t] += f.scale(0) * sd[t] - f.scale(2) * sm[t];
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        acc[t] = q4_wave_sum(acc[t]);
    }
}

// Reduce four rows in the original XOR order. At distances 16 and 8
// discard the redundant half of each sum and use those lanes for another
// row. Lanes 0, 8, 16 and 24 end up with rows a, b, c and d respectively.
__device__ __forceinline__ float routed_reduce_four(float a, float b, float c, float d) {
    const int lane     = threadIdx.x & 31;
    auto      half_sum = [=](float x, float y) {
        const float local = lane < 16 ? x : y, remote = lane < 16 ? y : x;
        return local + __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(remote), 0x76543210, 0xfedcba98,
                                                                        false, false));
    };
    const float x = half_sum(a, c), y = half_sum(b, d);
    const float remote = lane & 8 ? x : y;
    float       v =
        (lane & 8 ? y : x) + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(remote), 0x128, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(v), 0x32107654, 0xba98fedc, false, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
    return v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
}

// Fused Routed MoE Gate + Up + SiLU*mul + Q8_1 Quantize (eliminates d_eg, d_eu DRAM & silu launch!).
// Mode 0: solo; Mode 1: ExpertUnion fallback; Mode 2: packed ExpertGroups (T=2..16).
// Grid: dim3(16, max_entries), Block: 256 (8 waves x 4 rows = 32 rows = 1 exact Q8_1 group!).
template <int Type, int Mode, bool Stage = false, bool Stream = false, bool Adjacent = false>
__global__ __launch_bounds__(256) void qwen4_moe_gu_silu_quant_kernel(Matrix w_gate,
                                                                      Matrix w_up,
                                                                      const int8_t * __restrict__ x_q8,
                                                                      const float * __restrict__ x_d,
                                                                      const int32_t * __restrict__ top_ids,
                                                                      const m4::ExpertUnion * __restrict__ u,
                                                                      const ExpertGroups * __restrict__ groups,
                                                                      int8_t * __restrict__ ea_q8,
                                                                      float * __restrict__ ea_d,
                                                                      int n_tokens) {
    const int grp       = int(blockIdx.x);  // 0..15 (32 rows/group of 512)
    const int e_idx     = int(blockIdx.y);
    int       expert_id = 0;
    unsigned  mask      = 0u;
    int       slots[4]  = {};
    int       tok_lim   = 1;

    if constexpr (Mode == 0) {
        if (e_idx >= 8) {
            return;
        }
        expert_id = top_ids[e_idx];
        mask      = 1u;
        slots[0]  = e_idx;
        tok_lim   = 1;
    } else if constexpr (Mode == 1) {
        if (u->error || e_idx >= u->count) {
            return;
        }
        const auto & e = u->entries[e_idx];
        expert_id      = e.id;
        mask           = e.token_mask;
        for (int t = 0; t < 4; ++t) {
            slots[t] = e.slot[t];
        }
        tok_lim = n_tokens;
    } else {
        if (e_idx >= groups->count) {
            return;
        }
        const auto & e = groups->entries[e_idx];
        expert_id      = e.id;
        mask           = e.token_mask;
        for (int t = 0; t < 4; ++t) {
            slots[t] = e.slot[t];
        }
        tok_lim = __popc(mask);
    }

    w_gate.cols = kDim;
    w_gate.rows = 512;
    w_up.cols   = kDim;
    w_up.rows   = 512;

    constexpr int    C      = (Mode == 0) ? 1 : 4;
    constexpr bool   Packed = (Mode == 2);
    __shared__ float sm_val[C][32];

    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int r0   = grp * 32;

    static_assert(!Stage || (Packed && (Type == 12 || Type == 13)));
    static_assert(!Stream || (!Stage && Packed && (Type == 12 || Type == 13)));
    static_assert(!Adjacent || Stream);
    if constexpr (Stage) {
        // Each packed entry has a contiguous prefix of live slots. Transpose
        // into wave order once for all 32 rows and both projections.
        __shared__ RoutedInput inputs[4 * 256];
        const int              i     = threadIdx.x;
        const int              group = 2 * ((i % 128) / 4) + i / 128;
        for (int t = 0; t < tok_lim; ++t) {
            const int    index  = (slots[t] / 8) * 64 + group;
            const auto * x      = reinterpret_cast<const unsigned *>(x_q8) + index * 8 + i % 4;
            int          sum    = __builtin_amdgcn_sudot4(false, 0x01010101, true, x[0], 0, false);
            sum                 = __builtin_amdgcn_sudot4(false, 0x01010101, true, x[4], sum, false);
            inputs[t * 256 + i] = { x[0], x[4], sum, x_d[index] };
        }
        __syncthreads();
        auto project = [&](auto count) {
            constexpr int N = decltype(count)::value;
#pragma unroll 1
            for (int ri = 0; ri < 4; ++ri) {
                const int r = wave + ri * 8;
                float     g[N], u[N];
                routed_staged_dot<Type, N>(w_gate, expert_id, r0 + r, inputs, g);
                routed_staged_dot<Type, N>(w_up, expert_id, r0 + r, inputs, u);
                if (lane == 0) {
#pragma unroll
                    for (int t = 0; t < N; ++t)
                        sm_val[t][r] = (g[t] / (1.0f + expf(-g[t]))) * u[t];
                }
            }
        };
        if (tok_lim == 1) {
            project(std::integral_constant<int, 1>{});
        } else if (tok_lim == 2) {
            project(std::integral_constant<int, 2>{});
        } else if (tok_lim == 3) {
            project(std::integral_constant<int, 3>{});
        } else {
            project(std::integral_constant<int, 4>{});
        }
    } else if constexpr (Stream) {
        // Keep the four weight rows of a verification wave together, including
        // the LDS write that restores row order for the quantizing wave.
        auto row_index = [=](int ri) {
            return Adjacent ? wave * 4 + ri : wave + ri * 8;
        };
        // Adjacent Q5_K trades activation reuse for a smaller register
        // footprint. Keep the same four adjacent rows per wave.
        constexpr bool Single       = Adjacent && Type == 13;
        constexpr int  Rows         = Single ? 1 : 4;
        // Keep the two plane sums separate until the block scale is applied.
        auto           project_rows = [&](auto count, int first) {
            constexpr int N           = decltype(count)::value;
            using F                   = m4::device::Format<Type>;
            const int sub             = lane & 15;
            float     acc[2][Rows][N] = {};
#pragma unroll 1
            for (int b = 0; b < 4; ++b) {
                const int   block = 2 * b + lane / 16;
                RoutedInput inputs[2][N];
#pragma unroll
                for (int plane = 0; plane < 2; ++plane) {
#pragma unroll
                    for (int t = 0; t < N; ++t) {
                        const int    index = (slots[t] / 8) * 64 + block * 8 + 2 * (sub / 4) + plane;
                        const auto * x     = reinterpret_cast<const unsigned *>(x_q8) + index * 8 + sub % 4;
                        int          sum   = __builtin_amdgcn_sudot4(false, 0x01010101, true, x[0], 0, false);
                        sum                = __builtin_amdgcn_sudot4(false, 0x01010101, true, x[4], sum, false);
                        inputs[plane][t]   = { x[0], x[4], sum, x_d[index] };
                    }
                }
#pragma unroll
                for (int proj = 0; proj < 2; ++proj) {
                    const auto & w = proj ? w_up : w_gate;
                    const auto * p = static_cast<const unsigned char *>(w.data) + size_t(expert_id) * w.expert_stride;
#pragma unroll
                    for (int ri = 0; ri < Rows; ++ri) {
                        const int                               row = r0 + row_index(first + ri);
                        const m4::device::KFragment<Type, true> f(p + (row * 8 + block) * F::bytes, sub);
                        float                                   sd[N] = {}, sm[N] = {};
#pragma unroll
                        for (int plane = 0; plane < 2; ++plane) {
                            const int      g  = 2 * (sub / 4) + plane;
                            const unsigned lo = f.packed(g, 0), hi = f.packed(g, 1);
#pragma unroll
                            for (int t = 0; t < N; ++t) {
                                const auto v   = inputs[plane][t];
                                int        dot = __builtin_amdgcn_sudot4(false, lo, true, v.lo, 0, false);
                                dot            = __builtin_amdgcn_sudot4(false, hi, true, v.hi, dot, false);
                                sd[t] += v.scale * float(dot * f.sc(g));
                                sm[t] += v.scale * float(v.sum * f.mn(g));
                            }
                        }
#pragma unroll
                        for (int t = 0; t < N; ++t)
                            acc[proj][ri][t] += f.scale(0) * sd[t] - f.scale(2) * sm[t];
                    }
                }
            }
            if constexpr (Type == 12) {
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    const float g = routed_reduce_four(acc[0][0][t], acc[0][1][t], acc[0][2][t], acc[0][3][t]);
                    const float u = routed_reduce_four(acc[1][0][t], acc[1][1][t], acc[1][2][t], acc[1][3][t]);
                    if (lane % 8 == 0)
                        sm_val[t][row_index(lane / 8)] = (g / (1.0f + expf(-g))) * u;
                }
            } else {
#pragma unroll
                for (int ri = 0; ri < Rows; ++ri) {
#pragma unroll
                    for (int t = 0; t < N; ++t) {
                        const float g = Single ? qsa_reduce<false>(acc[0][ri][t]) : q4_wave_sum(acc[0][ri][t]);
                        const float u = Single ? qsa_reduce<false>(acc[1][ri][t]) : q4_wave_sum(acc[1][ri][t]);
                        if (lane == 0)
                            sm_val[t][row_index(first + ri)] = (g / (1.0f + expf(-g))) * u;
                    }
                }
            }
        };
        auto project = [&](auto count) {
#pragma unroll 1
            for (int first = 0; first < 4; first += Rows)
                project_rows(count, first);
        };
        if (tok_lim == 1) {
            project(std::integral_constant<int, 1>{});
        } else if (tok_lim == 2) {
            project(std::integral_constant<int, 2>{});
        } else if (tok_lim == 3) {
            project(std::integral_constant<int, 3>{});
        } else {
            project(std::integral_constant<int, 4>{});
        }
    } else {
        for (int ri = 0; ri < 4; ++ri) {
            const int r_in = wave * 4 + ri;
            const int row  = r0 + r_in;
            float     g_acc[C], u_acc[C];
            if constexpr (Mode == 0) {
                float gv, uv;
                q4_kquant_pair_dot_t1<Type>(w_gate, w_up, x_q8, x_d, expert_id, row, gv, uv);
                if (lane == 0) {
                    sm_val[0][r_in] = (gv / (1.0f + expf(-gv))) * uv;
                }
            } else {
                const int pop = __popc(mask);
                if (pop == 1) {
                    const int t0    = __ffs(mask) - 1;
                    int       s1[1] = { Packed ? slots[t0] : (t0 * 8 + slots[t0]) };
                    float     g1[1], u1[1];
                    q4_kquant_dot_reg<Type, 1, true>(w_gate, x_q8, x_d, 1, expert_id, 1u, s1, false, row, g1);
                    q4_kquant_dot_reg<Type, 1, true>(w_up, x_q8, x_d, 1, expert_id, 1u, s1, false, row, u1);
                    if (lane == 0) {
                        sm_val[t0][r_in] = (g1[0] / (1.0f + expf(-g1[0]))) * u1[0];
                    }
                } else {
                    q4_kquant_dot_reg<Type, 4, Packed>(w_gate, x_q8, x_d, tok_lim, expert_id, mask, slots, false, row,
                                                       g_acc);
                    q4_kquant_dot_reg<Type, 4, Packed>(w_up, x_q8, x_d, tok_lim, expert_id, mask, slots, false, row,
                                                       u_acc);
                    if (lane == 0) {
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            if (t < tok_lim && (mask & (1u << t))) {
                                sm_val[t][r_in] = (g_acc[t] / (1.0f + expf(-g_acc[t]))) * u_acc[t];
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if (wave < tok_lim && (mask & (1u << wave))) {
        const float v                             = sm_val[wave][lane];
        const float mx                            = q4_wave_max(fabsf(v));
        const float d_q                           = mx / 127.0f;
        const int   out_slot                      = Packed ? slots[wave] : (wave * 8 + slots[wave]);
        ea_q8[size_t(out_slot) * 512 + r0 + lane] = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(v / d_q));
        if (lane == 0) {
            ea_d[size_t(out_slot) * 16 + grp] = __half2float(__float2half_rn(d_q));
        }
    }
}

// Fused T=1 Routed MoE Down (all 8 experts in deterministic rank order) + gated shared expert -> d_block_out!
// Eliminates d_eo DRAM round-trip and qwen4_ffn_combine_decode_kernel at T=1.
// Grid: kDim / 4 = 512, Block: 128 (4 waves = 4 output rows/CTA).
template <int Type>
__global__ __launch_bounds__(128) void qwen4_moe_down_combine_t1_kernel(Matrix w_down,
                                                                        const int8_t * __restrict__ ea_q8,
                                                                        const float * __restrict__ ea_d,
                                                                        const int32_t * __restrict__ top_ids,
                                                                        const float * __restrict__ top_w,
                                                                        const float * __restrict__ sh_out,
                                                                        const float * __restrict__ sh_router,
                                                                        float * __restrict__ out) {
    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row  = int(blockIdx.x) * 4 + wave;
    if (row >= kDim) {
        return;
    }
    w_down.cols = 512;
    w_down.rows = kDim;
    float sum   = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int exp_id = top_ids[k];
        int       s1[1]  = { k };
        float     acc[1];
        q4_kquant_dot_reg<Type, 1, true>(w_down, ea_q8, ea_d, 1, exp_id, 1u, s1, true, row, acc);
        if (lane == 0) {
            sum = fmaf(top_w[k], acc[0], sum);
        }
    }
    if (lane == 0) {
        const float sh_g = 1.0f / (1.0f + expf(-sh_router[0]));
        out[row]         = fmaf(sh_g, sh_out[row], sum);
    }
}

constexpr int kDownStripe = 16;

template <int Type, bool Down>
__global__ __launch_bounds__(128) void grouped_projection(Matrix               w,
                                                          const int8_t *       q,
                                                          const float *        d,
                                                          float *              out,
                                                          const ExpertGroups * groups) {
    constexpr int rows = Down ? 2048 : 512;
    w.rows             = rows;
    w.cols             = Down ? 512 : 2048;
    auto project_row   = [&](const m4::UnionEntry * entry, int row) {
        const int n = __popc(entry->token_mask);
        if (n == 1) {
            m4::device::row_task<Type, false, 1, true>(w, q, d, out, 1, entry, Down, row);
        } else if (n == 2) {
            m4::device::row_task<Type, false, 2, true>(w, q, d, out, 2, entry, Down, row);
        } else {
            m4::device::row_task<Type, false, 4, true>(w, q, d, out, n, entry, Down, row);
        }
    };
    if constexpr (Down && Type != 12) {
        // Keep the same packed consumers across four rows per wave.
        if (int(blockIdx.y) >= groups->count) {
            return;
        }
        const auto entry = groups->entries[blockIdx.y];
        const int  first = int(blockIdx.x) * kDownStripe + int(threadIdx.x) / 32;
#pragma unroll 1
        for (int r = first; r < first + kDownStripe; r += 4) {
            project_row(&entry, r);
        }
    } else {
        for (int task = blockIdx.x * 4 + threadIdx.x / 32; task < groups->count * rows; task += gridDim.x * 4) {
            project_row(&groups->entries[task / rows], task % rows);
        }
    }
}

// Kernel 2: 0-spill float4-coalesced cooperative GDN Recurrence + RMSNorm + SIGMOID(z) gate + Q8_1 quantize!
// One block per value head. The narrow solo grid doubles waves per head to expose more independent columns.
// Supports deferred ring folding in registers + lazy base-state flush,
// eliminating 63-755 MB/pass FP32 snapshots and 524 us rollback copies with 0-ULP exact parity.
template <int Width = 4, int Threads = 512, typename History>
__global__ __launch_bounds__(Threads, 1024 / Threads) void qwen4_gdn_recur_sigmoid_quant_kernel(
    float * __restrict__ conv_out,
    const float * __restrict__ qkv_gate,
    const float * __restrict__ beta_alpha,
    const float * __restrict__ dt_bias,
    const float * __restrict__ decay_a,
    const float * __restrict__ ssm_norm,
    History history,
    float * __restrict__ state_snap,
    int8_t * __restrict__ out_q8,
    float * __restrict__ out_d,
    int        n_tokens,
    bool       update_state,
    float      eps,
    GDNRingRef ring = {}) {
    constexpr bool independent = std::is_same_v<History, GDNHistories>;
    constexpr bool multi_span  = std::is_same_v<History, GDNMultiSpan>;
    constexpr int  MaxT        = independent ? 1 : Width;
    float *        state;
    const float *  r_k   = nullptr;
    const float *  r_v   = nullptr;
    const float *  r_gb  = nullptr;
    int *          r_cnt = nullptr;
    if constexpr (independent) {
        const int r = int(blockIdx.y);
        state       = history.rows[r];
        r_k         = history.ring_k[r];
        r_v         = history.ring_v[r];
        r_gb        = history.ring_gb[r];
        r_cnt       = history.ring_cnt[r];
        conv_out += size_t(r) * 8192;
        qkv_gate += size_t(r) * 12288;
        beta_alpha += size_t(r) * 64;
        out_q8 += size_t(r) * 4096;
        out_d += size_t(r) * 128;
        state_snap   = nullptr;
        n_tokens     = 1;
        update_state = true;
    } else if constexpr (multi_span) {
        const int sp  = int(blockIdx.y);
        const int off = history.row_offset[sp];
        state         = history.gdn_state[sp];
        r_k           = history.ring_k[sp];
        r_v           = history.ring_v[sp];
        r_gb          = history.ring_gb[sp];
        r_cnt         = history.ring_cnt[sp];
        conv_out += size_t(off) * 8192;
        qkv_gate += size_t(off) * 12288;
        beta_alpha += size_t(off) * 64;
        out_q8 += size_t(off) * 4096;
        out_d += size_t(off) * 128;
        state_snap   = nullptr;
        n_tokens     = history.rows[sp];
        update_state = false;
    } else {
        state = history;
        r_k   = ring.ring_k;
        r_v   = ring.ring_v;
        r_gb  = ring.ring_gb;
        r_cnt = ring.ring_cnt;
    }
    __shared__ alignas(16) float q_s[MaxT][128];
    __shared__ alignas(16) float k_s[MaxT][128];
    __shared__ float             v_s[MaxT][128];
    __shared__ float             raw_s[MaxT][128];
    __shared__ float             g_s[MaxT], b_s[MaxT];
    __shared__ float             sm_rms[MaxT][4];

    const int h    = int(blockIdx.x);  // 0..31
    const int kh   = h & 15;           // 0..15
    const int tid  = int(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;  // 0..31 (owns K-dims [lane*4 .. lane*4+3])

    // Assign four waves per token for staging and output. Each wave still
    // reduces its original 32 channels; the state updates stay sequential.
    static_assert(Threads == 512 || Threads == 1024);
    constexpr int Columns = 128 / (Threads / 32);
    const int     channel = tid % 128;
    const int     group   = channel >> 5;
    for (int t = tid / 128; t < n_tokens; t += Threads / 128) {
        const float * row = conv_out + size_t(t) * 8192;
        q_s[t][channel]   = row[kh * 128 + channel];
        k_s[t][channel]   = row[2048 + kh * 128 + channel];
        v_s[t][channel]   = row[4096 + h * 128 + channel];
    }
    if (tid < n_tokens) {
        const float beta_raw  = beta_alpha[size_t(tid) * 64 + h];
        const float alpha_raw = beta_alpha[size_t(tid) * 64 + 32 + h];
        const float a_in      = alpha_raw + dt_bias[h];
        const float sp        = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
        g_s[tid]              = expf(sp * decay_a[h]);
        b_s[tid]              = 1.0f / (1.0f + expf(-beta_raw));
    }
    // All waves must sample the same count before wave 0 can clear it on a flush.
    const int rc = r_cnt ? r_cnt[h] : 0;
    // Stage once per head alongside the speculative inputs. Each replayed
    // row only needs the key, decay and previously verified update.
    __shared__ float4 ring_keys[kGdnRingCap][32];
    __shared__ float  ring_delta[kGdnRingCap][128], ring_decay[kGdnRingCap];
    for (int i = tid; i < rc * 128; i += Threads) {
        ring_delta[i / 128][i % 128] = r_v[(i / 128) * 4096 + h * 128 + i % 128];
    }
    if (wid < rc) {
        ring_keys[wid][lane] = reinterpret_cast<const float4 *>(r_k)[(wid * 16 + kh) * 32 + lane];
    }
    if (tid < rc) {
        ring_decay[tid] = r_gb[tid * 64 + h];
    }
    __syncthreads();

    float4 *  sp_base = reinterpret_cast<float4 *>(state + size_t(h) * 128 * 128);
    const int c0      = wid * Columns;

    // Phase 1: Pure coalesced 128-bit float4 read burst (entire 64 KiB head into registers).
    float4 s[Columns];
#pragma unroll
    for (int ci = 0; ci < Columns; ++ci) {
        s[ci] = sp_base[size_t(c0 + ci) * 32 + lane];
    }

    // Phase 1.5: Fold committed deferred ring entries in registers.
    if (rc > 0) {
#pragma unroll 1
        for (int r = 0; r < rc; ++r) {
            const float4  kv = ring_keys[r][lane];
            const float * rv = ring_delta[r] + c0;
            const float   g  = ring_decay[r];
#pragma unroll
            for (int ci = 0; ci < Columns; ++ci) {
                s[ci].x *= g;
                s[ci].y *= g;
                s[ci].z *= g;
                s[ci].w *= g;
                const float delta = rv[ci];
                s[ci].x           = fmaf(delta, kv.x, s[ci].x);
                s[ci].y           = fmaf(delta, kv.y, s[ci].y);
                s[ci].z           = fmaf(delta, kv.z, s[ci].z);
                s[ci].w           = fmaf(delta, kv.w, s[ci].w);
            }
        }
        // A multi-slot span can commit at most its own width. Reserve
        // space for that many entries, even if the next span is wider.
        const bool flush = multi_span ? rc + n_tokens > kGdnRingCap : rc >= kGdnLazyFlushMin;
        if (!update_state && flush) {
#pragma unroll
            for (int ci = 0; ci < Columns; ++ci) {
                sp_base[size_t(c0 + ci) * 32 + lane] = s[ci];
            }
            if (tid == 0) {
                r_cnt[h] = 0;
            }
        }
    }

    // Phase 2: Pure register compute (zero DRAM reads/writes during recurrence unless snapshotting).
    if constexpr (independent) {
        const float4 kv = reinterpret_cast<const float4 *>(k_s[0])[lane];
        const float4 qv = reinterpret_cast<const float4 *>(q_s[0])[lane];
        const float  g  = g_s[0];
        const float  b  = b_s[0];
#pragma unroll
        for (int ci = 0; ci < Columns; ++ci) {
            const int col = c0 + ci;
            s[ci].x *= g;
            s[ci].y *= g;
            s[ci].z *= g;
            s[ci].w *= g;
            const float sk = gdn_wave_sum(fmaf(s[ci].x, kv.x, fmaf(s[ci].y, kv.y, fmaf(s[ci].z, kv.z, s[ci].w * kv.w))));
            const float delta = b * (v_s[0][col] - sk);
            s[ci].x           = fmaf(delta, kv.x, s[ci].x);
            s[ci].y           = fmaf(delta, kv.y, s[ci].y);
            s[ci].z           = fmaf(delta, kv.z, s[ci].z);
            s[ci].w           = fmaf(delta, kv.w, s[ci].w);
            const float sq = gdn_wave_sum(fmaf(s[ci].x, qv.x, fmaf(s[ci].y, qv.y, fmaf(s[ci].z, qv.z, s[ci].w * qv.w))));
            if (lane == 0) {
                raw_s[0][col] = sq;
            }
        }
    } else {
        for (int t = 0; t < n_tokens; ++t) {
            const float4 kv = reinterpret_cast<const float4 *>(k_s[t])[lane];
            const float4 qv = reinterpret_cast<const float4 *>(q_s[t])[lane];
            const float  g  = g_s[t];
            const float  b  = b_s[t];
#pragma unroll
            for (int ci = 0; ci < Columns; ++ci) {
                const int col = c0 + ci;
                s[ci].x *= g;
                s[ci].y *= g;
                s[ci].z *= g;
                s[ci].w *= g;
                const float sk =
                    gdn_wave_sum(fmaf(s[ci].x, kv.x, fmaf(s[ci].y, kv.y, fmaf(s[ci].z, kv.z, s[ci].w * kv.w))));
                const float delta = b * (v_s[t][col] - sk);
                s[ci].x           = fmaf(delta, kv.x, s[ci].x);
                s[ci].y           = fmaf(delta, kv.y, s[ci].y);
                s[ci].z           = fmaf(delta, kv.z, s[ci].z);
                s[ci].w           = fmaf(delta, kv.w, s[ci].w);
                const float sq =
                    gdn_wave_sum(fmaf(s[ci].x, qv.x, fmaf(s[ci].y, qv.y, fmaf(s[ci].z, qv.z, s[ci].w * qv.w))));
                if (lane == 0) {
                    // Only this wave consumes the column. Reuse its LDS
                    // slot to coalesce delta stores after the barrier.
                    v_s[t][col]   = delta;
                    raw_s[t][col] = sq;
                }
            }
            if (state_snap && t + 1 < n_tokens) {
                float4 * sd =
                    reinterpret_cast<float4 *>(state_snap + size_t(t) * 32 * 128 * 128 + size_t(h) * 128 * 128);
#pragma unroll
                for (int ci = 0; ci < Columns; ++ci) {
                    sd[size_t(c0 + ci) * 32 + lane] = s[ci];
                }
            }
        }
    }

    // Phase 3: Pure coalesced 128-bit float4 write burst.
    if (update_state) {
#pragma unroll
        for (int ci = 0; ci < Columns; ++ci) {
            sp_base[size_t(c0 + ci) * 32 + lane] = s[ci];
        }
        if (r_cnt && rc > 0 && tid == 0) {
            r_cnt[h] = 0;
        }
    }
    __syncthreads();

    for (int t = tid / 128; t < n_tokens; t += Threads / 128) {
        if (!update_state) {
            // V is private to this head. Leave shared Q/K intact. Commit
            // takes only the accepted prefix from the capture buffer.
            conv_out[size_t(t) * 8192 + 4096 + h * 128 + channel] = v_s[t][channel];
        }
        const float sq = raw_s[t][channel];
        const float ss = q4_wave_sum(sq * sq);
        if (lane == 0) {
            sm_rms[t][group] = ss;
        }
    }
    __syncthreads();

    for (int t = tid / 128; t < n_tokens; t += Threads / 128) {
        const float nw  = ssm_norm[channel];
        const float sq  = raw_s[t][channel];
        const float inv = rsqrtf((sm_rms[t][0] + sm_rms[t][1] + sm_rms[t][2] + sm_rms[t][3]) / 128.0f + eps);
        const float zv  = qkv_gate[size_t(t) * 12288 + 8192 + h * 128 + channel];
        const float out = ((sq * inv) * nw) * (1.0f / (1.0f + expf(-zv)));
        const float mx  = q4_wave_max(fabsf(out));
        const float d_q = mx / 127.0f;
        out_q8[size_t(t) * 4096 + h * 128 + channel] = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(out / d_q));
        if (lane == 0) {
            out_d[size_t(t) * 128 + h * 4 + group] = __half2float(__float2half_rn(d_q));
        }
    }
}

// Single-launch fused deferred GDN + PLE commit kernel across all 30 GDN layers and active spans.
// Fast path (rc + committed <= 8): shifts conv_hist + appends (k, delta, g) into the 8-slot deferred ring (~40-120 us).
// Overflow fallback (rc + committed > 8): folds ring + committed tokens directly into gdn_state and resets ring_cnt=0.
// Grid: dim3(4, n_spans * n_gdn_layers + (has_ple ? n_spans : 0)), Block: 256 threads.
struct GdnCommitParams {
    float * gdn_state[kMaxARRows]{};
    float * conv_hist[kMaxARRows]{};
    float * ring_k[kMaxARRows]{};
    float * ring_v[kMaxARRows]{};
    float * ring_gb[kMaxARRows]{};
    int *   ring_cnt[kMaxARRows]{};
    float * ple_hist[kMaxARRows]{};
    int     row_offset[kMaxARRows]{};
    int     committed[kMaxARRows]{};
    int     n_spans      = 0;
    int     n_gdn_layers = kGdnLayers;
    int     cap_rows     = 0;
};

__global__ __launch_bounds__(256, 4) void qwen4_gdn_commit_fused_kernel(GdnCommitParams p,
                                                                        const float * __restrict__ cap_qkv_gate,
                                                                        const float * __restrict__ cap_conv_out,
                                                                        const float * __restrict__ cap_ba,
                                                                        const float * __restrict__ all_dt_bias,
                                                                        const float * __restrict__ all_decay_a,
                                                                        const float * __restrict__ cap_ple_normed) {
    __shared__ float sg_tok[kMaxARRows];
    const int        part        = int(blockIdx.x);   // 0..3
    const int        by          = int(blockIdx.y);
    const int        tid         = int(threadIdx.x);  // 0..255
    const int        total_gdn_y = p.n_spans * p.n_gdn_layers;

    if (by >= total_gdn_y) {
        const int sp = by - total_gdn_y;
        if (sp >= p.n_spans) {
            return;
        }
        const int n  = p.committed[sp];
        float *   ph = p.ple_hist[sp];
        if (n <= 0 || !ph || !cap_ple_normed) {
            return;
        }
        const int roff = p.row_offset[sp];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ch = part * 2048 + j * 256 + tid;
            float     h[9];
            if (n < 9) {
                for (int i = 0; i < 9 - n; ++i) {
                    h[i] = ph[size_t(i + n) * kHCDim + ch];
                }
            }
            const int start = (n > 9) ? (n - 9) : 0;
            const int dst0  = (n > 9) ? 0 : (9 - n);
            for (int t = start; t < n; ++t) {
                h[dst0 + (t - start)] = cap_ple_normed[size_t(roff + t) * kHCDim + ch];
            }
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                ph[size_t(i) * kHCDim + ch] = h[i];
            }
        }
        return;
    }

    const int sp    = by / p.n_gdn_layers;
    const int layer = by % p.n_gdn_layers;
    const int n     = p.committed[sp];
    if (n <= 0) {
        return;
    }
    const int roff = p.row_offset[sp];

    float *       c_hist = p.conv_hist[sp] + size_t(layer) * kConvHistLayerFloats;
    float *       g_st   = p.gdn_state[sp] + size_t(layer) * kGdnStateLayerFloats;
    float *       r_k    = p.ring_k[sp] + size_t(layer) * kRingKLayerFloats;
    float *       r_v    = p.ring_v[sp] + size_t(layer) * kRingVLayerFloats;
    float *       r_gb   = p.ring_gb[sp] + size_t(layer) * kRingGBLayerFloats;
    int *         r_cnt  = p.ring_cnt[sp] + size_t(layer) * 32;
    const float * l_qkv  = cap_qkv_gate + size_t(layer) * p.cap_rows * 12288;
    const float * l_conv = cap_conv_out + size_t(layer) * p.cap_rows * 8192;
    const float * l_ba   = cap_ba + size_t(layer) * p.cap_rows * 64;
    const float * dt_b   = all_dt_bias + size_t(layer) * 32;
    const float * dec_a  = all_decay_a + size_t(layer) * 32;

    // 1. Shift conv_hist [8192, 3] by `n` accepted tokens (exact 0-ULP FP32).
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ch = part * 2048 + j * 256 + tid;
        float     h0, h1, h2;
        if (n == 1) {
            h0 = c_hist[size_t(ch) * 3 + 1];
            h1 = c_hist[size_t(ch) * 3 + 2];
            h2 = l_qkv[size_t(roff) * 12288 + ch];
        } else if (n == 2) {
            h0 = c_hist[size_t(ch) * 3 + 2];
            h1 = l_qkv[size_t(roff) * 12288 + ch];
            h2 = l_qkv[size_t(roff + 1) * 12288 + ch];
        } else {
            h0 = l_qkv[size_t(roff + n - 3) * 12288 + ch];
            h1 = l_qkv[size_t(roff + n - 2) * 12288 + ch];
            h2 = l_qkv[size_t(roff + n - 1) * 12288 + ch];
        }
        c_hist[size_t(ch) * 3 + 0] = h0;
        c_hist[size_t(ch) * 3 + 1] = h1;
        c_hist[size_t(ch) * 3 + 2] = h2;
    }

    // 2. Append to deferred ring if it fits; otherwise fold ring + accepted tokens directly into gdn_state.
    const int rc = r_cnt[part * 8];
    // Wave 0 advances this same counter. Late waves must not append at the new offset.
    __syncthreads();
    if (rc + n <= kGdnRingCap) {
        for (int t = 0; t < n; ++t) {
            const float * src_k                    = l_conv + size_t(roff + t) * 8192 + 2048 + size_t(part) * 512;
            float *       dst_k                    = r_k + size_t(rc + t) * 2048 + size_t(part) * 512;
            reinterpret_cast<float2 *>(dst_k)[tid] = reinterpret_cast<const float2 *>(src_k)[tid];

            const float * src_v                    = l_conv + size_t(roff + t) * 8192 + 4096 + size_t(part) * 1024;
            float *       dst_v                    = r_v + size_t(rc + t) * 4096 + size_t(part) * 1024;
            reinterpret_cast<float4 *>(dst_v)[tid] = reinterpret_cast<const float4 *>(src_v)[tid];
        }
        if (tid < 8) {
            const int   h    = part * 8 + tid;
            const float b_dt = dt_b[h];
            const float d_a  = dec_a[h];
            for (int t = 0; t < n; ++t) {
                const float alpha_raw         = l_ba[size_t(roff + t) * 64 + 32 + h];
                const float a_in              = alpha_raw + b_dt;
                const float sp_v              = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
                r_gb[size_t(rc + t) * 64 + h] = expf(sp_v * d_a);
            }
            r_cnt[h] = rc + n;
        }
        return;
    }

    // Rare overflow flush path (e.g. DFlash2 accepting 5..8 tokens when rc == 4):
    // 256 threads = 8 waves, 4 passes x 32 V-cols per head (float4 s[4] = 16 VGPRs/lane, keeps kernel <=64 VGPRs!).
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    for (int hi = 0; hi < 8; ++hi) {
        const int h       = part * 8 + hi;
        const int kh      = h & 15;
        float4 *  sp_base = reinterpret_cast<float4 *>(g_st + size_t(h) * 128 * 128);
        if (tid < n) {
            const float alpha_raw = l_ba[size_t(roff + tid) * 64 + 32 + h];
            const float a_in      = alpha_raw + dt_b[h];
            const float sp_v      = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
            sg_tok[tid]           = expf(sp_v * dec_a[h]);
        }
        __syncthreads();
        for (int pass = 0; pass < 4; ++pass) {
            const int c0 = pass * 32 + wid * 4;
            float4    s[4];
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                s[ci] = sp_base[size_t(c0 + ci) * 32 + lane];
            }
#pragma unroll 1
            for (int r = 0; r < rc; ++r) {
                const float4  kv = reinterpret_cast<const float4 *>(r_k + (size_t(r) * 16 + kh) * 128)[lane];
                const float * rv = r_v + (size_t(r) * 32 + h) * 128 + c0;
                const float   g  = r_gb[size_t(r) * 64 + h];
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    s[ci].x *= g;
                    s[ci].y *= g;
                    s[ci].z *= g;
                    s[ci].w *= g;
                    const float delta = rv[ci];
                    s[ci].x           = fmaf(delta, kv.x, s[ci].x);
                    s[ci].y           = fmaf(delta, kv.y, s[ci].y);
                    s[ci].z           = fmaf(delta, kv.z, s[ci].z);
                    s[ci].w           = fmaf(delta, kv.w, s[ci].w);
                }
            }
#pragma unroll 1
            for (int t = 0; t < n; ++t) {
                const float * row = l_conv + size_t(roff + t) * 8192;
                const float4  kv  = reinterpret_cast<const float4 *>(row + 2048 + size_t(kh) * 128)[lane];
                const float * rv  = row + 4096 + size_t(h) * 128 + c0;
                const float   g   = sg_tok[t];
#pragma unroll
                for (int ci = 0; ci < 4; ++ci) {
                    s[ci].x *= g;
                    s[ci].y *= g;
                    s[ci].z *= g;
                    s[ci].w *= g;
                    const float delta = rv[ci];
                    s[ci].x           = fmaf(delta, kv.x, s[ci].x);
                    s[ci].y           = fmaf(delta, kv.y, s[ci].y);
                    s[ci].z           = fmaf(delta, kv.z, s[ci].z);
                    s[ci].w           = fmaf(delta, kv.w, s[ci].w);
                }
            }
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                sp_base[size_t(c0 + ci) * 32 + lane] = s[ci];
            }
        }
        __syncthreads();
    }
    if (tid < 8) {
        r_cnt[part * 8 + tid] = 0;
    }
}

// Flush any pending deferred ring entries into gdn_state before prefill_gdn_ordered reads gdn_state directly.
// Grid: dim3(32, n_gdn_layers), Block: 512 threads.
__global__ __launch_bounds__(512) void qwen4_gdn_ring_flush_kernel(float * __restrict__ gdn_state_bank,
                                                                   const float * __restrict__ ring_k_bank,
                                                                   const float * __restrict__ ring_v_bank,
                                                                   const float * __restrict__ ring_gb_bank,
                                                                   int * __restrict__ ring_cnt_bank) {
    const int h     = int(blockIdx.x);
    const int layer = int(blockIdx.y);
    int *     r_cnt = ring_cnt_bank + size_t(layer) * 32;
    const int rc    = r_cnt[h];
    __syncthreads();  // Read the count in every wave before thread 0 resets it.
    if (rc <= 0) {
        return;
    }
    const int     kh   = h & 15;
    const int     tid  = int(threadIdx.x);
    const int     wid  = tid >> 5;
    const int     lane = tid & 31;
    const int     c0   = wid * 8;
    const float * r_k  = ring_k_bank + size_t(layer) * kRingKLayerFloats;
    const float * r_v  = ring_v_bank + size_t(layer) * kRingVLayerFloats;
    const float * r_gb = ring_gb_bank + size_t(layer) * kRingGBLayerFloats;
    float4 *      sp_base =
        reinterpret_cast<float4 *>(gdn_state_bank + size_t(layer) * kGdnStateLayerFloats + size_t(h) * 128 * 128);
    float4 s[8];
#pragma unroll
    for (int ci = 0; ci < 8; ++ci) {
        s[ci] = sp_base[size_t(c0 + ci) * 32 + lane];
    }
    for (int r = 0; r < rc; ++r) {
        const float4  kv = reinterpret_cast<const float4 *>(r_k + (size_t(r) * 16 + kh) * 128)[lane];
        const float * rv = r_v + (size_t(r) * 32 + h) * 128;
        const float   g  = r_gb[size_t(r) * 64 + h];
#pragma unroll
        for (int ci = 0; ci < 8; ++ci) {
            const int col = c0 + ci;
            s[ci].x *= g;
            s[ci].y *= g;
            s[ci].z *= g;
            s[ci].w *= g;
            const float delta = rv[col];
            s[ci].x           = fmaf(delta, kv.x, s[ci].x);
            s[ci].y           = fmaf(delta, kv.y, s[ci].y);
            s[ci].z           = fmaf(delta, kv.z, s[ci].z);
            s[ci].w           = fmaf(delta, kv.w, s[ci].w);
        }
    }
#pragma unroll
    for (int ci = 0; ci < 8; ++ci) {
        sp_base[size_t(c0 + ci) * 32 + lane] = s[ci];
    }
    if (tid == 0) {
        r_cnt[h] = 0;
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

// Each group of eight lanes owns three keys. Reduce the original wave's
// XOR-16 and XOR-8 pairs locally before exchanging within the group.
inline constexpr int kScoreKeys = 3;
inline constexpr int kScoreTile = 128 / 8 * kScoreKeys;

__device__ __forceinline__ void qsa_score_tile(const float *  idx_q,
                                               const __half * k_blk_cache,
                                               float *        scores,
                                               int            t,
                                               int            offset,
                                               int            complete) {
    const int lane = int(threadIdx.x) & 31;
    const int i    = lane % 8;
    const int b    = offset + (int(threadIdx.x) >> 5) * 4 * kScoreKeys + lane / 8;
    if (b >= complete) {
        return;
    }
    float4 q[kIdxHeads][4];
#pragma unroll
    for (int h = 0; h < kIdxHeads; h++) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
            q[h][r] =
                *reinterpret_cast<const float4 *>(idx_q + (size_t(t) * kIdxHeads + h) * kIdxDim + (i + r * 8) * 4);
        }
    }
    float4 k[kScoreKeys][4];
#pragma unroll
    for (int j = 0; j < kScoreKeys; j++) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const __half * p = k_blk_cache + size_t(min(b + j * 4, complete - 1)) * kIdxDim + (i + r * 8) * 4;
            k[j][r]          = { __half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]) };
        }
    }
    float total[kScoreKeys] = {};
#pragma unroll
    for (int j = 0; j < kScoreKeys; j++) {
#pragma unroll
        for (int h = 0; h < kIdxHeads; h++) {
            float d[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const float4 v = q[h][r], u = k[j][r];
                d[r] = fmaf(v.x, u.x, fmaf(v.y, u.y, fmaf(v.z, u.z, v.w * u.w)));
            }
            float x = (d[0] + d[2]) + (d[1] + d[3]);
            x +=
                __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(x), 0x32107654, 0xba98fedc, false, false));
            x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 15, 15, false));
            x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 15, 15, false));
            total[j] += fmaxf(x, 0.f);
        }
    }
#pragma unroll
    for (int j = 0; j < kScoreKeys; j++) {
        if (i == 0 && b + j * 4 < complete) {
            scores[b + j * 4] = total[j];
        }
    }
}

__global__ __launch_bounds__(128) void qsa_score_blocks_kernel(const float * __restrict__ idx_q,
                                                               const __half * __restrict__ k_blk_cache,
                                                               float * __restrict__ scores,
                                                               int base_pos,
                                                               int n_tokens,
                                                               int n_blks) {
    const int t        = int(blockIdx.y);
    const int complete = min(n_blks, (base_pos + t + 1) / kQSARatio);
    if (t < n_tokens && complete > kQSAMaxBlks) {
        qsa_score_tile(idx_q, k_blk_cache, scores + size_t(t) * n_blks, t, int(blockIdx.x) * kScoreTile, complete);
    }
}

// Select top-512 complete blocks per query token via 4-pass 8-bit LDS radix histogram (bit-exact kth key +
// deterministic ascending block-ID tie breaking). Shared by prefill (host base_pos) and graphed decode (*d_base_pos).
template <bool Fuse = false, bool Parallel = false>
__device__ __forceinline__ void qsa_select_topk_impl(const float * __restrict__ scores,
                                                     int32_t * __restrict__ sel_kv,
                                                     int32_t * __restrict__ sel_counts,
                                                     int base_pos,
                                                     int n_tokens,
                                                     int score_stride) {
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

    // Scores are sums of non-negative ReLU dots. Normalize -0.0f to +0.0f so unsigned bits preserve order.
    __shared__ int hist[256];
    __shared__ int counts[8];
    __shared__ int total_selected;
    const float *  sc   = scores + size_t(t) * score_stride;
    const int      tid  = int(threadIdx.x);
    const int      wave = tid >> 5;
    const int      lane = tid & 31;

    uint32_t prefix = 0u, mask = 0u;
    int      remaining = kQSAMaxBlks;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int b = tid; b < complete; b += 256) {
            uint32_t key = __float_as_uint(sc[b]);
            if (key == 0x80000000u) {
                key = 0u;
            }
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();
        if constexpr (Parallel) {
            // Each lane in wave zero owns eight descending bins. Only the
            // lane straddling the requested rank publishes a digit.
            if (wave == 0) {
                const int hi = 255 - 8 * lane;
                int       bins[8], sum = 0;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    bins[i] = hist[hi - i];
                    sum += bins[i];
                }
                int scan = sum;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const int add = __shfl_up(scan, offset);
                    if (lane >= offset) {
                        scan += add;
                    }
                }
                int rank = remaining - (scan - sum);
                if (rank > 0 && rank <= sum) {
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        if (rank > 0 && rank <= bins[i]) {
                            counts[0] = hi - i;
                            counts[1] = rank;
                        }
                        rank -= bins[i];
                    }
                }
            }
        } else if (tid == 0) {
            int acc    = 0;
            int chosen = 0;
            for (int k = 255; k >= 0; --k) {
                const int c = hist[k];
                if (acc + c >= remaining) {
                    chosen = k;
                    break;
                }
                acc += c;
            }
            counts[0] = chosen;
            counts[1] = remaining - acc;
        }
        __syncthreads();
        prefix |= (uint32_t(counts[0]) << shift);
        mask |= (0xFFu << shift);
        remaining = counts[1];
        __syncthreads();
    }
    const uint32_t threshold = prefix;

    // After the final radix digit, remaining is exactly the number of
    // threshold ties needed. Emit both partitions in a single stable scan.
    if constexpr (Fuse) {
        __shared__ int ties[8], tie_base;
        if (!tid) {
            total_selected = 0;
            tie_base       = kQSAMaxBlks - remaining;
        }
        __syncthreads();
        for (int base = 0; base < complete; base += 256) {
            const int      b   = base + tid;
            const uint32_t key = b < complete ? __float_as_uint(sc[b]) & 0x7fffffffu : 0u;
            const unsigned gt  = unsigned(__ballot(b < complete && key > threshold));
            const unsigned eq  = unsigned(__ballot(b < complete && key == threshold));
            if (!lane) {
                counts[wave] = __popc(gt);
                ties[wave]   = __popc(eq);
            }
            __syncthreads();
            if (!tid) {
                for (int w = 0; w < 8; ++w) {
                    const int g = counts[w], e = ties[w];
                    counts[w] = total_selected;
                    ties[w]   = tie_base;
                    total_selected += g;
                    tie_base += e;
                }
            }
            __syncthreads();
            const unsigned before = (1u << lane) - 1;
            const int slot = key > threshold ? counts[wave] + __popc(gt & before) : ties[wave] + __popc(eq & before);
            if (b < complete && key >= threshold && slot < kQSAMaxBlks) {
                for (int j = 0; j < kQSARatio; ++j) {
                    out[slot * kQSARatio + j] = b * kQSARatio + j;
                }
            }
            __syncthreads();
        }
        if (!tid) {
            for (int j = 0; j < tail_len; ++j) {
                out[kQSATopK + j] = complete * kQSARatio + j;
            }
            sel_counts[t] = kQSATopK + tail_len;
        }
        return;
    }

    // Emit in stable block order, then fill ties by ascending block ID.
    if (!tid) {
        total_selected = 0;
    }
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        for (int base = 0; base < complete; base += 256) {
            const int b   = base + tid;
            uint32_t  key = 0u;
            if (b < complete) {
                key = __float_as_uint(sc[b]);
                if (key == 0x80000000u) {
                    key = 0u;
                }
            }
            const bool     take = b < complete && (pass == 0 ? key > threshold : key == threshold);
            const unsigned bmsk = unsigned(__ballot(take));
            if (!lane) {
                counts[wave] = __popc(bmsk);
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
            const int slot = counts[wave] + __popc(bmsk & ((1u << lane) - 1));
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

template <bool Fuse = false, bool Parallel = false>
__global__ __launch_bounds__(256) void qsa_select_topk_kernel(const float * __restrict__ scores,
                                                              int32_t * __restrict__ sel_kv,
                                                              int32_t * __restrict__ sel_counts,
                                                              int base_pos,
                                                              int n_tokens,
                                                              int n_blks) {
    qsa_select_topk_impl<Fuse, Parallel>(scores, sel_kv, sel_counts, base_pos, n_tokens, n_blks);
}

// One workgroup owns the complete score row. A zero stride lets the
// original selector reuse it in LDS, including ascending threshold ties.
inline constexpr int kQsaLocalBlocks = 8448;

__global__ __launch_bounds__(256) void qsa_score_select_kernel(const float * __restrict__ idx_q,
                                                               const __half * __restrict__ k_blk_cache,
                                                               int32_t * __restrict__ sel_kv,
                                                               int32_t * __restrict__ sel_counts,
                                                               int base_pos,
                                                               int n_tokens) {
    extern __shared__ float local_scores[];
    const int               t        = int(blockIdx.x);
    const int               complete = (base_pos + t + 1) / kQSARatio;
    if (complete > kQSAMaxBlks) {
        for (int offset = 0; offset < complete; offset += 2 * kScoreTile) {
            qsa_score_tile(idx_q, k_blk_cache, local_scores, t, offset, complete);
        }
        __syncthreads();
    }
    qsa_select_topk_impl<true, true>(local_scores, sel_kv, sel_counts, base_pos, n_tokens, 0);
}

// Device-parameterized QSA kernels for HIP Graph capture above 2,051 tokens (T=1..4 sequential decode).
// Pool each block completed in this verification span (up to two for DFlash2).
__device__ __forceinline__ void qsa_pool_norm_rope_dev(const __half * __restrict__ idx_k_cache,
                                                       const float * __restrict__ k_norm,
                                                       __half * __restrict__ k_blk_cache,
                                                       const int * __restrict__ d_base_pos,
                                                       int   n_tokens,
                                                       float freq_base,
                                                       float eps) {
    __shared__ float sm[4], vec[128];
    const int        base_pos  = *d_base_pos;
    const int        first_blk = base_pos / kQSARatio;
    const int        end_blk   = (base_pos + n_tokens) / kQSARatio;
    const int        b         = first_blk + int(blockIdx.y);
    if (b >= end_blk) {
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
        const int   pair  = (d < 32) ? d : (d - 32);
        const float theta = float(p0) * powf(freq_base, -float(2 * pair) / 64.0f);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = vec[pair], x1 = vec[pair + 32];
        out = (d < 32) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    k_blk_cache[size_t(b) * kIdxDim + d] = __float2half_rn(out);
}

// The extra CTA column pools completed blocks independently of the query heads.
// Replay after rollback recomputes the first affected block from the device position.
__global__ __launch_bounds__(128) void qsa_prepare_indexer_dev_kernel(float * __restrict__ idx_q,
                                                                      const float * __restrict__ q_norm,
                                                                      const int * __restrict__ d_base_pos,
                                                                      int   n_tokens,
                                                                      float freq_base,
                                                                      float eps,
                                                                      const __half * __restrict__ cache,
                                                                      const float * __restrict__ k_norm,
                                                                      __half * __restrict__ pooled) {
    if (blockIdx.x == kIdxHeads) {
        qsa_pool_norm_rope_dev(cache, k_norm, pooled, d_base_pos, n_tokens, freq_base, eps);
        return;
    }
    __shared__ float sm[4], vec[128];
    const int        h = int(blockIdx.x);
    const int        t = int(blockIdx.y);
    if (t >= n_tokens) {
        return;
    }
    const int   base_pos = *d_base_pos;
    const int   d        = int(threadIdx.x);
    const int   wave     = d >> 5;
    const int   lane     = d & 31;
    float *     qp       = idx_q + (size_t(t) * kIdxHeads + h) * kIdxDim;
    const float v        = qp[d];
    float       ss       = q4_wave_sum(v * v);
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

// A fixed grid covers 9,216 blocks in one pass and strides at longer replay positions.
__global__ __launch_bounds__(128) void qsa_score_blocks_dev_kernel(const float * __restrict__ idx_q,
                                                                   const __half * __restrict__ k_blk_cache,
                                                                   float * __restrict__ scores,
                                                                   const int * __restrict__ d_base_pos,
                                                                   int n_tokens,
                                                                   int score_stride) {
    const int t = int(blockIdx.y);
    if (t >= n_tokens) {
        return;
    }
    const int base_pos      = *d_base_pos;
    const int complete_blks = (base_pos + n_tokens) / kQSARatio;
    const int complete      = (base_pos + t + 1) / kQSARatio;
    float *   row           = scores + size_t(t) * score_stride;
    for (int offset = int(blockIdx.x) * kScoreTile; offset < complete; offset += int(gridDim.x) * kScoreTile) {
        qsa_score_tile(idx_q, k_blk_cache, row, t, offset, complete);
    }
    // Keep the masked suffix explicit when a later row completes another block.
    if (blockIdx.x == 0) {
        for (int b = complete + int(threadIdx.x); b < complete_blks; b += int(blockDim.x)) {
            row[b] = -INFINITY;
        }
    }
}

// Each wave owns a contiguous range of blocks. Keep keys in registers across
// radix passes for the common case. Longer rows stream the same partition.
inline constexpr int kQsaSelectThreads = 1024;
inline constexpr int kQsaKeysPerThread = 9;

template <bool Cache>
__device__ __forceinline__ void qsa_select_registers(const float * scores, int32_t * out, int32_t * count, int length) {
    const int           complete = length / kQSARatio;
    const int           tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int           R = Cache ? kQsaKeysPerThread : (complete + kQsaSelectThreads - 1) / kQsaSelectThreads;
    __shared__ int      hist[256];
    __shared__ unsigned counts[32];
    unsigned            keys[kQsaKeysPerThread];
    auto                read_key = [&](int r) {
        const int b = (wave * R + r) * 32 + lane;
        // Scores are nonnegative. Clear the sign of zero and reserve all ones for padding.
        return b < complete ? __float_as_uint(scores[b]) & 0x7fffffffu : 0xffffffffu;
    };
    if constexpr (Cache) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            keys[r] = read_key(r);
        }
    }
    unsigned prefix = 0, mask = 0;
    int      remaining = kQSAMaxBlks;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) {
            hist[tid] = 0;
        }
        __syncthreads();
        for (int r = 0; r < R; r++) {
            const unsigned key = Cache ? keys[r] : read_key(r);
            if (key != 0xffffffffu && (key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        if (wave == 0) {
            const int hi = 255 - 8 * lane;
            int       bins[8], sum = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                bins[i] = hist[hi - i];
                sum += bins[i];
            }
            int scan = sum;
#pragma unroll
            for (int offset = 1; offset < 32; offset *= 2) {
                const int add = __shfl_up(scan, offset);
                if (lane >= offset) {
                    scan += add;
                }
            }
            int rank = remaining - (scan - sum);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                if (rank > 0 && rank <= bins[i]) {
                    counts[0] = hi - i;
                    counts[1] = rank;
                }
                rank -= bins[i];
            }
        }
        __syncthreads();
        prefix |= counts[0] << shift;
        mask |= 0xffu << shift;
        remaining = counts[1];
        __syncthreads();
    }
    // Pack wave counts only: a wave covers at most 2048 keys at the context limit.
    // Accumulate ties separately because all 65536 scores can tie.
    unsigned partial = 0;
    for (int r = 0; r < R; r++) {
        const unsigned key = Cache ? keys[r] : read_key(r);
        const unsigned gt = __ballot(key > prefix && key != 0xffffffffu), eq = __ballot(key == prefix);
        partial += __popc(gt) + (__popc(eq) << 16);
    }
    if (!lane) {
        counts[wave] = partial;
    }
    __syncthreads();
    unsigned winners = 0, ties = kQSAMaxBlks - remaining;
#pragma unroll
    for (int w = 0; w < 31; w++) {
        if (w < wave) {
            winners += counts[w] & 65535;
            ties += counts[w] >> 16;
        }
    }
    const unsigned before = (1u << lane) - 1;
    for (int r = 0; r < R; r++) {
        const unsigned key = Cache ? keys[r] : read_key(r);
        const unsigned gt = __ballot(key > prefix && key != 0xffffffffu), eq = __ballot(key == prefix);
        const unsigned slot = key > prefix ? winners + __popc(gt & before) : ties + __popc(eq & before);
        if (key >= prefix && key != 0xffffffffu && slot < kQSAMaxBlks) {
            const int b                               = (wave * R + r) * 32 + lane;
            *reinterpret_cast<int4 *>(out + 4 * slot) = make_int4(4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3);
        }
        winners += __popc(gt);
        ties += __popc(eq);
    }
    if (!tid) {
        const int tail = length % kQSARatio;
        for (int j = 0; j < tail; j++) {
            out[kQSATopK + j] = complete * kQSARatio + j;
        }
        *count = kQSATopK + tail;
    }
}

__global__ __launch_bounds__(kQsaSelectThreads) void qsa_select_topk_dev_kernel(const float * __restrict__ scores,
                                                                                int32_t * __restrict__ sel_kv,
                                                                                int32_t * __restrict__ sel_counts,
                                                                                const int * __restrict__ d_base_pos,
                                                                                int n_tokens,
                                                                                int score_stride) {
    const int t = blockIdx.x;
    if (t >= n_tokens) {
        return;
    }
    const int     length = *d_base_pos + t + 1;
    auto *        out    = sel_kv + size_t(t) * (kQSATopK + kQSARatio);
    const float * row    = scores + size_t(t) * score_stride;
    if (length / kQSARatio <= kQSAMaxBlks) {
        for (int i = threadIdx.x; i < length; i += kQsaSelectThreads) {
            out[i] = i;
        }
        if (!threadIdx.x) {
            sel_counts[t] = length;
        }
    } else if (length / kQSARatio <= kQsaSelectThreads * kQsaKeysPerThread) {
        qsa_select_registers<true>(row, out, sel_counts + t, length);
    } else {
        qsa_select_registers<false>(row, out, sel_counts + t, length);
    }
}

// Device-parameterized Q/K RMSNorm + IMRoPE + KV store (skips gate copy; split-KV reduce reads qgate directly).
__global__ __launch_bounds__(256) void qwen4_attn_prep_kv_dev_kernel(const float * __restrict__ q_full,
                                                                     const float * __restrict__ k_raw,
                                                                     const float * __restrict__ v_raw,
                                                                     const float * __restrict__ q_norm,
                                                                     const float * __restrict__ k_norm,
                                                                     float * __restrict__ q_out,
                                                                     void * __restrict__ kc,
                                                                     void * __restrict__ vc,
                                                                     const int * __restrict__ d_base_pos,
                                                                     int   capacity,
                                                                     int   n_tokens,
                                                                     bool  kv_q8,
                                                                     float freq_base,
                                                                     float eps) {
    __shared__ float sm[8], vec[256];
    const int        blk = int(blockIdx.x);
    const int        t   = int(blockIdx.y);
    if (t >= n_tokens) {
        return;
    }
    const int d    = int(threadIdx.x);
    const int wave = d >> 5;
    const int lane = d & 31;
    const int pos  = *d_base_pos + t;

    if (blk < 16) {
        const float * qp = q_full + size_t(t) * 8192 + size_t(blk * 2) * 256;
        const float   v  = qp[d];
        float         ss = q4_wave_sum(v * v);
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

// Split-KV QSA Sparse GQA Pass 1: fills all 40 CUs even at T=1!
// Each wave stages one KV token for all eight heads in the CTA.
// Grid: dim3(num_splits, 2, T), Block: 256 (8 waves = 8 GQA Q heads per KV head).
__global__ __launch_bounds__(256) void qsa_sparse_splitkv_pass1_dev(const float * __restrict__ q_all,
                                                                    const __half * __restrict__ kc,
                                                                    const __half * __restrict__ vc,
                                                                    const int32_t * __restrict__ sel_kv,
                                                                    const int32_t * __restrict__ sel_counts,
                                                                    float * __restrict__ partials,
                                                                    int  capacity,
                                                                    int  n_tokens,
                                                                    int  num_splits,
                                                                    bool kv_q8) {
    constexpr int     BT = 8;
    __shared__ __half ks[BT][256];
    __shared__ __half vs[BT][256];

    const int split = int(blockIdx.x);
    const int kvh   = int(blockIdx.y);
    const int t     = int(blockIdx.z);
    if (t >= n_tokens) {
        return;
    }
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int qh   = kvh * 8 + wave;

    const int32_t * idxs  = sel_kv + size_t(t) * (kQSATopK + kQSARatio);
    const int       count = sel_counts[t];
    const int       chunk = (count + num_splits - 1) / num_splits;
    const int       s_beg = split * chunk;
    const int       s_end = min(count, s_beg + chunk);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float o[8]  = {};

    if (s_beg < s_end) {
        const float4 * qp = reinterpret_cast<const float4 *>(q_all + (size_t(t) * 16 + qh) * 256 + lane * 8);
        const float4   q0 = qp[0], q1 = qp[1];
        float          q[8] = { q0.x * 0.0625f, q0.y * 0.0625f, q0.z * 0.0625f, q0.w * 0.0625f,
                                q1.x * 0.0625f, q1.y * 0.0625f, q1.z * 0.0625f, q1.w * 0.0625f };

        const __half *        kh_f16 = kc + size_t(kvh) * capacity * 256;
        const __half *        vh_f16 = vc + size_t(kvh) * capacity * 256;
        const unsigned char * kh_q8  = reinterpret_cast<const unsigned char *>(kc) + size_t(kvh) * capacity * 272;
        const unsigned char * vh_q8  = reinterpret_cast<const unsigned char *>(vc) + size_t(kvh) * capacity * 272;

        for (int base = s_beg; base < s_end; base += BT) {
            const int lim = min(BT, s_end - base);
            if (!kv_q8) {
                for (int idx = tid; idx < lim * 32; idx += 256) {
                    const int j   = idx >> 5;
                    const int d8  = (idx & 31) << 3;
                    const int pos = idxs[base + j];
                    *reinterpret_cast<uint4 *>(&ks[j][d8]) =
                        *reinterpret_cast<const uint4 *>(kh_f16 + size_t(pos) * 256 + d8);
                    *reinterpret_cast<uint4 *>(&vs[j][d8]) =
                        *reinterpret_cast<const uint4 *>(vh_f16 + size_t(pos) * 256 + d8);
                }
            } else {
                for (int j = 0; j < lim; ++j) {
                    const int             pos = idxs[base + j];
                    const unsigned char * kp  = kh_q8 + size_t(pos) * 272 + wave * 34;
                    const unsigned char * vp  = vh_q8 + size_t(pos) * 272 + wave * 34;
                    ks[j][tid]                = __float2half_rn(q4_half_at(kp) * float(int8_t(kp[2 + lane])));
                    vs[j][tid]                = __float2half_rn(q4_half_at(vp) * float(int8_t(vp[2 + lane])));
                }
            }
            __syncthreads();
            // All lanes get the same score from the XOR tree. Lane j keeps token j's
            // two exponents, so one pair of vector expf calls covers the tile.
            float log_alpha = 0.f, log_beta = 0.f;
#pragma unroll 2
            for (int j = 0; j < lim; ++j) {
                const __half2 * kp = reinterpret_cast<const __half2 *>(&ks[j][lane * 8]);
                const float2    k0 = __half22float2(kp[0]), k1 = __half22float2(kp[1]), k2 = __half22float2(kp[2]),
                             k3 = __half22float2(kp[3]);
                float dot       = fmaf(
                    q[0], k0.x,
                    fmaf(q[1], k0.y,
                               fmaf(q[2], k1.x,
                                    fmaf(q[3], k1.y, fmaf(q[4], k2.x, fmaf(q[5], k2.y, fmaf(q[6], k3.x, q[7] * k3.y)))))));
                const float score = qsa_reduce<false>(dot);
                const float m_new = fmaxf(m_run, score);
                if (lane == j) {
                    log_alpha = m_run - m_new;
                    log_beta  = score - m_new;
                }
                m_run = m_new;
            }
            const float a = expf(log_alpha), b = expf(log_beta);
            // Replay the original denominator and output recurrences in token order.
#pragma unroll 2
            for (int j = 0; j < lim; ++j) {
                const float     alpha = __shfl(a, j), beta = __shfl(b, j);
                const __half2 * vp = reinterpret_cast<const __half2 *>(&vs[j][lane * 8]);
                const float2    v0 = __half22float2(vp[0]), v1 = __half22float2(vp[1]), v2 = __half22float2(vp[2]),
                             v3   = __half22float2(vp[3]);
                o[0]              = fmaf(o[0], alpha, beta * v0.x);
                o[1]              = fmaf(o[1], alpha, beta * v0.y);
                o[2]              = fmaf(o[2], alpha, beta * v1.x);
                o[3]              = fmaf(o[3], alpha, beta * v1.y);
                o[4]              = fmaf(o[4], alpha, beta * v2.x);
                o[5]              = fmaf(o[5], alpha, beta * v2.y);
                o[6]              = fmaf(o[6], alpha, beta * v3.x);
                o[7]              = fmaf(o[7], alpha, beta * v3.y);
                l_run             = fmaf(l_run, alpha, beta);
            }
            __syncthreads();
        }
    }

    float * dst = partials + ((size_t(split) * n_tokens + t) * 16 + qh) * 258;
    if (lane == 0) {
        dst[0] = m_run;
        dst[1] = l_run;
    }
    float4 * od = reinterpret_cast<float4 *>(dst + 2 + lane * 8);
    od[0]       = make_float4(o[0], o[1], o[2], o[3]);
    od[1]       = make_float4(o[4], o[5], o[6], o[7]);
}

// Split-KV QSA Sparse GQA Pass 2: reduce splits + sigmoid(gate) + Q8_1 quantize (zero intermediate DRAM!).
// Grid: dim3(16, T), Block: 256.
__global__ __launch_bounds__(256) void qsa_sparse_splitkv_reduce_quant(const float * __restrict__ partials,
                                                                       const float * __restrict__ qgate,
                                                                       int8_t * __restrict__ out_q8,
                                                                       float * __restrict__ out_d,
                                                                       int n_tokens) {
    const int h    = int(blockIdx.x);
    const int t    = int(blockIdx.y);
    const int dim  = int(threadIdx.x);
    const int lane = dim & 31;
    const int wid  = dim >> 5;
    // Load the metadata once per wave while every lane fetches its outputs.
    static_assert(kQsaSplits <= 32);
    const int     stride = n_tokens * 16 * 258;
    const float * src    = partials + (t * 16 + h) * 258;
    float2        md     = make_float2(-INFINITY, 0.f);
    if (lane < kQsaSplits) {
        md = *reinterpret_cast<const float2 *>(src + lane * stride);
    }
    float values[kQsaSplits];
#pragma unroll
    for (int s = 0; s < kQsaSplits; ++s) {
        values[s] = src[s * stride + 2 + dim];
    }
    __builtin_amdgcn_sched_barrier(0);
    float m = -INFINITY;
#pragma unroll
    for (int s = 0; s < kQsaSplits; ++s) {
        m = fmaxf(m, __shfl(md.x, s));
    }
    const float weight = md.y > 0.f ? expf(md.x - m) : 0.f;
    float       d_tot = 0.0f, o_tot = 0.0f;
#pragma unroll
    for (int s = 0; s < kQsaSplits; ++s) {
        const float ds = __shfl(md.y, s);
        const float w  = __shfl(weight, s);
        if (ds > 0.0f) {
            d_tot += ds * w;
            o_tot = fmaf(values[s], w, o_tot);
        }
    }
    const float g                            = qgate[size_t(t) * 8192 + (2 * h + 1) * 256 + dim];
    const float y                            = (d_tot > 0.0f ? (o_tot / d_tot) : 0.0f) * (1.0f / (1.0f + expf(-g)));
    const float mx                           = q4_wave_max(fabsf(y));
    const float sc                           = mx / 127.0f;
    out_q8[size_t(t) * 4096 + h * 256 + dim] = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(y / sc));
    if (lane == 0) {
        out_d[size_t(t) * 128 + h * 8 + wid] = __half2float(__float2half_rn(sc));
    }
}

// Build per-16-query-token union of selected QSA blocks (4 tokens/block) and 16-bit per-query masks.
// Output buffers occupy d_attn_work: union_blks [n_groups, max_blks], union_masks [n_groups, max_blks], union_cnt [n_groups].
// Grid: n_groups, Block: 256.
template <bool Local = false>
__global__ __launch_bounds__(256) void qsa_group_union_kernel(const int32_t * __restrict__ sel_kv,
                                                              const int32_t * __restrict__ sel_counts,
                                                              int32_t * __restrict__ union_blks,
                                                              uint32_t * __restrict__ union_masks,
                                                              int32_t * __restrict__ union_cnt,
                                                              int n_tokens,
                                                              int max_blks) {
    const int g     = int(blockIdx.x);
    const int q0    = g * 16;
    const int q_cnt = min(16, n_tokens - q0);
    if (q_cnt <= 0) {
        return;
    }
    const int  tid    = int(threadIdx.x);
    const int  wave   = tid >> 5;
    const int  lane   = tid & 31;
    uint32_t * g_mask = union_masks + size_t(g) * max_blks;
    int32_t *  g_blks = union_blks + size_t(g) * max_blks;

    // Two 16-query masks per LDS word. Keep global scratch for very long contexts.
    extern __shared__ uint32_t local_masks[];
    const int                  words = Local ? (max_blks + 1) / 2 : max_blks;
    for (int b = tid; b < words; b += 256) {
        if constexpr (Local) {
            local_masks[b] = 0u;
        } else {
            g_mask[b] = 0u;
        }
    }
    __syncthreads();

    for (int q = 0; q < q_cnt; ++q) {
        const int32_t * idxs   = sel_kv + size_t(q0 + q) * (kQSATopK + kQSARatio);
        const int       cnt    = sel_counts[q0 + q];
        const int       n_step = (cnt + kQSARatio - 1) / kQSARatio;
        const uint32_t  bit    = 1u << q;
        for (int j = tid; j < n_step; j += 256) {
            const int idx = min(j * kQSARatio, cnt - 1);
            const int b   = idxs[idx] >> 2;
            if (b >= 0 && b < max_blks) {
                if constexpr (Local) {
                    atomicOr(&local_masks[b >> 1], bit << ((b & 1) * 16));
                } else {
                    atomicOr(&g_mask[b], bit);
                }
            }
        }
    }
    __syncthreads();

    __shared__ int counts[8];
    __shared__ int total;
    if (tid == 0) {
        total = 0;
    }
    __syncthreads();

    // Compact non-zero masks in ascending block order; g_mask[slot] <= g_mask[b] since slot <= b.
    for (int base = 0; base < max_blks; base += 256) {
        const int      b = base + tid;
        const uint32_t m = b >= max_blks ? 0u : Local ? (local_masks[b >> 1] >> ((b & 1) * 16)) & 0xffffu : g_mask[b];
        const bool     take = (m != 0u);
        const unsigned bmsk = unsigned(__ballot(take));
        if (lane == 0) {
            counts[wave] = __popc(bmsk);
        }
        __syncthreads();
        if (tid == 0) {
            for (int w = 0; w < 8; ++w) {
                const int off = total;
                total += counts[w];
                counts[w] = off;
            }
        }
        __syncthreads();
        const int slot = counts[wave] + __popc(bmsk & ((1u << lane) - 1));
        if (take) {
            g_blks[slot] = b;
            g_mask[slot] = m;
        }
        __syncthreads();
    }
    if (tid == 0) {
        union_cnt[g] = total;
    }
}

// Keep the same XOR 16,8,4,2,1 reduction tree as q4_wave_{max,sum}.
// DPP and permlane avoid moving every partial through the LDS permute path.
template <bool Max> __device__ __forceinline__ float qsa_reduce(float x) {
    auto merge = [](float a, int b) __attribute__((always_inline)) {
        float y = __int_as_float(b);
        return Max ? fmaxf(a, y) : a + y;
    };
    x = merge(x, __builtin_amdgcn_permlanex16(0, __float_as_int(x), 0x76543210, 0xfedcba98, false, false));
    x = merge(x, __builtin_amdgcn_mov_dpp(__float_as_int(x), 0x128, 15, 15, false));
    x = merge(x, __builtin_amdgcn_permlane16(0, __float_as_int(x), 0x32107654, 0xba98fedc, false, false));
    x = merge(x, __builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 15, 15, false));
    return merge(x, __builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 15, 15, false));
}

__global__ __launch_bounds__(512) void qsa_shared_kv_prefill(const _Float16 * __restrict__ q_all,
                                                             const float * __restrict__ qgate,
                                                             const void * __restrict__ kc,
                                                             const void * __restrict__ vc,
                                                             const int32_t * __restrict__ union_blks,
                                                             const uint32_t * __restrict__ union_masks,
                                                             const int32_t * __restrict__ union_cnt,
                                                             uint16_t * __restrict__ out_bf16,
                                                             int base_pos,
                                                             int capacity,
                                                             int n_tokens,
                                                             int max_blks) {
    using H16 = _Float16 __attribute__((ext_vector_type(16)));
    using F8  = float __attribute__((ext_vector_type(8)));
    auto load = [](const _Float16 * p) __attribute__((always_inline))->H16 {
        H16 v;
        *reinterpret_cast<uint4 *>(&v)       = *reinterpret_cast<const uint4 *>(p);
        *(reinterpret_cast<uint4 *>(&v) + 1) = *(reinterpret_cast<const uint4 *>(p) + 1);
        return v;
    };

    // Each wave pair owns two consecutive queries across all eight heads
    // of a KV head. Keep the original 16-query union and tile boundaries.
    __shared__ union {
        _Float16 k[32][264];
        _Float16 vt[32][328];
    } tile;

    // Keep scores separate so QK can publish them while other waves
    // still read K, and V can replace K before the softmax reduction.
    __shared__ float scores[128][32];

    __shared__ _Float16 p[128][40];
    __shared__ float    den[128], corr[128];
    __shared__ int      pos[512];
    __shared__ uint32_t mask[512];
    const int           tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int           pair = wave >> 1, half = wave & 1, kv = blockIdx.y;
    // Start long unions first to shorten the tail of the grid. One thread
    // per group computes its unique rank, breaking ties by original index.
    // Reuse pos before staging any tiles; keep larger grids in input order.
    int                 g = blockIdx.x;
    if (gridDim.x <= 512) {
        if (tid < gridDim.x) {
            const int count = union_cnt[tid];
            int       rank  = 0;
            for (int i = 0; i < gridDim.x; ++i) {
                const int other = union_cnt[i];
                rank += other > count || (other == count && i < tid);
            }
            if (rank == g) {
                pos[0] = tid;
            }
        }
        __syncthreads();
        g = pos[0];
        __syncthreads();
    }
    const int    q0  = g * 16;
    const int    row = lane & 15, qr = q0 + pair * 2 + (row >> 3), qh = kv * 8 + (row & 7);
    const auto * k     = static_cast<const _Float16 *>(kc) + size_t(kv) * capacity * 256;
    const auto * v     = static_cast<const _Float16 *>(vc) + size_t(kv) * capacity * 256;
    const int    n     = union_cnt[g];
    const auto * blks  = union_blks + size_t(g) * max_blks;
    const auto * masks = union_masks + size_t(g) * max_blks;
    H16          q[16];

#pragma unroll
    for (int j = 0; j < 16; j++) {
        q[j] = qr < n_tokens ? load(q_all + (size_t(qr) * 16 + qh) * 256 + j * 16) : H16{};
        __builtin_amdgcn_sched_barrier(0);
    }
    // Lanes 0..7 own the running softmax state for the wave's eight rows.
    // The partner wave only needs the correction and final denominator.
    float maximum = -INFINITY, denominator = 0;
    F8    out[8] = {};
    for (int start = 0; start < n; start += 8) {
        // Stage sixteen tiles together. The previous PV barrier protects reuse.
        if (!(start & 127)) {
            const int b = start + (tid >> 2);
            pos[tid]    = b < n ? blks[b] * 4 + (tid & 3) : -1;
            mask[tid]   = b < n ? masks[b] : 0;
            __syncthreads();
        }
        const int offset = (start & 127) * 4;
        // Load four position pairs per wave. Each eight-lane run reads
        // 128 contiguous bytes; together the four runs fill all 32 banks
        // when transposing V (164 dwords between adjacent columns).
        const int owner  = (wave & ~3) + (lane >> 3);
        const int column = (wave & 3) * 8 + (lane & 7);
        uint4     values[2];
#pragma unroll
        for (int part = 0; part < 2; part++) {
            const int    t = owner * 2 + part, s = pos[offset + t];
            const int    d     = column * 8;
            const bool   valid = s >= 0 && s < capacity;
            const size_t off   = size_t(s) * 256 + d;
            const uint4  key   = valid ? *reinterpret_cast<const uint4 *>(k + off) : make_uint4(0, 0, 0, 0);
            values[part]       = valid ? *reinterpret_cast<const uint4 *>(v + off) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&tile.k[t][d]) = key;
        }
        __syncthreads();
        // The two queries share their selection masks across heads.
        // Skip a whole QK half only when neither query uses any column.
        const unsigned bits  = (mask[offset + lane] >> (pair * 2)) & 3u;
        const unsigned live  = unsigned(__ballot(bits != 0));
        F8             score = {};
        if ((live >> (half * 16)) & 0xffffu) {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q[j], load(&tile.k[half * 16 + row][j * 16]), score);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        // Swap column halves for odd rows to spread stores across all
        // banks. Undo the swap before the 32-column XOR reduction.
#pragma unroll
        for (int i = 0; i < 8; i++) {
            scores[pair * 16 + 2 * i + (lane >> 4)][(half ^ (lane >> 4)) * 16 + row] = score[i];
        }
        __syncthreads();
        // All K readers have finished. Transpose V over the expired tile,
        // padding each eight-row group by eight halves to spread LDS stores.
        using Pair = _Float16 __attribute__((ext_vector_type(2)));
#pragma unroll
        for (int i = 0; i < 8; i++) {
            *reinterpret_cast<Pair *>(&tile.vt[column][i * 40 + owner * 2]) =
                Pair{ reinterpret_cast<const _Float16 *>(&values[0])[i],
                      reinterpret_cast<const _Float16 *>(&values[1])[i] };
        }
        // Each wave reduces its query's eight heads over all 32 columns.
        const bool active = ((bits >> half) & 1u) && pos[offset + lane] <= base_pos + q0 + wave;
        if (!__ballot(active)) {
            // Leave the state unchanged. The partner query may still need PV.
#pragma unroll
            for (int i = 0; i < 8; i++) {
                p[wave * 8 + i][lane] = 0;
                if (lane == i) {
                    corr[wave * 8 + i] = 1;
                }
            }
        } else {
            // Gather the next states first. Lanes 0..7 then evaluate all
            // eight corrections together, retaining each lane-zero sum.
            float new_max = maximum, total = 0;
#pragma unroll 2
            for (int i = 0; i < 8; i++) {
                const int   r    = wave * 8 + i;
                const float val  = active ? scores[r][lane ^ ((i & 1) << 4)] : -INFINITY;
                const float prev = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(maximum), i));
                const float next = fmaxf(prev, qsa_reduce<true>(val));
                const float prob = isfinite(val) ? expf(val - next) : 0;
                const float sum =
                    __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(qsa_reduce<false>(prob))));
                p[r][lane] = static_cast<_Float16>(prob);
                if (lane == i) {
                    new_max = next;
                    total   = sum;
                }
            }
            if (lane < 8) {
                const float c         = isfinite(new_max) ? expf(maximum - new_max) : 0;
                maximum               = new_max;
                denominator           = denominator * c + total;
                corr[wave * 8 + lane] = c;
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float c = corr[pair * 16 + 2 * i + (lane >> 4)];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                out[j][i] *= c;
            }
        }
        // A half with no mask bits for either query contributes only zeros.
        // Keep the low half before the high half for every accumulator. Branch
        // once per half so only one probability fragment needs to be live.
        auto accumulate = [&](int col) {
            const H16 prob = load(&p[pair * 16 + row][col]);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int d = half * 128 + j * 16 + row;
                out[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(prob, load(&tile.vt[d >> 3][(d & 7) * 40 + col]),
                                                                    out[j]);
                __builtin_amdgcn_sched_barrier(0);
            }
        };
        if (live & 0xffffu) {
            accumulate(0);
        }
        if (live >> 16) {
            accumulate(16);
        }
        __syncthreads();
    }
    if (lane < 8) {
        den[wave * 8 + lane] = denominator;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int r = 2 * i + (lane >> 4), t = q0 + pair * 2 + (r >> 3), h = kv * 8 + (r & 7);
        if (t < n_tokens) {
            const float z   = den[pair * 16 + r];
            const float inv = z > 0 ? 1.0f / z : 0;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int   d    = half * 128 + j * 16 + row;
                const float gate = qgate[size_t(t) * 8192 + (2 * h + 1) * 256 + d];
                out_bf16[(size_t(t) * 16 + h) * 256 + d] =
                    prefill_fast::f32_to_bf16_rne((out[j][i] * inv) * (1.0f / (1.0f + expf(-gate))));
            }
        }
    }
}

// Block-grouped RDNA3.5 FP16 WMMA QSA Sparse GQA Prefill (16 query tokens x 4 Q heads sharing 1 KV head!).
// Grid: dim3(4, (T+15)/16), Block: 256 (8 waves). Each CTA stages K/V once for all four heads.
template <bool KvQ8>
__global__ __launch_bounds__(256) void qsa_sparse_grouped_wmma_prefill(const float * __restrict__ q_all,
                                                                       const float * __restrict__ qgate,
                                                                       const void * __restrict__ kc,
                                                                       const void * __restrict__ vc,
                                                                       const int32_t * __restrict__ union_blks,
                                                                       const uint32_t * __restrict__ union_masks,
                                                                       const int32_t * __restrict__ union_cnt,
                                                                       uint16_t * __restrict__ out_bf16,
                                                                       int base_pos,
                                                                       int capacity,
                                                                       int n_tokens,
                                                                       int max_blks) {
    using H16     = _Float16 __attribute__((ext_vector_type(16)));
    using F8      = float __attribute__((ext_vector_type(8)));
    auto load_h16 = [](const _Float16 * p) __attribute__((always_inline))->H16 {
        H16 v;
        *reinterpret_cast<uint4 *>(&v)       = *reinterpret_cast<const uint4 *>(p);
        *(reinterpret_cast<uint4 *>(&v) + 1) = *(reinterpret_cast<const uint4 *>(p) + 1);
        return v;
    };

    __shared__ _Float16 q_s[64][264];

    __shared__ union {
        _Float16 k[32][136];
        _Float16 vt[128][40];
        float    sf[64][32];
    } scratch;

    __shared__ _Float16 p_h[64][40];
    __shared__ int      s_pos[32];
    __shared__ uint32_t s_msk[32];
    __shared__ float    m_s[64], d_s[64], corr_s[64];

    const int quartet = int(blockIdx.x);
    const int g       = int(blockIdx.y);  // query group of 16 tokens
    const int q0      = g * 16;
    if (q0 >= n_tokens) {
        return;
    }
    const int kvh  = quartet >> 1;  // 0..1
    const int h0   = quartet * 4;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wq   = wave >> 1;  // 0..3 (selects Q head h0 + wq)
    const int wh   = wave & 1;   // 0..1 (selects KV cols 0..15 vs 16..31, or D halves)

    // Load 4 Q heads x 16 query tokens into q_s[0..63][0..255] (pre-scaled by 0.0625).
    for (int idx = tid; idx < 64 * 64; idx += 256) {
        const int lr = idx >> 6;
        const int d4 = (idx & 63) << 2;
        const int qh = h0 + (lr >> 4);
        const int qr = q0 + (lr & 15);
        if (qr < n_tokens) {
            const float4 qv = *reinterpret_cast<const float4 *>(q_all + (size_t(qr) * 16 + qh) * 256 + d4);
            q_s[lr][d4 + 0] = static_cast<_Float16>(qv.x * 0.0625f);
            q_s[lr][d4 + 1] = static_cast<_Float16>(qv.y * 0.0625f);
            q_s[lr][d4 + 2] = static_cast<_Float16>(qv.z * 0.0625f);
            q_s[lr][d4 + 3] = static_cast<_Float16>(qv.w * 0.0625f);
        } else {
            q_s[lr][d4 + 0] = 0;
            q_s[lr][d4 + 1] = 0;
            q_s[lr][d4 + 2] = 0;
            q_s[lr][d4 + 3] = 0;
        }
    }
    if (tid < 64) {
        m_s[tid] = -INFINITY;
        d_s[tid] = 0.0f;
    }
    __syncthreads();

    const int32_t *       g_blks = union_blks + size_t(g) * max_blks;
    const uint32_t *      g_mask = union_masks + size_t(g) * max_blks;
    const int             u_cnt  = union_cnt[g];
    const _Float16 *      kh_f16 = static_cast<const _Float16 *>(kc) + size_t(kvh) * capacity * 256;
    const _Float16 *      vh_f16 = static_cast<const _Float16 *>(vc) + size_t(kvh) * capacity * 256;
    const unsigned char * kh_q8  = static_cast<const unsigned char *>(kc) + size_t(kvh) * capacity * 272;
    const unsigned char * vh_q8  = static_cast<const unsigned char *>(vc) + size_t(kvh) * capacity * 272;

    F8 o_acc[8] = {};

    // Process 8 union blocks = 32 KV tokens per iteration.
    for (int b_start = 0; b_start < u_cnt; b_start += 8) {
        if (tid < 32) {
            const int bi = b_start + (tid >> 2);
            if (bi < u_cnt) {
                s_pos[tid] = g_blks[bi] * kQSARatio + (tid & 3);
                s_msk[tid] = g_mask[bi];
            } else {
                s_pos[tid] = -1;
                s_msk[tid] = 0u;
            }
        }
        __syncthreads();

        F8 s_acc = {};
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            const int d_off = dh * 128;
            for (int idx = tid; idx < 32 * 16; idx += 256) {
                const int lk  = idx >> 4;
                const int d8  = (idx & 15) << 3;
                const int pos = s_pos[lk];
                if constexpr (KvQ8) {
                    __half2 * kd = reinterpret_cast<__half2 *>(&scratch.k[lk][d8]);
                    if (pos >= 0 && pos < capacity) {
                        const int             dc  = d_off + d8;
                        const unsigned char * blk = kh_q8 + size_t(pos) * 272 + (dc >> 5) * 34;
                        const float           sc  = q4_half_at(blk);
                        const int8_t *        qs  = reinterpret_cast<const int8_t *>(blk + 2) + (dc & 31);
                        kd[0]                     = __floats2half2_rn(sc * float(qs[0]), sc * float(qs[1]));
                        kd[1]                     = __floats2half2_rn(sc * float(qs[2]), sc * float(qs[3]));
                        kd[2]                     = __floats2half2_rn(sc * float(qs[4]), sc * float(qs[5]));
                        kd[3]                     = __floats2half2_rn(sc * float(qs[6]), sc * float(qs[7]));
                    } else {
                        const __half2 z = __floats2half2_rn(0.0f, 0.0f);
                        kd[0]           = z;
                        kd[1]           = z;
                        kd[2]           = z;
                        kd[3]           = z;
                    }
                } else {
                    uint4 * kd = reinterpret_cast<uint4 *>(&scratch.k[lk][d8]);
                    if (pos >= 0 && pos < capacity) {
                        *kd = *reinterpret_cast<const uint4 *>(kh_f16 + size_t(pos) * 256 + d_off + d8);
                    } else {
                        *kd = make_uint4(0, 0, 0, 0);
                    }
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int ks = 0; ks < 128; ks += 16) {
                H16 a = load_h16(&q_s[wq * 16 + (lane & 15)][d_off + ks]);
                H16 b = load_h16(&scratch.k[wh * 16 + (lane & 15)][ks]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, s_acc);
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }

        const int col = wh * 16 + (lane & 15);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row        = wq * 16 + 2 * i + (lane >> 4);
            scratch.sf[row][col] = s_acc[i];
        }
        __syncthreads();

        // Online softmax: 8 waves x 8 rows = 64 rows, 32 lanes = 32 KV cols.
        const int      pos_l = s_pos[lane];
        const uint32_t msk_l = s_msk[lane];
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int   lr   = wave * 8 + sub;
            const int   qi   = lr & 15;
            const int   qr   = q0 + qi;
            const bool  ok   = (qr < n_tokens) && (pos_l >= 0) && (pos_l <= base_pos + qr) && ((msk_l >> qi) & 1u);
            const float val  = ok ? scratch.sf[lr][lane] : -INFINITY;
            const float tmax = q4_wave_max(val);
            const float prev = m_s[lr];
            const float next = fmaxf(prev, tmax);
            const float corr = isfinite(next) ? expf(prev - next) : 0.0f;
            const float p    = isfinite(val) ? expf(val - next) : 0.0f;
            const float psum = q4_wave_sum(p);
            p_h[lr][lane]    = static_cast<_Float16>(p);
            if (lane == 0) {
                m_s[lr]    = next;
                d_s[lr]    = d_s[lr] * corr + psum;
                corr_s[lr] = corr;
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float c = corr_s[wq * 16 + 2 * i + (lane >> 4)];
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o_acc[dt][i] *= c;
            }
        }

        // PV pass 0 (d=0..127) and pass 1 (d=128..255).
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            const int d_off = dh * 128;
            for (int idx = tid; idx < 32 * 16; idx += 256) {
                const int lk  = idx >> 4;
                const int d8  = (idx & 15) << 3;
                const int pos = s_pos[lk];
                if constexpr (KvQ8) {
                    if (pos >= 0 && pos < capacity) {
                        const int             dc  = d_off + d8;
                        const unsigned char * blk = vh_q8 + size_t(pos) * 272 + (dc >> 5) * 34;
                        const float           sc  = q4_half_at(blk);
                        const int8_t *        qs  = reinterpret_cast<const int8_t *>(blk + 2) + (dc & 31);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            scratch.vt[d8 + j][lk] = static_cast<_Float16>(sc * float(qs[j]));
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            scratch.vt[d8 + j][lk] = 0;
                        }
                    }
                } else {
                    const uint4      u  = (pos >= 0 && pos < capacity) ?
                                              *reinterpret_cast<const uint4 *>(vh_f16 + size_t(pos) * 256 + d_off + d8) :
                                              make_uint4(0, 0, 0, 0);
                    const _Float16 * hv = reinterpret_cast<const _Float16 *>(&u);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        scratch.vt[d8 + j][lk] = hv[j];
                    }
                }
            }
            __syncthreads();

            const H16 p0 = load_h16(&p_h[wq * 16 + (lane & 15)][0]);
            const H16 p1 = load_h16(&p_h[wq * 16 + (lane & 15)][16]);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int ld = wh * 64 + dt * 16 + (lane & 15);
                o_acc[dh * 4 + dt] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0, load_h16(&scratch.vt[ld][0]), o_acc[dh * 4 + dt]);
                o_acc[dh * 4 + dt] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1, load_h16(&scratch.vt[ld][16]), o_acc[dh * 4 + dt]);
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }
    }

    // Fused epilogue: normalize + sigmoid(gate) -> BF16.
    const int d_lane = lane & 15;
    const int q_half = lane >> 4;
    const int qh     = h0 + wq;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int lr = wq * 16 + 2 * i + q_half;
        const int qr = q0 + (lr & 15);
        if (qr < n_tokens) {
            const float   inv_d = (d_s[lr] > 0.0f) ? (1.0f / d_s[lr]) : 0.0f;
            const float * g_row = qgate + size_t(qr) * 8192 + (2 * qh + 1) * 256;
            uint16_t *    dst   = out_bf16 + (size_t(qr) * 16 + qh) * 256;
#pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int   d = dh * 128 + wh * 64 + dt * 16 + d_lane;
                    const float y = (o_acc[dh * 4 + dt][i] * inv_d) * (1.0f / (1.0f + expf(-g_row[d])));
                    dst[d]        = prefill_fast::f32_to_bf16_rne(y);
                }
            }
        }
    }
}

// High-speed RDNA3.5 FP16 WMMA QSA Sparse GQA Prefill (64 KV tokens/tile, fused sigmoid gate -> BF16!).
// Grid: dim3(2, T), Block: 128 (4 waves). Uses 30.8 KiB LDS (2 CTAs/CU) and ~64 VGPRs (0 spills).
template <bool KvQ8>
__global__ __launch_bounds__(128, 2) void qsa_sparse_gqa_wmma_prefill(const float * __restrict__ q_all,
                                                                      const float * __restrict__ qgate,
                                                                      const void * __restrict__ kc,
                                                                      const void * __restrict__ vc,
                                                                      const int32_t * __restrict__ sel_kv,
                                                                      const int32_t * __restrict__ sel_counts,
                                                                      uint16_t * __restrict__ out_bf16,
                                                                      int capacity,
                                                                      int n_tokens) {
    using H16     = _Float16 __attribute__((ext_vector_type(16)));
    using F8      = float __attribute__((ext_vector_type(8)));
    auto load_h16 = [](const _Float16 * p) __attribute__((always_inline))->H16 {
        H16 v;
        *reinterpret_cast<uint4 *>(&v)       = *reinterpret_cast<const uint4 *>(p);
        *(reinterpret_cast<uint4 *>(&v) + 1) = *(reinterpret_cast<const uint4 *>(p) + 1);
        return v;
    };

    __shared__ _Float16 q_s[16][264];

    __shared__ union {
        _Float16 k[64][136];
        _Float16 vt[128][72];
    } scratch;

    __shared__ _Float16 p_h[16][72];
    __shared__ float    sf[8][64];
    __shared__ int      s_idx[64];
    __shared__ float    m_s[8], d_s[8], corr_s[8];

    const int kvh = int(blockIdx.x);
    const int t   = int(blockIdx.y);
    if (t >= n_tokens) {
        return;
    }
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    // Load 8 GQA query heads (pre-scaled by 1/sqrt(256) = 0.0625) into q_s[0..7], zero q_s[8..15] and p_h[8..15].
    for (int idx = tid; idx < 8 * 64; idx += 128) {
        const int    lr = idx >> 6;
        const int    d4 = (idx & 63) << 2;
        const float4 qv = *reinterpret_cast<const float4 *>(q_all + (size_t(t) * 16 + kvh * 8 + lr) * 256 + d4);
        q_s[lr][d4 + 0] = static_cast<_Float16>(qv.x * 0.0625f);
        q_s[lr][d4 + 1] = static_cast<_Float16>(qv.y * 0.0625f);
        q_s[lr][d4 + 2] = static_cast<_Float16>(qv.z * 0.0625f);
        q_s[lr][d4 + 3] = static_cast<_Float16>(qv.w * 0.0625f);
    }
    for (int idx = tid; idx < 8 * 32; idx += 128) {
        const int lr                             = 8 + (idx >> 5);
        const int d8                             = (idx & 31) << 3;
        *reinterpret_cast<uint4 *>(&q_s[lr][d8]) = make_uint4(0, 0, 0, 0);
    }
    for (int idx = tid; idx < 8 * 8; idx += 128) {
        const int lr                             = 8 + (idx >> 3);
        const int d8                             = (idx & 7) << 3;
        *reinterpret_cast<uint4 *>(&p_h[lr][d8]) = make_uint4(0, 0, 0, 0);
    }
    if (tid < 8) {
        m_s[tid] = -INFINITY;
        d_s[tid] = 0.0f;
    }
    __syncthreads();

    const int32_t *       idxs   = sel_kv + size_t(t) * (kQSATopK + kQSARatio);
    const int             count  = sel_counts[t];
    const _Float16 *      kh_f16 = static_cast<const _Float16 *>(kc) + size_t(kvh) * capacity * 256;
    const _Float16 *      vh_f16 = static_cast<const _Float16 *>(vc) + size_t(kvh) * capacity * 256;
    const unsigned char * kh_q8  = static_cast<const unsigned char *>(kc) + size_t(kvh) * capacity * 272;
    const unsigned char * vh_q8  = static_cast<const unsigned char *>(vc) + size_t(kvh) * capacity * 272;

    F8 o_acc[4] = {};

    for (int start = 0; start < count; start += 64) {
        if (tid < 64) {
            s_idx[tid] = (start + tid < count) ? idxs[start + tid] : -1;
        }
        __syncthreads();

        F8 s_acc = {};
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            const int d_off = dh * 128;
            for (int idx = tid; idx < 64 * 16; idx += 128) {
                const int lk  = idx >> 4;
                const int d8  = (idx & 15) << 3;
                const int pos = s_idx[lk];
                if constexpr (KvQ8) {
                    __half2 * kd = reinterpret_cast<__half2 *>(&scratch.k[lk][d8]);
                    if (pos >= 0) {
                        const int             dc  = d_off + d8;
                        const unsigned char * blk = kh_q8 + size_t(pos) * 272 + (dc >> 5) * 34;
                        const float           sc  = q4_half_at(blk);
                        const int8_t *        qs  = reinterpret_cast<const int8_t *>(blk + 2) + (dc & 31);
                        kd[0]                     = __floats2half2_rn(sc * float(qs[0]), sc * float(qs[1]));
                        kd[1]                     = __floats2half2_rn(sc * float(qs[2]), sc * float(qs[3]));
                        kd[2]                     = __floats2half2_rn(sc * float(qs[4]), sc * float(qs[5]));
                        kd[3]                     = __floats2half2_rn(sc * float(qs[6]), sc * float(qs[7]));
                    } else {
                        const __half2 z = __floats2half2_rn(0.0f, 0.0f);
                        kd[0]           = z;
                        kd[1]           = z;
                        kd[2]           = z;
                        kd[3]           = z;
                    }
                } else {
                    uint4 * kd = reinterpret_cast<uint4 *>(&scratch.k[lk][d8]);
                    if (pos >= 0) {
                        *kd = *reinterpret_cast<const uint4 *>(kh_f16 + size_t(pos) * 256 + d_off + d8);
                    } else {
                        *kd = make_uint4(0, 0, 0, 0);
                    }
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int ks = 0; ks < 128; ks += 16) {
                H16 a = load_h16(&q_s[lane & 15][d_off + ks]);
                H16 b = load_h16(&scratch.k[wave * 16 + (lane & 15)][ks]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, s_acc);
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }

        const int col = wave * 16 + (lane & 15);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 2 * i + (lane >> 4);
            sf[row][col]  = s_acc[i];
        }
        __syncthreads();

        // Online softmax across 64 KV tokens (4 waves x 2 Q heads/wave).
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int   lr     = wave * 2 + sub;
            const float v0     = (start + lane < count) ? sf[lr][lane] : -INFINITY;
            const float v1     = (start + lane + 32 < count) ? sf[lr][lane + 32] : -INFINITY;
            const float tmax   = q4_wave_max(fmaxf(v0, v1));
            const float prev   = m_s[lr];
            const float next   = fmaxf(prev, tmax);
            const float corr   = isfinite(next) ? expf(prev - next) : 0.0f;
            const float p0     = isfinite(v0) ? expf(v0 - next) : 0.0f;
            const float p1     = isfinite(v1) ? expf(v1 - next) : 0.0f;
            const float psum   = q4_wave_sum(p0 + p1);
            p_h[lr][lane]      = static_cast<_Float16>(p0);
            p_h[lr][lane + 32] = static_cast<_Float16>(p1);
            if (lane == 0) {
                m_s[lr]    = next;
                d_s[lr]    = d_s[lr] * corr + psum;
                corr_s[lr] = corr;
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float c = corr_s[2 * i + (lane >> 4)];
            o_acc[0][i] *= c;
            o_acc[1][i] *= c;
            o_acc[2][i] *= c;
            o_acc[3][i] *= c;
        }

#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            const int d_off = dh * 128;
            for (int idx = tid; idx < 64 * 16; idx += 128) {
                const int lk  = idx >> 4;
                const int d8  = (idx & 15) << 3;
                const int pos = s_idx[lk];
                if constexpr (KvQ8) {
                    if (pos >= 0) {
                        const int             dc  = d_off + d8;
                        const unsigned char * blk = vh_q8 + size_t(pos) * 272 + (dc >> 5) * 34;
                        const float           sc  = q4_half_at(blk);
                        const int8_t *        qs  = reinterpret_cast<const int8_t *>(blk + 2) + (dc & 31);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            scratch.vt[d8 + j][lk] = static_cast<_Float16>(sc * float(qs[j]));
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            scratch.vt[d8 + j][lk] = 0;
                        }
                    }
                } else {
                    const uint4      u  = (pos >= 0) ?
                                              *reinterpret_cast<const uint4 *>(vh_f16 + size_t(pos) * 256 + d_off + d8) :
                                              make_uint4(0, 0, 0, 0);
                    const _Float16 * hv = reinterpret_cast<const _Float16 *>(&u);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        scratch.vt[d8 + j][lk] = hv[j];
                    }
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int ks = 0; ks < 64; ks += 16) {
                const H16 pw  = load_h16(&p_h[lane & 15][ks]);
                const int ld0 = wave * 32 + (lane & 15);
                o_acc[dh * 2 + 0] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pw, load_h16(&scratch.vt[ld0][ks]), o_acc[dh * 2 + 0]);
                o_acc[dh * 2 + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pw, load_h16(&scratch.vt[ld0 + 16][ks]),
                                                                               o_acc[dh * 2 + 1]);
                __builtin_amdgcn_sched_barrier(0);
            }
            __syncthreads();
        }
    }

    // Fused epilogue: normalize + sigmoid(gate) -> BF16 output.
    const int d_lane = lane & 15;
    const int q_half = lane >> 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int     lr    = 2 * i + q_half;
        const int     qh    = kvh * 8 + lr;
        const float   inv_d = (d_s[lr] > 0.0f) ? (1.0f / d_s[lr]) : 0.0f;
        const float * g_row = qgate + size_t(t) * 8192 + (2 * qh + 1) * 256;
        uint16_t *    dst   = out_bf16 + (size_t(t) * 16 + qh) * 256;
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
                const int   d = dh * 128 + wave * 32 + dt * 16 + d_lane;
                const float y = (o_acc[dh * 2 + dt][i] * inv_d) * (1.0f / (1.0f + expf(-g_row[d])));
                dst[d]        = prefill_fast::f32_to_bf16_rne(y);
            }
        }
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
                                                                 _Float16 * __restrict__ scaled_q,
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
        const float * qp = q_full + size_t(t) * 8192 + size_t(blk * 2) * 256;
        const float   v  = qp[d];
        float         ss = q4_wave_sum(v * v);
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
        const size_t idx = (size_t(t) * 16 + blk) * 256 + d;
        if (scaled_q) {
            scaled_q[idx] = static_cast<_Float16>(out * 0.0625f);
        } else {
            q_out[idx] = out;
        }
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
// 7. Fast GPU Argmax (248,320 logits or draft shortlist) + Optional Online Softmax Prob
// ============================================================================
template <bool ComputeProb = false, bool Compact = false>
__global__ __launch_bounds__(256) void qwen4_argmax_stage1_kernel(const float * __restrict__ logits,
                                                                  float * __restrict__ part_val,
                                                                  int32_t * __restrict__ part_idx,
                                                                  int             n,
                                                                  const int32_t * ids           = nullptr,
                                                                  int             prefix        = 0,
                                                                  float * __restrict__ part_sum = nullptr) {
    // One grid row per query, including when the verifier needs all scores
    // for subsequent contextual drafting.
    if constexpr (Compact) {
        // Atomic compaction gives no ordering guarantee. Compare original
        // IDs even within each thread before either shuffle reduction.
        static_assert(!ComputeProb);
        n = ids[0];
        ++ids;
    }
    logits += size_t(blockIdx.y) * n;
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    __shared__ float   ss[8];
    const int          tid  = int(threadIdx.x);
    const int          wave = tid >> 5;
    const int          lane = tid & 31;

    float   mx  = -INFINITY;
    int32_t id  = 0;
    float   sum = 0.0f;
    for (int i = int(blockIdx.x) * 256 + tid; i < n; i += int(gridDim.x) * 256) {
        const float v = logits[i];
        if constexpr (ComputeProb) {
            if (v > mx) {
                sum = (mx > -INFINITY) ? (sum * expf(mx - v) + 1.0f) : 1.0f;
                mx  = v;
                id  = i;
            } else {
                sum += expf(v - mx);
            }
        } else {
            if (v > mx || (Compact && v == mx && ids[i] < id)) {
                mx = v;
                id = Compact ? ids[i] : i;
            }
        }
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        const float   ov = __shfl_xor(mx, m, 32);
        const int32_t oi = __shfl_xor(id, m, 32);
        if constexpr (ComputeProb) {
            const float os     = __shfl_xor(sum, m, 32);
            const float new_mx = fmaxf(mx, ov);
            float       ns     = 0.0f;
            if (mx > -INFINITY) {
                ns += sum * expf(mx - new_mx);
            }
            if (ov > -INFINITY) {
                ns += os * expf(ov - new_mx);
            }
            if (ov > mx || (ov == mx && oi < id)) {
                id = oi;
            }
            mx  = new_mx;
            sum = ns;
        } else {
            if (ov > mx || (ov == mx && oi < id)) {
                mx = ov;
                id = oi;
            }
        }
    }
    if (lane == 0) {
        sv[wave] = mx;
        si[wave] = !Compact && ids && id >= prefix ? ids[id - prefix] : id;
        if constexpr (ComputeProb) {
            ss[wave] = sum;
        }
    }
    __syncthreads();
    if (wave == 0) {
        mx = (lane < 8) ? sv[lane] : -INFINITY;
        id = (lane < 8) ? si[lane] : 0;
        if constexpr (ComputeProb) {
            sum = (lane < 8) ? ss[lane] : 0.0f;
        }
#pragma unroll
        for (int m = 4; m; m >>= 1) {
            const float   ov = __shfl_xor(mx, m, 32);
            const int32_t oi = __shfl_xor(id, m, 32);
            if constexpr (ComputeProb) {
                const float os     = __shfl_xor(sum, m, 32);
                const float new_mx = fmaxf(mx, ov);
                float       ns     = 0.0f;
                if (mx > -INFINITY) {
                    ns += sum * expf(mx - new_mx);
                }
                if (ov > -INFINITY) {
                    ns += os * expf(ov - new_mx);
                }
                if (ov > mx || (ov == mx && oi < id)) {
                    id = oi;
                }
                mx  = new_mx;
                sum = ns;
            } else {
                if (ov > mx || (ov == mx && oi < id)) {
                    mx = ov;
                    id = oi;
                }
            }
        }
        if (lane == 0) {
            const int part = blockIdx.y * gridDim.x + blockIdx.x;
            part_val[part] = mx;
            part_idx[part] = id;
            if constexpr (ComputeProb) {
                part_sum[part] = sum;
            }
        }
    }
}

template <bool ComputeProb = false>
__global__ __launch_bounds__(256) void qwen4_argmax_stage2_kernel(const float * __restrict__ part_val,
                                                                  const int32_t * __restrict__ part_idx,
                                                                  int32_t * __restrict__ out_id,
                                                                  int n_parts,
                                                                  const float * __restrict__ part_sum = nullptr,
                                                                  float * __restrict__ out_prob       = nullptr) {
    part_val += blockIdx.x * n_parts;
    part_idx += blockIdx.x * n_parts;
    if constexpr (ComputeProb) {
        part_sum += blockIdx.x * n_parts;
    }
    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    __shared__ float   ss[8];
    const int          tid  = int(threadIdx.x);
    const int          wave = tid >> 5;
    const int          lane = tid & 31;
    float              mx   = -INFINITY;
    int32_t            id   = 0;
    float              sum  = 0.0f;
    for (int i = tid; i < n_parts; i += 256) {
        const float   v = part_val[i];
        const int32_t k = part_idx[i];
        if constexpr (ComputeProb) {
            const float ps     = part_sum[i];
            const float new_mx = fmaxf(mx, v);
            float       ns     = 0.0f;
            if (mx > -INFINITY) {
                ns += sum * expf(mx - new_mx);
            }
            if (v > -INFINITY) {
                ns += ps * expf(v - new_mx);
            }
            if (v > mx || (v == mx && k < id)) {
                id = k;
            }
            mx  = new_mx;
            sum = ns;
        } else {
            if (v > mx || (v == mx && k < id)) {
                mx = v;
                id = k;
            }
        }
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        const float   ov = __shfl_xor(mx, m, 32);
        const int32_t oi = __shfl_xor(id, m, 32);
        if constexpr (ComputeProb) {
            const float os     = __shfl_xor(sum, m, 32);
            const float new_mx = fmaxf(mx, ov);
            float       ns     = 0.0f;
            if (mx > -INFINITY) {
                ns += sum * expf(mx - new_mx);
            }
            if (ov > -INFINITY) {
                ns += os * expf(ov - new_mx);
            }
            if (ov > mx || (ov == mx && oi < id)) {
                id = oi;
            }
            mx  = new_mx;
            sum = ns;
        } else {
            if (ov > mx || (ov == mx && oi < id)) {
                mx = ov;
                id = oi;
            }
        }
    }
    if (lane == 0) {
        sv[wave] = mx;
        si[wave] = id;
        if constexpr (ComputeProb) {
            ss[wave] = sum;
        }
    }
    __syncthreads();
    if (wave == 0) {
        mx = (lane < 8) ? sv[lane] : -INFINITY;
        id = (lane < 8) ? si[lane] : 0;
        if constexpr (ComputeProb) {
            sum = (lane < 8) ? ss[lane] : 0.0f;
        }
#pragma unroll
        for (int m = 4; m; m >>= 1) {
            const float   ov = __shfl_xor(mx, m, 32);
            const int32_t oi = __shfl_xor(id, m, 32);
            if constexpr (ComputeProb) {
                const float os     = __shfl_xor(sum, m, 32);
                const float new_mx = fmaxf(mx, ov);
                float       ns     = 0.0f;
                if (mx > -INFINITY) {
                    ns += sum * expf(mx - new_mx);
                }
                if (ov > -INFINITY) {
                    ns += os * expf(ov - new_mx);
                }
                if (ov > mx || (ov == mx && oi < id)) {
                    id = oi;
                }
                mx  = new_mx;
                sum = ns;
            } else {
                if (ov > mx || (ov == mx && oi < id)) {
                    mx = ov;
                    id = oi;
                }
            }
        }
        if (lane == 0) {
            out_id[blockIdx.x] = id;
            if constexpr (ComputeProb) {
                out_prob[blockIdx.x] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            }
        }
    }
}

struct DraftOffsets {
    int dst[kMaxARRows]{};
};

// ============================================================================
// 7b. Load-Time Compact Split-Scale Q4_0 MTP Draft Head + Fused Online-Softmax Argmax
// ============================================================================
// Layout per row (K = 2,048, 64 blocks x 32 elems, 1,152 B/row = 9 x 128 B cachelines):
//   [row * 1152 +    0 .. +1023]: 64 blocks x 16 B packed Q4_0 nibbles (lo = el 0..15, hi = el 16..31)
//   [row * 1152 + 1024 .. +1151]: 64 x __half block scales (d_w)
// Token ID mapping: compact row r maps to (r < prefix_rows) ? r : (r + skip_rows).
// Target head `output.weight` (417.18 MB Q6_K) remains 100% untouched.
struct CompactQ4Head {
    void * data        = nullptr;
    int    rows        = 0;
    int    prefix_rows = 0;
    int    skip_rows   = 0;

    int chunks() const { return (rows + 127) / 128; }
};

// Screen scales are a subset of the half grid (sign, low four exponent
// bits, top three fraction bits). Clip at load time; the certificate uses
// the decoded value, including any clipping. See docs/history/24-26-accuracy/phase25-522.md.
inline constexpr int kFilterStride     = 832;
// Each tile covers four groups of 16 rows, with an extra bit for the
// first two groups. Its 64 scale bytes follow the packed words.
inline constexpr int kWideFilterStride = 960;

__device__ inline int wide_filter_offset(int group) {
    return group * 192 + min(group, 2) * 64;
}

__device__ inline float filter_scale(unsigned code) {
    return __half2float(__ushort_as_half(((code & 128) << 8) | ((code & 127) << 7)));
}

__device__ inline int filter_code(float v, float s, int bias) {
    return s == 0 ? 0 : int(fminf(float(bias - 1), fmaxf(float(-bias), nearbyintf(v / s))));
}

template <bool Wide>
__device__ inline void pack_filter_group(unsigned char * dst,
                                         int             row,
                                         int             group,
                                         float           maximum,
                                         const float (&v)[32],
                                         float & err,
                                         float & mag) {
    const bool four   = Wide && group % 4 < 2;
    const int  bias   = four ? 8 : 4;
    // Search both signs near the full-range scale. This choice only
    // affects work: measure the residual from the actual stored codes.
    const int  center = min(127, (__half_as_ushort(__float2half_rn(fabsf(maximum) / bias)) + 64) >> 7);
    float      best   = INFINITY;
    unsigned   scale  = 0;
#pragma unroll 1
    for (int i = max(1, center - 4); i <= min(127, center + 6); i++) {
        for (int sign = 0; sign <= 128; sign += 128) {
            const float s    = filter_scale(i | sign);
            float       cost = 0;
            for (float val : v) {
                const float diff = val - filter_code(val, s, bias) * s;
                cost += diff * diff;
            }
            if (cost < best) {
                best  = cost;
                scale = i | sign;
            }
        }
    }
    const float s      = filter_scale(scale);
    unsigned    low[4] = {}, high = 0;
    for (int j = 0; j < 32; j++) {
        const int      y = filter_code(v[j], s, bias);
        const unsigned c = y + bias;
        if (four) {
            low[(j / 16) * 2 + (j / 4) % 2] |= c << ((j % 4) * 8 + (j % 16) / 8 * 4);
        } else {
            low[j / 16] |= (c & 3) << ((j % 4) * 8 + (j % 16) / 4 * 2);
            high |= (c >> 2) << ((j % 4) * 8 + j / 4);
        }
        const float diff = v[j] - y * s;
        err += diff * diff;
        mag += v[j] * v[j];
    }
    if constexpr (Wide) {
        auto tile        = dst + (row / 16 * 16 + group / 4) * kWideFilterStride;
        auto p           = reinterpret_cast<unsigned *>(tile + wide_filter_offset(group % 4));
        p[row % 16]      = low[0];
        p[16 + row % 16] = low[1];
        p[32 + row % 16] = four ? low[2] : high;
        if (four) {
            p[48 + row % 16] = low[3];
        }
        tile[kWideFilterStride - 64 + group % 4 * 16 + row % 16] = scale;
    } else {
        dst += row * kFilterStride;
        *reinterpret_cast<uint2 *>(dst + 8 * group)          = make_uint2(low[0], low[1]);
        *reinterpret_cast<unsigned *>(dst + 512 + 4 * group) = high;
        dst[768 + group]                                     = scale;
    }
    mag += 32.f * 529.f * s * s;
}

template <int T>
__global__ void filter_scores(const unsigned char * bank,
                              const int8_t *        q,
                              const float *         d,
                              float *               out,
                              int                   rows,
                              int                   prefix = 0,
                              int                   tail   = 0) {
    int       lane  = threadIdx.x % 32;
    const int offset = (blockIdx.x * 4 + threadIdx.x / 32) * 8;
    const int first  = offset < prefix ? offset : offset + tail - prefix;
    unsigned  x[T][2][8];
    float     dx[T][2];
    int       off[T][2];
#pragma unroll
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < 2; i++) {
            int g    = t * 64 + lane * 2 + i;
            dx[t][i] = d[g];
            int z    = 0;
            for (int j = 0; j < 8; j++) {
                x[t][i][j] = reinterpret_cast<const unsigned *>(q)[8 * g + j];
                z          = __builtin_amdgcn_sudot4(true, 0x01010101u, true, x[t][i][j], z, false);
            }
            off[t][i] = -z * 4;
        }
    }
#pragma unroll 1
    for (int row = first; row < first + 8 && row < rows; row++) {
        auto     p      = bank + row * kFilterStride;
        uint4    a      = *reinterpret_cast<const uint4 *>(p + lane * 16);
        uint2    h      = *reinterpret_cast<const uint2 *>(p + 512 + lane * 8);
        unsigned scales = *reinterpret_cast<const uint16_t *>(p + 768 + lane * 2);
        unsigned lo[]   = { a.x, a.y, a.z, a.w };
        unsigned hi[]   = { h.x, h.y };
        float    sum[T] = {};
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int dot[T];
            for (int t = 0; t < T; t++) {
                dot[t] = off[t][i];
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned code =
                    ((lo[2 * i + j / 4] >> (2 * (j % 4))) & 0x03030303u) | (((hi[i] >> j) & 0x01010101u) << 2);
                for (int t = 0; t < T; t++) {
                    dot[t] = __builtin_amdgcn_sudot4(true, code, true, x[t][i][j], dot[t], false);
                }
            }
            for (int t = 0; t < T; t++) {
                sum[t] += filter_scale((scales >> (8 * i)) & 255) * (dx[t][i] * float(dot[t]));
            }
        }
        for (int t = 0; t < T; t++) {
            float v = q4_wave_sum(sum[t]);
            if (!lane) {
                out[t * rows + row] = v;
            }
        }
    }
}

// Keep the original IDs for both argmax and confidence. The gap may
// contain stale target logits. 0xfefefefe is finite and below -1e38.
inline hipError_t mtp_filter_scores(const unsigned char * bank,
                                    const int8_t *        q,
                                    const float *         d,
                                    float *               out,
                                    int                   rows,
                                    int                   begin,
                                    int                   end,
                                    hipStream_t           stream) {
    filter_scores<1><<<(rows - (end - begin) + 31) / 32, 128, 0, stream>>>(bank, q, d, out, rows, begin, end);
    return end > begin ? hipMemsetAsync(out + begin, 0xfe, (end - begin) * sizeof(float), stream) : hipSuccess;
}

// Load-time Q6_K -> split-scale 16B-aligned Q4_0 conversion for the MTP draft shortlist.
// Grid: total_rows, Block: 64 (1 thread per 32-element block of K = 2,048).
template <bool Screen = false, bool Filter = false, bool Wide = false>
__global__ __launch_bounds__(64) void qwen4_prepare_mtp_q4_0_head_kernel(const unsigned char * __restrict__ src_q6k,
                                                                         unsigned char * __restrict__ dst_q4,
                                                                         int     total_rows,
                                                                         int     prefix_rows,
                                                                         int     skip_rows,
                                                                         float * radius = nullptr) {
    const int row = int(blockIdx.x);
    const int b   = int(threadIdx.x);
    if (row >= total_rows || b >= 64) {
        return;
    }
    const int             src_row  = (row < prefix_rows) ? row : (row + skip_rows);
    const int             sb       = b >> 3;
    const int             grp      = b & 7;
    const unsigned char * sb_ptr   = src_q6k + (size_t(src_row) * 8 + size_t(sb)) * 210;
    const int             h        = grp >> 2;
    const int             g_mod4   = grp & 3;
    const unsigned char * ql_ptr   = sb_ptr + h * 64 + (g_mod4 & 1) * 32;
    const int             ql_shift = (g_mod4 >> 1) * 4;
    const unsigned char * qh_ptr   = sb_ptr + 128 + h * 32;
    const int             qh_shift = g_mod4 * 2;
    uint16_t              dh16;
    std::memcpy(&dh16, sb_ptr + 208, 2);
    const float d_sb = __half2float(__ushort_as_half(dh16));
    const float sc0  = float(int8_t(sb_ptr[192 + 2 * grp])) * d_sb;
    const float sc1  = float(int8_t(sb_ptr[192 + 2 * grp + 1])) * d_sb;

    float v[32];
    float hi = -3.0e38f;
    float lo = 3.0e38f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int   q6  = int((ql_ptr[j] >> ql_shift) & 0x0Fu) | (int((qh_ptr[j] >> qh_shift) & 0x03u) << 4);
        const float val = float(q6 - 32) * (j < 16 ? sc0 : sc1);
        v[j]            = val;
        hi              = fmaxf(hi, val);
        lo              = fminf(lo, val);
    }
    const float m   = (hi >= -lo) ? hi : lo;
    float       err = 0, mag = 0;
    if constexpr (Filter) {
        pack_filter_group<Wide>(dst_q4, row, b, m, v, err, mag);
    } else {
        const float  d    = m / -8.0f;
        const __half dh   = __float2half_rn(d);
        const float  dh_f = __half2float(dh);
        const float  id   = (dh_f != 0.0f) ? (1.0f / dh_f) : 0.0f;

        uint8_t packed[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int q_lo = int(fminf(fmaxf(fmaf(v[j], id, 8.5f), 0.0f), 15.0f));
            const int q_hi = int(fminf(fmaxf(fmaf(v[j + 16], id, 8.5f), 0.0f), 15.0f));
            packed[j]      = static_cast<uint8_t>(q_lo | (q_hi << 4));
        }
        unsigned char * row_dst = dst_q4 + size_t(row) * 1152;
        uint4           p4;
        std::memcpy(&p4, packed, 16);
        *reinterpret_cast<uint4 *>(row_dst + size_t(b) * 16)          = p4;
        *reinterpret_cast<uint16_t *>(row_dst + 1024 + size_t(b) * 2) = __half_as_ushort(dh);
        if constexpr (Screen) {
            // Include the actual rounded half scale and packed codes. Bound the
            // unsigned-dot + offset expansion by (15 + 8) * |dh| per element.
            for (int j = 0; j < 32; ++j) {
                const int   code = (packed[j & 15] >> (j >= 16 ? 4 : 0)) & 15;
                const float diff = v[j] - (code - 8) * dh_f;
                err += diff * diff;
                mag += v[j] * v[j];
            }
            mag += 32.f * 529.f * dh_f * dh_f;
        }
    }
    if constexpr (Screen) {
        __shared__ float2 halves[2];
        err = q4_wave_sum(err);
        mag = q4_wave_sum(mag);
        if (!(b & 31)) {
            halves[b >> 5] = make_float2(err, mag);
        }
        __syncthreads();
        if (!b) {
            const float e = sqrtf(halves[0].x + halves[1].x);
            const float m = sqrtf(halves[0].y + halves[1].y);
            radius[row]   = (e + 0x1p-17f * m) * (1.f + 0x1p-14f);
        }
    }
}

__device__ __forceinline__ int q4_0_dot32_s8(uint4 packed, const uint32_t x_lo[4], const uint32_t x_hi[4]) {
    constexpr uint32_t kMask = 0x0F0F0F0Fu;
    int                acc   = 0;
    acc                      = __builtin_amdgcn_sudot4(true, packed.x & kMask, true, x_lo[0], acc, false);
    acc                      = __builtin_amdgcn_sudot4(true, packed.y & kMask, true, x_lo[1], acc, false);
    acc                      = __builtin_amdgcn_sudot4(true, packed.z & kMask, true, x_lo[2], acc, false);
    acc                      = __builtin_amdgcn_sudot4(true, packed.w & kMask, true, x_lo[3], acc, false);
    acc                      = __builtin_amdgcn_sudot4(true, (packed.x >> 4) & kMask, true, x_hi[0], acc, false);
    acc                      = __builtin_amdgcn_sudot4(true, (packed.y >> 4) & kMask, true, x_hi[1], acc, false);
    acc                      = __builtin_amdgcn_sudot4(true, (packed.z >> 4) & kMask, true, x_hi[2], acc, false);
    acc                      = __builtin_amdgcn_sudot4(true, (packed.w >> 4) & kMask, true, x_hi[3], acc, false);
    return acc;
}

template <bool ComputeProb>
__device__ __forceinline__ void q4_0_merge_row(float &   best_val,
                                               int32_t & best_id,
                                               float &   sum_exp,
                                               float     logit,
                                               int32_t   row_id) {
    if constexpr (ComputeProb) {
        if (logit > best_val) {
            sum_exp  = (best_val > -INFINITY) ? fmaf(sum_exp, expf(best_val - logit), 1.0f) : 1.0f;
            best_val = logit;
            best_id  = row_id;
        } else {
            if (logit == best_val && row_id < best_id) {
                best_id = row_id;
            }
            sum_exp += expf(logit - best_val);
        }
    } else {
        if (logit > best_val || (logit == best_val && row_id < best_id)) {
            best_val = logit;
            best_id  = row_id;
        }
    }
}

// Fused M=1..4 split-scale Q4_0 compact MTP draft head + online-softmax argmax stage 1.
// Eliminates global logit write/readback and separate argmax_stage1 launch.
// Grid: (total_rows + 127) / 128, Block: 256 (8 waves x 16 rows/wave = 128 rows/WG).
template <int T, bool ComputeProb, bool Screen = false>
__global__ __launch_bounds__(256) void qwen4_mtp_q4_0_head_argmax_kernel(CompactQ4Head head,
                                                                         const int8_t * __restrict__ x_q8,
                                                                         const float * __restrict__ x_d,
                                                                         float * __restrict__ part_val,
                                                                         int32_t * __restrict__ part_idx,
                                                                         float * __restrict__ part_sum,
                                                                         float * coarse = nullptr) {
    static_assert(T >= 1 && T <= 4, "T must be 1..4");
    const int    tid      = int(threadIdx.x);
    const int    wave     = tid >> 5;
    const int    lane     = tid & 31;
    const int    chunk    = int(blockIdx.x);
    const int    n_chunks = int(gridDim.x);
    const int    wave_row = chunk * 128 + wave * 16;
    const auto * wbase    = static_cast<const unsigned char *>(head.data);

    if constexpr (T == 1) {
        const int    b0 = lane;
        const int    b1 = lane + 32;
        uint32_t     x0_lo[4], x0_hi[4], x1_lo[4], x1_hi[4];
        const auto * xp0 = reinterpret_cast<const uint32_t *>(x_q8 + b0 * 32);
        const auto * xp1 = reinterpret_cast<const uint32_t *>(x_q8 + b1 * 32);
        int          s0  = 0;
        int          s1  = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x0_lo[i] = xp0[i];
            x0_hi[i] = xp0[i + 4];
            x1_lo[i] = xp1[i];
            x1_hi[i] = xp1[i + 4];
            s0       = __builtin_amdgcn_sudot4(true, 0x01010101u, true, x0_lo[i], s0, false);
            s0       = __builtin_amdgcn_sudot4(true, 0x01010101u, true, x0_hi[i], s0, false);
            s1       = __builtin_amdgcn_sudot4(true, 0x01010101u, true, x1_lo[i], s1, false);
            s1       = __builtin_amdgcn_sudot4(true, 0x01010101u, true, x1_hi[i], s1, false);
        }
        const float dx0  = x_d[b0];
        const float dx1  = x_d[b1];
        const float off0 = -8.0f * dx0 * float(s0);
        const float off1 = -8.0f * dx1 * float(s1);

        float   best_val = -INFINITY;
        int32_t best_id  = 0;
        float   sum_exp  = 0.0f;

        const size_t nib0  = size_t(lane) * 16;
        const size_t nib1  = 512 + size_t(lane) * 16;
        const size_t sc0_o = 1024 + size_t(lane) * 2;
        const size_t sc1_o = 1088 + size_t(lane) * 2;
        if (wave_row + 16 <= head.rows) {
            const unsigned char * rp   = wbase + size_t(wave_row) * 1152;
            uint4                 p0   = *reinterpret_cast<const uint4 *>(rp + nib0);
            uint4                 p1   = *reinterpret_cast<const uint4 *>(rp + nib1);
            uint16_t              s0_h = *reinterpret_cast<const uint16_t *>(rp + sc0_o);
            uint16_t              s1_h = *reinterpret_cast<const uint16_t *>(rp + sc1_o);
#pragma unroll 1
            for (int r = 0; r < 16; ++r) {
                uint4    np0{}, np1{};
                uint16_t ns0 = 0, ns1 = 0;
                if (r + 1 < 16) {
                    const unsigned char * nrp = rp + size_t(r + 1) * 1152;
                    np0                       = *reinterpret_cast<const uint4 *>(nrp + nib0);
                    np1                       = *reinterpret_cast<const uint4 *>(nrp + nib1);
                    ns0                       = *reinterpret_cast<const uint16_t *>(nrp + sc0_o);
                    ns1                       = *reinterpret_cast<const uint16_t *>(nrp + sc1_o);
                }
                const int   dot0  = q4_0_dot32_s8(p0, x0_lo, x0_hi);
                const float dw0   = __half2float(__ushort_as_half(s0_h));
                const float v0    = dw0 * fmaf(float(dot0), dx0, off0);
                const int   dot1  = q4_0_dot32_s8(p1, x1_lo, x1_hi);
                const float dw1   = __half2float(__ushort_as_half(s1_h));
                const float part  = fmaf(dw1, fmaf(float(dot1), dx1, off1), v0);
                const float logit = q4_wave_sum(part);
                if (lane == 0) {
                    if constexpr (Screen) {
                        coarse[wave_row + r] = logit;
                    }
                    q4_0_merge_row<ComputeProb>(best_val, best_id, sum_exp, logit, wave_row + r);
                }
                p0   = np0;
                p1   = np1;
                s0_h = ns0;
                s1_h = ns1;
            }
        } else {
            for (int r = 0; r < 16; ++r) {
                const int row = wave_row + r;
                if (row >= head.rows) {
                    break;
                }
                const unsigned char * rp    = wbase + size_t(row) * 1152;
                const uint4           p0    = *reinterpret_cast<const uint4 *>(rp + nib0);
                const uint4           p1    = *reinterpret_cast<const uint4 *>(rp + nib1);
                const uint16_t        s0_h  = *reinterpret_cast<const uint16_t *>(rp + sc0_o);
                const uint16_t        s1_h  = *reinterpret_cast<const uint16_t *>(rp + sc1_o);
                const int             dot0  = q4_0_dot32_s8(p0, x0_lo, x0_hi);
                const float           dw0   = __half2float(__ushort_as_half(s0_h));
                const float           v0    = dw0 * fmaf(float(dot0), dx0, off0);
                const int             dot1  = q4_0_dot32_s8(p1, x1_lo, x1_hi);
                const float           dw1   = __half2float(__ushort_as_half(s1_h));
                const float           part  = fmaf(dw1, fmaf(float(dot1), dx1, off1), v0);
                const float           logit = q4_wave_sum(part);
                if (lane == 0) {
                    if constexpr (Screen) {
                        coarse[row] = logit;
                    }
                    q4_0_merge_row<ComputeProb>(best_val, best_id, sum_exp, logit, row);
                }
            }
        }

        __shared__ float   sv[8];
        __shared__ int32_t si[8];
        __shared__ float   ss[8];
        if (lane == 0) {
            sv[wave] = best_val;
            si[wave] = (best_id < head.prefix_rows) ? best_id : (best_id + head.skip_rows);
            if constexpr (ComputeProb) {
                ss[wave] = sum_exp;
            }
        }
        __syncthreads();
        if (wave == 0) {
            float   mx  = (lane < 8) ? sv[lane] : -INFINITY;
            int32_t id  = (lane < 8) ? si[lane] : 0;
            float   sum = (ComputeProb && lane < 8) ? ss[lane] : 0.0f;
#pragma unroll
            for (int m = 4; m; m >>= 1) {
                const float   ov = __shfl_xor(mx, m, 32);
                const int32_t oi = __shfl_xor(id, m, 32);
                if constexpr (ComputeProb) {
                    const float os     = __shfl_xor(sum, m, 32);
                    const float new_mx = fmaxf(mx, ov);
                    float       ns     = 0.0f;
                    if (mx > -INFINITY) {
                        ns += sum * expf(mx - new_mx);
                    }
                    if (ov > -INFINITY) {
                        ns += os * expf(ov - new_mx);
                    }
                    if (ov > mx || (ov == mx && oi < id)) {
                        id = oi;
                    }
                    mx  = new_mx;
                    sum = ns;
                } else {
                    if (ov > mx || (ov == mx && oi < id)) {
                        mx = ov;
                        id = oi;
                    }
                }
            }
            if (lane == 0) {
                part_val[chunk] = mx;
                part_idx[chunk] = id;
                if constexpr (ComputeProb) {
                    part_sum[chunk] = sum;
                }
            }
        }
        return;
    } else {
        // Multi-row T=2..4: zero-bank-conflict SoA LDS for Q8_1 activations (<= 10 KiB)
        // + 5-shuffle butterfly reduce-scatter across wave32.
        __shared__ uint32_t lds_x[T][8][64];
        __shared__ float    lds_dx[T][64];
        __shared__ float    lds_off[T][64];
        if (tid < T * 64) {
            const int    tok = tid >> 6;
            const int    blk = tid & 63;
            const auto * xp  = reinterpret_cast<const uint32_t *>(x_q8 + size_t(tok) * 2048 + size_t(blk) * 32);
            int          xs  = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t wv  = xp[i];
                lds_x[tok][i][blk] = wv;
                xs                 = __builtin_amdgcn_sudot4(true, 0x01010101u, true, wv, xs, false);
            }
            const float dx    = x_d[size_t(tok) * 64 + blk];
            lds_dx[tok][blk]  = dx;
            lds_off[tok][blk] = -8.0f * dx * float(xs);
        }
        __syncthreads();

        const int    b0      = lane;
        const int    b1      = lane + 32;
        const bool   hi16    = (lane >= 16);
        const bool   hi8     = ((lane & 15) >= 8);
        const int    bt_tok  = (T == 2) ? (lane >> 4) : (lane >> 3);
        const bool   bt_lead = (T == 2) ? ((lane & 15) == 0) : ((lane & 7) == 0 && bt_tok < T);
        const size_t nib0    = size_t(lane) * 16;
        const size_t nib1    = 512 + size_t(lane) * 16;
        const size_t sc0_o   = 1024 + size_t(lane) * 2;
        const size_t sc1_o   = 1088 + size_t(lane) * 2;

        float   best_val = -INFINITY;
        int32_t best_id  = 0;
        float   sum_exp  = 0.0f;

        auto eval_row = [&](uint4 p0, uint4 p1, uint16_t s0, uint16_t s1, int row) {
            const float dw0 = __half2float(__ushort_as_half(s0));
            const float dw1 = __half2float(__ushort_as_half(s1));
            float       pa[4]{};
#pragma unroll
            for (int t = 0; t < T; ++t) {
                uint32_t x0_lo[4], x0_hi[4], x1_lo[4], x1_hi[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    x0_lo[i] = lds_x[t][i][b0];
                    x0_hi[i] = lds_x[t][i + 4][b0];
                    x1_lo[i] = lds_x[t][i][b1];
                    x1_hi[i] = lds_x[t][i + 4][b1];
                }
                const int   dot0 = q4_0_dot32_s8(p0, x0_lo, x0_hi);
                const float v0   = dw0 * fmaf(float(dot0), lds_dx[t][b0], lds_off[t][b0]);
                const int   dot1 = q4_0_dot32_s8(p1, x1_lo, x1_hi);
                pa[t]            = fmaf(dw1, fmaf(float(dot1), lds_dx[t][b1], lds_off[t][b1]), v0);
            }
            float val;
            if constexpr (T == 2) {
                const float s16 = hi16 ? pa[0] : pa[1];
                const float k16 = hi16 ? pa[1] : pa[0];
                val             = k16 + __shfl_xor(s16, 16, 32);
                val += __shfl_xor(val, 8, 32);
                val += __shfl_xor(val, 4, 32);
                val += __shfl_xor(val, 2, 32);
                val += __shfl_xor(val, 1, 32);
            } else {
                const float s16_0 = hi16 ? pa[0] : pa[2];
                const float k16_0 = hi16 ? pa[2] : pa[0];
                const float b16_0 = k16_0 + __shfl_xor(s16_0, 16, 32);
                const float s16_1 = hi16 ? pa[1] : pa[3];
                const float k16_1 = hi16 ? pa[3] : pa[1];
                const float b16_1 = k16_1 + __shfl_xor(s16_1, 16, 32);
                const float s8    = hi8 ? b16_0 : b16_1;
                const float k8    = hi8 ? b16_1 : b16_0;
                val               = k8 + __shfl_xor(s8, 8, 32);
                val += __shfl_xor(val, 4, 32);
                val += __shfl_xor(val, 2, 32);
                val += __shfl_xor(val, 1, 32);
            }
            if (bt_lead) {
                if constexpr (Screen)
                    coarse[bt_tok * head.rows + row] = val;
                q4_0_merge_row<ComputeProb>(best_val, best_id, sum_exp, val, row);
            }
        };

        if (wave_row + 16 <= head.rows) {
            const unsigned char * rp = wbase + size_t(wave_row) * 1152;
            uint4                 p0 = *reinterpret_cast<const uint4 *>(rp + nib0);
            uint4                 p1 = *reinterpret_cast<const uint4 *>(rp + nib1);
            uint16_t              s0 = *reinterpret_cast<const uint16_t *>(rp + sc0_o);
            uint16_t              s1 = *reinterpret_cast<const uint16_t *>(rp + sc1_o);
#pragma unroll 1
            for (int r = 0; r < 16; ++r) {
                uint4    np0{}, np1{};
                uint16_t ns0 = 0, ns1 = 0;
                if (r + 1 < 16) {
                    const unsigned char * nrp = rp + size_t(r + 1) * 1152;
                    np0                       = *reinterpret_cast<const uint4 *>(nrp + nib0);
                    np1                       = *reinterpret_cast<const uint4 *>(nrp + nib1);
                    ns0                       = *reinterpret_cast<const uint16_t *>(nrp + sc0_o);
                    ns1                       = *reinterpret_cast<const uint16_t *>(nrp + sc1_o);
                }
                eval_row(p0, p1, s0, s1, wave_row + r);
                p0 = np0;
                p1 = np1;
                s0 = ns0;
                s1 = ns1;
            }
        } else {
            for (int r = 0; r < 16; ++r) {
                const int row = wave_row + r;
                if (row >= head.rows) {
                    break;
                }
                const unsigned char * rp = wbase + size_t(row) * 1152;
                const uint4           p0 = *reinterpret_cast<const uint4 *>(rp + nib0);
                const uint4           p1 = *reinterpret_cast<const uint4 *>(rp + nib1);
                const uint16_t        s0 = *reinterpret_cast<const uint16_t *>(rp + sc0_o);
                const uint16_t        s1 = *reinterpret_cast<const uint16_t *>(rp + sc1_o);
                eval_row(p0, p1, s0, s1, row);
            }
        }

        __shared__ float   sv[T][8];
        __shared__ int32_t si[T][8];
        __shared__ float   ss[T][8];
        if (bt_lead) {
            sv[bt_tok][wave] = best_val;
            si[bt_tok][wave] = (best_id < head.prefix_rows) ? best_id : (best_id + head.skip_rows);
            if constexpr (ComputeProb) {
                ss[bt_tok][wave] = sum_exp;
            }
        }
        __syncthreads();
        if (wave < T) {
            float   mx  = (lane < 8) ? sv[wave][lane] : -INFINITY;
            int32_t id  = (lane < 8) ? si[wave][lane] : 0;
            float   sum = (ComputeProb && lane < 8) ? ss[wave][lane] : 0.0f;
#pragma unroll
            for (int m = 4; m; m >>= 1) {
                const float   ov = __shfl_xor(mx, m, 32);
                const int32_t oi = __shfl_xor(id, m, 32);
                if constexpr (ComputeProb) {
                    const float os     = __shfl_xor(sum, m, 32);
                    const float new_mx = fmaxf(mx, ov);
                    float       ns     = 0.0f;
                    if (mx > -INFINITY) {
                        ns += sum * expf(mx - new_mx);
                    }
                    if (ov > -INFINITY) {
                        ns += os * expf(ov - new_mx);
                    }
                    if (ov > mx || (ov == mx && oi < id)) {
                        id = oi;
                    }
                    mx  = new_mx;
                    sum = ns;
                } else {
                    if (ov > mx || (ov == mx && oi < id)) {
                        mx = ov;
                        id = oi;
                    }
                }
            }
            if (lane == 0) {
                const int idx = wave * n_chunks + chunk;
                part_val[idx] = mx;
                part_idx[idx] = id;
                if constexpr (ComputeProb) {
                    part_sum[idx] = sum;
                }
            }
        }
    }
}

template <bool ComputeProb>
inline void dispatch_mtp_q4_0_head_argmax(CompactQ4Head  head,
                                          const int8_t * x_q8,
                                          const float *  x_d,
                                          float *        part_val,
                                          int32_t *      part_idx,
                                          float *        part_sum,
                                          int32_t *      out_id,
                                          float *        out_prob,
                                          int            n_tokens,
                                          hipStream_t    stream) {
    const int chunks = head.chunks();
    for (int off = 0; off < n_tokens; off += 4) {
        const int      t  = std::min(4, n_tokens - off);
        const int8_t * q  = x_q8 + size_t(off) * 2048;
        const float *  xd = x_d + size_t(off) * 64;
        float *        pv = part_val + size_t(off) * chunks;
        int32_t *      pi = part_idx + size_t(off) * chunks;
        float *        ps = ComputeProb ? (part_sum + size_t(off) * chunks) : nullptr;
        if (t == 1) {
            qwen4_mtp_q4_0_head_argmax_kernel<1, ComputeProb><<<chunks, 256, 0, stream>>>(head, q, xd, pv, pi, ps);
        } else if (t == 2) {
            qwen4_mtp_q4_0_head_argmax_kernel<2, ComputeProb><<<chunks, 256, 0, stream>>>(head, q, xd, pv, pi, ps);
        } else if (t == 3) {
            qwen4_mtp_q4_0_head_argmax_kernel<3, ComputeProb><<<chunks, 256, 0, stream>>>(head, q, xd, pv, pi, ps);
        } else {
            qwen4_mtp_q4_0_head_argmax_kernel<4, ComputeProb><<<chunks, 256, 0, stream>>>(head, q, xd, pv, pi, ps);
        }
    }
    qwen4_argmax_stage2_kernel<ComputeProb><<<n_tokens, 256, 0, stream>>>(
        part_val, part_idx, out_id, chunks, ComputeProb ? part_sum : nullptr, ComputeProb ? out_prob : nullptr);
}

// Solo greedy proposals: retain the compact head (including its control
// tail) and score an additional contiguous range without duplicating weights.
inline void dispatch_extended_draft(CompactQ4Head  base,
                                    CompactQ4Head  extra,
                                    const int8_t * q,
                                    const float *  xd,
                                    float *        pv,
                                    int32_t *      pi,
                                    int32_t *      out,
                                    hipStream_t    stream) {
    const int n = base.chunks();
    qwen4_mtp_q4_0_head_argmax_kernel<1, false><<<n, 256, 0, stream>>>(base, q, xd, pv, pi, nullptr);
    qwen4_mtp_q4_0_head_argmax_kernel<1, false>
        <<<extra.chunks(), 256, 0, stream>>>(extra, q, xd, pv + n, pi + n, nullptr);
    qwen4_argmax_stage2_kernel<false><<<1, 256, 0, stream>>>(pv, pi, out, n + extra.chunks());
}

// Greedy verification only. See docs/history/14-16-kernels/phase15-screen.md for the error budget.
struct TargetScreen {
    CompactQ4Head bank{};
    float *       radius    = nullptr;
    uint8_t *     open      = nullptr;
    float *       scratch   = nullptr;  // [T,T] gathered scores followed by T activation norms
    int32_t *     list      = nullptr;  // count followed by up to bank.rows original IDs
    bool          three_bit = false;
    bool          wide      = false;
};

__global__ void screen_q8_norm(const int8_t * q, const float * d, float * norms, int32_t * list) {
    const int lane = threadIdx.x;
    float     ss   = 0;
    for (int g = lane; g < 64; g += 32) {
        const int      b    = blockIdx.x * 64 + g;
        const float    s    = fabsf(d[b]);
        // Bit test also catches subnormal scales in flush-to-zero mode.
        const unsigned bits = __float_as_uint(d[b]) & 0x7fffffff;
        if (bits && (bits < __float_as_uint(0x1p-40f) || bits > __float_as_uint(0x1p40f))) {
            ss = INFINITY;
        }
        int sq = 0;
        for (int j = 0; j < 32; ++j) {
            const int v = q[b * 32 + j];
            sq += v * v;
        }
        ss += s * s * float(sq);
    }
    ss = q4_wave_sum(ss);
    if (!lane) {
        norms[blockIdx.x] = sqrtf(ss) * (1.f + 0x1p-14f);
        if (list && !blockIdx.x) {
            list[0] = 0;
        }
    }
}

template <int T> __global__ void screen_candidates(TargetScreen screen, const float * coarse) {
    const int i    = blockIdx.x * blockDim.x + threadIdx.x;
    bool      keep = false;
    if (i < screen.bank.rows) {
        for (int t = 0; t < T; ++t) {
            const float a = screen.scratch[t * T + t];
            const float x = screen.scratch[T * T + t];
            const float c = coarse[t * screen.bank.rows + i];
            // One RN operation is monotone against the representable anchor.
            const float u = fmaf(screen.radius[i], x, c);
            keep |= !isfinite(a) || !isfinite(c) || !isfinite(u) || !(u < a);
        }
        if (screen.open) {
            screen.open[i] = keep;
        }
    }
    if (screen.list) {
        const unsigned bits = __ballot(keep);
        const unsigned lane = threadIdx.x & 31;
        int            base = 0;
        if (!lane && bits) {
            base = atomicAdd(screen.list, __popc(bits));
        }
        base = __shfl(base, 0);
        if (keep) {
            screen.list[1 + base + __popc(bits & ((1u << lane) - 1))] = i;
        }
    }
}

// One wave per 16 vocabulary rows. Accumulate both halves in integer
// before applying each group's scales. See docs/history/22-23-fusion/phase23-493.md.
__global__ void wide_filter_scores(const unsigned char * bank,
                                   const int8_t *        q,
                                   const float *         d,
                                   float *               out,
                                   int                   rows) {
    const int lane = threadIdx.x % 32, col = lane % 16, hw = lane / 16, tile = blockIdx.x * 4 + threadIdx.x / 32;
    if (tile * 16 >= rows) {
        return;
    }
    float sum[4] = {};
#pragma unroll 4
    for (int g = 0; g < 64; g++) {
        const auto base = bank + (tile * 16 + g / 4) * kWideFilterStride;
        const bool four = g % 4 < 2;
        auto       p    = reinterpret_cast<const unsigned *>(base + wide_filter_offset(g % 4));
        Q4WmmaI8   dot  = {};
#pragma unroll
        for (int i = 0; i < 2; i++) {
            auto     a = *reinterpret_cast<const Q4WmmaI4 *>(q + ((col % 8) * 64 + g) * 32 + i * 16);
            Q4WmmaI4 b;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned code = four ? (p[col + 16 * (2 * i + j % 2)] >> (j / 2 * 4)) & 0x0f0f0f0fu :
                                       ((p[col + 16 * i] >> (j * 2)) & 0x03030303u) |
                                           (((p[col + 32] >> (4 * i + j)) & 0x01010101u) << 2);
                b[j]          = ((code | 0x80808080u) - (four ? 0x08080808u : 0x04040404u)) ^ 0x80808080u;
            }
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, dot, false);
        }
        const float s = filter_scale(base[kWideFilterStride - 64 + g % 4 * 16 + col]);
        for (int k = 0; k < 4; k++) {
            sum[k] += s * (d[(2 * k + hw) * 64 + g] * float(dot[k]));
        }
    }
    if (tile * 16 + col < rows) {
        for (int k = 0; k < 4; k++) {
            out[(2 * k + hw) * rows + tile * 16 + col] = sum[k];
        }
    }
}

// Width eight uses the dense WMMA accumulation order for both anchor
// and final scores. The survivor count stays on the device for graph replay.
inline void screen_wide_target(TargetScreen   screen,
                               Matrix         w,
                               const int8_t * q,
                               const float *  d,
                               float *        logits,
                               float *        pv,
                               int32_t *      pi,
                               int32_t *      ids,
                               hipStream_t    stream) {
    constexpr int T = 8;
    wide_filter_scores<<<(w.rows + 63) / 64, 128, 0, stream>>>(static_cast<const unsigned char *>(screen.bank.data), q,
                                                               d, logits, w.rows);
    qwen4_argmax_stage1_kernel<<<dim3(128, T), 256, 0, stream>>>(logits, pv, pi, w.rows);
    qwen4_argmax_stage2_kernel<<<T, 256, 0, stream>>>(pv, pi, ids, 128);
    Matrix anchors = w;
    anchors.rows   = T;
    qwen4_q6k_wmma_kernel<false, true><<<1, 64, 0, stream>>>(anchors, q, d, screen.scratch, T, ids);
    screen_q8_norm<<<T, 32, 0, stream>>>(q, d, screen.scratch + T * T, screen.list);
    screen_candidates<T><<<(w.rows + 255) / 256, 256, 0, stream>>>(screen, logits);
    qwen4_q6k_wmma_kernel<false, true>
        <<<(w.rows + 31) / 32, 64, 0, stream>>>(w, q, d, logits, T, screen.list + 1, screen.list);
    qwen4_argmax_stage1_kernel<false, true><<<dim3(128, T), 256, 0, stream>>>(logits, pv, pi, w.rows, screen.list);
    qwen4_argmax_stage2_kernel<<<T, 256, 0, stream>>>(pv, pi, ids, 128);
}

template <int T>
inline void screen_target(TargetScreen   screen,
                          Matrix         w,
                          const int8_t * q,
                          const float *  d,
                          float *        logits,
                          float *        pv,
                          int32_t *      pi,
                          int32_t *      ids,
                          hipStream_t    stream) {
    const int chunks = screen.bank.chunks();
    if (screen.three_bit) {
        filter_scores<T><<<(w.rows + 31) / 32, 128, 0, stream>>>(static_cast<const unsigned char *>(screen.bank.data),
                                                                 q, d, logits, w.rows);
        qwen4_argmax_stage1_kernel<<<dim3(128, T), 256, 0, stream>>>(logits, pv, pi, w.rows);
        qwen4_argmax_stage2_kernel<<<T, 256, 0, stream>>>(pv, pi, ids, 128);
    } else {
        qwen4_mtp_q4_0_head_argmax_kernel<T, false, true>
            <<<chunks, 256, 0, stream>>>(screen.bank, q, d, pv, pi, nullptr, logits);
        qwen4_argmax_stage2_kernel<<<T, 256, 0, stream>>>(pv, pi, ids, chunks);
    }
    Matrix anchors = w;
    anchors.rows   = T;
    qwen4_q6k_gemv_kernel<T, true><<<1, 128, 0, stream>>>(anchors, q, d, screen.scratch, ids);
    screen_q8_norm<<<T, 32, 0, stream>>>(q, d, screen.scratch + T * T, screen.list);
    screen_candidates<T><<<(w.rows + 255) / 256, 256, 0, stream>>>(screen, logits);
    if (screen.list) {
        // Reuse coarse scratch (at least 128 slots per query for argmax).
        const int parts = chunks >= 1024 ? 1024 : 128;
        // The three-bit filter only requires 128 coarse parts. The logits
        // buffer is dead after compaction and fits both arrays at full size.
        if (screen.three_bit && w.rows >= 2 * parts) {
            pv = logits;
            pi = reinterpret_cast<int32_t *>(logits + T * parts);
        }
        q6k_greedy_parts<T><<<parts / 4, 128, 0, stream>>>(w, q, d, pv, pi, screen.list);
        qwen4_argmax_stage2_kernel<<<T, 256, 0, stream>>>(pv, pi, ids, parts);
        return;
    }
    qwen4_q6k_gemv_kernel<T, false, true>
        <<<(w.rows + 3) / 4, 128, 0, stream>>>(w, q, d, logits, nullptr, 0, screen.open);
}

__global__ __launch_bounds__(32) void qwen4_scatter_draft_tokens_kernel(const int32_t * __restrict__ src,
                                                                        int32_t * __restrict__ dst,
                                                                        DraftOffsets offsets,
                                                                        int          n) {
    const int r = int(threadIdx.x);
    if (r < n) {
        dst[offsets.dst[r]] = src[r];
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
struct DraftInputs {
    const float * hidden[4];
    int           token_row[4];
};

template <bool Packed = false>
__global__ __launch_bounds__(256) void qwen4_mtp_eh_prep_kernel(const float * __restrict__ emb,
                                                                const float * __restrict__ res_hc,
                                                                const float * __restrict__ enorm,
                                                                const float * __restrict__ hnorm,
                                                                int8_t * __restrict__ eh_q8,
                                                                float * __restrict__ eh_d,
                                                                float           eps,
                                                                Matrix          embedding = {},
                                                                const int32_t * tokens    = nullptr,
                                                                DraftInputs     inputs    = {}) {
    const unsigned char * iq = nullptr;
    if constexpr (Packed) {
        const int row   = blockIdx.y;
        const int token = tokens[inputs.token_row[row]];
        iq              = static_cast<const unsigned char *>(embedding.data) + size_t(token) * (kDim / 32) * 18;
        res_hc          = inputs.hidden[row];
        eh_q8 += row * kHC * 4096;
        eh_d += row * kHC * 128;
    }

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
        if constexpr (Packed) {
            const auto *   block = iq + (idx / 32) * 18;
            const unsigned byte  = block[2 + (lane & 15)];
            ev[i]                = q4_half_at(block) * float(kIQ4NLDev[lane < 16 ? byte & 15 : byte >> 4]);
        } else {
            ev[i] = emb[idx];
        }
        hv[i] = res_hc[size_t(s) * kDim + idx];
        sse   = fmaf(ev[i], ev[i], sse);
        ssh   = fmaf(hv[i], hv[i], ssh);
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
