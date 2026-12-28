#include "gdn_wave.hpp"
#include "prefill_gdn.hpp"

#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace gungnir {
namespace {

using H16 = _Float16 __attribute__((ext_vector_type(16)));
using F8  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float sum32(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        v += __shfl_xor(v, m, 32);
    }
    return v;
}

__device__ __forceinline__ float scale_rms(const float * x, float eps) {
    __shared__ float sums[32];
    float            s = 0;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        s += x[i] * x[i];
    }
    s              = sum32(s);
    const int lane = threadIdx.x & 31;
    if (!lane) {
        sums[threadIdx.x >> 5] = s;
    }
    __syncthreads();
    s       = lane < int(blockDim.x >> 5) ? sums[lane] : 0.f;
    s       = sum32(s);
    float r = rsqrtf(s / 128.f + eps);
    __syncthreads();
    return r;
}

__device__ __forceinline__ float silu(float x) {
    return x / (1.f + expf(-x));
}

__device__ __forceinline__ uint32_t pack_bf16x2_rne(float a, float b) {
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    ua += 0x7FFFu + ((ua >> 16) & 1u);
    ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Fused causal conv1d (width=4) + SiLU + Q/K per-head L2/RMS normalization.
// Launch only the Q/K heads. Keep the original conditional normalization:
// specializing away the V branch changed FP32 results on gfx1151.
__global__ __launch_bounds__(128) void conv_norm_parallel(int n,
                                                          int qk_chs,
                                                          int rows,
                                                          const float * __restrict__ x,
                                                          const float * __restrict__ w,
                                                          const float * __restrict__ history,
                                                          float * __restrict__ out,
                                                          float eps_div_128,
                                                          float scale) {
    __shared__ float wsum[4];
    const int        blk = blockIdx.x;
    const int        ch  = blk * 128 + threadIdx.x;
    const int        t0  = blockIdx.y * 64;
    if (ch >= n || t0 >= rows) {
        return;
    }
    const int    t1    = min(rows, t0 + 64);
    const bool   is_qk = (blk * 128 < qk_chs);
    const int    lane  = threadIdx.x & 31;
    const int    wave  = threadIdx.x >> 5;
    const float4 cw    = *reinterpret_cast<const float4 *>(w + ch * 4);
    float        h0    = (t0 >= 3) ? x[size_t(t0 - 3) * n + ch] : history[ch * 3 + t0];
    float        h1    = (t0 >= 2) ? x[size_t(t0 - 2) * n + ch] : history[ch * 3 + t0 + 1];
    float        h2    = (t0 >= 1) ? x[size_t(t0 - 1) * n + ch] : history[ch * 3 + t0 + 2];

    for (int t = t0; t < t1; ++t) {
        const float cur = x[size_t(t) * n + ch];
        float       s   = fmaf(cur, cw.w, fmaf(h2, cw.z, fmaf(h1, cw.y, h0 * cw.x)));
        s               = silu(s);
        if (is_qk) {
            const float sq = sum32(s * s);
            if (!lane) {
                wsum[wave] = sq;
            }
            __syncthreads();
            const float tot = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
            s               = scale * (rsqrtf(tot / 128.f + eps_div_128) * s);
            __syncthreads();
        }
        // The scan now computes V directly from the projection.
        if (is_qk) {
            reinterpret_cast<_Float16 *>(out)[t * qk_chs + ch] = static_cast<_Float16>(s);
        } else {
            out[rows * (qk_chs / 2) + t * (n - qk_chs) + ch - qk_chs] = s;
        }
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
}

__global__ void conv_update_history(int n, int rows, const float * x, float * history) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= n) {
        return;
    }
    float h0 = history[ch * 3 + 0];
    float h1 = history[ch * 3 + 1];
    float h2 = history[ch * 3 + 2];
    for (int j = 0; j < 3; ++j) {
        const int r         = rows - 3 + j;
        history[ch * 3 + j] = r < 0 ? (r == -3 ? h0 : r == -2 ? h1 : h2) : x[size_t(r) * n + ch];
    }
}

__global__ void conv(int n, int width, int rows, const float * x, const float * w, float * history, float * out) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= n) {
        return;
    }
    if (width == 4) {
        const float w0 = w[ch * 4 + 0];
        const float w1 = w[ch * 4 + 1];
        const float w2 = w[ch * 4 + 2];
        const float w3 = w[ch * 4 + 3];
        float       h0 = history[ch * 3 + 0];
        float       h1 = history[ch * 3 + 1];
        float       h2 = history[ch * 3 + 2];
        for (int t = 0; t < rows; ++t) {
            const float cur         = x[size_t(t) * n + ch];
            float       s           = h0 * w0;
            s                       = fmaf(h1, w1, s);
            s                       = fmaf(h2, w2, s);
            s                       = fmaf(cur, w3, s);
            out[size_t(t) * n + ch] = silu(s);
            h0                      = h1;
            h1                      = h2;
            h2                      = cur;
        }
        history[ch * 3 + 0] = h0;
        history[ch * 3 + 1] = h1;
        history[ch * 3 + 2] = h2;
        return;
    }
    for (int t = 0; t < rows; ++t) {
        float s = 0;
        for (int j = 0; j < width - 1; ++j) {
            int   r = t - (width - 1) + j;
            float v = r < 0 ? history[ch * (width - 1) + r + width - 1] : x[size_t(r) * n + ch];
            s += v * w[ch * width + j];
        }
        s += x[size_t(t) * n + ch] * w[ch * width + width - 1];
        out[size_t(t) * n + ch] = silu(s);
    }
    for (int j = 0; j < width - 1; ++j) {
        int r                         = rows - (width - 1) + j;
        history[ch * (width - 1) + j] = r < 0 ? history[ch * (width - 1) + r + width - 1] : x[size_t(r) * n + ch];
    }
}

__global__ void normalize(float * x, int n, float eps, float scale) {
    x += size_t(blockIdx.y) * n + blockIdx.x * 128;
    float r = scale_rms(x, eps / 128.f);
    if (threadIdx.x < 128) {
        x[threadIdx.x] = scale * (r * x[threadIdx.x]);
    }
}

// Exact FP32 head-tiled scan (used for rows <= 64 to keep exact unit-test parity).
__global__ __launch_bounds__(256) void scan_head_tiled(GDNConfig     c,
                                                       int           rows,
                                                       const float * qkv,
                                                       const float * alpha,
                                                       const float * beta,
                                                       const float * dt,
                                                       const float * decay,
                                                       float *       state,
                                                       float *       raw,
                                                       float         scale) {
    constexpr int    TChunk = 16;
    __shared__ float q_s[TChunk][128];
    __shared__ float k_s[TChunk][128];
    __shared__ float g_s[TChunk];
    __shared__ float b_s[TChunk];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int h    = blockIdx.x >> 1;
    const int half = blockIdx.x & 1;
    if (h >= c.value_heads) {
        return;
    }
    const int   kh    = h % c.key_heads;
    const int   nv    = c.value_heads * 128;
    const int   n     = 2 * c.key_heads * 128 + nv;
    const int   col0  = h * 128 + half * 64 + wave * 8;
    const int   q_off = kh * 128;
    const int   k_off = (c.key_heads + kh) * 128;
    const int   v_off = 2 * c.key_heads * 128 + col0;
    const float dth   = dt[h];
    const float dech  = decay[h];

    float s[8][4];
#pragma unroll
    for (int col = 0; col < 8; ++col) {
        const float * sp = state + size_t(col0 + col) * 128 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[col][j] = sp[j * 32];
        }
    }

    for (int t0 = 0; t0 < rows; t0 += TChunk) {
        const int cnt = (rows - t0 < TChunk) ? (rows - t0) : TChunk;
        for (int idx = tid; idx < cnt * 32; idx += 256) {
            const int    lt                           = idx >> 5;
            const int    d4                           = (idx & 31) << 2;
            const size_t base                         = size_t(t0 + lt) * n;
            *reinterpret_cast<float4 *>(&q_s[lt][d4]) = *reinterpret_cast<const float4 *>(qkv + base + q_off + d4);
            *reinterpret_cast<float4 *>(&k_s[lt][d4]) = *reinterpret_cast<const float4 *>(qkv + base + k_off + d4);
        }
        if (tid < cnt) {
            const int   t        = t0 + tid;
            const float a        = alpha[t * c.value_heads + h] + dth;
            const float softplus = a > 20.f ? a : logf(1.f + expf(a));
            g_s[tid]             = expf(softplus * dech);
            b_s[tid]             = 1.f / (1.f + expf(-beta[t * c.value_heads + h]));
        }
        __syncthreads();

        for (int lt = 0; lt < cnt; ++lt) {
            const float g = g_s[lt];
            const float b = b_s[lt];
            float       kv[4], qv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                kv[j] = k_s[lt][lane + j * 32];
                qv[j] = q_s[lt][lane + j * 32];
            }
            const float * vp = qkv + size_t(t0 + lt) * n + v_off;
            float *       rp = raw + size_t(t0 + lt) * nv + col0;

#pragma unroll
            for (int col = 0; col < 8; ++col) {
                float pred = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    pred = fmaf(s[col][j], kv[j], pred);
                }
                pred              = gdn_wave_sum(pred);
                const float delta = (vp[col] - g * pred) * b;
                float       res   = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s[col][j] = fmaf(g, s[col][j], kv[j] * delta);
                    res       = fmaf(s[col][j], qv[j], res);
                }
                res = gdn_wave_sum(res);
                if (!lane) {
                    rp[col] = res * scale;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int col = 0; col < 8; ++col) {
        float * sp = state + size_t(col0 + col) * 128 + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sp[j * 32] = s[col][j];
        }
    }
}

// ============================================================================
// Persistent-State WY-Chunked (C=16) Fused Scan + RMSNorm + SiLU(z) Gate
// 1 CTA per head (32 CTAs <= 40 CUs -> single wave, zero tail!), 512 threads (16 waves: 8 V x 2 K).
// State S[128][128] stays 100% resident in FP32 registers (32 VGPRs/lane).
// Fuses 128-dim RMSNorm + nw * SiLU(z) + direct BF16/FP32 output -> zero raw buffer & zero gate launch!
// ============================================================================
template <bool SigmoidGate = false> __device__ __forceinline__ float gdn_gate_act(float x) {
    if constexpr (SigmoidGate) {
        return 1.f / (1.f + expf(-x));
    } else {
        return x / (1.f + expf(-x));
    }
}

// Evaluate the four FP32 V taps in the same order as Q and K.
__device__ __forceinline__ float4 conv_values(const float * cw, int ch, const float4 * tap) {
    const auto * w     = reinterpret_cast<const float4 *>(cw + ch * 4);
    auto         apply = [](float4 k, float a, float b, float c, float d) {
        return silu(fmaf(d, k.w, fmaf(c, k.z, fmaf(b, k.y, a * k.x))));
    };
    return make_float4(
        apply(w[0], tap[0].x, tap[1].x, tap[2].x, tap[3].x), apply(w[1], tap[0].y, tap[1].y, tap[2].y, tap[3].y),
        apply(w[2], tap[0].z, tap[1].z, tap[2].z, tap[3].z), apply(w[3], tap[0].w, tap[1].w, tap[2].w, tap[3].w));
}

template <bool SigmoidGate = false, bool Compact = false>
__global__ __launch_bounds__(512, 1) void scan_and_gate_v128_c16(GDNConfig c,
                                                                 int       rows,
                                                                 const float * __restrict__ qkv,
                                                                 const float * __restrict__ z,
                                                                 const float * __restrict__ alpha,
                                                                 const float * __restrict__ beta,
                                                                 const float * __restrict__ dt,
                                                                 const float * __restrict__ decay,
                                                                 const float * __restrict__ nw,
                                                                 float * __restrict__ state,
                                                                 float * __restrict__ out_f32,
                                                                 uint16_t * __restrict__ out_bf16,
                                                                 float         scale,
                                                                 float         eps,
                                                                 bool          pack_bf16,
                                                                 int           packed_rows = 0,
                                                                 const float * input       = nullptr,
                                                                 const float * cw          = nullptr,
                                                                 const float * history     = nullptr) {
    constexpr int       C = 16;
    __shared__ _Float16 k_s[C][136];   // 4352 B
    __shared__ _Float16 q_s[C][136];   // 4352 B
    __shared__ float    sk_f[C][132];  // 8448 B (coalesced [t][lv])
    __shared__ float    sq_f[C][132];  // 8448 B

    __shared__ struct {
        float    raw[C + 3][132];
        float    inv[C][20];        // 1280 B
        float    pmat[C][20];       // 1280 B
        _Float16 delta_h[128][24];  // 6144 B
        _Float16 k_t[128][24];      // 6144 B
    } solve;

    __shared__ float g_s[C], b_s[C], pref_s[C], carry_s[C];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;   // 0..15
    const int wv   = wave >> 1;  // 0..7 -> 16 V-rows each
    const int wk   = wave & 1;   // 0..1 -> 64 K-cols each
    const int h    = int(blockIdx.x);
    if (h >= c.value_heads) {
        return;
    }

    const int    kh    = h % c.key_heads;
    const int    nv    = c.value_heads * 128;
    const int    n     = 2 * c.key_heads * 128 + nv;
    const int    v0    = h * 128;
    const int    q_off = kh * 128;
    const int    k_off = (c.key_heads + kh) * 128;
    const int    v_off = 2 * c.key_heads * 128 + v0;
    const float  dth   = dt[h];
    const float  dech  = decay[h];
    const float4 nw4   = *reinterpret_cast<const float4 *>(nw + lane * 4);

    // Accumulate the transpose of the carry update: each lane now owns one V
    // channel and alternating K columns. Global checkpoints remain [V][K].
    F8        s_reg[4];
    const int k_lane = lane & 15;
    const int parity = lane >> 4;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_reg[kt][e] = state[size_t(v0 + wv * 16 + k_lane) * 128 + wk * 64 + kt * 16 + 2 * e + parity];
        }
    }

    for (int t0 = 0; t0 < rows; t0 += C) {
        const int cnt = (rows - t0 < C) ? (rows - t0) : C;
        {
            const int lt = tid >> 5, d4 = (tid & 31) << 2;
            __half2 * qd = reinterpret_cast<__half2 *>(&q_s[lt][d4]);
            __half2 * kd = reinterpret_cast<__half2 *>(&k_s[lt][d4]);
            if (lt < cnt && Compact) {
                const auto * p                 = reinterpret_cast<const _Float16 *>(qkv) + (t0 + lt) * (n - nv) + d4;
                *reinterpret_cast<uint2 *>(qd) = *reinterpret_cast<const uint2 *>(p + q_off);
                *reinterpret_cast<uint2 *>(kd) = *reinterpret_cast<const uint2 *>(p + k_off);
            } else if (lt < cnt) {
                const size_t base = size_t(t0 + lt) * n;
                const float4 qv   = *reinterpret_cast<const float4 *>(qkv + base + q_off + d4);
                const float4 kv   = *reinterpret_cast<const float4 *>(qkv + base + k_off + d4);
                qd[0]             = __floats2half2_rn(qv.x, qv.y);
                qd[1]             = __floats2half2_rn(qv.z, qv.w);
                kd[0]             = __floats2half2_rn(kv.x, kv.y);
                kd[1]             = __floats2half2_rn(kv.z, kv.w);
            } else {
                qd[0] = __floats2half2_rn(0.f, 0.f);
                qd[1] = __floats2half2_rn(0.f, 0.f);
                kd[0] = __floats2half2_rn(0.f, 0.f);
                kd[1] = __floats2half2_rn(0.f, 0.f);
            }
        }
        if (tid < C) {
            if (tid < cnt) {
                const int   t        = t0 + tid;
                const float a        = alpha[t * c.value_heads + h] + dth;
                const float softplus = a > 20.f ? a : logf(1.f + expf(a));
                g_s[tid]             = expf(softplus * dech);
                b_s[tid]             = 1.f / (1.f + expf(-beta[t * c.value_heads + h]));
            } else {
                g_s[tid] = 1.f;
                b_s[tid] = 0.f;
            }
        }
        __syncthreads();

        if (tid < C) {
            float pref = 1.f, car = 1.f;
            for (int j = 0; j <= tid; ++j) {
                pref *= g_s[j];
            }
            for (int j = tid + 1; j < cnt; ++j) {
                car *= g_s[j];
            }
            pref_s[tid]  = pref;
            carry_s[tid] = tid < cnt ? car : 0.f;
        }

        {
            F8 sk_acc = {}, sq_acc = {};
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                // Exchange even and odd K pairs across half-waves to build the
                // same state row for both products without an LDS round trip.
                H16 a;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    __half2 h     = __floats2half2_rn(s_reg[ks / 16][2 * i], s_reg[ks / 16][2 * i + 1]);
                    __half2 other = __builtin_bit_cast(__half2, __shfl_xor(__builtin_bit_cast(unsigned, h), 16, 32));
                    auto    even = parity ? other : h, odd = parity ? h : other;
                    a[4 * i]     = __builtin_bit_cast(_Float16, even.x);
                    a[4 * i + 1] = __builtin_bit_cast(_Float16, odd.x);
                    a[4 * i + 2] = __builtin_bit_cast(_Float16, even.y);
                    a[4 * i + 3] = __builtin_bit_cast(_Float16, odd.y);
                }
                const H16 bk = *reinterpret_cast<const H16 *>(&k_s[k_lane][wk * 64 + ks]);
                const H16 bq = *reinterpret_cast<const H16 *>(&q_s[k_lane][wk * 64 + ks]);
                sk_acc       = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bk, sk_acc);
                sq_acc       = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bq, sq_acc);
            }
            if (wk == 0) {
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    sk_f[k_lane][wv * 16 + 2 * e + parity] = sk_acc[e];
                    sq_f[k_lane][wv * 16 + 2 * e + parity] = sq_acc[e];
                }
            }
            __syncthreads();
            if (wk == 1) {
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    sk_f[k_lane][wv * 16 + 2 * e + parity] += sk_acc[e];
                    sq_f[k_lane][wv * 16 + 2 * e + parity] += sq_acc[e];
                }
            }
        }
        // Stage one raw V row per wave plus the three preceding rows.
        // The barrier after the auxiliary products publishes all four taps.
        if constexpr (Compact) {
            const int ch = v_off + lane * 4;
            if (wave < cnt) {
                *reinterpret_cast<float4 *>(&solve.raw[wave + 3][lane * 4]) =
                    *reinterpret_cast<const float4 *>(input + (t0 + wave) * n + ch);
            }
            if (wave < 3) {
                float4 head;
                if (t0) {
                    head = *reinterpret_cast<const float4 *>(input + (t0 + wave - 3) * n + ch);
                } else {
                    head = make_float4(history[ch * 3 + wave], history[ch * 3 + wave + 3], history[ch * 3 + wave + 6],
                                       history[ch * 3 + wave + 9]);
                }
                *reinterpret_cast<float4 *>(&solve.raw[wave][lane * 4]) = head;
            }
        }
        F8 aux_acc = {};
        if (wave == 0) {
#pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                const H16 ka = *reinterpret_cast<const H16 *>(&k_s[k_lane][ks]);
                aux_acc      = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka, ka, aux_acc);
            }
        } else if (wave == 1) {
#pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                const H16 qa = *reinterpret_cast<const H16 *>(&q_s[k_lane][ks]);
                const H16 kb = *reinterpret_cast<const H16 *>(&k_s[k_lane][ks]);
                aux_acc      = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, aux_acc);
            }
        }
        __syncthreads();

        if (wave < 2) {
            // Each lane advances two rows at a time in the same column.
            // Extend the product in token order without dividing prefixes.
            float rel = 1.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = 2 * e + parity, j = k_lane;
                if (j + 1 < t) {
                    rel *= g_s[t - 1];
                }
                if (j < t) {
                    rel *= g_s[t];
                }
                if (wave == 0) {
                    const float l   = t < cnt && j < t ? b_s[t] * rel * aux_acc[e] : 0.f;
                    solve.inv[t][j] = (t == j) ? 1.f : -l;
                } else {
                    solve.pmat[t][j] = t < cnt && j <= t ? rel * aux_acc[e] * scale : 0.f;
                }
            }
        }
        for (int idx = tid; idx < 128 * C; idx += 512) {
            solve.k_t[idx >> 4][idx & 15] = k_s[idx & 15][idx >> 4];
        }

        float4 raw_init = make_float4(0.f, 0.f, 0.f, 0.f);
        {
            const int t = wave, lv4 = lane * 4;
            if (t < cnt) {
                float4 vv;
                if constexpr (Compact) {
                    float4 tap[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        tap[j] = *reinterpret_cast<const float4 *>(&solve.raw[t + j][lv4]);
                    }
                    vv = conv_values(cw, v_off + lv4, tap);
                } else {
                    vv = *reinterpret_cast<const float4 *>(qkv + (t0 + t) * n + v_off + lv4);
                }
                const float4 sk = *reinterpret_cast<const float4 *>(&sk_f[t][lv4]);
                const float4 sq = *reinterpret_cast<const float4 *>(&sq_f[t][lv4]);
                const float  bt = b_s[t], pt = pref_s[t], ps = pt * scale;
                *reinterpret_cast<float4 *>(&sk_f[t][lv4]) = make_float4(
                    bt * (vv.x - pt * sk.x), bt * (vv.y - pt * sk.y), bt * (vv.z - pt * sk.z), bt * (vv.w - pt * sk.w));
                raw_init = make_float4(ps * sq.x, ps * sq.y, ps * sq.z, ps * sq.w);
            } else {
                *reinterpret_cast<float4 *>(&sk_f[t][lv4]) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();

        if (wave == 0) {
            // Both half-waves hold identical columns. Read the pivot once from
            // the low half before updating earlier columns in the original FMA order.
            float col[C];
#pragma unroll
            for (int t = 1; t < C; ++t) {
                col[t] = solve.inv[t][k_lane];
            }
#pragma unroll
            for (int piv = 1; piv < C - 1; ++piv) {
#pragma unroll
                for (int t = piv + 1; t < C; ++t) {
                    const float a = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(col[t]), piv));
                    if (k_lane < piv) {
                        col[t] = fmaf(a, col[piv], col[t]);
                    }
                }
            }
            if (lane < C) {
#pragma unroll
                for (int t = 2; t < C; ++t) {
                    solve.inv[t][lane] = col[t];
                }
            }
        }
        __syncthreads();

        {
            const int t = wave, lv4 = lane * 4;
            float     d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            if (t < cnt) {
                for (int j = 0; j <= t; ++j) {
                    const float  a  = solve.inv[t][j];
                    const float4 yv = *reinterpret_cast<const float4 *>(&sk_f[j][lv4]);
                    d0              = fmaf(a, yv.x, d0);
                    d1              = fmaf(a, yv.y, d1);
                    d2              = fmaf(a, yv.z, d2);
                    d3              = fmaf(a, yv.w, d3);
                }
            }
            *reinterpret_cast<float4 *>(&sq_f[t][lv4]) = make_float4(d0, d1, d2, d3);
            const float ct                             = carry_s[t];
            solve.delta_h[lv4 + 0][t]                  = static_cast<_Float16>(ct * d0);
            solve.delta_h[lv4 + 1][t]                  = static_cast<_Float16>(ct * d1);
            solve.delta_h[lv4 + 2][t]                  = static_cast<_Float16>(ct * d2);
            solve.delta_h[lv4 + 3][t]                  = static_cast<_Float16>(ct * d3);
        }
        __syncthreads();

        {
            const int t = wave, lv4 = lane * 4;
            if (t < cnt) {
                float r0 = raw_init.x, r1 = raw_init.y, r2 = raw_init.z, r3 = raw_init.w;
                for (int j = 0; j <= t; ++j) {
                    const float  p  = solve.pmat[t][j];
                    const float4 dv = *reinterpret_cast<const float4 *>(&sq_f[j][lv4]);
                    r0              = fmaf(p, dv.x, r0);
                    r1              = fmaf(p, dv.y, r1);
                    r2              = fmaf(p, dv.z, r2);
                    r3              = fmaf(p, dv.w, r3);
                }
                const float  ss  = sum32(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
                const float  inv = rsqrtf(ss / 128.f + eps);
                const size_t pos = size_t(t0 + t) * nv + v0 + lv4;
                const float4 zv  = *reinterpret_cast<const float4 *>(z + pos);
                const float  o0  = ((inv * r0) * nw4.x) * gdn_gate_act<SigmoidGate>(zv.x);
                const float  o1  = ((inv * r1) * nw4.y) * gdn_gate_act<SigmoidGate>(zv.y);
                const float  o2  = ((inv * r2) * nw4.z) * gdn_gate_act<SigmoidGate>(zv.z);
                const float  o3  = ((inv * r3) * nw4.w) * gdn_gate_act<SigmoidGate>(zv.w);
                if (out_f32) {
                    *reinterpret_cast<float4 *>(out_f32 + pos) = make_float4(o0, o1, o2, o3);
                }
                if (out_bf16) {
                    const int    stride = Compact ? packed_rows : rows;
                    const size_t dst =
                        pack_bf16 ? size_t((v0 + lv4) / 32) * stride * 32 + (t0 + t) * 32 + lv4 % 32 : pos;
                    uint32_t * dp = reinterpret_cast<uint32_t *>(out_bf16 + dst);
                    dp[0]         = pack_bf16x2_rne(o0, o1);
                    dp[1]         = pack_bf16x2_rne(o2, o3);
                }
            }
        }

        const float g_end = pref_s[cnt - 1];
        const H16   da    = *reinterpret_cast<const H16 *>(&solve.delta_h[wv * 16 + k_lane][0]);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s_reg[kt][e] *= g_end;
            }
            const H16 kb = *reinterpret_cast<const H16 *>(&solve.k_t[wk * 64 + kt * 16 + k_lane][0]);
            s_reg[kt]    = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kb, da, s_reg[kt]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            state[size_t(v0 + wv * 16 + k_lane) * 128 + wk * 64 + kt * 16 + 2 * e + parity] = s_reg[kt][e];
        }
    }
}

template <bool SigmoidGate = false>
__global__ void gate(const float * raw, const float * w, const float * z, float * out, uint16_t * out_bf16, float eps) {
    size_t base = size_t(blockIdx.x) * 128;
    float  r    = scale_rms(raw + base, eps);
    int    i    = threadIdx.x;
    float  val  = ((r * raw[base + i]) * w[i]) * gdn_gate_act<SigmoidGate>(z[base + i]);
    if (out) {
        out[base + i] = val;
    }
    if (out_bf16) {
        out_bf16[base + i] = f32_to_bf16_rne(val);
    }
}

void check() {
    auto e = hipGetLastError();
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}
}  // namespace

size_t prefill_gdn_workspace_floats(GDNConfig c, int rows) {
    if (c.head_dim != 128 || c.key_heads < 1 || c.key_heads > 32 || c.value_heads < 1 || c.value_heads > 64 ||
        c.value_heads % c.key_heads || c.conv_width < 1 || c.conv_width > 16 || rows < 1 || rows > 8192) {
        throw std::invalid_argument("unsupported bounded prefill GDN shape");
    }
    // Only the short recurrence materializes raw values. Size for any
    // shorter span too: the caller can reuse this buffer for a tail.
    const size_t convolved  = size_t(rows) * (2 * c.key_heads + c.value_heads) * 128;
    const size_t short_span = size_t(rows < 64 ? rows : 64) * (2 * c.key_heads + 2 * c.value_heads) * 128;
    return convolved > short_span ? convolved : short_span;
}

void prefill_gdn_ordered(GDNConfig     c,
                         const float * qkv,
                         const float * z,
                         const float * alpha,
                         const float * beta,
                         const float * cw,
                         const float * dt,
                         const float * decay,
                         const float * nw,
                         float *       history,
                         float *       state,
                         float *       out,
                         float *       work,
                         size_t        work_floats,
                         int           rows,
                         int           base,
                         int           capacity,
                         float         eps,
                         hipStream_t   stream,
                         uint16_t *    out_bf16,
                         bool          sigmoid_gate,
                         bool          pack_bf16) {
    auto need = prefill_gdn_workspace_floats(c, rows);
    if (!qkv || !z || !alpha || !beta || !cw || !dt || !decay || !nw || (!history && c.conv_width > 1) || !state ||
        (!out && !out_bf16) || !work || work_floats < need || base < 0 || capacity < base || rows > capacity - base ||
        !std::isfinite(eps) || eps <= 0 || (pack_bf16 && (!out_bf16 || rows <= 64))) {
        throw std::invalid_argument("invalid prefill GDN buffers/bounds");
    }
    int     nv = c.value_heads * 128, n = 2 * c.key_heads * 128 + nv;
    float   scale = 1.f / sqrtf(128.f);
    float * raw   = work + size_t(rows) * n;
    if (c.conv_width == 4 && rows > 64) {
        // Keep the convolved tile close to its consumer. Internal cuts
        // must be C16-aligned; even a one-row tail stays on this scan.
        constexpr int tile = 512;
        for (int first = 0; first < rows; first += tile) {
            const int    count = rows - first < tile ? rows - first : tile;
            const auto * input = qkv + first * n;
            conv_norm_parallel<<<dim3((n - nv) / 128, (count + 63) / 64), 128, 0, stream>>>(
                n, n - nv, count, input, cw, history, work, eps / 128.f, scale);
            check();
            const int head = first * c.value_heads;
            auto *    fp   = out ? out + first * nv : nullptr;
            auto *    bf   = out_bf16 ? out_bf16 + first * (pack_bf16 ? 32 : nv) : nullptr;
            if (sigmoid_gate) {
                scan_and_gate_v128_c16<true, true><<<c.value_heads, 512, 0, stream>>>(
                    c, count, work, z + first * nv, alpha + head, beta + head, dt, decay, nw, state, fp, bf, scale, eps,
                    pack_bf16, rows, input, cw, history);
            } else {
                scan_and_gate_v128_c16<false, true><<<c.value_heads, 512, 0, stream>>>(
                    c, count, work, z + first * nv, alpha + head, beta + head, dt, decay, nw, state, fp, bf, scale, eps,
                    pack_bf16, rows, input, cw, history);
            }
            check();
            // Both Q/K and V need the incoming history before this update.
            conv_update_history<<<n / 128, 128, 0, stream>>>(n, count, input, history);
            check();
        }
        return;
    }
    conv<<<(n + 127) / 128, 128, 0, stream>>>(n, c.conv_width, rows, qkv, cw, history, work);
    check();
    normalize<<<dim3(2 * c.key_heads, rows), 256, 0, stream>>>(work, n, eps, scale);
    check();
    if (rows > 64) {
        if (sigmoid_gate) {
            scan_and_gate_v128_c16<true><<<c.value_heads, 512, 0, stream>>>(
                c, rows, work, z, alpha, beta, dt, decay, nw, state, out, out_bf16, scale, eps, pack_bf16);
        } else {
            scan_and_gate_v128_c16<false><<<c.value_heads, 512, 0, stream>>>(
                c, rows, work, z, alpha, beta, dt, decay, nw, state, out, out_bf16, scale, eps, pack_bf16);
        }
    } else {
        scan_head_tiled<<<c.value_heads * 2, 256, 0, stream>>>(c, rows, work, alpha, beta, dt, decay, state, raw,
                                                               scale);
        check();
        if (sigmoid_gate) {
            gate<true><<<rows * c.value_heads, 128, 0, stream>>>(raw, nw, z, out, out_bf16, eps);
        } else {
            gate<false><<<rows * c.value_heads, 128, 0, stream>>>(raw, nw, z, out, out_bf16, eps);
        }
    }
    check();
}
}  // namespace gungnir
