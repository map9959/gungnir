#include "prefill_gdn.hpp"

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

__device__ __forceinline__ H16 load_h16_lds(const _Float16 * ptr) {
    H16           v;
    const uint2 * p = reinterpret_cast<const uint2 *>(ptr);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint2 u  = p[i];
        uint16_t    h0 = uint16_t(u.x & 0xFFFFu), h1 = uint16_t(u.x >> 16);
        uint16_t    h2 = uint16_t(u.y & 0xFFFFu), h3 = uint16_t(u.y >> 16);
        v[4 * i + 0]   = __builtin_bit_cast(_Float16, h0);
        v[4 * i + 1]   = __builtin_bit_cast(_Float16, h1);
        v[4 * i + 2]   = __builtin_bit_cast(_Float16, h2);
        v[4 * i + 3]   = __builtin_bit_cast(_Float16, h3);
    }
    return v;
}

// Parallel causal conv1d over both channels and 64-token time chunks (width=4 fast path).
__global__ void conv_parallel(int n, int rows, const float * x, const float * w, const float * history, float * out) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * 64;
    if (ch >= n || t0 >= rows) {
        return;
    }
    const int   t1 = min(rows, t0 + 64);
    const float w0 = w[ch * 4 + 0];
    const float w1 = w[ch * 4 + 1];
    const float w2 = w[ch * 4 + 2];
    const float w3 = w[ch * 4 + 3];
    float       h0 = (t0 >= 3) ? x[size_t(t0 - 3) * n + ch] : history[ch * 3 + t0];
    float       h1 = (t0 >= 2) ? x[size_t(t0 - 2) * n + ch] : history[ch * 3 + t0 + 1];
    float       h2 = (t0 >= 1) ? x[size_t(t0 - 1) * n + ch] : history[ch * 3 + t0 + 2];
    for (int t = t0; t < t1; ++t) {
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
        const int r           = rows - 3 + j;
        history[ch * 3 + j]   = r < 0 ? (r == -3 ? h0 : r == -2 ? h1 : h2) : x[size_t(r) * n + ch];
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
            const int    lt   = idx >> 5;
            const int    d4   = (idx & 31) << 2;
            const size_t base = size_t(t0 + lt) * n;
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
                pred              = sum32(pred);
                const float delta = (vp[col] - g * pred) * b;
                float       res   = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s[col][j] = fmaf(g, s[col][j], kv[j] * delta);
                    res       = fmaf(s[col][j], qv[j], res);
                }
                res = sum32(res);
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
// Persistent-State WY-Chunked (C=16) RDNA 3.5 FP16 WMMA GDN Prefill Scan
// 64 CTAs (2 halves of 64 V-cols per head), 256 threads (8 waves: 4 V-waves x 2 K-waves).
// State S[64][128] stays 100% resident in FP32 registers (32 VGPRs/lane) across all chunks!
// LDS = ~30 KiB (< 32 KiB -> 2 CTAs/CU under 64 KiB cap).
// ============================================================================
__global__ __launch_bounds__(256) void scan_chunked_wmma_c16(GDNConfig     c,
                                                             int           rows,
                                                             const float * qkv,
                                                             const float * alpha,
                                                             const float * beta,
                                                             const float * dt,
                                                             const float * decay,
                                                             float *       state,
                                                             float *       raw,
                                                             float         scale) {
    constexpr int C = 16;

    // Padded 132-stride LDS layout (conflict-free ds_read_b64 + parallel SK/SQ).
    __shared__ _Float16 k_s[C][132];
    __shared__ _Float16 q_s[C][132];
    __shared__ float    sk_f[64][C];
    __shared__ float    sq_f[64][C];
    __shared__ union {
        _Float16 s_h[64][132];
        struct {
            float    inv[C][C];
            float    pmat[C][C];
            _Float16 delta_h[64][20];
            _Float16 k_t[128][20];
        } solve;
    } u;
    __shared__ float g_s[C], b_s[C], pref_s[C], carry_s[C];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;  // 0..7
    const int wv   = wave >> 1; // 0..3 -> 16 V-rows each
    const int wk   = wave & 1;  // 0..1 -> 64 K-cols each (4 tiles of 16)
    const int h    = blockIdx.x >> 1;
    const int half = blockIdx.x & 1;
    if (h >= c.value_heads) {
        return;
    }

    const int   kh    = h % c.key_heads;
    const int   nv    = c.value_heads * 128;
    const int   n     = 2 * c.key_heads * 128 + nv;
    const int   v0    = h * 128 + half * 64;
    const int   q_off = kh * 128;
    const int   k_off = (c.key_heads + kh) * 128;
    const int   v_off = 2 * c.key_heads * 128 + v0;
    const float dth   = dt[h];
    const float dech  = decay[h];

    // Load persistent state S[v0..v0+63][0..127] into WMMA accumulator registers s_reg[4] (32 VGPRs/lane).
    F8        s_reg[4];
    const int k_lane = lane & 15;
    const int v_half = lane >> 4;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int k_idx = wk * 64 + kt * 16 + k_lane;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int v_idx = v0 + wv * 16 + 2 * e + v_half;
            s_reg[kt][e]    = state[size_t(v_idx) * 128 + k_idx];
        }
    }

    for (int t0 = 0; t0 < rows; t0 += C) {
        const int cnt = (rows - t0 < C) ? (rows - t0) : C;

        // 1. Load Q_s[16][128] and K_s[16][128] in FP16 + stage FP16 copy of S_h from s_reg.
        for (int idx = tid; idx < C * 32; idx += 256) {
            const int lt = idx >> 5;
            const int d4 = (idx & 31) << 2;
            if (lt < cnt) {
                const size_t base = size_t(t0 + lt) * n;
                const float4 qv   = *reinterpret_cast<const float4 *>(qkv + base + q_off + d4);
                const float4 kv   = *reinterpret_cast<const float4 *>(qkv + base + k_off + d4);
                q_s[lt][d4 + 0]   = static_cast<_Float16>(qv.x);
                q_s[lt][d4 + 1]   = static_cast<_Float16>(qv.y);
                q_s[lt][d4 + 2]   = static_cast<_Float16>(qv.z);
                q_s[lt][d4 + 3]   = static_cast<_Float16>(qv.w);
                k_s[lt][d4 + 0]   = static_cast<_Float16>(kv.x);
                k_s[lt][d4 + 1]   = static_cast<_Float16>(kv.y);
                k_s[lt][d4 + 2]   = static_cast<_Float16>(kv.z);
                k_s[lt][d4 + 3]   = static_cast<_Float16>(kv.w);
            } else {
                q_s[lt][d4 + 0] = 0; q_s[lt][d4 + 1] = 0; q_s[lt][d4 + 2] = 0; q_s[lt][d4 + 3] = 0;
                k_s[lt][d4 + 0] = 0; k_s[lt][d4 + 1] = 0; k_s[lt][d4 + 2] = 0; k_s[lt][d4 + 3] = 0;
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
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int lk = wk * 64 + kt * 16 + k_lane;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int lv    = wv * 16 + 2 * e + v_half;
                u.s_h[lv][lk]   = static_cast<_Float16>(s_reg[kt][e]);
            }
        }
        __syncthreads();

        // Prefix & carry decay products (16 threads).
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

        // 2. WMMA: SK = S_h * K^T and SQ = S_h * Q^T (split across wk=0,1),
        //    plus KK^T (wave 0) and QK^T (wave 1) in parallel!
        F8 sk_acc = {}, sq_acc = {};
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            H16 a  = load_h16_lds(&u.s_h[wv * 16 + k_lane][wk * 64 + ks]);
            H16 bk = load_h16_lds(&k_s[k_lane][wk * 64 + ks]);
            H16 bq = load_h16_lds(&q_s[k_lane][wk * 64 + ks]);
            sk_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bk, sk_acc);
            sq_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bq, sq_acc);
        }

        F8 kk_acc = {}, qk_acc = {};
        if (wave == 0) {
#pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                H16 ka = load_h16_lds(&k_s[k_lane][ks]);
                kk_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka, ka, kk_acc);
            }
        } else if (wave == 1) {
#pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                H16 qa = load_h16_lds(&q_s[k_lane][ks]);
                H16 kb = load_h16_lds(&k_s[k_lane][ks]);
                qk_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, qk_acc);
            }
        }

        // Reduce wk=0 then wk=1 into sk_f[64][16] and sq_f[64][16] simultaneously!
        if (wk == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int lv     = wv * 16 + 2 * e + v_half;
                sk_f[lv][k_lane] = sk_acc[e];
                sq_f[lv][k_lane] = sq_acc[e];
            }
        }
        __syncthreads();
        if (wk == 1) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int lv     = wv * 16 + 2 * e + v_half;
                sk_f[lv][k_lane] += sk_acc[e];
                sq_f[lv][k_lane] += sq_acc[e];
            }
        }
        __syncthreads();

        // Now u.s_h is DEAD! Switch union u to u.solve!
        if (wave == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = 2 * e + v_half;
                const int j = k_lane;
                float     l = 0.f;
                if (t < cnt && j < t) {
                    float rel = 1.f;
                    for (int r = j + 1; r <= t; ++r) rel *= g_s[r];
                    l = b_s[t] * rel * kk_acc[e];
                }
                u.solve.inv[t][j] = (t == j) ? 1.f : -l;
            }
        } else if (wave == 1) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = 2 * e + v_half;
                const int j = k_lane;
                float     p = 0.f;
                if (t < cnt && j <= t) {
                    float rel = 1.f;
                    for (int r = j + 1; r <= t; ++r) rel *= g_s[r];
                    p = rel * qk_acc[e] * scale;
                }
                u.solve.pmat[t][j] = p;
            }
        }
        // Transpose k_s -> u.solve.k_t AND form Y in-place in sk_f concurrently!
        for (int idx = tid; idx < 128 * C; idx += 256) {
            const int d       = idx >> 4;
            const int t       = idx & 15;
            u.solve.k_t[d][t] = k_s[t][d];
        }
        float raw_init[4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256;
            const int lv  = idx >> 4;
            const int t   = idx & 15;
            if (t < cnt) {
                const float v_in = qkv[size_t(t0 + t) * n + v_off + lv];
                sk_f[lv][t]      = b_s[t] * (v_in - pref_s[t] * sk_f[lv][t]);
                raw_init[it]     = pref_s[t] * sq_f[lv][t] * scale;
            } else {
                sk_f[lv][t]  = 0.f;
                raw_init[it] = 0.f;
            }
        }
        __syncthreads();

        // 3. Invert 16x16 lower-triangular I + L inside wave 0 with ZERO __syncthreads()!
        if (wave == 0 && lane < C) {
            float row_v[C];
#pragma unroll
            for (int t = 0; t < C; ++t) {
                row_v[t] = u.solve.inv[t][lane];
            }
            for (int piv = 1; piv < C - 1; ++piv) {
                const float rpiv = row_v[piv];
                if (lane < piv) {
                    for (int t = piv + 1; t < C; ++t) {
                        row_v[t] = fmaf(u.solve.inv[t][piv], rpiv, row_v[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < C; ++t) {
                u.solve.inv[t][lane] = row_v[t];
            }
        }
        __syncthreads();

        // 4. Solve Delta[lv][t] -> sq_f (in-place) & u.solve.delta_h.
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256;
            const int lv  = idx >> 4;
            const int t   = idx & 15;
            float     d   = 0.f;
            if (t < cnt) {
                for (int j = 0; j <= t; ++j) {
                    d = fmaf(u.solve.inv[t][j], sk_f[lv][j], d);
                }
            }
            sq_f[lv][t]            = d;
            u.solve.delta_h[lv][t] = static_cast<_Float16>(carry_s[t] * d);
        }
        __syncthreads();

        // 5. Write Raw output to global memory!
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256;
            const int lv  = idx >> 4;
            const int t   = idx & 15;
            if (t < cnt) {
                float r = raw_init[it];
                for (int j = 0; j <= t; ++j) {
                    r = fmaf(u.solve.pmat[t][j], sq_f[lv][j], r);
                }
                raw[size_t(t0 + t) * nv + v0 + lv] = r;
            }
        }

        // 6. State update: S = g_end * S + Delta_carry * K (4 WMMA ops per wave!).
        const float g_end = pref_s[cnt - 1];
        H16         da    = load_h16_lds(&u.solve.delta_h[wv * 16 + k_lane][0]);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s_reg[kt][e] *= g_end;
            }
            H16 kb    = load_h16_lds(&u.solve.k_t[wk * 64 + kt * 16 + k_lane][0]);
            s_reg[kt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(da, kb, s_reg[kt]);
        }
        __syncthreads();
    }

    // Write back final persistent state ONCE!
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int k_idx = wk * 64 + kt * 16 + k_lane;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int v_idx                      = v0 + wv * 16 + 2 * e + v_half;
            state[size_t(v_idx) * 128 + k_idx]   = s_reg[kt][e];
        }
    }
}

__global__ void gate(const float * raw, const float * w, const float * z, float * out, float eps) {
    size_t base   = size_t(blockIdx.x) * 128;
    float  r      = scale_rms(raw + base, eps);
    int    i      = threadIdx.x;
    out[base + i] = ((r * raw[base + i]) * w[i]) * silu(z[base + i]);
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
        c.value_heads % c.key_heads || c.conv_width < 1 || c.conv_width > 16 || rows < 1 || rows > 2048) {
        throw std::invalid_argument("unsupported bounded prefill GDN shape");
    }
    return size_t(rows) * (2 * c.key_heads + 2 * c.value_heads) * 128;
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
                         hipStream_t   stream) {
    auto need = prefill_gdn_workspace_floats(c, rows);
    if (!qkv || !z || !alpha || !beta || !cw || !dt || !decay || !nw || (!history && c.conv_width > 1) || !state ||
        !out || !work || work_floats < need || base < 0 || capacity < base || rows > capacity - base ||
        !std::isfinite(eps) || eps <= 0) {
        throw std::invalid_argument("invalid prefill GDN buffers/bounds");
    }
    int     nv = c.value_heads * 128, n = 2 * c.key_heads * 128 + nv;
    float   scale = 1.f / sqrtf(128.f);
    float * raw   = work + size_t(rows) * n;
    if (c.conv_width == 4 && rows > 64) {
        conv_parallel<<<dim3((n + 127) / 128, (rows + 63) / 64), 128, 0, stream>>>(n, rows, qkv, cw, history, work);
        check();
        conv_update_history<<<(n + 127) / 128, 128, 0, stream>>>(n, rows, qkv, history);
        check();
    } else {
        conv<<<(n + 127) / 128, 128, 0, stream>>>(n, c.conv_width, rows, qkv, cw, history, work);
        check();
    }
    normalize<<<dim3(2 * c.key_heads, rows), 256, 0, stream>>>(work, n, eps, scale);
    check();
    if (rows > 64) {
        scan_chunked_wmma_c16<<<c.value_heads * 2, 256, 0, stream>>>(c, rows, work, alpha, beta, dt, decay, state, raw,
                                                                     scale);
    } else {
        scan_head_tiled<<<c.value_heads * 2, 256, 0, stream>>>(c, rows, work, alpha, beta, dt, decay, state, raw,
                                                               scale);
    }
    check();
    gate<<<rows * c.value_heads, 128, 0, stream>>>(raw, nw, z, out, eps);
    check();
}
}  // namespace gungnir
