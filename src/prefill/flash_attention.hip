#include "flash_attention.hpp"

#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>

namespace {

using H16 = _Float16 __attribute__((ext_vector_type(16)));
using F8  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float sum_wave(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        x += __shfl_xor(x, m, 32);
    }
    return x;
}

__device__ __forceinline__ float max_wave(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        x = fmaxf(x, __shfl_xor(x, m, 32));
    }
    return x;
}

// Load 16 contiguous _Float16 values from an 8-byte-aligned LDS row via 4 conflict-free ds_read_b64 loads.
__device__ __forceinline__ H16 load_h16_lds(const _Float16 * ptr) {
    H16           v;
    const uint2 * p = reinterpret_cast<const uint2 *>(ptr);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint2 u = p[i];
        uint16_t    h0 = uint16_t(u.x & 0xFFFFu), h1 = uint16_t(u.x >> 16);
        uint16_t    h2 = uint16_t(u.y & 0xFFFFu), h3 = uint16_t(u.y >> 16);
        v[4 * i + 0]   = __builtin_bit_cast(_Float16, h0);
        v[4 * i + 1]   = __builtin_bit_cast(_Float16, h1);
        v[4 * i + 2]   = __builtin_bit_cast(_Float16, h2);
        v[4 * i + 3]   = __builtin_bit_cast(_Float16, h3);
    }
    return v;
}

__global__ void normalize(const float * q,
                          const float * k,
                          const float * qw,
                          const float * kw,
                          float *       n,
                          float         epsilon) {
    const int        h = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
    const float      v = h < 16 ? q[size_t(r) * 8192 + h * 512 + i] : k[size_t(r) * 512 + (h - 16) * 256 + i];
    __shared__ float partial[8];
    float            s = sum_wave(fmaf(v, v, 0.0f));
    if ((i & 31) == 0) {
        partial[i >> 5] = s;
    }
    __syncthreads();
    s                                   = sum_wave((i & 31) < 8 ? partial[i & 31] : 0.0f);
    n[size_t(r) * 4608 + h * 256 + i] = (rsqrtf(s / 256.0f + epsilon) * v) * (h < 16 ? qw[i] : kw[i]);
}

__global__ void
rotate(float * n, const float * v, __half * kc, __half * vc, int base, int capacity, float theta_scale) {
    const int h = blockIdx.x, r = blockIdx.y, pair = threadIdx.x;
    float *   x  = n + size_t(r) * 4608 + h * 256;
    const int a  = pair < 32 ? pair : 2 * pair;
    const int b  = pair < 32 ? pair + 32 : 2 * pair + 1;
    float     x0 = x[a], x1 = x[b];
    if (pair < 32) {
        const float theta = (base + r) * powf(theta_scale, float(pair));
        float       s, c;
        sincosf(theta, &s, &c);
        const float y0 = x0 * c - x1 * s;
        x1             = x0 * s + x1 * c;
        x0             = y0;
    }
    if (h < 16) {
        x[a] = x0;
        x[b] = x1;
    } else {
        const size_t offset = (size_t(h - 16) * capacity + base + r) * 256;
        kc[offset + a]      = __float2half(x0);
        kc[offset + b]      = __float2half(x1);
        vc[offset + a]      = __float2half(v[size_t(r) * 512 + (h - 16) * 256 + a]);
        vc[offset + b]      = __float2half(v[size_t(r) * 512 + (h - 16) * 256 + b]);
    }
}

// RDNA 3.5 D=256 FP16 WMMA FlashAttention (BQ=32, BKV=32, 4 waves = 128 threads, 28.5 KiB LDS -> 2 CTAs/CU).
// Waves arranged as 2 (Q-tiles of 16) x 2 (KV/D halves):
//   - QK: each wave computes one 16x16 tile of S = (Q * 1/16) * K^T across D=256 (16 WMMA ops).
//   - Softmax: each wave processes 8 rows (1 lane per KV col 0..31), exact FP32 online softmax.
//   - PV: 2 passes over D (0..127 and 128..255); all 4 waves stay 100% busy (64 dims/wave/pass = 8 O_acc tiles).
__global__ __launch_bounds__(128) void wmma_flash_d256(const float *  n,
                                                       const float *  g,
                                                       const __half * kc,
                                                       const __half * vc,
                                                       float *        out,
                                                       int            rows,
                                                       int            base,
                                                       int            cap) {
    __shared__ _Float16 q_s[32][260];
    __shared__ union {
        _Float16 k[32][132];
        _Float16 vt[128][36];
        float    sf[32][32];
    } scratch;
    __shared__ _Float16 p_h[32][36];
    __shared__ float    m_s[32];
    __shared__ float    d_s[32];
    __shared__ float    corr_s[32];

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wave   = tid >> 5;
    const int wq     = wave >> 1; // 0..1 -> Q rows [wq*16 .. wq*16+15]
    const int wh     = wave & 1;  // 0..1 -> K half in QK, D quarter in PV
    const int q0     = int(blockIdx.x) * 32;
    const int h      = int(blockIdx.y);
    const int kv_h   = h >> 3;
    const int last_q = min(rows, q0 + 32) - 1;
    if (last_q < q0) {
        return;
    }
    const int last_kv = base + last_q + 1;

    // Load Q[q0..q0+31, 0..255] once into LDS, pre-scaled by 1/sqrt(256) = 1/16.
    constexpr float inv_sqrt_d = 1.0f / 16.0f;
    for (int idx = tid; idx < 32 * 64; idx += 128) {
        const int lr = idx >> 6;
        const int d4 = (idx & 63) << 2;
        const int qr = q0 + lr;
        if (qr < rows) {
            const float4 qv = *reinterpret_cast<const float4 *>(n + size_t(qr) * 4608 + h * 256 + d4);
            q_s[lr][d4 + 0] = static_cast<_Float16>(qv.x * inv_sqrt_d);
            q_s[lr][d4 + 1] = static_cast<_Float16>(qv.y * inv_sqrt_d);
            q_s[lr][d4 + 2] = static_cast<_Float16>(qv.z * inv_sqrt_d);
            q_s[lr][d4 + 3] = static_cast<_Float16>(qv.w * inv_sqrt_d);
        } else {
            q_s[lr][d4 + 0] = 0;
            q_s[lr][d4 + 1] = 0;
            q_s[lr][d4 + 2] = 0;
            q_s[lr][d4 + 3] = 0;
        }
    }
    if (tid < 32) {
        m_s[tid] = -INFINITY;
        d_s[tid] = 0.0f;
    }
    __syncthreads();

    // 8 output tiles per wave:
    // o_acc[0..3] -> d = wh*64 + (0..3)*16   (pass 0, D=0..127)
    // o_acc[4..7] -> d = 128 + wh*64 + (0..3)*16 (pass 1, D=128..255)
    F8 o_acc[8] = {};

    const __half * k_head = kc + size_t(kv_h) * cap * 256;
    const __half * v_head = vc + size_t(kv_h) * cap * 256;

    for (int start = 0; start < last_kv; start += 32) {
        F8 s_acc = {};

        // QK pass 0 (d = 0..127) and pass 1 (d = 128..255).
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            const int d_off = dh * 128;
            // Load K[start..start+31, d_off..d_off+127] via uint4 (8 halfs/load, 4 loads/thread).
            for (int idx = tid; idx < 32 * 16; idx += 128) {
                const int lk = idx >> 4;
                const int d8 = (idx & 15) << 3;
                const int t  = start + lk;
                uint4 *   kd = reinterpret_cast<uint4 *>(&scratch.k[lk][d8]);
                if (t < last_kv) {
                    *kd = *reinterpret_cast<const uint4 *>(k_head + size_t(t) * 256 + d_off + d8);
                } else {
                    *kd = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 128; ks += 16) {
                H16 a = load_h16_lds(&q_s[wq * 16 + (lane & 15)][d_off + ks]);
                H16 b = load_h16_lds(&scratch.k[wh * 16 + (lane & 15)][ks]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, s_acc);
            }
            __syncthreads();
        }

        // Write 32x32 scores to scratch.sf (disjoint from scratch.k / scratch.vt).
        const int col = wh * 16 + (lane & 15);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row           = wq * 16 + 2 * i + (lane >> 4);
            scratch.sf[row][col]    = s_acc[i];
        }
        __syncthreads();

        // Online softmax: each wave handles 8 rows, 32 lanes = 32 KV columns.
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int lr   = wave * 8 + sub;
            const int qr   = q0 + lr;
            const int t    = start + lane;
            float     val  = (qr < rows && t <= base + qr) ? scratch.sf[lr][lane] : -INFINITY;
            float     tmax = max_wave(val);
            float     prev = m_s[lr];
            float     next = fmaxf(prev, tmax);
            float     corr = isfinite(next) ? expf(prev - next) : 0.0f;
            float     p    = isfinite(val) ? expf(val - next) : 0.0f;
            float     psum = sum_wave(p);
            p_h[lr][lane]  = static_cast<_Float16>(p);
            if (lane == 0) {
                m_s[lr]    = next;
                d_s[lr]    = d_s[lr] * corr + psum;
                corr_s[lr] = corr;
            }
        }
        __syncthreads();

        // Rescale running O accumulators by row correction factors.
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float c = corr_s[wq * 16 + 2 * i + (lane >> 4)];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                o_acc[t][i] *= c;
            }
        }

        // PV pass 0 (d = 0..127) and pass 1 (d = 128..255).
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            const int d_off = dh * 128;
            // Load V[start..start+31, d_off..d_off+127] and transpose into scratch.vt[128][36].
            for (int idx = tid; idx < 32 * 16; idx += 128) {
                const int lk = idx >> 4;
                const int d8 = (idx & 15) << 3;
                const int t  = start + lk;
                uint4     u  = (t < last_kv)
                                   ? *reinterpret_cast<const uint4 *>(v_head + size_t(t) * 256 + d_off + d8)
                                   : make_uint4(0, 0, 0, 0);
                const _Float16 * hv = reinterpret_cast<const _Float16 *>(&u);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    scratch.vt[d8 + j][lk] = hv[j];
                }
            }
            __syncthreads();

            H16 p0 = load_h16_lds(&p_h[wq * 16 + (lane & 15)][0]);
            H16 p1 = load_h16_lds(&p_h[wq * 16 + (lane & 15)][16]);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int ld = wh * 64 + dt * 16 + (lane & 15);
                H16       v0 = load_h16_lds(&scratch.vt[ld][0]);
                H16       v1 = load_h16_lds(&scratch.vt[ld][16]);
                o_acc[dh * 4 + dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0, v0, o_acc[dh * 4 + dt]);
                o_acc[dh * 4 + dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1, v1, o_acc[dh * 4 + dt]);
            }
            __syncthreads();
        }
    }

    // Epilogue: normalize by denom and apply Q-gate sigmoid.
    const int d_lane = lane & 15;
    const int q_half = lane >> 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int lr = wq * 16 + 2 * i + q_half;
        const int qr = q0 + lr;
        if (qr < rows) {
            const float   inv_d  = 1.0f / d_s[lr];
            const float * g_row  = g + size_t(qr) * 8192 + (2 * h + 1) * 256;
            float *       o_row  = out + size_t(qr) * 4096 + h * 256;
#pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int   d = dh * 128 + wh * 64 + dt * 16 + d_lane;
                    const float y = (o_acc[dh * 4 + dt][i] * inv_d) * (1.0f / (1.0f + expf(-g_row[d])));
                    o_row[d]      = y;
                }
            }
        }
    }
}

}  // namespace

extern "C" hipError_t gungnir_flash_attention(const float * q,
                                              const float * k,
                                              const float * v,
                                              const float * qw,
                                              const float * kw,
                                              int           rows,
                                              int           base,
                                              int           cap,
                                              int           qh,
                                              int           kh,
                                              int           dim,
                                              int           rd,
                                              float         rb,
                                              void *        kc,
                                              void *        vc,
                                              float *       out,
                                              float *       n,
                                              size_t        nf,
                                              float         eps,
                                              hipStream_t   stream) {
    if (qh != 16 || kh != 2 || dim != 256 || rd != 64 || rb != 10000000.f || rows < 1 || rows > 2048 || cap < 256 ||
        cap > 32768 || cap % 256 || base < 0 || base > cap - rows || !std::isfinite(eps) || eps <= 0 ||
        nf < size_t(rows) * 4608 || !(q && k && v && qw && kw && kc && vc && out && n)) {
        return hipErrorInvalidValue;
    }
    normalize<<<dim3(18, rows), 256, 0, stream>>>(q, k, qw, kw, n, eps);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        return e;
    }
    rotate<<<dim3(18, rows), 128, 0, stream>>>(n, v, static_cast<__half *>(kc), static_cast<__half *>(vc), base, cap,
                                               powf(rb, -2.f / rd));
    e = hipGetLastError();
    if (e != hipSuccess) {
        return e;
    }
    wmma_flash_d256<<<dim3((rows + 31) / 32, 16), 128, 0, stream>>>(n, q, static_cast<const __half *>(kc),
                                                                    static_cast<const __half *>(vc), out, rows, base,
                                                                    cap);
    return hipGetLastError();
}
