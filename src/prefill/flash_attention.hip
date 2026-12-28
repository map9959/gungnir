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
        const uint2 u  = p[i];
        uint16_t    h0 = uint16_t(u.x & 0xFFFFu), h1 = uint16_t(u.x >> 16);
        uint16_t    h2 = uint16_t(u.y & 0xFFFFu), h3 = uint16_t(u.y >> 16);
        v[4 * i + 0] = __builtin_bit_cast(_Float16, h0);
        v[4 * i + 1] = __builtin_bit_cast(_Float16, h1);
        v[4 * i + 2] = __builtin_bit_cast(_Float16, h2);
        v[4 * i + 3] = __builtin_bit_cast(_Float16, h3);
    }
    return v;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float half_bytes_at(const unsigned char * p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
}

__device__ __forceinline__ void store_kv_q8_32(unsigned char * dst34, float val, int lane) {
    const float  mx = max_wave(fabsf(val));
    const __half dh = __float2half_rn(mx / 127.0f);
    const float  df = __half2float(dh);
    const int8_t q  = (mx == 0.0f) ? 0 : int8_t(roundf(val / df));
    if (lane == 0) {
        const uint16_t bits = __half_as_ushort(dh);
        dst34[0]            = static_cast<unsigned char>(bits & 0xFFu);
        dst34[1]            = static_cast<unsigned char>(bits >> 8);
    }
    reinterpret_cast<int8_t *>(dst34 + 2)[lane] = q;
}

// Fused RMSNorm + RoPE + KV cache write (FP16 or Q8_0) + pre-scaled FP16 Q write (reuses `n` scratch buffer).
template <bool KvQ8>
__global__ __launch_bounds__(256) void norm_rope_kv_fused(const float * __restrict__ q,
                                                          const float * __restrict__ k,
                                                          const float * __restrict__ v,
                                                          const float * __restrict__ qw,
                                                          const float * __restrict__ kw,
                                                          _Float16 * __restrict__ q_out_h,
                                                          void * __restrict__ kc,
                                                          void * __restrict__ vc,
                                                          int   base,
                                                          int   cap,
                                                          float theta_scale,
                                                          float eps) {
    __shared__ float partial[8];
    __shared__ float x_s[256];
    const int        h    = int(blockIdx.x);
    const int        r    = int(blockIdx.y);
    const int        i    = int(threadIdx.x);
    const int        lane = i & 31;
    const int        wid  = i >> 5;
    const float      val  = (h < 16) ? q[size_t(r) * 8192 + h * 512 + i] : k[size_t(r) * 512 + (h - 16) * 256 + i];
    float            s    = sum_wave(fmaf(val, val, 0.0f));
    if (lane == 0) {
        partial[wid] = s;
    }
    __syncthreads();
    s                  = sum_wave(lane < 8 ? partial[lane] : 0.0f);
    const float normed = (rsqrtf(s / 256.0f + eps) * val) * (h < 16 ? qw[i] : kw[i]);
    x_s[i]             = normed;
    __syncthreads();

    float out_v = normed;
    if (i < 64) {
        const int   pair  = i & 31;
        const float theta = float(base + r) * powf(theta_scale, float(pair));
        float       sn, cs;
        sincosf(theta, &sn, &cs);
        const float x0 = x_s[pair];
        const float x1 = x_s[pair + 32];
        out_v          = (i < 32) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    if (h < 16) {
        q_out_h[size_t(r) * 4096 + h * 256 + i] = static_cast<_Float16>(out_v * 0.0625f);
    } else {
        const int   kvh = h - 16;
        const float vv  = v[size_t(r) * 512 + kvh * 256 + i];
        if constexpr (KvQ8) {
            const size_t blk_off = (size_t(kvh) * cap + base + r) * 272 + size_t(wid) * 34;
            store_kv_q8_32(static_cast<unsigned char *>(kc) + blk_off, out_v, lane);
            store_kv_q8_32(static_cast<unsigned char *>(vc) + blk_off, vv, lane);
        } else {
            const size_t offset               = (size_t(kvh) * cap + base + r) * 256 + i;
            static_cast<__half *>(kc)[offset] = __float2half(out_v);
            static_cast<__half *>(vc)[offset] = __float2half(vv);
        }
    }
}

// RDNA 3.5 D=256 FP16 WMMA FlashAttention (BQ=32, BKV=32, 4 waves = 128 threads, 28.5 KiB LDS -> 2 CTAs/CU).
// Grid: (16 heads, (rows+31)/32 Q-blocks) with reversed Q-block order ->
//   8 Q-heads sharing kv_h run concurrently (L2 KV reuse!) and longest causal blocks launch FIRST!
template <bool KvQ8>
__global__ __launch_bounds__(128) void wmma_flash_d256(const _Float16 * __restrict__ q_h,
                                                       const float * __restrict__ g,
                                                       const void * __restrict__ kc,
                                                       const void * __restrict__ vc,
                                                       float * __restrict__ out_f32,
                                                       uint16_t * __restrict__ out_bf16,
                                                       int rows,
                                                       int base,
                                                       int cap) {
    __shared__ _Float16 q_s[32][260];

    __shared__ union alignas(16) {
        _Float16 k[32][132];
        _Float16 vt[KvQ8 ? 128 : 136][36];
        float    sf[32][32];
    } scratch;

    __shared__ _Float16 p_h[32][36];
    __shared__ float    m_s[32];
    __shared__ float    d_s[32];
    __shared__ float    corr_s[32];

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wave   = tid >> 5;
    const int wq     = wave >> 1;  // 0..1 -> Q rows [wq*16 .. wq*16+15]
    const int wh     = wave & 1;   // 0..1 -> K half in QK, D quarter in PV
    const int h      = int(blockIdx.x);
    const int q_blk  = int(gridDim.y) - 1 - int(blockIdx.y);
    const int q0     = q_blk * 32;
    const int kv_h   = h >> 3;
    const int last_q = min(rows, q0 + 32) - 1;
    if (last_q < q0) {
        return;
    }
    const int last_kv = base + last_q + 1;

    // Load pre-scaled FP16 Q[q0..q0+31, 0..255] via uint4 (8 halfs/load, 8 loads/thread).
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int lr = idx >> 5;
        const int d8 = (idx & 31) << 3;
        const int qr = q0 + lr;
        uint4 *   qd = reinterpret_cast<uint4 *>(&q_s[lr][d8]);
        if (qr < rows) {
            *qd = *reinterpret_cast<const uint4 *>(q_h + size_t(qr) * 4096 + h * 256 + d8);
        } else {
            *qd = make_uint4(0, 0, 0, 0);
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

    const __half *        k_head_h = static_cast<const __half *>(kc) + size_t(kv_h) * cap * 256;
    const __half *        v_head_h = static_cast<const __half *>(vc) + size_t(kv_h) * cap * 256;
    const unsigned char * k_head_q = static_cast<const unsigned char *>(kc) + size_t(kv_h) * cap * 272;
    const unsigned char * v_head_q = static_cast<const unsigned char *>(vc) + size_t(kv_h) * cap * 272;

    for (int start = 0; start < last_kv; start += 32) {
        F8 s_acc = {};

        // QK pass 0 (d = 0..127) and pass 1 (d = 128..255).
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            const int d_off = dh * 128;
            // Load K[start..start+31, d_off..d_off+127].
            for (int idx = tid; idx < 32 * 16; idx += 128) {
                const int lk = idx >> 4;
                const int d8 = (idx & 15) << 3;
                const int t  = start + lk;
                if constexpr (KvQ8) {
                    __half2 * kd = reinterpret_cast<__half2 *>(&scratch.k[lk][d8]);
                    if (t < last_kv) {
                        const int             dc  = d_off + d8;
                        const unsigned char * blk = k_head_q + size_t(t) * 272 + (dc >> 5) * 34;
                        const float           sc  = half_bytes_at(blk);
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
                    if (t < last_kv) {
                        *kd = *reinterpret_cast<const uint4 *>(k_head_h + size_t(t) * 256 + d_off + d8);
                    } else {
                        *kd = make_uint4(0, 0, 0, 0);
                    }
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
            const int row        = wq * 16 + 2 * i + (lane >> 4);
            scratch.sf[row][col] = s_acc[i];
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
            // Transpose V[start..start+31, d_off..d_off+127] into scratch.vt.
            if constexpr (KvQ8) {
                for (int idx = tid; idx < 32 * 16; idx += 128) {
                    const int lk = idx >> 4;
                    const int d8 = (idx & 15) << 3;
                    const int t  = start + lk;
                    if (t < last_kv) {
                        const int             dc  = d_off + d8;
                        const unsigned char * blk = v_head_q + size_t(t) * 272 + (dc >> 5) * 34;
                        const float           sc  = half_bytes_at(blk);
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
                }
            } else {
                // Load four adjacent positions, then write each column
                // as a single 64-bit vector. One extra row per 16 channels
                // spreads stores across banks and keeps j offsets constant.
                using H8     = _Float16 __attribute__((ext_vector_type(8)));
                using H4     = _Float16 __attribute__((ext_vector_type(4)));
                const int lk = (tid >> 4) * 4;
                const int d8 = (tid & 15) * 8;
                H8        vec[4]{};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int t = start + lk + i;
                    if (t < last_kv) {
                        vec[i] = *reinterpret_cast<const H8 *>(v_head_h + size_t(t) * 256 + d_off + d8);
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const H4 values = { vec[0][j], vec[1][j], vec[2][j], vec[3][j] };
                    *reinterpret_cast<H4 *>(&scratch.vt[d8 + (d8 >> 4) + j][lk]) = values;
                }
            }
            __syncthreads();

            H16 p0 = load_h16_lds(&p_h[wq * 16 + (lane & 15)][0]);
            H16 p1 = load_h16_lds(&p_h[wq * 16 + (lane & 15)][16]);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int dim      = wh * 64 + dt * 16 + (lane & 15);
                const int ld       = KvQ8 ? dim : dim + (dim >> 4);
                H16       v0       = load_h16_lds(&scratch.vt[ld][0]);
                H16       v1       = load_h16_lds(&scratch.vt[ld][16]);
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
            const size_t  o_base = size_t(qr) * 4096 + h * 256;
#pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int   d = dh * 128 + wh * 64 + dt * 16 + d_lane;
                    const float y = (o_acc[dh * 4 + dt][i] * inv_d) * (1.0f / (1.0f + expf(-g_row[d])));
                    if (out_f32) {
                        out_f32[o_base + d] = y;
                    }
                    if (out_bf16) {
                        out_bf16[o_base + d] = f32_to_bf16_rne(y);
                    }
                }
            }
        }
    }
}

template <bool KvQ8>
hipError_t flash_attention_impl(const float * q,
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
                                float *       out_f32,
                                uint16_t *    out_bf16,
                                float *       n,
                                size_t        nf,
                                float         eps,
                                hipStream_t   stream) {
    // cap is the stride between KV heads. Qwen4 uses this dense path only for
    // the initial prefix, even when its later sparse attention needs a larger cache.
    if (qh != 16 || kh != 2 || dim != 256 || rd != 64 || rb != 10000000.f || rows < 1 || rows > 4096 || cap < 256 ||
        cap % 256 || base < 0 || base > cap - rows || base > 32768 - rows || !std::isfinite(eps) || eps <= 0 ||
        nf < size_t(rows) * 4608 || !(q && k && v && qw && kw && kc && vc && (out_f32 || out_bf16) && n)) {
        return hipErrorInvalidValue;
    }
    _Float16 * q_h = reinterpret_cast<_Float16 *>(n);
    norm_rope_kv_fused<KvQ8>
        <<<dim3(18, rows), 256, 0, stream>>>(q, k, v, qw, kw, q_h, kc, vc, base, cap, powf(rb, -2.f / rd), eps);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        return e;
    }
    wmma_flash_d256<KvQ8>
        <<<dim3(16, (rows + 31) / 32), 128, 0, stream>>>(q_h, q, kc, vc, out_f32, out_bf16, rows, base, cap);
    return hipGetLastError();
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
    return flash_attention_impl<false>(q, k, v, qw, kw, rows, base, cap, qh, kh, dim, rd, rb, kc, vc, out, nullptr, n,
                                       nf, eps, stream);
}

extern "C" hipError_t gungnir_flash_attention_bf16(const float * q,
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
                                                   uint16_t *    out_bf16,
                                                   float *       n,
                                                   size_t        nf,
                                                   float         eps,
                                                   hipStream_t   stream) {
    return flash_attention_impl<false>(q, k, v, qw, kw, rows, base, cap, qh, kh, dim, rd, rb, kc, vc, nullptr, out_bf16,
                                       n, nf, eps, stream);
}

extern "C" hipError_t gungnir_flash_attention_bf16_kvq8(const float * q,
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
                                                        uint16_t *    out_bf16,
                                                        float *       n,
                                                        size_t        nf,
                                                        float         eps,
                                                        hipStream_t   stream) {
    return flash_attention_impl<true>(q, k, v, qw, kw, rows, base, cap, qh, kh, dim, rd, rb, kc, vc, nullptr, out_bf16,
                                      n, nf, eps, stream);
}
