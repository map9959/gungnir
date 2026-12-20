// Read-only private inclusion reuses A's exact convolution, Q/K normalization
// and gated RMS kernels. Rename its two public helpers to avoid defining A's
// public API twice when composing separate objects. The A source is immutable.
#define prefill_gdn_ordered          gdn_chunk_private_unused_ordered
#define prefill_gdn_workspace_floats gdn_chunk_private_workspace_floats
#include "prefill_gdn.hip"
#undef prefill_gdn_ordered
#undef prefill_gdn_workspace_floats
#include "prefill_gdn_chunked.hpp"

#include <algorithm>

namespace gungnir {
namespace chunked {
constexpr int C = 32, D = 128, H = 32, NK = 16, N = 8192, NV = 4096;
// Per head/chunk: inverse T, causal output P, G_t, beta_t, R_last,j.
constexpr int Meta = 2 * C * C + 3 * C;

__global__ void prepare(const float * x,
                        const float * alpha,
                        const float * beta,
                        const float * dt,
                        const float * decay,
                        int           rows,
                        float *       meta) {
    const int        h = blockIdx.x, ch = blockIdx.y, first = ch * C;
    const int        count = min(C, rows - first), kh = h % NK, tid = threadIdx.x;
    // Transposed, padded Q/K avoid 32-way LDS conflicts across pair columns.
    __shared__ float k[D * (C + 1)], q[D * (C + 1)], inv[C * C], g[C], b[C];
    float *          m = meta + (size_t(ch) * H + h) * Meta;
    for (int i = tid; i < C * D; i += blockDim.x) {
        const int t = i / D, d = i % D;
        k[d * (C + 1) + t] = t < count ? x[size_t(first + t) * N + (NK + kh) * D + d] : 0.f;
        q[d * (C + 1) + t] = t < count ? x[size_t(first + t) * N + kh * D + d] : 0.f;
    }
    if (tid < C) {
        float a = tid < count ? alpha[(first + tid) * H + h] + dt[h] : 0.f;
        g[tid]  = tid < count ? expf((a > 20.f ? a : logf(1.f + expf(a))) * decay[h]) : 1.f;
        b[tid]  = tid < count ? 1.f / (1.f + expf(-beta[(first + tid) * H + h])) : 0.f;
    }
    __syncthreads();
    for (int ij = tid; ij < C * C; ij += blockDim.x) {
        int   t = ij / C, j = ij % C;
        float l = 0, p = 0;
        if (t < count && j <= t) {
            // Stable relative product: never divide cumulative decays.
            float relative = 1;
            for (int r = j + 1; r <= t; ++r) {
                relative *= g[r];
            }
            float kk = 0, qk = 0;
            for (int d = 0; d < D; ++d) {
                kk += k[d * (C + 1) + t] * k[d * (C + 1) + j];
                qk += q[d * (C + 1) + t] * k[d * (C + 1) + j];
            }
            if (j < t) {
                l = b[t] * relative * kk;
            }
            p = relative * qk * (1.f / sqrtf(128.f));
        }
        inv[ij]       = t == j ? 1.f : -l;
        m[C * C + ij] = p;
    }
    if (tid < C) {
        float prefix = 1, carry = 1;
        for (int j = 0; j <= tid; ++j) {
            prefix *= g[j];
        }
        for (int j = tid + 1; j < count; ++j) {
            carry *= g[j];
        }
        m[2 * C * C + tid]         = prefix;
        m[2 * C * C + C + tid]     = b[tid];
        m[2 * C * C + 2 * C + tid] = tid < count ? carry : 0.f;
    }
    __syncthreads();
    // Parallel-entry inversion of I+L. At pivot p, inv[t,p] has not yet
    // changed, and inv[p,j] is already the completed inverse row. Neither is
    // written at this pivot. This is matrix elimination, not token recurrence.
    for (int pivot = 1; pivot < C - 1; ++pivot) {
        for (int ij = tid; ij < C * C; ij += blockDim.x) {
            int t = ij / C, j = ij % C;
            if (t > pivot && j < pivot) {
                inv[ij] += inv[t * C + pivot] * inv[pivot * C + j];
            }
        }
        __syncthreads();
    }
    for (int ij = tid; ij < C * C; ij += blockDim.x) {
        m[ij] = inv[ij];
    }
}

__global__ void
predict_f32(const float * x, const float * state, const float * meta, int first, int count, float * y, float * raw) {
    int           h = blockIdx.x, kh = h % NK;
    const float * m = meta + size_t(h) * Meta;
    for (int i = threadIdx.x; i < C * D; i += blockDim.x) {
        int   t = i / D, v = i % D;
        float sk = 0, sq = 0;
        if (t < count) {
            for (int d = 0; d < D; ++d) {
                float s = state[(h * D + v) * D + d];
                sk += s * x[size_t(first + t) * N + (NK + kh) * D + d];
                sq += s * x[size_t(first + t) * N + kh * D + d];
            }
            y[(h * C + t) * D + v] =
                m[2 * C * C + C + t] * (x[size_t(first + t) * N + 4096 + h * D + v] - m[2 * C * C + t] * sk);
            raw[size_t(first + t) * NV + h * D + v] = m[2 * C * C + t] * sq * (1.f / sqrtf(128.f));
        } else {
            y[(h * C + t) * D + v] = 0;
        }
    }
}

__global__ void solve_f32(const float * meta, const float * y, float * delta, int count) {
    int           h = blockIdx.x;
    const float * m = meta + size_t(h) * Meta;
    for (int i = threadIdx.x; i < C * D; i += blockDim.x) {
        int   t = i / D, v = i % D;
        float s = 0;
        if (t < count) {
            for (int j = 0; j <= t; ++j) {
                s += m[t * C + j] * y[(h * C + j) * D + v];
            }
        }
        delta[(h * C + t) * D + v] = s;
    }
}

__global__ void output_f32(const float * meta, const float * delta, float * raw, int first, int count) {
    int           h = blockIdx.x;
    const float * p = meta + size_t(h) * Meta + C * C;
    for (int i = threadIdx.x; i < count * D; i += blockDim.x) {
        int   t = i / D, v = i % D;
        float s = raw[size_t(first + t) * NV + h * D + v];
        for (int j = 0; j <= t; ++j) {
            s += p[t * C + j] * delta[(h * C + j) * D + v];
        }
        raw[size_t(first + t) * NV + h * D + v] = s;
    }
}

__global__ void carry_f32(const float * x,
                          const float * meta,
                          const float * delta,
                          float *       state,
                          int           first,
                          int           count) {
    int           h = blockIdx.x, kh = h % NK;
    const float * m = meta + size_t(h) * Meta;
    for (int i = threadIdx.x; i < D * D; i += blockDim.x) {
        int   v = i / D, d = i % D;
        float s = m[2 * C * C + count - 1] * state[h * D * D + i];
        for (int j = 0; j < count; ++j) {
            s += (m[2 * C * C + 2 * C + j] * delta[(h * C + j) * D + v]) * x[size_t(first + j) * N + (NK + kh) * D + d];
        }
        state[h * D * D + i] = s;
    }
}

// One fixed matrix-core geometry: one 32-lane wave / 16x16 output tile.
// Fragments are row-major A and transposed-B rows. Accumulator element e is
// output [2*e + lane/16, lane%16]. Stored recurrent state remains FP32.
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

__global__ void
predict_wmma(const float * x, const float * state, const float * meta, int first, int count, float * y, float * raw) {
    int           h = blockIdx.z, kh = h % NK, lane = threadIdx.x;
    int           rt = blockIdx.y * 16, cv = blockIdx.x * 16;
    const float * m  = meta + size_t(h) * Meta;
    Float8        sk = {}, sq = {};
    for (int kb = 0; kb < D; kb += 16) {
        Half16 ka, qa, sb;
        for (int j = 0; j < 16; ++j) {
            int t = rt + lane % 16;
            ka[j] = t < count ? (_Float16) x[size_t(first + t) * N + (NK + kh) * D + kb + j] : (_Float16) 0;
            qa[j] = t < count ? (_Float16) x[size_t(first + t) * N + kh * D + kb + j] : (_Float16) 0;
            sb[j] = (_Float16) state[(h * D + cv + lane % 16) * D + kb + j];
        }
        sk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka, sb, sk);
        sq = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, sb, sq);
    }
    for (int e = 0; e < 8; ++e) {
        int t = rt + 2 * e + lane / 16, v = cv + lane % 16;
        if (t < count) {
            y[(h * C + t) * D + v] =
                m[2 * C * C + C + t] * (x[size_t(first + t) * N + 4096 + h * D + v] - m[2 * C * C + t] * sk[e]);
            raw[size_t(first + t) * NV + h * D + v] = m[2 * C * C + t] * sq[e] * (1.f / sqrtf(128.f));
        } else {
            y[(h * C + t) * D + v] = 0;
        }
    }
}

template <bool Output>
__global__ void causal_wmma(const float * meta, const float * input, float * out, int first, int count) {
    int           h = blockIdx.z, lane = threadIdx.x, rt = blockIdx.y * 16, cv = blockIdx.x * 16;
    const float * m   = meta + size_t(h) * Meta + (Output ? C * C : 0);
    Float8        acc = {};
    // Only strictly earlier 16-row tiles enter WMMA. The diagonal tile is
    // explicitly masked FP32 arithmetic: multiplying a triangular zero by a
    // future NaN in a dense WMMA tile would otherwise poison preceding rows.
    for (int jb = 0; jb < rt; jb += 16) {
        Half16 a, b;
        for (int j = 0; j < 16; ++j) {
            a[j] = (_Float16) m[(rt + lane % 16) * C + jb + j];
            b[j] = (_Float16) input[(h * C + jb + j) * D + cv + lane % 16];
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
    }
    for (int e = 0; e < 8; ++e) {
        int t = rt + 2 * e + lane / 16, v = cv + lane % 16;
        if (t < count) {
            float s = acc[e];
            for (int j = rt; j <= t; ++j) {
                s += m[t * C + j] * input[(h * C + j) * D + v];
            }
            if constexpr (Output) {
                out[size_t(first + t) * NV + h * D + v] += s;
            } else {
                out[(h * C + t) * D + v] = s;
            }
        } else if constexpr (!Output) {
            out[(h * C + t) * D + v] = 0;
        }
    }
}

__global__ void carry_wmma(const float * x,
                           const float * meta,
                           const float * delta,
                           float *       state,
                           int           first,
                           int           count) {
    int           h = blockIdx.z, kh = h % NK, lane = threadIdx.x, rv = blockIdx.y * 16, cd = blockIdx.x * 16;
    const float * m = meta + size_t(h) * Meta;
    Float8        acc;
    for (int e = 0; e < 8; ++e) {
        acc[e] = m[2 * C * C + count - 1] * state[(h * D + rv + 2 * e + lane / 16) * D + cd + lane % 16];
    }
    for (int jb = 0; jb < C; jb += 16) {
        Half16 a, b;
        for (int j = 0; j < 16; ++j) {
            int t = jb + j;
            a[j]  = t < count ? (_Float16) delta[(h * C + t) * D + rv + lane % 16] : (_Float16) 0;
            b[j] =
                t < count ?
                    (_Float16) (m[2 * C * C + 2 * C + t] * x[size_t(first + t) * N + (NK + kh) * D + cd + lane % 16]) :
                    (_Float16) 0;
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
    }
    for (int e = 0; e < 8; ++e) {
        state[(h * D + rv + 2 * e + lane / 16) * D + cd + lane % 16] = acc[e];
    }
}
}  // namespace chunked

size_t prefill_gdn_chunked_workspace_floats(int rows) {
    if (rows < 1 || rows > 512) {
        throw std::invalid_argument("chunked GDN rows outside 1..512");
    }
    return size_t(rows) * 12288 + size_t((rows + 31) / 32) * 32 * chunked::Meta + 2 * 32 * 32 * 128;
}

void prefill_gdn_chunked(const float * qkv,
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
                         GDNChunkMath  math,
                         float         eps,
                         hipStream_t   stream) {
    using namespace chunked;
    size_t need = prefill_gdn_chunked_workspace_floats(rows);
    if (!qkv || !z || !alpha || !beta || !cw || !dt || !decay || !nw || !history || !state || !out || !work ||
        work_floats < need || base < 0 || capacity < base || rows > capacity - base || !std::isfinite(eps) ||
        eps <= 0 || (math != GDNChunkMath::FP32 && math != GDNChunkMath::FP16WMMA)) {
        throw std::invalid_argument("invalid/unsupported chunked GDN buffers, bounds or math");
    }
    float * raw   = work + size_t(rows) * N;
    float * meta  = raw + size_t(rows) * NV;
    float * y     = meta + size_t((rows + 31) / 32) * H * Meta;
    float * delta = y + H * C * D;
    conv<<<N / 128, 128, 0, stream>>>(N, 4, rows, qkv, cw, history, work);
    check();
    normalize<<<dim3(32, rows), 256, 0, stream>>>(work, N, eps, 1.f / sqrtf(128.f));
    check();
    prepare<<<dim3(H, (rows + 31) / 32), 256, 0, stream>>>(work, alpha, beta, dt, decay, rows, meta);
    check();
    for (int first = 0; first < rows; first += C) {
        int           count = std::min(C, rows - first);
        const float * m     = meta + size_t(first / C) * H * Meta;
        if (math == GDNChunkMath::FP32) {
            predict_f32<<<H, 256, 0, stream>>>(work, state, m, first, count, y, raw);
            check();
            solve_f32<<<H, 256, 0, stream>>>(m, y, delta, count);
            check();
            output_f32<<<H, 256, 0, stream>>>(m, delta, raw, first, count);
            check();
            carry_f32<<<H, 256, 0, stream>>>(work, m, delta, state, first, count);
            check();
        } else {
            predict_wmma<<<dim3(8, 2, H), 32, 0, stream>>>(work, state, m, first, count, y, raw);
            check();
            causal_wmma<false><<<dim3(8, 2, H), 32, 0, stream>>>(m, y, delta, first, count);
            check();
            causal_wmma<true><<<dim3(8, 2, H), 32, 0, stream>>>(m, delta, raw, first, count);
            check();
            carry_wmma<<<dim3(8, 8, H), 32, 0, stream>>>(work, m, delta, state, first, count);
            check();
        }
    }
    gate<<<rows * H, 128, 0, stream>>>(raw, nw, z, out, eps);
    check();
}
}  // namespace gungnir
