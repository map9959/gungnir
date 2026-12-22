#include "m4_attention.hpp"
#include "m4_megakernel.hpp"
#include "m4_paired_gu.hpp"
#include "m4_quant.hpp"
#include "m4_replay.hpp"
#include "m4_router.hpp"
#include "m4_trunk.hpp"

#include <hip/hip_fp16.h>

#include <climits>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gungnir {
namespace trunk {
void route_router(const float * logits, int * ids, float * weights, int rows) {
    gung95::route(logits, ids, weights, rows);
}

void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

void require(bool b, const char * s) {
    if (!b) {
        throw std::invalid_argument(s);
    }
}

struct Layer {
    Matrix         m[MKMatrixCount];
    void *         v[MKVectorCount]{};
    bool           set = false, attention = false;
    m4::ReplayView replay;
};

struct CycleState {
    int base;
    int rows;
    int previous_rows;
    int accepted;
    int old_bank;
};

struct Buffers {
    static constexpr int N = 16;
    float                attention_normalized[N * 4608];
    float       x[N * 2048], norm[N * 2048], update[N * 2048], qkv[N * 8192], z[N * 4096], alpha[N * 32], beta[N * 32];
    float       key[N * 512], value[N * 512], mixed[4 * 4096], conv[N * 8192], raw[4 * 4096];
    float       router[N * 256], weights[N * 8], eg[4 * 4096], eu[4 * 4096], ea[4 * 4096], eo[N * 16384];
    float       sg[4 * 512], su[4 * 512], sa[N * 512], so[N * 2048], gate[N];
    int         ids[N * 8];
    int8_t      quant[N * 4096];
    float       scale[N * 128], sum[N * 128];
    int8_t      quant_sa[4 * 8 * 512];
    float       scale_sa[4 * 8 * 16], sum_sa[4 * 8 * 16];
    m4::Control control;
    m4::Control tail;
    CycleState  cycle_state;
    // Retention captures actual GPU routing without extra per-layer launches or
    // host synchronization. stats() performs one readback after the traversal.
    m4::ExpertUnion maps[40];
};

__global__ void setup(m4::Control * c, int rows) {
    c->tokens = rows;
}

__global__ void embed(Matrix w, const int * tokens, float * out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= 2048) {
        return;
    }
    int token = tokens[t];
    if (token < 0 || token >= w.rows) {
        out[t * 2048 + i] = NAN;
        return;
    }
    auto p            = static_cast<const unsigned char *>(w.data) + (size_t(token) * 64 + i / 32) * 34;
    out[t * 2048 + i] = __half2float(__ushort_as_half(unsigned(p[0]) | unsigned(p[1]) << 8)) *
                        reinterpret_cast<const int8_t *>(p + 2)[i % 32];
}

__global__ void gate_norm(float * x, const float * z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] *= z[i] / (1.f + expf(-z[i]));
}

template <int Threads> __device__ float norm_sum(float sum, float * scratch) {
    const int lane = threadIdx.x % 32;
    for (int mask = 16; mask; mask /= 2) {
        sum += __shfl_xor(sum, mask, 32);
    }
    if (!lane) {
        scratch[threadIdx.x / 32] = sum;
    }
    __syncthreads();
    sum = lane < Threads / 32 ? scratch[lane] : 0.f;
    for (int mask = 16; mask; mask /= 2) {
        sum += __shfl_xor(sum, mask, 32);
    }
    __syncthreads();
    return sum;
}

// One 256-thread CTA owns one contiguous 128-value head; high four warps
// contribute explicit zero padding. Same wave-first RMS tree as hip_mixers.
__global__ void gatednorm_rows(const float * raw, const float * weight, const float * z, float * out) {
    __shared__ float scratch[8];
    const int        i     = threadIdx.x;
    const size_t     base  = size_t(blockIdx.x) * 128;
    const float      x     = i < 128 ? raw[base + i] : 0.f;
    const float      sum   = norm_sum<256>(fmaf(x, x, 0.f), scratch);
    const float      scale = rsqrtf(sum / 128.f + 1.e-6f);
    if (i < 128) {
        const float normalized = (scale * x) * weight[i];
        const float gate       = z[base + i];
        out[base + i]          = normalized * (gate / (1.f + expf(-gate)));
    }
}

// Preserve the 1024-thread logical partition: each lane accumulates its two
// values in original order, then wave-first and zero-padded warp-sum reduction.
__global__ void rms_rows_2048(const float * x, const float * weight, float * out) {
    __shared__ float scratch[32];
    const int        i    = threadIdx.x;
    const size_t     base = size_t(blockIdx.x) * 2048;
    const float      a = x[base + i], b = x[base + i + 1024];
    float            sum = fmaf(a, a, 0.f);
    sum                  = fmaf(b, b, sum);
    sum                  = norm_sum<1024>(sum, scratch);
    const float scale    = rsqrtf(sum / 2048.f + 1.e-6f);
    out[base + i]        = (scale * a) * weight[i];
    out[base + i + 1024] = (scale * b) * weight[i + 1024];
}

void norm_rows(const float * x, const float * weight, float * out, int rows) {
    rms_rows_2048<<<rows, 1024>>>(x, weight, out);
    check(hipGetLastError());
}

// ============================================================================
// Phase 5 Fused Decode Kernels (Graph-Capture Safe, 100% Occupancy, Zero Spills)
// ============================================================================

// Fused Kernel 1 of 2-Kernel GDN Decode: Causal Conv1D + SiLU + Q/K Head RMSNorm (1 block = 1 head of 128 ch!).
template <bool Independent>
__global__ __launch_bounds__(128) void replay_conv_norm_2k(m4::ReplayView v,
                                                           const CycleState * __restrict__ cs,
                                                           const float * __restrict__ input,
                                                           const float * __restrict__ weight,
                                                           float * __restrict__ output,
                                                           const int * slots) {
    __shared__ float wsum[4];
    const int        blk  = int(blockIdx.x);  // 0..63 (0..31 = Q/K heads, 32..63 = V)
    const int        tid  = int(threadIdx.x);
    const int        ch   = blk * 128 + tid;
    const int        lane = tid & 31;
    const int        wid  = tid >> 5;
    m4::ReplayCycle  c;
    if constexpr (Independent) {
        const int row = blockIdx.y;
        v.convhistory += size_t(slots[row]) * m4::replay_history_floats;
        input += row * m4::replay_channels;
        output += row * m4::replay_channels;
    } else {
        c = { cs->rows, cs->previous_rows, cs->accepted, cs->old_bank };
    }
    const float * old  = v.journal[c.old_bank];
    float *       next = v.journal[c.old_bank ^ 1];
    const int     acc  = m4::replay_accepted(c);

    float h0 = v.convhistory[ch * 3 + 0];
    float h1 = v.convhistory[ch * 3 + 1];
    float h2 = v.convhistory[ch * 3 + 2];
    for (int r = 0; r < acc; ++r) {
        h0 = h1;
        h1 = h2;
        h2 = old[size_t(r) * m4::journal_stride + m4::journal_conv + ch];
    }
    const float4 cw = *reinterpret_cast<const float4 *>(weight + ch * 4);
    for (int r = 0; r < c.rows; ++r) {
        const float x = input[size_t(r) * m4::replay_channels + ch];
        float       s = fmaf(x, cw.w, fmaf(h2, cw.z, fmaf(h1, cw.y, h0 * cw.x)));
        h0            = h1;
        h1            = h2;
        h2            = x;
        if (r == 0) {
            v.convhistory[ch * 3 + 0] = h0;
            v.convhistory[ch * 3 + 1] = h1;
            v.convhistory[ch * 3 + 2] = h2;
        } else {
            next[size_t(r - 1) * m4::journal_stride + m4::journal_conv + ch] = x;
        }
        s = s / (1.0f + expf(-s));
        if (blk < 32) {
            float sq = m4::replay_sum(s * s);
            if (!lane) {
                wsum[wid] = sq;
            }
            __syncthreads();
            const float tot = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
            s               = (1.0f / sqrtf(128.0f)) * (rsqrtf(tot / 128.0f + 1.e-6f / 128.0f) * s);
            __syncthreads();
        }
        output[size_t(r) * m4::replay_channels + ch] = s;
    }
}

// Fused Kernel 2 of 2-Kernel GDN Decode:
//   Journal Save + State Replay/Recurrence + 128-dim RMSNorm + SsmNorm * SiLU(z) + Q8_1 Quantize!
// 32 blocks (1 per value head) x 512 threads (16 waves = 8 V-cols/wave).
// LDS caches Q/K/V and prior journal rows once per head (16x less DRAM traffic), ZERO raw/mixed DRAM writes!
template <bool Independent>
__global__ __launch_bounds__(512) void replay_recur_gatednorm_quant_2k(m4::ReplayView v,
                                                                       const CycleState * __restrict__ cs,
                                                                       const float * __restrict__ conv,
                                                                       const float * __restrict__ alpha,
                                                                       const float * __restrict__ beta,
                                                                       const float * __restrict__ dt,
                                                                       const float * __restrict__ decay,
                                                                       const float * __restrict__ nw,
                                                                       const float * __restrict__ z,
                                                                       int8_t * __restrict__ out_q8,
                                                                       float * __restrict__ out_scale,
                                                                       float * __restrict__ out_sum,
                                                                       const int * slots) {
    __shared__ float q_s[4][128];
    __shared__ float k_s[4][128];
    __shared__ float v_s[4][128];
    __shared__ float ok_s[3][128];
    __shared__ float ov_s[3][128];
    __shared__ float raw_s[4][128];
    __shared__ float g_s[4], b_s[4], og_s[3], ob_s[3];
    __shared__ float sq_s[4][4];

    const int       h    = int(blockIdx.x);  // 0..31
    const int       kh   = h & 15;
    const int       tid  = int(threadIdx.x);
    const int       lane = tid & 31;
    const int       wid  = tid >> 5;  // 0..15
    m4::ReplayCycle c;
    if constexpr (Independent) {
        const int row = blockIdx.y;
        v.state += size_t(slots[row]) * m4::replay_state_floats;
        conv += row * m4::replay_channels;
        alpha += row * 32;
        beta += row * 32;
        z += row * 4096;
        out_q8 += row * 4096;
        out_scale += row * 128;
        out_sum += row * 128;
    } else {
        c = { cs->rows, cs->previous_rows, cs->accepted, cs->old_bank };
    }
    const int     rows = c.rows;
    const int     acc  = m4::replay_accepted(c);
    const float * old  = v.journal[c.old_bank];
    float *       next = v.journal[c.old_bank ^ 1];
    const float   dth  = dt[h];
    const float   dech = decay[h];

    // Load current Q/K/V + transformed gates into LDS & save speculative rows (r >= 1) to next journal.
    if (tid < 128) {
        for (int r = 0; r < rows; ++r) {
            const float * row_qkv = conv + size_t(r) * m4::replay_channels;
            const float   qv      = row_qkv[kh * 128 + tid];
            const float   kv      = row_qkv[(16 + kh) * 128 + tid];
            const float   vv      = row_qkv[(32 + h) * 128 + tid];
            q_s[r][tid]           = qv;
            k_s[r][tid]           = kv;
            v_s[r][tid]           = vv;
            if (r > 0) {
                float * dst = next + size_t(r - 1) * m4::journal_stride;
                if (h < 16) {
                    dst[m4::journal_k + h * 128 + tid] = kv;
                }
                dst[m4::journal_v + h * 128 + tid] = vv;
            }
        }
        for (int r = 0; r < acc; ++r) {
            const float * src = old + size_t(r) * m4::journal_stride;
            ok_s[r][tid]      = src[m4::journal_k + kh * 128 + tid];
            ov_s[r][tid]      = src[m4::journal_v + h * 128 + tid];
        }
    }
    if (tid < rows) {
        const float a  = alpha[tid * 32 + h] + dth;
        const float sp = a > 20.0f ? a : logf(1.0f + expf(a));
        const float g  = expf(sp * dech);
        const float b  = 1.0f / (1.0f + expf(-beta[tid * 32 + h]));
        g_s[tid]       = g;
        b_s[tid]       = b;
        if (tid > 0) {
            float * dst               = next + size_t(tid - 1) * m4::journal_stride;
            dst[m4::journal_g + h]    = g;
            dst[m4::journal_beta + h] = b;
        }
    }
    if (tid < acc) {
        const float * src = old + size_t(tid) * m4::journal_stride;
        og_s[tid]         = src[m4::journal_g + h];
        ob_s[tid]         = src[m4::journal_beta + h];
    }
    __syncthreads();

    // 16 waves x 8 V-cols = 128 V-cols of head h! Each lane holds 4 K-dims (lane + j*32).
    constexpr float inv_sqrt_d = 1.0f / 11.313708498984761f;  // 1/sqrt(128)
    for (int ci = 0; ci < 8; ++ci) {
        const int col = wid * 8 + ci;
        float *   sp  = v.state + size_t(h * 128 + col) * 128 + lane;
        float     s0 = sp[0], s1 = sp[32], s2 = sp[64], s3 = sp[96];

        for (int r = 0; r < acc; ++r) {
            const float k0 = ok_s[r][lane], k1 = ok_s[r][lane + 32], k2 = ok_s[r][lane + 64], k3 = ok_s[r][lane + 96];
            const float g = og_s[r], b = ob_s[r];
            float       p = m4::replay_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float d = (ov_s[r][col] - g * p) * b;
            s0            = fmaf(g, s0, k0 * d);
            s1            = fmaf(g, s1, k1 * d);
            s2            = fmaf(g, s2, k2 * d);
            s3            = fmaf(g, s3, k3 * d);
        }

        for (int r = 0; r < rows; ++r) {
            const float k0 = k_s[r][lane], k1 = k_s[r][lane + 32], k2 = k_s[r][lane + 64], k3 = k_s[r][lane + 96];
            const float q0 = q_s[r][lane], q1 = q_s[r][lane + 32], q2 = q_s[r][lane + 64], q3 = q_s[r][lane + 96];
            const float g = g_s[r], b = b_s[r];
            float       p = m4::replay_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            const float d = (v_s[r][col] - g * p) * b;
            s0            = fmaf(g, s0, k0 * d);
            s1            = fmaf(g, s1, k1 * d);
            s2            = fmaf(g, s2, k2 * d);
            s3            = fmaf(g, s3, k3 * d);
            if (r == 0) {
                sp[0]  = s0;
                sp[32] = s1;
                sp[64] = s2;
                sp[96] = s3;
            }
            const float out = m4::replay_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3)))) * inv_sqrt_d;
            if (!lane) {
                raw_s[r][col] = out;
            }
        }
    }
    __syncthreads();

    // Fused 128-dim RMSNorm + SsmNorm * SiLU(z) + Q8_1 Quantize!
    // 16 waves = 4 rows (r = wid>>2) x 4 groups of 32 dims (g4 = wid&3)!
    const int r  = wid >> 2;
    const int g4 = wid & 3;
    float     rv = 0.0f;
    if (r < rows) {
        rv             = raw_s[r][g4 * 32 + lane];
        const float sq = m4::replay_sum(rv * rv);
        if (!lane) {
            sq_s[r][g4] = sq;
        }
    }
    __syncthreads();
    if (r < rows) {
        const float tot = (sq_s[r][0] + sq_s[r][1]) + (sq_s[r][2] + sq_s[r][3]);
        const float sc  = rsqrtf(tot / 128.0f + 1.e-6f);
        const int   col = g4 * 32 + lane;
        const float zv  = z[size_t(r) * 4096 + h * 128 + col];
        const float y   = ((sc * rv) * nw[col]) * (zv / (1.0f + expf(-zv)));
        float       mx = fabsf(y), sm = y;
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            mx = fmaxf(mx, __shfl_xor(mx, m, 32));
            sm += __shfl_xor(sm, m, 32);
        }
        const int   grp         = r * 128 + h * 4 + g4;
        const float dq          = mx / 127.0f;
        out_q8[grp * 32 + lane] = (mx == 0.0f) ? 0 : int8_t(roundf(y / dq));
        if (!lane) {
            out_scale[grp] = __half2float(__float2half_rn(dq));
            out_sum[grp]   = __half2float(__float2half_rn(sm));
        }
    }
}

// The graph captures addresses only. Both the selected slot and the length of
// its prefix can change on every launch.
struct BatchKV {
    const int * slots;
    const int * positions;
    int         capacity;
    void *      keys;
    void *      values;

    template <bool Q8> __device__ unsigned char * head(void * cache, int row, int h) const {
        const size_t slot_bytes = size_t(capacity) * 2 * (Q8 ? 272 : 512);
        return static_cast<unsigned char *>(cache) + slots[row] * slot_bytes + size_t(h) * capacity * (Q8 ? 272 : 512);
    }
};

template <bool Q8>
__global__ void batch_rope(Buffers * b, BatchKV kv, const float * qw, const float * kw, float theta) {
    __shared__ float scratch[8], pair[64];
    const int        r = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    const int        pos = kv.positions[r];
    const float      x   = h < 16 ? b->qkv[r * 8192 + h * 512 + i] : b->key[r * 512 + (h - 16) * 256 + i];
    const float      sq  = norm_sum<256>(x * x, scratch);
    float            y   = (rsqrtf(sq / 256.f + 1.e-6f) * x) * (h < 16 ? qw[i] : kw[i]);
    if (i < 64) {
        pair[i] = y;
    }
    __syncthreads();
    if (i < 64) {
        const int j = i & 31;
        float     sn, cs;
        sincosf(float(pos) * powf(theta, float(j)), &sn, &cs);
        y = i < 32 ? pair[j] * cs - pair[j + 32] * sn : pair[j] * sn + pair[j + 32] * cs;
    }
    if (h < 16) {
        b->attention_normalized[r * 4096 + h * 256 + i] = y * 0.0625f;
        return;
    }
    auto        k     = kv.head<Q8>(kv.keys, r, h - 16);
    auto        v     = kv.head<Q8>(kv.values, r, h - 16);
    const float value = b->value[r * 512 + (h - 16) * 256 + i];
    if constexpr (Q8) {
        const int off = pos * 272 + (i >> 5) * 34;
        m4_mk::store_kv_q8_group(k + off, y, i & 31);
        m4_mk::store_kv_q8_group(v + off, value, i & 31);
    } else {
        reinterpret_cast<__half *>(k)[pos * 256 + i] = __float2half(y);
        reinterpret_cast<__half *>(v)[pos * 256 + i] = __float2half(value);
    }
}

template <bool Q8> __device__ __forceinline__ void load_kv8(const unsigned char * head, int t, int dim, __half * dst) {
    if constexpr (Q8) {
        const auto  block = head + t * 272 + (dim >> 5) * 34;
        const float scale = m4_mk::half_at(block);
        const auto  q     = reinterpret_cast<const int8_t *>(block + 2) + (dim & 31);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = __float2half_rn(scale * float(q[i]));
        }
    } else {
        *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(head + t * 512 + dim * 2);
    }
}

// Same 20 splits and reduction order as single-row attention_batch_splitkv_dev.
// Each CTA shares an 8-token KV tile across the eight query heads of one slot.
constexpr int batch_splits = 20;

template <bool Q8> __global__ void batch_attention_split(const Buffers * b, BatchKV kv, float * workspace) {
    alignas(16) __shared__ __half keys[8][256], values[8][256];
    const int                     r = blockIdx.z, split = blockIdx.x, kh = blockIdx.y;
    const int                     wave = threadIdx.x >> 5, lane = threadIdx.x & 31, dim = lane * 8;
    const int                     h = kh * 8 + wave;
    const int                     n = kv.positions[r] + 1, chunk = (n + batch_splits - 1) / batch_splits;
    const int                     end = min(n, (split + 1) * chunk);
    const auto                    k   = kv.head<Q8>(kv.keys, r, kh);
    const auto                    v   = kv.head<Q8>(kv.values, r, kh);
    float                         q[8], acc[8]{};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        q[j] = b->attention_normalized[r * 4096 + h * 256 + dim + j];
    }
    float peak = -INFINITY, denom = 0;
    for (int t = split * chunk; t < end; t += 8) {
        const int count = min(8, end - t);
        if (wave < count) {
            load_kv8<Q8>(k, t + wave, dim, keys[wave] + dim);
            load_kv8<Q8>(v, t + wave, dim, values[wave] + dim);
        }
        __syncthreads();
        for (int i = 0; i < count; ++i) {
            float dot = 0;
#pragma unroll
            for (int j = 7; j >= 0; --j) {
                dot = fmaf(q[j], __half2float(keys[i][dim + j]), dot);
            }
            dot              = m4_mk::wave_red(dot);
            const float next = fmaxf(peak, dot), a = expf(peak - next), p = expf(dot - next);
            denom = denom * a + p;
            peak  = next;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = fmaf(acc[j], a, p * __half2float(values[i][dim + j]));
            }
        }
        __syncthreads();
    }
    float * dst = workspace + ((r * 16 + h) * batch_splits + split) * 258;
    if (!lane) {
        dst[0] = peak;
        dst[1] = denom;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        dst[2 + dim + j] = acc[j];
    }
}

__global__ void batch_attention_reduce(Buffers * b, const float * workspace) {
    const int     r = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    const float * base = workspace + (r * 16 + h) * batch_splits * 258;
    float         peak = -INFINITY, denom = 0, acc = 0;
    for (int s = 0; s < batch_splits; ++s) {
        peak = fmaxf(peak, base[s * 258]);
    }
    for (int s = 0; s < batch_splits; ++s) {
        const float * p = base + s * 258;
        if (p[1] > 0.f) {
            const float w = expf(p[0] - peak);
            denom += p[1] * w;
            acc = fmaf(p[2 + i], w, acc);
        }
    }
    const float gate = b->qkv[r * 8192 + h * 512 + 256 + i];
    const float y    = (acc / denom) * (1.f / (1.f + expf(-gate)));
    const int   idx  = r * 4096 + h * 256 + i;
    const float dq   = m4_mk::wave_red<true>(fabsf(y)) / 127.f;
    const float sum  = m4_mk::wave_red(y);
    b->quant[idx]    = dq == 0.f ? 0 : int8_t(roundf(y / dq));
    if (!(i & 31)) {
        b->scale[idx / 32] = __half2float(__float2half_rn(dq));
        b->sum[idx / 32]   = __half2float(__float2half_rn(sum));
    }
}

// Fused ResidualAdd (optional) + RMSNorm(2048) + Q8_1 Quantize (1 CTA = 1 row, 512 threads).
template <bool AddResidual>
__global__ __launch_bounds__(512) void residual_norm_q8_kernel(float * __restrict__ x,
                                                               const float * __restrict__ upd,
                                                               const float * __restrict__ weight,
                                                               float * __restrict__ norm_out,
                                                               int8_t * __restrict__ q_out,
                                                               float * __restrict__ sc_out,
                                                               float * __restrict__ sm_out,
                                                               float * __restrict__ hidden_copy) {
    __shared__ float scratch[16];
    const int        r = int(blockIdx.x);
    m4_mk::norm_quant_row_2048<AddResidual>(x + size_t(r) * 2048, upd ? upd + size_t(r) * 2048 : nullptr, weight,
                                            norm_out + size_t(r) * 2048, q_out + size_t(r) * 2048,
                                            sc_out + size_t(r) * 64, sm_out + size_t(r) * 64, scratch);
    if (hidden_copy) {
        __syncthreads();
        const int     tid = int(threadIdx.x);
        float *       hd  = hidden_copy + size_t(r) * 2048;
        const float * ns  = norm_out + size_t(r) * 2048;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            hd[it * 512 + tid] = ns[it * 512 + tid];
        }
    }
}

// Fused SharedGate + SharedUp + SiLU*Mul (Q8_0, N=512, K=2048 -> 64 blocks x 256 threads = 512 waves).
__global__ __launch_bounds__(256) void shared_gu_silu_batch_kernel(Matrix wg,
                                                                   Matrix wu,
                                                                   const int8_t * __restrict__ x,
                                                                   const float * __restrict__ scale,
                                                                   float * __restrict__ sa,
                                                                   int rows) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    if (row < wg.rows) {
        m4_mk::shared_gu_silu_row(wg, wu, x, scale, sa, rows, row);
    }
}

// Batched CombineExperts + ResidualAdd across all rows=1..4 in 1 launch (grid: (8, rows), block: 256).
__global__ __launch_bounds__(256) void combine_experts_batch_kernel(float * __restrict__ x,
                                                                    const float * __restrict__ eo,
                                                                    const float * __restrict__ weights,
                                                                    const float * __restrict__ so,
                                                                    const float * __restrict__ gate) {
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int r   = int(blockIdx.y);
    if (col >= 2048) {
        return;
    }
    const float * er  = eo + size_t(r) * 16384 + col;
    const float * wr  = weights + size_t(r) * 8;
    float         acc = er[0] * wr[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) {
        acc = fmaf(er[size_t(k) * 2048], wr[k], acc);
    }
    const float sig = 1.0f / (1.0f + expf(-gate[r]));
    x[size_t(r) * 2048 + col] += fmaf(so[size_t(r) * 2048 + col], sig, acc);
}

void prepare_norm_q8(const float *       x,
                     const float *       weight,
                     float *             out,
                     int8_t *            q,
                     float *             d,
                     float *             s,
                     const m4::Control * control,
                     int                 rows) {
    norm_rows(x, weight, out, rows);
    m4::quantize(out, q, d, s, 2048, false, control);
}

__global__ void argmax_rows(const float * x, int n, int * out) {
    __shared__ float val[256];
    __shared__ int   ids[256];
    int              t = threadIdx.x, id = INT_MAX;
    float            best = -INFINITY;
    x += size_t(blockIdx.x) * n;
    for (int i = t; i < n; i += 256) {
        if (x[i] > best || (x[i] == best && i < id)) {
            best = x[i];
            id   = i;
        }
    }
    val[t] = best;
    ids[t] = id;
    __syncthreads();
    for (int d = 128; d; d /= 2) {
        if (t < d && (val[t + d] > val[t] || (val[t + d] == val[t] && ids[t + d] < ids[t]))) {
            val[t] = val[t + d];
            ids[t] = ids[t + d];
        }
        __syncthreads();
    }
    if (!t) {
        out[blockIdx.x] = ids[0];
    }
}

uint64_t matrix_bytes(Matrix m) {
    const int type = m.type;
    return uint64_t(m.cols) /
           (type == 0                                 ? 1 :
            (type == 8 || type == 100 || type == 101) ? 32 :
                                                        256) *
           (type == 0   ? 4 :
            type == 8   ? 34 :
            type == 100 ? 18 :
            type == 101 ? 34 :
            type == 12  ? 144 :
            type == 13  ? 176 :
                          210) *
           m.rows;
}

void shape(Matrix & m, int cols, int rows, int experts, int type) {
    const bool ok_type = (m.type == type) || (type == 8 && experts == 1 && (m.type == 100 || m.type == 101));
    require(m.data && m.cols == cols && m.rows == rows && m.experts == experts && ok_type,
            "M4 matrix shape/type mismatch");
    const uint64_t bytes = matrix_bytes(m);
    if (!m.expert_stride && experts == 1) {
        m.expert_stride = bytes;
    }
    require(m.expert_stride >= bytes, "M4 matrix stride mismatch");
}
}  // namespace trunk

struct GraphKey {
    int         rows        = 0;
    const int * tokens      = nullptr;
    float *     logits      = nullptr;
    int *       argmax      = nullptr;
    float *     hidden      = nullptr;
    bool        kv_q8       = false;
    const int * slots       = nullptr;
    const int * positions   = nullptr;
    int         verify_slot = 0;

    bool operator==(const GraphKey & o) const {
        return rows == o.rows && tokens == o.tokens && logits == o.logits && argmax == o.argmax && hidden == o.hidden &&
               kv_q8 == o.kv_q8 && slots == o.slots && positions == o.positions && verify_slot == o.verify_slot;
    }
};

struct GraphEntry {
    GraphKey       key;
    hipGraphExec_t exec = nullptr;
};

class MK4Handle {
  public:
    int capacity, gpu = 0, slot = 0, verify_slots = 1;

    struct Cursor {
        int origin = 0, lastbase = -1, previous = 0, bank = 0;
    } cursors[16];

    Cursor & cursor() { return cursors[slot]; }

    int                     coop_blocks = 0;
    bool                    ready = false, persistent = false, graph_mode = false, kv_q8 = false;
    MK4Stats                stats;
    trunk::Layer            layer[40];
    Matrix                  embedding, head;
    const float *           outputnorm = nullptr;
    trunk::Buffers *        b          = nullptr;
    float *                 workspace = nullptr, *logits = nullptr;
    unsigned long long *    arrivals     = nullptr;
    m4_mk::DeviceDesc *     d_desc       = nullptr;
    hipStream_t             graph_stream = nullptr;
    std::vector<GraphEntry> graphs;
    std::vector<void *>     owned;

    void clear_graphs() {
        for (auto & e : graphs) {
            if (e.exec) {
                (void) hipGraphExecDestroy(e.exec);
            }
        }
        graphs.clear();
    }

    template <class T> T * alloc(size_t n) {
        T * p = nullptr;
        trunk::check(hipMalloc(&p, n * sizeof(T)));
        try {
            owned.push_back(p);
        } catch (...) {
            (void) hipFree(p);
            throw;
        }
        return p;
    }

    ~MK4Handle() {
        clear_graphs();
        if (graph_stream) {
            (void) hipStreamDestroy(graph_stream);
        }
        for (auto p : owned) {
            (void) hipFree(p);
        }
    }
};

namespace trunk {
void valid(MK4Handle * h) {
    require(h, "null M4 handle");
    int gpu;
    check(hipGetDevice(&gpu));
    require(gpu == h->gpu, "M4 handle belongs to another device");
}

void editable(MK4Handle * h, int l) {
    valid(h);
    require(!h->ready && l >= 0 && l < 40, "invalid/finalized M4 layer");
}
}  // namespace trunk

MK4Handle * mk4_create(int capacity) {
    return mk4_create_slots(capacity, 1);
}

MK4Handle * mk4_create_slots(int capacity, int verify_slots) {
    using namespace trunk;
    require(capacity >= 256 && capacity % 256 == 0 && capacity <= 262144, "invalid M4 capacity");
    require(verify_slots >= 1 && verify_slots <= 16, "invalid M4 slot count");
    auto h          = std::make_unique<MK4Handle>();
    h->capacity     = capacity;
    h->verify_slots = verify_slots;
    check(hipGetDevice(&h->gpu));
    h->b         = h->alloc<Buffers>(1);
    h->workspace = h->alloc<float>(
        std::max<size_t>(attention_workspace_floats({}, capacity), Buffers::N * 16 * batch_splits * 258));
    h->logits   = h->alloc<float>(Buffers::N * 248320);
    h->arrivals = h->alloc<unsigned long long>(1);
    h->d_desc   = h->alloc<m4_mk::DeviceDesc>(1);
    check(hipStreamCreateWithFlags(&h->graph_stream, hipStreamNonBlocking));
    for (int i = 0; i < 40; ++i) {
        if (i % 4 != 3) {
            for (int j = 0; j < 2; ++j) {
                h->layer[i].replay.journal[j] = h->alloc<float>(m4::replay_journal_floats * verify_slots);
            }
        }
    }
    return h.release();
}

void mk4_set_layer(MK4Handle * h, int l, bool attention) {
    trunk::editable(h, l);
    trunk::require(attention == (l % 4 == 3), "invalid M4 layer mix");
    h->layer[l].attention = attention;
    h->layer[l].set       = true;
}

void mk4_set_matrix(MK4Handle * h, int l, int r, Matrix m) {
    trunk::editable(h, l);
    trunk::require(r >= 0 && r < MKMatrixCount, "invalid M4 matrix role");
    h->layer[l].m[r] = m;
}

void mk4_set_vector(MK4Handle * h, int l, int r, void * p) {
    trunk::editable(h, l);
    trunk::require(r >= 0 && r < MKVectorCount && p, "invalid M4 vector");
    h->layer[l].v[r] = p;
}

void mk4_finalize(MK4Handle * h, Matrix embedding, Matrix head, const float * norm) {
    using namespace trunk;
    valid(h);
    require(!h->ready && norm, "invalid M4 finalize");
    shape(embedding, 2048, 248320, 1, 8);
    shape(head, 2048, 248320, 1, 8);
    for (int i = 0; i < 40; ++i) {
        auto & l = h->layer[i];
        require(l.set && l.v[AttnNorm] && l.v[PostNorm], "missing M4 layer/norm");
        if (l.attention) {
            shape(l.m[Q], 2048, 8192, 1, 8);
            shape(l.m[K], 2048, 512, 1, 8);
            shape(l.m[V], 2048, 512, 1, 8);
            shape(l.m[O], 4096, 2048, 1, 8);
            require(l.v[QueryNorm] && l.v[KeyNorm] && l.v[KeyCache] && l.v[ValueCache], "missing M4 KV/norm");
        } else {
            shape(l.m[Qkv], 2048, 8192, 1, 8);
            shape(l.m[GateZ], 2048, 4096, 1, 8);
            shape(l.m[Alpha], 2048, 32, 1, 0);
            shape(l.m[Beta], 2048, 32, 1, 0);
            shape(l.m[SOut], 4096, 2048, 1, 8);
            require(l.v[ConvWeight] && l.v[Dt] && l.v[Decay] && l.v[SsmNorm] && l.v[ConvHistory] && l.v[Recurrent],
                    "missing M4 GDN state/weights");
            l.replay.state       = static_cast<float *>(l.v[Recurrent]);
            l.replay.convhistory = static_cast<float *>(l.v[ConvHistory]);
        }
        shape(l.m[Router], 2048, 256, 1, 0);
        shape(l.m[SharedRouter], 2048, 1, 1, 0);
        shape(l.m[ExpertGate], 2048, 512, 256, i == 39 ? 13 : 12);
        shape(l.m[ExpertUp], 2048, 512, 256, i == 39 ? 13 : 12);
        shape(l.m[ExpertDown], 512, 2048, 256, i == 34 || i == 38 || i == 39 ? 14 : 13);
        shape(l.m[SharedGate], 2048, 512, 1, 8);
        shape(l.m[SharedUp], 2048, 512, 1, 8);
        shape(l.m[SharedDown], 512, 2048, 1, 8);
    }
    h->embedding  = embedding;
    h->head       = head;
    h->outputnorm = norm;

    // Populate persistent cooperative megakernel descriptor (1 CTA per CU on gfx1151 -> 40 blocks x 512 threads).
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, h->gpu));
    int occ = 0;
    check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, m4_mk::mk4_persistent_megakernel, m4_mk::NT, 0));
    h->coop_blocks = std::min(prop.multiProcessorCount, 40);
    if (occ < 1) {
        h->coop_blocks = 0;
    }
    m4_mk::DeviceDesc desc{};
    for (int i = 0; i < 40; ++i) {
        for (int r = 0; r < MKMatrixCount; ++r) {
            desc.layers[i].m[r] = h->layer[i].m[r];
        }
        for (int r = 0; r < MKVectorCount; ++r) {
            desc.layers[i].v[r] = h->layer[i].v[r];
        }
        desc.layers[i].attention = h->layer[i].attention;
        desc.layers[i].replay    = h->layer[i].replay;
    }
    desc.embedding            = h->embedding;
    desc.head                 = h->head;
    desc.outputnorm           = h->outputnorm;
    desc.x                    = h->b->x;
    desc.norm                 = h->b->norm;
    desc.update               = h->b->update;
    desc.qkv                  = h->b->qkv;
    desc.z                    = h->b->z;
    desc.alpha                = h->b->alpha;
    desc.beta                 = h->b->beta;
    desc.key                  = h->b->key;
    desc.value                = h->b->value;
    desc.mixed                = h->b->mixed;
    desc.conv                 = h->b->conv;
    desc.raw                  = h->b->raw;
    desc.router               = h->b->router;
    desc.weights              = h->b->weights;
    desc.ea                   = h->b->ea;
    desc.eo                   = h->b->eo;
    desc.sa                   = h->b->sa;
    desc.so                   = h->b->so;
    desc.gate                 = h->b->gate;
    desc.attention_normalized = h->b->attention_normalized;
    desc.ids                  = h->b->ids;
    desc.quant                = h->b->quant;
    desc.scale                = h->b->scale;
    desc.sum                  = h->b->sum;
    desc.quant_sa             = h->b->quant_sa;
    desc.scale_sa             = h->b->scale_sa;
    desc.sum_sa               = h->b->sum_sa;
    desc.control              = &h->b->control;
    desc.maps                 = h->b->maps;
    desc.workspace            = h->workspace;
    desc.arrivals             = h->arrivals;
    desc.capacity             = h->capacity;
    desc.kv_q8                = h->kv_q8;
    desc.theta                = powf(10000000.0f, -2.0f / 64.0f);
    check(hipMemcpy(h->d_desc, &desc, sizeof(desc), hipMemcpyHostToDevice));

    h->ready = true;
    mk4_reset(h, 0);
}

void mk4_set_persistent(MK4Handle * h, bool enabled) {
    trunk::valid(h);
    h->persistent = enabled;
}

void mk4_set_graph_mode(MK4Handle * h, bool enabled) {
    trunk::valid(h);
    h->graph_mode = enabled;
}

void mk4_set_kv_q8(MK4Handle * h, bool enabled) {
    trunk::valid(h);
    if (h->kv_q8 != enabled) {
        h->kv_q8 = enabled;
        h->clear_graphs();
        if (h->ready) {
            trunk::check(hipMemcpy(&h->d_desc->kv_q8, &h->kv_q8, sizeof(h->kv_q8), hipMemcpyHostToDevice));
        }
    }
}

void mk4_select_slot(MK4Handle * h, int slot) {
    trunk::require(h && slot >= 0 && slot < h->verify_slots, "invalid M4 verification slot");
    if (slot != h->slot) {
        h->slot  = slot;
        h->stats = {};
    }
}

void mk4_reset(MK4Handle * h, int first) {
    using namespace trunk;
    if (h) {
        h->stats = {};
    }
    valid(h);
    require(first >= 0 && first < h->capacity, "invalid M4 reset origin");
    for (auto & l : h->layer) {
        for (auto p : l.replay.journal) {
            if (p) {
                check(hipMemsetAsync(p + h->slot * m4::replay_journal_floats, 0,
                                     m4::replay_journal_floats * sizeof(float)));
            }
        }
    }
    h->cursor() = { first };
}

static void run_trunk(MK4Handle * h,
                      const int * tokens,
                      int         rows,
                      int         base,
                      int         accepted,
                      float *     logits,
                      int *       argmax,
                      float *     hidden,
                      const int * slots,
                      const int * positions) {
    using namespace trunk;
    float * out_logits  = logits ? logits : (argmax ? h->logits : nullptr);
    int     verify_slot = slots ? 0 : h->slot;
    auto    cache       = [&](void * ptr) {
        return static_cast<unsigned char *>(ptr) + size_t(verify_slot) * h->capacity * 2 * (h->kv_q8 ? 272 : 512);
    };

    if (h->persistent && h->coop_blocks >= 2) {
        int    prev_rows = slots ? 0 : h->cursor().previous;
        int    old_bank  = slots ? 0 : h->cursor().bank;
        void * args[]    = { &h->d_desc,  &tokens, &rows,   &base,  &prev_rows, &accepted,   &old_bank,
                             &out_logits, &argmax, &hidden, &slots, &positions, &verify_slot };
        check(hipLaunchCooperativeKernel(reinterpret_cast<const void *>(m4_mk::mk4_persistent_megakernel),
                                         dim3(h->coop_blocks), dim3(m4_mk::NT), args, 0, nullptr));
        return;
    }

    if (h->graph_mode || slots || h->verify_slots > 1 || h->persistent) {
        auto b = h->b;
        if (!slots) {
            const CycleState cs{ base, rows, h->cursor().previous, accepted, h->cursor().bank };
            check(hipMemcpyAsync(&b->cycle_state, &cs, sizeof(cs), hipMemcpyHostToDevice, nullptr));
        }
        const GraphKey key{ rows, tokens, out_logits, argmax, hidden, h->kv_q8, slots, positions, verify_slot };
        hipGraphExec_t exec = nullptr;
        if (h->graph_mode) {
            for (const auto & e : h->graphs) {
                if (e.key == key) {
                    exec = e.exec;
                    break;
                }
            }
        }
        if (!exec) {
            hipStream_t s = h->graph_mode ? h->graph_stream : nullptr;
            if (s) {
                check(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
            }
            setup<<<1, 1, 0, s>>>(&b->control, std::min(rows, 4));
            if (rows > 4 && rows % 4) {
                setup<<<1, 1, 0, s>>>(&b->tail, rows % 4);
            }
            auto control = [&](int i) {
                return rows > 4 && rows - i < 4 ? &b->tail : &b->control;
            };
            embed<<<dim3(8, rows), 256, 0, s>>>(h->embedding, tokens, b->x);
            m4::ExpertUnion * map     = nullptr;
            auto              project = [&](Matrix w, float * out) {
                if ((rows > 4 && (w.type == 8 || w.type == 101)) || (slots && rows >= 4 && w.type == 100)) {
                    m4::project_wide(w, b->quant, b->scale, out, rows, s);
                } else {
                    for (int i = 0; i < rows; i += 4) {
                        m4::project(w, b->quant + i * w.cols, b->scale + i * w.cols / 32, out + i * w.rows, control(i),
                                                 nullptr, false, nullptr, s);
                    }
                }
            };
            auto project_float = [&](Matrix w, float * out) {
                for (int i = 0; i < rows; i += 4) {
                    m4::project_f32(w, b->norm + i * 2048, out + i * w.rows, control(i), nullptr, s);
                }
            };
            for (auto & l : h->layer) {
                map    = &b->maps[&l - h->layer];
                auto v = [&](int r) {
                    return static_cast<float *>(l.v[r]);
                };
                residual_norm_q8_kernel<false>
                    <<<rows, 512, 0, s>>>(b->x, nullptr, v(AttnNorm), b->norm, b->quant, b->scale, b->sum, nullptr);
                if (l.attention) {
                    project(l.m[Q], b->qkv);
                    project(l.m[K], b->key);
                    project(l.m[V], b->value);
                    if (slots) {
                        const BatchKV kv{ slots, positions, h->capacity, l.v[KeyCache], l.v[ValueCache] };
                        const float   theta = powf(10000000.f, -2.f / 64.f);
                        if (h->kv_q8) {
                            batch_rope<true><<<dim3(18, rows), 256, 0, s>>>(b, kv, v(QueryNorm), v(KeyNorm), theta);
                            batch_attention_split<true>
                                <<<dim3(batch_splits, 2, rows), 256, 0, s>>>(b, kv, h->workspace);
                        } else {
                            batch_rope<false><<<dim3(18, rows), 256, 0, s>>>(b, kv, v(QueryNorm), v(KeyNorm), theta);
                            batch_attention_split<false>
                                <<<dim3(batch_splits, 2, rows), 256, 0, s>>>(b, kv, h->workspace);
                        }
                        batch_attention_reduce<<<dim3(16, rows), 256, 0, s>>>(b, h->workspace);
                    } else {
                        m4::attention_batch_splitkv_dev(b->qkv, b->key, b->value, v(QueryNorm), v(KeyNorm), rows,
                                                        &b->cycle_state.base, h->capacity, cache(l.v[KeyCache]),
                                                        cache(l.v[ValueCache]), nullptr, b->quant, b->scale, b->sum,
                                                        h->workspace, b->attention_normalized, h->kv_q8, 1.e-6f, s);
                    }
                } else {
                    project(l.m[Qkv], b->qkv);
                    project(l.m[GateZ], b->z);
                    project_float(l.m[Alpha], b->alpha);
                    project_float(l.m[Beta], b->beta);
                    if (slots) {
                        replay_conv_norm_2k<true>
                            <<<dim3(64, rows), 128, 0, s>>>(l.replay, nullptr, b->qkv, v(ConvWeight), b->conv, slots);
                        replay_recur_gatednorm_quant_2k<true><<<dim3(32, rows), 512, 0, s>>>(
                            l.replay, nullptr, b->conv, b->alpha, b->beta, v(Dt), v(Decay), v(SsmNorm), b->z, b->quant,
                            b->scale, b->sum, slots);
                    } else {
                        const auto replay = l.replay.for_slot(verify_slot);
                        replay_conv_norm_2k<false>
                            <<<64, 128, 0, s>>>(replay, &b->cycle_state, b->qkv, v(ConvWeight), b->conv, nullptr);
                        replay_recur_gatednorm_quant_2k<false>
                            <<<32, 512, 0, s>>>(replay, &b->cycle_state, b->conv, b->alpha, b->beta, v(Dt), v(Decay),
                                                v(SsmNorm), b->z, b->quant, b->scale, b->sum, nullptr);
                    }
                }
                project(l.m[l.attention ? O : SOut], b->update);
                residual_norm_q8_kernel<true>
                    <<<rows, 512, 0, s>>>(b->x, b->update, v(PostNorm), b->norm, b->quant, b->scale, b->sum, nullptr);
                project_float(l.m[Router], b->router);
                project_float(l.m[SharedRouter], b->gate);
                // ExpertUnion is a four-row ABI. Retain that bound and reuse
                // scratch only after the corresponding expert down projection.
                for (int i = 0; i < rows; i += 4) {
                    auto      c = control(i);
                    const int n = std::min(4, rows - i);
                    gung95::route(b->router + i * 256, b->ids + i * 8, b->weights + i * 8, n, s);
                    m4::compact(b->ids + i * 8, c, 256, map, s);
                    fusion::launch(l.m[ExpertGate], l.m[ExpertUp], b->quant + i * 2048, b->scale + i * 64, b->ea, c,
                                   map, s);
                    shared_gu_silu_batch_kernel<<<64, 256, 0, s>>>(l.m[SharedGate], l.m[SharedUp], b->quant + i * 2048,
                                                                   b->scale + i * 64, b->sa + i * 512, n);
                    m4::quantize(b->ea, b->quant_sa, b->scale_sa, b->sum_sa, 512, true, c, s);
                    m4::project_staged_down(l.m[ExpertDown], b->quant_sa, b->scale_sa, b->eo + i * 16384, c, map, true,
                                            nullptr, s);
                }
                for (int i = 0; i < rows; i += 4) {
                    m4::quantize(b->sa + i * 512, b->quant + i * 512, b->scale + i * 16, b->sum + i * 16, 512, false,
                                 control(i), s);
                }
                project(l.m[SharedDown], b->so);
                combine_experts_batch_kernel<<<dim3(8, rows), 256, 0, s>>>(b->x, b->eo, b->weights, b->so, b->gate);
            }
            residual_norm_q8_kernel<false>
                <<<rows, 512, 0, s>>>(b->x, nullptr, h->outputnorm, b->norm, b->quant, b->scale, b->sum, hidden);
            if (out_logits) {
                project(h->head, out_logits);
                if (argmax) {
                    argmax_rows<<<rows, 256, 0, s>>>(out_logits, h->head.rows, argmax);
                }
            }
            if (!s) {
                check(hipGetLastError());
                return;
            }
            hipGraph_t graph = nullptr;
            check(hipStreamEndCapture(s, &graph));
            check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            (void) hipGraphDestroy(graph);
            if (h->graphs.size() >= 20) {
                (void) hipGraphExecDestroy(h->graphs.front().exec);
                h->graphs.erase(h->graphs.begin());
            }
            h->graphs.push_back({ key, exec });
        }
        check(hipGraphLaunch(exec, nullptr));
        return;
    }

    auto b = h->b;
    setup<<<1, 1>>>(&b->control, rows);
    embed<<<dim3(8, rows), 256>>>(h->embedding, tokens, b->x);
    auto quant = [&](const float * x, int n, bool sep = false) {
        m4::quantize(x, b->quant, b->scale, b->sum, n, sep, &b->control);
    };
    m4::ExpertUnion * map     = nullptr;
    auto              project = [&](Matrix w, float * out, bool expert = false, bool sep = false) {
        m4::project(w, b->quant, b->scale, out, &b->control, expert ? map : nullptr, sep);
    };
    for (auto & l : h->layer) {
        map    = &b->maps[&l - h->layer];
        auto v = [&](int r) {
            return static_cast<float *>(l.v[r]);
        };
        prepare_norm_q8(b->x, v(AttnNorm), b->norm, b->quant, b->scale, b->sum, &b->control, rows);
        if (l.attention) {
            project(l.m[Q], b->qkv);
            project(l.m[K], b->key);
            project(l.m[V], b->value);
            if (base + rows >= 128) {
                m4::attention_batch_splitkv(b->qkv, b->key, b->value, v(QueryNorm), v(KeyNorm), rows, base, h->capacity,
                                            l.v[KeyCache], l.v[ValueCache], b->mixed, h->workspace,
                                            b->attention_normalized);
            } else {
                m4::attention_batch(b->qkv, b->key, b->value, v(QueryNorm), v(KeyNorm), rows, base, h->capacity,
                                    l.v[KeyCache], l.v[ValueCache], b->mixed, h->workspace, b->attention_normalized);
            }
        } else {
            project(l.m[Qkv], b->qkv);
            project(l.m[GateZ], b->z);
            m4::project_f32(l.m[Alpha], b->norm, b->alpha, &b->control);
            m4::project_f32(l.m[Beta], b->norm, b->beta, &b->control);
            m4::ReplayCycle cycle{ rows, h->cursor().previous, accepted, h->cursor().bank };
            m4::ReplayInput gates{ nullptr, b->alpha, b->beta, v(Dt), v(Decay), m4::ReplayGates::logits };
            m4::replay_raw_hip(l.replay, cycle, b->qkv, v(ConvWeight), gates, b->conv, b->raw);
            gatednorm_rows<<<rows * 32, 256>>>(b->raw, v(SsmNorm), b->z, b->mixed);
            check(hipGetLastError());
        }
        quant(b->mixed, 4096);
        project(l.m[l.attention ? O : SOut], b->update);
        residual_add(b->x, b->update, rows * 2048);
        norm_rows(b->x, v(PostNorm), b->norm, rows);
        m4::project_f32(l.m[Router], b->norm, b->router, &b->control);
        m4::project_f32(l.m[SharedRouter], b->norm, b->gate, &b->control);
        route_router(b->router, b->ids, b->weights, rows);
        m4::compact(b->ids, &b->control, 256, map);
        quant(b->norm, 2048);
        fusion::launch(l.m[ExpertGate], l.m[ExpertUp], b->quant, b->scale, b->ea, &b->control, map);
        project(l.m[SharedGate], b->sg);
        project(l.m[SharedUp], b->su);
        quant(b->ea, 512, true);
        m4::project_staged_down(l.m[ExpertDown], b->quant, b->scale, b->eo, &b->control, map, true);
        silu_product(b->sg, b->su, b->sa, rows * 512);
        quant(b->sa, 512);
        project(l.m[SharedDown], b->so);
        for (int t = 0; t < rows; ++t) {
            combine_experts_hip(b->x + t * 2048, b->eo + t * 16384, b->weights + t * 8, b->so + t * 2048, b->gate + t,
                                2048, 8);
        }
    }
    norm_rows(b->x, h->outputnorm, b->norm, rows);
    if (hidden) {
        check(hipMemcpyAsync(hidden, b->norm, size_t(rows) * 2048 * sizeof(float), hipMemcpyDeviceToDevice));
    }
    if (logits || argmax) {
        quant(b->norm, 2048);
        float * out = logits ? logits : h->logits;
        project(h->head, out);
        if (argmax) {
            argmax_rows<<<rows, 256>>>(out, h->head.rows, argmax);
        }
    }
    check(hipGetLastError());
}

void mk4_batch_step(MK4Handle * h,
                    const int * tokens,
                    const int * slots,
                    const int * positions,
                    int         rows,
                    float *     logits,
                    int *       argmax,
                    float *     hidden) {
    using namespace trunk;
    valid(h);
    h->stats = {};
    require(h->ready && tokens && slots && positions && rows >= 1 && rows <= (h->persistent ? 4 : Buffers::N),
            "invalid M4 batch");
    run_trunk(h, tokens, rows, 0, 0, logits, argmax, hidden, slots, positions);
}

void mk4_verify(MK4Handle * h,
                const int * tokens,
                int         rows,
                int         base,
                int         accepted,
                float *     logits,
                int *       argmax,
                float *     hidden) {
    using namespace trunk;
    if (h) {
        h->stats = {};
    }
    valid(h);
    require(h->ready && tokens && rows >= 1 && rows <= 4 && base >= 0 && base <= h->capacity - rows && accepted >= 0 &&
                accepted <= h->cursor().previous,
            "invalid M4 verify");
    auto & cursor = h->cursor();
    require(base == (cursor.lastbase < 0 ? cursor.origin : cursor.lastbase + accepted + 1),
            "noncontiguous M4 replay position");
    run_trunk(h, tokens, rows, base, accepted, logits, argmax, hidden, nullptr, nullptr);
    h->stats.valid             = 1;
    h->stats.ready_rows        = rows;
    h->stats.previous_rows     = cursor.previous;
    h->stats.prior_replay_rows = accepted;
    h->stats.base_position     = base;
    h->stats.head_projected    = logits || argmax;
    cursor.lastbase            = base;
    cursor.previous            = rows - 1;
    cursor.bank ^= 1;
}

void mk4_sync(MK4Handle * h) {
    trunk::valid(h);
    trunk::check(hipStreamSynchronize(nullptr));
}

MK4Stats mk4_stats(MK4Handle * h) {
    using namespace trunk;
    valid(h);
    require(h->stats.valid, "no successful M4 verify stats available");
    m4::ExpertUnion maps[40];
    static_assert(sizeof(maps) == 31040, "update documented stats readback size");
    try {
        check(hipMemcpy(maps, h->b->maps, sizeof(maps), hipMemcpyDeviceToHost));
        MK4Stats out = h->stats;
        for (int i = 0; i < 40; ++i) {
            require(!maps[i].error && maps[i].count >= 8 && maps[i].count <= out.ready_rows * 8,
                    "invalid GPU expert union in M4 stats");
            out.union_counts[i] = maps[i].count;
            const auto & l      = h->layer[i];
            auto &       bytes  = out.layer_projection_weight_bytes[i];
            if (l.attention) {
                for (int role : { Q, K, V, O }) {
                    bytes += matrix_bytes(l.m[role]);
                }
            } else {
                for (int role : { Qkv, GateZ, Alpha, Beta, SOut }) {
                    bytes += matrix_bytes(l.m[role]);
                }
            }
            for (int role : { Router, SharedRouter, SharedGate, SharedUp, SharedDown }) {
                bytes += matrix_bytes(l.m[role]);
            }
            for (int role : { ExpertGate, ExpertUp, ExpertDown }) {
                bytes += matrix_bytes(l.m[role]) * uint64_t(maps[i].count);
            }
            out.logical_projection_weight_bytes += bytes;
        }
        out.head_projection_bytes = out.head_projected ? matrix_bytes(h->head) : 0;
        out.logical_projection_weight_bytes += out.head_projection_bytes;
        // One Q8 embedding row lookup per input row, even for repeated tokens.
        out.embedding_lookup_bytes   = uint64_t(out.ready_rows) * matrix_bytes(h->embedding) / h->embedding.rows;
        out.journal_payload_bytes    = uint64_t(57600) * 30 * (out.prior_replay_rows + out.ready_rows - 1);
        // Exactly one read and anchor write for 30 recurrent states; excludes
        // convolution history, journals and attention KV. 120 MiB per traversal.
        out.recurrent_state_rw_bytes = uint64_t(2) * 30 * m4::replay_state_floats * sizeof(float);
        return out;
    } catch (...) {
        h->stats = {};
        throw;
    }
}

void mk4_destroy(MK4Handle * h) {
    if (h) {
        mk4_sync(h);
        delete h;
    }
}
}  // namespace gungnir

namespace {
thread_local std::string trunk_error;

template <class F> int guard(F f) {
    try {
        f();
        trunk_error.clear();
        return 0;
    } catch (const std::exception & e) {
        trunk_error = e.what();
        return -1;
    }
}
}  // namespace

extern "C" {
const char * g_m4_trunk_last_error() {
    return trunk_error.c_str();
}

int g_m4_trunk_create(int c, gungnir::MK4Handle ** h) {
    return guard([&] {
        gungnir::trunk::require(h, "null output handle");
        *h = gungnir::mk4_create(c);
    });
}

int g_m4_trunk_layer(gungnir::MK4Handle * h, int l, bool a) {
    return guard([&] { gungnir::mk4_set_layer(h, l, a); });
}

int g_m4_trunk_matrix(gungnir::MK4Handle * h, int l, int r, gungnir::Matrix m) {
    return guard([&] { gungnir::mk4_set_matrix(h, l, r, m); });
}

int g_m4_trunk_vector(gungnir::MK4Handle * h, int l, int r, void * p) {
    return guard([&] { gungnir::mk4_set_vector(h, l, r, p); });
}

int g_m4_trunk_finalize(gungnir::MK4Handle * h, gungnir::Matrix e, gungnir::Matrix w, const float * n) {
    return guard([&] { gungnir::mk4_finalize(h, e, w, n); });
}

int g_m4_trunk_reset(gungnir::MK4Handle * h, int p) {
    return guard([&] { gungnir::mk4_reset(h, p); });
}

int g_m4_trunk_verify(gungnir::MK4Handle * h,
                      const int *          t,
                      int                  n,
                      int                  p,
                      int                  a,
                      float *              l,
                      int *                top,
                      float *              hidden) {
    return guard([&] { gungnir::mk4_verify(h, t, n, p, a, l, top, hidden); });
}

int g_m4_trunk_sync(gungnir::MK4Handle * h) {
    return guard([&] { gungnir::mk4_sync(h); });
}

int g_m4_trunk_stats(gungnir::MK4Handle * h, gungnir::MK4Stats * out) {
    if (out) {
        *out = {};
    }
    return guard([&] {
        gungnir::trunk::require(out, "null M4 stats output");
        *out = gungnir::mk4_stats(h);
    });
}

int g_m4_trunk_replay_view_abi() {
    return 1;
}

int g_m4_trunk_replay_view(gungnir::MK4Handle * h, int layer, gungnir::MK4ReplayView * out) {
    if (out) {
        *out = {};
    }
    return guard([&] {
        using namespace gungnir::trunk;
        valid(h);
        require(out && h->ready && layer >= 0 && layer < 40, "invalid M4 replay view");
        require(!h->layer[layer].attention, "M4 replay view requires a GDN layer");
        const auto & cursor = h->cursor();
        require(cursor.lastbase < 0 || h->stats.valid, "no successful M4 replay view available");
        gungnir::mk4_sync(h);
        const auto replay  = h->layer[layer].replay.for_slot(h->slot);
        out->state         = replay.state;
        out->convhistory   = replay.convhistory;
        out->journal[0]    = replay.journal[0];
        out->journal[1]    = replay.journal[1];
        out->bank          = cursor.bank;
        out->previous_rows = cursor.previous;
        out->base_position = cursor.lastbase;
        out->origin        = cursor.origin;
    });
}

int g_m4_trunk_destroy(gungnir::MK4Handle * h) {
    return guard([&] { gungnir::mk4_destroy(h); });
}
}
