#include "m4_attention.hpp"
// Reuse the gated implementation's exact kernels without duplicate exports.
#define attention_step_hip attention_step_hip_private_reference
#include "hip_attention.hip"
#undef attention_step_hip

namespace gungnir::m4 {
namespace {

#ifndef PV_COLUMNS
#    define PV_COLUMNS 4
#endif
// Each logical lane keeps the original sequence-pair partition, half2
// multiplication/addition and final FP32 tree. Adjacent value columns share
// probability loads and vectorized contiguous KV loads, never accumulators.
template <int Columns>
__global__ void probability_value_tiled(const __half * cache,
                                        const float *  scores,
                                        const float *  qgate,
                                        float *        out,
                                        int            capacity,
                                        int            count,
                                        int            pos) {
    static_assert(Columns == 2 || Columns == 4, "bounded tile choices");
    const int      d = int(blockIdx.x) * Columns, h = blockIdx.y;
    const float *  p = scores + size_t(h) * capacity;
    const __half * v = cache + size_t(h / 8) * capacity * 256 + d;
    __half2        acc[Columns];
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
        acc[j] = __float2half2_rn(0.0f);
    }
    for (int pair = threadIdx.x; pair < count / 2; pair += blockDim.x) {
        const int     t = 2 * pair;
        const __half2 y = __floats2half2_rn(p[t], p[t + 1]);
#pragma unroll
        for (int j = 0; j < Columns / 2; ++j) {
            const __half2 v0 =
                t <= pos ? reinterpret_cast<const __half2 *>(v + size_t(t) * 256)[j] : __float2half2_rn(0.0f);
            const __half2 v1 =
                t + 1 <= pos ? reinterpret_cast<const __half2 *>(v + size_t(t + 1) * 256)[j] : __float2half2_rn(0.0f);
            const __half2 x0 = __halves2half2(__low2half(v0), __low2half(v1));
            const __half2 x1 = __halves2half2(__high2half(v0), __high2half(v1));
            acc[2 * j] += x0 * y;
            acc[2 * j + 1] += x1 * y;
        }
    }
    __shared__ float partial[32];
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
        float sum = __low2float(acc[j]) + __high2float(acc[j]);
        sum       = block_reduce(sum, partial);
        if (threadIdx.x == 0) {
            out[h * 256 + d + j] = sum * (1.0f / (1.0f + expf(-qgate[(2 * h + 1) * 256 + d + j])));
        }
        // block_reduce's final shared reads must finish before the next column
        // reuses partial[]. No change to any output's arithmetic dependency tree.
        __syncthreads();
    }
}

__global__ void batch_head_norm(const float * qgate,
                                const float * key,
                                const float * qw,
                                const float * kw,
                                float *       normalized,
                                float         epsilon) {
    const int        h = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
    const float *    x      = h < 16 ? qgate + row * 8192 + 2 * h * 256 : key + row * 512 + (h - 16) * 256;
    const float *    weight = h < 16 ? qw : kw;
    const float      v      = x[i];
    __shared__ float partial[32];
    // Original rms_scale has one term per thread for D256. Explicit FMA
    // preserves its contracted sum += x*x without enabling reassociation.
    const float      sum                 = block_reduce(fmaf(v, v, 0.0f), partial);
    const float      scale               = rsqrtf(sum / 256.0f + epsilon);
    normalized[row * 4608 + h * 256 + i] = (scale * v) * weight[i];
}

void attention_skip_norm(const float * qgate,
                         const float * value,
                         int           position,
                         int           capacity,
                         void *        key_cache,
                         void *        value_cache,
                         float *       out,
                         float *       scores,
                         float *       normalized,
                         hipStream_t   stream) {
    auto * kc = static_cast<__half *>(key_cache);
    auto * vc = static_cast<__half *>(value_cache);
    rotate_store<<<18, 128, 0, stream>>>(normalized, normalized + 4096, value, kc, vc, position, capacity,
                                         powf(10000000.0f, -2.0f / 64));
    launch_check();
    const int count = int(std::min<int64_t>(capacity, ((int64_t(position) + 256) / 256) * 256));
    query_key<<<dim3(count, 16), 128, 0, stream>>>(normalized, kc, scores, position, capacity);
    launch_check();
    int threads = 32;
    while (threads < count && threads < 1024) {
        threads *= 2;
    }
    softmax<<<16, threads, 0, stream>>>(scores, capacity, count);
    launch_check();
    int best = 32, iterations = (count + 63) / 64;
    for (int block = 64; block <= 256; block += 32) {
        const int n = (count + 2 * block - 1) / (2 * block);
        if (n < iterations) {
            best       = block;
            iterations = n;
        }
    }
    probability_value_tiled<PV_COLUMNS>
        <<<dim3(256 / PV_COLUMNS, 16), best, 0, stream>>>(vc, scores, qgate, out, capacity, count, position);
    launch_check();
}
}  // namespace

void attention_batch(const float * qgate,
                     const float * key,
                     const float * value,
                     const float * query_norm,
                     const float * key_norm,
                     int           rows,
                     int           base,
                     int           capacity,
                     void *        key_cache,
                     void *        value_cache,
                     float *       out,
                     float *       workspace,
                     float *       normalized,
                     float         epsilon,
                     hipStream_t   stream) {
    if (rows < 1 || rows > 4 || capacity < 256 || capacity % 256 || base < 0 || base > capacity - rows ||
        !std::isfinite(epsilon) || epsilon <= 0 ||
        !(qgate && key && value && query_norm && key_norm && key_cache && value_cache && out && workspace &&
          normalized)) {
        throw std::invalid_argument("invalid M4 batched attention buffers/shape/epsilon");
    }
    batch_head_norm<<<dim3(18, rows), 256, 0, stream>>>(qgate, key, query_norm, key_norm, normalized, epsilon);
    launch_check();
    for (int t = 0; t < rows; ++t) {
        attention_skip_norm(qgate + t * 8192, value + t * 512, base + t, capacity, key_cache, value_cache,
                            out + t * 4096, workspace + 4096, normalized + t * 4608, stream);
    }
}

namespace {
__device__ __forceinline__ float wave_sum32(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        x += __shfl_xor(x, m, 32);
    }
    return x;
}

// Fused RMSNorm + RoPE + KV cache store for rows=1..4 (grid: (18 heads, rows), block: 256).
// Writes pre-scaled Q (1/sqrt(256) = 1/16) into normalized[row * 4096 + h * 256 + i].
__global__ __launch_bounds__(256) void batch_norm_rope_kv_splitkv(const float * __restrict__ qgate,
                                                                  const float * __restrict__ key,
                                                                  const float * __restrict__ value,
                                                                  const float * __restrict__ qw,
                                                                  const float * __restrict__ kw,
                                                                  float * __restrict__ q_out,
                                                                  __half * __restrict__ kc,
                                                                  __half * __restrict__ vc,
                                                                  int   base,
                                                                  int   capacity,
                                                                  float theta_scale,
                                                                  float eps) {
    __shared__ float partial[8];
    __shared__ float x_s[256];
    const int        h = int(blockIdx.x);
    const int        r = int(blockIdx.y);
    const int        i = int(threadIdx.x);
    const float val = (h < 16) ? qgate[size_t(r) * 8192 + 2 * h * 256 + i] : key[size_t(r) * 512 + (h - 16) * 256 + i];
    float       s   = wave_sum32(fmaf(val, val, 0.0f));
    if ((i & 31) == 0) {
        partial[i >> 5] = s;
    }
    __syncthreads();
    s                  = wave_sum32((i & 31) < 8 ? partial[i & 31] : 0.0f);
    const float normed = (rsqrtf(s / 256.0f + eps) * val) * (h < 16 ? qw[i] : kw[i]);
    x_s[i]             = normed;
    __syncthreads();

    float out_v = normed;
    if (i < 64) {
        const int   pair  = i & 31;
        const float theta = float(base + r) * powf(theta_scale, float(pair));
        float       sn, cs;
        sincosf(theta, &sn, &cs);
        const float x0 = x_s[pair], x1 = x_s[pair + 32];
        out_v = (i < 32) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    if (h < 16) {
        q_out[size_t(r) * 4096 + h * 256 + i] = out_v * 0.0625f;
    } else {
        const size_t off = (size_t(h - 16) * capacity + base + r) * 256 + i;
        kc[off]          = __float2half(out_v);
        vc[off]          = __float2half(value[size_t(r) * 512 + (h - 16) * 256 + i]);
    }
}

// Batched Split-KV GQA Online-Softmax Pass 1:
//   - Grid: (num_splits, 2 kv_heads), Block: 256 threads = 8 waves (1 wave per GQA query head!)
//   - Loads 16 KV tokens into LDS (16 KiB -> 4 CTAs/CU!) ONCE for all Rows x 8 GQA query heads!
//   - Workspace layout per (split, row, h): [m, d, o[0..255]] = 258 floats.
template <int Rows>
__global__ __launch_bounds__(256) void split_kv_gqa_pass1(const float * __restrict__ q_scaled,
                                                          const __half * __restrict__ kc,
                                                          const __half * __restrict__ vc,
                                                          float * __restrict__ partials,
                                                          int base,
                                                          int capacity,
                                                          int num_splits) {
    constexpr int     BT = 16;
    __shared__ __half k_s[BT][256];
    __shared__ __half v_s[BT][256];

    const int split    = int(blockIdx.x);
    const int kv_h     = int(blockIdx.y);
    const int tid      = int(threadIdx.x);
    const int lane     = tid & 31;
    const int qh_local = tid >> 5;  // 0..7
    const int h        = kv_h * 8 + qh_local;
    const int total_kv = base + Rows;
    const int chunk    = (total_kv + num_splits - 1) / num_splits;
    const int t_begin  = split * chunk;
    const int t_end    = min(total_kv, t_begin + chunk);

    float q_reg[Rows][8];
    float o_acc[Rows][8];
    float m_val[Rows];
    float d_val[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float4 * qp = reinterpret_cast<const float4 *>(q_scaled + size_t(r) * 4096 + h * 256 + lane * 8);
        const float4   q0 = qp[0], q1 = qp[1];
        q_reg[r][0] = q0.x;
        q_reg[r][1] = q0.y;
        q_reg[r][2] = q0.z;
        q_reg[r][3] = q0.w;
        q_reg[r][4] = q1.x;
        q_reg[r][5] = q1.y;
        q_reg[r][6] = q1.z;
        q_reg[r][7] = q1.w;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_acc[r][j] = 0.0f;
        }
        m_val[r] = -INFINITY;
        d_val[r] = 0.0f;
    }

    const __half * k_head = kc + size_t(kv_h) * capacity * 256;
    const __half * v_head = vc + size_t(kv_h) * capacity * 256;

    for (int t0 = t_begin; t0 < t_end; t0 += BT) {
        const int cnt = min(BT, t_end - t0);
        // 256 threads load 16 x 256 halfs via uint4 (2 loads/thread for K, 2 for V = 100% coalesced!)
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 256 + tid;  // 0..511 (16 tokens x 32 uint4s)
            const int lt  = idx >> 5;
            const int d8  = (idx & 31) << 3;
            uint4 *   kd  = reinterpret_cast<uint4 *>(&k_s[lt][d8]);
            uint4 *   vd  = reinterpret_cast<uint4 *>(&v_s[lt][d8]);
            if (lt < cnt) {
                *kd = *reinterpret_cast<const uint4 *>(k_head + size_t(t0 + lt) * 256 + d8);
                *vd = *reinterpret_cast<const uint4 *>(v_head + size_t(t0 + lt) * 256 + d8);
            } else {
                *kd = make_uint4(0, 0, 0, 0);
                *vd = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        for (int lt = 0; lt < cnt; ++lt) {
            const int       t_abs = t0 + lt;
            const __half2 * kp    = reinterpret_cast<const __half2 *>(&k_s[lt][lane * 8]);
            const __half2 * vp    = reinterpret_cast<const __half2 *>(&v_s[lt][lane * 8]);
            const float2    k0 = __half22float2(kp[0]), k1 = __half22float2(kp[1]);
            const float2    k2 = __half22float2(kp[2]), k3 = __half22float2(kp[3]);
            const float2    v0 = __half22float2(vp[0]), v1 = __half22float2(vp[1]);
            const float2    v2 = __half22float2(vp[2]), v3 = __half22float2(vp[3]);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (t_abs <= base + r) {
                    float dot = fmaf(
                        q_reg[r][0], k0.x,
                        fmaf(q_reg[r][1], k0.y,
                             fmaf(q_reg[r][2], k1.x,
                                  fmaf(q_reg[r][3], k1.y,
                                       fmaf(q_reg[r][4], k2.x,
                                            fmaf(q_reg[r][5], k2.y, fmaf(q_reg[r][6], k3.x, q_reg[r][7] * k3.y)))))));
                    dot            = wave_sum32(dot);
                    const float nm = fmaxf(m_val[r], dot);
                    const float a  = expf(m_val[r] - nm);
                    const float p  = expf(dot - nm);
                    d_val[r]       = d_val[r] * a + p;
                    m_val[r]       = nm;
                    o_acc[r][0]    = fmaf(o_acc[r][0], a, p * v0.x);
                    o_acc[r][1]    = fmaf(o_acc[r][1], a, p * v0.y);
                    o_acc[r][2]    = fmaf(o_acc[r][2], a, p * v1.x);
                    o_acc[r][3]    = fmaf(o_acc[r][3], a, p * v1.y);
                    o_acc[r][4]    = fmaf(o_acc[r][4], a, p * v2.x);
                    o_acc[r][5]    = fmaf(o_acc[r][5], a, p * v2.y);
                    o_acc[r][6]    = fmaf(o_acc[r][6], a, p * v3.x);
                    o_acc[r][7]    = fmaf(o_acc[r][7], a, p * v3.y);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float * dst = partials + ((size_t(split) * Rows + r) * 16 + h) * 258;
        if (lane == 0) {
            dst[0] = m_val[r];
            dst[1] = d_val[r];
        }
        float4 * od = reinterpret_cast<float4 *>(dst + 2 + lane * 8);
        od[0]       = make_float4(o_acc[r][0], o_acc[r][1], o_acc[r][2], o_acc[r][3]);
        od[1]       = make_float4(o_acc[r][4], o_acc[r][5], o_acc[r][6], o_acc[r][7]);
    }
}

// Reduce splits across (h, row) -> normalize by sum(d) -> apply Q-gate sigmoid -> write out.
__global__ __launch_bounds__(256) void split_kv_gqa_reduce(const float * __restrict__ partials,
                                                           const float * __restrict__ qgate,
                                                           float * __restrict__ out,
                                                           int rows,
                                                           int num_splits) {
    const int h   = int(blockIdx.x);
    const int r   = int(blockIdx.y);
    const int dim = int(threadIdx.x);
    float     m   = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = partials[((size_t(s) * rows + r) * 16 + h) * 258 + 0];
        m              = fmaxf(m, ms);
    }
    float d_tot = 0.0f;
    float o_tot = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float * p  = partials + ((size_t(s) * rows + r) * 16 + h) * 258;
        const float   ms = p[0];
        const float   ds = p[1];
        if (ds > 0.0f) {
            const float w = expf(ms - m);
            d_tot += ds * w;
            o_tot = fmaf(p[2 + dim], w, o_tot);
        }
    }
    const float g                         = qgate[size_t(r) * 8192 + (2 * h + 1) * 256 + dim];
    out[size_t(r) * 4096 + h * 256 + dim] = (o_tot / d_tot) * (1.0f / (1.0f + expf(-g)));
}
}  // namespace

void attention_batch_splitkv(const float * qgate,
                             const float * key,
                             const float * value,
                             const float * query_norm,
                             const float * key_norm,
                             int           rows,
                             int           base,
                             int           capacity,
                             void *        key_cache,
                             void *        value_cache,
                             float *       out,
                             float *       workspace,
                             float *       normalized,
                             float         epsilon,
                             hipStream_t   stream) {
    if (rows < 1 || rows > 4 || capacity < 256 || capacity % 256 || base < 0 || base > capacity - rows ||
        !std::isfinite(epsilon) || epsilon <= 0 ||
        !(qgate && key && value && query_norm && key_norm && key_cache && value_cache && out && workspace &&
          normalized)) {
        throw std::invalid_argument("invalid M4 splitkv attention buffers/shape/epsilon");
    }
    batch_norm_rope_kv_splitkv<<<dim3(18, rows), 256, 0, stream>>>(
        qgate, key, value, query_norm, key_norm, normalized, static_cast<__half *>(key_cache),
        static_cast<__half *>(value_cache), base, capacity, powf(10000000.0f, -2.0f / 64.0f), epsilon);
    launch_check();

    const int total_kv   = base + rows;
    int       num_splits = (total_kv + 127) / 128;
    if (num_splits < 1) {
        num_splits = 1;
    }
    if (num_splits > 32) {
        num_splits = 32;
    }
    const dim3 g1(num_splits, 2);
    switch (rows) {
        case 1:
            split_kv_gqa_pass1<1><<<g1, 256, 0, stream>>>(normalized, static_cast<const __half *>(key_cache),
                                                          static_cast<const __half *>(value_cache), workspace, base,
                                                          capacity, num_splits);
            break;
        case 2:
            split_kv_gqa_pass1<2><<<g1, 256, 0, stream>>>(normalized, static_cast<const __half *>(key_cache),
                                                          static_cast<const __half *>(value_cache), workspace, base,
                                                          capacity, num_splits);
            break;
        case 3:
            split_kv_gqa_pass1<3><<<g1, 256, 0, stream>>>(normalized, static_cast<const __half *>(key_cache),
                                                          static_cast<const __half *>(value_cache), workspace, base,
                                                          capacity, num_splits);
            break;
        default:
            split_kv_gqa_pass1<4><<<g1, 256, 0, stream>>>(normalized, static_cast<const __half *>(key_cache),
                                                          static_cast<const __half *>(value_cache), workspace, base,
                                                          capacity, num_splits);
            break;
    }
    launch_check();
    split_kv_gqa_reduce<<<dim3(16, rows), 256, 0, stream>>>(workspace, qgate, out, rows, num_splits);
    launch_check();
}

namespace {
__device__ __forceinline__ void store_kv_q8_blk32(unsigned char * dst34, float val, int lane) {
    const float mx = fmaxf(fabsf(val), __shfl_xor(fabsf(val), 16, 32));
    float       m  = mx;
#pragma unroll
    for (int d = 8; d; d >>= 1) {
        m = fmaxf(m, __shfl_xor(m, d, 32));
    }
    const __half dh = __float2half_rn(m / 127.0f);
    const float  df = __half2float(dh);
    const int8_t q  = (m == 0.0f) ? 0 : int8_t(roundf(val / df));
    if (lane == 0) {
        const uint16_t bits = __half_as_ushort(dh);
        dst34[0]            = static_cast<unsigned char>(bits & 0xFFu);
        dst34[1]            = static_cast<unsigned char>(bits >> 8);
    }
    reinterpret_cast<int8_t *>(dst34 + 2)[lane] = q;
}

__device__ __forceinline__ float half_bytes(const unsigned char * p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
}

template <bool KvQ8, class Cache = void *>
__global__ __launch_bounds__(256) void batch_norm_rope_kv_dev(const float * __restrict__ qgate,
                                                              const float * __restrict__ key,
                                                              const float * __restrict__ value,
                                                              const float * __restrict__ qw,
                                                              const float * __restrict__ kw,
                                                              float * __restrict__ q_out,
                                                              Cache keys,
                                                              void * __restrict__ vc,
                                                              const int * __restrict__ d_base,
                                                              int   capacity,
                                                              float theta_scale,
                                                              float eps) {
    __shared__ float partial[8];
    __shared__ float x_s[256];
    void *           kc;
    int              base;
    if constexpr (std::is_same_v<Cache, AttentionCaches>) {
        const int row = blockIdx.y;
        kc            = keys.key[row];
        vc            = keys.value[row];
        base          = d_base[row] - row;  // The sequential path below addresses base + r.
    } else {
        kc   = keys;
        base = *d_base;
    }
    const int   h    = int(blockIdx.x);
    const int   r    = int(blockIdx.y);
    const int   i    = int(threadIdx.x);
    const int   lane = i & 31;
    const int   wid  = i >> 5;
    const float val  = (h < 16) ? qgate[size_t(r) * 8192 + 2 * h * 256 + i] : key[size_t(r) * 512 + (h - 16) * 256 + i];
    float       s    = wave_sum32(fmaf(val, val, 0.0f));
    if (lane == 0) {
        partial[wid] = s;
    }
    __syncthreads();
    s                  = wave_sum32(lane < 8 ? partial[lane] : 0.0f);
    const float normed = (rsqrtf(s / 256.0f + eps) * val) * (h < 16 ? qw[i] : kw[i]);
    x_s[i]             = normed;
    __syncthreads();
    float out_v = normed;
    if (i < 64) {
        const int   pair  = i & 31;
        const float theta = float(base + r) * powf(theta_scale, float(pair));
        float       sn, cs;
        sincosf(theta, &sn, &cs);
        const float x0 = x_s[pair], x1 = x_s[pair + 32];
        out_v = (i < 32) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    if (h < 16) {
        q_out[size_t(r) * 4096 + h * 256 + i] = out_v * 0.0625f;
    } else {
        const int   kvh = h - 16;
        const float vv  = value[size_t(r) * 512 + kvh * 256 + i];
        if constexpr (KvQ8) {
            const size_t blk_off = (size_t(kvh) * capacity + base + r) * 272 + size_t(wid) * 34;
            store_kv_q8_blk32(static_cast<unsigned char *>(kc) + blk_off, out_v, lane);
            store_kv_q8_blk32(static_cast<unsigned char *>(vc) + blk_off, vv, lane);
        } else {
            const size_t off               = (size_t(kvh) * capacity + base + r) * 256 + i;
            static_cast<__half *>(kc)[off] = __float2half(out_v);
            static_cast<__half *>(vc)[off] = __float2half(vv);
        }
    }
}

template <int Rows, bool KvQ8, class Cache = void *>
__global__ __launch_bounds__(256) void split_kv_gqa_pass1_dev(const float * __restrict__ q_scaled,
                                                              Cache keys,
                                                              const void * __restrict__ vc,
                                                              float * __restrict__ partials,
                                                              const int * __restrict__ d_base,
                                                              int capacity,
                                                              int num_splits) {
    constexpr int     BT = 16;
    __shared__ __half k_s[BT][256];
    __shared__ __half v_s[BT][256];
    const void *      kc;
    constexpr bool    independent = std::is_same_v<Cache, AttentionCaches>;
    const int         seq         = independent ? int(blockIdx.z) : 0;
    if constexpr (independent) {
        kc = keys.key[seq];
        vc = keys.value[seq];
        q_scaled += seq * 4096;
    } else {
        kc = keys;
    }
    const int base     = d_base[seq];
    const int split    = int(blockIdx.x);
    const int kv_h     = int(blockIdx.y);
    const int tid      = int(threadIdx.x);
    const int lane     = tid & 31;
    const int qh_local = tid >> 5;
    const int h        = kv_h * 8 + qh_local;
    // Keep the single-query softmax reduction order even when verification
    // crosses a split-size boundary. Stage the enclosing interval once in LDS.
    int       row_begin[Rows], row_end[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int length = base + r + 1;
        const int chunk  = (length + num_splits - 1) / num_splits;
        row_begin[r]     = split * chunk;
        row_end[r]       = min(length, (split + 1) * chunk);
    }
    const int t_begin = row_begin[0];
    const int t_end   = row_end[Rows - 1];

    float q_reg[Rows][8];
    float o_acc[Rows][8];
    float m_val[Rows];
    float d_val[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float4 * qp = reinterpret_cast<const float4 *>(q_scaled + size_t(r) * 4096 + h * 256 + lane * 8);
        const float4   q0 = qp[0], q1 = qp[1];
        q_reg[r][0] = q0.x;
        q_reg[r][1] = q0.y;
        q_reg[r][2] = q0.z;
        q_reg[r][3] = q0.w;
        q_reg[r][4] = q1.x;
        q_reg[r][5] = q1.y;
        q_reg[r][6] = q1.z;
        q_reg[r][7] = q1.w;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_acc[r][j] = 0.0f;
        }
        m_val[r] = -INFINITY;
        d_val[r] = 0.0f;
    }

    for (int t0 = t_begin; t0 < t_end; t0 += BT) {
        const int cnt = min(BT, t_end - t0);
        if constexpr (KvQ8) {
            const unsigned char * kh = static_cast<const unsigned char *>(kc) + size_t(kv_h) * capacity * 272;
            const unsigned char * vh = static_cast<const unsigned char *>(vc) + size_t(kv_h) * capacity * 272;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int idx = pass * 256 + tid;
                const int lt  = idx >> 5;
                const int d8  = (idx & 31) << 3;
                __half2 * kd  = reinterpret_cast<__half2 *>(&k_s[lt][d8]);
                __half2 * vd  = reinterpret_cast<__half2 *>(&v_s[lt][d8]);
                if (lt < cnt) {
                    const unsigned char * kb = kh + size_t(t0 + lt) * 272 + (d8 >> 5) * 34;
                    const unsigned char * vb = vh + size_t(t0 + lt) * 272 + (d8 >> 5) * 34;
                    const float           dk = half_bytes(kb), dv = half_bytes(vb);
                    const int8_t *        qk = reinterpret_cast<const int8_t *>(kb + 2) + (d8 & 31);
                    const int8_t *        qv = reinterpret_cast<const int8_t *>(vb + 2) + (d8 & 31);
                    kd[0]                    = __floats2half2_rn(dk * float(qk[0]), dk * float(qk[1]));
                    kd[1]                    = __floats2half2_rn(dk * float(qk[2]), dk * float(qk[3]));
                    kd[2]                    = __floats2half2_rn(dk * float(qk[4]), dk * float(qk[5]));
                    kd[3]                    = __floats2half2_rn(dk * float(qk[6]), dk * float(qk[7]));
                    vd[0]                    = __floats2half2_rn(dv * float(qv[0]), dv * float(qv[1]));
                    vd[1]                    = __floats2half2_rn(dv * float(qv[2]), dv * float(qv[3]));
                    vd[2]                    = __floats2half2_rn(dv * float(qv[4]), dv * float(qv[5]));
                    vd[3]                    = __floats2half2_rn(dv * float(qv[6]), dv * float(qv[7]));
                } else {
                    const __half2 z = __floats2half2_rn(0.0f, 0.0f);
                    kd[0]           = z;
                    kd[1]           = z;
                    kd[2]           = z;
                    kd[3]           = z;
                    vd[0]           = z;
                    vd[1]           = z;
                    vd[2]           = z;
                    vd[3]           = z;
                }
            }
        } else {
            const __half * kh = static_cast<const __half *>(kc) + size_t(kv_h) * capacity * 256;
            const __half * vh = static_cast<const __half *>(vc) + size_t(kv_h) * capacity * 256;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int idx = pass * 256 + tid;
                const int lt  = idx >> 5;
                const int d8  = (idx & 31) << 3;
                uint4 *   kd  = reinterpret_cast<uint4 *>(&k_s[lt][d8]);
                uint4 *   vd  = reinterpret_cast<uint4 *>(&v_s[lt][d8]);
                if (lt < cnt) {
                    *kd = *reinterpret_cast<const uint4 *>(kh + size_t(t0 + lt) * 256 + d8);
                    *vd = *reinterpret_cast<const uint4 *>(vh + size_t(t0 + lt) * 256 + d8);
                } else {
                    *kd = make_uint4(0, 0, 0, 0);
                    *vd = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

        for (int lt = 0; lt < cnt; ++lt) {
            const int       t_abs = t0 + lt;
            const __half2 * kp    = reinterpret_cast<const __half2 *>(&k_s[lt][lane * 8]);
            const __half2 * vp    = reinterpret_cast<const __half2 *>(&v_s[lt][lane * 8]);
            const float2    k0 = __half22float2(kp[0]), k1 = __half22float2(kp[1]);
            const float2    k2 = __half22float2(kp[2]), k3 = __half22float2(kp[3]);
            const float2    v0 = __half22float2(vp[0]), v1 = __half22float2(vp[1]);
            const float2    v2 = __half22float2(vp[2]), v3 = __half22float2(vp[3]);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (t_abs >= row_begin[r] && t_abs < row_end[r]) {
                    float dot = fmaf(
                        q_reg[r][0], k0.x,
                        fmaf(q_reg[r][1], k0.y,
                             fmaf(q_reg[r][2], k1.x,
                                  fmaf(q_reg[r][3], k1.y,
                                       fmaf(q_reg[r][4], k2.x,
                                            fmaf(q_reg[r][5], k2.y, fmaf(q_reg[r][6], k3.x, q_reg[r][7] * k3.y)))))));
                    dot            = wave_sum32(dot);
                    const float nm = fmaxf(m_val[r], dot);
                    const float a  = expf(m_val[r] - nm);
                    const float p  = expf(dot - nm);
                    d_val[r]       = d_val[r] * a + p;
                    m_val[r]       = nm;
                    o_acc[r][0]    = fmaf(o_acc[r][0], a, p * v0.x);
                    o_acc[r][1]    = fmaf(o_acc[r][1], a, p * v0.y);
                    o_acc[r][2]    = fmaf(o_acc[r][2], a, p * v1.x);
                    o_acc[r][3]    = fmaf(o_acc[r][3], a, p * v1.y);
                    o_acc[r][4]    = fmaf(o_acc[r][4], a, p * v2.x);
                    o_acc[r][5]    = fmaf(o_acc[r][5], a, p * v2.y);
                    o_acc[r][6]    = fmaf(o_acc[r][6], a, p * v3.x);
                    o_acc[r][7]    = fmaf(o_acc[r][7], a, p * v3.y);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int stride = independent ? int(gridDim.z) : Rows;
        float *   dst    = partials + ((size_t(split) * stride + seq + r) * 16 + h) * 258;
        if (lane == 0) {
            dst[0] = m_val[r];
            dst[1] = d_val[r];
        }
        float4 * od = reinterpret_cast<float4 *>(dst + 2 + lane * 8);
        od[0]       = make_float4(o_acc[r][0], o_acc[r][1], o_acc[r][2], o_acc[r][3]);
        od[1]       = make_float4(o_acc[r][4], o_acc[r][5], o_acc[r][6], o_acc[r][7]);
    }
}

__global__ __launch_bounds__(256) void split_kv_gqa_reduce_quant(const float * __restrict__ partials,
                                                                 const float * __restrict__ qgate,
                                                                 float * __restrict__ out,
                                                                 int8_t * __restrict__ out_q8,
                                                                 float * __restrict__ out_scale,
                                                                 float * __restrict__ out_sum,
                                                                 int rows,
                                                                 int num_splits) {
    const int h    = int(blockIdx.x);
    const int r    = int(blockIdx.y);
    const int dim  = int(threadIdx.x);
    const int lane = dim & 31;
    const int wid  = dim >> 5;
    float     m    = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m = fmaxf(m, partials[((size_t(s) * rows + r) * 16 + h) * 258]);
    }
    float d_tot = 0.0f, o_tot = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float * p  = partials + ((size_t(s) * rows + r) * 16 + h) * 258;
        const float   ds = p[1];
        if (ds > 0.0f) {
            const float w = expf(p[0] - m);
            d_tot += ds * w;
            o_tot = fmaf(p[2 + dim], w, o_tot);
        }
    }
    const float g = qgate[size_t(r) * 8192 + (2 * h + 1) * 256 + dim];
    const float y = (o_tot / d_tot) * (1.0f / (1.0f + expf(-g)));
    if (out) {
        out[size_t(r) * 4096 + h * 256 + dim] = y;
    }
    if (out_q8) {
        float mx = fabsf(y), tot = y;
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            mx = fmaxf(mx, __shfl_xor(mx, d, 32));
            tot += __shfl_xor(tot, d, 32);
        }
        const int   grp         = r * 128 + h * 8 + wid;
        const float dq          = mx / 127.0f;
        out_q8[grp * 32 + lane] = (mx == 0.0f) ? 0 : int8_t(roundf(y / dq));
        if (lane == 0) {
            out_scale[grp] = __half2float(__float2half_rn(dq));
            out_sum[grp]   = __half2float(__float2half_rn(tot));
        }
    }
}
}  // namespace

void attention_batch_splitkv_dev(const float *           qgate,
                                 const float *           key,
                                 const float *           value,
                                 const float *           query_norm,
                                 const float *           key_norm,
                                 int                     rows,
                                 const int *             d_base,
                                 int                     capacity,
                                 void *                  key_cache,
                                 void *                  value_cache,
                                 float *                 out,
                                 int8_t *                out_q8,
                                 float *                 out_scale,
                                 float *                 out_sum,
                                 float *                 workspace,
                                 float *                 normalized,
                                 bool                    kv_q8,
                                 float                   epsilon,
                                 hipStream_t             stream,
                                 const AttentionCaches * caches) {
    constexpr int NumSplits = 20;
    const float   ts        = powf(10000000.0f, -2.0f / 64.0f);
    if (caches) {
        auto launch = [&](auto q8) {
            constexpr bool quantized = decltype(q8)::value;
            batch_norm_rope_kv_dev<quantized, AttentionCaches><<<dim3(18, rows), 256, 0, stream>>>(
                qgate, key, value, query_norm, key_norm, normalized, *caches, nullptr, d_base, capacity, ts, epsilon);
            split_kv_gqa_pass1_dev<1, quantized, AttentionCaches><<<dim3(NumSplits, 2, rows), 256, 0, stream>>>(
                normalized, *caches, nullptr, workspace, d_base, capacity, NumSplits);
        };
        if (kv_q8) {
            launch(std::true_type{});
        } else {
            launch(std::false_type{});
        }
    } else if (kv_q8) {
        batch_norm_rope_kv_dev<true><<<dim3(18, rows), 256, 0, stream>>>(
            qgate, key, value, query_norm, key_norm, normalized, key_cache, value_cache, d_base, capacity, ts, epsilon);
        const dim3 g1(NumSplits, 2);
        switch (rows) {
            case 1:
                split_kv_gqa_pass1_dev<1, true><<<g1, 256, 0, stream>>>(normalized, key_cache, value_cache, workspace,
                                                                        d_base, capacity, NumSplits);
                break;
            case 2:
                split_kv_gqa_pass1_dev<2, true><<<g1, 256, 0, stream>>>(normalized, key_cache, value_cache, workspace,
                                                                        d_base, capacity, NumSplits);
                break;
            case 3:
                split_kv_gqa_pass1_dev<3, true><<<g1, 256, 0, stream>>>(normalized, key_cache, value_cache, workspace,
                                                                        d_base, capacity, NumSplits);
                break;
            default:
                split_kv_gqa_pass1_dev<4, true><<<g1, 256, 0, stream>>>(normalized, key_cache, value_cache, workspace,
                                                                        d_base, capacity, NumSplits);
                break;
        }
    } else {
        batch_norm_rope_kv_dev<false><<<dim3(18, rows), 256, 0, stream>>>(
            qgate, key, value, query_norm, key_norm, normalized, key_cache, value_cache, d_base, capacity, ts, epsilon);
        const dim3 g1(NumSplits, 2);
        switch (rows) {
            case 1:
                split_kv_gqa_pass1_dev<1, false><<<g1, 256, 0, stream>>>(normalized, key_cache, value_cache, workspace,
                                                                         d_base, capacity, NumSplits);
                break;
            case 2:
                split_kv_gqa_pass1_dev<2, false><<<g1, 256, 0, stream>>>(normalized, key_cache, value_cache, workspace,
                                                                         d_base, capacity, NumSplits);
                break;
            case 3:
                split_kv_gqa_pass1_dev<3, false><<<g1, 256, 0, stream>>>(normalized, key_cache, value_cache, workspace,
                                                                         d_base, capacity, NumSplits);
                break;
            default:
                split_kv_gqa_pass1_dev<4, false><<<g1, 256, 0, stream>>>(normalized, key_cache, value_cache, workspace,
                                                                         d_base, capacity, NumSplits);
                break;
        }
    }
    launch_check();
    split_kv_gqa_reduce_quant<<<dim3(16, rows), 256, 0, stream>>>(workspace, qgate, out, out_q8, out_scale, out_sum,
                                                                  rows, NumSplits);
    launch_check();
}
}  // namespace gungnir::m4
