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
}  // namespace gungnir::m4
