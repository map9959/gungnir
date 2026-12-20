#include "backend.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace gungnir {
namespace {
// Arithmetic/layout target: llama.cpp 4e0d9177597bb47e2dae3bd7b00835f0a1f3b35a,
// ggml-cuda/{mmvf,rope,softmax,unary}.cu and common.cuh, RDNA wave32.
template <bool Maximum = false> __device__ float warp_reduce(float x) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        const float y = __shfl_xor(x, mask, 32);
        x             = Maximum ? fmaxf(x, y) : x + y;
    }
    return x;
}

template <bool Maximum = false> __device__ float block_reduce(float x, float * shared) {
    x              = warp_reduce<Maximum>(x);
    const int lane = threadIdx.x % 32;
    if (lane == 0) {
        shared[threadIdx.x / 32] = x;
    }
    __syncthreads();
    x = lane < int(blockDim.x / 32) ? shared[lane] : Maximum ? -INFINITY : 0.0f;
    return warp_reduce<Maximum>(x);
}

__global__ void rotate_store(float *       query,
                             const float * key,
                             const float * value,
                             __half *      kc,
                             __half *      vc,
                             int           pos,
                             int           capacity,
                             float         theta_scale) {
    const int     head = blockIdx.x;
    const int     pair = threadIdx.x;
    float *       q    = query + head * 256;
    const float * x    = head < 16 ? q : key + (head - 16) * 256;
    const int     a    = pair < 32 ? pair : 2 * pair;
    const int     b    = pair < 32 ? pair + 32 : 2 * pair + 1;
    float         x0 = x[a], x1 = x[b];
    if (pair < 32) {
        // IMRoPE's four text position components are equal. rope_multi uses
        // host powf(base,-2/dims), then device powf(theta_scale,pair), cosf/sinf.
        const float theta = pos * powf(theta_scale, float(pair));
        const float c = cosf(theta), s = sinf(theta);
        const float y0 = x0 * c - x1 * s;
        x1             = x0 * s + x1 * c;
        x0             = y0;
    }
    if (head < 16) {
        q[a] = x0;
        q[b] = x1;
    } else {
        const int    kh   = head - 16;
        const size_t base = (size_t(kh) * capacity + pos) * 256;
        kc[base + a]      = __float2half(x0);
        kc[base + b]      = __float2half(x1);
        vc[base + a]      = __float2half(value[kh * 256 + a]);
        vc[base + b]      = __float2half(value[kh * 256 + b]);
    }
}

__global__ void query_key(const float * query, const __half * cache, float * scores, int pos, int capacity) {
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    if (t > pos) {
        if (tid == 0) {
            scores[size_t(h) * capacity + t] = -INFINITY;
        }
        return;
    }
    const size_t base = (size_t(h / 8) * capacity + t) * 256;
    const float2 x    = __half22float2(reinterpret_cast<const __half2 *>(cache + base)[tid]);
    const float2 y    = reinterpret_cast<const float2 *>(query + h * 256)[tid];
    float        sum  = 0;
    sum += x.x * y.x;
    sum += x.y * y.y;
    __shared__ float partial[32];
    sum = block_reduce(sum, partial);
    if (tid == 0) {
        scores[size_t(h) * capacity + t] = sum;
    }
}

__global__ void softmax(float * scores, int capacity, int count) {
    float *          row = scores + size_t(blockIdx.x) * capacity;
    __shared__ float partial[32];
    float            maximum = -INFINITY;
    for (int t = threadIdx.x; t < count; t += blockDim.x) {
        row[t]  = row[t] * (1.0f / 16.0f) + 0.0f;
        maximum = fmaxf(maximum, row[t]);
    }
    maximum   = block_reduce<true>(maximum, partial);
    float sum = 0;
    for (int t = threadIdx.x; t < count; t += blockDim.x) {
        const float v = expf(row[t] - maximum);
        row[t]        = v;
        sum += v;
    }
    __syncthreads();
    sum                 = block_reduce(sum, partial);
    const float inverse = 1.0f / sum;
    for (int t = threadIdx.x; t < count; t += blockDim.x) {
        row[t] *= inverse;
    }
}

__global__ void probability_value(const __half * cache,
                                  const float *  scores,
                                  const float *  qgate,
                                  float *        out,
                                  int            capacity,
                                  int            count,
                                  int            pos) {
    const int      d = blockIdx.x, h = blockIdx.y;
    const float *  p   = scores + size_t(h) * capacity;
    const __half * v   = cache + size_t(h / 8) * capacity * 256 + d;
    // llama-graph sets KQ to F32, but leaves KQV at DEFAULT: MMVF uses
    // half2 products/accumulators, then adds their two halves in float.
    __half2        acc = __float2half2_rn(0.0f);
    for (int pair = threadIdx.x; pair < count / 2; pair += blockDim.x) {
        const int     t  = 2 * pair;
        // Padding represents zero-initialized unused reference cache slots.
        const __half  x0 = t <= pos ? v[size_t(t) * 256] : __float2half(0.0f);
        const __half  x1 = t + 1 <= pos ? v[size_t(t + 1) * 256] : __float2half(0.0f);
        const __half2 x  = __halves2half2(x0, x1);
        const __half2 y  = __floats2half2_rn(p[t], p[t + 1]);
        acc += x * y;
    }
    float            sum = __low2float(acc) + __high2float(acc);
    __shared__ float partial[32];
    sum = block_reduce(sum, partial);
    if (threadIdx.x == 0) {
        out[h * 256 + d] = sum * (1.0f / (1.0f + expf(-qgate[(2 * h + 1) * 256 + d])));
    }
}

void launch_check() {
    const auto error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(std::string("HIP attention kernel: ") + hipGetErrorString(error));
    }
}
}  // namespace

void attention_step_hip(AttentionConfig c,
                        const float *   qgate,
                        const float *   key,
                        const float *   value,
                        const float *   query_norm,
                        const float *   key_norm,
                        int             position,
                        int             capacity,
                        void *          key_cache,
                        void *          value_cache,
                        float *         out,
                        float *         workspace,
                        float           epsilon,
                        hipStream_t     stream) {
    (void) attention_workspace_floats(c, capacity);
    if (position < 0 || position >= capacity || !std::isfinite(epsilon) || epsilon <= 0) {
        throw std::invalid_argument("invalid HIP attention position/epsilon");
    }
    if (!(qgate && key && value && query_norm && key_norm && key_cache && value_cache && out && workspace)) {
        throw std::invalid_argument("null HIP attention buffer");
    }
    // Specialize the model's wave32 decode path. Odd/small capacities and
    // other model shapes retain the generic attention implementation.
    if (c.query_heads != 16 || c.kv_heads != 2 || c.head_dim != 256 || c.rope_dim != 64 || c.rope_base != 10000000.0f ||
        capacity < 256 || capacity % 2) {
        attention_step(c, qgate, key, value, query_norm, key_norm, position, capacity, key_cache, value_cache, out,
                       workspace, epsilon, stream);
        return;
    }
    float * scores = workspace + 4096;
    // The first 512 score floats are temporary normalized keys until QK starts.
    for (int h = 0; h < 16; ++h) {
        rms_norm_hip(qgate + 2 * h * 256, query_norm, workspace + h * 256, 256, epsilon, stream);
    }
    for (int h = 0; h < 2; ++h) {
        rms_norm_hip(key + h * 256, key_norm, scores + h * 256, 256, epsilon, stream);
    }
    auto * kc = static_cast<__half *>(key_cache);
    auto * vc = static_cast<__half *>(value_cache);
    rotate_store<<<18, 128, 0, stream>>>(workspace, scores, value, kc, vc, position, capacity,
                                         powf(c.rope_base, -2.0f / c.rope_dim));
    launch_check();
    const int count = int(std::min<int64_t>(capacity, ((int64_t(position) + 256) / 256) * 256));
    query_key<<<dim3(count, 16), 128, 0, stream>>>(workspace, kc, scores, position, capacity);
    launch_check();
    int threads = 32;
    while (threads < count && threads < 1024) {
        threads *= 2;
    }
    softmax<<<16, threads, 0, stream>>>(scores, capacity, count);
    launch_check();
    // MMVF chooses the smallest wave multiple that reduces the iteration count.
    int best = 32, iterations = (count + 63) / 64;
    for (int block = 64; block <= 256; block += 32) {
        const int n = (count + 2 * block - 1) / (2 * block);
        if (n < iterations) {
            best       = block;
            iterations = n;
        }
    }
    probability_value<<<dim3(256, 16), best, 0, stream>>>(vc, scores, qgate, out, capacity, count, position);
    launch_check();
}
}  // namespace gungnir
