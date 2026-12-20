#include "backend.hpp"

#include <hip/hip_fp16.h>

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace gungnir {
namespace {
void require(bool ok, const char * message) {
    if (!ok) {
        throw std::invalid_argument(message);
    }
}

void launch_check() {
    const auto error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(std::string("mixer kernel: ") + hipGetErrorString(error));
    }
}

size_t channels(GDNConfig c) {
    require(
        c.key_heads > 0 && c.value_heads > 0 && c.head_dim > 0 && c.conv_width > 0 && c.value_heads % c.key_heads == 0,
        "invalid GDN shape");
    const size_t n = (2ull * c.key_heads + c.value_heads) * c.head_dim;
    require(n <= INT_MAX && n * c.conv_width <= INT_MAX && size_t(c.value_heads) * c.head_dim * c.head_dim <= INT_MAX,
            "GDN shape too large");
    return n;
}

void validate_attention(AttentionConfig c, int capacity) {
    require(c.query_heads > 0 && c.kv_heads > 0 && c.head_dim > 0 && capacity > 0 && c.query_heads % c.kv_heads == 0 &&
                c.rope_dim >= 0 && c.rope_dim <= c.head_dim && c.rope_dim % 2 == 0 && std::isfinite(c.rope_base) &&
                c.rope_base > 0,
            "invalid attention shape");
    require(2ull * c.query_heads * c.head_dim <= INT_MAX && size_t(c.kv_heads) * capacity * c.head_dim <= INT_MAX &&
                size_t(c.query_heads) * capacity <= INT_MAX,
            "attention shape too large");
}

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ float softplus(float x) {
    return x > 20.0f ? x : logf(1.0f + expf(x));
}

// rms_norm.comp: 512 strided partial sums followed by a padded halving tree.
// Every thread in the 512-thread block must participate.
__device__ float norm_scale(int dim, const float * x, float eps) {
    __shared__ float sums[512];
    const int        tid = threadIdx.x;
    float            sum = 0;
    for (int i = tid; i < dim; i += 512) {
        sum += x[i] * x[i];
    }
    sums[tid] = sum;
    __syncthreads();
    for (int stride = 256; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sum += sums[tid + stride];
            sums[tid] = sum;
        }
        __syncthreads();
    }
    return rsqrtf(sums[0] / float(dim) + eps);
}

template <int Lanes> __device__ float column_sum(float sum) {
    // AMD clustered subgroup addition combines adjacent lanes first.
    for (int stride = 1; stride < Lanes; stride <<= 1) {
        sum += __shfl_xor(sum, stride, Lanes);
    }
    return sum;
}

__global__ void convolve(int n, int width, const float * x, const float * w, float * history, float * y) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= n) {
        return;
    }
    float sum = 0;
    for (int j = 0; j < width - 1; ++j) {
        sum += history[ch * (width - 1) + j] * w[ch * width + j];
    }
    sum += x[ch] * w[ch * width + width - 1];
    for (int j = 0; j < width - 2; ++j) {
        history[ch * (width - 1) + j] = history[ch * (width - 1) + j + 1];
    }
    if (width > 1) {
        history[ch * (width - 1) + width - 2] = x[ch];
    }
    y[ch] = sum / (1.0f + expf(-sum));
}

__global__ void l2_normalize(int dim, float * x, float rms_eps, float l2_scale) {
    const int   h     = blockIdx.x;
    // build_gdn_l2_norm: rms_norm(x, eps/dim) / sqrt(dim).
    const float scale = norm_scale(dim, x + h * dim, rms_eps);
    for (int i = threadIdx.x; i < dim; i += 512) {
        x[h * dim + i] = (scale * x[h * dim + i]) * l2_scale;
    }
}

template <int Lanes>
__global__ void delta_step(GDNConfig     c,
                           const float * qkv,
                           const float * alpha,
                           const float * beta,
                           const float * dt,
                           const float * decay,
                           float *       state,
                           float *       raw,
                           float         scale) {
    const int dim  = Lanes == 8 ? 128 : c.head_dim;
    const int lane = threadIdx.x % Lanes;
    int       col  = (blockIdx.x * blockDim.x + threadIdx.x) / Lanes;
    if (col >= c.value_heads * c.head_dim) {
        return;
    }
    int           h = col / c.head_dim, kh = h % c.key_heads;
    const float * q          = qkv + kh * c.head_dim;
    const float * k          = qkv + (c.key_heads + kh) * c.head_dim;
    float *       s          = state + size_t(col) * c.head_dim;
    float         g          = expf(softplus(alpha[h] + dt[h]) * decay[h]);
    float         prediction = 0;
    for (int i = lane; i < dim; i += Lanes) {
        prediction += (g * s[i]) * k[i];
    }
    prediction   = column_sum<Lanes>(prediction);
    float delta  = (qkv[2 * c.key_heads * c.head_dim + col] - prediction) * sigmoid(beta[h]);
    float result = 0;
    for (int i = lane; i < dim; i += Lanes) {
        s[i] = g * s[i] + k[i] * delta;
        result += s[i] * q[i];
    }
    result = column_sum<Lanes>(result);
    if (lane == 0) {
        raw[col] = result * scale;
    }
}

__global__ void gated_norm(int dim, const float * raw, const float * weight, const float * z, float * out, float eps) {
    int   h     = blockIdx.x;
    float scale = norm_scale(dim, raw + h * dim, eps);
    for (int i = threadIdx.x; i < dim; i += 512) {
        int j  = h * dim + i;
        out[j] = (scale * raw[j]) * weight[i] * (z[j] / (1.0f + expf(-z[j])));
    }
}

__global__ void attention_prepare(AttentionConfig c,
                                  const float *   qgate,
                                  const float *   key,
                                  const float *   value,
                                  const float *   qw,
                                  const float *   kw,
                                  int             pos,
                                  int             capacity,
                                  __half *        kc,
                                  __half *        vc,
                                  float *         q,
                                  float           eps,
                                  float           theta_scale) {
    int           h        = blockIdx.x;
    bool          is_query = h < c.query_heads;
    int           head     = is_query ? h : h - c.query_heads;
    const float * x        = is_query ? qgate + head * 2 * c.head_dim : key + head * c.head_dim;
    const float * w        = is_query ? qw : kw;
    float         scale    = norm_scale(c.head_dim, x, eps);
    for (int i = threadIdx.x; i < c.head_dim; i += 512) {
        float result = x[i] * scale * w[i];
        if (i < c.rope_dim) {
            int   half = c.rope_dim / 2, pair = i % half;
            float angle = float(pos) * powf(theta_scale, float(pair));
            float a     = x[pair] * scale * w[pair];
            float b     = x[pair + half] * scale * w[pair + half];
            result      = i < half ? a * cosf(angle) - b * sinf(angle) : a * sinf(angle) + b * cosf(angle);
        }
        if (is_query) {
            q[head * c.head_dim + i] = result;
        } else {
            size_t index = (size_t(head) * capacity + pos) * c.head_dim + i;
            kc[index]    = __float2half(result);
            vc[index]    = __float2half(value[head * c.head_dim + i]);
        }
    }
}

__global__ void attention_scores(AttentionConfig c,
                                 int             pos,
                                 int             capacity,
                                 const float *   q,
                                 const __half *  kc,
                                 float *         scores,
                                 float           scale) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y;
    if (t > pos) {
        return;
    }
    int   kh  = h / (c.query_heads / c.kv_heads);
    float dot = 0;
    for (int i = 0; i < c.head_dim; ++i) {
        dot += q[h * c.head_dim + i] * __half2float(kc[(size_t(kh) * capacity + t) * c.head_dim + i]);
    }
    scores[size_t(h) * capacity + t] = dot * scale;
}

__global__ void attention_softmax(int pos, int capacity, float * scores) {
    __shared__ float vals[512];
    const int        tid    = threadIdx.x;
    float *          s      = scores + size_t(blockIdx.x) * capacity;
    float            maxval = -INFINITY;
    for (int t = tid; t <= pos; t += blockDim.x) {
        maxval = fmaxf(maxval, s[t]);
    }
    vals[tid] = maxval;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            vals[tid] = fmaxf(vals[tid], vals[tid + stride]);
        }
        __syncthreads();
    }
    maxval = vals[0];
    __syncthreads();
    float sum = 0;
    for (int t = tid; t <= pos; t += blockDim.x) {
        s[t] = expf(s[t] - maxval);
        sum += s[t];
    }
    vals[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            vals[tid] += vals[tid + stride];
        }
        __syncthreads();
    }
    const float reciprocal = 1.0f / vals[0];
    for (int t = tid; t <= pos; t += blockDim.x) {
        s[t] *= reciprocal;
    }
}

__global__ void attention_output(AttentionConfig c,
                                 int             pos,
                                 int             capacity,
                                 const float *   scores,
                                 const __half *  vc,
                                 const float *   qgate,
                                 float *         out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y;
    if (i >= c.head_dim) {
        return;
    }
    int   kh  = h / (c.query_heads / c.kv_heads);
    float sum = 0;
    for (int t = 0; t <= pos; ++t) {
        sum += scores[size_t(h) * capacity + t] * __half2float(vc[(size_t(kh) * capacity + t) * c.head_dim + i]);
    }
    out[h * c.head_dim + i] = sum * sigmoid(qgate[(2 * h + 1) * c.head_dim + i]);
}
}  // namespace

size_t gdn_workspace_floats(GDNConfig c) {
    return channels(c) + size_t(c.value_heads) * c.head_dim;
}

void gdn_step(GDNConfig     c,
              const float * qkv,
              const float * z,
              const float * alpha,
              const float * beta,
              const float * conv_weight,
              const float * dt,
              const float * decay,
              const float * norm_weight,
              float *       conv_state,
              float *       recurrent,
              float *       out,
              float *       workspace,
              float         epsilon,
              hipStream_t   stream) {
    int n = int(channels(c));
    require(std::isfinite(epsilon) && epsilon > 0, "invalid GDN epsilon");
    require(qkv && z && alpha && beta && conv_weight && dt && decay && norm_weight &&
                (conv_state || c.conv_width == 1) && recurrent && out && workspace,
            "null GDN buffer");
    convolve<<<(n + 255ull) / 256, 256, 0, stream>>>(n, c.conv_width, qkv, conv_weight, conv_state, workspace);
    launch_check();
    const float scale = 1.0f / sqrtf(float(c.head_dim));
    l2_normalize<<<2 * c.key_heads, 512, 0, stream>>>(c.head_dim, workspace, epsilon / float(c.head_dim), scale);
    launch_check();
    int nv = c.value_heads * c.head_dim;
    if (c.head_dim == 128) {
        delta_step<8><<<(nv * 8ull + 255) / 256, 256, 0, stream>>>(c, workspace, alpha, beta, dt, decay, recurrent,
                                                                   workspace + n, scale);
    } else {
        delta_step<1><<<(nv + 255ull) / 256, 256, 0, stream>>>(c, workspace, alpha, beta, dt, decay, recurrent,
                                                               workspace + n, scale);
    }
    launch_check();
    gated_norm<<<c.value_heads, 512, 0, stream>>>(c.head_dim, workspace + n, norm_weight, z, out, epsilon);
    launch_check();
}

size_t attention_workspace_floats(AttentionConfig c, int capacity) {
    validate_attention(c, capacity);
    const size_t legacy   = size_t(c.query_heads) * (size_t(c.head_dim) + capacity);
    const size_t split_kv = size_t(32) * 4 * size_t(c.query_heads) * (size_t(c.head_dim) + 2);
    return legacy > split_kv ? legacy : split_kv;
}

void attention_step(AttentionConfig c,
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
    validate_attention(c, capacity);
    require(position >= 0 && position < capacity, "attention position outside cache");
    require(std::isfinite(epsilon) && epsilon > 0, "invalid attention epsilon");
    require(qgate && key && value && query_norm && key_norm && key_cache && value_cache && out && workspace,
            "null attention buffer");
    auto *      kc          = static_cast<__half *>(key_cache);
    auto *      vc          = static_cast<__half *>(value_cache);
    float *     scores      = workspace + size_t(c.query_heads) * c.head_dim;
    const float theta_scale = c.rope_dim > 0 ? powf(c.rope_base, -2.0f / float(c.rope_dim)) : 1.0f;
    attention_prepare<<<c.query_heads + c.kv_heads, 512, 0, stream>>>(
        c, qgate, key, value, query_norm, key_norm, position, capacity, kc, vc, workspace, epsilon, theta_scale);
    launch_check();
    attention_scores<<<dim3((position + 256ull) / 256, c.query_heads), 256, 0, stream>>>(
        c, position, capacity, workspace, kc, scores, 1.0f / sqrtf(float(c.head_dim)));
    launch_check();
    // soft_max.comp uses the AMD subgroup size for rows through 1024 elements.
    const int softmax_threads = position < 1024 ? 32 : 512;
    attention_softmax<<<c.query_heads, softmax_threads, 0, stream>>>(position, capacity, scores);
    launch_check();
    attention_output<<<dim3((c.head_dim + 255ull) / 256, c.query_heads), 256, 0, stream>>>(c, position, capacity,
                                                                                           scores, vc, qgate, out);
    launch_check();
}
}  // namespace gungnir
