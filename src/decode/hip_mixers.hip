#include "backend.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace gungnir {
namespace {
// Independently implemented from the arithmetic in llama.cpp commit
// 4e0d9177597bb47e2dae3bd7b00835f0a1f3b35a: gated_delta_net.cu,
// norm.cu/common.cuh, ssm-conv.cu and unary.cu. No fast-math required.
void require(bool ok, const char * message) {
    if (!ok) {
        throw std::invalid_argument(message);
    }
}

void launch_check() {
    const auto error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(std::string("HIP mixer kernel: ") + hipGetErrorString(error));
    }
}

__device__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        value += __shfl_xor(value, mask, 32);
    }
    return value;
}

__device__ float rms_scale(const float * x, int n, float eps) {
    __shared__ float sums[32];
    float            sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += x[i] * x[i];
    }
    sum            = warp_sum(sum);
    const int lane = threadIdx.x % 32;
    if (lane == 0) {
        sums[threadIdx.x / 32] = sum;
    }
    __syncthreads();
    // Every warp reduces the same zero-padded array of warp sums.
    sum               = lane < int(blockDim.x / 32) ? sums[lane] : 0.0f;
    sum               = warp_sum(sum);
    const float scale = rsqrtf(sum / float(n) + eps);
    // Also permits in-place normalization without racing other warps' loads.
    __syncthreads();
    return scale;
}

__device__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void weighted_norm(const float * x, const float * weight, const float * z, float * out, int n, float eps) {
    const size_t base  = size_t(blockIdx.x) * n;
    const float  scale = rms_scale(x + base, n, eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float result = (scale * x[base + i]) * weight[i];
        if (z) {
            result *= silu(z[base + i]);
        }
        out[base + i] = result;
    }
}

__global__ void l2_normalize(float * x, int n, float eps, float scale_out) {
    x += size_t(blockIdx.x) * n;
    const float scale = rms_scale(x, n, eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        x[i] = scale_out * (scale * x[i]);
    }
}

__global__ void convolve(int n, int width, const float * x, const float * weight, float * history, float * out) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= n) {
        return;
    }
    float sum = 0;
    for (int j = 0; j < width - 1; ++j) {
        sum += history[ch * (width - 1) + j] * weight[ch * width + j];
    }
    sum += x[ch] * weight[ch * width + width - 1];
    for (int j = 0; j < width - 2; ++j) {
        history[ch * (width - 1) + j] = history[ch * (width - 1) + j + 1];
    }
    if (width > 1) {
        history[ch * (width - 1) + width - 2] = x[ch];
    }
    out[ch] = silu(sum);
}

template <int Dim>
__global__ void delta_step(GDNConfig     c,
                           const float * qkv,
                           const float * alpha,
                           const float * beta,
                           const float * dt,
                           const float * decay,
                           float *       state,
                           float *       raw,
                           float         scale) {
    const int dim  = Dim ? Dim : c.head_dim;
    const int lane = threadIdx.x % 32;
    const int col  = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (col >= c.value_heads * dim) {
        return;
    }
    const int     h = col / dim, kh = h % c.key_heads;
    const float * q          = qkv + kh * dim;
    const float * k          = qkv + (c.key_heads + kh) * dim;
    float *       s          = state + size_t(col) * dim;
    const float   a          = alpha[h] + dt[h];
    const float   softplus   = a > 20.0f ? a : logf(1.0f + expf(a));
    const float   g          = expf(softplus * decay[h]);
    const float   b          = 1.0f / (1.0f + expf(-beta[h]));
    float         prediction = 0;
    // D128: precisely four terms per lane, at lane + {0,32,64,96}.
    // State is not prescaled: decay is applied AFTER the warp reduction.
    for (int i = lane; i < dim; i += 32) {
        prediction += s[i] * k[i];
    }
    prediction         = warp_sum(prediction);
    const float delta  = (qkv[2 * c.key_heads * dim + col] - g * prediction) * b;
    float       result = 0;
    for (int i = lane; i < dim; i += 32) {
        const float updated = g * s[i] + k[i] * delta;
        s[i]                = updated;
        result += updated * q[i];
    }
    result = warp_sum(result);
    if (lane == 0) {
        raw[col] = result * scale;
    }
}

int weighted_threads(int n) {
    return n == 128 ? 128 : n < 1024 ? 256 : 1024;
}
}  // namespace

void rms_norm_hip(const float * x, const float * weight, float * out, int n, float epsilon, hipStream_t stream) {
    require(n > 0 && std::isfinite(epsilon) && epsilon > 0, "invalid HIP RMS shape/epsilon");
    require(x && weight && out, "null HIP RMS buffer");
    weighted_norm<<<1, weighted_threads(n), 0, stream>>>(x, weight, nullptr, out, n, epsilon);
    launch_check();
}

void gdn_step_hip(GDNConfig     c,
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
    // Reuse the public shape/overflow validation and caller-owned workspace contract.
    const size_t total = gdn_workspace_floats(c);
    const int    nv    = c.value_heads * c.head_dim;
    const int    n     = int(total - nv);
    require(std::isfinite(epsilon) && epsilon > 0, "invalid HIP GDN epsilon");
    require(qkv && z && alpha && beta && conv_weight && dt && decay && norm_weight &&
                (conv_state || c.conv_width == 1) && recurrent && out && workspace,
            "null HIP GDN buffer");
    convolve<<<(n + 127ull) / 128, 128, 0, stream>>>(n, c.conv_width, qkv, conv_weight, conv_state, workspace);
    launch_check();
    const float scale      = 1.0f / sqrtf(float(c.head_dim));
    const int   l2_threads = c.head_dim < 1024 ? 256 : 1024;
    l2_normalize<<<2 * c.key_heads, l2_threads, 0, stream>>>(workspace, c.head_dim, epsilon / float(c.head_dim), scale);
    launch_check();
    // 32 columns per 1024-thread block, matching the RDNA3.5 decode geometry.
    if (c.head_dim == 128) {
        delta_step<128><<<(nv + 31ull) / 32, 1024, 0, stream>>>(c, workspace, alpha, beta, dt, decay, recurrent,
                                                                workspace + n, scale);
    } else {
        delta_step<0><<<(nv + 31ull) / 32, 1024, 0, stream>>>(c, workspace, alpha, beta, dt, decay, recurrent,
                                                              workspace + n, scale);
    }
    launch_check();
    weighted_norm<<<c.value_heads, weighted_threads(c.head_dim), 0, stream>>>(workspace + n, norm_weight, z, out,
                                                                              c.head_dim, epsilon);
    launch_check();
}
}  // namespace gungnir
