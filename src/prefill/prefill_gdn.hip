#include "prefill_gdn.hpp"

#include <cmath>
#include <stdexcept>

namespace gungnir {
namespace {
// Independently adapted from this project's hip_mixers.hip. Retains its
// 32-lane butterfly, expression order, and normalization thread geometry.
__device__ float sum32(float v) {
    for (int m = 16; m; m >>= 1) {
        v += __shfl_xor(v, m, 32);
    }
    return v;
}

__device__ float scale_rms(const float * x, float eps) {
    __shared__ float sums[32];
    float            s = 0;
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        s += x[i] * x[i];
    }
    s              = sum32(s);
    const int lane = threadIdx.x % 32;
    if (!lane) {
        sums[threadIdx.x / 32] = s;
    }
    __syncthreads();
    s       = lane < int(blockDim.x / 32) ? sums[lane] : 0.f;
    s       = sum32(s);
    float r = rsqrtf(s / 128.f + eps);
    __syncthreads();
    return r;
}

__device__ float silu(float x) {
    return x / (1.f + expf(-x));
}

__global__ void conv(int n, int width, int rows, const float * x, const float * w, float * history, float * out) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= n) {
        return;
    }
    // One owner per channel: no race between prefix reads and final history.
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

__global__ void scan(GDNConfig     c,
                     int           rows,
                     const float * qkv,
                     const float * alpha,
                     const float * beta,
                     const float * dt,
                     const float * decay,
                     float *       state,
                     float *       raw,
                     float         scale) {
    int lane = threadIdx.x % 32;
    int col  = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int nv = c.value_heads * 128, n = 2 * c.key_heads * 128 + nv;
    if (col >= nv) {
        return;
    }
    int   h = col / 128, kh = h % c.key_heads;
    float s[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s[j] = state[size_t(col) * 128 + lane + j * 32];
    }
    for (int t = 0; t < rows; ++t) {
        const float * q          = qkv + size_t(t) * n + kh * 128;
        const float * k          = q + c.key_heads * 128;
        float         a          = alpha[t * c.value_heads + h] + dt[h];
        float         softplus   = a > 20.f ? a : logf(1.f + expf(a));
        float         g          = expf(softplus * decay[h]);
        float         b          = 1.f / (1.f + expf(-beta[t * c.value_heads + h]));
        float         prediction = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            prediction += s[j] * k[lane + j * 32];
        }
        prediction   = sum32(prediction);
        float delta  = (qkv[size_t(t) * n + 2 * c.key_heads * 128 + col] - g * prediction) * b;
        float result = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[j] = g * s[j] + k[lane + j * 32] * delta;
            result += s[j] * q[lane + j * 32];
        }
        result = sum32(result);
        if (!lane) {
            raw[size_t(t) * nv + col] = result * scale;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        state[size_t(col) * 128 + lane + j * 32] = s[j];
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
        c.value_heads % c.key_heads || c.conv_width < 1 || c.conv_width > 16 || rows < 1 || rows > 512) {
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
    conv<<<(n + 127) / 128, 128, 0, stream>>>(n, c.conv_width, rows, qkv, cw, history, work);
    check();
    normalize<<<dim3(2 * c.key_heads, rows), 256, 0, stream>>>(work, n, eps, scale);
    check();
    scan<<<(nv + 31) / 32, 1024, 0, stream>>>(c, rows, work, alpha, beta, dt, decay, state, raw, scale);
    check();
    gate<<<rows * c.value_heads, 128, 0, stream>>>(raw, nw, z, out, eps);
    check();
}
}  // namespace gungnir
