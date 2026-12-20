#include "flash_attention.hpp"

#include <hip/hip_fp16.h>

#include <cmath>

namespace {
__device__ float sum_wave(float x) {
    for (int m = 16; m; m >>= 1) {
        x += __shfl_xor(x, m, 32);
    }
    return x;
}

__global__ void normalize(const float * q,
                          const float * k,
                          const float * qw,
                          const float * kw,
                          float *       n,
                          float         epsilon) {
    const int        h = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
    const float      v = h < 16 ? q[r * 8192 + h * 512 + i] : k[r * 512 + (h - 16) * 256 + i];
    __shared__ float partial[32];
    float            s = sum_wave(fmaf(v, v, 0.0f));
    if (i % 32 == 0) {
        partial[i / 32] = s;
    }
    __syncthreads();
    s                         = sum_wave(i % 32 < 8 ? partial[i % 32] : 0.0f);
    n[r * 4608 + h * 256 + i] = (rsqrtf(s / 256.0f + epsilon) * v) * (h < 16 ? qw[i] : kw[i]);
}

__global__ void
rotate(float * n, const float * v, __half * kc, __half * vc, int base, int capacity, float theta_scale) {
    const int h = blockIdx.x, r = blockIdx.y, pair = threadIdx.x;
    float *   x  = n + r * 4608 + h * 256;
    const int a  = pair < 32 ? pair : 2 * pair;
    const int b  = pair < 32 ? pair + 32 : 2 * pair + 1;
    float     x0 = x[a], x1 = x[b];
    if (pair < 32) {
        const float theta = (base + r) * powf(theta_scale, float(pair));
        const float c = cosf(theta), s = sinf(theta);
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
        vc[offset + a]      = __float2half(v[r * 512 + (h - 16) * 256 + a]);
        vc[offset + b]      = __float2half(v[r * 512 + (h - 16) * 256 + b]);
    }
}

// Sixteen query waves share each KV tile in LDS; queries remain FP32.
__global__ __launch_bounds__(512) void tiled(const float *  n,
                                             const float *  g,
                                             const __half * kc,
                                             const __half * vc,
                                             float *        out,
                                             int            rows,
                                             int            base,
                                             int            cap) {
    __shared__ __half keys[32 * 256], values[32 * 256];
    __shared__ float  probabilities[16 * 32];
    const int         lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int         r = blockIdx.x * 16 + wave, h = blockIdx.y;
    const int         last = min(rows, int(blockIdx.x * 16 + 16)) + base;
    float             q[8], acc[8] = {};
    for (int j = 0; j < 8; ++j) {
        q[j] = r < rows ? n[r * 4608 + h * 256 + lane + j * 32] : 0.f;
    }
    float maximum = -INFINITY, denom = 0.f;
    for (int start = 0; start < last; start += 32) {
        for (int i = threadIdx.x; i < 8192; i += 512) {
            const int    t      = start + i / 256;
            const size_t offset = (size_t(h / 8) * cap + t) * 256 + i % 256;
            keys[i]             = t < last ? kc[offset] : __float2half(0.f);
            values[i]           = t < last ? vc[offset] : __float2half(0.f);
        }
        __syncthreads();
        float logit = -INFINITY;
        for (int t = 0; t < 32; ++t) {
            float s = 0.f;
            for (int j = 0; j < 8; ++j) {
                s = fmaf(q[j], __half2float(keys[t * 256 + lane + j * 32]), s);
            }
            s = sum_wave(s) * (1.f / 16.f);
            if (lane == t && r < rows && start + t <= base + r) {
                logit = s;
            }
        }
        float tile_max = logit;
        for (int m = 16; m; m >>= 1) {
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, m, 32));
        }
        const float next                = fmaxf(maximum, tile_max);
        const float correction          = isfinite(next) ? expf(maximum - next) : 0.f;
        const float p                   = isfinite(logit) ? expf(logit - next) : 0.f;
        probabilities[wave * 32 + lane] = p;
        denom                           = denom * correction + sum_wave(p);
        maximum                         = next;
        __syncthreads();
        for (int j = 0; j < 8; ++j) {
            float a = acc[j] * correction;
            for (int t = 0; t < 32; ++t) {
                // Never multiply zero probabilities by poisoned future V.
                if (start + t <= base + r && r < rows) {
                    a = fmaf(probabilities[wave * 32 + t], __half2float(values[t * 256 + lane + j * 32]), a);
                }
            }
            acc[j] = a;
        }
        __syncthreads();
    }
    if (r < rows) {
        for (int j = 0; j < 8; ++j) {
            const int d                 = lane + j * 32;
            out[r * 4096 + h * 256 + d] = (acc[j] / denom) * (1.f / (1.f + expf(-g[r * 8192 + (2 * h + 1) * 256 + d])));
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
    if (qh != 16 || kh != 2 || dim != 256 || rd != 64 || rb != 10000000.f || rows < 1 || rows > 64 || cap < 256 ||
        cap > 32768 || cap % 256 || base < 0 || base > cap - rows || !std::isfinite(eps) || eps <= 0 ||
        nf < size_t(rows) * 4608 || !(q && k && v && qw && kw && kc && vc && out && n)) {
        return hipErrorInvalidValue;
    }
    hipDeviceProp_t prop{};
    int             device;
    hipError_t      e = hipGetDevice(&device);
    if (e != hipSuccess) {
        return e;
    }
    e = hipGetDeviceProperties(&prop, device);
    if (e != hipSuccess) {
        return e;
    }
    if (prop.warpSize != 32 || prop.sharedMemPerBlock < 34816) {
        return hipErrorNotSupported;
    }
    normalize<<<dim3(18, rows), 256, 0, stream>>>(q, k, qw, kw, n, eps);
    e = hipGetLastError();
    if (e != hipSuccess) {
        return e;
    }
    rotate<<<dim3(18, rows), 128, 0, stream>>>(n, v, static_cast<__half *>(kc), static_cast<__half *>(vc), base, cap,
                                               powf(rb, -2.f / rd));
    e = hipGetLastError();
    if (e != hipSuccess) {
        return e;
    }
    tiled<<<dim3((rows + 15) / 16, 16), 512, 0, stream>>>(n, q, static_cast<const __half *>(kc),
                                                          static_cast<const __half *>(vc), out, rows, base, cap);
    return hipGetLastError();
}
