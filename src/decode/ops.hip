#include "backend.hpp"

#include <hip/hip_fp16.h>

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace gungnir {
namespace {
struct Layout {
    int block, bytes;
};

Layout layout(int type) {
    switch (type) {
        case 0:
            return { 1, 4 };
        case 1:
        case 30:
            return { 1, 2 };
        case 8:
            return { 32, 34 };
        case 12:
            return { 256, 144 };
        case 13:
            return { 256, 176 };
        case 14:
            return { 256, 210 };
        default:
            throw std::invalid_argument("unsupported GGUF matrix type: " + std::to_string(type));
    }
}

size_t validate(Matrix w) {
    const auto l = layout(w.type);
    if (!w.data || w.cols <= 0 || w.rows <= 0 || w.experts <= 0 || w.cols > INT_MAX - 255 || w.rows > INT_MAX - 255) {
        throw std::invalid_argument("invalid matrix dimensions/data");
    }
    // A partial last block, when supplied, occupies a complete native block.
    return ((size_t(w.cols) + l.block - 1) / l.block) * l.bytes;
}

void checked() {
    const auto e = hipGetLastError();
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

void vector_args(int n, const void * a, const void * b) {
    if (n < 0 || n > INT_MAX - 511 || (n && (!a || !b))) {
        throw std::invalid_argument("invalid vector arguments");
    }
}

__device__ __forceinline__ float half_at(const unsigned char * p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
}

__device__ __forceinline__ int scale_min(const unsigned char * s, int g, bool minimum) {
    if (g < 4) {
        return s[g + (minimum ? 4 : 0)] & 63;
    }
    return (minimum ? s[g + 4] >> 4 : s[g + 4] & 15) | ((s[g + (minimum ? 0 : -4)] >> 6) << 4);
}

template <int Type> __device__ __forceinline__ float weight_at(const unsigned char * row, int k) {
    if constexpr (Type == 0) {
        return reinterpret_cast<const float *>(row)[k];
    }
    if constexpr (Type == 1) {
        return half_at(row + size_t(k) * 2);
    }
    if constexpr (Type == 30) {
        const auto p = row + size_t(k) * 2;
        return __uint_as_float((unsigned(p[0]) | (unsigned(p[1]) << 8)) << 16);
    }
    if constexpr (Type == 8) {
        const auto p = row + size_t(k / 32) * 34;
        return half_at(p) * float(reinterpret_cast<const signed char *>(p + 2)[k % 32]);
    }
    if constexpr (Type == 12 || Type == 13) {
        const auto p = row + size_t(k / 256) * (Type == 12 ? 144 : 176);
        const int  j = k % 256, g = j / 32;
        const auto qs = p + (Type == 12 ? 16 : 48);
        int        q  = (qs[(j / 64) * 32 + j % 32] >> ((g & 1) * 4)) & 15;
        if constexpr (Type == 13) {
            q |= ((p[16 + j % 32] >> g) & 1) << 4;
        }
        return (half_at(p) * float(scale_min(p + 4, g, false))) * float(q) -
               half_at(p + 2) * float(scale_min(p + 4, g, true));
    }
    if constexpr (Type == 14) {
        const auto p = row + size_t(k / 256) * 210;
        const int  j = k % 256, h = j / 128, part = (j % 128) / 32, lane = j % 32;
        const int  lo = (p[h * 64 + (part & 1) * 32 + lane] >> (part >= 2 ? 4 : 0)) & 15;
        const int  hi = (p[128 + h * 32 + lane] >> (part * 2)) & 3;
        const int  s  = reinterpret_cast<const signed char *>(p + 192)[j / 16];
        return (half_at(p + 208) * float(s)) * float((lo | (hi << 4)) - 32);
    }
    return 0;
}

template <int Type> __global__ void embedding_kernel(Matrix w, size_t pitch, int token, float * out) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < w.cols) {
        out[k] = weight_at<Type>(static_cast<const unsigned char *>(w.data) + size_t(token) * pitch, k);
    }
}

template <int Type>
__global__ __launch_bounds__(128) void matvec_kernel(Matrix        w,
                                                     size_t        pitch,
                                                     const float * x,
                                                     float *       y,
                                                     const int *   selected,
                                                     bool          separate) {
    const int lane = threadIdx.x % 32;
    const int row  = blockIdx.x * 4 + threadIdx.x / 32;
    const int slot = blockIdx.y;
    if (row >= w.rows) {
        return;
    }
    const int expert = selected ? selected[slot] : 0;
    // Invalid device IDs cannot be checked on the host without synchronizing.
    if (expert < 0 || expert >= w.experts) {
        if (!lane) {
            y[size_t(slot) * w.rows + row] = NAN;
        }
        return;
    }
    const auto p = static_cast<const unsigned char *>(w.data) + size_t(expert) * w.expert_stride + size_t(row) * pitch;
    if (separate) {
        x += size_t(slot) * w.cols;
    }
    float acc = 0;
    for (int k = lane; k < w.cols; k += 32) {
        acc = fmaf(weight_at<Type>(p, k), x[k], acc);
    }
    for (int delta = 16; delta; delta /= 2) {
        acc += __shfl_down(acc, delta, 32);
    }
    if (!lane) {
        y[size_t(slot) * w.rows + row] = acc;
    }
}

template <class F> void dispatch(int type, F f) {
    switch (type) {
        case 0:
            f(std::integral_constant<int, 0>{});
            break;
        case 1:
            f(std::integral_constant<int, 1>{});
            break;
        case 30:
            f(std::integral_constant<int, 30>{});
            break;
        case 8:
            f(std::integral_constant<int, 8>{});
            break;
        case 12:
            f(std::integral_constant<int, 12>{});
            break;
        case 13:
            f(std::integral_constant<int, 13>{});
            break;
        case 14:
            f(std::integral_constant<int, 14>{});
            break;
        default:
            throw std::invalid_argument("unsupported GGUF matrix type");
    }
}

__global__ void rms_kernel(const float * x, const float * weight, float * out, int n, float epsilon) {
    __shared__ float sums[512];
    float            sum = 0;
    for (int i = threadIdx.x; i < n; i += 512) {
        sum = fmaf(x[i], x[i], sum);
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned step = 256; step; step /= 2) {
        if (threadIdx.x < step) {
            sums[threadIdx.x] += sums[threadIdx.x + step];
        }
        __syncthreads();
    }
    const float inv = rsqrtf(sums[0] / float(n) + epsilon);
    for (int i = threadIdx.x; i < n; i += 512) {
        out[i] = x[i] * inv * weight[i];
    }
}

__global__ void add_kernel(float * r, const float * u, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        r[i] += u[i];
    }
}

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void silu_kernel(const float * gate, const float * up, float * out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
    }
}

// Router vectors are small. A serial GPU selection is deterministic, has no
// scratch allocation or host round trip, and handles arbitrary expert counts.
__global__ void route_kernel(const float * logits, int * selected, float * weights, int experts, int topk) {
    for (int k = 0; k < topk; ++k) {
        int best = -1;
        for (int e = 0; e < experts; ++e) {
            bool used = false;
            for (int j = 0; j < k; ++j) {
                used |= selected[j] == e;
            }
            if (!used && (best < 0 || logits[e] > logits[best])) {
                best = e;
            }
        }
        selected[k] = best;
    }
    // Renormalized full-softmax probabilities equal this selected softmax;
    // subtracting the maximum avoids underflow from unselected probabilities.
    const float maximum = logits[selected[0]];
    float       total   = 0;
    for (int k = 0; k < topk; ++k) {
        const float v = logits[selected[k]];
        weights[k]    = isinf(maximum) ? float(v == maximum) : expf(v - maximum);
        total += weights[k];
    }
    for (int k = 0; k < topk; ++k) {
        weights[k] /= total;
    }
}

__global__ void  combine_kernel(float *       residual,
                                const float * outputs,
                                const float * weights,
                                const float * shared,
                                const float * gate,
                                int           dim,
                                int           topk) {
// Preserve the reference's separately rounded weighted products and additions.
#pragma clang fp contract(off)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) {
        return;
    }
    float sum = 0;
    for (int k = 0; k < topk; ++k) {
        const float weighted = weights[k] * outputs[size_t(k) * dim + i];
        sum += weighted;
    }
    if (shared) {
        const float weighted_shared = sigmoid(gate[0]) * shared[i];
        sum += weighted_shared;
    }
    residual[i] += sum;
}

__global__ void  combine_hip_kernel(float *       residual,
                                    const float * outputs,
                                    const float * weights,
                                    const float * shared,
                                    const float * gate,
                                    int           dim,
                                    int           topk) {
#pragma clang fp contract(off)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) {
        return;
    }
    // HIP fuses the expert reduction, then separately rounds the shared merge.
    float sum = outputs[i] * weights[0];
    for (int k = 1; k < topk; ++k) {
        sum = fmaf(outputs[size_t(k) * dim + i], weights[k], sum);
    }
    if (shared) {
        const float shared_term = shared[i] * sigmoid(gate[0]);
        sum += shared_term;
    }
    residual[i] += sum;
}
}  // namespace

void embedding(Matrix w, int token, float * out, hipStream_t stream) {
    const size_t pitch = validate(w);
    if (!out || token < 0 || token >= w.rows) {
        throw std::invalid_argument("invalid embedding arguments");
    }
    dispatch(w.type, [&](auto t) {
        embedding_kernel<decltype(t)::value><<<(w.cols + 255) / 256, 256, 0, stream>>>(w, pitch, token, out);
    });
    checked();
}

void matvec(Matrix w, const float * x, float * y, hipStream_t stream) {
    const size_t pitch = validate(w);
    if (!x || !y) {
        throw std::invalid_argument("null matvec vector");
    }
    dispatch(w.type, [&](auto t) {
        matvec_kernel<decltype(t)::value><<<(w.rows + 3) / 4, 128, 0, stream>>>(w, pitch, x, y, nullptr, false);
    });
    checked();
}

void expert_matvec(Matrix        w,
                   const float * x,
                   float *       y,
                   const int *   selected,
                   int           count,
                   bool          separate,
                   hipStream_t   stream) {
    const size_t pitch = validate(w);
    if (!x || !y || !selected || count <= 0 || count > w.experts || w.expert_stride < pitch * size_t(w.rows)) {
        throw std::invalid_argument("invalid expert matvec arguments/stride");
    }
    dispatch(w.type, [&](auto t) {
        matvec_kernel<decltype(t)::value>
            <<<dim3((w.rows + 3) / 4, count), 128, 0, stream>>>(w, pitch, x, y, selected, separate);
    });
    checked();
}

void rms_norm(const float * x, const float * weight, float * out, int n, float epsilon, hipStream_t stream) {
    vector_args(n, x, out);
    if ((n && !weight) || !std::isfinite(epsilon) || epsilon < 0) {
        throw std::invalid_argument("invalid RMS arguments");
    }
    if (!n) {
        return;
    }
    rms_kernel<<<1, 512, 0, stream>>>(x, weight, out, n, epsilon);
    checked();
}

void residual_add(float * residual, const float * update, int n, hipStream_t stream) {
    vector_args(n, residual, update);
    if (!n) {
        return;
    }
    add_kernel<<<(n + 255) / 256, 256, 0, stream>>>(residual, update, n);
    checked();
}

void silu_product(const float * gate, const float * up, float * out, int n, hipStream_t stream) {
    vector_args(n, gate, up);
    vector_args(n, gate, out);
    if (!n) {
        return;
    }
    silu_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out, n);
    checked();
}

void route_topk(const float * logits, int * selected, float * weights, int experts, int topk, hipStream_t stream) {
    if (!logits || !selected || !weights || experts <= 0 || topk <= 0 || topk > experts) {
        throw std::invalid_argument("invalid routing arguments");
    }
    route_kernel<<<1, 1, 0, stream>>>(logits, selected, weights, experts, topk);
    checked();
}

void combine_experts(float *       residual,
                     const float * outputs,
                     const float * weights,
                     const float * shared,
                     const float * gate,
                     int           dim,
                     int           topk,
                     hipStream_t   stream) {
    vector_args(dim, residual, outputs);
    if (topk <= 0 || !weights || bool(shared) != bool(gate)) {
        throw std::invalid_argument("invalid expert combination arguments");
    }
    if (!dim) {
        return;
    }
    combine_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(residual, outputs, weights, shared, gate, dim, topk);
    checked();
}

void combine_experts_hip(float *       residual,
                         const float * outputs,
                         const float * weights,
                         const float * shared,
                         const float * gate,
                         int           dim,
                         int           topk,
                         hipStream_t   stream) {
    vector_args(dim, residual, outputs);
    if (topk <= 0 || !weights || bool(shared) != bool(gate)) {
        throw std::invalid_argument("invalid HIP expert combination arguments");
    }
    if (!dim) {
        return;
    }
    combine_hip_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(residual, outputs, weights, shared, gate, dim, topk);
    checked();
}
}  // namespace gungnir
