#include "backend.hpp"

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace gungnir {
namespace {
// Independently implemented arithmetic/ordering from llama.cpp commit
// 4e0d9177597bb47e2dae3bd7b00835f0a1f3b35a: mmvf.cu, common.cuh,
// softmax.cu, argsort.cu and reduce_rows.cuh. Targets the default wave32
// gfx1151 geometry, without depending on ggml or its graph/runtime libraries.
void checked() {
    const auto error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(std::string("HIP F32 kernel: ") + hipGetErrorString(error));
    }
}

template <bool Max = false> __device__ float wave_reduce(float value) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        const float other = __shfl_xor(value, offset, 32);
        if constexpr (Max) {
            value = fmaxf(value, other);
        } else {
            value += other;
        }
    }
    return value;
}

template <bool Max = false> __device__ float block_reduce(float value, float * scratch) {
    value = wave_reduce<Max>(value);
    if (blockDim.x > 32) {
        const int lane = threadIdx.x % 32;
        if (!lane) {
            scratch[threadIdx.x / 32] = value;
        }
        __syncthreads();
        value = lane < int(blockDim.x / 32) ? scratch[lane] : (Max ? -INFINITY : 0.0f);
        value = wave_reduce<Max>(value);
    }
    return value;
}

__global__ void mmvf(const float * matrix, const float * x, float * y, int cols) {
    __shared__ float scratch[32];
    const size_t     row = size_t(blockIdx.x) * cols;
    float            sum = 0.0f;
    // Each lane owns adjacent pairs at 2*(tid + iteration*block_size).
    // Explicit FMAs preserve ggml_cuda_mad's default HIP contraction.
    for (int64_t pair = threadIdx.x; pair < cols / 2; pair += blockDim.x) {
        const size_t col = size_t(2 * pair);
        sum              = fmaf(matrix[row + col], x[col], sum);
        sum              = fmaf(matrix[row + col + 1], x[col + 1], sum);
    }
    sum = block_reduce(sum, scratch);
    if (!threadIdx.x) {
        y[blockIdx.x] = sum;
    }
}

__global__ void softmax_select(const float * logits, int * selected, float * weights, int n, int k, int padded) {
    __shared__ float scratch[32];
    __shared__ float probabilities[1024];
    __shared__ int   order[1024];
    const int        t           = threadIdx.x;
    const float      value       = t < n ? logits[t] : -INFINITY;
    const float      maximum     = block_reduce<true>(value, scratch);
    const float      exponential = t < n ? expf(value - maximum) : 0.0f;
    __syncthreads();
    const float sum  = block_reduce(exponential, scratch);
    // Preserve the full-softmax reciprocal and multiply, including rounding
    // before sorting (sorting logits instead changes ties after rounding).
    probabilities[t] = exponential * (1.0f / sum);
    order[t]         = t;
    __syncthreads();
    // Strict comparisons reproduce the reference bitonic network's ties.
    for (int span = 2; span <= padded; span *= 2) {
        for (int distance = span / 2; distance; distance /= 2) {
            const int partner = t ^ distance;
            if (t < padded && partner > t) {
                const int  a = order[t], b = order[partner];
                const bool exchange = !(t & span) ? (a >= n || (b < n && probabilities[a] < probabilities[b])) :
                                                    (b >= n || (a < n && probabilities[a] > probabilities[b]));
                if (exchange) {
                    order[t]       = b;
                    order[partner] = a;
                }
            }
            __syncthreads();
        }
    }
    if (t < k) {
        selected[t] = order[t];
        weights[t]  = probabilities[order[t]];
    }
}

__global__ void normalize_selected(float * weights, int k) {
    __shared__ float scratch[32];
    const int        t   = threadIdx.x;
    // sum_rows uses 512 threads for a single row, eight strided accumulators.
    // k <= 1024 means at most two populated accumulators per thread.
    float            sum = 0.0f;
    for (int j = 0; j < 8; ++j) {
        const int i = t + j * 512;
        sum += i < k ? weights[i] : 0.0f;
    }
    sum = block_reduce(sum, scratch);
    __syncthreads();
    for (int i = t; i < k; i += 512) {
        weights[i] = weights[i] / sum;
    }
}

__global__ void fused_router(const float * logits, int * ids, float * weights, int n, int k) {
    const int lane = threadIdx.x;
    float     probabilities[32];
    float     maximum = -INFINITY;
    for (int i = 0; i < 32; ++i) {
        const int expert = lane + 32 * i;
        probabilities[i] = expert < n ? logits[expert] : -INFINITY;
        maximum          = fmaxf(maximum, probabilities[i]);
    }
    maximum   = wave_reduce<true>(maximum);
    float sum = 0;
    for (int i = 0; i < 32; ++i) {
        const float p    = lane + 32 * i < n ? expf(probabilities[i] - maximum) : 0.0f;
        probabilities[i] = p;
        sum += p;
    }
    sum             = wave_reduce(sum);
    const float inv = 1.0f / sum;
    for (int i = 0; i < 32; ++i) {
        probabilities[i] = lane + 32 * i < n ? probabilities[i] * inv : -INFINITY;
    }
    float selected_sum = 0;
    for (int rank = 0; rank < k; ++rank) {
        float best = -INFINITY;
        int   id   = INT_MAX;
        for (int i = 0; i < 32; ++i) {
            const int e = lane + 32 * i;
            if (e < n && (probabilities[i] > best || (probabilities[i] == best && e < id))) {
                best = probabilities[i];
                id   = e;
            }
        }
        for (int mask = 16; mask; mask >>= 1) {
            const float other    = __shfl_xor(best, mask, 32);
            const int   other_id = __shfl_xor(id, mask, 32);
            if (other > best || (other == best && other_id < id)) {
                best = other;
                id   = other_id;
            }
        }
        if (id == INT_MAX) {
            for (int rank_bad = lane; rank_bad < k; rank_bad += 32) {
                ids[rank_bad]     = -1;
                weights[rank_bad] = NAN;
            }
            return;
        }
        if ((id & 31) == lane) {
            selected_sum += best;
            probabilities[id / 32] = -INFINITY;
        }
        if (lane == 0) {
            ids[rank]     = id;
            weights[rank] = best;
        }
    }
    const float denominator = fmaxf(wave_reduce(selected_sum), 6.103515625e-5f);
    const float inverse     = 1.0f / denominator;
    __syncthreads();
    for (int rank = lane; rank < k; rank += 32) {
        weights[rank] *= inverse;
    }
}
}  // namespace

void matvec_f32_hip(Matrix w, const float * x, float * y, hipStream_t stream) {
    if (!w.data || !x || !y || w.cols <= 0 || w.rows <= 0 || w.experts <= 0 || w.cols > INT_MAX - 255 ||
        w.rows > INT_MAX - 255) {
        throw std::invalid_argument("invalid HIP F32 matvec arguments");
    }
    if (w.type != 0 || w.cols % 2) {
        matvec(w, x, y, stream);
        return;
    }
    int     threads    = 32;
    int64_t iterations = (int64_t(w.cols) + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t count = (int64_t(w.cols) + 2 * candidate - 1) / (2 * candidate);
        if (count < iterations) {
            threads    = candidate;
            iterations = count;
        }
    }
    mmvf<<<w.rows, threads, 0, stream>>>(static_cast<const float *>(w.data), x, y, w.cols);
    checked();
}

void route_topk_hip(const float * logits, int * selected, float * weights, int experts, int topk, hipStream_t stream) {
    if (!logits || !selected || !weights || experts <= 0 || experts > 1024 || topk <= 0 || topk > experts) {
        throw std::invalid_argument("invalid HIP routing arguments (1 <= topk <= experts <= 1024)");
    }
    int padded = 1;
    while (padded < experts) {
        padded *= 2;
    }
    const int threads = padded < 32 ? 32 : padded;
    softmax_select<<<1, threads, 0, stream>>>(logits, selected, weights, experts, topk, padded);
    checked();
    normalize_selected<<<1, 512, 0, stream>>>(weights, topk);
    checked();
}

void route_topk_hip_fused(const float * logits, int * ids, float * weights, int n, int k, hipStream_t stream) {
    if (!logits || !ids || !weights || n <= 0 || n > 1024 || k <= 0 || k > n) {
        throw std::invalid_argument("invalid fused HIP routing arguments");
    }
    fused_router<<<1, 32, 0, stream>>>(logits, ids, weights, n, k);
    checked();
}
}  // namespace gungnir
