#pragma once
#include "backend.hpp"

#include <climits>
#include <cmath>
#include <stdexcept>

// Row-batched MoE top-k router (wave32 per row).
namespace gung95 {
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

template <int Slots = 32> __global__ void router_rows(const float * logits, int * ids, float * weights, int n, int k) {
    logits += size_t(blockIdx.x) * n;
    ids += size_t(blockIdx.x) * k;
    weights += size_t(blockIdx.x) * k;
    const int lane = threadIdx.x;
    float     probabilities[Slots];
    float     maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < Slots; ++i) {
        const int expert = lane + 32 * i;
        probabilities[i] = expert < n ? logits[expert] : -INFINITY;
        maximum          = fmaxf(maximum, probabilities[i]);
    }
    maximum   = wave_reduce<true>(maximum);
    float sum = 0;
#pragma unroll
    for (int i = 0; i < Slots; ++i) {
        const float p    = lane + 32 * i < n ? expf(probabilities[i] - maximum) : 0.0f;
        probabilities[i] = p;
        sum += p;
    }
    sum             = wave_reduce(sum);
    const float inv = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < Slots; ++i) {
        probabilities[i] = lane + 32 * i < n ? probabilities[i] * inv : -INFINITY;
    }
    float selected_sum = 0;
    for (int rank = 0; rank < k; ++rank) {
        float best = -INFINITY;
        int   id   = INT_MAX;
#pragma unroll
        for (int i = 0; i < Slots; ++i) {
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

inline void route(const float * logits, int * ids, float * weights, int rows, hipStream_t stream = nullptr) {
    if (!logits || !ids || !weights || rows < 1 || rows > 16) {
        throw std::invalid_argument("invalid row-router arguments");
    }
    if (rows == 1) {
        gungnir::route_topk_hip_fused(logits, ids, weights, 256, 8, stream);
    } else {
        router_rows<8><<<rows, 32, 0, stream>>>(logits, ids, weights, 256, 8);
        if (hipGetLastError() != hipSuccess) {
            throw std::runtime_error("row-router launch failed");
        }
    }
}
}  // namespace gung95
