#pragma once
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>

// Two-stage GPU vocabulary argmax selection (replaces serial single-CTA scan).
namespace gung88 {
constexpr int vocabulary = 248320;
constexpr int blocks     = (vocabulary + 255) / 256;

struct Scratch {
    float values[blocks];
    int   ids[blocks];
};

__device__ inline bool better(float value, int id, float best, int best_id) {
    return value > best || (value == best && id < best_id);
}

template <bool Final>
__global__ void selection(const float * input, const int * input_ids, int n, float * values, int * ids) {
    __shared__ float local_values[256];
    __shared__ int   local_ids[256];
    const int        t    = threadIdx.x;
    float            best = -INFINITY;
    int              id   = INT_MAX;
    for (int i = (Final ? 0 : int(blockIdx.x) * 256) + t; i < n; i += (Final ? 256 : vocabulary)) {
        const int token = Final ? input_ids[i] : i;
        if (better(input[i], token, best, id)) {
            best = input[i];
            id   = token;
        }
    }
    local_values[t] = best;
    local_ids[t]    = id;
    __syncthreads();
    for (int delta = 128; delta; delta /= 2) {
        if (t < delta && better(local_values[t + delta], local_ids[t + delta], local_values[t], local_ids[t])) {
            local_values[t] = local_values[t + delta];
            local_ids[t]    = local_ids[t + delta];
        }
        __syncthreads();
    }
    if (!t) {
        if constexpr (!Final) {
            values[blockIdx.x] = local_values[0];
        }
        ids[blockIdx.x] = local_ids[0];
    }
}

inline void select(const float * input, int n, int * output, Scratch * scratch, hipStream_t stream) {
    const int count = (n + 255) / 256;
    selection<false><<<count, 256, 0, stream>>>(input, nullptr, n, scratch->values, scratch->ids);
    selection<true><<<1, 256, 0, stream>>>(scratch->values, scratch->ids, count, nullptr, output);
}
}  // namespace gung88
