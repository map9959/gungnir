#pragma once

#include "m4_quant.hpp"

#include <stdexcept>

// CTA-staged routed expert-down projection (Q5_K/Q6_K, K512/N2048/E256).
// Each CTA gathers one union entry's consumers into LDS, then walks 64 rows.
namespace gungnir::m4 {
namespace staged_expert {
inline constexpr int    Threads = 128, Cols = 512, Rows = 2048, StripeRows = 64, MaxEntries = 32;
inline constexpr int    WordsPerToken = Cols / sizeof(unsigned), GroupsPerToken = Cols / 32;
inline constexpr size_t PayloadBytes = 4 * Cols + 4 * GroupsPerToken * sizeof(float);
static_assert(sizeof(unsigned) == 4 && PayloadBytes == 2304 && Rows / StripeRows == 32);

template <int Type, bool Count>
__global__ __launch_bounds__(Threads) void down_kernel(Matrix               w,
                                                       const int8_t *       q,
                                                       const float *        scale,
                                                       float *              out,
                                                       const Control *      c,
                                                       const ExpertUnion *  map,
                                                       unsigned long long * counter) {
    w.cols           = Cols;
    w.rows           = Rows;
    const int tokens = device::ready(c);
    if (!tokens || map->error || map->count < 1 || map->count > MaxEntries || blockIdx.y >= unsigned(map->count)) {
        return;
    }
    __shared__ UnionEntry entry;
    __shared__ unsigned   words[4 * WordsPerToken];
    __shared__ float      scales[4 * GroupsPerToken];
    if (!threadIdx.x) {
        entry = map->entries[blockIdx.y];
    }
    __syncthreads();
    if (entry.id < 0 || entry.id >= w.experts || !entry.token_mask || (entry.token_mask >> tokens)) {
        return;
    }
    for (int t = 0; t < tokens; ++t) {
        if ((entry.token_mask & (1u << t)) && (entry.slot[t] < 0 || entry.slot[t] >= 8)) {
            return;
        }
    }
    for (int i = threadIdx.x; i < tokens * WordsPerToken; i += Threads) {
        const int t = i / WordsPerToken, word = i % WordsPerToken;
        if (entry.token_mask & (1u << t)) {
            const size_t source = size_t(t * 8 + entry.slot[t]) * Cols + word * sizeof(unsigned);
            words[i]            = *reinterpret_cast<const unsigned *>(q + source);
        }
    }
    for (int i = threadIdx.x; i < tokens * GroupsPerToken; i += Threads) {
        const int t = i / GroupsPerToken, group = i % GroupsPerToken;
        if (entry.token_mask & (1u << t)) {
            scales[i] = scale[size_t(t * 8 + entry.slot[t]) * GroupsPerToken + group];
        }
    }
    __syncthreads();
    const auto * staged = reinterpret_cast<const int8_t *>(words);
    const int    row0   = int(blockIdx.x) * StripeRows;
    for (int row = row0 + int(threadIdx.x / 32); row < row0 + StripeRows; row += Threads / 32) {
        device::union_row_task<Type, Count>(w, staged, scales, out, tokens, &entry, false, row, counter);
    }
}

template <int Type>
inline void launch(Matrix               w,
                   const int8_t *       q,
                   const float *        scale,
                   float *              out,
                   const Control *      c,
                   const ExpertUnion *  map,
                   unsigned long long * counter,
                   hipStream_t          stream) {
    const dim3 grid(Rows / StripeRows, MaxEntries);
    if (counter) {
        down_kernel<Type, true><<<grid, Threads, 0, stream>>>(w, q, scale, out, c, map, counter);
    } else {
        down_kernel<Type, false><<<grid, Threads, 0, stream>>>(w, q, scale, out, c, map, nullptr);
    }
}
}  // namespace staged_expert

inline void project_staged_down(Matrix               w,
                                const int8_t *       q,
                                const float *        scale,
                                float *              out,
                                const Control *      c,
                                const ExpertUnion *  map           = nullptr,
                                bool                 separate      = false,
                                unsigned long long * logical_bytes = nullptr,
                                hipStream_t          stream        = nullptr) {
    w = detail::validate_project(w, q, scale, out, c, map, separate);
    if (!map || !separate || w.cols != staged_expert::Cols || w.rows != staged_expert::Rows || w.experts != 256 ||
        (w.type != 13 && w.type != 14)) {
        throw std::invalid_argument("unsupported staged M4 expert-down geometry");
    }
    if (w.type == 13) {
        staged_expert::launch<13>(w, q, scale, out, c, map, logical_bytes, stream);
    } else {
        staged_expert::launch<14>(w, q, scale, out, c, map, logical_bytes, stream);
    }
    const auto error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(error));
    }
}
}  // namespace gungnir::m4
