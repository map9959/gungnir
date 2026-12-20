#pragma once
#include "backend.hpp"

namespace gungnir {
// Canonical 16 key / 32 value heads, D128, width four. Projected row-major
// layouts and state/history ownership match prefill_gdn.hpp. Fixed chunks of
// 32, 1..512 rows. Caller serializes calls and owns prefix/reset bookkeeping.
enum class GDNChunkMath { FP32 = 0, FP16WMMA = 1 };
size_t prefill_gdn_chunked_workspace_floats(int rows);
void   prefill_gdn_chunked(const float * qkv,
                           const float * z,
                           const float * alpha,
                           const float * beta,
                           const float * conv_weight,
                           const float * dt,
                           const float * decay,
                           const float * norm_weight,
                           float *       history,
                           float *       state,
                           float *       out,
                           float *       workspace,
                           size_t        workspace_floats,
                           int           rows,
                           int           base,
                           int           capacity,
                           GDNChunkMath  math    = GDNChunkMath::FP32,
                           float         epsilon = 1.e-6f,
                           hipStream_t   stream  = nullptr);
}  // namespace gungnir
