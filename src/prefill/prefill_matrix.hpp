#pragma once
#include "backend.hpp"

namespace gungnir::matrix_prefill {
constexpr int MaxRows = 512;

// Stable original row*8+slot indices; no row bit masks. Canonical top-k must
// contain distinct expert IDs in [0,256) within each row.
struct Routing {
    int count[256];
    int consumer[256][MaxRows];
};

struct Resources {
    int    threads, registers, active_blocks;
    size_t shared_bytes, local_bytes;
};

void      compact(const int * ids, int rows, Routing *, hipStream_t = nullptr);
// Explicit experimental BF16 arithmetic: round canonical dequantized weights
// and Q8 activation*scale to BF16 RNE; accumulate WMMA products in FP32.
// Compressed weights are staged once per (16 output, tile consumers, K block)
// CTA, then expanded only in LDS. No whole-model expanded-weight allocation.
// tile_consumers is 32 or 64. logical_bytes counts staged compressed bytes,
// INCLUDING reloads for additional consumer tiles; it is not DRAM traffic.
void      project_bf16(Matrix,
                       const int8_t *,
                       const float *,
                       float *,
                       int rows,
                       const Routing *                     = nullptr,
                       bool                 separate       = false,
                       int                  tile_consumers = 32,
                       unsigned long long * logical_bytes  = nullptr,
                       hipStream_t                         = nullptr);
Resources resources(int type, int tile_consumers);
}  // namespace gungnir::matrix_prefill
