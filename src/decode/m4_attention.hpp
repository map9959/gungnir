#pragma once
#include "backend.hpp"

namespace gungnir::m4 {
// Scratch: rows * 4608 floats; workspace retains the original attention size.
void attention_batch(const float * qgate,
                     const float * key,
                     const float * value,
                     const float * query_norm,
                     const float * key_norm,
                     int           rows,
                     int           base,
                     int           capacity,
                     void *        key_cache,
                     void *        value_cache,
                     float *       out,
                     float *       workspace,
                     float *       normalized,
                     float         epsilon = 1.e-6f,
                     hipStream_t   stream  = nullptr);

// High-throughput Batched Split-KV GQA Online-Softmax Attention (rows = 1..4).
// Reads K and V from DRAM ONCE across all rows x 8 GQA query heads (up to 32x reuse!).
// Uses 3 launches total regardless of rows, with zero scores matrix round-trip.
void attention_batch_splitkv(const float * qgate,
                             const float * key,
                             const float * value,
                             const float * query_norm,
                             const float * key_norm,
                             int           rows,
                             int           base,
                             int           capacity,
                             void *        key_cache,
                             void *        value_cache,
                             float *       out,
                             float *       workspace,
                             float *       normalized,
                             float         epsilon = 1.e-6f,
                             hipStream_t   stream  = nullptr);

// Optional host-side table copied into graph kernel arguments. Each row
// then uses its own d_base position, cache pair and 20*16*258 partials.
struct AttentionCaches {
    void * key[16];
    void * value[16];
};

// Graph-capture-safe variant: reads `base` from device pointer `d_base` with fixed split count (20x2 = 40 CTAs),
// optionally writes Q8_0 KV cache (kv_q8=true), and optionally fuses Q8_1 quantization directly into q_out/scale_out!
void attention_batch_splitkv_dev(const float *           qgate,
                                 const float *           key,
                                 const float *           value,
                                 const float *           query_norm,
                                 const float *           key_norm,
                                 int                     rows,
                                 const int *             d_base,
                                 int                     capacity,
                                 void *                  key_cache,
                                 void *                  value_cache,
                                 float *                 out,
                                 int8_t *                out_q8,
                                 float *                 out_scale,
                                 float *                 out_sum,
                                 float *                 workspace,
                                 float *                 normalized,
                                 bool                    kv_q8   = false,
                                 float                   epsilon = 1.e-6f,
                                 hipStream_t             stream  = nullptr,
                                 const AttentionCaches * caches  = nullptr);
}  // namespace gungnir::m4
