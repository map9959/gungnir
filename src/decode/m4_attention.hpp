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
}  // namespace gungnir::m4
