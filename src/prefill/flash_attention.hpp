#pragma once
#include <hip/hip_runtime.h>
#include <stddef.h>
// Asynchronous C ABI; scratch = rows*4608 floats. Buffers must not alias.
extern "C" hipError_t gungnir_flash_attention(const float * qgate,
                                              const float * key,
                                              const float * value,
                                              const float * query_norm,
                                              const float * key_norm,
                                              int           rows,
                                              int           base,
                                              int           capacity,
                                              int           query_heads,
                                              int           kv_heads,
                                              int           head_dim,
                                              int           rope_dim,
                                              float         rope_base,
                                              void *        key_cache,
                                              void *        value_cache,
                                              float *       out,
                                              float *       normalized,
                                              size_t        normalized_floats,
                                              float         epsilon,
                                              hipStream_t   stream);
