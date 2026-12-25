#pragma once
#include "backend.hpp"

namespace gungnir {
// Bounded ordered D128 path. All row-major inputs use the retained projection
// layout: Q[key_heads,128], K[key_heads,128], V[value_heads,128].
// State [value_head,value_dim,key_dim]; history [channel,conv_width-1].
// Workspace covers every span up to rows, including short raw gate inputs.
// Buffers must be disjoint; history/state describe exactly the prefix at base.
// base/capacity validate bounds only: caller owns prefix/reset bookkeeping.
// For spans above 64 rows the WMMA scan starts a new 16-row tile at
// each call. Split on a tile boundary to preserve the contiguous solve;
// a partial tile commits its state before the next call. Spans of 64
// rows or fewer use a different recurrence.
size_t prefill_gdn_workspace_floats(GDNConfig c, int rows);
void   prefill_gdn_ordered(GDNConfig     c,
                           const float * qkv,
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
                           float         epsilon      = 1.e-6f,
                           hipStream_t   stream       = nullptr,
                           uint16_t *    out_bf16     = nullptr,
                           bool          sigmoid_gate = false,
                           bool          pack_bf16    = false);  // [value_heads*4][rows][32], rows > 64
}  // namespace gungnir
