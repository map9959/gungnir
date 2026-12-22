#pragma once
#include "megakernel.hpp"

namespace gungnir {
class PrefillHandle;
// Borrows every weight and state pointer. Default stream; caller serializes use.
// Finalized state represents ALL consumed rows, unlike M4's lazy replay anchor.
PrefillHandle * prefill_create(int capacity, int block_rows);
// Configure before finalize only: 0 = retained exact (default), 1 = flash.
void            prefill_set_attention_mode(PrefillHandle *, int mode);
// Configure before finalize only: 0 = retained step (default), 1 = ordered batch.
void            prefill_set_gdn_mode(PrefillHandle *, int mode);
// Opt-in Q8_0 KV cache (272 bytes/token/head vs 512 bytes FP16).
void            prefill_set_kv_q8(PrefillHandle *, bool enabled);
void            prefill_layer(PrefillHandle *, int layer, bool attention);
void            prefill_matrix(PrefillHandle *, int layer, int role, Matrix);
void            prefill_vector(PrefillHandle *, int layer, int role, void *);
void            prefill_finalize(PrefillHandle *, Matrix embedding, Matrix head, const float * norm);
// Return to slot zero. Caller must clear/restore borrowed Model state before resetting.
void            prefill_reset(PrefillHandle *, int next_position);
// Select an existing prefix without clearing state. Caller validates slot < parallel
// and owns positions. Per-layer state is slot-major. Pass position as base to
// the next run; outputs are local to that chunk.
void            prefill_select_slot(PrefillHandle *, int slot, int position);
// Host token IDs are validated before any mutation. hidden is device [rows,2048]
// output-normalized, logits is device [248320] for the LAST row only (optional).
// trace is optional device [40,rows,2048] post-FFN residual for differential tests.
// Synchronous completion; after a GPU failure reset Model and handle before reuse.
void            prefill_run(PrefillHandle *,
                            const int * host_tokens,
                            int         rows,
                            int         base,
                            float *     hidden,
                            float *     logits,
                            float *     trace = nullptr);

struct PrefillSegment {
    int         slot        = 0;
    const int * tokens      = nullptr;
    int         count       = 0;
    int         base        = 0;
    float *     hidden      = nullptr;  // Optional device [count, 2048]
    bool        want_logits = false;
};

// Multi-sequence batched prefill: shares all dense + MoE GEMMs across all segments
// while keeping per-slot GDN and attention histories isolated.
// `logits` must have space for n_finish * vocab floats (in segment order of want_logits).
void prefill_run_multi(PrefillHandle *, const PrefillSegment * segs, int n_segs, float * logits);
void prefill_destroy(PrefillHandle *);

namespace prefill {
// Testable native-compressed multirow projection. ids device [rows,8] for
// routed experts; null for dense. Workspace owned internally by the handle.
struct Routing {
    int count[256];
    int consumer[256][64];  // original row*8+slot, no reordering of summation
};

void compact(const int * ids, int rows, Routing *);
// Diagnostics for valid project() inputs; the production branch uses this rule.
bool dense_q8_uses_wmma(Matrix, int rows, const Routing * = nullptr);

struct DenseQ8Resources {
    int    threads, registers, blocks_per_hip_unit;
    size_t shared_bytes, local_bytes;
};

DenseQ8Resources dense_q8_resources();
void             project(Matrix,
                         const int8_t *,
                         const float *,
                         float *,
                         int rows,
                         const Routing * = nullptr,
                         bool separate   = false);
void             project_f32(Matrix, const float *, float *, int rows);
void             norm_rows(const float *, const float *, float *, int rows);
}  // namespace prefill
}  // namespace gungnir

extern "C" {
const char * g_prefill_last_error();
int          g_prefill_create(int, int, gungnir::PrefillHandle **);
int          g_prefill_set_attention_mode(gungnir::PrefillHandle *, int);
int          g_prefill_set_gdn_mode(gungnir::PrefillHandle *, int);
int          g_prefill_layer(gungnir::PrefillHandle *, int, bool);
int          g_prefill_matrix(gungnir::PrefillHandle *, int, int, gungnir::Matrix);
int          g_prefill_vector(gungnir::PrefillHandle *, int, int, void *);
int          g_prefill_finalize(gungnir::PrefillHandle *, gungnir::Matrix, gungnir::Matrix, const float *);
int          g_prefill_reset(gungnir::PrefillHandle *, int);
int          g_prefill_run(gungnir::PrefillHandle *, const int *, int, int, float *, float *, float *);
int          g_prefill_destroy(gungnir::PrefillHandle *);
}
