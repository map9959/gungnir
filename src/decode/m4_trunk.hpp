#pragma once
#include "megakernel.hpp"

namespace gungnir {
class MK4Handle;
using MK4MatrixRole = MKMatrixRole;
using MK4VectorRole = MKVectorRole;

// Latest successful verify only. Byte fields are logical payloads, NOT measured
// DRAM traffic. Projection bytes exclude embeddings, norm vectors, state and KV.
// prior_replay_rows is accepted_previous; previous_rows is the available old
// speculative prefix. Each dense matrix is counted once, expert slices once per
// actual GPU union ID. Head bytes are zero when neither logits nor argmax is used.
struct MK4Stats {
    int32_t  valid = 0, ready_rows = 0, previous_rows = 0, prior_replay_rows = 0;
    int32_t  base_position = 0, head_projected = 0;
    int32_t  union_counts[40]{};
    uint64_t logical_projection_weight_bytes = 0;
    uint64_t embedding_lookup_bytes          = 0;
    uint64_t journal_payload_bytes           = 0;
    uint64_t recurrent_state_rw_bytes        = 0;
    uint64_t head_projection_bytes           = 0;
    uint64_t layer_projection_weight_bytes[40]{};
};

// Explicit diagnostic snapshot, never populated in the timed verify path.
// Device pointers are borrowed and read-only; contents may change on the next
// verify/reset. bank holds the latest speculative prefix (the next old bank),
// previous_rows its valid row count. base_position is the committed anchor,
// or -1 after reset; origin is the next first anchor position after reset.
struct MK4ReplayView {
    const float * state       = nullptr;
    const float * convhistory = nullptr;
    const float * journal[2]  = { nullptr, nullptr };
    int32_t       bank = 0, previous_rows = 0, base_position = -1, origin = 0;
};

MK4Handle * mk4_create(int capacity);
MK4Handle * mk4_create_slots(int capacity, int verify_slots);
// Select a serial verification history. Independent batch rows always use their own slot array.
void        mk4_select_slot(MK4Handle *, int slot);
void        mk4_set_layer(MK4Handle *, int layer, bool attention);
void        mk4_set_matrix(MK4Handle *, int layer, int role, Matrix);
void        mk4_set_vector(MK4Handle *, int layer, int role, void *);
void        mk4_finalize(MK4Handle *, Matrix embedding, Matrix head, const float * outputnorm);
// Enable single-launch Phase 4 persistent multi-row cooperative megakernel, Retained-PM4 HIP Graph mode,
// and optional Q8_0 KV cache.
void        mk4_set_persistent(MK4Handle *, bool enabled);
void        mk4_set_graph_mode(MK4Handle *, bool enabled);
void        mk4_set_kv_q8(MK4Handle *, bool enabled);
// Invalidates journals/metadata only. Borrowed recurrent/history/KV state is NOT
// cleared: Model.reset() must precede reset(0); valid prefill state may be borrowed.
void        mk4_reset(MK4Handle *, int first_position = 0);
// Default-stream asynchronous. Serialize calls and fence other streams before
// consuming outputs or modifying borrowed weights/state. Tokens are device ints.
// accepted_previous is the GPU controller's replay count, excluding the anchor.
void        mk4_verify(MK4Handle *,
                       const int * tokens,
                       int         rows,
                       int         base_position,
                       int         accepted_previous,
                       float *     logits,
                       int *       argmax,
                       float *     hidden);

struct MK4VerifySlot {
    int slot;
    int row_offset;
    int rows;
    int base;
    int accepted;
};

void     mk4_verify_multi(MK4Handle *,
                          const int *           tokens,
                          const int *           flat_slots,
                          const int *           flat_positions,
                          int                   total_rows,
                          const MK4VerifySlot * spans,
                          int                   n_spans,
                          float *               logits,
                          int *                 argmax,
                          float *               hidden);
// Default-stream decode: one committed token per independent row (1..4).
// Device arrays in row order. Caller supplies distinct allocated slots, each
// with its own initialized state and position in [0, capacity). Keep addresses
// stable for graph reuse; contents may change between calls. Outputs optional.
// Reset replay metadata before switching back to speculative verification.
void     mk4_batch_step(MK4Handle *,
                        const int * tokens,
                        const int * slots,
                        const int * positions,
                        int         rows,
                        float *     logits,
                        int *       argmax,
                        float *     hidden);
void     mk4_sync(MK4Handle *);
// Blocking default-stream readback of the retained GPU maps (31,040 bytes).
// Include this cost in cycle benchmarks when called per cycle. No host routing.
// Throws before a successful verify, after reset, or after a failed verify.
MK4Stats mk4_stats(MK4Handle *);
void     mk4_destroy(MK4Handle *);
}  // namespace gungnir

// out is a HOST pointer; zeroed on error. Returns 0 on success, -1 on error
// (g_m4_trunk_last_error). Layout is fixed-width and shared with Python Stats.
extern "C" int g_m4_trunk_stats(gungnir::MK4Handle *, gungnir::MK4Stats * out);
// ABI1: synchronizes the owning trunk before returning pointer metadata for one
// physical GDN layer (0..39, excluding attention layers). HOST out is cleared on
// error (base_position remains -1). Serialize with verify/reset/destruction;
// complete readbacks before the next traversal. No state/journal mutation.
extern "C" int g_m4_trunk_replay_view_abi();
extern "C" int g_m4_trunk_replay_view(gungnir::MK4Handle *, int layer, gungnir::MK4ReplayView * out);
