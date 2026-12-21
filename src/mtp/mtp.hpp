#pragma once
#include "backend.hpp"

namespace gungnir {
// Single Qwen3.6 NextN block. All weight pointers are borrowed, never copied.
enum MTPMatrixRole {
    MTPEH,
    MTPQ,
    MTPK,
    MTPV,
    MTPO,
    MTPRouter,
    MTPExpertGate,
    MTPExpertUp,
    MTPExpertDown,
    MTPSharedGate,
    MTPSharedUp,
    MTPSharedDown,
    MTPSharedRouter,
    MTPMatrixCount
};

enum MTPVectorRole {
    MTPENorm,
    MTPHNorm,
    MTPAttnNorm,
    MTPPostNorm,
    MTPQueryNorm,
    MTPKeyNorm,
    MTPHeadNorm,
    MTPVectorCount
};
class MTPHandle;
MTPHandle * mtp_create(int capacity);
MTPHandle * mtp_create_slots(int capacity, int slots);
// Serial use: select an independent KV history, sharing workspace and stats storage.
void        mtp_select_slot(MTPHandle *, int slot);
void        mtp_set_matrix(MTPHandle *, int role, Matrix);
void        mtp_set_vector(MTPHandle *, int role, const float *);
void        mtp_finalize(MTPHandle *, Matrix embedding, Matrix head, const float * fallback_head_norm);
// Inputs/outputs are device pointers. Input hidden is POST output norm, as is
// returned hidden. Calls must be serialized. Default-stream input/output fences
// bridge the handle's own stream. Other producer/consumer streams must fence it.
// Positions are contiguous from the reset origin. Rewind retains [origin,position);
// future KV is overwritten before use. Reset drops all history without clearing
// unused cache bytes. capacity counts stored pairs, independently of the origin.
// logits=null skips only the vocabulary head (catch-up); argmax then must be null.
void        mtp_step(MTPHandle *,
                     int           token,
                     int           position,
                     const float * hidden,
                     float *       output_hidden,
                     float *       logits,
                     int *         argmax = nullptr);
// Allows actual autoregressive passes without downloading the previous argmax.
// The device token must be in vocabulary range (caller precondition).
void        mtp_step_device(MTPHandle *,
                            const int *   token,
                            int           position,
                            const float * hidden,
                            float *       output_hidden,
                            float *       logits,
                            int *         argmax = nullptr);
void        mtp_rewind(MTPHandle *, int position);
// Empty the history and set its first absolute RoPE position (usually 1).
void        mtp_reset(MTPHandle *, int first_position = 0);
void        mtp_sync(MTPHandle *);
void        mtp_destroy(MTPHandle *);
// Native BF16 weights, FP32 activations/FMA, pinned HIP MMVF reduction order.
void        mtp_matvec_bf16(Matrix, const float *, float *, hipStream_t = nullptr);

enum MTPHeadMode { MTPHeadNone = 0, MTPHeadLast = 1, MTPHeadAll = 2 };

// Ready, teacher-forced rows, NOT dependent draft iterations. All major weight
// projections reuse weights across rows; attention appends causally. Inputs are
// snapshotted before outputs, so hidden input/output and token/argmax may alias.
// Output hidden [rows,2048]; LAST logits [vocab], argmax [1]; ALL logits
// [rows,vocab], argmax [rows]. NONE requires null logits/argmax. Distinct output
// arrays must not overlap. rows=1..4; base_position must equal the next position.
void mtp_batch_device(MTPHandle *,
                      const int *   tokens,
                      int           base_position,
                      const float * hidden,
                      int           rows,
                      float *       output_hidden,
                      float *       logits,
                      int *         argmax,
                      MTPHeadMode);
// Opt-in fast decode path for Engine: fuses Q/K norm+RoPE+KV into 1 kernel at all positions,
// skips 248K logit expansion when using a draft vocab shortlist, and captures mtp_step_device in a HIP Graph.
void mtp_set_fast_mode(MTPHandle *, bool enabled);

// Cache-only batched startup prefill for MTP: computes only eh_proj -> K, V -> KeyNorm + RoPE -> KV cache,
// skipping Q, attention, O, router, MoE, and head. Advances MTP position by `rows` (1..capacity).
void mtp_prefill_kv_cache(MTPHandle *, const int * tokens, int base_position, const float * hidden, int rows);

void mtp_matvec_bf16_batch(Matrix, const float *, float *, int rows, hipStream_t = nullptr);

struct MTPBatchResources {
    int    max_rows, bf16_threads, registers;
    size_t shared_bytes, local_bytes, scratch_bytes;
};

MTPBatchResources mtp_batch_resources();

// Logical native projection bytes, NOT measured DRAM traffic. Norms, KV,
// activations and launch overhead are excluded; embedding row bytes are separate.
// Every executed traversal is logged, including rejected drafts and replay.
struct MTPStats {
    uint64_t index;
    int32_t  rows, heads, head_mode, position, union_count, reserved;
    uint64_t dense_bytes, expert_bytes, head_bytes, embedding_bytes, logical_major_projection_bytes;
};

// Count is host-only, without synchronization. Read synchronizes the predictor
// and copies its device union log; call outside the measured generation window.
// Storage is preallocated for 4*capacity traversals. Overflow rejects a call
// before any GPU work. Reset clears the log; rewind leaves it intact.
size_t mtp_stats_count(const MTPHandle *);
void   mtp_stats_read(MTPHandle *, MTPStats * host_records, size_t capacity);
// Optional draft-only shortlist. limit=0 restores exact full-head behavior.
// Controls are HOST IDs; deduplicated/sorted, with IDs below limit removed.
// Configure after finalize and before traversals (or after reset). This call
// synchronizes and allocates/copies compressed rows: charge setup separately.
// The global head remains borrowed and must outlive the handle; only copied
// control rows and compact scratch are owned. No FP16 expansion is performed.
// All public logits remain full vocabulary; excluded rows are -inf.
void   mtp_configure_draft_vocab(MTPHandle *, int limit, const int * controls, int count);
}  // namespace gungnir

extern "C" {
const char * g_mtp_last_error();
int          g_mtp_create(int capacity, void **);
int          g_mtp_matrix(void *, int, gungnir::Matrix);
int          g_mtp_vector(void *, int, const float *);
int          g_mtp_finalize(void *, gungnir::Matrix, gungnir::Matrix, const float *);
int          g_mtp_step(void *, int, int, const float *, float *, float *, int *);
int          g_mtp_step_device(void *, const int *, int, const float *, float *, float *, int *);
int          g_mtp_rewind(void *, int);
int          g_mtp_reset(void *);
int          g_mtp_reset_at(void *, int first_position);
int          g_mtp_sync(void *);
int          g_mtp_destroy(void *);
int          g_mtp_batch_device(void *, const int *, int, const float *, int, float *, float *, int *, int head_mode);
// counts[3]: max_rows, BF16 threads, registers; sizes[3]: LDS, private, scratch bytes.
int          g_mtp_batch_resources(int * counts, size_t * sizes);
int          g_mtp_stats_count(void *, size_t * count);
int          g_mtp_stats_read(void *, gungnir::MTPStats * host_records, size_t capacity);
int          g_mtp_configure_draft_vocab(void *, int limit, const int * host_controls, int count);
}
