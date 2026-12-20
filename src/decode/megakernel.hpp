#pragma once
#include "backend.hpp"

namespace gungnir {
enum MKMatrixRole {
    Qkv,
    GateZ,
    Alpha,
    Beta,
    SOut,
    Q,
    K,
    V,
    O,
    Router,
    ExpertGate,
    ExpertUp,
    ExpertDown,
    SharedGate,
    SharedUp,
    SharedDown,
    SharedRouter,
    MKMatrixCount
};

enum MKVectorRole {
    AttnNorm,
    PostNorm,
    ConvWeight,
    Dt,
    Decay,
    SsmNorm,
    QueryNorm,
    KeyNorm,
    ConvHistory,
    Recurrent,
    KeyCache,
    ValueCache,
    MKVectorCount
};
class MKHandle;

struct MKResources {
    int    blocks, threads, blocks_per_cu, compute_units, registers;
    size_t shared_bytes, local_bytes;
};

MKHandle *  mk_create(int capacity);
void        mk_set_layer(MKHandle *, int layer, bool attention);
void        mk_set_matrix(MKHandle *, int layer, int role, Matrix);
void        mk_set_vector(MKHandle *, int layer, int role, void *);
void        mk_finalize(MKHandle *, Matrix embedding, Matrix head, const float * outputnorm);
// Opt-in Q8_0 KV cache (272 bytes/token/head vs 512 bytes FP16).
void        mk_set_kv_q8(MKHandle *, bool enabled);
// Asynchronous. One default-stream launch unless the opt-in stock segmented
// route is configured, which uses its handle-owned stream. Serialize handle calls.
void        mk_step(MKHandle *, int token, int position, float * device_logits, int * optional_device_argmax = nullptr);
MKResources mk_resources(const MKHandle *);
// Copy the latest step's post-output-norm hidden state to a device buffer.
// Call after mk_step on the same default stream, before starting another step.
void        mk_copy_hidden(MKHandle *, float * device_output);

// Profile rows: layers 0..39, embedding/setup 40, output/head/argmax 41.
// Layout [block][row][phase], raw wall_clock64 ticks; no frequency assumption.
enum MKPhase {
    MKQuant,
    MKInputQKV,
    MKInputQ,
    MKInputK,
    MKInputV,
    MKGateZ,
    MKAlpha,
    MKBeta,
    MKMixerOut,
    MKSharedGU,
    MKSharedDown,
    MKHead,
    MKExpertGate,
    MKExpertUp,
    MKActivation,
    MKExpertDown,
    MKAttention,
    MKGDN,
    MKNorm,
    MKRouter,
    MKCombine,
    MKOther,
    MKAttentionQK,
    MKAttentionSoftmax,
    MKAttentionPV,
    MKWorkPhaseCount,
    MKBarrier    = MKWorkPhaseCount,  // Cooperative initialization only.
    MKPhaseCount = 2 * MKWorkPhaseCount + 1
};

// Following-barrier slots are MKBarrier + 1 + work phase. Shared barriers
// belong to the last marked phase; group preceding independent projections
// when interpreting their synchronization cost.
const char *  mk_profile_phase_name(int phase);
constexpr int MKProfileRows = 42;
void          mk_profile_enable(MKHandle *, bool enabled);
MKResources   mk_profile_resources(MKHandle *);
void          mk_profile_read(MKHandle *, unsigned long long * host_ticks, size_t count);
float         mk_step_timed(MKHandle *, int token, int position, float * logits, int * argmax);
void          mk_destroy(MKHandle *);
}  // namespace gungnir
