#include "m4_attention.hpp"
#include "m4_paired_gu.hpp"
#include "m4_quant.hpp"
#include "m4_replay.hpp"
#include "m4_router.hpp"
#include "m4_trunk.hpp"

#include <hip/hip_fp16.h>

#include <climits>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gungnir {
namespace trunk {
void route_router(const float * logits, int * ids, float * weights, int rows) {
    gung95::route(logits, ids, weights, rows);
}

void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

void require(bool b, const char * s) {
    if (!b) {
        throw std::invalid_argument(s);
    }
}

struct Layer {
    Matrix         m[MKMatrixCount];
    void *         v[MKVectorCount]{};
    bool           set = false, attention = false;
    m4::ReplayView replay;
};

struct Buffers {
    float       attention_normalized[4 * 4608];
    float       x[4 * 2048], norm[4 * 2048], update[4 * 2048], qkv[4 * 8192], z[4 * 4096], alpha[4 * 32], beta[4 * 32];
    float       key[4 * 512], value[4 * 512], mixed[4 * 4096], conv[4 * 8192], raw[4 * 4096];
    float       router[4 * 256], weights[4 * 8], eg[4 * 4096], eu[4 * 4096], ea[4 * 4096], eo[4 * 16384];
    float       sg[4 * 512], su[4 * 512], sa[4 * 512], so[4 * 2048], gate[4];
    int         ids[4 * 8];
    int8_t      quant[4 * 4096];
    float       scale[4 * 128], sum[4 * 128];
    m4::Control control;
    // Retention captures actual GPU routing without extra per-layer launches or
    // host synchronization. stats() performs one readback after the traversal.
    m4::ExpertUnion maps[40];
};

__global__ void setup(m4::Control * c, int rows) {
    c->tokens = rows;
}

__global__ void embed(Matrix w, const int * tokens, float * out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= 2048) {
        return;
    }
    int token = tokens[t];
    if (token < 0 || token >= w.rows) {
        out[t * 2048 + i] = NAN;
        return;
    }
    auto p            = static_cast<const unsigned char *>(w.data) + (size_t(token) * 64 + i / 32) * 34;
    out[t * 2048 + i] = __half2float(__ushort_as_half(unsigned(p[0]) | unsigned(p[1]) << 8)) *
                        reinterpret_cast<const int8_t *>(p + 2)[i % 32];
}

__global__ void gate_norm(float * x, const float * z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] *= z[i] / (1.f + expf(-z[i]));
}

template <int Threads> __device__ float norm_sum(float sum, float * scratch) {
    const int lane = threadIdx.x % 32;
    for (int mask = 16; mask; mask /= 2) {
        sum += __shfl_xor(sum, mask, 32);
    }
    if (!lane) {
        scratch[threadIdx.x / 32] = sum;
    }
    __syncthreads();
    sum = lane < Threads / 32 ? scratch[lane] : 0.f;
    for (int mask = 16; mask; mask /= 2) {
        sum += __shfl_xor(sum, mask, 32);
    }
    __syncthreads();
    return sum;
}

// One 256-thread CTA owns one contiguous 128-value head; high four warps
// contribute explicit zero padding. Same wave-first RMS tree as hip_mixers.
__global__ void gatednorm_rows(const float * raw, const float * weight, const float * z, float * out) {
    __shared__ float scratch[8];
    const int        i     = threadIdx.x;
    const size_t     base  = size_t(blockIdx.x) * 128;
    const float      x     = i < 128 ? raw[base + i] : 0.f;
    const float      sum   = norm_sum<256>(fmaf(x, x, 0.f), scratch);
    const float      scale = rsqrtf(sum / 128.f + 1.e-6f);
    if (i < 128) {
        const float normalized = (scale * x) * weight[i];
        const float gate       = z[base + i];
        out[base + i]          = normalized * (gate / (1.f + expf(-gate)));
    }
}

// Preserve the 1024-thread logical partition: each lane accumulates its two
// values in original order, then wave-first and zero-padded warp-sum reduction.
__global__ void rms_rows_2048(const float * x, const float * weight, float * out) {
    __shared__ float scratch[32];
    const int        i    = threadIdx.x;
    const size_t     base = size_t(blockIdx.x) * 2048;
    const float      a = x[base + i], b = x[base + i + 1024];
    float            sum = fmaf(a, a, 0.f);
    sum                  = fmaf(b, b, sum);
    sum                  = norm_sum<1024>(sum, scratch);
    const float scale    = rsqrtf(sum / 2048.f + 1.e-6f);
    out[base + i]        = (scale * a) * weight[i];
    out[base + i + 1024] = (scale * b) * weight[i + 1024];
}

void norm_rows(const float * x, const float * weight, float * out, int rows) {
    rms_rows_2048<<<rows, 1024>>>(x, weight, out);
    check(hipGetLastError());
}

void prepare_norm_q8(const float *       x,
                     const float *       weight,
                     float *             out,
                     int8_t *            q,
                     float *             d,
                     float *             s,
                     const m4::Control * control,
                     int                 rows) {
    norm_rows(x, weight, out, rows);
    m4::quantize(out, q, d, s, 2048, false, control);
}

__global__ void argmax_rows(const float * x, int n, int * out) {
    __shared__ float val[256];
    __shared__ int   ids[256];
    int              t = threadIdx.x, id = INT_MAX;
    float            best = -INFINITY;
    x += size_t(blockIdx.x) * n;
    for (int i = t; i < n; i += 256) {
        if (x[i] > best || (x[i] == best && i < id)) {
            best = x[i];
            id   = i;
        }
    }
    val[t] = best;
    ids[t] = id;
    __syncthreads();
    for (int d = 128; d; d /= 2) {
        if (t < d && (val[t + d] > val[t] || (val[t + d] == val[t] && ids[t + d] < ids[t]))) {
            val[t] = val[t + d];
            ids[t] = ids[t + d];
        }
        __syncthreads();
    }
    if (!t) {
        out[blockIdx.x] = ids[0];
    }
}

uint64_t matrix_bytes(Matrix m) {
    const int type = m.type;
    return uint64_t(m.cols) /
           (type == 0 ? 1 :
            type == 8 ? 32 :
                        256) *
           (type == 0  ? 4 :
            type == 8  ? 34 :
            type == 12 ? 144 :
            type == 13 ? 176 :
                         210) *
           m.rows;
}

void shape(Matrix & m, int cols, int rows, int experts, int type) {
    require(m.data && m.cols == cols && m.rows == rows && m.experts == experts && m.type == type,
            "M4 matrix shape/type mismatch");
    const uint64_t bytes = matrix_bytes(m);
    if (!m.expert_stride && experts == 1) {
        m.expert_stride = bytes;
    }
    require(m.expert_stride >= bytes, "M4 matrix stride mismatch");
}
}  // namespace trunk

class MK4Handle {
  public:
    int                 capacity, gpu = 0, origin = 0, lastbase = -1, previous = 0, bank = 0;
    bool                ready = false;
    MK4Stats            stats;
    trunk::Layer        layer[40];
    Matrix              embedding, head;
    const float *       outputnorm = nullptr;
    trunk::Buffers *    b          = nullptr;
    float *             workspace = nullptr, *logits = nullptr;
    std::vector<void *> owned;

    template <class T> T * alloc(size_t n) {
        T * p = nullptr;
        trunk::check(hipMalloc(&p, n * sizeof(T)));
        try {
            owned.push_back(p);
        } catch (...) {
            (void) hipFree(p);
            throw;
        }
        return p;
    }

    ~MK4Handle() {
        for (auto p : owned) {
            (void) hipFree(p);
        }
    }
};

namespace trunk {
void valid(MK4Handle * h) {
    require(h, "null M4 handle");
    int gpu;
    check(hipGetDevice(&gpu));
    require(gpu == h->gpu, "M4 handle belongs to another device");
}

void editable(MK4Handle * h, int l) {
    valid(h);
    require(!h->ready && l >= 0 && l < 40, "invalid/finalized M4 layer");
}
}  // namespace trunk

MK4Handle * mk4_create(int capacity) {
    using namespace trunk;
    require(capacity >= 256 && capacity % 256 == 0 && capacity <= 262144, "invalid M4 capacity");
    auto h      = std::make_unique<MK4Handle>();
    h->capacity = capacity;
    check(hipGetDevice(&h->gpu));
    h->b         = h->alloc<Buffers>(1);
    h->workspace = h->alloc<float>(attention_workspace_floats({}, capacity));
    h->logits    = h->alloc<float>(4 * 248320);
    for (int i = 0; i < 40; ++i) {
        if (i % 4 != 3) {
            for (int j = 0; j < 2; ++j) {
                h->layer[i].replay.journal[j] = h->alloc<float>(m4::replay_journal_floats);
            }
        }
    }
    return h.release();
}

void mk4_set_layer(MK4Handle * h, int l, bool attention) {
    trunk::editable(h, l);
    trunk::require(attention == (l % 4 == 3), "invalid M4 layer mix");
    h->layer[l].attention = attention;
    h->layer[l].set       = true;
}

void mk4_set_matrix(MK4Handle * h, int l, int r, Matrix m) {
    trunk::editable(h, l);
    trunk::require(r >= 0 && r < MKMatrixCount, "invalid M4 matrix role");
    h->layer[l].m[r] = m;
}

void mk4_set_vector(MK4Handle * h, int l, int r, void * p) {
    trunk::editable(h, l);
    trunk::require(r >= 0 && r < MKVectorCount && p, "invalid M4 vector");
    h->layer[l].v[r] = p;
}

void mk4_finalize(MK4Handle * h, Matrix embedding, Matrix head, const float * norm) {
    using namespace trunk;
    valid(h);
    require(!h->ready && norm, "invalid M4 finalize");
    shape(embedding, 2048, 248320, 1, 8);
    shape(head, 2048, 248320, 1, 8);
    for (int i = 0; i < 40; ++i) {
        auto & l = h->layer[i];
        require(l.set && l.v[AttnNorm] && l.v[PostNorm], "missing M4 layer/norm");
        if (l.attention) {
            shape(l.m[Q], 2048, 8192, 1, 8);
            shape(l.m[K], 2048, 512, 1, 8);
            shape(l.m[V], 2048, 512, 1, 8);
            shape(l.m[O], 4096, 2048, 1, 8);
            require(l.v[QueryNorm] && l.v[KeyNorm] && l.v[KeyCache] && l.v[ValueCache], "missing M4 KV/norm");
        } else {
            shape(l.m[Qkv], 2048, 8192, 1, 8);
            shape(l.m[GateZ], 2048, 4096, 1, 8);
            shape(l.m[Alpha], 2048, 32, 1, 0);
            shape(l.m[Beta], 2048, 32, 1, 0);
            shape(l.m[SOut], 4096, 2048, 1, 8);
            require(l.v[ConvWeight] && l.v[Dt] && l.v[Decay] && l.v[SsmNorm] && l.v[ConvHistory] && l.v[Recurrent],
                    "missing M4 GDN state/weights");
            l.replay.state       = static_cast<float *>(l.v[Recurrent]);
            l.replay.convhistory = static_cast<float *>(l.v[ConvHistory]);
        }
        shape(l.m[Router], 2048, 256, 1, 0);
        shape(l.m[SharedRouter], 2048, 1, 1, 0);
        shape(l.m[ExpertGate], 2048, 512, 256, i == 39 ? 13 : 12);
        shape(l.m[ExpertUp], 2048, 512, 256, i == 39 ? 13 : 12);
        shape(l.m[ExpertDown], 512, 2048, 256, i == 34 || i == 38 || i == 39 ? 14 : 13);
        shape(l.m[SharedGate], 2048, 512, 1, 8);
        shape(l.m[SharedUp], 2048, 512, 1, 8);
        shape(l.m[SharedDown], 512, 2048, 1, 8);
    }
    h->embedding  = embedding;
    h->head       = head;
    h->outputnorm = norm;
    h->ready      = true;
    mk4_reset(h, 0);
}

void mk4_reset(MK4Handle * h, int first) {
    using namespace trunk;
    if (h) {
        h->stats = {};
    }
    valid(h);
    require(first >= 0 && first < h->capacity, "invalid M4 reset origin");
    for (auto & l : h->layer) {
        for (auto p : l.replay.journal) {
            if (p) {
                check(hipMemsetAsync(p, 0, m4::replay_journal_floats * sizeof(float)));
            }
        }
    }
    h->origin   = first;
    h->lastbase = -1;
    h->previous = 0;
    h->bank     = 0;
}

void mk4_verify(MK4Handle * h,
                const int * tokens,
                int         rows,
                int         base,
                int         accepted,
                float *     logits,
                int *       argmax,
                float *     hidden) {
    using namespace trunk;
    if (h) {
        h->stats = {};
    }
    valid(h);
    require(h->ready && tokens && rows >= 1 && rows <= 4 && base >= 0 && base <= h->capacity - rows && accepted >= 0 &&
                accepted <= h->previous,
            "invalid M4 verify");
    require(base == (h->lastbase < 0 ? h->origin : h->lastbase + accepted + 1), "noncontiguous M4 replay position");
    auto b = h->b;
    setup<<<1, 1>>>(&b->control, rows);
    embed<<<dim3(8, rows), 256>>>(h->embedding, tokens, b->x);
    auto quant = [&](const float * x, int n, bool sep = false) {
        m4::quantize(x, b->quant, b->scale, b->sum, n, sep, &b->control);
    };
    m4::ExpertUnion * map     = nullptr;
    auto              project = [&](Matrix w, float * out, bool expert = false, bool sep = false) {
        m4::project(w, b->quant, b->scale, out, &b->control, expert ? map : nullptr, sep);
    };
    for (auto & l : h->layer) {
        map    = &b->maps[&l - h->layer];
        auto v = [&](int r) {
            return static_cast<float *>(l.v[r]);
        };
        prepare_norm_q8(b->x, v(AttnNorm), b->norm, b->quant, b->scale, b->sum, &b->control, rows);
        if (l.attention) {
            project(l.m[Q], b->qkv);
            project(l.m[K], b->key);
            project(l.m[V], b->value);
            m4::attention_batch(b->qkv, b->key, b->value, v(QueryNorm), v(KeyNorm), rows, base, h->capacity,
                                l.v[KeyCache], l.v[ValueCache], b->mixed, h->workspace, b->attention_normalized);
        } else {
            project(l.m[Qkv], b->qkv);
            project(l.m[GateZ], b->z);
            m4::project_f32(l.m[Alpha], b->norm, b->alpha, &b->control);
            m4::project_f32(l.m[Beta], b->norm, b->beta, &b->control);
            m4::ReplayCycle cycle{ rows, h->previous, accepted, h->bank };
            m4::ReplayInput gates{ nullptr, b->alpha, b->beta, v(Dt), v(Decay), m4::ReplayGates::logits };
            m4::replay_raw_hip(l.replay, cycle, b->qkv, v(ConvWeight), gates, b->conv, b->raw);
            gatednorm_rows<<<rows * 32, 256>>>(b->raw, v(SsmNorm), b->z, b->mixed);
            check(hipGetLastError());
        }
        quant(b->mixed, 4096);
        project(l.m[l.attention ? O : SOut], b->update);
        residual_add(b->x, b->update, rows * 2048);
        norm_rows(b->x, v(PostNorm), b->norm, rows);
        m4::project_f32(l.m[Router], b->norm, b->router, &b->control);
        m4::project_f32(l.m[SharedRouter], b->norm, b->gate, &b->control);
        route_router(b->router, b->ids, b->weights, rows);
        m4::compact(b->ids, &b->control, 256, map);
        quant(b->norm, 2048);
        fusion::launch(l.m[ExpertGate], l.m[ExpertUp], b->quant, b->scale, b->ea, &b->control, map);
        project(l.m[SharedGate], b->sg);
        project(l.m[SharedUp], b->su);
        quant(b->ea, 512, true);
        m4::project_staged_down(l.m[ExpertDown], b->quant, b->scale, b->eo, &b->control, map, true);
        silu_product(b->sg, b->su, b->sa, rows * 512);
        quant(b->sa, 512);
        project(l.m[SharedDown], b->so);
        for (int t = 0; t < rows; ++t) {
            combine_experts_hip(b->x + t * 2048, b->eo + t * 16384, b->weights + t * 8, b->so + t * 2048, b->gate + t,
                                2048, 8);
        }
    }
    norm_rows(b->x, h->outputnorm, b->norm, rows);
    if (hidden) {
        check(hipMemcpyAsync(hidden, b->norm, size_t(rows) * 2048 * sizeof(float), hipMemcpyDeviceToDevice));
    }
    if (logits || argmax) {
        quant(b->norm, 2048);
        float * out = logits ? logits : h->logits;
        project(h->head, out);
        if (argmax) {
            argmax_rows<<<rows, 256>>>(out, h->head.rows, argmax);
        }
    }
    check(hipGetLastError());
    h->stats.valid             = 1;
    h->stats.ready_rows        = rows;
    h->stats.previous_rows     = h->previous;
    h->stats.prior_replay_rows = accepted;
    h->stats.base_position     = base;
    h->stats.head_projected    = logits || argmax;
    h->lastbase                = base;
    h->previous                = rows - 1;
    h->bank ^= 1;
}

void mk4_sync(MK4Handle * h) {
    trunk::valid(h);
    trunk::check(hipStreamSynchronize(nullptr));
}

MK4Stats mk4_stats(MK4Handle * h) {
    using namespace trunk;
    valid(h);
    require(h->stats.valid, "no successful M4 verify stats available");
    m4::ExpertUnion maps[40];
    static_assert(sizeof(maps) == 31040, "update documented stats readback size");
    try {
        check(hipMemcpy(maps, h->b->maps, sizeof(maps), hipMemcpyDeviceToHost));
        MK4Stats out = h->stats;
        for (int i = 0; i < 40; ++i) {
            require(!maps[i].error && maps[i].count >= 8 && maps[i].count <= out.ready_rows * 8,
                    "invalid GPU expert union in M4 stats");
            out.union_counts[i] = maps[i].count;
            const auto & l      = h->layer[i];
            auto &       bytes  = out.layer_projection_weight_bytes[i];
            if (l.attention) {
                for (int role : { Q, K, V, O }) {
                    bytes += matrix_bytes(l.m[role]);
                }
            } else {
                for (int role : { Qkv, GateZ, Alpha, Beta, SOut }) {
                    bytes += matrix_bytes(l.m[role]);
                }
            }
            for (int role : { Router, SharedRouter, SharedGate, SharedUp, SharedDown }) {
                bytes += matrix_bytes(l.m[role]);
            }
            for (int role : { ExpertGate, ExpertUp, ExpertDown }) {
                bytes += matrix_bytes(l.m[role]) * uint64_t(maps[i].count);
            }
            out.logical_projection_weight_bytes += bytes;
        }
        out.head_projection_bytes = out.head_projected ? matrix_bytes(h->head) : 0;
        out.logical_projection_weight_bytes += out.head_projection_bytes;
        // One Q8 embedding row lookup per input row, even for repeated tokens.
        out.embedding_lookup_bytes   = uint64_t(out.ready_rows) * matrix_bytes(h->embedding) / h->embedding.rows;
        out.journal_payload_bytes    = uint64_t(57600) * 30 * (out.prior_replay_rows + out.ready_rows - 1);
        // Exactly one read and anchor write for 30 recurrent states; excludes
        // convolution history, journals and attention KV. 120 MiB per traversal.
        out.recurrent_state_rw_bytes = uint64_t(2) * 30 * m4::replay_state_floats * sizeof(float);
        return out;
    } catch (...) {
        h->stats = {};
        throw;
    }
}

void mk4_destroy(MK4Handle * h) {
    if (h) {
        mk4_sync(h);
        delete h;
    }
}
}  // namespace gungnir

namespace {
thread_local std::string trunk_error;

template <class F> int guard(F f) {
    try {
        f();
        trunk_error.clear();
        return 0;
    } catch (const std::exception & e) {
        trunk_error = e.what();
        return -1;
    }
}
}  // namespace

extern "C" {
const char * g_m4_trunk_last_error() {
    return trunk_error.c_str();
}

int g_m4_trunk_create(int c, gungnir::MK4Handle ** h) {
    return guard([&] {
        gungnir::trunk::require(h, "null output handle");
        *h = gungnir::mk4_create(c);
    });
}

int g_m4_trunk_layer(gungnir::MK4Handle * h, int l, bool a) {
    return guard([&] { gungnir::mk4_set_layer(h, l, a); });
}

int g_m4_trunk_matrix(gungnir::MK4Handle * h, int l, int r, gungnir::Matrix m) {
    return guard([&] { gungnir::mk4_set_matrix(h, l, r, m); });
}

int g_m4_trunk_vector(gungnir::MK4Handle * h, int l, int r, void * p) {
    return guard([&] { gungnir::mk4_set_vector(h, l, r, p); });
}

int g_m4_trunk_finalize(gungnir::MK4Handle * h, gungnir::Matrix e, gungnir::Matrix w, const float * n) {
    return guard([&] { gungnir::mk4_finalize(h, e, w, n); });
}

int g_m4_trunk_reset(gungnir::MK4Handle * h, int p) {
    return guard([&] { gungnir::mk4_reset(h, p); });
}

int g_m4_trunk_verify(gungnir::MK4Handle * h,
                      const int *          t,
                      int                  n,
                      int                  p,
                      int                  a,
                      float *              l,
                      int *                top,
                      float *              hidden) {
    return guard([&] { gungnir::mk4_verify(h, t, n, p, a, l, top, hidden); });
}

int g_m4_trunk_sync(gungnir::MK4Handle * h) {
    return guard([&] { gungnir::mk4_sync(h); });
}

int g_m4_trunk_stats(gungnir::MK4Handle * h, gungnir::MK4Stats * out) {
    if (out) {
        *out = {};
    }
    return guard([&] {
        gungnir::trunk::require(out, "null M4 stats output");
        *out = gungnir::mk4_stats(h);
    });
}

int g_m4_trunk_replay_view_abi() {
    return 1;
}

int g_m4_trunk_replay_view(gungnir::MK4Handle * h, int layer, gungnir::MK4ReplayView * out) {
    if (out) {
        *out = {};
    }
    return guard([&] {
        using namespace gungnir::trunk;
        valid(h);
        require(out && h->ready && layer >= 0 && layer < 40, "invalid M4 replay view");
        require(!h->layer[layer].attention, "M4 replay view requires a GDN layer");
        require(h->lastbase < 0 || h->stats.valid, "no successful M4 replay view available");
        gungnir::mk4_sync(h);
        const auto & replay = h->layer[layer].replay;
        out->state          = replay.state;
        out->convhistory    = replay.convhistory;
        out->journal[0]     = replay.journal[0];
        out->journal[1]     = replay.journal[1];
        out->bank           = h->bank;
        out->previous_rows  = h->previous;
        out->base_position  = h->lastbase;
        out->origin         = h->origin;
    });
}

int g_m4_trunk_destroy(gungnir::MK4Handle * h) {
    return guard([&] { gungnir::mk4_destroy(h); });
}
}
