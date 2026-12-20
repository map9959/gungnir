#include "m4_quant.hpp"
#include "mtp.hpp"
#include "mtp_selection.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gungnir {
namespace {
void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

void require(bool b, const char * message) {
    if (!b) {
        throw std::invalid_argument(message);
    }
}

__device__ float wave(float x) {
    for (int i = 16; i; i /= 2) {
        x += __shfl_xor(x, i, 32);
    }
    return x;
}

// Oracle 4e0d917... ggml-cuda/mmvf.cu BF16 HIP branch explicitly converts
// weights to float and retains float2 activations, unlike its FP16 branch.
__global__ void bf16_mm(const uint16_t * w, const float * x, float * y, int cols) {
    __shared__ float scratch[8];
    float            sum = 0;
    for (int p = threadIdx.x; p < cols / 2; p += blockDim.x) {
        const size_t i = size_t(blockIdx.x) * cols + 2 * p;
        sum            = fmaf(__uint_as_float(unsigned(w[i]) << 16), x[2 * p], sum);
        sum            = fmaf(__uint_as_float(unsigned(w[i + 1]) << 16), x[2 * p + 1], sum);
    }
    sum = wave(sum);
    if (blockDim.x > 32) {
        int lane = threadIdx.x % 32;
        if (!lane) {
            scratch[threadIdx.x / 32] = sum;
        }
        __syncthreads();
        sum = wave(lane < int(blockDim.x / 32) ? scratch[lane] : 0.f);
    }
    if (!threadIdx.x) {
        y[blockIdx.x] = sum;
    }
}

__global__ void device_embedding(Matrix w, const int * token, float * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.cols) {
        return;
    }
    if (*token < 0 || *token >= w.rows) {
        out[i] = NAN;
        return;
    }
    const auto * p = static_cast<const unsigned char *>(w.data) + (size_t(*token) * w.cols / 32 + i / 32) * 34;
    const float  d = __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
    out[i]         = d * reinterpret_cast<const int8_t *>(p + 2)[i % 32];
}

__global__ void argmax_kernel(const float * x, int n, int * out) {
    __shared__ float values[256];
    __shared__ int   ids[256];
    int              id   = INT_MAX;
    float            best = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (x[i] > best || (x[i] == best && i < id)) {
            best = x[i];
            id   = i;
        }
    }
    values[threadIdx.x] = best;
    ids[threadIdx.x]    = id;
    __syncthreads();
    for (int d = 128; d; d /= 2) {
        int t = threadIdx.x;
        if (t < d && (values[t + d] > values[t] || (values[t + d] == values[t] && ids[t + d] < ids[t]))) {
            values[t] = values[t + d];
            ids[t]    = ids[t + d];
        }
        __syncthreads();
    }
    if (!threadIdx.x) {
        *out = ids[0];
    }
}

__global__ void expand_prefix(const float * compact, float * out, int limit, int vocab, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * vocab) {
        int t = i / vocab, id = i % vocab;
        out[i] = id < limit ? compact[size_t(t) * limit + id] : -INFINITY;
    }
}

__global__ void scatter_controls(const float * compact, const int * ids, float * out, int count, int vocab, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * count) {
        out[size_t(i / count) * vocab + ids[i % count]] = compact[i];
    }
}

struct Buffers {
    float  embed[2048], concat[4096], x[2048], norm[2048], update[2048];
    float  q[8192], k[512], v[512], mixed[4096];
    float  router[256], weights[8], eg[4096], eu[4096], ea[4096], eo[16384];
    float  sg[512], su[512], sa[512], so[2048], gate[1];
    int    ids[8];
    int8_t quant[4096];
    float  scale[128], sum[128];
    gung88::Scratch head_selection;
};

struct BatchBuffers {
    float           hidden[4 * 2048], embed[4 * 2048], concat[4 * 4096], x[4 * 2048], norm[4 * 2048], update[4 * 2048];
    float           q[4 * 8192], k[4 * 512], v[4 * 512], mixed[4 * 4096];
    float           router[4 * 256], weights[4 * 8], eg[4 * 4096], eu[4 * 4096], ea[4 * 4096], eo[4 * 16384];
    float           sg[4 * 512], su[4 * 512], sa[4 * 512], so[4 * 2048], gate[4];
    int             tokens[4], ids[4 * 8];
    int8_t          quant[4 * 4096];
    float           scale[4 * 128], sum[4 * 128];
    m4::Control     control;
    m4::ExpertUnion expert_union;
};

__global__ void record_union(int * log, size_t index, const m4::ExpertUnion * map) {
    if (!threadIdx.x) {
        log[index] = map ? (map->error ? -map->error : map->count) : 8;
    }
}

uint64_t native_matrix_bytes(Matrix w) {
    const uint64_t elements = uint64_t(w.cols) * w.rows;
    if (w.type == 30) {
        return elements * 2;
    }
    if (w.type == 8) {
        return elements / 32 * 34;
    }
    if (w.type == 12) {
        return elements / 256 * 144;
    }
    if (w.type == 13) {
        return elements / 256 * 176;
    }
    throw std::invalid_argument("unsupported MTP stats matrix type");
}

__global__ void snapshot_batch(const int * tokens, const float * hidden, int rows, BatchBuffers * b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * 2048) {
        b->hidden[i] = hidden[i];
    }
    if (i < rows) {
        b->tokens[i] = tokens[i];
    }
    if (!i) {
        b->control.tokens = rows;
    }
}

// The native BF16 pair is loaded once outside the token loop. Each consumer
// retains the T1 FP32 FMA sequence and identical wave/block reduction tree.
__global__ void bf16_batch_mm(const uint16_t * w, const float * x, float * y, int cols, int rows, int tokens) {
    __shared__ float scratch[4][8];
    float            sum[4] = {};
    for (int p = threadIdx.x; p < cols / 2; p += blockDim.x) {
        size_t i = size_t(blockIdx.x) * cols + 2 * p;
        float  a = __uint_as_float(unsigned(w[i]) << 16);
        float  b = __uint_as_float(unsigned(w[i + 1]) << 16);
        for (int t = 0; t < tokens; ++t) {
            sum[t] = fmaf(a, x[size_t(t) * cols + 2 * p], sum[t]);
            sum[t] = fmaf(b, x[size_t(t) * cols + 2 * p + 1], sum[t]);
        }
    }
    int lane = threadIdx.x % 32;
    for (int t = 0; t < tokens; ++t) {
        sum[t] = wave(sum[t]);
        if (!lane) {
            scratch[t][threadIdx.x / 32] = sum[t];
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        for (int t = 0; t < tokens; ++t) {
            float v = lane < int(blockDim.x / 32) ? scratch[t][lane] : 0.f;
            if (blockDim.x > 32) {
                v = wave(v);
            }
            if (!lane) {
                y[size_t(t) * rows + blockIdx.x] = v;
            }
        }
    }
}

// MTP's first absolute position need not be zero: the first accepted pair is
// (h_0, token_1) at position 1, but occupies cache slot 0. Keep the same HIP
// attention arithmetic as hip_attention.hip with independently indexed RoPE.
namespace mtp_attention {
template <bool Max = false> __device__ float reduce(float x, float * scratch) {
    for (int m = 16; m; m /= 2) {
        float y = __shfl_xor(x, m, 32);
        x       = Max ? fmaxf(x, y) : x + y;
    }
    int lane = threadIdx.x % 32;
    if (!lane) {
        scratch[threadIdx.x / 32] = x;
    }
    __syncthreads();
    x = lane < int(blockDim.x / 32) ? scratch[lane] : (Max ? -INFINITY : 0.f);
    for (int m = 16; m; m /= 2) {
        float y = __shfl_xor(x, m, 32);
        x       = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

__global__ void store(float *       q,
                      const float * k,
                      const float * v,
                      __half *      kc,
                      __half *      vc,
                      int           position,
                      int           slot,
                      int           capacity,
                      float         theta_scale) {
    int           h = blockIdx.x, pair = threadIdx.x;
    const float * x = h < 16 ? q + h * 256 : k + (h - 16) * 256;
    int           a = pair < 32 ? pair : 2 * pair, b = pair < 32 ? pair + 32 : 2 * pair + 1;
    float         x0 = x[a], x1 = x[b];
    if (pair < 32) {
        float theta = position * powf(theta_scale, float(pair));
        float c = cosf(theta), s = sinf(theta);
        float y0 = x0 * c - x1 * s;
        x1       = x0 * s + x1 * c;
        x0       = y0;
    }
    if (h < 16) {
        q[h * 256 + a] = x0;
        q[h * 256 + b] = x1;
    } else {
        size_t base  = (size_t(h - 16) * capacity + slot) * 256;
        kc[base + a] = __float2half(x0);
        kc[base + b] = __float2half(x1);
        vc[base + a] = __float2half(v[(h - 16) * 256 + a]);
        vc[base + b] = __float2half(v[(h - 16) * 256 + b]);
    }
}

__global__ void qk(const float * q, const __half * kc, float * scores, int slot, int capacity) {
    int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    if (t > slot) {
        if (!tid) {
            scores[size_t(h) * capacity + t] = -INFINITY;
        }
        return;
    }
    size_t base = (size_t(h / 8) * capacity + t) * 256;
    float2 x    = __half22float2(reinterpret_cast<const __half2 *>(kc + base)[tid]);
    float2 y    = reinterpret_cast<const float2 *>(q + h * 256)[tid];
    float  sum  = 0;
    sum += x.x * y.x;
    sum += x.y * y.y;
    __shared__ float scratch[32];
    sum = reduce(sum, scratch);
    if (!tid) {
        scores[size_t(h) * capacity + t] = sum;
    }
}

void generation_qk(const void *  keys,
                   const float * queries,
                   float *       scores,
                   int           capacity,
                   int           count,
                   int           slot,
                   hipStream_t   stream) {
    qk<<<dim3(count, 16), 128, 0, stream>>>(queries, static_cast<const __half *>(keys), scores, slot, capacity);
}

__global__ void softmax(float * scores, int capacity, int count) {
    float *          row = scores + size_t(blockIdx.x) * capacity;
    __shared__ float scratch[32];
    float            mx = -INFINITY;
    for (int t = threadIdx.x; t < count; t += blockDim.x) {
        row[t] = row[t] * (1.f / 16.f) + 0.f;
        mx     = fmaxf(mx, row[t]);
    }
    mx        = reduce<true>(mx, scratch);
    float sum = 0;
    for (int t = threadIdx.x; t < count; t += blockDim.x) {
        float value = expf(row[t] - mx);
        row[t]      = value;
        sum += value;
    }
    __syncthreads();
    sum       = reduce(sum, scratch);
    float inv = 1.f / sum;
    for (int t = threadIdx.x; t < count; t += blockDim.x) {
        row[t] *= inv;
    }
}

__global__ void
pv(const __half * cache, const float * scores, const float * gate, float * out, int capacity, int count, int slot) {
    int            d = blockIdx.x, h = blockIdx.y;
    const float *  p   = scores + size_t(h) * capacity;
    const __half * v   = cache + size_t(h / 8) * capacity * 256 + d;
    __half2        acc = __float2half2_rn(0.f);
    for (int pair = threadIdx.x; pair < count / 2; pair += blockDim.x) {
        int    t  = 2 * pair;
        __half x0 = t <= slot ? v[size_t(t) * 256] : __float2half(0.f);
        __half x1 = t + 1 <= slot ? v[size_t(t + 1) * 256] : __float2half(0.f);
        acc += __halves2half2(x0, x1) * __floats2half2_rn(p[t], p[t + 1]);
    }
    float            sum = __low2float(acc) + __high2float(acc);
    __shared__ float scratch[32];
    sum = reduce(sum, scratch);
    if (!threadIdx.x) {
        out[h * 256 + d] = sum * (1.f / (1.f + expf(-gate[(2 * h + 1) * 256 + d])));
    }
}

// Grouped generation PV: two adjacent columns, all eight query heads of a KV group.
__global__ void pv_grouped(const __half * cache,
                           const float *  scores,
                           const float *  gate,
                           float *        out,
                           int            capacity,
                           int            count,
                           int            slot) {
    const int      d     = int(blockIdx.x) * 2;
    const int      group = int(blockIdx.y);
    const float *  pbase = scores + size_t(group * 8) * capacity;
    const __half * v     = cache + size_t(group) * capacity * 256 + d;
    __half2        acc[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            acc[j][c] = __float2half2_rn(0.f);
        }
    }
    for (int pair = threadIdx.x; pair < count / 2; pair += blockDim.x) {
        const int     t = 2 * pair;
        const __half2 l0 =
            t <= slot ? reinterpret_cast<const __half2 *>(v + size_t(t) * 256)[0] : __float2half2_rn(0.f);
        const __half2 l1 =
            t + 1 <= slot ? reinterpret_cast<const __half2 *>(v + size_t(t + 1) * 256)[0] : __float2half2_rn(0.f);
        const __half2 rows[2] = { __halves2half2(__low2half(l0), __low2half(l1)),
                                  __halves2half2(__high2half(l0), __high2half(l1)) };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float * p = pbase + size_t(j) * capacity;
            const __half2 y = __floats2half2_rn(p[t], p[t + 1]);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                acc[j][c] += rows[c] * y;
            }
        }
    }
    __shared__ float scratch[8][32];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const float sum   = __low2float(acc[j][c]) + __high2float(acc[j][c]);
            const float total = reduce(sum, scratch[j]);
            if (!threadIdx.x) {
                const int h          = group * 8 + j;
                out[h * 256 + d + c] = total * (1.f / (1.f + expf(-gate[(2 * h + 1) * 256 + d + c])));
            }
            __syncthreads();
        }
    }
}

void generation_pv(const void *  cache,
                   const float * scores,
                   const float * gate,
                   float *       out,
                   int           capacity,
                   int           count,
                   int           slot,
                   int           threads,
                   hipStream_t   stream) {
    pv_grouped<<<dim3(128, 2), threads, 0, stream>>>(static_cast<const __half *>(cache), scores, gate, out, capacity,
                                                     count, slot);
}

void run(const float * q,
         const float * k,
         const float * v,
         const float * qn,
         const float * kn,
         int           position,
         int           slot,
         int           capacity,
         void *        kc,
         void *        vc,
         float *       out,
         float *       work,
         hipStream_t   stream) {
    float * scores = work + 4096;
    for (int h = 0; h < 16; ++h) {
        rms_norm_hip(q + 2 * h * 256, qn, work + h * 256, 256, 1e-6f, stream);
    }
    for (int h = 0; h < 2; ++h) {
        rms_norm_hip(k + h * 256, kn, scores + h * 256, 256, 1e-6f, stream);
    }
    store<<<18, 128, 0, stream>>>(work, scores, v, static_cast<__half *>(kc), static_cast<__half *>(vc), position, slot,
                                  capacity, powf(10000000.f, -2.f / 64));
    int count = std::min(capacity, ((slot + 256) / 256) * 256);
    generation_qk(kc, work, scores, capacity, count, slot, stream);
    int threads = 32;
    while (threads < count && threads < 1024) {
        threads *= 2;
    }
    softmax<<<16, threads, 0, stream>>>(scores, capacity, count);
    int best = 32, iterations = (count + 63) / 64;
    for (int block = 64; block <= 256; block += 32) {
        int n = (count + 2 * block - 1) / (2 * block);
        if (n < iterations) {
            best       = block;
            iterations = n;
        }
    }
    generation_pv(vc, scores, q, out, capacity, count, slot, best, stream);
    check(hipGetLastError());
}
}  // namespace mtp_attention
}  // namespace

void mtp_matvec_bf16(Matrix w, const float * x, float * y, hipStream_t s) {
    require(w.data && x && y && w.type == 30 && w.experts == 1 && w.cols > 0 && w.cols <= INT_MAX - 512 &&
                w.cols % 2 == 0 && w.rows > 0,
            "invalid BF16 projection");
    int threads = 32, iterations = (w.cols + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        int count = (w.cols + 2 * candidate - 1) / (2 * candidate);
        if (count < iterations) {
            threads    = candidate;
            iterations = count;
        }
    }
    bf16_mm<<<w.rows, threads, 0, s>>>(static_cast<const uint16_t *>(w.data), x, y, w.cols);
    check(hipGetLastError());
}

class MTPHandle {
  public:
    int                   capacity, position = 0, origin = 0, cache_capacity;
    bool                  ready = false;
    Matrix                m[MTPMatrixCount], embedding, head;
    const float *         v[MTPVectorCount]{};
    hipStream_t           stream = nullptr;
    hipEvent_t            input = nullptr, output = nullptr;
    Buffers *             b     = nullptr;
    BatchBuffers *        batch = nullptr;
    void *                kc = nullptr, *vc = nullptr;
    float *               workspace = nullptr;
    AttentionConfig       attn;
    std::vector<MTPStats> stats;
    std::vector<int>      union_readback;
    size_t                stats_size    = 0;
    int *                 union_log     = nullptr;
    uint64_t         dense_weight_bytes = 0, expert_slice_bytes = 0, head_weight_bytes = 0, embedding_row_bytes = 0;
    int              draft_limit = 0;
    std::vector<int> draft_controls;
    int *            draft_ids             = nullptr;
    void *           draft_control_weights = nullptr;
    float *          draft_prefix_logits = nullptr, *draft_control_logits = nullptr;

    explicit MTPHandle(int n) :
        capacity(n),
        cache_capacity((n + 255) / 256 * 256),
        stats(size_t(n) * 4),
        union_readback(size_t(n) * 4) {}

    ~MTPHandle() {
        if (stream) {
            (void) hipStreamSynchronize(stream);
        }
        (void) hipFree(b);
        (void) hipFree(batch);
        (void) hipFree(union_log);
        (void) hipFree(kc);
        (void) hipFree(vc);
        (void) hipFree(workspace);
        (void) hipFree(draft_ids);
        (void) hipFree(draft_control_weights);
        (void) hipFree(draft_prefix_logits);
        (void) hipFree(draft_control_logits);
        if (input) {
            (void) hipEventDestroy(input);
        }
        if (output) {
            (void) hipEventDestroy(output);
        }
        if (stream) {
            (void) hipStreamDestroy(stream);
        }
    }

    void mm(Matrix w, const float * x, float * y) {
        if (w.type == 30) {
            mtp_matvec_bf16(w, x, y, stream);
        } else {
            quantize_q8_1_hip(x, b->quant, b->scale, b->sum, w.cols, 1, stream);
            matvec_q8_1_hip(w, b->quant, b->scale, b->sum, y, nullptr, 1, false, stream);
        }
    }

    void experts(int role, const float * x, float * y, bool separate) {
        Matrix w = m[role];
        quantize_q8_1_hip(x, b->quant, b->scale, b->sum, w.cols, separate ? 8 : 1, stream);
        matvec_q8_1_hip(w, b->quant, b->scale, b->sum, y, b->ids, 8, separate, stream);
    }

    void batch_mm(Matrix w, const float * x, float * y, int rows, bool experts = false, bool separate = false) {
        if (w.type == 30) {
            mtp_matvec_bf16_batch(w, x, y, rows, stream);
        } else {
            m4::quantize(x, batch->quant, batch->scale, batch->sum, w.cols, separate, &batch->control, stream);
            m4::project(w, batch->quant, batch->scale, y, &batch->control, experts ? &batch->expert_union : nullptr,
                        separate, nullptr, stream);
        }
    }

    void stats_prepare(int rows, int position, MTPHeadMode mode) {
        require(stats_size < stats.size(), "MTP stats capacity exhausted; reset starts a new log");
        MTPStats & r      = stats[stats_size];
        r                 = {};
        r.index           = stats_size;
        r.rows            = rows;
        r.heads           = mode == MTPHeadAll ? rows : mode == MTPHeadLast ? 1 : 0;
        r.head_mode       = mode;
        r.position        = position;
        r.dense_bytes     = dense_weight_bytes;
        r.head_bytes      = r.heads ? head_weight_bytes : 0;
        r.embedding_bytes = embedding_row_bytes * rows;
    }

    // Only the proposal head is narrowed. Hidden/norm/QKV and trunk descriptors
    // are untouched. Prefix and controls consume the SAME activation quantization.
    void draft_head(const float * x, float * y, int rows, bool batched) {
        if (!draft_limit) {
            if (batched) {
                batch_mm(head, x, y, rows);
            } else {
                mm(head, x, y);
            }
            return;
        }
        Matrix prefix         = head;
        prefix.rows           = draft_limit;
        Matrix control        = head;
        control.rows          = int(draft_controls.size());
        control.data          = draft_control_weights;
        control.expert_stride = size_t(control.rows) * head.cols / 32 * 34;
        if (batched) {
            m4::quantize(x, batch->quant, batch->scale, batch->sum, head.cols, false, &batch->control, stream);
            m4::project(prefix, batch->quant, batch->scale, draft_prefix_logits, &batch->control, nullptr, false,
                        nullptr, stream);
            if (control.rows) {
                m4::project(control, batch->quant, batch->scale, draft_control_logits, &batch->control, nullptr, false,
                            nullptr, stream);
            }
        } else {
            quantize_q8_1_hip(x, b->quant, b->scale, b->sum, head.cols, 1, stream);
            matvec_q8_1_hip(prefix, b->quant, b->scale, b->sum, draft_prefix_logits, nullptr, 1, false, stream);
            if (control.rows) {
                matvec_q8_1_hip(control, b->quant, b->scale, b->sum, draft_control_logits, nullptr, 1, false, stream);
            }
        }
        expand_prefix<<<(rows * head.rows + 255) / 256, 256, 0, stream>>>(draft_prefix_logits, y, draft_limit,
                                                                          head.rows, rows);
        if (control.rows) {
            scatter_controls<<<(rows * control.rows + 255) / 256, 256, 0, stream>>>(draft_control_logits, draft_ids, y,
                                                                                    control.rows, head.rows, rows);
        }
        check(hipGetLastError());
    }

    void stats_publish(bool batched) {
        record_union<<<1, 32, 0, stream>>>(union_log, stats_size, batched ? &batch->expert_union : nullptr);
        check(hipGetLastError());
        ++stats_size;
    }
};

void mtp_configure_draft_vocab(MTPHandle * h, int limit, const int * controls, int count) {
    require(h && h->ready && h->stats_size == 0, "configure draft vocabulary after finalize/reset, before traversals");
    require(limit >= 0 && limit <= h->head.rows && count >= 0 && count <= h->head.rows && (controls || !count),
            "invalid draft vocabulary selection");
    std::vector<int> selected;
    for (int i = 0; i < count; ++i) {
        require(controls[i] >= 0 && controls[i] < h->head.rows, "invalid draft control token");
        if (limit && controls[i] >= limit) {
            selected.push_back(controls[i]);
        }
    }
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    check(hipEventRecord(h->input, nullptr));
    check(hipStreamWaitEvent(h->stream, h->input, 0));
    check(hipStreamSynchronize(h->stream));
    // Setup only; exact compressed control rows are packed, never expanded.
    (void) hipFree(h->draft_ids);
    h->draft_ids = nullptr;
    (void) hipFree(h->draft_control_weights);
    h->draft_control_weights = nullptr;
    (void) hipFree(h->draft_prefix_logits);
    h->draft_prefix_logits = nullptr;
    (void) hipFree(h->draft_control_logits);
    h->draft_control_logits = nullptr;
    h->draft_limit          = 0;
    h->draft_controls.clear();
    h->head_weight_bytes = native_matrix_bytes(h->head);
    if (!limit) {
        return;
    }
    const size_t row_bytes = size_t(h->head.cols) / 32 * 34;
    check(hipMalloc(&h->draft_prefix_logits, size_t(limit) * 4 * sizeof(float)));
    if (!selected.empty()) {
        check(hipMalloc(&h->draft_ids, selected.size() * sizeof(int)));
        check(hipMalloc(&h->draft_control_logits, selected.size() * 4 * sizeof(float)));
        check(hipMalloc(&h->draft_control_weights, selected.size() * row_bytes));
        check(hipMemcpy(h->draft_ids, selected.data(), selected.size() * sizeof(int), hipMemcpyHostToDevice));
        for (size_t i = 0; i < selected.size(); ++i) {
            check(hipMemcpyAsync(static_cast<char *>(h->draft_control_weights) + i * row_bytes,
                                 static_cast<const char *>(h->head.data) + size_t(selected[i]) * row_bytes, row_bytes,
                                 hipMemcpyDeviceToDevice, h->stream));
        }
    }
    check(hipStreamSynchronize(h->stream));
    h->draft_limit       = limit;
    h->draft_controls    = std::move(selected);
    h->head_weight_bytes = (size_t(limit) + h->draft_controls.size()) * row_bytes;
}

void mtp_matvec_bf16_batch(Matrix w, const float * x, float * y, int rows, hipStream_t stream) {
    require(w.data && x && y && w.type == 30 && w.experts == 1 && w.cols > 0 && w.cols <= INT_MAX - 512 &&
                w.cols % 2 == 0 && w.rows > 0 && rows >= 1 && rows <= 4,
            "invalid batched BF16 projection");
    int threads = 32, iterations = (w.cols + 63) / 64;
    for (int c = 64; c <= 256; c += 32) {
        int n = (w.cols + 2 * c - 1) / (2 * c);
        if (n < iterations) {
            threads    = c;
            iterations = n;
        }
    }
    bf16_batch_mm<<<w.rows, threads, 0, stream>>>(static_cast<const uint16_t *>(w.data), x, y, w.cols, w.rows, rows);
    check(hipGetLastError());
}

MTPBatchResources mtp_batch_resources() {
    hipFuncAttributes a{};
    check(hipFuncGetAttributes(&a, reinterpret_cast<const void *>(bf16_batch_mm)));
    return { 4, 256, a.numRegs, a.sharedSizeBytes, a.localSizeBytes, sizeof(BatchBuffers) };
}

MTPHandle * mtp_create(int capacity) {
    require(capacity > 0 && capacity <= 262144, "invalid MTP capacity");
    auto h = std::make_unique<MTPHandle>(capacity);
    check(hipStreamCreateWithFlags(&h->stream, hipStreamNonBlocking));
    check(hipEventCreateWithFlags(&h->input, hipEventDisableTiming));
    check(hipEventCreateWithFlags(&h->output, hipEventDisableTiming));
    check(hipMalloc(&h->b, sizeof(Buffers)));
    check(hipMalloc(&h->batch, sizeof(BatchBuffers)));
    check(hipMalloc(&h->union_log, h->stats.size() * sizeof(int)));
    check(hipMalloc(&h->kc, size_t(h->cache_capacity) * 512 * 2));
    check(hipMalloc(&h->vc, size_t(h->cache_capacity) * 512 * 2));
    check(hipMalloc(&h->workspace, attention_workspace_floats(h->attn, h->cache_capacity) * sizeof(float)));
    return h.release();
}

void mtp_set_matrix(MTPHandle * h, int role, Matrix w) {
    require(h && !h->ready && role >= 0 && role < MTPMatrixCount, "invalid MTP matrix setup");
    h->m[role] = w;
}

void mtp_set_vector(MTPHandle * h, int role, const float * p) {
    require(h && !h->ready && role >= 0 && role < MTPVectorCount, "invalid MTP vector setup");
    h->v[role] = p;
}

void mtp_finalize(MTPHandle * h, Matrix embed, Matrix head, const float * norm) {
    require(h && !h->ready, "invalid MTP finalize");
    const int cols[]  = { 4096, 2048, 2048, 2048, 4096, 2048, 2048, 2048, 512, 2048, 2048, 512, 2048 };
    const int rows[]  = { 2048, 8192, 512, 512, 2048, 256, 512, 512, 2048, 512, 512, 2048, 1 };
    const int types[] = { 8, 8, 8, 8, 8, 30, 12, 12, 13, 8, 8, 8, 30 };
    for (int i = 0; i < MTPMatrixCount; ++i) {
        const Matrix w       = h->m[i];
        const int    experts = i >= MTPExpertGate && i <= MTPExpertDown ? 256 : 1;
        require(w.data && w.cols == cols[i] && w.rows == rows[i] && w.type == types[i] && w.experts == experts,
                "MTP matrix geometry/type mismatch");
        if (experts > 1) {
            const size_t bytes = size_t(w.cols) * w.rows / 256 * (w.type == 12 ? 144 : 176);
            require(w.expert_stride == bytes, "MTP expert stride mismatch");
        }
    }
    if (!h->v[MTPHeadNorm]) {
        h->v[MTPHeadNorm] = norm;
    }
    for (auto p : h->v) {
        require(p, "missing MTP norm");
    }
    require(embed.data && head.data && embed.type == 8 && head.type == 8 && embed.cols == 2048 && head.cols == 2048 &&
                embed.rows == head.rows && embed.rows > 0 && embed.experts == 1 && head.experts == 1,
            "invalid MTP shared weights");
    h->embedding = embed;
    h->head      = head;
    for (int i = 0; i < MTPMatrixCount; ++i) {
        if (i >= MTPExpertGate && i <= MTPExpertDown) {
            h->expert_slice_bytes += native_matrix_bytes(h->m[i]);
        } else {
            h->dense_weight_bytes += native_matrix_bytes(h->m[i]);
        }
    }
    h->head_weight_bytes   = native_matrix_bytes(head);
    h->embedding_row_bytes = uint64_t(embed.cols) / 32 * 34;
    h->ready               = true;
}

namespace {
void step(MTPHandle *   h,
          int           token,
          const int *   device_token,
          int           position,
          const float * hidden,
          float *       out_hidden,
          float *       logits,
          int *         argmax) {
    require(h && h->ready && hidden && out_hidden, "MTP not ready or missing hidden");
    require(position == h->position && position - h->origin < h->capacity && position < 262144,
            "MTP position must append to contiguous history within capacity");
    require(device_token || (token >= 0 && token < h->embedding.rows), "invalid MTP token");
    require(!argmax || logits, "MTP argmax requires logits");
    h->stats_prepare(1, position, logits ? MTPHeadLast : MTPHeadNone);
    auto            s       = h->stream;
    auto            b       = h->b;
    constexpr float epsilon = 1e-6f;
    check(hipEventRecord(h->input, nullptr));
    check(hipStreamWaitEvent(s, h->input, 0));
    if (device_token) {
        device_embedding<<<8, 256, 0, s>>>(h->embedding, device_token, b->embed);
    } else {
        embedding(h->embedding, token, b->embed, s);
    }
    rms_norm_hip(b->embed, h->v[MTPENorm], b->concat, 2048, epsilon, s);
    rms_norm_hip(hidden, h->v[MTPHNorm], b->concat + 2048, 2048, epsilon, s);
    h->mm(h->m[MTPEH], b->concat, b->x);
    rms_norm_hip(b->x, h->v[MTPAttnNorm], b->norm, 2048, epsilon, s);
    h->mm(h->m[MTPQ], b->norm, b->q);
    h->mm(h->m[MTPK], b->norm, b->k);
    h->mm(h->m[MTPV], b->norm, b->v);
    mtp_attention::run(b->q, b->k, b->v, h->v[MTPQueryNorm], h->v[MTPKeyNorm], position, position - h->origin,
                       h->cache_capacity, h->kc, h->vc, b->mixed, h->workspace, s);
    h->mm(h->m[MTPO], b->mixed, b->update);
    residual_add(b->x, b->update, 2048, s);
    rms_norm_hip(b->x, h->v[MTPPostNorm], b->norm, 2048, epsilon, s);
    h->mm(h->m[MTPRouter], b->norm, b->router);
    route_topk_hip_fused(b->router, b->ids, b->weights, 256, 8, s);
    h->experts(MTPExpertGate, b->norm, b->eg, false);
    h->experts(MTPExpertUp, b->norm, b->eu, false);
    silu_product(b->eg, b->eu, b->ea, 4096, s);
    h->experts(MTPExpertDown, b->ea, b->eo, true);
    h->mm(h->m[MTPSharedGate], b->norm, b->sg);
    h->mm(h->m[MTPSharedUp], b->norm, b->su);
    silu_product(b->sg, b->su, b->sa, 512, s);
    h->mm(h->m[MTPSharedDown], b->sa, b->so);
    h->mm(h->m[MTPSharedRouter], b->norm, b->gate);
    combine_experts_hip(b->x, b->eo, b->weights, b->so, b->gate, 2048, 8, s);
    rms_norm_hip(b->x, h->v[MTPHeadNorm], out_hidden, 2048, epsilon, s);
    if (logits) {
        h->draft_head(out_hidden, logits, 1, false);
    }
    if (argmax) {
        if (h->head.rows == gung88::vocabulary) {
            gung88::select(logits, h->head.rows, argmax, &h->b->head_selection, s);
        } else {
            argmax_kernel<<<1, 256, 0, s>>>(logits, h->head.rows, argmax);
        }
    }
    h->stats_publish(false);
    check(hipGetLastError());
    check(hipEventRecord(h->output, s));
    check(hipStreamWaitEvent(nullptr, h->output, 0));
    ++h->position;
}
}  // namespace

void mtp_step(MTPHandle * h, int t, int p, const float * x, float * y, float * l, int * a) {
    step(h, t, nullptr, p, x, y, l, a);
}

void mtp_step_device(MTPHandle * h, const int * t, int p, const float * x, float * y, float * l, int * a) {
    require(t, "missing device token");
    step(h, 0, t, p, x, y, l, a);
}

void mtp_batch_device(MTPHandle *   h,
                      const int *   tokens,
                      int           position,
                      const float * hidden,
                      int           rows,
                      float *       out,
                      float *       logits,
                      int *         argmax,
                      MTPHeadMode   mode) {
    require(h && h->ready && tokens && hidden && out, "MTP batch missing handle/input/output");
    require(rows >= 1 && rows <= 4, "MTP batch rows must be 1..4");
    require(position == h->position && position - h->origin <= h->capacity - rows && position <= 262144 - rows,
            "MTP batch must append contiguous rows within capacity");
    require(mode == MTPHeadNone || mode == MTPHeadLast || mode == MTPHeadAll, "invalid MTP head mode");
    require(mode == MTPHeadNone ? !logits && !argmax : logits != nullptr, "MTP batch head outputs mismatch");
    h->stats_prepare(rows, position, mode);
    auto            b   = h->batch;
    auto            s   = h->stream;
    constexpr float eps = 1e-6f;
    check(hipEventRecord(h->input, nullptr));
    check(hipStreamWaitEvent(s, h->input, 0));
    snapshot_batch<<<rows * 8, 256, 0, s>>>(tokens, hidden, rows, b);
    for (int t = 0; t < rows; ++t) {
        device_embedding<<<8, 256, 0, s>>>(h->embedding, b->tokens + t, b->embed + t * 2048);
        rms_norm_hip(b->embed + t * 2048, h->v[MTPENorm], b->concat + t * 4096, 2048, eps, s);
        rms_norm_hip(b->hidden + t * 2048, h->v[MTPHNorm], b->concat + t * 4096 + 2048, 2048, eps, s);
    }
    h->batch_mm(h->m[MTPEH], b->concat, b->x, rows);
    for (int t = 0; t < rows; ++t) {
        rms_norm_hip(b->x + t * 2048, h->v[MTPAttnNorm], b->norm + t * 2048, 2048, eps, s);
    }
    h->batch_mm(h->m[MTPQ], b->norm, b->q, rows);
    h->batch_mm(h->m[MTPK], b->norm, b->k, rows);
    h->batch_mm(h->m[MTPV], b->norm, b->v, rows);
    for (int t = 0; t < rows; ++t) {
        mtp_attention::run(b->q + t * 8192, b->k + t * 512, b->v + t * 512, h->v[MTPQueryNorm], h->v[MTPKeyNorm],
                           position + t, position - h->origin + t, h->cache_capacity, h->kc, h->vc, b->mixed + t * 4096,
                           h->workspace, s);
    }
    h->batch_mm(h->m[MTPO], b->mixed, b->update, rows);
    residual_add(b->x, b->update, rows * 2048, s);
    for (int t = 0; t < rows; ++t) {
        rms_norm_hip(b->x + t * 2048, h->v[MTPPostNorm], b->norm + t * 2048, 2048, eps, s);
    }
    h->batch_mm(h->m[MTPRouter], b->norm, b->router, rows);
    for (int t = 0; t < rows; ++t) {
        route_topk_hip_fused(b->router + t * 256, b->ids + t * 8, b->weights + t * 8, 256, 8, s);
    }
    m4::compact(b->ids, &b->control, 256, &b->expert_union, s);
    h->batch_mm(h->m[MTPExpertGate], b->norm, b->eg, rows, true);
    h->batch_mm(h->m[MTPExpertUp], b->norm, b->eu, rows, true);
    silu_product(b->eg, b->eu, b->ea, rows * 4096, s);
    h->batch_mm(h->m[MTPExpertDown], b->ea, b->eo, rows, true, true);
    h->batch_mm(h->m[MTPSharedGate], b->norm, b->sg, rows);
    h->batch_mm(h->m[MTPSharedUp], b->norm, b->su, rows);
    silu_product(b->sg, b->su, b->sa, rows * 512, s);
    h->batch_mm(h->m[MTPSharedDown], b->sa, b->so, rows);
    h->batch_mm(h->m[MTPSharedRouter], b->norm, b->gate, rows);
    for (int t = 0; t < rows; ++t) {
        combine_experts_hip(b->x + t * 2048, b->eo + t * 16384, b->weights + t * 8, b->so + t * 2048, b->gate + t, 2048,
                            8, s);
        rms_norm_hip(b->x + t * 2048, h->v[MTPHeadNorm], out + t * 2048, 2048, eps, s);
    }
    if (mode == MTPHeadLast) {
        h->draft_head(out + (rows - 1) * 2048, logits, 1, false);
    }
    if (mode == MTPHeadAll) {
        h->draft_head(out, logits, rows, true);
    }
    if (argmax) {
        int heads = mode == MTPHeadAll ? rows : 1;
        for (int t = 0; t < heads; ++t) {
            if (h->head.rows == gung88::vocabulary) {
                gung88::select(logits + size_t(t) * h->head.rows, h->head.rows, argmax + t, &h->b->head_selection, s);
            } else {
                argmax_kernel<<<1, 256, 0, s>>>(logits + size_t(t) * h->head.rows, h->head.rows, argmax + t);
            }
        }
    }
    h->stats_publish(true);
    check(hipGetLastError());
    check(hipEventRecord(h->output, s));
    check(hipStreamWaitEvent(nullptr, h->output, 0));
    h->position += rows;
}

void mtp_rewind(MTPHandle * h, int position) {
    require(h && position >= h->origin && position <= h->position, "invalid MTP rewind");
    h->position = position;
}

void mtp_reset(MTPHandle * h, int first_position) {
    require(h && first_position >= 0 && first_position < 262144, "invalid MTP history origin");
    h->origin = h->position = first_position;
    h->stats_size           = 0;
}

size_t mtp_stats_count(const MTPHandle * h) {
    require(h, "null MTP stats handle");
    return h->stats_size;
}

void mtp_stats_read(MTPHandle * h, MTPStats * records, size_t capacity) {
    require(h && capacity >= h->stats_size && (records || !h->stats_size), "invalid MTP stats output/capacity");
    check(hipStreamSynchronize(h->stream));
    if (!h->stats_size) {
        return;
    }
    check(hipMemcpy(h->union_readback.data(), h->union_log, h->stats_size * sizeof(int), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < h->stats_size; ++i) {
        MTPStats r    = h->stats[i];
        r.union_count = h->union_readback[i];
        require(r.union_count >= 8 && r.union_count <= 8 * r.rows, "invalid recorded MTP expert union");
        r.expert_bytes                   = h->expert_slice_bytes * uint64_t(r.union_count);
        r.logical_major_projection_bytes = r.dense_bytes + r.expert_bytes + r.head_bytes;
        records[i]                       = r;
    }
}

void mtp_sync(MTPHandle * h) {
    require(h, "null MTP handle");
    check(hipStreamSynchronize(h->stream));
}

void mtp_destroy(MTPHandle * h) {
    std::unique_ptr<MTPHandle> owner(h);
    if (h) {
        check(hipStreamSynchronize(h->stream));
    }
}
}  // namespace gungnir

namespace {
thread_local std::string mtp_error;

template <class F> int guard(F f) {
    try {
        f();
        mtp_error.clear();
        return 0;
    } catch (const std::exception & e) {
        mtp_error = e.what();
        return -1;
    }
}

gungnir::MTPHandle * handle(void * p) {
    return static_cast<gungnir::MTPHandle *>(p);
}
}  // namespace

extern "C" {
int g_mtp_configure_draft_vocab(void * h, int limit, const int * controls, int count) {
    return guard([&] { gungnir::mtp_configure_draft_vocab(handle(h), limit, controls, count); });
}

const char * g_mtp_last_error() {
    return mtp_error.c_str();
}

int g_mtp_create(int n, void ** p) {
    return guard([&] {
        if (!p) {
            throw std::invalid_argument("missing MTP handle output");
        }
        *p = gungnir::mtp_create(n);
    });
}

int g_mtp_matrix(void * h, int r, gungnir::Matrix m) {
    return guard([&] { gungnir::mtp_set_matrix(handle(h), r, m); });
}

int g_mtp_vector(void * h, int r, const float * p) {
    return guard([&] { gungnir::mtp_set_vector(handle(h), r, p); });
}

int g_mtp_finalize(void * h, gungnir::Matrix e, gungnir::Matrix o, const float * n) {
    return guard([&] { gungnir::mtp_finalize(handle(h), e, o, n); });
}

int g_mtp_step(void * h, int t, int p, const float * x, float * y, float * l, int * a) {
    return guard([&] { gungnir::mtp_step(handle(h), t, p, x, y, l, a); });
}

int g_mtp_step_device(void * h, const int * t, int p, const float * x, float * y, float * l, int * a) {
    return guard([&] { gungnir::mtp_step_device(handle(h), t, p, x, y, l, a); });
}

int g_mtp_rewind(void * h, int p) {
    return guard([&] { gungnir::mtp_rewind(handle(h), p); });
}

int g_mtp_reset(void * h) {
    return g_mtp_reset_at(h, 0);
}

int g_mtp_reset_at(void * h, int p) {
    return guard([&] { gungnir::mtp_reset(handle(h), p); });
}

int g_mtp_sync(void * h) {
    return guard([&] { gungnir::mtp_sync(handle(h)); });
}

int g_mtp_destroy(void * h) {
    return guard([&] { gungnir::mtp_destroy(handle(h)); });
}

int g_mtp_batch_device(void *        h,
                       const int *   t,
                       int           p,
                       const float * x,
                       int           n,
                       float *       y,
                       float *       l,
                       int *         a,
                       int           mode) {
    return guard(
        [&] { gungnir::mtp_batch_device(handle(h), t, p, x, n, y, l, a, static_cast<gungnir::MTPHeadMode>(mode)); });
}

int g_mtp_batch_resources(int * counts, size_t * sizes) {
    return guard([&] {
        if (!counts || !sizes) {
            throw std::invalid_argument("null batch resource output");
        }
        auto r    = gungnir::mtp_batch_resources();
        counts[0] = r.max_rows;
        counts[1] = r.bf16_threads;
        counts[2] = r.registers;
        sizes[0]  = r.shared_bytes;
        sizes[1]  = r.local_bytes;
        sizes[2]  = r.scratch_bytes;
    });
}

int g_mtp_stats_count(void * h, size_t * count) {
    return guard([&] {
        if (!count) {
            throw std::invalid_argument("null MTP stats count output");
        }
        *count = gungnir::mtp_stats_count(handle(h));
    });
}

int g_mtp_stats_read(void * h, gungnir::MTPStats * records, size_t capacity) {
    return guard([&] { gungnir::mtp_stats_read(handle(h), records, capacity); });
}
}
