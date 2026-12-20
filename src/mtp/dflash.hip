#include "dflash.hpp"
#include "prefill_wmma.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace gungnir {
namespace {

void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("dflash: ") + hipGetErrorString(e));
    }
}

void require(bool ok, const char * msg) {
    if (!ok) {
        throw std::invalid_argument(msg);
    }
}

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        x += __shfl_xor(x, m, 32);
    }
    return x;
}

__device__ __forceinline__ float wave_max(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        x = fmaxf(x, __shfl_xor(x, m, 32));
    }
    return x;
}

// Generic row-major RMSNorm -> optional F32 + optional BF16 (handles any dim % 32 == 0).
__global__ __launch_bounds__(256) void rms_norm_generic_kernel(const float * __restrict__ x,
                                                               const float * __restrict__ w,
                                                               float * __restrict__ y_f32,
                                                               uint16_t * __restrict__ y_bf16,
                                                               int   dim,
                                                               float eps) {
    __shared__ float partial[8];
    const int        row  = int(blockIdx.x);
    const int        tid  = int(threadIdx.x);
    const int        lane = tid & 31;
    const int        wid  = tid >> 5;
    const float *    xr   = x + size_t(row) * dim;
    float            sum  = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = xr[i];
        sum           = fmaf(v, v, sum);
    }
    sum = wave_sum(sum);
    if (lane == 0) {
        partial[wid] = sum;
    }
    __syncthreads();
    sum            = wave_sum(lane < 8 ? partial[lane] : 0.0f);
    const float sc = rsqrtf(sum / float(dim) + eps);
    for (int i = tid; i < dim; i += 256) {
        const float y = (sc * xr[i]) * (w ? w[i] : 1.0f);
        if (y_f32) {
            y_f32[size_t(row) * dim + i] = y;
        }
        if (y_bf16) {
            y_bf16[size_t(row) * dim + i] = prefill_fast::f32_to_bf16_rne(y);
        }
    }
}

// Initialize block tokens [anchor, mask, mask, ...] and lookup embeddings (F32 or Q8_0) + inject target feature vector.
__global__ __launch_bounds__(256) void init_block_tokens_kernel(Matrix emb,
                                                                const int * __restrict__ anchor,
                                                                int mask_id,
                                                                int block_size,
                                                                int hidden_dim,
                                                                const float * __restrict__ ctx_proj,
                                                                float * __restrict__ x_out,
                                                                int * __restrict__ draft_tokens) {
    const int r   = int(blockIdx.y);
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (r >= block_size || col >= hidden_dim) {
        return;
    }
    const int tok = (r == 0) ? *anchor : mask_id;
    if (col == 0) {
        draft_tokens[r] = tok;
    }
    float e = 0.0f;
    if (emb.type == 0) {
        e = static_cast<const float *>(emb.data)[size_t(tok) * hidden_dim + col];
    } else if (emb.type == 8) {
        const unsigned char * p =
            static_cast<const unsigned char *>(emb.data) + (size_t(tok) * (hidden_dim / 32) + (col >> 5)) * 34;
        const float d = __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
        e             = d * float(reinterpret_cast<const int8_t *>(p + 2)[col & 31]);
    }
    // Inject projected target context features into every slot of the diffusion block.
    x_out[size_t(r) * hidden_dim + col] = e + (ctx_proj ? ctx_proj[col] : 0.0f);
}

// Bidirectional block self-attention for block_size <= 16 (with optional Q/K RMSNorm + RoPE).
// Grid: (num_heads, block_size), Block: 256 (head_dim <= 256).
__global__ __launch_bounds__(256) void dflash_bidir_attn_kernel(const float * __restrict__ q,
                                                                const float * __restrict__ k,
                                                                const float * __restrict__ v,
                                                                const float * __restrict__ qn,
                                                                const float * __restrict__ kn,
                                                                float * __restrict__ out,
                                                                int   block_size,
                                                                int   num_heads,
                                                                int   kv_heads,
                                                                int   head_dim,
                                                                int   base_pos,
                                                                float rope_base,
                                                                float eps) {
    __shared__ float q_s[256];
    __shared__ float k_s[16][256];
    __shared__ float sc_s[16];
    __shared__ float red[8];

    const int   h          = int(blockIdx.x);
    const int   r          = int(blockIdx.y);
    const int   tid        = int(threadIdx.x);
    const int   lane       = tid & 31;
    const int   wid        = tid >> 5;
    const int   group      = num_heads / kv_heads;
    const int   kvh        = h / group;
    const int   q_str      = num_heads * head_dim;
    const int   kv_str     = kv_heads * head_dim;
    const float inv_sqrt_d = rsqrtf(float(head_dim));

    auto norm_rope_vec = [&](const float * src, const float * nw, int pos, float * dst) {
        float val = (tid < head_dim) ? src[tid] : 0.0f;
        if (nw) {
            float s = wave_sum(val * val);
            if (lane == 0) {
                red[wid] = s;
            }
            __syncthreads();
            s = wave_sum(lane < 8 ? red[lane] : 0.0f);
            if (tid < head_dim) {
                val = (rsqrtf(s / float(head_dim) + eps) * val) * nw[tid];
            }
        }
        if (tid < head_dim) {
            dst[tid] = val;
        }
        __syncthreads();
        const int half = head_dim >> 1;
        if (tid < half) {
            const float theta = float(pos) * powf(rope_base, -2.0f * float(tid) / float(head_dim));
            float       sn, cs;
            sincosf(theta, &sn, &cs);
            const float x0  = dst[tid];
            const float x1  = dst[tid + half];
            dst[tid]        = x0 * cs - x1 * sn;
            dst[tid + half] = x0 * sn + x1 * cs;
        }
        __syncthreads();
    };

    norm_rope_vec(q + size_t(r) * q_str + h * head_dim, qn, base_pos + r, q_s);
    for (int t = 0; t < block_size; ++t) {
        norm_rope_vec(k + size_t(t) * kv_str + kvh * head_dim, kn, base_pos + t, k_s[t]);
    }

    // Bidirectional attention scores over all t in [0, block_size).
    for (int t = 0; t < block_size; ++t) {
        float prod = (tid < head_dim) ? (q_s[tid] * k_s[t][tid]) : 0.0f;
        prod       = wave_sum(prod);
        if (lane == 0) {
            red[wid] = prod;
        }
        __syncthreads();
        prod = wave_sum(lane < 8 ? red[lane] : 0.0f);
        if (tid == 0) {
            sc_s[t] = prod * inv_sqrt_d;
        }
        __syncthreads();
    }

    // Softmax over sc_s[0..block_size-1] (wave 0).
    if (tid < 32) {
        const float sv  = (tid < block_size) ? sc_s[tid] : -INFINITY;
        const float mx  = wave_max(sv);
        const float ex  = (tid < block_size) ? expf(sv - mx) : 0.0f;
        const float sum = wave_sum(ex);
        if (tid < block_size) {
            sc_s[tid] = ex / sum;
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        float acc = 0.0f;
        for (int t = 0; t < block_size; ++t) {
            acc = fmaf(sc_s[t], v[size_t(t) * kv_str + kvh * head_dim + tid], acc);
        }
        out[size_t(r) * q_str + h * head_dim + tid] = acc;
    }
}

__global__ __launch_bounds__(256) void dflash_silu_mul_bf16_kernel(const float * __restrict__ gate,
                                                                   const float * __restrict__ up,
                                                                   uint16_t * __restrict__ out_bf16,
                                                                   int count) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < count) {
        const float g = gate[i];
        out_bf16[i]   = prefill_fast::f32_to_bf16_rne((g / (1.0f + expf(-g))) * up[i]);
    }
}

__global__ __launch_bounds__(256) void dflash_argmax_slots_kernel(const float * __restrict__ logits,
                                                                  int vocab,
                                                                  int block_size,
                                                                  int * __restrict__ draft_tokens) {
    __shared__ float vals[256];
    __shared__ int   ids[256];
    const int        r = int(blockIdx.x) + 1;  // slots 1..block_size-1 (slot 0 stays anchor!)
    if (r >= block_size) {
        return;
    }
    const int     tid  = int(threadIdx.x);
    const float * row  = logits + size_t(r) * vocab;
    float         best = -INFINITY;
    int           id   = INT_MAX;
    for (int i = tid; i < vocab; i += 256) {
        const float v = row[i];
        if (v > best || (v == best && i < id)) {
            best = v;
            id   = i;
        }
    }
    vals[tid] = best;
    ids[tid]  = id;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (tid < d && (vals[tid + d] > vals[tid] || (vals[tid + d] == vals[tid] && ids[tid + d] < ids[tid]))) {
            vals[tid] = vals[tid + d];
            ids[tid]  = ids[tid + d];
        }
        __syncthreads();
    }
    if (tid == 0) {
        draft_tokens[r] = ids[0];
    }
}

}  // namespace

class DFlashHandle {
  public:
    DFlashConfig                    cfg;
    Matrix                          fc_proj{}, embedding{}, lm_head{};
    const float *                   hidden_norm = nullptr;
    const float *                   final_norm  = nullptr;
    std::vector<DFlashLayerWeights> layers;
    std::vector<bool>               layer_set;
    bool                            has_fc = false, ready = false;

    void *     slab     = nullptr;
    float *    ctx_proj = nullptr;
    float *    x        = nullptr;
    float *    q        = nullptr;
    float *    k        = nullptr;
    float *    v        = nullptr;
    float *    attn_out = nullptr;
    float *    gate     = nullptr;
    float *    up       = nullptr;
    float *    logits   = nullptr;
    uint16_t * act_bf16 = nullptr;

    ~DFlashHandle() {
        if (slab) {
            (void) hipFree(slab);
        }
    }
};

DFlashHandle * dflash_create(DFlashConfig cfg) {
    require(cfg.hidden_dim >= 32 && cfg.hidden_dim % 32 == 0 && cfg.num_layers >= 1 && cfg.num_layers <= 16 &&
                cfg.num_heads >= 1 && cfg.kv_heads >= 1 && cfg.num_heads % cfg.kv_heads == 0 && cfg.head_dim >= 32 &&
                cfg.head_dim <= 256 && cfg.head_dim % 32 == 0 && cfg.intermediate_dim >= 32 &&
                cfg.intermediate_dim % 32 == 0 && cfg.block_size >= 2 && cfg.block_size <= 16 && cfg.vocab_size >= 1,
            "invalid DFlashConfig");
    auto h = std::make_unique<DFlashHandle>();
    h->cfg = cfg;
    h->layers.resize(size_t(cfg.num_layers));
    h->layer_set.assign(size_t(cfg.num_layers), false);

    size_t total = 0;
    auto   plan  = [&](size_t bytes) -> size_t {
        total      = (total + 255) & ~size_t(255);
        size_t off = total;
        total += bytes;
        return off;
    };
    const size_t B    = size_t(cfg.block_size);
    const size_t H    = size_t(cfg.hidden_dim);
    const size_t QD   = size_t(cfg.num_heads) * size_t(cfg.head_dim);
    const size_t KVD  = size_t(cfg.kv_heads) * size_t(cfg.head_dim);
    const size_t FF   = size_t(cfg.intermediate_dim);
    const size_t V    = size_t(cfg.vocab_size);
    const size_t maxK = std::max({ size_t(cfg.target_feat_dim), B * H, B * QD, B * FF });

    const size_t o_ctx = plan(H * 4);
    const size_t o_x   = plan(B * H * 4);
    const size_t o_q   = plan(B * QD * 4);
    const size_t o_k   = plan(B * KVD * 4);
    const size_t o_v   = plan(B * KVD * 4);
    const size_t o_ao  = plan(B * QD * 4);
    const size_t o_g   = plan(B * FF * 4);
    const size_t o_u   = plan(B * FF * 4);
    const size_t o_lg  = plan(B * V * 4);
    const size_t o_bf  = plan(maxK * 2);

    check(hipMalloc(&h->slab, total));
    auto * base = static_cast<uint8_t *>(h->slab);
    auto   at   = [&](size_t off) -> void * {
        return base + off;
    };
    h->ctx_proj = static_cast<float *>(at(o_ctx));
    h->x        = static_cast<float *>(at(o_x));
    h->q        = static_cast<float *>(at(o_q));
    h->k        = static_cast<float *>(at(o_k));
    h->v        = static_cast<float *>(at(o_v));
    h->attn_out = static_cast<float *>(at(o_ao));
    h->gate     = static_cast<float *>(at(o_g));
    h->up       = static_cast<float *>(at(o_u));
    h->logits   = static_cast<float *>(at(o_lg));
    h->act_bf16 = static_cast<uint16_t *>(at(o_bf));
    return h.release();
}

void dflash_set_feature_proj(DFlashHandle * h, Matrix fc_proj, const float * hidden_norm) {
    require(
        h && !h->ready && fc_proj.data && fc_proj.cols == h->cfg.target_feat_dim && fc_proj.rows == h->cfg.hidden_dim,
        "invalid DFlash feature projection");
    h->fc_proj     = fc_proj;
    h->hidden_norm = hidden_norm;
    h->has_fc      = true;
}

void dflash_set_layer(DFlashHandle * h, int layer, DFlashLayerWeights w) {
    require(h && !h->ready && layer >= 0 && layer < h->cfg.num_layers, "invalid DFlash layer index");
    require(w.q_proj.data && w.k_proj.data && w.v_proj.data && w.o_proj.data && w.gate_proj.data && w.up_proj.data &&
                w.down_proj.data,
            "missing DFlash layer weight");
    h->layers[size_t(layer)]    = w;
    h->layer_set[size_t(layer)] = true;
}

void dflash_finalize(DFlashHandle * h, Matrix embedding, Matrix lm_head, const float * final_norm) {
    require(h && !h->ready && embedding.data && lm_head.data, "invalid DFlash finalize");
    for (int i = 0; i < h->cfg.num_layers; ++i) {
        require(h->layer_set[size_t(i)], "missing DFlash layer before finalize");
    }
    h->embedding  = embedding;
    h->lm_head    = lm_head;
    h->final_norm = final_norm;
    h->ready      = true;
}

void dflash_draft_block(DFlashHandle * h,
                        const int *    d_anchor_token,
                        const float *  d_target_feats,
                        int            base_position,
                        int *          d_draft_tokens,
                        float *        d_draft_logits,
                        hipStream_t    stream) {
    require(h && h->ready && d_anchor_token && d_draft_tokens, "invalid DFlash draft call");
    const auto & c = h->cfg;
    const int    B = c.block_size;

    // 1. Optional target hidden feature projection -> ctx_proj[hidden_dim].
    float * ctx = nullptr;
    if (h->has_fc && d_target_feats) {
        rms_norm_generic_kernel<<<1, 256, 0, stream>>>(d_target_feats, h->hidden_norm, nullptr, h->act_bf16,
                                                       c.target_feat_dim, c.rms_eps);
        prefill_fast::dense_gemm_bf16(h->fc_proj, h->act_bf16, h->ctx_proj, 1, nullptr, stream);
        ctx = h->ctx_proj;
    }

    // 2. Build parallel diffusion block [anchor, MASK, ..., MASK] + inject target context.
    init_block_tokens_kernel<<<dim3((c.hidden_dim + 255) / 256, B), 256, 0, stream>>>(
        h->embedding, d_anchor_token, c.mask_token_id, B, c.hidden_dim, ctx, h->x, d_draft_tokens);

    // 3. Shallow N-layer bidirectional block-diffusion stack (parallel across all B tokens!).
    const int q_dim = c.num_heads * c.head_dim;
    for (int i = 0; i < c.num_layers; ++i) {
        const auto & l = h->layers[size_t(i)];
        rms_norm_generic_kernel<<<B, 256, 0, stream>>>(h->x, l.attn_norm, nullptr, h->act_bf16, c.hidden_dim,
                                                       c.rms_eps);
        prefill_fast::dense_gemm_bf16(l.q_proj, h->act_bf16, h->q, B, nullptr, stream);
        prefill_fast::dense_gemm_bf16(l.k_proj, h->act_bf16, h->k, B, nullptr, stream);
        prefill_fast::dense_gemm_bf16(l.v_proj, h->act_bf16, h->v, B, nullptr, stream);
        dflash_bidir_attn_kernel<<<dim3(c.num_heads, B), 256, 0, stream>>>(
            h->q, h->k, h->v, l.q_norm, l.k_norm, h->attn_out, B, c.num_heads, c.kv_heads, c.head_dim, base_position,
            c.rope_base, c.rms_eps);
        prefill_fast::cast_f32_to_bf16(h->attn_out, h->act_bf16, B * q_dim, stream);
        prefill_fast::dense_gemm_bf16<1>(l.o_proj, h->act_bf16, h->x, B, nullptr, stream);

        rms_norm_generic_kernel<<<B, 256, 0, stream>>>(h->x, l.ffn_norm, nullptr, h->act_bf16, c.hidden_dim, c.rms_eps);
        prefill_fast::dense_gemm_bf16(l.gate_proj, h->act_bf16, h->gate, B, nullptr, stream);
        prefill_fast::dense_gemm_bf16(l.up_proj, h->act_bf16, h->up, B, nullptr, stream);
        const int ff_elems = B * c.intermediate_dim;
        dflash_silu_mul_bf16_kernel<<<(ff_elems + 255) / 256, 256, 0, stream>>>(h->gate, h->up, h->act_bf16, ff_elems);
        prefill_fast::dense_gemm_bf16<1>(l.down_proj, h->act_bf16, h->x, B, nullptr, stream);
    }

    // 4. Final norm + shared LM head + parallel argmax over slots 1..B-1!
    rms_norm_generic_kernel<<<B, 256, 0, stream>>>(h->x, h->final_norm, nullptr, h->act_bf16, c.hidden_dim, c.rms_eps);
    float * lg = d_draft_logits ? d_draft_logits : h->logits;
    prefill_fast::dense_gemm_bf16(h->lm_head, h->act_bf16, lg, B, nullptr, stream);
    dflash_argmax_slots_kernel<<<B - 1, 256, 0, stream>>>(lg, c.vocab_size, B, d_draft_tokens);
    check(hipGetLastError());
}

void dflash_destroy(DFlashHandle * h) {
    delete h;
}

}  // namespace gungnir
