#include "backend.hpp"
#include "engine.hpp"
#include "m4_trunk.hpp"
#include "m4_verify.hpp"
#include "megakernel.hpp"
#include "mtp.hpp"
#include "prefill.hpp"
#include "qwen4_engine.hpp"
#include "repack.hpp"
#include "weight_upload.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace gungnir {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void hip_check(hipError_t e, const char * what) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
    }
}

__global__ void argmax_f32_kernel(const float * logits, int n, int * out) {
    __shared__ float vals[256];
    __shared__ int   ids[256];
    const int        t    = threadIdx.x;
    float            best = -INFINITY;
    int              id   = 0x7fffffff;
    for (int i = t; i < n; i += 256) {
        const float v = logits[i];
        if (v > best || (v == best && i < id)) {
            best = v;
            id   = i;
        }
    }
    vals[t] = best;
    ids[t]  = id;
    __syncthreads();
    for (int d = 128; d > 0; d >>= 1) {
        if (t < d && (vals[t + d] > vals[t] || (vals[t + d] == vals[t] && ids[t + d] < ids[t]))) {
            vals[t] = vals[t + d];
            ids[t]  = ids[t + d];
        }
        __syncthreads();
    }
    if (t == 0) {
        *out = ids[0];
    }
}

struct DeviceBuf {
    void * ptr   = nullptr;
    size_t bytes = 0;
};

}  // namespace

struct Engine::Impl {
    EngineConfig                        cfg;
    GGUFFile                            gguf;
    Tokenizer                           tok;
    std::unique_ptr<qwen4::Qwen4Engine> qwen4;
    int                                 dim        = 2048;
    int                                 vocab      = 248320;
    int                                 experts    = 256;
    int                                 topk       = 8;
    int                                 ff         = 512;
    int                                 shared_ff  = 512;
    int                                 qkv_width  = 8192;
    int                                 val_width  = 4096;
    int                                 attn_width = 4096;
    int                                 kv_width   = 512;
    GDNConfig                           gdn_cfg{};
    AttentionConfig                     attn_cfg{};

    uint8_t *              device_weights  = nullptr;
    size_t                 allocated_bytes = 0;
    std::vector<DeviceBuf> owned;
    std::vector<DeviceBuf> state_buffers;

    Matrix        embedding{};
    Matrix        head{};
    const float * output_norm = nullptr;

    MKHandle *      mk        = nullptr;
    PrefillHandle * prefiller = nullptr;
    MK4Handle *     trunk     = nullptr;
    MTPHandle *     predictor = nullptr;
    bool            mtp_ready = false;

    float *          d_logits         = nullptr;
    int *            d_argmax         = nullptr;
    float *          d_hidden_history = nullptr;  // [capacity, 2048]
    int *            d_prompt_tokens  = nullptr;  // [capacity]
    int *            d_catchup_tokens = nullptr;  // [4]
    float *          d_mtp_hidden     = nullptr;  // [4, 2048]
    float *          d_mtp_logits     = nullptr;  // [4, vocab]
    int *            d_mtp_argmax     = nullptr;  // [4]
    float *          d_trunk_hidden   = nullptr;  // [speculative_slots, 4, 2048]
    float *          d_multi_hidden   = nullptr;  // [16, 2048] for shared multi-slot verify
    int *            d_trunk_argmax   = nullptr;  // [4]
    int *            d_multi_argmax   = nullptr;  // [16]
    M4Verification * d_verify         = nullptr;
    int *            d_batch          = nullptr;
    int              consumed[16]{};
    M4Verification   previous[16]{};
    bool             can_speculate[16]{};
    int              speculative_slots = 1;
    BatchMemory      memory{};

    void check_allocation(size_t bytes) const {
        if (cfg.memory_cap_bytes && (bytes > cfg.memory_cap_bytes || allocated_bytes > cfg.memory_cap_bytes - bytes)) {
            throw std::runtime_error("GPU memory cap exceeded: need at least " +
                                     std::to_string(allocated_bytes + bytes) + " bytes; reduce --parallel or --ctx");
        }
        size_t free_b = 0, total_b = 0;
        hip_check(hipMemGetInfo(&free_b, &total_b), "hipMemGetInfo");
        if (bytes > free_b || cfg.memory_reserve_bytes > free_b - bytes) {
            throw std::runtime_error("insufficient free GPU memory respecting reserve");
        }
    }

    void * alloc_bytes(size_t bytes, bool zero = false) {
        check_allocation(bytes);
        void * p = nullptr;
        hip_check(hipMalloc(&p, bytes), "hipMalloc");
        owned.push_back({ p, bytes });
        allocated_bytes += bytes;
        if (zero) {
            hip_check(hipMemset(p, 0, bytes), "hipMemset");
        }
        return p;
    }

    template <typename T> T * alloc(size_t count, bool zero = false) {
        return static_cast<T *>(alloc_bytes(count * sizeof(T), zero));
    }

    const float * raw_f32(const std::string & name, const std::vector<uint64_t> & expected) const {
        const auto & t = gguf.tensor(name);
        if (t.type != GGML_TYPE_F32 || t.dims != expected) {
            throw std::runtime_error("GGUF F32 tensor shape/type mismatch: " + name);
        }
        return reinterpret_cast<const float *>(device_weights + t.offset);
    }

    Matrix mat(const std::string & name, const std::vector<uint64_t> & expected) const {
        const auto & t = gguf.tensor(name);
        if (t.dims != expected) {
            throw std::runtime_error("GGUF matrix shape mismatch: " + name);
        }
        const int cols = static_cast<int>(expected[0]);
        const int rows = expected.size() > 1 ? static_cast<int>(expected[1]) : 1;
        const int nexp = expected.size() > 2 ? static_cast<int>(expected[2]) : 1;
        return Matrix{ device_weights + t.offset,
                       static_cast<int>(t.type),
                       cols,
                       rows,
                       nexp,
                       static_cast<size_t>(t.nbytes / static_cast<uint64_t>(nexp)) };
    }

    ~Impl() {
        (void) hipDeviceSynchronize();
        if (predictor) {
            mtp_destroy(predictor);
        }
        if (trunk) {
            mk4_destroy(trunk);
        }
        if (prefiller) {
            prefill_destroy(prefiller);
        }
        if (mk) {
            mk_destroy(mk);
        }
        for (auto it = owned.rbegin(); it != owned.rend(); ++it) {
            (void) hipFree(it->ptr);
        }
    }

    void init() {
        if (cfg.parallel < 1 || cfg.parallel > 16 || cfg.max_batch_rows < 1 || cfg.max_batch_rows > 16 ||
            cfg.prefill_chunk < 1 || cfg.prefill_chunk > 262144 || (cfg.batch_cooperative && cfg.parallel == 1)) {
            throw std::invalid_argument(
                "parallel and max-batch-rows must be 1..16, prefill-chunk 1..262144; batch-cooperative needs parallel "
                "> 1");
        }
        if (cfg.speculative_slots < 1) {
            throw std::invalid_argument("speculative-slots must be positive");
        }
        speculative_slots = std::min(cfg.speculative_slots, cfg.parallel);
        if (cfg.capacity < 256 || cfg.capacity % 256 != 0 || cfg.capacity > 262144) {
            throw std::invalid_argument("capacity must be a multiple of 256 in [256, 262144]");
        }
        gguf                   = GGUFFile(cfg.model_path);
        const std::string arch = gguf.kv_string("general.architecture");
        if (arch != "qwen35moe" && arch != "qwen4exp") {
            throw std::runtime_error("unsupported GGUF architecture: " + arch + " (expected qwen35moe or qwen4exp)");
        }
        if (arch == "qwen35moe" && !gguf.is_single_file()) {
            throw std::runtime_error("qwen35moe requires a single GGUF weight file");
        }

        if (!cfg.tokenizer_path.empty()) {
            tok = Tokenizer::from_file(cfg.tokenizer_path, &gguf);
        } else {
            tok = Tokenizer::from_gguf(gguf);
        }

        if (!cfg.dflash2_path.empty() && (arch != "qwen4exp" || !cfg.enable_mtp)) {
            throw std::invalid_argument("DFlash2 requires Qwen4 M4");
        }
        if (arch == "qwen4exp") {
            if (cfg.batch_cooperative) {
                throw std::invalid_argument("Qwen4 batching requires graph dispatch");
            }
            qwen4 = std::make_unique<qwen4::Qwen4Engine>(cfg, std::move(gguf), std::move(tok));
            return;
        }

        dim        = static_cast<int>(gguf.kv("qwen35moe.embedding_length").as_int());
        experts    = static_cast<int>(gguf.kv("qwen35moe.expert_count").as_int());
        topk       = static_cast<int>(gguf.kv("qwen35moe.expert_used_count").as_int());
        ff         = static_cast<int>(gguf.kv("qwen35moe.expert_feed_forward_length").as_int());
        shared_ff  = static_cast<int>(gguf.kv("qwen35moe.expert_shared_feed_forward_length").as_int());
        gdn_cfg    = { static_cast<int>(gguf.kv("qwen35moe.ssm.group_count").as_int()),
                       static_cast<int>(gguf.kv("qwen35moe.ssm.time_step_rank").as_int()),
                       static_cast<int>(gguf.kv("qwen35moe.ssm.state_size").as_int()),
                       static_cast<int>(gguf.kv("qwen35moe.ssm.conv_kernel").as_int()) };
        attn_cfg   = { static_cast<int>(gguf.kv("qwen35moe.attention.head_count").as_int()),
                       static_cast<int>(gguf.kv("qwen35moe.attention.head_count_kv").as_int()),
                       static_cast<int>(gguf.kv("qwen35moe.attention.key_length").as_int()),
                       static_cast<int>(gguf.kv("qwen35moe.rope.dimension_count").as_int()),
                       static_cast<float>(gguf.kv("qwen35moe.rope.freq_base").as_double()) };
        vocab      = static_cast<int>(gguf.tensor("token_embd.weight").dims[1]);
        qkv_width  = (2 * gdn_cfg.key_heads + gdn_cfg.value_heads) * gdn_cfg.head_dim;
        val_width  = gdn_cfg.value_heads * gdn_cfg.head_dim;
        attn_width = attn_cfg.query_heads * attn_cfg.head_dim;
        kv_width   = attn_cfg.kv_heads * attn_cfg.head_dim;

        if (dim != 2048 || experts != 256 || topk != 8 || ff != 512 || shared_ff != 512 || vocab != 248320) {
            throw std::runtime_error("unexpected qwen35moe model dimensions");
        }

        const uint64_t span      = gguf.payload_span_bytes();
        device_weights           = static_cast<uint8_t *>(alloc_bytes(static_cast<size_t>(span)));
        memory.weights           = span;
        upload_weight_bank(gguf, device_weights, span);

        embedding   = mat("token_embd.weight", { uint64_t(dim), uint64_t(vocab) });
        head        = mat("output.weight", { uint64_t(dim), uint64_t(vocab) });
        output_norm = raw_f32("output_norm.weight", { uint64_t(dim) });

        // Allocate shared per-layer state buffers (30 GDN + 10 attention).
        struct LayerState {
            bool   attention  = false;
            void * conv_state = nullptr;
            void * recurrent  = nullptr;
            void * kc         = nullptr;
            void * vc         = nullptr;
        };

        std::vector<LayerState> states(40);
        for (int i = 0; i < 40; ++i) {
            states[i].attention = ((i + 1) % 4 == 0);
            if (!states[i].attention) {
                const size_t conv_bytes = size_t(qkv_width) * (gdn_cfg.conv_width - 1) * sizeof(float);
                const size_t rec_bytes =
                    size_t(gdn_cfg.value_heads) * gdn_cfg.head_dim * gdn_cfg.head_dim * sizeof(float);
                states[i].conv_state = alloc_bytes(conv_bytes * cfg.parallel, true);
                states[i].recurrent  = alloc_bytes(rec_bytes * cfg.parallel, true);
                state_buffers.push_back({ states[i].conv_state, conv_bytes });
                state_buffers.push_back({ states[i].recurrent, rec_bytes });
            } else {
                const size_t kv_bytes = cfg.kv_q8 ? (size_t(kv_width / 256) * cfg.capacity * 272) :
                                                    (size_t(kv_width) * cfg.capacity * sizeof(uint16_t));
                states[i].kc          = alloc_bytes(kv_bytes * cfg.parallel, true);
                states[i].vc          = alloc_bytes(kv_bytes * cfg.parallel, true);
                state_buffers.push_back({ states[i].kc, kv_bytes });
                state_buffers.push_back({ states[i].vc, kv_bytes });
            }
        }

        memory.histories      = allocated_bytes - memory.weights;
        // Initialize M3 megakernel + standalone prefiller.
        mk                    = mk_create(cfg.capacity);
        int       pb          = std::min(cfg.prefill_block_rows, 4096);
        const int block_limit = cfg.parallel > 1 ? std::max(cfg.prefill_chunk, 1024) : cfg.capacity;
        while (pb > block_limit && pb > 64) {
            pb >>= 1;
        }
        prefiller = prefill_create(cfg.capacity, pb);
        prefill_set_attention_mode(prefiller, cfg.prefill_attn_mode);
        prefill_set_gdn_mode(prefiller, cfg.prefill_gdn_mode);
        prefill_set_kv_q8(prefiller, cfg.kv_q8);

        const bool want_mtp = cfg.enable_mtp && gguf.has_tensor("blk.40.nextn.eh_proj.weight");
        if (want_mtp || cfg.parallel > 1) {
            trunk = mk4_create_slots(cfg.capacity, want_mtp ? speculative_slots : 1);
        }

        auto set_layer_all = [&](int idx, bool is_attn) {
            mk_set_layer(mk, idx, is_attn);
            prefill_layer(prefiller, idx, is_attn);
            if (trunk) {
                mk4_set_layer(trunk, idx, is_attn);
            }
        };
        const int repack_dense_type = (cfg.repack_mode == "rq8")                                   ? repack::TypeRQ8 :
                                      (cfg.repack_mode == "mq4-dense" || cfg.repack_mode == "mq4") ? repack::TypeMQ4 :
                                                                                                     0;
        const int repack_head_type  = (cfg.repack_mode == "rq8") ? repack::TypeRQ8 :
                                      (cfg.repack_mode == "mq4") ? repack::TypeMQ4 :
                                                                   0;
        auto maybe_repack = [&](Matrix m, int target_type) -> Matrix {
            if (!target_type || m.type != 8 || m.experts != 1) {
                return m;
            }
            check_allocation(repack::repacked_bytes(m, target_type));
            void * dst       = nullptr;
            size_t out_bytes = 0;
            Matrix rm        = repack::repack_q8_matrix(m, target_type, dst, out_bytes);
            owned.push_back({ dst, out_bytes });
            allocated_bytes += out_bytes;
            memory.weights += out_bytes;
            return rm;
        };

        auto set_mat_all = [&](int idx, int role, Matrix m) {
            Matrix mr = maybe_repack(m, repack_dense_type);
            mk_set_matrix(mk, idx, role, mr);
            prefill_matrix(prefiller, idx, role, mr);
            if (trunk) {
                mk4_set_matrix(trunk, idx, role, mr);
            }
        };
        auto set_vec_all = [&](int idx, int role, void * p) {
            mk_set_vector(mk, idx, role, p);
            prefill_vector(prefiller, idx, role, p);
            if (trunk) {
                mk4_set_vector(trunk, idx, role, p);
            }
        };

        for (int i = 0; i < 40; ++i) {
            const bool        is_attn = states[i].attention;
            const std::string p       = "blk." + std::to_string(i) + ".";
            set_layer_all(i, is_attn);

            set_vec_all(i, AttnNorm, const_cast<float *>(raw_f32(p + "attn_norm.weight", { uint64_t(dim) })));
            set_vec_all(i, PostNorm, const_cast<float *>(raw_f32(p + "post_attention_norm.weight", { uint64_t(dim) })));

            if (!is_attn) {
                set_mat_all(i, Qkv, mat(p + "attn_qkv.weight", { uint64_t(dim), uint64_t(qkv_width) }));
                set_mat_all(i, GateZ, mat(p + "attn_gate.weight", { uint64_t(dim), uint64_t(val_width) }));
                set_mat_all(i, Alpha, mat(p + "ssm_alpha.weight", { uint64_t(dim), uint64_t(gdn_cfg.value_heads) }));
                set_mat_all(i, Beta, mat(p + "ssm_beta.weight", { uint64_t(dim), uint64_t(gdn_cfg.value_heads) }));
                set_mat_all(i, SOut, mat(p + "ssm_out.weight", { uint64_t(val_width), uint64_t(dim) }));
                set_vec_all(i, ConvWeight,
                            const_cast<float *>(raw_f32(p + "ssm_conv1d.weight",
                                                        { uint64_t(gdn_cfg.conv_width), uint64_t(qkv_width) })));
                set_vec_all(i, Dt, const_cast<float *>(raw_f32(p + "ssm_dt.bias", { uint64_t(gdn_cfg.value_heads) })));
                set_vec_all(i, Decay, const_cast<float *>(raw_f32(p + "ssm_a", { uint64_t(gdn_cfg.value_heads) })));
                set_vec_all(i, SsmNorm,
                            const_cast<float *>(raw_f32(p + "ssm_norm.weight", { uint64_t(gdn_cfg.head_dim) })));
                set_vec_all(i, ConvHistory, states[i].conv_state);
                set_vec_all(i, Recurrent, states[i].recurrent);
            } else {
                set_mat_all(i, Q, mat(p + "attn_q.weight", { uint64_t(dim), uint64_t(2 * attn_width) }));
                set_mat_all(i, K, mat(p + "attn_k.weight", { uint64_t(dim), uint64_t(kv_width) }));
                set_mat_all(i, V, mat(p + "attn_v.weight", { uint64_t(dim), uint64_t(kv_width) }));
                set_mat_all(i, O, mat(p + "attn_output.weight", { uint64_t(attn_width), uint64_t(dim) }));
                set_vec_all(i, QueryNorm,
                            const_cast<float *>(raw_f32(p + "attn_q_norm.weight", { uint64_t(attn_cfg.head_dim) })));
                set_vec_all(i, KeyNorm,
                            const_cast<float *>(raw_f32(p + "attn_k_norm.weight", { uint64_t(attn_cfg.head_dim) })));
                set_vec_all(i, KeyCache, states[i].kc);
                set_vec_all(i, ValueCache, states[i].vc);
            }

            set_mat_all(i, Router, mat(p + "ffn_gate_inp.weight", { uint64_t(dim), uint64_t(experts) }));
            set_mat_all(i, SharedRouter, mat(p + "ffn_gate_inp_shexp.weight", { uint64_t(dim) }));
            set_mat_all(i, ExpertGate,
                        mat(p + "ffn_gate_exps.weight", { uint64_t(dim), uint64_t(ff), uint64_t(experts) }));
            set_mat_all(i, ExpertUp, mat(p + "ffn_up_exps.weight", { uint64_t(dim), uint64_t(ff), uint64_t(experts) }));
            set_mat_all(i, ExpertDown,
                        mat(p + "ffn_down_exps.weight", { uint64_t(ff), uint64_t(dim), uint64_t(experts) }));
            set_mat_all(i, SharedGate, mat(p + "ffn_gate_shexp.weight", { uint64_t(dim), uint64_t(shared_ff) }));
            set_mat_all(i, SharedUp, mat(p + "ffn_up_shexp.weight", { uint64_t(dim), uint64_t(shared_ff) }));
            set_mat_all(i, SharedDown, mat(p + "ffn_down_shexp.weight", { uint64_t(shared_ff), uint64_t(dim) }));
        }

        Matrix target_head = maybe_repack(head, repack_head_type);
        if (repack_dense_type || repack_head_type) {
            hip_check(hipDeviceSynchronize(), "load-time weight repack sync");
        }
        mk_finalize(mk, embedding, target_head, output_norm);
        mk_set_kv_q8(mk, cfg.kv_q8);
        prefill_finalize(prefiller, embedding, target_head, output_norm);
        if (trunk) {
            mk4_finalize(trunk, embedding, target_head, output_norm);
            mk4_set_graph_mode(trunk, !cfg.batch_cooperative);
            if (cfg.batch_cooperative) {
                mk4_set_persistent(trunk, true);
            }
            mk4_set_kv_q8(trunk, cfg.kv_q8);
        }

        d_logits = alloc<float>(size_t(vocab) * cfg.parallel);
        d_argmax = alloc<int>(cfg.parallel);
        if (cfg.parallel > 1) {
            d_batch = alloc<int>(3 * 16);
            if (want_mtp && speculative_slots > 1) {
                alloc_scratch_hidden(1);
            }
        }

        if (want_mtp) {
            init_mtp();
        }
    }

    void init_mtp() {
        predictor           = mtp_create_slots(cfg.capacity, speculative_slots);
        const std::string p = "blk.40.";
        mtp_set_matrix(predictor, MTPEH, mat(p + "nextn.eh_proj.weight", { 4096, 2048 }));
        mtp_set_matrix(predictor, MTPQ, mat(p + "attn_q.weight", { 2048, 8192 }));
        mtp_set_matrix(predictor, MTPK, mat(p + "attn_k.weight", { 2048, 512 }));
        mtp_set_matrix(predictor, MTPV, mat(p + "attn_v.weight", { 2048, 512 }));
        mtp_set_matrix(predictor, MTPO, mat(p + "attn_output.weight", { 4096, 2048 }));
        mtp_set_matrix(predictor, MTPRouter, mat(p + "ffn_gate_inp.weight", { 2048, 256 }));
        mtp_set_matrix(predictor, MTPExpertGate, mat(p + "ffn_gate_exps.weight", { 2048, 512, 256 }));
        mtp_set_matrix(predictor, MTPExpertUp, mat(p + "ffn_up_exps.weight", { 2048, 512, 256 }));
        mtp_set_matrix(predictor, MTPExpertDown, mat(p + "ffn_down_exps.weight", { 512, 2048, 256 }));
        mtp_set_matrix(predictor, MTPSharedGate, mat(p + "ffn_gate_shexp.weight", { 2048, 512 }));
        mtp_set_matrix(predictor, MTPSharedUp, mat(p + "ffn_up_shexp.weight", { 2048, 512 }));
        mtp_set_matrix(predictor, MTPSharedDown, mat(p + "ffn_down_shexp.weight", { 512, 2048 }));
        mtp_set_matrix(predictor, MTPSharedRouter, mat(p + "ffn_gate_inp_shexp.weight", { 2048 }));

        mtp_set_vector(predictor, MTPENorm, raw_f32(p + "nextn.enorm.weight", { 2048 }));
        mtp_set_vector(predictor, MTPHNorm, raw_f32(p + "nextn.hnorm.weight", { 2048 }));
        mtp_set_vector(predictor, MTPAttnNorm, raw_f32(p + "attn_norm.weight", { 2048 }));
        mtp_set_vector(predictor, MTPPostNorm, raw_f32(p + "post_attention_norm.weight", { 2048 }));
        mtp_set_vector(predictor, MTPQueryNorm, raw_f32(p + "attn_q_norm.weight", { 256 }));
        mtp_set_vector(predictor, MTPKeyNorm, raw_f32(p + "attn_k_norm.weight", { 256 }));
        const float * head_norm = gguf.has_tensor(p + "nextn.shared_head_norm.weight") ?
                                      raw_f32(p + "nextn.shared_head_norm.weight", { 2048 }) :
                                      nullptr;
        mtp_set_vector(predictor, MTPHeadNorm, head_norm);
        mtp_finalize(predictor, embedding, head, output_norm);
        mtp_set_fast_mode(predictor, true);

        if (cfg.draft_vocab_limit > 0) {
            std::vector<int> controls;
            for (int32_t id : tok.eog_ids()) {
                controls.push_back(static_cast<int>(id));
            }
            mtp_configure_draft_vocab(predictor, cfg.draft_vocab_limit, controls.empty() ? nullptr : controls.data(),
                                      static_cast<int>(controls.size()));
        }

        d_hidden_history = alloc<float>(size_t(cfg.capacity) * dim);
        d_prompt_tokens  = alloc<int>(cfg.capacity * (speculative_slots > 1 ? 2 : 1));
        d_catchup_tokens = alloc<int>(4);
        d_mtp_hidden     = alloc<float>(4 * dim);
        d_mtp_logits     = alloc<float>(size_t(4) * vocab);
        d_mtp_argmax     = alloc<int>(4);
        d_trunk_hidden   = alloc<float>(speculative_slots * 4 * dim);
        d_trunk_argmax   = alloc<int>(4);
        if (speculative_slots > 1) {
            d_multi_hidden = alloc<float>(16 * dim);
            d_multi_argmax = alloc<int>(16);
        }
        d_verify  = alloc<M4Verification>(speculative_slots, true);
        mtp_ready = true;
    }

    void reset_state() {
        hip_check(hipDeviceSynchronize(), "reset sync");
        for (const auto & buf : state_buffers) {
            hip_check(hipMemset(buf.ptr, 0, buf.bytes), "reset state zero");
        }
        prefill_reset(prefiller, 0);
        if (trunk) {
            mk4_select_slot(trunk, 0);
            mk4_reset(trunk, 0);
        }
        if (predictor) {
            mtp_select_slot(predictor, 0);
            mtp_reset(predictor, 0);
        }
    }

    void run_prefill(const std::vector<int32_t> & tokens, int32_t * seed) {
        const int n = static_cast<int>(tokens.size());
        if (n <= 0 || n > cfg.capacity) {
            throw std::invalid_argument("prompt length out of capacity");
        }
        if (n == 1) {
            mk_step(mk, tokens[0], 0, d_logits, d_argmax);
        } else {
            // The single-segment path accepts a discarded hidden history.
            const PrefillSegment segment{ 0, tokens.data(), n, 0, nullptr, true };
            prefill_run_multi(prefiller, &segment, 1, d_logits);
            if (seed) {
                argmax_f32_kernel<<<1, 256>>>(d_logits, vocab, d_argmax);
                hip_check(hipGetLastError(), "prefill argmax");
            }
        }
        if (seed) {
            hip_check(hipMemcpy(seed, d_argmax, sizeof(*seed), hipMemcpyDeviceToHost), "seed readback");
        }
    }

    float * scratch_hidden_     = nullptr;
    size_t  scratch_hidden_rows = 0;

    float * alloc_scratch_hidden(int rows) {
        if (rows > cfg.capacity) {
            throw std::logic_error("prefill hidden scratch exceeds slot capacity");
        }
        if (static_cast<size_t>(rows) > scratch_hidden_rows) {
            scratch_hidden_     = alloc<float>(size_t(cfg.capacity) * dim);
            scratch_hidden_rows = static_cast<size_t>(cfg.capacity);
        }
        return scratch_hidden_;
    }

    // Additional slots stream prompt pairs through one scratch slab. The final
    // hidden row precedes the first token of the next chunk (or the seed).
    void prefill_predictor(int slot, const int * tokens, int count, int position, float * hidden) {
        mtp_select_slot(predictor, slot);
        float * tail   = d_trunk_hidden + slot * 4 * dim;
        int *   prompt = d_prompt_tokens + cfg.capacity;
        if (!position) {
            mtp_reset(predictor, 1);
        } else {
            hip_check(hipMemcpyAsync(hidden - dim, tail, dim * sizeof(float), hipMemcpyDeviceToDevice),
                      "prompt boundary");
        }
        const int skip = position == 0 ? 1 : 0;
        if (count > skip) {
            hip_check(hipMemcpy(prompt, tokens + skip, (count - skip) * sizeof(int), hipMemcpyHostToDevice),
                      "prompt chunk");
            mtp_prefill_kv_cache(predictor, prompt, position + skip, hidden + (skip - 1) * dim, count - skip);
        }
        hip_check(hipMemcpyAsync(tail, hidden + size_t(count - 1) * dim, dim * sizeof(float), hipMemcpyDeviceToDevice),
                  "prompt tail");
    }

    M4Verification verify_cycle(int position, int rows, const M4Verification & prev, int eos_id, int slot = 0) {
        auto *  verify       = d_verify + slot;
        float * trunk_hidden = d_trunk_hidden + slot * 4 * dim;
        int *   inputs       = verify->inputs;
        // In batch mode depth zero can be followed by another draft. Append
        // only KV for that cycle so the next rewind includes its anchor.
        if (rows > 1 || cfg.parallel > 1) {
            float * hidden = d_mtp_hidden;
            if (!prev.rows) {
                const float * seed = slot ? trunk_hidden : d_hidden_history + size_t(position - 1) * dim;
                if (rows == 1) {
                    mtp_prefill_kv_cache(predictor, inputs, position, seed, 1);
                } else {
                    mtp_step_device(predictor, inputs, position, seed, hidden, d_mtp_logits, d_mtp_argmax);
                }
            } else {
                const int a = prev.replay_rows;
                mtp_rewind(predictor, prev.position + 1);
                if (a) {
                    hip_check(
                        hipMemcpyAsync(d_catchup_tokens, inputs + 1, size_t(a) * sizeof(int), hipMemcpyDeviceToDevice),
                        "mtp catchup");
                }
                hip_check(
                    hipMemcpyAsync(d_catchup_tokens + a, &verify->next_anchor, sizeof(int), hipMemcpyDeviceToDevice),
                    "catchup anchor");
                if (rows == 1) {
                    mtp_prefill_kv_cache(predictor, d_catchup_tokens, prev.position + 1, trunk_hidden, a + 1);
                } else {
                    mtp_batch_device(predictor, d_catchup_tokens, prev.position + 1, trunk_hidden, a + 1, d_mtp_hidden,
                                     d_mtp_logits, d_mtp_argmax, MTPHeadLast);
                }
                hidden += size_t(a) * dim;
            }
            for (int rank = 1; rank < rows; ++rank) {
                if (rank > 1) {
                    mtp_step_device(predictor, inputs + rank - 1, position + rank - 1, hidden, d_mtp_hidden,
                                    d_mtp_logits, d_mtp_argmax);
                    hidden = d_mtp_hidden;
                }
                hip_check(hipMemcpyAsync(inputs + rank, d_mtp_argmax, sizeof(int), hipMemcpyDeviceToDevice), "draft");
            }
        }
        if (prev.rows) {
            hip_check(hipMemcpyAsync(inputs, &verify->next_anchor, sizeof(int), hipMemcpyDeviceToDevice),
                      "next anchor");
        }
        mk4_verify(trunk, inputs, rows, position, prev.replay_rows, nullptr, d_trunk_argmax, trunk_hidden);
        const int meta[5] = { rows, position, cfg.capacity, vocab, eos_id };
        hip_check(hipMemcpyAsync(&verify->rows, meta, sizeof(meta), hipMemcpyHostToDevice), "verify meta");
        hip_check(
            hipMemcpyAsync(verify->target_top, d_trunk_argmax, size_t(rows) * sizeof(int), hipMemcpyDeviceToDevice),
            "verify targets");
        m4_verify_greedy(verify);
        M4Verification cur{};
        hip_check(hipMemcpy(&cur, verify, sizeof(cur), hipMemcpyDeviceToHost), "verify readback");
        if (cur.error) {
            throw std::runtime_error("M4 GPU verification error: " + std::to_string(cur.error));
        }
        return cur;
    }
};

Engine::Engine(const EngineConfig & cfg) : impl_(std::make_unique<Impl>()) {
    if (cfg.repack_mode != "none" && cfg.repack_mode != "rq8" && cfg.repack_mode != "mq4-dense" &&
        cfg.repack_mode != "mq4") {
        throw std::invalid_argument("invalid repack_mode (expected none|rq8|mq4-dense|mq4): " + cfg.repack_mode);
    }
    size_t before = 0, total = 0;
    if (cfg.parallel > 1) {
        hip_check(hipMemGetInfo(&before, &total), "batch memory baseline");
    }
    impl_->cfg = cfg;
    impl_->init();
    if (cfg.parallel > 1) {
        // Include borrowed handles' private workspaces in the admission check.
        // The predictor's BF16 prefill slab is allocated lazily (20 KiB/row).
        size_t after = 0;
        hip_check(hipMemGetInfo(&after, &total), "batch memory check");
        size_t       resident       = std::max(gpu_allocated_bytes(), before > after ? before - after : size_t(0));
        const size_t extra          = impl_->predictor ? size_t(std::min(cfg.capacity, 2048)) * 20480 : 0;
        auto         exceeds_budget = [&] {
            return (cfg.memory_cap_bytes && resident + extra > cfg.memory_cap_bytes) ||
                   after < cfg.memory_reserve_bytes + extra;
        };
        // Driver allocations can put an otherwise admissible batch over the
        // limit even when the optional screen fits the engine's byte count.
        if (exceeds_budget() && impl_->qwen4 && impl_->qwen4->release_wide_screen()) {
            hip_check(hipMemGetInfo(&after, &total), "dense batch memory check");
            resident = std::max(gpu_allocated_bytes(), before > after ? before - after : size_t(0));
        }
        if (impl_->qwen4) {
            impl_->memory = impl_->qwen4->batch_memory();
        }
        impl_->memory.resident = resident;
        impl_->memory.deferred = extra;
        if (exceeds_budget()) {
            throw std::runtime_error("batch workspaces require " + std::to_string(resident + extra) +
                                     " bytes before reserve; reduce --parallel or --ctx");
        }
    }
}

Engine::~Engine() = default;

const Tokenizer & Engine::tokenizer() const {
    return impl_->qwen4 ? impl_->qwen4->tokenizer() : impl_->tok;
}

const EngineConfig & Engine::config() const {
    return impl_->qwen4 ? impl_->qwen4->config() : impl_->cfg;
}

int Engine::vocab_size() const {
    return impl_->qwen4 ? impl_->qwen4->vocab_size() : impl_->vocab;
}

const char * Engine::model_id() const {
    return impl_->qwen4 ? "gungnir-qwen4" : "gungnir-qwen3.6";
}

int Engine::capacity() const {
    return impl_->qwen4 ? impl_->qwen4->capacity() : impl_->cfg.capacity;
}

bool Engine::has_mtp() const {
    return impl_->qwen4 ? impl_->qwen4->has_mtp() : impl_->mtp_ready;
}

size_t Engine::gpu_allocated_bytes() const {
    return impl_->qwen4 ? impl_->qwen4->gpu_allocated_bytes() : impl_->allocated_bytes;
}

BatchMemory Engine::batch_memory() const {
    return impl_->memory;
}

void Engine::reset() {
    if (impl_->qwen4) {
        impl_->qwen4->reset();
        return;
    }
    impl_->reset_state();
}

void Engine::batch_reset(int slot) {
    auto & e = *impl_;
    if (e.cfg.parallel < 2 || slot < 0 || slot >= e.cfg.parallel) {
        throw std::invalid_argument("invalid batch slot");
    }
    e.consumed[slot]      = 0;
    e.previous[slot]      = {};
    e.can_speculate[slot] = false;
    if (e.qwen4) {
        return e.qwen4->batch_reset(slot);
    }
    for (const auto & b : e.state_buffers) {
        hip_check(hipMemsetAsync(static_cast<char *>(b.ptr) + slot * b.bytes, 0, b.bytes), "clear slot");
    }
    hip_check(hipStreamSynchronize(nullptr), "slot reset");
}

int Engine::batch_restore_prefix(const std::vector<int32_t> & prompt, const std::string & session) {
    auto & e = *impl_;
    if (!e.qwen4 || e.cfg.parallel < 2 || e.consumed[0]) {
        throw std::logic_error("expected reset Qwen4 batch slot zero");
    }
    return e.consumed[0] = e.qwen4->batch_restore_prefix(prompt, session);
}

void Engine::batch_save_prefix(const std::string & session) {
    auto & e = *impl_;
    if (!e.qwen4 || e.cfg.parallel < 2 || e.can_speculate[0]) {
        throw std::logic_error("expected non-final Qwen4 prefill");
    }
    e.qwen4->batch_save_prefix(session);
}

int32_t Engine::batch_prefill(int slot, const int32_t * tokens, int count, int position, bool last) {
    auto & e = *impl_;
    if (e.cfg.parallel < 2 || slot < 0 || slot >= e.cfg.parallel || !tokens || position != e.consumed[slot] ||
        count < 1 || count > e.cfg.capacity - position) {
        throw std::invalid_argument("invalid prefill span");
    }
    int seed = -1;
    if (e.qwen4) {
        seed = e.qwen4->batch_prefill(slot, tokens, count, position, last);
    } else {
        const bool retain   = e.mtp_ready && slot < e.speculative_slots;
        const bool boundary = retain && slot && position;
        float *    hidden   = nullptr;
        if (retain) {
            hidden = slot ? e.alloc_scratch_hidden(count + boundary) + (boundary ? e.dim : 0) :
                            e.d_hidden_history + size_t(position) * e.dim;
        }
        const PrefillSegment segment{ slot, tokens, count, position, hidden, last };
        prefill_run_multi(e.prefiller, &segment, 1, last ? e.d_logits : nullptr);
        if (retain && slot) {
            e.prefill_predictor(slot, tokens, count, position, hidden);
        } else if (retain) {
            hip_check(
                hipMemcpy(e.d_prompt_tokens + position, tokens, size_t(count) * sizeof(int), hipMemcpyHostToDevice),
                "retain prompt");
        }
        if (last) {
            argmax_f32_kernel<<<1, 256>>>(e.d_logits, e.vocab, e.d_argmax);
            hip_check(hipMemcpy(&seed, e.d_argmax, sizeof(int), hipMemcpyDeviceToHost), "prefill seed");
        }
    }
    e.consumed[slot] += count;
    e.can_speculate[slot] = last && has_mtp() && slot < e.speculative_slots;
    return seed;
}

void Engine::batch_prefill_multi(const PrefillSpan * spans, int n_spans, int32_t * out_seeds) {
    auto & e = *impl_;
    if (e.cfg.parallel < 2 || !spans || n_spans < 1 || !out_seeds) {
        throw std::invalid_argument("invalid multi-prefill batch");
    }
    if (n_spans == 1) {
        out_seeds[0] = batch_prefill(spans[0].slot, spans[0].tokens, spans[0].count, spans[0].position, spans[0].last);
        return;
    }
    unsigned seen = 0;
    for (int k = 0; k < n_spans; ++k) {
        const auto & s = spans[k];
        if (s.slot < 0 || s.slot >= e.cfg.parallel || (seen & (1u << s.slot)) || !s.tokens ||
            s.position != e.consumed[s.slot] || s.count < 1 || s.count > e.cfg.capacity - s.position) {
            throw std::invalid_argument("invalid multi-prefill span");
        }
        seen |= (1u << s.slot);
    }
    if (e.qwen4) {
        e.qwen4->batch_prefill_multi(spans, n_spans, out_seeds);
    } else {
        std::vector<PrefillSegment> segs(static_cast<size_t>(n_spans));
        std::vector<int>            fin_idx;
        int                         scratch_need = 0;
        for (int k = 0; k < n_spans; ++k) {
            const auto & s      = spans[k];
            const bool   retain = e.mtp_ready && s.slot < e.speculative_slots;
            if (retain && s.slot) {
                // A single span always fits: its boundary row replaces a consumed
                // prompt row. Split before packing more than one slab of histories.
                const int need = s.count + (s.position ? 1 : 0);
                if (scratch_need + need > e.cfg.capacity) {
                    // The first sub-batch validates its own IDs before any writes.
                    // Validate the suffix too before advancing any of the slots.
                    for (int i = k; i < n_spans; ++i) {
                        const auto & tail = spans[i];
                        if (std::any_of(tail.tokens, tail.tokens + tail.count,
                                        [&](int t) { return t < 0 || t >= e.vocab; })) {
                            throw std::invalid_argument("invalid multi-prefill token");
                        }
                    }
                    batch_prefill_multi(spans, k, out_seeds);
                    batch_prefill_multi(spans + k, n_spans - k, out_seeds + k);
                    return;
                }
                scratch_need += need;
            }
        }
        float * scratch_cur = scratch_need ? e.alloc_scratch_hidden(scratch_need) : nullptr;
        for (int k = 0; k < n_spans; ++k) {
            const auto & s        = spans[k];
            const bool   retain   = e.mtp_ready && s.slot < e.speculative_slots;
            const bool   boundary = retain && s.slot && s.position;
            float *      hidden   = nullptr;
            if (retain && !s.slot) {
                hidden = e.d_hidden_history + size_t(s.position) * e.dim;
            } else if (retain && s.slot) {
                hidden = scratch_cur + (boundary ? e.dim : 0);
                scratch_cur += size_t(s.count + (boundary ? 1 : 0)) * e.dim;
            }
            segs[k]      = { s.slot, s.tokens, s.count, s.position, hidden, s.last };
            out_seeds[k] = -1;
            if (s.last) {
                fin_idx.push_back(k);
            }
        }
        prefill_run_multi(e.prefiller, segs.data(), n_spans, fin_idx.empty() ? nullptr : e.d_logits);
        for (int k = 0; k < n_spans; ++k) {
            const auto & s      = spans[k];
            const bool   retain = e.mtp_ready && s.slot < e.speculative_slots;
            if (retain && s.slot) {
                e.prefill_predictor(s.slot, s.tokens, s.count, s.position, segs[k].hidden);
            } else if (retain) {
                hip_check(hipMemcpy(e.d_prompt_tokens + s.position, s.tokens, size_t(s.count) * sizeof(int),
                                    hipMemcpyHostToDevice),
                          "retain prompt");
            }
        }
        if (!fin_idx.empty()) {
            for (size_t f = 0; f < fin_idx.size(); ++f) {
                argmax_f32_kernel<<<1, 256>>>(e.d_logits + f * e.vocab, e.vocab, e.d_argmax + f);
            }
            std::vector<int32_t> fin_seeds(fin_idx.size());
            hip_check(hipMemcpy(fin_seeds.data(), e.d_argmax, fin_idx.size() * sizeof(int32_t), hipMemcpyDeviceToHost),
                      "multi prefill seeds");
            for (size_t f = 0; f < fin_idx.size(); ++f) {
                out_seeds[fin_idx[f]] = fin_seeds[f];
            }
        }
    }
    for (int k = 0; k < n_spans; ++k) {
        const auto & s = spans[k];
        e.consumed[s.slot] += s.count;
        e.can_speculate[s.slot] = s.last && has_mtp() && s.slot < e.speculative_slots;
    }
}

void Engine::batch_decode(const int * slots,
                          const int * tokens,
                          const int * positions,
                          int         count,
                          int *       out,
                          float *     logits,
                          bool        prefer_m3) {
    auto & e = *impl_;
    if (e.cfg.parallel < 2 || !slots || !tokens || !positions || !out || count < 1 || count > e.cfg.parallel ||
        count > e.cfg.max_batch_rows) {
        throw std::invalid_argument("invalid batch decode");
    }
    unsigned seen = 0;
    int      descriptor[48]{};
    for (int i = 0; i < count; ++i) {
        const int s = slots[i];
        if (s < 0 || s >= e.cfg.parallel || (seen & (1u << s)) || positions[i] != e.consumed[s] ||
            positions[i] >= e.cfg.capacity || tokens[i] < 0 || tokens[i] >= vocab_size()) {
            throw std::invalid_argument("invalid batch row");
        }
        if (e.previous[s].replay_rows) {
            throw std::logic_error("pending speculative replay needs one final verification");
        }
        seen |= 1u << s;
        descriptor[i]      = tokens[i];
        descriptor[16 + i] = s;
        descriptor[32 + i] = positions[i];
    }
    if (e.qwen4) {
        e.qwen4->batch_decode(slots, tokens, positions, count, out, logits);
    } else if (prefer_m3 && count == 1 && slots[0] == 0) {
        // The original cooperative M3 descriptor borrows slot zero. It can
        // consume one token here and hand that same history back at a join.
        mk_step(e.mk, tokens[0], positions[0], e.d_logits, e.d_argmax);
        hip_check(hipMemcpy(out, e.d_argmax, sizeof(int), hipMemcpyDeviceToHost), "solo M3 token");
        if (logits) {
            hip_check(hipMemcpy(logits, e.d_logits, e.vocab * sizeof(float), hipMemcpyDeviceToHost), "solo M3 logits");
        }
    } else {
        hip_check(hipMemcpy(e.d_batch, descriptor, sizeof(descriptor), hipMemcpyHostToDevice), "batch descriptor");
        const int width = e.cfg.batch_cooperative ? 4 : 16;
        for (int i = 0; i < count; i += width) {
            const int n = std::min(width, count - i);
            mk4_batch_step(e.trunk, e.d_batch + i, e.d_batch + 16 + i, e.d_batch + 32 + i, n,
                           logits ? e.d_logits : nullptr, e.d_argmax + i, nullptr);
            if (logits) {
                hip_check(hipMemcpy(logits + size_t(i) * e.vocab, e.d_logits, size_t(n) * e.vocab * sizeof(float),
                                    hipMemcpyDeviceToHost),
                          "batch logits");
            }
        }
        hip_check(hipMemcpy(out, e.d_argmax, count * sizeof(int), hipMemcpyDeviceToHost), "batch tokens");
    }
    for (int i = 0; i < count; ++i) {
        ++e.consumed[slots[i]];
        e.can_speculate[slots[i]] = false;
    }
}

int Engine::batch_speculate(int slot, int token, int position, int rows, int * out, int * verified_rows) {
    auto & e = *impl_;
    if (e.cfg.parallel < 2 || slot < 0 || slot >= e.speculative_slots || !e.can_speculate[slot] || !out || token < 0 ||
        token >= vocab_size() || position != e.consumed[slot] || position < 1 || rows < 1 || rows > 4 ||
        rows > e.cfg.capacity - position) {
        throw std::invalid_argument("invalid speculative span");
    }
    if (e.qwen4) {
        const int emitted = e.qwen4->batch_speculate(slot, token, position, rows, out, verified_rows);
        e.consumed[slot] += emitted;
        return emitted;
    }
    auto & prev = e.previous[slot];
    if (prev.rows && token != prev.next_anchor) {
        throw std::logic_error("unexpected batch anchor");
    }
    mtp_select_slot(e.predictor, slot);
    mk4_select_slot(e.trunk, slot);
    if (!prev.rows) {
        if (!slot) {
            mtp_reset(e.predictor, 1);
            if (position > 1) {
                mtp_prefill_kv_cache(e.predictor, e.d_prompt_tokens + 1, 1, e.d_hidden_history, position - 1);
            }
        }
        mk4_reset(e.trunk, position);
        hip_check(hipMemcpy(e.d_verify[slot].inputs, &token, sizeof(int), hipMemcpyHostToDevice), "batch anchor");
    }
    prev = e.verify_cycle(position, rows, prev, e.tok.eos_id(), slot);
    if (verified_rows) {
        *verified_rows = rows;
    }
    std::copy_n(prev.emitted, prev.emitted_count, out);
    e.consumed[slot] = prev.next_position;
    return prev.emitted_count;
}

void Engine::batch_speculate_multi(const SpecRequest * reqs, int count, int * out_tokens, int * out_counts, int * verified_rows) {
    auto & e = *impl_;
    if (!reqs || !out_tokens || !out_counts || count < 1 || count > e.speculative_slots) {
        throw std::invalid_argument("invalid multi-slot speculative request");
    }
    if (e.qwen4) {
        e.qwen4->batch_speculate_multi(reqs, count, out_tokens, out_counts, verified_rows);
        for (int i = 0; i < count; ++i) {
            e.consumed[reqs[i].slot] += out_counts[i];
        }
        return;
    }
    // Validate the entire request before even a serial fallback advances a slot.
    const bool    serial     = count == 1 || e.cfg.batch_cooperative;
    int           total_rows = 0;
    unsigned      seen       = 0;
    MK4VerifySlot spans[16]{};
    int           flat_slots[16]{}, flat_pos[16]{};
    for (int i = 0; i < count; ++i) {
        const auto & r = reqs[i];
        if (r.slot < 0 || r.slot >= e.speculative_slots || (seen & (1u << r.slot)) || !e.can_speculate[r.slot] ||
            r.token < 0 || r.token >= vocab_size() || r.position != e.consumed[r.slot] || r.position < 1 ||
            r.rows < 1 || r.rows > 4 || r.rows > e.cfg.capacity - r.position || (!serial && total_rows + r.rows > 16)) {
            throw std::invalid_argument("invalid multi-slot speculative span");
        }
        seen |= (1u << r.slot);
        const auto & prev = e.previous[r.slot];
        if (prev.rows && r.token != prev.next_anchor) {
            throw std::logic_error("unexpected multi-slot batch anchor");
        }
        if (serial) {
            continue;
        }
        spans[i] = { r.slot, total_rows, r.rows, r.position, prev.replay_rows };
        for (int k = 0; k < r.rows; ++k) {
            flat_slots[total_rows + k] = r.slot;
            flat_pos[total_rows + k]   = r.position + k;
        }
        total_rows += r.rows;
    }
    if (serial) {
        for (int i = 0; i < count; ++i) {
            const auto & r = reqs[i];
            out_counts[i]  = batch_speculate(r.slot, r.token, r.position, r.rows, out_tokens + i * 4,
                                            verified_rows ? verified_rows + i : nullptr);
        }
        return;
    }
    if (verified_rows) {
        for (int i = 0; i < count; ++i) {
            verified_rows[i] = reqs[i].rows;
        }
    }

    // 1. Draft each slot via its independent MTP predictor and pack inputs into d_batch[0..total_rows).
    for (int i = 0; i < count; ++i) {
        const auto & r            = reqs[i];
        const int    slot         = r.slot;
        const int    rows         = r.rows;
        const int    position     = r.position;
        const auto & prev         = e.previous[slot];
        auto *       verify       = e.d_verify + slot;
        float *      trunk_hidden = e.d_trunk_hidden + size_t(slot) * 4 * e.dim;
        int *        inputs       = verify->inputs;
        mtp_select_slot(e.predictor, slot);
        if (!prev.rows) {
            if (!slot) {
                mtp_reset(e.predictor, 1);
                if (position > 1) {
                    mtp_prefill_kv_cache(e.predictor, e.d_prompt_tokens + 1, 1, e.d_hidden_history, position - 1);
                }
            }
            mk4_select_slot(e.trunk, slot);
            mk4_reset(e.trunk, position);
            hip_check(hipMemcpyAsync(inputs, &r.token, sizeof(int), hipMemcpyHostToDevice), "multi batch anchor");
        }
        float * hidden = e.d_mtp_hidden;
        if (!prev.rows) {
            const float * seed = slot ? trunk_hidden : e.d_hidden_history + size_t(position - 1) * e.dim;
            if (rows == 1) {
                mtp_prefill_kv_cache(e.predictor, inputs, position, seed, 1);
            } else {
                mtp_step_device(e.predictor, inputs, position, seed, hidden, e.d_mtp_logits, e.d_mtp_argmax);
            }
        } else {
            const int a = prev.replay_rows;
            mtp_rewind(e.predictor, prev.position + 1);
            if (a) {
                hip_check(
                    hipMemcpyAsync(e.d_catchup_tokens, inputs + 1, size_t(a) * sizeof(int), hipMemcpyDeviceToDevice),
                    "multi mtp catchup");
            }
            hip_check(
                hipMemcpyAsync(e.d_catchup_tokens + a, &verify->next_anchor, sizeof(int), hipMemcpyDeviceToDevice),
                "multi catchup anchor");
            if (rows == 1) {
                mtp_prefill_kv_cache(e.predictor, e.d_catchup_tokens, prev.position + 1, trunk_hidden, a + 1);
            } else {
                mtp_batch_device(e.predictor, e.d_catchup_tokens, prev.position + 1, trunk_hidden, a + 1,
                                 e.d_mtp_hidden, e.d_mtp_logits, e.d_mtp_argmax, MTPHeadLast);
            }
            hidden += size_t(a) * e.dim;
        }
        for (int rank = 1; rank < rows; ++rank) {
            if (rank > 1) {
                mtp_step_device(e.predictor, inputs + rank - 1, position + rank - 1, hidden, e.d_mtp_hidden,
                                e.d_mtp_logits, e.d_mtp_argmax);
                hidden = e.d_mtp_hidden;
            }
            hip_check(hipMemcpyAsync(inputs + rank, e.d_mtp_argmax, sizeof(int), hipMemcpyDeviceToDevice),
                      "multi draft");
        }
        if (prev.rows) {
            hip_check(hipMemcpyAsync(inputs, &verify->next_anchor, sizeof(int), hipMemcpyDeviceToDevice),
                      "multi next anchor");
        }
        hip_check(hipMemcpyAsync(e.d_batch + spans[i].row_offset, inputs, size_t(rows) * sizeof(int),
                                 hipMemcpyDeviceToDevice),
                  "multi pack tokens");
    }

    // 2. Single shared trunk verification pass across all slots!
    hip_check(hipMemcpyAsync(e.d_batch + 16, flat_slots, size_t(total_rows) * sizeof(int), hipMemcpyHostToDevice),
              "multi flat slots");
    hip_check(hipMemcpyAsync(e.d_batch + 32, flat_pos, size_t(total_rows) * sizeof(int), hipMemcpyHostToDevice),
              "multi flat pos");
    mk4_verify_multi(e.trunk, e.d_batch, e.d_batch + 16, e.d_batch + 32, total_rows, spans, count, nullptr,
                     e.d_multi_argmax, e.d_multi_hidden);

    // 3. Unpack hidden states + run GPU greedy verification per slot, then single synchronized readback.
    for (int i = 0; i < count; ++i) {
        const auto & r            = reqs[i];
        const int    slot         = r.slot;
        const int    rows         = r.rows;
        const int    off          = spans[i].row_offset;
        auto *       verify       = e.d_verify + slot;
        float *      trunk_hidden = e.d_trunk_hidden + size_t(slot) * 4 * e.dim;
        hip_check(hipMemcpyAsync(trunk_hidden, e.d_multi_hidden + size_t(off) * e.dim,
                                 size_t(rows) * e.dim * sizeof(float), hipMemcpyDeviceToDevice),
                  "multi unpack hidden");
        const int meta[5] = { rows, r.position, e.cfg.capacity, e.vocab, e.tok.eos_id() };
        hip_check(hipMemcpyAsync(&verify->rows, meta, sizeof(meta), hipMemcpyHostToDevice), "multi verify meta");
        hip_check(hipMemcpyAsync(verify->target_top, e.d_multi_argmax + off, size_t(rows) * sizeof(int),
                                 hipMemcpyDeviceToDevice),
                  "multi verify targets");
        m4_verify_greedy(verify);
    }
    M4Verification results[16]{};
    for (int i = 0; i < count; ++i) {
        hip_check(hipMemcpyAsync(&results[i], e.d_verify + reqs[i].slot, sizeof(M4Verification), hipMemcpyDeviceToHost),
                  "multi verify readback");
    }
    hip_check(hipStreamSynchronize(nullptr), "multi verify sync");
    for (int i = 0; i < count; ++i) {
        const auto & cur = results[i];
        if (cur.error) {
            throw std::runtime_error("M4 multi-slot GPU verification error: " + std::to_string(cur.error));
        }
        const int slot   = reqs[i].slot;
        e.previous[slot] = cur;
        std::copy_n(cur.emitted, cur.emitted_count, out_tokens + i * 4);
        out_counts[i]    = cur.emitted_count;
        e.consumed[slot] = cur.next_position;
    }
}

std::vector<float> Engine::eval_last_logits(const std::vector<int32_t> & prompt_tokens, const std::string & session) {
    if (impl_->qwen4) {
        return impl_->qwen4->eval_last_logits(prompt_tokens, session);
    }
    impl_->reset_state();
    impl_->run_prefill(prompt_tokens, nullptr);
    std::vector<float> out(static_cast<size_t>(impl_->vocab));
    hip_check(hipMemcpy(out.data(), impl_->d_logits, out.size() * sizeof(float), hipMemcpyDeviceToHost),
              "eval_last_logits readback");
    return out;
}

GenerationResult Engine::generate_m3(const std::vector<int32_t> & prompt_tokens,
                                     int                          max_tokens,
                                     bool                         ignore_eos,
                                     const TokenCallback &        on_token) {
    if (impl_->qwen4) {
        return impl_->qwen4->generate_ar(prompt_tokens, max_tokens, ignore_eos, on_token);
    }
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("prompt_tokens must be nonempty");
    }
    if (max_tokens < 0 || max_tokens > impl_->cfg.capacity ||
        prompt_tokens.size() > size_t(impl_->cfg.capacity - max_tokens)) {
        throw std::invalid_argument("prompt + max_tokens exceeds capacity");
    }
    const int n_prompt = static_cast<int>(prompt_tokens.size());

    GenerationResult res;
    res.prompt_tokens = n_prompt;
    if (max_tokens == 0) {
        return res;
    }

    const auto t_start = Clock::now();
    impl_->reset_state();

    int32_t token;
    impl_->run_prefill(prompt_tokens, &token);
    const auto t_first = Clock::now();
    res.prefill_ms     = elapsed_ms(t_start, t_first);
    res.ttft_ms        = res.prefill_ms;
    res.prefill_tps    = res.prefill_ms > 0.0 ? (1000.0 * n_prompt / res.prefill_ms) : 0.0;

    res.tokens.reserve(static_cast<size_t>(max_tokens));
    res.tokens.push_back(token);
    if (!ignore_eos && impl_->tok.is_eog(token)) {
        res.stopped_eog = true;
    } else if (on_token && !on_token(token)) {
        res.total_ms = elapsed_ms(t_start, Clock::now());
        return res;
    }

    auto t_last = t_first;
    if (!res.stopped_eog) {
        int pos = n_prompt;
        while (static_cast<int>(res.tokens.size()) < max_tokens && pos < impl_->cfg.capacity) {
            mk_step(impl_->mk, token, pos, impl_->d_logits, impl_->d_argmax);
            hip_check(hipMemcpy(&token, impl_->d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost), "m3 argmax");
            t_last = Clock::now();
            res.tokens.push_back(token);
            ++pos;
            if (!ignore_eos && impl_->tok.is_eog(token)) {
                res.stopped_eog = true;
                break;
            }
            if (on_token && !on_token(token)) {
                break;
            }
        }
    }

    hip_check(hipDeviceSynchronize(), "m3 finish sync");
    const auto t_end = Clock::now();
    res.total_ms     = elapsed_ms(t_start, t_end);
    res.decode_ms    = elapsed_ms(t_first, t_last);
    if (res.tokens.size() > 1 && res.decode_ms > 0.0) {
        res.decode_tps = 1000.0 * static_cast<double>(res.tokens.size() - 1) / res.decode_ms;
    }
    return res;
}

GenerationResult Engine::generate_m4(const std::vector<int32_t> & prompt_tokens,
                                     int                          max_tokens,
                                     int                          draft_depth,
                                     bool                         ignore_eos,
                                     const TokenCallback &        on_token,
                                     const std::string &          session) {
    if (impl_->qwen4) {
        return impl_->qwen4->generate_mtp(prompt_tokens, max_tokens, draft_depth, ignore_eos, on_token, session);
    }
    if (!impl_->mtp_ready) {
        throw std::runtime_error("MTP is not enabled or blk.40 is absent from this GGUF");
    }
    if (prompt_tokens.empty() || draft_depth < 0 || draft_depth > 3) {
        throw std::invalid_argument("invalid M4 prompt or draft_depth (0..3)");
    }
    if (max_tokens < 0 || max_tokens > impl_->cfg.capacity ||
        prompt_tokens.size() > size_t(impl_->cfg.capacity - max_tokens)) {
        throw std::invalid_argument("prompt + max_tokens exceeds capacity");
    }
    const int n_prompt = static_cast<int>(prompt_tokens.size());
    if (draft_depth == 0 || max_tokens <= 1 || n_prompt < 2) {
        return generate_m3(prompt_tokens, max_tokens, ignore_eos, on_token);
    }
    // The prefiller validates only the prefix. The last token goes straight to the predictor.
    if (prompt_tokens.back() < 0 || prompt_tokens.back() >= impl_->vocab) {
        throw std::invalid_argument("invalid M4 prompt anchor");
    }

    GenerationResult res;
    res.prompt_tokens  = n_prompt;
    const auto t_start = Clock::now();
    impl_->reset_state();

    // Prefill prompt[0..n_prompt-2] via standalone prefiller to populate KV/GDN state and hidden history.
    const int prefix_len = n_prompt - 1;
    prefill_run(impl_->prefiller, prompt_tokens.data(), prefix_len, 0, impl_->d_hidden_history, nullptr, nullptr);
    hip_check(hipMemcpy(impl_->d_prompt_tokens, prompt_tokens.data(), size_t(n_prompt) * sizeof(int32_t),
                        hipMemcpyHostToDevice),
              "upload prompt tokens");

    // Catch up MTP predictor KV cache over pairs (hidden[p-1], token[p]) for p = 1..prefix_len-1.
    mtp_reset(impl_->predictor, 1);
    if (prefix_len > 1) {
        mtp_prefill_kv_cache(impl_->predictor, impl_->d_prompt_tokens + 1, 1, impl_->d_hidden_history, prefix_len - 1);
    }
    mk4_reset(impl_->trunk, prefix_len);
    hip_check(hipDeviceSynchronize(), "m4 prefill sync");

    const auto t_prefill_end = Clock::now();
    res.prefill_ms           = elapsed_ms(t_start, t_prefill_end);
    res.prefill_tps          = res.prefill_ms > 0.0 ? (1000.0 * n_prompt / res.prefill_ms) : 0.0;

    // Seed inputs[0] with prompt[prefix_len] (the final prompt token).
    int * d_inputs = &impl_->d_verify->inputs[0];
    hip_check(hipMemcpyAsync(d_inputs, impl_->d_prompt_tokens + prefix_len, sizeof(int32_t), hipMemcpyDeviceToDevice),
              "seed anchor");

    int            position = prefix_len;
    M4Verification prev{};
    bool           got_first = false;
    auto           t_first   = t_prefill_end;
    auto           t_last    = t_prefill_end;
    const int      eos_id    = ignore_eos ? -1 : impl_->tok.eos_id();

    res.tokens.reserve(static_cast<size_t>(max_tokens));

    while (static_cast<int>(res.tokens.size()) < max_tokens && position < impl_->cfg.capacity) {
        const int rem  = max_tokens - static_cast<int>(res.tokens.size());
        const int rows = std::min({ draft_depth + 1, rem, impl_->cfg.capacity - position });

        const M4Verification cur = impl_->verify_cycle(position, rows, prev, eos_id);

        const auto now = Clock::now();
        if (!got_first) {
            t_first   = now;
            got_first = true;
        }
        t_last = now;

        ++res.spec_cycles;
        res.spec_drafted += (rows - 1);
        res.spec_accepted += cur.accepted;

        bool cancelled = false;
        for (int i = 0; i < cur.emitted_count; ++i) {
            const int32_t tok_id = cur.emitted[i];
            res.tokens.push_back(tok_id);
            if (!ignore_eos && impl_->tok.is_eog(tok_id)) {
                res.stopped_eog = true;
                break;
            }
            if (on_token && !on_token(tok_id)) {
                cancelled = true;
                break;
            }
        }

        position = cur.next_position;
        prev     = cur;
        if (res.stopped_eog || cur.stopped || cancelled) {
            break;
        }
    }

    hip_check(hipDeviceSynchronize(), "m4 finish sync");
    const auto t_end = Clock::now();
    res.ttft_ms      = elapsed_ms(t_start, t_first);
    res.total_ms     = elapsed_ms(t_start, t_end);
    res.decode_ms    = elapsed_ms(t_first, t_last);
    if (res.tokens.size() > 1 && res.decode_ms > 0.0) {
        res.decode_tps = 1000.0 * static_cast<double>(res.tokens.size() - 1) / res.decode_ms;
    }
    return res;
}

}  // namespace gungnir
