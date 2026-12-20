#include "backend.hpp"
#include "engine.hpp"
#include "m4_trunk.hpp"
#include "m4_verify.hpp"
#include "megakernel.hpp"
#include "mtp.hpp"
#include "prefill.hpp"
#include "qwen4_engine.hpp"
#include "repack.hpp"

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
    float *          d_trunk_hidden   = nullptr;  // [4, 2048]
    int *            d_trunk_argmax   = nullptr;  // [4]
    M4Verification * d_verify         = nullptr;

    void * alloc_bytes(size_t bytes, bool zero = false) {
        if (cfg.memory_cap_bytes > 0 && allocated_bytes + bytes > cfg.memory_cap_bytes) {
            throw std::runtime_error("GPU memory cap exceeded");
        }
        size_t free_b = 0, total_b = 0;
        hip_check(hipMemGetInfo(&free_b, &total_b), "hipMemGetInfo");
        if (bytes + cfg.memory_reserve_bytes > free_b) {
            throw std::runtime_error("insufficient free GPU memory respecting reserve");
        }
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
        if (cfg.capacity < 256 || cfg.capacity % 256 != 0 || cfg.capacity > 262144) {
            throw std::invalid_argument("capacity must be a multiple of 256 in [256, 262144]");
        }
        gguf                   = GGUFFile(cfg.model_path);
        const std::string arch = gguf.kv_string("general.architecture");
        if (arch != "qwen35moe" && arch != "qwen4exp") {
            throw std::runtime_error("unsupported GGUF architecture: " + arch + " (expected qwen35moe or qwen4exp)");
        }

        if (!cfg.tokenizer_path.empty()) {
            tok = Tokenizer::from_file(cfg.tokenizer_path, &gguf);
        } else {
            tok = Tokenizer::from_gguf(gguf);
        }

        if (arch == "qwen4exp") {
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

        // Single canonical GPU weight bank: upload full GGUF tensor payload once in 256 MiB chunks.
        const uint64_t span      = gguf.payload_span_bytes();
        device_weights           = static_cast<uint8_t *>(alloc_bytes(static_cast<size_t>(span)));
        const uint8_t *    src   = gguf.mapped_data() + gguf.tensor_data_offset();
        constexpr uint64_t chunk = uint64_t(256) << 20;
        for (uint64_t off = 0; off < span; off += chunk) {
            const uint64_t n = std::min(chunk, span - off);
            hip_check(hipMemcpy(device_weights + off, src + off, static_cast<size_t>(n), hipMemcpyHostToDevice),
                      "weight upload");
        }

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
                states[i].conv_state = alloc_bytes(conv_bytes, true);
                states[i].recurrent  = alloc_bytes(rec_bytes, true);
                state_buffers.push_back({ states[i].conv_state, conv_bytes });
                state_buffers.push_back({ states[i].recurrent, rec_bytes });
            } else {
                const size_t kv_bytes = cfg.kv_q8 ? (size_t(kv_width / 256) * cfg.capacity * 272) :
                                                    (size_t(kv_width) * cfg.capacity * sizeof(uint16_t));
                states[i].kc          = alloc_bytes(kv_bytes, true);
                states[i].vc          = alloc_bytes(kv_bytes, true);
                state_buffers.push_back({ states[i].kc, kv_bytes });
                state_buffers.push_back({ states[i].vc, kv_bytes });
            }
        }

        // Initialize M3 megakernel + standalone prefiller.
        mk     = mk_create(cfg.capacity);
        int pb = cfg.prefill_block_rows;
        while (pb > cfg.capacity && pb > 64) {
            pb >>= 1;
        }
        prefiller = prefill_create(cfg.capacity, pb);
        prefill_set_attention_mode(prefiller, cfg.prefill_attn_mode);
        prefill_set_gdn_mode(prefiller, cfg.prefill_gdn_mode);
        prefill_set_kv_q8(prefiller, cfg.kv_q8);

        const bool want_mtp = cfg.enable_mtp && gguf.has_tensor("blk.40.nextn.eh_proj.weight");
        if (want_mtp) {
            trunk = mk4_create(cfg.capacity);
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
        if (cfg.repack_mode != "none" && cfg.repack_mode != "rq8" && cfg.repack_mode != "mq4-dense" &&
            cfg.repack_mode != "mq4") {
            throw std::invalid_argument("invalid repack_mode (expected none|rq8|mq4-dense|mq4): " + cfg.repack_mode);
        }
        auto maybe_repack = [&](Matrix m, int target_type) -> Matrix {
            if (!target_type || m.type != 8 || m.experts != 1) {
                return m;
            }
            void * dst       = nullptr;
            size_t out_bytes = 0;
            Matrix rm        = repack::repack_q8_matrix(m, target_type, dst, out_bytes);
            owned.push_back({ dst, out_bytes });
            allocated_bytes += out_bytes;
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
            mk4_set_graph_mode(trunk, true);
            mk4_set_kv_q8(trunk, cfg.kv_q8);
        }

        d_logits = alloc<float>(vocab);
        d_argmax = alloc<int>(1);

        if (want_mtp) {
            init_mtp();
        }
    }

    void init_mtp() {
        predictor           = mtp_create(cfg.capacity);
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
        d_prompt_tokens  = alloc<int>(cfg.capacity);
        d_catchup_tokens = alloc<int>(4);
        d_mtp_hidden     = alloc<float>(4 * dim);
        d_mtp_logits     = alloc<float>(size_t(4) * vocab);
        d_mtp_argmax     = alloc<int>(4);
        d_trunk_hidden   = alloc<float>(4 * dim);
        d_trunk_argmax   = alloc<int>(4);
        d_verify         = alloc<M4Verification>(1, true);
        mtp_ready        = true;
    }

    void reset_state() {
        hip_check(hipDeviceSynchronize(), "reset sync");
        for (const auto & buf : state_buffers) {
            hip_check(hipMemset(buf.ptr, 0, buf.bytes), "reset state zero");
        }
        prefill_reset(prefiller, 0);
        if (trunk) {
            mk4_reset(trunk, 0);
        }
        if (predictor) {
            mtp_reset(predictor, 0);
        }
    }

    // Run standalone prefill over tokens[0..n-1] and compute argmax of last token's logits.
    int32_t run_prefill_with_seed(const std::vector<int32_t> & tokens, float * out_hidden) {
        const int n = static_cast<int>(tokens.size());
        if (n <= 0 || n > cfg.capacity) {
            throw std::invalid_argument("prompt length out of capacity");
        }
        if (n == 1) {
            mk_step(mk, tokens[0], 0, d_logits, d_argmax);
            if (out_hidden) {
                mk_copy_hidden(mk, out_hidden);
            }
        } else {
            // Standalone prefiller processes full prompt and produces last-row logits.
            float * hidden_dst = out_hidden ? out_hidden : alloc_scratch_hidden(n);
            prefill_run(prefiller, tokens.data(), n, 0, hidden_dst, d_logits, nullptr);
            argmax_f32_kernel<<<1, 256>>>(d_logits, vocab, d_argmax);
            hip_check(hipGetLastError(), "prefill argmax");
        }
        int32_t seed = 0;
        hip_check(hipMemcpy(&seed, d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost), "seed readback");
        return seed;
    }

    float * scratch_hidden_     = nullptr;
    size_t  scratch_hidden_rows = 0;

    float * alloc_scratch_hidden(int rows) {
        if (static_cast<size_t>(rows) > scratch_hidden_rows) {
            scratch_hidden_     = alloc<float>(size_t(cfg.capacity) * dim);
            scratch_hidden_rows = static_cast<size_t>(cfg.capacity);
        }
        return scratch_hidden_;
    }
};

Engine::Engine(const EngineConfig & cfg) : impl_(std::make_unique<Impl>()) {
    impl_->cfg = cfg;
    impl_->init();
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

int Engine::capacity() const {
    return impl_->qwen4 ? impl_->qwen4->capacity() : impl_->cfg.capacity;
}

bool Engine::has_mtp() const {
    return impl_->qwen4 ? impl_->qwen4->has_mtp() : impl_->mtp_ready;
}

size_t Engine::gpu_allocated_bytes() const {
    return impl_->qwen4 ? impl_->qwen4->gpu_allocated_bytes() : impl_->allocated_bytes;
}

void Engine::reset() {
    if (impl_->qwen4) {
        impl_->qwen4->reset();
        return;
    }
    impl_->reset_state();
}

std::vector<float> Engine::eval_last_logits(const std::vector<int32_t> & prompt_tokens) {
    if (impl_->qwen4) {
        return impl_->qwen4->eval_last_logits(prompt_tokens);
    }
    impl_->reset_state();
    (void) impl_->run_prefill_with_seed(prompt_tokens, nullptr);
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
    const int n_prompt = static_cast<int>(prompt_tokens.size());
    if (max_tokens < 0 || n_prompt + max_tokens > impl_->cfg.capacity) {
        throw std::invalid_argument("prompt + max_tokens exceeds capacity");
    }

    GenerationResult res;
    res.prompt_tokens = n_prompt;
    if (max_tokens == 0) {
        return res;
    }

    const auto t_start = Clock::now();
    impl_->reset_state();

    int32_t    token   = impl_->run_prefill_with_seed(prompt_tokens, nullptr);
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
                                     const TokenCallback &        on_token) {
    if (impl_->qwen4) {
        return impl_->qwen4->generate_mtp(prompt_tokens, max_tokens, draft_depth, ignore_eos, on_token);
    }
    if (!impl_->mtp_ready) {
        throw std::runtime_error("MTP is not enabled or blk.40 is absent from this GGUF");
    }
    if (prompt_tokens.empty() || draft_depth < 0 || draft_depth > 3) {
        throw std::invalid_argument("invalid M4 prompt or draft_depth (0..3)");
    }
    const int n_prompt = static_cast<int>(prompt_tokens.size());
    if (max_tokens < 0 || n_prompt + max_tokens > impl_->cfg.capacity) {
        throw std::invalid_argument("prompt + max_tokens exceeds capacity");
    }
    if (draft_depth == 0 || max_tokens <= 1 || n_prompt < 2) {
        return generate_m3(prompt_tokens, max_tokens, ignore_eos, on_token);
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
    bool           has_prev = false;
    M4Verification prev{};
    bool           got_first = false;
    auto           t_first   = t_prefill_end;
    auto           t_last    = t_prefill_end;
    const int      eos_id    = ignore_eos ? -1 : impl_->tok.eos_id();

    res.tokens.reserve(static_cast<size_t>(max_tokens));

    while (static_cast<int>(res.tokens.size()) < max_tokens && position < impl_->cfg.capacity) {
        const int rem  = max_tokens - static_cast<int>(res.tokens.size());
        const int rows = std::min({ draft_depth + 1, rem, impl_->cfg.capacity - position });

        if (rows > 1) {
            float * hidden_ptr = nullptr;
            int *   top_ptr    = nullptr;
            if (!has_prev) {
                mtp_step_device(impl_->predictor, d_inputs, position,
                                impl_->d_hidden_history + size_t(position - 1) * impl_->dim, impl_->d_mtp_hidden,
                                impl_->d_mtp_logits, impl_->d_mtp_argmax);
                hidden_ptr = impl_->d_mtp_hidden;
                top_ptr    = impl_->d_mtp_argmax;
            } else {
                const int a = prev.replay_rows;
                mtp_rewind(impl_->predictor, prev.position + 1);
                if (a > 0) {
                    hip_check(hipMemcpyAsync(impl_->d_catchup_tokens, d_inputs + 1, size_t(a) * sizeof(int32_t),
                                             hipMemcpyDeviceToDevice),
                              "mtp catchup copy");
                }
                hip_check(hipMemcpyAsync(impl_->d_catchup_tokens + a, &impl_->d_verify->next_anchor, sizeof(int32_t),
                                         hipMemcpyDeviceToDevice),
                          "mtp catchup anchor");
                mtp_batch_device(impl_->predictor, impl_->d_catchup_tokens, prev.position + 1, impl_->d_trunk_hidden,
                                 a + 1, impl_->d_mtp_hidden, impl_->d_mtp_logits, impl_->d_mtp_argmax, MTPHeadLast);
                hidden_ptr = impl_->d_mtp_hidden + size_t(a) * impl_->dim;
                top_ptr    = impl_->d_mtp_argmax;
            }
            hip_check(hipMemcpyAsync(d_inputs + 1, top_ptr, sizeof(int32_t), hipMemcpyDeviceToDevice), "draft 1");
            for (int rank = 2; rank < rows; ++rank) {
                mtp_step_device(impl_->predictor, d_inputs + (rank - 1), position + rank - 1, hidden_ptr,
                                impl_->d_mtp_hidden, impl_->d_mtp_logits, impl_->d_mtp_argmax);
                hidden_ptr = impl_->d_mtp_hidden;
                hip_check(
                    hipMemcpyAsync(d_inputs + rank, impl_->d_mtp_argmax, sizeof(int32_t), hipMemcpyDeviceToDevice),
                    "draft rank");
            }
        }
        if (has_prev) {
            hip_check(hipMemcpyAsync(d_inputs, &impl_->d_verify->next_anchor, sizeof(int32_t), hipMemcpyDeviceToDevice),
                      "next anchor");
        }

        mk4_verify(impl_->trunk, d_inputs, rows, position, has_prev ? prev.replay_rows : 0, nullptr,
                   impl_->d_trunk_argmax, impl_->d_trunk_hidden);

        const int meta[5] = { rows, position, impl_->cfg.capacity, impl_->vocab, eos_id };
        hip_check(hipMemcpyAsync(&impl_->d_verify->rows, meta, sizeof(meta), hipMemcpyHostToDevice), "verify meta");
        hip_check(hipMemcpyAsync(&impl_->d_verify->target_top[0], impl_->d_trunk_argmax, size_t(rows) * sizeof(int32_t),
                                 hipMemcpyDeviceToDevice),
                  "verify target_top");
        m4_verify_greedy(impl_->d_verify);

        M4Verification cur{};
        hip_check(hipMemcpy(&cur, impl_->d_verify, sizeof(cur), hipMemcpyDeviceToHost), "verify readback");
        if (cur.error != 0) {
            throw std::runtime_error("M4 GPU verification error: " + std::to_string(cur.error));
        }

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
        has_prev = true;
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
