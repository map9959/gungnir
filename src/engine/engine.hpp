#pragma once

#include "gguf.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace gungnir {

struct EngineConfig {
    std::string model_path;
    std::string tokenizer_path;  // Optional explicit tokenizer.json; empty = load from GGUF metadata via toks
    int         capacity             = 8448;
    int         prefill_block_rows   = 4096;
    int         prefill_attn_mode    = 1;       // 0 = exact, 1 = flash
    int         prefill_gdn_mode     = 1;       // 0 = step, 1 = ordered batch
    bool        enable_mtp           = false;   // Load blk.40 + M4 trunk/predictor if present
    int         draft_vocab_limit    = 0;       // 0 = full 248K head, >0 = lossless shortlist (e.g. 65536)
    bool        kv_q8                = false;   // Opt-in Q8_0 KV cache (272 B/tok/head vs 512 B FP16)
    std::string repack_mode          = "none";  // "none" | "rq8" (lossless) | "mq4-dense" | "mq4" (4-bit dense+head)
    size_t      memory_cap_bytes     = size_t(32) << 30;
    size_t      memory_reserve_bytes = size_t(2) << 30;
};

struct GenerationResult {
    std::vector<int32_t> tokens;
    int                  prompt_tokens = 0;
    double               prefill_ms    = 0.0;
    double               ttft_ms       = 0.0;
    double               decode_ms     = 0.0;  // First-to-last publication window
    double               total_ms      = 0.0;
    double               prefill_tps   = 0.0;
    double               decode_tps    = 0.0;
    int                  spec_cycles   = 0;
    int                  spec_drafted  = 0;
    int                  spec_accepted = 0;
    bool                 stopped_eog   = false;
};

using TokenCallback = std::function<bool(int32_t token_id)>;  // Return false to cancel

class Engine {
  public:
    explicit Engine(const EngineConfig & cfg);
    ~Engine();

    Engine(const Engine &)             = delete;
    Engine & operator=(const Engine &) = delete;

    const Tokenizer &    tokenizer() const;
    const EngineConfig & config() const;
    int                  vocab_size() const;
    int                  capacity() const;
    bool                 has_mtp() const;
    size_t               gpu_allocated_bytes() const;

    void reset();

    GenerationResult generate_m3(const std::vector<int32_t> & prompt_tokens,
                                 int                          max_tokens,
                                 bool                         ignore_eos = false,
                                 const TokenCallback &        on_token   = {});

    GenerationResult generate_m4(const std::vector<int32_t> & prompt_tokens,
                                 int                          max_tokens,
                                 int                          draft_depth = 3,
                                 bool                         ignore_eos  = false,
                                 const TokenCallback &        on_token    = {});

    // Run prefill + last-token step and return full host FP32 logits for oracle/KLD verification.
    std::vector<float> eval_last_logits(const std::vector<int32_t> & prompt_tokens);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gungnir
