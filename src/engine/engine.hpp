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
    int         capacity           = 8448;
    int         prefill_block_rows = 8192;      // Upper bound; backend and memory limits may lower it.
    bool        prefix_cache       = false;     // One Qwen4 M4 checkpoint, keyed by caller session.
    int         prefill_attn_mode  = 1;         // 0 = exact, 1 = flash
    int         prefill_gdn_mode   = 1;         // 0 = step, 1 = ordered batch
    bool        enable_mtp         = false;     // Load blk.40 + M4 trunk/predictor if present
    int         draft_vocab_limit  = 0;         // 0 = full head; affects drafting only, never target verification
    float       mtp_min_prob       = 0.0f;      // 0 = disabled; stop MTP draft chain when draft prob < mtp_min_prob
    std::string dflash2_path;                   // Optional Qwen4 single-stream block drafter
    bool        kv_q8                = false;   // Opt-in Q8_0 KV cache (272 B/tok/head vs 512 B FP16)
    std::string repack_mode          = "none";  // "none" | "rq8" (lossless) | "mq4-dense" | "mq4" (4-bit dense+head)
    size_t      memory_cap_bytes     = size_t(32) << 30;
    size_t      memory_reserve_bytes = size_t(2) << 30;
    int         parallel             = 1;  // Independent resident histories, not speculative depth.
    int         speculative_slots    = 1;  // First N histories may use independent predictors.
    int         max_batch_rows       = 16;
    int         prefill_chunk        = 256;
    bool        batch_cooperative    = false;
    bool        batch_stats          = false;
    bool        spec_stats           = false;  // Standalone Qwen4 MTP cycle diagnostics.
};

struct BatchMemory {
    size_t weights       = 0;  // GGUF device payload and repacks
    size_t histories     = 0;  // all resident trunk histories
    size_t resident      = 0;  // includes workspaces and predictor storage
    size_t deferred      = 0;
    int    snapshot_rows = 0;  // Shared Qwen4 rollback capacity, zero for engines without a pool.
};

struct SpecCycleStats {
    int    cycles        = 0;
    int    accepted      = 0;
    int    rejected      = 0;
    int    above_prefix  = 0;
    double draft_ms      = 0;
    double verify_ms     = 0;
    double commit_ms     = 0;
    int    dflash_cycles = 0;     // Block verification cycles, including row forecasts before MTP fallback.
    int    dflash_accepted[15]{};  // Prefix surviving through each proposal, excluding MTP fallback.
};

struct GenerationResult {
    std::vector<int32_t> tokens;
    int                  prompt_tokens   = 0;
    int                  cached_tokens   = 0;
    double               prefill_ms      = 0.0;
    double               queue_ms        = 0.0;
    double               ttft_ms         = 0.0;
    double               decode_ms       = 0.0;  // First-to-last publication window
    double               total_ms        = 0.0;
    double               prefill_tps     = 0.0;
    double               decode_tps      = 0.0;
    int                  spec_cycles     = 0;
    int                  spec_drafted    = 0;
    int                  spec_accepted   = 0;
    int                  peak_batch_rows = 0;
    bool                 stopped_eog     = false;
    SpecCycleStats       by_depth[16]{};
};

struct PrefillSpan {
    int             slot     = 0;
    const int32_t * tokens   = nullptr;
    int             count    = 0;
    int             position = 0;
    bool            last     = false;
};

struct SpecRequest {
    int slot     = 0;
    int token    = 0;
    int position = 0;
    int rows     = 1;  // 1..4 (anchor + draft_depth)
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
    const char *         model_id() const;
    int                  capacity() const;
    bool                 has_mtp() const;
    size_t               gpu_allocated_bytes() const;
    BatchMemory          batch_memory() const;

    void reset();

    // Single GPU owner only. All pointers here are host pointers; a call completes
    // before a slot can be reused. Positions count consumed tokens, not samples.
    void    batch_reset(int slot);
    // Slot zero only. Restore after reset; save after full non-final chunks.
    int     batch_restore_prefix(const std::vector<int32_t> & prompt, const std::string & session);
    void    batch_save_prefix(const std::string & session);
    int32_t batch_prefill(int slot, const int32_t * tokens, int count, int position, bool last);
    void    batch_prefill_multi(const PrefillSpan * spans, int n_spans, int32_t * out_seeds);
    void    batch_decode(const int * slots,
                         const int * tokens,
                         const int * positions,
                         int         count,
                         int *       out,
                         float *     logits    = nullptr,
                         bool        prefer_m3 = false);
    int     batch_speculate(int slot, int token, int position, int rows, int * out, int * verified_rows = nullptr);
    // Shared batched speculative verification across multiple slots in one trunk pass.
    // out_tokens has stride 4 per request (reqs[i] writes out_counts[i] tokens at out_tokens + 4*i).
    // Optional verified_rows reports actual widths including anchors, in request order, after confidence stops.
    void    batch_speculate_multi(const SpecRequest * reqs,
                                  int                 count,
                                  int *               out_tokens,
                                  int *               out_counts,
                                  int *               verified_rows = nullptr);

    GenerationResult generate_m3(const std::vector<int32_t> & prompt_tokens,
                                 int                          max_tokens,
                                 bool                         ignore_eos = false,
                                 const TokenCallback &        on_token   = {});

    GenerationResult generate_m4(const std::vector<int32_t> & prompt_tokens,
                                 int                          max_tokens,
                                 int                          draft_depth = 3,
                                 bool                         ignore_eos  = false,
                                 const TokenCallback &        on_token    = {},
                                 const std::string &          session     = {});

    // Run prefill + last-token step and return full host FP32 logits for oracle/KLD verification.
    std::vector<float> eval_last_logits(const std::vector<int32_t> & prompt_tokens, const std::string & session = {});

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gungnir
