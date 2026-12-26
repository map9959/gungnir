#pragma once

#include "engine.hpp"

#include <memory>
#include <vector>

namespace gungnir::qwen4 {

// Standalone C++/HIP inference engine for Qwen4-35B-A3B (`qwen4exp`):
//   - Hyper-Connections (hc=4, low_rank=256) with fused zero-DRAM up+collapse & combine+norm
//   - PLE / Engram n-gram hash embeddings on blk.1 (host-mmap IQ4_NL table + parallel madvise + GPU dilated conv)
//   - 30 Gated DeltaNet layers (sigmoid output gate, merged qkv_gate & beta_alpha, chunked prefill + 2-kernel decode)
//   - 10 Full GQA Attention layers + QSA Lightning Sparse Indexer (compress_ratio=4, top_k=2048)
//   - 256-expert MoE (top-8 routed + 1 shared) + in-file blk.40 MTP speculative drafter
//   - Load-time MQ4/RQ8 weight repacking, BF16/INT8 WMMA, and opt-in Q8_0 KV cache
class Qwen4Engine {
  public:
    Qwen4Engine(const EngineConfig & cfg, GGUFFile && gguf, Tokenizer && tok);
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine &)             = delete;
    Qwen4Engine & operator=(const Qwen4Engine &) = delete;

    const Tokenizer &    tokenizer() const;
    const EngineConfig & config() const;
    int                  vocab_size() const;
    int                  capacity() const;
    bool                 has_mtp() const;
    size_t               gpu_allocated_bytes() const;
    BatchMemory          batch_memory() const;

    void reset();

    // Synchronous host API. Positions count committed inputs, excluding the pending token.
    void    batch_reset(int slot);
    int     batch_restore_prefix(const std::vector<int32_t> & prompt, const std::string & session);
    void    batch_save_prefix(const std::string & session);
    int32_t batch_prefill(int slot, const int32_t * tokens, int count, int position, bool last);
    void    batch_prefill_multi(const PrefillSpan * spans, int n_spans, int32_t * out_seeds);
    // Optionally copy count x vocab_size() diagnostic logits to the host.
    void    batch_decode(const int * slots,
                         const int * tokens,
                         const int * positions,
                         int         count,
                         int *       out,
                         float *     logits = nullptr);
    // After final prefill or speculation on this slot. Verify the pending token
    // plus rows - 1 drafts (0..3); return the number of predictions written.
    int     batch_speculate(int slot, int token, int position, int rows, int * out, int * verified_rows = nullptr);
    void    batch_speculate_multi(const SpecRequest * reqs,
                                  int                 count,
                                  int *               out_tokens,
                                  int *               out_counts,
                                  int *               verified_rows = nullptr);

    int batch_speculate(int token, int position, int rows, int * out) {
        return batch_speculate(0, token, position, rows, out);
    }

    GenerationResult generate_ar(const std::vector<int32_t> & prompt_tokens,
                                 int                          max_tokens,
                                 bool                         ignore_eos = false,
                                 const TokenCallback &        on_token   = {});

    GenerationResult generate_mtp(const std::vector<int32_t> & prompt_tokens,
                                  int                          max_tokens,
                                  int                          draft_depth = 3,
                                  bool                         ignore_eos  = false,
                                  const TokenCallback &        on_token    = {},
                                  const std::string &          session     = {});

    std::vector<float> eval_last_logits(const std::vector<int32_t> & prompt_tokens, const std::string & session = {});

  private:
    friend class ::gungnir::Engine;
    // Admission only, before capturing any graphs that refer to the cache.
    bool release_wide_screen();

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gungnir::qwen4
