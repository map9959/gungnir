#pragma once

#include "gguf.hpp"
#include "toks.h"

#include <cstdint>
#include <string>
#include <vector>

namespace gungnir {

struct ChatMessage {
    std::string role;
    std::string content;
};

class Tokenizer {
  public:
    Tokenizer() = default;
    ~Tokenizer();

    Tokenizer(const Tokenizer &) = delete;
    Tokenizer & operator=(const Tokenizer &) = delete;
    Tokenizer(Tokenizer && other) noexcept;
    Tokenizer & operator=(Tokenizer && other) noexcept;

    // Load from an explicit HuggingFace tokenizer.json (or model directory).
    static Tokenizer from_file(const std::string & path, const GGUFFile * gguf_for_eog = nullptr);

    // Load directly from a GGUF file's embedded tokenizer.ggml.* metadata via toks_load_mem_copy.
    static Tokenizer from_gguf(const GGUFFile & gguf);

    std::vector<int32_t> encode(const std::string & text, bool recognize_special = true) const;
    std::string          decode(const std::vector<int32_t> & ids, bool skip_special = false) const;
    std::string          piece(int32_t id) const;

    bool                         is_eog(int32_t id) const;
    const std::vector<int32_t> & eog_ids() const { return eog_ids_; }
    int32_t                      eos_id() const { return eos_id_; }
    uint32_t                     vocab_size() const { return info_.n_ids; }
    const toks_info &            info() const { return info_; }

    // Canonical Qwen3.5/3.6 ChatML formatting (matches thinking-disabled and thinking-enabled prompts).
    static std::string format_chat(const std::vector<ChatMessage> & messages, bool enable_thinking = false);

    class StreamDecoder {
      public:
        explicit StreamDecoder(const Tokenizer & tok, bool skip_special = true);
        std::string push(int32_t id);
        std::string flush();

      private:
        const toks_ctx * ctx_ = nullptr;
        toks_stream      st_{};
    };

  private:
    toks_ctx *           ctx_     = nullptr;
    toks_info            info_{};
    int32_t              eos_id_  = -1;
    std::vector<int32_t> eog_ids_;

    void finish_init(const GGUFFile * gguf);
};

}  // namespace gungnir
