#include "tokenizer.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace gungnir {
namespace {

void check_toks_load(int64_t rc, const toks_diag & diag, const std::string & origin) {
    if (rc != 0) {
        std::string msg = "toks load failed (" + origin + ", code=" + std::to_string(rc) + ")";
        if (diag.what[0] != '\0') {
            msg += ": ";
            msg += diag.what;
        }
        throw std::runtime_error(msg);
    }
}

}  // namespace

Tokenizer::~Tokenizer() {
    if (ctx_) {
        toks_unload(ctx_);
        ctx_ = nullptr;
    }
}

Tokenizer::Tokenizer(Tokenizer && other) noexcept :
    ctx_(other.ctx_),
    info_(other.info_),
    eos_id_(other.eos_id_),
    qwen4_(other.qwen4_),
    eog_ids_(std::move(other.eog_ids_)) {
    other.ctx_ = nullptr;
}

Tokenizer & Tokenizer::operator=(Tokenizer && other) noexcept {
    if (this != &other) {
        if (ctx_) {
            toks_unload(ctx_);
        }
        ctx_       = other.ctx_;
        info_      = other.info_;
        eos_id_    = other.eos_id_;
        qwen4_     = other.qwen4_;
        eog_ids_   = std::move(other.eog_ids_);
        other.ctx_ = nullptr;
    }
    return *this;
}

void Tokenizer::finish_init(const GGUFFile * gguf) {
    info_      = {};
    info_.size = sizeof(info_);
    if (toks_get_info(ctx_, &info_) != 0) {
        throw std::runtime_error("toks_get_info failed");
    }

    auto add_eog = [&](int32_t id) {
        if (id >= 0 && std::find(eog_ids_.begin(), eog_ids_.end(), id) == eog_ids_.end()) {
            eog_ids_.push_back(id);
        }
    };

    if (gguf) {
        qwen4_ = gguf->has_kv("general.architecture") && gguf->kv_string("general.architecture") == "qwen4exp";
        if (gguf->has_kv("tokenizer.ggml.eos_token_id")) {
            eos_id_ = static_cast<int32_t>(gguf->kv("tokenizer.ggml.eos_token_id").as_int());
            add_eog(eos_id_);
        }
        if (gguf->has_kv("tokenizer.ggml.eot_token_id")) {
            add_eog(static_cast<int32_t>(gguf->kv("tokenizer.ggml.eot_token_id").as_int()));
        }
    }
    for (const char * name : { "<|im_end|>", "<|endoftext|>", "<|eot_id|>" }) {
        const int64_t id = toks_token_to_id(ctx_, name, std::char_traits<char>::length(name));
        if (id >= 0) {
            add_eog(static_cast<int32_t>(id));
            if (eos_id_ < 0) {
                eos_id_ = static_cast<int32_t>(id);
            }
        }
    }
}

Tokenizer Tokenizer::from_file(const std::string & path, const GGUFFile * gguf_for_eog) {
    Tokenizer       tok;
    toks_diag       diag{};
    toks_load_opts  opts{};
    opts.size = sizeof(opts);
    opts.tier = TOKS_TIER_AUTO;
    opts.diag = &diag;
    const int64_t rc = toks_load(&tok.ctx_, path.c_str(), &opts);
    check_toks_load(rc, diag, path);
    tok.finish_init(gguf_for_eog);
    return tok;
}

Tokenizer Tokenizer::from_gguf(const GGUFFile & gguf) {
    const std::string json = gguf.synthesize_tokenizer_json();
    Tokenizer         tok;
    toks_diag         diag{};
    toks_load_opts    opts{};
    opts.size = sizeof(opts);
    opts.tier = TOKS_TIER_AUTO;
    opts.diag = &diag;
    const int64_t rc = toks_load_mem_copy(&tok.ctx_, json.data(), json.size(), &opts);
    check_toks_load(rc, diag, "gguf-synthesized tokenizer.json");
    tok.finish_init(&gguf);
    return tok;
}

std::vector<int32_t> Tokenizer::encode(const std::string & text, bool recognize_special) const {
    if (!ctx_) {
        throw std::runtime_error("tokenizer is not loaded");
    }
    const uint64_t cap = toks_encode_bound(ctx_, text.size());
    std::vector<uint32_t> raw(static_cast<size_t>(cap));
    const uint64_t scratch_bytes = toks_scratch_bytes(ctx_, std::max<uint64_t>(text.size(), 64), 0);
    std::vector<uint8_t> scratch(static_cast<size_t>(scratch_bytes));
    if (toks_scratch_init(ctx_, scratch.data(), scratch.size(), 0) != 0) {
        throw std::runtime_error("toks_scratch_init failed");
    }
    const uint32_t flags = (recognize_special ? TOKS_ADDED_ALL : TOKS_ADDED_NONE) | TOKS_NO_POSTPROCESS;
    const int64_t  n     = toks_encode(ctx_, text.data(), text.size(), flags, raw.data(), raw.size(), scratch.data());
    if (n < 0) {
        throw std::runtime_error("toks_encode failed: " + std::to_string(n));
    }
    std::vector<int32_t> ids(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        ids[static_cast<size_t>(i)] = static_cast<int32_t>(raw[static_cast<size_t>(i)]);
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<int32_t> & ids, bool skip_special) const {
    if (!ctx_) {
        throw std::runtime_error("tokenizer is not loaded");
    }
    std::vector<uint32_t> raw(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        raw[i] = static_cast<uint32_t>(ids[i]);
    }
    const uint32_t flags = skip_special ? TOKS_SKIP_SPECIAL : 0u;
    const int64_t  need  = toks_decode(ctx_, raw.data(), raw.size(), flags, nullptr, 0);
    if (need < 0) {
        throw std::runtime_error("toks_decode size query failed: " + std::to_string(need));
    }
    std::string out(static_cast<size_t>(need), '\0');
    if (need > 0) {
        const int64_t got = toks_decode(ctx_, raw.data(), raw.size(), flags,
                                        reinterpret_cast<uint8_t *>(out.data()), out.size());
        if (got < 0) {
            throw std::runtime_error("toks_decode failed: " + std::to_string(got));
        }
    }
    return out;
}

std::string Tokenizer::piece(int32_t id) const {
    if (!ctx_ || id < 0) {
        return {};
    }
    uint64_t        len = 0;
    const uint8_t * ptr = toks_token(ctx_, static_cast<uint32_t>(id), &len);
    if (!ptr || len == 0) {
        return {};
    }
    return std::string(reinterpret_cast<const char *>(ptr), static_cast<size_t>(len));
}

bool Tokenizer::is_eog(int32_t id) const {
    return std::find(eog_ids_.begin(), eog_ids_.end(), id) != eog_ids_.end();
}

std::vector<int32_t> Tokenizer::encode_chat(const std::vector<ChatMessage> & messages,
                                            const ChatOptions &              options) const {
    if (!qwen4_) {
        return encode(format_chat(messages, options.thinking.value_or(false)));
    }
    // Keep the server's thinking-off default. An explicit effort also selects the thinking mode.
    const auto effort = options.effort.value_or(options.thinking.value_or(false) ? "high" : "off");
    if (effort != "off" && effort != "low" && effort != "high" && effort != "xhigh") {
        throw std::invalid_argument("expected reasoning_effort off, low, high or xhigh");
    }
    if (options.thinking && *options.thinking != (effort != "off")) {
        throw std::invalid_argument("conflicting reasoning_effort and enable_thinking");
    }
    std::vector<int32_t> ids;
    auto                 append = [&](const std::string & text, bool special) {
        if (text.empty()) {
            return;
        }
        const auto part = encode(text, special);
        ids.insert(ids.end(), part.begin(), part.end());
    };
    auto trim = [](const std::string & text) {
        constexpr auto ws    = " \t\n\r\f\v";
        const auto     start = text.find_first_not_of(ws);
        return start == std::string::npos ? std::string{} : text.substr(start, text.find_last_not_of(ws) - start + 1);
    };
    size_t last_user = 0;
    if (!options.preserve_thinking.value_or(true)) {
        for (size_t i = 0; i < messages.size(); ++i) {
            if (messages[i].role == "user") {
                last_user = i;
            }
        }
    }
    // Only trusted framing may introduce control IDs. Encode each body independently.
    append("<|im_start|>system\nReasoning effort is set to " + effort + ".<|im_end|>\n", true);
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto & m    = messages[i];
        const auto   role = m.role == "developer" ? "system" : m.role;
        if (role != "user" && role != "system" && role != "assistant" && role != "tool") {
            throw std::invalid_argument("unsupported Qwen4 message role");
        }
        append("<|im_start|>" + role + "\n", true);
        if (role == "assistant") {
            append("<think>", true);
            if (i >= last_user) {
                append(trim(m.reasoning), false);
            }
            append("</think>", true);
            append(trim(m.content), false);
        } else {
            append(m.content, false);
        }
        append(role == "tool" ? "\n<|im_end|>\n" : "<|im_end|>\n", true);
    }
    append(effort == "off" ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>", true);
    return ids;
}

std::string Tokenizer::format_chat(const std::vector<ChatMessage> & messages, bool enable_thinking) {
    std::string out;
    for (const auto & m : messages) {
        out += "<|im_start|>";
        out += m.role;
        out.push_back('\n');
        out += m.content;
        out += "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    if (!enable_thinking) {
        out += "<think>\n\n</think>\n\n";
    }
    return out;
}

Tokenizer::StreamDecoder::StreamDecoder(const Tokenizer & tok, bool skip_special) : ctx_(tok.ctx_) {
    if (!ctx_) {
        throw std::runtime_error("tokenizer is not loaded");
    }
    toks_stream_init(ctx_, &st_, skip_special ? TOKS_SKIP_SPECIAL : 0u);
}

std::string Tokenizer::StreamDecoder::push(int32_t id) {
    const uint32_t uid = static_cast<uint32_t>(id);
    const uint64_t cap = std::max<uint64_t>(toks_stream_bound(ctx_, 1), 64);
    std::string    out(static_cast<size_t>(cap), '\0');
    const int64_t  n = toks_stream_push(ctx_, &st_, &uid, 1, reinterpret_cast<uint8_t *>(out.data()), out.size());
    if (n < 0) {
        throw std::runtime_error("toks_stream_push failed: " + std::to_string(n));
    }
    out.resize(static_cast<size_t>(n));
    return out;
}

std::string Tokenizer::StreamDecoder::flush() {
    std::string   out(256, '\0');
    const int64_t n = toks_stream_flush(ctx_, &st_, reinterpret_cast<uint8_t *>(out.data()), out.size());
    if (n < 0) {
        throw std::runtime_error("toks_stream_flush failed: " + std::to_string(n));
    }
    out.resize(static_cast<size_t>(n));
    return out;
}

}  // namespace gungnir
