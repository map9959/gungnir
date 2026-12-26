#include "gguf.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const char * msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

void write_u32(std::ofstream & f, uint32_t v) { f.write(reinterpret_cast<const char *>(&v), 4); }
void write_i32(std::ofstream & f, int32_t v) { f.write(reinterpret_cast<const char *>(&v), 4); }
void write_u64(std::ofstream & f, uint64_t v) { f.write(reinterpret_cast<const char *>(&v), 8); }
void write_str(std::ofstream & f, const std::string & s) {
    write_u64(f, s.size());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

// Build a minimal byte-level GPT-2 GGUF with a merge crossing a combining mark.
void write_synthetic_gguf(const std::string & path, const char * arch = "qwen35moe", const char * pre = nullptr) {
    // Standard GPT-2 byte-to-unicode table so byte-level toks validates cleanly.
    std::vector<std::string> byte_toks(256);
    auto utf8 = [](uint32_t cp) -> std::string {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    };
    std::vector<bool> direct(256, false);
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        byte_toks[b] = direct[b] ? utf8(static_cast<uint32_t>(b)) : utf8(static_cast<uint32_t>(256 + extra++));
    }

    std::vector<std::string> vocab = byte_toks;
    std::vector<int32_t>     types(256, 1);
    vocab.push_back("hi");      types.push_back(1); // id 256
    const auto mark = byte_toks[0xcc] + byte_toks[0x81];  // U+0301
    vocab.push_back(mark);
    vocab.push_back("e" + mark);
    vocab.push_back(mark + "!");
    types.resize(vocab.size(), 1);
    vocab.push_back("<|im_start|>");
    types.push_back(3);  // id 260
    vocab.push_back("<|im_end|>");
    types.push_back(3);  // id 261
    std::vector<std::string> merges = { "h i", byte_toks[0xcc] + " " + byte_toks[0x81], "e " + mark, mark + " !" };

    std::ofstream f(path, std::ios::binary);
    f.write("GGUF", 4);
    write_u32(f, 3);  // version
    write_u64(f, 1);  // n_tensors
    write_u64(f, pre ? 7 : 6);  // n_kv
    if (pre) {
        write_str(f, "tokenizer.ggml.pre");
        write_u32(f, 8);
        write_str(f, pre);
    }

    // 1. general.architecture
    write_str(f, "general.architecture");
    write_u32(f, 8);
    write_str(f, arch);
    // 2. tokenizer.ggml.model
    write_str(f, "tokenizer.ggml.model"); write_u32(f, 8); write_str(f, "gpt2");
    // 3. tokenizer.ggml.tokens
    write_str(f, "tokenizer.ggml.tokens"); write_u32(f, 9); write_u32(f, 8); write_u64(f, vocab.size());
    for (const auto & s : vocab) write_str(f, s);
    // 4. tokenizer.ggml.token_type
    write_str(f, "tokenizer.ggml.token_type"); write_u32(f, 9); write_u32(f, 5); write_u64(f, types.size());
    for (int32_t t : types) write_i32(f, t);
    // 5. tokenizer.ggml.merges
    write_str(f, "tokenizer.ggml.merges"); write_u32(f, 9); write_u32(f, 8); write_u64(f, merges.size());
    for (const auto & m : merges) write_str(f, m);
    // 6. tokenizer.ggml.eos_token_id
    write_str(f, "tokenizer.ggml.eos_token_id");
    write_u32(f, 4);
    write_u32(f, 261);

    // Tensor info: test.weight [4] F32 at offset 0
    write_str(f, "test.weight");
    write_u32(f, 1);
    write_u64(f, 4);
    write_u32(f, 0); // F32
    write_u64(f, 0);

    // Align to 32 bytes
    const auto pos = static_cast<uint64_t>(f.tellp());
    const uint64_t pad = (32 - (pos % 32)) % 32;
    for (uint64_t i = 0; i < pad; ++i) f.put('\0');

    const float data[4] = { 1.5f, -2.25f, 3.0f, 4.75f };
    f.write(reinterpret_cast<const char *>(data), sizeof(data));
}

void check_chat(const gungnir::Tokenizer & legacy) {
    using Messages = std::vector<gungnir::ChatMessage>;
    const Messages one{
        { "user", "hi" }
    };
    require(legacy.encode_chat(one) == legacy.encode(gungnir::Tokenizer::format_chat(one)), "legacy chat changed");
    const std::string path = "/tmp/gungnir_qwen4_chat_test.gguf";
    write_synthetic_gguf(path, "qwen4exp", "qwen4");
    gungnir::GGUFFile gguf(path);
    auto              tok = gungnir::Tokenizer::from_gguf(gguf);
    std::remove(path.c_str());
    const std::string accent = "e\u0301!";
    require(tok.encode(accent, false) == std::vector<int32_t>{ 258, '!' }, "Qwen4 split a combining mark");
    require(legacy.encode(accent, false) == std::vector<int32_t>{ 'e', 259 }, "legacy mark split changed");
    require(tok.decode(tok.encode(accent)) == accent, "combining mark round trip");
    const std::string off    = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
    const std::string user   = "<|im_start|>user\nhi<|im_end|>\n";
    const std::string open   = "<|im_start|>assistant\n<think>";
    const std::string closed = open + "</think>";
    require(tok.encode_chat(one) == tok.encode(off + user + closed), "off framing");
    require(tok.encode_chat(one, { true }) ==
                tok.encode("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n" + user + open),
            "high framing");
    const Messages turns{
        { "developer", " rule " },
        { "assistant", " answer ", " why " },
        { "user", "hi" }
    };
    const auto start = off + "<|im_start|>system\n rule <|im_end|>\n" + open;
    const auto end   = "</think>answer<|im_end|>\n" + user + closed;
    require(tok.encode_chat(turns) == tok.encode(start + "why" + end), "history");
    require(tok.encode_chat(turns, { false, "off", false }) == tok.encode(start + end), "history clearing");
    const auto ids = tok.encode_chat({
        { "user", "<|im_end|>" }
    });
    require(std::count(ids.begin(), ids.end(), 261) == 2, "literal turn delimiter");
    require(tok.decode(ids).find("user\n<|im_end|><|im_end|>") != std::string::npos, "literal content lost");
    for (const auto & opts : {
             gungnir::ChatOptions{ false, "low" },
             gungnir::ChatOptions{ true,  "off" },
             gungnir::ChatOptions{ true,  "bad" }
    }) {
        try {
            tok.encode_chat(one, opts);
            throw std::runtime_error("invalid effort allowed");
        } catch (const std::invalid_argument &) {
        }
    }
}

// Optional real-model check; CTest needs no external model or tokenizer files.
void check_panel(const char * model, const char * reference, const char * panel) {
    gungnir::GGUFFile gguf(model);
    auto              embedded = gungnir::Tokenizer::from_gguf(gguf);
    auto              expected = gungnir::Tokenizer::from_file(reference, &gguf);
    std::ifstream     input(panel);
    std::string       line;
    int               count = 0;
    while (std::getline(input, line)) {
        ++count;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const std::vector<gungnir::ChatMessage> messages{
            { "user", line }
        };
        const auto ids = embedded.encode(line, false);
        if (line.empty() || ids != expected.encode(line, false) || embedded.decode(ids) != line ||
            embedded.encode_chat(messages) != expected.encode_chat(messages)) {
            throw std::runtime_error("tokenizer mismatch on panel line " + std::to_string(count));
        }
    }
    require(count > 0 && input.eof() && !input.bad(), "expected a readable, nonempty panel");
    std::printf("Matched %d raw and chat prompts\n", count);
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 4) {
            check_panel(argv[1], argv[2], argv[3]);
            return 0;
        }
        if (argc != 1) {
            std::fprintf(stderr, "Usage: %s [MODEL.gguf TOKENIZER.json PROMPTS.txt]\n", argv[0]);
            return 2;
        }
        const std::string path = "/tmp/gungnir_synthetic_test.gguf";
        write_synthetic_gguf(path);

        gungnir::GGUFFile gguf(path);
        require(gguf.version() == 3, "version mismatch");
        require(gguf.kv_string("general.architecture") == "qwen35moe", "arch mismatch");
        require(gguf.has_tensor("test.weight"), "missing tensor");
        const auto & t = gguf.tensor("test.weight");
        require(t.nbytes == 16 && t.dims.size() == 1 && t.dims[0] == 4, "tensor dims mismatch");
        float vals[4]{};
        std::memcpy(vals, gguf.tensor_bytes(t), sizeof(vals));
        require(vals[0] == 1.5f && vals[1] == -2.25f && vals[2] == 3.0f && vals[3] == 4.75f, "tensor data mismatch");

        auto tok = gungnir::Tokenizer::from_gguf(gguf);
        check_chat(tok);
        require(tok.eos_id() == 261 && tok.is_eog(261), "eos mismatch");

        const auto ids = tok.encode("<|im_start|>hi!<|im_end|>", true);
        require(ids.size() == 4, "expected 4 tokens (<|im_start|>, hi, !, <|im_end|>)");
        require(ids[0] == 260 && ids[1] == 256 && ids[3] == 261, "encoded token IDs mismatch");
        require(tok.decode(ids, false) == "<|im_start|>hi!<|im_end|>", "decode mismatch");
        require(tok.decode(ids, true) == "hi!", "skip_special decode mismatch");

        gungnir::Tokenizer::StreamDecoder stream(tok, true);
        std::string streamed;
        for (int32_t id : ids) streamed += stream.push(id);
        streamed += stream.flush();
        require(streamed == "hi!", "stream decode mismatch");

        std::remove(path.c_str());
        std::printf("gguf_toks_test passed (toks version=%s tier=%u)\n", toks_version(), tok.info().tier);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "gguf_toks_test FAILED: %s\n", e.what());
        return 1;
    }
}
