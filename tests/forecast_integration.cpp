// Manual Qwen4 full-model regression: compare each wider verifier with an
// eight-row run, including cancellation, reset and the dense-to-sparse transition.
#include "engine.hpp"

#include <algorithm>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace {
using Tokens = std::vector<int32_t>;

void check_stats(const gungnir::GenerationResult & result, int rows, bool cancelled) {
    int cycles = 0, accepted = 0, drafted = 0;
    for (int d = 0; d < int(std::size(result.by_depth)); ++d) {
        const auto & s = result.by_depth[d];
        if (s.cycles && (d >= rows || (d > 7 && d != 11 && d != 15))) {
            throw std::runtime_error("unexpected forecast depth " + std::to_string(d));
        }
        cycles += s.cycles;
        accepted += s.accepted;
        drafted += d * s.cycles;
        if (d > 7) {
            int survived = s.cycles, hits = 0;
            for (int i = 0; i < d; ++i) {
                if (s.dflash_accepted[i] < 0 || s.dflash_accepted[i] > survived) {
                    throw std::runtime_error("invalid accepted prefix");
                }
                survived = s.dflash_accepted[i];
                hits += survived;
            }
            if (s.cycles != s.dflash_cycles || hits != s.accepted || s.rejected != s.cycles - survived) {
                throw std::runtime_error("inconsistent wide verification counters");
            }
        }
    }
    // Verification can finish the block before a callback cancels publication.
    const int extra = 1 + cycles + accepted - int(result.tokens.size());
    if (cycles != result.spec_cycles || accepted != result.spec_accepted || drafted != result.spec_drafted ||
        extra < 0 || extra > (cancelled ? rows - 1 : 0)) {
        throw std::runtime_error("inconsistent generation totals");
    }
}

void run_width(const gungnir::EngineConfig & cfg, Tokens & standard, Tokens & crossing) {
    gungnir::Engine engine(cfg);
    const char *    request =
        "Produce a CSV table of 100 sensor records with columns id,minute,temperature,humidity. Use consecutive ids "
        "starting at 1000, minutes in steps of five from zero, temperature cycling from 20 through 24, and humidity "
        "cycling from 50 through 59. Include all rows.";
    const auto    prompt      = engine.tokenizer().encode_chat({
        { "user", request }
    });
    // Insert space tokens inside the user message, keeping the chat framing.
    const auto    other       = engine.tokenizer().encode_chat({
        { "user", "." }
    });
    const auto    first       = std::mismatch(prompt.begin(), prompt.end(), other.begin(), other.end()).first;
    constexpr int padded_size = 1640;
    const auto    space       = engine.tokenizer().encode(" ", false);
    if (first == prompt.begin() || first == prompt.end() || prompt.size() >= padded_size || space.size() != 1 ||
        engine.capacity() != cfg.capacity) {
        throw std::runtime_error("unexpected prompt or context size");
    }
    Tokens padded = prompt;
    padded.insert(padded.begin() + (first - prompt.begin()), padded_size - prompt.size(), space.front());

    const int rows     = cfg.max_batch_rows;
    auto      generate = [&](const Tokens & input, int length, Tokens & reference, int cancel = 0) {
        engine.reset();
        Tokens     visible;
        const auto result = engine.generate_m4(input, length, 7, true, [&](int32_t id) {
            visible.push_back(id);
            return int(visible.size()) != cancel;
        });
        if (result.prompt_tokens != int(input.size()) || visible != result.tokens ||
            int(visible.size()) != (cancel ? cancel : length)) {
            throw std::runtime_error("callback or length mismatch");
        }
        if (rows == 8 && !cancel && reference.empty()) {
            reference = visible;
        }
        if (int(reference.size()) != length || !std::equal(visible.begin(), visible.end(), reference.begin())) {
            throw std::runtime_error("greedy output changed at width " + std::to_string(rows));
        }
        check_stats(result, rows, cancel != 0);
        if (rows > 8 && !cancel && !result.by_depth[rows - 1].cycles) {
            throw std::runtime_error("did not exercise configured forecast width");
        }
        std::cout << "rows=" << rows << " prompt=" << input.size() << " output=" << visible.size()
                  << " passes=" << result.spec_cycles << " width12=" << result.by_depth[11].cycles
                  << " width16=" << result.by_depth[15].cycles << '\n';
    };
    generate(prompt, 512, standard);
    if (rows > 8) {
        generate(prompt, 512, standard, 110);
        generate(prompt, 512, standard, 233);
    }
    generate(padded, cfg.capacity - padded_size, crossing);
    generate(prompt, 512, standard);
}
}  // namespace

int main(int argc, char ** argv) try {
    if (argc != 3) {
        std::cerr << "Usage: gungnir-forecast-test MODEL.gguf DRAFT.gguf\n";
        return 2;
    }
    gungnir::EngineConfig cfg;
    cfg.model_path   = argv[1];
    cfg.dflash2_path = argv[2];
    cfg.enable_mtp = cfg.spec_stats = true;
    cfg.draft_vocab_limit           = 65536;
    cfg.capacity                    = 2304;
    Tokens standard, crossing;
    for (int rows : { 8, 12, 16 }) {
        cfg.max_batch_rows = rows;
        run_width(cfg, standard, crossing);
    }
    std::cout << "forecast replay passed\n";
    return 0;
} catch (const std::exception & ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
