// Measure the work a single prior prefill checkpoint could skip. Every
// request runs full prefill from scratch; no history crosses requests.
#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using Clock  = std::chrono::steady_clock;
using Tokens = std::vector<int32_t>;

constexpr int chunk = 256;

struct Turn {
    Tokens ids;
    int    common;
    int    reusable;
    int    seed = -1;
};

// Only non-final, complete chunks from the previous prompt are candidates.
// A final chunk can take a different path and produces the next token.
std::vector<Turn> conversation(const gungnir::Tokenizer & tok, int records, bool edit) {
    std::vector<Turn>                 turns;
    std::vector<gungnir::ChatMessage> messages{
        { "system", "Summarize the following inventory records." }
    };
    for (int i = 0; i < records; ++i) {
        messages[0].content += "\nShelf " + std::to_string(i) + " holds " + std::to_string((17 * i + 3) % 97) +
                               " blue folders and " + std::to_string((23 * i + 1) % 71) + " red folders.";
    }
    for (int i = 0; i < 6; ++i) {
        if (edit && i == 3) {
            messages[0].content.insert(0, "Correction: ");
        }
        messages.push_back({ "user", "Report the number of blue folders on shelf " + std::to_string(i) + "." });
        auto ids    = tok.encode_chat(messages);
        int  common = 0, reusable = 0;
        if (!turns.empty()) {
            const auto & prev = turns.back().ids;
            common          = int(std::mismatch(prev.begin(), prev.end(), ids.begin(), ids.end()).first - prev.begin());
            const int limit = std::min({ common, int(prev.size()) - 1, int(ids.size()) - 1 });
            reusable        = limit / chunk * chunk;
        }
        turns.push_back({ std::move(ids), common, reusable });
        messages.push_back({ "assistant", "There are " + std::to_string((17 * i + 3) % 97) + " blue folders." });
    }
    return turns;
}

// Advance with the actual greedy seed and compare the entire next row.
// Run the uncached control first so unrelated work overwrites live state.
void check(gungnir::Engine & engine, const Turn & turn, const std::string & session) {
    const auto &       ids  = turn.ids;
    const int          size = int(ids.size()), slot = 0;
    const int          boundary = (size - 1) / chunk * chunk;
    Tokens             reference;
    std::vector<float> logits;
    logits.reserve(4 * engine.vocab_size());
    for (bool keyed : { false, true }) {
        engine.batch_reset(slot);
        int pos = keyed ? engine.batch_restore_prefix(ids, session) : 0;
        if (keyed && pos != turn.reusable) {
            throw std::runtime_error("wrong restored prefix");
        }
        int seed = -1;
        while (pos < size) {
            const int n = std::min(chunk, size - pos);
            seed        = engine.batch_prefill(slot, ids.data() + pos, n, pos, pos + n == size);
            pos += n;
            if (keyed && pos == boundary) {
                engine.batch_save_prefix(session);
            }
        }
        if (seed < 0 || seed >= engine.vocab_size()) {
            throw std::runtime_error("invalid seed");
        }
        Tokens             generated{ seed };
        std::vector<float> row(engine.vocab_size());
        for (int step = 0; step < 4; ++step) {
            int token = -1;
            engine.batch_decode(&slot, &generated.back(), &pos, 1, &token, row.data());
            if (!std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); })) {
                throw std::runtime_error("nonfinite logits");
            }
            if (!keyed) {
                logits.insert(logits.end(), row.begin(), row.end());
            } else if (!std::equal(row.begin(), row.end(), logits.begin() + step * row.size())) {
                throw std::runtime_error("logit mismatch");
            }
            generated.push_back(token);
            ++pos;
        }
        if (keyed && generated != reference) {
            throw std::runtime_error("greedy mismatch");
        }
        reference = generated;
    }
}
}  // namespace

int main(int argc, char ** argv) try {
    const bool replay = argc == 3 && std::string_view(argv[2]) == "--check";
    if (argc != 2 && !replay) {
        std::cerr << "Usage: gungnir-prefix-cost MODEL.gguf [--check]\n";
        return 2;
    }
    gungnir::EngineConfig cfg;
    cfg.model_path         = argv[1];
    cfg.capacity           = 4096;
    cfg.parallel           = 2;
    cfg.prefill_block_rows = cfg.prefill_chunk = chunk;
    cfg.enable_mtp                             = true;
    cfg.prefix_cache                           = replay;
    cfg.draft_vocab_limit                      = 65536;
    gungnir::Engine engine(cfg);
    if (!engine.has_mtp() || !engine.tokenizer().uses_qwen4_chat()) {
        throw std::runtime_error("expected Qwen4 with MTP");
    }
    if (!replay) {
        std::cout << std::fixed << std::setprecision(3)
                  << "records,edit,rep,turn,tokens,common,reusable,full_ms,prefix_ms,seed\n";
    }
    for (const auto & [records, edit] : {
             std::pair{ 6,   false },
             { 48,  false },
             { 160, false },
             { 48,  true  }
    }) {
        auto turns = conversation(engine.tokenizer(), records, edit);
        if (replay) {
            for (auto & t : turns) {
                check(engine, t, std::to_string(records) + (edit ? "edit" : ""));
            }
            std::cout << "matched " << records << " edit=" << edit << std::endl;
            continue;
        }
        for (int rep = 0; rep <= 2; ++rep) {
            int turn = 0;
            for (auto & t : turns) {
                const int size = int(t.ids.size());
                engine.batch_reset(0);
                const auto start = Clock::now();
                auto       split = start;
                int        seed  = -1;
                for (int pos = 0; pos < size; pos += chunk) {
                    const int n = std::min(chunk, size - pos);
                    seed        = engine.batch_prefill(0, t.ids.data() + pos, n, pos, pos + n == size);
                    if (pos + n == t.reusable) {
                        split = Clock::now();
                    }
                }
                const auto end = Clock::now();
                if (seed < 0 || seed >= engine.vocab_size() || (rep && seed != t.seed)) {
                    throw std::runtime_error("invalid or inconsistent prefill seed");
                }
                t.seed = seed;
                if (rep) {
                    using Ms = std::chrono::duration<double, std::milli>;
                    std::cout << records << ',' << edit << ',' << rep << ',' << turn << ',' << size << ',' << t.common
                              << ',' << t.reusable << ',' << Ms(end - start).count() << ',' << Ms(split - start).count()
                              << ',' << seed << '\n';
                }
                ++turn;
            }
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
