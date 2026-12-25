#include "engine.hpp"
#include "memory_stats.hpp"

#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>

// Fixed prompts and slot order for replay. This measures the synchronous
// engine API, including proposal, acceptance and rollback, without HTTP.
int main(int argc, char ** argv) try {
    const bool tokens     = argc >= 4 && std::string_view(argv[argc - 1]) == "--tokens";
    const int  positional = argc - int(tokens);
    if (positional < 3 || positional > 4) {
        std::cerr << "Usage: " << argv[0] << " MODEL.gguf CYCLES [MTP_MIN_PROB] [--tokens]\n";
        return 2;
    }
    const int   cycles   = std::stoi(argv[2]);
    const float min_prob = (positional == 4) ? std::stof(argv[3]) : 0.0f;
    if (cycles < 1 || cycles > 96) {
        throw std::invalid_argument("cycles must be 1..96");
    }
    if (min_prob < 0.0f || min_prob > 1.0f) {
        throw std::invalid_argument("mtp_min_prob must be in [0, 1]");
    }
    gungnir::EngineConfig cfg;
    cfg.model_path         = argv[1];
    cfg.capacity           = 1024;
    cfg.prefill_block_rows = 256;
    cfg.parallel = cfg.speculative_slots = 4;
    cfg.enable_mtp                       = true;
    cfg.draft_vocab_limit                = 65536;
    cfg.mtp_min_prob                     = min_prob;
    gungnir::Engine e(cfg);
    if (!e.has_mtp() || e.batch_memory().snapshot_rows < 12) {
        throw std::runtime_error("expected four Qwen4 predictors");
    }
    using Clock  = std::chrono::steady_clock;
    using Tokens = std::vector<int32_t>;
    using Panel  = std::array<Tokens, 4>;
    Panel             prompts, reference;
    const std::string essay = "Write a detailed 300-word essay about the history of the printing press.";
    for (int i = 0; i < 4; i++) {
        const auto text = "[1797981200.12345678" + std::to_string(i) + " " + std::to_string(i) + "] " + essay;
        prompts[i]      = e.tokenizer().encode(gungnir::Tokenizer::format_chat({
            { "user", text }
        }));
    }
    for (int width : { 1, 2, 3, 4, 8, 12, 16 }) {
        const int        slots = width <= 4 ? 1 : 4, rows = width / slots;
        Panel            warm;
        std::vector<int> warm_commits;
        for (int rep = 0; rep < 3; rep++) {
            gungnir::SpecRequest req[4]{};
            Panel                result;
            std::vector<int>     commits;
            for (int i = 0; i < slots; i++) {
                e.batch_reset(i);
                const int pos   = int(prompts[i].size());
                const int token = e.batch_prefill(i, prompts[i].data(), pos, 0, true);
                req[i]          = { i, token, pos, rows };
                result[i].push_back(token);
            }
            const auto before = gungnir::bench::MemoryStats::capture();
            int        total  = 0;
            int        verified = 0;
            double     ms     = 0;
            for (int j = 0; j < cycles; j++) {
                int        out[16]{}, counts[4]{}, widths[4]{};
                const auto t0 = Clock::now();
                e.batch_speculate_multi(req, slots, out, counts, widths);
                ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                for (int i = 0; i < slots; i++) {
                    int n = counts[i];
                    if (n < 1 || n > widths[i] || widths[i] > rows || (!min_prob && widths[i] != rows)) {
                        throw std::runtime_error("invalid commit count");
                    }
                    verified += widths[i];
                    for (int k = 0; k < n; k++) {
                        const auto token = out[i * 4 + k];
                        if (token < 0 || token >= e.vocab_size()) {
                            throw std::runtime_error("invalid token");
                        }
                        result[i].push_back(token);
                    }
                    req[i].position += n;
                    req[i].token = out[i * 4 + n - 1];
                    total += n;
                    commits.push_back(n);
                }
            }
            const auto after = gungnir::bench::MemoryStats::capture();
            for (int i = 0; i < slots; i++) {
                auto & ref = reference[i];
                for (size_t j = 0; j < result[i].size(); j++) {
                    if (j == ref.size()) {
                        ref.push_back(result[i][j]);
                    } else if (ref[j] != result[i][j]) {
                        throw std::runtime_error("greedy prefix mismatch at width " + std::to_string(width) + " slot " +
                                                 std::to_string(i) + " token " + std::to_string(j));
                    }
                }
            }
            if (!rep) {
                warm         = result;
                warm_commits = commits;
            } else if (warm != result || warm_commits != commits) {
                throw std::runtime_error("replay mismatch");
            }
            std::cout << "{\"width\":" << width << ",\"slots\":" << slots << ",\"rep\":" << rep
                      << ",\"cycles\":" << cycles << ",\"verified\":" << verified << ",\"committed\":" << total
                      << ",\"ms_per_cycle\":" << ms / cycles << ",\"tps\":" << total * 1000 / ms << ",\"counts\":\"";
            for (int c : commits) {
                std::cout << c;
            }
            std::cout << "\"";
            // Include the prefill winner, followed by every committed ID.
            if (tokens) {
                std::cout << ",\"tokens\":[";
                for (int i = 0; i < slots; ++i) {
                    std::cout << (i ? ",[" : "[");
                    for (size_t j = 0; j < result[i].size(); ++j) {
                        std::cout << (j ? "," : "") << result[i][j];
                    }
                    std::cout << "]";
                }
                std::cout << "]";
            }
            after.write_delta(std::cout, before);
            std::cout << "}" << std::endl;
        }
    }
    return 0;
} catch (const std::exception & ex) {
    std::cerr << ex.what() << "\n";
    return 1;
}
