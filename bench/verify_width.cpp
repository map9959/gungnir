#include "engine.hpp"
#include "memory_stats.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

// Fixed prompts and slot order for replay. This measures the synchronous
// engine API, including proposal, acceptance and rollback, without HTTP.
int main(int argc, char ** argv) try {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " MODEL.gguf CYCLES [MTP_MIN_PROB] [--tokens] [--width N] [--essay press|lighthouse]\n";
        return 2;
    }
    constexpr std::array widths{ 1, 2, 3, 4, 8, 12, 16 };
    size_t               end    = 0;
    const int            cycles = std::stoi(argv[2], &end);
    if (end != std::string_view(argv[2]).size()) {
        throw std::invalid_argument("expected an integer cycle count");
    }
    float            min_prob = 0;
    bool             tokens   = false;
    int              selected = 0;
    std::string_view topic    = "press";
    for (int i = 3; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--tokens") {
            tokens = true;
        } else if (arg == "--width" && i + 1 < argc && !selected) {
            const std::string value = argv[++i];
            selected                = std::stoi(value, &end);
            if (end != value.size() || std::find(widths.begin(), widths.end(), selected) == widths.end()) {
                throw std::invalid_argument("width must be 1, 2, 3, 4, 8, 12 or 16");
            }
        } else if (arg == "--essay" && i + 1 < argc) {
            topic = argv[++i];
            if (topic != "press" && topic != "lighthouse") {
                throw std::invalid_argument("essay must be press or lighthouse");
            }
        } else if (i == 3 && arg.substr(0, 2) != "--") {
            min_prob = std::stof(argv[i], &end);
            if (end != arg.size()) {
                throw std::invalid_argument("expected a numeric mtp_min_prob");
            }
        } else {
            throw std::invalid_argument("unknown or incomplete option: " + std::string(arg));
        }
    }
    // At width eight each of the four slots advances by at most two tokens per cycle.
    const int max_cycles = selected == 8 ? 230 : 96;
    if (cycles < 1 || cycles > max_cycles) {
        throw std::invalid_argument("cycles must be 1.." + std::to_string(max_cycles));
    }
    if (!std::isfinite(min_prob) || min_prob < 0.0f || min_prob > 1.0f) {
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
    const std::string essay =
        topic == "press" ? "Write a detailed 300-word essay about the history of the printing press." :
                           "Write a detailed 500-word essay on the construction and history of coastal lighthouses.";
    for (int i = 0; i < 4; i++) {
        const auto text = "[1797981200.12345678" + std::to_string(i) + " " + std::to_string(i) + "] " + essay;
        prompts[i]      = e.tokenizer().encode_chat({
            { "user", text }
        });
    }
    for (int width : widths) {
        if (selected && width != selected) {
            continue;
        }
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
