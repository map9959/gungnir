// Compare cold dispatch changes separately from actual session hits.
#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace gungnir;
using Clock = std::chrono::steady_clock;

int main(int argc, char ** argv) try {
    if (argc != 4 || (std::string_view(argv[3]) != "split" && std::string_view(argv[3]) != "time")) {
        throw std::runtime_error("usage: prefix-boundaries MODEL DRAFT split|time");
    }
    EngineConfig cfg;
    cfg.model_path        = argv[1];
    cfg.dflash2_path      = argv[2];
    cfg.enable_mtp        = true;
    cfg.draft_vocab_limit = 65536;
    cfg.capacity          = 16896;
    std::string records;
    for (int i = 0; i < 1900; i++) {
        records += "Shelf " + std::to_string(i) + " has " + std::to_string(i % 37) + " items.\n";
    }
    const bool                      split = std::string_view(argv[3]) == "split";
    std::vector<std::vector<float>> reference;
    for (int block : { 4096, 512, 256 }) {
        cfg.prefill_block_rows = block;
        cfg.prefix_cache       = !split;
        Engine     e(cfg);
        const auto all   = e.tokenizer().encode(records, false);
        size_t     index = 0;
        for (int n : { 512, 513, 576, 640, 982, 1024, 1536, 2048, 3072, 4096, 8192, 16384 }) {
            if (all.size() < size_t(n)) {
                throw std::runtime_error("short fixture");
            }
            std::vector<int32_t> ids(all.begin(), all.begin() + n);
            if (split) {
                if (n > 4096) {
                    continue;
                }
                auto row = e.eval_last_logits(ids);
                if (!std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); })) {
                    throw std::runtime_error("nonfinite");
                }
                if (block == 4096) {
                    reference.push_back(std::move(row));
                    continue;
                }
                const auto & ref = reference.at(index++);
                double       err = 0;
                for (size_t j = 0; j < row.size(); j++) {
                    err = std::max(err, std::abs(double(row[j]) - ref.at(j)));
                }
                std::cout << "block=" << block << " n=" << n << " max_abs=" << err << std::endl;
                continue;
            }
            if (n != 512 && n != 1024 && n != 2048 && n != 4096 && n != 8192 && n != 16384) {
                continue;
            }
            const auto cold = e.eval_last_logits(ids);
            if (cold.size() != size_t(e.vocab_size()) ||
                !std::all_of(cold.begin(), cold.end(), [](float x) { return std::isfinite(x); }) ||
                e.eval_last_logits(ids, "check") != cold || e.eval_last_logits(ids, "check") != cold) {
                throw std::runtime_error("dense replay mismatch at " + std::to_string(n));
            }
            for (int rep = 0; rep <= 2; rep++) {
                ids.back()               = all[n - 1 - rep];
                const auto           key = std::to_string(n) + "-" + std::to_string(rep);
                std::vector<int32_t> baseline;
                for (int i : { 0, 1, 2, 3, 4 }) {
                    double first  = -1;
                    auto   begin  = Clock::now();
                    auto   result = e.generate_m4(
                        ids, 32, 7, true,
                        [&](int32_t) {
                            if (first < 0) {
                                first = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
                            }
                            return true;
                        },
                        i == 0 || i == 4 ? "" : key);
                    if (i == 0) {
                        baseline = result.tokens;
                    }
                    int expected = (i == 2 || i == 3) ? n : 0;
                    if (result.cached_tokens != expected || result.tokens != baseline || baseline.size() != 32 ||
                        first <= 0) {
                        throw std::runtime_error("replay mismatch at " + std::to_string(n));
                    }
                    std::cout << "n=" << n << " rep=" << rep << " leg=" << i << " cached=" << result.cached_tokens
                              << " first_ms=" << first << " total_ms=" << result.total_ms << std::endl;
                }
            }
        }
        if (!split) {
            break;
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
