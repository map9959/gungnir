#include "qwen4_reference.hpp"

#include "engine.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>

using namespace qwen4_reference;

int main(int argc, char ** argv) try {
    const bool cached = argc == 6 && std::string(argv[1]) == "check-cached";
    if (argc != 6 || (!cached && std::string(argv[1]) != "check" && std::string(argv[1]) != "freeze")) {
        std::cerr << "Usage: gungnir-qwen4-reference check IDS LOGITS MODEL MAX_KLD\n"
                     "       gungnir-qwen4-reference check-cached IDS LOGITS MODEL MAX_KLD\n"
                     "       gungnir-qwen4-reference freeze IDS LOGITS STEP OUT.gnor\n";
        return 2;
    }
    std::ifstream ids(argv[2]), data(argv[3], std::ios::binary);
    if (!ids || !data) {
        throw std::runtime_error("cannot open reference files");
    }
    const Trace t    = read_ids(ids);
    size_t      used = 0;
    if (std::string(argv[1]) == "freeze") {
        const auto step = std::stoul(argv[4], &used);
        if (argv[4][used] || step >= t.greedy.size()) {
            throw std::runtime_error("invalid step");
        }
        Tokens prefix;
        Row    row;
        replay(t, data, [&](size_t i, const Tokens & p, const Row & r) {
            if (i == step) {
                prefix = p;
                row    = r;
            }
        });
        std::ofstream out(argv[5], std::ios::binary);
        export_oracle(out, t, step, prefix, row);
        out.close();
        if (!out) {
            throw std::runtime_error("cannot finalize oracle");
        }
        return 0;
    }
    const double limit = std::stod(argv[5], &used);
    if (argv[5][used] || !std::isfinite(limit) || limit < 0) {
        throw std::runtime_error("invalid MAX_KLD");
    }
    gungnir::EngineConfig cfg;
    cfg.model_path = argv[4];
    cfg.capacity   = capacity;
    if (cached) {
        cfg.parallel = 2;  // The batch API requires two slots; only slot zero is active.
    }
    gungnir::Engine engine(cfg);
    if (engine.vocab_size() != vocab) {
        throw std::runtime_error("wrong model vocabulary");
    }
    size_t matches = 0, over_limit = 0;
    double sum_kld = 0, max_kld = 0, max_abs = 0;
    std::cout << std::setprecision(10);
    replay(t, data, [&](size_t i, const Tokens & prefix, const Row & ref) {
        Row candidate;
        if (!cached || i == 0) {
            candidate = engine.eval_last_logits(prefix);
            if (cached) {
                engine.batch_reset(0);
                const int seed = engine.batch_prefill(0, prefix.data(), int(prefix.size()), 0, true);
                if (seed != std::max_element(candidate.begin(), candidate.end()) - candidate.begin()) {
                    throw std::runtime_error("cached and standalone prompt predictions differ");
                }
            }
        } else {
            const int slot = 0, pos = int(prefix.size()) - 1;
            int       token = -1;
            candidate.resize(vocab);
            engine.batch_decode(&slot, &prefix.back(), &pos, 1, &token, candidate.data());
        }
        const auto s = compare(ref, candidate);
        std::cout << "step=" << i << " expected=" << t.greedy[i] << " actual=" << s.token << " full_kld=" << s.kld
                  << " max_abs=" << s.max_abs;
        if (s.token != t.greedy[i]) {
            std::cout << " reference_gap=" << ref[t.greedy[i]] - ref[s.token]
                      << " candidate_gap=" << candidate[s.token] - candidate[t.greedy[i]];
        } else {
            ++matches;
        }
        std::cout << '\n';
        over_limit += s.kld > limit;
        sum_kld += s.kld;
        max_kld = std::max(max_kld, s.kld);
        max_abs = std::max(max_abs, s.max_abs);
    });
    std::cout << "forced_matches=" << matches << "/" << t.greedy.size() << " over_limit=" << over_limit
              << " mean_kld=" << sum_kld / t.greedy.size() << " max_kld=" << max_kld << " max_abs=" << max_abs << '\n';
    const auto generated = engine.generate_m3(t.prompt, int(t.greedy.size()), true).tokens;
    const auto mismatch  = std::mismatch(t.greedy.begin(), t.greedy.end(), generated.begin(), generated.end());
    std::cout << "m3_greedy_prefix=" << (mismatch.first - t.greedy.begin()) << "/" << t.greedy.size() << '\n';
    return matches == t.greedy.size() && !over_limit && generated == t.greedy ? 0 : 1;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 2;
}
