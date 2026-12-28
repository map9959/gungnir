// Full-model checkpoint replay, including intervening decode and cancellation.
#include "engine.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main(int argc, char ** argv) try {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: gungnir-prefix-check MODEL.gguf [DRAFT.gguf]\n";
        return 2;
    }
    gungnir::EngineConfig cfg;
    cfg.model_path        = argv[1];
    cfg.capacity          = 8448;
    cfg.enable_mtp        = true;
    cfg.draft_vocab_limit = 65536;
    cfg.prefix_cache      = true;
    cfg.spec_stats        = true;
    if (argc == 3) {
        cfg.dflash2_path = argv[2];
    }
    gungnir::Engine e(cfg);
    std::string     records;
    for (int i = 0; i < 900; ++i) {
        records += "Shelf " + std::to_string(i) + " contains " + std::to_string(i % 37) + " folders.\n";
    }
    const auto all = e.tokenizer().encode(records, false);
    if (all.size() < 8200) {
        throw std::runtime_error("short fixture");
    }
    std::vector<int32_t> ids;
    auto                 run = [&](const std::string & session, int expected, bool cancel = false) {
        auto r = e.generate_m4(ids, 32, argc == 3 ? 7 : 3, true, [&](int32_t) { return !cancel; }, session);
        std::cout << ids.size() << " cached=" << r.cached_tokens << " prefill_ms=" << r.prefill_ms << std::endl;
        if (r.cached_tokens != expected || r.tokens.size() != (cancel ? 1u : 32u)) {
            throw std::runtime_error("bad hit or length");
        }
        return r.tokens;
    };
    // A greedy-only prompt may use the compact target screen. Dense
    // exports and exact retry checkpoints must still contain every logit.
    for (int n : { 4, 5, 15, 16, 17, 53, 97, 255, 256 }) {
        ids.assign(all.begin(), all.begin() + n);
        const auto dense = e.eval_last_logits(ids);
        if (dense.size() != size_t(e.vocab_size()) ||
            !std::all_of(dense.begin(), dense.end(), [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("invalid prompt distribution");
        }
        const auto winner = std::max_element(dense.begin(), dense.end()) - dense.begin();
        if (run("", 0, true).front() != winner) {
            throw std::runtime_error("prompt winner mismatch at " + std::to_string(n));
        }
    }
    // Cold callback generation may expose a seed before the last cache
    // updates finish. Cancellation must still drain all pending work.
    for (int n : { 4, 5, 97, 2049, 4100, 4101 }) {
        ids.assign(all.begin(), all.begin() + n);
        const auto reference = e.generate_m4(ids, 32, argc == 3 ? 7 : 3, true);
        if (run("", 0, true).front() != reference.tokens.at(0) || run("", 0) != reference.tokens) {
            throw std::runtime_error("cold callback mismatch at " + std::to_string(n));
        }
    }
    if (argc == 3) {
        // A named checkpoint fills MTP eagerly. Cold sparse generation
        // must reproduce the same proposals after switching predictors.
        const auto suffix = e.tokenizer().encode("\nExplain the history of the printing press in detail.\n", false);
        for (int n : { 2051, 2052, 2053, 4096 }) {
            ids.assign(all.begin(), all.begin() + n - suffix.size());
            ids.insert(ids.end(), suffix.begin(), suffix.end());
            auto compare = [&](const std::string & session) {
                auto r      = e.generate_m4(ids, 64, 7, true, [](int32_t) { return true; }, session);
                int  blocks = 0;
                for (const auto & s : r.by_depth) {
                    blocks += s.dflash_cycles;
                }
                std::cout << n << " blocks=" << blocks << " cycles=" << r.spec_cycles << " drafts=" << r.spec_drafted
                          << std::endl;
                return r;
            };
            const auto eager = compare("sparse");
            const auto cold  = compare("");
            if (cold.tokens != eager.tokens || cold.spec_drafted != eager.spec_drafted ||
                cold.spec_cycles != eager.spec_cycles) {
                throw std::runtime_error("sparse MTP replay mismatch at " + std::to_string(n));
            }
        }
        for (int n : { 256, 512, 1024, 2048, 4095, 4096 }) {
            ids.assign(all.begin(), all.begin() + n);
            const auto cold      = e.eval_last_logits(ids);
            const auto reference = run("", 0);
            if (run("retry", 0) != reference || e.eval_last_logits(ids, "retry") != cold ||
                run("retry", n) != reference) {
                throw std::runtime_error("exact retry mismatch");
            }
            ids.back()        = (ids.back() + 1) % e.vocab_size();
            const auto edited = run("", 0);
            if (run("retry", 0) != edited || run("retry", n) != edited || run("other", 0) != edited) {
                throw std::runtime_error("edited short prompt mismatch");
            }
        }
        // Two outputs leave no room for proposals: the second callback
        // is necessarily the verified bonus token.
        int  calls = 0;
        auto r     = e.generate_m4(ids, 2, 7, true, [&](int32_t) { return ++calls < 2; }, "other");
        if (calls != 2 || r.cached_tokens != 4096) {
            throw std::runtime_error("bonus cancellation");
        }
        run("other", 0);

        // Only one group of the first chunk survives a 2,047-row
        // suffix. A later, shorter suffix needs the whole saved window.
        ids.assign(all.begin(), all.begin() + 6143);
        run("shrink", 0);
        ids.resize(4097);
        // Stop after one verification pass, before timing-based fallback.
        // A broken draft ring may still reproduce all verified tokens.
        auto probe = [&](const std::string & session) {
            return e.generate_m4(ids, 9, 7, true, [n = 0](int32_t) mutable { return ++n < 2; }, session);
        };
        const auto fresh = probe("");
        const auto hit   = probe("shrink");
        if (fresh.cached_tokens != 0 || hit.cached_tokens != 4096 || fresh.spec_cycles != 1 || hit.spec_cycles != 1 ||
            !fresh.spec_drafted || hit.spec_drafted != fresh.spec_drafted || hit.spec_accepted != fresh.spec_accepted ||
            hit.tokens != fresh.tokens) {
            throw std::runtime_error("shortened suffix draft mismatch");
        }
    }
    ids.assign(all.begin(), all.begin() + 4096);
    run("A", 0);
    ids.push_back(all[4096]);
    run("A", argc == 3 ? 4096 : 0);
    for (int n : { 4097, 4100, 4101, 4683, 6200 }) {
        ids.assign(all.begin(), all.begin() + n);
        const auto cold     = e.eval_last_logits(ids);
        const auto restored = e.eval_last_logits(ids, "A");
        if (cold != restored || !std::all_of(cold.begin(), cold.end(), [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("dense replay mismatch at " + std::to_string(n));
        }
        const auto reference = run("", 0);
        if (run("A", 4096) != reference) {
            throw std::runtime_error("continuation mismatch");
        }
    }
    // Shrinking back inside the draft window, changing session and editing a prefix.
    run("B", 0);
    ids.resize(4200);
    // B was saved without warming the draft ring. Only plain MTP can reuse it.
    const auto short_ref = run("", 0);
    if (run("B", argc == 3 ? 0 : 4096) != short_ref) {
        throw std::runtime_error("draft window mismatch");
    }
    run("A", 0);
    run("B", 0);
    run("A", 0);
    ids[4095]         = (ids[4095] + 1) % e.vocab_size();
    const auto edited = run("A", 0);
    run("A", 4096, true);
    if (run("A", 0) != edited || run("A", 4096) != edited) {
        throw std::runtime_error("edited replay mismatch");
    }
    // Plain MTP may merge two 4096-row chunks when the arena fits.
    // DFlash2 falls back to MTP here but retains its 4096-row arena.
    ids.assign(all.begin(), all.begin() + 8200);
    const auto long_ref = run("", 0);
    if (run("long", 0) != long_ref) {
        throw std::runtime_error("long save mismatch");
    }
    auto r = e.generate_m4(ids, 32, argc == 3 ? 7 : 3, true, {}, "long");
    std::cout << "long cached=" << r.cached_tokens << '\n';
    if ((r.cached_tokens != 4096 && r.cached_tokens != 8192) || r.tokens != long_ref) {
        throw std::runtime_error("long restore mismatch");
    }
    if (argc == 3 && r.cached_tokens == 8192) {
        ids.resize(8192);
        // A non-final boundary has no distribution. Recompute the last chunk.
        auto exact = run("", 0);
        if (run("long", 4096) != exact || run("long", 8192) != exact ||
            e.eval_last_logits(ids) != e.eval_last_logits(ids, "long")) {
            throw std::runtime_error("long retry mismatch");
        }
        ids.push_back(all[8192]);
        if (run("long", 8192) != run("", 0)) {
            throw std::runtime_error("long append mismatch");
        }
        ids[6000] = (ids[6000] + 1) % e.vocab_size();
        if (run("long", 4096) != run("", 0)) {
            throw std::runtime_error("long edit mismatch");
        }
        run("long", 8192, true);
        run("long", 0);
        run("new", 0);
    }
    std::cout << "prefix replay passed\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
