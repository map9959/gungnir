#include "engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using gungnir::Engine;
constexpr double max_kld   = 1e-3;
constexpr float  unwritten = std::numeric_limits<float>::quiet_NaN();

struct Request {
    std::string          name;
    int                  slot, steps;
    std::vector<int32_t> prompt;
    std::vector<int>     greedy;
    std::vector<float>   logits;
    int                  cursor = 0, step = 0;

    Request(const char * id, int resident, int length, int decodes) :
        name(id),
        slot(resident),
        steps(decodes),
        prompt(length),
        greedy(decodes + 1, -1) {
        for (int i = 0; i < length; ++i) {
            prompt[i] = 100 + (id[0] * 997 + i * 173) % 10000;
        }
    }
};

void check_token(const Request & r, int step, int token, int vocab) {
    if (token < 0 || token >= vocab || token != r.greedy.at(step)) {
        throw std::runtime_error(r.name + " step " + std::to_string(step) + ": expected " +
                                 std::to_string(r.greedy.at(step)) + ", got " + std::to_string(token));
    }
}

// Keep chunk boundaries identical so the gate measures changes due to scheduling.
void prefill_chunk(Engine & engine, Request & r, bool record = false) {
    if (!r.cursor) {
        engine.batch_reset(record ? 0 : r.slot);
    }
    const int left  = static_cast<int>(r.prompt.size()) - r.cursor;
    const int count = std::min(left, engine.config().prefill_chunk);
    const int seed =
        engine.batch_prefill(record ? 0 : r.slot, r.prompt.data() + r.cursor, count, r.cursor, count == left);
    r.cursor += count;
    if (count == left) {
        if (record) {
            r.greedy[0] = seed;
        }
        check_token(r, 0, seed, engine.vocab_size());
    }
}

void isolate(Engine & engine, Request & r) {
    const int vocab = engine.vocab_size();
    const int slot  = 0;
    r.logits.resize(size_t(r.steps) * vocab, unwritten);
    while (r.cursor < int(r.prompt.size())) {
        prefill_chunk(engine, r, true);
    }
    for (int i = 0; i < r.steps; ++i) {
        int     position = r.cursor + i;
        float * row      = r.logits.data() + size_t(i) * vocab;
        engine.batch_decode(&slot, &r.greedy[i], &position, 1, &r.greedy[i + 1], row);
        check_token(r, i + 1, r.greedy[i + 1], vocab);
        if (!std::all_of(row, row + vocab, [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error(r.name + " nonfinite isolated logits at step " + std::to_string(i + 1));
        }
    }
    r.cursor            = 0;
    const auto original = engine.generate_m3(r.prompt, r.steps + 1, true).tokens;
    engine.batch_reset(0);
    const int contiguous = engine.batch_prefill(0, r.prompt.data(), r.prompt.size(), 0, true);
    if (original.empty() || contiguous != original.front()) {
        throw std::runtime_error(r.name + ": original and batched contiguous prefill seeds disagree");
    }
    const auto mismatch = std::mismatch(original.begin(), original.end(), r.greedy.begin(), r.greedy.end());
    std::printf("%s original-path greedy prefix (diagnostic): %td/%zu\n", r.name.c_str(),
                mismatch.first - original.begin(), r.greedy.size());
}

struct Metrics {
    double worst_kl = 0, max_error = 0, signal = 0, noise = 0;

    void compare(const Request & r, const float * actual, int vocab) {
        const auto    label = r.name + " step " + std::to_string(r.step + 1);
        const float * ref   = r.logits.data() + size_t(r.step) * vocab;
        if (!std::all_of(actual, actual + vocab, [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error(label + ": nonfinite batched logits");
        }
        const double pmax = *std::max_element(ref, ref + vocab);
        const double qmax = *std::max_element(actual, actual + vocab);
        double       zp = 0, zq = 0, weighted_delta = 0;
        for (int i = 0; i < vocab; ++i) {
            const double p = ref[i] - pmax, q = actual[i] - qmax;
            const double weight = std::exp(p);
            zp += weight;
            zq += std::exp(q);
            weighted_delta += weight * (p - q);
            const double delta = double(ref[i]) - actual[i];
            max_error          = std::max(max_error, std::abs(delta));
            signal += double(ref[i]) * ref[i];
            noise += delta * delta;
        }
        const double kl = weighted_delta / zp + std::log(zq / zp);
        if (!std::isfinite(kl) || kl > max_kld) {
            throw std::runtime_error(label + ": KLD " + std::to_string(kl));
        }
        worst_kl = std::max(worst_kl, kl);
    }
};

void run(Engine & engine) {
    Request a("A", 0, 73, 8), b("B", 1, 31, 4), c("C", 2, 67, 4), d("D", 1, 11, 2);
    for (auto * r : { &a, &b, &c, &d }) {
        isolate(engine, *r);
    }

    Metrics   metrics;
    const int vocab  = engine.vocab_size();
    auto      decode = [&](std::vector<Request *> rows) {
        std::vector<int> slots, tokens, positions, out(rows.size(), -1);
        for (auto * r : rows) {
            if (r->cursor != int(r->prompt.size()) || r->step >= r->steps) {
                throw std::logic_error("invalid decode schedule for " + r->name);
            }
            slots.push_back(r->slot);
            tokens.push_back(r->greedy[r->step]);  // Previous output already checked.
            positions.push_back(r->cursor + r->step);
        }
        std::vector<float> logits(rows.size() * vocab, unwritten);
        engine.batch_decode(slots.data(), tokens.data(), positions.data(), int(rows.size()), out.data(), logits.data());
        size_t i = 0;
        for (auto * r : rows) {
            metrics.compare(*r, logits.data() + i * vocab, vocab);
            check_token(*r, r->step + 1, out[i], vocab);
            ++r->step;
            ++i;
        }
    };

    prefill_chunk(engine, a);
    prefill_chunk(engine, b);
    prefill_chunk(engine, a);
    prefill_chunk(engine, a);
    decode({ &b, &a });
    prefill_chunk(engine, c);
    decode({ &a, &b });
    prefill_chunk(engine, c);
    decode({ &b, &a });
    prefill_chunk(engine, c);
    decode({ &c, &a, &b });
    prefill_chunk(engine, d);  // B retired; reset its slot while A and C are live.
    decode({ &a, &d, &c });
    decode({ &d, &c, &a });
    decode({ &c, &a });
    decode({ &a });
    for (auto * r : { &a, &b, &c, &d }) {
        if (r->step != r->steps) {
            throw std::logic_error("incomplete schedule for " + r->name);
        }
    }
    if (engine.config().parallel == 16) {
        // Alternate two known streams across tile boundaries. Exercise a
        // partially occupied last tile and non-contiguous slot permutations.
        std::vector<Request> copies;
        for (int i = 0; i < 16; ++i) {
            copies.push_back(i % 2 ? a : b);
            auto & r = copies.back();
            r.name += " wide slot " + std::to_string(i);
            r.cursor = r.step = 0;
            r.slot            = (i * 7) % 16;
            while (r.cursor < int(r.prompt.size())) {
                prefill_chunk(engine, r);
            }
        }
        for (int n : { 16, 15, 8, 5, 4 }) {
            std::vector<Request *> rows;
            for (int i = 0; i < n; ++i) {
                rows.push_back(&copies[n == 4 ? 2 * i + 1 : i]);
            }
            decode(rows);
        }
    }
    std::printf(
        "max KLD %.9g, max abs error %.9g, SNR %.2f dB\n", metrics.worst_kl, metrics.max_error,
        metrics.noise == 0 ? std::numeric_limits<double>::infinity() : 10 * std::log10(metrics.signal / metrics.noise));
    std::puts("PASS: isolated greedy parity");
}

// Force a live solo slot to join an ordinary batch. Compare its next
// logits with an isolated slot that consumed the same verified input tokens.
void transition(Engine & engine) {
    Request anchor("anchor", 0, 63, 1), neighbor("neighbor", 1, 29, 1);
    anchor.prompt = engine.tokenizer().encode(
        "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid =",
        true);
    const int          vocab = engine.vocab_size();
    std::vector<float> reference(vocab), actual(size_t(vocab) * 2);
    for (int depth = 0; depth <= (engine.config().enable_mtp ? 3 : 0); ++depth) {
        engine.batch_reset(0);
        int              pos   = anchor.prompt.size();
        int              token = engine.batch_prefill(0, anchor.prompt.data(), pos, 0, true);
        std::vector<int> history;
        for (int rows : { depth + 1, depth + 1, 1 }) {
            int out[4];
            int n = 1;
            if (depth) {
                n = engine.batch_speculate(token, pos, rows, out);
            } else {
                engine.batch_decode(&anchor.slot, &token, &pos, 1, out, nullptr, true);
            }
            if (n < 1 || n > rows) {
                throw std::runtime_error("invalid verification length");
            }
            for (int i = 0; i < n; ++i) {
                history.push_back(token);
                token = out[i];
            }
            pos += n;
        }
        engine.batch_reset(1);
        const int len     = neighbor.prompt.size();
        const int other   = engine.batch_prefill(1, neighbor.prompt.data(), len, 0, true);
        const int slots[] = { 1, 0 }, inputs[] = { other, token }, positions[] = { len, pos };
        int       result[2];
        engine.batch_decode(slots, inputs, positions, 2, result, actual.data());
        engine.batch_reset(2);
        int replay_pos = anchor.prompt.size(), sample = -1;
        engine.batch_prefill(2, anchor.prompt.data(), replay_pos, 0, true);
        const int slot = 2;
        for (int t : history) {
            engine.batch_decode(&slot, &t, &replay_pos, 1, &sample);
            ++replay_pos;
        }
        engine.batch_decode(&slot, &token, &replay_pos, 1, &sample, reference.data());
        anchor.logits = reference;
        Metrics m;
        m.compare(anchor, actual.data() + vocab, vocab);
        std::printf("transition depth=%d consumed=%zu KLD=%.9g greedy=%d\n", depth, history.size(), m.worst_kl,
                    int(sample == result[1]));
        if (sample != result[1]) {
            throw std::runtime_error("transition greedy mismatch");
        }
    }
}

void long_context(Engine & engine) {
    Request a("long", 0, 2050, 4), b("short", 1, 59, 4);
    isolate(engine, a);
    isolate(engine, b);
    for (auto r : { &a, &b }) {
        while (r->cursor < int(r->prompt.size())) {
            prefill_chunk(engine, *r);
        }
    }
    const int          slots[] = { 0, 1 }, vocab = engine.vocab_size();
    std::vector<float> logits(size_t(vocab) * 2);
    Metrics            m;
    for (int step = 0; step < 4; ++step) {
        const int tokens[] = { a.greedy[step], b.greedy[step] }, positions[] = { a.cursor + step, b.cursor + step };
        int       out[2];
        engine.batch_decode(slots, tokens, positions, 2, out, logits.data());
        for (auto r : { &a, &b }) {
            r->step = step;
            m.compare(*r, logits.data() + size_t(r->slot) * vocab, vocab);
            check_token(*r, step + 1, out[r->slot], vocab);
        }
    }
    std::printf("PASS: mixed context across QSA threshold max KLD %.9g\n", m.worst_kl);
}
}  // namespace

int main(int argc, char ** argv) try {
    if (argc < 2 || std::string(argv[1]) == "--help") {
        std::fprintf(stderr,
                     "Usage: %s MODEL.gguf [--cooperative] [--kv-q8] [--repack none|rq8|mq4-dense|mq4] [--wide] "
                     "[--mtp] [--long]\n",
                     argv[0]);
        return argc < 2 ? 2 : 0;
    }
    gungnir::EngineConfig cfg;
    cfg.model_path         = argv[1];
    cfg.capacity           = 512;
    cfg.prefill_block_rows = 256;
    cfg.parallel           = 3;
    cfg.prefill_chunk      = 32;
    bool extended          = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cooperative") {
            cfg.batch_cooperative = true;
        } else if (arg == "--kv-q8") {
            cfg.kv_q8 = true;
        } else if (arg == "--repack" && i + 1 < argc) {
            cfg.repack_mode = argv[++i];
        } else if (arg == "--wide") {
            cfg.parallel = 16;
        } else if (arg == "--mtp") {
            cfg.enable_mtp        = true;
            cfg.draft_vocab_limit = 65536;
        } else if (arg == "--long") {
            extended          = true;
            cfg.capacity      = 2304;
            cfg.prefill_chunk = 256;
        } else {
            throw std::invalid_argument("unknown or incomplete option: " + arg);
        }
    }
    Engine engine(cfg);
    if (extended) {
        long_context(engine);
    } else {
        run(engine);
    }
    if (!extended || cfg.enable_mtp) {
        transition(engine);
    }
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "batch integration failed: %s\n", e.what());
    return 1;
}
