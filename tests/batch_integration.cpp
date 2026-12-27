#include "batch.hpp"
#include "engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <future>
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
        // First visit, graph capture and replay at full width. B has four
        // reference steps; only A participates after the 15-row step.
        for (int n : { 16, 16, 16, 15, 8, 5, 4, 7 }) {
            std::vector<Request *> rows;
            for (int i = 0; i < n; ++i) {
                rows.push_back(&copies[n <= 8 ? 2 * i + 1 : i]);
            }
            decode(rows);
        }
    }
    std::printf(
        "max KLD %.9g, max abs error %.9g, SNR %.2f dB\n", metrics.worst_kl, metrics.max_error,
        metrics.noise == 0 ? std::numeric_limits<double>::infinity() : 10 * std::log10(metrics.signal / metrics.noise));
    std::puts("PASS: isolated greedy parity");
}

// Compare only where contiguous prefill also uses the short GDN scan.
// Check the prompt winner and full logits from the first decode.
void prefill_tails(Engine & engine) {
    const int          vocab = engine.vocab_size();
    std::vector<float> actual(vocab);
    Metrics            metrics;
    for (int tail : { 1, 2, 3, 4 }) {
        const int length = 32 + tail;
        Request   r("A", 0, length, 1);
        r.logits.resize(vocab);
        engine.batch_reset(0);
        r.greedy[0] = engine.batch_prefill(0, r.prompt.data(), length, 0, true);
        engine.batch_decode(&r.slot, &r.greedy[0], &length, 1, &r.greedy[1], r.logits.data());
        engine.batch_reset(0);
        engine.batch_prefill(0, r.prompt.data(), 32, 0, false);
        const int seed = engine.batch_prefill(0, r.prompt.data() + 32, tail, 32, true);
        int       next;
        engine.batch_decode(&r.slot, &seed, &length, 1, &next, actual.data());
        std::printf("prefill tail=%d seed=%d next=%d\n", tail, seed, next);
        check_token(r, 0, seed, vocab);
        check_token(r, 1, next, vocab);
        metrics.compare(r, actual.data(), vocab);
    }
    std::printf("PASS: short prefill tails max KLD %.9g max abs %.9g\n", metrics.worst_kl, metrics.max_error);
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
                n = engine.batch_speculate(anchor.slot, token, pos, rows, out);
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

struct SpecStream {
    Request                       request;
    std::vector<int>              rows;
    std::vector<std::vector<int>> expected;
    size_t                        cycle = 0;
    int                           token = -1;

    SpecStream(const char * name, int slot, int length, std::initializer_list<int> schedule) :
        request(name, slot, length, 2),
        rows(schedule) {}
};

void mixed_mtp(Engine & engine, bool extended, bool replay = false) {
    SpecStream a("code", 0, 0, { 2, 4, 1, 4, 1 }), b("random", 2, 29, { 4, 3, 1 }), c("reuse", 2, 67, { 3, 2, 4, 1 });
    SpecStream d("delayed", 1, extended ? 2050 : 13, { 3, 4, 1 });
    if (replay) {
        c.rows.assign(6, 2);
        d.rows.assign(6, 4);
    }
    a.request.prompt =
        engine.tokenizer().encode("def fibonacci(n):\n    if n <= 1:\n        return n\n    return", true);
    const int vocab    = engine.vocab_size();
    int       rejected = 0;
    Metrics   metrics;

    auto start = [&](SpecStream & s, bool record) {
        auto & r = s.request;
        r.cursor = r.step = 0;
        s.cycle           = 0;
        while (r.cursor < int(r.prompt.size())) {
            prefill_chunk(engine, r, record);
        }
        s.token = r.greedy[0];
    };
    auto check = [&](SpecStream & s, bool record, int n, const int * out) {
        auto &     r     = s.request;
        const int  rows  = s.rows.at(s.cycle);
        const auto label = r.name + " MTP cycle " + std::to_string(s.cycle);
        if (n < 1 || n > rows || !std::all_of(out, out + n, [&](int t) { return t >= 0 && t < vocab; })) {
            throw std::runtime_error(label + ": invalid verified output");
        }
        if (record) {
            s.expected.emplace_back(out, out + n);
        } else {
            const auto & ref = s.expected.at(s.cycle);
            if (!std::equal(out, out + n, ref.begin(), ref.end())) {
                throw std::runtime_error(label + ": expected " + std::to_string(ref.size()) + " tokens starting at " +
                                         std::to_string(ref.front()) + ", got " + std::to_string(n) + " starting at " +
                                         std::to_string(out[0]));
            }
            if (n < rows && out[n - 1] != engine.tokenizer().eos_id()) {
                ++rejected;
            }
        }
        s.token = out[n - 1];
        r.cursor += n;
        ++s.cycle;
    };

    // Record the same verification widths in slot zero, then two ordinary AR steps.
    for (auto * s : { &a, &b, &c, &d }) {
        start(*s, true);
        while (s->cycle < s->rows.size()) {
            int out[4]{};
            int n = engine.batch_speculate(0, s->token, s->request.cursor, s->rows.at(s->cycle), out);
            check(*s, true, n, out);
        }
        auto & r = s->request;
        r.logits.resize(size_t(r.steps) * vocab, unwritten);
        const int slot = 0;
        for (int i = 0; i < r.steps; ++i) {
            float * row = r.logits.data() + size_t(i) * vocab;
            engine.batch_decode(&slot, &s->token, &r.cursor, 1, &r.greedy[i + 1], row);
            check_token(r, i + 1, r.greedy[i + 1], vocab);
            if (!std::all_of(row, row + vocab, [](float x) { return std::isfinite(x); })) {
                throw std::runtime_error(r.name + ": nonfinite isolated AR logits");
            }
            s->token = r.greedy[i + 1];
            ++r.cursor;
        }
    }

    auto ar = [&](std::initializer_list<SpecStream *> streams) {
        std::vector<int>   slots, tokens, positions, out(streams.size(), -1);
        std::vector<float> logits(streams.size() * vocab, unwritten);
        for (auto * s : streams) {
            if (s->cycle != s->rows.size() || s->request.step >= s->request.steps) {
                throw std::logic_error("invalid AR transition for " + s->request.name);
            }
            slots.push_back(s->request.slot);
            positions.push_back(s->request.cursor);
            tokens.push_back(s->token);
        }
        engine.batch_decode(slots.data(), tokens.data(), positions.data(), int(streams.size()), out.data(),
                            logits.data());
        size_t i = 0;
        for (auto * s : streams) {
            auto & r = s->request;
            check_token(r, r.step + 1, out[i], vocab);
            metrics.compare(r, logits.data() + i * vocab, vocab);
            s->token = out[i++];
            ++r.step;
            ++r.cursor;
        }
    };

    auto verify = [&](std::initializer_list<SpecStream *> streams) {
        std::vector<gungnir::SpecRequest> reqs;
        for (auto * s : streams) {
            reqs.push_back({ s->request.slot, s->token, s->request.cursor, s->rows.at(s->cycle) });
        }
        int counts[16]{}, out[64]{};
        if (engine.batch_memory().snapshot_rows) {
            engine.batch_speculate_multi(reqs.data(), int(reqs.size()), out, counts);
        } else {
            for (size_t i = 0; i < reqs.size(); ++i) {
                const auto & r = reqs[i];
                counts[i]      = engine.batch_speculate(r.slot, r.token, r.position, r.rows, out + 4 * i);
            }
        }
        int i = 0;
        for (auto * s : streams) {
            check(*s, false, counts[i], out + 4 * i);
            ++i;
        }
    };
    start(a, false);
    start(b, false);
    verify({ &a });
    start(d, false);
    if (replay) {
        verify({ &b, &a });
    } else {
        verify({ &b, &d, &a });  // Eight snapshots; slot order differs from physical order.
    }
    verify({ &a, &b });          // A skips drafting, then resumes later.
    verify({ &b });
    ar({ &b });
    ar({ &b });
    start(c, false);  // Retire B and reuse its slot while A still has pending verification state.
    if (replay) {
        int rollbacks = 0;
        while (d.cycle < d.rows.size()) {
            const int end = d.request.cursor + d.rows.at(d.cycle);
            if (d.cycle % 2) {
                verify({ &c, &d });
            } else {
                verify({ &d, &c });
            }
            rollbacks += d.request.cursor / 4 < end / 4;
        }
        if (!rollbacks) {
            throw std::runtime_error("missing rollback across a pooled block");
        }
        std::printf("PASS: %d sparse pooled block rollbacks\n", rollbacks);
        verify({ &a });
        verify({ &a });
    } else {
        verify({ &c, &d, &a });
        verify({ &c, &a });
        verify({ &c, &d });
        verify({ &c });
    }
    ar({ &c, &a, &d });
    ar({ &d, &c, &a });
    const int predictors = engine.config().speculative_slots;
    if ((predictors == 4 || predictors == 8) && engine.batch_memory().snapshot_rows) {
        // Four parallel requests used to allocate just four rows of trunk
        // scratch. Exercise the scheduler's 4x2 spans and the full 4x4 tile.
        std::vector<SpecStream> copies(predictors, a);
        for (int i = 0; i < predictors; ++i) {
            copies[i].request.slot = i;
            start(copies[i], false);
        }
        auto & v = copies;
        for (int pass = 0; pass < 2; ++pass) {
            if (pass) {
                for (auto & s : copies) {
                    start(s, false);
                }
            }
            if (predictors == 4) {
                verify({ &v[3], &v[2], &v[0], &v[1] });
                verify({ &v[1], &v[0], &v[3], &v[2] });
            } else if (!pass) {
                verify({ &v[7], &v[2], &v[0], &v[4], &v[1], &v[3], &v[6], &v[5] });
            } else {
                verify({ &v[1], &v[3], &v[6], &v[5], &v[7], &v[2], &v[0], &v[4] });
            }
        }
        std::printf("PASS: %d predictors, 16 verification rows\n", predictors);
        if (std::string(engine.model_id()) == "gungnir-qwen4") {
            // Reuse the same 4x2 graph with different histories and positions in
            // each slot. Both halves of the PLE split must see the new rows.
            SpecStream other("prefix replay", 0, 37, { 2 });
            start(other, true);
            int       out[4]{};
            const int n = engine.batch_speculate(0, other.token, other.request.cursor, 2, out);
            check(other, true, n, out);
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < 4; ++i) {
                    v[i]              = (i + pass) % 2 ? a : other;
                    v[i].request.slot = i;
                    start(v[i], false);
                }
                verify({ &v[2], &v[0], &v[3], &v[1] });
            }
            std::puts("PASS: 4x2 verification graph with swapped histories");
        }
    }
    if (!rejected) {
        throw std::runtime_error("mixed MTP schedule did not exercise rejection");
    }
    std::printf("PASS: mixed MTP slots, %d rejected spans, AR max KLD %.9g\n", rejected, metrics.worst_kl);
}

std::vector<int32_t> rain_lesson(Engine & engine) {
    const std::string lesson =
        "Write a detailed 500 word science lesson for children about rain with five examples and a quiz.";
    return engine.tokenizer().encode_chat({
        { "user", lesson }
    });
}

// Reproduce the scheduler's solo and C4 widths without depending on arrival timing.
void rain_parity(Engine & engine) {
    const auto    prompt = rain_lesson(engine);
    const int     length = int(prompt.size());
    constexpr int limit  = 64;
    if (length != 33 || !engine.has_mtp() || engine.config().speculative_slots < 4) {
        throw std::runtime_error("rain parity requires the 32+1 Qwen4 prompt and four MTP slots");
    }
    engine.batch_reset(0);
    engine.batch_prefill(0, prompt.data(), 32, 0, false);
    std::vector<int> ref{ engine.batch_prefill(0, prompt.data() + 32, 1, 32, true) };
    while (int(ref.size()) < limit) {
        int       out[4];
        const int rows = std::min(4, limit - int(ref.size()));
        const int n    = engine.batch_speculate(0, ref.back(), length + int(ref.size()) - 1, rows, out);
        if (n < 1 || n > rows) {
            throw std::runtime_error("invalid solo verification count");
        }
        ref.insert(ref.end(), out, out + n);
    }
    gungnir::PrefillSpan spans[4];
    int                  seeds[4];
    for (int s = 0; s < 4; ++s) {
        engine.batch_reset(s);
        spans[s] = { s, prompt.data(), 32, 0, false };
    }
    engine.batch_prefill_multi(spans, 4, seeds);
    for (int s = 0; s < 4; ++s) {
        spans[s] = { s, prompt.data() + 32, 1, 32, true };
    }
    engine.batch_prefill_multi(spans, 4, seeds);
    gungnir::SpecRequest requests[4];
    for (int s = 0; s < 4; ++s) {
        if (seeds[s] != ref.front()) {
            throw std::runtime_error("rain seed mismatch");
        }
        requests[s] = { s, seeds[s], length, 2 };
    }
    for (int step = 1; step < limit;) {
        int counts[4], out[16];
        engine.batch_speculate_multi(requests, 4, out, counts);
        for (int s = 0; s < 4; ++s) {
            if (counts[s] < 1 || counts[s] > 2 || counts[s] != counts[0]) {
                throw std::runtime_error("inconsistent C4 verification counts");
            }
            for (int i = 0; i < counts[s] && step + i < limit; ++i) {
                if (out[4 * s + i] != ref[step + i]) {
                    throw std::runtime_error("rain C4 mismatch at token " + std::to_string(step + i + 1));
                }
            }
            requests[s].token = out[4 * s + counts[s] - 1];
            requests[s].position += counts[s];
        }
        step += counts[0];
    }
    std::puts("PASS: rain lesson 64 tokens per C4 slot vs solo");
}

void stalled_client(Engine & engine) {
    using namespace std::chrono_literals;
    const auto              prompt = rain_lesson(engine);
    gungnir::BatchScheduler scheduler(engine, engine.has_mtp() ? 3 : 0);
    std::promise<void>      first, release;
    auto                    entered = first.get_future(), resume = release.get_future();
    auto                    slow = std::async(std::launch::async, [&] {
        int  calls  = 0;
        auto result = scheduler.generate(prompt, 96, [&](int) {
            if (++calls == 1) {
                first.set_value();
                if (resume.wait_for(8s) != std::future_status::ready) {
                    throw std::runtime_error("stalled client blocked peers");
                }
            }
            return true;
        });
        if (calls != 96 || result.tokens.size() != 96) {
            throw std::runtime_error("lost stalled output");
        }
        return result;
    });
    if (entered.wait_for(8s) != std::future_status::ready) {
        throw std::runtime_error("no first token");
    }
    int  calls   = 0;
    auto partial = scheduler.generate(prompt, 64, [&](int) { return ++calls < 3; });
    if (partial.tokens.size() != 3) {
        throw std::runtime_error("cancelled output mismatch");
    }
    auto other = scheduler.generate(prompt, 48);
    release.set_value();
    auto completed = slow.get();
    if (other.tokens.size() != 48 || (engine.has_mtp() && (!completed.spec_drafted || !other.spec_drafted))) {
        throw std::runtime_error("missing peer output or concurrent drafts");
    }
    try {
        scheduler.generate(prompt, engine.capacity());
        throw std::runtime_error("oversized request accepted");
    } catch (const std::invalid_argument &) {
    }
    // Cancel before any publication. The next request must not inherit a
    // partially prefilled slot or pending replay from the stopped request.
    int  probes = 0;
    auto interrupted =
        scheduler.generate(std::vector<int32_t>(engine.capacity() - 1, 100), 1, {}, [&] { return ++probes > 1; });
    if (!interrupted.tokens.empty()) {
        throw std::runtime_error("published after prefill cancellation");
    }
    auto fresh = scheduler.generate(prompt, 1);
    if (fresh.tokens.size() != 1 || fresh.tokens[0] != completed.tokens.front()) {
        throw std::runtime_error("reused slot seed mismatch after cancellation");
    }
    std::printf("PASS: stalled reader, cancellation, reuse, drafts %d/%d\n", completed.spec_drafted,
                other.spec_drafted);
}

// Drive the engine directly so admission timing cannot split the reproducer.
void prefill_bounds(Engine & engine, bool fallback) {
    const auto & cfg = engine.config();
    if (cfg.enable_mtp && !engine.has_mtp()) {
        throw std::runtime_error("prefill bounds test requires an MTP model with --mtp");
    }
    // Six 64-row spans finish on a four-row decode workspace. On Qwen3.5
    // slots 1..5 need 320 rows, then 325 including the previous chunk tails.
    // The fallback case forces each unretained span through multiple blocks.
    const int            chunk  = cfg.prefill_chunk;
    const int            length = fallback ? chunk : 2 * chunk;
    std::vector<Request> requests;
    for (int i = 0; i < cfg.parallel; ++i) {
        const char name[] = { char('A' + i), '\0' };
        requests.emplace_back(name, cfg.parallel - 1 - i, length, 1);
    }
    auto next = [&](int slot, int seed) {
        int out[2]{}, n = 1;
        if (cfg.enable_mtp) {
            n = engine.batch_speculate(slot, seed, length, 2, out);
            if (n < 1 || n > 2) {
                throw std::runtime_error("invalid speculative output count");
            }
        } else {
            engine.batch_decode(&slot, &seed, &length, 1, out);
        }
        return std::vector<int>(out, out + n);
    };
    std::vector<std::vector<int>> expected;
    for (auto & r : requests) {
        engine.batch_reset(r.slot);
        for (int pos = 0; pos < length; pos += chunk) {
            r.greedy[0] = engine.batch_prefill(r.slot, r.prompt.data() + pos, chunk, pos, pos + chunk == length);
        }
        expected.push_back(next(r.slot, r.greedy[0]));
        engine.batch_reset(r.slot);
    }
    std::vector<int32_t> seeds(requests.size(), -2);
    for (int pos = 0; pos < length; pos += chunk) {
        const bool                        last = pos + chunk == length;
        std::vector<gungnir::PrefillSpan> spans;
        for (auto & r : requests) {
            spans.push_back({ r.slot, r.prompt.data() + pos, chunk, pos, last });
        }
        if (!pos && cfg.enable_mtp) {
            // An invalid ID in the second group must leave the first group retryable.
            const int saved                = requests.back().prompt.front();
            requests.back().prompt.front() = -1;
            try {
                engine.batch_prefill_multi(spans.data(), int(spans.size()), seeds.data());
                throw std::runtime_error("invalid trailing token accepted");
            } catch (const std::invalid_argument &) {
            }
            requests.back().prompt.front() = saved;
        }
        engine.batch_prefill_multi(spans.data(), int(spans.size()), seeds.data());
        for (size_t i = 0; i < requests.size(); ++i) {
            const auto & r = requests[i];
            if (last) {
                check_token(r, 0, seeds[i], engine.vocab_size());
                if (next(r.slot, seeds[i]) != expected[i]) {
                    throw std::runtime_error(r.name + ": post-prefill output mismatch");
                }
            } else if (seeds[i] != -1) {
                throw std::runtime_error("unfinished span returned a seed");
            }
        }
    }
    std::printf("PASS: multi-prefill bounds parallel=%d rows=%d block=%d mtp=%d\n", cfg.parallel, cfg.max_batch_rows,
                cfg.prefill_block_rows, int(cfg.enable_mtp));
}

void check_dispatch(Engine & engine) {
    if (std::string(engine.model_id()) != "gungnir-qwen3.6" || (engine.config().enable_mtp && !engine.has_mtp())) {
        throw std::invalid_argument("--check-dispatch requires Qwen3.6 and the requested predictor");
    }
    auto reject = [](auto generate) {
        try {
            generate();
        } catch (const std::invalid_argument &) {
            return;
        }
        throw std::runtime_error("invalid generation request accepted");
    };
    const std::vector<int32_t> prompt{ 1, 2, 3, 4, 5 };
    reject([&] { engine.generate_m3(prompt, std::numeric_limits<int>::max()); });
    if (engine.has_mtp()) {
        reject([&] { engine.generate_m4(prompt, std::numeric_limits<int>::max()); });
        reject([&] { engine.generate_m4({ 1, engine.vocab_size() }, 2); });
    }
    const auto before = engine.gpu_allocated_bytes();
    const auto logits = engine.eval_last_logits(prompt);
    const int  seed   = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    if (engine.generate_m3(prompt, 1).tokens.at(0) != seed || engine.gpu_allocated_bytes() != before) {
        throw std::runtime_error("unexpected prefill seed or allocation");
    }
    if (!engine.has_mtp()) {
        std::puts("PASS: standalone logits and seed without hidden scratch");
        return;
    }
    const int            pos = int(prompt.size());
    gungnir::SpecRequest req[2]{};
    for (int s = 0; s < 2; ++s) {
        engine.batch_reset(s);
        req[s] = { s, engine.batch_prefill(s, prompt.data(), pos, 0, true), pos, 1 };
    }
    int        out[8]{}, counts[2]{}, widths[2]{};
    const auto second = req[1];
    req[1]            = req[0];
    try {
        engine.batch_speculate_multi(req, 2, out, counts, widths);
        throw std::runtime_error("accepted duplicate slot");
    } catch (const std::invalid_argument &) {
    }
    if (counts[0] || widths[0]) {
        throw std::runtime_error("rejected request published partial results");
    }
    req[1] = second;
    engine.batch_speculate_multi(req, 2, out, counts, widths);
    if (counts[0] != 1 || counts[1] != 1 || widths[0] != 1 || widths[1] != 1 || out[0] != out[4]) {
        throw std::runtime_error("slot state changed after rejection");
    }
    std::puts("PASS: invalid speculative batch rejected before dispatch and valid retry succeeded");
}

void long_context(Engine & engine) {
    Request a("long", 0, 2050, 9), b("short", 1, 59, 9);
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
    for (int step = 0; step < a.steps; ++step) {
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
                     "Usage: %s MODEL.gguf [--cooperative] [--kv-q8] [--repack none|rq8|mq4-dense|mq4] [--four|--wide] "
                     "[--mtp] [--long] [--scheduler] [--check-reserve] [--check-dispatch] "
                     "[--prefill-bounds|--prefill-fallback|--prefill-tails]\n"
                     "  --prefill-bounds --long: paired spans at 1024, 2048 and 3840 total rows\n",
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
    bool stress            = false;
    bool dispatch          = false;
    bool bounds = false, fallback = false, tails = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--check-reserve") {
            cfg.parallel             = 1;
            cfg.memory_reserve_bytes = size_t(128) << 30;
            try {
                Engine rejected(cfg);
            } catch (const std::runtime_error & e) {
                if (std::string(e.what()).find("reserve") == std::string::npos) {
                    throw;
                }
                std::puts("PASS: single-stream reserve enforced");
                return 0;
            }
            throw std::runtime_error("admitted impossible single-stream reserve");
        } else if (arg == "--check-dispatch") {
            dispatch = true;
        } else if (arg == "--prefill-bounds") {
            bounds = true;
        } else if (arg == "--prefill-fallback") {
            fallback = true;
        } else if (arg == "--prefill-tails") {
            tails = true;
        } else if (arg == "--scheduler") {
            stress = true;
        } else if (arg == "--cooperative") {
            cfg.batch_cooperative = true;
        } else if (arg == "--kv-q8") {
            cfg.kv_q8 = true;
        } else if (arg == "--repack" && i + 1 < argc) {
            cfg.repack_mode = argv[++i];
        } else if (arg == "--wide") {
            cfg.parallel = 16;
        } else if (arg == "--four") {
            cfg.parallel = 4;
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
    if (fallback && (bounds || cfg.enable_mtp)) {
        throw std::invalid_argument("--prefill-fallback needs unretained spans; omit --mtp and --prefill-bounds");
    }
    if (bounds || fallback) {
        cfg.capacity           = 256;
        cfg.parallel           = fallback ? 2 : 6;
        cfg.max_batch_rows     = 4;
        cfg.prefill_chunk      = fallback ? 160 : 64;
        cfg.prefill_block_rows = 512;
        if (bounds && extended) {
            // Compare serial chunks with simultaneous spans, including
            // continuation. Exercise packing with the smallest eligible arena.
            cfg.capacity           = 4096;
            cfg.parallel           = 2;
            for (int chunk : { 512, 1024, 1920 }) {
                cfg.prefill_chunk      = chunk;
                cfg.prefill_block_rows = chunk == 1920 ? 4096 : 2 * chunk;
                cfg.speculative_slots  = cfg.parallel;
                Engine engine(cfg);
                prefill_bounds(engine, false);
            }
            return 0;
        }
        if (fallback) {
            for (int block : { 64, 128 }) {
                cfg.prefill_block_rows = block;
                Engine engine(cfg);
                prefill_bounds(engine, true);
            }
            return 0;
        }
    }
    if (cfg.enable_mtp) {
        cfg.speculative_slots = std::min(cfg.parallel, 8);
    }
    if (dispatch && !cfg.enable_mtp) {
        cfg.parallel = 1;
    }
    Engine engine(cfg);
    if (tails) {
        if (cfg.enable_mtp && cfg.parallel == 4 && std::string(engine.model_id()) == "gungnir-qwen4") {
            rain_parity(engine);
        }
        prefill_tails(engine);
        return 0;
    }
    if (dispatch) {
        check_dispatch(engine);
        return 0;
    }
    if (bounds) {
        prefill_bounds(engine, false);
        return 0;
    }
    if (stress) {
        stalled_client(engine);
        return 0;
    }
    if (extended) {
        long_context(engine);
    } else {
        run(engine);
    }
    if (!extended || cfg.enable_mtp) {
        transition(engine);
    }
    if (cfg.enable_mtp) {
        mixed_mtp(engine, extended);
        if (extended && engine.batch_memory().snapshot_rows && cfg.parallel == 3) {
            mixed_mtp(engine, true, true);
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "batch integration failed: %s\n", e.what());
    return 1;
}
