#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <istream>
#include <limits>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4_reference {
using Tokens           = std::vector<int32_t>;
using Row              = std::vector<float>;
constexpr int vocab    = 248320;
constexpr int capacity = 8448;
static_assert(sizeof(float) == 4);

struct Trace {
    Tokens prompt, greedy;
};

inline Trace read_ids(std::istream & in) {
    int np, ng;
    if (!(in >> np >> ng) || np <= 0 || np >= capacity || ng <= 0 || ng > capacity - np) {
        throw std::runtime_error("invalid prompt/generation lengths");
    }
    Trace t{ Tokens(np), Tokens(ng) };
    for (auto ids : { &t.prompt, &t.greedy }) {
        for (auto & id : *ids) {
            if (!(in >> id) || id < 0 || id >= vocab) {
                throw std::runtime_error("missing or invalid token ID");
            }
        }
    }
    in >> std::ws;
    if (!in.eof() || in.bad()) {
        throw std::runtime_error("extra token data");
    }
    return t;
}

inline int32_t argmax(const Row & row) {
    if (row.size() != vocab || !std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("invalid logit row");
    }
    return std::max_element(row.begin(), row.end()) - row.begin();
}

// Call from an independent runtime with a callback returning raw target logits.
template <class Evaluate>
void capture(Tokens prefix, int steps, std::ostream & ids, std::ostream & data, Evaluate evaluate) {
    if (prefix.empty() || prefix.size() >= capacity || steps <= 0 || steps > capacity - int(prefix.size()) ||
        std::any_of(prefix.begin(), prefix.end(), [](int id) { return id < 0 || id >= vocab; })) {
        throw std::runtime_error("invalid capture prompt or step count");
    }
    ids << prefix.size() << ' ' << steps << '\n';
    for (auto id : prefix) {
        ids << id << ' ';
    }
    ids << '\n';
    for (int i = 0; i < steps; ++i) {
        const Row row = evaluate(prefix);
        prefix.push_back(argmax(row));
        ids << prefix.back() << ' ';
        data.write(reinterpret_cast<const char *>(row.data()), vocab * sizeof(float));
    }
    ids << '\n';
    if (!ids.flush() || !data.flush()) {
        throw std::runtime_error("capture write failed");
    }
}

// Stream one target row at a time, always advancing with the external token.
template <class Visit> void replay(const Trace & t, std::istream & data, Visit visit) {
    Tokens prefix = t.prompt;
    Row    row(vocab);
    for (size_t i = 0; i < t.greedy.size(); ++i) {
        if (!data.read(reinterpret_cast<char *>(row.data()), vocab * sizeof(float))) {
            throw std::runtime_error("truncated reference logits");
        }
        if (argmax(row) != t.greedy[i]) {
            throw std::runtime_error("reference argmax disagrees with token at step " + std::to_string(i));
        }
        visit(i, prefix, row);
        prefix.push_back(t.greedy[i]);
    }
    if (data.peek() != std::istream::traits_type::eof() || data.bad()) {
        throw std::runtime_error("extra or unreadable reference data");
    }
}

struct Score {
    int32_t token;
    double  kld, max_abs;
    double  reference_margin = 0;
};

struct Summary {
    size_t              matches = 0, over_limit = 0, worst_step = 0;
    size_t              matched_over_limit = 0;
    double              sum = 0, max_kld = 0, max_abs = 0;
    std::vector<double> values;

    void add(const Score & score, int expected, double limit) {
        matches += score.token == expected;
        over_limit += score.kld > limit;
        matched_over_limit += score.token == expected && score.kld > limit;
        if (score.kld > max_kld) {
            worst_step = values.size();
            max_kld    = score.kld;
        }
        max_abs = std::max(max_abs, score.max_abs);
        sum += score.kld;
        values.push_back(score.kld);
    }

    double p95() const {
        if (values.empty()) {
            throw std::runtime_error("empty replay");
        }
        auto sorted = values;
        std::sort(sorted.begin(), sorted.end());
        return sorted[sorted.size() - 1 - sorted.size() / 20];
    }
};

inline std::ostream & operator<<(std::ostream & out, const Summary & s) {
    const auto p95 = s.p95();
    return out << "forced_matches=" << s.matches << "/" << s.values.size() << " over_limit=" << s.over_limit
               << " mean_kld=" << s.sum / s.values.size() << " max_kld=" << s.max_kld << " max_abs=" << s.max_abs
               << " p95_kld=" << p95 << " worst_step=" << s.worst_step
               << " matched_over_limit=" << s.matched_over_limit;
}

inline Score compare(const Row & ref, const Row & candidate) {
    const int32_t winner    = argmax(ref);
    const double  a         = ref[winner];
    double        runner_up = -std::numeric_limits<double>::infinity();
    const int32_t token = argmax(candidate);
    const double  b     = candidate[token];
    double        p = 0, q = 0, weighted = 0, max_abs = 0;
    for (int i = 0; i < vocab; ++i) {
        if (i != winner) {
            runner_up = std::max(runner_up, double(ref[i]));
        }
        const double x = ref[i] - a, y = candidate[i] - b;
        const double w = std::exp(x);
        p += w;
        q += std::exp(y);
        weighted += w * (x - y);
        max_abs = std::max(max_abs, std::abs(double(ref[i]) - candidate[i]));
    }
    // KL(P||Q) = E_P[x-y] + log(Zq/Zp) for max-shifted logits.
    return { token, std::max(0., weighted / p + std::log(q / p)), max_abs, a - runner_up };
}

// Same little-endian GNOR v1 layout as gungnir-bench, starting at step i.
inline void export_oracle(std::ostream & out, const Trace & t, size_t i, const Tokens & prefix, const Row & row) {
    Tokens ids(vocab);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + 64, ids.end(),
                      [&](int a, int b) { return row[a] == row[b] ? a < b : row[a] > row[b]; });
    auto write = [&](uint32_t value) {
        out.write(reinterpret_cast<const char *>(&value), 4);
    };
    out.write("GNOR", 4);
    write(1);
    write(prefix.size());
    for (auto id : prefix) {
        write(id);
    }
    write(t.greedy.size() - i);
    for (; i < t.greedy.size(); ++i) {
        write(t.greedy[i]);
    }
    write(64);
    for (int j = 0; j < 64; ++j) {
        write(ids[j]);
        out.write(reinterpret_cast<const char *>(&row[ids[j]]), 4);
    }
    if (!out) {
        throw std::runtime_error("oracle write failed");
    }
}
}  // namespace qwen4_reference
