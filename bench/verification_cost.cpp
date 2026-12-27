// Read the Phase 28 teacher histories. The first six prompts calibrate
// conditional acceptance. Freeze the estimates before the last four.
#include "qwen4_depth.hpp"

#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
struct Record {
    int   pos, anchor, pick[7], ids[7][16];
    float unary[7][16], delta[7][16][16];
};

struct Block {
    float p[7]{};
    int   limit = 0, hits = 0;
};

using Trace             = std::array<Block, 511>;
constexpr double cost[] = { 17.2, 22.345, 23.945, 25.645, 30.145, 32.145, 33.545, 32.545 };

struct Calibration {
    struct Sample {
        int hits = 0, n = 0;
    };

    Sample bins[7][10]{};

    static int bin(float p) { return std::min(9, int(p * 10)); }

    void observe(const Block & b) {
        for (int r = 0; r < b.limit && r <= b.hits; r++) {
            auto & s = bins[r][bin(b.p[r])];
            s.n++;
            s.hits += r < b.hits;
        }
    }

    int choose(const Block & b, bool calibrated) const {
        double expected = 1, joint = 1, best = 0;
        int    pick = 0;
        for (int r = 0; r < b.limit; r++) {
            float        p = b.p[r];
            const auto & s = bins[r][bin(p)];
            // Smooth sparse bins toward the selector confidence.
            joint *= calibrated ? (s.hits + 20. * p) / (s.n + 20.) : p;
            expected += joint;
            if (r >= 3 && r != 6) {
                continue;
            }
            double rate = expected / cost[r + 1];
            if (rate > best) {
                best = rate;
                pick = r + 1;
            }
        }
        return pick;
    }
};

struct Result {
    int    cycles = 0, wide = 0;
    double ms = 0;
};

Result walk(const Trace & trace, const Calibration & model, int mode) {
    Result r;
    for (int i = 0; i < 511;) {
        const auto & b = trace[i];
        int          d = mode ? model.choose(b, mode == 2) : gungnir::qwen4::block_prefix(b.p, b.limit);
        i += 1 + std::min(b.hits, d);
        ++r.cycles;
        r.wide += d == 7;
        r.ms += cost[d];
    }
    return r;
}

template <class T> void read(std::ifstream & f, T & x) {
    if (!f.read(reinterpret_cast<char *>(&x), sizeof x)) {
        throw std::runtime_error("short capture");
    }
}

Trace load(std::ifstream & rows, std::ifstream & votes, std::ifstream & labels) {
    Trace trace{};
    int   ids[512];
    for (int & id : ids) {
        if (!(labels >> id)) {
            throw std::runtime_error("short labels");
        }
    }
    int start = 0;
    for (int i = 0; i < 511; i++) {
        Record a;
        float  mtp[16];
        read(rows, a);
        read(votes, mtp);
        if (!i) {
            start = a.pos;
        }
        if (a.pos != start + i || a.anchor != ids[i]) {
            throw std::runtime_error("misaligned capture");
        }
        auto & b = trace[i];
        b.limit  = std::min(7, 510 - i);
        int prev = 0;
        for (int r = 0; r < b.limit; r++) {
            int   best = 0;
            float score[16];
            for (int j = 0; j < 16; j++) {
                float s  = a.unary[r][j] + a.delta[r][prev][j];
                score[j] = r ? s : .5f * (s + mtp[j]);
                if (!std::isfinite(score[j])) {
                    throw std::runtime_error("nonfinite score");
                }
                if (score[j] > score[best] || (score[j] == score[best] && a.ids[r][j] < a.ids[r][best])) {
                    best = j;
                }
            }
            float mass = 0;
            for (float x : score) {
                mass += std::exp(x - score[best]);
            }
            b.p[r] = 1 / mass;
            prev   = best;
            if (b.hits == r && a.ids[r][best] == ids[i + 1 + r]) {
                b.hits++;
            }
        }
    }
    return trace;
}
}  // namespace

int main(int argc, char ** argv) try {
    if (argc != 4) {
        throw std::runtime_error("usage: verification-cost ROWS VOTES IDS");
    }
    std::ifstream rows(argv[1], std::ios::binary), votes(argv[2], std::ios::binary), labels(argv[3]);
    long long     bytes;
    if (!(labels >> bytes)) {
        throw std::runtime_error("missing header");
    }
    std::array<Trace, 10> traces;
    Calibration           model;
    for (int i = 0; i < 10; i++) {
        traces[i] = load(rows, votes, labels);
        if (i < 6) {
            for (auto & b : traces[i]) {
                model.observe(b);
            }
        }
    }
    if (rows.peek() != EOF || votes.peek() != EOF || (labels >> std::ws).peek() != EOF) {
        throw std::runtime_error("extra data");
    }
    for (int first : { 0, 6 }) {
        double total[3]{};
        for (int i = first; i < (first ? 10 : 6); i++) {
            std::cout << "prompt=" << i;
            for (int m = 0; m < 3; m++) {
                auto r = walk(traces[i], model, m);
                total[m] += r.ms;
                std::cout << " " << r.cycles << "/" << r.wide << "/" << r.ms;
            }
            std::cout << '\n';
        }
        std::cout << (first ? "held" : "train") << " raw_gain_pct=" << 100 * (total[0] / total[1] - 1)
                  << " calibrated_gain_pct=" << 100 * (total[0] / total[2] - 1) << '\n';
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
