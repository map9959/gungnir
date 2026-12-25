#include "prefill_gdn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

struct Buffer {
    float * p = nullptr;

    explicit Buffer(size_t n) { check(hipMalloc(&p, n * sizeof(float))); }

    ~Buffer() { (void) hipFree(p); }

    void load(const std::vector<float> & host) {
        check(hipMemcpy(p, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice));
    }
};

constexpr int rows = 515, channels = 8192, values = 4096, heads = 32;
constexpr int history_size = channels * 3, state_size = values * 128;
}  // namespace

int main() try {
    // A workspace sized for long, ordered scans must also fit every
    // shorter continuation, including the separate raw gate at 64.
    for (int n : { 64, 65, 80, 96, 3840, 4047, 4096, 8143, 8192 }) {
        const auto capacity = gungnir::prefill_gdn_workspace_floats({}, n);
        if (capacity < 64 * (channels + values) || capacity < size_t(n) * channels ||
            (n >= 96 && capacity != size_t(n) * channels)) {
            throw std::runtime_error("unexpected GDN workspace size");
        }
    }
    const auto   size = gungnir::prefill_gdn_workspace_floats({}, rows);
    Buffer       input(rows * (channels + values + 2 * heads) + channels * 4 + 2 * heads + 128);
    float *      qkv = input.p, *z = qkv + rows * channels, *alpha = z + rows * values, *beta = alpha + rows * heads;
    float *      cw = beta + rows * heads, *dt = cw + channels * 4, *decay = dt + heads, *nw = decay + heads;
    Buffer       work(size), result(rows * values + history_size + state_size), packed(rows * values / 2);
    float *      history = result.p + rows * values, *state = history + history_size;
    std::mt19937 gen(435);
    auto         randomize = [&] {
        return float(gen() >> 8) / 16777216.f - 0.5f;
    };
    std::vector<float> data(nw - input.p + 128), initial(rows * values + history_size + state_size);
    std::generate(data.begin(), data.end(), randomize);
    for (int h = 0; h < heads; ++h) {
        data[decay - input.p + h] = -0.001f * (h + 1);
    }
    input.load(data);
    std::fill_n(initial.begin(), rows * values, std::numeric_limits<float>::quiet_NaN());
    std::generate(initial.begin() + rows * values, initial.end(), randomize);
    auto run = [&](int split, bool sigmoid, int length = rows) {
        result.load(initial);
        auto span = [&](int base, int count) {
            const bool tiled = count > 64;
            gungnir::prefill_gdn_ordered({}, qkv + base * channels, z + base * values, alpha + base * heads,
                                         beta + base * heads, cw, dt, decay, nw, history, state,
                                         result.p + base * values, work.p, size, count, base, rows, 1.e-6f, nullptr,
                                         reinterpret_cast<uint16_t *>(packed.p), sigmoid, tiled);
            check(hipGetLastError());
            std::vector<uint16_t> words(count * values);
            check(hipMemcpy(words.data(), packed.p, words.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
            std::vector<float> floats(words.size());
            check(hipMemcpy(floats.data(), result.p + base * values, floats.size() * sizeof(float),
                            hipMemcpyDeviceToHost));
            for (int t = 0; t < count; ++t) {
                for (int c = 0; c < values; ++c) {
                    uint32_t bits = __builtin_bit_cast(uint32_t, floats[t * values + c]);
                    bits += 0x7fff + ((bits >> 16) & 1);
                    const int index = tiled ? (c / 32 * count + t) * 32 + c % 32 : t * values + c;
                    if (words[index] != (bits >> 16)) {
                        throw std::runtime_error("packed GDN output mismatch");
                    }
                }
            }
        };
        if (split) {
            span(0, split);
        }
        span(split, length - split);
        std::vector<float> host(initial.size());
        check(hipMemcpy(host.data(), result.p, host.size() * sizeof(float), hipMemcpyDeviceToHost));
        const auto finite = [](float x) {
            return std::isfinite(x);
        };
        if (!std::all_of(host.begin(), host.begin() + length * values, finite) ||
            !std::all_of(host.begin() + rows * values, host.end(), finite)) {
            throw std::runtime_error("nonfinite GDN result");
        }
        return host;
    };
    for (bool sigmoid : { false, true }) {
        // Keep both spans on the short FP32 scan. Exercise the three-tap
        // history shift on either side of the cut, including a one-row call.
        const auto short_ref = run(0, sigmoid, 64);
        for (int split : { 1, 2, 3, 4, 32, 59, 60, 61, 62, 63 }) {
            const auto actual = run(split, sigmoid, 64);
            if (!std::equal(short_ref.begin(), short_ref.begin() + 64 * values, actual.begin()) ||
                !std::equal(short_ref.begin() + rows * values, short_ref.end(), actual.begin() + rows * values)) {
                throw std::runtime_error("short GDN split changed output, history or state");
            }
        }
        const auto reference = run(0, sigmoid);
        // The second internal tile reads one, two or three raw V rows. Compare
        // with an aligned split whose last call needs no internal boundary.
        for (int length : { 513, 514, 515 }) {
            const auto whole = run(0, sigmoid, length);
            const auto split = run(448, sigmoid, length);
            if (!std::equal(whole.begin(), whole.begin() + length * values, split.begin()) ||
                !std::equal(whole.begin() + rows * values, whole.end(), split.begin() + rows * values)) {
                throw std::runtime_error("GDN short internal tile changed output, history or state");
            }
            for (int ch = 0; ch < channels; ++ch) {
                for (int j = 0; j < 3; ++j) {
                    if (whole[rows * values + ch * 3 + j] != data[(length - 3 + j) * channels + ch]) {
                        throw std::runtime_error("GDN history lost raw projection rows");
                    }
                }
            }
        }
        // End the solve after each possible row of a C16 tile. Both sides
        // of the aligned cut must remain above the short-scan threshold.
        for (int tail = 1; tail <= 16; ++tail) {
            const int  length = 80 + 64 + tail;
            const auto whole  = run(0, sigmoid, length);
            const auto split  = run(80, sigmoid, length);
            if (!std::equal(whole.begin(), whole.begin() + length * values, reference.begin()) ||
                !std::equal(whole.begin(), whole.begin() + length * values, split.begin()) ||
                !std::equal(whole.begin() + rows * values, whole.end(), split.begin() + rows * values)) {
                throw std::runtime_error("GDN tail changed prefix, aligned continuation or checkpoint");
            }
        }
        for (int split : { 65, 79, 80, 81, 95, 96, 97, 112, 448 }) {
            const auto actual = run(split, sigmoid);
            auto first = std::mismatch(reference.begin(), reference.end(), actual.begin()).first - reference.begin();
            auto hist  = reference.begin() + rows * values;
            if (!std::equal(hist, hist + history_size, actual.begin() + rows * values)) {
                throw std::runtime_error("GDN history changed across split");
            }
            // Both calls use the 16-row WMMA solve. A partial final tile can change
            // state rounding at the cut, but never the outputs already emitted.
            if (split % 16 == 0 && first != int(reference.size())) {
                throw std::runtime_error("aligned split changed GDN output or final state");
            }
            if (first < split * values) {
                throw std::runtime_error("GDN changed before a partial tile was committed");
            }
            float maxout = 0, maxstate = 0;
            for (int i = 0; i < rows * values; ++i) {
                maxout = std::max(maxout, std::abs(actual[i] - reference[i]));
            }
            for (size_t i = rows * values + history_size; i < reference.size(); ++i) {
                maxstate = std::max(maxstate, std::abs(actual[i] - reference[i]));
            }
            const int first_row = first < rows * values ? int(first / values) : -1;
            std::printf("sigmoid=%d split=%d first_row=%d out=%g state=%g\n", sigmoid, split, first_row, maxout,
                        maxstate);
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
