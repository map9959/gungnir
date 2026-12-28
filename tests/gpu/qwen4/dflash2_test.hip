#include "dflash2_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace gungnir::qwen4::df2;

namespace {
void check(hipError_t err) {
    if (err != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(err));
    }
}

template <class T> struct Buffer {
    std::vector<T> host;
    T *            ptr;

    explicit Buffer(int n) : host(n) { check(hipMalloc(&ptr, sizeof(T) * n)); }

    ~Buffer() { (void) hipFree(ptr); }

    void upload() { check(hipMemcpy(ptr, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice)); }

    void read() { check(hipMemcpy(host.data(), ptr, host.size() * sizeof(T), hipMemcpyDeviceToHost)); }
};

void test_attention(int pos) {
    Buffer<float>  q(8 * 2048), k(8 * 256), v(8 * 256), out(8 * 2048);
    Buffer<__half> ring(2048 * 512);
    int            seed = 0;
    for (auto * b : { &q, &k, &v }) {
        for (auto & x : b->host) {
            x = std::sin(float(++seed) * 0.057f);
        }
        b->upload();
    }
    for (auto & x : ring.host) {
        x = __float2half(std::cos(float(++seed) * 0.017f));
    }
    ring.upload();
    attention<<<128, 256>>>(q.ptr, k.ptr, v.ptr, ring.ptr, out.ptr, pos);
    out.read();
    Buffer<float> scalar(8 * 2048);
    attention<false><<<128, 256>>>(q.ptr, k.ptr, v.ptr, ring.ptr, scalar.ptr, pos);
    scalar.read();
    if (scalar.host != out.host) {
        throw std::runtime_error("grouped attention mismatch at " + std::to_string(pos));
    }
    double energy = 0, error = 0, max_error = 0;
    for (int h = 0; h < 128; ++h) {
        const int end = pos + h / 16 + 1, kv = h % 16 / 8 * 128;
        double    acc[128] = {}, sum = 0;
        for (int p = std::max(0, end - 2048); p < end; ++p) {
            auto at = [&](int d, bool value) {
                if (p < pos) {
                    return __half2float(ring.host[(p % 2048) * 512 + kv + d + (value ? 256 : 0)]);
                }
                return (value ? v : k).host[(p - pos) * 256 + kv + d];
            };
            double dot = 0;
            for (int d = 0; d < 128; ++d) {
                dot += q.host[h * 128 + d] * at(d, false);
            }
            const double prob = std::exp(dot / std::sqrt(128.));
            sum += prob;
            for (int d = 0; d < 128; ++d) {
                acc[d] += prob * at(d, true);
            }
        }
        for (int d = 0; d < 128; ++d) {
            const double ref = acc[d] / sum, delta = ref - out.host[h * 128 + d];
            energy += ref * ref;
            error += delta * delta;
            max_error = std::max(max_error, std::abs(delta));
        }
    }
    const double snr = 10 * std::log10(energy / std::max(1.e-30, error));
    std::printf("attention pos=%d snr=%.2f max_error=%.6g\n", pos, snr, max_error);
    if (!std::isfinite(error) || snr < 75 || max_error > 1.e-4) {
        throw std::runtime_error("attention mismatch");
    }
}

void test_selector() {
    constexpr int  n = 248320;
    Buffer<float>  logits(n * 7), hidden(7 * 256);
    Buffer<int>    partial(7 * 128 * 16), ids(7 * 16), tokens(8);
    Buffer<int8_t> codes(n * 272);
    for (int i = 0; i < 7 * n; ++i) {
        logits.host[i] = float((unsigned(i) * 123457u) % 65536u) / 65536;
    }
    logits.upload();
    top16<false><<<dim3(128, 7), 256>>>(logits.ptr, n, partial.ptr, ids.ptr);
    top16<true><<<dim3(1, 7), 256>>>(logits.ptr, n, partial.ptr, ids.ptr);
    ids.read();
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    // The first token and each row's runner-up share a nonzero code.
    // With a zero predecessor or a broken chain the unary winner would win.
    auto mark = [&](int id) {
        codes.host[id * 272 + 1] = 0x3c;
        codes.host[id * 272 + 2] = 1;
    };
    mark(0);
    for (int r = 0; r < 7; ++r) {
        std::partial_sort(order.begin(), order.begin() + 16, order.end(), [&](int a, int b) {
            float x = logits.host[r * n + a], y = logits.host[r * n + b];
            return x == y ? a < b : x > y;
        });
        if (!std::equal(order.begin(), order.begin() + 16, ids.host.begin() + r * 16)) {
            throw std::runtime_error("top16");
        }
        hidden.host[r * 256] = 2;
        mark(order[1]);
    }
    hidden.upload();
    codes.upload();
    tokens.upload();
    gungnir::qwen4::df2::select<<<1, 256>>>(logits.ptr, ids.ptr, hidden.ptr, codes.ptr, codes.ptr, tokens.ptr, n);
    tokens.read();
    Buffer<float> confidence(7);
    gungnir::qwen4::df2::select<<<1, 256>>>(logits.ptr, ids.ptr, hidden.ptr, codes.ptr, codes.ptr, tokens.ptr, n,
                                            confidence.ptr);
    confidence.read();
    const auto original = tokens.host;
    tokens.read();
    if (tokens.host != original) {
        throw std::runtime_error("confidence changed selector IDs");
    }
    for (int r = 0; r < 7; ++r) {
        if (tokens.host[r + 1] != ids.host[r * 16 + 1]) {
            throw std::runtime_error("selector mismatch");
        }
        double mass = 0;
        for (int i = 0; i < 16; ++i) {
            const int id = ids.host[r * 16 + i];
            mass += std::exp(double(logits.host[r * n + id]) + 2 * codes.host[id * 272 + 2]);
        }
        const double expected = std::exp(double(logits.host[r * n + tokens.host[r + 1]]) + 2) / mass;
        if (!(std::abs(expected - confidence.host[r]) < 1.e-5)) {
            throw std::runtime_error("selector confidence mismatch");
        }
    }
    Buffer<float> votes(16);
    std::fill(votes.host.begin(), votes.host.end(), 0.f);
    votes.host[15] = 100.f;
    votes.upload();
    gungnir::qwen4::df2::select<<<1, 256>>>(logits.ptr, ids.ptr, hidden.ptr, codes.ptr, codes.ptr, tokens.ptr, n,
                                            confidence.ptr, votes.ptr);
    tokens.read();
    confidence.read();
    if (tokens.host[1] != ids.host[15] || !(confidence.host[0] > .999f) || tokens.host[2] == ids.host[31]) {
        throw std::runtime_error("first-position blend");
    }
    // Exercise repeated winners from one lane, tied partition heads,
    // and the last (partially populated) partition.
    std::fill(logits.host.begin(), logits.host.end(), -1.f);
    for (int i = 0; i < 8; ++i) {
        logits.host[i * 256]          = 1.f;
        logits.host[n - 1 - i]        = 1.f;
        logits.host[n + i * 2048]     = 1.f;
        logits.host[n + i * 2048 + 1] = 1.f;
    }
    logits.upload();
    top16<false><<<dim3(128, 7), 256>>>(logits.ptr, n, partial.ptr, ids.ptr);
    top16<true><<<dim3(1, 7), 256>>>(logits.ptr, n, partial.ptr, ids.ptr);
    ids.read();
    for (int i = 0; i < 16; ++i) {
        if (ids.host[i] != (i < 8 ? i * 256 : n - 16 + i) || ids.host[16 + i] != (i / 2) * 2048 + i % 2 ||
            ids.host[32 + i] != i) {
            throw std::runtime_error("top16 ties");
        }
    }
    Buffer<int>   rows(kGatherRows);
    Buffer<float> scores(7 * kGatherRows);
    gather_ids<<<kGatherRows / 256, 256>>>(partial.ptr, rows.ptr, n);
    partial.read();
    rows.read();
    for (int i = 0; i < kGatherRows; ++i) {
        const int id = partial.host[i];
        if (rows.host[i] != (id < n ? id : 0)) {
            throw std::runtime_error("gather ID");
        }
        const int r = i / kMaskCandidates;
        if (id < n) {
            scores.host[r * kGatherRows + i] = float(i + 1);
            logits.host[r * n + id]          = float(i + 1);
        }
    }
    scores.upload();
    restore_scores<<<kGatherRows / 256, 256>>>(partial.ptr, scores.ptr, logits.ptr, n);
    const auto expected = logits.host;
    logits.read();
    if (logits.host != expected) {
        throw std::runtime_error("masked Q6_K score placement");
    }
    // A skipped partition can still contain the preceding pass's winner.
    for (int r = 0; r < 7; ++r) {
        logits.host[r * n + 98304] = 1.e8f;
        logits.host[r * n + n - 1] = 1.e7f;
    }
    logits.upload();
    top16<false><<<dim3(128, 7), 256>>>(logits.ptr, n, partial.ptr, ids.ptr, 98304, 247808);
    top16<true><<<dim3(1, 7), 256>>>(logits.ptr, n, partial.ptr, ids.ptr);
    ids.read();
    partial.read();
    for (int r = 0; r < 7; ++r) {
        if (ids.host[r * 16] != n - 1) {
            throw std::runtime_error("control partition lost");
        }
        for (int i = 48 * 16; i < 121 * 16; ++i) {
            if (partial.host[r * kMaskCandidates + i] != n) {
                throw std::runtime_error("stale proposal ID");
            }
        }
    }
}
}  // namespace

int main() try {
    test_attention(13);
    test_attention(24);
    test_attention(25);
    test_attention(32);
    test_attention(511);
    test_attention(2040);
    test_attention(2053);
    test_attention(4107);
    test_selector();
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
