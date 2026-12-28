#include "m4_quant.hpp"
#include "qwen4_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace gungnir;
using namespace gungnir::qwen4;

constexpr int kQueries = 17;
constexpr int kParts   = 128;

void check(hipError_t e, const char * what = "hip") {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
    }
}

template <class T> struct Buffer {
    T * ptr = nullptr;

    explicit Buffer(size_t count) { check(hipMalloc(&ptr, count * sizeof(T)), "hipMalloc"); }

    ~Buffer() {
        if (ptr) {
            (void) hipFree(ptr);
        }
    }
};

struct ErrorStats {
    double signal = 0.0, noise = 0.0, peak = 0.0;

    void add(double ref, double value) {
        const double diff = value - ref;
        signal += ref * ref;
        noise += diff * diff;
        peak = std::max(peak, std::abs(diff));
    }

    void gate(const char * name, double relative, double absolute) const {
        const double l2  = (signal > 0.0) ? std::sqrt(noise / signal) : 0.0;
        const double snr = (l2 > 0.0) ? -20.0 * std::log10(l2) : 160.0;
        std::printf("%-30s rel_L2=%.8g SNR=%.3f dB max=%.8g\n", name, l2, snr, peak);
        if (!(l2 <= relative && peak <= absolute)) {
            throw std::runtime_error(std::string("gate failed: ") + name);
        }
    }
};

void quantize_q8_1_host(const float * src, int8_t * dst_q, float * dst_d, int rows, int cols) {
    const int groups = cols / 32;
    for (int t = 0; t < rows; ++t) {
        for (int g = 0; g < groups; ++g) {
            const float * p  = src + size_t(t) * cols + g * 32;
            float         mx = 0.0f;
            for (int i = 0; i < 32; ++i) {
                mx = std::max(mx, std::fabs(p[i]));
            }
            const float d                 = mx / 127.0f;
            const float id                = (d > 0.0f) ? (1.0f / d) : 0.0f;
            dst_d[size_t(t) * groups + g] = d;
            int8_t * q                    = dst_q + size_t(t) * cols + g * 32;
            for (int i = 0; i < 32; ++i) {
                int v = int(std::nearbyint(p[i] * id));
                v     = std::max(-127, std::min(127, v));
                q[i]  = int8_t(v);
            }
        }
    }
}

template <int T, bool Filter = false> void test_screen() {
    constexpr int        rows = 513, blocks = 8, stride = blocks * 210;
    std::mt19937         rng(363);
    std::vector<uint8_t> w(rows * stride);
    for (int b = 0; b < rows * blocks; ++b) {
        auto * p = w.data() + b * 210;
        for (int j = 0; j < 208; ++j) {
            p[j] = uint8_t(rng());
        }
        p[208] = 0;
        p[209] = 4;
    }
    // Two equal, well-separated maxima across different argmax partitions.
    for (int b = 0; b < blocks; ++b) {
        auto * p = w.data() + stride + b * 210;
        std::fill_n(p, 192, 255);
        std::fill_n(p + 192, 16, 127);
    }
    std::copy_n(w.data() + stride, stride, w.data() + 512 * stride);
    constexpr int   bank_stride = Filter ? (T == 8 ? kWideFilterStride : kFilterStride) : 1152;
    constexpr int   bank_bytes  = ((rows + 15) / 16) * 16 * bank_stride;
    Buffer<uint8_t> weights(w.size()), bank(bank_bytes + 1), open(rows);
    check(hipMemset(bank.ptr + bank_bytes, 0xa5, 1));
    Buffer<float>   radius(rows), scratch(T * T + T), scales(T * 64), scores(T * rows), pv(T * kParts);
    Buffer<int8_t>  input(T * 2048);
    Buffer<int32_t> pi(T * kParts), ids(T), list(rows + 1);
    Matrix          mw{ weights.ptr, 14, 2048, rows, 1, 0 };
    TargetScreen    screen{
           { bank.ptr, rows, rows, 0 },
           radius.ptr, open.ptr, scratch.ptr
    };
    screen.three_bit = Filter;
    check(hipMemcpy(weights.ptr, w.data(), w.size(), hipMemcpyHostToDevice));
    qwen4_prepare_mtp_q4_0_head_kernel<true, Filter, T == 8>
        <<<rows, 64>>>(weights.ptr, bank.ptr, rows, rows, 0, radius.ptr);
    for (int mode = 0; mode < (Filter ? 9 : 8); ++mode) {
        std::vector<int8_t> q(T * 2048, 127);
        std::vector<float>  d(T * 64, mode == 1 ? 3.f : 1.f);
        if (mode == 2) {
            for (auto & v : q) {
                v = int8_t(rng());
            }
        }
        if (mode == 3) {
            std::fill(q.begin(), q.end(), 0);
        }
        if (mode == 4) {
            d[0] = 0x1p-50f;
        }
        if (mode == 5) {
            d[0] = 0x1p50f;
        }
        if (mode == 6) {
            d[0] = NAN;
        }
        if (mode == 7) {
            // 31 -> 30 rounds to the same Q4 code. The smaller ID wins
            // the coarse tie but must lose when the survivor is rescored.
            --w[stride];
            check(hipMemcpy(weights.ptr, w.data(), w.size(), hipMemcpyHostToDevice));
            qwen4_prepare_mtp_q4_0_head_kernel<true, Filter, T == 8>
                <<<rows, 64>>>(weights.ptr, bank.ptr, rows, rows, 0, radius.ptr);
        }
        if (mode == 8) {
            // Force scale clipping and very small residuals in adjacent blocks.
            // Exercise both signs and the final partial tile.
            for (int b = 0; b < rows * blocks; ++b) {
                w[b * 210 + 208] = (b & 1) ? 1 : 0;
                w[b * 210 + 209] = ((b & 1) ? 0 : 0x38) | ((b & 2) ? 0x80 : 0);
            }
            for (auto & v : q) {
                v = int8_t(rng());
            }
            check(hipMemcpy(weights.ptr, w.data(), w.size(), hipMemcpyHostToDevice));
            qwen4_prepare_mtp_q4_0_head_kernel<true, Filter, T == 8>
                <<<rows, 64>>>(weights.ptr, bank.ptr, rows, rows, 0, radius.ptr);
        }
        check(hipMemcpy(input.ptr, q.data(), q.size(), hipMemcpyHostToDevice));
        check(hipMemcpy(scales.ptr, d.data(), d.size() * 4, hipMemcpyHostToDevice));
        auto argmax = [&] {
            qwen4_argmax_stage1_kernel<<<dim3(kParts, T), 256>>>(scores.ptr, pv.ptr, pi.ptr, rows);
            qwen4_argmax_stage2_kernel<<<T, 256>>>(pv.ptr, pi.ptr, ids.ptr, kParts);
            std::vector<int32_t> result(T);
            check(hipMemcpy(result.data(), ids.ptr, T * 4, hipMemcpyDeviceToHost));
            return result;
        };
        if constexpr (T == 8) {
            dispatch_q6k_wmma(mw, input.ptr, scales.ptr, scores.ptr, T, nullptr);
        } else {
            qwen4_q6k_gemv_kernel<T><<<(rows + 3) / 4, 128>>>(mw, input.ptr, scales.ptr, scores.ptr);
        }
        const auto         ref = argmax();
        std::vector<float> exact(T * rows), got(T * rows);
        check(hipMemcpy(exact.data(), scores.ptr, exact.size() * 4, hipMemcpyDeviceToHost));
        if constexpr (Filter) {
            if (mode < 4 || mode >= 7) {
                if constexpr (T == 8) {
                    wide_filter_scores<<<(rows + 63) / 64, 128>>>(bank.ptr, input.ptr, scales.ptr, scores.ptr, rows);
                } else {
                    filter_scores<T><<<(rows + 31) / 32, 128>>>(bank.ptr, input.ptr, scales.ptr, scores.ptr, rows);
                }
                screen_q8_norm<<<T, 32>>>(input.ptr, scales.ptr, scratch.ptr, nullptr);
                std::vector<float> norms(T), radii(rows);
                check(hipMemcpy(norms.data(), scratch.ptr, T * 4, hipMemcpyDeviceToHost));
                check(hipMemcpy(radii.data(), radius.ptr, rows * 4, hipMemcpyDeviceToHost));
                check(hipMemcpy(got.data(), scores.ptr, got.size() * 4, hipMemcpyDeviceToHost));
                for (int i = 0; i < T * rows; ++i) {
                    const float upper = std::fma(radii[i % rows], norms[i / rows], got[i]);
                    if (!std::isfinite(upper) || !(exact[i] <= upper)) {
                        throw std::runtime_error("filter upper bound failure");
                    }
                }
            }
        }
        if constexpr (T == 8) {
            screen.list = list.ptr;
            screen_wide_target(screen, mw, input.ptr, scales.ptr, scores.ptr, pv.ptr, pi.ptr, ids.ptr, nullptr);
        } else {
            screen_target<T>(screen, mw, input.ptr, scales.ptr, scores.ptr, pv.ptr, pi.ptr, ids.ptr, nullptr);
            if (argmax() != ref) {
                throw std::runtime_error("screen winner mismatch");
            }
        }
        check(hipMemcpy(got.data(), scores.ptr, got.size() * 4, hipMemcpyDeviceToHost));
        std::vector<uint8_t> mask(rows);
        check(hipMemcpy(mask.data(), open.ptr, rows, hipMemcpyDeviceToHost));
        const int count   = std::count(mask.begin(), mask.end(), 1);
        if constexpr (T != 8) {
            auto compact = screen;
            compact.list = list.ptr;
            compact.open = nullptr;
            screen_target<T>(compact, mw, input.ptr, scales.ptr, scores.ptr, pv.ptr, pi.ptr, ids.ptr, nullptr);
        }
        std::vector<int32_t> winners(T);
        check(hipMemcpy(winners.data(), ids.ptr, T * 4, hipMemcpyDeviceToHost));
        std::vector<int32_t> survivors(rows + 1);
        check(hipMemcpy(survivors.data(), list.ptr, (rows + 1) * 4, hipMemcpyDeviceToHost));
        if (winners != ref || survivors[0] != count) {
            throw std::runtime_error("compact winner/count mismatch");
        }
        auto remaining = mask;
        for (int j = 1; j <= count; ++j) {
            if (!remaining.at(survivors[j])) {
                throw std::runtime_error("unexpected survivor");
            }
            remaining[survivors[j]] = 0;
        }
        if ((mode < 2 && (count == rows || !mask[1] || !mask[512] || ref[0] != 1)) ||
            (mode >= 3 && mode <= 6 && count != rows) || (mode == 7 && (ref[0] != 512 || !mask[512]))) {
            throw std::runtime_error("screen tie or fallback failure");
        }
        for (int i = 0; i < T * (T == 8 ? count : rows); ++i) {
            const float want =
                T == 8 ? exact[i / count * rows + survivors[1 + i % count]] : (mask[i % rows] ? exact[i] : -INFINITY);
            if (got[i] != want && !(std::isnan(want) && std::isnan(got[i]))) {
                throw std::runtime_error("screen survivor mismatch");
            }
        }
    }
    uint8_t guard;
    check(hipMemcpy(&guard, bank.ptr + bank_bytes, 1, hipMemcpyDeviceToHost));
    if (guard != 0xa5) {
        throw std::runtime_error("screen bank overrun");
    }
}

// Poison the scratch between steps. All live scores tie at zero, so
// every omitted ID must disappear from both the maximum and softmax.
void test_mtp_filter_gap() {
    constexpr int   rows = 248320;
    Buffer<uint8_t> bank(rows * kFilterStride);
    Buffer<int8_t>  input(2048);
    Buffer<float>   scales(64), scores(rows + 1), pv(kParts), ps(kParts), prob(1);
    Buffer<int32_t> pi(kParts), ids(1);
    check(hipMemset(bank.ptr, 0, rows * kFilterStride));
    check(hipMemset(input.ptr, 0, 2048));
    check(hipMemset(scales.ptr, 0, 64 * sizeof(float)));
    std::vector<float> values(rows + 1);
    for (int begin : { 98304, 147456, 0 }) {
        const int end = begin == 98304 ? 147456 : begin ? 245760 : 0;
        std::fill(values.begin(), values.end(), 100.f);
        check(hipMemcpy(scores.ptr, values.data(), values.size() * sizeof(float), hipMemcpyHostToDevice));
        check(mtp_filter_scores(bank.ptr, input.ptr, scales.ptr, scores.ptr, rows, begin, end, nullptr));
        qwen4_argmax_stage1_kernel<true><<<kParts, 256>>>(scores.ptr, pv.ptr, pi.ptr, rows, nullptr, 0, ps.ptr);
        qwen4_argmax_stage2_kernel<true><<<1, 256>>>(pv.ptr, pi.ptr, ids.ptr, kParts, ps.ptr, prob.ptr);
        int   winner;
        float p;
        check(hipMemcpy(&winner, ids.ptr, sizeof(winner), hipMemcpyDeviceToHost));
        check(hipMemcpy(&p, prob.ptr, sizeof(p), hipMemcpyDeviceToHost));
        check(hipMemcpy(values.data(), scores.ptr, values.size() * sizeof(float), hipMemcpyDeviceToHost));
        if (winner || !(std::abs(p * (rows - end + begin) - 1.f) < 1e-5f) || values.back() != 100.f) {
            throw std::runtime_error("MTP filter winner, probability or guard");
        }
        for (int i = 0; i < rows; ++i) {
            if (!std::isfinite(values[i]) || (i >= begin && i < end ? values[i] > -1e38f : values[i] != 0.f)) {
                throw std::runtime_error("MTP filter gap boundary");
            }
        }
    }
}

// Two equal scores in one thread, with the smaller original ID visited last.
void test_compact_order() {
    constexpr int        n = 257;
    Buffer<float>        scores(n), pv(1);
    Buffer<int32_t>      list(n + 1), pi(1);
    std::vector<float>   v(n, 0);
    std::vector<int32_t> ids(n + 1);
    ids[0] = n;
    for (int i = 0; i < n; ++i) {
        ids[i + 1] = n - 1 - i;
    }
    v.front() = v.back() = 1;
    check(hipMemcpy(scores.ptr, v.data(), n * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(list.ptr, ids.data(), (n + 1) * 4, hipMemcpyHostToDevice));
    qwen4_argmax_stage1_kernel<false, true><<<1, 256>>>(scores.ptr, pv.ptr, pi.ptr, n, list.ptr);
    int32_t winner;
    check(hipMemcpy(&winner, pi.ptr, 4, hipMemcpyDeviceToHost));
    if (winner != 0) {
        throw std::runtime_error("compact intra-thread tie failure");
    }
}

// One flat query forces the full union open even when the others are selective.
template <bool Filter = false, int width = 4> void test_compact_union() {
    constexpr int   rows = 248320, stride = 8 * 210;
    Buffer<uint8_t> weights(rows * stride), bank(rows * 1152);
    Buffer<float>   radius(rows), scratch(width * width + width), scales(width * 64), scores(width * rows);
    Buffer<int8_t>  input(width * 2048);
    Buffer<int32_t> ids(width), list(rows + 2);
    Matrix          mw{ weights.ptr, 14, 2048, rows, 1, 0 };
    TargetScreen    screen{
           { bank.ptr, rows, rows, 0 },
           radius.ptr, nullptr, scratch.ptr, list.ptr
    };
    screen.three_bit = Filter;
    Buffer<float>      pv(width * screen.bank.chunks());
    Buffer<int32_t>    pi(width * screen.bank.chunks());
    std::vector<float> d(width * 64, 1.f);
    check(hipMemcpy(scales.ptr, d.data(), d.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemset(weights.ptr, 0, rows * stride));
    // Two exactly tied maxima at the end of the vocabulary.
    std::vector<uint8_t> maxima(2 * stride);
    for (int b = 0; b < 16; ++b) {
        auto * p = maxima.data() + b * 210;
        std::fill_n(p, 192, 255);
        std::fill_n(p + 192, 16, 127);
        p[209] = 4;
    }
    check(hipMemcpy(weights.ptr + (rows - 2) * stride, maxima.data(), maxima.size(), hipMemcpyHostToDevice));
    qwen4_prepare_mtp_q4_0_head_kernel<true, Filter, width == 8>
        <<<rows, 64>>>(weights.ptr, bank.ptr, rows, rows, 0, radius.ptr);
    check(hipMemset(list.ptr, 0xff, (rows + 2) * sizeof(int32_t)));
    for (bool flat : { true, false }) {
        check(hipMemset(input.ptr, 127, width * 2048));
        if (flat) {
            check(hipMemset(input.ptr + 2048, 0, 2048));
        }
        if constexpr (width == 8) {
            screen_wide_target(screen, mw, input.ptr, scales.ptr, scores.ptr, pv.ptr, pi.ptr, ids.ptr, nullptr);
        } else {
            screen_target<width>(screen, mw, input.ptr, scales.ptr, scores.ptr, pv.ptr, pi.ptr, ids.ptr, nullptr);
        }
        int32_t winners[width];
        check(hipMemcpy(winners, ids.ptr, sizeof(winners), hipMemcpyDeviceToHost));
        for (int t = 0; t < width; ++t) {
            if (winners[t] != (flat && t == 1 ? 0 : rows - 2)) {
                throw std::runtime_error("compact union tie failure");
            }
        }
        std::vector<int32_t> result(rows + 2);
        check(hipMemcpy(result.data(), list.ptr, result.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        const int count = flat ? rows : 2;
        if (result[0] != count || result.back() != -1) {
            throw std::runtime_error("compact union count or canary failure");
        }
        std::vector<bool> seen(rows);
        for (int j = 1; j <= count; ++j) {
            const int i = result[j];
            if (i < rows - count || i >= rows || seen[i]) {
                throw std::runtime_error("compact union invalid or duplicate row");
            }
            seen[i] = true;
        }
    }
}

void run_correctness(int rows, int cols) {
    std::mt19937         rng(348);
    const int            blocks = cols / 256;
    const int            groups = cols / 32;
    std::vector<uint8_t> weights(size_t(rows) * blocks * 210);
    for (size_t b = 0; b < weights.size(); b += 210) {
        for (int i = 0; i < 208; ++i) {
            weights[b + i] = uint8_t(rng());
        }
        const uint16_t scale = uint16_t((rng() & 0x83FFu) | 0x0400u);
        std::memcpy(&weights[b + 208], &scale, 2);
    }
    std::vector<float> input(size_t(kQueries) * cols);
    for (float & v : input) {
        v = float(int(rng() % 200001) - 100000) / 100000.0f;
    }
    std::fill_n(input.data() + 4 * cols, cols, 0.0f);  // exact zero query
    input[0] = 1.00390625f;
    input[1] = -1.01171875f;

    if (rows == 19) {
        std::fill_n(input.data(), cols, 0.0f);
        input[0] = 1.0f;
        for (int r = 0; r < rows; ++r) {
            auto * p = weights.data() + size_t(r) * 210;
            p[0]     = 1;
            p[128]   = 2;
            p[192]   = uint8_t(r >= 17);
            p[208]   = uint8_t(r == 18);
            p[209]   = 4;
        }
    }

    std::vector<int8_t> h_xq(size_t(kQueries) * cols);
    std::vector<float>  h_xd(size_t(kQueries) * groups);
    quantize_q8_1_host(input.data(), h_xq.data(), h_xd.data(), kQueries, cols);

    std::vector<double> x_f32(size_t(cols) * kQueries);
    std::vector<double> x_q8(size_t(cols) * kQueries);
    for (int k = 0; k < cols; ++k) {
        for (int t = 0; t < kQueries; ++t) {
            x_f32[size_t(k) * kQueries + t] = input[size_t(t) * cols + k];
            x_q8[size_t(k) * kQueries + t] =
                double(h_xd[size_t(t) * groups + k / 32]) * double(h_xq[size_t(t) * cols + k]);
        }
    }

    std::vector<double> ref_q8(size_t(kQueries) * rows);
    ErrorStats          q8_round;
    for (int r = 0; r < rows; ++r) {
        double full[kQueries]{}, q8[kQueries]{};
        for (int k = 0; k < cols; ++k) {
            const auto * p    = weights.data() + (size_t(r) * blocks + k / 256) * 210;
            const int    half = (k / 128) % 2;
            const int    grp  = (k / 32) % 4;
            const int    lane = k % 32;
            const int    lo   = (p[64 * half + k % 64] >> (k % 128 >= 64 ? 4 : 0)) & 15;
            const int    hi   = (p[128 + 32 * half + lane] >> (2 * grp)) & 3;
            _Float16     d;
            std::memcpy(&d, p + 208, 2);
            const double w = double(d) * int8_t(p[192 + (k % 256) / 16]) * (lo + 16 * hi - 32);
            for (int t = 0; t < kQueries; ++t) {
                full[t] += w * x_f32[size_t(k) * kQueries + t];
                q8[t] += w * x_q8[size_t(k) * kQueries + t];
            }
        }
        for (int t = 0; t < kQueries; ++t) {
            q8_round.add(full[t], q8[t]);
            ref_q8[size_t(t) * rows + r] = q8[t];
        }
    }

    std::printf("=== Q6_K Head rows=%d cols=%d ===\n", rows, cols);
    q8_round.gate("Q8_1 input vs FP32", 0.01, 0.25);

    Buffer<uint8_t> d_w(weights.size());
    Buffer<int8_t>  d_xq(h_xq.size());
    Buffer<float>   d_xd(h_xd.size()), d_out(ref_q8.size()), d_val(kQueries * kParts);
    Buffer<int32_t> d_idx(kQueries * kParts), d_win(kQueries);
    check(hipMemcpy(d_w.ptr, weights.data(), weights.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(d_xq.ptr, h_xq.data(), h_xq.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(d_xd.ptr, h_xd.data(), h_xd.size() * 4, hipMemcpyHostToDevice));

    Matrix             mw{ d_w.ptr, 14, cols, rows, 1, 0 };
    std::vector<float> gemv_solo(ref_q8.size()), wmma_solo(ref_q8.size()), got(ref_q8.size());
    ErrorStats         gemv_err, wmma_err, cross_err;

    // 1. Narrow GEMV widths 1..4 vs scalar double Q6_K reference + exact width consistency.
    auto run_gemv = [&](int first, int n) {
        check(hipMemset(d_out.ptr, 0xff, size_t(n) * rows * 4));
        const int    b  = (rows + 3) / 4;
        const auto * xq = d_xq.ptr + size_t(first) * cols;
        const auto * xd = d_xd.ptr + size_t(first) * groups;
        if (n == 1) {
            qwen4_q6k_gemv_kernel<1><<<b, 128>>>(mw, xq, xd, d_out.ptr);
        } else if (n == 2) {
            qwen4_q6k_gemv_kernel<2><<<b, 128>>>(mw, xq, xd, d_out.ptr);
        } else if (n == 3) {
            qwen4_q6k_gemv_kernel<3><<<b, 128>>>(mw, xq, xd, d_out.ptr);
        } else {
            qwen4_q6k_gemv_kernel<4><<<b, 128>>>(mw, xq, xd, d_out.ptr);
        }
        qwen4_argmax_stage1_kernel<<<dim3(kParts, n), 256>>>(d_out.ptr, d_val.ptr, d_idx.ptr, rows);
        qwen4_argmax_stage2_kernel<<<n, 256>>>(d_val.ptr, d_idx.ptr, d_win.ptr, kParts);
        check(hipGetLastError(), "q6k_gemv");
        int32_t ids[4]{};
        check(hipMemcpy(ids, d_win.ptr, size_t(n) * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(got.data(), d_out.ptr, size_t(n) * rows * 4, hipMemcpyDeviceToHost));
        for (int t = 0; t < n; ++t) {
            const size_t   off   = size_t(first + t) * rows;
            const double * begin = ref_q8.data() + off;
            const int      want  = int(std::max_element(begin, begin + rows) - begin);
            if (ids[t] != want) {
                throw std::runtime_error("gemv winner mismatch");
            }
            for (int r = 0; r < rows; ++r) {
                const float y = got[size_t(t) * rows + r];
                if (n == 1) {
                    gemv_solo[off + r] = y;
                    gemv_err.add(begin[r], y);
                }
                if (!std::isfinite(y) || y != gemv_solo[off + r] || (first + t == 4 && y != 0.0f)) {
                    throw std::runtime_error("gemv width consistency mismatch");
                }
            }
        }
    };
    for (int i = 0; i < kQueries; ++i) {
        run_gemv(i, 1);
    }
    for (int n = 2; n <= 4; ++n) {
        run_gemv(0, n);
    }
    gemv_err.gate("Narrow GEMV vs Q6_K double", 1e-6, 1e-4);

    // 2. Wide 2-wave cooperative LDS WMMA widths 1..17 vs scalar double Q6_K + narrow GEMV parity.
    auto run_wmma = [&](int first, int n) {
        check(hipMemset(d_out.ptr, 0xff, size_t(n) * rows * 4));
        dispatch_q6k_wmma(mw, d_xq.ptr + size_t(first) * cols, d_xd.ptr + size_t(first) * groups, d_out.ptr, n,
                          nullptr);
        qwen4_argmax_stage1_kernel<<<dim3(kParts, n), 256>>>(d_out.ptr, d_val.ptr, d_idx.ptr, rows);
        qwen4_argmax_stage2_kernel<<<n, 256>>>(d_val.ptr, d_idx.ptr, d_win.ptr, kParts);
        check(hipGetLastError(), "q6k_wmma");
        int32_t ids[kQueries]{};
        check(hipMemcpy(ids, d_win.ptr, size_t(n) * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(got.data(), d_out.ptr, size_t(n) * rows * 4, hipMemcpyDeviceToHost));
        for (int t = 0; t < n; ++t) {
            const size_t   off   = size_t(first + t) * rows;
            const double * begin = ref_q8.data() + off;
            const int      want  = int(std::max_element(begin, begin + rows) - begin);
            if (ids[t] != want) {
                throw std::runtime_error("wmma winner mismatch at n=" + std::to_string(n) +
                                         " t=" + std::to_string(first + t));
            }
            for (int r = 0; r < rows; ++r) {
                const float y = got[size_t(t) * rows + r];
                if (n == 1) {
                    wmma_solo[off + r] = y;
                    wmma_err.add(begin[r], y);
                    cross_err.add(gemv_solo[off + r], y);
                }
                if (!std::isfinite(y) || y != wmma_solo[off + r] || (first + t == 4 && y != 0.0f)) {
                    throw std::runtime_error("wmma width consistency mismatch at n=" + std::to_string(n) +
                                             " t=" + std::to_string(first + t));
                }
            }
        }
    };
    for (int i = 0; i < kQueries; ++i) {
        run_wmma(i, 1);
    }
    for (int n = 2; n <= kQueries; ++n) {
        run_wmma(0, n);
    }
    wmma_err.gate("2w LDS WMMA vs Q6_K double", 1e-6, 1e-4);
    cross_err.gate("2w LDS WMMA vs Narrow GEMV", 1e-6, 1e-4);
}
}  // namespace

int main() {
    test_screen<1>();
    test_screen<2>();
    test_screen<3>();
    test_screen<4>();
    test_compact_union();
    test_screen<1, true>();
    test_screen<2, true>();
    test_screen<3, true>();
    test_screen<4, true>();
    test_compact_union<true>();
    test_screen<8, true>();
    test_compact_order();
    test_mtp_filter_gap();
    test_compact_union<true, 8>();
    run_correctness(19, 256);
    run_correctness(37, 256);
    run_correctness(248320, 2048);
    return 0;
}
