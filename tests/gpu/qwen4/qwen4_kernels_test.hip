#include "m4_quant.hpp"
#include "qwen4_down.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_prefill.hpp"
#include "repack.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace gungnir;
using namespace gungnir::qwen4;

namespace {

void check_hip(hipError_t e, const char * what) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
    }
}

float det(int i) {
    uint32_t x = static_cast<uint32_t>(i * 747796405u + 2891336453u);
    x          = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x          = (x >> 22u) ^ x;
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f) - 1.0f;
}

double snr_db(const std::vector<float> & ref, const std::vector<float> & got, float & max_err) {
    double s = 0.0, n = 0.0;
    max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float d = std::fabs(ref[i] - got[i]);
        max_err       = std::max(max_err, d);
        s += double(ref[i]) * double(ref[i]);
        n += double(d) * double(d);
    }
    return (n == 0.0) ? 120.0 : 10.0 * std::log10(s / n);
}

void test_iq4nl_embed_hc() {
    const int            vocab = 16;
    const int            blks  = kDim / 32;
    std::vector<uint8_t> h_w(size_t(vocab) * blks * 18);
    for (int r = 0; r < vocab; ++r) {
        for (int b = 0; b < blks; ++b) {
            uint8_t *      p  = h_w.data() + (size_t(r) * blks + b) * 18;
            const __half   dh = __float2half_rn(0.01f * (1.0f + std::fabs(det(r * 100 + b))));
            const uint16_t hb = __half_as_ushort(dh);
            p[0]              = uint8_t(hb & 0xFFu);
            p[1]              = uint8_t(hb >> 8);
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = uint8_t((r + b + j * 3) & 15);
                const uint8_t hi = uint8_t((r * 2 + b + j * 5 + 7) & 15);
                p[2 + j]         = uint8_t(lo | (hi << 4));
            }
        }
    }
    const std::vector<int32_t> toks = { 3, 11 };
    std::vector<float>         ref(toks.size() * kHCDim);
    for (size_t t = 0; t < toks.size(); ++t) {
        std::vector<float> row(kDim);
        dequant_iq4nl_row_host(h_w.data() + size_t(toks[t]) * blks * 18, row.data(), kDim);
        for (int s = 0; s < kHC; ++s) {
            std::memcpy(ref.data() + t * kHCDim + s * kDim, row.data(), kDim * sizeof(float));
        }
    }

    void *    d_w = nullptr;
    int32_t * d_t = nullptr;
    float *   d_o = nullptr;
    check_hip(hipMalloc(&d_w, h_w.size()), "iq4 w");
    check_hip(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice), "iq4 w h2d");
    check_hip(hipMalloc(&d_t, toks.size() * sizeof(int32_t)), "iq4 t");
    check_hip(hipMemcpy(d_t, toks.data(), toks.size() * sizeof(int32_t), hipMemcpyHostToDevice), "iq4 t h2d");
    check_hip(hipMalloc(&d_o, ref.size() * sizeof(float)), "iq4 o");
    Matrix m{ d_w, 20, kDim, vocab, 1, h_w.size() };
    embed_init_kernel<true><<<dim3(kDim / 256, int(toks.size())), 256>>>(m, d_t, d_o, int(toks.size()));
    check_hip(hipDeviceSynchronize(), "iq4 sync");
    std::vector<float> got(ref.size());
    check_hip(hipMemcpy(got.data(), d_o, got.size() * sizeof(float), hipMemcpyDeviceToHost), "iq4 d2h");
    float  err = 0.0f;
    double snr = snr_db(ref, got, err);
    std::printf("iq4nl_embed_hc: snr=%.2f dB max_err=%.6e\n", snr, err);
    if (err > 1e-6f) {
        throw std::runtime_error("iq4nl_embed_hc mismatch");
    }
    (void) hipFree(d_w);
    (void) hipFree(d_t);
    (void) hipFree(d_o);
}

void test_draft_dense_q5() {
    struct Fixture {
        uint8_t     weights[(8192 + 512 + 512) * 8 * 176];
        int8_t      x[kHC * 4096];
        float       d[kHC * 128];
        m4::Control one, four;
        float       ref[4 * 9216], out[4 * 9216];
    };

    auto host         = std::make_unique<Fixture>();
    host->one.tokens  = 1;
    host->four.tokens = 4;
    for (int i = 0; i < int(sizeof(host->weights)); ++i) {
        host->weights[i] = uint8_t(127 * (1 + det(i)));
    }
    for (int i = 0; i < int(sizeof(host->weights) / 176); ++i) {
        const __half scales[] = { __float2half_rn(.00003f * (2 + det(i))), __float2half_rn(.0003f * (2 + det(i + 9))) };
        std::memcpy(host->weights + i * 176, scales, sizeof(scales));
    }
    for (int i = 0; i < kHC * 4096; ++i) {
        const int j = i % 4096 < kDim ? i % 4096 : i;
        host->x[i]  = int8_t(127 * det(j + 1));
        if (i % 32 == 0) {
            host->d[i / 32] = .002f * (2 + det(j + 2));
        }
    }
    Fixture * gpu;
    check_hip(hipMalloc(&gpu, sizeof(Fixture)), "draft dense allocation");
    check_hip(hipMemcpy(gpu, host.get(), sizeof(Fixture), hipMemcpyHostToDevice), "draft dense input");
    auto verify = [&](int n) {
        check_hip(hipMemcpy(host->ref, gpu->ref, n * sizeof(float), hipMemcpyDeviceToHost), "draft dense reference");
        check_hip(hipMemcpy(host->out, gpu->out, n * sizeof(float), hipMemcpyDeviceToHost), "draft dense output");
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(host->ref[i]) || host->ref[i] != host->out[i]) {
                throw std::runtime_error("draft dense Q5_K mismatch");
            }
        }
        check_hip(hipMemset(gpu->out, 255, sizeof(gpu->out)), "draft dense poison");
    };
    Matrix wo{ gpu->weights, 13, 4096, kDim }, down{ gpu->weights, 13, 512, kDim };
    auto * x   = gpu->x;
    auto * d   = gpu->d;
    auto * out = gpu->out;
    m4::project(wo, x, d, gpu->ref, &gpu->four);
    draft_eh_q5_kernel<<<kDim / 4, 128>>>(wo, x, d, out);
    verify(kHCDim);

    // Compare packed proposal and catch-up rows to separate embedding,
    // normalization and projection calls. Include noncontiguous token IDs
    // and permuted hidden pointers, as after a partial acceptance mask.
    struct Inputs {
        int     tokens[8];
        uint8_t embedding[8 * (kDim / 32) * 18];
        float   emb[kDim], enorm[kDim], hnorm[kHCDim], hidden[4 * kHCDim];
        int8_t  q[4 * kHC * 4096];
        float   scale[4 * kHC * 128];
    };

    auto h = std::make_unique<Inputs>();
    for (int i = 0; i < 8; i++) {
        h->tokens[i] = (3 * i + 1) % 8;
    }
    for (int i = 0; i < int(sizeof(h->embedding)); i += 18) {
        const auto sc = __float2half_rn(.01f * (2 + det(i)));
        std::memcpy(h->embedding + i, &sc, 2);
        for (int j = 2; j < 18; j++) {
            h->embedding[i + j] = uint8_t(127 * (1 + det(i + j)));
        }
    }
    for (int i = 0; i < 4 * kHCDim; i++) {
        h->hidden[i] = det(1 + i);
    }
    for (int i = 0; i < kHCDim; i++) {
        h->hnorm[i] = det(2 + i);
    }
    for (int i = 0; i < kDim; i++) {
        h->enorm[i] = det(3 + i);
    }
    Inputs * in;
    check_hip(hipMalloc(&in, sizeof(Inputs)), "packed input");
    check_hip(hipMemcpy(in, h.get(), sizeof(Inputs), hipMemcpyHostToDevice), "packed upload");
    Matrix      embedding{ in->embedding, 20, kDim, 8 };
    DraftInputs inputs{};
    for (int r = 0; r < 4; r++) {
        inputs.token_row[r] = 2 * r + 1;
        inputs.hidden[r]    = in->hidden + (3 - r) * kHCDim;
        embed_init_kernel<false><<<dim3(kDim / 256, 1), 256>>>(embedding, in->tokens + 2 * r + 1, in->emb, 1);
        auto * q  = in->q + r * kHC * 4096;
        auto * sc = in->scale + r * kHC * 128;
        qwen4_mtp_eh_prep_kernel<<<kHC, 256>>>(in->emb, inputs.hidden[r], in->enorm, in->hnorm, q, sc, 1.e-6f);
        draft_eh_q5_kernel<<<kDim / 4, 128>>>(wo, q, sc, gpu->ref + r * kHCDim);
    }
    check_hip(hipMemcpy(h.get(), in, sizeof(Inputs), hipMemcpyDeviceToHost), "separate EH");
    for (int n = 1; n <= 4; n++) {
        check_hip(hipMemset(in->q, 0, sizeof(h->q)), "clear EH");
        check_hip(hipMemset(in->scale, 0, sizeof(h->scale)), "clear EH scales");
        qwen4_mtp_eh_prep_kernel<true><<<dim3(kHC, n), 256>>>(nullptr, nullptr, in->enorm, in->hnorm, in->q, in->scale,
                                                              1.e-6f, embedding, in->tokens, inputs);
        draft_eh_q5_kernel<true><<<dim3(kDim / 4, n), 128>>>(wo, in->q, in->scale, gpu->out);
        verify(n * kHCDim);
        auto got = std::make_unique<Inputs>();
        check_hip(hipMemcpy(got.get(), in, sizeof(Inputs), hipMemcpyDeviceToHost), "packed EH");
        if (std::memcmp(h->q, got->q, n * kHC * 4096) ||
            std::memcmp(h->scale, got->scale, n * kHC * 128 * sizeof(float))) {
            throw std::runtime_error("packed EH quantization mismatch");
        }
    }
    check_hip(hipFree(in), "free packed EH");
    m4::project(wo, x, d, gpu->ref, &gpu->one);
    draft_q5_kernel<4096><<<kDim / 4, 128>>>(x, d, wo, out);
    verify(kDim);
    m4::project(down, x, d, gpu->ref, &gpu->one);
    draft_q5_kernel<512><<<kDim / 4, 128>>>(x, d, down, out);
    verify(kDim);
    Matrix q{ gpu->weights, 13, kDim, 8192 }, k{ gpu->weights + 8192 * 8 * 176, 13, kDim, 512 },
        v{ gpu->weights + 8704 * 8 * 176, 13, kDim, 512 };
    m4::project(q, x, d, gpu->ref, &gpu->one);
    m4::project(k, x, d, gpu->ref + 8192, &gpu->one);
    m4::project(v, x, d, gpu->ref + 8704, &gpu->one);
    draft_q5_kernel<kDim, 3><<<2304, 128>>>(x, d, q, out, k, out + 8192, v, out + 8704);
    verify(9216);
    m4::project(k, x, d, gpu->ref, &gpu->one);
    m4::project(v, x, d, gpu->ref + 512, &gpu->one);
    draft_q5_kernel<kDim, 2><<<256, 128>>>(x, d, k, out, v, out + 512);
    verify(1024);

    // Packed slots have independent activations, unlike the EH prefix above.
    for (int i = 0; i < 4 * 4096; ++i) {
        host->x[i] = int8_t(127 * det(i + 1));
        if (i % 32 == 0) {
            host->d[i / 32] = .002f * (2 + det(i + 2));
        }
    }
    check_hip(hipMemcpy(x, host->x, sizeof(host->x), hipMemcpyHostToDevice), "packed draft input");
    check_hip(hipMemcpy(d, host->d, sizeof(host->d), hipMemcpyHostToDevice), "packed draft scales");
    m4::project(q, x, d, gpu->ref, &gpu->four);
    m4::project(k, x, d, gpu->ref + 4 * 8192, &gpu->four);
    m4::project(v, x, d, gpu->ref + 4 * 8704, &gpu->four);
    draft_q5_kernel<kDim, 3, 4><<<2304, 128>>>(x, d, q, out, k, out + 4 * 8192, v, out + 4 * 8704);
    verify(4 * 9216);
    m4::project(k, x, d, gpu->ref, &gpu->four);
    m4::project(v, x, d, gpu->ref + 4 * 512, &gpu->four);
    draft_q5_kernel<kDim, 2, 4><<<256, 128>>>(x, d, k, out, v, out + 4 * 512);
    verify(4 * 1024);
    auto check_fill = [&](auto rows) {
        constexpr int N = decltype(rows)::value;
        for (int r = 0; r < N; ++r) {
            draft_q5_kernel<kDim, 2>
                <<<256, 128>>>(x + r * kDim, d + r * 64, k, gpu->ref + r * 512, v, gpu->ref + (N + r) * 512);
        }
        draft_q5_kernel<kDim, 2, N><<<256, 128>>>(x, d, k, out, v, out + N * 512);
        verify(N * 1024);
    };
    check_fill(std::integral_constant<int, 2>{});
    check_fill(std::integral_constant<int, 3>{});
    m4::project(wo, x, d, gpu->ref, &gpu->four);
    draft_q5_kernel<4096, 1, 4><<<kDim / 4, 128>>>(x, d, wo, out);
    verify(4 * kDim);
    m4::project(down, x, d, gpu->ref, &gpu->four);
    draft_q5_kernel<512, 1, 4><<<kDim / 4, 128>>>(x, d, down, out);
    verify(4 * kDim);
    check_hip(hipFree(gpu), "draft dense free");
}

void test_routed_hc_prefill() {
    constexpr int T = 129;

    struct Fixture {
        float    residual[2][T * kHCDim], shared[2][T * kDim], norm[kHCDim];
        uint16_t experts[T * 8 * kDim], x[2][T * kHCDim];
        float    weights[T * 8], inject[T * kHC], attn[T * kDim], prev[T * kHC];
        uint16_t first[2][T * kHCDim];
    };

    auto h = std::make_unique<Fixture>();
    for (int i = 0; i < T * kHCDim; ++i) {
        h->residual[0][i] = h->residual[1][i] = det(i);
    }
    for (int i = 0; i < T * kDim; ++i) {
        h->shared[0][i] = h->shared[1][i] = det(i + 13);
        h->attn[i]                        = det(i + 37);
    }
    for (int i = 0; i < T * 8 * kDim; ++i) {
        const float a = det(i + 7);
        uint32_t    bits;
        std::memcpy(&bits, &a, sizeof(bits));
        h->experts[i] = uint16_t(bits >> 16);
    }
    for (int i = 0; i < kHCDim; ++i) {
        h->norm[i] = 1 + det(i + 23);
    }
    for (int i = 0; i < T * 8; ++i) {
        h->weights[i] = .125f * (1 + det(i + 1));
    }
    for (int i = 0; i < T * kHC; ++i) {
        h->inject[i] = 4 * det(i + 3);
        h->prev[i]   = 3 * det(i + 17);
    }
    Fixture * d;
    check_hip(hipMalloc(&d, sizeof(Fixture)), "routed HC fixture");
    for (bool defer : { false, true }) {
        check_hip(hipMemcpy(d, h.get(), sizeof(Fixture), hipMemcpyHostToDevice), "routed HC input");
        if (defer) {
            hc_combine_norm_quant_kernel<<<dim3(kHC, T), 256>>>(d->residual[0], d->attn, d->prev, d->norm, nullptr,
                                                                nullptr, nullptr, d->first[0], T, 1e-6f, true);
            routed_hc_prefill<false, false, 128>
                <<<T, 1024>>>(d->residual[1], d->attn, d->prev, d->norm, d->first[1], T, nullptr, nullptr, 1e-6f);
        }
        prefill_fast::combine_bf16_vec_kernel<<<dim3(1, T), 256>>>(d->shared[0], d->experts, d->weights, T);
        hc_combine_norm_quant_kernel<<<dim3(kHC, T), 256>>>(d->residual[0], d->shared[0], d->inject, d->norm, nullptr,
                                                            nullptr, nullptr, d->x[0], T, 1e-6f, true);
        if (defer) {
            routed_hc_prefill<true, true, 128><<<T, 1024>>>(d->residual[1], d->shared[1], d->inject, d->norm, d->x[1],
                                                            T, d->experts, d->weights, 1e-6f, d->attn, d->prev);
        } else {
            routed_hc_prefill<<<T, 1024>>>(d->residual[1], d->shared[1], d->inject, d->norm, d->x[1], T, d->experts,
                                           d->weights, 1e-6f);
        }
        auto result = std::make_unique<Fixture>();
        check_hip(hipMemcpy(result.get(), d, sizeof(Fixture), hipMemcpyDeviceToHost), "routed HC output");
        for (int i = 0; i < T * kHCDim; ++i) {
            const int a = hc_packed_index(i / kHCDim, i % kHCDim, T);
            const int b = defer ? hc_packed_index<128>(i / kHCDim, i % kHCDim, T) : a;
            if (!std::isfinite(result->residual[0][i]) || result->residual[0][i] != result->residual[1][i] ||
                result->x[0][a] != result->x[1][b] || result->first[0][a] != result->first[1][b]) {
                throw std::runtime_error("routed HC prefill mismatch");
            }
        }
    }
    check_hip(hipFree(d), "free routed HC");
}

template <int T> void test_hc_draft_q5() {
    struct Fixture {
        uint8_t     weights[kHCDownRows * 32 * 176];
        int8_t      x[T * kHCDim];
        float       d[T * kHCDim / 32];
        m4::Control ctrl;
        float       lo[2][T * kHCDownRows];
        float       xn[T * kHCDim];
        int8_t      q[T * kHCLowRank];
        float       scales[T * kHCLowRank / 32];

        struct Output {
            float  inject[T * kHC], mixed[T * kDim], d[T * kDim / 32];
            int8_t codes[T * kDim];
        } out[2];
    };

    auto host         = std::make_unique<Fixture>();
    host->ctrl.tokens = T;
    for (int i = 0; i < int(sizeof(host->weights)); ++i) {
        host->weights[i] = uint8_t(127 * (1 + det(i)));
    }
    for (int i = 0; i < kHCDownRows * 32; ++i) {
        const __half scales[] = { __float2half_rn(.00003f * (2 + det(i))), __float2half_rn(.0003f * (2 + det(i + 9))) };
        std::memcpy(host->weights + i * 176, scales, sizeof(scales));
    }
    for (int i = 0; i < T * kHCDim; ++i) {
        host->x[i]  = int8_t(127 * det(i + 1));
        host->xn[i] = det(i + 3);
    }
    for (int i = 0; i < T * kHCDim / 32; ++i) {
        host->d[i] = .002f * (2 + det(i + 2));
    }
    Fixture * gpu;
    check_hip(hipMalloc(&gpu, sizeof(Fixture)), "draft HC fixture");
    check_hip(hipMemcpy(gpu, host.get(), sizeof(Fixture), hipMemcpyHostToDevice), "draft HC input");
    for (int rows : { kHCLowRank, kHCDownRows }) {
        Matrix w{ gpu->weights, 13, kHCDim, rows };
        check_hip(hipMemset(gpu->lo, 0xff, sizeof(gpu->lo)), "draft HC poison");
        m4::project(w, gpu->x, gpu->d, gpu->lo[0], &gpu->ctrl);
        if constexpr (T == 1) {
            hc_draft_down_q5_kernel<<<rows / 4, 128>>>(w, gpu->x, gpu->d, gpu->lo[1]);
        } else {
            draft_q5_kernel<kHCDim, 1, T><<<rows / 4, 128>>>(gpu->x, gpu->d, w, gpu->lo[1]);
        }
        check_hip(hipMemcpy(host->lo, gpu->lo, sizeof(gpu->lo), hipMemcpyDeviceToHost), "draft HC result");
        for (int i = 0; i < T * rows; ++i) {
            if (!std::isfinite(host->lo[0][i]) || host->lo[0][i] != host->lo[1][i]) {
                throw std::runtime_error("draft HC down mismatch");
            }
        }
        Matrix up{ gpu->weights, 13, kHCLowRank, kHCDim };
        auto & a = gpu->out[0];
        auto & b = gpu->out[1];
        check_hip(hipMemset(gpu->out, 0xff, sizeof(gpu->out)), "draft mix poison");
        hc_down_post_kernel<<<T, 256>>>(gpu->lo[0], gpu->q, gpu->scales, nullptr,
                                        rows == kHCDownRows ? a.inject : nullptr, rows, T);
        hc_up_collapse_decode_kernel<13><<<64, 256>>>(up, gpu->q, gpu->scales, gpu->xn, a.mixed, a.codes, a.d, T);
        hc_post_up_q8_kernel<T, true><<<64, 256>>>(up, gpu->lo[1], rows, rows == kHCDownRows ? b.inject : nullptr,
                                                   gpu->xn, b.mixed, b.codes, b.d);
        check_hip(hipMemcpy(host->out, gpu->out, sizeof(gpu->out), hipMemcpyDeviceToHost), "draft mix");
        if (std::memcmp(&host->out[0], &host->out[1], sizeof(a))) {
            throw std::runtime_error("draft HC post/up mismatch");
        }
    }
    check_hip(hipFree(gpu), "draft HC free");
}

template <int T> void test_hc_fused_mix_combine() {
    std::vector<float> h_res(size_t(T) * kHCDim), h_wnorm(kHCDim), h_bo(size_t(T) * kDim), h_inj(size_t(T) * kHC);
    for (size_t i = 0; i < h_res.size(); ++i) {
        h_res[i] = det(int(i) * 3 + 1) * 0.5f;
    }
    for (size_t i = 0; i < h_wnorm.size(); ++i) {
        h_wnorm[i] = 1.0f + 0.1f * det(int(i) * 5 + 2);
    }
    for (size_t i = 0; i < h_bo.size(); ++i) {
        h_bo[i] = det(int(i) * 7 + 3) * 0.3f;
    }
    for (size_t i = 0; i < h_inj.size(); ++i) {
        h_inj[i] = det(int(i) * 13 + 4);
    }

    // Make Q8_0 w_up [8192, 256] and lo_inj [T, 260]
    std::vector<uint8_t> h_wup_q8(size_t(kHCDim) * (kHCLowRank / 32) * 34);
    std::vector<float>   h_wup_f32(size_t(kHCDim) * kHCLowRank);
    for (int r = 0; r < kHCDim; ++r) {
        for (int g = 0; g < 8; ++g) {
            float vals[32], mx = 0.0f;
            for (int k = 0; k < 32; ++k) {
                vals[k] = det((r * 256 + g * 32 + k) * 2 + 9) * 0.25f;
                mx      = std::max(mx, std::fabs(vals[k]));
            }
            const __half   dh = __float2half_rn(mx / 127.0f);
            const float    df = __half2float(dh);
            const uint16_t hb = __half_as_ushort(dh);
            uint8_t *      p  = h_wup_q8.data() + (size_t(r) * 8 + g) * 34;
            p[0]              = uint8_t(hb & 0xFFu);
            p[1]              = uint8_t(hb >> 8);
            for (int k = 0; k < 32; ++k) {
                const int8_t q                          = (df > 0.0f) ? int8_t(std::round(vals[k] / df)) : 0;
                p[2 + k]                                = uint8_t(q);
                h_wup_f32[size_t(r) * 256 + g * 32 + k] = df * float(q);
            }
        }
    }
    std::vector<float> h_lo_inj(size_t(T) * kHCDownRows);
    for (size_t i = 0; i < h_lo_inj.size(); ++i) {
        h_lo_inj[i] = det(int(i) * 17 + 11) * 2.0f;
    }
    std::fill_n(h_lo_inj.begin(), 32, 0.0f);

    // CPU reference for combine -> grouped RMSNorm -> down_post -> up + sigmoid * xn -> mean4
    std::vector<float> ref_res = h_res, ref_xn(size_t(T) * kHCDim), ref_mixed(size_t(T) * kDim);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < kHC; ++s) {
            const float wi = 2.0f / (1.0f + std::exp(-h_inj[t * kHC + s]));
            double      ss = 0.0;
            for (int d = 0; d < kDim; ++d) {
                const float v                      = ref_res[t * kHCDim + s * kDim + d] + wi * h_bo[t * kDim + d];
                ref_res[t * kHCDim + s * kDim + d] = v;
                ss += double(v) * double(v);
            }
            const float inv = 1.0f / std::sqrt(float(ss / kDim) + 1e-6f);
            for (int d = 0; d < kDim; ++d) {
                ref_xn[t * kHCDim + s * kDim + d] = ref_res[t * kHCDim + s * kDim + d] * inv * h_wnorm[s * kDim + d];
            }
        }
        std::vector<float> lo(kHCLowRank);
        for (int i = 0; i < kHCLowRank; ++i) {
            const float x = 0.25f * h_lo_inj[t * kHCDownRows + i];
            lo[i]         = x / (1.0f + std::exp(-x));
        }
        for (int d = 0; d < kDim; ++d) {
            double acc = 0.0;
            for (int s = 0; s < kHC; ++s) {
                double g = 0.0;
                for (int k = 0; k < kHCLowRank; ++k) {
                    g += double(h_wup_f32[size_t(s * kDim + d) * 256 + k]) * lo[k];
                }
                acc += double(ref_xn[t * kHCDim + s * kDim + d]) / (1.0 + std::exp(-g));
            }
            ref_mixed[t * kDim + d] = float(0.25 * acc);
        }
    }

    // GPU run across Q8_0, RQ8, and MQ4!
    float *  d_res = nullptr, *d_wn = nullptr, *d_bo = nullptr, *d_inj = nullptr, *d_xn = nullptr;
    float *  d_lo_in = nullptr, *d_lo_d = nullptr, *d_inj_out = nullptr, *d_mix = nullptr;
    int8_t * d_lo_q8 = nullptr;
    void *   d_wup   = nullptr;
    check_hip(hipMalloc(&d_res, h_res.size() * 4), "res");
    check_hip(hipMemcpy(d_res, h_res.data(), h_res.size() * 4, hipMemcpyHostToDevice), "res h2d");
    check_hip(hipMalloc(&d_wn, h_wnorm.size() * 4), "wn");
    check_hip(hipMemcpy(d_wn, h_wnorm.data(), h_wnorm.size() * 4, hipMemcpyHostToDevice), "wn h2d");
    check_hip(hipMalloc(&d_bo, h_bo.size() * 4), "bo");
    check_hip(hipMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, hipMemcpyHostToDevice), "bo h2d");
    check_hip(hipMalloc(&d_inj, h_inj.size() * 4), "inj");
    check_hip(hipMemcpy(d_inj, h_inj.data(), h_inj.size() * 4, hipMemcpyHostToDevice), "inj h2d");
    check_hip(hipMalloc(&d_xn, h_res.size() * 4), "xn");
    check_hip(hipMalloc(&d_lo_in, h_lo_inj.size() * 4), "lo_in");
    check_hip(hipMemcpy(d_lo_in, h_lo_inj.data(), h_lo_inj.size() * 4, hipMemcpyHostToDevice), "lo_in h2d");
    check_hip(hipMalloc(&d_lo_q8, size_t(T) * kHCLowRank), "lo_q8");
    check_hip(hipMalloc(&d_lo_d, size_t(T) * 8 * 4), "lo_d");
    check_hip(hipMalloc(&d_inj_out, size_t(T) * kHC * 4), "inj_out");
    check_hip(hipMalloc(&d_mix, size_t(T) * kDim * 4), "mix");
    check_hip(hipMalloc(&d_wup, h_wup_q8.size()), "wup");
    check_hip(hipMemcpy(d_wup, h_wup_q8.data(), h_wup_q8.size(), hipMemcpyHostToDevice), "wup h2d");

    int8_t * xn_q = nullptr;
    float *  xn_d = nullptr;
    check_hip(hipMalloc(&xn_q, T * kHCDim), "xn q8");
    check_hip(hipMalloc(&xn_d, T * kHCDim / 32 * sizeof(float)), "xn scales");
    if constexpr (T == 4) {
        hc_combine_norm_quant_kernel<<<dim3(kHC, T), 256>>>(d_res, d_bo, d_inj, d_wn, d_xn, nullptr, nullptr, nullptr,
                                                            T, 1e-6f);
        std::vector<float> normalized(h_res.size());
        check_hip(hipMemcpy(normalized.data(), d_xn, h_res.size() * sizeof(float), hipMemcpyDeviceToHost), "HC norm");
        float err = 0;
        if (!(snr_db(ref_xn, normalized, err) >= 100.0)) {
            throw std::runtime_error("HC prefill normalization mismatch");
        }
        check_hip(hipMemcpy(d_res, h_res.data(), h_res.size() * sizeof(float), hipMemcpyHostToDevice), "reset HC");
    }
    hc_combine_norm_quant_kernel<<<dim3(kHC, T), 256>>>(d_res, d_bo, d_inj, d_wn, d_xn, xn_q, xn_d, nullptr, T, 1e-6f);
    hc_down_post_kernel<<<T, 256>>>(d_lo_in, d_lo_q8, d_lo_d, nullptr, d_inj_out, kHCDownRows, T);

    Matrix m_q8{ d_wup, 8, kHCLowRank, kHCDim, 1, h_wup_q8.size() };
    void * d_rq8 = nullptr, *d_mq4 = nullptr;
    size_t b_rq8 = 0, b_mq4 = 0;
    Matrix m_rq8 = repack::repack_q8_matrix(m_q8, repack::TypeRQ8, d_rq8, b_rq8);
    Matrix m_mq4 = repack::repack_q8_matrix(m_q8, repack::TypeMQ4, d_mq4, b_mq4);

    for (auto [name, mat, min_snr] : std::vector<std::tuple<const char *, Matrix, double>>{
             { "Q8_0", m_q8,  45.0 },
             { "RQ8",  m_rq8, 45.0 },
             { "MQ4",  m_mq4, 24.0 }
    }) {
        if (mat.type == 8) {
            int8_t * q      = nullptr;
            float *  scales = nullptr;
            check_hip(hipMalloc(&q, T * kDim), "mixed q8");
            check_hip(hipMalloc(&scales, T * kDim / 32 * sizeof(float)), "mixed scales");
            hc_up_collapse_decode_kernel<8><<<kDim / 32, 256>>>(mat, d_lo_q8, d_lo_d, d_xn, d_mix, q, scales, T);
            auto read = [](const void * p, size_t bytes) {
                std::vector<uint8_t> buf(bytes);
                check_hip(hipMemcpy(buf.data(), p, bytes, hipMemcpyDeviceToHost), "HC output");
                return buf;
            };
            const auto expected      = read(d_mix, T * kDim * sizeof(float));
            const auto expected_q    = read(q, T * kDim);
            const auto expected_d    = read(scales, T * kDim / 32 * sizeof(float));
            const auto expected_inj  = read(d_inj_out, T * kHC * sizeof(float));
            const auto expected_res  = read(d_res, T * kHCDim * sizeof(float));
            const auto expected_xq   = read(xn_q, T * kHCDim);
            const auto expected_xd   = read(xn_d, T * kHCDim / 32 * sizeof(float));
            const auto expected_norm = read(d_xn, expected_res.size());
            check_hip(hipMemset(d_xn, 0xff, expected_res.size()), "poison combined norm");
            check_hip(hipMemset(xn_q, 0xff, expected_xq.size()), "poison combined q8");
            check_hip(hipMemset(xn_d, 0xff, expected_xd.size()), "poison combined scales");
            check_hip(hipMemcpy(d_res, h_res.data(), expected_res.size(), hipMemcpyHostToDevice),
                      "reset combined residual");
            hc_decode_norm_kernel<true, false>
                <<<dim3(kHC, T), 512>>>(d_res, d_bo, d_inj, d_wn, d_xn, xn_q, xn_d, 1e-6f);
            if (read(d_xn, expected_norm.size()) != expected_norm || read(xn_q, expected_xq.size()) != expected_xq ||
                read(xn_d, expected_xd.size()) != expected_xd || read(d_res, expected_res.size()) != expected_res) {
                throw std::runtime_error("HC materialized decode mismatch at width " + std::to_string(T));
            }
            check_hip(hipMemset(d_xn, 0xff, expected_res.size()), "poison grouped norm");
            check_hip(hipMemset(xn_q, 0xff, expected_xq.size()), "poison grouped q8");
            check_hip(hipMemset(xn_d, 0xff, expected_xd.size()), "poison grouped scales");
            hc_decode_norm_kernel<false><<<dim3(kHC, T), 512>>>(d_res, nullptr, nullptr, d_wn, d_xn, xn_q, xn_d, 1e-6f);
            if (read(d_xn, expected_norm.size()) != expected_norm || read(xn_q, expected_xq.size()) != expected_xq ||
                read(xn_d, expected_xd.size()) != expected_xd || read(d_res, expected_res.size()) != expected_res) {
                throw std::runtime_error("HC grouped decode mismatch at width " + std::to_string(T));
            }
            check_hip(hipMemset(d_inj_out, 0, expected_inj.size()), "clear inject");
            check_hip(hipMemset(q, 0, expected_q.size()), "clear mixed q8");
            check_hip(hipMemset(scales, 0, expected_d.size()), "clear mixed scales");
            check_hip(hipMemset(d_mix, 0, expected.size()), "clear mixed");
            hc_post_up_q8_kernel<T><<<kDim / 32, 256>>>(mat, d_lo_in, kHCDownRows, d_inj_out, d_xn, d_mix, q, scales);
            std::vector<float> fused(T * kDim), split(T * kDim);
            std::memcpy(split.data(), expected.data(), expected.size());
            check_hip(hipMemcpy(fused.data(), d_mix, expected.size(), hipMemcpyDeviceToHost), "fused output");
            float        max_diff = 0.0f;
            const double snr      = snr_db(split, fused, max_diff);
            std::printf("HC fused vs split: %.2f dB, max diff %.9g\n", snr, max_diff);
            if (!(snr >= 110.0) || max_diff > 1e-6f || read(q, expected_q.size()) != expected_q ||
                read(scales, expected_d.size()) != expected_d || read(d_inj_out, expected_inj.size()) != expected_inj) {
                throw std::runtime_error("fused HC post/up mismatch");
            }
            // Replay the actual narrow decode producer. Check both inputs to the
            // down projection and all outputs consumed by the next block/tap.
            float * inv = nullptr;
            check_hip(hipMalloc(&inv, T * kHC * sizeof(float)), "HC inverse RMS");
            check_hip(hipMemcpy(d_res, h_res.data(), expected_res.size(), hipMemcpyHostToDevice), "reset residual");
            check_hip(hipMemset(inv, 0xff, T * kHC * sizeof(float)), "poison inverse RMS");
            check_hip(hipMemset(xn_q, 0xff, expected_xq.size()), "poison xn q8");
            check_hip(hipMemset(xn_d, 0xff, expected_xd.size()), "poison xn scales");
            check_hip(hipMemset(d_mix, 0xff, expected.size()), "poison mixed");
            check_hip(hipMemset(q, 0xff, expected_q.size()), "poison mixed q8");
            check_hip(hipMemset(scales, 0xff, expected_d.size()), "poison mixed scales");
            check_hip(hipMemset(d_inj_out, 0xff, expected_inj.size()), "poison inject");
            hc_decode_norm_kernel<true><<<dim3(kHC, T), 512>>>(d_res, d_bo, d_inj, d_wn, inv, xn_q, xn_d, 1e-6f);
            hc_post_up_q8_kernel<T>
                <<<kDim / 32, 256>>>(mat, d_lo_in, kHCDownRows, d_inj_out, d_res, d_mix, q, scales, d_wn, inv);
            check_hip(hipMemcpy(fused.data(), d_mix, expected.size(), hipMemcpyDeviceToHost), "replayed HC");
            if (fused != split || read(d_res, expected_res.size()) != expected_res ||
                read(xn_q, expected_xq.size()) != expected_xq || read(xn_d, expected_xd.size()) != expected_xd ||
                read(q, expected_q.size()) != expected_q || read(scales, expected_d.size()) != expected_d ||
                read(d_inj_out, expected_inj.size()) != expected_inj) {
                throw std::runtime_error("HC normalization replay mismatch at width " + std::to_string(T));
            }
            check_hip(hipMemset(q, 0xff, expected_q.size()), "poison GDN q8");
            check_hip(hipMemset(scales, 0xff, expected_d.size()), "poison GDN scales");
            hc_post_up_q8_kernel<T>
                <<<kDim / 32, 256>>>(mat, d_lo_in, kHCDownRows, d_inj_out, d_res, nullptr, q, scales, d_wn, inv);
            if (read(q, expected_q.size()) != expected_q || read(scales, expected_d.size()) != expected_d) {
                throw std::runtime_error("HC Q8-only GDN mismatch");
            }
            // Without injection each row ends immediately after its eight Q8 groups.
            // Reuse the split reference to catch stale or cross-row register slices.
            check_hip(hipMemcpy2D(d_lo_in, kHCLowRank * sizeof(float), h_lo_inj.data(), kHCDownRows * sizeof(float),
                                  kHCLowRank * sizeof(float), T, hipMemcpyHostToDevice),
                      "pack HC low rank");
            check_hip(hipMemset(d_mix, 0xff, expected.size()), "poison packed mixed");
            check_hip(hipMemset(q, 0xff, expected_q.size()), "poison packed q8");
            check_hip(hipMemset(scales, 0xff, expected_d.size()), "poison packed scales");
            hc_post_up_q8_kernel<T><<<kDim / 32, 256>>>(mat, d_lo_in, kHCLowRank, nullptr, d_xn, d_mix, q, scales);
            check_hip(hipMemcpy(fused.data(), d_mix, expected.size(), hipMemcpyDeviceToHost), "packed HC");
            if (fused != split || read(q, expected_q.size()) != expected_q ||
                read(scales, expected_d.size()) != expected_d) {
                throw std::runtime_error("HC packed low-rank mismatch at width " + std::to_string(T));
            }
            // A final head owns a separate snapshot. Preserve all verification rows and the source.
            float * snapshot;
            check_hip(hipMalloc(&snapshot, expected_res.size()), "HC snapshot");
            check_hip(hipMemcpy(d_res, h_res.data(), expected_res.size(), hipMemcpyHostToDevice), "HC reset");
            auto source = read(d_res, expected_res.size());
            check_hip(hipMemset(snapshot, 0xff, expected_res.size()), "poison snapshot");
            check_hip(hipMemset(q, 0xff, expected_q.size()), "poison head Q8");
            check_hip(hipMemset(scales, 0xff, expected_d.size()), "poison head scales");
            hc_decode_norm_kernel<true>
                <<<dim3(kHC, T), 512>>>(d_res, d_bo, d_inj, d_wn, inv, xn_q, xn_d, 1e-6f, snapshot);
            hc_post_up_q8_kernel<T>
                <<<kDim / 32, 256>>>(mat, d_lo_in, kHCLowRank, nullptr, snapshot, nullptr, q, scales, d_wn, inv);
            if (read(snapshot, expected_res.size()) != expected_res || read(d_res, source.size()) != source ||
                read(xn_q, expected_xq.size()) != expected_xq || read(xn_d, expected_xd.size()) != expected_xd ||
                read(q, expected_q.size()) != expected_q || read(scales, expected_d.size()) != expected_d) {
                throw std::runtime_error("HC snapshot mismatch");
            }
            (void) hipFree(snapshot);
            (void) hipFree(inv);
            (void) hipFree(q);
            (void) hipFree(scales);
        } else if (mat.type == 101) {
            hc_up_collapse_decode_kernel<101>
                <<<kDim / 32, 256>>>(mat, d_lo_q8, d_lo_d, d_xn, d_mix, nullptr, nullptr, T);
        } else {
            hc_up_collapse_decode_kernel<100>
                <<<kDim / 32, 256>>>(mat, d_lo_q8, d_lo_d, d_xn, d_mix, nullptr, nullptr, T);
        }
        check_hip(hipDeviceSynchronize(), "hc_up sync");
        std::vector<float> got(ref_mixed.size());
        check_hip(hipMemcpy(got.data(), d_mix, got.size() * 4, hipMemcpyDeviceToHost), "mix d2h");
        float  err = 0.0f;
        double snr = snr_db(ref_mixed, got, err);
        std::printf("hc_fused[%s]: snr=%.2f dB max_err=%.5f\n", name, snr, err);
        if (!(snr >= min_snr)) {
            throw std::runtime_error(std::string("hc_fused accuracy failure for ") + name);
        }
    }

    (void) hipFree(d_res);
    (void) hipFree(d_wn);
    (void) hipFree(d_bo);
    (void) hipFree(d_inj);
    (void) hipFree(d_xn);
    (void) hipFree(xn_q);
    (void) hipFree(xn_d);
    (void) hipFree(d_lo_in);
    (void) hipFree(d_lo_q8);
    (void) hipFree(d_lo_d);
    (void) hipFree(d_inj_out);
    (void) hipFree(d_mix);
    (void) hipFree(d_wup);
    (void) hipFree(d_rq8);
    (void) hipFree(d_mq4);
}

void test_ple_gate_dilated_conv() {
    const int           T = 12;
    std::vector<float>  h_key(size_t(T) * kHCDim), h_val(size_t(T) * kDim), h_res(size_t(T) * kHCDim);
    std::vector<float>  h_nk(kHCDim), h_nq(kHCDim), h_nc(kHCDim);
    std::vector<__half> h_conv(size_t(kHCDim) * 4);
    for (size_t i = 0; i < h_key.size(); ++i) {
        h_key[i] = det(int(i) * 3 + 1) * 0.4f;
        h_res[i] = det(int(i) * 5 + 2) * 0.4f;
    }
    for (size_t i = 0; i < h_val.size(); ++i) {
        h_val[i] = det(int(i) * 7 + 3) * 0.4f;
    }
    for (size_t i = 0; i < h_nk.size(); ++i) {
        h_nk[i] = 1.0f + 0.1f * det(int(i) + 1);
        h_nq[i] = 1.0f + 0.1f * det(int(i) + 2);
        h_nc[i] = 1.0f + 0.1f * det(int(i) + 3);
    }
    for (size_t i = 0; i < h_conv.size(); ++i) {
        h_conv[i] = __float2half_rn(det(int(i) * 11 + 5) * 0.25f);
    }

    // CPU reference (including dilation=3, kernel=4 causal conv!)
    std::vector<float> ref_res = h_res, gated(size_t(T) * kHCDim), normed(size_t(T) * kHCDim);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < kHC; ++s) {
            const size_t base = size_t(t) * kHCDim + s * kDim;
            double       ssk = 0.0, ssq = 0.0;
            for (int d = 0; d < kDim; ++d) {
                ssk += h_key[base + d] * h_key[base + d];
                ssq += h_res[base + d] * h_res[base + d];
            }
            const float ik  = 1.0f / std::sqrt(float(ssk / kDim) + 1e-6f);
            const float iq  = 1.0f / std::sqrt(float(ssq / kDim) + 1e-6f);
            double      dot = 0.0;
            for (int d = 0; d < kDim; ++d) {
                dot += (h_key[base + d] * ik * h_nk[s * kDim + d]) * (h_res[base + d] * iq * h_nq[s * kDim + d]);
            }
            const float sc  = float(dot) / std::sqrt(float(kDim));
            const float sgn = (sc > 0.f) ? 1.f : (sc < 0.f ? -1.f : 0.f);
            const float g   = 1.0f / (1.0f + std::exp(-(sgn * std::sqrt(std::max(std::fabs(sc), 1e-6f)))));
            double      ssg = 0.0;
            for (int d = 0; d < kDim; ++d) {
                const float v   = h_val[size_t(t) * kDim + d] * g;
                gated[base + d] = v;
                ssg += v * v;
            }
            const float ig = 1.0f / std::sqrt(float(ssg / kDim) + 1e-6f);
            for (int d = 0; d < kDim; ++d) {
                normed[base + d] = gated[base + d] * ig * h_nc[s * kDim + d];
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        for (int ch = 0; ch < kHCDim; ++ch) {
            float c = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const int   src_t = t - (3 - k) * 3;
                const float x     = (src_t >= 0) ? normed[size_t(src_t) * kHCDim + ch] : 0.0f;
                c += __half2float(h_conv[size_t(ch) * 4 + k]) * x;
            }
            c = c / (1.0f + std::exp(-c));
            ref_res[size_t(t) * kHCDim + ch] += gated[size_t(t) * kHCDim + ch] + c;
        }
    }

    // GPU: run chunk 1 (7 tokens) then chunk 2 (5 tokens) to verify conv history carry across chunks!
    float *  d_key = nullptr, *d_val = nullptr, *d_res = nullptr, *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr;
    float *  d_g = nullptr, *d_n = nullptr, *d_hist = nullptr;
    __half * d_cw = nullptr;
    check_hip(hipMalloc(&d_key, h_key.size() * 4), "pk");
    check_hip(hipMemcpy(d_key, h_key.data(), h_key.size() * 4, hipMemcpyHostToDevice), "pk");
    check_hip(hipMalloc(&d_val, h_val.size() * 4), "pv");
    check_hip(hipMemcpy(d_val, h_val.data(), h_val.size() * 4, hipMemcpyHostToDevice), "pv");
    check_hip(hipMalloc(&d_res, h_res.size() * 4), "pr");
    check_hip(hipMemcpy(d_res, h_res.data(), h_res.size() * 4, hipMemcpyHostToDevice), "pr");
    check_hip(hipMalloc(&d_nk, kHCDim * 4), "nk");
    check_hip(hipMemcpy(d_nk, h_nk.data(), kHCDim * 4, hipMemcpyHostToDevice), "nk");
    check_hip(hipMalloc(&d_nq, kHCDim * 4), "nq");
    check_hip(hipMemcpy(d_nq, h_nq.data(), kHCDim * 4, hipMemcpyHostToDevice), "nq");
    check_hip(hipMalloc(&d_nc, kHCDim * 4), "nc");
    check_hip(hipMemcpy(d_nc, h_nc.data(), kHCDim * 4, hipMemcpyHostToDevice), "nc");
    check_hip(hipMalloc(&d_cw, h_conv.size() * 2), "cw");
    check_hip(hipMemcpy(d_cw, h_conv.data(), h_conv.size() * 2, hipMemcpyHostToDevice), "cw");
    check_hip(hipMalloc(&d_g, h_key.size() * 4), "pg");
    check_hip(hipMalloc(&d_n, h_key.size() * 4), "pn");
    check_hip(hipMalloc(&d_hist, size_t(9) * kHCDim * 4), "ph");
    check_hip(hipMemset(d_hist, 0, size_t(9) * kHCDim * 4), "ph0");

    // Verify eight rows and reject the last. Restore the seventh snapshot and
    // the discarded residual before replaying token 7 in the next chunk.
    constexpr size_t hist      = 9 * kHCDim;
    float *          snapshots = nullptr;
    check_hip(hipMalloc(&snapshots, 7 * hist * sizeof(float)), "PLE snapshots");
    ple_gate_norm_kernel<<<dim3(kHC, 8), 256>>>(d_key, d_val, d_res, d_nk, d_nq, d_nc, d_g, d_n, 8, 1e-6f);
    ple_dilated_conv_add_kernel<<<kHCDim / 256, 256>>>(d_n, d_g, d_cw, d_hist, snapshots, d_res, 8, true);
    check_hip(hipMemcpy(d_hist, snapshots + 6 * hist, hist * sizeof(float), hipMemcpyDeviceToDevice), "PLE rollback");
    check_hip(hipFree(snapshots), "free PLE snapshots");
    check_hip(hipMemcpy(d_res + 7 * kHCDim, h_res.data() + 7 * kHCDim, kHCDim * sizeof(float), hipMemcpyHostToDevice),
              "PLE replay input");
    // Chunk 2: tokens 7..11 (verifies dilated history carry!)
    ple_gate_norm_kernel<<<dim3(kHC, 5), 256>>>(d_key + 7 * kHCDim, d_val + 7 * kDim, d_res + 7 * kHCDim, d_nk, d_nq,
                                                d_nc, d_g + 7 * kHCDim, d_n + 7 * kHCDim, 5, 1e-6f);
    ple_dilated_conv_add_kernel<<<kHCDim / 256, 256>>>(d_n + 7 * kHCDim, d_g + 7 * kHCDim, d_cw, d_hist, nullptr,
                                                       d_res + 7 * kHCDim, 5, true);
    check_hip(hipDeviceSynchronize(), "ple sync");

    std::vector<float> got(ref_res.size());
    check_hip(hipMemcpy(got.data(), d_res, got.size() * 4, hipMemcpyDeviceToHost), "ple d2h");
    float  err = 0.0f;
    double snr = snr_db(ref_res, got, err);
    std::printf("ple_gate_dilated_conv (2-chunk carry): snr=%.2f dB max_err=%.6e\n", snr, err);
    if (snr < 100.0 || err > 1e-4f) {
        throw std::runtime_error("ple_gate_dilated_conv mismatch");
    }
    (void) hipFree(d_key);
    (void) hipFree(d_val);
    (void) hipFree(d_res);
    (void) hipFree(d_nk);
    (void) hipFree(d_nq);
    (void) hipFree(d_nc);
    (void) hipFree(d_cw);
    (void) hipFree(d_g);
    (void) hipFree(d_n);
    (void) hipFree(d_hist);
}

// Compare every loaded word before the dot product or quantization can
// mask a lane permutation. Each half-wave reads a different block.
template <int Type> __global__ void check_gate_words(const unsigned char * data, unsigned * errors) {
    const int                               lane = threadIdx.x % 16;
    const auto *                            p    = data + (threadIdx.x / 16) * m4::device::Format<Type>::bytes;
    const m4::device::KFragment<Type>       ref(p, lane);
    const m4::device::KFragment<Type, true> got(p, lane);
    bool mismatch = ref.dh != got.dh || ref.a != got.a || ref.b != got.b || ref.c != got.c;
    for (int j = 0; j < 2; ++j) {
        mismatch |= ref.q[j] != got.q[j];
        if constexpr (Type == 13) {
            mismatch |= ref.h[j] != got.h[j];
        }
    }
    if (mismatch) {
        atomicAdd(errors, 1u);
    }
}

template <int Type> void test_gate_words() {
    std::vector<unsigned char> bytes(16 * m4::device::Format<Type>::bytes + 12);
    for (int i = 0; i < int(bytes.size()); ++i) {
        bytes[i] = uint8_t(127 * (1 + det(i)));
    }
    unsigned char * data;
    unsigned *      errors;
    check_hip(hipMalloc(&data, bytes.size()), "gate words");
    check_hip(hipMemcpy(data, bytes.data(), bytes.size(), hipMemcpyHostToDevice), "gate bytes");
    check_hip(hipMalloc(&errors, sizeof(unsigned)), "gate errors");
    check_hip(hipMemset(errors, 0, sizeof(unsigned)), "clear gate errors");
    for (int offset : { 0, 4, 8, 12 }) {
        check_gate_words<Type><<<1, 256>>>(data + offset, errors);
        check_hip(hipGetLastError(), "check gate words");
    }
    unsigned count;
    check_hip(hipMemcpy(&count, errors, sizeof(count), hipMemcpyDeviceToHost), "gate result");
    check_hip(hipFree(errors), "free gate errors");
    check_hip(hipFree(data), "free gate bytes");
    if (count) {
        throw std::runtime_error("streamed gate weight word mismatch");
    }
}

// Compare each packed fanout against the independent sparse union path.
template <int Type, bool Stage, bool Adjacent = false> void test_routed_gu() {
    constexpr int              bytes  = m4::device::Format<Type>::bytes;
    constexpr int              stride = 512 * 8 * bytes;
    std::vector<unsigned char> weights(2 * stride);
    for (int i = 0; i < int(weights.size()); ++i) {
        weights[i] = uint8_t(127 * (1 + det(i)));
    }
    for (int i = 0; i < int(weights.size()); i += bytes) {
        // Vary both multipliers across adjacent rows and K pairs so a
        // reader reusing the previous row's header fails the comparison.
        const int    block    = i / bytes;
        const __half scales[] = { __float2half_rn(0.0005f * (1 + 0.25f * det(block))),
                                  __float2half_rn(0.003f * (1 + 0.25f * det(block + 1))) };
        std::memcpy(weights.data() + i, scales, sizeof(scales));
    }
    // Split one hot expert across groups, including full wide verification batches.
    constexpr int       rows = Stage || Adjacent ? 16 : 7;
    std::vector<int8_t> x(rows * kDim);
    std::vector<float>  d(x.size() / 32);
    for (int i = 0; i < int(x.size()); ++i) {
        x[i] = int8_t(127 * det(i + 31));
    }
    for (int i = 0; i < int(d.size()); ++i) {
        d[i] = 0.002f * (2 + det(i));
    }
    auto upload = [](const auto * p, size_t size) {
        std::remove_const_t<std::remove_pointer_t<decltype(p)>> * device;
        check_hip(hipMalloc(&device, size), "allocate routed");
        check_hip(hipMemcpy(device, p, size, hipMemcpyHostToDevice), "upload routed");
        return device;
    };
    auto * w = upload(weights.data(), weights.size());
    Matrix gate{ w, Type, kDim, 512, 1, stride }, up{ w + stride, Type, kDim, 512, 1, stride };
    auto * q     = upload(x.data(), x.size());
    auto * scale = upload(d.data(), d.size() * sizeof(float));
    for (int n = 1; n <= rows; ++n) {
        m4::ExpertUnion u[(rows + 3) / 4]{};
        ExpertGroups    groups{};
        groups.count = (n + 3) / 4;
        for (int t = 0; t < n; ++t) {
            const int group = t / 4, local = t % 4;
            u[group].count = 1;
            u[group].entries[0].token_mask |= 1u << local;
            u[group].entries[0].slot[local] = 7 - t % 8;
            groups.entries[group].token_mask |= 1u << local;
            groups.entries[group].slot[local] = 8 * t + 7 - t % 8;
        }
        constexpr int       slots = rows * 8;
        auto *              du    = upload(u, sizeof(u));
        auto *              dg    = upload(&groups, sizeof(groups));
        std::vector<int8_t> y(2 * slots * 512);
        std::vector<float>  s(2 * slots * 16);
        auto *              dy = upload(y.data(), y.size());
        auto *              ds = upload(s.data(), s.size() * sizeof(float));
        for (int i = 0; i < groups.count; ++i) {
            const int row = 4 * i;
            qwen4_moe_gu_silu_quant_kernel<Type, 1><<<16, 256>>>(gate, up, q + row * kDim, scale + row * 64, nullptr,
                                                                 du + i, nullptr, dy + row * 8 * 512, ds + row * 8 * 16,
                                                                 std::min(4, n - row));
        }
        qwen4_moe_gu_silu_quant_kernel<Type, 2, Stage, !Stage, Adjacent>
            <<<dim3(16, n * 8), 256>>>(gate, up, q, scale, nullptr, nullptr, dg, dy + slots * 512, ds + slots * 16, n);
        check_hip(hipMemcpy(y.data(), dy, y.size(), hipMemcpyDeviceToHost), "routed q");
        check_hip(hipMemcpy(s.data(), ds, s.size() * sizeof(float), hipMemcpyDeviceToHost), "routed scales");
        if (!std::equal(y.begin(), y.begin() + slots * 512, y.begin() + slots * 512) ||
            !std::equal(s.begin(), s.begin() + slots * 16, s.begin() + slots * 16) ||
            !std::all_of(s.begin(), s.end(), [](float v) { return std::isfinite(v); }) || s[7 * 16] == 0) {
            throw std::runtime_error("packed routed gate/up mismatch");
        }
        hipFree(dy);
        hipFree(ds);
        hipFree(du);
        hipFree(dg);
    }
    hipFree(q);
    hipFree(scale);
    hipFree(w);
}

// Compare packed down with singleton rows for the same absolute token/rank slots.
// The first four tokens give fanouts 1..4; later tokens split hot experts.
template <int Type> void test_routed_down() {
    constexpr int              bytes   = m4::device::Format<Type>::bytes;
    constexpr int              stride  = kDim * 2 * bytes;
    constexpr int              experts = 16;
    // Exercise word-only Q5_K header alignment and both Q6_K block
    // alignments. The 210-byte Q6_K stride flips alignment each block.
    constexpr int              offset  = Type == 14 ? 2 : 4;
    std::vector<unsigned char> weights(offset + experts * stride);
    for (int i = 0; i < int(weights.size()); ++i) {
        weights[i] = uint8_t(127 * (1 + det(i)));
    }
    for (int i = offset; i < int(weights.size()); i += bytes) {
        const __half scales[] = { __float2half_rn(0.0005f * (2 + det(i))), __float2half_rn(0.003f) };
        std::memcpy(weights.data() + i + (Type == 14 ? 208 : 0), scales, Type == 14 ? 2 : 4);
    }
    std::vector<int8_t> x(128 * 512);
    std::vector<float>  d(x.size() / 32);
    for (int i = 0; i < int(x.size()); ++i) {
        x[i] = int8_t(127 * det(i + 31));
    }
    for (int i = 0; i < int(d.size()); ++i) {
        d[i] = 0.002f * (2 + det(i));
    }
    auto upload = [](const auto & v) {
        typename std::decay_t<decltype(v)>::value_type * p;
        const auto                                       size = v.size() * sizeof(*p);
        check_hip(hipMalloc(&p, size), "down allocation");
        check_hip(hipMemcpy(p, v.data(), size, hipMemcpyHostToDevice), "down upload");
        return p;
    };
    auto *         w     = upload(weights);
    auto *         q     = upload(x);
    auto *         scale = upload(d);
    Matrix         down{ w + offset, Type, 512, kDim, experts, stride };
    ExpertGroups * groups;
    check_hip(hipMalloc(&groups, 2 * sizeof(ExpertGroups)), "down groups");
    std::vector<float> y(2 * 128 * kDim);
    auto *             dy = upload(y);
    for (int tokens : { 2, 3, 4, 8, 12, 16 }) {
        ExpertGroups host[2]{};
        int          counts[experts]{}, last[experts]{};
        for (int i = tokens * 8 - 1; i >= 0; --i) {
            const int id                     = (i % 8 + i / 8) % experts;
            host[0].entries[host[0].count++] = { id, 1, { i } };
            const int t                      = counts[id]++ % 4;
            if (!t) {
                last[id] = host[1].count++;
            }
            auto & e = host[1].entries[last[id]];
            e.id     = id;
            e.token_mask |= 1u << t;
            e.slot[t] = i;
        }
        check_hip(hipMemcpy(groups, host, sizeof(host), hipMemcpyHostToDevice), "down routing");
        const int size = tokens * 8 * kDim;
        check_hip(hipMemset(dy, 0xff, 2 * size * sizeof(float)), "poison down");
        const dim3 grid(kDim / kDownStripe, tokens * 8);
        grouped_projection<Type, true><<<grid, 128>>>(down, q, scale, dy, groups);
        launch_stream_down<Type>(down, q, scale, dy + size, groups + 1, tokens, nullptr);
        check_hip(hipMemcpy(y.data(), dy, 2 * size * sizeof(float), hipMemcpyDeviceToHost), "down output");
        for (int i = 0; i < size; ++i) {
            if (!std::isfinite(y[i]) || y[i] != y[size + i]) {
                throw std::runtime_error("packed routed down mismatch");
            }
        }
    }
    hipFree(dy);
    hipFree(groups);
    hipFree(scale);
    hipFree(q);
    hipFree(w);
}

void test_router() {
    float input[8 * 256]{}, weights[64];
    int   ids[64];
    for (int i = 0; i < 256; ++i) {
        input[256 + i] = i % 33 == 0 ? 100.f : -100.f;
        input[512 + i] = 4.f * det(i);
        input[768 + i] = i % 32 == 31 ? 10.f : 0.f;
    }
    // Layer 0, prose position 2: isolate experts 103 and 117 at the cutoff
    // with seven fixed winners. Include a tie and reverse the narrow gap;
    // rounding these scores to BF16 before selection would lose the reversal.
    const float cutoff[][2] = {
        { -4.71809f, -4.70761f },
        { -4.73826f, -4.73978f },
        { -4.73826f, -4.73826f },
        { -4.73978f, -4.73826f }
    };
    for (int t = 4; t < 8; ++t) {
        float * row = input + 256 * t;
        std::fill_n(row, 256, -8.f);
        std::fill_n(row, 7, -4.f);
        row[103] = cutoff[t - 4][0];
        row[117] = cutoff[t - 4][1];
    }
    float *x, *w;
    int *  y;
    check_hip(hipMalloc(&x, sizeof(input)), "router input");
    check_hip(hipMalloc(&y, 16 * 8 * sizeof(int)), "router IDs");
    check_hip(hipMalloc(&w, sizeof(weights)), "router weights");
    check_hip(hipMemcpy(x, input, sizeof(input), hipMemcpyHostToDevice), "router upload");
    qwen4_route_kernel<<<8, 32>>>(x, y, w);
    check_hip(hipMemcpy(ids, y, sizeof(ids), hipMemcpyDeviceToHost), "router IDs");
    check_hip(hipMemcpy(weights, w, sizeof(weights), hipMemcpyDeviceToHost), "router weights");
    ExpertGroups * groups;
    check_hip(hipMalloc(&groups, sizeof(ExpertGroups)), "router groups");
    for (int rows = 2; rows <= 8; ++rows) {
        ExpertGroups host;
        float        actual[64];
        int          routed[64];
        bool         seen[64]{};
        route_and_group<<<1, rows * 32>>>(x, y, w, groups);
        check_hip(hipMemcpy(&host, groups, sizeof(host), hipMemcpyDeviceToHost), "expert groups");
        check_hip(hipMemcpy(actual, w, sizeof(actual), hipMemcpyDeviceToHost), "group weights");
        check_hip(hipMemcpy(routed, y, sizeof(routed), hipMemcpyDeviceToHost), "group ids");
        if (host.count < 8 || host.count > rows * 8) {
            throw std::runtime_error("invalid expert group count");
        }
        for (int j = 0; j < host.count; ++j) {
            const auto & entry = host.entries[j];
            for (int k = 0; k < 4 && (entry.token_mask & (1u << k)); ++k) {
                const int i = entry.slot[k];
                if (i < 0 || i >= rows * 8 || seen[i] || ids[i] != entry.id) {
                    throw std::runtime_error("invalid expert slot");
                }
                seen[i] = true;
            }
        }
        for (int i = 0; i < rows * 8; ++i) {
            if (!seen[i] || ids[i] != routed[i] || weights[i] != actual[i]) {
                throw std::runtime_error("fused router mismatch");
            }
        }
    }
    for (int rows : { 8, 16 }) {
        // Expert e in [0,8) has rows-e consumers. Other IDs are singletons.
        int split_ids[128];
        for (int i = 0; i < rows * 8; ++i) {
            split_ids[i] = i / 8 + i % 8 < rows ? i % 8 : 8 + i;
        }
        check_hip(hipMemcpy(y, split_ids, rows * 8 * sizeof(int), hipMemcpyHostToDevice), "split IDs");
        group_experts<<<1, 256>>>(y, rows, groups);
        ExpertGroups split;
        check_hip(hipMemcpy(&split, groups, sizeof(split), hipMemcpyDeviceToHost), "split groups");
        if (split.count != (rows == 8 ? 40 : 56)) {
            throw std::runtime_error("wrong split group count");
        }
        for (int expert = 0; expert < 8; ++expert) {
            int j = 0;
            while (j < split.count && split.entries[j].id != expert) {
                ++j;
            }
            for (int left = rows - expert; left > 0; left -= 4, ++j) {
                if (j >= split.count || split.entries[j].id != expert ||
                    split.entries[j].token_mask != (1u << std::min(left, 4)) - 1) {
                    throw std::runtime_error("split expert groups must be adjacent and full group first");
                }
            }
        }
    }
    check_hip(hipFree(groups), "release groups");
    int   prefill_ids[64];
    float prefill_weights[64];
    prefill_fast::route_topk_batch_kernel<<<8, 32>>>(x, y, w);
    check_hip(hipMemcpy(prefill_ids, y, sizeof(ids), hipMemcpyDeviceToHost), "prefill router IDs");
    check_hip(hipMemcpy(prefill_weights, w, sizeof(weights), hipMemcpyDeviceToHost), "prefill router weights");
    for (int t = 0; t < 8; ++t) {
        float *     row = input + 256 * t;
        float       ref[8], sum = 0;
        const float mx = *std::max_element(row, row + 256);
        for (int k = 0; k < 8; ++k) {
            auto * best = std::max_element(row, row + 256);
            if (ids[t * 8 + k] != best - row || prefill_ids[t * 8 + k] != best - row) {
                throw std::runtime_error("router top-8 or tie order");
            }
            ref[k] = std::exp(*best - mx);
            sum += ref[k];
            *best = -INFINITY;
        }
        for (int k = 0; k < 8; ++k) {
            if (!(std::abs(weights[t * 8 + k] - ref[k] / sum) < 1e-6f &&
                  std::abs(prefill_weights[t * 8 + k] - ref[k] / sum) < 1e-6f)) {
                throw std::runtime_error("router weight mismatch");
            }
        }
    }
    check_hip(hipFree(x), "release logits");
    check_hip(hipFree(y), "release ids");
    check_hip(hipFree(w), "release weights");
}

void test_gdn_layout() {
    constexpr int      elements = 32 * 128 * 128;
    std::vector<float> data(elements);
    for (int i = 0; i < elements; ++i) {
        data[i] = float(i);
    }
    float * state = nullptr;
    check_hip(hipMalloc(&state, elements * sizeof(float)), "GDN state");
    check_hip(hipMemcpy(state, data.data(), elements * sizeof(float), hipMemcpyHostToDevice), "GDN upload");
    for (int pass = 0; pass < 2; ++pass) {
        transpose_gdn_state<<<dim3(4, 4, 32), dim3(32, 8)>>>(state);
        check_hip(hipMemcpy(data.data(), state, elements * sizeof(float), hipMemcpyDeviceToHost), "GDN transpose");
        for (int i = 0; i < elements; ++i) {
            const int offset   = i % (128 * 128);
            const int expected = pass ? i : i - offset + (offset % 128) * 128 + offset / 128;
            if (data[i] != float(expected)) {
                throw std::runtime_error("GDN transpose changed state");
            }
        }
    }
    check_hip(hipFree(state), "GDN release");
}

void test_qsa_prefill_scores(int base) {
    // Exercise every partial twelve-block wave, including a partial query group.
    const int           rows = 71, stride = (base + rows) / kQSARatio;
    std::vector<float>  q(rows * kIdxHeads * kIdxDim), scores(rows * stride), ref(rows * stride);
    std::vector<__half> k(stride * kIdxDim);
    for (int i = 0; i < int(q.size()); ++i) {
        q[i] = det(i);
    }
    // Force threshold ties on the last sparse row.
    std::fill(q.end() - kIdxHeads * kIdxDim, q.end(), 0.f);
    for (int i = 0; i < int(k.size()); ++i) {
        k[i] = __float2half_rn(det(i + 173));
    }
    float *  dq, *ds;
    __half * dk;
    int *    db;
    check_hip(hipMalloc(&dq, q.size() * sizeof(float)), "score Q");
    check_hip(hipMalloc(&dk, k.size() * sizeof(__half)), "score K");
    check_hip(hipMalloc(&ds, scores.size() * sizeof(float)), "scores");
    check_hip(hipMalloc(&db, sizeof(base)), "score base");
    check_hip(hipMemcpy(dq, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice), "score Q upload");
    check_hip(hipMemcpy(dk, k.data(), k.size() * sizeof(__half), hipMemcpyHostToDevice), "score K upload");
    check_hip(hipMemcpy(db, &base, sizeof(base), hipMemcpyHostToDevice), "score base upload");
    // Compare the complete selection and packed union, including the partial
    // final group. Poison unused slots identically on both paths.
    const int            groups = (rows + 15) / 16, blocks = (base + rows + kQSARatio - 1) / kQSARatio;
    const int            ids = rows * (kQSATopK + kQSARatio), slots = groups * blocks;
    std::vector<int32_t> expected(ids + rows + 2 * slots + groups), actual(expected.size());
    int32_t *            out;
    check_hip(hipMalloc(&out, expected.size() * sizeof(int32_t)), "selection scratch");
    auto select = [&](std::vector<int32_t> & result, bool fused = false) {
        const size_t bytes = result.size() * sizeof(int32_t);
        check_hip(hipMemset(out, 0xff, bytes), "poison selection");
        auto * counts = out + ids;
        auto * blks   = counts + rows;
        auto * masks  = reinterpret_cast<uint32_t *>(blks + slots);
        if (fused) {
            qsa_score_select_kernel<<<rows, 256, stride * sizeof(float)>>>(dq, dk, out, counts, base, rows);
        } else {
            qsa_select_topk_kernel<true, true><<<rows, 256>>>(ds, out, counts, base, rows, stride);
        }
        qsa_group_union_kernel<true><<<groups, 256, ((blocks + 1) / 2) * sizeof(uint32_t)>>>(
            out, counts, blks, masks, blks + 2 * slots, rows, blocks);
        check_hip(hipMemcpy(result.data(), out, bytes, hipMemcpyDeviceToHost), "score selection");
    };
    qsa_score_blocks_dev_kernel<<<dim3(64, rows), 128>>>(dq, dk, ds, db, rows, stride);
    select(expected);
    check_hip(hipMemcpy(ref.data(), ds, ref.size() * sizeof(float), hipMemcpyDeviceToHost), "decode scores");
    check_hip(hipMemset(ds, 0xff, scores.size() * sizeof(float)), "poison scores");
    qsa_score_blocks_kernel<<<dim3((stride + kScoreTile - 1) / kScoreTile, rows), 128>>>(dq, dk, ds, base, rows,
                                                                                         stride);
    select(actual);
    if (actual != expected) {
        throw std::runtime_error("QSA prefill changed selected IDs or union masks");
    }
    select(actual, true);
    check_hip(hipFree(out), "selection release");
    if (actual != expected) {
        throw std::runtime_error("QSA fused scoring changed selected IDs or union masks");
    }
    check_hip(hipMemcpy(scores.data(), ds, scores.size() * sizeof(float), hipMemcpyDeviceToHost), "prefill scores");
    for (int t = 0; t < rows; ++t) {
        const int complete = (base + t + 1) / kQSARatio;
        for (int b = 0; b < stride; ++b) {
            const int  i    = t * stride + b;
            const bool used = complete > kQSAMaxBlks && b < complete;
            if (used ? (!std::isfinite(scores[i]) || scores[i] != ref[i]) : !std::isnan(scores[i])) {
                throw std::runtime_error("QSA prefill score mismatch");
            }
        }
    }
    (void) hipFree(dq);
    (void) hipFree(dk);
    (void) hipFree(ds);
    (void) hipFree(db);
}

void test_decode_indexer() {
    struct Fixture {
        int    pos;
        float  q[8 * kIdxHeads * kIdxDim], q_norm[kIdxDim], k_norm[kIdxDim];
        __half cache[16 * kIdxDim], pooled[4 * kIdxDim];
    } input{}, ref{}, actual{}, *gpu;

    check_hip(hipMalloc(&gpu, sizeof(Fixture)), "indexer allocation");
    for (int i = 0; i < kIdxDim; i++) {
        input.q_norm[i] = det(i);
        input.k_norm[i] = det(i + 171);
    }
    for (int i = 0; i < 8 * kIdxHeads * kIdxDim; i++) {
        input.q[i] = det(i + 17);
    }
    for (int i = 0; i < 16 * kIdxDim; i++) {
        input.cache[i] = __float2half_rn(det(i + 61));
    }
    // Back up over a completed block, then replay up to two completions. Check untouched blocks.
    for (int pos : { 7, 5, 6, 4 }) {
        input.pos = pos;
        for (int rows : { 1, 4, 7, 8 }) {
            const int first = pos / kQSARatio, count = (pos + rows) / kQSARatio - first;
            check_hip(hipMemcpy(gpu, &input, sizeof(input), hipMemcpyHostToDevice), "reference inputs");
            if (count) {
                qsa_pool_norm_rope_kernel<<<count, kIdxDim>>>(gpu->cache, gpu->k_norm, gpu->pooled, first, count, 1e6f,
                                                              1e-6f);
            }
            qsa_norm_rope_q_kernel<<<dim3(kIdxHeads, rows), kIdxDim>>>(gpu->q, gpu->q_norm, pos, rows, 1e6f, 1e-6f);
            check_hip(hipMemcpy(&ref, gpu, sizeof(ref), hipMemcpyDeviceToHost), "reference indexer");
            check_hip(hipMemcpy(gpu, &input, sizeof(input), hipMemcpyHostToDevice), "decode inputs");
            qsa_prepare_indexer_dev_kernel<<<dim3(kIdxHeads + 1, rows), kIdxDim>>>(
                gpu->q, gpu->q_norm, &gpu->pos, rows, 1e6f, 1e-6f, gpu->cache, gpu->k_norm, gpu->pooled);
            check_hip(hipMemcpy(&actual, gpu, sizeof(actual), hipMemcpyDeviceToHost), "decode indexer");
            if (!std::equal(std::begin(ref.q), std::end(ref.q), actual.q) ||
                std::memcmp(ref.pooled, actual.pooled, sizeof(ref.pooled))) {
                throw std::runtime_error("decode query or pooled key mismatch");
            }
        }
    }
    check_hip(hipFree(gpu), "indexer release");
}

void test_qsa_topk_selection() {
    // 2,403 tokens -> 600 complete blocks + 3 tail tokens; verify top-512 block selection returns 512*4 + 3 = 2051 exact indices!
    const int          n_kv   = 2403;
    const int          n_blks = n_kv / 4;  // 600
    std::vector<float> h_scores(n_blks);
    for (int b = 0; b < n_blks; ++b) {
        // Unique strictly-ordered scores: blocks [88..599] are top-512!
        h_scores[b] = float(b) * 0.01f;
    }
    float *   d_sc  = nullptr;
    int32_t * d_sel = nullptr;
    int32_t * d_cnt = nullptr;
    int *     d_pos = nullptr;
    check_hip(hipMalloc(&d_pos, sizeof(int)), "qsa position");
    constexpr int long_blocks = 8343;
    constexpr int max_blocks  = 262144 / kQSARatio;
    check_hip(hipMalloc(&d_sc, max_blocks * sizeof(float)), "qsa sc");
    check_hip(hipMemcpy(d_sc, h_scores.data(), h_scores.size() * 4, hipMemcpyHostToDevice), "qsa sc h2d");
    check_hip(hipMalloc(&d_sel, size_t(kQSATopK + kQSARatio) * 4), "qsa sel");
    check_hip(hipMalloc(&d_cnt, 4), "qsa cnt");
    qsa_select_topk_kernel<<<1, 256>>>(d_sc, d_sel, d_cnt, n_kv - 1, 1, n_blks);
    check_hip(hipDeviceSynchronize(), "qsa sync");
    int32_t              cnt = 0;
    std::vector<int32_t> sel(kQSATopK + kQSARatio);
    check_hip(hipMemcpy(&cnt, d_cnt, 4, hipMemcpyDeviceToHost), "qsa cnt d2h");
    check_hip(hipMemcpy(sel.data(), d_sel, sel.size() * 4, hipMemcpyDeviceToHost), "qsa sel d2h");
    int min_tok = n_kv;
    for (int i = 0; i < cnt; ++i) {
        min_tok = std::min(min_tok, sel[i]);
    }
    std::printf("qsa_select_topk (n_kv=%d): selected=%d min_tok=%d (expected 2051, min>=352)\n", n_kv, cnt, min_tok);
    if (cnt != 2051 || min_tok < 352) {
        throw std::runtime_error("qsa_select_topk mismatch");
    }
    // A tie at the cutoff must resolve the same way across graph launches.
    std::fill(h_scores.begin(), h_scores.end(), 0.f);
    h_scores.back() = 1.f;
    check_hip(hipMemcpy(d_sc, h_scores.data(), h_scores.size() * 4, hipMemcpyHostToDevice), "tie scores");
    qsa_select_topk_kernel<<<1, 256>>>(d_sc, d_sel, d_cnt, n_kv - 1, 1, n_blks);
    check_hip(hipMemcpy(sel.data(), d_sel, sel.size() * 4, hipMemcpyDeviceToHost), "tie selection");
    for (int i = 0; i < 2051; ++i) {
        const int expected = i < 4 ? 2396 + i : (i < 2048 ? i - 4 : 2400 + i - 2048);
        if (sel[i] != expected) {
            throw std::runtime_error("unstable QSA tie or tail ordering");
        }
    }
    // Interleave winners with threshold ties spanning several CTA scans.
    for (int b = 0; b < n_blks; ++b) {
        h_scores[b] = b % 3 == 0 ? 2.f : (b % 2 ? -0.f : 0.f);
    }
    // Reuse one decode graph as the device position crosses selection tile boundaries.
    hipStream_t    stream{};
    hipGraph_t     graph{};
    hipGraphExec_t exec{};
    check_hip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "selection stream");
    check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture selection");
    qsa_select_topk_dev_kernel<<<1, kQsaSelectThreads, 0, stream>>>(d_sc, d_sel, d_cnt, d_pos, 1, max_blocks);
    check_hip(hipStreamEndCapture(stream, &graph), "finish selection capture");
    check_hip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate selection");
    for (int pattern = 0; pattern < 8; ++pattern) {
        if (pattern) {
            h_scores.resize(long_blocks);
            for (int b = 0; b < long_blocks; b++) {
                h_scores[b] = pattern == 1 ? std::fabs(det(b + 37)) : pattern == 2 ? 0.f : float((b * 59) % 997);
            }
            if (pattern == 4) {
                h_scores.assign(max_blocks, 0.f);
                h_scores.back() = 1.f;
            } else if (pattern >= 5) {
                h_scores.assign(kQsaSelectThreads * kQsaKeysPerThread + pattern - 6, -0.f);
                h_scores.back() = 1.f;
            }
        }
        const int blocks = int(h_scores.size());
        check_hip(hipMemcpy(d_sc, h_scores.data(), h_scores.size() * 4, hipMemcpyHostToDevice), "mixed scores");
        for (int tail = 0; tail < (blocks == max_blocks ? 1 : 4); ++tail) {
            const int pos = blocks * 4 + tail - 1;
            qsa_select_topk_kernel<<<1, 256>>>(d_sc, d_sel, d_cnt, pos, 1, blocks);
            check_hip(hipMemcpy(sel.data(), d_sel, sel.size() * 4, hipMemcpyDeviceToHost), "reference partition");
            std::vector<int32_t> fused(sel.size());
            check_hip(hipMemset(d_sel, 0xff, sel.size() * 4), "poison partition");
            qsa_select_topk_kernel<true, true><<<1, 256>>>(d_sc, d_sel, d_cnt, pos, 1, blocks);
            check_hip(hipMemcpy(fused.data(), d_sel, sel.size() * 4, hipMemcpyDeviceToHost), "fused partition");
            check_hip(hipMemcpy(&cnt, d_cnt, 4, hipMemcpyDeviceToHost), "partition count");
            if (cnt != kQSATopK + tail || !std::equal(sel.begin(), sel.begin() + cnt, fused.begin())) {
                throw std::runtime_error("QSA fused partition mismatch");
            }
            check_hip(hipMemcpy(d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice), "decode position");
            check_hip(hipMemset(d_sel, 0xff, sel.size() * 4), "poison decode IDs");
            check_hip(hipMemset(d_cnt, 0xff, sizeof(int)), "poison decode count");
            check_hip(hipDeviceSynchronize(), "selection inputs ready");
            check_hip(hipGraphLaunch(exec, stream), "replay decode selection");
            check_hip(hipStreamSynchronize(stream), "selection output ready");
            check_hip(hipMemcpy(fused.data(), d_sel, sel.size() * 4, hipMemcpyDeviceToHost), "decode IDs");
            check_hip(hipMemcpy(&cnt, d_cnt, 4, hipMemcpyDeviceToHost), "decode count");
            if (cnt != kQSATopK + tail || !std::equal(sel.begin(), sel.begin() + cnt, fused.begin())) {
                throw std::runtime_error("QSA decode partition mismatch");
            }
        }
    }
    check_hip(hipGraphExecDestroy(exec), "destroy selection exec");
    check_hip(hipGraphDestroy(graph), "destroy selection graph");
    check_hip(hipStreamDestroy(stream), "destroy selection stream");
    (void) hipFree(d_pos);
    (void) hipFree(d_sc);
    (void) hipFree(d_sel);
    (void) hipFree(d_cnt);
}

void test_mtp_prefill_and_snapshot() {
    constexpr int M   = 3;
    constexpr int eps = 1;
    (void) eps;
    std::vector<float> h_emb(M * kDim), h_prev(kHCDim), h_trunk(M * kHCDim), h_enorm(kDim), h_hnorm(kHCDim);
    for (size_t i = 0; i < h_emb.size(); ++i) {
        h_emb[i] = det(int(i) + 11);
    }
    for (size_t i = 0; i < h_prev.size(); ++i) {
        h_prev[i] = det(int(i) + 101);
    }
    for (size_t i = 0; i < h_trunk.size(); ++i) {
        h_trunk[i] = det(int(i) + 307);
    }
    for (int i = 0; i < kDim; ++i) {
        h_enorm[i] = 0.5f + 0.25f * det(i + 503);
    }
    for (int i = 0; i < kHCDim; ++i) {
        h_hnorm[i] = 0.5f + 0.25f * det(i + 709);
    }
    float *    d_emb = nullptr, *d_prev = nullptr, *d_trunk = nullptr, *d_en = nullptr, *d_hn = nullptr;
    uint16_t * d_out = nullptr;
    check_hip(hipMalloc(&d_emb, h_emb.size() * 4), "mtp emb");
    check_hip(hipMalloc(&d_prev, h_prev.size() * 4), "mtp prev");
    check_hip(hipMalloc(&d_trunk, h_trunk.size() * 4), "mtp trunk");
    check_hip(hipMalloc(&d_en, h_enorm.size() * 4), "mtp en");
    check_hip(hipMalloc(&d_hn, h_hnorm.size() * 4), "mtp hn");
    check_hip(hipMalloc(&d_out, size_t(M) * kHC * 4096 * sizeof(uint16_t)), "mtp out");
    check_hip(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * 4, hipMemcpyHostToDevice), "emb h2d");
    check_hip(hipMemcpy(d_prev, h_prev.data(), h_prev.size() * 4, hipMemcpyHostToDevice), "prev h2d");
    check_hip(hipMemcpy(d_trunk, h_trunk.data(), h_trunk.size() * 4, hipMemcpyHostToDevice), "trunk h2d");
    check_hip(hipMemcpy(d_en, h_enorm.data(), h_enorm.size() * 4, hipMemcpyHostToDevice), "en h2d");
    check_hip(hipMemcpy(d_hn, h_hnorm.data(), h_hnorm.size() * 4, hipMemcpyHostToDevice), "hn h2d");

    std::vector<uint16_t> got(size_t(M) * kHC * 4096);
    for (bool use_prev : { false, true }) {
        qwen4_mtp_eh_prep_prefill_kernel<<<dim3(kHC, M), 256>>>(d_emb, d_prev, d_trunk, d_en, d_hn, d_out, M, use_prev,
                                                                1.e-6f);
        check_hip(hipMemcpy(got.data(), d_out, got.size() * 2, hipMemcpyDeviceToHost), "mtp eh d2h");
        for (int m = 0; m < M; ++m) {
            const float * ep = h_emb.data() + size_t(m) * kDim;
            double        se = 0.0;
            for (int i = 0; i < kDim; ++i) {
                se += double(ep[i]) * ep[i];
            }
            const float inv_e = 1.0f / std::sqrt(float(se / kDim) + 1.e-6f);
            for (int s = 0; s < kHC; ++s) {
                const float * hp = (use_prev && m == 0) ?
                                       (h_prev.data() + size_t(s) * kDim) :
                                       (h_trunk.data() + size_t(m - (use_prev ? 1 : 0)) * kHCDim + size_t(s) * kDim);
                double        sh = 0.0;
                for (int i = 0; i < kDim; ++i) {
                    sh += double(hp[i]) * hp[i];
                }
                const float  inv_h = 1.0f / std::sqrt(float(sh / kDim) + 1.e-6f);
                const auto * row   = got.data() + (size_t(m) * kHC + s) * 4096;
                for (int i = 0; i < kDim; ++i) {
                    uint32_t eb = uint32_t(row[i]) << 16, hb = uint32_t(row[2048 + i]) << 16;
                    float    ef = 0.f, hf = 0.f;
                    std::memcpy(&ef, &eb, 4);
                    std::memcpy(&hf, &hb, 4);
                    const float ref_e = ep[i] * inv_e * h_enorm[i];
                    const float ref_h = hp[i] * inv_h * h_hnorm[size_t(s) * kDim + i];
                    if (std::fabs(ef - ref_e) > 0.03f || std::fabs(hf - ref_h) > 0.03f) {
                        throw std::runtime_error("qwen4_mtp_eh_prep_prefill mismatch");
                    }
                }
            }
        }
    }
    check_hip(hipFree(d_emb), "free emb");
    check_hip(hipFree(d_prev), "free prev");
    check_hip(hipFree(d_trunk), "free trunk");
    check_hip(hipFree(d_en), "free en");
    check_hip(hipFree(d_hn), "free hn");
    check_hip(hipFree(d_out), "free out");

    // Verify qwen4_kv_store_only_kernel matches qwen4_attn_prep_kv_kernel for both FP16 and Q8_0.
    constexpr int      T = 2, cap = 32, base = 7;
    std::vector<float> qg(T * 8192, 0.f), kr(T * 512), vr(T * 512), qn(256, 1.f), kn(256);
    for (size_t i = 0; i < kr.size(); ++i) {
        kr[i] = det(int(i) + 19);
        vr[i] = det(int(i) + 97);
    }
    for (int i = 0; i < 256; ++i) {
        kn[i] = 0.7f + 0.2f * det(i + 211);
    }
    float *d_qg = nullptr, *d_kr = nullptr, *d_vr = nullptr, *d_qn = nullptr, *d_kn = nullptr, *d_qo = nullptr,
          *d_go         = nullptr;
    int *        d_pos  = nullptr;
    void *       kc_ref = nullptr, *vc_ref = nullptr, *kc_got = nullptr, *vc_got = nullptr;
    const size_t kv_sz = size_t(2) * cap * 512;
    check_hip(hipMalloc(&d_qg, qg.size() * 4), "qg");
    check_hip(hipMalloc(&d_kr, kr.size() * 4), "kr");
    check_hip(hipMalloc(&d_vr, vr.size() * 4), "vr");
    check_hip(hipMalloc(&d_qn, qn.size() * 4), "qn");
    check_hip(hipMalloc(&d_kn, kn.size() * 4), "kn");
    check_hip(hipMalloc(&d_qo, T * 4096 * 4), "qo");
    check_hip(hipMalloc(&d_go, T * 4096 * 4), "go");
    check_hip(hipMalloc(&d_pos, sizeof(int)), "pos");
    check_hip(hipMalloc(&kc_ref, kv_sz), "kc_ref");
    check_hip(hipMalloc(&vc_ref, kv_sz), "vc_ref");
    check_hip(hipMalloc(&kc_got, kv_sz), "kc_got");
    check_hip(hipMalloc(&vc_got, kv_sz), "vc_got");
    check_hip(hipMemcpy(d_qg, qg.data(), qg.size() * 4, hipMemcpyHostToDevice), "qg h2d");
    check_hip(hipMemcpy(d_kr, kr.data(), kr.size() * 4, hipMemcpyHostToDevice), "kr h2d");
    check_hip(hipMemcpy(d_vr, vr.data(), vr.size() * 4, hipMemcpyHostToDevice), "vr h2d");
    check_hip(hipMemcpy(d_qn, qn.data(), qn.size() * 4, hipMemcpyHostToDevice), "qn h2d");
    check_hip(hipMemcpy(d_kn, kn.data(), kn.size() * 4, hipMemcpyHostToDevice), "kn h2d");
    check_hip(hipMemcpy(d_pos, &base, sizeof(int), hipMemcpyHostToDevice), "pos h2d");
    std::vector<uint8_t> h_ref(kv_sz), h_got(kv_sz);
    for (bool kv_q8 : { false, true }) {
        check_hip(hipMemset(kc_ref, 0, kv_sz), "zero kc_ref");
        check_hip(hipMemset(vc_ref, 0, kv_sz), "zero vc_ref");
        check_hip(hipMemset(kc_got, 0, kv_sz), "zero kc_got");
        check_hip(hipMemset(vc_got, 0, kv_sz), "zero vc_got");
        qwen4_attn_prep_kv_kernel<<<dim3(18, T), 256>>>(d_qg, d_kr, d_vr, d_qn, d_kn, d_qo, nullptr, kc_ref, vc_ref,
                                                        base, cap, T, kv_q8, 10000000.0f, 1.e-6f);
        if (!kv_q8) {
            auto * scaled = reinterpret_cast<_Float16 *>(d_go);
            qwen4_attn_prep_kv_kernel<<<dim3(18, T), 256>>>(d_qg, d_kr, d_vr, d_qn, d_kn, nullptr, scaled, kc_ref,
                                                            vc_ref, base, cap, T, false, 10000000.0f, 1.e-6f);
            std::vector<float>    raw(T * 4096);
            std::vector<_Float16> packed(raw.size());
            check_hip(hipMemcpy(raw.data(), d_qo, raw.size() * 4, hipMemcpyDeviceToHost), "raw Q");
            check_hip(hipMemcpy(packed.data(), scaled, packed.size() * 2, hipMemcpyDeviceToHost), "scaled Q");
            for (size_t i = 0; i < raw.size(); ++i) {
                if (!std::isfinite(raw[i]) || packed[i] != static_cast<_Float16>(raw[i] * 0.0625f)) {
                    throw std::runtime_error("scaled Q mismatch");
                }
            }
        }
        qwen4_kv_store_only_kernel<true>
            <<<dim3(2, T), 256>>>(d_kr, d_vr, d_kn, kc_got, vc_got, 0, d_pos, cap, T, kv_q8, 10000000.0f, 1.e-6f);
        check_hip(hipMemcpy(h_ref.data(), kc_ref, kv_sz, hipMemcpyDeviceToHost), "kc_ref d2h");
        check_hip(hipMemcpy(h_got.data(), kc_got, kv_sz, hipMemcpyDeviceToHost), "kc_got d2h");
        if (h_ref != h_got) {
            throw std::runtime_error("qwen4_kv_store_only K mismatch");
        }
        check_hip(hipMemcpy(h_ref.data(), vc_ref, kv_sz, hipMemcpyDeviceToHost), "vc_ref d2h");
        check_hip(hipMemcpy(h_got.data(), vc_got, kv_sz, hipMemcpyDeviceToHost), "vc_got d2h");
        if (h_ref != h_got) {
            throw std::runtime_error("qwen4_kv_store_only V mismatch");
        }
    }
    check_hip(hipFree(d_qg), "free qg");
    check_hip(hipFree(d_kr), "free kr");
    check_hip(hipFree(d_vr), "free vr");
    check_hip(hipFree(d_qn), "free qn");
    check_hip(hipFree(d_kn), "free kn");
    check_hip(hipFree(d_qo), "free qo");
    check_hip(hipFree(d_go), "free go");
    check_hip(hipFree(d_pos), "free pos");
    check_hip(hipFree(kc_ref), "free kc_ref");
    check_hip(hipFree(vc_ref), "free vc_ref");
    check_hip(hipFree(kc_got), "free kc_got");
    check_hip(hipFree(vc_got), "free vc_got");

    // Verify qwen4_restore_snapshot_kernel restores GDN, conv, and PLE slots accurately.
    float *          d_g = nullptr, *d_gb = nullptr, *d_c = nullptr, *d_cb = nullptr, *d_p = nullptr, *d_pb = nullptr;
    constexpr size_t g_sz = 32 * 128 * 128, c_sz = 8192 * 3, p_sz = 9 * kHCDim;
    check_hip(hipMalloc(&d_g, g_sz * 4), "g");
    check_hip(hipMalloc(&d_gb, 3 * g_sz * 4), "gb");
    check_hip(hipMalloc(&d_c, c_sz * 4), "c");
    check_hip(hipMalloc(&d_cb, 3 * c_sz * 4), "cb");
    check_hip(hipMalloc(&d_p, p_sz * 4), "p");
    check_hip(hipMalloc(&d_pb, 3 * p_sz * 4), "pb");
    std::vector<float> h_gb(3 * g_sz), h_cb(3 * c_sz), h_pb(3 * p_sz), h_out(g_sz);
    for (size_t i = 0; i < h_gb.size(); ++i) {
        h_gb[i] = float((i * 17) % 1024);
    }
    for (size_t i = 0; i < h_cb.size(); ++i) {
        h_cb[i] = float((i * 13) % 512);
    }
    for (size_t i = 0; i < h_pb.size(); ++i) {
        h_pb[i] = float((i * 11) % 256);
    }
    check_hip(hipMemcpy(d_gb, h_gb.data(), h_gb.size() * 4, hipMemcpyHostToDevice), "gb h2d");
    check_hip(hipMemcpy(d_cb, h_cb.data(), h_cb.size() * 4, hipMemcpyHostToDevice), "cb h2d");
    check_hip(hipMemcpy(d_pb, h_pb.data(), h_pb.size() * 4, hipMemcpyHostToDevice), "pb h2d");
    SnapshotTable tab{};
    tab.gdn[0]      = d_g;
    tab.gdn_bak[0]  = d_gb;
    tab.conv[0]     = d_c;
    tab.conv_bak[0] = d_cb;
    tab.ple         = d_p;
    tab.ple_bak     = d_pb;
    tab.n_gdn       = 1;
    qwen4_restore_snapshot_kernel<<<dim3(64, 2), 256>>>(tab, 2);
    check_hip(hipMemcpy(h_out.data(), d_g, g_sz * 4, hipMemcpyDeviceToHost), "g d2h");
    if (!std::equal(h_out.begin(), h_out.end(), h_gb.begin() + 2 * g_sz)) {
        throw std::runtime_error("restore_snapshot GDN mismatch");
    }
    h_out.resize(c_sz);
    check_hip(hipMemcpy(h_out.data(), d_c, c_sz * 4, hipMemcpyDeviceToHost), "c d2h");
    if (!std::equal(h_out.begin(), h_out.end(), h_cb.begin() + 2 * c_sz)) {
        throw std::runtime_error("restore_snapshot conv mismatch");
    }
    h_out.resize(p_sz);
    check_hip(hipMemcpy(h_out.data(), d_p, p_sz * 4, hipMemcpyDeviceToHost), "p d2h");
    if (!std::equal(h_out.begin(), h_out.end(), h_pb.begin() + 2 * p_sz)) {
        throw std::runtime_error("restore_snapshot ple mismatch");
    }
    check_hip(hipFree(d_g), "free g");
    check_hip(hipFree(d_gb), "free gb");
    check_hip(hipFree(d_c), "free c");
    check_hip(hipFree(d_cb), "free cb");
    check_hip(hipFree(d_p), "free p");
    check_hip(hipFree(d_pb), "free pb");
}

void test_gdn_512_and_qsa_splitkv() {
    // Check every possible DFlash2 rollback point against CPU FP32 recurrence.
    constexpr int      T = 8, H = 32, D = 128;
    std::vector<float> h_conv(T * 8192), h_qg(T * 12288), h_ba(T * 64), h_dt(H), h_da(H), h_nw(D);
    std::vector<float> h_state(size_t(H) * D * D);
    for (size_t i = 0; i < h_conv.size(); ++i) {
        h_conv[i] = 0.25f * det(int(i) + 3);
    }
    for (size_t i = 0; i < h_qg.size(); ++i) {
        h_qg[i] = 0.5f * det(int(i) + 17);
    }
    for (size_t i = 0; i < h_ba.size(); ++i) {
        h_ba[i] = 0.5f * det(int(i) + 29);
    }
    for (int i = 0; i < H; ++i) {
        h_dt[i] = 0.1f * det(i + 41);
        h_da[i] = -0.2f - 0.1f * std::fabs(det(i + 53));
    }
    for (int i = 0; i < D; ++i) {
        h_nw[i] = 0.8f + 0.2f * det(i + 67);
    }
    for (size_t i = 0; i < h_state.size(); ++i) {
        h_state[i] = 0.05f * det(int(i) + 83);
    }
    std::vector<float> ref_state = h_state;
    std::vector<float> ref_snap(size_t(T - 1) * H * D * D), ref_out(T * 4096);
    for (int h = 0; h < H; ++h) {
        const int kh = h & 15;
        for (int t = 0; t < T; ++t) {
            const float b    = 1.0f / (1.0f + std::exp(-h_ba[t * 64 + h]));
            const float a_in = h_ba[t * 64 + 32 + h] + h_dt[h];
            const float sp   = a_in > 20.0f ? a_in : std::log(1.0f + std::exp(a_in));
            const float g    = std::exp(sp * h_da[h]);
            float       sq_v[D];
            double      ss = 0.0;
            for (int v = 0; v < D; ++v) {
                float * sr = ref_state.data() + (size_t(h) * D + v) * D;
                float   sk = 0.0f;
                for (int k = 0; k < D; ++k) {
                    sr[k] *= g;
                    sk += sr[k] * h_conv[t * 8192 + 2048 + kh * D + k];
                }
                const float delta = b * (h_conv[t * 8192 + 4096 + h * D + v] - sk);
                float       sq    = 0.0f;
                for (int k = 0; k < D; ++k) {
                    sr[k] += delta * h_conv[t * 8192 + 2048 + kh * D + k];
                    sq += sr[k] * h_conv[t * 8192 + kh * D + k];
                }
                sq_v[v] = sq;
                ss += double(sq) * sq;
                if (t + 1 < T) {
                    std::memcpy(ref_snap.data() + ((size_t(t) * H + h) * D + v) * D, sr, D * sizeof(float));
                }
            }
            const float inv = 1.0f / std::sqrt(float(ss / D) + 1.e-6f);
            for (int v = 0; v < D; ++v) {
                const float zv                = h_qg[t * 12288 + 8192 + h * D + v];
                ref_out[t * 4096 + h * D + v] = ((sq_v[v] * inv) * h_nw[v]) * (1.0f / (1.0f + std::exp(-zv)));
            }
        }
    }
    float *  d_conv = nullptr, *d_qg = nullptr, *d_ba = nullptr, *d_dt = nullptr, *d_da = nullptr, *d_nw = nullptr;
    float *  d_st = nullptr, *d_snap = nullptr, *d_od = nullptr;
    int8_t * d_oq8 = nullptr;
    check_hip(hipMalloc(&d_conv, h_conv.size() * 4), "conv");
    check_hip(hipMalloc(&d_qg, h_qg.size() * 4), "qg");
    check_hip(hipMalloc(&d_ba, h_ba.size() * 4), "ba");
    check_hip(hipMalloc(&d_dt, h_dt.size() * 4), "dt");
    check_hip(hipMalloc(&d_da, h_da.size() * 4), "da");
    check_hip(hipMalloc(&d_nw, h_nw.size() * 4), "nw");
    check_hip(hipMalloc(&d_st, h_state.size() * 4), "st");
    check_hip(hipMalloc(&d_snap, ref_snap.size() * 4), "snap");
    check_hip(hipMalloc(&d_oq8, T * 4096), "oq8");
    check_hip(hipMalloc(&d_od, T * 128 * 4), "od");
    check_hip(hipMemcpy(d_conv, h_conv.data(), h_conv.size() * 4, hipMemcpyHostToDevice), "conv h2d");
    check_hip(hipMemcpy(d_qg, h_qg.data(), h_qg.size() * 4, hipMemcpyHostToDevice), "qg h2d");
    check_hip(hipMemcpy(d_ba, h_ba.data(), h_ba.size() * 4, hipMemcpyHostToDevice), "ba h2d");
    check_hip(hipMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, hipMemcpyHostToDevice), "dt h2d");
    check_hip(hipMemcpy(d_da, h_da.data(), h_da.size() * 4, hipMemcpyHostToDevice), "da h2d");
    check_hip(hipMemcpy(d_nw, h_nw.data(), h_nw.size() * 4, hipMemcpyHostToDevice), "nw h2d");
    check_hip(hipMemcpy(d_st, h_state.data(), h_state.size() * 4, hipMemcpyHostToDevice), "st h2d");
    qwen4_gdn_recur_sigmoid_quant_kernel<8>
        <<<32, 512>>>(d_conv, d_qg, d_ba, d_dt, d_da, d_nw, d_st, d_snap, d_oq8, d_od, T, true, 1.e-6f);
    std::vector<float>  got_st(h_state.size()), got_snap(ref_snap.size()), got_od(T * 128), got_out(T * 4096);
    std::vector<int8_t> got_oq8(T * 4096);
    check_hip(hipMemcpy(got_st.data(), d_st, got_st.size() * 4, hipMemcpyDeviceToHost), "st d2h");
    check_hip(hipMemcpy(got_snap.data(), d_snap, got_snap.size() * 4, hipMemcpyDeviceToHost), "snap d2h");
    check_hip(hipMemcpy(got_oq8.data(), d_oq8, got_oq8.size(), hipMemcpyDeviceToHost), "oq8 d2h");
    check_hip(hipMemcpy(got_od.data(), d_od, got_od.size() * 4, hipMemcpyDeviceToHost), "od d2h");
    for (int i = 0; i < T * 4096; ++i) {
        got_out[i] = float(got_oq8[i]) * got_od[i / 32];
    }
    float        me_st = 0.f, me_sn = 0.f, me_o = 0.f;
    const double snr_st = snr_db(ref_state, got_st, me_st);
    const double snr_sn = snr_db(ref_snap, got_snap, me_sn);
    const double snr_o  = snr_db(ref_out, got_out, me_o);
    std::printf("gdn_512: state SNR=%.1f dB (max=%.2e), snap SNR=%.1f dB, q8 out SNR=%.1f dB\n", snr_st, me_st, snr_sn,
                snr_o);
    if (snr_st < 100.0 || snr_sn < 100.0 || snr_o < 40.0) {
        throw std::runtime_error("gdn_512 accuracy mismatch");
    }
    check_hip(hipFree(d_conv), "free conv");
    check_hip(hipFree(d_qg), "free qg");
    check_hip(hipFree(d_ba), "free ba");
    check_hip(hipFree(d_dt), "free dt");
    check_hip(hipFree(d_da), "free da");
    check_hip(hipFree(d_nw), "free nw");
    check_hip(hipFree(d_st), "free st");
    check_hip(hipFree(d_snap), "free snap");
    check_hip(hipFree(d_oq8), "free oq8");
    check_hip(hipFree(d_od), "free od");

    // 2. Verify Split-KV QSA sparse decode matches qsa_sparse_gqa_kernel + qwen4_attn_gate_quant_kernel.
    constexpr int        cap = 2200, sel_n = 2051, splits = kQsaSplits;
    std::vector<float>   h_q(4096), h_qgate(8192), h_gate(4096);
    std::vector<__half>  h_kc(size_t(2) * cap * 256), h_vc(size_t(2) * cap * 256);
    std::vector<int32_t> h_sel(kQSATopK + kQSARatio);
    for (int h = 0; h < 16; ++h) {
        for (int d = 0; d < 256; ++d) {
            const float qv                 = det(h * 256 + d + 5);
            const float gv                 = det(h * 256 + d + 5000);
            h_q[h * 256 + d]               = qv;
            h_gate[h * 256 + d]            = gv;
            h_qgate[(2 * h) * 256 + d]     = qv;
            h_qgate[(2 * h + 1) * 256 + d] = gv;
        }
    }
    for (size_t i = 0; i < h_kc.size(); ++i) {
        h_kc[i] = __float2half_rn(0.5f * det(int(i % 4099) + 13));
        h_vc[i] = __float2half_rn(0.5f * det(int(i % 4093) + 71));
    }
    for (int i = 0; i < sel_n; ++i) {
        h_sel[i] = (i * 13) % cap;
    }
    float *  d_q = nullptr, *d_qgate = nullptr, *d_gate = nullptr, *d_ao = nullptr, *d_part = nullptr;
    float *  d_d1 = nullptr, *d_d2 = nullptr;
    int8_t * d_q8_1 = nullptr, *d_q8_2 = nullptr;
    __half * d_kc = nullptr, *d_vc = nullptr;
    int32_t *d_sel = nullptr, *d_cnt = nullptr;
    check_hip(hipMalloc(&d_q, 4096 * 4), "q");
    check_hip(hipMalloc(&d_qgate, 8192 * 4), "qgate");
    check_hip(hipMalloc(&d_gate, 4096 * 4), "gate");
    check_hip(hipMalloc(&d_ao, 4096 * 4), "ao");
    check_hip(hipMalloc(&d_part, splits * 16 * 258 * 4), "part");
    check_hip(hipMalloc(&d_q8_1, 4096), "q8_1");
    check_hip(hipMalloc(&d_d1, 128 * 4), "d1");
    check_hip(hipMalloc(&d_q8_2, 4096), "q8_2");
    check_hip(hipMalloc(&d_d2, 128 * 4), "d2");
    check_hip(hipMalloc(&d_kc, h_kc.size() * 2), "kc");
    check_hip(hipMalloc(&d_vc, h_vc.size() * 2), "vc");
    check_hip(hipMalloc(&d_sel, h_sel.size() * 4), "sel");
    check_hip(hipMalloc(&d_cnt, 4), "cnt");
    check_hip(hipMemcpy(d_q, h_q.data(), 4096 * 4, hipMemcpyHostToDevice), "q h2d");
    check_hip(hipMemcpy(d_qgate, h_qgate.data(), 8192 * 4, hipMemcpyHostToDevice), "qg h2d");
    check_hip(hipMemcpy(d_gate, h_gate.data(), 4096 * 4, hipMemcpyHostToDevice), "g h2d");
    check_hip(hipMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, hipMemcpyHostToDevice), "kc h2d");
    check_hip(hipMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, hipMemcpyHostToDevice), "vc h2d");
    check_hip(hipMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, hipMemcpyHostToDevice), "sel h2d");
    check_hip(hipMemcpy(d_cnt, &sel_n, 4, hipMemcpyHostToDevice), "cnt h2d");

    qsa_sparse_gqa_kernel<<<dim3(2, 1), 256>>>(d_q, d_kc, d_vc, d_sel, d_cnt, d_ao, cap, 1, false);
    qwen4_attn_gate_quant_kernel<<<dim3(16, 1), 256>>>(d_ao, d_gate, d_q8_1, d_d1, nullptr, 1);
    qsa_sparse_splitkv_pass1_dev<<<dim3(splits, 2, 1), 256>>>(d_q, d_kc, d_vc, d_sel, d_cnt, d_part, cap, 1, splits,
                                                              false);
    qsa_sparse_splitkv_reduce_quant<<<dim3(16, 1), 256>>>(d_part, d_qgate, d_q8_2, d_d2, 1);
    std::vector<int8_t> q1(4096), q2(4096);
    std::vector<float>  s1(128), s2(128), f1(4096), f2(4096);
    check_hip(hipMemcpy(q1.data(), d_q8_1, 4096, hipMemcpyDeviceToHost), "q1");
    check_hip(hipMemcpy(s1.data(), d_d1, 128 * 4, hipMemcpyDeviceToHost), "s1");
    check_hip(hipMemcpy(q2.data(), d_q8_2, 4096, hipMemcpyDeviceToHost), "q2");
    check_hip(hipMemcpy(s2.data(), d_d2, 128 * 4, hipMemcpyDeviceToHost), "s2");
    for (int i = 0; i < 4096; ++i) {
        f1[i] = float(q1[i]) * s1[i / 32];
        f2[i] = float(q2[i]) * s2[i / 32];
    }
    float        me_qsa = 0.f;
    const double snr_q  = snr_db(f1, f2, me_qsa);
    std::printf("qsa_splitkv: SNR=%.1f dB (max=%.2e)\n", snr_q, me_qsa);
    if (snr_q < 60.0) {
        throw std::runtime_error("qsa_splitkv mismatch");
    }
    // 3. Verify WMMA QSA sparse prefill matches scalar qsa_sparse_gqa + gate -> BF16.
    uint16_t *d_bf1 = nullptr, *d_bf2 = nullptr;
    check_hip(hipMalloc(&d_bf1, 4096 * 2), "bf1");
    check_hip(hipMalloc(&d_bf2, 4096 * 2), "bf2");
    qwen4_attn_gate_quant_kernel<<<dim3(16, 1), 256>>>(d_ao, d_gate, nullptr, nullptr, d_bf1, 1);
    qsa_sparse_gqa_wmma_prefill<false><<<dim3(2, 1), 128>>>(d_q, d_qgate, d_kc, d_vc, d_sel, d_cnt, d_bf2, cap, 1);
    std::vector<uint16_t> b1(4096), b2(4096);
    check_hip(hipMemcpy(b1.data(), d_bf1, 4096 * 2, hipMemcpyDeviceToHost), "b1");
    check_hip(hipMemcpy(b2.data(), d_bf2, 4096 * 2, hipMemcpyDeviceToHost), "b2");
    for (int i = 0; i < 4096; ++i) {
        uint32_t u1 = uint32_t(b1[i]) << 16, u2 = uint32_t(b2[i]) << 16;
        std::memcpy(&f1[i], &u1, 4);
        std::memcpy(&f2[i], &u2, 4);
    }
    float        me_wmma = 0.f;
    const double snr_w   = snr_db(f1, f2, me_wmma);
    std::printf("qsa_wmma_prefill: SNR=%.1f dB (max=%.2e)\n", snr_w, me_wmma);
    if (snr_w < 45.0) {
        throw std::runtime_error("qsa_wmma_prefill mismatch");
    }
    // 4. Verify block-grouped WMMA QSA prefill (T=19, partial group + partial causal tail blocks!).
    constexpr int        TG = 19, g_base = 2050, g_blks = (g_base + TG + 3) / 4, g_groups = (TG + 15) / 16;
    std::vector<float>   gq(TG * 4096), gqg(TG * 8192), gg(TG * 4096);
    std::vector<int32_t> gsel(TG * (kQSATopK + kQSARatio)), gcnt(TG);
    for (int t = 0; t < TG; ++t) {
        for (int h = 0; h < 16; ++h) {
            for (int d = 0; d < 256; ++d) {
                const float qv                        = det((t * 16 + h) * 256 + d + 11);
                const float gv                        = det((t * 16 + h) * 256 + d + 9001);
                gq[(t * 16 + h) * 256 + d]            = qv;
                gg[(t * 16 + h) * 256 + d]            = gv;
                gqg[t * 8192 + (2 * h) * 256 + d]     = qv;
                gqg[t * 8192 + (2 * h + 1) * 256 + d] = gv;
            }
        }
        const int pos      = g_base + t;
        const int complete = (pos + 1) / 4;
        const int tail     = (pos + 1) - complete * 4;
        int       out_n    = 0;
        const int start_b  = (t % 3) * 5;
        for (int b = 0; b < 512; ++b) {
            const int blk = (start_b + b) % complete;
            for (int j = 0; j < 4; ++j) {
                gsel[size_t(t) * (kQSATopK + kQSARatio) + out_n++] = blk * 4 + j;
            }
        }
        for (int j = 0; j < tail; ++j) {
            gsel[size_t(t) * (kQSATopK + kQSARatio) + out_n++] = complete * 4 + j;
        }
        gcnt[t] = out_n;
    }
    float *    dg_q = nullptr, *dg_qg = nullptr, *dg_g = nullptr, *dg_ao = nullptr;
    int32_t *  dg_sel = nullptr, *dg_cnt = nullptr, *dg_ub = nullptr, *dg_uc = nullptr;
    uint32_t * dg_um = nullptr;
    uint16_t * dg_b1 = nullptr, *dg_b2 = nullptr;
    check_hip(hipMalloc(&dg_q, gq.size() * 4), "gq");
    check_hip(hipMalloc(&dg_qg, gqg.size() * 4), "gqg");
    check_hip(hipMalloc(&dg_g, gg.size() * 4), "gg");
    check_hip(hipMalloc(&dg_ao, gq.size() * 4), "gao");
    check_hip(hipMalloc(&dg_sel, gsel.size() * 4), "gsel");
    check_hip(hipMalloc(&dg_cnt, gcnt.size() * 4), "gcnt");
    check_hip(hipMalloc(&dg_ub, g_groups * g_blks * 4), "gub");
    check_hip(hipMalloc(&dg_um, g_groups * g_blks * 4), "gum");
    check_hip(hipMalloc(&dg_uc, g_groups * 4), "guc");
    check_hip(hipMalloc(&dg_b1, TG * 4096 * 2), "gb1");
    check_hip(hipMalloc(&dg_b2, TG * 4096 * 2), "gb2");
    check_hip(hipMemcpy(dg_q, gq.data(), gq.size() * 4, hipMemcpyHostToDevice), "gq h2d");
    check_hip(hipMemcpy(dg_qg, gqg.data(), gqg.size() * 4, hipMemcpyHostToDevice), "gqg h2d");
    check_hip(hipMemcpy(dg_g, gg.data(), gg.size() * 4, hipMemcpyHostToDevice), "gg h2d");
    check_hip(hipMemcpy(dg_sel, gsel.data(), gsel.size() * 4, hipMemcpyHostToDevice), "gsel h2d");
    check_hip(hipMemcpy(dg_cnt, gcnt.data(), gcnt.size() * 4, hipMemcpyHostToDevice), "gcnt h2d");
    qsa_sparse_gqa_kernel<<<dim3(2, TG), 256>>>(dg_q, d_kc, d_vc, dg_sel, dg_cnt, dg_ao, cap, TG, false);
    qwen4_attn_gate_quant_kernel<<<dim3(16, TG), 256>>>(dg_ao, dg_g, nullptr, nullptr, dg_b1, TG);
    qsa_group_union_kernel<<<g_groups, 256>>>(dg_sel, dg_cnt, dg_ub, dg_um, dg_uc, TG, g_blks);
    std::vector<_Float16> scaled(gq.size());
    std::transform(gq.begin(), gq.end(), scaled.begin(), [](float v) { return static_cast<_Float16>(v * 0.0625f); });
    auto * dg_scaled = reinterpret_cast<_Float16 *>(dg_g);
    check_hip(hipMemcpy(dg_scaled, scaled.data(), scaled.size() * 2, hipMemcpyHostToDevice), "scaled Q");
    qsa_shared_kv_prefill<<<dim3(g_groups, 2), 512>>>(dg_scaled, dg_qg, d_kc, d_vc, dg_ub, dg_um, dg_uc, dg_b2, g_base,
                                                      cap, TG, g_blks);
    std::vector<uint16_t> gb1(TG * 4096), gb2(TG * 4096);
    std::vector<float>    gf1(TG * 4096), gf2(TG * 4096);
    check_hip(hipMemcpy(gb1.data(), dg_b1, gb1.size() * 2, hipMemcpyDeviceToHost), "gb1");
    check_hip(hipMemcpy(gb2.data(), dg_b2, gb2.size() * 2, hipMemcpyDeviceToHost), "gb2");
    for (size_t i = 0; i < gb1.size(); ++i) {
        uint32_t u1 = uint32_t(gb1[i]) << 16, u2 = uint32_t(gb2[i]) << 16;
        std::memcpy(&gf1[i], &u1, 4);
        std::memcpy(&gf2[i], &u2, 4);
    }
    float        me_grp = 0.f;
    const double snr_g  = snr_db(gf1, gf2, me_grp);
    std::printf("qsa_grouped_wmma_prefill (T=%d): SNR=%.1f dB (max=%.2e)\n", TG, snr_g, me_grp);
    if (snr_g < 45.0) {
        throw std::runtime_error("qsa_grouped_wmma_prefill mismatch");
    }
    enum class Pattern { Stripes, Irregular, Halves, Tied, Reversed, Boundaries };
    for (Pattern pattern : { Pattern::Stripes, Pattern::Irregular, Pattern::Halves, Pattern::Tied, Pattern::Reversed,
                             Pattern::Boundaries }) {
        // Disjoint stripes leave whole masked tiles before, between and after
        // active ones. Keep partial causal tails and an incomplete final group.
        for (int t = 0; t < TG; ++t) {
            const int end   = g_base + t + 1;
            int       n     = 0;
            // Force equal and reversed group sizes to exercise stable scheduling.
            const int limit = pattern == Pattern::Tied     ? 1024 :
                              pattern == Pattern::Reversed ? (t < 16 ? 512 : 1536) :
                                                             end;
            for (int pos = 0; pos < limit; pos++) {
                bool selected = (pos / 32 + t) % 4 == 0;
                if (pattern == Pattern::Irregular) {
                    // Vary the active lanes within each wave; keep one row dormant until the final tile.
                    selected = t % 16 == 7 ? pos >= 2048 : (pos / 4 * 13 + t * 5) % 37 < 3;
                } else if (pattern == Pattern::Halves) {
                    // Both queries of a pair use the same half of each 32-column tile.
                    // Alternate halves across pairs and across 512-position boundaries.
                    selected = (pos / 16 + t / 2 + pos / 512) % 2 == 0;
                } else if (pattern == Pattern::Tied || pattern == Pattern::Reversed) {
                    selected = true;
                } else if (pattern == Pattern::Boundaries) {
                    // Switch the active query halfway through each metadata
                    // batch and again on refill. Its partner retains its state.
                    selected = (pos / 256 + t) % 2 == 0 && pos < 1540;
                }
                if (selected || pos >= (end / 4) * 4) {
                    gsel[size_t(t) * (kQSATopK + kQSARatio) + n++] = pos;
                }
            }
            gcnt[t] = n;
        }
        check_hip(hipMemcpy(dg_sel, gsel.data(), gsel.size() * 4, hipMemcpyHostToDevice), "striped selections");
        check_hip(hipMemcpy(dg_cnt, gcnt.data(), gcnt.size() * 4, hipMemcpyHostToDevice), "striped counts");
        qsa_group_union_kernel<<<g_groups, 256>>>(dg_sel, dg_cnt, dg_ub, dg_um, dg_uc, TG, g_blks);
        qsa_sparse_grouped_wmma_prefill<false>
            <<<dim3(4, g_groups), 256>>>(dg_q, dg_qg, d_kc, d_vc, dg_ub, dg_um, dg_uc, dg_b1, g_base, cap, TG, g_blks);
        qsa_group_union_kernel<true>
            <<<g_groups, 256, ((g_blks + 1) / 2) * sizeof(uint32_t)>>>(dg_sel, dg_cnt, dg_ub, dg_um, dg_uc, TG, g_blks);
        check_hip(hipMemset(dg_b2, 0xff, gb2.size() * 2), "poison shared output");
        qsa_shared_kv_prefill<<<dim3(g_groups, 2), 512>>>(dg_scaled, dg_qg, d_kc, d_vc, dg_ub, dg_um, dg_uc, dg_b2,
                                                          g_base, cap, TG, g_blks);
        check_hip(hipMemcpy(gb1.data(), dg_b1, gb1.size() * 2, hipMemcpyDeviceToHost), "striped reference");
        check_hip(hipMemcpy(gb2.data(), dg_b2, gb2.size() * 2, hipMemcpyDeviceToHost), "striped shared");
        for (size_t i = 0; i < gb1.size(); ++i) {
            if ((gb1[i] & 0x7f80) == 0x7f80 || (gb1[i] != gb2[i] && ((gb1[i] | gb2[i]) & 0x7fff))) {
                throw std::runtime_error("shared KV changed grouped QSA reduction");
            }
        }
    }
    check_hip(hipFree(dg_q), "free gq");
    check_hip(hipFree(dg_qg), "free gqg");
    check_hip(hipFree(dg_g), "free gg");
    check_hip(hipFree(dg_ao), "free gao");
    check_hip(hipFree(dg_sel), "free gsel");
    check_hip(hipFree(dg_cnt), "free gcnt");
    check_hip(hipFree(dg_ub), "free gub");
    check_hip(hipFree(dg_um), "free gum");
    check_hip(hipFree(dg_uc), "free guc");
    check_hip(hipFree(dg_b1), "free gb1");
    check_hip(hipFree(dg_b2), "free gb2");
    check_hip(hipFree(d_bf1), "free bf1");
    check_hip(hipFree(d_bf2), "free bf2");
    check_hip(hipFree(d_q), "free q");
    check_hip(hipFree(d_qgate), "free qg");
    check_hip(hipFree(d_gate), "free g");
    check_hip(hipFree(d_ao), "free ao");
    check_hip(hipFree(d_part), "free part");
    check_hip(hipFree(d_q8_1), "free q8_1");
    check_hip(hipFree(d_d1), "free d1");
    check_hip(hipFree(d_q8_2), "free q8_2");
    check_hip(hipFree(d_d2), "free d2");
    check_hip(hipFree(d_kc), "free kc");
    check_hip(hipFree(d_vc), "free vc");
    check_hip(hipFree(d_sel), "free sel");
    check_hip(hipFree(d_cnt), "free cnt");
}

void test_ple_router_q6k() {
    // 1. Verify GPU IQ4_NL PLE dequant matches host dequant_iq4nl_row_host bit-for-bit.
    constexpr int        n_rows = 4, head_dim = 128, nblocks = head_dim / 32;
    std::vector<uint8_t> raw(size_t(n_rows) * nblocks * 18);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            uint8_t *      p  = raw.data() + (size_t(r) * nblocks + b) * 18;
            const uint16_t hb = __half_as_ushort(__float2half_rn(0.125f * (1 + (r + b) % 5)));
            std::memcpy(p, &hb, 2);
            for (int j = 0; j < 16; ++j) {
                p[2 + j] = uint8_t(((r * 7 + b * 3 + j) & 15) | (((r * 5 + b * 11 + j * 3) & 15) << 4));
            }
        }
    }
    std::vector<float> ref_f(size_t(n_rows) * head_dim), got_f(size_t(n_rows) * head_dim);
    for (int r = 0; r < n_rows; ++r) {
        dequant_iq4nl_row_host(raw.data() + size_t(r) * nblocks * 18, ref_f.data() + size_t(r) * head_dim, head_dim);
    }
    uint8_t *  d_raw = nullptr;
    float *    d_f   = nullptr;
    uint16_t * d_b   = nullptr;
    check_hip(hipMalloc(&d_raw, raw.size()), "ple raw");
    check_hip(hipMalloc(&d_f, ref_f.size() * 4), "ple f");
    check_hip(hipMalloc(&d_b, ref_f.size() * 2), "ple b");
    check_hip(hipMemcpy(d_raw, raw.data(), raw.size(), hipMemcpyHostToDevice), "ple raw h2d");
    qwen4_ple_dequant_iq4nl_kernel<<<n_rows, 32>>>(d_raw, d_f, d_b, head_dim, n_rows);
    check_hip(hipMemcpy(got_f.data(), d_f, got_f.size() * 4, hipMemcpyDeviceToHost), "ple f d2h");
    for (size_t i = 0; i < ref_f.size(); ++i) {
        if (std::fabs(ref_f[i] - got_f[i]) > 1e-6f) {
            throw std::runtime_error("qwen4_ple_dequant_iq4nl mismatch");
        }
    }
    check_hip(hipFree(d_raw), "free raw");
    check_hip(hipFree(d_f), "free f");
    check_hip(hipFree(d_b), "free b");

    // 2. Verify fused float4 router + shared_router matches CPU FP32 dot products.
    constexpr int      T = 3;
    std::vector<float> h_wr(256 * kDim), h_ws(kDim), h_x(T * kDim);
    for (size_t i = 0; i < h_wr.size(); ++i) {
        h_wr[i] = 0.25f * det(int(i) + 7);
    }
    for (int i = 0; i < kDim; ++i) {
        h_ws[i] = 0.25f * det(i + 999);
    }
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = 0.5f * det(int(i) + 31);
    }
    float *d_wr = nullptr, *d_ws = nullptr, *d_x = nullptr, *d_or = nullptr, *d_os = nullptr;
    check_hip(hipMalloc(&d_wr, h_wr.size() * 4), "wr");
    check_hip(hipMalloc(&d_ws, h_ws.size() * 4), "ws");
    check_hip(hipMalloc(&d_x, h_x.size() * 4), "x");
    check_hip(hipMalloc(&d_or, T * 256 * 4), "or");
    check_hip(hipMalloc(&d_os, T * 4), "os");
    check_hip(hipMemcpy(d_wr, h_wr.data(), h_wr.size() * 4, hipMemcpyHostToDevice), "wr h2d");
    check_hip(hipMemcpy(d_ws, h_ws.data(), h_ws.size() * 4, hipMemcpyHostToDevice), "ws h2d");
    check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice), "x h2d");
    Matrix m_r{ d_wr, 0, kDim, 256, 1, 0 };
    qwen4_router_shared_f32_kernel<4><<<dim3(257, 1), 128>>>(m_r, d_ws, d_x, d_or, d_os, T);
    std::vector<float> got_r(T * 256), got_s(T);
    check_hip(hipMemcpy(got_r.data(), d_or, got_r.size() * 4, hipMemcpyDeviceToHost), "or d2h");
    check_hip(hipMemcpy(got_s.data(), d_os, got_s.size() * 4, hipMemcpyDeviceToHost), "os d2h");
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < 256; ++r) {
            double ref = 0.0;
            for (int c = 0; c < kDim; ++c) {
                ref += double(h_wr[size_t(r) * kDim + c]) * h_x[size_t(t) * kDim + c];
            }
            if (std::fabs(float(ref) - got_r[t * 256 + r]) > 1e-4f) {
                throw std::runtime_error("qwen4_router_shared_f32 router mismatch");
            }
        }
        double ref_s = 0.0;
        for (int c = 0; c < kDim; ++c) {
            ref_s += double(h_ws[c]) * h_x[size_t(t) * kDim + c];
        }
        if (std::fabs(float(ref_s) - got_s[t]) > 1e-4f) {
            throw std::runtime_error("qwen4_router_shared_f32 shared mismatch");
        }
    }
    check_hip(hipFree(d_wr), "free wr");
    check_hip(hipFree(d_ws), "free ws");
    check_hip(hipFree(d_x), "free x");
    check_hip(hipFree(d_or), "free or");
    check_hip(hipFree(d_os), "free os");
}

void test_router_bf16_fused() {
    auto to_bf16_exact_f32 = [](float v) -> float {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u &= 0xFFFF0000u;
        float out = 0.0f;
        std::memcpy(&out, &u, 4);
        return out;
    };

    constexpr size_t   kRouterN = size_t(256) * kDim;
    constexpr size_t   kSharedN = size_t(kDim);
    std::vector<float> h_wr_f32(kRouterN), h_ws_f32(kSharedN);
    for (size_t i = 0; i < kRouterN; ++i) {
        h_wr_f32[i] = to_bf16_exact_f32(0.25f * det(int(i) + 13));
    }
    for (size_t i = 0; i < kSharedN; ++i) {
        h_ws_f32[i] = to_bf16_exact_f32(0.25f * det(int(i) + 1009));
    }
    // Keep full FP32 precision (non-zero low 16 bits) in activations x.
    std::vector<float> h_x1(kMaxARRows * kDim), h_x2(kMaxARRows * kDim);
    for (size_t i = 0; i < h_x1.size(); ++i) {
        h_x1[i] = 0.5f * det(int(i) + 37) + 1.234567e-3f * float(int(i % 17) - 8);
        h_x2[i] = -0.35f * det(int(i) + 73) + 2.345678e-3f * float(int(i % 19) - 9);
    }
    // Exercise the lowest-ID tie break in every specialization.
    std::fill_n(h_x2.begin(), kDim, 0.f);

    float *        d_wr_ref = nullptr, *d_ws_ref = nullptr;
    float *        d_wr_pack = nullptr, *d_ws_pack = nullptr;
    float *        d_x1 = nullptr, *d_x2 = nullptr;
    float *        d_or_ref = nullptr, *d_os_ref = nullptr, *d_w_ref = nullptr;
    float *        d_or_got = nullptr, *d_os_got = nullptr, *d_w_got = nullptr;
    int *          d_id_ref = nullptr, *d_id_got = nullptr;
    ExpertGroups * d_grp_got = nullptr;
    uint32_t *     d_done    = nullptr;

    check_hip(hipMalloc(&d_wr_ref, kRouterN * 4), "wr ref");
    check_hip(hipMalloc(&d_ws_ref, kSharedN * 4), "ws ref");
    check_hip(hipMalloc(&d_wr_pack, kRouterN * 4), "wr pack");
    check_hip(hipMalloc(&d_ws_pack, kSharedN * 4), "ws pack");
    check_hip(hipMalloc(&d_x1, h_x1.size() * 4), "x1");
    check_hip(hipMalloc(&d_x2, h_x2.size() * 4), "x2");
    check_hip(hipMalloc(&d_or_ref, kMaxARRows * 256 * 4), "or ref");
    check_hip(hipMalloc(&d_os_ref, kMaxARRows * 4), "os ref");
    check_hip(hipMalloc(&d_w_ref, kMaxARRows * 8 * 4), "w ref");
    check_hip(hipMalloc(&d_id_ref, kMaxARRows * 8 * 4), "id ref");
    check_hip(hipMalloc(&d_or_got, kMaxARRows * 256 * 4), "or got");
    check_hip(hipMalloc(&d_os_got, kMaxARRows * 4), "os got");
    check_hip(hipMalloc(&d_w_got, kMaxARRows * 8 * 4), "w got");
    check_hip(hipMalloc(&d_id_got, kMaxARRows * 8 * 4), "id got");
    check_hip(hipMalloc(&d_grp_got, sizeof(ExpertGroups)), "grp got");
    check_hip(hipMalloc(&d_done, sizeof(uint32_t)), "done");
    check_hip(hipMemset(d_done, 0, sizeof(uint32_t)), "zero done");

    check_hip(hipMemcpy(d_wr_ref, h_wr_f32.data(), kRouterN * 4, hipMemcpyHostToDevice), "wr ref h2d");
    check_hip(hipMemcpy(d_ws_ref, h_ws_f32.data(), kSharedN * 4, hipMemcpyHostToDevice), "ws ref h2d");
    check_hip(hipMemcpy(d_wr_pack, h_wr_f32.data(), kRouterN * 4, hipMemcpyHostToDevice), "wr pack h2d");
    check_hip(hipMemcpy(d_ws_pack, h_ws_f32.data(), kSharedN * 4, hipMemcpyHostToDevice), "ws pack h2d");
    check_hip(hipMemcpy(d_x1, h_x1.data(), h_x1.size() * 4, hipMemcpyHostToDevice), "x1 h2d");
    check_hip(hipMemcpy(d_x2, h_x2.data(), h_x2.size() * 4, hipMemcpyHostToDevice), "x2 h2d");

    // 1. Non-BF16-exact fallback checks: a single non-zero low bit in either tensor must refuse packing!
    {
        std::vector<float> bad_wr = h_wr_f32;
        uint32_t           u      = 0;
        std::memcpy(&u, &bad_wr[12345], 4);
        u |= 0x0001u;
        std::memcpy(&bad_wr[12345], &u, 4);
        Matrix mr{ d_wr_pack, 0, kDim, 256, 1, kRouterN * 4 };
        Matrix ms{ d_ws_pack, 0, kDim, 1, 1, kSharedN * 4 };
        if (qwen4_try_pack_router_bf16_inplace(mr, bad_wr.data(), ms, h_ws_f32.data())) {
            throw std::runtime_error("packed non-BF16-exact router weight");
        }
        if (mr.type != 0 || ms.type != 0) {
            throw std::runtime_error("mutated type on router fallback");
        }

        std::vector<float> bad_ws = h_ws_f32;
        std::memcpy(&u, &bad_ws[777], 4);
        u |= 0x8000u;
        std::memcpy(&bad_ws[777], &u, 4);
        if (qwen4_try_pack_router_bf16_inplace(mr, h_wr_f32.data(), ms, bad_ws.data())) {
            throw std::runtime_error("packed non-BF16-exact shared router weight");
        }
        if (mr.type != 0 || ms.type != 0) {
            throw std::runtime_error("mutated type on shared fallback");
        }

        // Verify device buffer was not modified and F32 fallback runs cleanly.
        std::vector<float> check_wr(kRouterN);
        check_hip(hipMemcpy(check_wr.data(), d_wr_pack, kRouterN * 4, hipMemcpyDeviceToHost), "fallback d2h");
        if (std::memcmp(check_wr.data(), h_wr_f32.data(), kRouterN * 4) != 0) {
            throw std::runtime_error("device weights modified during rejected pack");
        }
    }

    // 2. Pack BF16-exact router + shared router in place.
    Matrix m_r_ref{ d_wr_ref, 0, kDim, 256, 1, kRouterN * 4 };
    Matrix m_r_bf16{ d_wr_pack, 0, kDim, 256, 1, kRouterN * 4 };
    Matrix m_s_bf16{ d_ws_pack, 0, kDim, 1, 1, kSharedN * 4 };
    if (!qwen4_try_pack_router_bf16_inplace(m_r_bf16, h_wr_f32.data(), m_s_bf16, h_ws_f32.data())) {
        throw std::runtime_error("failed to pack BF16-exact router weights");
    }
    if (m_r_bf16.type != 30 || m_s_bf16.type != 30) {
        throw std::runtime_error("packed router type != BF16 (30)");
    }

    // 3. Verify 0-ULP bit-exact logits, shared gate, IDs, weights, and valid ExpertGroups for widths 1..16.
    //    Also test back-to-back launches with alternating inputs (x1 then x2) to validate atomic counter reset
    //    and cross-CU GL0/L2 coherency across consecutive layers.
    std::vector<float> ref_r(kMaxARRows * 256), got_r(kMaxARRows * 256);
    std::vector<float> ref_s(kMaxARRows), got_s(kMaxARRows);
    std::vector<float> ref_w(kMaxARRows * 8), got_w(kMaxARRows * 8);
    std::vector<int>   ref_id(kMaxARRows * 8), got_id(kMaxARRows * 8);

    struct SharedTrial {
        uint8_t gate[512 * 2176], up[512 * 2176];
        int8_t  x[8 * kDim], codes[2][8 * 512];
        float   d[8 * 64], scratch[8 * 512], scales[2][8 * 16];
        int     done[16];
    };

    SharedTrial * trial = nullptr;
    check_hip(hipMalloc(&trial, sizeof(SharedTrial)), "joint trial");
    check_hip(hipMemset(trial, 0, sizeof(SharedTrial)), "joint init");
    std::vector<uint8_t> blocks(512 * 2176);
    for (size_t i = 0; i < blocks.size(); ++i) {
        blocks[i] = i % 34 == 1 ? 0x20 : uint8_t(i * 37);
    }
    check_hip(hipMemcpy(trial->gate, blocks.data(), blocks.size(), hipMemcpyHostToDevice), "joint gate");
    std::reverse(blocks.begin(), blocks.end());
    for (size_t i = 1; i < blocks.size(); i += 34) {
        blocks[i] = 0x21;
    }
    check_hip(hipMemcpy(trial->up, blocks.data(), blocks.size(), hipMemcpyHostToDevice), "joint up");
    check_hip(hipMemcpy(trial->x, blocks.data(), sizeof(trial->x), hipMemcpyHostToDevice), "joint x");
    std::vector<float> scales(8 * 64, 0.001f);
    check_hip(hipMemcpy(trial->d, scales.data(), sizeof(trial->d), hipMemcpyHostToDevice), "joint scales");
    for (int width = 1; width <= kMaxARRows; ++width) {
        for (int pass = 0; pass < 2; ++pass) {
            const float * d_x = (pass == 0) ? d_x1 : d_x2;
            // F32 control (matching exact engine dispatch for each width)
            if (width == 1) {
                qwen4_router_shared_f32_kernel<1><<<dim3(257, 1), 128>>>(m_r_ref, d_ws_ref, d_x, d_or_ref, d_os_ref, 1);
            } else if (width > 4) {
                qwen4_router_shared_f32_kernel<16>
                    <<<dim3(257, 1), 128>>>(m_r_ref, d_ws_ref, d_x, d_or_ref, d_os_ref, width);
            } else {
                qwen4_router_shared_f32_kernel<4>
                    <<<dim3(257, 1), 128>>>(m_r_ref, d_ws_ref, d_x, d_or_ref, d_os_ref, width);
            }
            qwen4_route_kernel<<<width, 32>>>(d_or_ref, d_id_ref, d_w_ref);

            check_hip(hipMemcpy(ref_r.data(), d_or_ref, size_t(width) * 256 * 4, hipMemcpyDeviceToHost), "ref r");
            check_hip(hipMemcpy(ref_s.data(), d_os_ref, size_t(width) * 4, hipMemcpyDeviceToHost), "ref s");
            check_hip(hipMemcpy(ref_id.data(), d_id_ref, size_t(width) * 8 * 4, hipMemcpyDeviceToHost), "ref id");
            check_hip(hipMemcpy(ref_w.data(), d_w_ref, size_t(width) * 8 * 4, hipMemcpyDeviceToHost), "ref w");

            // Compare ungrouped, grouped and (where supported) joined dispatch.
            const int modes = (width <= 4 || width == 8) ? 2 : 1;
            for (int do_grp = 0; do_grp <= modes; ++do_grp) {
                if (width == 1 && do_grp == 1) {
                    continue;
                }
                check_hip(hipMemset(d_or_got, 0xFF, size_t(width) * 256 * 4), "poison r");
                check_hip(hipMemset(d_os_got, 0xFF, size_t(width) * 4), "poison s");
                check_hip(hipMemset(d_id_got, 0xFF, size_t(width) * 8 * 4), "poison id");
                check_hip(hipMemset(d_w_got, 0xFF, size_t(width) * 8 * 4), "poison w");
                if (do_grp) {
                    check_hip(hipMemset(d_grp_got, 0xFF, sizeof(ExpertGroups)), "poison grp");
                    if (do_grp == 2) {
                        Matrix g{ trial->gate, 8, kDim, 512 }, u{ trial->up, 8, kDim, 512 };
                        launch_shared_gu_silu_128cta<8>(g, u, trial->x, trial->d, trial->scratch, trial->codes[0],
                                                        trial->scales[0], trial->done, width, nullptr);
                        auto run = [&](auto w) {
                            qwen4_router_shared_q8_kernel<decltype(w)::value>
                                <<<193, 256>>>(m_r_bf16, m_s_bf16, g, u, d_x, trial->x, trial->d, d_or_got, d_os_got,
                                               d_id_got, d_w_got, d_grp_got, d_done, trial->scratch, trial->codes[1],
                                               trial->scales[1], trial->done);
                        };
                        if (width == 1) {
                            run(std::integral_constant<int, 1>{});
                        } else if (width == 8) {
                            run(std::integral_constant<int, 8>{});
                        } else if (width == 2) {
                            run(std::integral_constant<int, 2>{});
                        } else if (width == 3) {
                            run(std::integral_constant<int, 3>{});
                        } else {
                            run(std::integral_constant<int, 4>{});
                        }
                        int    counters[16];
                        int8_t codes[2][8 * 512];
                        float  ds[2][8 * 16];
                        check_hip(hipMemcpy(counters, trial->done, sizeof(counters), hipMemcpyDeviceToHost),
                                  "joint counters");
                        check_hip(hipMemcpy(codes, trial->codes, sizeof(codes), hipMemcpyDeviceToHost), "joint codes");
                        check_hip(hipMemcpy(ds, trial->scales, sizeof(ds), hipMemcpyDeviceToHost), "joint scales");
                        if (std::any_of(counters, counters + 16, [](int x) { return x != 0; }) ||
                            memcmp(codes[0], codes[1], width * 512) ||
                            memcmp(ds[0], ds[1], width * 16 * sizeof(float))) {
                            throw std::runtime_error("joint shared mismatch");
                        }
                    } else {
                        launch_qwen4_router_bf16_fused<true>(m_r_bf16, m_s_bf16, d_x, d_or_got, d_os_got, d_id_got,
                                                             d_w_got, d_grp_got, d_done, width, nullptr);
                    }
                } else {
                    launch_qwen4_router_bf16_fused<false>(m_r_bf16, m_s_bf16, d_x, d_or_got, d_os_got, d_id_got,
                                                          d_w_got, nullptr, d_done, width, nullptr);
                }
                check_hip(hipGetLastError(), "fused router launch");

                uint32_t done_val = 999u;
                check_hip(hipMemcpy(&done_val, d_done, sizeof(uint32_t), hipMemcpyDeviceToHost), "done d2h");
                if (done_val != 0u) {
                    throw std::runtime_error("fused router did not reset done counter");
                }
                check_hip(hipMemcpy(got_r.data(), d_or_got, size_t(width) * 256 * 4, hipMemcpyDeviceToHost), "got r");
                check_hip(hipMemcpy(got_s.data(), d_os_got, size_t(width) * 4, hipMemcpyDeviceToHost), "got s");
                check_hip(hipMemcpy(got_id.data(), d_id_got, size_t(width) * 8 * 4, hipMemcpyDeviceToHost), "got id");
                check_hip(hipMemcpy(got_w.data(), d_w_got, size_t(width) * 8 * 4, hipMemcpyDeviceToHost), "got w");
                if (pass == 1) {
                    for (int k = 0; k < 8; ++k) {
                        if (got_id[k] != k || got_w[k] != 0.125f) {
                            throw std::runtime_error("fused router uniform tie mismatch");
                        }
                    }
                }

                if (std::memcmp(ref_r.data(), got_r.data(), size_t(width) * 256 * 4) != 0) {
                    throw std::runtime_error("fused BF16 router logits not 0-ULP exact at width " +
                                             std::to_string(width));
                }
                if (std::memcmp(ref_s.data(), got_s.data(), size_t(width) * 4) != 0) {
                    throw std::runtime_error("fused BF16 shared gate not 0-ULP exact at width " +
                                             std::to_string(width));
                }
                if (std::memcmp(ref_id.data(), got_id.data(), size_t(width) * 8 * 4) != 0) {
                    throw std::runtime_error("fused BF16 router IDs not bit-exact at width " + std::to_string(width));
                }
                if (std::memcmp(ref_w.data(), got_w.data(), size_t(width) * 8 * 4) != 0) {
                    throw std::runtime_error("fused BF16 router weights not bit-exact at width " +
                                             std::to_string(width));
                }
                if (do_grp && width > 1) {
                    ExpertGroups host_grp{};
                    check_hip(hipMemcpy(&host_grp, d_grp_got, sizeof(host_grp), hipMemcpyDeviceToHost), "grp d2h");
                    if (host_grp.count < 8 || host_grp.count > width * 8) {
                        throw std::runtime_error("fused BF16 invalid expert group count at width " +
                                                 std::to_string(width));
                    }
                    std::vector<bool> seen(size_t(width) * 8, false);
                    for (int j = 0; j < host_grp.count; ++j) {
                        const auto & entry = host_grp.entries[j];
                        for (int k = 0; k < 4 && (entry.token_mask & (1u << k)); ++k) {
                            const int idx = entry.slot[k];
                            if (idx < 0 || idx >= width * 8 || seen[idx] || ref_id[idx] != entry.id) {
                                throw std::runtime_error("fused BF16 invalid expert group slot at width " +
                                                         std::to_string(width));
                            }
                            seen[idx] = true;
                        }
                    }
                    for (int idx = 0; idx < width * 8; ++idx) {
                        if (!seen[idx]) {
                            throw std::runtime_error("fused BF16 missing expert group slot at width " +
                                                     std::to_string(width));
                        }
                    }
                }
            }
        }
    }

    check_hip(hipFree(trial), "free joint trial");
    // 4. Verify prefill shared_router_dot_bf16_kernel matches F32 shared_router_dot_kernel bit-for-bit.
    {
        constexpr int         pf_toks = 17;
        std::vector<uint16_t> h_xb(size_t(pf_toks) * kDim);
        for (size_t i = 0; i < h_xb.size(); ++i) {
            float    v = 0.5f * det(int(i) + 55);
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            h_xb[i] = uint16_t(u >> 16);
        }
        uint16_t * d_xb = nullptr;
        float *    d_o0 = nullptr, *d_o1 = nullptr;
        check_hip(hipMalloc(&d_xb, h_xb.size() * 2), "pf xb");
        check_hip(hipMalloc(&d_o0, pf_toks * 4), "pf o0");
        check_hip(hipMalloc(&d_o1, pf_toks * 4), "pf o1");
        check_hip(hipMemcpy(d_xb, h_xb.data(), h_xb.size() * 2, hipMemcpyHostToDevice), "pf xb h2d");
        prefill_fast::shared_router_dot_kernel<<<(pf_toks + 7) / 8, 256>>>(d_ws_ref, d_xb, d_o0, pf_toks);
        prefill_fast::shared_router_dot_bf16_kernel<<<(pf_toks + 7) / 8, 256>>>(
            static_cast<const uint16_t *>(m_s_bf16.data), d_xb, d_o1, pf_toks);
        std::vector<float> o0(pf_toks), o1(pf_toks);
        check_hip(hipMemcpy(o0.data(), d_o0, pf_toks * 4, hipMemcpyDeviceToHost), "pf o0 d2h");
        check_hip(hipMemcpy(o1.data(), d_o1, pf_toks * 4, hipMemcpyDeviceToHost), "pf o1 d2h");
        if (std::memcmp(o0.data(), o1.data(), pf_toks * 4) != 0) {
            throw std::runtime_error("prefill shared_router_dot_bf16_kernel mismatch");
        }
        uint16_t * packed;
        check_hip(hipMalloc(&packed, h_xb.size() * 2), "packed shared router");
        prefill_fast::pack_activation_tiles<<<pf_toks, 256>>>(d_xb, packed, pf_toks, kDim);
        check_hip(hipMemset(d_o1, 0xff, pf_toks * 4), "poison packed shared router");
        prefill_fast::shared_router_dot_bf16_kernel<<<(pf_toks + 7) / 8, 256>>>(
            static_cast<const uint16_t *>(m_s_bf16.data), packed, d_o1, pf_toks, true);
        check_hip(hipMemcpy(o1.data(), d_o1, pf_toks * 4, hipMemcpyDeviceToHost), "packed router d2h");
        if (o0 != o1) {
            throw std::runtime_error("packed shared router mismatch");
        }
        check_hip(hipFree(packed), "free packed shared router");
        check_hip(hipFree(d_xb), "free pf xb");
        check_hip(hipFree(d_o0), "free pf o0");
        check_hip(hipFree(d_o1), "free pf o1");
    }

    // 5. Optional 40-layer DRAM microbenchmark for grid topology tuning when GUNGNIR_BENCH_ROUTER=1.
    if (std::getenv("GUNGNIR_BENCH_ROUTER")) {
        constexpr int kLayers = 40;
        float *       d_wr40  = nullptr;
        uint16_t *    d_wb40  = nullptr;
        check_hip(hipMalloc(&d_wr40, size_t(kLayers) * kRouterN * 4), "wr40");
        check_hip(hipMalloc(&d_wb40, size_t(kLayers) * kRouterN * 2), "wb40");
        for (int l = 0; l < kLayers; ++l) {
            check_hip(hipMemcpy(d_wr40 + size_t(l) * kRouterN, d_wr_ref, kRouterN * 4, hipMemcpyDeviceToDevice),
                      "cp r");
            check_hip(hipMemcpy(d_wb40 + size_t(l) * kRouterN, m_r_bf16.data, kRouterN * 2, hipMemcpyDeviceToDevice),
                      "cp b");
        }
        hipEvent_t ev0, ev1;
        check_hip(hipEventCreate(&ev0), "ev0");
        check_hip(hipEventCreate(&ev1), "ev1");
        constexpr int kWarm = 2, kPasses = 12;
        auto          time_fn = [&](auto && fn) -> double {
            for (int i = 0; i < kWarm; ++i) {
                fn();
            }
            check_hip(hipEventRecord(ev0), "rec0");
            for (int i = 0; i < kPasses; ++i) {
                fn();
            }
            check_hip(hipEventRecord(ev1), "rec1");
            check_hip(hipEventSynchronize(ev1), "sync1");
            float ms = 0.0f;
            check_hip(hipEventElapsedTime(&ms, ev0, ev1), "elap");
            return double(ms) / kPasses;
        };
        std::printf("router 40-layer DRAM bench (ms per 40-layer pass):\n");
        for (int width : { 1, 2, 3, 4, 8, 12, 16 }) {
            const double base_proj  = time_fn([&]() {
                for (int l = 0; l < kLayers; ++l) {
                    Matrix mr{ d_wr40 + size_t(l) * kRouterN, 0, kDim, 256, 1, kRouterN * 4 };
                    if (width == 1) {
                        qwen4_router_shared_f32_kernel<1>
                            <<<dim3(257, 1), 128>>>(mr, d_ws_ref, d_x1, d_or_ref, d_os_ref, 1);
                    } else if (width <= 4) {
                        qwen4_router_shared_f32_kernel<4>
                            <<<dim3(257, 1), 128>>>(mr, d_ws_ref, d_x1, d_or_ref, d_os_ref, width);
                    } else {
                        qwen4_router_shared_f32_kernel<16>
                            <<<dim3(257, 1), 128>>>(mr, d_ws_ref, d_x1, d_or_ref, d_os_ref, width);
                    }
                }
            });
            const double base_route = time_fn([&]() {
                for (int l = 0; l < kLayers; ++l) {
                    if (width == 1) {
                        qwen4_route_kernel<<<1, 32>>>(d_or_ref, d_id_ref, d_w_ref);
                    } else if (width <= 8) {
                        route_and_group<<<1, width * 32>>>(d_or_ref, d_id_ref, d_w_ref, d_grp_got);
                    } else {
                        qwen4_route_kernel<<<width, 32>>>(d_or_ref, d_id_ref, d_w_ref);
                        group_experts<<<1, 256>>>(d_id_ref, width, d_grp_got);
                    }
                }
            });
            const double base_tot   = time_fn([&]() {
                for (int l = 0; l < kLayers; ++l) {
                    Matrix mr{ d_wr40 + size_t(l) * kRouterN, 0, kDim, 256, 1, kRouterN * 4 };
                    if (width == 1) {
                        qwen4_router_shared_f32_kernel<1>
                            <<<dim3(257, 1), 128>>>(mr, d_ws_ref, d_x1, d_or_ref, d_os_ref, 1);
                        qwen4_route_kernel<<<1, 32>>>(d_or_ref, d_id_ref, d_w_ref);
                    } else if (width <= 4) {
                        qwen4_router_shared_f32_kernel<4>
                            <<<dim3(257, 1), 128>>>(mr, d_ws_ref, d_x1, d_or_ref, d_os_ref, width);
                        route_and_group<<<1, width * 32>>>(d_or_ref, d_id_ref, d_w_ref, d_grp_got);
                    } else if (width <= 8) {
                        qwen4_router_shared_f32_kernel<16>
                            <<<dim3(257, 1), 128>>>(mr, d_ws_ref, d_x1, d_or_ref, d_os_ref, width);
                        route_and_group<<<1, width * 32>>>(d_or_ref, d_id_ref, d_w_ref, d_grp_got);
                    } else {
                        qwen4_router_shared_f32_kernel<16>
                            <<<dim3(257, 1), 128>>>(mr, d_ws_ref, d_x1, d_or_ref, d_os_ref, width);
                        qwen4_route_kernel<<<width, 32>>>(d_or_ref, d_id_ref, d_w_ref);
                        group_experts<<<1, 256>>>(d_id_ref, width, d_grp_got);
                    }
                }
            });
            const double bf16_tot   = time_fn([&]() {
                for (int l = 0; l < kLayers; ++l) {
                    Matrix mb{ d_wb40 + size_t(l) * kRouterN, 30, kDim, 256, 1, kRouterN * 2 };
                    if (width == 1) {
                        launch_qwen4_router_bf16_fused<false>(mb, m_s_bf16, d_x1, d_or_got, d_os_got, d_id_got, d_w_got,
                                                                nullptr, d_done, width, nullptr);
                    } else {
                        launch_qwen4_router_bf16_fused<true>(mb, m_s_bf16, d_x1, d_or_got, d_os_got, d_id_got, d_w_got,
                                                               d_grp_got, d_done, width, nullptr);
                    }
                }
            });
            std::printf(
                "  w=%2d | F32: proj=%5.3f route=%5.3f tot=%5.3f | BF16_fused=%5.3f ms (delta=%+.3f ms, %.2fx)\n",
                width, base_proj, base_route, base_tot, bf16_tot, bf16_tot - base_tot, base_tot / bf16_tot);
        }
        check_hip(hipEventDestroy(ev0), "d0");
        check_hip(hipEventDestroy(ev1), "d1");
        check_hip(hipFree(d_wr40), "free wr40");
        check_hip(hipFree(d_wb40), "free wb40");
    }

    for (void * ptr :
         std::vector<void *>{ d_wr_ref, d_ws_ref, d_wr_pack, d_ws_pack, d_x1, d_x2, d_or_ref, d_os_ref, d_w_ref,
                              d_id_ref, d_or_got, d_os_got, d_w_got, d_id_got, d_grp_got, d_done }) {
        check_hip(hipFree(ptr), "free router bf16");
    }
}

void test_ple_q6k_tail() {
    // 3. Verify qwen4_q6k_gemv_kernel<2> matches m4::project<14> bit-for-bit.
    constexpr int        rows = 16, cols = 512, blks = cols / 256, qt = 2;
    std::vector<uint8_t> h_w6(size_t(rows) * blks * 210);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blks; ++b) {
            uint8_t * p = h_w6.data() + (size_t(r) * blks + b) * 210;
            for (int i = 0; i < 208; ++i) {
                p[i] = uint8_t((r * 131 + b * 57 + i * 19) & 0xFF);
            }
            const uint16_t hb = __half_as_ushort(__float2half_rn(0.05f * (1 + (r + b) % 4)));
            std::memcpy(p + 208, &hb, 2);
        }
    }
    std::vector<int8_t> h_xq(qt * cols);
    std::vector<float>  h_xd(qt * (cols / 32));
    for (size_t i = 0; i < h_xq.size(); ++i) {
        h_xq[i] = int8_t(int((i * 37) % 200) - 100);
    }
    for (size_t i = 0; i < h_xd.size(); ++i) {
        h_xd[i] = 0.02f * (1.0f + std::fabs(det(int(i) + 13)));
    }
    uint8_t *     d_w6 = nullptr;
    int8_t *      d_xq = nullptr;
    float *       d_xd = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
    m4::Control * d_c = nullptr;
    check_hip(hipMalloc(&d_w6, h_w6.size()), "w6");
    check_hip(hipMalloc(&d_xq, h_xq.size()), "xq");
    check_hip(hipMalloc(&d_xd, h_xd.size() * 4), "xd");
    check_hip(hipMalloc(&d_y1, qt * rows * 4), "y1");
    check_hip(hipMalloc(&d_y2, qt * rows * 4), "y2");
    check_hip(hipMalloc(&d_c, sizeof(m4::Control)), "c");
    m4::Control hc{ qt };
    check_hip(hipMemcpy(d_w6, h_w6.data(), h_w6.size(), hipMemcpyHostToDevice), "w6 h2d");
    check_hip(hipMemcpy(d_xq, h_xq.data(), h_xq.size(), hipMemcpyHostToDevice), "xq h2d");
    check_hip(hipMemcpy(d_xd, h_xd.data(), h_xd.size() * 4, hipMemcpyHostToDevice), "xd h2d");
    check_hip(hipMemcpy(d_c, &hc, sizeof(hc), hipMemcpyHostToDevice), "c h2d");
    Matrix m6{ d_w6, 14, cols, rows, 1, 0 };
    m4::project(m6, d_xq, d_xd, d_y1, d_c, nullptr, false, nullptr, nullptr);
    qwen4_q6k_gemv_kernel<qt><<<(rows + 3) / 4, 128>>>(m6, d_xq, d_xd, d_y2);
    std::vector<float> y1(qt * rows), y2(qt * rows);
    check_hip(hipMemcpy(y1.data(), d_y1, y1.size() * 4, hipMemcpyDeviceToHost), "y1");
    check_hip(hipMemcpy(y2.data(), d_y2, y2.size() * 4, hipMemcpyDeviceToHost), "y2");
    float        me6 = 0.f;
    const double s6  = snr_db(y1, y2, me6);
    std::printf("q6k_gemv: SNR=%.1f dB (max=%.2e)\n", s6, me6);
    if (me6 > 1e-4f) {
        throw std::runtime_error("qwen4_q6k_gemv mismatch");
    }
    // Reuse the workspace for a partial tail bucket. Its maximum is the last
    // vocabulary row, so the compact projection must gather a non-prefix ID.
    {
        const int prefix  = 5;
        auto      compact = m6;
        compact.rows      = prefix + 1;
        int * ids         = nullptr;
        check_hip(hipMalloc(&ids, sizeof(int)), "ids");
        std::vector<float> scores(rows);
        scores.back() = 5;
        check_hip(hipMemcpy(d_y2, scores.data(), rows * 4, hipMemcpyHostToDevice), "scores");
        qwen4_draft_ids<<<1, 256>>>(d_y2, ids, prefix, rows);
        qwen4_q6k_gemv_kernel<1, true><<<(compact.rows + 3) / 4, 128>>>(compact, d_xq, d_xd, d_y2, ids, prefix);
        check_hip(hipMemcpy(scores.data(), d_y2, compact.rows * 4, hipMemcpyDeviceToHost), "compact");
        for (int i = 0; i < compact.rows; ++i) {
            if (scores[i] != y2[i < prefix ? i : rows - 1]) {
                throw std::runtime_error("Q6 draft gather mismatch");
            }
        }
        scores[prefix] = 1e20f;
        check_hip(hipMemcpy(d_y2, scores.data(), compact.rows * 4, hipMemcpyHostToDevice), "scores");
        qwen4_argmax_stage1_kernel<<<1, 256>>>(d_y2, d_y1, reinterpret_cast<int *>(d_y1 + 1), compact.rows, ids,
                                               prefix);
        int token = 0;
        check_hip(hipMemcpy(&token, d_y1 + 1, sizeof(token), hipMemcpyDeviceToHost), "draft token");
        if (token != rows - 1) {
            throw std::runtime_error("Q6 draft token remap mismatch");
        }
        check_hip(hipFree(ids), "free ids");
    }
    // 4. Verify qwen4_q6k_wmma_kernel (T=13, rows=37, cols=2048) matches qwen4_q6k_gemv_kernel<1>.
    {
        constexpr int        wrows = 37, wcols = 2048, wblks = wcols / 256, wt = 13;
        std::vector<uint8_t> hw(size_t(wrows) * wblks * 210);
        for (int r = 0; r < wrows; ++r) {
            for (int b = 0; b < wblks; ++b) {
                uint8_t * p = hw.data() + (size_t(r) * wblks + b) * 210;
                for (int i = 0; i < 208; ++i) {
                    p[i] = uint8_t((r * 131 + b * 57 + i * 19) & 0xFF);
                }
                const uint16_t hb = __half_as_ushort(__float2half_rn(0.05f * (1 + (r + b) % 4)));
                std::memcpy(p + 208, &hb, 2);
            }
        }
        std::vector<int8_t> hxq(wt * wcols);
        std::vector<float>  hxd(wt * (wcols / 32));
        for (size_t i = 0; i < hxq.size(); ++i) {
            hxq[i] = int8_t(int((i * 37) % 200) - 100);
        }
        for (size_t i = 0; i < hxd.size(); ++i) {
            hxd[i] = 0.02f * (1.0f + std::fabs(det(int(i) + 17)));
        }
        uint8_t * dw  = nullptr;
        int8_t *  dxq = nullptr;
        float *   dxd = nullptr, *dy_ref = nullptr, *dy_wmma = nullptr;
        check_hip(hipMalloc(&dw, hw.size()), "w6w");
        check_hip(hipMalloc(&dxq, hxq.size()), "xqw");
        check_hip(hipMalloc(&dxd, hxd.size() * 4), "xdw");
        check_hip(hipMalloc(&dy_ref, wt * wrows * 4), "yrw");
        check_hip(hipMalloc(&dy_wmma, wt * wrows * 4), "yww");
        check_hip(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice), "w6w h2d");
        check_hip(hipMemcpy(dxq, hxq.data(), hxq.size(), hipMemcpyHostToDevice), "xqw h2d");
        check_hip(hipMemcpy(dxd, hxd.data(), hxd.size() * 4, hipMemcpyHostToDevice), "xdw h2d");
        Matrix mw{ dw, 14, wcols, wrows, 1, 0 };
        for (int t = 0; t < wt; ++t) {
            qwen4_q6k_gemv_kernel<1><<<(wrows + 3) / 4, 128>>>(
                mw, dxq + size_t(t) * wcols, dxd + size_t(t) * (wcols / 32), dy_ref + size_t(t) * wrows);
        }
        dispatch_q6k_wmma(mw, dxq, dxd, dy_wmma, wt, nullptr);
        std::vector<float> yref(wt * wrows), ywmma(wt * wrows);
        check_hip(hipMemcpy(yref.data(), dy_ref, yref.size() * 4, hipMemcpyDeviceToHost), "yrw d2h");
        check_hip(hipMemcpy(ywmma.data(), dy_wmma, ywmma.size() * 4, hipMemcpyDeviceToHost), "yww d2h");
        float        mew = 0.f;
        const double sw  = snr_db(yref, ywmma, mew);
        std::printf("q6k_wmma: SNR=%.1f dB (max=%.2e)\n", sw, mew);
        if (sw < 110.0) {
            throw std::runtime_error("qwen4_q6k_wmma mismatch");
        }
        // Shared weights must give exactly the same scores as independent
        // queries, including the final partial workgroup.
        auto verify = [&](auto count) {
            constexpr int T = decltype(count)::value;
            qwen4_q6k_gemv_kernel<T><<<(wrows + 3) / 4, 128>>>(mw, dxq, dxd, dy_wmma);
            check_hip(hipMemcpy(ywmma.data(), dy_wmma, T * wrows * sizeof(float), hipMemcpyDeviceToHost), "shared Q6");
            for (int i = 0; i < T * wrows; ++i) {
                if (!std::isfinite(ywmma[i]) || ywmma[i] != yref[i]) {
                    throw std::runtime_error("shared Q6 score mismatch");
                }
            }
        };
        verify(std::integral_constant<int, 2>{});
        verify(std::integral_constant<int, 3>{});
        verify(std::integral_constant<int, 4>{});
        check_hip(hipFree(dw), "free w6w");
        check_hip(hipFree(dxq), "free xqw");
        check_hip(hipFree(dxd), "free xdw");
        check_hip(hipFree(dy_ref), "free yrw");
        check_hip(hipFree(dy_wmma), "free yww");
    }
    // Distinct winners per row with tied maxima across reduction partitions.
    {
        constexpr int      n = 773, parts = 3;
        std::vector<float> scores(kMaxARRows * n, -3.f);
        for (int t = 0; t < kMaxARRows; ++t) {
            scores[t * n + 511 - t] = scores[t * n + 769] = -1.f;
        }
        float *logits = nullptr, *values = nullptr;
        int *  ids = nullptr, *out = nullptr;
        check_hip(hipMalloc(&logits, scores.size() * sizeof(float)), "logits");
        check_hip(hipMalloc(&values, kMaxARRows * parts * sizeof(float)), "partial values");
        check_hip(hipMalloc(&ids, kMaxARRows * parts * sizeof(int)), "partial ids");
        check_hip(hipMalloc(&out, kMaxARRows * sizeof(int)), "winners");
        check_hip(hipMemcpy(logits, scores.data(), scores.size() * sizeof(float), hipMemcpyHostToDevice), "logits");
        qwen4_argmax_stage1_kernel<<<dim3(parts, kMaxARRows), 256>>>(logits, values, ids, n);
        qwen4_argmax_stage2_kernel<<<kMaxARRows, 256>>>(values, ids, out, parts);
        int winners[kMaxARRows];
        check_hip(hipMemcpy(winners, out, sizeof(winners), hipMemcpyDeviceToHost), "winners");
        for (int t = 0; t < kMaxARRows; ++t) {
            if (winners[t] != 511 - t) {
                throw std::runtime_error("multi-row argmax tie mismatch");
            }
        }
        check_hip(hipFree(logits), "free logits");
        check_hip(hipFree(values), "free partial values");
        check_hip(hipFree(ids), "free partial ids");
        check_hip(hipFree(out), "free winners");
    }
    // 5. Verify shared_gu_silu_t1<8> matches shared_gu_silu_quant<8>.
    {
        std::vector<uint8_t> hwg(size_t(512) * 64 * 34), hwu(size_t(512) * 64 * 34);
        for (int r = 0; r < 512; ++r) {
            for (int g = 0; g < 64; ++g) {
                uint8_t * pg = hwg.data() + (size_t(r) * 64 + g) * 34;
                uint8_t * pu = hwu.data() + (size_t(r) * 64 + g) * 34;
                uint16_t  h1 = __half_as_ushort(__float2half_rn(0.01f * (1 + (r + g) % 4)));
                uint16_t  h2 = __half_as_ushort(__float2half_rn(0.01f * (1 + (r + 2 * g) % 4)));
                std::memcpy(pg, &h1, 2);
                std::memcpy(pu, &h2, 2);
                for (int b = 2; b < 34; ++b) {
                    pg[b] = uint8_t((r * 17 + g * 31 + b * 7) & 0xFF);
                    pu[b] = uint8_t((r * 23 + g * 13 + b * 11) & 0xFF);
                }
            }
        }
        std::vector<int8_t> hxq(kDim);
        std::vector<float>  hxd(64);
        for (int i = 0; i < kDim; ++i) {
            hxq[i] = int8_t((i * 41) % 200 - 100);
        }
        for (int i = 0; i < 64; ++i) {
            hxd[i] = 0.02f * (1 + i % 5);
        }
        uint8_t *dwg = nullptr, *dwu = nullptr;
        int8_t * dxq = nullptr, *doq1 = nullptr;
        float *  dxd = nullptr, *dod1 = nullptr, *dout2 = nullptr;
        check_hip(hipMalloc(&dwg, hwg.size()), "sg");
        check_hip(hipMalloc(&dwu, hwu.size()), "su");
        check_hip(hipMalloc(&dxq, hxq.size()), "sxq");
        check_hip(hipMalloc(&dxd, hxd.size() * 4), "sxd");
        check_hip(hipMalloc(&doq1, 512), "soq1");
        check_hip(hipMalloc(&dod1, 16 * 4), "sod1");
        check_hip(hipMalloc(&dout2, 512 * 4), "sout2");
        check_hip(hipMemcpy(dwg, hwg.data(), hwg.size(), hipMemcpyHostToDevice), "sg h2d");
        check_hip(hipMemcpy(dwu, hwu.data(), hwu.size(), hipMemcpyHostToDevice), "su h2d");
        check_hip(hipMemcpy(dxq, hxq.data(), hxq.size(), hipMemcpyHostToDevice), "sxq h2d");
        check_hip(hipMemcpy(dxd, hxd.data(), hxd.size() * 4, hipMemcpyHostToDevice), "sxd h2d");
        Matrix mg{ dwg, 8, kDim, 512, 1, 0 }, mu{ dwu, 8, kDim, 512, 1, 0 };
        qwen4_shared_gu_silu_quant_kernel<8><<<dim3(16, 1), 256>>>(mg, mu, dxq, dxd, doq1, dod1, 1);
        qwen4_shared_gu_silu_t1_kernel<8><<<128, 128>>>(mg, mu, dxq, dxd, dout2);
        std::vector<int8_t> oq1(512);
        std::vector<float>  od1(16), out2(512), rec1(512);
        check_hip(hipMemcpy(oq1.data(), doq1, 512, hipMemcpyDeviceToHost), "oq1");
        check_hip(hipMemcpy(od1.data(), dod1, 16 * 4, hipMemcpyDeviceToHost), "od1");
        check_hip(hipMemcpy(out2.data(), dout2, 512 * 4, hipMemcpyDeviceToHost), "out2");
        for (int i = 0; i < 512; ++i) {
            rec1[i] = float(oq1[i]) * od1[i / 32];
        }
        float        mes = 0.f;
        const double ss  = snr_db(out2, rec1, mes);
        std::printf("shared_gu_t1 vs q8: SNR=%.1f dB (max=%.2e)\n", ss, mes);
        if (ss < 35.0) {
            throw std::runtime_error("shared_gu_silu_t1 mismatch");
        }
        check_hip(hipFree(dwg), "f");
        check_hip(hipFree(dwu), "f");
        check_hip(hipFree(dxq), "f");
        check_hip(hipFree(dxd), "f");
        check_hip(hipFree(doq1), "f");
        check_hip(hipFree(dod1), "f");
        check_hip(hipFree(dout2), "f");
    }
    check_hip(hipFree(d_w6), "free w6");
    check_hip(hipFree(d_xq), "free xq");
    check_hip(hipFree(d_xd), "free xd");
    check_hip(hipFree(d_y1), "free y1");
    check_hip(hipFree(d_y2), "free y2");
    check_hip(hipFree(d_c), "free c");
}

// Exercise a full tile and a tail. Compare against the unfused WMMA path.
void test_gated_prefill() {
    constexpr int        rows = 133;
    std::vector<uint8_t> weights(kHCDim * kHCDownRows / 32 * 34);
    for (size_t i = 0; i < weights.size(); i += 34) {
        const uint16_t scale = __half_as_ushort(__float2half_rn(0.001f));
        std::memcpy(weights.data() + i, &scale, 2);
        for (int j = 2; j < 34; ++j) {
            weights[i + j] = uint8_t(int8_t(det(i + j) * 120));
        }
    }
    std::vector<uint16_t> input(rows * kHCDim);
    for (int i = 0; i < rows * kHCDim; ++i) {
        input[i] = uint16_t(__builtin_bit_cast(uint32_t, det(i)) >> 16);
    }
    uint8_t * w;
    uint16_t *x, *ref, *got;
    float *   tmp;
    check_hip(hipMalloc(&w, weights.size()), "weights");
    check_hip(hipMalloc(&x, input.size() * 2), "inputs");
    check_hip(hipMalloc(&ref, rows * kDim * 2), "reference");
    check_hip(hipMalloc(&got, rows * kDim * 2), "fused");
    check_hip(hipMalloc(&tmp, rows * kHCDim * 4), "gates");
    check_hip(hipMemcpy(w, weights.data(), weights.size(), hipMemcpyHostToDevice), "weights");
    check_hip(hipMemcpy(x, input.data(), input.size() * 2, hipMemcpyHostToDevice), "inputs");
    auto compare = [&](int cols) {
        std::vector<uint16_t> a(rows * cols), b(rows * cols);
        check_hip(hipMemcpy(a.data(), ref, a.size() * 2, hipMemcpyDeviceToHost), "reference");
        check_hip(hipMemcpy(b.data(), got, b.size() * 2, hipMemcpyDeviceToHost), "fused");
        for (size_t i = 0; i < a.size(); ++i) {
            if ((b[i] & 0x7f80) == 0x7f80 || (a[i] != b[i] && ((a[i] | b[i]) & 0x7fff))) {
                throw std::runtime_error("gated prefill mismatch");
            }
        }
    };
    auto check_narrow = [&](auto type, auto k) {
        constexpr int Type = decltype(type)::value, K = decltype(k)::value;
        Matrix        projection{ w, Type, K, kHCDownRows };
        for (int t : { 1, 16, 17, 53, 64, 65, 97, 128 }) {
            const int n = t * kHCDownRows;
            check_hip(hipMemset(tmp, 0xff, 2 * n * sizeof(float)), "poison projections");
            prefill_fast::dense_bf16_wmma_64x64<Type, 0>
                <<<dim3((kHCDownRows + 63) / 64, (t + 63) / 64), 128>>>(projection, x, tmp, nullptr, t);
            narrow_quant<Type, K><<<dim3((kHCDownRows + 15) / 16, (t + 15) / 16), 32>>>(projection, x, tmp + n, t);
            std::vector<float> both(2 * n);
            check_hip(hipMemcpy(both.data(), tmp, both.size() * sizeof(float), hipMemcpyDeviceToHost), "narrow quant");
            for (int i = 0; i < n; ++i) {
                if (!std::isfinite(both[i]) || both[i] != both[i + n]) {
                    throw std::runtime_error("narrow quantized prefill mismatch");
                }
            }
        }
    };
    constexpr std::integral_constant<int, 13> q5{};
    constexpr std::integral_constant<int, 8>  q8{};
    auto                                      q5_weights = weights;
    for (size_t i = 0; i + 176 <= q5_weights.size(); i += 176) {
        const __half scales[] = { __float2half_rn(.00003f * (2 + det(i))), __float2half_rn(.0003f * (2 + det(i + 9))) };
        std::memcpy(q5_weights.data() + i, scales, sizeof(scales));
    }
    check_hip(hipMemcpy(w, q5_weights.data(), weights.size(), hipMemcpyHostToDevice), "Q5 weights");
    check_narrow(q5, std::integral_constant<int, 2048>{});
    check_narrow(q5, std::integral_constant<int, 4096>{});
    check_narrow(q5, std::integral_constant<int, 8192>{});
    // A BF16 router consumes 256 complete output channels. Use different
    // offsets in the input fixture for activation and weight fragments.
    check_hip(hipMemcpy(w, input.data() + kDim, 256 * kDim * sizeof(uint16_t), hipMemcpyHostToDevice),
              "router weights");
    Matrix router_weights{ w, 30, kDim, 256 };
    for (int t : { 5, 16, 17, 53, 64, 65, 97, 128 }) {
        const int n = t * 256;
        check_hip(hipMemset(tmp, 0xff, 2 * n * sizeof(float)), "poison router");
        prefill_fast::dense_bf16_wmma_128x128<30, 0><<<dim3(2, 1), 256>>>(router_weights, x, tmp, nullptr, t);
        narrow_router<<<dim3(16, (t + 15) / 16), 32>>>(router_weights, x, tmp + n, t);
        std::vector<float> both(2 * n);
        check_hip(hipMemcpy(both.data(), tmp, both.size() * sizeof(float), hipMemcpyDeviceToHost), "narrow router");
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(both[i]) || both[i] != both[i + n]) {
                throw std::runtime_error("narrow BF16 router mismatch");
            }
        }
    }
    check_hip(hipMemcpy(w, weights.data(), weights.size(), hipMemcpyHostToDevice), "restore Q8 weights");
    check_narrow(q8, std::integral_constant<int, 2048>{});
    check_narrow(q8, std::integral_constant<int, 4096>{});
    check_narrow(q8, std::integral_constant<int, 8192>{});
    Matrix hc{ w, 8, kHCLowRank, kHCDim, 1, 0 };
    for (int t : { 48, 53, 64 }) {
        check_hip(hipMemset(ref, 0, rows * kDim * 2), "clear reference");
        check_hip(hipMemset(got, 0, rows * kDim * 2), "clear trial");
        check_hip(hipMemset(got, 0xff, t * kDim * 2), "poison trial");
        prefill_fast::dense_bf16_wmma_64x64<8, 0><<<dim3(128, 1), 128>>>(hc, x, tmp, nullptr, t);
        hc_pre_gated_bf16_kernel<<<dim3(2, t), 256>>>(x, tmp, ref, t);
        hc_short_prefill<<<128, 128>>>(hc, x, x, got, t);
        compare(kDim);
    }
    prefill_fast::dense_bf16_wmma_128x128<8, 0><<<dim3(64, 2), 256>>>(hc, x, tmp, nullptr, rows);
    hc_pre_gated_bf16_kernel<<<dim3(2, rows), 256>>>(x, tmp, ref, rows);
    gated_prefill<8, true><<<dim3(64, 2), 256>>>(hc, {}, x, x, got, rows);
    compare(kDim);
    Matrix                down{ w, 8, kHCDim, kHCDownRows, 1, 0 };
    // Compare the fixed verification widths to the original reduction
    // using signed Q8 input bytes and a different scale for each group.
    auto                  check_down = [&](auto width) {
        constexpr int      T      = decltype(width)::value;
        constexpr int      n      = T * kHCDownRows;
        auto *             codes  = reinterpret_cast<int8_t *>(x);
        auto *             scales = tmp + 2 * n;
        std::vector<float> v(2 * n);
        for (int i = 0; i < T * (kHCDim / 32); ++i) {
            v[i] = 0.01f * std::fabs(det(i));
        }
        check_hip(hipMemcpy(scales, v.data(), T * (kHCDim / 32) * 4, hipMemcpyHostToDevice), "down scales");
        check_hip(hipMemset(tmp, 0xff, 2 * n * 4), "poison down");
        hc_down_splitk_kernel<8, (T <= 4 ? 4 : 16)><<<kHCDownRows, 128>>>(down, codes, scales, tmp, T);
        if constexpr (T == 8 || T == 12 || T == 16) {
            constexpr int groups = T == 16 ? 2 : 1;
            hc_down_folded_kernel<T><<<dim3(kHCDownRows / groups, groups), 128>>>(down, codes, scales, tmp + n);
        } else if constexpr (T >= 13) {
            hc_down_splitk_kernel<8, 8, true, true><<<dim3(kHCDownRows, 2), 128>>>(down, codes, scales, tmp + n, T);
        } else {
            hc_down_splitk_kernel<8, T, true><<<kHCDownRows, 128>>>(down, codes, scales, tmp + n, T);
        }
        check_hip(hipMemcpy(v.data(), tmp, 2 * n * 4, hipMemcpyDeviceToHost), "down reduction");
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(v[i]) || v[i] != v[n + i]) {
                throw std::runtime_error("HC fixed reduction mismatch");
            }
        }
    };
    check_down(std::integral_constant<int, 1>{});
    check_down(std::integral_constant<int, 2>{});
    check_down(std::integral_constant<int, 3>{});
    check_down(std::integral_constant<int, 4>{});
    check_down(std::integral_constant<int, 5>{});
    check_down(std::integral_constant<int, 6>{});
    check_down(std::integral_constant<int, 7>{});
    check_down(std::integral_constant<int, 8>{});
    check_down(std::integral_constant<int, 9>{});
    check_down(std::integral_constant<int, 10>{});
    check_down(std::integral_constant<int, 11>{});
    check_down(std::integral_constant<int, 12>{});
    check_down(std::integral_constant<int, 13>{});
    check_down(std::integral_constant<int, 14>{});
    check_down(std::integral_constant<int, 15>{});
    check_down(std::integral_constant<int, 16>{});
    std::vector<uint16_t> packed(input.size());
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < kHCDim; ++c) {
            packed[(c / 32 * rows + t) * 32 + c % 32] = input[t * kHCDim + c];
        }
    }
    uint16_t * xp;
    check_hip(hipMalloc(&xp, packed.size() * 2), "packed");
    check_hip(hipMemcpy(xp, packed.data(), packed.size() * 2, hipMemcpyHostToDevice), "packed");
    gated_prefill<8, true, true><<<dim3(64, 2), 256>>>(hc, {}, x, xp, got, rows);
    compare(kDim);
    auto check_mix = [&](int t) {
        gated_prefill<8, true, true><<<dim3(64, (t + 127) / 128), 256>>>(hc, {}, x, xp, got, t);
        check_hip(hipMemset(ref, 0, rows * kDim * 2), "clear packed mix");
        prefill_fast::pack_activation_tiles<<<t, 256>>>(got, ref, t, kDim);
        check_hip(hipMemset(got, 0, rows * kDim * 2), "clear direct mix");
        if (t == 128) {
            gated_prefill<8, true, true, true, true><<<dim3(64, 1), 256>>>(hc, {}, x, xp, got, t);
        } else {
            gated_prefill<8, true, true, false, true><<<dim3(64, 2), 256>>>(hc, {}, x, xp, got, t);
        }
        compare(kDim);
    };
    check_mix(rows);
    check_mix(128);
    // Same packed bytes and stride for both paths, with exactly one full tile.
    gated_prefill<8, true, true><<<dim3(64, 1), 256>>>(hc, {}, x, xp, ref, 128);
    check_hip(hipMemset(got, 0xff, 128 * kDim * 2), "poison full HC");
    gated_prefill<8, true, true, true><<<dim3(64, 1), 256>>>(hc, {}, x, xp, got, 128);
    compare(kDim);
    prefill_fast::dense_bf16_wmma_128x128<8, 0><<<dim3(3, 2), 256>>>(down, x, tmp, nullptr, rows);
    constexpr int count = rows * kHCDownRows;
    check_hip(hipMemset(tmp + count, 0xff, count * sizeof(float)), "poison");
    q8_projection<96, kHCDim, kHCDownRows, true><<<dim3(3, 2), 192>>>(w, xp, tmp + count, rows);
    std::vector<float> values(2 * count);
    check_hip(hipMemcpy(values.data(), tmp, values.size() * sizeof(float), hipMemcpyDeviceToHost), "down");
    for (int i = 0; i < count; i++) {
        if (!std::isfinite(values[i]) || values[i] != values[i + count]) {
            throw std::runtime_error("HC down mismatch");
        }
    }
    uint16_t * expanded;
    check_hip(hipMalloc(&expanded, kHCDim * kHCDownRows * 2), "expanded HC");
    hc_expand_q8<kHCDim, kHCDownRows><<<260, 256>>>(w, expanded);
    check_hip(hipMemset(tmp + count, 0xff, count * sizeof(float)), "poison expanded HC");
    gated_prefill<8, true, true><<<dim3(64, 2), 256>>>(hc, {}, x, xp, ref, rows);
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < kHCDim; ++c) {
            packed[(c / 128 * rows + t) * 128 + c % 128] = input[t * kHCDim + c];
        }
    }
    check_hip(hipMemcpy(xp, packed.data(), packed.size() * 2, hipMemcpyHostToDevice), "HC K128");
    expanded_hc_gate<false>(hc, x, xp, got, rows, nullptr);
    compare(kDim);
    prefill_fast::pack_activation_tiles<<<rows, 256>>>(got, ref, rows, kDim);
    expanded_hc_gate<true>(hc, x, xp, got, rows, nullptr);
    compare(kDim);
    q8_projection<96, kHCDim, kHCDownRows, true, true, 128>
        <<<dim3(3, 2), 192>>>(reinterpret_cast<const unsigned char *>(expanded), xp, tmp + count, rows);
    check_hip(hipMemcpy(values.data() + count, tmp + count, count * sizeof(float), hipMemcpyDeviceToHost),
              "expanded down");
    if (!std::equal(values.begin(), values.begin() + count, values.begin() + count)) {
        throw std::runtime_error("expanded HC down mismatch");
    }
    // Compare the two split scan inputs, including a partial token tile,
    // against the original row-major projection.
    Matrix ba{ w, 8, kDim, 64 };
    prefill_fast::dense_bf16_wmma_64x64<8, 0><<<dim3(1, (rows + 63) / 64), 128>>>(ba, x, tmp, nullptr, rows);
    prefill_fast::pack_activation_tiles<<<rows, 256>>>(x, xp, rows, kDim);
    prefill_fast::pack_q8_weight_tiles<<<32, 256>>>(ba, expanded, Matrix{});
    auto * beta  = tmp + rows * 64;
    auto * alpha = beta + rows * 32;
    check_hip(hipMemset(beta, 0xff, rows * 64 * sizeof(float)), "poison beta/alpha");
    project_beta_alpha<<<dim3(2, (rows + 15) / 16), 32>>>(expanded, xp, beta, alpha, rows);
    check_hip(hipMemcpy(values.data(), tmp, rows * 128 * sizeof(float), hipMemcpyDeviceToHost), "beta/alpha");
    for (int t = 0; t < rows; t++) {
        for (int c = 0; c < 64; c++) {
            const float ref_value = values[t * 64 + c];
            if (!std::isfinite(ref_value) || ref_value != values[rows * 64 + (c / 32 * rows + t) * 32 + c % 32]) {
                throw std::runtime_error("packed beta/alpha mismatch");
            }
        }
    }
    check_hip(hipFree(expanded), "expanded HC");
    Matrix gate{ w, 8, kDim, 512, 1, 0 }, up{ w + kDim * 512 / 32 * 34, 8, kDim, 512, 1, 0 };
    prefill_fast::dense_bf16_wmma_128x128<8, 0><<<dim3(4, 2), 256>>>(gate, x, tmp, nullptr, rows);
    prefill_fast::dense_bf16_wmma_128x128<8, 0><<<dim3(4, 2), 256>>>(up, x, tmp + rows * 512, nullptr, rows);
    prefill_fast::silu_mul_to_bf16_kernel<<<(rows + 1) / 2, 256>>>(tmp, tmp + rows * 512, ref, rows * 128);
    gated_prefill<8, false><<<dim3(8, 2), 256>>>(gate, up, x, nullptr, got, rows);
    compare(512);
    uint16_t * scratch;
    check_hip(hipMalloc(&scratch, (rows + 1024) * kDim * 2), "shared scratch");
    check_hip(hipMemset(got, 0xff, rows * 512 * 2), "poison shared");
    prefill_fast::pack_activation_tiles<<<rows, 256>>>(x, scratch, rows, kDim);
    prefill_fast::shared_packed_q8(gate, up, scratch, scratch + rows * kDim, got, rows, nullptr);
    compare(512);
    check_hip(hipMemset(got, 0xff, rows * 512 * 2), "poison shared reuse");
    prefill_fast::pack_activation_tiles<<<rows, 256>>>(x, xp, rows, kDim);
    prefill_fast::shared_packed_q8(gate, up, xp, scratch, got, rows, nullptr);
    compare(512);
    check_hip(hipFree(xp), "packed");
    Matrix             shared_down{ w, 8, 512, kDim, 1, 0 };
    constexpr int      outputs = rows * kDim;
    float *            router  = tmp + 2 * outputs;
    std::vector<float> shared(2 * outputs);
    for (int i = 0; i < rows; ++i) {
        shared[i] = det(i);
    }
    check_hip(hipMemcpy(router, shared.data(), rows * sizeof(float), hipMemcpyHostToDevice), "router");
    check_hip(hipMemset(tmp + outputs, 0xff, outputs * sizeof(float)), "poison shared down");
    prefill_fast::dense_bf16_wmma_128x128<8, 3><<<dim3(16, 2), 256>>>(shared_down, ref, tmp, router, rows);
    prefill_fast::shared_down_packed_q8(shared_down, got, scratch, tmp + outputs, router, rows, nullptr);
    check_hip(hipMemcpy(shared.data(), tmp, shared.size() * sizeof(float), hipMemcpyDeviceToHost), "shared down");
    for (int i = 0; i < outputs; ++i) {
        if (!std::isfinite(shared[i]) || shared[i] != shared[i + outputs]) {
            throw std::runtime_error("shared down mismatch");
        }
    }
    check_hip(hipFree(scratch), "shared scratch");
    for (void * ptr : std::vector<void *>{ w, x, ref, got, tmp }) {
        check_hip(hipFree(ptr), "free");
    }
}

__global__ void combine_reference(const float * so,
                                  const float * eo,
                                  const float * weights,
                                  const float * gate,
                                  float *       out) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    float     sum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        sum = fmaf(eo[(t * 8 + k) * kDim + d], weights[t * 8 + k], sum);
    }
    out[t * kDim + d] = fmaf(so[t * kDim + d], 1.f / (1.f + expf(-gate[t])), sum);
}

template <int T> void test_shared_down(Matrix w, const int8_t * q, const float * scale) {
    constexpr int      n = T * kDim;
    std::vector<float> data(n * 8 + T * 9);
    for (int i = 0; i < int(data.size()); ++i) {
        data[i] = det(i);
    }
    float * buf;
    check_hip(hipMalloc(&buf, (data.size() + 3 * n) * sizeof(float)), "down scratch");
    check_hip(hipMemcpy(buf, data.data(), data.size() * sizeof(float), hipMemcpyHostToDevice), "down inputs");
    float *weights = buf + 8 * n, *gate = weights + T * 8, *so = gate + T, *ref = so + n, *got = ref + n;
    if constexpr (T == 8) {
        m4::project_wide(w, q, scale, so, T, nullptr);
    } else {
        qwen4_q8_gemv_kernel<T><<<kDim / 4, 128>>>(w, q, scale, so);
    }
    combine_reference<<<dim3(kDim / 256, T), 256>>>(so, buf, weights, gate, ref);
    check_hip(hipMemset(got, 0xff, n * sizeof(float)), "poison down");
    if constexpr (T == 8) {
        m4::shared_down_eight(w, q, scale, got, buf, weights, gate, nullptr);
    } else {
        qwen4_q8_gemv_kernel<T, false, true><<<kDim / 8, 256>>>(w, q, scale, got, {}, nullptr, buf, weights, gate);
    }
    check_hip(hipMemcpy(data.data(), ref, 2 * n * sizeof(float), hipMemcpyDeviceToHost), "down outputs");
    check_hip(hipFree(buf), "down scratch");
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(data[i]) || data[i] != data[n + i]) {
            throw std::runtime_error("fused shared down mismatch");
        }
    }
}

template <int T> void test_decode_qkv(Matrix k, Matrix v, const int8_t * x, const float * d) {
    constexpr int n     = T * 9216;
    constexpr int bytes = 512 * 64 * 34;
    uint8_t *     w;
    float *       ref;
    check_hip(hipMalloc(&w, 16 * bytes), "Q weights");
    for (int i = 0; i < 16; ++i) {
        check_hip(hipMemcpy(w + i * bytes, i % 2 ? k.data : v.data, bytes, hipMemcpyDeviceToDevice), "Q tile");
    }
    Matrix q{ w, 8, kDim, 8192, 1, 16 * bytes };
    check_hip(hipMalloc(&ref, 2 * n * sizeof(float)), "QKV outputs");
    float * got = ref + n;
    check_hip(hipMemset(got, 0xff, n * sizeof(float)), "poison QKV");
    qwen4_q8_gemv_kernel<T><<<2048, 128>>>(q, x, d, ref);
    qwen4_q8_gemv_kernel<T><<<128, 128>>>(k, x, d, ref + T * 8192);
    qwen4_q8_gemv_kernel<T><<<128, 128>>>(v, x, d, ref + T * 8704);
    qwen4_qkv_gemv_kernel<T><<<2304, 128>>>(q, k, v, x, d, got, got + T * 8192, got + T * 8704);
    std::vector<float> data(2 * n);
    check_hip(hipMemcpy(data.data(), ref, data.size() * sizeof(float), hipMemcpyDeviceToHost), "QKV results");
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(data[i]) || data[i] != data[n + i]) {
            throw std::runtime_error("decode QKV mismatch");
        }
    }
    // Reuse the first half of the Q tiles as 2048 rows of 4096 columns.
    Matrix output{ w, 8, 4096, kDim, 1, 8 * bytes };
    check_hip(hipMemset(got, 0xff, n * sizeof(float)), "poison block output");
    qwen4_q8_gemv_kernel<T><<<kDim / 4, 128>>>(output, x, d, ref);
    qwen4_output_q8_kernel<T><<<kDim, 32>>>(w, x, d, got);
    check_hip(hipMemcpy(data.data(), ref, data.size() * sizeof(float), hipMemcpyDeviceToHost), "block outputs");
    check_hip(hipFree(ref), "free QKV");
    check_hip(hipFree(w), "free Q");
    for (int i = 0; i < T * kDim; ++i) {
        if (!std::isfinite(data[i]) || data[i] != data[n + i]) {
            throw std::runtime_error("decode Q8 block output mismatch");
        }
    }
    if (!std::isnan(data[n + T * kDim])) {
        throw std::runtime_error("decode Q8 block output overrun");
    }
}

template <int T> void test_decode_gdn(Matrix tile, Matrix ba, const int8_t * x, const float * d) {
    constexpr int bytes = 512 * 64 * 34;
    constexpr int n     = T * (12288 + 64);
    uint8_t *     w;
    float *       ref;
    check_hip(hipMalloc(&w, 24 * bytes), "GDN weights");
    for (int i = 0; i < 24; ++i) {
        check_hip(hipMemcpy(w + i * bytes, i % 2 ? tile.data : ba.data, bytes, hipMemcpyDeviceToDevice), "GDN tile");
    }
    Matrix q{ w, 8, kDim, 12288, 1, 24 * bytes };
    ba.rows = 64;
    check_hip(hipMalloc(&ref, 2 * n * sizeof(float)), "GDN outputs");
    float * got = ref + n;
    check_hip(hipMemset(got, 0xff, n * sizeof(float)), "poison GDN");
    qwen4_q8_gemv_kernel<T><<<3072, 128>>>(q, x, d, ref);
    qwen4_q8_gemv_kernel<T><<<16, 128>>>(ba, x, d, ref + T * 12288);
    qwen4_q8_gemv_kernel<T, true><<<3088, 128>>>(q, x, d, got, ba, got + T * 12288);
    std::vector<float> data(2 * n);
    check_hip(hipMemcpy(data.data(), ref, data.size() * sizeof(float), hipMemcpyDeviceToHost), "GDN results");
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(data[i]) || data[i] != data[n + i]) {
            throw std::runtime_error("decode GDN mismatch");
        }
    }
    // Convolve the same projected rows with nonuniform history. Check both
    // Q/K normalization and unnormalized V, including the first guard word.
    constexpr int      count  = T * 8192;
    constexpr int      params = 8192 * 7;
    std::vector<float> buf(params + 2 * count + 1);
    for (int i = 0; i < params; ++i) {
        buf[i] = float((i * 113) % 257 - 128) * 0.001f;
    }
    float * cw;
    check_hip(hipMalloc(&cw, buf.size() * sizeof(float)), "conv buffers");
    float * history  = cw + 8192 * 4;
    float * expected = cw + params;
    float * actual   = expected + count;
    check_hip(hipMemcpy(cw, buf.data(), params * sizeof(float), hipMemcpyHostToDevice), "conv parameters");
    check_hip(hipMemset(actual, 0xff, (count + 1) * sizeof(float)), "poison conv");
    qwen4_gdn_conv_norm_kernel<<<64, 128>>>(got, cw, history, nullptr, expected, T, false, 1e-6f);
    check_hip(hipMemset(got, 0xff, n * sizeof(float)), "poison fused GDN");
    qwen4_gdn_verify_q8_kernel<T>
        <<<64 + (4096 + 64) / 16, 512>>>(q.data, ba.data, x, d, cw, history, got, got + T * 12288, actual, 1e-6f);
    check_hip(hipMemcpy(data.data() + n, got, n * sizeof(float), hipMemcpyDeviceToHost), "fused projections");
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(data[i]) || data[i] != data[n + i]) {
            throw std::runtime_error("fused GDN mismatch");
        }
    }
    check_hip(hipMemcpy(buf.data(), expected, (2 * count + 1) * sizeof(float), hipMemcpyDeviceToHost), "conv results");
    check_hip(hipFree(cw), "free conv");
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(buf[i]) || buf[i] != buf[count + i]) {
            throw std::runtime_error("verify convolution mismatch");
        }
    }
    if (!std::isnan(buf[2 * count])) {
        throw std::runtime_error("verify convolution overrun");
    }
    check_hip(hipFree(ref), "free GDN outputs");
    check_hip(hipFree(w), "free GDN weights");
}

void test_shared_gu_silu_128cta() {
    constexpr int        kMaxT = 16;
    std::vector<uint8_t> hwg(size_t(512) * 64 * 34), hwu(size_t(512) * 64 * 34);
    for (int r = 0; r < 512; ++r) {
        for (int g = 0; g < 64; ++g) {
            uint8_t * pg = hwg.data() + (size_t(r) * 64 + g) * 34;
            uint8_t * pu = hwu.data() + (size_t(r) * 64 + g) * 34;
            uint16_t  h1 = __half_as_ushort(__float2half_rn(0.01f * (1 + (r * 3 + g * 5) % 7)));
            uint16_t  h2 = __half_as_ushort(__float2half_rn(0.01f * (1 + (r * 5 + g * 7) % 7)));
            std::memcpy(pg, &h1, 2);
            std::memcpy(pu, &h2, 2);
            for (int b = 2; b < 34; ++b) {
                pg[b] = uint8_t(int8_t(((r * 17 + g * 31 + b * 7) % 200) - 100));
                pu[b] = uint8_t(int8_t(((r * 23 + g * 13 + b * 11) % 200) - 100));
            }
        }
    }
    std::vector<int8_t> hxq(kMaxT * kDim);
    std::vector<float>  hxd(kMaxT * 64);
    for (int t = 0; t < kMaxT; ++t) {
        for (int i = 0; i < kDim; ++i) {
            hxq[t * kDim + i] = (t == 5 && i < 64) ? int8_t(0) : int8_t(((t * 53 + i * 41) % 200) - 100);
        }
        for (int g = 0; g < 64; ++g) {
            hxd[t * 64 + g] = 0.02f * (1 + (t * 3 + g) % 5);
        }
    }
    // Include an all-zero token (t=14) to verify mx == 0.0f handling.
    std::fill_n(hxq.data() + 14 * kDim, kDim, int8_t(0));
    std::fill_n(hxd.data() + 14 * 64, 64, 0.0f);

    uint8_t *dwg = nullptr, *dwu = nullptr;
    int8_t * dxq = nullptr, *doq_ref = nullptr, *doq_got = nullptr;
    float *  dxd = nullptr, *dod_ref = nullptr, *dod_got = nullptr, *dsg = nullptr;
    int *    ddone = nullptr;
    check_hip(hipMalloc(&dwg, hwg.size()), "sh128 wg");
    check_hip(hipMalloc(&dwu, hwu.size()), "sh128 wu");
    check_hip(hipMalloc(&dxq, hxq.size()), "sh128 xq");
    check_hip(hipMalloc(&dxd, hxd.size() * 4), "sh128 xd");
    check_hip(hipMalloc(&doq_ref, kMaxT * 512), "sh128 oq ref");
    check_hip(hipMalloc(&doq_got, kMaxT * 512), "sh128 oq got");
    check_hip(hipMalloc(&dod_ref, kMaxT * 16 * 4), "sh128 od ref");
    check_hip(hipMalloc(&dod_got, kMaxT * 16 * 4), "sh128 od got");
    check_hip(hipMalloc(&dsg, kMaxT * 512 * 4), "sh128 sg");
    check_hip(hipMalloc(&ddone, 16 * sizeof(int)), "sh128 done");
    check_hip(hipMemcpy(dwg, hwg.data(), hwg.size(), hipMemcpyHostToDevice), "sh128 wg h2d");
    check_hip(hipMemcpy(dwu, hwu.data(), hwu.size(), hipMemcpyHostToDevice), "sh128 wu h2d");
    check_hip(hipMemcpy(dxq, hxq.data(), hxq.size(), hipMemcpyHostToDevice), "sh128 xq h2d");
    check_hip(hipMemcpy(dxd, hxd.data(), hxd.size() * 4, hipMemcpyHostToDevice), "sh128 xd h2d");
    check_hip(hipMemset(ddone, 0, 16 * sizeof(int)), "sh128 done zero");
    // Reinterpret the same Q8_0 blocks as the transposed shape.
    Matrix down{ dwg, 8, 512, kDim, 1, hwg.size() };
    test_shared_down<2>(down, dxq, dxd);
    test_shared_down<3>(down, dxq, dxd);
    test_shared_down<4>(down, dxq, dxd);
    test_shared_down<8>(down, dxq, dxd);

    Matrix mg_q8{ dwg, 8, kDim, 512, 1, hwg.size() };
    Matrix mu_q8{ dwu, 8, kDim, 512, 1, hwu.size() };
    test_decode_qkv<1>(mg_q8, mu_q8, dxq, dxd);
    test_decode_qkv<2>(mg_q8, mu_q8, dxq, dxd);
    test_decode_qkv<3>(mg_q8, mu_q8, dxq, dxd);
    test_decode_qkv<4>(mg_q8, mu_q8, dxq, dxd);
    test_decode_gdn<1>(mg_q8, mu_q8, dxq, dxd);
    test_decode_gdn<2>(mg_q8, mu_q8, dxq, dxd);
    test_decode_gdn<3>(mg_q8, mu_q8, dxq, dxd);
    test_decode_gdn<4>(mg_q8, mu_q8, dxq, dxd);
    void * dg_rq8 = nullptr, *du_rq8 = nullptr, *dg_mq4 = nullptr, *du_mq4 = nullptr;
    size_t bg_rq8 = 0, bu_rq8 = 0, bg_mq4 = 0, bu_mq4 = 0;
    Matrix mg_rq8 = repack::repack_q8_matrix(mg_q8, repack::TypeRQ8, dg_rq8, bg_rq8);
    Matrix mu_rq8 = repack::repack_q8_matrix(mu_q8, repack::TypeRQ8, du_rq8, bu_rq8);
    Matrix mg_mq4 = repack::repack_q8_matrix(mg_q8, repack::TypeMQ4, dg_mq4, bg_mq4);
    Matrix mu_mq4 = repack::repack_q8_matrix(mu_q8, repack::TypeMQ4, du_mq4, bu_mq4);

    auto check_format = [&](const char * name, auto type_tag, Matrix mg, Matrix mu) {
        constexpr int Type = decltype(type_tag)::value;
        for (int T = 1; T <= kMaxT; ++T) {
            check_hip(hipMemset(doq_ref, 0x5A, T * 512), "poison ref q");
            check_hip(hipMemset(doq_got, 0xA5, T * 512), "poison got q");
            check_hip(hipMemset(dod_ref, 0, T * 16 * 4), "zero ref d");
            check_hip(hipMemset(dod_got, 0, T * 16 * 4), "zero got d");
            // Reference: existing 16-CTA quant kernel tiled by 4 tokens.
            const int tiles = (T + 3) / 4;
            qwen4_shared_gu_silu_quant_kernel<Type><<<dim3(16, tiles), 256>>>(mg, mu, dxq, dxd, doq_ref, dod_ref, T);
            // Candidate: 128-CTA atomic-epilogue kernel.
            launch_shared_gu_silu_128cta<Type>(mg, mu, dxq, dxd, dsg, doq_got, dod_got, ddone, T, nullptr);
            check_hip(hipDeviceSynchronize(), "sh128 sync");

            std::vector<int8_t> rq(T * 512), gq(T * 512);
            std::vector<float>  rd(T * 16), gd(T * 16);
            check_hip(hipMemcpy(rq.data(), doq_ref, T * 512, hipMemcpyDeviceToHost), "rq d2h");
            check_hip(hipMemcpy(gq.data(), doq_got, T * 512, hipMemcpyDeviceToHost), "gq d2h");
            check_hip(hipMemcpy(rd.data(), dod_ref, T * 16 * 4, hipMemcpyDeviceToHost), "rd d2h");
            check_hip(hipMemcpy(gd.data(), dod_got, T * 16 * 4, hipMemcpyDeviceToHost), "gd d2h");

            if (rq != gq || rd != gd) {
                throw std::runtime_error(std::string("shared_gu_silu_128cta ") + name + " T=" + std::to_string(T) +
                                         " bit-exact mismatch");
            }
            std::vector<int> done_host(16, -1);
            check_hip(hipMemcpy(done_host.data(), ddone, 16 * sizeof(int), hipMemcpyDeviceToHost), "done d2h");
            for (int v : done_host) {
                if (v != 0) {
                    throw std::runtime_error("shared_gu_silu_128cta counter failed to reset to 0");
                }
            }
        }
        std::printf("shared_gu_silu_128cta (%s): T=1..16 bit-exact (0-ULP)\n", name);
    };

    check_format("Q8_0", std::integral_constant<int, 8>{}, mg_q8, mu_q8);
    check_format("RQ8", std::integral_constant<int, 101>{}, mg_rq8, mu_rq8);
    check_format("MQ4", std::integral_constant<int, 100>{}, mg_mq4, mu_mq4);

    // Back-to-back 40-launch stress test with alternating gate/up matrices to catch any stale L0 / counter race.
    for (int iter = 0; iter < 40; ++iter) {
        const Matrix a = (iter & 1) ? mu_q8 : mg_q8;
        const Matrix b = (iter & 1) ? mg_q8 : mu_q8;
        launch_shared_gu_silu_128cta<8>(a, b, dxq, dxd, dsg, doq_got, dod_got, ddone, 8, nullptr);
    }
    qwen4_shared_gu_silu_quant_kernel<8><<<dim3(16, 2), 256>>>(mu_q8, mg_q8, dxq, dxd, doq_ref, dod_ref, 8);
    check_hip(hipDeviceSynchronize(), "sh128 stress sync");
    std::vector<int8_t> rq(8 * 512), gq(8 * 512);
    std::vector<float>  rd(8 * 16), gd(8 * 16);
    check_hip(hipMemcpy(rq.data(), doq_ref, rq.size(), hipMemcpyDeviceToHost), "stress rq");
    check_hip(hipMemcpy(gq.data(), doq_got, gq.size(), hipMemcpyDeviceToHost), "stress gq");
    check_hip(hipMemcpy(rd.data(), dod_ref, rd.size() * 4, hipMemcpyDeviceToHost), "stress rd");
    check_hip(hipMemcpy(gd.data(), dod_got, gd.size() * 4, hipMemcpyDeviceToHost), "stress gd");
    if (rq != gq || rd != gd) {
        throw std::runtime_error("shared_gu_silu_128cta 40-launch back-to-back mismatch");
    }

    // Also verify Q8_0 F32 SiLU*mul output vs unfused m4::project_wide at T=8, 12, 16 (>= 140 dB SNR).
    float *d_wg_out = nullptr, *d_wu_out = nullptr;
    check_hip(hipMalloc(&d_wg_out, kMaxT * 512 * 4), "wide wg");
    check_hip(hipMalloc(&d_wu_out, kMaxT * 512 * 4), "wide wu");
    for (int T : { 8, 12, 16 }) {
        m4::project_wide(mg_q8, dxq, dxd, d_wg_out, T, nullptr);
        m4::project_wide(mu_q8, dxq, dxd, d_wu_out, T, nullptr);
        launch_shared_gu_silu_128cta<8>(mg_q8, mu_q8, dxq, dxd, dsg, doq_got, dod_got, ddone, T, nullptr);
        check_hip(hipDeviceSynchronize(), "wide cmp sync");
        std::vector<float> hg(T * 512), hu(T * 512), href(T * 512), hgot(T * 512);
        check_hip(hipMemcpy(hg.data(), d_wg_out, T * 512 * 4, hipMemcpyDeviceToHost), "wide hg");
        check_hip(hipMemcpy(hu.data(), d_wu_out, T * 512 * 4, hipMemcpyDeviceToHost), "wide hu");
        check_hip(hipMemcpy(hgot.data(), dsg, T * 512 * 4, hipMemcpyDeviceToHost), "wide got");
        double sig = 0.0, noise = 0.0;
        float  me = 0.0f;
        for (int i = 0; i < T * 512; ++i) {
            href[i]       = (hg[i] / (1.0f + std::exp(-hg[i]))) * hu[i];
            const float d = std::fabs(href[i] - hgot[i]);
            me            = std::max(me, d);
            sig += double(href[i]) * double(href[i]);
            noise += double(d) * double(d);
        }
        const double snr = (noise == 0.0) ? 200.0 : 10.0 * std::log10(sig / noise);
        std::printf("shared_gu_silu_128cta vs wide WMMA (T=%d): SNR=%.1f dB max_err=%.2e\n", T, snr, me);
        if (snr < 140.0) {
            throw std::runtime_error("shared_gu_silu_128cta wide WMMA SNR < 140 dB");
        }
    }
    check_hip(hipFree(d_wg_out), "free wide wg");
    check_hip(hipFree(d_wu_out), "free wide wu");
    check_hip(hipFree(dg_rq8), "free dg_rq8");
    check_hip(hipFree(du_rq8), "free du_rq8");
    check_hip(hipFree(dg_mq4), "free dg_mq4");
    check_hip(hipFree(du_mq4), "free du_mq4");
    check_hip(hipFree(dwg), "free dwg");
    check_hip(hipFree(dwu), "free dwu");
    check_hip(hipFree(dxq), "free dxq");
    check_hip(hipFree(dxd), "free dxd");
    check_hip(hipFree(doq_ref), "free doq_ref");
    check_hip(hipFree(doq_got), "free doq_got");
    check_hip(hipFree(dod_ref), "free dod_ref");
    check_hip(hipFree(dod_got), "free dod_got");
    check_hip(hipFree(dsg), "free dsg");
    check_hip(hipFree(ddone), "free ddone");
}

void test_bf16_splitk8_projections() {
    constexpr int kMaxT = 17;
    constexpr int kMaxN = 8192;
    constexpr int kK    = kDim;

    std::vector<uint16_t> h_w(size_t(kMaxN) * kK);
    for (size_t i = 0; i < h_w.size(); ++i) {
        const float    v = 0.25f * det(int(i % 65521) + int(i / 65521) * 13 + 7);
        const uint32_t u = __builtin_bit_cast(uint32_t, v);
        h_w[i]           = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    std::vector<float> h_x(size_t(kMaxT) * kK);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = 0.5f * det(int(i) * 5 + 19) + 1e-4f * std::sin(float(i + 1));
    }

    uint16_t * d_w   = nullptr;
    float *    d_x   = nullptr;
    float *    d_ref = nullptr;
    float *    d_got = nullptr;
    check_hip(hipMalloc(&d_w, h_w.size() * sizeof(uint16_t)), "bf16 w");
    check_hip(hipMalloc(&d_x, h_x.size() * sizeof(float)), "bf16 x");
    check_hip(hipMalloc(&d_ref, size_t(kMaxT) * kMaxN * sizeof(float)), "bf16 ref");
    check_hip(hipMalloc(&d_got, size_t(kMaxT) * kMaxN * sizeof(float)), "bf16 got");
    check_hip(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "bf16 w h2d");
    check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "bf16 x h2d");

    double worst_snr = 1e9;
    float  worst_err = 0.0f;
    for (int rows : { 128, 131, 512, 2048, 8192 }) {
        Matrix w{ d_w, 30, kK, rows, 1, size_t(rows) * kK * 2 };
        for (int t = 1; t <= kMaxT; ++t) {
            const size_t n = size_t(t) * rows;
            check_hip(hipMemset(d_ref, 0xff, n * sizeof(float)), "bf16 poison ref");
            check_hip(hipMemset(d_got, 0xff, n * sizeof(float)), "bf16 poison got");
            if (t > 4 && t <= 16) {
                bf16_matvec_kernel<16><<<dim3((rows + 3) / 4, 1), 128>>>(w, d_x, d_ref, t);
            } else {
                bf16_matvec_kernel<4><<<dim3((rows + 3) / 4, (t + 3) / 4), 128>>>(w, d_x, d_ref, t);
            }
            dispatch_bf16_projection(w, d_x, d_got, t, nullptr);
            check_hip(hipGetLastError(), "bf16 dispatch");
            std::vector<float> ref(n), got(n);
            check_hip(hipMemcpy(ref.data(), d_ref, n * sizeof(float), hipMemcpyDeviceToHost), "bf16 ref d2h");
            check_hip(hipMemcpy(got.data(), d_got, n * sizeof(float), hipMemcpyDeviceToHost), "bf16 got d2h");
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(got[i]) || got[i] != ref[i]) {
                    throw std::runtime_error("bf16 projection 0-ULP mismatch at rows=" + std::to_string(rows) +
                                             " t=" + std::to_string(t) + " idx=" + std::to_string(i));
                }
            }
            float        err = 0.0f;
            const double snr = snr_db(ref, got, err);
            worst_snr        = std::min(worst_snr, snr);
            worst_err        = std::max(worst_err, err);
        }
    }
    std::printf("bf16_lds_exact (widths 1..17): worst SNR=%.1f dB max_err=%.2e\n", worst_snr, worst_err);
    check_hip(hipFree(d_w), "free bf16 w");
    check_hip(hipFree(d_x), "free bf16 x");
    check_hip(hipFree(d_ref), "free bf16 ref");
    check_hip(hipFree(d_got), "free bf16 got");
}

void test_deferred_gdn_commit() {
    // Compare deferred GDN ring commit + lazy fold/flush + overflow flush + PLE commit
    // against full snapshot/rollback across up to 16 tokens, multi-cycle accumulation,
    // and multi-slot heterogeneous spans + AR/prefill transitions.
    constexpr int    L          = 3;  // Exercise multiple contiguous layers
    constexpr int    S          = 4;  // 4 independent slots
    constexpr int    MaxCapRows = 16;
    constexpr int    snaps      = MaxCapRows - 1;
    constexpr float  eps        = 1e-6f;
    constexpr size_t g_sz       = kGdnStateLayerFloats;
    constexpr size_t c_sz       = kConvHistLayerFloats;
    constexpr size_t p_sz       = size_t(9) * kHCDim;

    std::vector<float>  h_conv_w(L * 8192 * 4), h_dt(L * 32), h_da(L * 32), h_nw(L * 128);
    std::vector<__half> h_ple_w(kHCDim * 4);
    for (size_t i = 0; i < h_conv_w.size(); ++i) {
        h_conv_w[i] = 0.25f * det(int(i) + 11);
    }
    for (size_t i = 0; i < h_dt.size(); ++i) {
        h_dt[i] = 0.1f * det(int(i) + 41);
        h_da[i] = -0.2f - 0.1f * std::fabs(det(int(i) + 53));
    }
    for (size_t i = 0; i < h_nw.size(); ++i) {
        h_nw[i] = 0.8f + 0.2f * det(int(i) + 67);
    }
    for (size_t i = 0; i < h_ple_w.size(); ++i) {
        h_ple_w[i] = __float2half_rn(0.25f * det(int(i) + 97));
    }

    float *  d_conv_w = nullptr, *d_dt = nullptr, *d_da = nullptr, *d_nw = nullptr;
    __half * d_ple_w = nullptr;
    check_hip(hipMalloc(&d_conv_w, h_conv_w.size() * 4), "def conv_w");
    check_hip(hipMalloc(&d_dt, h_dt.size() * 4), "def dt");
    check_hip(hipMalloc(&d_da, h_da.size() * 4), "def da");
    check_hip(hipMalloc(&d_nw, h_nw.size() * 4), "def nw");
    check_hip(hipMalloc(&d_ple_w, h_ple_w.size() * 2), "def ple_w");
    check_hip(hipMemcpy(d_conv_w, h_conv_w.data(), h_conv_w.size() * 4, hipMemcpyHostToDevice), "def cw h2d");
    check_hip(hipMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, hipMemcpyHostToDevice), "def dt h2d");
    check_hip(hipMemcpy(d_da, h_da.data(), h_da.size() * 4, hipMemcpyHostToDevice), "def da h2d");
    check_hip(hipMemcpy(d_nw, h_nw.data(), h_nw.size() * 4, hipMemcpyHostToDevice), "def nw h2d");
    check_hip(hipMemcpy(d_ple_w, h_ple_w.data(), h_ple_w.size() * 2, hipMemcpyHostToDevice), "def pw h2d");

    struct SlotBuf {
        float *gdn = nullptr, *conv = nullptr, *ple = nullptr;
        float *rk = nullptr, *rv = nullptr, *rgb = nullptr;
        int *  rcnt = nullptr;
    };

    SlotBuf ref_s[S]{}, def_s[S]{};
    for (int s = 0; s < S; ++s) {
        check_hip(hipMalloc(&ref_s[s].gdn, L * g_sz * 4), "rg");
        check_hip(hipMalloc(&ref_s[s].conv, L * c_sz * 4), "rc");
        check_hip(hipMalloc(&ref_s[s].ple, p_sz * 4), "rp");
        check_hip(hipMalloc(&def_s[s].gdn, L * g_sz * 4), "dg");
        check_hip(hipMalloc(&def_s[s].conv, L * c_sz * 4), "dc");
        check_hip(hipMalloc(&def_s[s].ple, p_sz * 4), "dp");
        check_hip(hipMalloc(&def_s[s].rk, L * kRingKLayerFloats * 4), "rk");
        check_hip(hipMalloc(&def_s[s].rv, L * kRingVLayerFloats * 4), "rv");
        check_hip(hipMalloc(&def_s[s].rgb, L * kRingGBLayerFloats * 4), "rgb");
        check_hip(hipMalloc(&def_s[s].rcnt, L * 32 * 4), "rcnt");
    }

    float * d_gdn_bak = nullptr, *d_conv_bak = nullptr, *d_ple_bak = nullptr;
    float * d_cap_qkv = nullptr, *d_cap_conv = nullptr, *d_cap_ba = nullptr, *d_cap_ple = nullptr;
    float * d_ple_gated = nullptr, *d_ple_res_r = nullptr, *d_ple_res_d = nullptr;
    int8_t *d_oq8_r = nullptr, *d_oq8_d = nullptr;
    float * d_od_r = nullptr, *d_od_d = nullptr;
    check_hip(hipMalloc(&d_gdn_bak, size_t(L) * snaps * g_sz * 4), "gbak");
    check_hip(hipMalloc(&d_conv_bak, size_t(L) * snaps * c_sz * 4), "cbak");
    check_hip(hipMalloc(&d_ple_bak, size_t(snaps) * p_sz * 4), "pbak");
    check_hip(hipMalloc(&d_cap_qkv, size_t(L) * MaxCapRows * 12288 * 4), "cqkv");
    check_hip(hipMalloc(&d_cap_conv, size_t(L) * MaxCapRows * 8192 * 4), "cconv");
    check_hip(hipMalloc(&d_cap_ba, size_t(L) * MaxCapRows * 64 * 4), "cba");
    check_hip(hipMalloc(&d_cap_ple, size_t(MaxCapRows) * kHCDim * 4), "cple");
    check_hip(hipMalloc(&d_ple_gated, size_t(MaxCapRows) * kHCDim * 4), "pg");
    check_hip(hipMalloc(&d_ple_res_r, size_t(MaxCapRows) * kHCDim * 4), "prr");
    check_hip(hipMalloc(&d_ple_res_d, size_t(MaxCapRows) * kHCDim * 4), "prd");
    check_hip(hipMalloc(&d_oq8_r, size_t(MaxCapRows) * 4096), "oq8r");
    check_hip(hipMalloc(&d_oq8_d, size_t(MaxCapRows) * 4096), "oq8d");
    check_hip(hipMalloc(&d_od_r, size_t(MaxCapRows) * 128 * 4), "odr");
    check_hip(hipMalloc(&d_od_d, size_t(MaxCapRows) * 128 * 4), "odd");

    auto init_slots = [&](int seed_base) {
        std::vector<float> hg(L * g_sz), hc(L * c_sz), hp(p_sz);
        for (int s = 0; s < S; ++s) {
            for (size_t i = 0; i < hg.size(); ++i) {
                hg[i] = 0.05f * det(seed_base + s * 1000003 + int(i));
            }
            for (size_t i = 0; i < hc.size(); ++i) {
                hc[i] = 0.25f * det(seed_base + s * 500009 + int(i));
            }
            for (size_t i = 0; i < hp.size(); ++i) {
                hp[i] = 0.25f * det(seed_base + s * 250007 + int(i));
            }
            check_hip(hipMemcpy(ref_s[s].gdn, hg.data(), hg.size() * 4, hipMemcpyHostToDevice), "ig r");
            check_hip(hipMemcpy(ref_s[s].conv, hc.data(), hc.size() * 4, hipMemcpyHostToDevice), "ic r");
            check_hip(hipMemcpy(ref_s[s].ple, hp.data(), hp.size() * 4, hipMemcpyHostToDevice), "ip r");
            check_hip(hipMemcpy(def_s[s].gdn, hg.data(), hg.size() * 4, hipMemcpyHostToDevice), "ig d");
            check_hip(hipMemcpy(def_s[s].conv, hc.data(), hc.size() * 4, hipMemcpyHostToDevice), "ic d");
            check_hip(hipMemcpy(def_s[s].ple, hp.data(), hp.size() * 4, hipMemcpyHostToDevice), "ip d");
            check_hip(hipMemset(def_s[s].rcnt, 0, L * 32 * 4), "iz rcnt");
        }
    };

    auto fill_inputs = [&](int n_rows, int seed) {
        std::vector<float> hq(size_t(L) * MaxCapRows * 12288, 0.f), hba(size_t(L) * MaxCapRows * 64, 0.f);
        std::vector<float> hpn(size_t(n_rows) * kHCDim), hpg(size_t(n_rows) * kHCDim);
        for (int l = 0; l < L; ++l) {
            for (int r = 0; r < n_rows; ++r) {
                for (int c = 0; c < 12288; ++c) {
                    hq[(size_t(l) * MaxCapRows + r) * 12288 + c] = 0.35f * det(seed + l * 997 + r * 131 + c);
                }
                for (int c = 0; c < 64; ++c) {
                    hba[(size_t(l) * MaxCapRows + r) * 64 + c] = 0.45f * det(seed + l * 773 + r * 97 + c);
                }
            }
        }
        for (size_t i = 0; i < hpn.size(); ++i) {
            hpn[i] = 0.3f * det(seed + 170000 + int(i));
            hpg[i] = 0.2f * det(seed + 270000 + int(i));
        }
        check_hip(hipMemcpy(d_cap_qkv, hq.data(), hq.size() * 4, hipMemcpyHostToDevice), "in qkv");
        check_hip(hipMemcpy(d_cap_ba, hba.data(), hba.size() * 4, hipMemcpyHostToDevice), "in ba");
        check_hip(hipMemcpy(d_cap_ple, hpn.data(), hpn.size() * 4, hipMemcpyHostToDevice), "in pn");
        check_hip(hipMemcpy(d_ple_gated, hpg.data(), hpg.size() * 4, hipMemcpyHostToDevice), "in pg");
        check_hip(hipMemset(d_ple_res_r, 0, size_t(n_rows) * kHCDim * 4), "in prr");
        check_hip(hipMemset(d_ple_res_d, 0, size_t(n_rows) * kHCDim * 4), "in prd");
    };

    auto verify_slot_parity = [&](int s, const char * tag) {
        qwen4_gdn_ring_flush_kernel<<<dim3(32, L), 512>>>(def_s[s].gdn, def_s[s].rk, def_s[s].rv, def_s[s].rgb,
                                                          def_s[s].rcnt);
        check_hip(hipDeviceSynchronize(), "flush parity sync");
        std::vector<float> rg(L * g_sz), dg(L * g_sz), rc(L * c_sz), dc(L * c_sz), rp(p_sz), dp(p_sz);
        check_hip(hipMemcpy(rg.data(), ref_s[s].gdn, rg.size() * 4, hipMemcpyDeviceToHost), "rg d2h");
        check_hip(hipMemcpy(dg.data(), def_s[s].gdn, dg.size() * 4, hipMemcpyDeviceToHost), "dg d2h");
        check_hip(hipMemcpy(rc.data(), ref_s[s].conv, rc.size() * 4, hipMemcpyDeviceToHost), "rc d2h");
        check_hip(hipMemcpy(dc.data(), def_s[s].conv, dc.size() * 4, hipMemcpyDeviceToHost), "dc d2h");
        check_hip(hipMemcpy(rp.data(), ref_s[s].ple, rp.size() * 4, hipMemcpyDeviceToHost), "rp d2h");
        check_hip(hipMemcpy(dp.data(), def_s[s].ple, dp.size() * 4, hipMemcpyDeviceToHost), "dp d2h");
        if (rg != dg) {
            throw std::runtime_error(std::string("deferred GDN state differs from snapshot: ") + tag);
        }
        float        me_g = 0.f, me_c = 0.f, me_p = 0.f;
        const double sg = snr_db(rg, dg, me_g);
        const double sc = snr_db(rc, dc, me_c);
        const double sp = snr_db(rp, dp, me_p);
        if (me_g > 0.0f || me_c > 0.0f || me_p > 0.0f) {
            std::fprintf(stderr, "%s: gdn_err=%.6e (%.1f dB) conv_err=%.6e (%.1f dB) ple_err=%.6e (%.1f dB)\n", tag,
                         me_g, sg, me_c, sc, me_p, sp);
            if (sg < 140.0 || sc < 140.0 || sp < 140.0) {
                throw std::runtime_error(std::string("deferred GDN commit parity failure: ") + tag);
            }
        }
    };

    // Part A: Single-slot rejection points, ring append, lazy flush and overflow.
    init_slots(1000);
    const std::pair<int, int> schedule[] = {
        { 2,  1  },
        { 4,  2  },
        { 4,  2  },
        { 6,  3  },
        { 8,  7  },
        { 8,  4  },
        { 8,  5  },
        { 3,  1  },
        { 5,  5  },
        { 7,  6  },
        // Exercise the other eight-row prefix lengths, including full
        // acceptance followed by immediate rejection on the next pass.
        { 8,  6  },
        { 8,  8  },
        { 8,  1  },
        { 8,  2  },
        { 8,  3  },
        { 12, 9  },
        { 16, 1  },
        { 16, 15 },
        { 12, 12 },
        { 16, 8  },
        { 16, 16 },
        { 12, 11 },
        { 4,  2  }
    };
    int step_id = 0;
    for (auto [width, committed] : schedule) {
        fill_inputs(width, 5000 + step_id * 10000);
        ple_dilated_conv_add_kernel<<<kHCDim / 256, 256>>>(d_cap_ple, d_ple_gated, d_ple_w, ref_s[0].ple,
                                                           (width > 1) ? d_ple_bak : nullptr, d_ple_res_r, width, true);
        ple_dilated_conv_add_kernel<<<kHCDim / 256, 256>>>(d_cap_ple, d_ple_gated, d_ple_w, def_s[0].ple, nullptr,
                                                           d_ple_res_d, width, false);
        for (int l = 0; l < L; ++l) {
            const float * l_qkv = d_cap_qkv + size_t(l) * MaxCapRows * 12288;
            float *       l_c   = d_cap_conv + size_t(l) * MaxCapRows * 8192;
            const float * l_ba  = d_cap_ba + size_t(l) * MaxCapRows * 64;
            qwen4_gdn_conv_norm_kernel<MaxCapRows>
                <<<64, 128>>>(l_qkv, d_conv_w + size_t(l) * 8192 * 4, ref_s[0].conv + size_t(l) * c_sz,
                              (width > 1) ? (d_conv_bak + size_t(l) * snaps * c_sz) : nullptr, l_c, width, true, eps);
            qwen4_gdn_recur_sigmoid_quant_kernel<MaxCapRows><<<32, 512>>>(
                l_c, l_qkv, l_ba, d_dt + l * 32, d_da + l * 32, d_nw + l * 128, ref_s[0].gdn + size_t(l) * g_sz,
                (width > 1) ? (d_gdn_bak + size_t(l) * snaps * g_sz) : nullptr, d_oq8_r, d_od_r, width, true, eps);
            GDNRingRef ring{ def_s[0].rk + size_t(l) * kRingKLayerFloats, def_s[0].rv + size_t(l) * kRingVLayerFloats,
                             def_s[0].rgb + size_t(l) * kRingGBLayerFloats, def_s[0].rcnt + size_t(l) * 32 };
            if (width > 8) {
                qwen4_gdn_conv_norm_kernel<16><<<64, 128>>>(l_qkv, d_conv_w + size_t(l) * 8192 * 4,
                                                            def_s[0].conv + size_t(l) * c_sz, nullptr, l_c, width,
                                                            false, eps);
                qwen4_gdn_recur_sigmoid_quant_kernel<16>
                    <<<32, 512>>>(l_c, l_qkv, l_ba, d_dt + l * 32, d_da + l * 32, d_nw + l * 128,
                                  def_s[0].gdn + size_t(l) * g_sz, nullptr, d_oq8_d, d_od_d, width, false, eps, ring);
            } else {
                qwen4_gdn_conv_norm_kernel<8><<<64, 128>>>(l_qkv, d_conv_w + size_t(l) * 8192 * 4,
                                                           def_s[0].conv + size_t(l) * c_sz, nullptr, l_c, width, false,
                                                           eps);
                qwen4_gdn_recur_sigmoid_quant_kernel<8, 1024>
                    <<<32, 1024>>>(l_c, l_qkv, l_ba, d_dt + l * 32, d_da + l * 32, d_nw + l * 128,
                                   def_s[0].gdn + size_t(l) * g_sz, nullptr, d_oq8_d, d_od_d, width, false, eps, ring);
            }
            std::vector<int8_t> qr(width * 4096), qd(width * 4096);
            std::vector<float>  dr(width * 128), dd(width * 128);
            check_hip(hipMemcpy(qr.data(), d_oq8_r, qr.size(), hipMemcpyDeviceToHost), "qr");
            check_hip(hipMemcpy(qd.data(), d_oq8_d, qd.size(), hipMemcpyDeviceToHost), "qd");
            check_hip(hipMemcpy(dr.data(), d_od_r, dr.size() * 4, hipMemcpyDeviceToHost), "dr");
            check_hip(hipMemcpy(dd.data(), d_od_d, dd.size() * 4, hipMemcpyDeviceToHost), "dd");
            if (qr != qd || dr != dd) {
                throw std::runtime_error("deferred GDN Q8 output mismatch at step " + std::to_string(step_id));
            }
        }
        std::vector<float> pr(width * kHCDim), pd(width * kHCDim);
        check_hip(hipMemcpy(pr.data(), d_ple_res_r, pr.size() * 4, hipMemcpyDeviceToHost), "pr");
        check_hip(hipMemcpy(pd.data(), d_ple_res_d, pd.size() * 4, hipMemcpyDeviceToHost), "pd");
        if (pr != pd) {
            throw std::runtime_error("deferred PLE output mismatch at step " + std::to_string(step_id));
        }

        if (committed < width) {
            SnapshotTable tab{};
            tab.n_gdn = L;
            for (int l = 0; l < L; ++l) {
                tab.gdn[l]      = ref_s[0].gdn + size_t(l) * g_sz;
                tab.gdn_bak[l]  = d_gdn_bak + size_t(l) * snaps * g_sz;
                tab.conv[l]     = ref_s[0].conv + size_t(l) * c_sz;
                tab.conv_bak[l] = d_conv_bak + size_t(l) * snaps * c_sz;
            }
            tab.ple     = ref_s[0].ple;
            tab.ple_bak = d_ple_bak;
            qwen4_restore_snapshot_kernel<<<dim3(64, L + 1), 256>>>(tab, committed - 1);
        }
        GdnCommitParams cp{};
        cp.n_spans       = 1;
        cp.n_gdn_layers  = L;
        cp.cap_rows      = MaxCapRows;
        cp.gdn_state[0]  = def_s[0].gdn;
        cp.conv_hist[0]  = def_s[0].conv;
        cp.ring_k[0]     = def_s[0].rk;
        cp.ring_v[0]     = def_s[0].rv;
        cp.ring_gb[0]    = def_s[0].rgb;
        cp.ring_cnt[0]   = def_s[0].rcnt;
        cp.ple_hist[0]   = def_s[0].ple;
        cp.row_offset[0] = 0;
        cp.committed[0]  = committed;
        qwen4_gdn_commit_fused_kernel<<<dim3(4, L + 1), 256>>>(cp, d_cap_qkv, d_cap_conv, d_cap_ba, d_dt, d_da,
                                                               d_cap_ple);
        if (committed == 7) {
            // Three pending entries plus seven accepted rows overflow the ring.
            // Compare before another verify can obscure an incorrect replay.
            verify_slot_parity(0, "overflow with rejected tail");
        }
        ++step_id;
    }
    verify_slot_parity(0, "single-slot wide schedule");

    // Part B: Multi-slot heterogeneous spans (4 slots, widths {2,4,3,1}, multi-cycle + AR GDNHistories transition).
    init_slots(9000);
    const int widths[S]   = { 2, 4, 3, 1 };
    const int acc_c[][S]  = {
        { 1, 2, 3, 1 },
        { 2, 4, 1, 1 },
        { 1, 3, 2, 1 },
        { 2, 1, 2, 1 },
        { 2, 4, 3, 1 },
        { 1, 3, 1, 1 },
        { 2, 2, 3, 1 },
        { 2, 4, 3, 1 },
        { 2, 1, 2, 1 }
    };
    const int tot_rows = 10;
    int       pending[S]{};
    for (int cyc = 0; cyc < int(std::size(acc_c)); ++cyc) {
        fill_inputs(tot_rows, 50000 + cyc * 10000);
        int off = 0;
        for (int s = 0; s < S; ++s) {
            ple_dilated_conv_add_kernel<<<kHCDim / 256, 256>>>(
                d_cap_ple + off * kHCDim, d_ple_gated + off * kHCDim, d_ple_w, ref_s[s].ple,
                (widths[s] > 1) ? d_ple_bak : nullptr, d_ple_res_r + off * kHCDim, widths[s], true);
            ple_dilated_conv_add_kernel<<<kHCDim / 256, 256>>>(d_cap_ple + off * kHCDim, d_ple_gated + off * kHCDim,
                                                               d_ple_w, def_s[s].ple, nullptr,
                                                               d_ple_res_d + off * kHCDim, widths[s], false);
            if (acc_c[cyc][s] < widths[s]) {
                SnapshotTable ptab{};
                ptab.ple     = ref_s[s].ple;
                ptab.ple_bak = d_ple_bak;
                qwen4_restore_snapshot_kernel<<<dim3(64, 1), 256>>>(ptab, acc_c[cyc][s] - 1);
            }
            off += widths[s];
        }
        for (int l = 0; l < L; ++l) {
            const float * l_qkv = d_cap_qkv + size_t(l) * MaxCapRows * 12288;
            float *       l_c   = d_cap_conv + size_t(l) * MaxCapRows * 8192;
            const float * l_ba  = d_cap_ba + size_t(l) * MaxCapRows * 64;
            int           roff  = 0;
            for (int s = 0; s < S; ++s) {
                qwen4_gdn_conv_norm_kernel<<<64, 128>>>(l_qkv + size_t(roff) * 12288, d_conv_w + size_t(l) * 8192 * 4,
                                                        ref_s[s].conv + size_t(l) * c_sz,
                                                        (widths[s] > 1) ? (d_conv_bak + size_t(l) * 7 * c_sz) : nullptr,
                                                        l_c + size_t(roff) * 8192, widths[s], true, eps);
                qwen4_gdn_recur_sigmoid_quant_kernel<4, 1024>
                    <<<32, 1024>>>(l_c + size_t(roff) * 8192, l_qkv + size_t(roff) * 12288, l_ba + size_t(roff) * 64,
                                   d_dt + l * 32, d_da + l * 32, d_nw + l * 128, ref_s[s].gdn + size_t(l) * g_sz,
                                   (widths[s] > 1) ? (d_gdn_bak + size_t(l) * 7 * g_sz) : nullptr,
                                   d_oq8_r + size_t(roff) * 4096, d_od_r + size_t(roff) * 128, widths[s], true, eps);
                if (acc_c[cyc][s] < widths[s]) {
                    SnapshotTable tab{};
                    tab.n_gdn       = 1;
                    tab.gdn[0]      = ref_s[s].gdn + size_t(l) * g_sz;
                    tab.gdn_bak[0]  = d_gdn_bak + size_t(l) * 7 * g_sz;
                    tab.conv[0]     = ref_s[s].conv + size_t(l) * c_sz;
                    tab.conv_bak[0] = d_conv_bak + size_t(l) * 7 * c_sz;
                    qwen4_restore_snapshot_kernel<<<dim3(64, 1), 256>>>(tab, acc_c[cyc][s] - 1);
                }
                roff += widths[s];
            }
            GDNMultiSpan ms{};
            roff = 0;
            for (int s = 0; s < S; ++s) {
                ms.conv_hist[s]  = def_s[s].conv + size_t(l) * c_sz;
                ms.gdn_state[s]  = def_s[s].gdn + size_t(l) * g_sz;
                ms.ring_k[s]     = def_s[s].rk + size_t(l) * kRingKLayerFloats;
                ms.ring_v[s]     = def_s[s].rv + size_t(l) * kRingVLayerFloats;
                ms.ring_gb[s]    = def_s[s].rgb + size_t(l) * kRingGBLayerFloats;
                ms.ring_cnt[s]   = def_s[s].rcnt + size_t(l) * 32;
                ms.row_offset[s] = roff;
                ms.rows[s]       = widths[s];
                roff += widths[s];
            }
            qwen4_gdn_conv_norm_kernel<<<dim3(64, S), 128>>>(l_qkv, d_conv_w + size_t(l) * 8192 * 4, ms, nullptr, l_c,
                                                             0, false, eps);
            qwen4_gdn_recur_sigmoid_quant_kernel<<<dim3(32, S), 512>>>(l_c, l_qkv, l_ba, d_dt + l * 32, d_da + l * 32,
                                                                       d_nw + l * 128, ms, nullptr, d_oq8_d, d_od_d, 0,
                                                                       false, eps);
            std::vector<int8_t> qr(tot_rows * 4096), qd(tot_rows * 4096);
            std::vector<float>  dr(tot_rows * 128), dd(tot_rows * 128);
            check_hip(hipMemcpy(qr.data(), d_oq8_r, qr.size(), hipMemcpyDeviceToHost), "mqr");
            check_hip(hipMemcpy(qd.data(), d_oq8_d, qd.size(), hipMemcpyDeviceToHost), "mqd");
            check_hip(hipMemcpy(dr.data(), d_od_r, dr.size() * 4, hipMemcpyDeviceToHost), "mdr");
            check_hip(hipMemcpy(dd.data(), d_od_d, dd.size() * 4, hipMemcpyDeviceToHost), "mdd");
            if (qr != qd || dr != dd) {
                throw std::runtime_error("multi-slot deferred GDN Q8 mismatch at cycle " + std::to_string(cyc));
            }
        }
        GdnCommitParams cp{};
        cp.n_spans      = S;
        cp.n_gdn_layers = L;
        cp.cap_rows     = MaxCapRows;
        int roff        = 0;
        for (int s = 0; s < S; ++s) {
            cp.gdn_state[s]  = def_s[s].gdn;
            cp.conv_hist[s]  = def_s[s].conv;
            cp.ring_k[s]     = def_s[s].rk;
            cp.ring_v[s]     = def_s[s].rv;
            cp.ring_gb[s]    = def_s[s].rgb;
            cp.ring_cnt[s]   = def_s[s].rcnt;
            cp.ple_hist[s]   = def_s[s].ple;
            cp.row_offset[s] = roff;
            cp.committed[s]  = acc_c[cyc][s];
            roff += widths[s];
        }
        qwen4_gdn_commit_fused_kernel<<<dim3(4, S * L + S), 256>>>(cp, d_cap_qkv, d_cap_conv, d_cap_ba, d_dt, d_da,
                                                                   d_cap_ple);
        for (int s = 0; s < S; ++s) {
            if (pending[s] + widths[s] > kGdnRingCap) {
                pending[s] = 0;
            }
            pending[s] += acc_c[cyc][s];
            int counts[L * 32];
            check_hip(hipMemcpy(counts, def_s[s].rcnt, sizeof(counts), hipMemcpyDeviceToHost), "span counts");
            for (int count : counts) {
                if (count != pending[s]) {
                    throw std::runtime_error("GDN span ring count mismatch at cycle " + std::to_string(cyc));
                }
            }
        }
    }

    // Transition all 4 slots into independent AR (GDNHistories) without explicit flush!
    fill_inputs(S, 99999);
    for (int l = 0; l < L; ++l) {
        const float * l_qkv = d_cap_qkv + size_t(l) * MaxCapRows * 12288;
        float *       l_c   = d_cap_conv + size_t(l) * MaxCapRows * 8192;
        const float * l_ba  = d_cap_ba + size_t(l) * MaxCapRows * 64;
        GDNHistories  rc{}, rg{}, dc{}, dg{};
        for (int s = 0; s < S; ++s) {
            rc.rows[s]     = ref_s[s].conv + size_t(l) * c_sz;
            rg.rows[s]     = ref_s[s].gdn + size_t(l) * g_sz;
            dc.rows[s]     = def_s[s].conv + size_t(l) * c_sz;
            dg.rows[s]     = def_s[s].gdn + size_t(l) * g_sz;
            dg.ring_k[s]   = def_s[s].rk + size_t(l) * kRingKLayerFloats;
            dg.ring_v[s]   = def_s[s].rv + size_t(l) * kRingVLayerFloats;
            dg.ring_gb[s]  = def_s[s].rgb + size_t(l) * kRingGBLayerFloats;
            dg.ring_cnt[s] = def_s[s].rcnt + size_t(l) * 32;
        }
        qwen4_gdn_conv_norm_kernel<<<dim3(64, S), 128>>>(l_qkv, d_conv_w + size_t(l) * 8192 * 4, rc, nullptr, l_c, 1,
                                                         true, eps);
        qwen4_gdn_recur_sigmoid_quant_kernel<<<dim3(32, S), 512>>>(
            l_c, l_qkv, l_ba, d_dt + l * 32, d_da + l * 32, d_nw + l * 128, rg, nullptr, d_oq8_r, d_od_r, 1, true, eps);
        qwen4_gdn_conv_norm_kernel<<<dim3(64, S), 128>>>(l_qkv, d_conv_w + size_t(l) * 8192 * 4, dc, nullptr, l_c, 1,
                                                         true, eps);
        qwen4_gdn_recur_sigmoid_quant_kernel<<<dim3(32, S), 512>>>(
            l_c, l_qkv, l_ba, d_dt + l * 32, d_da + l * 32, d_nw + l * 128, dg, nullptr, d_oq8_d, d_od_d, 1, true, eps);
        std::vector<int8_t> qr(S * 4096), qd(S * 4096);
        std::vector<float>  dr(S * 128), dd(S * 128);
        check_hip(hipMemcpy(qr.data(), d_oq8_r, qr.size(), hipMemcpyDeviceToHost), "aqr");
        check_hip(hipMemcpy(qd.data(), d_oq8_d, qd.size(), hipMemcpyDeviceToHost), "aqd");
        check_hip(hipMemcpy(dr.data(), d_od_r, dr.size() * 4, hipMemcpyDeviceToHost), "adr");
        check_hip(hipMemcpy(dd.data(), d_od_d, dd.size() * 4, hipMemcpyDeviceToHost), "add");
        if (qr != qd || dr != dd) {
            throw std::runtime_error("multi-slot AR transition Q8 mismatch");
        }
    }
    for (int s = 0; s < S; ++s) {
        verify_slot_parity(s, "multi-slot + AR transition");
        std::vector<int> hcnt(L * 32);
        check_hip(hipMemcpy(hcnt.data(), def_s[s].rcnt, hcnt.size() * 4, hipMemcpyDeviceToHost), "rcnt check");
        for (int v : hcnt) {
            if (v != 0) {
                throw std::runtime_error("ring_cnt not cleared after AR transition");
            }
        }
    }
    std::printf("deferred_gdn_commit (up to 16 rows + lazy/overflow flush + 4-slot multi-span + AR): 0-ULP PASS\n");

    for (int s = 0; s < S; ++s) {
        check_hip(hipFree(ref_s[s].gdn), "f");
        check_hip(hipFree(ref_s[s].conv), "f");
        check_hip(hipFree(ref_s[s].ple), "f");
        check_hip(hipFree(def_s[s].gdn), "f");
        check_hip(hipFree(def_s[s].conv), "f");
        check_hip(hipFree(def_s[s].ple), "f");
        check_hip(hipFree(def_s[s].rk), "f");
        check_hip(hipFree(def_s[s].rv), "f");
        check_hip(hipFree(def_s[s].rgb), "f");
        check_hip(hipFree(def_s[s].rcnt), "f");
    }
    check_hip(hipFree(d_conv_w), "f");
    check_hip(hipFree(d_dt), "f");
    check_hip(hipFree(d_da), "f");
    check_hip(hipFree(d_nw), "f");
    check_hip(hipFree(d_ple_w), "f");
    check_hip(hipFree(d_gdn_bak), "f");
    check_hip(hipFree(d_conv_bak), "f");
    check_hip(hipFree(d_ple_bak), "f");
    check_hip(hipFree(d_cap_qkv), "f");
    check_hip(hipFree(d_cap_conv), "f");
    check_hip(hipFree(d_cap_ba), "f");
    check_hip(hipFree(d_cap_ple), "f");
    check_hip(hipFree(d_ple_gated), "f");
    check_hip(hipFree(d_ple_res_r), "f");
    check_hip(hipFree(d_ple_res_d), "f");
    check_hip(hipFree(d_oq8_r), "f");
    check_hip(hipFree(d_oq8_d), "f");
    check_hip(hipFree(d_od_r), "f");
    check_hip(hipFree(d_od_d), "f");
}

void test_argmax_prob() {
    constexpr int      rows = 4, n = 65536, parts = 128;
    std::vector<float> logits(size_t(rows) * n);
    std::vector<int>   ref_id(rows);
    std::vector<float> ref_prob(rows);
    for (int r = 0; r < rows; ++r) {
        double mx = -1e300;
        int    id = 0;
        for (int i = 0; i < n; ++i) {
            float v = 2.0f * det(r * 100003 + i * 7 + 3);
            if (i == 12345 + r * 111) {
                v = 11.5f + float(r);
            }
            logits[size_t(r) * n + i] = v;
            if (double(v) > mx) {
                mx = double(v);
                id = i;
            }
        }
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            sum += std::exp(double(logits[size_t(r) * n + i]) - mx);
        }
        ref_id[r]   = id;
        ref_prob[r] = float(1.0 / sum);
    }
    float *d_l = nullptr, *d_pv = nullptr, *d_ps = nullptr, *d_pr = nullptr;
    int *  d_pi = nullptr, *d_id = nullptr;
    check_hip(hipMalloc(&d_l, logits.size() * 4), "al");
    check_hip(hipMalloc(&d_pv, rows * parts * 4), "apv");
    check_hip(hipMalloc(&d_ps, rows * parts * 4), "aps");
    check_hip(hipMalloc(&d_pi, rows * parts * 4), "api");
    check_hip(hipMalloc(&d_id, rows * 4), "aid");
    check_hip(hipMalloc(&d_pr, rows * 4), "apr");
    check_hip(hipMemcpy(d_l, logits.data(), logits.size() * 4, hipMemcpyHostToDevice), "al h2d");
    qwen4_argmax_stage1_kernel<true><<<dim3(parts, rows), 256>>>(d_l, d_pv, d_pi, n, nullptr, 0, d_ps);
    qwen4_argmax_stage2_kernel<true><<<rows, 256>>>(d_pv, d_pi, d_id, parts, d_ps, d_pr);
    std::vector<int>   got_id(rows);
    std::vector<float> got_pr(rows);
    check_hip(hipMemcpy(got_id.data(), d_id, rows * 4, hipMemcpyDeviceToHost), "aid d2h");
    check_hip(hipMemcpy(got_pr.data(), d_pr, rows * 4, hipMemcpyDeviceToHost), "apr d2h");
    for (int r = 0; r < rows; ++r) {
        if (got_id[r] != ref_id[r] || std::fabs(got_pr[r] - ref_prob[r]) > 1e-5f) {
            throw std::runtime_error("argmax_prob mismatch at row " + std::to_string(r));
        }
    }
    std::printf("argmax_prob (65536 vocab x 4 rows): PASS (p0=%.6f)\n", got_pr[0]);
    check_hip(hipFree(d_l), "f");
    check_hip(hipFree(d_pv), "f");
    check_hip(hipFree(d_ps), "f");
    check_hip(hipFree(d_pi), "f");
    check_hip(hipFree(d_id), "f");
    check_hip(hipFree(d_pr), "f");
}

void test_hc_up_collapse_wmma_wide() {
    constexpr int        kMaxW = 16;
    std::vector<uint8_t> h_wup_q8(size_t(kHCDim) * (kHCLowRank / 32) * 34);
    for (int r = 0; r < kHCDim; ++r) {
        for (int g = 0; g < 8; ++g) {
            float vals[32], mx = 0.0f;
            for (int k = 0; k < 32; ++k) {
                vals[k] = det((r * 256 + g * 32 + k) * 3 + 17) * 0.25f;
                mx      = std::max(mx, std::fabs(vals[k]));
            }
            const __half   dh = __float2half_rn(mx / 127.0f);
            const float    df = __half2float(dh);
            const uint16_t hb = __half_as_ushort(dh);
            uint8_t *      p  = h_wup_q8.data() + (size_t(r) * 8 + g) * 34;
            p[0]              = uint8_t(hb & 0xFFu);
            p[1]              = uint8_t(hb >> 8);
            for (int k = 0; k < 32; ++k) {
                const int8_t q = (df > 0.0f) ? int8_t(std::round(vals[k] / df)) : 0;
                p[2 + k]       = uint8_t(q);
            }
        }
    }
    std::vector<float> h_xn(size_t(kMaxW) * kHCDim), h_lo_in(size_t(kMaxW) * kHCDownRows);
    for (size_t i = 0; i < h_xn.size(); ++i) {
        h_xn[i] = det(int(i) * 5 + 23) * 0.75f;
    }
    for (size_t i = 0; i < h_lo_in.size(); ++i) {
        h_lo_in[i] = det(int(i) * 11 + 31) * 2.0f;
    }
    // Exercise an exact-zero low-rank group on row 0.
    std::fill_n(h_lo_in.begin(), 32, 0.0f);

    void *   d_wup = nullptr;
    float *  d_xn = nullptr, *d_lo_in = nullptr, *d_lo_d = nullptr;
    int8_t * d_lo_q8 = nullptr;
    float *  d_ref_m = nullptr, *d_ref_d = nullptr, *d_got_m = nullptr, *d_got_d = nullptr;
    int8_t * d_ref_q = nullptr, *d_got_q = nullptr;
    check_hip(hipMalloc(&d_wup, h_wup_q8.size()), "wmma wup");
    check_hip(hipMemcpy(d_wup, h_wup_q8.data(), h_wup_q8.size(), hipMemcpyHostToDevice), "wmma wup h2d");
    check_hip(hipMalloc(&d_xn, h_xn.size() * 4), "wmma xn");
    check_hip(hipMemcpy(d_xn, h_xn.data(), h_xn.size() * 4, hipMemcpyHostToDevice), "wmma xn h2d");
    check_hip(hipMalloc(&d_lo_in, h_lo_in.size() * 4), "wmma lo_in");
    check_hip(hipMemcpy(d_lo_in, h_lo_in.data(), h_lo_in.size() * 4, hipMemcpyHostToDevice), "wmma lo_in h2d");
    check_hip(hipMalloc(&d_lo_q8, size_t(kMaxW) * kHCLowRank), "wmma lo_q8");
    check_hip(hipMalloc(&d_lo_d, size_t(kMaxW) * 8 * 4), "wmma lo_d");
    check_hip(hipMalloc(&d_ref_m, size_t(kMaxW) * kDim * 4), "wmma ref_m");
    check_hip(hipMalloc(&d_ref_q, size_t(kMaxW) * kDim), "wmma ref_q");
    check_hip(hipMalloc(&d_ref_d, size_t(kMaxW) * (kDim / 32) * 4), "wmma ref_d");
    check_hip(hipMalloc(&d_got_m, size_t(kMaxW) * kDim * 4), "wmma got_m");
    check_hip(hipMalloc(&d_got_q, size_t(kMaxW) * kDim), "wmma got_q");
    check_hip(hipMalloc(&d_got_d, size_t(kMaxW) * (kDim / 32) * 4), "wmma got_d");

    hc_down_post_kernel<<<kMaxW, 256>>>(d_lo_in, d_lo_q8, d_lo_d, nullptr, nullptr, kHCDownRows, kMaxW);
    check_hip(hipDeviceSynchronize(), "wmma down_post");

    Matrix m_q8{ d_wup, 8, kHCLowRank, kHCDim, 1, h_wup_q8.size() };
    void * d_rq8 = nullptr, *d_mq4 = nullptr;
    size_t b_rq8 = 0, b_mq4 = 0;
    Matrix m_rq8 = repack::repack_q8_matrix(m_q8, repack::TypeRQ8, d_rq8, b_rq8);
    Matrix m_mq4 = repack::repack_q8_matrix(m_q8, repack::TypeMQ4, d_mq4, b_mq4);

    auto run_type = [&](auto type_tag, const char * label, Matrix mat) {
        constexpr int Type      = decltype(type_tag)::value;
        double        worst_snr = 999.0;
        float         worst_err = 0.0f;
        for (int w = 1; w <= kMaxW; ++w) {
            const size_t n_m = size_t(w) * kDim;
            const size_t n_d = size_t(w) * (kDim / 32);
            check_hip(hipMemset(d_ref_m, 0xff, n_m * 4), "poison ref_m");
            check_hip(hipMemset(d_ref_q, 0xff, n_m), "poison ref_q");
            check_hip(hipMemset(d_ref_d, 0xff, n_d * 4), "poison ref_d");
            hc_up_collapse_decode_kernel<Type>
                <<<dim3(kDim / 32, (w + 3) / 4), 256>>>(mat, d_lo_q8, d_lo_d, d_xn, d_ref_m, d_ref_q, d_ref_d, w);

            std::vector<float>  ref_m(n_m), got_m(n_m);
            std::vector<int8_t> ref_q(n_m), got_q(n_m);
            std::vector<float>  ref_d(n_d), got_d(n_d);
            check_hip(hipMemcpy(ref_m.data(), d_ref_m, n_m * 4, hipMemcpyDeviceToHost), "ref_m d2h");
            check_hip(hipMemcpy(ref_q.data(), d_ref_q, n_m, hipMemcpyDeviceToHost), "ref_q d2h");
            check_hip(hipMemcpy(ref_d.data(), d_ref_d, n_d * 4, hipMemcpyDeviceToHost), "ref_d d2h");

            auto verify_variant = [&](auto max_t_tag, auto full) {
                constexpr int MaxT = decltype(max_t_tag)::value;
                const dim3    grid(kDim / 32 * (decltype(full)::value > 8 ? 2 : 1), 1);
                check_hip(hipMemset(d_got_m, 0xff, n_m * 4), "poison got_m");
                check_hip(hipMemset(d_got_q, 0xff, n_m), "poison got_q");
                check_hip(hipMemset(d_got_d, 0xff, n_d * 4), "poison got_d");
                hc_up_collapse_wmma_kernel<Type, MaxT, decltype(full)::value>
                    <<<grid, 256>>>(mat, d_lo_q8, d_lo_d, d_xn, d_got_m, d_got_q, d_got_d, w);
                check_hip(hipMemcpy(got_m.data(), d_got_m, n_m * 4, hipMemcpyDeviceToHost), "got_m d2h");
                check_hip(hipMemcpy(got_q.data(), d_got_q, n_m, hipMemcpyDeviceToHost), "got_q d2h");
                check_hip(hipMemcpy(got_d.data(), d_got_d, n_d * 4, hipMemcpyDeviceToHost), "got_d d2h");

                float        err = 0.0f;
                const double snr = snr_db(ref_m, got_m, err);
                const double eff = (err == 0.0f) ? 200.0 : snr;
                worst_snr        = std::min(worst_snr, eff);
                worst_err        = std::max(worst_err, err);
                if (eff < 140.0 || err != 0.0f) {
                    throw std::runtime_error(std::string("hc_up_wmma exactness failure ") + label +
                                             " w=" + std::to_string(w) + " MaxT=" + std::to_string(MaxT) +
                                             " snr=" + std::to_string(eff) + " err=" + std::to_string(err));
                }
                if (got_q != ref_q || got_d != ref_d) {
                    throw std::runtime_error(std::string("hc_up_wmma Q8 mismatch ") + label +
                                             " w=" + std::to_string(w) + " MaxT=" + std::to_string(MaxT));
                }
                // Verify null mixed (Q8-only) and null mixed_q8 (FP32-only) paths.
                if (w == 8 || w == 12 || w == 16) {
                    check_hip(hipMemset(d_got_q, 0xff, n_m), "poison got_q null_m");
                    check_hip(hipMemset(d_got_d, 0xff, n_d * 4), "poison got_d null_m");
                    hc_up_collapse_wmma_kernel<Type, MaxT, decltype(full)::value>
                        <<<grid, 256>>>(mat, d_lo_q8, d_lo_d, d_xn, nullptr, d_got_q, d_got_d, w);
                    check_hip(hipMemcpy(got_q.data(), d_got_q, n_m, hipMemcpyDeviceToHost), "got_q null_m d2h");
                    check_hip(hipMemcpy(got_d.data(), d_got_d, n_d * 4, hipMemcpyDeviceToHost), "got_d null_m d2h");
                    if (got_q != ref_q || got_d != ref_d) {
                        throw std::runtime_error(std::string("hc_up_wmma null mixed mismatch ") + label);
                    }
                    check_hip(hipMemset(d_got_m, 0xff, n_m * 4), "poison got_m null_q");
                    hc_up_collapse_wmma_kernel<Type, MaxT, decltype(full)::value>
                        <<<grid, 256>>>(mat, d_lo_q8, d_lo_d, d_xn, d_got_m, nullptr, nullptr, w);
                    std::vector<float> got_m2(n_m);
                    check_hip(hipMemcpy(got_m2.data(), d_got_m, n_m * 4, hipMemcpyDeviceToHost), "got_m2 d2h");
                    if (got_m2 != got_m) {
                        throw std::runtime_error(std::string("hc_up_wmma null q8 mismatch ") + label);
                    }
                }
            };
            if (w <= 8) {
                verify_variant(std::integral_constant<int, 8>{}, std::integral_constant<int, 0>{});
            }
            if constexpr (Type == 8) {
                if (w == 8) {
                    verify_variant(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
                } else if (w == 12) {
                    verify_variant(std::integral_constant<int, 8>{}, std::integral_constant<int, 12>{});
                } else if (w == 16) {
                    verify_variant(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{});
                }
            }
            verify_variant(std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});
        }
        std::printf("hc_up_collapse_wmma[%s] widths 1..16: min_snr=%.2f dB max_err=%.3e (exact Q8)\n", label, worst_snr,
                    worst_err);
    };

    run_type(std::integral_constant<int, 8>{}, "Q8_0", m_q8);
    run_type(std::integral_constant<int, 101>{}, "RQ8", m_rq8);
    run_type(std::integral_constant<int, 100>{}, "MQ4", m_mq4);

    (void) hipFree(d_wup);
    (void) hipFree(d_xn);
    (void) hipFree(d_lo_in);
    (void) hipFree(d_lo_q8);
    (void) hipFree(d_lo_d);
    (void) hipFree(d_ref_m);
    (void) hipFree(d_ref_q);
    (void) hipFree(d_ref_d);
    (void) hipFree(d_got_m);
    (void) hipFree(d_got_q);
    (void) hipFree(d_got_d);
    (void) hipFree(d_rq8);
    (void) hipFree(d_mq4);
}

void test_compact_mtp_q4_0_head() {
    // 320 source Q6_K rows, K = 2048; compact shortlist keeps 200 prefix + 100 tail (skip = 20 -> 300 rows, non-128 multiple!).
    constexpr int src_rows    = 320;
    constexpr int prefix_rows = 200;
    constexpr int skip_rows   = 20;
    constexpr int total_rows  = 300;
    constexpr int cols        = 2048;
    constexpr int n_sb        = cols / 256;

    std::vector<uint8_t> h_q6k(size_t(src_rows) * n_sb * 210);
    for (int r = 0; r < src_rows; ++r) {
        for (int sb = 0; sb < n_sb; ++sb) {
            auto * p = h_q6k.data() + (size_t(r) * n_sb + sb) * 210;
            for (int i = 0; i < 128; ++i) {
                p[i] = static_cast<uint8_t>((r * 37 + sb * 13 + i * 19 + 7) & 0xFF);
            }
            for (int i = 0; i < 64; ++i) {
                p[128 + i] = static_cast<uint8_t>((r * 53 + sb * 29 + i * 11 + 3) & 0xFF);
            }
            for (int i = 0; i < 16; ++i) {
                int s      = ((r * 7 + sb * 5 + i * 3) % 25) - 12;
                p[192 + i] = static_cast<uint8_t>(int8_t(s));
            }
            const __half   dh = __float2half_rn(0.005f + 0.001f * float((r + sb) % 7));
            const uint16_t hb = __half_as_ushort(dh);
            std::memcpy(p + 208, &hb, 2);
        }
    }

    // Independent CPU reference for Q6_K -> split-scale Q4_0 conversion
    std::vector<uint8_t> ref_q4(size_t(total_rows) * 1152, 0);
    std::vector<float>   q4_dequant(size_t(total_rows) * cols, 0.0f);
    for (int r = 0; r < total_rows; ++r) {
        const int sr = (r < prefix_rows) ? r : (r + skip_rows);
        for (int b = 0; b < 64; ++b) {
            const int       sb    = b >> 3;
            const int       grp   = b & 7;
            const uint8_t * sbp   = h_q6k.data() + (size_t(sr) * n_sb + sb) * 210;
            const int       h     = grp >> 2;
            const int       gm4   = grp & 3;
            const uint8_t * ql    = sbp + h * 64 + (gm4 & 1) * 32;
            const int       ql_sh = (gm4 >> 1) * 4;
            const uint8_t * qh    = sbp + 128 + h * 32;
            const int       qh_sh = gm4 * 2;
            uint16_t        dh16;
            std::memcpy(&dh16, sbp + 208, 2);
            const float d_sb = __half2float(__ushort_as_half(dh16));
            const float sc0  = float(int8_t(sbp[192 + 2 * grp])) * d_sb;
            const float sc1  = float(int8_t(sbp[192 + 2 * grp + 1])) * d_sb;
            float       v[32];
            float       hi = -3.0e38f, lo = 3.0e38f;
            for (int j = 0; j < 32; ++j) {
                const int q6 = int((ql[j] >> ql_sh) & 0x0Fu) | (int((qh[j] >> qh_sh) & 0x03u) << 4);
                v[j]         = float(q6 - 32) * (j < 16 ? sc0 : sc1);
                hi           = std::fmax(hi, v[j]);
                lo           = std::fmin(lo, v[j]);
            }
            const float  m    = (hi >= -lo) ? hi : lo;
            const __half dh   = __float2half_rn(m / -8.0f);
            const float  dh_f = __half2float(dh);
            const float  id   = (dh_f != 0.0f) ? (1.0f / dh_f) : 0.0f;
            uint8_t *    dst  = ref_q4.data() + size_t(r) * 1152;
            for (int j = 0; j < 16; ++j) {
                const int q_lo          = int(std::fmin(std::fmax(std::fma(v[j], id, 8.5f), 0.0f), 15.0f));
                const int q_hi          = int(std::fmin(std::fmax(std::fma(v[j + 16], id, 8.5f), 0.0f), 15.0f));
                dst[size_t(b) * 16 + j] = static_cast<uint8_t>(q_lo | (q_hi << 4));
                q4_dequant[size_t(r) * cols + b * 32 + j]      = float(q_lo - 8) * dh_f;
                q4_dequant[size_t(r) * cols + b * 32 + j + 16] = float(q_hi - 8) * dh_f;
            }
            const uint16_t hb = __half_as_ushort(dh);
            std::memcpy(dst + 1024 + size_t(b) * 2, &hb, 2);
        }
    }

    uint8_t * d_q6k = nullptr;
    uint8_t * d_q4  = nullptr;
    check_hip(hipMalloc(&d_q6k, h_q6k.size()), "q6k");
    check_hip(hipMalloc(&d_q4, ref_q4.size()), "q4");
    check_hip(hipMemcpy(d_q6k, h_q6k.data(), h_q6k.size(), hipMemcpyHostToDevice), "q6k h2d");
    qwen4_prepare_mtp_q4_0_head_kernel<<<total_rows, 64>>>(d_q6k, d_q4, total_rows, prefix_rows, skip_rows);
    check_hip(hipDeviceSynchronize(), "prep q4 sync");

    std::vector<uint8_t> got_q4(ref_q4.size());
    check_hip(hipMemcpy(got_q4.data(), d_q4, got_q4.size(), hipMemcpyDeviceToHost), "q4 d2h");
    for (size_t i = 0; i < ref_q4.size(); ++i) {
        if (got_q4[i] != ref_q4[i]) {
            throw std::runtime_error("prepare_mtp_q4_0 byte mismatch at " + std::to_string(i));
        }
    }

    // Test fused matvec + online-softmax argmax for T = 1, 2, 3, 4, 6 (including tail special row winners!)
    constexpr int       max_t = 6;
    CompactQ4Head       ch{ d_q4, total_rows, prefix_rows, skip_rows };
    const int           chunks = ch.chunks();
    std::vector<int8_t> h_xq(size_t(max_t) * cols);
    std::vector<float>  h_xd(size_t(max_t) * 64);
    for (int t = 0; t < max_t; ++t) {
        // Align token t with row (t % 2 == 0 ? 37 + 19 * t : 240 + 7 * t) so both prefix and remapped tail win!
        const int target_r = (t % 2 == 0) ? (37 + 19 * t) : (240 + 7 * t);
        for (int b = 0; b < 64; ++b) {
            float mx = 0.0f;
            float xv[32];
            for (int j = 0; j < 32; ++j) {
                xv[j] = 1.5f * q4_dequant[size_t(target_r) * cols + b * 32 + j] +
                        0.02f * det(t * 9973 + b * 131 + j * 17 + 1);
                mx = std::fmax(mx, std::fabs(xv[j]));
            }
            const float dx           = mx / 127.0f;
            h_xd[size_t(t) * 64 + b] = dx;
            for (int j = 0; j < 32; ++j) {
                h_xq[size_t(t) * cols + b * 32 + j] = static_cast<int8_t>(dx > 0.0f ? std::lround(xv[j] / dx) : 0);
            }
        }
    }

    std::vector<int32_t> ref_id(max_t);
    std::vector<float>   ref_prob(max_t);
    for (int t = 0; t < max_t; ++t) {
        std::vector<double> logits(total_rows);
        double              mx = -1e300;
        int32_t             id = 0;
        for (int r = 0; r < total_rows; ++r) {
            double dot = 0.0;
            for (int b = 0; b < 64; ++b) {
                const double dx = double(h_xd[size_t(t) * 64 + b]);
                for (int j = 0; j < 32; ++j) {
                    dot += double(q4_dequant[size_t(r) * cols + b * 32 + j]) *
                           double(h_xq[size_t(t) * cols + b * 32 + j]) * dx;
                }
            }
            logits[r]              = dot;
            const int32_t mapped_r = (r < prefix_rows) ? r : (r + skip_rows);
            if (dot > mx || (dot == mx && mapped_r < id)) {
                mx = dot;
                id = mapped_r;
            }
        }
        double sum = 0.0;
        for (int r = 0; r < total_rows; ++r) {
            sum += std::exp(logits[r] - mx);
        }
        ref_id[t]   = id;
        ref_prob[t] = float(1.0 / sum);
    }

    int8_t * d_xq = nullptr;
    float *  d_xd = nullptr, *d_pv = nullptr, *d_ps = nullptr, *d_pr = nullptr;
    int32_t *d_pi = nullptr, *d_id = nullptr;
    check_hip(hipMalloc(&d_xq, h_xq.size()), "xq");
    check_hip(hipMalloc(&d_xd, h_xd.size() * 4), "xd");
    check_hip(hipMalloc(&d_pv, size_t(max_t) * chunks * 4), "pv");
    check_hip(hipMalloc(&d_ps, size_t(max_t) * chunks * 4), "ps");
    check_hip(hipMalloc(&d_pi, size_t(max_t) * chunks * 4), "pi");
    check_hip(hipMalloc(&d_id, size_t(max_t) * 4), "id");
    check_hip(hipMalloc(&d_pr, size_t(max_t) * 4), "pr");
    check_hip(hipMemcpy(d_xq, h_xq.data(), h_xq.size(), hipMemcpyHostToDevice), "xq h2d");
    check_hip(hipMemcpy(d_xd, h_xd.data(), h_xd.size() * 4, hipMemcpyHostToDevice), "xd h2d");

    // Split the same rows across two independently rounded grids. Reverse
    // their order so the higher-ID range precedes the lower-ID range.
    CompactQ4Head tail{ d_q4 + prefix_rows * 1152, total_rows - prefix_rows, 0, prefix_rows + skip_rows };
    CompactQ4Head prefix{ d_q4, prefix_rows, prefix_rows, 0 };
    for (int t = 0; t <= max_t; ++t) {
        if (t == max_t) {
            check_hip(hipMemset(d_xq, 0, cols), "tie input");
        }
        const int row = t % max_t;
        dispatch_extended_draft(tail, prefix, d_xq + row * cols, d_xd + row * 64, d_pv, d_pi, d_id, nullptr);
        int32_t id;
        check_hip(hipMemcpy(&id, d_id, sizeof(id), hipMemcpyDeviceToHost), "extended draft id");
        if (id != (t == max_t ? 0 : ref_id[t])) {
            throw std::runtime_error("extended draft remap or tie mismatch");
        }
    }
    // Two extra rows in the gap, one sentinel and one out-of-range ID.
    // A flat query should assign equal probability to every valid row.
    const int32_t         extra[] = { 200, -1, 219, src_rows };
    const gungnir::Matrix original{ d_q6k, 14, cols, src_rows };
    check_hip(hipMemcpy(d_pi + chunks, extra, sizeof(extra), hipMemcpyHostToDevice), "extra draft ids");
    qwen4_mtp_q4_0_head_argmax_kernel<1, true><<<chunks, 256>>>(ch, d_xq, d_xd, d_pv, d_pi, d_ps);
    recent_draft_parts<<<1, 128>>>(original, d_xq, d_xd, d_pi + chunks, d_pv + chunks, d_ps + chunks);
    qwen4_argmax_stage2_kernel<true><<<1, 256>>>(d_pv, d_pi, d_id, chunks + 4, d_ps, d_pr);
    int32_t winner;
    float   prob;
    check_hip(hipMemcpy(&winner, d_id, sizeof(winner), hipMemcpyDeviceToHost), "extra draft winner");
    check_hip(hipMemcpy(&prob, d_pr, sizeof(prob), hipMemcpyDeviceToHost), "extra draft probability");
    if (winner != 0 || !(std::fabs(prob - 1.f / (total_rows + 2)) < 1.e-7f)) {
        throw std::runtime_error("recent draft padding or probability mismatch");
    }
    check_hip(hipMemcpy(d_xq, h_xq.data(), cols, hipMemcpyHostToDevice), "restore tie input");
    recent_draft_parts<<<1, 128>>>(original, d_xq, d_xd, d_pi + chunks, d_pv + chunks, d_ps + chunks);
    qwen4_q6k_gemv_kernel<1, true, false, true><<<1, 128>>>(original, d_xq, d_xd, d_pr, d_pi + chunks);
    float scores[4], reference[4];
    check_hip(hipMemcpy(scores, d_pv + chunks, sizeof(scores), hipMemcpyDeviceToHost), "recent scores");
    check_hip(hipMemcpy(reference, d_pr, sizeof(reference), hipMemcpyDeviceToHost), "recent reference");
    for (int i : { 0, 2 }) {
        if (!std::isfinite(scores[i]) || scores[i] != reference[i]) {
            throw std::runtime_error("recent Q6_K score mismatch");
        }
    }

    for (int n : { 1, 2, 3, 4, 6 }) {
        for (int prob_mode = 0; prob_mode < 2; ++prob_mode) {
            if (prob_mode) {
                dispatch_mtp_q4_0_head_argmax<true>(ch, d_xq, d_xd, d_pv, d_pi, d_ps, d_id, d_pr, n, nullptr);
            } else {
                dispatch_mtp_q4_0_head_argmax<false>(ch, d_xq, d_xd, d_pv, d_pi, nullptr, d_id, nullptr, n, nullptr);
            }
            check_hip(hipDeviceSynchronize(), "q4 head sync");
            std::vector<int32_t> got_id(n);
            std::vector<float>   got_pr(n, 0.0f);
            check_hip(hipMemcpy(got_id.data(), d_id, size_t(n) * 4, hipMemcpyDeviceToHost), "id d2h");
            if (prob_mode) {
                check_hip(hipMemcpy(got_pr.data(), d_pr, size_t(n) * 4, hipMemcpyDeviceToHost), "pr d2h");
            }
            for (int t = 0; t < n; ++t) {
                if (got_id[t] != ref_id[t]) {
                    throw std::runtime_error("compact_mtp_q4_0 id mismatch n=" + std::to_string(n) +
                                             " prob=" + std::to_string(prob_mode) + " t=" + std::to_string(t) +
                                             " got=" + std::to_string(got_id[t]) + " ref=" + std::to_string(ref_id[t]));
                }
                if (prob_mode && std::fabs(got_pr[t] - ref_prob[t]) > 1e-4f) {
                    throw std::runtime_error("compact_mtp_q4_0 prob mismatch n=" + std::to_string(n) +
                                             " t=" + std::to_string(t) + " got=" + std::to_string(got_pr[t]) +
                                             " ref=" + std::to_string(ref_prob[t]));
                }
            }
        }
    }
    std::printf("compact_mtp_q4_0_head (prep + T=1,2,3,4,6 + prob + tail-remap): PASS (id0=%d id1=%d p0=%.5f)\n",
                ref_id[0], ref_id[1], ref_prob[0]);
    check_hip(hipFree(d_q6k), "f");
    check_hip(hipFree(d_q4), "f");
    check_hip(hipFree(d_xq), "f");
    check_hip(hipFree(d_xd), "f");
    check_hip(hipFree(d_pv), "f");
    check_hip(hipFree(d_ps), "f");
    check_hip(hipFree(d_pi), "f");
    check_hip(hipFree(d_id), "f");
    check_hip(hipFree(d_pr), "f");
}

}  // namespace

int main() {
    test_gate_words<12>();
    test_gate_words<13>();
    test_routed_gu<12, false>();
    test_routed_gu<12, false, true>();
    test_routed_gu<13, false>();
    test_routed_gu<13, false, true>();
    test_routed_gu<12, true>();
    test_routed_gu<13, true>();
    test_routed_down<13>();
    test_routed_down<14>();
    test_bf16_splitk8_projections();
    test_gated_prefill();
    test_iq4nl_embed_hc();
    test_draft_dense_q5();
    test_hc_draft_q5<1>();
    test_hc_draft_q5<2>();
    test_hc_draft_q5<3>();
    test_hc_draft_q5<4>();
    test_routed_hc_prefill();
    test_hc_fused_mix_combine<1>();
    test_hc_fused_mix_combine<2>();
    test_hc_fused_mix_combine<3>();
    test_hc_fused_mix_combine<4>();
    test_hc_up_collapse_wmma_wide();
    test_ple_gate_dilated_conv();
    test_gdn_layout();
    test_router();
    test_qsa_prefill_scores(kQSATopK);
    test_qsa_prefill_scores(kQsaLocalBlocks * kQSARatio - 71);
    test_decode_indexer();
    test_qsa_topk_selection();
    test_mtp_prefill_and_snapshot();
    test_gdn_512_and_qsa_splitkv();
    test_ple_router_q6k();
    test_shared_gu_silu_128cta();
    test_ple_q6k_tail();
    test_router_bf16_fused();
    test_deferred_gdn_commit();
    test_argmax_prob();
    test_compact_mtp_q4_0_head();
    std::printf("qwen4-kernels-test: PASS\n");
    return 0;
}
