#include "m4_quant.hpp"
#include "qwen4_kernels.hpp"
#include "repack.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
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

void test_hc_fused_mix_combine() {
    const int          T = 3;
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

    hc_combine_norm_quant_kernel<<<dim3(kHC, T), 256>>>(d_res, d_bo, d_inj, d_wn, d_xn, nullptr, nullptr, nullptr, T,
                                                        1e-6f);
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
            hc_up_collapse_decode_kernel<8><<<kDim / 8, 256>>>(mat, d_lo_q8, d_lo_d, d_xn, d_mix, T);
        } else if (mat.type == 101) {
            hc_up_collapse_decode_kernel<101><<<kDim / 8, 256>>>(mat, d_lo_q8, d_lo_d, d_xn, d_mix, T);
        } else {
            hc_up_collapse_decode_kernel<100><<<kDim / 8, 256>>>(mat, d_lo_q8, d_lo_d, d_xn, d_mix, T);
        }
        check_hip(hipDeviceSynchronize(), "hc_up sync");
        std::vector<float> got(ref_mixed.size());
        check_hip(hipMemcpy(got.data(), d_mix, got.size() * 4, hipMemcpyDeviceToHost), "mix d2h");
        float  err = 0.0f;
        double snr = snr_db(ref_mixed, got, err);
        std::printf("hc_fused[%s]: snr=%.2f dB max_err=%.5f\n", name, snr, err);
        if (snr < min_snr) {
            throw std::runtime_error(std::string("hc_fused accuracy failure for ") + name);
        }
    }

    (void) hipFree(d_res);
    (void) hipFree(d_wn);
    (void) hipFree(d_bo);
    (void) hipFree(d_inj);
    (void) hipFree(d_xn);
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

    // Chunk 1: tokens 0..6
    ple_gate_norm_kernel<<<dim3(kHC, 7), 256>>>(d_key, d_val, d_res, d_nk, d_nq, d_nc, d_g, d_n, 7, 1e-6f);
    ple_dilated_conv_add_kernel<<<kHCDim / 256, 256>>>(d_n, d_g, d_cw, d_hist, nullptr, d_res, 7, true);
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

void test_router() {
    float input[4 * 256]{}, weights[32];
    int   ids[32];
    for (int i = 0; i < 256; ++i) {
        input[256 + i] = i % 33 == 0 ? 100.f : -100.f;
        input[512 + i] = 4.f * det(i);
        input[768 + i] = i % 32 == 31 ? 10.f : 0.f;
    }
    float *x, *w;
    int *  y;
    check_hip(hipMalloc(&x, sizeof(input)), "router input");
    check_hip(hipMalloc(&y, sizeof(ids)), "router IDs");
    check_hip(hipMalloc(&w, sizeof(weights)), "router weights");
    check_hip(hipMemcpy(x, input, sizeof(input), hipMemcpyHostToDevice), "router upload");
    qwen4_route_kernel<<<4, 32>>>(x, y, w);
    check_hip(hipMemcpy(ids, y, sizeof(ids), hipMemcpyDeviceToHost), "router IDs");
    check_hip(hipMemcpy(weights, w, sizeof(weights), hipMemcpyDeviceToHost), "router weights");
    for (int t = 0; t < 4; ++t) {
        float *     row = input + 256 * t;
        float       ref[8], sum = 0;
        const float mx = *std::max_element(row, row + 256);
        for (int k = 0; k < 8; ++k) {
            auto * best = std::max_element(row, row + 256);
            if (ids[t * 8 + k] != best - row) {
                throw std::runtime_error("router top-8 or tie order");
            }
            ref[k] = std::exp(*best - mx);
            sum += ref[k];
            *best = -INFINITY;
        }
        for (int k = 0; k < 8; ++k) {
            if (!(std::abs(weights[t * 8 + k] - ref[k] / sum) < 1e-6f)) {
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
    check_hip(hipMalloc(&d_sc, h_scores.size() * 4), "qsa sc");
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
    (void) hipFree(d_sc);
    (void) hipFree(d_sel);
    (void) hipFree(d_cnt);
}

}  // namespace

int main() {
    test_iq4nl_embed_hc();
    test_hc_fused_mix_combine();
    test_ple_gate_dilated_conv();
    test_gdn_layout();
    test_router();
    test_qsa_topk_selection();
    std::printf("qwen4-kernels-test: PASS\n");
    return 0;
}
