#include "dflash.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

using namespace gungnir;

void ck(hipError_t e, const char * msg = "HIP error") {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + hipGetErrorString(e));
    }
}

void need(bool ok, const char * msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

uint32_t rng = 0x51a7f319u;

float randf(float scale = 0.25f) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return ((int(rng % 2001) - 1000) / 1000.0f) * scale;
}

void cpu_rmsnorm(const float * x, const float * w, float * y, int dim, float eps) {
    double s = 0.0;
    for (int i = 0; i < dim; ++i) {
        s += double(x[i]) * double(x[i]);
    }
    const float sc = 1.0f / std::sqrt(float(s / dim) + eps);
    for (int i = 0; i < dim; ++i) {
        y[i] = (sc * x[i]) * (w ? w[i] : 1.0f);
    }
}

void cpu_gemm(const float * w, const float * x, float * y, int rows, int cols, int B, bool add = false) {
    for (int b = 0; b < B; ++b) {
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int k = 0; k < cols; ++k) {
                acc += double(w[size_t(r) * cols + k]) * double(x[size_t(b) * cols + k]);
            }
            if (add) {
                y[size_t(b) * rows + r] += float(acc);
            } else {
                y[size_t(b) * rows + r] = float(acc);
            }
        }
    }
}

void cpu_rope(float * v, int head_dim, int pos, float rope_base) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float th = float(pos) * std::pow(rope_base, -2.0f * float(i) / float(head_dim));
        const float cs = std::cos(th), sn = std::sin(th);
        const float x0 = v[i], x1 = v[i + half];
        v[i]        = x0 * cs - x1 * sn;
        v[i + half] = x0 * sn + x1 * cs;
    }
}

void test_dflash_block(int block_size) {
    DFlashConfig c;
    c.hidden_dim       = 128;
    c.target_feat_dim  = 256;
    c.num_layers       = 2;
    c.num_heads        = 4;
    c.kv_heads         = 2;
    c.head_dim         = 32;
    c.intermediate_dim = 256;
    c.block_size       = block_size;
    c.vocab_size       = 128;
    c.mask_token_id    = 3;

    auto alloc_up = [](const std::vector<float> & v) -> float * {
        float * p = nullptr;
        ck(hipMalloc(&p, v.size() * 4));
        ck(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        return p;
    };
    auto make_vec = [](size_t n, float sc = 0.2f) {
        std::vector<float> v(n);
        for (float & x : v) {
            x = randf(sc);
        }
        return v;
    };

    const int q_dim  = c.num_heads * c.head_dim;
    const int kv_dim = c.kv_heads * c.head_dim;

    auto h_emb   = make_vec(size_t(c.vocab_size) * c.hidden_dim, 0.3f);
    auto h_head  = make_vec(size_t(c.vocab_size) * c.hidden_dim, 0.3f);
    auto h_fc    = make_vec(size_t(c.hidden_dim) * c.target_feat_dim, 0.2f);
    auto h_hnorm = make_vec(c.target_feat_dim, 1.0f);
    auto h_fnorm = make_vec(c.hidden_dim, 1.0f);
    auto h_feats = make_vec(c.target_feat_dim, 0.5f);

    std::vector<float *> owned;
    auto                 keep = [&](const std::vector<float> & v) {
        float * p = alloc_up(v);
        owned.push_back(p);
        return p;
    };

    DFlashHandle * h = dflash_create(c);
    dflash_set_feature_proj(h, Matrix{ keep(h_fc), 0, c.target_feat_dim, c.hidden_dim, 1, h_fc.size() * 4 },
                            keep(h_hnorm));

    struct HostLayer {
        std::vector<float> q, k, v, o, g, u, d, an, fn, qn, kn;
    };

    std::vector<HostLayer> hlayers(c.num_layers);
    for (int i = 0; i < c.num_layers; ++i) {
        auto & hl = hlayers[i];
        hl.q      = make_vec(size_t(q_dim) * c.hidden_dim, 0.15f);
        hl.k      = make_vec(size_t(kv_dim) * c.hidden_dim, 0.15f);
        hl.v      = make_vec(size_t(kv_dim) * c.hidden_dim, 0.15f);
        hl.o      = make_vec(size_t(c.hidden_dim) * q_dim, 0.15f);
        hl.g      = make_vec(size_t(c.intermediate_dim) * c.hidden_dim, 0.15f);
        hl.u      = make_vec(size_t(c.intermediate_dim) * c.hidden_dim, 0.15f);
        hl.d      = make_vec(size_t(c.hidden_dim) * c.intermediate_dim, 0.15f);
        hl.an     = make_vec(c.hidden_dim, 1.0f);
        hl.fn     = make_vec(c.hidden_dim, 1.0f);
        hl.qn     = make_vec(c.head_dim, 1.0f);
        hl.kn     = make_vec(c.head_dim, 1.0f);
        DFlashLayerWeights lw{};
        lw.q_proj    = { keep(hl.q), 0, c.hidden_dim, q_dim, 1, hl.q.size() * 4 };
        lw.k_proj    = { keep(hl.k), 0, c.hidden_dim, kv_dim, 1, hl.k.size() * 4 };
        lw.v_proj    = { keep(hl.v), 0, c.hidden_dim, kv_dim, 1, hl.v.size() * 4 };
        lw.o_proj    = { keep(hl.o), 0, q_dim, c.hidden_dim, 1, hl.o.size() * 4 };
        lw.gate_proj = { keep(hl.g), 0, c.hidden_dim, c.intermediate_dim, 1, hl.g.size() * 4 };
        lw.up_proj   = { keep(hl.u), 0, c.hidden_dim, c.intermediate_dim, 1, hl.u.size() * 4 };
        lw.down_proj = { keep(hl.d), 0, c.intermediate_dim, c.hidden_dim, 1, hl.d.size() * 4 };
        lw.attn_norm = keep(hl.an);
        lw.ffn_norm  = keep(hl.fn);
        lw.q_norm    = keep(hl.qn);
        lw.k_norm    = keep(hl.kn);
        dflash_set_layer(h, i, lw);
    }
    dflash_finalize(h, Matrix{ keep(h_emb), 0, c.hidden_dim, c.vocab_size, 1, h_emb.size() * 4 },
                    Matrix{ keep(h_head), 0, c.hidden_dim, c.vocab_size, 1, h_head.size() * 4 }, keep(h_fnorm));

    const int anchor   = 17;
    const int base_pos = 42;
    int *     d_anchor = nullptr, *d_draft = nullptr;
    float *   d_logits = nullptr;
    ck(hipMalloc(&d_anchor, 4));
    ck(hipMalloc(&d_draft, size_t(block_size) * 4));
    ck(hipMalloc(&d_logits, size_t(block_size) * c.vocab_size * 4));
    ck(hipMemcpy(d_anchor, &anchor, 4, hipMemcpyHostToDevice));
    float * d_feats = keep(h_feats);

    dflash_draft_block(h, d_anchor, d_feats, base_pos, d_draft, d_logits);
    ck(hipDeviceSynchronize());

    std::vector<int>   got_toks(block_size);
    std::vector<float> got_logits(size_t(block_size) * c.vocab_size);
    ck(hipMemcpy(got_toks.data(), d_draft, got_toks.size() * 4, hipMemcpyDeviceToHost));
    ck(hipMemcpy(got_logits.data(), d_logits, got_logits.size() * 4, hipMemcpyDeviceToHost));

    // CPU reference forward pass.
    std::vector<float> fnormed(c.target_feat_dim), ctx(c.hidden_dim);
    cpu_rmsnorm(h_feats.data(), h_hnorm.data(), fnormed.data(), c.target_feat_dim, c.rms_eps);
    cpu_gemm(h_fc.data(), fnormed.data(), ctx.data(), c.hidden_dim, c.target_feat_dim, 1);

    std::vector<float> x(size_t(block_size) * c.hidden_dim);
    for (int b = 0; b < block_size; ++b) {
        const int tok = (b == 0) ? anchor : c.mask_token_id;
        for (int i = 0; i < c.hidden_dim; ++i) {
            x[size_t(b) * c.hidden_dim + i] = h_emb[size_t(tok) * c.hidden_dim + i] + ctx[i];
        }
    }
    std::vector<float> xn(x.size()), q(size_t(block_size) * q_dim), k(size_t(block_size) * kv_dim),
        v(size_t(block_size) * kv_dim), ao(q.size()), g(size_t(block_size) * c.intermediate_dim), u(g.size()),
        a(g.size());
    for (int i = 0; i < c.num_layers; ++i) {
        const auto & hl = hlayers[i];
        for (int b = 0; b < block_size; ++b) {
            cpu_rmsnorm(&x[size_t(b) * c.hidden_dim], hl.an.data(), &xn[size_t(b) * c.hidden_dim], c.hidden_dim,
                        c.rms_eps);
        }
        cpu_gemm(hl.q.data(), xn.data(), q.data(), q_dim, c.hidden_dim, block_size);
        cpu_gemm(hl.k.data(), xn.data(), k.data(), kv_dim, c.hidden_dim, block_size);
        cpu_gemm(hl.v.data(), xn.data(), v.data(), kv_dim, c.hidden_dim, block_size);

        std::vector<float> qn_buf(q.size()), kn_buf(k.size());
        for (int b = 0; b < block_size; ++b) {
            for (int hd = 0; hd < c.num_heads; ++hd) {
                cpu_rmsnorm(&q[size_t(b) * q_dim + hd * c.head_dim], hl.qn.data(),
                            &qn_buf[size_t(b) * q_dim + hd * c.head_dim], c.head_dim, c.rms_eps);
                cpu_rope(&qn_buf[size_t(b) * q_dim + hd * c.head_dim], c.head_dim, base_pos + b, c.rope_base);
            }
            for (int kh = 0; kh < c.kv_heads; ++kh) {
                cpu_rmsnorm(&k[size_t(b) * kv_dim + kh * c.head_dim], hl.kn.data(),
                            &kn_buf[size_t(b) * kv_dim + kh * c.head_dim], c.head_dim, c.rms_eps);
                cpu_rope(&kn_buf[size_t(b) * kv_dim + kh * c.head_dim], c.head_dim, base_pos + b, c.rope_base);
            }
        }
        const int   grp = c.num_heads / c.kv_heads;
        const float isq = 1.0f / std::sqrt(float(c.head_dim));
        for (int b = 0; b < block_size; ++b) {
            for (int hd = 0; hd < c.num_heads; ++hd) {
                const int          kh = hd / grp;
                std::vector<float> sc(block_size);
                float              mx = -INFINITY;
                for (int t = 0; t < block_size; ++t) {
                    double dot = 0.0;
                    for (int d = 0; d < c.head_dim; ++d) {
                        dot += double(qn_buf[size_t(b) * q_dim + hd * c.head_dim + d]) *
                               double(kn_buf[size_t(t) * kv_dim + kh * c.head_dim + d]);
                    }
                    sc[t] = float(dot) * isq;
                    mx    = std::max(mx, sc[t]);
                }
                float sm = 0.0f;
                for (int t = 0; t < block_size; ++t) {
                    sc[t] = std::exp(sc[t] - mx);
                    sm += sc[t];
                }
                for (int d = 0; d < c.head_dim; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t < block_size; ++t) {
                        acc += double(sc[t] / sm) * double(v[size_t(t) * kv_dim + kh * c.head_dim + d]);
                    }
                    ao[size_t(b) * q_dim + hd * c.head_dim + d] = float(acc);
                }
            }
        }
        cpu_gemm(hl.o.data(), ao.data(), x.data(), c.hidden_dim, q_dim, block_size, true);

        for (int b = 0; b < block_size; ++b) {
            cpu_rmsnorm(&x[size_t(b) * c.hidden_dim], hl.fn.data(), &xn[size_t(b) * c.hidden_dim], c.hidden_dim,
                        c.rms_eps);
        }
        cpu_gemm(hl.g.data(), xn.data(), g.data(), c.intermediate_dim, c.hidden_dim, block_size);
        cpu_gemm(hl.u.data(), xn.data(), u.data(), c.intermediate_dim, c.hidden_dim, block_size);
        for (size_t j = 0; j < g.size(); ++j) {
            a[j] = (g[j] / (1.0f + std::exp(-g[j]))) * u[j];
        }
        cpu_gemm(hl.d.data(), a.data(), x.data(), c.hidden_dim, c.intermediate_dim, block_size, true);
    }
    for (int b = 0; b < block_size; ++b) {
        cpu_rmsnorm(&x[size_t(b) * c.hidden_dim], h_fnorm.data(), &xn[size_t(b) * c.hidden_dim], c.hidden_dim,
                    c.rms_eps);
    }
    std::vector<float> ref_logits(size_t(block_size) * c.vocab_size);
    cpu_gemm(h_head.data(), xn.data(), ref_logits.data(), c.vocab_size, c.hidden_dim, block_size);

    double sig = 0.0, err = 0.0, max_e = 0.0;
    for (size_t i = 0; i < ref_logits.size(); ++i) {
        need(std::isfinite(got_logits[i]), "nonfinite DFlash logit");
        const double d = double(got_logits[i]) - double(ref_logits[i]);
        sig += double(ref_logits[i]) * double(ref_logits[i]);
        err += d * d;
        max_e = std::max(max_e, std::abs(d));
    }
    const double snr = err > 0.0 ? 10.0 * std::log10(sig / err) : 999.0;
    std::printf("  dflash block_size=%2d : SNR=%.1f dB  max_err=%.5f  anchor=%d\n", block_size, snr, max_e,
                got_toks[0]);
    need(snr > 45.0, "DFlash SNR below BF16 WMMA threshold");
    need(got_toks[0] == anchor, "DFlash anchor token corrupted");
    for (int b = 1; b < block_size; ++b) {
        int best_ref = 0;
        for (int v_id = 1; v_id < c.vocab_size; ++v_id) {
            if (ref_logits[size_t(b) * c.vocab_size + v_id] > ref_logits[size_t(b) * c.vocab_size + best_ref]) {
                best_ref = v_id;
            }
        }
        need(got_toks[b] == best_ref, "DFlash greedy draft token mismatch");
    }

    dflash_destroy(h);
    ck(hipFree(d_anchor));
    ck(hipFree(d_draft));
    ck(hipFree(d_logits));
    for (float * p : owned) {
        ck(hipFree(p));
    }
}

}  // namespace

int main() {
    try {
        test_dflash_block(4);
        test_dflash_block(8);
        test_dflash_block(16);
        std::printf("dflash_test: ALL PASSED\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "dflash_test FAILED: %s\n", e.what());
        return 1;
    }
}
