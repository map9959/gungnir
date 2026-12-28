#include "backend.hpp"
#include "prefill_wmma.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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

uint32_t rng = 0x12345678u;

uint32_t next_u32() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

float rand_f32() {
    return (int(next_u32() % 2001) - 1000) / 1000.0f;
}

template <int Rows> void test_narrow(int tokens) {
    constexpr int         cols = 2048;
    std::vector<uint16_t> data((Rows + tokens) * cols);
    for (auto & v : data) {
        v = (next_u32() & 0x83ff) | 0x3c00;
    }
    uint16_t *   buf   = nullptr;
    float *      out   = nullptr;
    const size_t count = Rows * tokens;
    ck(hipMalloc(&buf, data.size() * 2));
    ck(hipMemcpy(buf, data.data(), data.size() * 2, hipMemcpyHostToDevice));
    ck(hipMalloc(&out, count * 8));
    ck(hipMemset(out, 0xff, count * 8));
    Matrix w{ buf, 30, cols, Rows };
    auto * x = buf + Rows * cols;
    prefill_fast::dense_bf16_wmma_128x128<30, 0>
        <<<dim3(Rows / 128, (tokens + 127) / 128), 256>>>(w, x, out, nullptr, tokens);
    ck(hipGetLastError());
    constexpr int m = Rows / 8;
    prefill_fast::dense_narrow_bf16<Rows><<<dim3(4, (tokens + m - 1) / m), Rows / 2>>>(w, x, out + count, tokens);
    ck(hipGetLastError());
    std::vector<float> host(count * 2);
    ck(hipMemcpy(host.data(), out, count * 8, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < count; i++) {
        need(std::isfinite(host[i]) && host[i] == host[count + i], "narrow BF16 projection mismatch");
    }
    if constexpr (Rows == 256) {
        uint16_t * scratch = nullptr;
        ck(hipMalloc(&scratch, data.size() * sizeof(uint16_t)));
        ck(hipMemset(out, 0xff, count * sizeof(float)));
        prefill_fast::pack_activation_tiles<<<tokens, 256>>>(x, scratch, tokens, cols);
        prefill_fast::packed_router(w, scratch, scratch + tokens * cols, out, tokens, nullptr);
        ck(hipGetLastError());
        ck(hipMemcpy(host.data(), out, count * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            need(host[i] == host[count + i], "packed router mismatch");
        }
        ck(hipFree(scratch));
    }
    ck(hipFree(buf));
    ck(hipFree(out));
}

void fill_quant_bytes(std::vector<unsigned char> & buf, int type, int cols, int rows, int experts) {
    const int blk   = (type == 8) ? 32 : 256;
    const int bytes = (type == 8) ? 34 : (type == 12) ? 144 : (type == 13) ? 176 : 210;
    buf.resize(size_t(experts) * rows * (cols / blk) * bytes);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<unsigned char>(next_u32() & 0xFFu);
    }
    const uint16_t small_fp16 = 0x2800;  // 0.03125
    const size_t   nblocks    = size_t(experts) * rows * (cols / blk);
    for (size_t b = 0; b < nblocks; ++b) {
        unsigned char * p = buf.data() + b * bytes;
        if (type == 8) {
            std::memcpy(p, &small_fp16, 2);
        } else if (type == 12 || type == 13) {
            std::memcpy(p, &small_fp16, 2);
            std::memcpy(p + 2, &small_fp16, 2);
        } else {
            std::memcpy(p + 208, &small_fp16, 2);
        }
    }
}

double check_snr(const std::vector<float> & ref, const std::vector<float> & got, const char * label) {
    need(ref.size() == got.size(), "size mismatch");
    double sig = 0.0, err = 0.0, max_e = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        need(std::isfinite(got[i]), "nonfinite output");
        const double d = double(got[i]) - double(ref[i]);
        sig += double(ref[i]) * double(ref[i]);
        err += d * d;
        if (std::abs(d) > max_e) {
            max_e = std::abs(d);
        }
    }
    const double snr = err > 0.0 ? 10.0 * std::log10(sig / err) : 999.0;
    std::printf("  %-28s SNR=%.1f dB  max_err=%.5f\n", label, snr, max_e);
    need(snr > 48.0, "SNR below BF16 WMMA threshold");
    return snr;
}

void test_dense(int type, int cols, int rows, int tokens) {
    std::vector<unsigned char> h_w;
    if (type == 0) {
        h_w.resize(size_t(rows) * cols * 4);
        float * fp = reinterpret_cast<float *>(h_w.data());
        for (size_t i = 0; i < size_t(rows) * cols; ++i) {
            fp[i] = rand_f32() * 0.25f;
        }
    } else {
        fill_quant_bytes(h_w, type, cols, rows, 1);
    }
    std::vector<float> h_x(size_t(tokens) * cols);
    for (float & v : h_x) {
        v = rand_f32();
    }

    void *     d_w = nullptr;
    float *    d_x = nullptr, *d_y = nullptr, *d_ref = nullptr;
    uint16_t * d_xb = nullptr;
    ck(hipMalloc(&d_w, h_w.size()));
    ck(hipMalloc(&d_x, h_x.size() * 4));
    ck(hipMalloc(&d_xb, h_x.size() * 2));
    ck(hipMalloc(&d_y, size_t(tokens) * rows * 4));
    ck(hipMalloc(&d_ref, size_t(tokens) * rows * 4));
    ck(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
    ck(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));

    Matrix m{ d_w, type, cols, rows, 1, h_w.size() };
    prefill_fast::cast_f32_to_bf16(d_x, d_xb, tokens * cols);
    prefill_fast::dense_gemm_bf16(m, d_xb, d_y, tokens);
    ck(hipGetLastError());

    for (int t = 0; t < tokens; ++t) {
        if (type == 0) {
            matvec_f32_hip(m, d_x + size_t(t) * cols, d_ref + size_t(t) * rows);
        } else {
            matvec(m, d_x + size_t(t) * cols, d_ref + size_t(t) * rows);
        }
    }
    ck(hipDeviceSynchronize());

    std::vector<float> got(size_t(tokens) * rows), ref(size_t(tokens) * rows);
    ck(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));
    ck(hipMemcpy(ref.data(), d_ref, ref.size() * 4, hipMemcpyDeviceToHost));

    char label[64];
    std::snprintf(label, sizeof(label), "dense-bf16 t=%d K=%d N=%d", type, cols, rows);
    check_snr(ref, got, label);

    if (type == 8) {
        // Whole N tiles, partial final M tile, both input and weight packing.
        uint16_t * tiles = nullptr;
        ck(hipMalloc(&tiles, size_t(tokens + rows) * cols * 2));
        prefill_fast::pack_activation_tiles<<<(tokens * cols / 8 + 255) / 256, 256>>>(d_xb, tiles, tokens, cols);
        ck(hipMemset(d_ref, 0xff, got.size() * sizeof(float)));
        prefill_fast::project_packed_q8(m, tiles, tiles + tokens * cols, d_ref, tokens, nullptr);
        ck(hipGetLastError());
        ck(hipMemcpy(ref.data(), d_ref, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
        need(got == ref, "Packed Q8 projection changed the dense output");
        ck(hipFree(tiles));

        // Qwen4 selects this specialization outside dense_gemm_bf16.
        // Exercise incomplete tiles on both axes, including clamped loads.
        --m.rows;
        const dim3 grid((m.rows + 127) / 128, (tokens + 127) / 128);
        prefill_fast::dense_bf16_wmma_128x128<8, 0><<<grid, 256>>>(m, d_xb, d_ref, nullptr, tokens);
        ck(hipGetLastError());
        ck(hipMemset(d_y, 0xff, got.size() * sizeof(float)));
        if (cols == 4096) {
            std::vector<uint16_t> x(h_x.size()), packed(x.size());
            ck(hipMemcpy(x.data(), d_xb, x.size() * 2, hipMemcpyDeviceToHost));
            for (int t = 0; t < tokens; ++t) {
                for (int c = 0; c < cols; ++c) {
                    packed[(c / 32 * tokens + t) * 32 + c % 32] = x[t * cols + c];
                }
            }
            ck(hipMemcpy(d_xb, packed.data(), packed.size() * 2, hipMemcpyHostToDevice));
            prefill_fast::dense_bf16_wmma_128x128<8, 0, true, true><<<grid, 256>>>(m, d_xb, d_y, nullptr, tokens);
        } else {
            prefill_fast::dense_bf16_wmma_128x128<8, 0, true><<<grid, 256>>>(m, d_xb, d_y, nullptr, tokens);
        }
        ck(hipGetLastError());
        ref.resize(size_t(tokens) * m.rows);
        got.resize(ref.size());
        ck(hipMemcpy(got.data(), d_y, got.size() * sizeof(float), hipMemcpyDeviceToHost));
        ck(hipMemcpy(ref.data(), d_ref, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
        need(got == ref, "Q8 register prefetch changed the dense output");
        if (cols == 2048) {
            ck(hipMemset(d_y, 0xff, got.size() * sizeof(float)));
            prefill_fast::dense_bf16_wmma_128x128<8, 0, true, false, 128, true>
                <<<grid, 256>>>(m, d_xb, d_y, nullptr, tokens);
            ck(hipGetLastError());
            ck(hipMemcpy(got.data(), d_y, got.size() * sizeof(float), hipMemcpyDeviceToHost));
            need(got == ref, "Q8 early decode changed the dense output");
            ck(hipMemset(d_y, 0xff, got.size() * sizeof(float)));
            prefill_fast::dense_bf16_wmma_128x128<8, 0, true, false, 64>
                <<<dim3(grid.x, (tokens + 63) / 64), 256>>>(m, d_xb, d_y, nullptr, tokens);
            ck(hipGetLastError());
            ck(hipMemcpy(got.data(), d_y, got.size() * sizeof(float), hipMemcpyDeviceToHost));
            need(got == ref, "Q8 64-row tile changed the dense output");
        }
    }

    ck(hipFree(d_w));
    ck(hipFree(d_x));
    ck(hipFree(d_xb));
    ck(hipFree(d_y));
    ck(hipFree(d_ref));
}

void test_moe_fused_gu(int type, int cols, int rows, int tokens, int tile_m) {
    const int                  experts = 256;
    std::vector<unsigned char> h_wg, h_wu;
    fill_quant_bytes(h_wg, type, cols, rows, experts);
    fill_quant_bytes(h_wu, type, cols, rows, experts);

    std::vector<float> h_x(size_t(tokens) * cols);
    for (float & v : h_x) {
        v = rand_f32();
    }
    std::vector<int> h_ids(size_t(tokens) * 8);
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < 8; ++s) {
            h_ids[t * 8 + s] = (t * 7 + s * 31) % experts;
        }
    }

    void *                     d_wg = nullptr, *d_wu = nullptr;
    float *                    d_x = nullptr, *d_rg = nullptr, *d_ru = nullptr;
    uint16_t *                 d_xb = nullptr, *d_ea = nullptr;
    int *                      d_ids     = nullptr;
    prefill_fast::MoERouting * d_routing = nullptr;
    ck(hipMalloc(&d_wg, h_wg.size()));
    ck(hipMalloc(&d_wu, h_wu.size()));
    ck(hipMalloc(&d_x, h_x.size() * 4));
    ck(hipMalloc(&d_xb, h_x.size() * 2));
    ck(hipMalloc(&d_ids, h_ids.size() * 4));
    ck(hipMalloc(&d_ea, size_t(tokens) * 8 * rows * 2));
    ck(hipMalloc(&d_rg, size_t(tokens) * 8 * rows * 4));
    ck(hipMalloc(&d_ru, size_t(tokens) * 8 * rows * 4));
    ck(hipMalloc(&d_routing, sizeof(prefill_fast::MoERouting)));
    ck(hipMemcpy(d_wg, h_wg.data(), h_wg.size(), hipMemcpyHostToDevice));
    ck(hipMemcpy(d_wu, h_wu.data(), h_wu.size(), hipMemcpyHostToDevice));
    ck(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));
    ck(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, hipMemcpyHostToDevice));

    Matrix mg{ d_wg, type, cols, rows, experts, h_wg.size() / experts };
    Matrix mu{ d_wu, type, cols, rows, experts, h_wu.size() / experts };
    prefill_fast::moe_build_routing_kernel<<<1, 256>>>(d_ids, tokens, d_routing, tile_m);
    prefill_fast::cast_f32_to_bf16(d_x, d_xb, tokens * cols);
    const int max_tiles = std::min(prefill_fast::MaxMoETiles, 256 + (tokens * 8) / tile_m);
    prefill_fast::moe_gate_up_silu_bf16(mg, mu, d_xb, d_ea, d_routing, max_tiles, tile_m);
    ck(hipGetLastError());

    for (int t = 0; t < tokens; ++t) {
        expert_matvec(mg, d_x + size_t(t) * cols, d_rg + size_t(t) * 8 * rows, d_ids + t * 8, 8, false);
        expert_matvec(mu, d_x + size_t(t) * cols, d_ru + size_t(t) * 8 * rows, d_ids + t * 8, 8, false);
    }
    ck(hipDeviceSynchronize());

    std::vector<uint16_t> h_ea(size_t(tokens) * 8 * rows);
    std::vector<float>    rg(h_ea.size()), ru(h_ea.size()), got(h_ea.size()), ref(h_ea.size());
    ck(hipMemcpy(h_ea.data(), d_ea, h_ea.size() * 2, hipMemcpyDeviceToHost));
    ck(hipMemcpy(rg.data(), d_rg, rg.size() * 4, hipMemcpyDeviceToHost));
    ck(hipMemcpy(ru.data(), d_ru, ru.size() * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < h_ea.size(); ++i) {
        uint32_t u = uint32_t(h_ea[i]) << 16;
        std::memcpy(&got[i], &u, 4);
        ref[i] = (rg[i] / (1.0f + std::exp(-rg[i]))) * ru[i];
    }

    char label[64];
    std::snprintf(label, sizeof(label), "moe-gu-silu t=%d tm=%d", type, tile_m);
    check_snr(ref, got, label);

    ck(hipFree(d_wg));
    ck(hipFree(d_wu));
    ck(hipFree(d_x));
    ck(hipFree(d_xb));
    ck(hipFree(d_ids));
    ck(hipFree(d_ea));
    ck(hipFree(d_rg));
    ck(hipFree(d_ru));
    ck(hipFree(d_routing));
}

void test_moe_down_accum(int type, int cols, int rows, int tokens, int tile_m) {
    const int                  experts = 256;
    std::vector<unsigned char> h_w;
    fill_quant_bytes(h_w, type, cols, rows, experts);

    std::vector<float> h_x(size_t(tokens) * 8 * cols), h_wgt(size_t(tokens) * 8), h_res(size_t(tokens) * rows);
    for (float & v : h_x) {
        v = rand_f32();
    }
    for (float & v : h_wgt) {
        v = 0.125f;
    }
    for (float & v : h_res) {
        v = rand_f32() * 0.5f;
    }
    std::vector<int> h_ids(size_t(tokens) * 8);
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < 8; ++s) {
            h_ids[t * 8 + s] = (t * 7 + s * 31) % experts;
        }
    }

    void *                     d_w = nullptr;
    float *                    d_x = nullptr, *d_wgt = nullptr, *d_y = nullptr, *d_ref = nullptr;
    uint16_t *                 d_xb      = nullptr;
    int *                      d_ids     = nullptr;
    prefill_fast::MoERouting * d_routing = nullptr;
    ck(hipMalloc(&d_w, h_w.size()));
    ck(hipMalloc(&d_x, h_x.size() * 4));
    ck(hipMalloc(&d_xb, h_x.size() * 2));
    ck(hipMalloc(&d_wgt, h_wgt.size() * 4));
    ck(hipMalloc(&d_ids, h_ids.size() * 4));
    ck(hipMalloc(&d_y, h_res.size() * 4));
    ck(hipMalloc(&d_ref, size_t(tokens) * 8 * rows * 4));
    ck(hipMalloc(&d_routing, sizeof(prefill_fast::MoERouting)));
    ck(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
    ck(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));
    ck(hipMemcpy(d_wgt, h_wgt.data(), h_wgt.size() * 4, hipMemcpyHostToDevice));
    ck(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, hipMemcpyHostToDevice));
    ck(hipMemcpy(d_y, h_res.data(), h_res.size() * 4, hipMemcpyHostToDevice));

    Matrix m{ d_w, type, cols, rows, experts, h_w.size() / experts };
    prefill_fast::moe_build_routing_kernel<<<1, 256>>>(d_ids, tokens, d_routing, tile_m);
    prefill_fast::cast_f32_to_bf16(d_x, d_xb, tokens * 8 * cols);
    const int max_tiles = std::min(prefill_fast::MaxMoETiles, 256 + (tokens * 8) / tile_m);
    prefill_fast::moe_gemm_bf16<true>(m, d_xb, d_y, d_wgt, d_routing, max_tiles, true, tile_m);
    ck(hipGetLastError());

    for (int t = 0; t < tokens; ++t) {
        expert_matvec(m, d_x + size_t(t) * 8 * cols, d_ref + size_t(t) * 8 * rows, d_ids + t * 8, 8, true);
    }
    ck(hipDeviceSynchronize());

    std::vector<float> got(h_res.size()), raw(size_t(tokens) * 8 * rows), ref = h_res;
    ck(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));
    ck(hipMemcpy(raw.data(), d_ref, raw.size() * 4, hipMemcpyDeviceToHost));
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < 8; ++s) {
            for (int r = 0; r < rows; ++r) {
                ref[size_t(t) * rows + r] += raw[(size_t(t) * 8 + s) * rows + r] * h_wgt[t * 8 + s];
            }
        }
    }

    char label[64];
    std::snprintf(label, sizeof(label), "moe-down-acc t=%d tm=%d", type, tile_m);
    check_snr(ref, got, label);

    ck(hipFree(d_w));
    ck(hipFree(d_x));
    ck(hipFree(d_xb));
    ck(hipFree(d_wgt));
    ck(hipFree(d_ids));
    ck(hipFree(d_y));
    ck(hipFree(d_ref));
    ck(hipFree(d_routing));
}

// Exercise cross-wave prefixes with empty experts, several tiles per hot
// expert, and the maximum number of assignments.
void test_route_tiles() {
    using namespace prefill_fast;
    std::vector<int> ids(MaxPairs), counts(MaxExperts);
    for (int i = 0; i < MaxPairs; ++i) {
        const int rank = i % TopK;
        ids[i]         = rank == 7 ? 254 : rank == 0 ? 31 : 32 + ((i / TopK + rank * 17) % 191);
    }
    // The final singleton starts at MaxPairs - 1, one below the terminal offset.
    ids.back() = MaxExperts - 1;
    for (int e : ids) {
        ++counts[e];
    }
    int *        di = nullptr;
    MoERouting * dr = nullptr;
    ck(hipMalloc(&di, ids.size() * sizeof(int)));
    ck(hipMalloc(&dr, sizeof(*dr)));
    ck(hipMemcpy(di, ids.data(), ids.size() * sizeof(int), hipMemcpyHostToDevice));
    for (int bm : { 32, 64, 128, 160 }) {
        moe_build_routing_kernel<<<1, 256>>>(di, MaxBlockRows, dr, bm);
        MoERouting r;
        ck(hipMemcpy(&r, dr, sizeof(r), hipMemcpyDeviceToHost));
        int               offset = 0, t = 0;
        std::vector<bool> seen(MaxPairs);
        for (int e = 0; e < MaxExperts; ++e) {
            need(r.offsets[e] == offset && r.counts[e] == counts[e], "expert prefix mismatch");
            for (int j = 0; j < counts[e]; j += bm) {
                const auto tile = r.tiles[t++];
                need(tile.expert == e && tile.start == offset + j && tile.count == std::min(bm, counts[e] - j),
                     "incorrect tile");
            }
            for (int j = 0; j < counts[e]; ++j) {
                const int i = r.sorted_consumers[offset++];
                need(i >= 0 && i < MaxPairs && ids[i] == e && !seen[i], "incorrect consumer");
                seen[i] = true;
            }
        }
        need(r.num_tiles == t && r.offsets[MaxExperts] == MaxPairs, "incorrect routing totals");
    }
    ck(hipFree(di));
    ck(hipFree(dr));
}

// Compare both projections directly with the staged BF16 kernels, including
// partial and multi-tile experts. The scalar SNR checks above cover the reference.
template <bool GateUp, int BM = 128> void test_regstream(int type, int tokens, bool spread = false) {
    const int                  experts = spread ? 256 : 8;
    constexpr int              cols = GateUp ? 2048 : 512, rows = GateUp ? 512 : 2048;
    std::vector<unsigned char> weights, up;
    fill_quant_bytes(weights, type, cols, rows, experts);
    if constexpr (GateUp) {
        fill_quant_bytes(up, type, cols, rows, experts);
    }
    std::vector<float> x(size_t(tokens) * cols * (GateUp ? 1 : 8));
    for (float & v : x) {
        v = rand_f32();
    }
    std::vector<int> ids(tokens * 8);
    for (int t = 0; t < tokens; ++t) {
        for (int i = 0; i < 8; ++i) {
            ids[t * 8 + i] = spread ? (t * 7 + i * 31) % experts : i;
        }
    }
    void *                     dw = nullptr, *du = nullptr;
    float *                    dx = nullptr;
    uint16_t *                 xb = nullptr, *out = nullptr;
    int *                      di    = nullptr;
    prefill_fast::MoERouting * route = nullptr;
    std::vector<uint16_t>      ref(ids.size() * rows), got(ref.size());
    ck(hipMalloc(&dw, weights.size()));
    ck(hipMemcpy(dw, weights.data(), weights.size(), hipMemcpyHostToDevice));
    if constexpr (GateUp) {
        ck(hipMalloc(&du, up.size()));
        ck(hipMemcpy(du, up.data(), up.size(), hipMemcpyHostToDevice));
    }
    ck(hipMalloc(&dx, x.size() * 4));
    ck(hipMalloc(&xb, x.size() * 2));
    ck(hipMalloc(&di, ids.size() * 4));
    ck(hipMalloc(&route, sizeof(*route)));
    ck(hipMalloc(&out, got.size() * 2));
    ck(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    ck(hipMemcpy(di, ids.data(), ids.size() * 4, hipMemcpyHostToDevice));
    prefill_fast::cast_f32_to_bf16(dx, xb, x.size());
    Matrix w{ dw, type, cols, rows, experts, weights.size() / experts },
        u{ du, type, cols, rows, experts, up.size() / experts };
    prefill_fast::moe_build_routing_kernel<<<1, 256>>>(di, tokens, route, 64);
    const int tiles = 256 + tokens * 8 / 64;
    if constexpr (GateUp) {
        prefill_fast::moe_gate_up_silu_bf16(w, u, xb, out, route, tiles);
    } else {
        prefill_fast::moe_down_to_bf16(w, xb, out, route, tiles);
    }
    ck(hipMemcpy(ref.data(), out, ref.size() * 2, hipMemcpyDeviceToHost));
    ck(hipMemset(out, 0xff, got.size() * 2));
    prefill_fast::moe_build_routing_kernel<<<1, 256>>>(di, tokens, route, BM);
    prefill_fast::launch_moe_regstream<GateUp, BM>(w, u, xb, out, route, std::min(tokens * 8, 256 + tokens * 8 / BM));
    ck(hipMemcpy(got.data(), out, got.size() * 2, hipMemcpyDeviceToHost));
    std::printf("  regstream %s type=%d tokens=%d spread=%d\n", GateUp ? "GU" : "Down", type, tokens, spread);
    for (size_t i = 0; i < got.size(); ++i) {
        need((got[i] & 0x7f80) != 0x7f80, "nonfinite output");
        need(got[i] == ref[i] || ((got[i] | ref[i]) & 0x7fff) == 0, "BF16 regstream mismatch");
    }
    if constexpr (GateUp) {
        if (type == 12 || type == 13) {
            auto * packed = reinterpret_cast<uint16_t *>(dx);
            prefill_fast::pack_activation_tiles<<<tokens, 256>>>(xb, packed, tokens, cols);
            ck(hipMemset(out, 0xff, got.size() * 2));
            prefill_fast::launch_packed_gate_up<BM>(w, u, packed, out, route,
                                                    std::min(tokens * 8, 256 + tokens * 8 / BM), tokens, nullptr);
            ck(hipMemcpy(got.data(), out, got.size() * 2, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < got.size(); ++i) {
                need(got[i] == ref[i] || ((got[i] | ref[i]) & 0x7fff) == 0, "packed regstream mismatch");
            }
        }
    }
    ck(hipFree(dw));
    if constexpr (GateUp) {
        ck(hipFree(du));
    }
    ck(hipFree(dx));
    ck(hipFree(xb));
    ck(hipFree(di));
    ck(hipFree(route));
    ck(hipFree(out));
}

void test_long_projection(int rows, int cols, int tokens) {
    using namespace prefill_fast;
    std::vector<unsigned char> weights;
    fill_quant_bytes(weights, 8, cols, rows, 1);
    std::vector<uint16_t> x(size_t(tokens) * cols);
    for (auto & v : x) {
        float    f = rand_f32();
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(f));
        v = bits >> 16;
    }
    void *             w     = nullptr;
    uint16_t *         tiles = nullptr, *packed = nullptr;
    float *            out = nullptr;
    std::vector<float> ref(size_t(tokens) * rows), got(ref.size());
    ck(hipMalloc(&w, weights.size()));
    ck(hipMalloc(&tiles, size_t(rows) * cols * 2));
    ck(hipMalloc(&packed, x.size() * 2));
    ck(hipMalloc(&out, got.size() * 4));
    ck(hipMemcpy(w, weights.data(), weights.size(), hipMemcpyHostToDevice));
    ck(hipMemcpy(packed, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    const Matrix native{ w, 8, cols, rows }, expanded{ tiles, 30, cols, rows };
    ck(hipMemset(out, 0xff, got.size() * 4));
    project_packed_q8(native, packed, tiles, out, tokens, nullptr);
    ck(hipGetLastError());
    ck(hipMemcpy(got.data(), out, got.size() * 4, hipMemcpyDeviceToHost));
    ck(hipMemset(out, 0xff, got.size() * 4));
    dense_bf16_wmma_128x128<30, 0, true, true, 128, false, true>
        <<<dim3(rows / 128, (tokens + 127) / 128), 256>>>(expanded, packed, out, nullptr, tokens);
    ck(hipGetLastError());
    ck(hipMemcpy(ref.data(), out, ref.size() * 4, hipMemcpyDeviceToHost));
    need(got == ref && std::all_of(got.begin(), got.end(), [](float f) { return std::isfinite(f); }),
         "Long packed Q8 mismatch");
    ck(hipFree(w));
    ck(hipFree(tiles));
    ck(hipFree(packed));
    ck(hipFree(out));
}

}  // namespace

int main() {
    try {
        test_route_tiles();
        for (int n : { 1024, 1025, 4047, 6144 }) {
            test_narrow<256>(n);
        }
        test_narrow<512>(1999);
        test_dense(0, 2048, 256, 137);
        test_dense(8, 2048, 512, 137);
        test_dense(8, 2048, 1152, 65);
        test_dense(8, 4096, 2048, 129);
        test_dense(12, 2048, 512, 131);
        test_dense(13, 512, 2048, 131);
        test_dense(14, 512, 2048, 131);
        test_moe_fused_gu(12, 2048, 512, 128, 32);
        test_moe_fused_gu(12, 2048, 512, 97, 64);
        test_moe_down_accum(13, 512, 2048, 128, 32);
        test_moe_down_accum(14, 512, 2048, 97, 64);
        for (int b : { 1, 16, 17, 32, 33, 64, 65, 127, 128, 129, 257 }) {
            test_regstream<true>(12, b);
            test_regstream<false>(14, b);
        }
        for (int type : { 8, 12, 13, 14 }) {
            test_regstream<true>(type, 193);
            test_regstream<false>(type, 193);
            test_regstream<true, 160>(type, 161);
            test_regstream<false, 160>(type, 161);
            test_regstream<true>(type, 257, true);
            test_regstream<false>(type, 257, true);
        }

        test_long_projection(8192, 2048, 1024);
        test_long_projection(4096, 2048, 1025);
        test_long_projection(2048, 4096, 1340);
        test_long_projection(8192, 2048, 2048);
        test_long_projection(4096, 2048, 2135);
        test_long_projection(2048, 4096, 3235);
        test_long_projection(8192, 2048, 4096);
        test_long_projection(4096, 2048, 3840);
        test_long_projection(2048, 4096, 4047);
        test_long_projection(8192, 2048, 4225);
        test_long_projection(4096, 2048, 5436);
        test_long_projection(2048, 4096, 6144);
        test_long_projection(4096, 2048, 8143);
        test_long_projection(2048, 4096, 8192);
        std::printf("prefill_wmma_test: ALL PASSED\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "prefill_wmma_test FAILED: %s\n", e.what());
        return 1;
    }
}
