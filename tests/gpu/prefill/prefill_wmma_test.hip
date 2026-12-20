#include "backend.hpp"
#include "prefill_wmma.hpp"

#include <hip/hip_runtime.h>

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

void fill_quant_bytes(std::vector<unsigned char> & buf, int type, int cols, int rows, int experts) {
    const int blk   = (type == 8) ? 32 : 256;
    const int bytes = (type == 8) ? 34 : (type == 12) ? 144 : (type == 13) ? 176 : 210;
    buf.resize(size_t(experts) * rows * (cols / blk) * bytes);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<unsigned char>(next_u32() & 0xFFu);
    }
    // Keep fp16 scales small and finite so products stay well-scaled in BF16.
    const uint16_t small_fp16 = 0x2800; // 0.03125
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
    std::printf("  %-26s SNR=%.1f dB  max_err=%.5f\n", label, snr, max_e);
    need(snr > 38.0, "SNR below BF16 WMMA threshold");
    return snr;
}

void test_dense(int type, int cols, int rows, int tokens) {
    std::vector<unsigned char> h_w;
    if (type == 0) {
        h_w.resize(size_t(rows) * cols * 4);
        float * fp = reinterpret_cast<float *>(h_w.data());
        for (size_t i = 0; i < size_t(rows) * cols; ++i) fp[i] = rand_f32() * 0.25f;
    } else {
        fill_quant_bytes(h_w, type, cols, rows, 1);
    }
    std::vector<float> h_x(size_t(tokens) * cols);
    for (float & v : h_x) v = rand_f32();

    void * d_w = nullptr; float * d_x = nullptr, * d_y = nullptr, * d_ref = nullptr;
    uint16_t * d_xbf = nullptr;
    ck(hipMalloc(&d_w, h_w.size()));
    ck(hipMalloc(&d_x, h_x.size() * 4));
    ck(hipMalloc(&d_xbf, h_x.size() * 2));
    ck(hipMalloc(&d_y, size_t(tokens) * rows * 4));
    ck(hipMalloc(&d_ref, size_t(tokens) * rows * 4));
    ck(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
    ck(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));

    Matrix m{ d_w, type, cols, rows, 1, h_w.size() };
    prefill_fast::cast_f32_to_bf16(d_x, d_xbf, tokens * cols);
    prefill_fast::dense_gemm_bf16(m, d_xbf, d_y, tokens);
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
    std::snprintf(label, sizeof(label), "dense t=%d K=%d N=%d M=%d", type, cols, rows, tokens);
    check_snr(ref, got, label);

    ck(hipFree(d_w)); ck(hipFree(d_x)); ck(hipFree(d_xbf)); ck(hipFree(d_y)); ck(hipFree(d_ref));
}

void test_moe(int type, int cols, int rows, int tokens, bool separate) {
    const int experts = 256;
    std::vector<unsigned char> h_w;
    fill_quant_bytes(h_w, type, cols, rows, experts);

    const int in_rows = separate ? tokens * 8 : tokens;
    std::vector<float> h_x(size_t(in_rows) * cols);
    for (float & v : h_x) v = rand_f32();
    std::vector<int> h_ids(size_t(tokens) * 8);
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < 8; ++s) {
            h_ids[t * 8 + s] = (t * 7 + s * 31) % experts;
        }
    }

    void * d_w = nullptr; float * d_x = nullptr, * d_y = nullptr, * d_ref = nullptr;
    uint16_t * d_xbf = nullptr;
    int * d_ids = nullptr;
    prefill_fast::MoERouting * d_routing = nullptr;
    ck(hipMalloc(&d_w, h_w.size()));
    ck(hipMalloc(&d_x, h_x.size() * 4));
    ck(hipMalloc(&d_xbf, h_x.size() * 2));
    ck(hipMalloc(&d_ids, h_ids.size() * 4));
    ck(hipMalloc(&d_y, size_t(tokens) * 8 * rows * 4));
    ck(hipMalloc(&d_ref, size_t(tokens) * 8 * rows * 4));
    ck(hipMalloc(&d_routing, sizeof(prefill_fast::MoERouting)));
    ck(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
    ck(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));
    ck(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, hipMemcpyHostToDevice));

    Matrix m{ d_w, type, cols, rows, experts, h_w.size() / experts };
    prefill_fast::moe_build_routing_kernel<<<1, 256>>>(d_ids, tokens, d_routing);
    prefill_fast::cast_f32_to_bf16(d_x, d_xbf, in_rows * cols);
    const int max_tiles = std::min(prefill_fast::MaxMoETiles, tokens * 8);
    prefill_fast::moe_gemm_bf16(m, d_xbf, d_y, d_routing, max_tiles, separate);
    ck(hipGetLastError());

    for (int t = 0; t < tokens; ++t) {
        expert_matvec(m, d_x + size_t(separate ? t * 8 : t) * cols, d_ref + size_t(t) * 8 * rows, d_ids + t * 8, 8,
                      separate);
    }
    ck(hipDeviceSynchronize());

    std::vector<float> got(size_t(tokens) * 8 * rows), ref(size_t(tokens) * 8 * rows);
    ck(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));
    ck(hipMemcpy(ref.data(), d_ref, ref.size() * 4, hipMemcpyDeviceToHost));

    char label[64];
    std::snprintf(label, sizeof(label), "moe t=%d sep=%d M=%d", type, int(separate), tokens);
    check_snr(ref, got, label);

    ck(hipFree(d_w)); ck(hipFree(d_x)); ck(hipFree(d_xbf)); ck(hipFree(d_ids));
    ck(hipFree(d_y)); ck(hipFree(d_ref)); ck(hipFree(d_routing));
}

}  // namespace

void test_dense_int8(int cols, int rows, int tokens) {
    std::vector<unsigned char> h_w;
    fill_quant_bytes(h_w, 8, cols, rows, 1);
    std::vector<float> h_x(size_t(tokens) * cols);
    for (float & v : h_x) v = rand_f32();

    void * d_w = nullptr; float * d_x = nullptr, * d_y = nullptr, * d_ref = nullptr, * d_sc = nullptr;
    int8_t * d_xq = nullptr;
    ck(hipMalloc(&d_w, h_w.size()));
    ck(hipMalloc(&d_x, h_x.size() * 4));
    ck(hipMalloc(&d_xq, h_x.size()));
    ck(hipMalloc(&d_sc, (h_x.size() / 32) * 4));
    ck(hipMalloc(&d_y, size_t(tokens) * rows * 4));
    ck(hipMalloc(&d_ref, size_t(tokens) * rows * 4));
    ck(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
    ck(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));

    Matrix m{ d_w, 8, cols, rows, 1, h_w.size() };
    prefill_fast::quantize_f32_to_q8(d_x, d_xq, d_sc, tokens * cols);
    prefill_fast::dense_q8_int8_gemm(m, d_xq, d_sc, d_y, tokens);
    ck(hipGetLastError());

    for (int t = 0; t < tokens; ++t) {
        matvec(m, d_x + size_t(t) * cols, d_ref + size_t(t) * rows);
    }
    ck(hipDeviceSynchronize());

    std::vector<float> got(size_t(tokens) * rows), ref(size_t(tokens) * rows);
    ck(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));
    ck(hipMemcpy(ref.data(), d_ref, ref.size() * 4, hipMemcpyDeviceToHost));

    char label[64];
    std::snprintf(label, sizeof(label), "dense-i8 K=%d N=%d M=%d", cols, rows, tokens);
    check_snr(ref, got, label);

    ck(hipFree(d_w)); ck(hipFree(d_x)); ck(hipFree(d_xq)); ck(hipFree(d_sc)); ck(hipFree(d_y)); ck(hipFree(d_ref));
}

int main() {
    try {
        test_dense_int8(2048, 512, 73);
        test_dense_int8(4096, 2048, 129);
        test_dense(0, 2048, 256, 73);
        test_dense(8, 2048, 512, 73);
        test_dense(8, 4096, 2048, 129);
        test_dense(12, 2048, 512, 65);
        test_dense(13, 512, 2048, 65);
        test_dense(14, 512, 2048, 65);
        test_moe(12, 2048, 512, 128, false);
        test_moe(13, 512, 2048, 128, true);
        test_moe(14, 512, 2048, 97, true);
        std::printf("prefill_wmma_test: ALL PASSED\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "prefill_wmma_test FAILED: %s\n", e.what());
        return 1;
    }
}
