#include "m4_quant.hpp"
#include "repack.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace gungnir;

namespace {

void check_hip(hipError_t e, const char * what) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
    }
}

float det_val(int i) {
    uint32_t x = static_cast<uint32_t>(i * 747796405u + 2891336453u);
    x          = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x          = (x >> 22u) ^ x;
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f) - 1.0f;
}

std::vector<unsigned char> make_q8_matrix(int rows, int cols, std::vector<float> & f32_out) {
    const int                  groups = cols / 32;
    std::vector<unsigned char> buf(size_t(rows) * groups * 34);
    f32_out.resize(size_t(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            float vals[32];
            float mx = 0.0f;
            for (int k = 0; k < 32; ++k) {
                vals[k] = det_val((r * cols + g * 32 + k) * 3 + 17) * 0.5f;
                mx      = std::max(mx, std::fabs(vals[k]));
            }
            const __half    dh = __float2half_rn(mx / 127.0f);
            const float     df = __half2float(dh);
            const uint16_t  hb = __half_as_ushort(dh);
            unsigned char * p  = buf.data() + (size_t(r) * groups + g) * 34;
            p[0]               = static_cast<unsigned char>(hb & 0xFFu);
            p[1]               = static_cast<unsigned char>(hb >> 8);
            for (int k = 0; k < 32; ++k) {
                const int8_t q = (df > 0.0f) ? static_cast<int8_t>(std::round(vals[k] / df)) : 0;
                p[2 + k]       = static_cast<unsigned char>(q);
                f32_out[size_t(r) * cols + g * 32 + k] = df * static_cast<float>(q);
            }
        }
    }
    return buf;
}

void compute_snr_maxerr(const std::vector<float> & ref,
                        const std::vector<float> & got,
                        double &                   snr_db,
                        float &                    max_err) {
    double sig = 0.0, noise = 0.0;
    max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float d = std::fabs(ref[i] - got[i]);
        max_err       = std::max(max_err, d);
        sig += double(ref[i]) * double(ref[i]);
        noise += double(d) * double(d);
    }
    snr_db = (noise == 0.0) ? 120.0 : 10.0 * std::log10(sig / noise);
}

void run_shape(int rows, int cols, int tokens) {
    std::vector<float> f32_w;
    auto               h_q8 = make_q8_matrix(rows, cols, f32_w);

    std::vector<float> h_x(size_t(tokens) * cols);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = det_val(int(i) * 11 + 5);
    }

    // FP32 reference: y_ref[t, r] = dot(W[r], X[t])
    std::vector<float> y_f32_ref(size_t(tokens) * rows, 0.0f);
    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int k = 0; k < cols; ++k) {
                s += double(f32_w[size_t(r) * cols + k]) * double(h_x[size_t(t) * cols + k]);
            }
            y_f32_ref[size_t(t) * rows + r] = float(s);
        }
    }

    void *        d_q8   = nullptr;
    float *       d_x    = nullptr;
    int8_t *      d_xq   = nullptr;
    float *       d_xd   = nullptr;
    float *       d_xs   = nullptr;
    float *       d_y_q8 = nullptr;
    float *       d_y_r8 = nullptr;
    float *       d_y_m4 = nullptr;
    m4::Control * d_ctrl = nullptr;

    check_hip(hipMalloc(&d_q8, h_q8.size()), "malloc q8");
    check_hip(hipMemcpy(d_q8, h_q8.data(), h_q8.size(), hipMemcpyHostToDevice), "memcpy q8");
    check_hip(hipMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    check_hip(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "memcpy x");
    check_hip(hipMalloc(&d_xq, size_t(tokens) * cols), "malloc xq");
    check_hip(hipMalloc(&d_xd, size_t(tokens) * (cols / 32) * sizeof(float)), "malloc xd");
    check_hip(hipMalloc(&d_xs, size_t(tokens) * (cols / 32) * sizeof(float)), "malloc xs");
    check_hip(hipMalloc(&d_y_q8, size_t(tokens) * rows * sizeof(float)), "malloc y_q8");
    check_hip(hipMalloc(&d_y_r8, size_t(tokens) * rows * sizeof(float)), "malloc y_r8");
    check_hip(hipMalloc(&d_y_m4, size_t(tokens) * rows * sizeof(float)), "malloc y_m4");
    check_hip(hipMalloc(&d_ctrl, sizeof(m4::Control)), "malloc ctrl");

    m4::Control h_ctrl{};
    h_ctrl.tokens = tokens;
    check_hip(hipMemcpy(d_ctrl, &h_ctrl, sizeof(h_ctrl), hipMemcpyHostToDevice), "memcpy ctrl");

    m4::quantize(d_x, d_xq, d_xd, d_xs, cols, false, d_ctrl);

    Matrix m_q8{ d_q8, 8, cols, rows, 1, h_q8.size() };
    void * d_rq8_ptr = nullptr;
    size_t rq8_b     = 0;
    Matrix m_rq8     = repack::repack_q8_matrix(m_q8, repack::TypeRQ8, d_rq8_ptr, rq8_b);

    void * d_mq4_ptr = nullptr;
    size_t mq4_b     = 0;
    Matrix m_mq4     = repack::repack_q8_matrix(m_q8, repack::TypeMQ4, d_mq4_ptr, mq4_b);

    m4::project(m_q8, d_xq, d_xd, d_y_q8, d_ctrl);
    m4::project(m_rq8, d_xq, d_xd, d_y_r8, d_ctrl);
    m4::project(m_mq4, d_xq, d_xd, d_y_m4, d_ctrl);
    check_hip(hipDeviceSynchronize(), "sync");

    std::vector<float> h_y_q8(size_t(tokens) * rows);
    std::vector<float> h_y_r8(size_t(tokens) * rows);
    std::vector<float> h_y_m4(size_t(tokens) * rows);
    check_hip(hipMemcpy(h_y_q8.data(), d_y_q8, h_y_q8.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h q8");
    check_hip(hipMemcpy(h_y_r8.data(), d_y_r8, h_y_r8.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h rq8");
    check_hip(hipMemcpy(h_y_m4.data(), d_y_m4, h_y_m4.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h mq4");

    double snr_r8 = 0.0, snr_m4 = 0.0;
    float  err_r8 = 0.0f, err_m4 = 0.0f;
    compute_snr_maxerr(h_y_q8, h_y_r8, snr_r8, err_r8);
    compute_snr_maxerr(y_f32_ref, h_y_m4, snr_m4, err_m4);

    std::printf("shape=[%d x %d] T=%d | RQ8 vs Q8_0: snr=%.2f dB max_err=%.6e | MQ4 vs F32: snr=%.2f dB max_err=%.4f\n",
                rows, cols, tokens, snr_r8, err_r8, snr_m4, err_m4);

    if (err_r8 > 1e-4f || snr_r8 < 100.0) {
        throw std::runtime_error("RQ8 lossless accuracy check failed");
    }
    if (snr_m4 < 19.0) {
        throw std::runtime_error("MQ4 accuracy check failed (SNR < 19 dB)");
    }

    (void) hipFree(d_q8);
    (void) hipFree(d_rq8_ptr);
    (void) hipFree(d_mq4_ptr);
    (void) hipFree(d_x);
    (void) hipFree(d_xq);
    (void) hipFree(d_xd);
    (void) hipFree(d_xs);
    (void) hipFree(d_y_q8);
    (void) hipFree(d_y_r8);
    (void) hipFree(d_y_m4);
    (void) hipFree(d_ctrl);
}

}  // namespace

int main() {
    // Non-WMMA scalar path (T=1, T=3) and small shape (N=512)
    run_shape(512, 2048, 1);
    run_shape(512, 2048, 3);
    // WMMA T=4 path (Q/QKV/GateZ/O/Head shapes)
    run_shape(4096, 2048, 4);
    run_shape(2048, 4096, 4);
    // T=2 fallback inside wmma_repacked_kernel
    run_shape(4096, 2048, 2);
    std::printf("repack-test: PASS\n");
    return 0;
}
