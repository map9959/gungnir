#include "flash_attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

template <class T> struct Buffer {
    T * p = nullptr;

    explicit Buffer(size_t n) { check(hipMalloc(&p, n * sizeof(T))); }

    ~Buffer() { (void) hipFree(p); }
};
}  // namespace

int main() try {
    // Exercise both KV heads and a partial final tile at two different strides.
    constexpr int         rows = 33, cap = 33792;
    Buffer<float>         inputs(rows * (8192 + 1024) + 512), scratch(rows * 4608);
    Buffer<uint16_t>      result(rows * 4096);
    Buffer<unsigned char> kc(2 * cap * 512), vc(2 * cap * 512);
    float *               q = inputs.p, *k = q + rows * 8192, *v = k + rows * 512, *qw = v + rows * 512, *kw = qw + 256;
    std::vector<float>    host(rows * (8192 + 1024) + 512, 1.f);
    for (int i = 0; i < rows * 512; ++i) {
        host[rows * (8192 + 512) + i] = float(i % 512 / 256 + 1);
    }
    check(hipMemcpy(q, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice));
    for (auto fn : { gungnir_flash_attention_bf16, gungnir_flash_attention_bf16_kvq8 }) {
        auto launch = [&](int base, int stride) {
            return fn(q, k, v, qw, kw, rows, base, stride, 16, 2, 256, 64, 10000000.f, kc.p, vc.p, result.p, scratch.p,
                      rows * 4608, 1e-6f, nullptr);
        };
        if (launch(32768 - rows + 1, cap) != hipErrorInvalidValue || launch(224, 256) != hipErrorInvalidValue) {
            throw std::runtime_error("dense attention exceeded active window");
        }
        auto run = [&](int stride) {
            check(launch(0, stride));
            std::vector<uint16_t> out(rows * 4096);
            check(hipMemcpy(out.data(), result.p, out.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
            return out;
        };
        auto expected = run(256);
        if (expected[0] == expected[2048] || expected != run(cap)) {
            throw std::runtime_error("attention output changed with cache stride");
        }
    }
    // Zero queries and gates give a uniform causal prefix and a factor
    // of one half. V varies along both transpose axes and across heads.
    std::fill_n(host.begin(), rows * 8192, 0.f);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < 512; ++i) {
            host[rows * (8192 + 512) + r * 512 + i] = float(2 * r + i);
        }
    }
    check(hipMemcpy(q, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice));
    Buffer<float> out(rows * 4096);
    check(gungnir_flash_attention(q, k, v, qw, kw, rows, 0, cap, 16, 2, 256, 64, 10000000.f, kc.p, vc.p, out.p,
                                  scratch.p, rows * 4608, 1e-6f, nullptr));
    check(hipMemcpy(host.data(), out.p, rows * 4096 * sizeof(float), hipMemcpyDeviceToHost));
    for (int i = 0; i < rows * 4096; ++i) {
        const float expected = 0.5f * float(i / 4096 + (i % 4096 / 2048) * 256 + i % 256);
        if (!(std::abs(host[i] - expected) < 1e-4f)) {
            throw std::runtime_error("incorrect dense attention value transpose");
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
