// Reuse the independent double-precision recurrence and its unchanged tolerances.
// The renamed entry point is not run; only its GDN reference helpers are used.
#include "backend.hpp"

#define gdn_step gdn_step_hip
#define main     original_mixers_test_main
// The unused renamed main no longer has C++'s implicit return-zero rule.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "mixers_test.hip"
#pragma clang diagnostic pop
#undef main
#undef gdn_step

void norm_test(int n, bool tiny) {
    const float eps = 1e-5f;
    Vec         x = randoms(n, tiny ? 1e-6f : 3.0f), weight = randoms(n), expected(n);
    double      ss = 0;
    for (float v : x) {
        ss += double(v) * v;
    }
    for (int i = 0; i < n; ++i) {
        expected[i] = double(x[i]) / std::sqrt(ss / n + eps) * weight[i];
    }
    Buffer<float> dx(x), dw(weight), out(n);
    rms_norm_hip(dx.p, dw.p, out.p, n, eps);
    near(out.get(), expected, 2e-6f, "HIP weighted RMS");
    rms_norm_hip(dx.p, dw.p, dx.p, n, eps);
    near(dx.get(), expected, 2e-6f, "HIP in-place RMS");
}

int main() {
    try {
        invalid([] { rms_norm_hip(nullptr, nullptr, nullptr, 0, 1e-5f); });
        invalid([] { rms_norm_hip(nullptr, nullptr, nullptr, 128, 1e-5f); });
        invalid([] {
            gdn_step_hip({ 3, 4, 128, 4 }, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                         nullptr, nullptr, nullptr, nullptr, 1e-5f);
        });
        for (int n : { 7, 128, 256, 1024, 2048, 2051 }) {
            norm_test(n, false);
            norm_test(n, true);
        }
        gdn_test({}, false);
        gdn_test({}, true);
        gdn_test({ 2, 4, 7, 4 }, true);
        gdn_test({ 2, 2, 9, 1 }, false);
        gdn_test({ 1, 2, 129, 3 }, false);
        check(hipDeviceSynchronize());
        std::cout << "HIP mixers: PASS\n";
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
