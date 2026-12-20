#include "backend.hpp"

// Reuse the independent double-precision semantic oracle and its unchanged
// 3e-5 output / .002 FP16-key tolerances. Only the device entry point changes.
#define attention_step attention_step_hip
#define main           generic_mixers_main
// The unused renamed main no longer gets C++'s implicit return-zero rule.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "mixers_test.hip"
#pragma clang diagnostic pop
#undef main
#undef attention_step

int main() {
    try {
        attention_test({}, 5, 0);
        attention_test({}, 259, 256);
        attention_test({ 6, 2, 14, 6, 10000 }, 7, 3);
        // Even capacities exercise the HIP specialization rather than fallback.
        // End at 258 to test both sides of the 256-slot padding transition.
        attention_test({}, 258, 254);
        attention_test({}, 260, 256);
        attention_test({}, 512, 509);
        attention_test({}, 768, 765);
        attention_test({}, 1024, 1021);
        check(hipDeviceSynchronize());
        std::cout << "HIP attention: PASS\n";
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
