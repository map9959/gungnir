#define main quant_fixture_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../quantization/m4_quant_test.hip"
#pragma clang diagnostic pop
#undef main

int main() {
    try {
        for (int n : { 4095, 4096, 4097, 4103, 8192, 8193 }) {
            run_quant(8, n, 2048, false, false, false);
        }
        for (int k : { 256, 512, 1024, 4096 }) {
            run_quant(8, 4097, k, false, false, false);
        }
        for (int type : { 12, 13, 14 }) {
            run_quant(type, 4097, 2048, false, false, false);
        }
        printf("PASS dispatch-tail-counter checks=%zu\n", checks);
        for (int type : { 8, 12, 13, 14 }) {
            run_quant(type, 512, 2048, true, false, false);
            run_quant(type, 2048, 512, true, true, false);
        }
        for (int k : { 512, 2048, 4096 }) {
            run_quant(8, 513, k, false, false, false);
        }
        HIP(hipDeviceSynchronize());
        printf("PASS dispatch and canonical/generic shape checks=%zu\n", checks);
    } catch (const std::exception & e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
