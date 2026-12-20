#define main trunk_fixture_main
#include "m4_trunk_test.hip"
#undef main

int main() {
    try {
        Memory        mem;
        constexpr int capacity = 4 * 4096 + 128;
        auto raw = mem.alloc<float>(capacity), z = mem.alloc<float>(capacity), weights = mem.alloc<float>(2048);
        auto expected = mem.alloc<float>(capacity), actual = mem.alloc<float>(capacity),
             inplace = mem.alloc<float>(capacity);
        std::mt19937                          rng(93157);
        std::uniform_real_distribution<float> random(-3.f, 3.f);
        const float gates[] = { -120.f, -90.f, -20.f, -1.f, -0.f, 0.f, 1.e-30f, 1.f, 20.f, 90.f, 120.f };
        for (int rows = 1; rows <= 4; ++rows) {
            for (int mode = 0; mode < 8; ++mode) {
                std::vector<float> x(capacity, NAN), g(capacity, NAN), w(2048);
                for (auto & v : w) {
                    v = random(rng);
                }
                for (int i = 0; i < rows * 4096; ++i) {
                    float value = random(rng);
                    if (mode == 1) {
                        value = 0.f;
                    }
                    if (mode == 2) {
                        value *= 1.e-20f;
                    }
                    if (mode == 3) {
                        value *= 1.e10f;
                    }
                    if (mode == 4) {
                        value = i % 129 == 0 ? value : 0.f;
                    }
                    if (mode == 5) {
                        value = std::ldexp(value, (i % 41) - 20);
                    }
                    if (mode == 6) {
                        value = (i % 2 ? -1.f : 1.f) * 1.e-3f;
                    }
                    if (mode == 7) {
                        value = i % 128 == 0 ? 1.f : 1.e-4f;
                    }
                    x[i] = value;
                    g[i] = gates[(i + mode) % 11];
                }
                ck(hipMemcpy(raw, x.data(), capacity * 4, hipMemcpyHostToDevice));
                ck(hipMemcpy(z, g.data(), capacity * 4, hipMemcpyHostToDevice));
                ck(hipMemcpy(weights, w.data(), 2048 * 4, hipMemcpyHostToDevice));
                ck(hipMemset(expected, 0xa5, capacity * 4));
                ck(hipMemset(actual, 0xa5, capacity * 4));
                for (int h = 0; h < rows * 32; ++h) {
                    rms_norm_hip(raw + h * 128, weights, expected + h * 128, 128, 1.e-6f);
                }
                trunk::gate_norm<<<rows * 16, 256>>>(expected, z);
                trunk::gatednorm_rows<<<rows * 32, 256>>>(raw, weights, z, actual);
                compare(expected, actual, capacity * 4, "gated heads/extreme z/poison bitexact");
                ck(hipMemset(raw + rows * 2048, 0xff, (capacity - rows * 2048) * 4));
                ck(hipMemset(expected, 0xa5, capacity * 4));
                ck(hipMemset(actual, 0xa5, capacity * 4));
                for (int t = 0; t < rows; ++t) {
                    rms_norm_hip(raw + t * 2048, weights, expected + t * 2048, 2048, 1.e-6f);
                }
                trunk::rms_rows_2048<<<rows, 1024>>>(raw, weights, actual);
                compare(expected, actual, capacity * 4, "general RMS/poison bitexact");
                ck(hipMemcpy(inplace, raw, capacity * 4, hipMemcpyDeviceToDevice));
                trunk::rms_rows_2048<<<rows, 1024>>>(inplace, weights, inplace);
                compare(expected, inplace, rows * 2048 * 4, "inplace general RMS bitexact");
            }
        }
        for (auto fn : { reinterpret_cast<const void *>(trunk::gatednorm_rows),
                         reinterpret_cast<const void *>(trunk::rms_rows_2048) }) {
            hipFuncAttributes a{};
            ck(hipFuncGetAttributes(&a, fn));
            int blocks = 0, threads = fn == reinterpret_cast<const void *>(trunk::gatednorm_rows) ? 256 : 1024;
            ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, threads, 0));
            need(blocks > 0, "invalid norm occupancy");
            printf("norm_resource threads=%d registers=%d shared=%zu local=%zu blocks_per_CU=%d\n", threads, a.numRegs,
                   a.sharedSizeBytes, a.localSizeBytes, blocks);
        }
        puts("PASS norm: eight adversarial families x T1..4, nonuniform weights, extreme gates, poison, inplace");
    } catch (const std::exception & e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
