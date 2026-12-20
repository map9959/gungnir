// Python-driven independent FP64 canonical-dequant oracle and retained native DSO.
#include "prefill_matrix.hpp"

#include <cstdio>
#include <exception>

// Pin the retained ABI even when the private pipeline widens its own map type.
namespace gungnir::prefill {
struct Routing;
void project(Matrix, const int8_t *, const float *, float *, int, const Routing *, bool);
}  // namespace gungnir::prefill

extern "C" {
int matrix_test_project(gungnir::Matrix                          w,
                        const int8_t *                           x,
                        const float *                            s,
                        float *                                  y,
                        int                                      rows,
                        const gungnir::matrix_prefill::Routing * map,
                        bool                                     separate,
                        int                                      tile,
                        unsigned long long *                     bytes) {
    try {
        gungnir::matrix_prefill::project_bf16(w, x, s, y, rows, map, separate, tile, bytes);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return -1;
    }
}

int matrix_test_compact(const int * ids, int rows, gungnir::matrix_prefill::Routing * map) {
    try {
        gungnir::matrix_prefill::compact(ids, rows, map);
        return 0;
    } catch (...) {
        return -1;
    }
}

int matrix_test_native(gungnir::Matrix w, const int8_t * x, const float * s, float * y, int rows) {
    try {
        for (int t = 0; t < rows; ++t) {
            gungnir::prefill::project(w, x + size_t(t) * w.cols, s + size_t(t) * (w.cols / 32), y + size_t(t) * w.rows,
                                      1, nullptr, false);
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

int matrix_test_resources(int type, int tile, gungnir::matrix_prefill::Resources * out) {
    try {
        *out = gungnir::matrix_prefill::resources(type, tile);
        return 0;
    } catch (...) {
        return -1;
    }
}

void matrix_test_activate(const float * gate,
                          const float * up,
                          float *       activated,
                          int8_t *      quant,
                          float *       scales,
                          float *       sums,
                          int           rows) {
    gungnir::silu_product(gate, up, activated, rows * 8 * 512);
    gungnir::quantize_q8_1_hip(activated, quant, scales, sums, 512, rows * 8);
}

void matrix_test_merge(float *       residual,
                       const float * down,
                       const float * weights,
                       const float * shared,
                       const float * gate,
                       int           rows,
                       int           width) {
    for (int r = 0; r < rows; ++r) {
        gungnir::combine_experts_hip(residual + r * width, down + r * 8 * width, weights + r * 8, shared + r * width,
                                     gate + r, width, 8);
    }
}
}
