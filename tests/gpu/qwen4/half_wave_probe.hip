#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
using H = _Float16 __attribute__((ext_vector_type(16)));
using A = float __attribute__((ext_vector_type(8)));

static void check(hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(e));
        std::exit(2);
    }
}

// Probe gfx1151 directly. Each channel has distinct weights, including
// channels that share a lane index modulo 16.
__global__ void probe(const _Float16 * x, const _Float16 * w, float * out, int uses) {
    int lane = threadIdx.x;
    int t    = (lane % 16) / 2;
    if (t >= uses) {
        t = 0;
    }
    A a{};
    for (int k = 0; k < 64; k += 16) {
        H v, b;
        __builtin_memcpy(&v, x + t * 64 + k, sizeof(v));
        __builtin_memcpy(&b, w + lane * 64 + k, sizeof(b));
        a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v, b, a);
    }
    for (int i = 0; i < uses; ++i) {
        out[lane * 8 + i] = a[i];
    }
}

int main() {
    _Float16 x[8 * 64], w[32 * 64], *dx, *dw;
    float    y[32 * 8], *dy;
    check(hipMalloc(&dx, sizeof(x)));
    check(hipMalloc(&dw, sizeof(w)));
    check(hipMalloc(&dy, sizeof(y)));
    float    worst = 0;
    unsigned state = 121;
    auto     next  = [&]() {
        state = 1664525u * state + 1013904223u;
        return _Float16(int(state >> 27) - 16);
    };
    for (int pass = 0; pass < 33; ++pass) {
        for (int i = 0; i < 8 * 64; ++i) {
            x[i] = pass ? next() : _Float16(i / 64 + 1);
        }
        for (int i = 0; i < 32 * 64; ++i) {
            w[i] = pass ? next() : _Float16(i / 64 + 1);
        }
        check(hipMemcpy(dx, x, sizeof(x), hipMemcpyHostToDevice));
        check(hipMemcpy(dw, w, sizeof(w), hipMemcpyHostToDevice));
        for (int uses = 1; uses <= 8; ++uses) {
            probe<<<1, 32>>>(dx, dw, dy, uses);
            check(hipGetLastError());
            check(hipMemcpy(y, dy, sizeof(y), hipMemcpyDeviceToHost));
            for (int c = 0; c < 32; ++c) {
                for (int t = 0; t < uses; ++t) {
                    float ref = 0;
                    for (int k = 0; k < 64; ++k) {
                        ref += float(x[t * 64 + k]) * float(w[c * 64 + k]);
                    }
                    float diff = __builtin_fabsf(y[c * 8 + t] - ref);
                    if (diff > worst) {
                        worst = diff;
                    }
                    if (!(diff <= 0.002f)) {
                        std::printf("pass=%d uses=%d channel=%d token=%d got=%a ref=%a\n", pass, uses, c, t,
                                    y[c * 8 + t], ref);
                        return 1;
                    }
                }
            }
        }
    }
    check(hipFree(dx));
    check(hipFree(dw));
    check(hipFree(dy));
    std::printf("PASS: 32 channels, 1..8 uses, 33 inputs, K=64 max_abs=%g\n", worst);
}
