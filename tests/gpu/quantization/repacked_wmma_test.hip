#include "m4_quant.hpp"

#include <hip/hip_runtime.h>

#include <chrono>

extern "C" int repacked_wmma_native(const void *                 w,
                                    const float *                x,
                                    signed char *                q,
                                    float *                      d,
                                    float *                      y,
                                    const gungnir::m4::Control * control,
                                    hipStream_t                  stream) {
    try {
        gungnir::m4::quantize(x, q, d, d + 256, 2048, false, control, stream);
        gungnir::Matrix matrix{ w, 8, 2048, 8192, 1, 17825792 };
        gungnir::m4::project(matrix, q, d, y, control, nullptr, false, nullptr, stream);
        return int(hipGetLastError());
    } catch (...) {
        return int(hipErrorUnknown);
    }
}

extern "C" int
repacked_wmma_run(int, const void *, const float *, signed char *, float *, float *, int, int, hipStream_t);

extern "C" int repacked_wmma_measure(int           mode,
                                     const void *  w,
                                     const float * x,
                                     signed char * q,
                                     float *       d,
                                     float *       y,
                                     int           rows,
                                     int           cols,
                                     hipStream_t   stream,
                                     int           iterations,
                                     double *      times) {
    if (iterations <= 0 || !times) {
        return int(hipErrorInvalidValue);
    }
    hipEvent_t start = nullptr, stop = nullptr;
    hipError_t error = hipEventCreate(&start);
    if (error != hipSuccess) {
        return int(error);
    }
    error = hipEventCreate(&stop);
    if (error != hipSuccess) {
        hipEventDestroy(start);
        return int(error);
    }
    auto begin = std::chrono::steady_clock::now();
    error      = hipEventRecord(start, stream);
    for (int i = 0; error == hipSuccess && i < iterations; ++i) {
        error = hipError_t(repacked_wmma_run(mode, w, x, q, d, y, rows, cols, stream));
    }
    if (error == hipSuccess) {
        error = hipEventRecord(stop, stream);
    }
    auto submitted = std::chrono::steady_clock::now();
    if (error == hipSuccess) {
        error = hipEventSynchronize(stop);
    }
    auto  end     = std::chrono::steady_clock::now();
    float elapsed = 0;
    if (error == hipSuccess) {
        error = hipEventElapsedTime(&elapsed, start, stop);
    }
    times[0] = elapsed / iterations;
    times[1] = std::chrono::duration<double, std::milli>(end - begin).count() / iterations;
    times[2] = std::chrono::duration<double, std::milli>(submitted - begin).count() / iterations;
    hipEventDestroy(stop);
    hipEventDestroy(start);
    return int(error);
}
