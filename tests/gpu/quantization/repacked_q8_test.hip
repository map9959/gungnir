#include <hip/hip_runtime.h>

#include <chrono>

extern "C" int
repacked_q8_run(int, const void *, const float *, signed char *, float *, float *, int, int, hipStream_t);

extern "C" int repacked_q8_measure(int           packed,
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
        error = hipError_t(repacked_q8_run(packed, w, x, q, d, y, rows, cols, stream));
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
