// Native oracle adapter, linked against the retained attention DSO. No source
// substitution: dladdr in the Python driver records the actual function binding.
#include "flash_attention.hpp"
#include "m4_attention.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cstdio>

extern "C" const char * gungnir_flash_device_info() {
    static char     text[1024];
    hipDeviceProp_t p{};
    int             device;
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&p, device) != hipSuccess) {
        return nullptr;
    }
    std::snprintf(text, sizeof(text),
                  "{\"name\":\"%s\",\"architecture\":\"%s\",\"scheduling_units\":%d,"
                  "\"wave_size\":%d,\"lds_per_block\":%zu}",
                  p.name, p.gcnArchName, p.multiProcessorCount, p.warpSize, p.sharedMemPerBlock);
    return text;
}

extern "C" const char * gungnir_flash_oracle_binding() {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void *>(&gungnir::m4::attention_batch), &info)) {
        return nullptr;
    }
    return info.dli_fname;
}

extern "C" int gungnir_flash_oracle(const float * q,
                                    const float * k,
                                    const float * v,
                                    const float * qw,
                                    const float * kw,
                                    int           rows,
                                    int           base,
                                    int           capacity,
                                    void *        kc,
                                    void *        vc,
                                    float *       out,
                                    float *       workspace,
                                    float *       normalized) {
    try {
        for (int r = 0; r < rows; r += 4) {
            gungnir::m4::attention_batch(q + r * 8192, k + r * 512, v + r * 512, qw, kw, std::min(4, rows - r),
                                         base + r, capacity, kc, vc, out + r * 4096, workspace, normalized + r * 4608,
                                         1.e-6f, nullptr);
        }
        return int(hipGetLastError());
    } catch (...) {
        return -1;
    }
}
