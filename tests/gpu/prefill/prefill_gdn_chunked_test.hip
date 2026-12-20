#include "prefill_gdn.hpp"
#include "prefill_gdn_chunked.hpp"

#include <exception>

extern "C" size_t gungnir_chunk_workspace(int rows) {
    try {
        return gungnir::prefill_gdn_chunked_workspace_floats(rows);
    } catch (const std::exception &) {
        return 0;
    }
}

extern "C" int gungnir_chunk_check(int           mode,
                                   int           rows,
                                   int           base,
                                   const float * qkv,
                                   const float * z,
                                   const float * alpha,
                                   const float * beta,
                                   const float * cw,
                                   const float * dt,
                                   const float * decay,
                                   const float * nw,
                                   float *       history,
                                   float *       state,
                                   float *       out,
                                   float *       work,
                                   size_t        work_floats) {
    try {
        if (!mode) {
            gungnir::prefill_gdn_ordered({}, qkv, z, alpha, beta, cw, dt, decay, nw, history, state, out, work,
                                         work_floats, rows, base, 8192);
        } else {
            gungnir::prefill_gdn_chunked(qkv, z, alpha, beta, cw, dt, decay, nw, history, state, out, work, work_floats,
                                         rows, base, 8192,
                                         mode == 1 ? gungnir::GDNChunkMath::FP32 : gungnir::GDNChunkMath::FP16WMMA);
        }
        return 0;
    } catch (const std::exception &) {
        return 1;
    }
}
