#include "prefill_gdn.hpp"

#include <exception>

// Test-only C bridge: reference is the unmodified retained hip_mixers.hip.
extern "C" int gungnir_gdn_check(int           candidate,
                                 int           rows,
                                 int           base,
                                 int           width,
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
        gungnir::GDNConfig c;
        c.conv_width = width;
        if (candidate) {
            gungnir::prefill_gdn_ordered(c, qkv, z, alpha, beta, cw, dt, decay, nw, history, state, out, work,
                                         work_floats, rows, base, 8192);
        } else {
            for (int t = 0; t < rows; ++t) {
                gungnir::gdn_step_hip(c, qkv + t * 8192, z + t * 4096, alpha + t * 32, beta + t * 32, cw, dt, decay, nw,
                                      history, state, out + t * 4096, work, 1.e-6f);
            }
        }
        return 0;
    } catch (const std::exception &) {
        return 1;
    }
}
