#include "backend.hpp"
#include "megakernel.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string last_error;

void hip_check(hipError_t status) {
    if (status != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(status));
    }
}

template <class F> int guarded(F operation) {
    try {
        operation();
        hip_check(hipGetLastError());
        last_error.clear();
        return 0;
    } catch (const std::exception & error) {
        last_error = error.what();
        return -1;
    }
}
}  // namespace

using namespace gungnir;
extern "C" {
int g_mk_create(int capacity, void ** handle) {
    return guarded([&] {
        if (!handle) {
            throw std::invalid_argument("null megakernel handle output");
        }
        *handle = mk_create(capacity);
    });
}

int g_mk_destroy(void * handle) {
    return guarded([&] { mk_destroy(static_cast<MKHandle *>(handle)); });
}

int g_mk_layer(void * handle, int layer, bool attention) {
    return guarded([&] { mk_set_layer(static_cast<MKHandle *>(handle), layer, attention); });
}

int g_mk_matrix(void * handle, int layer, int role, Matrix matrix) {
    return guarded([&] { mk_set_matrix(static_cast<MKHandle *>(handle), layer, role, matrix); });
}

int g_mk_vector(void * handle, int layer, int role, void * pointer) {
    return guarded([&] { mk_set_vector(static_cast<MKHandle *>(handle), layer, role, pointer); });
}

int g_mk_finalize(void * handle, Matrix embedding, Matrix head, const float * norm) {
    return guarded([&] { mk_finalize(static_cast<MKHandle *>(handle), embedding, head, norm); });
}

int g_mk_step(void * handle, int token, int position, float * logits, int * argmax) {
    return guarded([&] { mk_step(static_cast<MKHandle *>(handle), token, position, logits, argmax); });
}

int g_mk_copy_hidden(void * handle, float * output) {
    return guarded([&] { mk_copy_hidden(static_cast<MKHandle *>(handle), output); });
}

int g_mk_resources(void * handle, int * counts, size_t * sizes) {
    return guarded([&] {
        if (!counts || !sizes) {
            throw std::invalid_argument("null M3 resource output");
        }
        const auto r = mk_resources(static_cast<MKHandle *>(handle));
        counts[0]    = r.blocks;
        counts[1]    = r.threads;
        counts[2]    = r.blocks_per_cu;
        counts[3]    = r.compute_units;
        counts[4]    = r.registers;
        sizes[0]     = r.shared_bytes;
        sizes[1]     = r.local_bytes;
    });
}

int g_mk_profile_enable(void * handle, bool enabled) {
    return guarded([&] { mk_profile_enable(static_cast<MKHandle *>(handle), enabled); });
}

int g_mk_profile_layout(int * rows, int * phases, int * work_phases) {
    return guarded([&] {
        if (!rows || !phases || !work_phases) {
            throw std::invalid_argument("null M3 profile layout output");
        }
        *rows        = MKProfileRows;
        *phases      = MKPhaseCount;
        *work_phases = MKWorkPhaseCount;
    });
}

const char * g_mk_profile_phase_name(int phase) {
    return mk_profile_phase_name(phase);
}

int g_mk_profile_resources(void * handle, int * counts, size_t * sizes) {
    return guarded([&] {
        if (!counts || !sizes) {
            throw std::invalid_argument("null M3 resource output");
        }
        const auto r = mk_profile_resources(static_cast<MKHandle *>(handle));
        counts[0]    = r.blocks;
        counts[1]    = r.threads;
        counts[2]    = r.blocks_per_cu;
        counts[3]    = r.compute_units;
        counts[4]    = r.registers;
        sizes[0]     = r.shared_bytes;
        sizes[1]     = r.local_bytes;
    });
}

int g_mk_profile_read(void * handle, unsigned long long * ticks, size_t count) {
    return guarded([&] { mk_profile_read(static_cast<MKHandle *>(handle), ticks, count); });
}

int g_mk_step_timed(void * handle, int token, int position, float * logits, int * argmax, float * ms) {
    return guarded([&] {
        if (!ms) {
            throw std::invalid_argument("null M3 elapsed output");
        }
        *ms = mk_step_timed(static_cast<MKHandle *>(handle), token, position, logits, argmax);
    });
}

const char * g_last_error() {
    return last_error.c_str();
}

int g_init() {
    return guarded([] {
        hip_check(hipSetDevice(0));
        hipDeviceProp_t prop{};
        hip_check(hipGetDeviceProperties(&prop, 0));
        if (std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0 || prop.warpSize != 32) {
            throw std::runtime_error("M2 backend requires gfx1151 with wave32");
        }
    });
}

int g_alloc(size_t bytes, void ** result) {
    return guarded([&] { hip_check(hipMalloc(result, bytes)); });
}

int g_free(void * pointer) {
    return guarded([&] { hip_check(hipFree(pointer)); });
}

// Read-only hipMalloc-range evidence. No allocation, device switch or synchronization.
// Outputs are invalid on failure; publish only after guarded's final HIP status check.
int g_allocation_query_v1(const void * pointer, void ** base, size_t * bytes, int * device, int * current_device) {
    if (base) {
        *base = nullptr;
    }
    if (bytes) {
        *bytes = 0;
    }
    if (device) {
        *device = -1;
    }
    if (current_device) {
        *current_device = -1;
    }
    hipDeviceptr_t        allocation = nullptr;
    size_t                extent     = 0;
    int                   current    = -1;
    hipPointerAttribute_t attributes{};
    const int             status = guarded([&] {
        if (!pointer || !base || !bytes || !device || !current_device) {
            throw std::invalid_argument("null allocation query argument");
        }
        hip_check(hipGetDevice(&current));
        hip_check(hipPointerGetAttributes(&attributes, pointer));
        if (attributes.type != hipMemoryTypeDevice || attributes.isManaged != 0 || attributes.device < 0 ||
            attributes.device != current) {
            throw std::runtime_error("allocation query requires non-managed device memory on the current device");
        }
        hip_check(hipMemGetAddressRange(&allocation, &extent, const_cast<void *>(pointer)));
        const auto start   = reinterpret_cast<uintptr_t>(allocation);
        const auto address = reinterpret_cast<uintptr_t>(pointer);
        if (!allocation || !extent || extent > std::numeric_limits<uintptr_t>::max() - start || address < start ||
            address - start >= extent) {
            throw std::runtime_error("invalid allocation query range");
        }
    });
    if (status == 0) {
        *base           = allocation;
        *bytes          = extent;
        *device         = attributes.device;
        *current_device = current;
    }
    return status;
}

int g_zero(void * pointer, size_t bytes) {
    return guarded([&] { hip_check(hipMemset(pointer, 0, bytes)); });
}

int g_copy(void * dst, const void * src, size_t bytes, int kind) {
    return guarded([&] {
        if (kind < 1 || kind > 3) {
            throw std::runtime_error("invalid copy kind");
        }
        hip_check(hipMemcpy(dst, src, bytes, static_cast<hipMemcpyKind>(kind)));
    });
}

int g_sync() {
    return guarded([] { hip_check(hipDeviceSynchronize()); });
}

int g_memory(size_t * free_bytes, size_t * total_bytes) {
    return guarded([&] { hip_check(hipMemGetInfo(free_bytes, total_bytes)); });
}

int g_embedding(Matrix m, int token, float * out) {
    return guarded([&] { embedding(m, token, out); });
}

int g_matvec(Matrix m, const float * x, float * y) {
    return guarded([&] { matvec(m, x, y); });
}

int g_expert_matvec(Matrix m, const float * x, float * y, const int * selected, int count, bool separate) {
    return guarded([&] { expert_matvec(m, x, y, selected, count, separate); });
}

int g_quantize_q8_1(const float * x, int8_t * q, float * scale, float * sum, int cols, int rows) {
    return guarded([&] { quantize_q8_1(x, q, scale, sum, cols, rows); });
}

int g_expert_q8_1(Matrix         m,
                  const int8_t * x,
                  const float *  scale,
                  const float *  sum,
                  float *        y,
                  const int *    selected,
                  int            count,
                  bool           separate) {
    return guarded([&] { expert_matvec_q8_1(m, x, scale, sum, y, selected, count, separate); });
}

int g_quantize_hip(const float * x, int8_t * q, float * scale, float * sum, int cols, int rows) {
    return guarded([&] { quantize_q8_1_hip(x, q, scale, sum, cols, rows); });
}

int g_matvec_hip(Matrix         m,
                 const int8_t * x,
                 const float *  scale,
                 const float *  sum,
                 float *        y,
                 const int *    selected,
                 int            count,
                 bool           separate) {
    return guarded([&] { matvec_q8_1_hip(m, x, scale, sum, y, selected, count, separate); });
}

int g_combine_hip(float *       residual,
                  const float * experts,
                  const float * weights,
                  const float * shared,
                  const float * shared_gate,
                  int           dim,
                  int           topk) {
    return guarded([&] { combine_experts_hip(residual, experts, weights, shared, shared_gate, dim, topk); });
}

int g_matvec_f32_hip(Matrix m, const float * x, float * out) {
    return guarded([&] { matvec_f32_hip(m, x, out); });
}

int g_route_hip(const float * logits, int * ids, float * weights, int experts, int topk) {
    return guarded([&] { route_topk_hip(logits, ids, weights, experts, topk); });
}

int g_attention_hip(AttentionConfig c,
                    const float *   qgate,
                    const float *   key,
                    const float *   value,
                    const float *   qnorm,
                    const float *   knorm,
                    int             position,
                    int             capacity,
                    void *          kc,
                    void *          vc,
                    float *         out,
                    float *         workspace,
                    float           eps) {
    return guarded([&] {
        attention_step_hip(c, qgate, key, value, qnorm, knorm, position, capacity, kc, vc, out, workspace, eps);
    });
}

int g_route_hip_fused(const float * x, int * ids, float * w, int n, int k) {
    return guarded([&] { route_topk_hip_fused(x, ids, w, n, k); });
}

int g_norm_hip(const float * x, const float * w, float * out, int n, float eps) {
    return guarded([&] { rms_norm_hip(x, w, out, n, eps); });
}

int g_gdn_hip(GDNConfig     c,
              const float * qkv,
              const float * z,
              const float * alpha,
              const float * beta,
              const float * conv_weight,
              const float * dt,
              const float * decay,
              const float * norm,
              float *       conv_state,
              float *       recurrent,
              float *       out,
              float *       workspace,
              float         eps) {
    return guarded([&] {
        gdn_step_hip(c, qkv, z, alpha, beta, conv_weight, dt, decay, norm, conv_state, recurrent, out, workspace, eps);
    });
}

int g_norm(const float * x, const float * w, float * out, int n, float eps) {
    return guarded([&] { rms_norm(x, w, out, n, eps); });
}

int g_add(float * x, const float * y, int n) {
    return guarded([&] { residual_add(x, y, n); });
}

int g_silu(const float * gate, const float * up, float * out, int n) {
    return guarded([&] { silu_product(gate, up, out, n); });
}

int g_route(const float * scores, int * ids, float * weights, int experts, int topk) {
    return guarded([&] { route_topk(scores, ids, weights, experts, topk); });
}

int g_combine(float *       residual,
              const float * experts,
              const float * weights,
              const float * shared,
              const float * shared_gate,
              int           dim,
              int           topk) {
    return guarded([&] { combine_experts(residual, experts, weights, shared, shared_gate, dim, topk); });
}

int g_gdn_workspace(GDNConfig c, size_t * count) {
    return guarded([&] {
        if (!count) {
            throw std::invalid_argument("null workspace size output");
        }
        *count = gdn_workspace_floats(c);
    });
}

int g_attn_workspace(AttentionConfig c, int capacity, size_t * count) {
    return guarded([&] {
        if (!count) {
            throw std::invalid_argument("null workspace size output");
        }
        *count = attention_workspace_floats(c, capacity);
    });
}

int g_gdn(GDNConfig     c,
          const float * qkv,
          const float * z,
          const float * alpha,
          const float * beta,
          const float * conv_weight,
          const float * dt,
          const float * decay,
          const float * norm,
          float *       conv_state,
          float *       recurrent,
          float *       out,
          float *       workspace,
          float         eps) {
    return guarded([&] {
        gdn_step(c, qkv, z, alpha, beta, conv_weight, dt, decay, norm, conv_state, recurrent, out, workspace, eps);
    });
}

int g_attention(AttentionConfig c,
                const float *   qgate,
                const float *   key,
                const float *   value,
                const float *   qnorm,
                const float *   knorm,
                int             position,
                int             capacity,
                void *          kc,
                void *          vc,
                float *         out,
                float *         workspace,
                float           eps) {
    return guarded(
        [&] { attention_step(c, qgate, key, value, qnorm, knorm, position, capacity, kc, vc, out, workspace, eps); });
}
}
