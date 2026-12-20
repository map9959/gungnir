#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gungnir {

// Native GGUF storage, ne[0] = cols, ne[1] = rows, optional ne[2] = experts.
struct Matrix {
    const void * data          = nullptr;
    int          type          = 0;
    int          cols          = 0;
    int          rows          = 0;
    int          experts       = 1;
    size_t       expert_stride = 0;
};

void embedding(Matrix weights, int token, float * out, hipStream_t stream = nullptr);
void route_topk_hip_fused(const float * logits,
                          int *         selected,
                          float *       weights,
                          int           experts,
                          int           topk,
                          hipStream_t   stream = nullptr);
void matvec(Matrix weights, const float * x, float * y, hipStream_t stream = nullptr);
void matvec_f32_hip(Matrix weights, const float * x, float * y, hipStream_t stream = nullptr);
void route_topk_hip(const float * logits,
                    int *         selected,
                    float *       weights,
                    int           experts,
                    int           topk,
                    hipStream_t   stream = nullptr);
// x is either one shared vector or selected_count vectors, in selected-ID order.
void expert_matvec(Matrix        weights,
                   const float * x,
                   float *       y,
                   const int *   selected,
                   int           selected_count,
                   bool          separate_inputs,
                   hipStream_t   stream = nullptr);
// Q8_1: per-32 fp16-rounded scale and scaled integer sum, exposed as floats.
void quantize_q8_1(const float * x,
                   int8_t *      quant,
                   float *       scale,
                   float *       sum,
                   int           cols,
                   int           rows,
                   hipStream_t   stream = nullptr);
void expert_matvec_q8_1(Matrix         weights,
                        const int8_t * x,
                        const float *  scale,
                        const float *  sum,
                        float *        y,
                        const int *    selected,
                        int            selected_count,
                        bool           separate_inputs,
                        hipStream_t    stream = nullptr);
// HIP llama.cpp uses the original FP32 activation sum in Q8_1, rounded to fp16.
void quantize_q8_1_hip(const float * x,
                       int8_t *      quant,
                       float *       scale,
                       float *       sum,
                       int           cols,
                       int           rows,
                       hipStream_t   stream = nullptr);
// selected=nullptr selects the sole dense matrix; otherwise use all requested experts.
void matvec_q8_1_hip(Matrix         weights,
                     const int8_t * x,
                     const float *  scale,
                     const float *  sum,
                     float *        y,
                     const int *    selected,
                     int            count,
                     bool           separate_inputs,
                     hipStream_t    stream = nullptr);
void rms_norm(const float * x, const float * weight, float * out, int n, float epsilon, hipStream_t stream = nullptr);
void residual_add(float * residual, const float * update, int n, hipStream_t stream = nullptr);
void silu_product(const float * gate, const float * up, float * out, int n, hipStream_t stream = nullptr);
void route_topk(const float * logits,
                int *         selected,
                float *       weights,
                int           experts,
                int           topk,
                hipStream_t   stream = nullptr);
void combine_experts(float *       residual,
                     const float * expert_outputs,
                     const float * weights,
                     const float * shared_output,
                     const float * shared_gate,
                     int           dim,
                     int           topk,
                     hipStream_t   stream = nullptr);

void combine_experts_hip(float *       residual,
                         const float * expert_outputs,
                         const float * weights,
                         const float * shared_output,
                         const float * shared_gate,
                         int           dim,
                         int           topk,
                         hipStream_t   stream = nullptr);

struct GDNConfig {
    int key_heads   = 16;
    int value_heads = 32;
    int head_dim    = 128;
    int conv_width  = 4;
};

struct AttentionConfig {
    int   query_heads = 16;
    int   kv_heads    = 2;
    int   head_dim    = 256;
    int   rope_dim    = 64;
    float rope_base   = 10000000.0f;
};

size_t gdn_workspace_floats(GDNConfig config);
void   rms_norm_hip(const float * x,
                    const float * weight,
                    float *       out,
                    int           n,
                    float         epsilon,
                    hipStream_t   stream = nullptr);
void   gdn_step_hip(GDNConfig     config,
                    const float * qkv,
                    const float * z,
                    const float * alpha,
                    const float * beta,
                    const float * conv_weight,
                    const float * dt,
                    const float * decay,
                    const float * norm_weight,
                    float *       conv_state,
                    float *       recurrent,
                    float *       out,
                    float *       workspace,
                    float         epsilon,
                    hipStream_t   stream = nullptr);
// conv_state layout [channel][conv_width-1], recurrent [value_head][value_dim][key_dim].
void   gdn_step(GDNConfig     config,
                const float * qkv,
                const float * z,
                const float * alpha,
                const float * beta,
                const float * conv_weight,
                const float * dt,
                const float * decay,
                const float * norm_weight,
                float *       conv_state,
                float *       recurrent,
                float *       out,
                float *       workspace,
                float         epsilon,
                hipStream_t   stream = nullptr);

size_t attention_workspace_floats(AttentionConfig config, int capacity);
void   attention_step_hip(AttentionConfig config,
                          const float *   qgate,
                          const float *   key,
                          const float *   value,
                          const float *   query_norm,
                          const float *   key_norm,
                          int             position,
                          int             capacity,
                          void *          key_cache,
                          void *          value_cache,
                          float *         out,
                          float *         workspace,
                          float           epsilon,
                          hipStream_t     stream = nullptr);
// FP16 KV caches [kv_head][capacity][head_dim]. Q+gate projection is interleaved
// [query_head][2*head_dim]; all text RoPE position components equal position.
void   attention_step(AttentionConfig config,
                      const float *   qgate,
                      const float *   key,
                      const float *   value,
                      const float *   query_norm,
                      const float *   key_norm,
                      int             position,
                      int             capacity,
                      void *          key_cache,
                      void *          value_cache,
                      float *         out,
                      float *         workspace,
                      float           epsilon,
                      hipStream_t     stream = nullptr);

}  // namespace gungnir
