#pragma once

#include "backend.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gungnir {

// DFlash Parallel Block-Diffusion Drafter (standalone C++/HIP).
// Reads target hidden features in-place on device, injects them via fc_proj into a
// shallow N-layer bidirectional block-diffusion drafter, and drafts K = (block_size - 1)
// candidate tokens in a single parallel forward pass (zero autoregressive catch-up!).
struct DFlashConfig {
    int   hidden_dim       = 2048;
    int   target_feat_dim  = 2048;  // concatenated target hidden features (e.g. 5 * 2048 or 1 * 2048)
    int   num_layers       = 5;
    int   num_heads        = 16;
    int   kv_heads         = 2;
    int   head_dim         = 128;
    int   intermediate_dim = 4096;
    int   block_size       = 8;  // anchor + (block_size - 1) masked slots (4..16)
    int   vocab_size       = 248320;
    int   mask_token_id    = 0;
    float rope_base        = 10000000.0f;
    float rms_eps          = 1.e-6f;
};

struct DFlashLayerWeights {
    Matrix        q_proj;               // [hidden_dim -> num_heads * head_dim]
    Matrix        k_proj;               // [hidden_dim -> kv_heads * head_dim]
    Matrix        v_proj;               // [hidden_dim -> kv_heads * head_dim]
    Matrix        o_proj;               // [num_heads * head_dim -> hidden_dim]
    Matrix        gate_proj;            // [hidden_dim -> intermediate_dim]
    Matrix        up_proj;              // [hidden_dim -> intermediate_dim]
    Matrix        down_proj;            // [intermediate_dim -> hidden_dim]
    const float * attn_norm = nullptr;  // [hidden_dim]
    const float * ffn_norm  = nullptr;  // [hidden_dim]
    const float * q_norm    = nullptr;  // optional [head_dim]
    const float * k_norm    = nullptr;  // optional [head_dim]
};

class DFlashHandle;

DFlashHandle * dflash_create(DFlashConfig cfg);
void           dflash_set_feature_proj(DFlashHandle *, Matrix fc_proj, const float * hidden_norm);
void           dflash_set_layer(DFlashHandle *, int layer, DFlashLayerWeights w);
void           dflash_finalize(DFlashHandle *, Matrix embedding, Matrix lm_head, const float * final_norm);

// Parallel block draft in one device call:
//   - d_anchor_token : device [1] anchor token ID
//   - d_target_feats : device [target_feat_dim] (single anchor feature) or [block_size * target_feat_dim]
//   - base_position  : absolute RoPE position of the anchor token
//   - d_draft_tokens : device [block_size] output (slot 0 = anchor, slots 1..block_size-1 = parallel drafts!)
//   - d_draft_logits : optional device [block_size * vocab_size] output logits
void dflash_draft_block(DFlashHandle *,
                        const int *   d_anchor_token,
                        const float * d_target_feats,
                        int           base_position,
                        int *         d_draft_tokens,
                        float *       d_draft_logits = nullptr,
                        hipStream_t   stream         = nullptr);

void dflash_destroy(DFlashHandle *);

}  // namespace gungnir
