#pragma once

#include "backend.hpp"

namespace gungnir::m4 {

inline constexpr int    replay_dim = 128, replay_key_heads = 16, replay_value_heads = 32;
inline constexpr int    replay_channels = 8192, replay_values = 4096, replay_keys = 2048;
inline constexpr int    replay_capacity = 3;
inline constexpr int    journal_k = 0, journal_v = 2048, journal_g = 6144, journal_beta = 6176;
inline constexpr int    journal_conv = 6208, journal_stride = 14400;
inline constexpr size_t replay_journal_floats = replay_capacity * journal_stride;
inline constexpr size_t replay_state_floats   = replay_values * replay_dim;
inline constexpr size_t replay_history_floats = replay_channels * 3;

// One layer. Buffers must be disjoint, including the two journal banks. No state
// checkpoint exists. Each bank holds three rows of [k,v,g,beta,raw-conv-input].
// Two banks: 345600 bytes/layer (10368000 bytes for all 30 GDN layers).
// Unique journal payload/cycle: 57600 * (accepted + rows-1) bytes/layer,
// including raw convolution rows; qkv-only payload is 24832 per journal row.
// These are payload estimates, not DRAM counters: k/g/beta are reused by waves.
struct ReplayView {
    float * state       = nullptr;
    float * convhistory = nullptr;
    float * journal[2]  = { nullptr, nullptr };

    __host__ __device__ ReplayView for_slot(int slot) const {
        return {
            state + slot * replay_state_floats,
            convhistory + slot * replay_history_floats,
            { journal[0] + slot * replay_journal_floats, journal[1] + slot * replay_journal_floats }
        };
    }
};

// old_bank identifies the PREVIOUS cycle's journal; new bank is old_bank ^ 1.
// previous_rows counts valid speculative rows (0..3), NOT the anchor.
// accepted counts the visible accepted draft prefix (rows 1..accepted), NOT the
// correction/bonus token, which becomes this cycle's row-0 anchor.
// Before this cycle state/history represent the previous anchor. On return they
// represent THIS anchor, including the lazily replayed accepted prefix.
// next anchor position = previous base + clamped accepted + 1.
// After completion: old_bank ^= 1; previous_rows = rows-1; set accepted from
// verification before the next call. Never change metadata while a phase runs.
struct ReplayCycle {
    int rows          = 1;
    int previous_rows = 0;
    int accepted      = 0;
    int old_bank      = 0;
};

enum class ReplayGates { transformed, logits };

// transformed: g already exp(softplus(alpha+dt)*decay), beta already sigmoid.
// logits: g points to alpha; dt and decay are [32]; beta is pre-sigmoid.
struct ReplayInput {
    const float * qkv   = nullptr;  // [rows,8192], normalized q/k, unchanged v
    const float * g     = nullptr;  // [rows,32]
    const float * beta  = nullptr;
    const float * dt    = nullptr;
    const float * decay = nullptr;
    ReplayGates   gates = ReplayGates::transformed;
};

__host__ __device__ inline int replay_accepted(const ReplayCycle & c) {
    const int valid = c.previous_rows < 0 ? 0 : (c.previous_rows > 3 ? 3 : c.previous_rows);
    return c.accepted < 0 ? 0 : (c.accepted > valid ? valid : c.accepted);
}

// Host validation rejects invalid rows/parity/pointers; counts are clamped.
// qkv-only calls neither read nor write convhistory/raw-conv journal fields.
void replay_qkv_hip(ReplayView  view,
                    ReplayCycle cycle,
                    ReplayInput input,
                    float *     raw,
                    hipStream_t stream  = nullptr,
                    int         blocks  = 20,
                    int         threads = 1024);
// raw_input and conv_workspace are disjoint [rows,8192]; output raw [rows,4096].
void replay_raw_hip(ReplayView    view,
                    ReplayCycle   cycle,
                    const float * raw_input,
                    const float * conv_weight,
                    ReplayInput   gates,
                    float *       conv_workspace,
                    float *       raw,
                    float         epsilon = 1.e-6f,
                    hipStream_t   stream  = nullptr,
                    int           blocks  = 20,
                    int           threads = 1024);
// Clears state/history and invalidates both journals. Caller resets metadata to
// ReplayCycle{} (rows may then be set). No per-cycle clear/copy is necessary.
void replay_reset_hip(ReplayView view, hipStream_t stream = nullptr);

#if defined(__HIPCC__)
__device__ __forceinline__ float replay_sum(float x) {
#    pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        x += __shfl_xor(x, mask, 32);
    }
    return x;
}

__device__ __forceinline__ void replay_gate(const ReplayInput & in, int row, int head, float & g, float & b) {
    g = in.g[row * 32 + head];
    b = in.beta[row * 32 + head];
    if (in.gates == ReplayGates::logits) {
        const float a  = g + in.dt[head];
        const float sp = a > 20.f ? a : logf(1.f + expf(a));
        g              = expf(sp * in.decay[head]);
        b              = 1.f / (1.f + expf(-b));
    }
}

// All grid threads call each phase. Caller supplies a GRID barrier between
// conv -> normalize -> save/recur and after recur before reusing any buffers.
// save and recur may run sequentially without a barrier: they access different
// banks. Metadata must be uniform and valid; blockDim.x is a multiple of 32.
__device__ __forceinline__ void replay_conv(const ReplayView &  v,
                                            const ReplayCycle & c,
                                            const float *       input,
                                            const float *       weight,
                                            float *             output) {
    const float * old  = v.journal[c.old_bank];
    float *       next = v.journal[c.old_bank ^ 1];
    for (int ch = blockIdx.x * blockDim.x + threadIdx.x; ch < replay_channels; ch += gridDim.x * blockDim.x) {
        float h0 = v.convhistory[ch * 3], h1 = v.convhistory[ch * 3 + 1], h2 = v.convhistory[ch * 3 + 2];
        for (int r = 0; r < replay_accepted(c); ++r) {
            h0 = h1;
            h1 = h2;
            h2 = old[r * journal_stride + journal_conv + ch];
        }
        for (int r = 0; r < c.rows; ++r) {
            const float x   = input[r * replay_channels + ch];
            float       sum = 0;
            sum             = fmaf(h0, weight[ch * 4], sum);
            sum             = fmaf(h1, weight[ch * 4 + 1], sum);
            sum             = fmaf(h2, weight[ch * 4 + 2], sum);
            sum             = fmaf(x, weight[ch * 4 + 3], sum);
            h0              = h1;
            h1              = h2;
            h2              = x;
            if (r == 0) {
                v.convhistory[ch * 3]     = h0;
                v.convhistory[ch * 3 + 1] = h1;
                v.convhistory[ch * 3 + 2] = h2;
            } else {
                next[(r - 1) * journal_stride + journal_conv + ch] = x;
            }
            output[r * replay_channels + ch] = sum / (1.f + expf(-sum));
        }
    }
}

// At least 128 threads/block, scratch has blockDim.x/32 floats, shared per CTA.
// Matches hip_mixers' 256-thread RMS/L2 reduction, including zero warp padding.
__device__ __forceinline__ void replay_normalize(const ReplayCycle & c, float * qkv, float epsilon, float * scratch) {
    const int tid = threadIdx.x, lane = tid % 32;
    for (int task = blockIdx.x; task < c.rows * 32; task += gridDim.x) {
        float * x   = qkv + (task / 32) * replay_channels + (task % 32) * 128;
        float   sum = tid < 128 ? x[tid] * x[tid] : 0.f;
        sum         = replay_sum(sum);
        if (lane == 0) {
            scratch[tid / 32] = sum;
        }
        __syncthreads();
        sum               = replay_sum(lane < 4 ? scratch[lane] : 0.f);
        const float scale = rsqrtf(sum / 128.f + epsilon / 128.f);
        __syncthreads();
        if (tid < 128) {
            x[tid] = (1.f / sqrtf(128.f)) * (scale * x[tid]);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void replay_save(const ReplayView & v, const ReplayCycle & c, const ReplayInput & in) {
    float * next = v.journal[c.old_bank ^ 1];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (c.rows - 1) * journal_conv; i += gridDim.x * blockDim.x) {
        const int r = i / journal_conv, j = i % journal_conv;
        float     x;
        if (j < journal_g) {
            x = in.qkv[(r + 1) * replay_channels + replay_keys + j];
        } else {
            float g, b;
            replay_gate(in, r + 1, (j - journal_g) % 32, g, b);
            x = j < journal_beta ? g : b;
        }
        next[r * journal_stride + j] = x;
    }
}

// Head-blocked recurrence: each wave owns one head and reuses its transformed gates
// across that head's columns. The dispatcher retains the flat path for fewer than 32 waves.
__device__ __forceinline__ void replay_recur_head_blocked(const ReplayView &  v,
                                                          const ReplayCycle & c,
                                                          const ReplayInput & in,
                                                          float *             raw) {
    const int     lane     = threadIdx.x % 32;
    const int     warp     = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int     warps    = gridDim.x * (blockDim.x / 32);
    const int     heads    = replay_values / 128;
    const int     per_head = warps / heads;
    const float * old      = v.journal[c.old_bank];
    const int     accepted = replay_accepted(c);
    const int     head     = warp % heads;
    const int     slot     = warp / heads;
    if (slot >= per_head) {
        return;  // Surplus waves do not change the per-head column partition.
    }
    const int kh = head % 16;
    float     gate_g[4], gate_b[4];
    for (int step = 0; step < c.rows; ++step) {
        replay_gate(in, step, head, gate_g[step], gate_b[step]);
    }
    for (int col = head * 128 + slot; col < head * 128 + 128; col += per_head) {
        float s[4];
#    pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[j] = v.state[col * 128 + lane + j * 32];
        }
        for (int step = -accepted; step < c.rows; ++step) {
            const bool    pending = step < 0;
            const float * jr      = pending ? old + (step + accepted) * journal_stride : nullptr;
            const float * k       = pending ? jr + kh * 128 : in.qkv + step * replay_channels + 2048 + kh * 128;
            float         g, b;
            if (pending) {
                g = jr[journal_g + head];
                b = jr[journal_beta + head];
            } else {
                g = gate_g[step];
                b = gate_b[step];
            }
            float pred = 0;
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                pred = fmaf(s[j], k[lane + j * 32], pred);
            }
            pred               = replay_sum(pred);
            const float value  = pending ? jr[journal_v + col] : in.qkv[step * replay_channels + 4096 + col];
            const float delta  = (value - g * pred) * b;
            float       result = 0;
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = lane + j * 32;
                s[j]          = fmaf(g, s[j], k[idx] * delta);
                if (step == 0) {
                    v.state[col * 128 + idx] = s[j];
                }
                if (!pending) {
                    result = fmaf(s[j], in.qkv[step * replay_channels + kh * 128 + idx], result);
                }
            }
            if (!pending) {
                result = replay_sum(result);
                if (lane == 0) {
                    raw[step * replay_values + col] = result * (1.f / sqrtf(128.f));
                }
            }
        }
    }
}

// A logical 32-lane wave owns one state column, four FP32 registers/lane.
// Exactly one state read + one anchor write, independent of rows/accepted.
// Compile without fast-math. Dot FIRST, then decay; preserve the explicit FMA
// operand order below (fma(g,state,k*delta)), matching hip_mixers.hip at -O3.
__device__ __forceinline__ void replay_recur(const ReplayView &  v,
                                             const ReplayCycle & c,
                                             const ReplayInput & in,
                                             float *             raw) {
    if (gridDim.x * (blockDim.x / 32) >= replay_value_heads) {
        replay_recur_head_blocked(v, c, in, raw);
        return;
    }
    const int     lane = threadIdx.x % 32;
    const float * old  = v.journal[c.old_bank];
    for (int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32; col < replay_values;
         col += gridDim.x * (blockDim.x / 32)) {
        const int head = col / 128, kh = head % 16;
        float     s[4];
#    pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[j] = v.state[col * 128 + lane + j * 32];
        }
        const int accepted = replay_accepted(c);
        for (int step = -accepted; step < c.rows; ++step) {
            const bool    pending = step < 0;
            const float * jr      = pending ? old + (step + accepted) * journal_stride : nullptr;
            const float * k       = pending ? jr + kh * 128 : in.qkv + step * replay_channels + 2048 + kh * 128;
            float         g, b;
            if (pending) {
                g = jr[journal_g + head];
                b = jr[journal_beta + head];
            } else {
                replay_gate(in, step, head, g, b);
            }
            float pred = 0;
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                pred = fmaf(s[j], k[lane + j * 32], pred);
            }
            pred               = replay_sum(pred);
            const float value  = pending ? jr[journal_v + col] : in.qkv[step * replay_channels + 4096 + col];
            const float delta  = (value - g * pred) * b;
            float       result = 0;
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = lane + j * 32;
                s[j]          = fmaf(g, s[j], k[idx] * delta);
                if (step == 0) {
                    v.state[col * 128 + idx] = s[j];
                }
                if (!pending) {
                    result = fmaf(s[j], in.qkv[step * replay_channels + kh * 128 + idx], result);
                }
            }
            if (!pending) {
                result = replay_sum(result);
                if (lane == 0) {
                    raw[step * replay_values + col] = result * (1.f / sqrtf(128.f));
                }
            }
        }
    }
}
#endif
}  // namespace gungnir::m4
