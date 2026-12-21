#pragma once

#include "m4_paired_gu.hpp"
#include "m4_quant.hpp"
#include "m4_replay.hpp"
#include "m4_router.hpp"
#include "megakernel.hpp"

#include <hip/hip_cooperative_groups.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace gungnir::m4_mk {

inline constexpr int NT        = 512;  // 16 waves/CTA -> 192 VGPR ceiling on gfx1151 (zero register spills!)
inline constexpr int NW        = NT / 32;
inline constexpr int MaxSplits = 20;   // 40 CUs = 20 splits x 2 KV heads

struct LayerDesc {
    Matrix         m[MKMatrixCount];
    void *         v[MKVectorCount]{};
    bool           attention = false;
    m4::ReplayView replay;
};

struct DeviceDesc {
    LayerDesc            layers[40];
    Matrix               embedding, head;
    const float *        outputnorm = nullptr;
    float *              x = nullptr, *norm = nullptr, *update = nullptr;
    float *              qkv = nullptr, *z = nullptr, *alpha = nullptr, *beta = nullptr;
    float *              key = nullptr, *value = nullptr, *mixed = nullptr, *conv = nullptr, *raw = nullptr;
    float *              router = nullptr, *weights = nullptr, *ea = nullptr, *eo = nullptr;
    float *              sa = nullptr, *so = nullptr, *gate = nullptr;
    float *              attention_normalized = nullptr;
    int *                ids                  = nullptr;
    int8_t *             quant                = nullptr;
    float *              scale = nullptr, *sum = nullptr;
    int8_t *             quant_sa = nullptr;
    float *              scale_sa = nullptr, *sum_sa = nullptr;
    m4::Control *        control   = nullptr;
    m4::ExpertUnion *    maps      = nullptr;
    float *              workspace = nullptr;  // Split-KV partials: MaxSplits * 4 * 16 * 258 floats
    unsigned long long * arrivals  = nullptr;
    int                  capacity  = 0;
    bool                 kv_q8     = false;
    float                theta     = 0.0f;
};

struct GridSync {
    unsigned long long * flags;
    unsigned long long   phase = 0;

    __device__ explicit GridSync(unsigned long long * f) : flags(f) {}

    __device__ __forceinline__ void sync() {
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned long long target = ++phase * gridDim.x;
            __hip_atomic_fetch_add(flags, 1ull, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            while (__hip_atomic_load(flags, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) {
            }
        }
        __syncthreads();
    }
};

template <bool Max = false> __device__ __forceinline__ float wave_red(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        const float y = __shfl_xor(x, m, 32);
        x             = Max ? fmaxf(x, y) : (x + y);
    }
    return x;
}

__device__ __forceinline__ float half_at(const unsigned char * p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
}

// One 512-thread CTA owns one row's 2048-dim RMSNorm (+ optional residual add) + Q8_1 quantization.
template <bool AddResidual>
__device__ __forceinline__ void norm_quant_row_2048(float *       x_row,
                                                    const float * upd_row,
                                                    const float * weight,
                                                    float *       norm_row,
                                                    int8_t *      q_row,
                                                    float *       sc_row,
                                                    float *       sm_row,
                                                    float *       scratch) {
    const int tid  = int(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;  // 0..15

    // 512 threads x 4 contiguous floats = 2048 dims (tid*4 .. tid*4+3 -> 16 waves x 4 groups of 32? Wait:
    // keep exact 32-elem Q8 groups per wave: 64 groups / 16 waves = 4 groups/wave -> group = it*16 + wid, col = group*32 + lane!)
    float vals[4];
    float sum = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int col = (it * NW + wid) * 32 + lane;
        float     v   = x_row[col];
        if constexpr (AddResidual) {
            v += upd_row[col];
            x_row[col] = v;
        }
        vals[it] = v;
        sum      = fmaf(v, v, sum);
    }
    sum = wave_red(sum);
    if (!lane) {
        scratch[wid] = sum;
    }
    __syncthreads();
    sum = wave_red(lane < NW ? scratch[lane] : 0.0f);
    __syncthreads();
    const float sc = rsqrtf(sum / 2048.0f + 1.e-6f);

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int   grp = it * NW + wid;
        const int   col = grp * 32 + lane;
        const float y   = (sc * vals[it]) * weight[col];
        norm_row[col]   = y;
        const float mx  = wave_red<true>(fabsf(y));
        const float tot = wave_red(y);
        const float d   = mx / 127.0f;
        q_row[col]      = (mx == 0.0f) ? 0 : int8_t(roundf(y / d));
        if (!lane) {
            sc_row[grp] = __half2float(__float2half_rn(d));
            sm_row[grp] = __half2float(__float2half_rn(tot));
        }
    }
}

// Dense weights and the LM head can be repacked independently. Dispatch by
// matrix so each wave uses the correct row stride and scale layout.
__device__ __forceinline__ void dense_row_task(Matrix         w,
                                               const int8_t * x,
                                               const float *  scale,
                                               float *        y,
                                               int            tokens,
                                               int            row) {
    if (w.type == 100) {
        m4::device::repacked_row_task<100>(w, x, scale, y, tokens, row);
    } else if (w.type == 101) {
        m4::device::repacked_row_task<101>(w, x, scale, y, tokens, row);
    } else {
        m4::device::union_row_task<8>(w, x, scale, y, tokens, nullptr, false, row);
    }
}

// Fused SharedGate + SharedUp + SiLU*Mul (Q8_0, MQ4=100, or RQ8=101 weights, K=2048, N=512 -> 1 wave per row!).
__device__ __forceinline__ void
shared_gu_silu_row(Matrix wg, Matrix wu, const int8_t * x, const float * scale, float * sa, int tokens, int row) {
    const int lane   = int(threadIdx.x) & 31;
    const int sub    = lane & 3;
    const int groups = wg.cols >> 5;
    float     ga[4] = {}, ua[4] = {};

    if (wg.type == 100) {
        const int             g    = lane >> 2;
        const int             nsbs = wg.cols >> 8;
        const unsigned char * gr   = static_cast<const unsigned char *>(wg.data) + size_t(row) * nsbs * 144;
        const unsigned char * ur   = static_cast<const unsigned char *>(wu.data) + size_t(row) * nsbs * 144;
        for (int sb = 0; sb < nsbs; ++sb) {
            const unsigned char * gp  = gr + size_t(sb) * 144;
            const unsigned char * up  = ur + size_t(sb) * 144;
            const unsigned        ghd = (lane < 4) ? reinterpret_cast<const unsigned *>(gp)[lane] : 0u;
            const unsigned        uhd = (lane < 4) ? reinterpret_cast<const unsigned *>(up)[lane] : 0u;
            const unsigned        gs2 = __shfl(ghd, g >> 1, 32);
            const unsigned        us2 = __shfl(uhd, g >> 1, 32);
            const float    dg  = __half2float(__ushort_as_half(uint16_t((g & 1) ? (gs2 >> 16) : (gs2 & 0xFFFFu))));
            const float    du  = __half2float(__ushort_as_half(uint16_t((g & 1) ? (us2 >> 16) : (us2 & 0xFFFFu))));
            const unsigned gw  = reinterpret_cast<const unsigned *>(gp + 16)[lane];
            const unsigned uw  = reinterpret_cast<const unsigned *>(up + 16)[lane];
            const unsigned glo = (((gw & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            const unsigned ghi = ((((gw >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            const unsigned ulo = (((uw & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            const unsigned uhi = ((((uw >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            const int      blk = sb * 8 + g;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < tokens) {
                    const size_t   grp   = size_t(t) * groups + blk;
                    const unsigned xv_lo = *reinterpret_cast<const unsigned *>(x + grp * 32 + 4 * sub);
                    const unsigned xv_hi = *reinterpret_cast<const unsigned *>(x + grp * 32 + 16 + 4 * sub);
                    int            dotg  = __builtin_amdgcn_sudot4(true, glo, true, xv_lo, 0, false);
                    dotg                 = __builtin_amdgcn_sudot4(true, ghi, true, xv_hi, dotg, false);
                    int dotu             = __builtin_amdgcn_sudot4(true, ulo, true, xv_lo, 0, false);
                    dotu                 = __builtin_amdgcn_sudot4(true, uhi, true, xv_hi, dotu, false);
                    const float dx       = scale[grp];
                    ga[t] += (dg * dx) * float(dotg);
                    ua[t] += (du * dx) * float(dotu);
                }
            }
        }
    } else if (wg.type == 101) {
        const int             g    = lane >> 2;
        const int             nsbs = wg.cols >> 8;
        const unsigned char * gr   = static_cast<const unsigned char *>(wg.data) + size_t(row) * nsbs * 272;
        const unsigned char * ur   = static_cast<const unsigned char *>(wu.data) + size_t(row) * nsbs * 272;
        for (int sb = 0; sb < nsbs; ++sb) {
            const unsigned char * gp  = gr + size_t(sb) * 272;
            const unsigned char * up  = ur + size_t(sb) * 272;
            const unsigned        ghd = (lane < 4) ? reinterpret_cast<const unsigned *>(gp)[lane] : 0u;
            const unsigned        uhd = (lane < 4) ? reinterpret_cast<const unsigned *>(up)[lane] : 0u;
            const unsigned        gs2 = __shfl(ghd, g >> 1, 32);
            const unsigned        us2 = __shfl(uhd, g >> 1, 32);
            const float dg  = __half2float(__ushort_as_half(uint16_t((g & 1) ? (gs2 >> 16) : (gs2 & 0xFFFFu))));
            const float du  = __half2float(__ushort_as_half(uint16_t((g & 1) ? (us2 >> 16) : (us2 & 0xFFFFu))));
            const uint2 gq  = reinterpret_cast<const uint2 *>(gp + 16)[lane];
            const uint2 uq  = reinterpret_cast<const uint2 *>(up + 16)[lane];
            const int   blk = sb * 8 + g;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < tokens) {
                    const size_t   grp  = size_t(t) * groups + blk;
                    const unsigned xv0  = *reinterpret_cast<const unsigned *>(x + grp * 32 + 8 * sub);
                    const unsigned xv1  = *reinterpret_cast<const unsigned *>(x + grp * 32 + 8 * sub + 4);
                    int            dotg = __builtin_amdgcn_sudot4(true, gq.x, true, xv0, 0, false);
                    dotg                = __builtin_amdgcn_sudot4(true, gq.y, true, xv1, dotg, false);
                    int dotu            = __builtin_amdgcn_sudot4(true, uq.x, true, xv0, 0, false);
                    dotu                = __builtin_amdgcn_sudot4(true, uq.y, true, xv1, dotu, false);
                    const float dx      = scale[grp];
                    ga[t] += (dg * dx) * float(dotg);
                    ua[t] += (du * dx) * float(dotu);
                }
            }
        }
    } else {
        const size_t          pitch = size_t(groups) * 34;
        const unsigned char * gwp   = static_cast<const unsigned char *>(wg.data) + size_t(row) * pitch;
        const unsigned char * uwp   = static_cast<const unsigned char *>(wu.data) + size_t(row) * pitch;
        for (int blk = lane >> 2; blk < groups; blk += 8) {
            const m4::device::Fragment<8> fg(gwp + size_t(blk) * 34, sub);
            const m4::device::Fragment<8> fu(uwp + size_t(blk) * 34, sub);
            const float                   dg = fg.scale(0), du = fu.scale(0);
            const unsigned                gp0 = fg.packed(0), gp1 = fg.packed(1);
            const unsigned                up0 = fu.packed(0), up1 = fu.packed(1);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < tokens) {
                    const size_t   grp  = size_t(t) * groups + blk;
                    const unsigned xv0  = *reinterpret_cast<const unsigned *>(x + grp * 32 + 8 * sub);
                    const unsigned xv1  = *reinterpret_cast<const unsigned *>(x + grp * 32 + 8 * sub + 4);
                    int            dotg = __builtin_amdgcn_sudot4(true, gp0, true, xv0, 0, false);
                    dotg                = __builtin_amdgcn_sudot4(true, gp1, true, xv1, dotg, false);
                    int dotu            = __builtin_amdgcn_sudot4(true, up0, true, xv0, 0, false);
                    dotu                = __builtin_amdgcn_sudot4(true, up1, true, xv1, dotu, false);
                    const float dx      = scale[grp];
                    ga[t] += (dg * dx) * float(dotg);
                    ua[t] += (du * dx) * float(dotu);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < tokens) {
            ga[t] = wave_red(ga[t]);
            ua[t] = wave_red(ua[t]);
            if (!lane) {
                sa[size_t(t) * wg.rows + row] = (ga[t] / (1.0f + expf(-ga[t]))) * ua[t];
            }
        }
    }
}

// Single-wave top-8 softmax router for 256 experts (used inside block 0 for t = 0..rows-1).
__device__ __forceinline__ void route_topk_wave(const float * logits, int * ids, float * weights) {
    const int lane = int(threadIdx.x) & 31;
    float     vals[8];
    float     mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = logits[lane + i * 32];
        mx      = fmaxf(mx, vals[i]);
    }
    mx        = wave_red<true>(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = expf(vals[i] - mx);
        sum += vals[i];
    }
    const float inv = 1.0f / wave_red(sum);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] *= inv;
    }
    float sel_sum = 0.0f;
    for (int rank = 0; rank < 8; ++rank) {
        float best = -INFINITY;
        int   id   = INT_MAX;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + i * 32;
            if (vals[i] > best || (vals[i] == best && e < id)) {
                best = vals[i];
                id   = e;
            }
        }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor(best, m, 32);
            const int   oi = __shfl_xor(id, m, 32);
            if (ob > best || (ob == best && oi < id)) {
                best = ob;
                id   = oi;
            }
        }
        if ((id & 31) == lane) {
            sel_sum += best;
            vals[id >> 5] = -INFINITY;
        }
        if (lane == 0) {
            ids[rank]     = id;
            weights[rank] = best;
        }
    }
    const float renorm = 1.0f / fmaxf(wave_red(sel_sum), 6.103515625e-5f);
    if (lane < 8) {
        weights[lane] *= renorm;
    }
}

// Q8_0 KV helper: pack 32 floats -> 34-byte Q8_0 block (lane = 0..31 within wave).
__device__ __forceinline__ void store_kv_q8_group(unsigned char * dst34, float val, int lane) {
    const float  mx = wave_red<true>(fabsf(val));
    const float  d  = mx / 127.0f;
    const __half dh = __float2half_rn(d);
    const float  df = __half2float(dh);
    const int8_t q  = (mx == 0.0f) ? 0 : int8_t(roundf(val / df));
    if (lane == 0) {
        const uint16_t bits = __half_as_ushort(dh);
        dst34[0]            = static_cast<unsigned char>(bits & 0xFFu);
        dst34[1]            = static_cast<unsigned char>(bits >> 8);
    }
    reinterpret_cast<int8_t *>(dst34 + 2)[lane] = q;
}

// Q8_0 KV helper: unpack 256-dim Q8_0 vector (8 blocks x 34 bytes = 272 bytes) into LDS float/half!
// 16 threads per token (or 32 threads x 8 dims): here 1 thread reads 8 consecutive int8s from 1 block!
__device__ __forceinline__ void unpack_kv_q8_tile_to_half(const unsigned char * src_base,
                                                          int                   t0,
                                                          int                   cnt,
                                                          __half                dst_s[16][256]) {
    // 512 threads: 16 tokens x 32 threads/token -> each thread unpacks 8 elements of 1 Q8_0 block!
    const int tid = int(threadIdx.x);
    const int lt  = tid >> 5;         // 0..15 (token in tile)
    const int d8  = (tid & 31) << 3;  // 0, 8, ..., 248
    __half2 * hd  = reinterpret_cast<__half2 *>(&dst_s[lt][d8]);
    if (lt < cnt) {
        const unsigned char * blk = src_base + size_t(t0 + lt) * 272 + (d8 >> 5) * 34;
        const float           d   = half_at(blk);
        const int8_t *        qs  = reinterpret_cast<const int8_t *>(blk + 2) + (d8 & 31);
        hd[0]                     = __floats2half2_rn(d * float(qs[0]), d * float(qs[1]));
        hd[1]                     = __floats2half2_rn(d * float(qs[2]), d * float(qs[3]));
        hd[2]                     = __floats2half2_rn(d * float(qs[4]), d * float(qs[5]));
        hd[3]                     = __floats2half2_rn(d * float(qs[6]), d * float(qs[7]));
    } else {
        const __half2 z = __floats2half2_rn(0.0f, 0.0f);
        hd[0]           = z;
        hd[1]           = z;
        hd[2]           = z;
        hd[3]           = z;
    }
}

// ============================================================================
// Phase 4 Unified Persistent Multi-Row Cooperative Megakernel (T = 1..4)
// 1 single cooperative launch (40 blocks x 512 threads) for ALL 40 layers + head + argmax!
// ============================================================================
__global__ __launch_bounds__(NT, 1) void mk4_persistent_megakernel(const DeviceDesc * __restrict__ d,
                                                                   const int * __restrict__ tokens_in,
                                                                   int rows,
                                                                   int base,
                                                                   int previous_rows,
                                                                   int accepted,
                                                                   int old_bank,
                                                                   float * __restrict__ out_logits,
                                                                   int * __restrict__ out_argmax,
                                                                   float * __restrict__ out_hidden,
                                                                   const int * __restrict__ slots     = nullptr,
                                                                   const int * __restrict__ positions = nullptr,
                                                                   int verify_slot                    = 0) {
    __shared__ union {
        float scratch[64];

        struct {
            float x_s[256];
            float red[16];
        } norm_rope;

        struct {
            __half k_s[16][256];  // 8192 B
            __half v_s[16][256];  // 8192 B -> total 16,384 B!
        } attn;

        struct {
            float val[NT];
            int   idx[NT];
        } arg;
    } smem;

    const int blk       = int(blockIdx.x);
    const int nblk      = int(gridDim.x);
    const int tid       = int(threadIdx.x);
    const int lane      = tid & 31;
    const int wid       = tid >> 5;  // 0..15
    const int gwid      = blk * NW + wid;
    const int num_waves = nblk * NW;

    if (blk == 0 && tid == 0) {
        *d->arrivals       = 0ull;
        d->control->tokens = rows;
    }
    cooperative_groups::this_grid().sync();
    GridSync grid(d->arrivals);

    // 1. Cooperative Embedding lookup for rows=1..4.
    for (int idx = blk * NT + tid; idx < rows * 2048; idx += nblk * NT) {
        const int t   = idx >> 11;
        const int col = idx & 2047;
        const int tok = tokens_in[t];
        if (tok < 0 || tok >= d->embedding.rows) {
            d->x[idx] = NAN;
        } else {
            const unsigned char * p =
                static_cast<const unsigned char *>(d->embedding.data) + (size_t(tok) * 64 + (col >> 5)) * 34;
            d->x[idx] = half_at(p) * float(reinterpret_cast<const int8_t *>(p + 2)[col & 31]);
        }
    }
    grid.sync();

    const m4::ReplayCycle cycle{ rows, previous_rows, accepted, old_bank };
    // Independent rows supply distinct slots and their current absolute positions.
    // Null arrays retain the single-sequence anchor + speculative prefix layout.
    auto                  position = [&](int r) {
        return slots ? positions[r] : base + r;
    };
    auto kv_offset = [&](int r) -> size_t {
        return size_t(slots ? slots[r] : verify_slot) * d->capacity * 2 * (d->kv_q8 ? 272 : 512);
    };

    // 2. 40-Layer Persistent Trunk Loop (ZERO host launches!).
    for (int layer = 0; layer < 40; ++layer) {
        const LayerDesc & l = d->layers[layer];
        auto              v = [&](int role) -> float * {
            return static_cast<float *>(l.v[role]);
        };

        // 2a. Fused AttnNorm + Q8_1 Quantize (rows CTAs).
        if (blk < rows) {
            norm_quant_row_2048<false>(d->x + size_t(blk) * 2048, nullptr, v(AttnNorm), d->norm + size_t(blk) * 2048,
                                       d->quant + size_t(blk) * 2048, d->scale + size_t(blk) * 64,
                                       d->sum + size_t(blk) * 64, smem.scratch);
        }
        grid.sync();

        // 2b. Fused Sibling Input Projections (1 grid barrier for Q+K+V or Qkv+GateZ+Alpha+Beta!).
        if (l.attention) {
            // 8192 (Q) + 512 (K) + 512 (V) = 9216 wave tasks.
            for (int task = gwid; task < 9216; task += num_waves) {
                if (task < 8192) {
                    dense_row_task(l.m[Q], d->quant, d->scale, d->qkv, rows, task);
                } else if (task < 8704) {
                    dense_row_task(l.m[K], d->quant, d->scale, d->key, rows, task - 8192);
                } else {
                    dense_row_task(l.m[V], d->quant, d->scale, d->value, rows, task - 8704);
                }
            }
            grid.sync();

            // 2c-Attn Phase 1: Fused Norm + RoPE + KV Cache Write (FP16 or Q8_0!).
            for (int task = blk; task < rows * 18; task += nblk) {
                const int r   = task / 18;
                const int h   = task % 18;
                const int pos = position(r);
                if (tid < 256) {
                    const float val = (h < 16) ? d->qkv[size_t(r) * 8192 + 2 * h * 256 + tid] :
                                                 d->key[size_t(r) * 512 + (h - 16) * 256 + tid];
                    float       s   = wave_red(fmaf(val, val, 0.0f));
                    if (!lane) {
                        smem.norm_rope.red[wid] = s;
                    }
                }
                __syncthreads();
                if (tid < 256) {
                    const float s   = wave_red(lane < 8 ? smem.norm_rope.red[lane] : 0.0f);
                    const float val = (h < 16) ? d->qkv[size_t(r) * 8192 + 2 * h * 256 + tid] :
                                                 d->key[size_t(r) * 512 + (h - 16) * 256 + tid];
                    const float normed =
                        (rsqrtf(s / 256.0f + 1.e-6f) * val) * (h < 16 ? v(QueryNorm)[tid] : v(KeyNorm)[tid]);
                    smem.norm_rope.x_s[tid] = normed;
                }
                __syncthreads();
                if (tid < 256) {
                    float out_v = smem.norm_rope.x_s[tid];
                    if (tid < 64) {
                        const int   pair  = tid & 31;
                        const float theta = float(pos) * powf(d->theta, float(pair));
                        float       sn, cs;
                        sincosf(theta, &sn, &cs);
                        const float x0 = smem.norm_rope.x_s[pair], x1 = smem.norm_rope.x_s[pair + 32];
                        out_v = (tid < 32) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
                    }
                    if (h < 16) {
                        d->attention_normalized[size_t(r) * 4096 + h * 256 + tid] = out_v * 0.0625f;
                    } else {
                        const int   kvh = h - 16;
                        const float vv  = d->value[size_t(r) * 512 + kvh * 256 + tid];
                        if (d->kv_q8) {
                            const size_t blk_off =
                                kv_offset(r) + (size_t(kvh) * d->capacity + pos) * 272 + size_t(wid) * 34;
                            store_kv_q8_group(static_cast<unsigned char *>(l.v[KeyCache]) + blk_off, out_v, lane);
                            store_kv_q8_group(static_cast<unsigned char *>(l.v[ValueCache]) + blk_off, vv, lane);
                        } else {
                            const size_t off =
                                kv_offset(r) / sizeof(__half) + (size_t(kvh) * d->capacity + pos) * 256 + tid;
                            static_cast<__half *>(l.v[KeyCache])[off]   = __float2half(out_v);
                            static_cast<__half *>(l.v[ValueCache])[off] = __float2half(vv);
                        }
                    }
                }
                __syncthreads();
            }
            grid.sync();

            // 2c-Attn Phase 2: Batched Split-KV GQA Online-Softmax (nblk/2 splits x 2 KV heads!).
            // Each CTA stages one sequence's KV tile. Speculative rows share it;
            // independent sequences get separate tasks, interleaved by split.
            const int half_grid = max(1, nblk >> 1);
            const int sequences = slots ? rows : 1;
            auto      kv_length = [&](int seq) {
                return slots ? positions[seq] + 1 : base + rows;
            };
            auto split_count = [&](int length) {
                return min(half_grid, max(1, (length + 63) / 64));
            };
            for (int task = blk; task < sequences * 2 * half_grid; task += nblk) {
                const int seq        = (task >> 1) % sequences;
                const int kv_h       = task & 1;
                const int split      = (task >> 1) / sequences;
                const int total_kv   = kv_length(seq);
                const int num_splits = split_count(total_kv);
                if (split >= num_splits) {
                    continue;
                }
                const size_t slot_bytes = kv_offset(seq);
                const int    r          = slots ? seq : wid >> 2;
                const bool   active     = slots ? wid < 4 : r < rows;
                const int    qpair      = wid & 3;  // 0..3 -> handles local heads 2*qpair and 2*qpair+1
                const int    h0_abs     = kv_h * 8 + qpair * 2;
                const int    h1_abs     = h0_abs + 1;
                const int    chunk      = (total_kv + num_splits - 1) / num_splits;
                const int    t_begin    = split * chunk;
                const int    t_end      = min(total_kv, t_begin + chunk);

                float q0_reg[8], q1_reg[8];
                float o0_acc[8] = {}, o1_acc[8] = {};
                float m0 = -INFINITY, d0 = 0.0f;
                float m1 = -INFINITY, d1 = 0.0f;
                if (active) {
                    const float4 * p0 = reinterpret_cast<const float4 *>(d->attention_normalized + size_t(r) * 4096 +
                                                                         h0_abs * 256 + lane * 8);
                    const float4 * p1 = reinterpret_cast<const float4 *>(d->attention_normalized + size_t(r) * 4096 +
                                                                         h1_abs * 256 + lane * 8);
                    const float4   a0 = p0[0], a1 = p0[1], b0 = p1[0], b1 = p1[1];
                    q0_reg[0] = a0.x;
                    q0_reg[1] = a0.y;
                    q0_reg[2] = a0.z;
                    q0_reg[3] = a0.w;
                    q0_reg[4] = a1.x;
                    q0_reg[5] = a1.y;
                    q0_reg[6] = a1.z;
                    q0_reg[7] = a1.w;
                    q1_reg[0] = b0.x;
                    q1_reg[1] = b0.y;
                    q1_reg[2] = b0.z;
                    q1_reg[3] = b0.w;
                    q1_reg[4] = b1.x;
                    q1_reg[5] = b1.y;
                    q1_reg[6] = b1.z;
                    q1_reg[7] = b1.w;
                }

                for (int t0 = t_begin; t0 < t_end; t0 += 16) {
                    const int cnt = min(16, t_end - t0);
                    if (d->kv_q8) {
                        const unsigned char * kh = static_cast<const unsigned char *>(l.v[KeyCache]) + slot_bytes +
                                                   size_t(kv_h) * d->capacity * 272;
                        const unsigned char * vh = static_cast<const unsigned char *>(l.v[ValueCache]) + slot_bytes +
                                                   size_t(kv_h) * d->capacity * 272;
                        unpack_kv_q8_tile_to_half(kh, t0, cnt, smem.attn.k_s);
                        unpack_kv_q8_tile_to_half(vh, t0, cnt, smem.attn.v_s);
                    } else {
                        const __half * kh = static_cast<const __half *>(l.v[KeyCache]) + slot_bytes / sizeof(__half) +
                                            size_t(kv_h) * d->capacity * 256;
                        const __half * vh = static_cast<const __half *>(l.v[ValueCache]) + slot_bytes / sizeof(__half) +
                                            size_t(kv_h) * d->capacity * 256;
                        const int lt = tid >> 5;
                        const int d8 = (tid & 31) << 3;
                        uint4 *   kd = reinterpret_cast<uint4 *>(&smem.attn.k_s[lt][d8]);
                        uint4 *   vd = reinterpret_cast<uint4 *>(&smem.attn.v_s[lt][d8]);
                        if (lt < cnt) {
                            *kd = *reinterpret_cast<const uint4 *>(kh + size_t(t0 + lt) * 256 + d8);
                            *vd = *reinterpret_cast<const uint4 *>(vh + size_t(t0 + lt) * 256 + d8);
                        } else {
                            *kd = make_uint4(0, 0, 0, 0);
                            *vd = make_uint4(0, 0, 0, 0);
                        }
                    }
                    __syncthreads();

                    if (active) {
                        for (int lt = 0; lt < cnt; ++lt) {
                            if (!slots && t0 + lt > base + r) {
                                break;
                            }
                            const __half2 * kp = reinterpret_cast<const __half2 *>(&smem.attn.k_s[lt][lane * 8]);
                            const __half2 * vp = reinterpret_cast<const __half2 *>(&smem.attn.v_s[lt][lane * 8]);
                            const float2    k0 = __half22float2(kp[0]), k1 = __half22float2(kp[1]);
                            const float2    k2 = __half22float2(kp[2]), k3 = __half22float2(kp[3]);
                            const float2    v0 = __half22float2(vp[0]), v1 = __half22float2(vp[1]);
                            const float2    v2 = __half22float2(vp[2]), v3 = __half22float2(vp[3]);
                            {
                                float dot      = fmaf(q0_reg[0], k0.x,
                                                      fmaf(q0_reg[1], k0.y,
                                                           fmaf(q0_reg[2], k1.x,
                                                                fmaf(q0_reg[3], k1.y,
                                                                     fmaf(q0_reg[4], k2.x,
                                                                          fmaf(q0_reg[5], k2.y,
                                                                               fmaf(q0_reg[6], k3.x, q0_reg[7] * k3.y)))))));
                                dot            = wave_red(dot);
                                const float nm = fmaxf(m0, dot);
                                const float a  = expf(m0 - nm);
                                const float p  = expf(dot - nm);
                                d0             = d0 * a + p;
                                m0             = nm;
                                o0_acc[0]      = fmaf(o0_acc[0], a, p * v0.x);
                                o0_acc[1]      = fmaf(o0_acc[1], a, p * v0.y);
                                o0_acc[2]      = fmaf(o0_acc[2], a, p * v1.x);
                                o0_acc[3]      = fmaf(o0_acc[3], a, p * v1.y);
                                o0_acc[4]      = fmaf(o0_acc[4], a, p * v2.x);
                                o0_acc[5]      = fmaf(o0_acc[5], a, p * v2.y);
                                o0_acc[6]      = fmaf(o0_acc[6], a, p * v3.x);
                                o0_acc[7]      = fmaf(o0_acc[7], a, p * v3.y);
                            }
                            {
                                float dot      = fmaf(q1_reg[0], k0.x,
                                                      fmaf(q1_reg[1], k0.y,
                                                           fmaf(q1_reg[2], k1.x,
                                                                fmaf(q1_reg[3], k1.y,
                                                                     fmaf(q1_reg[4], k2.x,
                                                                          fmaf(q1_reg[5], k2.y,
                                                                               fmaf(q1_reg[6], k3.x, q1_reg[7] * k3.y)))))));
                                dot            = wave_red(dot);
                                const float nm = fmaxf(m1, dot);
                                const float a  = expf(m1 - nm);
                                const float p  = expf(dot - nm);
                                d1             = d1 * a + p;
                                m1             = nm;
                                o1_acc[0]      = fmaf(o1_acc[0], a, p * v0.x);
                                o1_acc[1]      = fmaf(o1_acc[1], a, p * v0.y);
                                o1_acc[2]      = fmaf(o1_acc[2], a, p * v1.x);
                                o1_acc[3]      = fmaf(o1_acc[3], a, p * v1.y);
                                o1_acc[4]      = fmaf(o1_acc[4], a, p * v2.x);
                                o1_acc[5]      = fmaf(o1_acc[5], a, p * v2.y);
                                o1_acc[6]      = fmaf(o1_acc[6], a, p * v3.x);
                                o1_acc[7]      = fmaf(o1_acc[7], a, p * v3.y);
                            }
                        }
                    }
                    __syncthreads();
                }

                if (active) {
                    float * dst0 = d->workspace + ((size_t(split) * rows + r) * 16 + h0_abs) * 258;
                    float * dst1 = d->workspace + ((size_t(split) * rows + r) * 16 + h1_abs) * 258;
                    if (lane == 0) {
                        dst0[0] = m0;
                        dst0[1] = d0;
                        dst1[0] = m1;
                        dst1[1] = d1;
                    }
                    reinterpret_cast<float4 *>(dst0 + 2 + lane * 8)[0] =
                        make_float4(o0_acc[0], o0_acc[1], o0_acc[2], o0_acc[3]);
                    reinterpret_cast<float4 *>(dst0 + 2 + lane * 8)[1] =
                        make_float4(o0_acc[4], o0_acc[5], o0_acc[6], o0_acc[7]);
                    reinterpret_cast<float4 *>(dst1 + 2 + lane * 8)[0] =
                        make_float4(o1_acc[0], o1_acc[1], o1_acc[2], o1_acc[3]);
                    reinterpret_cast<float4 *>(dst1 + 2 + lane * 8)[1] =
                        make_float4(o1_acc[4], o1_acc[5], o1_acc[6], o1_acc[7]);
                }
            }
            grid.sync();

            // 2c-Attn Phase 3: Merge splits + Q-gate sigmoid + FUSED Q8_1 Quantize directly into d->quant/scale!
            for (int task = blk; task < rows * 16; task += nblk) {
                const int r          = task >> 4;
                const int h          = task & 15;
                const int num_splits = split_count(kv_length(r));
                if (tid < 256) {
                    float m = -INFINITY;
                    for (int s = 0; s < num_splits; ++s) {
                        m = fmaxf(m, d->workspace[((size_t(s) * rows + r) * 16 + h) * 258]);
                    }
                    float d_tot = 0.0f, o_tot = 0.0f;
                    for (int s = 0; s < num_splits; ++s) {
                        const float * p  = d->workspace + ((size_t(s) * rows + r) * 16 + h) * 258;
                        const float   ds = p[1];
                        if (ds > 0.0f) {
                            const float w = expf(p[0] - m);
                            d_tot += ds * w;
                            o_tot = fmaf(p[2 + tid], w, o_tot);
                        }
                    }
                    const float g   = d->qkv[size_t(r) * 8192 + (2 * h + 1) * 256 + tid];
                    const float y   = (o_tot / d_tot) * (1.0f / (1.0f + expf(-g)));
                    const int   grp = r * 128 + h * 8 + wid;  // wid=0..7 -> 8 groups of 32 dims!
                    const int   col = grp * 32 + lane;
                    const float mx  = wave_red<true>(fabsf(y));
                    const float tot = wave_red(y);
                    const float dq  = mx / 127.0f;
                    d->quant[col]   = (mx == 0.0f) ? 0 : int8_t(roundf(y / dq));
                    if (!lane) {
                        d->scale[grp] = __half2float(__float2half_rn(dq));
                        d->sum[grp]   = __half2float(__float2half_rn(tot));
                    }
                }
            }
            grid.sync();
        } else {
            // GDN Sibling Input Projections: Qkv (8192) + GateZ (4096) + Alpha (32 F32) + Beta (32 F32) in ONE barrier!
            for (int task = gwid; task < 12288; task += num_waves) {
                if (task < 8192) {
                    dense_row_task(l.m[Qkv], d->quant, d->scale, d->qkv, rows, task);
                } else {
                    dense_row_task(l.m[GateZ], d->quant, d->scale, d->z, rows, task - 8192);
                }
            }
            for (int task = blk; task < 64; task += nblk) {
                if (task < 32) {
                    m4::device::f32_row_task(l.m[Alpha], d->norm, d->alpha, rows, task, 256, smem.scratch);
                } else {
                    m4::device::f32_row_task(l.m[Beta], d->norm, d->beta, rows, task - 32, 256, smem.scratch);
                }
            }
            grid.sync();

            // 2c-GDN Fused In-Megakernel Replay + GatedNorm + Q8_1 Quantize (ZERO host launches!).
            // Every independent row commits as a single anchor, without journals.
            // Distinct slots allow all rows to share the same phase barriers.
            auto slot_view = [&](int r) {
                m4::ReplayView view{};
                view.convhistory = v(ConvHistory) + size_t(slots[r]) * m4::replay_history_floats;
                view.state       = v(Recurrent) + size_t(slots[r]) * m4::replay_state_floats;
                return view;
            };
            if (slots) {
                for (int r = 0; r < rows; ++r) {
                    const int offset = r * m4::replay_channels;
                    m4::replay_conv(slot_view(r), m4::ReplayCycle{}, d->qkv + offset, v(ConvWeight), d->conv + offset);
                }
            } else {
                m4::replay_conv(l.replay.for_slot(verify_slot), cycle, d->qkv, v(ConvWeight), d->conv);
            }
            grid.sync();
            m4::replay_normalize(cycle, d->conv, 1.e-6f, smem.scratch);
            grid.sync();
            const m4::ReplayInput gates{ d->conv, d->alpha, d->beta, v(Dt), v(Decay), m4::ReplayGates::logits };
            if (slots) {
                for (int r = 0; r < rows; ++r) {
                    auto row = gates;
                    row.qkv += r * m4::replay_channels;
                    row.g += r * m4::replay_value_heads;
                    row.beta += r * m4::replay_value_heads;
                    m4::replay_recur(slot_view(r), m4::ReplayCycle{}, row, d->raw + r * m4::replay_values);
                }
            } else {
                const auto replay = l.replay.for_slot(verify_slot);
                m4::replay_save(replay, cycle, gates);
                m4::replay_recur(replay, cycle, gates, d->raw);
            }
            grid.sync();

            // Fused GatedNorm + Q8_1 Quantize (zero d->mixed DRAM write!).
            for (int task = blk; task < rows * 32; task += nblk) {
                const int    r      = task >> 5;
                const int    h      = task & 31;
                const size_t base_v = size_t(task) * 128;
                float        xv     = 0.0f;
                if (tid < 128) {
                    xv = d->raw[base_v + tid];
                }
                float s = wave_red(fmaf(xv, xv, 0.0f));
                if (!lane) {
                    smem.scratch[wid] = s;
                }
                __syncthreads();
                s = wave_red(lane < 4 ? smem.scratch[lane] : 0.0f);
                __syncthreads();
                if (tid < 128) {
                    const float sc  = rsqrtf(s / 128.0f + 1.e-6f);
                    const float zv  = d->z[base_v + tid];
                    const float y   = ((sc * xv) * v(SsmNorm)[tid]) * (zv / (1.0f + expf(-zv)));
                    const int   grp = r * 128 + h * 4 + wid;  // wid=0..3 -> 4 Q8 groups!
                    const int   col = grp * 32 + lane;
                    const float mx  = wave_red<true>(fabsf(y));
                    const float tot = wave_red(y);
                    const float dq  = mx / 127.0f;
                    d->quant[col]   = (mx == 0.0f) ? 0 : int8_t(roundf(y / dq));
                    if (!lane) {
                        d->scale[grp] = __half2float(__float2half_rn(dq));
                        d->sum[grp]   = __half2float(__float2half_rn(tot));
                    }
                }
            }
            grid.sync();
        }

        // 2d. Output projection (O or SOut, 2048 rows across 640 waves).
        const Matrix & out_m = l.m[l.attention ? O : SOut];
        for (int row = gwid; row < 2048; row += num_waves) {
            dense_row_task(out_m, d->quant, d->scale, d->update, rows, row);
        }
        grid.sync();

        // 2e. Fused ResidualAdd + PostNorm + Q8_1 Quantize (rows CTAs).
        if (blk < rows) {
            norm_quant_row_2048<true>(d->x + size_t(blk) * 2048, d->update + size_t(blk) * 2048, v(PostNorm),
                                      d->norm + size_t(blk) * 2048, d->quant + size_t(blk) * 2048,
                                      d->scale + size_t(blk) * 64, d->sum + size_t(blk) * 64, smem.scratch);
        }
        grid.sync();

        // 2f. Sibling Router (256 F32) + SharedRouter (1 F32).
        for (int task = blk; task < 257; task += nblk) {
            if (task < 256) {
                m4::device::f32_row_task(l.m[Router], d->norm, d->router, rows, task, 256, smem.scratch);
            } else {
                m4::device::f32_row_task(l.m[SharedRouter], d->norm, d->gate, rows, 0, 256, smem.scratch);
            }
        }
        grid.sync();

        // 2g. In-Kernel Top-8 Routing + ExpertUnion Compaction (block 0).
        m4::ExpertUnion * map = &d->maps[layer];
        if (blk == 0) {
            if (wid < rows) {
                route_topk_wave(d->router + size_t(wid) * 256, d->ids + size_t(wid) * 8, d->weights + size_t(wid) * 8);
            }
            __syncthreads();
            if (tid == 0) {
                m4::device::compact(d->ids, rows, 256, map);
            }
        }
        grid.sync();

        // 2h. Fused Sibling ExpertGate+ExpertUp+SiLU (native Q4_K/Q5_K) + SharedGate+SharedUp+SiLU (Q8_0)!
        const int ucount   = map->count;
        const int gu_tasks = ucount * 512;
        for (int task = gwid; task < gu_tasks + 512; task += num_waves) {
            if (task < gu_tasks) {
                const auto & entry = map->entries[task >> 9];
                const int    erow  = task & 511;
                const bool   one_t = entry.token_mask && !(entry.token_mask & (entry.token_mask - 1));
                if (l.m[ExpertGate].type == 12) {
                    if (one_t) {
                        const int      t   = __ffs(entry.token_mask) - 1;
                        m4::UnionEntry one = entry;
                        one.token_mask     = 1;
                        one.slot[0]        = entry.slot[t];
                        fusion::row<12, 1>(l.m[ExpertGate], l.m[ExpertUp], d->quant + t * 2048, d->scale + t * 64,
                                           d->ea + t * 4096, 1, one, erow);
                    } else {
                        fusion::row<12, 4>(l.m[ExpertGate], l.m[ExpertUp], d->quant, d->scale, d->ea, rows, entry,
                                           erow);
                    }
                } else {
                    if (one_t) {
                        const int      t   = __ffs(entry.token_mask) - 1;
                        m4::UnionEntry one = entry;
                        one.token_mask     = 1;
                        one.slot[0]        = entry.slot[t];
                        fusion::row<13, 1>(l.m[ExpertGate], l.m[ExpertUp], d->quant + t * 2048, d->scale + t * 64,
                                           d->ea + t * 4096, 1, one, erow);
                    } else {
                        fusion::row<13, 4>(l.m[ExpertGate], l.m[ExpertUp], d->quant, d->scale, d->ea, rows, entry,
                                           erow);
                    }
                }
            } else {
                shared_gu_silu_row(l.m[SharedGate], l.m[SharedUp], d->quant, d->scale, d->sa, rows, task - gu_tasks);
            }
        }
        grid.sync();

        // 2i. Fused Q8_1 Quantize(ea -> quant/scale) + Q8_1 Quantize(sa -> quant_sa/scale_sa) in ONE barrier!
        const int ea_groups = rows * 8 * 16;
        const int sa_groups = rows * 16;
        for (int grp = gwid; grp < ea_groups + sa_groups; grp += num_waves) {
            if (grp < ea_groups) {
                m4::device::quantize_group(d->ea, d->quant, d->scale, d->sum, size_t(grp));
            } else {
                m4::device::quantize_group(d->sa, d->quant_sa, d->scale_sa, d->sum_sa, size_t(grp - ea_groups));
            }
        }
        grid.sync();

        // 2j. Fused Sibling ExpertDown (Q5_K/Q6_K) + SharedDown (Q8_0) in ONE barrier!
        const int dn_tasks = ucount * 2048;
        for (int task = gwid; task < dn_tasks + 2048; task += num_waves) {
            if (task < dn_tasks) {
                const auto * entry = &map->entries[task >> 11];
                const int    drow  = task & 2047;
                if (l.m[ExpertDown].type == 13) {
                    m4::device::union_row_task<13>(l.m[ExpertDown], d->quant, d->scale, d->eo, rows, entry, true, drow);
                } else if (l.m[ExpertDown].type == 14) {
                    m4::device::union_row_task<14>(l.m[ExpertDown], d->quant, d->scale, d->eo, rows, entry, true, drow);
                } else {
                    m4::device::union_row_task<12>(l.m[ExpertDown], d->quant, d->scale, d->eo, rows, entry, true, drow);
                }
            } else {
                dense_row_task(l.m[SharedDown], d->quant_sa, d->scale_sa, d->so, rows, task - dn_tasks);
            }
        }
        grid.sync();

        // 2k. Fused CombineExperts + ResidualAdd (all 40 CTAs).
        for (int idx = blk * NT + tid; idx < rows * 2048; idx += nblk * NT) {
            const int     t   = idx >> 11;
            const int     col = idx & 2047;
            const float * eo  = d->eo + size_t(t) * 16384 + col;
            const float * wgt = d->weights + size_t(t) * 8;
            float         acc = eo[0] * wgt[0];
#pragma unroll
            for (int k = 1; k < 8; ++k) {
                acc = fmaf(eo[size_t(k) * 2048], wgt[k], acc);
            }
            const float sig = 1.0f / (1.0f + expf(-d->gate[t]));
            d->x[idx] += fmaf(d->so[idx], sig, acc);
        }
        grid.sync();
    }

    // 3. Final OutputNorm + optional hidden copy + Q8_1 Quantize for LM Head.
    if (blk < rows) {
        norm_quant_row_2048<false>(d->x + size_t(blk) * 2048, nullptr, d->outputnorm, d->norm + size_t(blk) * 2048,
                                   d->quant + size_t(blk) * 2048, d->scale + size_t(blk) * 64,
                                   d->sum + size_t(blk) * 64, smem.scratch);
        __syncthreads();
        if (out_hidden) {
            float *       hd = out_hidden + size_t(blk) * 2048;
            const float * ns = d->norm + size_t(blk) * 2048;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int col = it * NT + tid;
                hd[col]       = ns[col];
            }
        }
    }

    if (out_logits) {
        grid.sync();
        // 4. Cooperative LM Head across all 640 waves!
        for (int row = gwid; row < d->head.rows; row += num_waves) {
            dense_row_task(d->head, d->quant, d->scale, out_logits, rows, row);
        }
        if (out_argmax) {
            grid.sync();
            if (blk < rows) {
                const float * lr   = out_logits + size_t(blk) * d->head.rows;
                float         best = -INFINITY;
                int           id   = INT_MAX;
                for (int i = tid; i < d->head.rows; i += NT) {
                    const float v = lr[i];
                    if (v > best || (v == best && i < id)) {
                        best = v;
                        id   = i;
                    }
                }
                smem.arg.val[tid] = best;
                smem.arg.idx[tid] = id;
                __syncthreads();
                for (int stride = NT >> 1; stride; stride >>= 1) {
                    if (tid < stride && (smem.arg.val[tid + stride] > smem.arg.val[tid] ||
                                         (smem.arg.val[tid + stride] == smem.arg.val[tid] &&
                                          smem.arg.idx[tid + stride] < smem.arg.idx[tid]))) {
                        smem.arg.val[tid] = smem.arg.val[tid + stride];
                        smem.arg.idx[tid] = smem.arg.idx[tid + stride];
                    }
                    __syncthreads();
                }
                if (tid == 0) {
                    out_argmax[blk] = smem.arg.idx[0];
                }
            }
        }
    }
}

}  // namespace gungnir::m4_mk
