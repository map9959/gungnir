#pragma once

#include "backend.hpp"

#include <hip/hip_fp16.h>

#include <cstring>

namespace gungnir::m4 {
// All control and map pointers are DEVICE pointers. Producers must publish them
// before consumers (same stream, or a cooperative-grid barrier). No host readback.
// tokens is the ready prefix [1,4]; inactive tokens/slots are never accessed.
struct Control {
    int tokens;
};

struct UnionEntry {
    int      id;
    unsigned token_mask;
    int      slot[4];
};

struct ExpertUnion {
    int        count, error;
    UnionEntry entries[32];
};

// error: 0=success, 1=invalid ID, 2=duplicate within token, 3=invalid T.
// Compact writes a deterministic ascending-ID union and preserves original slots.
void compact(const int * ids, const Control * control, int experts, ExpertUnion * map, hipStream_t stream = nullptr);

// Fixed native operator-query ABI; no matrix descriptor or Python ABI copy.
struct CompactResources {
    int registers, shared_bytes, local_bytes, max_threads;
};

static_assert(sizeof(CompactResources) == 16, "stable compact resource query ABI");
// x/q: [T,K] or [T,8,K]; scale/sum: same leading dims, last dim K/32.
void quantize(const float *   x,
              int8_t *        q,
              float *         scale,
              float *         sum,
              int             cols,
              bool            separate,
              const Control * control,
              hipStream_t     stream = nullptr);
// Dense: map=null, separate=false, output [T,N]. Expert: output [T,8,N],
// GU input [T,K], down input [T,8,K]. Native GGUF weights; no FP16 expansion.
// A map must be produced by compact with this matrix's expert count and the
// current control value. Control/map stay immutable until consumers finish.
// Optional counter is an additive logical unique-weight-byte count, NOT DRAM
// traffic. Initialize it to zero before a measured pass. No T multiplier.
void project(Matrix               w,
             const int8_t *       q,
             const float *        scale,
             float *              out,
             const Control *      control,
             const ExpertUnion *  map           = nullptr,
             bool                 separate      = false,
             unsigned long long * logical_bytes = nullptr,
             hipStream_t          stream        = nullptr);
// Independent dense tokens, T=rows in [4,16]: q[T,K], scale[T,K/32], out[T,N].
// K multiple of 32 for Q8_0, 256 for MQ4/RQ8. N need not be tile-aligned.
// DFlash2 Q8_0 encoder projections (K,N)=(10240,2048) or (2048,256)
// also accept up to 128 tokens in full groups of 16 with 16-byte aligned q.
void project_wide(Matrix w, const int8_t * q, const float * scale, float * out, int rows, hipStream_t stream);

void pack_mask_ffn(unsigned char * weights, int cols, void * scratch, size_t bytes, hipStream_t stream);
void project_mask_ffn(Matrix w, const int8_t * q, const float * scale, float * out, hipStream_t stream);

// DFlash2 prompt groups only; accumulates full 32-code dots before scaling.
void project_encoder(Matrix w, const int8_t * q, const float * scale, float * out, int rows, hipStream_t stream);

// Eight Q8 shared projections plus rank-ordered routed outputs [8,8,2048].
void shared_down_eight(Matrix         w,
                       const int8_t * q,
                       const float *  scale,
                       float *        out,
                       const float *  experts,
                       const float *  weights,
                       const float *  gate,
                       hipStream_t    stream);

// Qwen4 attention: 8, 12 or 16 Q8 inputs shared by Q (8192), K and V (512 each).
void project_qkv(Matrix         wq,
                 Matrix         wk,
                 Matrix         wv,
                 const int8_t * q,
                 const float *  scale,
                 float *        out_q,
                 float *        out_k,
                 float *        out_v,
                 int            rows,
                 hipStream_t    stream);

// Qwen4 GDN: project the same 5–16 inputs into QKV/gate and beta/alpha in one grid.
void project_gdn(Matrix         w,
                 Matrix         ba,
                 const int8_t * q,
                 const float *  scale,
                 float *        out,
                 float *        aux,
                 int            rows,
                 hipStream_t    stream);

// Private host-ready-row caller. Only explicit N512 builds specialize the
// public K2048/N512/T4 case; all other shapes retain project(). No device readback.
void project_n512_known_rows(Matrix               w,
                             const int8_t *       q,
                             const float *        scale,
                             float *              out,
                             const Control *      control,
                             unsigned long long * logical_bytes,
                             int                  known_rows,
                             hipStream_t          stream = nullptr);
// F32 [N,K] x [T,K] -> [T,N], same pair/FMA/reduction tree as hip_f32.
void project_f32(Matrix               w,
                 const float *        x,
                 float *              out,
                 const Control *      control,
                 unsigned long long * logical_bytes = nullptr,
                 hipStream_t          stream        = nullptr);
// Prints HIP function attributes and occupancy for standalone launch geometry.
void report_resources();

namespace detail {
// Shared host admission for the ordinary projection and inline opt-in callers.
// Returns the normalized matrix descriptor; does not launch or read device data.
Matrix validate_project(Matrix              w,
                        const int8_t *      q,
                        const float *       scale,
                        float *             out,
                        const Control *     control,
                        const ExpertUnion * map,
                        bool                separate);
}  // namespace detail

namespace device {
// Helpers target wave32 gfx1151 and require converged subgroup participation.
__device__ __forceinline__ int ready(const Control * c) {
    return c->tokens >= 1 && c->tokens <= 4 ? c->tokens : 0;
}

// One converged wave32 quantizes one 32-value group. Caller owns scheduling.
__device__ inline void quantize_group(const float * x, int8_t * q, float * d, float * s, size_t group) {
    const int   lane    = int(threadIdx.x % 32);
    const float value   = x[group * 32 + lane];
    float       maximum = fabsf(value), total = value;
    for (int delta = 16; delta; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor(maximum, delta, 32));
        total += __shfl_xor(total, delta, 32);
    }
    const float scale    = maximum / 127.f;
    q[group * 32 + lane] = maximum == 0.f ? 0 : int8_t(roundf(value / scale));
    if (!lane) {
        d[group] = __half2float(__float2half_rn(scale));
        s[group] = __half2float(__float2half_rn(total));
    }
}

// Single-thread helper; caller supplies phase synchronization/publication.
__device__ inline void compact(const int * ids, int tokens, int experts, ExpertUnion * u) {
    u->count = 0;
    u->error = tokens < 1 || tokens > 4 ? 3 : 0;
    if (u->error) {
        return;
    }
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < 8; ++s) {
            const int id = ids[t * 8 + s];
            if (id < 0 || id >= experts) {
                u->error = 1;
                u->count = 0;
                return;
            }
            for (int p = 0; p < s; ++p) {
                if (ids[t * 8 + p] == id) {
                    u->error = 2;
                    u->count = 0;
                    return;
                }
            }
            int i = 0;
            while (i < u->count && u->entries[i].id < id) {
                ++i;
            }
            if (i == u->count || u->entries[i].id != id) {
                for (int j = u->count; j > i; --j) {
                    u->entries[j] = u->entries[j - 1];
                }
                ++u->count;
                u->entries[i].id         = id;
                u->entries[i].token_mask = 0;
                for (int k = 0; k < 4; ++k) {
                    u->entries[i].slot[k] = -1;
                }
            }
            u->entries[i].token_mask |= 1u << t;
            u->entries[i].slot[t] = s;
        }
    }
}

template <int Type> struct Format {
    static_assert(Type == 8 || Type == 12 || Type == 13 || Type == 14, "unsupported native quantization");
    static constexpr int bytes = Type == 8 ? 34 : Type == 12 ? 144 : Type == 13 ? 176 : 210;
    static constexpr int block = Type == 8 ? 32 : 256;
    static constexpr int lanes = Type == 8 ? 4 : Type == 14 ? 32 : 16;
};

// A subgroup owns one compressed block. Each native word has exactly one
// owner. Register shuffles broadcast metadata/payload across that subgroup.
template <int Type> struct Fragment;

template <> struct Fragment<8> {
    unsigned q[2], dh;

    __device__ static unsigned loaded_bytes(int sub) { return 8 + (!sub ? 2 : 0); }

    __device__ Fragment(const unsigned char * bytes, int sub) {
        const auto *   p = reinterpret_cast<const uint16_t *>(bytes);
        const unsigned d = !sub ? p[0] : 0;
        dh               = __shfl(d, 0, 4);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int index = 1 + 4 * sub + 2 * j;
            q[j]            = unsigned(p[index]) | (unsigned(p[index + 1]) << 16);
        }
    }

    __device__ float scale(int) const { return __half2float(__ushort_as_half(dh)); }

    __device__ unsigned packed(int j) const { return q[j]; }
};

// Native-word Q4/Q5 schedule from the isolated exact union proof. Each of
// the 36/44 words has one owner by default. Streamed gate/up duplicates
// the header request across lanes; both planes still share the registers.
template <int Type, bool StreamGate = false> struct KFragment {
    __device__ static unsigned loaded_bytes(int sub) {
        return 4 * (2 + (StreamGate ? 4 : int(sub < 4)) + (Type == 13 && sub < 8));
    }

    unsigned dh, a, b, c, q[2], h[2];

    __device__ KFragment(const unsigned char * bytes, int sub) {
        const auto * p = reinterpret_cast<const unsigned *>(bytes);
        if constexpr (StreamGate) {
            // All lanes in a half-wave request the same 16-byte header.
            // A native vector keeps the request together through scalarization.
            // GGUF slices guarantee only word alignment.
            typedef unsigned Header __attribute__((ext_vector_type(4), aligned(4), may_alias));
            const auto       header = *reinterpret_cast<const Header *>(p);
            dh                      = header.x;
            a                       = header.y;
            b                       = header.z;
            c                       = header.w;
        } else {
            const unsigned meta = sub < 4 ? p[sub] : 0;
            dh                  = __shfl(meta, 0, 16);
            a                   = __shfl(meta, 1, 16);
            b                   = __shfl(meta, 2, 16);
            c                   = __shfl(meta, 3, 16);
        }
        if constexpr (StreamGate && Type == 12) {
            // Load consecutive pairs, then recover the original dot-product
            // order. Both words must be available to every shuffle source.
            typedef unsigned Pair __attribute__((ext_vector_type(2), aligned(4), may_alias));
            const auto       pair  = *reinterpret_cast<const Pair *>(p + 4 + 2 * sub);
            const int        owner = (sub / 4) * 4 + (sub % 4) / 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl(pair.x, owner + 2 * j, 16);
                const unsigned hi = __shfl(pair.y, owner + 2 * j, 16);
                q[j]              = (sub & 1) ? hi : lo;
            }
            return;
        }
        unsigned high = 0;
        if constexpr (Type == 13) {
            high = sub < 8 ? p[4 + sub] : 0;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            q[j] = p[(Type == 12 ? 4 : 12) + (sub / 4) * 8 + sub % 4 + j * 4];
            if constexpr (Type == 13) {
                h[j] = __shfl(high, sub % 4 + j * 4, 16);
            }
        }
    }

    __device__ float scale(int offset) const { return __half2float(__ushort_as_half(dh >> (offset * 8))); }

    __device__ int sc(int g) const {
        const int shift = (g % 4) * 8;
        return g < 4 ? (a >> shift) & 63 : ((c >> shift) & 15) | (((a >> shift) >> 6) & 3) * 16;
    }

    __device__ int mn(int g) const {
        const int shift = (g % 4) * 8;
        return g < 4 ? (b >> shift) & 63 : (((c >> shift) >> 4) & 15) | (((b >> shift) >> 6) & 3) * 16;
    }

    __device__ unsigned packed(int g, int j) const {
        unsigned v = (q[j] >> (4 * (g % 2))) & 0x0f0f0f0f;
        if constexpr (Type == 13) {
            v |= ((h[j] >> g) & 0x01010101) << 4;
        }
        return v;
    }
};

template <> struct Fragment<12> : KFragment<12> {
    using KFragment<12>::KFragment;
};

template <> struct Fragment<13> : KFragment<13> {
    using KFragment<13>::KFragment;
};

template <> struct Fragment<14> {
    __device__ static unsigned loaded_bytes(int sub) {
        return 4 + (sub < 16 ? 4 : 0) + (sub < 4 ? 4 : 0) + (sub == 0 ? 2 : 0);
    }

    unsigned ql, qh, scales, dh;

    __device__ Fragment(const unsigned char * bytes, int sub) {
        // 210-byte blocks may only be 2-byte aligned. Halfword pairs assign
        // every byte one owner without an unaligned 32-bit cast.
        const auto * p   = reinterpret_cast<const uint16_t *>(bytes);
        ql               = unsigned(p[2 * sub]) | (unsigned(p[2 * sub + 1]) << 16);
        qh               = sub < 16 ? unsigned(p[64 + 2 * sub]) | (unsigned(p[65 + 2 * sub]) << 16) : 0;
        scales           = sub < 4 ? unsigned(p[96 + 2 * sub]) | (unsigned(p[97 + 2 * sub]) << 16) : 0;
        const unsigned d = sub == 0 ? p[104] : 0;
        dh               = __shfl(d, 0, 32);
    }

    __device__ float scale(int) const { return __half2float(__ushort_as_half(dh)); }

    __device__ int sc(int g, int sub) const {
        const int index = 2 * g + (sub % 8) / 4;
        return int(int8_t(__shfl(scales, index / 4, 32) >> ((index % 4) * 8)));
    }

    __device__ unsigned packed(int g, int sub) const {
        const int      plane = g % 4;
        const unsigned lo    = __shfl(ql, (g / 4) * 16 + (plane % 2) * 8 + sub % 8, 32);
        const unsigned hi    = __shfl(qh, (g / 4) * 8 + sub % 8, 32);
        const unsigned v     = ((lo >> (4 * (plane / 2))) & 0x0f0f0f0f) | (((hi >> (2 * plane)) & 0x03030303) << 4);
        return ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
    }
};

// One wave32 owns one (dense row or union-entry,row) task. All 32 lanes
// participate. Grid-stride scheduling and phase barriers belong to the caller.
// Weight load/decode is outside every token loop. Per-token arithmetic retains
// hip_quant's integer partition, plane/block order and FP32 reduction tree.
// Packed groups store absolute (token * 8 + rank) indices in entry->slot,
// so a weight row can serve nonadjacent tokens across a wider batch.
template <int Type, bool Count = false, int Consumers = 4, bool Packed = false>
__device__ __forceinline__ void row_task(Matrix               w,
                                         const int8_t *       x,
                                         const float *        scale,
                                         float *              y,
                                         int                  tokens,
                                         const UnionEntry *   entry,
                                         bool                 separate,
                                         int                  row,
                                         unsigned long long * counter = nullptr) {
    static_assert(Consumers >= 1 && Consumers <= 4, "invalid accumulator count");
    using F           = Format<Type>;
    const int    lane = threadIdx.x % 32, sub = lane % F::lanes;
    const size_t pitch   = size_t(w.cols / F::block) * F::bytes;
    const auto * weights = static_cast<const unsigned char *>(w.data) +
                           (entry ? size_t(entry->id) * w.expert_stride : 0) + size_t(row) * pitch;
    const unsigned mask           = entry ? entry->token_mask : (1u << tokens) - 1;
    float          acc[Consumers] = {};
    unsigned       loaded         = 0;
    for (int block = lane / F::lanes; block < w.cols / F::block; block += 32 / F::lanes) {
        const Fragment<Type> f(weights + size_t(block) * F::bytes, sub);
        if constexpr (Count) {
            loaded += Fragment<Type>::loaded_bytes(sub);
        }
        const float d             = f.scale(Type == 14 ? 208 : 0);
        const float dm            = (Type == 12 || Type == 13) ? f.scale(2) : 0;
        float       sd[Consumers] = {}, sm[Consumers] = {};
#pragma unroll
        for (int plane = 0; plane < (Type == 8 ? 1 : 2); ++plane) {
            const int g         = Type == 8  ? 0 :
                                  Type == 14 ? 4 * (sub / 16) + (sub % 16) / 8 + 2 * plane :
                                               2 * (sub / 4) + plane;
            unsigned  packed[2] = {};
            int       sc = 0, mn = 0;
            if constexpr (Type == 14) {
                sc = f.sc(g, sub);
            }
            if constexpr (Type == 12 || Type == 13) {
                sc = f.sc(g);
                mn = f.mn(g);
            }
#pragma unroll
            for (int j = 0; j < (Type == 14 ? 1 : 2); ++j) {
                if constexpr (Type == 12 || Type == 13) {
                    packed[j] = f.packed(g, j);
                } else if constexpr (Type == 14) {
                    packed[j] = f.packed(g, sub);
                } else {
                    packed[j] = f.packed(j);
                }
            }
#pragma unroll
            for (int t = 0; t < Consumers; ++t) {
                if (t < tokens && (mask & (1u << t))) {
                    const int    input = Packed ? (separate ? entry->slot[t] : entry->slot[t] / 8) :
                                                  (separate ? t * 8 + entry->slot[t] : t);
                    const size_t base  = size_t(input) * (w.cols / 32);
                    const size_t group = base + block * (F::block / 32) + g;
                    int          dot = 0, sum = 0;
#pragma unroll
                    for (int j = 0; j < (Type == 14 ? 1 : 2); ++j) {
                        const int      start = Type == 8  ? 8 * sub + 4 * j :
                                               Type == 14 ? 4 * (sub % 8) :
                                                            4 * (sub % 4) + 16 * j;
                        const unsigned xv    = *reinterpret_cast<const unsigned *>(x + group * 32 + start);
                        dot = __builtin_amdgcn_sudot4(Type == 8 || Type == 14, packed[j], true, xv, dot, false);
                        if constexpr (Type == 12 || Type == 13) {
                            sum = __builtin_amdgcn_sudot4(false, 0x01010101, true, xv, sum, false);
                        }
                    }
                    const float dx = scale[group];
                    if constexpr (Type == 8) {
                        acc[t] += (d * dx) * float(dot);
                    } else {
                        sd[t] += dx * float(dot * sc);
                        if constexpr (Type != 14) {
                            sm[t] += dx * float(sum * mn);
                        }
                    }
                }
            }
        }
        if constexpr (Type != 8) {
#pragma unroll
            for (int t = 0; t < Consumers; ++t) {
                if (t < tokens && (mask & (1u << t))) {
                    if constexpr (Type == 14) {
                        acc[t] += d * sd[t];
                    } else {
                        acc[t] += d * sd[t] - dm * sm[t];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Consumers; ++t) {
        if (t < tokens && (mask & (1u << t))) {
            for (int delta = 16; delta; delta /= 2) {
                acc[t] += __shfl_xor(acc[t], delta, 32);
            }
            if (!lane) {
                const int output                 = Packed ? entry->slot[t] : (entry ? t * 8 + entry->slot[t] : t);
                y[size_t(output) * w.rows + row] = acc[t];
            }
        }
    }
    if constexpr (Count) {
        for (int delta = 16; delta; delta /= 2) {
            loaded += __shfl_xor(loaded, delta, 32);
        }
        if (!lane) {
            atomicAdd(counter, static_cast<unsigned long long>(loaded));
        }
    }
}

// Dispatch a singleton UNION entry naturally, never an independent per-token
// projection for a multi-consumer entry. This keeps sparse overlap inexpensive.
template <int Type, bool Count = false>
__device__ __forceinline__ void union_row_task(Matrix               w,
                                               const int8_t *       x,
                                               const float *        scale,
                                               float *              y,
                                               int                  tokens,
                                               const UnionEntry *   entry,
                                               bool                 separate,
                                               int                  row,
                                               unsigned long long * counter = nullptr) {
    if (entry && entry->token_mask && !(entry->token_mask & (entry->token_mask - 1))) {
        const int  token = __ffs(entry->token_mask) - 1;
        UnionEntry one;
        one.id            = entry->id;
        one.token_mask    = 1;
        one.slot[0]       = entry->slot[token];
        const size_t base = size_t(separate ? token * 8 : token) * w.cols;
        row_task<Type, Count, 1>(w, x + base, scale + base / 32, y + size_t(token) * 8 * w.rows, 1, &one, separate, row,
                                 counter);
    } else if (!entry && tokens == 1) {
        row_task<Type, Count, 1>(w, x, scale, y, 1, nullptr, false, row, counter);
    } else {
        row_task<Type, Count>(w, x, scale, y, tokens, entry, separate, row, counter);
    }
}

// Contiguous 256-elem superblock MQ4 (144B, Type=100) / RQ8 (272B, Type=101) multi-row dot (T=1..4).
// All 32 lanes read 128 contiguous bytes (MQ4) or 256 contiguous bytes (RQ8) per superblock!
template <int Type, bool Count = false>
__device__ __forceinline__ void repacked_row_task(Matrix               w,
                                                  const int8_t *       x,
                                                  const float *        scale,
                                                  float *              y,
                                                  int                  tokens,
                                                  int                  row,
                                                  unsigned long long * counter = nullptr) {
    static_assert(Type == 100 || Type == 101);
    const int             lane   = int(threadIdx.x) & 31;
    const int             g      = lane >> 2;  // 0..7
    const int             sub    = lane & 3;   // 0..3
    const int             nsbs   = w.cols >> 8;
    const int             groups = w.cols >> 5;
    constexpr size_t      sb_sz  = (Type == 100) ? 144 : 272;
    const unsigned char * rptr   = static_cast<const unsigned char *>(w.data) + size_t(row) * nsbs * sb_sz;
    float                 acc[4] = {};
    unsigned              loaded = 0;

    for (int sb = 0; sb < nsbs; ++sb) {
        const unsigned char * p   = rptr + size_t(sb) * sb_sz;
        const unsigned        hd  = (lane < 4) ? reinterpret_cast<const unsigned *>(p)[lane] : 0u;
        const unsigned        sc2 = __shfl(hd, g >> 1, 32);
        const float           dw  = __half2float(__ushort_as_half(uint16_t((g & 1) ? (sc2 >> 16) : (sc2 & 0xFFFFu))));
        const int             blk = sb * 8 + g;
        if constexpr (Type == 100) {
            const unsigned word = reinterpret_cast<const unsigned *>(p + 16)[lane];
            const unsigned lo   = (((word & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            const unsigned hi   = ((((word >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            if constexpr (Count) {
                loaded += 4 + (lane < 4 ? 4 : 0);
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < tokens) {
                    const size_t   grp   = size_t(t) * groups + blk;
                    const unsigned xv_lo = *reinterpret_cast<const unsigned *>(x + grp * 32 + 4 * sub);
                    const unsigned xv_hi = *reinterpret_cast<const unsigned *>(x + grp * 32 + 16 + 4 * sub);
                    int            dot   = __builtin_amdgcn_sudot4(true, lo, true, xv_lo, 0, false);
                    dot                  = __builtin_amdgcn_sudot4(true, hi, true, xv_hi, dot, false);
                    acc[t] += (dw * scale[grp]) * float(dot);
                }
            }
        } else {
            const uint2 q2 = reinterpret_cast<const uint2 *>(p + 16)[lane];
            if constexpr (Count) {
                loaded += 8 + (lane < 4 ? 4 : 0);
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < tokens) {
                    const size_t   grp = size_t(t) * groups + blk;
                    const unsigned xv0 = *reinterpret_cast<const unsigned *>(x + grp * 32 + 8 * sub);
                    const unsigned xv1 = *reinterpret_cast<const unsigned *>(x + grp * 32 + 8 * sub + 4);
                    int            dot = __builtin_amdgcn_sudot4(true, q2.x, true, xv0, 0, false);
                    dot                = __builtin_amdgcn_sudot4(true, q2.y, true, xv1, dot, false);
                    acc[t] += (dw * scale[grp]) * float(dot);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < tokens) {
#pragma unroll
            for (int delta = 16; delta; delta >>= 1) {
                acc[t] += __shfl_xor(acc[t], delta, 32);
            }
            if (!lane) {
                y[size_t(t) * w.rows + row] = acc[t];
            }
        }
    }
    if constexpr (Count) {
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) {
            loaded += __shfl_xor(loaded, delta, 32);
        }
        if (!lane) {
            atomicAdd(counter, static_cast<unsigned long long>(loaded));
        }
    }
}

// Full CTA helper; logical_threads must equal hip_f32's selected geometry
// (256 for K=2048). scratch has 4*8 floats. Physical CTA can be larger.
__device__ inline void
f32_row_task(Matrix w, const float * x, float * y, int tokens, int row, int logical_threads, float * scratch) {
    const int tid = threadIdx.x, lane = tid % 32;
    float     acc[4] = {};
    if (tid < logical_threads) {
        for (int64_t pair = tid; pair < w.cols / 2; pair += logical_threads) {
            const size_t col = size_t(pair) * 2;
            const float  a   = static_cast<const float *>(w.data)[size_t(row) * w.cols + col];
            const float  b   = static_cast<const float *>(w.data)[size_t(row) * w.cols + col + 1];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < tokens) {
                    acc[t] = fmaf(a, x[size_t(t) * w.cols + col], acc[t]);
                    acc[t] = fmaf(b, x[size_t(t) * w.cols + col + 1], acc[t]);
                }
            }
        }
        for (int t = 0; t < tokens; ++t) {
            for (int delta = 16; delta; delta /= 2) {
                acc[t] += __shfl_xor(acc[t], delta, 32);
            }
            if (!lane) {
                scratch[t * 8 + tid / 32] = acc[t];
            }
        }
    }
    __syncthreads();
    if (tid < 32) {
        for (int t = 0; t < tokens; ++t) {
            float v = lane < logical_threads / 32 ? scratch[t * 8 + lane] : 0.f;
            if (logical_threads > 32) {
                for (int delta = 16; delta; delta /= 2) {
                    v += __shfl_xor(v, delta, 32);
                }
            }
            if (!lane) {
                y[size_t(t) * w.rows + row] = v;
            }
        }
    }
    __syncthreads();
}
}  // namespace device
}  // namespace gungnir::m4

#include "m4_staged_down.hpp"
