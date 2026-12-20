#include "megakernel.hpp"

#include <hip/hip_cooperative_groups.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace gungnir {
namespace {
constexpr int NT = 1024;

struct Layer {
    Matrix m[MKMatrixCount];
    void * v[MKVectorCount]{};
    bool   attention = false, set = false;
};

struct Buffers {
    float  x[2048], norm[2048], update[2048], qkv[8192], z[4096], alpha[32], beta[32];
    float  key[512], value[512], mixed[4096], conv[8192], raw[4096], query[4096], nk[512];
    float  router[256], weights[8], eg[4096], eu[4096], ea[4096], eo[16384];
    float  sg[512], su[512], sa[512], so[2048], gate[1];
    int    ids[8];
    int8_t quant[4096];
    float  scales[128];
};

struct Device {
    Layer                layer[40];
    Matrix               embedding, head;
    const float *        outputnorm;
    Buffers *            b;
    float *              scores;
    float *              attn_partial;
    unsigned long long * arrivals;
    float *              maxima;
    int *                indices;
    int                  capacity;
    float                theta;
    bool                 kv_q8 = false;
#ifdef GUNGNIR_DECODE_DIAGNOSIS
    float * trace = nullptr;
#endif
};

// Diagnostic-only build: caller owns 40 * 8 * 8192 floats. No production ABI
// or allocation changes. Each checkpoint is followed by the caller's barrier.
__device__ void trace_stage(Device * d, int layer, int stage, const float * x, int n) {
#ifdef GUNGNIR_DECODE_DIAGNOSIS
    if (d->trace) {
        float * out = d->trace + (layer * 8 + stage) * 8192;
        for (int i = blockIdx.x * NT + threadIdx.x; i < n; i += gridDim.x * NT) {
            out[i] = x[i];
        }
    }
#endif
}

void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

void require(bool b, const char * s) {
    if (!b) {
        throw std::invalid_argument(s);
    }
}

__device__ float half_at(const unsigned char * p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1]) << 8)));
}

template <bool Max = false> __device__ float wave(float x) {
    for (int d = 16; d; d /= 2) {
        float y = __shfl_xor(x, d, 32);
        if constexpr (Max) {
            x = fmaxf(x, y);
        } else {
            x += y;
        }
    }
    return x;
}

template <bool Max = false> __device__ float reduce(float x, int threads, float * s) {
    x = wave<Max>(x);
    if (threadIdx.x % 32 == 0) {
        s[threadIdx.x / 32] = x;
    }
    __syncthreads();
    int lane = threadIdx.x % 32;
    x        = lane < threads / 32 ? s[lane] : (Max ? -INFINITY : 0.f);
    x        = wave<Max>(x);
    __syncthreads();
    return x;
}

// Pack independent logical MMVF blocks into one physical CTA. The partials
// occupy one slot per physical wave, but each logical block still reduces a
// zero-padded 32-lane vector, exactly as M2. For non-divisors such as 192,
// the trailing physical waves participate in both barriers without loading
// nonexistent logical-block partials. Every caller's outer loop is CTA-uniform.
__device__ float subgroup_reduce(float x, int threads, float * s) {
    const int lane  = threadIdx.x % 32;
    const int group = threadIdx.x / threads;
    x               = wave(x);
    if (!lane) {
        s[threadIdx.x / 32] = x;
    }
    __syncthreads();
    x = group < NT / threads && lane < threads / 32 ? s[group * (threads / 32) + lane] : 0.f;
    x = wave(x);
    __syncthreads();
    return x;
}

// All resident blocks publish with GPU-scope acquire/release and observe with
// acquire. The RMW chain carries every preceding block's writes into the final
// arrival; monotonically increasing thresholds permit blocks to enter the next
// phase while lagging peers finish observing the preceding one.
// The cooperative launch establishes residency; the launch-local epoch starts
// after cooperative initialization, independently of token position/replay.
template <bool Profile> struct Tracker {
    __device__ void start(unsigned long long *) {}

    __device__ void mark(int) {}

    __device__ void row(int) {}

    __device__ void finish() {}

    __device__ void begin_barrier() {}

    __device__ void end_barrier() {}
};

template <> struct Tracker<true> {
    struct State {
        unsigned long long * ticks;
        unsigned long long   last;
        int                  current_row, current, previous;
    };

    static_assert(sizeof(State) == 32, "keep the profile observer in 32 bytes of LDS");

    // One lane owns the observer state. Keeping it in LDS avoids carrying
    // divergent timer/pointer values through every matrix projection in VGPRs.
    __device__ __forceinline__ State & state() {
        __shared__ State storage;
        return storage;
    }

    __device__ void start(unsigned long long * p) {
        auto ticks = p + size_t(blockIdx.x) * MKProfileRows * MKPhaseCount;
        for (int i = threadIdx.x; i < MKProfileRows * MKPhaseCount; i += NT) {
            ticks[i] = 0;
        }
        __syncthreads();
        if (!threadIdx.x) {
            auto & s      = state();
            s.ticks       = ticks;
            s.current_row = 40;
            s.current     = MKOther;
            s.last        = wall_clock64();
        }
    }

    // Lane zero observes each CTA's timeline. No extra synchronization is added.
    // A barrier includes CTA tail work, grid waiting and synchronization itself.
    __device__ void mark(int next) {
        if (!threadIdx.x) {
            auto &     s   = state();
            const auto now = wall_clock64();
            s.ticks[s.current_row * MKPhaseCount + s.current] += now - s.last;
            s.last    = now;
            s.current = next;
        }
    }

    __device__ void row(int next) {
        mark(MKOther);
        if (!threadIdx.x) {
            state().current_row = next;
        }
    }

    __device__ void finish() { mark(MKOther); }

    __device__ void begin_barrier() {
        if (!threadIdx.x) {
            state().previous = state().current;
            mark(MKBarrier + 1 + state().previous);
        }
    }

    __device__ void end_barrier() {
        if (!threadIdx.x) {
            mark(state().previous);
        }
    }
};

template <bool Profile = false> struct Grid : Tracker<Profile> {
    unsigned long long * flags;
    unsigned long long   phase = 0;

    __device__ Grid(unsigned long long * f) : flags(f) {}

    __device__ void sync() {
        this->begin_barrier();
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned long long target = ++phase * gridDim.x;
            __hip_atomic_fetch_add(flags, 1ull, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            while (__hip_atomic_load(flags, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) {
            }
        }
        __syncthreads();
        this->end_barrier();
    }
};

__device__ void norm(const float * x,
                     const float * w,
                     const float * z,
                     float *       y,
                     int           n,
                     int           threads,
                     float         eps,
                     float         extra,
                     float *       s) {
    float sum = 0;
    if (threadIdx.x < unsigned(threads)) {
        for (int i = threadIdx.x; i < n; i += threads) {
            sum += x[i] * x[i];
        }
    }
    sum         = reduce(sum, threads, s);
    float scale = rsqrtf(sum / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += NT) {
        float a = scale * x[i];
        if (w) {
            a *= w[i];
        }
        if (z) {
            a *= z[i] / (1.f + expf(-z[i]));
        }
        y[i] = extra * a;
    }
    __syncthreads();
}

__device__ void quantize(const float * x, int n, Buffers * b) {
    int lane = threadIdx.x % 32;
    for (int group = blockIdx.x * 32 + threadIdx.x / 32; group < n / 32; group += gridDim.x * 32) {
        float v = x[group * 32 + lane], mx = wave<true>(fabsf(v));
        float d                     = mx / 127.f;
        b->quant[group * 32 + lane] = mx == 0 ? 0 : int8_t(roundf(v / d));
        if (!lane) {
            b->scales[group] = __half2float(__float2half_rn(d));
        }
    }
}

// Retain the rounded activation in its wave while preparing Q8 blocks.
__device__ void activation_quant(const float * gate, const float * up, float * out, int n, Buffers * b) {
    const int lane = threadIdx.x % 32;
    for (int group = blockIdx.x * 32 + threadIdx.x / 32; group < n / 32; group += gridDim.x * 32) {
        const int   i  = group * 32 + lane;
        const float v  = (gate[i] / (1.f + expf(-gate[i]))) * up[i];
        out[i]         = v;
        const float mx = wave<true>(fabsf(v));
        const float d  = mx / 127.f;
        b->quant[i]    = mx == 0 ? 0 : int8_t(roundf(v / d));
        if (!lane) {
            b->scales[group] = __half2float(__float2half_rn(d));
        }
    }
}

// One CTA owns the exact logical 1024-thread normalization tree and the
// following 64 Q8 groups. Residual stores round before the norm's FMA tree.
template <bool Residual> __device__ __forceinline__ void norm_quant(Buffers * b, const float * weight, float * s) {
    if (blockIdx.x != 0) {
        return;
    }
    const int tid = threadIdx.x;
    float     x0 = b->x[tid], x1 = b->x[tid + NT];
    if constexpr (Residual) {
        x0 += b->update[tid];
        x1 += b->update[tid + NT];
        b->x[tid]      = x0;
        b->x[tid + NT] = x1;
    }
    // Preserve the standalone loop's ordered FMA recurrence. With two explicit
    // products, contraction may instead round x1*x1 first and fuse x0*x0 into
    // that value, changing the norm (and the following F32 router inputs).
    float sum         = fmaf(x0, x0, 0.f);
    sum               = fmaf(x1, x1, sum);
    sum               = reduce(sum, 1024, s);
    const float scale = rsqrtf(sum / 2048.f + 1.e-6f);
    for (int i = threadIdx.x; i < 2048; i += NT) {
        float v     = (scale * (i < NT ? x0 : x1)) * weight[i];
        b->norm[i]  = v;
        float mx    = wave<true>(fabsf(v));
        float d     = mx / 127.f;
        b->quant[i] = mx == 0 ? 0 : int8_t(roundf(v / d));
        if (threadIdx.x % 32 == 0) {
            b->scales[i / 32] = __half2float(__float2half_rn(d));
        }
    }
}

// memcpy preserves the native block's two-byte alignment (Q8/Q6) without
// imposing an invalid uint32_t alignment or aliasing requirement.
__device__ __forceinline__ unsigned packed_at(const void * p) {
    unsigned value;
    __builtin_memcpy(&value, p, sizeof(value));
    return value;
}

__device__ __forceinline__ unsigned mq4_unpack_signed(unsigned nibs) {
    // nibs has 4 bytes each in 0..15; maps n -> int8(n - 8) in [-8..+7] with zero cross-byte borrow.
    return ((nibs | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
}

// Contiguous 144-byte 256-elem MQ4 superblock dot (Type 100):
//   [16B: 8 x fp16 scales] + [128B: 8 x 16B packed 4-bit blocks] -> 1 single 128B coalesced read/wave!
__device__ __forceinline__ float dot_mq4(Matrix w, int row, Buffers * b) {
    const int             lane = int(threadIdx.x) & 31;
    const int             g    = lane >> 2;  // 0..7 (group inside 256-elem superblock)
    const int             sub  = lane & 3;   // 0..3 (4 bytes = 8 weights per lane -> 32 lanes = 128 bytes!)
    const int             nsbs = w.cols >> 8;
    const unsigned char * rptr = static_cast<const unsigned char *>(w.data) + size_t(row) * nsbs * 144;
    float                 acc  = 0.0f;
#pragma unroll 2
    for (int sb = 0; sb < nsbs; ++sb) {
        const unsigned char * p    = rptr + size_t(sb) * 144;
        const unsigned        hd   = (lane < 4) ? reinterpret_cast<const unsigned *>(p)[lane] : 0u;
        const unsigned        sc2  = __shfl(hd, g >> 1, 32);
        const float           dw   = __half2float(__ushort_as_half(uint16_t((g & 1) ? (sc2 >> 16) : (sc2 & 0xFFFFu))));
        const unsigned        word = reinterpret_cast<const unsigned *>(p + 16)[lane];
        const unsigned        lo   = mq4_unpack_signed(word & 0x0F0F0F0Fu);
        const unsigned        hi   = mq4_unpack_signed((word >> 4) & 0x0F0F0F0Fu);
        const int             blk  = sb * 8 + g;
        const int8_t *        xp   = b->quant + blk * 32;
        int                   prod = __builtin_amdgcn_sudot4(true, lo, true, packed_at(xp + 4 * sub), 0, false);
        prod                       = __builtin_amdgcn_sudot4(true, hi, true, packed_at(xp + 16 + 4 * sub), prod, false);
        acc += (dw * b->scales[blk]) * float(prod);
    }
    return wave(acc);
}

// Contiguous 272-byte 256-elem lossless RQ8 superblock dot (Type 101):
//   [16B: 8 x fp16 scales] + [256B: 8 x 32B int8 blocks] -> 2 contiguous 128B cache lines/wave!
__device__ __forceinline__ float dot_rq8(Matrix w, int row, Buffers * b) {
    const int             lane = int(threadIdx.x) & 31;
    const int             g    = lane >> 2;
    const int             sub  = lane & 3;
    const int             nsbs = w.cols >> 8;
    const unsigned char * rptr = static_cast<const unsigned char *>(w.data) + size_t(row) * nsbs * 272;
    float                 acc  = 0.0f;
#pragma unroll 2
    for (int sb = 0; sb < nsbs; ++sb) {
        const unsigned char * p    = rptr + size_t(sb) * 272;
        const unsigned        hd   = (lane < 4) ? reinterpret_cast<const unsigned *>(p)[lane] : 0u;
        const unsigned        sc2  = __shfl(hd, g >> 1, 32);
        const float           dw   = __half2float(__ushort_as_half(uint16_t((g & 1) ? (sc2 >> 16) : (sc2 & 0xFFFFu))));
        const uint2           q2   = reinterpret_cast<const uint2 *>(p + 16)[lane];
        const int             blk  = sb * 8 + g;
        const int8_t *        xp   = b->quant + blk * 32 + 8 * sub;
        int                   prod = __builtin_amdgcn_sudot4(true, q2.x, true, packed_at(xp), 0, false);
        prod                       = __builtin_amdgcn_sudot4(true, q2.y, true, packed_at(xp + 4), prod, false);
        acc += (dw * b->scales[blk]) * float(prod);
    }
    return wave(acc);
}

template <int Type> __device__ float dot(Matrix w, int row, int expert, int slot, bool separate, Buffers * b) {
    constexpr int bytes = Type == 8 ? 34 : Type == 12 ? 144 : Type == 13 ? 176 : 210;
    constexpr int lanes = Type == 8 ? 4 : Type == 14 ? 32 : 16, bs = Type == 8 ? 32 : 256;
    int           lane = threadIdx.x % 32, sub = lane % lanes;
    const auto    weights = static_cast<const unsigned char *>(w.data) + size_t(expert) * w.expert_stride +
                         size_t(row) * (w.cols / bs) * bytes;
    size_t base = separate ? size_t(slot) * (w.cols / 32) : 0;
    float  acc  = 0;
// Two independent blocks expose load latency while retaining each lane's
// original accumulation order. A uniform factor also avoids production spills
// observed with type-dependent unrolling.
#pragma unroll 2
    for (int block = lane / lanes; block < w.cols / bs; block += 32 / lanes) {
        const auto p  = weights + size_t(block) * bytes;
        float      sd = 0, sm = 0;
        for (int plane = 0; plane < (Type == 8 ? 1 : 2); ++plane) {
            int g = Type == 8 ? 0 : Type == 14 ? 4 * (sub / 16) + (sub % 16) / 8 + 2 * plane : 2 * (sub / 4) + plane;
            int group       = block * (bs / 32) + g;
            const auto x    = b->quant + (base + group) * 32;
            int        prod = 0, isum = 0;
            for (int j = 0; j < (Type == 14 ? 1 : 2); ++j) {
                int      start = Type == 8 ? 8 * sub + 4 * j : Type == 14 ? 4 * (sub % 8) : 4 * (sub % 4) + 16 * j;
                unsigned pw, px = packed_at(x + start);
                if constexpr (Type == 8) {
                    pw = packed_at(p + 2 + start);
                } else if constexpr (Type == 14) {
                    int      pl = g % 4;
                    unsigned lo = packed_at(p + (g / 4) * 64 + (pl % 2) * 32 + start);
                    unsigned hi = packed_at(p + 128 + (g / 4) * 32 + start);
                    pw          = ((lo >> (4 * (pl / 2))) & 0x0f0f0f0fu) | (((hi >> (2 * pl)) & 0x03030303u) << 4);
                    // Unsigned six-bit values and an exact integer zero-point
                    // correction avoid cross-byte borrows when subtracting 32.
                    prod        = __builtin_amdgcn_sudot4(false, 0x20202020u, true, px, 0, false) * -1;
                } else {
                    pw = (packed_at(p + (Type == 12 ? 16 : 48) + (g / 2) * 32 + start) >> (4 * (g % 2))) & 0x0f0f0f0fu;
                    if constexpr (Type == 13) {
                        pw |= ((packed_at(p + 16 + start) >> g) & 0x01010101u) << 4;
                    }
                    isum = __builtin_amdgcn_sudot4(false, 0x01010101u, true, px, isum, false);
                }
                prod = __builtin_amdgcn_sudot4(Type == 8, pw, true, px, prod, false);
            }
            float dx = b->scales[base + group];
            if constexpr (Type == 8) {
                acc += (half_at(p) * dx) * float(prod);
            } else if constexpr (Type == 14) {
                int sc = int(int8_t(p[192 + 2 * g + (sub % 8) / 4]));
                sd += dx * float(prod * sc);
            } else {
                const auto s  = p + 4;
                int        sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
                int        mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
                sd += dx * float(prod * sc);
                sm += dx * float(isum * mn);
            }
        }
        if constexpr (Type == 14) {
            acc += half_at(p + 208) * sd;
        } else if constexpr (Type == 12 || Type == 13) {
            acc += half_at(p) * sd - half_at(p + 2) * sm;
        }
    }
    return wave(acc);
}

#include "q4k_metadata.hpp"

// Keep descriptor fields uniform at the call sites. Outlining this routine
// creates a large device-call ABI frame and spills live decode state; query
// resources on the separately compiled production TU, not only the test TU.
template <int Epilogue = 0, int DenseMode = 0>
__device__ __forceinline__ void mm(Matrix        w,
                                   const float * x,
                                   float *       y,
                                   Buffers *     b,
                                   float *       s,
                                   bool          expert   = false,
                                   bool          separate = false,
                                   const float * dt       = nullptr,
                                   const float * decay    = nullptr) {
    if (w.type == 0) {
        constexpr int groups = NT / 256;
        const int     group = threadIdx.x / 256, tid = threadIdx.x % 256;
        for (int base = blockIdx.x * groups; base < w.rows; base += gridDim.x * groups) {
            const int row = base + group;
            float     sum = 0;
            if (row < w.rows) {
                for (int pair = tid; pair < w.cols / 2; pair += 256) {
                    const float * p = static_cast<const float *>(w.data) + size_t(row) * w.cols + 2 * pair;
                    sum             = fmaf(p[0], x[2 * pair], sum);
                    sum             = fmaf(p[1], x[2 * pair + 1], sum);
                }
            }
            sum = subgroup_reduce(sum, 256, s);
            if (!tid && row < w.rows) {
                // The reduced F32 projection is already rounded. One owner per
                // head publishes transformed scalars at the existing handoff.
                if constexpr (Epilogue == 1) {
                    const float a  = sum + dt[row];
                    const float sp = a > 20.f ? a : logf(1.f + expf(a));
                    sum            = expf(sp * decay[row]);
                } else if constexpr (Epilogue == 2) {
                    sum = 1.f / (1.f + expf(-sum));
                }
                y[row] = sum;
            }
        }
    } else {
        for (int r = blockIdx.x * 32 + threadIdx.x / 32; r < w.rows * (expert ? 8 : 1); r += gridDim.x * 32) {
            int   slot = r / w.rows, row = r % w.rows, id = expert ? b->ids[slot] : 0;
            float a;
            switch (w.type) {
                case 8:
                    if constexpr (DenseMode == 0) {
                        a = dot<8>(w, row, id, slot, separate, b);
                    } else {
                        a = 0.0f;
                    }
                    break;
                case 100:
                    if constexpr (DenseMode == 1) {
                        a = dot_mq4(w, row, b);
                    } else {
                        a = 0.0f;
                    }
                    break;
                case 101:
                    if constexpr (DenseMode == 2) {
                        a = dot_rq8(w, row, b);
                    } else {
                        a = 0.0f;
                    }
                    break;
                case 12:
                    a = dot<12>(w, row, id, slot, separate, b);
                    break;
                case 13:
                    a = dot<13>(w, row, id, slot, separate, b);
                    break;
                default:
                    a = dot<14>(w, row, id, slot, separate, b);
            }
            if (threadIdx.x % 32 == 0) {
                y[r] = a;
            }
        }
    }
}

// Production descriptors are validated at finalize. Expose those constants at
// the call site so scalar descriptor fields and dead format dispatch do not
// remain live across each projection's loop.
template <int Type, int Cols, int Rows, bool Expert = false, bool Separate = false, int Epilogue = 0, int DenseMode = 0>
__device__ __forceinline__ void mm_fixed(const Matrix & descriptor,
                                         const float *  x,
                                         float *        y,
                                         Buffers *      b,
                                         float *        s,
                                         const float *  dt    = nullptr,
                                         const float *  decay = nullptr) {
    Matrix w = descriptor;
    if constexpr (Type == 8) {
        w.type = (DenseMode == 1) ? 100 : (DenseMode == 2) ? 101 : 8;
    } else {
        w.type = Type;
    }
    w.cols = Cols;
    w.rows = Rows;
    mm<Epilogue, DenseMode>(w, x, y, b, s, Expert, Separate, dt, decay);
}

// Interleave selected expert projections without changing row arithmetic.
template <int Tile = 512> __device__ __forceinline__ void grouped_gu(const Layer & l, Buffers * b) {
    static_assert(Tile >= 32 && Tile % 32 == 0 && 512 % Tile == 0);
    for (int task = blockIdx.x * 32; task < 16 * 512; task += gridDim.x * 32) {
        const int    member = (task / Tile) % 16;
        const int    row    = (task / (16 * Tile)) * Tile + task % Tile + threadIdx.x / 32;
        const int    slot   = member / 2;
        const int    id     = b->ids[slot];
        const Matrix w      = l.m[member % 2 ? ExpertUp : ExpertGate];
        const float  a = w.type == 12 ? metadata_dot<12>(w, row, id, 0, false, b) : dot<13>(w, row, id, 0, false, b);
        float *      y = (member % 2 ? b->eu : b->eg) + slot * 512;
        if (threadIdx.x % 32 == 0) {
            y[row] = a;
        }
    }
}

template <int DenseMode = 0> __device__ __forceinline__ void shared_gu(const Layer & l, Buffers * b, int worker) {
    const int workers = max(1, int(gridDim.x) - 1);
    if (worker >= workers) {
        return;
    }
    // Arrival ranks distribute independent work while the final producer routes.
    for (int task = worker * 32 + threadIdx.x / 32; task < 1024; task += workers * 32) {
        const int    row = task % 512;
        const Matrix w   = l.m[task < 512 ? SharedGate : SharedUp];
        float        a;
        if constexpr (DenseMode == 1) {
            a = dot_mq4(w, row, b);
        } else if constexpr (DenseMode == 2) {
            a = dot_rq8(w, row, b);
        } else {
            a = dot<8>(w, row, 0, 0, false, b);
        }
        if (threadIdx.x % 32 == 0) {
            (task < 512 ? b->sg : b->su)[row] = a;
        }
    }
}

__device__ __forceinline__ void routing_lane(Buffers * b) {
    if (threadIdx.x >= 32) {
        return;
    }
    int   lane = threadIdx.x;
    float p[8], mx = -INFINITY;
    for (int i = 0; i < 8; ++i) {
        p[i] = b->router[lane + 32 * i];
        mx   = fmaxf(mx, p[i]);
    }
    mx        = wave<true>(mx);
    float sum = 0;
    for (int i = 0; i < 8; ++i) {
        p[i] = expf(p[i] - mx);
        sum += p[i];
    }
    sum       = wave(sum);
    float inv = 1.f / sum;
    for (int i = 0; i < 8; ++i) {
        p[i] *= inv;
    }
    float ss = 0;
    for (int rank = 0; rank < 8; ++rank) {
        float best = -INFINITY;
        int   id   = INT_MAX;
        for (int i = 0; i < 8; ++i) {
            int e = lane + 32 * i;
            if (p[i] > best || (p[i] == best && e < id)) {
                best = p[i];
                id   = e;
            }
        }
        for (int d = 16; d; d /= 2) {
            float v = __shfl_xor(best, d, 32);
            int   e = __shfl_xor(id, d, 32);
            if (v > best || (v == best && e < id)) {
                best = v;
                id   = e;
            }
        }
        if ((id & 31) == lane) {
            ss += best;
            p[id / 32] = -INFINITY;
        }
        if (!lane) {
            b->ids[rank]     = id;
            b->weights[rank] = best;
        }
    }
    inv = 1.f / fmaxf(wave(ss), 6.103515625e-5f);
    // Lane zero owns both stores, avoiding cross-lane global-memory visibility assumptions.
    if (!lane) {
        for (int i = 0; i < 8; ++i) {
            b->weights[i] *= inv;
        }
    }
}

[[maybe_unused]] __device__ void routing(Buffers * b) {
    if (blockIdx.x == 0) {
        routing_lane(b);
    }
}

// The final F32 projection producer owns the softmax/top-8 handoff. Its
// acquire/release RMW observes all prior producers; peers can proceed directly
// to the single following grid barrier. flags[1] is launch-local and monotonic.
__device__ __forceinline__ int router_handoff(Matrix               router,
                                              Matrix               shared,
                                              Buffers *            b,
                                              float *              s,
                                              unsigned long long * flags,
                                              int                  epoch) {
    __shared__ int worker;
    // mk_finalize validates these fixed F32 shapes. Keep the dispatch uniform
    // and compile away compressed-matrix branches in this bounded path.
    router.type = shared.type = 0;
    router.cols = shared.cols = 2048;
    router.rows               = 256;
    shared.rows               = 1;
    mm(router, b->norm, b->router, b, s);
    mm(shared, b->norm, b->gate, b, s);
    __syncthreads();
    if (!threadIdx.x) {
        worker = 0;
        if (gridDim.x > 1) {
            const auto arrival = __hip_atomic_fetch_add(flags + 1, 1ull, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            worker             = int(arrival - static_cast<unsigned long long>(epoch) * gridDim.x);
        }
    }
    __syncthreads();
    if (worker == int(gridDim.x) - 1) {
        routing_lane(b);
    }
    return worker;
}

template <bool Profile> __device__ void gdn(const Layer & l, Buffers * b, Grid<Profile> & grid, float * s) {
    auto v = [&](int role) {
        return static_cast<float *>(l.v[role]);
    };
    for (int ch = blockIdx.x * NT + threadIdx.x; ch < 8192; ch += gridDim.x * NT) {
        float a = 0;
        for (int j = 0; j < 3; ++j) {
            a += v(ConvHistory)[ch * 3 + j] * v(ConvWeight)[ch * 4 + j];
        }
        a += b->qkv[ch] * v(ConvWeight)[ch * 4 + 3];
        for (int j = 0; j < 2; ++j) {
            v(ConvHistory)[ch * 3 + j] = v(ConvHistory)[ch * 3 + j + 1];
        }
        v(ConvHistory)[ch * 3 + 2] = b->qkv[ch];
        b->conv[ch]                = a / (1.f + expf(-a));
    }
    grid.sync();
    const float scale = 1.f / sqrtf(128.f);
    grid.mark(MKNorm);
    for (int h = blockIdx.x; h < 32; h += gridDim.x) {
        norm(b->conv + h * 128, nullptr, nullptr, b->conv + h * 128, 128, 256, 1.e-6f / 128.f, scale, s);
    }
    grid.sync();
    grid.mark(MKGDN);
    for (int col = blockIdx.x * 32 + threadIdx.x / 32; col < 4096; col += gridDim.x * 32) {
        int          lane = threadIdx.x % 32, h = col / 128, kh = h % 16;
        const float *q = b->conv + kh * 128, *k = b->conv + (16 + kh) * 128;
        float *      state = v(Recurrent) + size_t(col) * 128;
        float        g = b->alpha[h], beta = b->beta[h], pred = 0;
        for (int i = lane; i < 128; i += 32) {
            pred += state[i] * k[i];
        }
        pred        = wave(pred);
        float delta = (b->conv[4096 + col] - g * pred) * beta, result = 0;
        for (int i = lane; i < 128; i += 32) {
            float updated = g * state[i] + k[i] * delta;
            state[i]      = updated;
            result += updated * q[i];
        }
        result = wave(result);
        if (!lane) {
            b->raw[col] = result * scale;
        }
    }
    grid.sync();
    grid.mark(MKNorm);
    for (int h = blockIdx.x; h < 32; h += gridDim.x) {
        norm(b->raw + h * 128, v(SsmNorm), b->z + h * 128, b->mixed + h * 128, 128, 128, 1.e-6f, 1, s);
    }
    grid.sync();
    grid.mark(MKGDN);
}

template <bool Profile, bool PrepareOnly = false>
__device__ void attention(const Layer & l, Device * dev, int pos, Grid<Profile> & grid, float * s) {
    Buffers * b   = dev->b;
    int       cap = dev->capacity, count = min(cap, ((pos + 256) / 256) * 256);
    auto      kc = static_cast<__half *>(l.v[KeyCache]), vc = static_cast<__half *>(l.v[ValueCache]);
    for (int h = blockIdx.x; h < 18; h += gridDim.x) {
        grid.mark(MKNorm);
        norm(h < 16 ? b->qkv + 2 * h * 256 : b->key + (h - 16) * 256,
             static_cast<float *>(l.v[h < 16 ? QueryNorm : KeyNorm]), nullptr,
             h < 16 ? b->query + h * 256 : b->nk + (h - 16) * 256, 256, 256, 1.e-6f, 1, s);
        grid.mark(MKAttention);
        if (threadIdx.x < 128) {
            int     pair = threadIdx.x, a = pair < 32 ? pair : 2 * pair, c = pair < 32 ? pair + 32 : 2 * pair + 1;
            float * x  = h < 16 ? b->query + h * 256 : b->nk + (h - 16) * 256;
            float   x0 = x[a], x1 = x[c];
            if (pair < 32) {
                float theta = pos * powf(dev->theta, float(pair)), co = cosf(theta), si = sinf(theta),
                      y0 = x0 * co - x1 * si;
                x1       = x0 * si + x1 * co;
                x0       = y0;
            }
            if (h < 16) {
                x[a] = x0;
                x[c] = x1;
            } else if (dev->kv_q8) {
                x[a] = x0;
                x[c] = x1;
            } else {
                size_t base  = (size_t(h - 16) * cap + pos) * 256;
                kc[base + a] = __float2half(x0);
                kc[base + c] = __float2half(x1);
                vc[base + a] = __float2half(b->value[(h - 16) * 256 + a]);
                vc[base + c] = __float2half(b->value[(h - 16) * 256 + c]);
            }
        }
        __syncthreads();
        if (dev->kv_q8 && h >= 16 && threadIdx.x < 256) {
            const int       kvh    = h - 16;
            const int       lane   = threadIdx.x & 31;
            const int       wid    = threadIdx.x >> 5;  // 0..7 (8 Q8_0 blocks of 32 dims)
            const float     kv_val = b->nk[kvh * 256 + threadIdx.x];
            const float     vv_val = b->value[kvh * 256 + threadIdx.x];
            const size_t    off    = (size_t(kvh) * cap + pos) * 272 + size_t(wid) * 34;
            unsigned char * kd     = static_cast<unsigned char *>(l.v[KeyCache]) + off;
            unsigned char * vd     = static_cast<unsigned char *>(l.v[ValueCache]) + off;
            const float     mk     = wave<true>(fabsf(kv_val));
            const float     mv     = wave<true>(fabsf(vv_val));
            const __half    dkh    = __float2half_rn(mk / 127.0f);
            const __half    dvh    = __float2half_rn(mv / 127.0f);
            const float     dk     = __half2float(dkh);
            const float     dv     = __half2float(dvh);
            if (lane == 0) {
                const uint16_t kb = __half_as_ushort(dkh);
                const uint16_t vb = __half_as_ushort(dvh);
                kd[0]             = static_cast<unsigned char>(kb & 0xFFu);
                kd[1]             = static_cast<unsigned char>(kb >> 8);
                vd[0]             = static_cast<unsigned char>(vb & 0xFFu);
                vd[1]             = static_cast<unsigned char>(vb >> 8);
            }
            reinterpret_cast<int8_t *>(kd + 2)[lane] = (mk == 0.0f) ? 0 : int8_t(roundf(kv_val / dk));
            reinterpret_cast<int8_t *>(vd + 2)[lane] = (mv == 0.0f) ? 0 : int8_t(roundf(vv_val / dv));
        }
        __syncthreads();
    }
    grid.sync();
    if constexpr (PrepareOnly) {
        return;
    }
    // Split-KV GQA Online-Softmax Attention for pos >= 256 (or always when Q8_0 KV is enabled).
    // Splits the 40 resident CTAs across 2 KV heads (20 splits/KV head). Each CTA cooperatively loads
    // 4 KV tokens at a time with 100% coalesced reads and reuses each K/V token across all 8 Q heads!
    if ((dev->kv_q8 || pos >= 256) && gridDim.x >= 2) {
        grid.mark(MKAttentionQK);
        __shared__ __half kv_k[4][256];
        __shared__ __half kv_v[4][256];
        __shared__ float  red_m[8][4];
        __shared__ float  red_l[8][4];
        __shared__ float  red_o[8][256];

        const int kv_h       = blockIdx.x & 1;
        const int split      = blockIdx.x >> 1;
        const int num_splits = (gridDim.x + (1 - kv_h)) >> 1;
        const int total_kv   = pos + 1;
        const int chunk      = (total_kv + num_splits - 1) / num_splits;
        const int t_begin    = split * chunk;
        const int t_end      = min(total_kv, t_begin + chunk);

        const int wid     = threadIdx.x >> 5;  // 0..31
        const int lane    = threadIdx.x & 31;  // 0..31
        const int h_local = wid >> 2;          // 0..7 (query head within this KV group)
        const int sub_t   = wid & 3;           // 0..3 (which of the 4 staged tokens this wave processes)
        const int h_abs   = kv_h * 8 + h_local;

        // Keep this wave's 8 query dims and 8 output accumulators in registers (18 VGPRs total!).
        float q_reg[8];
        float o_reg[8] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            q_reg[j] = b->query[h_abs * 256 + lane + j * 32] * (1.0f / 16.0f);
        }
        float m_reg = -INFINITY;
        float l_reg = 0.0f;

        const __half *        k_head   = kc + size_t(kv_h) * cap * 256;
        const __half *        v_head   = vc + size_t(kv_h) * cap * 256;
        const unsigned char * k_head_q = static_cast<const unsigned char *>(l.v[KeyCache]) + size_t(kv_h) * cap * 272;
        const unsigned char * v_head_q = static_cast<const unsigned char *>(l.v[ValueCache]) + size_t(kv_h) * cap * 272;

        for (int tb = t_begin; tb < t_end; tb += 4) {
            // All 1024 threads load 4 tokens x 256 halfs of K and V (coalesced: 1 elem/thread per array!).
            const int lt = threadIdx.x >> 8;   // 0..3
            const int d  = threadIdx.x & 255;  // 0..255
            const int t  = tb + lt;
            if (t < t_end) {
                if (dev->kv_q8) {
                    const unsigned char * kb = k_head_q + size_t(t) * 272 + (d >> 5) * 34;
                    const unsigned char * vb = v_head_q + size_t(t) * 272 + (d >> 5) * 34;
                    kv_k[lt][d]              = __float2half(half_at(kb) * float(int8_t(kb[2 + (d & 31)])));
                    kv_v[lt][d]              = __float2half(half_at(vb) * float(int8_t(vb[2 + (d & 31)])));
                } else {
                    const size_t off = size_t(t) * 256 + d;
                    kv_k[lt][d]      = k_head[off];
                    kv_v[lt][d]      = v_head[off];
                }
            }
            __syncthreads();

            const int my_t = tb + sub_t;
            if (my_t < t_end) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = fmaf(q_reg[j], __half2float(kv_k[sub_t][lane + j * 32]), dot);
                }
                dot = wave(dot);

                const float m_new = fmaxf(m_reg, dot);
                const float alpha = isfinite(m_reg) ? expf(m_reg - m_new) : 0.0f;
                const float p     = expf(dot - m_new);
                l_reg             = l_reg * alpha + p;
                m_reg             = m_new;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o_reg[j] = fmaf(p, __half2float(kv_v[sub_t][lane + j * 32]), o_reg[j] * alpha);
                }
            }
            __syncthreads();
        }

        // Reduce the 4 sub_t waves per query head h_local in LDS.
        if (lane == 0) {
            red_m[h_local][sub_t] = m_reg;
            red_l[h_local][sub_t] = l_reg;
        }
        __syncthreads();

        float m_blk = fmaxf(fmaxf(red_m[h_local][0], red_m[h_local][1]), fmaxf(red_m[h_local][2], red_m[h_local][3]));
        const float w_sub = isfinite(m_reg) && isfinite(m_blk) ? expf(m_reg - m_blk) : 0.0f;
        const float l_blk = (isfinite(red_m[h_local][0]) ? red_l[h_local][0] * expf(red_m[h_local][0] - m_blk) : 0.0f) +
                            (isfinite(red_m[h_local][1]) ? red_l[h_local][1] * expf(red_m[h_local][1] - m_blk) : 0.0f) +
                            (isfinite(red_m[h_local][2]) ? red_l[h_local][2] * expf(red_m[h_local][2] - m_blk) : 0.0f) +
                            (isfinite(red_m[h_local][3]) ? red_l[h_local][3] * expf(red_m[h_local][3] - m_blk) : 0.0f);

        // Sequentially accumulate the 4 sub_t waves into red_o[h_local][256].
        for (int st = 0; st < 4; ++st) {
            if (sub_t == st) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = lane + j * 32;
                    if (st == 0) {
                        red_o[h_local][d] = o_reg[j] * w_sub;
                    } else {
                        red_o[h_local][d] += o_reg[j] * w_sub;
                    }
                }
            }
            __syncthreads();
        }

        // Write per-split partial [m_blk, l_blk, o[256]] to dev->attn_partial.
        // Layout: [h_abs (0..15)][split (0..num_splits-1)][258]
        const int max_splits = (gridDim.x + 1) >> 1;
        if (sub_t == 0) {
            float * dst = dev->attn_partial + (size_t(h_abs) * max_splits + split) * 258;
            if (lane == 0) {
                dst[0] = m_blk;
                dst[1] = l_blk;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dst[2 + lane + j * 32] = red_o[h_local][lane + j * 32];
            }
        }
        grid.sync();

        // Combine splits: CTAs 0..15 each finalize 1 query head h = blockIdx.x.
        grid.mark(MKAttentionPV);
        if (blockIdx.x < 16) {
            const int h        = blockIdx.x;
            const int my_kvh   = h >> 3;
            const int n_splits = (gridDim.x + (1 - my_kvh)) >> 1;
            const int d        = threadIdx.x;
            if (d < 256) {
                const float * base_p = dev->attn_partial + size_t(h) * max_splits * 258;
                float         gm     = -INFINITY;
                for (int sp = 0; sp < n_splits; ++sp) {
                    gm = fmaxf(gm, base_p[size_t(sp) * 258 + 0]);
                }
                float gl = 0.0f;
                float go = 0.0f;
                for (int sp = 0; sp < n_splits; ++sp) {
                    const float sm = base_p[size_t(sp) * 258 + 0];
                    if (isfinite(sm)) {
                        const float sc = expf(sm - gm);
                        gl += base_p[size_t(sp) * 258 + 1] * sc;
                        go += base_p[size_t(sp) * 258 + 2 + d] * sc;
                    }
                }
                const float val       = (gl > 0.0f) ? (go / gl) : 0.0f;
                b->mixed[h * 256 + d] = val * (1.0f / (1.0f + expf(-b->qkv[(2 * h + 1) * 256 + d])));
            }
        }
        grid.sync();
        return;
    }
    constexpr int qk_groups = NT / 128;
    grid.mark(MKAttentionQK);
    const int qk_group = threadIdx.x / 128, qk_tid = threadIdx.x % 128;
    for (int task_base = blockIdx.x * qk_groups; task_base < 16 * count; task_base += gridDim.x * qk_groups) {
        const int task = task_base + qk_group;
        int       h = task / count, t = task % count;
        float     sum = 0;
        if (task < 16 * count && t <= pos) {
            size_t base = (size_t(h / 8) * cap + t) * 256;
            float2 x    = __half22float2(reinterpret_cast<const __half2 *>(kc + base)[qk_tid]),
                   y    = reinterpret_cast<const float2 *>(b->query + h * 256)[qk_tid];
            sum += x.x * y.x;
            sum += x.y * y.y;
        }
        sum = subgroup_reduce(sum, 128, s);
        if (!qk_tid && task < 16 * count) {
            dev->scores[size_t(h) * cap + t] = t <= pos ? sum : -INFINITY;
        }
    }
    grid.sync();
    int threads = 32;
    grid.mark(MKAttentionSoftmax);
    while (threads < count && threads < 1024) {
        threads *= 2;
    }
    for (int h = blockIdx.x; h < 16; h += gridDim.x) {
        float * row = dev->scores + size_t(h) * cap;
        float   mx  = -INFINITY;
        if (threadIdx.x < unsigned(threads)) {
            for (int t = threadIdx.x; t < count; t += threads) {
                row[t] = row[t] * (1.f / 16.f) + 0.f;
                mx     = fmaxf(mx, row[t]);
            }
        }
        mx        = reduce<true>(mx, threads, s);
        float sum = 0;
        if (threadIdx.x < unsigned(threads)) {
            for (int t = threadIdx.x; t < count; t += threads) {
                float a = expf(row[t] - mx);
                row[t]  = a;
                sum += a;
            }
        }
        __syncthreads();
        sum       = reduce(sum, threads, s);
        float inv = 1.f / sum;
        for (int t = threadIdx.x; t < count; t += NT) {
            row[t] *= inv;
        }
        __syncthreads();
    }
    grid.sync();
    int best = 32, it = (count + 63) / 64;
    grid.mark(MKAttentionPV);
    for (int t = 64; t <= 256; t += 32) {
        int n = (count + 2 * t - 1) / (2 * t);
        if (n < it) {
            best = t;
            it   = n;
        }
    }
    const int pv_groups = NT / best, pv_group = threadIdx.x / best, pv_tid = threadIdx.x % best;
    for (int task_base = blockIdx.x * pv_groups; task_base < 4096; task_base += gridDim.x * pv_groups) {
        const int task = task_base + pv_group;
        int       h = task / 256, d = task % 256;
        __half2   acc = __float2half2_rn(0);
        if (pv_group < pv_groups && task < 4096) {
            const float *  p = dev->scores + size_t(h) * cap;
            const __half * v = vc + size_t(h / 8) * cap * 256 + d;
            for (int pair = pv_tid; pair < count / 2; pair += best) {
                int    t  = 2 * pair;
                __half x0 = t <= pos ? v[size_t(t) * 256] : __float2half(0),
                       x1 = t + 1 <= pos ? v[size_t(t + 1) * 256] : __float2half(0);
                acc += __halves2half2(x0, x1) * __floats2half2_rn(p[t], p[t + 1]);
            }
        }
        float sum = __low2float(acc) + __high2float(acc);
        sum       = subgroup_reduce(sum, best, s);
        if (!pv_tid && pv_group < pv_groups && task < 4096) {
            b->mixed[task] = sum * (1.f / (1.f + expf(-b->qkv[(2 * h + 1) * 256 + d])));
        }
    }
    grid.sync();
}

__device__ void  combine(Buffers * b) {
#pragma clang fp contract(off)
    for (int i = blockIdx.x * NT + threadIdx.x; i < 2048; i += gridDim.x * NT) {
        float sum = b->eo[i] * b->weights[0];
        for (int k = 1; k < 8; ++k) {
            sum = fmaf(b->eo[k * 2048 + i], b->weights[k], sum);
        }
        float shared = b->so[i] * (1.f / (1.f + expf(-b->gate[0])));
        sum += shared;
        b->x[i] += sum;
    }
}

template <bool Profile = false, bool External = false, int DenseMode = 0>
__global__ __launch_bounds__(NT) void decode(Device *             d,
                                             int                  token,
                                             int                  pos,
                                             float *              logits,
                                             int *                argmax,
                                             unsigned long long * ticks   = nullptr,
                                             int                  segment = 0) {
    __shared__ float s[32];
    __shared__ int   si[32];
    Grid<Profile>    grid{ d->arrivals };
    grid.start(ticks);
    if (blockIdx.x == 0) {
        for (unsigned i = threadIdx.x; i < gridDim.x; i += NT) {
            d->arrivals[i] = 0;
        }
    }
    grid.mark(MKBarrier);
    cooperative_groups::this_grid().sync();
    grid.mark(MKOther);
    Buffers * b = d->b;
    if (!External || segment == 0) {
        for (int i = blockIdx.x * NT + threadIdx.x; i < 2048; i += gridDim.x * NT) {
            const auto p = static_cast<const unsigned char *>(d->embedding.data) + size_t(token) * 2176 + (i / 32) * 34;
            b->x[i]      = half_at(p) * float(int8_t(p[2 + i % 32]));
        }
        grid.sync();
    }
    const int begin = External && segment > 0 ? segment * 4 - 1 : 0;
    for (int layer = begin; layer < 40; ++layer) {
        grid.row(layer);
        grid.mark(MKNorm);
        const Layer & l = d->layer[layer];
        if (External && segment > 0 && layer == begin) {
#ifdef GUNGNIR_DECODE_DIAGNOSIS
            trace_stage(d, layer, 6, b->mixed, 4096);
            grid.sync();
#endif
            // Original sigmoid gate, after the external stock attention result.
            for (int i = blockIdx.x * NT + threadIdx.x; i < 4096; i += gridDim.x * NT) {
                const int h = i / 256, col = i % 256;
                b->mixed[i] *= 1.f / (1.f + expf(-b->qkv[(2 * h + 1) * 256 + col]));
            }
            grid.sync();
        } else {
            // Fused activation preparation is attributed to MKNorm (including Q8).
            norm_quant<false>(b, static_cast<float *>(l.v[AttnNorm]), s);
            grid.sync();
#ifdef GUNGNIR_DECODE_DIAGNOSIS
            trace_stage(d, layer, 0, b->norm, 2048);
            grid.sync();
#endif
            if (l.attention) {
                grid.mark(MKInputQ);
                mm_fixed<8, 2048, 8192, false, false, 0, (DenseMode == 3 ? 1 : DenseMode)>(l.m[Q], b->norm, b->qkv, b,
                                                                                           s);
                grid.mark(MKInputK);
                mm_fixed<8, 2048, 512, false, false, 0, (DenseMode == 3 ? 1 : DenseMode)>(l.m[K], b->norm, b->key, b,
                                                                                          s);
                grid.mark(MKInputV);
                mm_fixed<8, 2048, 512, false, false, 0, (DenseMode == 3 ? 1 : DenseMode)>(l.m[V], b->norm, b->value, b,
                                                                                          s);
                grid.sync();
#ifdef GUNGNIR_DECODE_DIAGNOSIS
                trace_stage(d, layer, 1, b->qkv, 8192);
                grid.sync();
#endif
                grid.mark(MKAttention);
                attention<Profile, External>(l, d, pos, grid, s);
#ifdef GUNGNIR_DECODE_DIAGNOSIS
                trace_stage(d, layer, 7, b->query, 4096);
                grid.sync();
#endif
                if constexpr (External) {
                    // Every resident CTA exits. The host submits FA and the next
                    // cooperative segment on the same stream; no device-side HIP.
                    grid.finish();
                    return;
                }
            } else {
                grid.mark(MKInputQKV);
                mm_fixed<8, 2048, 8192, false, false, 0, (DenseMode == 3 ? 1 : DenseMode)>(l.m[Qkv], b->norm, b->qkv, b,
                                                                                           s);
                grid.mark(MKGateZ);
                mm_fixed<8, 2048, 4096, false, false, 0, (DenseMode == 3 ? 1 : DenseMode)>(l.m[GateZ], b->norm, b->z, b,
                                                                                           s);
                grid.mark(MKAlpha);
                mm_fixed<0, 2048, 32, false, false, 1>(l.m[Alpha], b->norm, b->alpha, b, s,
                                                       static_cast<float *>(l.v[Dt]), static_cast<float *>(l.v[Decay]));
                grid.mark(MKBeta);
                mm_fixed<0, 2048, 32, false, false, 2>(l.m[Beta], b->norm, b->beta, b, s);
                grid.sync();
                grid.mark(MKGDN);
#ifdef GUNGNIR_DECODE_DIAGNOSIS
                trace_stage(d, layer, 1, b->qkv, 8192);
                grid.sync();
#endif
                gdn(l, b, grid, s);
#ifdef GUNGNIR_DECODE_DIAGNOSIS
                trace_stage(d, layer, 2, b->conv, 8192);
                grid.sync();
#endif
            }
        }
#ifdef GUNGNIR_DECODE_DIAGNOSIS
        trace_stage(d, layer, 3, b->mixed, 4096);
        grid.sync();
#endif
        grid.mark(MKQuant);
        quantize(b->mixed, 4096, b);
        grid.sync();
        grid.mark(MKMixerOut);
        mm_fixed<8, 4096, 2048, false, false, 0, (DenseMode == 3 ? 1 : DenseMode)>(l.m[l.attention ? O : SOut],
                                                                                   b->mixed, b->update, b, s);
        grid.sync();
        // MKNorm now includes the rounded mixer residual and Q8 preparation.
        grid.mark(MKNorm);
        norm_quant<true>(b, static_cast<float *>(l.v[PostNorm]), s);
        grid.sync();
#ifdef GUNGNIR_DECODE_DIAGNOSIS
        trace_stage(d, layer, 4, b->norm, 2048);
        grid.sync();
#endif
        grid.mark(MKRouter);
        // Projection and full softmax/top-8 share one following grid barrier.
        // Arrival counters are reset at every cooperative launch. Resumed
        // segments start at a nonzero layer, so their routing epoch is local
        // to this launch, not the absolute model layer. Otherwise worker ranks
        // become negative, routing is skipped and shared_gu indexes before its
        // input/output arrays.
        const int worker = router_handoff(l.m[Router], l.m[SharedRouter], b, s, d->arrivals, layer - begin);
        grid.mark(MKSharedGU);
        shared_gu<(DenseMode == 3 ? 1 : DenseMode)>(l, b, worker);
        grid.mark(MKRouter);
        grid.sync();
        grid.mark(MKExpertGate);
        // Combined selected-expert gate/up, with one handoff.
        grouped_gu(l, b);
        grid.sync();
        grid.mark(MKActivation);
        activation_quant(b->eg, b->eu, b->ea, 4096, b);
        grid.sync();
        grid.mark(MKExpertDown);
        if (l.m[ExpertDown].type == 13) {
            mm_fixed<13, 512, 2048, true, true>(l.m[ExpertDown], b->ea, b->eo, b, s);
        } else {
            mm_fixed<14, 512, 2048, true, true>(l.m[ExpertDown], b->ea, b->eo, b, s);
        }
        grid.sync();
        grid.mark(MKActivation);
        // Expert down has consumed Q8 before the shared activation overwrites it.
        activation_quant(b->sg, b->su, b->sa, 512, b);
        grid.sync();
        grid.mark(MKSharedDown);
        mm_fixed<8, 512, 2048, false, false, 0, (DenseMode == 3 ? 1 : DenseMode)>(l.m[SharedDown], b->sa, b->so, b, s);
        grid.sync();
        grid.mark(MKCombine);
        combine(b);
        grid.sync();
#ifdef GUNGNIR_DECODE_DIAGNOSIS
        trace_stage(d, layer, 5, b->x, 2048);
        grid.sync();
#endif
    }
    grid.row(41);
    grid.mark(MKNorm);
    norm_quant<false>(b, d->outputnorm, s);
    grid.sync();
    grid.mark(MKHead);
    mm_fixed<8, 2048, 248320, false, false, 0, (DenseMode == 3 ? 0 : DenseMode)>(d->head, b->norm, logits, b, s);
    grid.sync();
    grid.mark(MKOther);
    if (argmax) {
        float mx = -INFINITY;
        int   id = INT_MAX;
        for (int i = blockIdx.x * NT + threadIdx.x; i < 248320; i += gridDim.x * NT) {
            if (logits[i] > mx || (logits[i] == mx && i < id)) {
                mx = logits[i];
                id = i;
            }
        }
        for (int mask = 16; mask; mask /= 2) {
            float a = __shfl_xor(mx, mask, 32);
            int   k = __shfl_xor(id, mask, 32);
            if (a > mx || (a == mx && k < id)) {
                mx = a;
                id = k;
            }
        }
        if (threadIdx.x % 32 == 0) {
            s[threadIdx.x / 32]  = mx;
            si[threadIdx.x / 32] = id;
        }
        __syncthreads();
        mx = s[threadIdx.x % 32];
        id = si[threadIdx.x % 32];
        for (int mask = 16; mask; mask /= 2) {
            float a = __shfl_xor(mx, mask, 32);
            int   k = __shfl_xor(id, mask, 32);
            if (a > mx || (a == mx && k < id)) {
                mx = a;
                id = k;
            }
        }
        if (!threadIdx.x) {
            d->maxima[blockIdx.x]  = mx;
            d->indices[blockIdx.x] = id;
        }
        grid.sync();
        if (blockIdx.x == 0 && threadIdx.x < 32) {
            mx = -INFINITY;
            id = INT_MAX;
            for (unsigned i = threadIdx.x; i < gridDim.x; i += 32) {
                float a = d->maxima[i];
                int   k = d->indices[i];
                if (a > mx || (a == mx && k < id)) {
                    mx = a;
                    id = k;
                }
            }
            for (int mask = 16; mask; mask /= 2) {
                float a = __shfl_xor(mx, mask, 32);
                int   k = __shfl_xor(id, mask, 32);
                if (a > mx || (a == mx && k < id)) {
                    mx = a;
                    id = k;
                }
            }
            if (!threadIdx.x) {
                *argmax = id;
            }
        }
    }
    grid.finish();
}
}  // namespace

class MKHandle {
  public:
    Device               host{};
    Device *             device = nullptr;
    MKResources          resources{};
    bool                 ready     = false;
    int                  gpu       = 0;
    bool                 profiling = false, profile_valid = false;
    unsigned long long * ticks = nullptr;
    MKResources          profile_resources{};
};

#ifdef GUNGNIR_DECODE_DIAGNOSIS
extern "C" int g_mk_diagnosis_trace(MKHandle * h, float * trace) {
    if (!h || !h->ready) {
        return 1;
    }
    check(hipDeviceSynchronize());
    h->host.trace = trace;
    check(hipMemcpy(h->device, &h->host, sizeof(Device), hipMemcpyHostToDevice));
    return 0;
}
#endif

MKHandle * mk_create(int capacity) {
    require(capacity >= 256 && capacity % 256 == 0 && capacity <= 262144,
            "M3 capacity must be a multiple of 256 in [256,262144]");
    auto h           = new MKHandle;
    h->host.capacity = capacity;
    h->host.theta    = powf(10000000.f, -2.f / 64.f);
    try {
        check(hipGetDevice(&h->gpu));
        hipDeviceProp_t p{};
        check(hipGetDeviceProperties(&p, h->gpu));
        require(p.cooperativeLaunch && p.warpSize == 32, "M3 requires cooperative wave32 HIP");
        int occupancy = 0;
        check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, decode<false>, NT, 0));
        require(occupancy > 0, "M3 kernel has zero resident occupancy");
        hipFuncAttributes a{};
        check(hipFuncGetAttributes(&a, reinterpret_cast<const void *>(decode<false>)));
        h->resources = { occupancy * p.multiProcessorCount,
                         NT,
                         occupancy,
                         p.multiProcessorCount,
                         a.numRegs,
                         a.sharedSizeBytes,
                         a.localSizeBytes };
        check(hipMalloc(&h->device, sizeof(Device)));
        check(hipMalloc(&h->host.b, sizeof(Buffers)));
        check(hipMalloc(&h->host.scores, size_t(capacity) * 16 * sizeof(float)));
        check(hipMalloc(&h->host.attn_partial, size_t(16) * ((h->resources.blocks + 1) / 2) * 258 * sizeof(float)));
        check(hipMalloc(&h->host.arrivals, h->resources.blocks * sizeof(unsigned long long)));
        check(hipMalloc(&h->host.maxima, h->resources.blocks * sizeof(float)));
        check(hipMalloc(&h->host.indices, h->resources.blocks * sizeof(int)));
    } catch (...) {
        mk_destroy(h);
        throw;
    }
    return h;
}

namespace {
void editable(MKHandle * h, int layer) {
    require(h && !h->ready && layer >= 0 && layer < 40, "invalid/finalized M3 handle or layer");
}

void matrix_shape(Matrix & m, int cols, int rows, int experts, int type) {
    const bool ok_type = (m.type == type) || (type == 8 && experts == 1 && (m.type == 100 || m.type == 101));
    require(m.data && m.cols == cols && m.rows == rows && m.experts == experts && ok_type,
            "unsupported M3 matrix shape/type");
    const int mt    = m.type;
    size_t    bytes = size_t(cols) /
                   (mt == 0                             ? 1 :
                    (mt == 8 || mt == 100 || mt == 101) ? 32 :
                                                          256) *
                   (mt == 0   ? 4 :
                    mt == 8   ? 34 :
                    mt == 100 ? 18 :
                    mt == 101 ? 34 :
                    mt == 12  ? 144 :
                    mt == 13  ? 176 :
                                210) *
                   rows;
    if (!m.expert_stride && experts == 1) {
        m.expert_stride = bytes;
    }
    require(m.expert_stride >= bytes, "invalid M3 matrix stride");
}
}  // namespace

void mk_set_layer(MKHandle * h, int layer, bool attention) {
    editable(h, layer);
    require(attention == (layer % 4 == 3), "unsupported M3 layer mix");
    h->host.layer[layer].attention = attention;
    h->host.layer[layer].set       = true;
}

void mk_set_matrix(MKHandle * h, int layer, int role, Matrix m) {
    editable(h, layer);
    require(role >= 0 && role < MKMatrixCount, "invalid M3 matrix role");
    h->host.layer[layer].m[role] = m;
}

void mk_set_vector(MKHandle * h, int layer, int role, void * p) {
    editable(h, layer);
    require(role >= 0 && role < MKVectorCount && p, "invalid M3 vector role/pointer");
    h->host.layer[layer].v[role] = p;
}

void mk_finalize(MKHandle * h, Matrix embedding, Matrix head, const float * outputnorm) {
    require(h && !h->ready && outputnorm, "invalid/finalized M3 handle or norm");
    matrix_shape(embedding, 2048, 248320, 1, 8);
    matrix_shape(head, 2048, 248320, 1, 8);
    for (int i = 0; i < 40; ++i) {
        Layer & l = h->host.layer[i];
        require(l.set, "unset M3 layer");
        require(l.v[AttnNorm] && l.v[PostNorm], "missing M3 layer norm");
        if (l.attention) {
            matrix_shape(l.m[Q], 2048, 8192, 1, 8);
            matrix_shape(l.m[K], 2048, 512, 1, 8);
            matrix_shape(l.m[V], 2048, 512, 1, 8);
            matrix_shape(l.m[O], 4096, 2048, 1, 8);
            require(l.v[QueryNorm] && l.v[KeyNorm] && l.v[KeyCache] && l.v[ValueCache], "missing M3 attention vectors");
        } else {
            matrix_shape(l.m[Qkv], 2048, 8192, 1, 8);
            matrix_shape(l.m[GateZ], 2048, 4096, 1, 8);
            matrix_shape(l.m[Alpha], 2048, 32, 1, 0);
            matrix_shape(l.m[Beta], 2048, 32, 1, 0);
            matrix_shape(l.m[SOut], 4096, 2048, 1, 8);
            require(l.v[ConvWeight] && l.v[Dt] && l.v[Decay] && l.v[SsmNorm] && l.v[ConvHistory] && l.v[Recurrent],
                    "missing M3 GDN vectors");
        }
        matrix_shape(l.m[Router], 2048, 256, 1, 0);
        matrix_shape(l.m[SharedRouter], 2048, 1, 1, 0);
        matrix_shape(l.m[ExpertGate], 2048, 512, 256, i == 39 ? 13 : 12);
        matrix_shape(l.m[ExpertUp], 2048, 512, 256, i == 39 ? 13 : 12);
        matrix_shape(l.m[ExpertDown], 512, 2048, 256, i == 34 || i == 38 || i == 39 ? 14 : 13);
        matrix_shape(l.m[SharedGate], 2048, 512, 1, 8);
        matrix_shape(l.m[SharedUp], 2048, 512, 1, 8);
        matrix_shape(l.m[SharedDown], 512, 2048, 1, 8);
    }
    h->host.embedding  = embedding;
    h->host.head       = head;
    h->host.outputnorm = outputnorm;
    check(hipMemcpy(h->device, &h->host, sizeof(Device), hipMemcpyHostToDevice));
    h->ready = true;
}

void mk_set_kv_q8(MKHandle * h, bool enabled) {
    require(h != nullptr, "null M3 handle");
    h->host.kv_q8 = enabled;
    if (h->ready && h->device) {
        check(hipMemcpy(&h->device->kv_q8, &h->host.kv_q8, sizeof(h->host.kv_q8), hipMemcpyHostToDevice));
    }
}

void mk_step(MKHandle * h, int token, int position, float * logits, int * argmax) {
    require(h && h->ready && logits && token >= 0 && token < 248320 && position >= 0 && position < h->host.capacity,
            "invalid M3 step");
    int gpu;
    check(hipGetDevice(&gpu));
    require(gpu == h->gpu, "M3 handle belongs to another device");
    h->profile_valid     = false;
    int          segment = 0;
    void *       args[]  = { &h->device, &token, &position, &logits, &argmax, &h->ticks, &segment };
    const int    dm      = (h->host.layer[0].m[Qkv].type == 100 && h->host.head.type == 100) ? 1 :
                           (h->host.layer[0].m[Qkv].type == 100 && h->host.head.type == 8)   ? 3 :
                           (h->host.layer[0].m[Qkv].type == 101 && h->host.head.type == 101) ? 2 :
                                                                                               0;
    const void * kernel  = nullptr;
    if (h->profiling) {
        kernel = reinterpret_cast<const void *>(decode<true, false, 0>);
    } else if (dm == 1) {
        kernel = reinterpret_cast<const void *>(decode<false, false, 1>);
    } else if (dm == 2) {
        kernel = reinterpret_cast<const void *>(decode<false, false, 2>);
    } else if (dm == 3) {
        kernel = reinterpret_cast<const void *>(decode<false, false, 3>);
    } else {
        kernel = reinterpret_cast<const void *>(decode<false, false, 0>);
    }
    int blocks = h->profiling ? h->profile_resources.blocks : h->resources.blocks;
    if (!h->profiling && dm != 0) {
        int occ = 0;
        check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, NT, 0));
        blocks = std::min(blocks, occ * h->resources.compute_units);
    }
    check(hipLaunchCooperativeKernel(kernel, dim3(blocks), dim3(NT), args, 0, nullptr));
    h->profile_valid = h->profiling;
}

MKResources mk_profile_resources(MKHandle * h) {
    require(h, "null M3 handle");
    if (!h->profile_resources.blocks) {
        int occupancy = 0;
        check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, decode<true>, NT, 0));
        hipFuncAttributes a{};
        check(hipFuncGetAttributes(&a, reinterpret_cast<const void *>(decode<true>)));
        if (occupancy <= 0) {
            throw std::runtime_error("profile kernel has zero occupancy: threads=" + std::to_string(NT) +
                                     " registers=" + std::to_string(a.numRegs) +
                                     " shared_bytes=" + std::to_string(a.sharedSizeBytes) +
                                     " local_bytes=" + std::to_string(a.localSizeBytes) +
                                     " max_threads=" + std::to_string(a.maxThreadsPerBlock));
        }
        // Keep the launch geometry identical unless profiling reduces residency.
        int blocks           = std::min(h->resources.blocks, occupancy * h->resources.compute_units);
        h->profile_resources = {
            blocks, NT, occupancy, h->resources.compute_units, a.numRegs, a.sharedSizeBytes, a.localSizeBytes
        };
    }
    return h->profile_resources;
}

const char * mk_profile_phase_name(int phase) {
    static constexpr const char * names[] = {
        "quantization", "input_qkv",    "input_q",           "input_k",     "input_v", "gate_z",      "alpha",
        "beta",         "mixer_out",    "shared_gu",         "shared_down", "head",    "expert_gate", "expert_up",
        "activation",   "expert_down",  "attention",         "gdn",         "norm",    "router",      "combine",
        "other",        "attention_qk", "attention_softmax", "attention_pv"
    };
    static_assert(sizeof(names) / sizeof(names[0]) == MKWorkPhaseCount);
    if (phase == MKBarrier) {
        return "initial_barrier";
    }
    if (phase > MKBarrier && phase < MKPhaseCount) {
        // The C API exposes the barrier parent separately; names need no allocation.
        return names[phase - MKBarrier - 1];
    }
    return phase >= 0 && phase < MKWorkPhaseCount ? names[phase] : nullptr;
}

void mk_profile_enable(MKHandle * h, bool enabled) {
    require(h, "null M3 handle");
    if (enabled && !h->ticks) {
        auto r = mk_profile_resources(h);
        check(hipMalloc(&h->ticks, size_t(r.blocks) * MKProfileRows * MKPhaseCount * sizeof(unsigned long long)));
    }
    h->profiling     = enabled;
    h->profile_valid = false;
}

void mk_profile_read(MKHandle * h, unsigned long long * ticks, size_t count) {
    require(h && h->profile_valid && ticks, "no profiled M3 step available");
    size_t needed = size_t(h->profile_resources.blocks) * MKProfileRows * MKPhaseCount;
    require(count == needed, "incorrect M3 profile tick count");
    check(hipMemcpy(ticks, h->ticks, needed * sizeof(unsigned long long), hipMemcpyDeviceToHost));
}

float mk_step_timed(MKHandle * h, int token, int position, float * logits, int * argmax) {
    hipEvent_t start = nullptr, stop = nullptr;
    try {
        check(hipEventCreate(&start));
        check(hipEventCreate(&stop));
        check(hipEventRecord(start, nullptr));
        mk_step(h, token, position, logits, argmax);
        check(hipEventRecord(stop, nullptr));
        check(hipEventSynchronize(stop));
        float ms;
        check(hipEventElapsedTime(&ms, start, stop));
        check(hipEventDestroy(start));
        start = nullptr;
        check(hipEventDestroy(stop));
        return ms;
    } catch (...) {
        if (start) {
            (void) hipEventDestroy(start);
        }
        if (stop) {
            (void) hipEventDestroy(stop);
        }
        throw;
    }
}

void mk_copy_hidden(MKHandle * h, float * output) {
    require(h && h->ready && output, "invalid M3 hidden-state copy");
    check(hipSetDevice(h->gpu));
    check(hipMemcpyAsync(output, h->host.b->norm, 2048 * sizeof(float), hipMemcpyDeviceToDevice, nullptr));
}

MKResources mk_resources(const MKHandle * h) {
    require(h, "null M3 handle");
    return h->resources;
}

void mk_destroy(MKHandle * h) {
    if (!h) {
        return;
    }
    (void) hipFree(h->host.indices);
    (void) hipFree(h->ticks);
    (void) hipFree(h->host.maxima);
    (void) hipFree(h->host.arrivals);
    (void) hipFree(h->host.attn_partial);
    (void) hipFree(h->host.scores);
    (void) hipFree(h->host.b);
    (void) hipFree(h->device);
    delete h;
}
}  // namespace gungnir
