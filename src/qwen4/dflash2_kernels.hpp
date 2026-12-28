#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace gungnir::qwen4::df2 {

template <class T> __global__ void tap(const T * mixed, float * features, int slot) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    float     v;
    if constexpr (sizeof(T) == 2) {
        v = __uint_as_float(unsigned(mixed[i]) << 16);
    } else {
        v = mixed[i];
    }
    features[(i / 2048) * 10240 + slot * 2048 + i % 2048] = v;
}

template <bool Max = false> __device__ float reduce(float x) {
    for (int i = 16; i; i >>= 1) {
        const float y = __shfl_xor(x, i);
        x             = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

template <bool Max = false> __device__ float block_reduce(float x) {
    __shared__ float partial[8];
    const int        t = threadIdx.x;
    x                  = reduce<Max>(x);
    if (!(t & 31)) {
        partial[t / 32] = x;
    }
    __syncthreads();
    x = reduce<Max>(t % 32 < 8 ? partial[t % 32] : (Max ? -INFINITY : 0.f));
    __syncthreads();
    return x;
}

__global__ void norm(const float * x, const float * scale, float * out) {
    const int base = blockIdx.x * 2048;
    float     ss   = 0;
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const float a = x[base + i];
        ss += a * a;
    }
    const float r = rsqrtf(block_reduce(ss) / 2048 + 1.e-6f);
    for (int i = threadIdx.x; i < 2048; i += 256) {
        out[base + i] = x[base + i] * r * scale[i];
    }
}

// One projected kernel per group of 16 channels, shared by the input and
// output branches. History starts afresh at each block's anchor.
template <bool Residual> __global__ void conv(const float * x, const float * dyn, const float * base, float * out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int c = i % 2048;
    const int g = (i / 2048) * 512 + Residual * 256 + c / 16;
    base += Residual * 4096 + c;
    float v = (base[0] + dyn[g]) * x[i];
    if (i >= 2048) {
        v += (base[2048] + dyn[g + 128]) * x[i - 2048];
    }
    if constexpr (Residual) {
        v += out[i];
    }
    out[i] = v;
}

// One wave per head. The two halves are paired in NeoX order.
__global__ void rotate(float * x, const float * w, int heads, int pos) {
    const int lane = threadIdx.x;
    x += blockIdx.x * 128;
    float a[4], ss = 0;
    for (int i = 0; i < 4; ++i) {
        a[i] = x[lane + 32 * i];
        ss += a[i] * a[i];
    }
    const float inv = rsqrtf(reduce(ss) / 128 + 1.e-6f);
    for (int i = 0; i < 2; ++i) {
        const int d = lane + 32 * i;
        float     s, c;
        sincosf(float(pos + int(blockIdx.x) / heads) * expf(-0.25184524455f * d), &s, &c);
        const float u = a[i] * inv * w[d], v = a[i + 2] * inv * w[d + 64];
        x[d]      = u * c - v * s;
        x[d + 64] = v * c + u * s;
    }
}

__global__ void store(const float * k, const float * v, __half * ring, int pos) {
    const int i   = blockIdx.x * 256 + threadIdx.x;
    const int j   = ((pos + blockIdx.x) % 2048) * 512 + threadIdx.x;
    ring[j]       = __float2half(k[i]);
    ring[j + 256] = __float2half(v[i]);
}

// Draft KV lives only for this proposal. Committed target features are the
// sole writers of the persistent ring, including after partial acceptance.
template <bool GroupKeys = true>
__global__ void attention(const float *  q,
                          const float *  k,
                          const float *  v,
                          const __half * ring,
                          float *        out,
                          int            pos) {
    __shared__ float scores[2048];
    const int        h = blockIdx.x, row = h / 16, kv = (h % 16) / 8 * 128, t = threadIdx.x, lane = t % 32;
    const int        end = pos + row + 1, start = max(0, end - 2048);
    float            mx = -INFINITY;
    int              p  = start + t / 32;
    if constexpr (GroupKeys) {
        // Each wave owns every eighth position. Issue four independent
        // FP16 key reads per channel before reducing any of the dots.
        for (; p + 24 < pos; p += 32) {
            float dots[4]{};
#pragma unroll
            for (int d = lane; d < 128; d += 32) {
                const float query = q[h * 128 + d];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dots[i] += __half2float(ring[((p + 8 * i) % 2048) * 512 + kv + d]) * query;
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float dot = reduce(dots[i]) * 0.08838834765f;
                if (!lane) {
                    scores[p + 8 * i - start] = dot;
                }
                mx = fmaxf(mx, dot);
            }
        }
    }
    for (; p < end; p += 8) {
        float dot = 0;
        for (int d = lane; d < 128; d += 32) {
            const float key = p < pos ? __half2float(ring[(p % 2048) * 512 + kv + d]) : k[(p - pos) * 256 + kv + d];
            dot += key * q[h * 128 + d];
        }
        dot = reduce(dot) * 0.08838834765f;
        if (!lane) {
            scores[p - start] = dot;
        }
        mx = fmaxf(mx, dot);
    }
    mx        = block_reduce<true>(mx);
    float sum = 0;
    for (int j = t; j < end - start; j += 256) {
        scores[j] = expf(scores[j] - mx);
        sum += scores[j];
    }
    sum = block_reduce(sum);
    if (t < 128) {
        float acc = 0;
        // Fetch independent historical values together, keeping the
        // original serial FP32 accumulation and the local FP32 tail.
        p         = start;
        for (; p + 16 <= pos; p += 16) {
            float values[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                values[i] = __half2float(ring[((p + i) % 2048) * 512 + 256 + kv + t]);
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc += scores[p - start + i] * values[i];
            }
        }
        for (; p < end; ++p) {
            const float val =
                p < pos ? __half2float(ring[(p % 2048) * 512 + 256 + kv + t]) : v[(p - pos) * 256 + kv + t];
            acc += scores[p - start] * val;
        }
        out[h * 128 + t] = acc / sum;
    }
}

// Each partition retains sixteen candidates. Reusing the same reduction on
// the union yields an exact top-16 with deterministic token-ID tie breaks.
template <bool Final>
__global__ void top16(const float * logits, int vocab, int * partial, int * ids, int prefix = 0, int tail = 0) {
    const int t = threadIdx.x, row = blockIdx.y;
    logits += row * vocab;
    partial += row * 128 * 16;
    if (!Final && int(blockIdx.x) * 2048 >= prefix && int(blockIdx.x) * 2048 < tail) {
        if (t < 16) {
            partial[blockIdx.x * 16 + t] = vocab;
        }
        return;
    }
    int   local[8];
    float scores[8];
    for (int i = 0; i < 8; ++i) {
        const int idx = i * 256 + t;
        local[i]      = Final ? partial[idx] : int(blockIdx.x) * 2048 + idx;
        scores[i]     = local[i] < vocab ? logits[local[i]] : -INFINITY;
    }
    for (int j = 0; j < 16; ++j) {
        float best = -INFINITY;
        for (int i = 0; i < 8; ++i) {
            const int id = local[i];
            if (id < vocab) {
                best = fmaxf(best, scores[i]);
            }
        }
        const float peak   = block_reduce<true>(best);
        int         winner = vocab;
        for (int i = 0; i < 8; ++i) {
            const int id = local[i];
            if (id < vocab && scores[i] == peak) {
                winner = min(winner, id);
            }
        }
        winner = -int(block_reduce<true>(-float(winner)));
        if (!t) {
            (Final ? ids + row * 16 : partial + blockIdx.x * 16)[j] = winner;
        }
        for (int & id : local) {
            if (id == winner) {
                id = vocab;
            }
        }
    }
}

// Each mask contributes 128 partitions of 16 IDs to one shared Q6_K
// gather. Empty partitions use the vocabulary size as a sentinel. Map
// those to a valid weight row for the gather only, never for the merge.
inline constexpr int kMaskCandidates = 128 * 16;
inline constexpr int kGatherRows     = 7 * kMaskCandidates;

__global__ void gather_ids(const int * partial, int * rows, int vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    rows[i]     = partial[i] < vocab ? partial[i] : 0;
}

__global__ void restore_scores(const int * partial, const float * scores, float * logits, int vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = i / kMaskCandidates;
    if (partial[i] < vocab) {
        logits[r * vocab + partial[i]] = scores[r * kGatherRows + i];
    }
}

__device__ float entry(const int8_t * table, int id, int d) {
    const int8_t * p = table + id * 272 + (d / 32) * 34;
    return __half2float(*reinterpret_cast<const __half *>(p)) * p[2 + d % 32];
}

__global__ void select(const float *  logits,
                       const int *    ids,
                       const float *  hidden,
                       const int8_t * pred,
                       const int8_t * succ,
                       int *          tokens,
                       int            vocab,
                       float *        confidence   = nullptr,
                       const float *  first_scores = nullptr) {
    const int t    = threadIdx.x;
    int       prev = tokens[0];
    for (int r = 0; r < 7; ++r) {
        const int id  = ids[r * 16 + t / 16];
        float     val = 0;
        if (id < vocab) {
            for (int d = t % 16; d < 256; d += 16) {
                val += entry(pred, prev, d) * hidden[r * 256 + d] * entry(succ, id, d);
            }
        }
        for (int i = 8; i; i >>= 1) {
            val += __shfl_xor(val, i, 16);
        }
        float score = -INFINITY;
        if (t % 16 == 0 && id < vocab) {
            score = logits[r * vocab + id] + val;
            if (r == 0 && first_scores) {
                score = 0.5f * (score + first_scores[t / 16]);
            }
        }
        const float best = block_reduce<true>(score);
        prev             = -int(block_reduce<true>(score == best ? -float(id) : -float(vocab)));
        if (prev >= vocab || !isfinite(best)) {
            prev = 0;
        }
        if (confidence) {
            // Only the 16 group leaders carry a finite candidate score.
            const float mass = block_reduce(expf(score - best));
            if (!t) {
                confidence[r] = isfinite(best) && mass >= 1.f ? 1.f / mass : 0.f;
            }
        }
        if (!t) {
            tokens[r + 1] = prev;
        }
    }
}

}  // namespace gungnir::qwen4::df2
