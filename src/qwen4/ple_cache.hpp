#pragma once

#include "qwen4_kernels.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gungnir::qwen4 {

// Always-on 80 MiB GPU-resident 8-way set-associative PLE cache:
// 131,072 sets x 8 ways = 1,048,576 slots
//   - Tag directory: 1,048,576 x 8 B  =  8.00 MiB (64-bit device-atomic tags)
//   - Payload store: 1,048,576 x 72 B = 72.00 MiB (128-dim IQ4_NL rows)
//
// 64-bit tag layout:
//   bits [0..30] : row_id + 1 (0 = empty; covers >2.14B rows vs 160M PLE table)
//   bit  [31]    : pending (1 = reserved in current epoch, payload not yet published)
//   bits [32..63]: epoch (monotonically increasing 32-bit cohort generation)
constexpr uint32_t kPleCacheSets     = 131072u;
constexpr uint32_t kPleCacheWays     = 8u;
constexpr uint32_t kPleCacheSlots    = kPleCacheSets * kPleCacheWays;
constexpr uint32_t kPleRowBytes      = 72u;
constexpr uint32_t kPleSpillBit      = 0x80000000u;
constexpr uint64_t kPleTagPendingBit = uint64_t(1) << 31;
constexpr uint64_t kPleTagKeyMask    = (uint64_t(1) << 31) - 1u;

template <uint32_t Sets = kPleCacheSets> __host__ __device__ inline uint32_t ple_cache_set(uint32_t row_id) {
    static_assert((Sets & (Sets - 1u)) == 0u && Sets > 0u, "Sets must be a power of two");
    uint32_t x = row_id;
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x & (Sets - 1u);
}

__host__ __device__ inline uint64_t ple_make_tag(uint32_t epoch, bool pending, uint32_t row_id) {
    return (uint64_t(epoch) << 32) | (pending ? kPleTagPendingBit : 0ull) | uint64_t(row_id + 1u);
}

__host__ __device__ inline uint32_t ple_tag_epoch(uint64_t tag) {
    return uint32_t(tag >> 32);
}

__host__ __device__ inline bool ple_tag_pending(uint64_t tag) {
    return (tag & kPleTagPendingBit) != 0ull;
}

__host__ __device__ inline uint32_t ple_tag_key_plus1(uint64_t tag) {
    return uint32_t(tag & kPleTagKeyMask);
}

// Wait-free GPU cohort cache planner:
// - Deduplicates repeated row_ids within a single batch/chunk so each cold row
//   is issued to host pread at most once (barring >8-way same-set spill).
// - Pins resident hits to cur_epoch so they cannot be evicted within the cohort.
// - Evicts strictly oldest (eff_ep, way) slot with ep != cur_epoch (LRU).
// - Treats unpublished stale pending slots (pend && ep != cur_epoch) from an
//   aborted/cancelled cohort as empty (eff_ep = 0) and never returns them as hits.
// - Spills 9th+ distinct key colliding in the same set during cur_epoch to
//   transient miss_payload via kPleSpillBit without evicting live cohort slots.
template <uint32_t Sets = kPleCacheSets>
__global__ __launch_bounds__(256) void ple_cache_plan_kernel(const uint32_t * __restrict__ row_ids,
                                                             uint64_t * __restrict__ tags,
                                                             uint32_t * __restrict__ slot_map,
                                                             uint32_t * __restrict__ miss_keys,
                                                             uint32_t * __restrict__ miss_slots,
                                                             uint32_t * __restrict__ miss_count,
                                                             uint32_t n_rows,
                                                             uint32_t cur_epoch) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) {
        return;
    }
    const uint32_t row_id    = row_ids[i];
    const uint32_t key_plus1 = row_id + 1u;
    const uint32_t set       = ple_cache_set<Sets>(row_id);
    const uint32_t base      = set * kPleCacheWays;

    for (;;) {
        uint64_t cur[kPleCacheWays];
        int      hit_way    = -1;
        int      victim_way = -1;
        uint32_t victim_ep  = 0xFFFFFFFFu;

#pragma unroll
        for (int w = 0; w < int(kPleCacheWays); ++w) {
            const uint64_t t    = __hip_atomic_load(tags + base + w, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            cur[w]              = t;
            const uint32_t ep   = ple_tag_epoch(t);
            const bool     pend = ple_tag_pending(t);
            const uint32_t kp1  = ple_tag_key_plus1(t);

            if (kp1 == key_plus1 && (!pend || ep == cur_epoch)) {
                hit_way = w;
                break;
            }
            if (ep != cur_epoch) {
                const uint32_t eff_ep = (kp1 == 0u || pend) ? 0u : ep;
                if (victim_way < 0 || eff_ep < victim_ep) {
                    victim_way = w;
                    victim_ep  = eff_ep;
                }
            }
        }

        if (hit_way >= 0) {
            const uint64_t t = cur[hit_way];
            if (ple_tag_epoch(t) == cur_epoch) {
                slot_map[i] = base + uint32_t(hit_way);
                return;
            }
            const uint64_t refreshed = ple_make_tag(cur_epoch, false, row_id);
            uint64_t       expected  = t;
            if (__hip_atomic_compare_exchange_strong(tags + base + hit_way, &expected, refreshed, __ATOMIC_ACQ_REL,
                                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) {
                slot_map[i] = base + uint32_t(hit_way);
                return;
            }
            if (ple_tag_key_plus1(expected) == key_plus1 && ple_tag_epoch(expected) == cur_epoch) {
                slot_map[i] = base + uint32_t(hit_way);
                return;
            }
            continue;
        }

        if (victim_way < 0) {
            const uint32_t m = atomicAdd(miss_count, 1u);
            miss_keys[m]     = row_id;
            miss_slots[m]    = kPleSpillBit | m;
            slot_map[i]      = kPleSpillBit | m;
            return;
        }

        const uint64_t desired  = ple_make_tag(cur_epoch, true, row_id);
        uint64_t       expected = cur[victim_way];
        if (__hip_atomic_compare_exchange_strong(tags + base + victim_way, &expected, desired, __ATOMIC_ACQ_REL,
                                                 __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) {
            const uint32_t slot = base + uint32_t(victim_way);
            const uint32_t m    = atomicAdd(miss_count, 1u);
            miss_keys[m]        = row_id;
            miss_slots[m]       = slot;
            slot_map[i]         = slot;
            return;
        }
    }
}

// Scatter uploaded 72-byte IQ4_NL miss payloads into cache_payload and clear
// pending bits on published slots. Grid: (miss_count + 3) / 4, Block: 128.
__global__ __launch_bounds__(128) void ple_cache_publish_kernel(const uint8_t * __restrict__ miss_payload,
                                                                const uint32_t * __restrict__ miss_keys,
                                                                const uint32_t * __restrict__ miss_slots,
                                                                uint64_t * __restrict__ tags,
                                                                uint8_t * __restrict__ cache_payload,
                                                                uint32_t miss_count,
                                                                uint32_t cur_epoch) {
    const uint32_t m    = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (m >= miss_count) {
        return;
    }
    const uint32_t slot = miss_slots[m];
    if ((slot & kPleSpillBit) != 0u) {
        return;
    }
    const auto * src = reinterpret_cast<const uint32_t *>(miss_payload + size_t(m) * kPleRowBytes);
    auto *       dst = reinterpret_cast<uint32_t *>(cache_payload + size_t(slot) * kPleRowBytes);
    if (lane < kPleRowBytes / sizeof(uint32_t)) {
        dst[lane] = src[lane];
    }
    if (lane == 0u) {
        __hip_atomic_store(tags + slot, ple_make_tag(cur_epoch, false, miss_keys[m]), __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_AGENT);
    }
}

// Dequantize [n_rows, head_dim] IQ4_NL PLE rows directly from GPU cache slots
// (or miss_payload for >8-way spills) into optional F32 and/or BF16 outputs.
// Exact bit-for-bit match with qwen4_ple_dequant_iq4nl_kernel.
// Grid: n_rows, Block: 32 (1 wave per row).
__global__ __launch_bounds__(32) void ple_cache_dequant_kernel(const uint32_t * __restrict__ slot_map,
                                                               const uint8_t * __restrict__ cache_payload,
                                                               const uint8_t * __restrict__ miss_payload,
                                                               float * __restrict__ out_f32,
                                                               uint16_t * __restrict__ out_bf16,
                                                               int head_dim,
                                                               int n_rows) {
    const int row = int(blockIdx.x);
    if (row >= n_rows) {
        return;
    }
    const uint32_t  entry = slot_map[row];
    const uint8_t * src   = ((entry & kPleSpillBit) == 0u) ?
                                (cache_payload + size_t(entry) * kPleRowBytes) :
                                (miss_payload + size_t(entry & ~kPleSpillBit) * kPleRowBytes);
    const int       lane  = int(threadIdx.x);
    const int       nblks = head_dim >> 5;
    float *         dst_f = out_f32 ? (out_f32 + size_t(row) * head_dim) : nullptr;
    uint16_t *      dst_b = out_bf16 ? (out_bf16 + size_t(row) * head_dim) : nullptr;
    for (int b = 0; b < nblks; ++b) {
        const uint8_t * p   = src + size_t(b) * 18;
        const float     d   = q4_half_at(p);
        const uint8_t   q   = p[2 + (lane & 15)];
        const int       q4  = (lane < 16) ? int(q & 0x0Fu) : int(q >> 4);
        const float     v   = d * float(kIQ4NLDev[q4]);
        const int       idx = b * 32 + lane;
        if (dst_f) {
            dst_f[idx] = v;
        }
        if (dst_b) {
            dst_b[idx] = prefill_fast::f32_to_bf16_rne(v);
        }
    }
}

}  // namespace gungnir::qwen4
