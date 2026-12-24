#include "ple_cache.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace gungnir::qwen4;

namespace {

constexpr int kHeadDim = 128;

void check_hip(hipError_t e, const char * what) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
    }
}

void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error("ple_cache_test FAILED: " + msg);
    }
}

uint16_t f32_to_bf16_host(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Deterministic synthetic 72-byte IQ4_NL row uniquely keyed by row_id.
void make_iq4nl_row(uint32_t row_id, uint8_t out[kPleRowBytes]) {
    uint32_t s    = row_id * 2654435761u + 0x9E3779B9u;
    auto     next = [&]() -> uint32_t {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    };
    for (int b = 0; b < kHeadDim / 32; ++b) {
        uint8_t *      p     = out + b * 18;
        const float    scale = (0.005f + 0.02f * float(next() & 0xFFu) / 255.0f) * ((next() & 1u) ? 1.0f : -1.0f);
        const __half   dh    = __float2half_rn(scale);
        const uint16_t hb    = __half_as_ushort(dh);
        p[0]                 = uint8_t(hb & 0xFFu);
        p[1]                 = uint8_t(hb >> 8);
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = uint8_t(next() & 0x0Fu);
            const uint8_t hi = uint8_t(next() & 0x0Fu);
            p[2 + j]         = uint8_t(lo | (hi << 4));
        }
    }
}

void dequant_iq4nl_row_ref(const uint8_t row[kPleRowBytes], float out_f32[kHeadDim], uint16_t out_bf16[kHeadDim]) {
    dequant_iq4nl_row_host(row, out_f32, kHeadDim);
    for (int i = 0; i < kHeadDim; ++i) {
        out_bf16[i] = f32_to_bf16_host(out_f32[i]);
    }
}

template <uint32_t Sets> struct TestCache {
    uint32_t   max_rows     = 0;
    uint32_t   epoch        = 0;
    uint64_t * d_tags       = nullptr;
    uint8_t *  d_payload    = nullptr;
    uint8_t *  d_miss_pay   = nullptr;
    uint32_t * d_row_ids    = nullptr;
    uint32_t * d_slot_map   = nullptr;
    uint32_t * d_miss_keys  = nullptr;
    uint32_t * d_miss_slots = nullptr;
    uint32_t * d_miss_count = nullptr;
    float *    d_out_f32    = nullptr;
    uint16_t * d_out_bf16   = nullptr;

    explicit TestCache(uint32_t cap_rows) : max_rows(cap_rows) {
        const size_t slots = size_t(Sets) * kPleCacheWays;
        check_hip(hipMalloc(&d_tags, slots * sizeof(uint64_t)), "tags");
        check_hip(hipMemset(d_tags, 0, slots * sizeof(uint64_t)), "zero tags");
        check_hip(hipMalloc(&d_payload, slots * kPleRowBytes), "payload");
        check_hip(hipMalloc(&d_miss_pay, size_t(max_rows) * kPleRowBytes), "miss_pay");
        check_hip(hipMalloc(&d_row_ids, size_t(max_rows) * sizeof(uint32_t)), "row_ids");
        check_hip(hipMalloc(&d_slot_map, size_t(max_rows) * sizeof(uint32_t)), "slot_map");
        check_hip(hipMalloc(&d_miss_keys, size_t(max_rows) * sizeof(uint32_t)), "miss_keys");
        check_hip(hipMalloc(&d_miss_slots, size_t(max_rows) * sizeof(uint32_t)), "miss_slots");
        check_hip(hipMalloc(&d_miss_count, sizeof(uint32_t)), "miss_count");
        check_hip(hipMalloc(&d_out_f32, size_t(max_rows) * kHeadDim * sizeof(float)), "out_f32");
        check_hip(hipMalloc(&d_out_bf16, size_t(max_rows) * kHeadDim * sizeof(uint16_t)), "out_bf16");
    }

    ~TestCache() {
        (void) hipFree(d_tags);
        (void) hipFree(d_payload);
        (void) hipFree(d_miss_pay);
        (void) hipFree(d_row_ids);
        (void) hipFree(d_slot_map);
        (void) hipFree(d_miss_keys);
        (void) hipFree(d_miss_slots);
        (void) hipFree(d_miss_count);
        (void) hipFree(d_out_f32);
        (void) hipFree(d_out_bf16);
    }

    struct StepResult {
        uint32_t              miss_count  = 0;
        uint32_t              spill_count = 0;
        std::vector<uint32_t> miss_keys;
        std::vector<uint32_t> miss_slots;
        std::vector<uint32_t> slot_map;
    };

    StepResult run_batch(const std::vector<uint32_t> & rows, bool publish_and_verify = true) {
        const uint32_t n = static_cast<uint32_t>(rows.size());
        require(n <= max_rows, "batch exceeds max_rows");
        const uint32_t ep = ++epoch;

        check_hip(hipMemset(d_miss_count, 0, sizeof(uint32_t)), "zero miss_count");
        check_hip(hipMemcpy(d_row_ids, rows.data(), size_t(n) * sizeof(uint32_t), hipMemcpyHostToDevice),
                  "row_ids h2d");
        ple_cache_plan_kernel<Sets>
            <<<(n + 255u) / 256u, 256>>>(d_row_ids, d_tags, d_slot_map, d_miss_keys, d_miss_slots, d_miss_count, n, ep);
        check_hip(hipGetLastError(), "plan launch");
        check_hip(hipDeviceSynchronize(), "plan sync");

        StepResult res{};
        check_hip(hipMemcpy(&res.miss_count, d_miss_count, sizeof(uint32_t), hipMemcpyDeviceToHost), "miss_count d2h");
        res.miss_keys.resize(res.miss_count);
        res.miss_slots.resize(res.miss_count);
        res.slot_map.resize(n);
        if (res.miss_count > 0) {
            check_hip(hipMemcpy(res.miss_keys.data(), d_miss_keys, size_t(res.miss_count) * sizeof(uint32_t),
                                hipMemcpyDeviceToHost),
                      "miss_keys d2h");
            check_hip(hipMemcpy(res.miss_slots.data(), d_miss_slots, size_t(res.miss_count) * sizeof(uint32_t),
                                hipMemcpyDeviceToHost),
                      "miss_slots d2h");
        }
        check_hip(hipMemcpy(res.slot_map.data(), d_slot_map, size_t(n) * sizeof(uint32_t), hipMemcpyDeviceToHost),
                  "slot_map d2h");

        // Verify that no two non-spill miss entries claim the same key or slot.
        std::unordered_set<uint32_t> seen_cached_keys;
        std::unordered_set<uint32_t> seen_cached_slots;
        for (uint32_t m = 0; m < res.miss_count; ++m) {
            if ((res.miss_slots[m] & kPleSpillBit) != 0u) {
                ++res.spill_count;
            } else {
                require(seen_cached_keys.insert(res.miss_keys[m]).second,
                        "duplicate cached miss key " + std::to_string(res.miss_keys[m]));
                require(seen_cached_slots.insert(res.miss_slots[m]).second,
                        "duplicate cached miss slot " + std::to_string(res.miss_slots[m]));
            }
        }

        if (!publish_and_verify) {
            return res;
        }

        if (res.miss_count > 0) {
            std::vector<uint8_t> h_miss(size_t(res.miss_count) * kPleRowBytes);
            for (uint32_t m = 0; m < res.miss_count; ++m) {
                make_iq4nl_row(res.miss_keys[m], h_miss.data() + size_t(m) * kPleRowBytes);
            }
            check_hip(hipMemcpy(d_miss_pay, h_miss.data(), h_miss.size(), hipMemcpyHostToDevice), "miss_pay h2d");
            ple_cache_publish_kernel<<<(res.miss_count + 3u) / 4u, 128>>>(d_miss_pay, d_miss_keys, d_miss_slots, d_tags,
                                                                          d_payload, res.miss_count, ep);
            check_hip(hipGetLastError(), "publish launch");
        }

        ple_cache_dequant_kernel<<<n, 32>>>(d_slot_map, d_payload, d_miss_pay, d_out_f32, d_out_bf16, kHeadDim, int(n));
        check_hip(hipGetLastError(), "dequant launch");
        check_hip(hipDeviceSynchronize(), "dequant sync");

        std::vector<float>    got_f32(size_t(n) * kHeadDim);
        std::vector<uint16_t> got_bf16(size_t(n) * kHeadDim);
        check_hip(hipMemcpy(got_f32.data(), d_out_f32, got_f32.size() * sizeof(float), hipMemcpyDeviceToHost),
                  "out_f32 d2h");
        check_hip(hipMemcpy(got_bf16.data(), d_out_bf16, got_bf16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost),
                  "out_bf16 d2h");

        uint8_t  raw[kPleRowBytes];
        float    ref_f32[kHeadDim];
        uint16_t ref_bf16[kHeadDim];
        for (uint32_t i = 0; i < n; ++i) {
            make_iq4nl_row(rows[i], raw);
            dequant_iq4nl_row_ref(raw, ref_f32, ref_bf16);
            for (int d = 0; d < kHeadDim; ++d) {
                const float    g  = got_f32[size_t(i) * kHeadDim + d];
                const uint16_t gb = got_bf16[size_t(i) * kHeadDim + d];
                require(std::isfinite(g), "non-finite f32 output");
                require(g == ref_f32[d], "f32 mismatch at row " + std::to_string(i));
                require(gb == ref_bf16[d], "bf16 mismatch at row " + std::to_string(i));
            }
        }
        return res;
    }
};

// Collect `count` distinct row IDs that all hash to the exact same set.
template <uint32_t Sets> std::vector<uint32_t> find_colliding_keys(uint32_t target_set, uint32_t count) {
    std::vector<uint32_t> keys;
    keys.reserve(count);
    for (uint32_t k = 0; keys.size() < count; ++k) {
        if (ple_cache_set<Sets>(k) == target_set) {
            keys.push_back(k);
        }
    }
    return keys;
}

void test_hits_misses_dedup_lru_spill_recovery() {
    TestCache<kPleCacheSets> cache(2048);

    // 1. Cold misses + in-cohort duplicates: 8 unique keys repeated 4x = 32 lookups -> exactly 8 misses.
    const auto            coll = find_colliding_keys<kPleCacheSets>(42u, 14u);
    std::vector<uint32_t> batch1;
    for (int rep = 0; rep < 4; ++rep) {
        for (int i = 0; i < 8; ++i) {
            batch1.push_back(coll[i]);
        }
    }
    auto r1 = cache.run_batch(batch1);
    require(r1.miss_count == 8u && r1.spill_count == 0u, "expected 8 unique misses and 0 spills, got " +
                                                             std::to_string(r1.miss_count) + "/" +
                                                             std::to_string(r1.spill_count));

    // 2. Warm hits on all 8 keys in reversed order -> 0 misses!
    std::vector<uint32_t> batch2(coll.begin(), coll.begin() + 8);
    std::reverse(batch2.begin(), batch2.end());
    auto r2 = cache.run_batch(batch2);
    require(r2.miss_count == 0u, "expected 0 misses on warm hit, got " + std::to_string(r2.miss_count));

    // 3. LRU eviction across epochs:
    // Refresh keys 1..7 in epoch 3 (leaving key 0 at epoch 2 = oldest).
    std::vector<uint32_t> batch3(coll.begin() + 1, coll.begin() + 8);
    auto                  r3 = cache.run_batch(batch3);
    require(r3.miss_count == 0u, "expected 0 misses on partial hit refresh");

    // Now insert key 8 in epoch 4: must evict key 0 (oldest epoch), NOT keys 1..7!
    auto r4 = cache.run_batch({ coll[8] });
    require(r4.miss_count == 1u && r4.spill_count == 0u, "expected 1 miss for 9th colliding key");

    // Verify keys 1..8 all hit (0 misses)!
    std::vector<uint32_t> batch5(coll.begin() + 1, coll.begin() + 9);
    auto                  r5 = cache.run_batch(batch5);
    require(r5.miss_count == 0u,
            "expected LRU to keep keys 1..8 resident, got misses=" + std::to_string(r5.miss_count));

    // Verify key 0 was indeed the evicted victim (1 miss).
    auto r6 = cache.run_batch({ coll[0] });
    require(r6.miss_count == 1u && r6.spill_count == 0u, "expected evicted key 0 to miss");

    // 4. Same-cohort >8-way collision spill: 12 distinct keys in set 42 in ONE cohort!
    // 8 stay/enter cache; 4 spill cleanly without evicting any live cohort slot.
    std::vector<uint32_t> batch7(coll.begin(), coll.begin() + 12);
    auto                  r7 = cache.run_batch(batch7);
    require(r7.spill_count == 4u,
            "expected 4 spills for 12-way same-set cohort, got " + std::to_string(r7.spill_count));

    // 5. Stale pending tag recovery (simulated cancellation/abort after plan without publish):
    // Use fresh set 99: plan 4 keys WITHOUT publish -> tags remain pending at epoch E.
    const auto coll99 = find_colliding_keys<kPleCacheSets>(99u, 6u);
    auto r_aborted    = cache.run_batch({ coll99[0], coll99[1], coll99[2], coll99[3] }, /*publish_and_verify=*/false);
    require(r_aborted.miss_count == 4u, "expected 4 misses in aborted cohort");

    // Next epoch asks for the SAME 4 keys + 2 more: stale pending slots MUST NOT hit; all 6 must miss & publish!
    auto r_recovered = cache.run_batch(coll99, /*publish_and_verify=*/true);
    require(r_recovered.miss_count == 6u && r_recovered.spill_count == 0u,
            "stale pending slots must be treated as misses and reclaimed cleanly, got " +
                std::to_string(r_recovered.miss_count) + "/" + std::to_string(r_recovered.spill_count));

    // Repeat those 6 keys -> now all 6 hit cleanly!
    auto r_after = cache.run_batch(coll99, /*publish_and_verify=*/true);
    require(r_after.miss_count == 0u, "recovered keys must hit on subsequent epoch");

    std::printf("PASS: hits_misses_dedup_lru_spill_recovery (80 MiB 131072x8 geometry)\n");
}

void test_high_contention_stress() {
    // 1 set x 8 ways hammered by 2,048 concurrent GPU threads across 8 epochs
    // with heavy duplicates, collisions, evictions, and >8-way spills.
    TestCache<1u> tiny(2048);
    uint32_t      rng  = 0x12345678u;
    auto          next = [&]() -> uint32_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    for (int ep = 0; ep < 8; ++ep) {
        std::vector<uint32_t> rows(2048);
        for (size_t i = 0; i < rows.size(); ++i) {
            // 12 distinct keys per epoch -> 8 cached + 4 spilled, each repeated ~170x concurrently!
            rows[i] = uint32_t(ep * 4) + (next() % 12u);
        }
        auto r = tiny.run_batch(rows, true);
        require(r.miss_count >= 4u, "expected misses in high-contention stress");
    }

    // Also test 4 sets x 8 ways with 2,048 threads and 48 keys per epoch.
    TestCache<4u> small(2048);
    for (int ep = 0; ep < 6; ++ep) {
        std::vector<uint32_t> rows(2048);
        for (size_t i = 0; i < rows.size(); ++i) {
            rows[i] = uint32_t(ep * 10) + (next() % 48u);
        }
        (void) small.run_batch(rows, true);
    }
    std::printf("PASS: high_contention_stress (1-set and 4-set x 2048 threads)\n");
}

void test_production_scale_workload() {
    // Realistic 80 MiB (131,072 x 8) workload: 4,096 rows cold, repeat (0 misses),
    // then 4,096 mixed rows (50% hit, 50% new).
    TestCache<kPleCacheSets> cache(4096);
    std::vector<uint32_t>    batch_a(4096);
    for (uint32_t i = 0; i < 4096; ++i) {
        batch_a[i] = (i < 1024) ? (i * 97u) : ((i % 1024u) * 97u + (i / 1024u) * 1000003u);
    }
    auto ra1 = cache.run_batch(batch_a, true);
    require(ra1.miss_count > 0u && ra1.miss_count <= 4096u, "unexpected cold miss count");

    auto ra2 = cache.run_batch(batch_a, true);
    require(ra2.miss_count == 0u,
            "expected 0 misses on full repeat of 4096 rows, got " + std::to_string(ra2.miss_count));

    std::vector<uint32_t> batch_b(4096);
    for (uint32_t i = 0; i < 4096; ++i) {
        batch_b[i] = (i & 1u) ? batch_a[i] : (50000000u + i * 31u);
    }
    auto rb = cache.run_batch(batch_b, true);
    require(rb.miss_count == 2048u,
            "expected exactly 2048 misses on 50/50 batch, got " + std::to_string(rb.miss_count));
    std::printf("PASS: production_scale_workload (cold=%u repeat=%u mixed=%u)\n", ra1.miss_count, ra2.miss_count,
                rb.miss_count);
}

}  // namespace

int main() {
    try {
        test_hits_misses_dedup_lru_spill_recovery();
        test_high_contention_stress();
        test_production_scale_workload();
        std::printf("ALL PLE CACHE TESTS PASSED\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
