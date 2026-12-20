// Synthetic native-compressed weights only; no model file or service required.
// White-box access only injects controlled routing fixtures into retained maps.
// Arithmetic comparisons still use the M3/T1 operators.
#include "../../../src/decode/m4_trunk.hip"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
using namespace gungnir;
#include "compiled_api.hpp"

namespace {
void ck(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

void need(bool b, const char * s) {
    if (!b) {
        throw std::runtime_error(s);
    }
}

struct Memory {
    std::vector<void *> p;

    template <class T> T * alloc(size_t n) {
        T * x;
        ck(hipMalloc(&x, n * sizeof(T)));
        p.push_back(x);
        ck(hipMemset(x, 0, n * sizeof(T)));
        return x;
    }

    ~Memory() {
        for (auto x : p) {
            (void) hipFree(x);
        }
    }
};

__global__ void fill_float(float * p, int n, int kind) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    p[i] = kind == 0 ? 1.f :
           kind == 1 ? float(int((i * 17u + 13u) % 31) - 15) * .0003f :
           kind == 2 ? .125f :
           kind == 3 ? -.4f :
                       .02f;
}

__global__ void fill_quant(unsigned char * p, size_t blocks, int type) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= blocks) {
        return;
    }
    int  bytes = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
    auto q     = p + i * bytes;
    for (int j = 0; j < bytes; ++j) {
        q[j] = static_cast<unsigned char>((i * 37 + j * 19 + 11) % 251);
    }
    if (type == 8) {
        *reinterpret_cast<__half *>(q) = __float2half(.0005f);
        for (int j = 2; j < 34; ++j) {
            q[j] = static_cast<unsigned char>(int((i * 7 + j * 3) % 17) - 8);
        }
    } else if (type == 14) {
        *reinterpret_cast<__half *>(q + 208) = __float2half(.00002f);
        for (int j = 192; j < 208; ++j) {
            q[j] = static_cast<unsigned char>(int((i + j) % 7) - 3);
        }
    } else {
        *reinterpret_cast<__half *>(q)     = __float2half(.00002f);
        *reinterpret_cast<__half *>(q + 2) = __float2half(.00001f);
    }
}

struct State {
    void * p;
    size_t n;
    void * saved;
};

struct Fixture {
    Memory                         mem;
    std::map<int, unsigned char *> weights;
    float *                        ones, *conv, *dt, *decay, *f32;
    MKHandle *                     m3    = nullptr;
    MK4Handle *                    multi = nullptr, *single = nullptr;
    std::vector<State>             s3, s4, s1;

    Fixture() {
        for (int type : { 8, 12, 13, 14 }) {
            int    bytes  = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
            size_t blocks = type == 8 ? size_t(248320) * 64 : size_t(256) * 512 * 8;
            auto   p      = mem.alloc<unsigned char>(blocks * bytes);
            weights[type] = p;
            fill_quant<<<(blocks + 255) / 256, 256>>>(p, blocks, type);
        }
        auto fl = [&](int n, int kind) {
            auto p = mem.alloc<float>(n);
            fill_float<<<(n + 255) / 256, 256>>>(p, n, kind);
            return p;
        };
        ones   = fl(2048, 0);
        conv   = fl(32768, 2);
        dt     = fl(32, 4);
        decay  = fl(32, 3);
        f32    = fl(256 * 2048, 1);
        m3     = mk_create(256);
        multi  = mk4_create(256);
        single = mk4_create(256);
        bind(0);
        bind(1);
        bind(2);
    }

    Matrix matrix(int type, int cols, int rows, int experts = 1) {
        size_t pitch = size_t(cols) /
                       (type == 0 ? 1 :
                        type == 8 ? 32 :
                                    256) *
                       (type == 0  ? 4 :
                        type == 8  ? 34 :
                        type == 12 ? 144 :
                        type == 13 ? 176 :
                                     210);
        return { type == 0 ? static_cast<void *>(f32) : weights[type], type, cols, rows, experts, pitch * rows };
    }

    void bind(int which) {
        MK4Handle * h      = which == 1 ? multi : single;
        auto &      states = which == 0 ? s3 : which == 1 ? s4 : s1;
        for (int i = 0; i < 40; ++i) {
            bool attn = i % 4 == 3;
            if (which == 0) {
                mk_set_layer(m3, i, attn);
            } else {
                mk4_set_layer(h, i, attn);
            }
            auto v = [&](int role, void * p) {
                if (which == 0) {
                    mk_set_vector(m3, i, role, p);
                } else {
                    mk4_set_vector(h, i, role, p);
                }
            };
            auto state = [&](int role, size_t bytes) {
                auto p     = mem.alloc<unsigned char>(bytes);
                auto saved = mem.alloc<unsigned char>(bytes);
                states.push_back({ p, bytes, saved });
                v(role, p);
            };
            auto m = [&](int role, int type, int cols, int rows, int experts = 1) {
                auto w = matrix(type, cols, rows, experts);
                if (which == 0) {
                    mk_set_matrix(m3, i, role, w);
                } else {
                    mk4_set_matrix(h, i, role, w);
                }
            };
            v(AttnNorm, ones);
            v(PostNorm, ones);
            if (attn) {
                m(Q, 8, 2048, 8192);
                m(K, 8, 2048, 512);
                m(V, 8, 2048, 512);
                m(O, 8, 4096, 2048);
                v(QueryNorm, ones);
                v(KeyNorm, ones);
                state(KeyCache, 512 * 256 * 2);
                state(ValueCache, 512 * 256 * 2);
            } else {
                m(Qkv, 8, 2048, 8192);
                m(GateZ, 8, 2048, 4096);
                m(Alpha, 0, 2048, 32);
                m(Beta, 0, 2048, 32);
                m(SOut, 8, 4096, 2048);
                v(ConvWeight, conv);
                v(Dt, dt);
                v(Decay, decay);
                v(SsmNorm, ones);
                state(ConvHistory, 8192 * 3 * 4);
                state(Recurrent, 4096 * 128 * 4);
            }
            m(Router, 0, 2048, 256);
            m(SharedRouter, 0, 2048, 1);
            m(ExpertGate, i == 39 ? 13 : 12, 2048, 512, 256);
            m(ExpertUp, i == 39 ? 13 : 12, 2048, 512, 256);
            m(ExpertDown, i == 34 || i == 38 || i == 39 ? 14 : 13, 512, 2048, 256);
            m(SharedGate, 8, 2048, 512);
            m(SharedUp, 8, 2048, 512);
            m(SharedDown, 8, 512, 2048);
        }
        if (which == 0) {
            mk_finalize(m3, matrix(8, 2048, 248320), matrix(8, 2048, 248320), ones);
        } else {
            mk4_finalize(h, matrix(8, 2048, 248320), matrix(8, 2048, 248320), ones);
        }
    }

    ~Fixture() {
        mk_destroy(m3);
        mk4_destroy(multi);
        mk4_destroy(single);
    }
};

void compare(const void * a, const void * b, size_t bytes, const char * label) {
    std::vector<unsigned char> x(bytes), y(bytes);
    ck(hipMemcpy(x.data(), a, bytes, hipMemcpyDeviceToHost));
    ck(hipMemcpy(y.data(), b, bytes, hipMemcpyDeviceToHost));
    if (x != y) {
        size_t i = 0;
        while (x[i] == y[i]) {
            ++i;
        }
        std::fprintf(stderr, "%s mismatch byte=%zu\n", label, i);
        throw std::runtime_error(label);
    }
}

void snapshot(std::vector<State> & s, bool save) {
    for (auto v : s) {
        ck(hipMemcpyAsync(save ? v.saved : v.p, save ? v.p : v.saved, v.n, hipMemcpyDeviceToDevice));
    }
}

void stats_unavailable(MK4Handle * h) {
    MK4Stats out;
    out.valid      = 1;
    out.ready_rows = 99;
    need(g_m4_trunk_stats(h, &out) == -1 && out.valid == 0 && out.ready_rows == 0, "invalid/stale stats were exposed");
}

void check_stats(MK4Handle * h, int rows, int previous, int accepted, int base, bool head) {
    MK4Stats s;
    need(g_m4_trunk_stats(h, &s) == 0, "stats C API failed");
    need(s.valid && s.ready_rows == rows && s.previous_rows == previous && s.prior_replay_rows == accepted &&
             s.base_position == base && s.head_projected == int(head),
         "stats cycle metadata");
    uint64_t total = head ? uint64_t(248320) * 2176 : 0;
    need(s.head_projection_bytes == total, "stats head bytes");
    for (int i = 0; i < 40; ++i) {
        int count = s.union_counts[i];
        need(count >= 8 && count <= 8 * rows, "stats actual union bounds");
        // Independent expected native payload sizes, excluding stride padding.
        uint64_t dense = i % 4 == 3 ? uint64_t(27262976) * 34 / 32 : uint64_t(33554432) * 34 / 32 + 524288;
        dense += 2105344 + 3342336;  // F32 routers and Q8 shared branch
        uint64_t expert = uint64_t(4096) * (2 * (i == 39 ? 176 : 144) + (i == 34 || i == 38 || i == 39 ? 210 : 176));
        uint64_t bytes  = dense + expert * count;
        need(s.layer_projection_weight_bytes[i] == bytes, "stats layer projection payload");
        total += bytes;
    }
    need(s.logical_projection_weight_bytes == total, "stats total projection payload");
    need(s.embedding_lookup_bytes == uint64_t(rows) * 2176, "stats embedding lookup payload");
    need(s.journal_payload_bytes == uint64_t(57600) * 30 * (accepted + rows - 1), "stats journal payload");
    need(s.recurrent_state_rw_bytes == uint64_t(120) * 1024 * 1024, "stats recurrent state payload");
    auto again = mk4_stats(h);
    need(again.logical_projection_weight_bytes == total && again.journal_payload_bytes == s.journal_payload_bytes,
         "stats accumulated across reads");
}

void controlled_union_stats(Fixture & f) {
    std::mt19937 rng(4371);
    auto         h = f.multi;
    int          ids[32], expected[40];
    // Ignore inactive garbage IDs; vary overlap independently for all 40 maps.
    for (int rows = 1; rows <= 4; ++rows) {
        for (int mode = 0; mode < 4; ++mode) {
            m4::Control control{ rows };
            ck(hipMemcpy(&h->b->control, &control, sizeof(control), hipMemcpyHostToDevice));
            for (int layer = 0; layer < 40; ++layer) {
                std::fill(ids, ids + 32, -999);
                bool used[256]{};
                expected[layer] = 0;
                for (int t = 0; t < rows; ++t) {
                    std::vector<int> choices(256);
                    std::iota(choices.begin(), choices.end(), 0);
                    std::shuffle(choices.begin(), choices.end(), rng);
                    for (int slot = 0; slot < 8; ++slot) {
                        int id = mode == 0 ? slot : mode == 1 ? t * 8 + slot : mode == 2 ? t * 3 + slot : choices[slot];
                        ids[t * 8 + slot] = id;
                        if (!used[id]) {
                            used[id] = true;
                            ++expected[layer];
                        }
                    }
                }
                ck(hipMemcpy(h->b->ids, ids, sizeof(ids), hipMemcpyHostToDevice));
                m4::compact(h->b->ids, &h->b->control, 256, &h->b->maps[layer]);
            }
            h->stats                = {};
            h->stats.valid          = 1;
            h->stats.ready_rows     = rows;
            h->stats.head_projected = mode % 2;
            check_stats(h, rows, 0, 0, 0, mode % 2);
            auto s = mk4_stats(h);
            for (int layer = 0; layer < 40; ++layer) {
                need(s.union_counts[layer] == expected[layer], "GPU union stats differ from actual ID union");
            }
        }
    }
    std::puts("stats: 40-layer GPU unions, T=1..4, overlap/disjoint/partial/random IDs and payloads passed");
}
}  // namespace

int main() {
    try {
        Fixture f;
        stats_unavailable(f.multi);
        auto tokens = f.mem.alloc<int>(4);
        auto l4 = f.mem.alloc<float>(4 * 248320), l3 = f.mem.alloc<float>(248320), l1 = f.mem.alloc<float>(248320);
        auto h4 = f.mem.alloc<float>(4 * 2048), h3 = f.mem.alloc<float>(2048), h1 = f.mem.alloc<float>(2048);
        auto a4 = f.mem.alloc<int>(4), a3 = f.mem.alloc<int>(1), a1 = f.mem.alloc<int>(1);
        int  previous_tokens[4] = {}, last = -1, cycle_id = 0, previous_rows = 0;
        for (auto spec : std::vector<std::pair<int, int>>{
                 { 1, 0 },
                 { 4, 0 },
                 { 3, 1 },
                 { 2, 0 },
                 { 4, 1 },
                 { 1, 3 },
                 { 4, 0 },
                 { 2, 2 }
        }) {
            int rows = spec.first, accepted = spec.second, base = last < 0 ? 0 : last + accepted + 1;
            int ts[4];
            for (int t = 0; t < 4; ++t) {
                ts[t] = 17 + cycle_id * 29 + t * 11;
            }
            // Both serial oracles resume from their saved previous anchor state.
            snapshot(f.s3, false);
            snapshot(f.s1, false);
            mk4_reset(f.single, last < 0 ? 0 : last + 1);
            for (int r = 1; r <= accepted; ++r) {
                ck(hipMemcpy(tokens, &previous_tokens[r], 4, hipMemcpyHostToDevice));
                mk_step(f.m3, previous_tokens[r], last + r, l3, a3);
                mk4_verify(f.single, tokens, 1, last + r, 0, l1, a1, h1);
            }
            ck(hipMemcpy(tokens, ts, sizeof(ts), hipMemcpyHostToDevice));
            mk4_verify(f.multi, tokens, rows, base, accepted, l4, a4, h4);
            check_stats(f.multi, rows, previous_rows, accepted, base, true);
            for (int r = 0; r < rows; ++r) {
                mk_step(f.m3, ts[r], base + r, l3, a3);
                mk_copy_hidden(f.m3, h3);
                mk4_verify(f.single, tokens + r, 1, base + r, 0, l1, a1, h1);
                check_stats(f.single, 1, 0, 0, base + r, true);
                compare(l3, l1, 248320 * 4, "M3 vs T1 logits");
                compare(h3, h1, 2048 * 4, "M3 vs T1 hidden");
                compare(l4 + size_t(r) * 248320, l1, 248320 * 4, "multi vs serial logits");
                compare(h4 + r * 2048, h1, 2048 * 4, "multi vs serial hidden");
                compare(a4 + r, a3, 4, "multi vs M3 argmax");
                if (!r) {
                    // GDN borrowed state must stop at anchor, even when speculative outputs exist.
                    for (size_t j = 0; j < f.s4.size(); ++j) {
                        if (f.s4[j].n != 512 * 256 * 2) {
                            compare(f.s4[j].p, f.s3[j].p, f.s4[j].n, "anchor state/history");
                        }
                    }
                    snapshot(f.s3, true);
                    snapshot(f.s1, true);
                }
            }
            std::vector<float> host(248320);
            ck(hipMemcpy(host.data(), l4, host.size() * 4, hipMemcpyDeviceToHost));
            bool nonzero = false;
            for (float x : host) {
                need(std::isfinite(x), "nonfinite synthetic logits");
                nonzero |= x != 0;
            }
            need(nonzero, "zero-only fixture");
            std::printf("cycle=%d rows=%d accepted=%d base=%d: bitexact M3/T1/multi, anchor state/history\n", cycle_id,
                        rows, accepted, base);
            std::memcpy(previous_tokens, ts, sizeof(ts));
            last          = base;
            previous_rows = rows - 1;
            ++cycle_id;
        }
        bool rejected = false;
        try {
            mk4_verify(f.multi, tokens, 4, last, 0, l4, a4, h4);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        need(rejected, "accepted discontinuous position");
        stats_unavailable(f.multi);
        // Reset at a prefilled origin leaves all borrowed bytes unchanged.
        snapshot(f.s4, true);
        mk4_reset(f.multi, 100);
        stats_unavailable(f.multi);
        for (auto s : f.s4) {
            compare(s.p, s.saved, s.n, "reset borrowed state");
        }
        rejected = false;
        try {
            mk4_verify(f.multi, tokens, 1, 100, 1, l4, a4, h4);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        need(rejected, "accepted invalid previous count");
        // Borrow the already-committed anchor as a prefilled prefix; omit the
        // external logits buffer but still produce device argmax and hidden.
        mk4_reset(f.multi, last + 1);
        snapshot(f.s3, false);
        mk4_verify(f.multi, tokens, 2, last + 1, 0, nullptr, a4, h4);
        check_stats(f.multi, 2, 0, 0, last + 1, true);
        for (int r = 0; r < 2; ++r) {
            mk_step(f.m3, previous_tokens[r], last + 1 + r, l3, a3);
            mk_copy_hidden(f.m3, h3);
            compare(h4 + r * 2048, h3, 2048 * 4, "prefilled reset hidden");
            compare(a4 + r, a3, 4, "optional logits argmax");
        }
        mk4_verify(f.multi, tokens, 1, last + 2, 0, nullptr, nullptr, h4);
        check_stats(f.multi, 1, 1, 0, last + 2, false);
        controlled_union_stats(f);
        std::puts("M4 trunk synthetic tests passed (Q8/Q4/Q5/Q6, T=1..4, rejected-prefix replay, reset/API, stats)");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
