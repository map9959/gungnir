// Standalone differential test: this TU includes mtp.hip; link baseline ops,
// expert_q8, hip_quant, mixers, hip_mixers, hip_attention, hip_f32 and m4_quant separately.
#include "../../../src/mtp/mtp.hip"

#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <vector>

using namespace gungnir;
#include "compiled_api.hpp"

namespace {
struct Memory {
    std::vector<void *> allocations;

    template <class T> T * alloc(size_t count) {
        T * p = nullptr;
        check(hipMalloc(&p, count * sizeof(T)));
        allocations.push_back(p);
        return p;
    }

    template <class T> T * upload(const std::vector<T> & x) {
        T * p = alloc<T>(x.size());
        check(hipMemcpy(p, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice));
        return p;
    }

    ~Memory() {
        for (void * p : allocations) {
            (void) hipFree(p);
        }
    }
};

int checks = 0;
static_assert(sizeof(MTPStats) == 72, "stable stats C ABI");

void equal(const char * name, const void * a, const void * b, size_t bytes) {
    std::vector<unsigned char> x(bytes), y(bytes);
    check(hipMemcpy(x.data(), a, bytes, hipMemcpyDeviceToHost));
    check(hipMemcpy(y.data(), b, bytes, hipMemcpyDeviceToHost));
    if (x != y) {
        throw std::runtime_error(std::string("not bit-exact: ") + name);
    }
    ++checks;
}

void finite(const float * p, int count) {
    std::vector<float> x(count);
    check(hipMemcpy(x.data(), p, count * 4, hipMemcpyDeviceToHost));
    for (float v : x) {
        require(std::isfinite(v), "nonfinite synthetic output");
    }
    ++checks;
}

uint32_t rng = 41;

uint32_t random32() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

float value(float scale = 1.f) {
    return (int(random32() % 20001) - 10000) * scale / 10000.f;
}

Matrix weights(Memory & memory, int type, int cols, int rows, int experts = 1) {
    int    block = type == 8 ? 32 : 256;
    int    bytes = type == 8 ? 34 : type == 12 ? 144 : 176;
    size_t count = size_t(cols) * rows * experts;
    Matrix w{ nullptr, type, cols, rows, experts, 0 };
    if (type == 30) {
        std::vector<uint16_t> data(count);
        for (auto & v : data) {
            float    x = value(.03f);
            uint32_t bits;
            std::memcpy(&bits, &x, 4);
            v = bits >> 16;
        }
        w.data          = memory.upload(data);
        w.expert_stride = size_t(cols) * rows * 2;
    } else {
        std::vector<unsigned char> data(count / block * bytes);
        for (size_t i = 0; i < data.size(); i += bytes) {
            for (int j = 0; j < bytes; ++j) {
                data[i + j] = random32() & 255;
            }
            // Finite, nonzero scales. Raw quant payloads differ across experts.
            data[i]     = 0;
            data[i + 1] = type == 8 ? 0x14 : 0x08;
            if (type != 8) {
                data[i + 2] = 0;
                data[i + 3] = 0x04;
            }
        }
        w.data          = memory.upload(data);
        w.expert_stride = size_t(cols) * rows / block * bytes;
    }
    return w;
}

Matrix expanded(Memory & memory, Matrix w) {
    std::vector<uint16_t> bits(size_t(w.cols) * w.rows);
    check(hipMemcpy(bits.data(), w.data, bits.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> values(bits.size());
    for (size_t i = 0; i < bits.size(); ++i) {
        uint32_t b = uint32_t(bits[i]) << 16;
        std::memcpy(&values[i], &b, 4);
    }
    return { memory.upload(values), 0, w.cols, w.rows, 1, values.size() * 4 };
}

void bf16_test() {
    Memory memory;
    for (int cols : { 64, 512, 770, 2048, 4096 }) {
        Matrix             w = weights(memory, 30, cols, 256);
        Matrix             f = expanded(memory, w);
        std::vector<float> values(cols);
        for (float & v : values) {
            v = value(1.111111f);
        }
        auto x = memory.upload(values), a = memory.alloc<float>(256), b = memory.alloc<float>(256);
        mtp_matvec_bf16(w, x, a);
        matvec_f32_hip(f, x, b);
        equal("BF16 native versus lossless F32 MMVF", a, b, 256 * 4);
        finite(a, 256);
        auto bx = memory.alloc<float>(4 * cols), by = memory.alloc<float>(4 * 256);
        for (int t = 0; t < 4; ++t) {
            for (float & v : values) {
                v = value(1.111111f);
            }
            check(hipMemcpy(bx + t * cols, values.data(), cols * 4, hipMemcpyHostToDevice));
        }
        for (int n = 1; n <= 4; ++n) {
            mtp_matvec_bf16_batch(w, bx, by, n);
            for (int t = 0; t < n; ++t) {
                matvec_f32_hip(f, bx + t * cols, b);
                equal("batch BF16 exact pair tree", by + t * 256, b, 256 * 4);
            }
        }
    }
}

void batch_test(MTPHandle * h, Memory & memory) {
    std::unique_ptr<MTPHandle> seq(mtp_create(h->capacity));
    for (int r = 0; r < MTPMatrixCount; ++r) {
        mtp_set_matrix(seq.get(), r, h->m[r]);
    }
    for (int r = 0; r < MTPVectorCount; ++r) {
        mtp_set_vector(seq.get(), r, h->v[r]);
    }
    mtp_finalize(seq.get(), h->embedding, h->head, nullptr);
    const int          vocab = h->head.rows;
    auto               input = memory.alloc<float>(4 * 2048), output = memory.alloc<float>(4 * 2048);
    auto               expected = memory.alloc<float>(4 * 2048), logits = memory.alloc<float>(4 * vocab);
    auto               scores = memory.alloc<float>(4 * vocab);
    auto               arg = memory.alloc<int>(4), ids = memory.alloc<int>(4), tokens = memory.alloc<int>(4);
    auto               alias = memory.alloc<float>(5 * 2048);
    std::vector<float> hidden(4 * 2048);
    std::vector<int>   tok{ 3, 17, 31, 49 };
    check(hipMemcpy(tokens, tok.data(), 16, hipMemcpyHostToDevice));
    size_t                cache_bytes = size_t(h->cache_capacity) * 512 * 2;
    // Nonuniform finite synthetic historical KV; both paths begin from exactly
    // the same valid prefix. Padding beyond the prefix is deliberately nonzero.
    std::vector<uint16_t> historical(cache_bytes / 2);
    for (auto & v : historical) {
        v = uint16_t(0x2400 + (random32() % 2048));
    }
    for (int origin : { 1, 17 }) {
        for (int start : { 0, 253 }) {
            for (int rows = 1; rows <= 4; ++rows) {
                for (float & v : hidden) {
                    v = value(1.7f);
                }
                check(hipMemcpy(input, hidden.data(), hidden.size() * 4, hipMemcpyHostToDevice));
                for (auto handle : { h, seq.get() }) {
                    mtp_reset(handle, origin);
                    check(hipMemcpy(handle->kc, historical.data(), cache_bytes, hipMemcpyHostToDevice));
                    check(hipMemcpy(handle->vc, historical.data(), cache_bytes, hipMemcpyHostToDevice));
                    handle->position = origin + start;
                }
                int p = origin + start;
                for (int t = 0; t < rows; ++t) {
                    mtp_step(seq.get(), tok[t], p + t, input + t * 2048, expected + t * 2048, scores + t * vocab,
                             ids + t);
                }
                mtp_batch_device(h, tokens, p, input, rows, output, logits, arg, MTPHeadAll);
                equal("batch all hidden", output, expected, rows * 2048 * 4);
                equal("batch all full-vocab logits", logits, scores, rows * vocab * 4);
                equal("batch all argmax", arg, ids, rows * 4);
                equal("batch causal key cache", h->kc, seq->kc, cache_bytes);
                equal("batch causal value cache", h->vc, seq->vc, cache_bytes);
                m4::ExpertUnion u;
                check(hipMemcpy(&u, &h->batch->expert_union, sizeof(u), hipMemcpyDeviceToHost));
                require(u.error == 0 && u.count >= 8 && u.count <= rows * 8, "invalid expert union");
                ++checks;
                // Every accepted prefix, including no accepted rows. Last head must be
                // compact [V], independent of the requested suffix length.
                for (int accepted = 0; accepted < rows; ++accepted) {
                    mtp_rewind(h, p + accepted);
                    mtp_batch_device(h, tokens + accepted, p + accepted, input + accepted * 2048, rows - accepted,
                                     output, logits, arg, MTPHeadLast);
                    equal("rewind-prefix batch hidden", output, expected + accepted * 2048,
                          (rows - accepted) * 2048 * 4);
                    equal("last-only full-vocab head", logits, scores + (rows - 1) * vocab, vocab * 4);
                    equal("last-only argmax", arg, ids + rows - 1, 4);
                }
                mtp_rewind(h, p + rows);  // fully accepted prefix, no catchup needed
                mtp_rewind(h, p);
                mtp_batch_device(h, tokens, p, input, rows, output, nullptr, nullptr, MTPHeadNone);
                equal("headless ready catchup", output, expected, rows * 2048 * 4);
                // Deliberately overlap output with the NEXT input row, not merely self.
                // Token output aliases all input IDs too: both inputs must be snapshotted.
                check(hipMemcpy(alias, input, rows * 2048 * 4, hipMemcpyDeviceToDevice));
                check(hipMemcpy(arg, tokens, rows * 4, hipMemcpyDeviceToDevice));
                mtp_rewind(h, p);
                mtp_batch_device(h, arg, p, alias, rows, alias + 2048, logits, arg, MTPHeadAll);
                equal("batch hidden snapshot overlap", alias + 2048, expected, rows * 2048 * 4);
                equal("batch token snapshot overlap", arg, ids, rows * 4);
                std::vector<MTPStats> log(mtp_stats_count(h));
                mtp_stats_read(h, log.data(), log.size());
                require(log.size() == size_t(rows + 3), "rewind erased traversal stats");
                require(log[0].rows == rows && log[0].heads == rows && log[0].union_count == u.count,
                        "initial ALL traversal stats mismatch");
                for (int accepted = 0; accepted < rows; ++accepted) {
                    const auto & r = log[1 + accepted];
                    require(r.rows == rows - accepted && r.heads == 1 && r.head_mode == MTPHeadLast &&
                                r.head_bytes == log[0].head_bytes,
                            "LAST traversal stats mismatch");
                }
                require(log[rows + 1].heads == 0 && log[rows + 1].head_bytes == 0, "headless stats mismatch");
                std::vector<MTPStats> scalar(mtp_stats_count(seq.get()));
                mtp_stats_read(seq.get(), scalar.data(), scalar.size());
                require(scalar.size() == size_t(rows), "scalar traversal count mismatch");
                for (const auto & r : scalar) {
                    require(r.rows == 1 && r.heads == 1 && r.union_count == 8 && r.head_bytes == log[0].head_bytes,
                            "T1 head traversal was not individually charged");
                }
                ++checks;
            }
        }
    }
    require(g_mtp_batch_device(h, tokens, h->position, input, 5, output, logits, arg, MTPHeadAll) != 0,
            "batch oversized accepted");
    ++checks;
    require(g_mtp_batch_device(h, tokens, h->position, input, 1, output, logits, arg, 99) != 0,
            "batch invalid mode accepted");
    ++checks;
    auto r = mtp_batch_resources();
    require(r.max_rows == 4 && r.bf16_threads == 256 && r.registers > 0 && r.scratch_bytes == sizeof(BatchBuffers),
            "invalid batch resources");
    ++checks;
    std::printf("MTP batch resources: rows=%d bf16_threads=%d registers=%d shared=%zu local=%zu scratch=%zu\n",
                r.max_rows, r.bf16_threads, r.registers, r.shared_bytes, r.local_bytes, r.scratch_bytes);
    m4::report_resources();
}

void stats_test(MTPHandle * h, Memory & memory) {
    // Exercise append-only recording with 48 different GPU unions, reusing the
    // union map immediately after each publication. No per-record readbacks.
    mtp_reset(h, 1);
    require(mtp_stats_count(h) == 0, "reset did not clear stats");
    std::vector<int>         all_ids(48 * 32), expected(48), rows(48);
    std::vector<m4::Control> controls(48);
    for (int i = 0; i < 48; ++i) {
        int n              = i < 2 ? 4 : 1 + i % 4;
        rows[i]            = n;
        controls[i].tokens = n;
        std::set<int> ids;
        for (int t = 0; t < n; ++t) {
            std::set<int> selected;
            while (selected.size() < 8) {
                int id = i == 0 ? int(selected.size()) : i == 1 ? t * 8 + int(selected.size()) : int(random32() % 64);
                selected.insert(id);
            }
            int slot = 0;
            for (int id : selected) {
                all_ids[i * 32 + t * 8 + slot++] = id;
                ids.insert(id);
            }
        }
        expected[i] = int(ids.size());
    }
    auto d_ids      = memory.upload(all_ids);
    auto d_controls = memory.upload(controls);
    for (int i = 0; i < 48; ++i) {
        h->stats_prepare(rows[i], 1 + i, static_cast<MTPHeadMode>(i % 3));
        m4::compact(d_ids + i * 32, d_controls + i, 256, &h->batch->expert_union, h->stream);
        h->stats_publish(true);
    }
    std::vector<MTPStats> log(48);
    mtp_stats_read(h, log.data(), log.size());
    // Independent native geometry accounting: never the full expert payload.
    uint64_t dense = 0, slices = 0;
    for (int i = 0; i < MTPMatrixCount; ++i) {
        Matrix   w        = h->m[i];
        uint64_t elements = uint64_t(w.cols) * w.rows;
        uint64_t bytes    = w.type == 30 ? elements * 2 :
                            w.type == 8  ? elements / 32 * 34 :
                            w.type == 12 ? elements / 256 * 144 :
                                           elements / 256 * 176;
        if (w.experts > 1) {
            slices += bytes;
        } else {
            dense += bytes;
        }
    }
    uint64_t head = uint64_t(h->head.cols) * h->head.rows / 32 * 34;
    for (int i = 0; i < 48; ++i) {
        const auto & r     = log[i];
        int          heads = i % 3 == MTPHeadAll ? rows[i] : i % 3 == MTPHeadLast ? 1 : 0;
        require(r.index == uint64_t(i) && r.rows == rows[i] && r.heads == heads && r.position == i + 1 &&
                    r.union_count == expected[i] && r.head_mode == i % 3 && r.reserved == 0,
                "GPU union append-only metadata mismatch");
        require(r.dense_bytes == dense && r.expert_bytes == slices * expected[i] &&
                    r.head_bytes == (heads ? head : 0) && r.embedding_bytes == uint64_t(rows[i]) * 2048 / 32 * 34 &&
                    r.logical_major_projection_bytes == dense + slices * expected[i] + (heads ? head : 0),
                "logical projection byte accounting mismatch");
        ++checks;
    }
    mtp_rewind(h, 1);
    require(mtp_stats_count(h) == 48, "rewind erased log");
    require(g_mtp_stats_read(h, log.data(), 47) != 0, "short stats buffer accepted");
    ++checks;
    // Overflow must reject an actual API invocation before changing history.
    h->stats_size = h->stats.size();
    auto hidden   = memory.alloc<float>(2048);
    int  position = h->position;
    require(g_mtp_step(h, 0, position, hidden, hidden, nullptr, nullptr) != 0, "stats overflow accepted");
    require(h->position == position && h->stats_size == h->stats.size(), "overflow changed state");
    ++checks;
    mtp_reset(h, 17);
    require(mtp_stats_count(h) == 0, "reset retained log");
    mtp_stats_read(h, nullptr, 0);
    ++checks;
}

void configure_for_test(MTPHandle * h, int limit, const int * controls, int count) {
#ifdef GUNGNIR_COMPILED_MTP
    require(compiled_api<decltype(&g_mtp_configure_draft_vocab)>("g_mtp_configure_draft_vocab")(h, limit, controls,
                                                                                                count) == 0,
            "compiled shortlist setup failed");
#else
    mtp_configure_draft_vocab(h, limit, controls, count);
#endif
}

void shortlist_test(MTPHandle * h, Memory & memory) {
    std::unique_ptr<MTPHandle> ref(mtp_create(h->capacity));
    for (int r = 0; r < MTPMatrixCount; ++r) {
        mtp_set_matrix(ref.get(), r, h->m[r]);
    }
    for (int r = 0; r < MTPVectorCount; ++r) {
        mtp_set_vector(ref.get(), r, h->v[r]);
    }
    mtp_finalize(ref.get(), h->embedding, h->head, nullptr);
    std::vector<int> controls{ 63, 47, 47, 2 };
    mtp_reset(h, 17);
    configure_for_test(h, 16, controls.data(), int(controls.size()));
    require(h->draft_controls == std::vector<int>({ 47, 63 }), "control normalization failed");
    auto input = memory.alloc<float>(4 * 2048), out = memory.alloc<float>(4 * 2048),
         expected             = memory.alloc<float>(4 * 2048);
    auto               scores = memory.alloc<float>(4 * 64), full = memory.alloc<float>(4 * 64);
    auto               ids = memory.alloc<int>(4), tokens = memory.upload(std::vector<int>{ 3, 7, 11, 19 });
    std::vector<float> x(4 * 2048);
    for (auto & v : x) {
        v = value();
    }
    check(hipMemcpy(input, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    for (int rows = 1; rows <= 4; ++rows) {
        for (int mode = 0; mode <= 2; ++mode) {
            mtp_reset(h, 17);
            mtp_reset(ref.get(), 17);
            mtp_step(h, 2, 17, input, out, nullptr, nullptr);
            mtp_step(ref.get(), 2, 17, input, expected, nullptr, nullptr);
            mtp_batch_device(ref.get(), tokens, 18, input, rows, expected, full, nullptr, MTPHeadAll);
            check(hipMemcpy(out, input, rows * 2048 * 4, hipMemcpyDeviceToDevice));
            mtp_batch_device(h, tokens, 18, out, rows, out, mode ? scores : nullptr, mode ? ids : nullptr,
                             static_cast<MTPHeadMode>(mode));
            equal("shortlist leaves hidden exact, alias/prefill", out, expected, rows * 2048 * 4);
            if (mode) {
                int                heads = mode == MTPHeadAll ? rows : 1;
                std::vector<float> baseline(rows * 64), actual(heads * 64);
                std::vector<int>   predicted(heads);
                check(hipMemcpy(baseline.data(), full, baseline.size() * 4, hipMemcpyDeviceToHost));
                check(hipMemcpy(actual.data(), scores, actual.size() * 4, hipMemcpyDeviceToHost));
                check(hipMemcpy(predicted.data(), ids, heads * 4, hipMemcpyDeviceToHost));
                for (int t = 0; t < heads; ++t) {
                    int row = mode == MTPHeadAll ? t : rows - 1;
                    for (int id = 0; id < 64; ++id) {
                        float want = id < 16 || id == 47 || id == 63 ? baseline[row * 64 + id] : -INFINITY;
                        require(std::memcmp(&want, &actual[t * 64 + id], 4) == 0,
                                "shortlist masked full-head mismatch");
                    }
                    require(
                        predicted[t] == int(std::max_element(actual.begin() + t * 64, actual.begin() + (t + 1) * 64) -
                                            (actual.begin() + t * 64)),
                        "true-ID argmax mismatch");
                    ++checks;
                }
            }
            auto log = std::vector<MTPStats>(mtp_stats_count(h));
            mtp_stats_read(h, log.data(), log.size());
            require(log.back().head_bytes == (mode ? uint64_t(18 * 2176) : 0) && log.back().reserved == 0,
                    "shortlist head stats/ABI mismatch");
            ++checks;
            mtp_rewind(h, 18);
            mtp_batch_device(h, tokens, 18, input, rows, out, nullptr, nullptr, MTPHeadNone);
            equal("shortlist rewind", out, expected, rows * 2048 * 4);
        }
    }
    // Known excluded maximum and equal outside-prefix controls: true ID wins.
    std::vector<unsigned char> w(64 * 2176, 0);
    for (int r = 0; r < 64; ++r) {
        w[r * 2176 + 1] = 0x3c;
        w[r * 2176 + 2] = r == 57 ? 100 : (r == 47 || r == 63) ? 20 : r == 2 ? 19 : 0;
    }
    Matrix save = h->head;
    h->head     = { memory.upload(w), 8, 2048, 64, 1, w.size() };
    mtp_reset(h, 0);
    configure_for_test(h, 16, controls.data(), int(controls.size()));
    std::vector<float> one(2048, 0);
    one[0]  = 1;
    auto dx = memory.upload(one);
    h->draft_head(dx, scores, 1, false);
    argmax_kernel<<<1, 256, 0, h->stream>>>(scores, 64, ids);
    mtp_sync(h);
    int best;
    check(hipMemcpy(&best, ids, 4, hipMemcpyDeviceToHost));
    require(best == 47, "outside control tie/excluded maximum failed");
    ++checks;
    mtp_reset(h, 0);
    configure_for_test(h, 0, nullptr, 0);
    h->draft_head(dx, scores, 1, false);
    argmax_kernel<<<1, 256, 0, h->stream>>>(scores, 64, ids);
    mtp_sync(h);
    check(hipMemcpy(&best, ids, 4, hipMemcpyDeviceToHost));
    require(best == 57, "limit zero did not restore full head");
    ++checks;
    h->head              = save;
    h->head_weight_bytes = native_matrix_bytes(save);
    mtp_reset(h, 0);
}

void project(Matrix w, const float * x, float * y, Buffers * b, const int * ids = nullptr, bool separate = false) {
    if (w.type == 0) {
        matvec_f32_hip(w, x, y);
        return;
    }
    quantize_q8_1_hip(x, b->quant, b->scale, b->sum, w.cols, separate ? 8 : 1);
    matvec_q8_1_hip(w, b->quant, b->scale, b->sum, y, ids, ids ? 8 : 1, separate);
}

void baseline(MTPHandle *   h,
              Matrix        router,
              Matrix        shared_router,
              Buffers *     b,
              void *        kc,
              void *        vc,
              float *       work,
              int           token,
              int           position,
              const float * hidden,
              float *       out,
              float *       logits) {
    embedding(h->embedding, token, b->embed);
    // Independent two norm destinations and D2D concatenation catch order/alias bugs.
    rms_norm_hip(b->embed, h->v[MTPENorm], b->x, 2048, 1e-6f);
    rms_norm_hip(hidden, h->v[MTPHNorm], b->norm, 2048, 1e-6f);
    check(hipMemcpyAsync(b->concat, b->x, 2048 * 4, hipMemcpyDeviceToDevice));
    check(hipMemcpyAsync(b->concat + 2048, b->norm, 2048 * 4, hipMemcpyDeviceToDevice));
    project(h->m[MTPEH], b->concat, b->x, b);
    rms_norm_hip(b->x, h->v[MTPAttnNorm], b->norm, 2048, 1e-6f);
    project(h->m[MTPQ], b->norm, b->q, b);
    project(h->m[MTPK], b->norm, b->k, b);
    project(h->m[MTPV], b->norm, b->v, b);
    attention_step_hip(h->attn, b->q, b->k, b->v, h->v[MTPQueryNorm], h->v[MTPKeyNorm], position, h->cache_capacity, kc,
                       vc, b->mixed, work, 1e-6f);
    project(h->m[MTPO], b->mixed, b->update, b);
    residual_add(b->x, b->update, 2048);
    rms_norm_hip(b->x, h->v[MTPPostNorm], b->norm, 2048, 1e-6f);
    matvec_f32_hip(router, b->norm, b->router);
    route_topk_hip_fused(b->router, b->ids, b->weights, 256, 8);
    project(h->m[MTPExpertGate], b->norm, b->eg, b, b->ids);
    project(h->m[MTPExpertUp], b->norm, b->eu, b, b->ids);
    silu_product(b->eg, b->eu, b->ea, 4096);
    project(h->m[MTPExpertDown], b->ea, b->eo, b, b->ids, true);
    project(h->m[MTPSharedGate], b->norm, b->sg, b);
    project(h->m[MTPSharedUp], b->norm, b->su, b);
    silu_product(b->sg, b->su, b->sa, 512);
    project(h->m[MTPSharedDown], b->sa, b->so, b);
    matvec_f32_hip(shared_router, b->norm, b->gate);
    combine_experts_hip(b->x, b->eo, b->weights, b->so, b->gate, 2048, 8);
    rms_norm_hip(b->x, h->v[MTPHeadNorm], out, 2048, 1e-6f);
    project(h->head, out, logits, b);
}

void attention_test(MTPHandle * h, Memory & memory) {
    auto               b = h->b;
    std::vector<float> q(8192), k(512), v(512);
    for (auto & x : q) {
        x = value();
    }
    for (auto & x : k) {
        x = value();
    }
    for (auto & x : v) {
        x = value();
    }
    check(hipMemcpy(b->q, q.data(), q.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(b->k, k.data(), k.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(b->v, v.data(), v.size() * 4, hipMemcpyHostToDevice));
    const size_t bytes = size_t(h->cache_capacity) * 512 * 2;
    auto         kc = memory.alloc<unsigned char>(bytes), vc = memory.alloc<unsigned char>(bytes);
    auto         out = memory.alloc<float>(4096),
         work        = memory.alloc<float>(attention_workspace_floats(h->attn, h->cache_capacity));
    // Poison unused cache so masked slots cannot accidentally contribute.
    check(hipMemset(h->kc, 0xff, bytes));
    check(hipMemset(h->vc, 0xff, bytes));
    check(hipMemset(kc, 0xff, bytes));
    check(hipMemset(vc, 0xff, bytes));
    for (int p = 0; p <= 256; ++p) {
        mtp_attention::run(b->q, b->k, b->v, h->v[MTPQueryNorm], h->v[MTPKeyNorm], p, p, h->cache_capacity, h->kc,
                           h->vc, b->mixed, h->workspace, nullptr);
        attention_step_hip(h->attn, b->q, b->k, b->v, h->v[MTPQueryNorm], h->v[MTPKeyNorm], p, h->cache_capacity, kc,
                           vc, out, work, 1e-6f);
        if (p == 0 || p == 1 || p == 255 || p == 256) {
            equal("attention padded boundary", b->mixed, out, 4096 * 4);
            equal("attention normalized/rotated query", h->workspace, work, 4096 * 4);
        }
    }
    equal("attention complete KV", h->kc, kc, bytes);
    // At nonzero origin, verify absolute RoPE matches baseline at that absolute
    // position, while the first value attention still contains exactly one row.
    mtp_attention::run(b->q, b->k, b->v, h->v[MTPQueryNorm], h->v[MTPKeyNorm], 17, 0, h->cache_capacity, h->kc, h->vc,
                       b->mixed, h->workspace, nullptr);
    attention_step_hip(h->attn, b->q, b->k, b->v, h->v[MTPQueryNorm], h->v[MTPKeyNorm], 17, h->cache_capacity, kc, vc,
                       out, work, 1e-6f);
    equal("nonzero-origin absolute RoPE query", h->workspace, work, 4096 * 4);
    for (int kh = 0; kh < 2; ++kh) {
        equal("nonzero-origin absolute RoPE key", static_cast<__half *>(h->kc) + kh * h->cache_capacity * 256,
              reinterpret_cast<__half *>(kc) + (kh * h->cache_capacity + 17) * 256, 512);
    }
    // Single-row attention output is independent of absolute RoPE position.
    mtp_attention::run(b->q, b->k, b->v, h->v[MTPQueryNorm], h->v[MTPKeyNorm], 0, 0, h->cache_capacity, kc, vc, out,
                       work, nullptr);
    equal("origin has no fabricated prefix", b->mixed, out, 4096 * 4);
}

void pipeline_test() {
    Memory                     memory;
    std::unique_ptr<MTPHandle> h(mtp_create(257));
    const int                  cols[]  = { 4096, 2048, 2048, 2048, 4096, 2048, 2048, 2048, 512, 2048, 2048, 512, 2048 };
    const int                  rows[]  = { 2048, 8192, 512, 512, 2048, 256, 512, 512, 2048, 512, 512, 2048, 1 };
    const int                  types[] = { 8, 8, 8, 8, 8, 30, 12, 12, 13, 8, 8, 8, 30 };
    for (int r = 0; r < MTPMatrixCount; ++r) {
        mtp_set_matrix(h.get(), r, weights(memory, types[r], cols[r], rows[r], r >= 6 && r <= 8 ? 256 : 1));
    }
    for (int r = 0; r < MTPVectorCount; ++r) {
        std::vector<float> n(r == MTPQueryNorm || r == MTPKeyNorm ? 256 : 2048);
        for (float & v : n) {
            v = 1.f + value(.1f);
        }
        mtp_set_vector(h.get(), r, memory.upload(n));
    }
    Matrix embed = weights(memory, 8, 2048, 64), head = weights(memory, 8, 2048, 64);
    mtp_finalize(h.get(), embed, head, nullptr);
    Matrix             router = expanded(memory, h->m[MTPRouter]), shared = expanded(memory, h->m[MTPSharedRouter]);
    auto               b     = memory.alloc<Buffers>(1);
    size_t             bytes = size_t(h->cache_capacity) * 512 * 2;
    auto               kc = memory.alloc<unsigned char>(bytes), vc = memory.alloc<unsigned char>(bytes);
    auto               work = memory.alloc<float>(attention_workspace_floats(h->attn, h->cache_capacity));
    std::vector<float> initial(2048);
    for (float & x : initial) {
        x = value();
    }
    auto seed = memory.upload(initial), actual = memory.alloc<float>(2048), ref = memory.alloc<float>(2048);
    auto logits = memory.alloc<float>(64), reflogits = memory.alloc<float>(64);
    auto arg = memory.alloc<int>(1);
    attention_test(h.get(), memory);
    mtp_reset(h.get());
    for (int p = 0; p < 3; ++p) {
        mtp_step(h.get(), 7 + p, p, seed, actual, logits, arg);
        baseline(h.get(), router, shared, b, kc, vc, work, 7 + p, p, seed, ref, reflogits);
        equal("concat embedding then hidden", h->b->concat, b->concat, 4096 * 4);
        equal("attention output", h->b->mixed, b->mixed, 4096 * 4);
        equal("BF16 routed logits", h->b->router, b->router, 256 * 4);
        equal("device selected experts", h->b->ids, b->ids, 8 * 4);
        equal("MoE residual", h->b->x, b->x, 2048 * 4);
        equal("post-head-norm output hidden", actual, ref, 2048 * 4);
        equal("full test vocabulary head", logits, reflogits, 64 * 4);
        finite(logits, 64);
        std::vector<float> scores(64);
        int                id;
        check(hipMemcpy(scores.data(), logits, 256, hipMemcpyDeviceToHost));
        check(hipMemcpy(&id, arg, 4, hipMemcpyDeviceToHost));
        require(id == int(std::max_element(scores.begin(), scores.end()) - scores.begin()), "argmax mismatch");
        ++checks;
    }
    auto saved = memory.alloc<float>(2048);
    check(hipMemcpy(saved, actual, 8192, hipMemcpyDeviceToDevice));
    mtp_rewind(h.get(), 2);
    mtp_step(h.get(), 9, 2, seed, actual, nullptr, nullptr);
    equal("rewind/catchup replay", actual, saved, 8192);
    require(g_mtp_step(h.get(), 9, 4, seed, actual, logits, arg) != 0, "gap accepted");
    ++checks;
    require(g_mtp_step(h.get(), 64, 3, seed, actual, logits, arg) != 0, "bad token accepted");
    ++checks;
    require(g_mtp_rewind(h.get(), 4) != 0, "forward rewind accepted");
    ++checks;
    mtp_reset(h.get(), 1);
    mtp_step(h.get(), 7, 1, seed, actual, logits, arg);
    check(hipMemcpy(saved, actual, 8192, hipMemcpyDeviceToDevice));
    auto token = memory.upload(std::vector<int>{ 7 });
    mtp_reset(h.get(), 1);
    mtp_step_device(h.get(), token, 1, seed, actual, logits, arg);
    equal("reset nonzero origin and device token", actual, saved, 8192);
    // A second history shares all weights, and exercises the optional head-norm
    // fallback. Its host-token path checks in-place device-token draft chaining.
    std::unique_ptr<MTPHandle> other(mtp_create(2));
    for (int r = 0; r < MTPMatrixCount; ++r) {
        mtp_set_matrix(other.get(), r, h->m[r]);
    }
    for (int r = 0; r < MTPHeadNorm; ++r) {
        mtp_set_vector(other.get(), r, h->v[r]);
    }
    mtp_finalize(other.get(), embed, head, h->v[MTPHeadNorm]);
    mtp_reset(other.get(), 1);
    auto refarg = memory.alloc<int>(1);
    mtp_step(other.get(), 7, 1, seed, ref, reflogits, refarg);
    equal("optional head norm fallback", actual, ref, 8192);
    int next;
    check(hipMemcpy(&next, refarg, 4, hipMemcpyDeviceToHost));
    // Actual chained passes, consuming the prior hidden and GPU argmax in place.
    mtp_step_device(h.get(), arg, 2, actual, actual, logits, arg);
    mtp_step(other.get(), next, 2, ref, ref, reflogits, refarg);
    equal("device autoregressive hidden", actual, ref, 8192);
    equal("device autoregressive logits", logits, reflogits, 256);
    require(g_mtp_step(other.get(), next, 3, ref, ref, reflogits, refarg) != 0, "capacity overrun accepted");
    ++checks;
    // Rewinding one handle must not mutate the other history or its scratch.
    mtp_reset(other.get(), 17);
    mtp_step(other.get(), 13, 17, seed, ref, reflogits, refarg);
    mtp_step_device(h.get(), arg, 3, actual, actual, logits, arg);
    finite(actual, 2048);
    finite(logits, 64);
    mtp_sync(h.get());
    batch_test(h.get(), memory);
    stats_test(h.get(), memory);
    shortlist_test(h.get(), memory);
}
}  // namespace

int main() {
    try {
        bf16_test();
        pipeline_test();
        std::printf("MTP synthetic: %d checks passed (bit-exact differential, origin, replay, device chain)\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "mtp_test: %s\n", e.what());
        return 1;
    }
}
