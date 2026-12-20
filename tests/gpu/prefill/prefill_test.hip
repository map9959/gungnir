// Reuse the nonzero native-GGUF fixture and bytewise comparator from M4.
// This fixture owns independent canonical M3 state and shares only weights.
#define main unused_m4_trunk_test_main
#include "../decode/m4_trunk_test.hip"
#undef main
#include "prefill.hpp"

#include <dlfcn.h>

// Independent serial operator traversal, with a residual readout after EVERY
// layer. No M4 projections or prefill helpers are used by this oracle.
void serial_layer_trace(Fixture & f, int token, int position, float * trace, int trace_rows) {
    auto b = f.single->b;
    embedding(f.single->embedding, token, b->x);
    auto mm = [&](Matrix w, const float * x, float * y) {
        if (w.type == 0) {
            matvec_f32_hip(w, x, y);
        } else {
            quantize_q8_1_hip(x, b->quant, b->scale, b->sum, w.cols, 1);
            matvec_q8_1_hip(w, b->quant, b->scale, b->sum, y, nullptr, 1, false);
        }
    };
    for (int index = 0; index < 40; ++index) {
        auto & l = f.single->layer[index];
        auto   v = [&](int r) {
            return static_cast<float *>(l.v[r]);
        };
        rms_norm_hip(b->x, v(AttnNorm), b->norm, 2048, 1.e-6f);
        if (l.attention) {
            mm(l.m[Q], b->norm, b->qkv);
            mm(l.m[K], b->norm, b->key);
            mm(l.m[V], b->norm, b->value);
            attention_step_hip({}, b->qkv, b->key, b->value, v(QueryNorm), v(KeyNorm), position, 256, l.v[KeyCache],
                               l.v[ValueCache], b->mixed, f.single->workspace, 1.e-6f);
        } else {
            mm(l.m[Qkv], b->norm, b->qkv);
            mm(l.m[GateZ], b->norm, b->z);
            mm(l.m[Alpha], b->norm, b->alpha);
            mm(l.m[Beta], b->norm, b->beta);
            gdn_step_hip({}, b->qkv, b->z, b->alpha, b->beta, v(ConvWeight), v(Dt), v(Decay), v(SsmNorm),
                         v(ConvHistory), v(Recurrent), b->mixed, f.single->workspace, 1.e-6f);
        }
        mm(l.m[l.attention ? O : SOut], b->mixed, b->update);
        residual_add(b->x, b->update, 2048);
        rms_norm_hip(b->x, v(PostNorm), b->norm, 2048, 1.e-6f);
        mm(l.m[Router], b->norm, b->router);
        route_topk_hip_fused(b->router, b->ids, b->weights, 256, 8);
        quantize_q8_1_hip(b->norm, b->quant, b->scale, b->sum, 2048, 1);
        matvec_q8_1_hip(l.m[ExpertGate], b->quant, b->scale, b->sum, b->eg, b->ids, 8, false);
        matvec_q8_1_hip(l.m[ExpertUp], b->quant, b->scale, b->sum, b->eu, b->ids, 8, false);
        silu_product(b->eg, b->eu, b->ea, 4096);
        quantize_q8_1_hip(b->ea, b->quant, b->scale, b->sum, 512, 8);
        matvec_q8_1_hip(l.m[ExpertDown], b->quant, b->scale, b->sum, b->eo, b->ids, 8, true);
        mm(l.m[SharedGate], b->norm, b->sg);
        mm(l.m[SharedUp], b->norm, b->su);
        silu_product(b->sg, b->su, b->sa, 512);
        mm(l.m[SharedDown], b->sa, b->so);
        mm(l.m[SharedRouter], b->norm, b->gate);
        combine_experts_hip(b->x, b->eo, b->weights, b->so, b->gate, 2048, 8);
        ck(hipMemcpyAsync(trace + (size_t(index) * trace_rows + position) * 2048, b->x, 2048 * sizeof(float),
                          hipMemcpyDeviceToDevice));
    }
}

void projection_tests(Fixture & f) {
    auto x     = f.mem.alloc<float>(64 * 8 * 2048);
    auto q     = f.mem.alloc<int8_t>(64 * 8 * 2048);
    auto scale = f.mem.alloc<float>(64 * 8 * 64), sum = f.mem.alloc<float>(64 * 8 * 64);
    auto y = f.mem.alloc<float>(64 * 8 * 513), ref = f.mem.alloc<float>(64 * 8 * 513);
    auto ids = f.mem.alloc<int>(64 * 8);
    auto map = f.mem.alloc<prefill::Routing>(1);
    fill_float<<<(64 * 8 * 2048 + 255) / 256, 256>>>(x, 64 * 8 * 2048, 1);
    for (int rows : { 1, 3, 15, 16, 17, 31, 32, 33, 63, 64 }) {
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<int> host(rows * 8);
            for (int t = 0; t < rows; ++t) {
                for (int s = 0; s < 8; ++s) {
                    host[t * 8 + s] = mode == 0 ? (s + t) % 8 : mode == 1 ? (t * 8 + s) % 256 : (t * 3 + s * 17) % 256;
                }
            }
            ck(hipMemcpy(ids, host.data(), host.size() * 4, hipMemcpyHostToDevice));
            prefill::compact(ids, rows, map);
            prefill::Routing routed;
            ck(hipMemcpy(&routed, map, sizeof(routed), hipMemcpyDeviceToHost));
            std::vector<int> seen(rows * 8);
            for (int e = 0; e < 256; ++e) {
                need(routed.count[e] <= rows, "expert consumers bound");
                for (int i = 0; i < routed.count[e]; ++i) {
                    int c = routed.consumer[e][i];
                    need(c >= 0 && c < rows * 8 && host[c] == e, "expert consumer identity");
                    ++seen[c];
                }
            }
            for (int count : seen) {
                need(count == 1, "expert union coverage");
            }
            for (int type : { 8, 12, 13, 14 }) {
                for (int down = 0; down < 2; ++down) {
                    const int cols = down ? 512 : 2048, outputs = 7;
                    Matrix    w = f.matrix(type, cols, outputs, 256);
                    quantize_q8_1_hip(x, q, scale, sum, cols, rows * (down ? 8 : 1));
                    prefill::project(w, q, scale, y, rows, map, down);
                    for (int t = 0; t < rows; ++t) {
                        const size_t base = size_t(t) * (down ? 8 : 1) * cols;
                        matvec_q8_1_hip(w, q + base, scale + base / 32, sum + base / 32, ref + t * 8 * outputs,
                                        ids + t * 8, 8, down);
                    }
                    compare(y, ref, rows * 8 * outputs * 4, "native union vs canonical T1");
                }
                Matrix w = f.matrix(type, 2048, 513);
                quantize_q8_1_hip(x, q, scale, sum, 2048, rows);
                prefill::project(w, q, scale, y, rows);
                for (int t = 0; t < rows; ++t) {
                    matvec_q8_1_hip(w, q + t * 2048, scale + t * 64, sum + t * 64, ref + t * 513, nullptr, 1, false);
                }
                compare(y, ref, rows * 513 * 4, "native dense vs canonical T1");
            }
        }
        Matrix w = f.matrix(0, 2048, 33);
        prefill::project_f32(w, x, y, rows);
        for (int t = 0; t < rows; ++t) {
            matvec_f32_hip(w, x + t * 2048, ref + t * 33);
        }
        compare(y, ref, rows * 33 * 4, "F32 rows vs canonical T1");
        prefill::norm_rows(x, f.ones, y, rows);
        // y/ref allocation is sufficient for 64*2048 floats.
        for (int t = 0; t < rows; ++t) {
            rms_norm_hip(x + t * 2048, f.ones, ref + t * 2048, 2048, 1.e-6f);
        }
        compare(y, ref, rows * 2048 * 4, "RMS rows vs canonical T1");
        std::printf("projection/norm bitexact rows=%d all native types, union overlap modes\n", rows);
    }
}

void dense_dispatch_tests(Fixture & f) {
    using Project = decltype(&prefill::project);
    void * handle = dlopen(GUNGNIR_TEST_PREFILL_LIBRARY, RTLD_NOW | RTLD_LOCAL);
    need(handle != nullptr, "prefill DSO load failed");
    auto selected =
        reinterpret_cast<Project>(dlsym(handle, "_ZN7gungnir7prefill7projectENS_6MatrixEPKaPKfPfiPKNS0_7RoutingEb"));
    Dl_info info{};
    need(selected && dladdr(reinterpret_cast<void *>(selected), &info) &&
             !strcmp(info.dli_fname, GUNGNIR_TEST_PREFILL_LIBRARY),
         "prefill dispatch binding mismatch");
    printf("BINDING prefill::project %s\n", info.dli_fname);
    const auto resource = prefill::dense_q8_resources();
    printf("RESOURCE dense_q8 threads=%d registers=%d shared=%zu local=%zu blocks_per_HIP_unit=%d\n", resource.threads,
           resource.registers, resource.shared_bytes, resource.local_bytes, resource.blocks_per_hip_unit);
    need(resource.threads == 512 && resource.local_bytes == 0 && resource.shared_bytes <= 65536 &&
             resource.blocks_per_hip_unit > 0,
         "invalid selected WMMA resources");
    int checks = 0, accelerated = 0;
    for (auto shape : std::vector<std::pair<int, int>>{
             { 2048, 7    },
             { 2048, 513  },
             { 2048, 8192 },
             { 2048, 8193 },
             { 2048, 4096 },
             { 2048, 512  },
             { 4096, 2048 },
             { 512,  2048 }
    }) {
        const int          k = shape.first, n = shape.second;
        Matrix             w      = f.matrix(8, k, n);
        auto               x      = f.mem.alloc<float>(64 * k);
        auto               q      = f.mem.alloc<int8_t>(64 * k);
        auto               scales = f.mem.alloc<float>(64 * k / 32), sums = f.mem.alloc<float>(64 * k / 32);
        auto               actual = f.mem.alloc<float>(64 * n + 16), expected = f.mem.alloc<float>(64 * n);
        std::vector<float> input(64 * k);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = float(int((i * 7919 + 17) % 20001) - 10000) * .0007f;
        }
        std::fill_n(input.begin(), 32, 0.f);
        for (int i = 32; i < 64; ++i) {
            input[i] = (i % 2 ? 1.f : -1.f) * 0x1p-24f;
        }
        ck(hipMemcpy(x, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
        quantize_q8_1_hip(x, q, scales, sums, k, 64);
        for (int rows : { 1, 2, 3, 15, 16, 17, 31, 32, 33, 63, 64 }) {
            const bool fast = k >= 2048 && n <= 8192 && rows >= 2 && rows <= 32;
            need(prefill::dense_q8_uses_wmma(w, rows) == fast, "dense dispatch policy mismatch");
            prefill::Routing map{};
            need(!prefill::dense_q8_uses_wmma(w, rows, &map), "expert dispatch selected WMMA");
            ck(hipMemset(actual, 0x5a, (64 * n + 16) * sizeof(float)));
            selected(w, q, scales, actual, rows, nullptr, false);
            for (int t = 0; t < rows; ++t) {
                matvec_q8_1_hip(w, q + t * k, scales + t * k / 32, sums + t * k / 32, expected + t * n, nullptr, 1,
                                false);
            }
            compare(actual, expected, size_t(rows) * n * sizeof(float), "compiled dense dispatch vs canonical T1");
            std::vector<unsigned> guards(size_t(64 - rows) * n + 16);
            ck(hipMemcpy(guards.data(), actual + size_t(rows) * n, guards.size() * sizeof(unsigned),
                         hipMemcpyDeviceToHost));
            for (unsigned guard : guards) {
                need(guard == 0x5a5a5a5a, "dense dispatch wrote inactive output");
            }
            ++checks;
            accelerated += fast;
            printf("DISPATCH K=%d N=%d rows=%d wmma=%d bitexact=1 guards=1\n", k, n, rows, int(fast));
        }
    }
    printf("PASS compiled dense dispatch checks=%d wmma=%d native=%d\n", checks, accelerated, checks - accelerated);
    dlclose(handle);
}

void trunk_tests(Fixture & f) {
    auto hidden = f.mem.alloc<float>(65 * 2048), expected = f.mem.alloc<float>(65 * 2048);
    auto logits = f.mem.alloc<float>(248320), reference = f.mem.alloc<float>(248320);
    auto top   = f.mem.alloc<int>(1);
    auto trace = f.mem.alloc<float>(40 * 3 * 2048), expected_trace = f.mem.alloc<float>(40 * 3 * 2048);
    for (int block : { 16, 32, 64 }) {
        auto h = prefill_create(256, block);
        try {
            for (int i = 0; i < 40; ++i) {
                auto & l = f.multi->layer[i];
                prefill_layer(h, i, l.attention);
                for (int r = 0; r < MKMatrixCount; ++r) {
                    if (l.m[r].data) {
                        prefill_matrix(h, i, r, l.m[r]);
                    }
                }
                for (int r = 0; r < MKVectorCount; ++r) {
                    if (l.v[r]) {
                        prefill_vector(h, i, r, l.v[r]);
                    }
                }
            }
            prefill_finalize(h, f.multi->embedding, f.multi->head, f.ones);
            for (auto s : f.s3) {
                ck(hipMemset(s.p, 0, s.n));
            }
            for (auto s : f.s4) {
                ck(hipMemset(s.p, 0, s.n));
            }
            for (auto s : f.s1) {
                ck(hipMemset(s.p, 0, s.n));
            }
            int base = 0;
            for (int n : { 3, block + 1, 2 }) {
                std::vector<int> tokens(n);
                for (int t = 0; t < n; ++t) {
                    tokens[t] = 17 + (base + t) * 11;
                }
                prefill_run(h, tokens.data(), n, base, hidden, logits, base == 0 ? trace : nullptr);
                if (base == 0) {
                    for (int t = 0; t < n; ++t) {
                        serial_layer_trace(f, tokens[t], t, expected_trace, n);
                    }
                    compare(trace, expected_trace, 40 * n * 2048 * 4, "all 40 synthetic layer residuals");
                }
                for (int t = 0; t < n; ++t) {
                    mk_step(f.m3, tokens[t], base + t, reference, top);
                    mk_copy_hidden(f.m3, expected + t * 2048);
                }
                compare(hidden, expected, n * 2048 * 4, "full prefill hidden vs M3");
                compare(logits, reference, 248320 * 4, "final logits vs M3");
                for (size_t j = 0; j < f.s3.size(); ++j) {
                    compare(f.s3[j].p, f.s4[j].p, f.s3[j].n, "final GDN/history/KV vs M3");
                }
                base += n;
            }
            snapshot(f.s4, true);
            int token = 1;
            need(g_prefill_run(h, &token, 1, base + 1, hidden, logits, nullptr) == -1, "noncontiguous accepted");
            token = 248320;
            need(g_prefill_run(h, &token, 1, base, hidden, logits, nullptr) == -1, "invalid token accepted");
            for (auto s : f.s4) {
                compare(s.p, s.saved, s.n, "invalid request mutated state");
            }
            prefill_reset(h, 256);
            token = 1;
            need(g_prefill_run(h, &token, 1, 256, hidden, logits, nullptr) == -1, "capacity exceeded accepted");
            for (auto s : f.s4) {
                compare(s.p, s.saved, s.n, "metadata reset mutated state");
            }
            std::printf("full trunk bitexact block=%d prefix/partial/final-state/KV/capacity\n", block);
            prefill_destroy(h);
        } catch (...) {
            prefill_destroy(h);
            throw;
        }
    }
}

int main() {
    try {
        Fixture f;
        projection_tests(f);
        dense_dispatch_tests(f);
        trunk_tests(f);
        std::puts("prefill synthetic GPU tests passed");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "prefill test: %s\n", e.what());
        return 1;
    }
}
