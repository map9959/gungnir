// White-box norm/resource checks plus complete M3 attention/cache differential.
#include "../../../src/decode/m4_attention.hip"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#ifdef GUNGNIR_COMPILED_ATTENTION
#    include <dlfcn.h>
#endif
using namespace gungnir;

namespace {
void ck(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

struct Memory {
    std::vector<void *> owned;

    template <class T> T * alloc(size_t n) {
        T * p;
        ck(hipMalloc(&p, n * sizeof(T)));
        owned.push_back(p);
        return p;
    }

    ~Memory() {
        for (auto p : owned) {
            (void) hipFree(p);
        }
    }
};

template <class T> void upload(T * p, const std::vector<T> & x) {
    ck(hipMemcpy(p, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice));
}

template <class T> void same(T * a, T * b, size_t n, const char * name) {
    std::vector<T> x(n), y(n);
    ck(hipMemcpy(x.data(), a, n * sizeof(T), hipMemcpyDeviceToHost));
    ck(hipMemcpy(y.data(), b, n * sizeof(T), hipMemcpyDeviceToHost));
    if (memcmp(x.data(), y.data(), n * sizeof(T))) {
        throw std::runtime_error(name);
    }
}
}  // namespace

int main(int argc, char ** argv) {
    try {
        auto attention = &m4::attention_batch;
#ifdef GUNGNIR_COMPILED_ATTENTION
        auto retained       = attention;
        auto load_attention = [](const char * path) {
            void * handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            if (!handle) {
                throw std::runtime_error(dlerror());
            }
            auto fn = reinterpret_cast<decltype(attention)>(
                dlsym(handle, "_ZN7gungnir2m415attention_batchEPKfS2_S2_S2_S2_iiiPvS3_PfS4_S4_fP12ihipStream_t"));
            Dl_info info{};
            if (!fn || !dladdr(reinterpret_cast<void *>(fn), &info) || strcmp(info.dli_fname, path)) {
                throw std::runtime_error("compiled attention binding mismatch");
            }
            printf("BINDING attention_batch %s\n", info.dli_fname);
            return fn;
        };
        attention = load_attention(GUNGNIR_TEST_LIBRARY);
        if (argc == 2) {
            retained = load_attention(argv[1]);
        }
#else
        (void) argc;
        (void) argv;
#endif
        constexpr int                         cap = 2304;
        Memory                                m;
        std::mt19937                          rng(412791);
        std::uniform_real_distribution<float> dist(-3.f, 3.f);
        auto                                  random = [&](size_t n) {
            std::vector<float> x(n);
            for (auto & v : x) {
                v = dist(rng);
            }
            return x;
        };
        auto   q = m.alloc<float>(4 * 8192), k = m.alloc<float>(4 * 512), v = m.alloc<float>(4 * 512);
        auto   qw = m.alloc<float>(256), kw = m.alloc<float>(256);
        auto   oa = m.alloc<float>(4 * 4096), ob = m.alloc<float>(4 * 4096);
        auto   wa   = m.alloc<float>(attention_workspace_floats({}, cap));
        auto   wb   = m.alloc<float>(attention_workspace_floats({}, cap));
        auto   norm = m.alloc<float>(4 * 4608), ref = m.alloc<float>(4 * 4608);
        size_t nc = size_t(2) * cap * 256;
        auto   ka = m.alloc<__half>(nc), kb = m.alloc<__half>(nc), va = m.alloc<__half>(nc), vb = m.alloc<__half>(nc);
        upload(qw, random(256));
        upload(kw, random(256));
        hipFuncAttributes attr{};
        ck(hipFuncGetAttributes(&attr, reinterpret_cast<const void *>(m4::batch_head_norm)));
        int blocks = 0;
        ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, m4::batch_head_norm, 256, 0));
        if (blocks <= 0) {
            throw std::runtime_error("invalid norm occupancy");
        }
        printf("RESOURCE norm registers=%d shared=%zu local=%zu blocks_per_CU=%d\n", attr.numRegs, attr.sharedSizeBytes,
               attr.localSizeBytes, blocks);
        int cases = 0;
        for (int base : { 0, 1, 127, 254, 255, 256, 511, 512, 767, 1023, 2047 }) {
            for (int rows = 1; rows <= 4; ++rows) {
                upload(q, random(4 * 8192));
                upload(k, random(4 * 512));
                upload(v, random(4 * 512));
                std::vector<__half> keys(nc), values(nc);
                for (int h = 0; h < 2; ++h) {
                    for (int t = 0; t < cap; ++t) {
                        for (int d = 0; d < 256; ++d) {
                            size_t i  = (size_t(h) * cap + t) * 256 + d;
                            keys[i]   = t < base ? __float2half(dist(rng)) : __ushort_as_half(0x7e00);
                            values[i] = t < base ? __float2half(dist(rng)) : __ushort_as_half(0x7e00);
                        }
                    }
                }
                upload(ka, keys);
                upload(kb, keys);
                upload(va, values);
                upload(vb, values);
                m4::batch_head_norm<<<dim3(18, rows), 256>>>(q, k, qw, kw, norm, 1.e-6f);
                for (int t = 0; t < rows; ++t) {
                    for (int h = 0; h < 18; ++h) {
                        rms_norm_hip(h < 16 ? q + t * 8192 + 2 * h * 256 : k + t * 512 + (h - 16) * 256,
                                     h < 16 ? qw : kw, ref + t * 4608 + h * 256, 256, 1.e-6f);
                    }
                }
                same(norm, ref, rows * 4608, "norm mismatch");
                auto run = [&](bool candidate, hipStream_t stream = nullptr) {
                    if (candidate) {
                        attention(q, k, v, qw, kw, rows, base, cap, kb, vb, ob, wb, norm, 1.e-6f, stream);
                    } else {
                        for (int t = 0; t < rows; ++t) {
                            attention_step_hip({}, q + t * 8192, k + t * 512, v + t * 512, qw, kw, base + t, cap, ka,
                                               va, oa + t * 4096, wa, 1.e-6f, stream);
                        }
                    }
                };
                run(false);
                run(true);
                same(oa, ob, rows * 4096, "output mismatch");
                same(ka, kb, nc, "key cache mismatch");
                same(va, vb, nc, "value cache mismatch");
                std::vector<float> output(rows * 4096);
                ck(hipMemcpy(output.data(), ob, output.size() * 4, hipMemcpyDeviceToHost));
                for (float x : output) {
                    if (!std::isfinite(x)) {
                        throw std::runtime_error("poison leaked");
                    }
                }
                upload(q, random(4 * 8192));
                upload(k, random(4 * 512));
                upload(v, random(4 * 512));
                ++base;
                run(false);
                run(true);
                --base;
                same(oa, ob, rows * 4096, "replay output mismatch");
                same(ka, kb, nc, "replay key cache mismatch");
                same(va, vb, nc, "replay value cache mismatch");
                if (base == 0) {
                    hipStream_t stream;
                    ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
                    for (int candidate = 0; candidate < 2; ++candidate) {
                        hipGraph_t graph;
                        ck(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                        run(candidate, stream);
                        ck(hipStreamEndCapture(stream, &graph));
                        size_t nodes = 0;
                        ck(hipGraphGetNodes(graph, nullptr, &nodes));
                        if (nodes != size_t(candidate ? 1 + 4 * rows : 22 * rows)) {
                            throw std::runtime_error("unexpected graph nodes");
                        }
                        ck(hipGraphDestroy(graph));
                    }
                    ck(hipStreamDestroy(stream));
                }
                ++cases;
            }
        }
        printf("PASS all %d attention + norm + poisoned future KV + replay cases\n", cases);
        // Compare device-position verification with consecutive single-token calls.
        // Cross both the 20-split rounding boundary and the 16-token LDS tile size.
        auto             positions = m.alloc<int>(cap);
        std::vector<int> pos(cap);
        for (int i = 0; i < cap; ++i) {
            pos[i] = i;
        }
        upload(positions, pos);
        auto partials = m.alloc<float>(20 * 4 * 16 * 258);
        int  failures = 0;
        for (bool q8 : { false, true }) {
            auto split = [&](int base, int offset, int rows, float * out) {
                m4::attention_batch_splitkv_dev(q + offset * 8192, k + offset * 512, v + offset * 512, qw, kw, rows,
                                                positions + base + offset, cap, ka, va, out + offset * 4096, nullptr,
                                                nullptr, nullptr, partials, norm, q8);
                ck(hipGetLastError());
            };
            // Populate a valid history in the actual cache format.
            for (int i = 0; i < 324; i += 4) {
                upload(k, random(4 * 512));
                upload(v, random(4 * 512));
                split(i, 0, 4, oa);
            }
            for (int base : { 17, 18, 19, 20, 317, 318, 319, 320 }) {
                for (int rows = 2; rows <= 4; ++rows) {
                    upload(q, random(4 * 8192));
                    upload(k, random(4 * 512));
                    upload(v, random(4 * 512));
                    for (int r = 0; r < rows; ++r) {
                        split(base, r, 1, oa);
                    }
                    split(base, 0, rows, ob);
                    std::vector<float> solo(rows * 4096), multi(rows * 4096);
                    ck(hipMemcpy(solo.data(), oa, solo.size() * sizeof(float), hipMemcpyDeviceToHost));
                    ck(hipMemcpy(multi.data(), ob, multi.size() * sizeof(float), hipMemcpyDeviceToHost));
                    for (size_t i = 0; i < solo.size(); ++i) {
                        if (!std::isfinite(solo[i]) || solo[i] != multi[i]) {
                            fprintf(stderr, "split KV q8=%d base=%d rows=%d index=%zu solo=%a multi=%a\n", q8, base,
                                    rows, i, solo[i], multi[i]);
                            ++failures;
                            break;
                        }
                    }
                }
            }
        }
        if (failures) {
            throw std::runtime_error("split KV verification differs from solo attention");
        }
        printf("PASS split KV solo vs verification (FP16 and Q8)\n");
#ifdef GUNGNIR_COMPILED_ATTENTION
        if (argc == 2) {
            std::vector<__half> initial(nc);
            for (auto & x : initial) {
                x = __float2half(dist(rng));
            }
            upload(ka, initial);
            upload(kb, initial);
            upload(va, initial);
            upload(vb, initial);
            hipEvent_t begin, end;
            ck(hipEventCreate(&begin));
            ck(hipEventCreate(&end));
            for (int base : { 16, 128, 512, 1024 }) {
                for (int rows : { 1, 2, 4 }) {
                    for (int repeat = 0; repeat < 3; ++repeat) {
                        for (int arm = 0; arm < 2; ++arm) {
                            bool candidate = bool(arm ^ (repeat % 2));
                            auto fn        = candidate ? attention : retained;
                            auto call      = [&]() {
                                fn(q, k, v, qw, kw, rows, base, cap, candidate ? kb : ka, candidate ? vb : va,
                                   candidate ? ob : oa, candidate ? wb : wa, norm, 1.e-6f, nullptr);
                            };
                            for (int warm = 0; warm < 5; ++warm) {
                                call();
                            }
                            ck(hipEventRecord(begin));
                            for (int i = 0; i < 100; ++i) {
                                call();
                            }
                            ck(hipEventRecord(end));
                            ck(hipEventSynchronize(end));
                            float ms;
                            ck(hipEventElapsedTime(&ms, begin, end));
                            printf(
                                "{\"type\":\"attention_pair\",\"base\":%d,\"rows\":%d,\"repeat\":%d,"
                                "\"candidate\":%s,\"gpu_us_per_call\":%.6f}\n",
                                base, rows, repeat, candidate ? "true" : "false", ms * 10.f);
                        }
                        same(oa, ob, rows * 4096, "paired timing output mismatch");
                        same(ka, kb, nc, "paired timing key cache mismatch");
                        same(va, vb, nc, "paired timing value cache mismatch");
                    }
                }
            }
            ck(hipEventDestroy(begin));
            ck(hipEventDestroy(end));
        }
#endif
    } catch (const std::exception & e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
