// Standalone white-box differential test: compile this TU (which includes the
// implementation) with ops, mixers, hip_quant, hip_f32, hip_mixers, hip_attention.
// Define GUNGNIR_MK_RESOURCE_PROBE and link megakernel.hip separately to query
// the production TU; LLVM can choose different inlining in the white-box TU.
#ifdef GUNGNIR_MK_RESOURCE_PROBE
#    include "../../../src/decode/megakernel.hpp"

#    include <cstdio>
#    include <exception>

int main() {
    try {
        auto * h = gungnir::mk_create(2048);
        auto   r = gungnir::mk_resources(h);
        std::printf(
            "production resources: blocks=%d threads=%d blocks_per_cu=%d cu=%d registers=%d shared=%zu local=%zu\n",
            r.blocks, r.threads, r.blocks_per_cu, r.compute_units, r.registers, r.shared_bytes, r.local_bytes);
        r = gungnir::mk_profile_resources(h);
        std::printf("profile resources: blocks=%d threads=%d registers=%d shared=%zu local=%zu\n", r.blocks, r.threads,
                    r.registers, r.shared_bytes, r.local_bytes);
        gungnir::mk_destroy(h);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
#else
#    include "../../../src/decode/megakernel.hip"

#    include <cstdio>
#    include <cstdlib>
#    include <cstring>
#    include <random>
#    include <vector>

using namespace gungnir;

namespace {
// Rejected single-CTA experiment retained for reproducible exact/performance
// comparison. Logical F32 reductions and expert-lane routing are unchanged.
__device__ void router_local(Matrix w, Buffers * b, float * s) {
    if (blockIdx.x != 0) {
        return;
    }
    const int group = threadIdx.x / 256, tid = threadIdx.x % 256;
    for (int base = 0; base < 256; base += 4) {
        const int row = base + group;
        float     sum = 0;
        for (int pair = tid; pair < 1024; pair += 256) {
            const float * p = static_cast<const float *>(w.data) + size_t(row) * 2048 + 2 * pair;
            sum             = fmaf(p[0], b->norm[2 * pair], sum);
            sum             = fmaf(p[1], b->norm[2 * pair + 1], sum);
        }
        sum = subgroup_reduce(sum, 256, s);
        if (!tid) {
            b->router[row] = sum;
        }
    }
    __syncthreads();
    routing(b);
}

__global__ void quant_projection(Matrix w, Buffers * b, float * y, bool expert, bool separate) {
    __shared__ float s[32];
    mm(w, b->norm, y, b, s, expert, separate);
}

__global__ void fixed_f32_projection(Matrix w, Buffers * b, float * y) {
    __shared__ float s[32];
    mm_fixed<0, 2048, 32>(w, b->norm, y, b, s);
}

// Independent scalar reference for the former recurrent-column arithmetic.
__global__ void gdn_scalar_reference(const float * alpha,
                                     const float * beta,
                                     const float * dt,
                                     const float * decay,
                                     float *       out) {
    const int   h = threadIdx.x;
    const float a = alpha[h] + dt[h], sp = a > 20 ? a : logf(1.f + expf(a));
    out[h]      = expf(sp * decay[h]);
    out[32 + h] = 1.f / (1.f + expf(-beta[h]));
}

__global__ void exercise(Device * d, int mode, Matrix w, int pos) {
    __shared__ float s[32];
    if (blockIdx.x == 0) {
        for (unsigned i = threadIdx.x; i < gridDim.x; i += NT) {
            d->arrivals[i] = 0;
        }
    }
    cooperative_groups::this_grid().sync();
    Grid grid{ d->arrivals };
    auto b = d->b;
    if (mode == 0) {
        if (blockIdx.x == 0) {
            norm(b->x, d->outputnorm, nullptr, b->norm, 2048, 1024, 1.e-6f, 1, s);
        }
        grid.sync();
        quantize(b->norm, 2048, b);
        grid.sync();
        mm(w, b->norm, b->eg, b, s);
        grid.sync();
    } else if (mode == 1 || mode == 14) {
        const auto & l = d->layer[0];
        if (mode == 14) {
            mm_fixed<0, 2048, 32, false, false, 1>(l.m[Alpha], b->norm, b->alpha, b, s, static_cast<float *>(l.v[Dt]),
                                                   static_cast<float *>(l.v[Decay]));
            mm_fixed<0, 2048, 32, false, false, 2>(l.m[Beta], b->norm, b->beta, b, s);
        } else if (blockIdx.x == 0 && threadIdx.x < 32) {
            // The raw-input GDN fixture bypasses projections: provide their new
            // transformed handoff without changing the independent M2 inputs.
            const int   h  = threadIdx.x;
            const float a  = b->alpha[h] + static_cast<float *>(l.v[Dt])[h];
            const float sp = a > 20 ? a : logf(1.f + expf(a));
            b->alpha[h]    = expf(sp * static_cast<float *>(l.v[Decay])[h]);
            b->beta[h]     = 1.f / (1.f + expf(-b->beta[h]));
        }
        grid.sync();
        gdn(d->layer[0], b, grid, s);
    } else if (mode == 2) {
        attention(d->layer[0], d, pos, grid, s);
    } else if (mode == 3) {
        routing(b);
        grid.sync();
        combine(b);
        grid.sync();
    } else if (mode == 5) {
        mm(w, b->norm, b->eg, b, s);
        grid.sync();
    } else if (mode == 7 || mode == 8 || mode == 12 || mode == 13) {
        for (int repeat = 0; repeat < (pos ? pos : 1); ++repeat) {
            if (mode == 8) {
                norm_quant<true>(b, d->outputnorm, s);
            } else if (mode == 12) {
                norm_quant<false>(b, d->outputnorm, s);
            } else {
                if (mode == 7) {
                    for (int i = blockIdx.x * NT + threadIdx.x; i < 2048; i += gridDim.x * NT) {
                        b->x[i] += b->update[i];
                    }
                    grid.sync();
                }
                if (!blockIdx.x) {
                    norm(b->x, d->outputnorm, nullptr, b->norm, 2048, 1024, 1.e-6f, 1, s);
                }
                grid.sync();
                quantize(b->norm, 2048, b);
            }
            grid.sync();
        }
    } else if (mode == 9 || mode == 10 || mode == 11) {
        for (int repeat = 0; repeat < (pos ? pos : 1); ++repeat) {
            Matrix shared = w;
            shared.rows   = 1;
            if (mode == 11) {
                router_handoff(w, shared, b, s, d->arrivals, repeat);
                quantize(b->norm, 2048, b);
                grid.sync();
                continue;
            }
            if (mode == 10) {
                router_local(w, b, s);
            } else {
                mm(w, b->norm, b->router, b, s);
            }
            mm(shared, b->norm, b->gate, b, s);
            quantize(b->norm, 2048, b);
            grid.sync();
            if (mode == 9) {
                routing(b);
                grid.sync();
            }
        }
    } else if (mode == 6) {
        // Verify publication by every producer lane, including across the
        // block-local barrier preceding the leader's release RMW.
        const unsigned own  = blockIdx.x * NT + threadIdx.x;
        const unsigned peer = ((blockIdx.x + 1) % gridDim.x) * NT + threadIdx.x;
        for (int i = 0; i < 128; ++i) {
            d->scores[own] = float(i * NT + threadIdx.x);
            grid.sync();
            if (d->scores[peer] != float(i * NT + threadIdx.x)) {
                atomicAdd(&b->ids[0], 1);
            }
            grid.sync();
        }
    } else {
        for (int i = 0; i < 1000; ++i) {
            if (!threadIdx.x) {
                d->indices[blockIdx.x] = i;
            }
            grid.sync();
            for (unsigned j = threadIdx.x; j < gridDim.x; j += NT) {
                if (d->indices[j] != i) {
                    atomicAdd(&b->ids[0], 1);
                }
            }
            grid.sync();
        }
    }
}

// Compare fixed descriptor dispatch against the runtime descriptor reference.
// Both paths retain the serial expert/shared schedule and fused activation/Q8.
template <int Mode>
__global__ __launch_bounds__(NT) void down_pipeline(Layer *              layers,
                                                    Buffers *            b,
                                                    unsigned long long * arrivals,
                                                    unsigned long long * ticks,
                                                    int                  rows,
                                                    int                  format,
                                                    int                  count) {
    __shared__ float s[32];
    if (!blockIdx.x && !threadIdx.x) {
        *arrivals = 0;
    }
    cooperative_groups::this_grid().sync();
    Grid<Mode == 2> grid{ arrivals };
    grid.start(ticks);
    for (int step = 0; step < count; ++step) {
        grid.row(step);
        grid.mark(MKActivation);
        const Layer & l = layers[count == 1 ? format : int(step == 34 || step >= 38)];
        activation_quant(b->eg, b->eu, b->ea, 4096, b);
        grid.sync();
        grid.mark(MKExpertDown);
        if constexpr (Mode == 0) {
            mm(l.m[ExpertDown], b->ea, b->eo, b, s, true, true);
        } else {
            if (rows == 2048) {
                if (l.m[ExpertDown].type == 13) {
                    mm_fixed<13, 512, 2048, true, true>(l.m[ExpertDown], b->ea, b->eo, b, s);
                } else {
                    mm_fixed<14, 512, 2048, true, true>(l.m[ExpertDown], b->ea, b->eo, b, s);
                }
            } else {
                if (l.m[ExpertDown].type == 13) {
                    mm_fixed<13, 512, 2037, true, true>(l.m[ExpertDown], b->ea, b->eo, b, s);
                } else {
                    mm_fixed<14, 512, 2037, true, true>(l.m[ExpertDown], b->ea, b->eo, b, s);
                }
            }
        }
        grid.sync();
        grid.mark(MKActivation);
        activation_quant(b->sg, b->su, b->sa, 512, b);
        grid.sync();
        grid.mark(MKSharedDown);
        if constexpr (Mode == 0) {
            mm(l.m[SharedDown], b->sa, b->so, b, s);
        } else {
            if (rows == 2048) {
                mm_fixed<8, 512, 2048>(l.m[SharedDown], b->sa, b->so, b, s);
            } else {
                mm_fixed<8, 512, 2037>(l.m[SharedDown], b->sa, b->so, b, s);
            }
        }
        grid.sync();
        grid.mark(MKCombine);
        if (rows == 2048) {
            combine(b);
        }
        grid.sync();
    }
    grid.finish();
}

struct Memory {
    std::vector<void *> allocations;

    template <class T> T * alloc(size_t n) {
        T * p = nullptr;
        check(hipMalloc(&p, n * sizeof(T)));
        allocations.push_back(p);
        check(hipMemset(p, 0, n * sizeof(T)));
        return p;
    }

    ~Memory() {
        for (auto p : allocations) {
            (void) hipFree(p);
        }
    }
};

int failures = 0;

void equal(const char * tag, const float * a, const float * b, size_t n, float tol = 0.0f) {
    std::vector<float> x(n), y(n);
    check(hipMemcpy(x.data(), a, n * 4, hipMemcpyDeviceToHost));
    check(hipMemcpy(y.data(), b, n * 4, hipMemcpyDeviceToHost));
    size_t bad     = 0;
    float  maximum = 0;
    for (size_t i = 0; i < n; ++i) {
        const float diff = std::abs(x[i] - y[i]);
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])) {
            ++bad;
            maximum = INFINITY;
        } else if (tol == 0.0f ? std::memcmp(&x[i], &y[i], 4) != 0 : diff > tol) {
            ++bad;
            maximum = std::max(maximum, diff);
        } else {
            maximum = std::max(maximum, diff);
        }
    }
    std::printf("%s: %zu/%zu non-bitexact, max_abs=%g\n", tag, bad, n, maximum);
    failures += bad != 0;
}

void test_fixed_dispatch(const MKResources & resources) {
    Memory       mem;
    std::mt19937 rng(718);
    Layer        host[2]{};
    for (int format = 0; format < 2; ++format) {
        for (int shared = 0; shared < 2; ++shared) {
            const int                  type   = shared ? 8 : 13 + format;
            const int                  bytes  = type == 8 ? 34 : type == 13 ? 176 : 210;
            const int                  groups = type == 8 ? 16 : 2;
            const size_t               stride = size_t(2048) * groups * bytes;
            std::vector<unsigned char> data(stride * (shared ? 1 : 16));
            for (auto & value : data) {
                value = rng();
            }
            for (size_t offset = 0; offset < data.size(); offset += bytes) {
                const int scale          = type == 14 ? 208 : 0;
                data[offset + scale]     = 0;
                data[offset + scale + 1] = 0x18;
                if (type == 13) {
                    data[offset + 2] = 0;
                    data[offset + 3] = 0x14;
                }
            }
            auto weights = mem.alloc<unsigned char>(data.size());
            check(hipMemcpy(weights, data.data(), data.size(), hipMemcpyHostToDevice));
            host[format].m[shared ? SharedDown : ExpertDown] =
                Matrix{ weights, type, 512, 2048, shared ? 1 : 16, stride };
        }
    }
    auto         layers    = mem.alloc<Layer>(2);
    auto         b         = mem.alloc<Buffers>(1);
    auto         arrivals  = mem.alloc<unsigned long long>(1);
    auto         ticks     = mem.alloc<unsigned long long>(size_t(resources.blocks) * MKProfileRows * MKPhaseCount);
    const void * kernels[] = { reinterpret_cast<const void *>(down_pipeline<0>),
                               reinterpret_cast<const void *>(down_pipeline<1>),
                               reinterpret_cast<const void *>(down_pipeline<2>) };
    for (auto kernel : kernels) {
        int occupancy;
        check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel, NT, 0));
        require(occupancy * resources.compute_units >= resources.blocks, "fixed-dispatch test is not fully resident");
    }
    Buffers seed{};
    for (int slot = 0; slot < 8; ++slot) {
        seed.ids[slot]     = 15 - 2 * slot;
        seed.weights[slot] = (slot + 1) / 36.f;
    }
    for (int i = 0; i < 4096; ++i) {
        seed.eg[i] = i / 32 % 5 == 0 ? 0.f : (int(rng() % 2001) - 1000) / 700.f;
        seed.eu[i] = (int(rng() % 2001) - 1000) / 900.f;
    }
    for (int i = 0; i < 512; ++i) {
        seed.sg[i] = i / 32 % 3 == 0 ? 0.f : (int(rng() % 2001) - 1000) / 600.f;
        seed.su[i] = (int(rng() % 2001) - 1000) / 800.f;
    }
    seed.gate[0] = .375f;
    int  cases   = 0;
    auto run     = [&](int rows, int format, int count, int poison) {
        for (auto & layer : host) {
            layer.m[ExpertDown].rows = rows;
            layer.m[SharedDown].rows = rows;
        }
        check(hipMemcpy(layers, host, sizeof(host), hipMemcpyHostToDevice));
        memset(seed.eo, poison, sizeof(seed.eo));
        memset(seed.so, poison, sizeof(seed.so));
        memset(seed.quant, poison, sizeof(seed.quant));
        memset(seed.scales, poison, sizeof(seed.scales));
        Buffers reference;
        for (int mode = 0; mode < 3; ++mode) {
            check(hipMemcpy(b, &seed, sizeof(seed), hipMemcpyHostToDevice));
            void * args[] = { &layers, &b, &arrivals, &ticks, &rows, &format, &count };
            check(hipLaunchCooperativeKernel(kernels[mode], dim3(resources.blocks), dim3(NT), args, 0, nullptr));
            Buffers result;
            check(hipMemcpy(&result, b, sizeof(result), hipMemcpyDeviceToHost));
            if (!mode) {
                reference = result;
                continue;
            }
            require(!memcmp(reference.eo, result.eo, sizeof(result.eo)) &&
                            !memcmp(reference.so, result.so, sizeof(result.so)) &&
                            !memcmp(reference.x, result.x, sizeof(result.x)),
                        "fixed-dispatch output/weighted residual is not bitexact");
            require(!memcmp(reference.ea, result.ea, sizeof(result.ea)) &&
                            !memcmp(reference.sa, result.sa, sizeof(result.sa)),
                        "fixed-dispatch activation is not bitexact");
            require(!memcmp(reference.quant, result.quant, sizeof(result.quant)) &&
                            !memcmp(reference.scales, result.scales, sizeof(result.scales)),
                        "fixed-dispatch quant bytes/scales are not bitexact");
            ++cases;
        }
    };
    for (int poison : { 0xff, 0xa5 }) {
        for (int rows : { 2048, 2037 }) {
            for (int format : { 0, 1 }) {
                run(rows, format, 1, poison);
            }
        }
        run(2048, 0, 40, poison);
    }
    std::printf(
        "fixed dispatch: %d exact Q5/Q6/shared-Q8 cases, poison/reset/partial tiles, weighted 40-layer replay and "
        "profiling passed\n",
        cases);
    std::vector<float> floats(32 * 2048);
    for (auto & value : floats) {
        value = (int(rng() % 2001) - 1000) / 700.f;
    }
    for (auto & value : seed.norm) {
        value = (int(rng() % 2001) - 1000) / 900.f;
    }
    auto weights   = mem.alloc<float>(floats.size());
    auto reference = mem.alloc<float>(32);
    auto fixed     = mem.alloc<float>(32);
    check(hipMemcpy(weights, floats.data(), floats.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(b, &seed, sizeof(seed), hipMemcpyHostToDevice));
    Matrix w{ weights, 0, 2048, 32, 1, floats.size() * sizeof(float) };
    quant_projection<<<resources.blocks, NT>>>(w, b, reference, false, false);
    fixed_f32_projection<<<resources.blocks, NT>>>(w, b, fixed);
    check(hipGetLastError());
    equal("fixed F32 alpha/beta dispatch", fixed, reference, 32);
}
}  // namespace

int main() {
    try {
        Memory        mem;
        constexpr int capacity = 2048;
        MKHandle *    h        = mk_create(capacity);
        auto          r        = mk_resources(h);
        std::printf("decode resources: blocks=%d threads=%d blocks_per_cu=%d cu=%d registers=%d shared=%zu local=%zu\n",
                    r.blocks, r.threads, r.blocks_per_cu, r.compute_units, r.registers, r.shared_bytes, r.local_bytes);
        test_fixed_dispatch(r);
        int occ;
        check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, exercise, NT, 0));
        int blocks = std::min(r.blocks, occ * r.compute_units);
        require(blocks > 0, "test has zero occupancy");
        std::mt19937                          rng(42);
        std::uniform_real_distribution<float> random(-.25f, .25f);
        auto                                  fill = [&](float * p, size_t n, float bias = 0.f) {
            std::vector<float> v(n);
            for (float & x : v) {
                x = random(rng) + bias;
            }
            check(hipMemcpy(p, v.data(), n * 4, hipMemcpyHostToDevice));
        };
        Buffers * b = h->host.b;
        Buffers   initial{};
        for (float & x : initial.x) {
            x = random(rng);
        }
        for (float & x : initial.update) {
            x = random(rng);
        }
        for (float & x : initial.qkv) {
            x = random(rng);
        }
        for (float & x : initial.z) {
            x = random(rng);
        }
        for (float & x : initial.alpha) {
            x = random(rng);
        }
        for (float & x : initial.beta) {
            x = random(rng);
        }
        for (float & x : initial.key) {
            x = random(rng);
        }
        for (float & x : initial.value) {
            x = random(rng);
        }
        for (float & x : initial.router) {
            x = random(rng);
        }
        for (float & x : initial.eo) {
            x = random(rng);
        }
        for (float & x : initial.so) {
            x = random(rng);
        }
        initial.gate[0] = .2f;
        auto reset      = [&] {
            check(hipMemcpy(b, &initial, sizeof(initial), hipMemcpyHostToDevice));
        };
        reset();
        float * weight = mem.alloc<float>(2048);
        fill(weight, 2048, 1);
        h->host.outputnorm = weight;
        auto launch        = [&](int mode, Matrix w = Matrix{}, int pos = 0) {
            check(hipMemcpy(h->device, &h->host, sizeof(Device), hipMemcpyHostToDevice));
            void * args[] = { &h->device, &mode, &w, &pos };
            check(hipLaunchCooperativeKernel(reinterpret_cast<const void *>(exercise), dim3(blocks), dim3(NT), args, 0,
                                                    nullptr));
            check(hipDeviceSynchronize());
        };
        auto benchmark = [&](const char * tag, int mode, Matrix w, int pos) {
            launch(mode, w, pos);
            hipEvent_t start, stop;
            check(hipEventCreate(&start));
            check(hipEventCreate(&stop));
            float         samples[5];
            constexpr int repetitions = 32;
            for (float & sample : samples) {
                check(hipEventRecord(start));
                for (int i = 0; i < repetitions; ++i) {
                    void * args[] = { &h->device, &mode, &w, &pos };
                    check(hipLaunchCooperativeKernel(reinterpret_cast<const void *>(exercise), dim3(blocks), dim3(NT),
                                                     args, 0, nullptr));
                }
                check(hipEventRecord(stop));
                check(hipEventSynchronize(stop));
                check(hipEventElapsedTime(&sample, start, stop));
                sample *= 1000.f / repetitions;
            }
            std::sort(samples, samples + 5);
            std::printf("phase_bench %s position=%d blocks=%d median_us=%.3f min_us=%.3f max_us=%.3f\n", tag, pos,
                        blocks, samples[2], samples[0], samples[4]);
            check(hipEventDestroy(start));
            check(hipEventDestroy(stop));
        };
        float *refnorm = mem.alloc<float>(2048), *refout = mem.alloc<float>(16384),
              *work    = mem.alloc<float>(4096 + 16 * capacity);
        int8_t * q     = mem.alloc<int8_t>(4096);
        float *  scale = mem.alloc<float>(128), *sum = mem.alloc<float>(128);

        // Optional captured pairs are 2048 residual floats followed by the
        // corresponding 2048 real model norm weights, with no header.
        struct NormCapture {
            float x[2048], weight[2048];
        };

        std::vector<NormCapture> captures;
        if (const char * path = std::getenv("GUNGNIR_MK_NORM_CAPTURES")) {
            FILE * file = std::fopen(path, "rb");
            require(file, "cannot open norm captures");
            NormCapture capture;
            size_t      bytes;
            while ((bytes = std::fread(&capture, 1, sizeof(capture), file))) {
                require(bytes == sizeof(capture), "truncated norm capture");
                captures.push_back(capture);
            }
            bool valid = !std::ferror(file) && !captures.empty();
            std::fclose(file);
            require(valid, "empty/unreadable norm captures");
        }
        const int norm_trials = 256 + int(captures.size());
        for (int trial = 0; trial < norm_trials; ++trial) {
            reset();
            if (trial >= 256) {
                const auto & capture = captures[trial - 256];
                check(hipMemcpy(b->x, capture.x, sizeof(capture.x), hipMemcpyHostToDevice));
                check(hipMemset(b->update, 0, sizeof(initial.update)));
                check(hipMemcpy(weight, capture.weight, sizeof(capture.weight), hipMemcpyHostToDevice));
            } else if (trial == 1) {
                check(hipMemset(b->x, 0, 2048 * sizeof(float)));
                check(hipMemset(b->update, 0, 2048 * sizeof(float)));
            } else {
                float x[2048], update[2048], weights[2048];
                for (int i = 0; i < 2048; ++i) {
                    x[i]       = std::ldexp(random(rng), trial % 21 - 10);
                    update[i]  = std::ldexp(random(rng), (trial + i) % 21 - 10);
                    weights[i] = std::ldexp(random(rng) + 1.f, i % 9 - 4);
                }
                check(hipMemcpy(b->x, x, sizeof(x), hipMemcpyHostToDevice));
                check(hipMemcpy(b->update, update, sizeof(update), hipMemcpyHostToDevice));
                check(hipMemcpy(weight, weights, sizeof(weights), hipMemcpyHostToDevice));
            }
            Buffers input, reference, actual;
            check(hipMemcpy(&input, b, sizeof(input), hipMemcpyDeviceToHost));
            launch(7);
            check(hipMemcpy(&reference, b, sizeof(reference), hipMemcpyDeviceToHost));
            // Also check the independently compiled M2 implementation. Comparing
            // only two inlined paths can hide identical compiler reassociation.
            rms_norm_hip(b->x, weight, refnorm, 2048, 1.e-6f);
            quantize_q8_1_hip(refnorm, q, scale, sum, 2048, 1);
            equal("norm baseline/M2", b->norm, refnorm, 2048);
            check(hipMemcpy(reference.norm, refnorm, sizeof(reference.norm), hipMemcpyDeviceToHost));
            check(hipMemcpy(reference.quant, q, 2048, hipMemcpyDeviceToHost));
            check(hipMemcpy(reference.scales, scale, 64 * sizeof(float), hipMemcpyDeviceToHost));
            check(hipMemcpy(b, &input, sizeof(input), hipMemcpyHostToDevice));
            launch(8);
            check(hipMemcpy(&actual, b, sizeof(actual), hipMemcpyDeviceToHost));
            require(!std::memcmp(reference.x, actual.x, sizeof(actual.x)), "fused residual mismatch");
            require(!std::memcmp(reference.norm, actual.norm, sizeof(actual.norm)), "fused norm mismatch");
            require(!std::memcmp(reference.quant, actual.quant, 2048), "fused Q8 mismatch");
            require(!std::memcmp(reference.scales, actual.scales, 64 * sizeof(float)), "fused scales mismatch");
            launch(13);
            check(hipMemcpy(&reference, b, sizeof(reference), hipMemcpyDeviceToHost));
            launch(12);
            check(hipMemcpy(&actual, b, sizeof(actual), hipMemcpyDeviceToHost));
            require(!std::memcmp(reference.norm, actual.norm, sizeof(actual.norm)), "fused nonresidual norm mismatch");
            require(!std::memcmp(reference.quant, actual.quant, 2048), "fused nonresidual Q8 mismatch");
            require(!std::memcmp(reference.scales, actual.scales, 64 * sizeof(float)),
                    "fused nonresidual scales mismatch");
        }
        std::printf("residual/norm/Q8: %d exact differential cases passed (%zu captured)\n", norm_trials,
                    captures.size());
        fill(weight, 2048, 1);
        reset();
        benchmark("residual_norm_quant_baseline", 7, {}, 64);
        reset();
        benchmark("residual_norm_quant_fused", 8, {}, 64);
        benchmark("norm_quant_baseline", 13, {}, 64);
        benchmark("norm_quant_fused", 12, {}, 64);
        if (std::getenv("GUNGNIR_MK_QUANT_BENCH")) {
            // One matrix at a time: the largest fixture is the native 516 MiB
            // output head. Expert fixtures retain all 256 compressed experts.
            struct Shape {
                int          type, cols, rows, experts, count;
                const char * name;
            };

            const Shape shapes[] = {
                { 8,  2048, 248320, 1,   1,   "head"           },
                { 8,  2048, 8192,   1,   40,  "qkv"            },
                { 8,  2048, 4096,   1,   30,  "gate_z"         },
                { 8,  4096, 2048,   1,   40,  "out"            },
                { 8,  2048, 512,    1,   100, "shared_gu_kv"   },
                { 8,  512,  2048,   1,   40,  "shared_down"    },
                { 12, 2048, 512,    256, 78,  "expert_gu_q4"   },
                { 13, 2048, 512,    256, 2,   "expert_gu_q5"   },
                { 13, 512,  2048,   256, 37,  "expert_down_q5" },
                { 14, 512,  2048,   256, 3,   "expert_down_q6" }
            };
            for (int i = 0; i < 4096; ++i) {
                initial.quant[i] = int8_t(rng());
            }
            for (float & x : initial.scales) {
                x = __half2float(__float2half(random(rng)));
            }
            for (int i = 0; i < 8; ++i) {
                initial.ids[i] = 255 - i * 31;
            }
            reset();
            double weighted = 0;
            for (auto shape : shapes) {
                Memory       fixture;
                int          bs     = shape.type == 8 ? 34 : shape.type == 12 ? 144 : shape.type == 13 ? 176 : 210;
                size_t       stride = size_t(shape.cols / (shape.type == 8 ? 32 : 256)) * bs * shape.rows;
                const size_t bytes  = stride * shape.experts;
                auto         data   = fixture.alloc<unsigned char>(bytes);
                // Bounded staging also keeps combined host/device UMA usage
                // below 1 GiB, including the full output head.
                std::vector<unsigned char> raw(size_t(bs) * 32768);
                for (size_t offset = 0; offset < bytes; offset += raw.size()) {
                    size_t count = std::min(raw.size(), bytes - offset);
                    for (size_t j = 0; j < count; ++j) {
                        raw[j] = static_cast<unsigned char>(rng());
                    }
                    for (size_t j = 0; j < count; j += bs) {
                        int off          = shape.type == 14 ? 208 : 0;
                        raw[j + off]     = static_cast<unsigned char>(rng());
                        raw[j + off + 1] = 0x20;
                        if (shape.type == 12 || shape.type == 13) {
                            raw[j + 2] = 0;
                            raw[j + 3] = 0x20;
                        }
                    }
                    check(hipMemcpy(data + offset, raw.data(), count, hipMemcpyHostToDevice));
                }
                bool   expert = shape.experts > 1, separate = expert && shape.cols == 512;
                size_t outputs = size_t(shape.rows) * (expert ? 8 : 1);
                auto   y = fixture.alloc<float>(outputs), reference = fixture.alloc<float>(outputs);
                Matrix w{ data, shape.type, shape.cols, shape.rows, shape.experts, stride };
                matvec_q8_1_hip(w, b->quant, b->scales, sum, reference, expert ? b->ids : nullptr, expert ? 8 : 1,
                                separate);
                quant_projection<<<r.blocks, NT>>>(w, b, y, expert, separate);
                equal(shape.name, y, reference, outputs);
                hipEvent_t start, stop;
                check(hipEventCreate(&start));
                check(hipEventCreate(&stop));
                float samples[7];
                for (float & sample : samples) {
                    check(hipEventRecord(start));
                    for (int i = 0; i < 32; ++i) {
                        quant_projection<<<r.blocks, NT>>>(w, b, y, expert, separate);
                    }
                    check(hipEventRecord(stop));
                    check(hipEventSynchronize(stop));
                    check(hipEventElapsedTime(&sample, start, stop));
                    sample *= 1000.f / 32;
                }
                std::sort(samples, samples + 7);
                weighted += shape.count * samples[3];
                std::printf("quant_bench %s type=%d cols=%d rows=%d bytes=%zu median_us=%.3f min=%.3f max=%.3f\n",
                            shape.name, shape.type, shape.cols, shape.rows, bytes, samples[3], samples[0], samples[6]);
                check(hipEventDestroy(start));
                check(hipEventDestroy(stop));
            }
            std::printf("quant_bench weighted_us=%.3f\n", weighted);
            mk_destroy(h);
            return failures ? 1 : 0;
        }
        for (int type : { 0, 8, 12, 13, 14 }) {
            int  bytes = type == 0 ? 8192 : type == 8 ? 2176 : type == 12 ? 1152 : type == 13 ? 1408 : 1680;
            auto data  = mem.alloc<unsigned char>(size_t(bytes) * 256);
            std::vector<unsigned char> raw(size_t(bytes) * 256);
            if (type == 0) {
                fill(reinterpret_cast<float *>(data), 2048 * 256);
            } else {
                for (auto & x : raw) {
                    x = static_cast<unsigned char>(rng());
                }
                int bs = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
                for (size_t j = 0; j < raw.size(); j += bs) {
                    int off          = type == 14 ? 208 : 0;
                    raw[j + off]     = 0;
                    raw[j + off + 1] = 0x20;
                    if (type == 12 || type == 13) {
                        raw[j + 2] = 0;
                        raw[j + 3] = 0x20;
                    }
                }
                check(hipMemcpy(data, raw.data(), raw.size(), hipMemcpyHostToDevice));
            }
            Matrix w{ data, type, 2048, 256, 1, size_t(bytes) * 256 };
            reset();
            rms_norm_hip(b->x, weight, refnorm, 2048, 1.e-6f);
            quantize_q8_1_hip(refnorm, q, scale, sum, 2048, 1);
            if (type == 0) {
                matvec_f32_hip(w, refnorm, refout);
            } else {
                matvec_q8_1_hip(w, q, scale, sum, refout, nullptr, 1, false);
            }
            launch(0, w);
            equal("norm", b->norm, refnorm, 2048);
            char tag[64];
            std::snprintf(tag, sizeof(tag), "matvec type %d", type);
            equal(tag, b->eg, refout, 256);
            if (type == 0) {
                for (int trial = 0; trial < 8; ++trial) {
                    reset();
                    fill(b->norm, 2048, trial == 7 ? 16.f : 0.f);
                    if (trial == 1) {
                        check(hipMemset(b->norm, 0, 2048 * sizeof(float)));
                    }
                    launch(9, w);
                    Buffers reference, actual;
                    check(hipMemcpy(&reference, b, sizeof(reference), hipMemcpyDeviceToHost));
                    auto poison_route = [&] {
                        check(hipMemset(b->router, 0xff, sizeof(reference.router)));
                        check(hipMemset(b->ids, 0xff, sizeof(reference.ids)));
                        check(hipMemset(b->weights, 0xff, sizeof(reference.weights)));
                        check(hipMemset(b->gate, 0xff, sizeof(reference.gate)));
                    };
                    poison_route();
                    launch(10, w);
                    check(hipMemcpy(&actual, b, sizeof(actual), hipMemcpyDeviceToHost));
                    require(!std::memcmp(reference.router, actual.router, sizeof(actual.router)),
                            "local router projection mismatch");
                    require(!std::memcmp(reference.ids, actual.ids, sizeof(actual.ids)), "local router IDs mismatch");
                    require(!std::memcmp(reference.weights, actual.weights, sizeof(actual.weights)),
                            "local router weights mismatch");
                    require(!std::memcmp(reference.gate, actual.gate, sizeof(actual.gate)),
                            "local shared router mismatch");
                    poison_route();
                    launch(11, w);
                    check(hipMemcpy(&actual, b, sizeof(actual), hipMemcpyDeviceToHost));
                    require(!std::memcmp(reference.router, actual.router, sizeof(actual.router)),
                            "handoff projection mismatch");
                    require(!std::memcmp(reference.ids, actual.ids, sizeof(actual.ids)), "handoff IDs mismatch");
                    require(!std::memcmp(reference.weights, actual.weights, sizeof(actual.weights)),
                            "handoff weights mismatch");
                    require(!std::memcmp(reference.gate, actual.gate, sizeof(actual.gate)),
                            "handoff shared router mismatch");
                }
                std::printf("local router: 8 exact differential cases passed\n");
                benchmark("router_handoff_baseline", 9, w, 64);
                benchmark("router_handoff_local", 10, w, 64);
                benchmark("router_handoff_last_producer", 11, w, 64);
                check(hipMemcpy(b->norm, refnorm, 2048 * sizeof(float), hipMemcpyDeviceToDevice));
                benchmark("f32_router", 5, w, 0);
                // Cover incomplete logical groups and matrices smaller than one CTA batch.
                for (int rows : { 1, 3, 5, 32, 255 }) {
                    w.rows = rows;
                    matvec_f32_hip(w, refnorm, refout);
                    launch(5, w);
                    equal("f32 partial subgroup", b->eg, refout, rows);
                }
            }
        }
        Layer & l = h->host.layer[0];
        for (int role : { ConvWeight, Dt, Decay, SsmNorm, QueryNorm, KeyNorm }) {
            size_t n  = role == ConvWeight ? 32768 : role == Dt || role == Decay ? 32 : role == SsmNorm ? 128 : 256;
            l.v[role] = mem.alloc<float>(n);
            fill(static_cast<float *>(l.v[role]), n,
                 role == Decay                                           ? -1.f :
                 role == SsmNorm || role == QueryNorm || role == KeyNorm ? 1.f :
                                                                           0.f);
        }
        auto history = mem.alloc<float>(8192 * 3), state = mem.alloc<float>(4096 * 128);
        l.v[ConvHistory] = mem.alloc<float>(8192 * 3);
        l.v[Recurrent]   = mem.alloc<float>(4096 * 128);
        fill(history, 8192 * 3);
        fill(state, 4096 * 128);
        check(hipMemcpy(l.v[ConvHistory], history, 8192 * 3 * 4, hipMemcpyDeviceToDevice));
        check(hipMemcpy(l.v[Recurrent], state, 4096 * 128 * 4, hipMemcpyDeviceToDevice));
        for (int step = 0; step < 3; ++step) {
            reset();
            gdn_step_hip({}, b->qkv, b->z, b->alpha, b->beta, static_cast<float *>(l.v[ConvWeight]),
                         static_cast<float *>(l.v[Dt]), static_cast<float *>(l.v[Decay]),
                         static_cast<float *>(l.v[SsmNorm]), history, state, refout, work, 1.e-6f);
            launch(1);
            equal("gdn output", b->mixed, refout, 4096);
            equal("gdn history", static_cast<float *>(l.v[ConvHistory]), history, 8192 * 3);
            equal("gdn state", static_cast<float *>(l.v[Recurrent]), state, 4096 * 128);
        }
        // Bounded projection-to-recurrence regression: all 32 value heads,
        // shared Q/K heads, nonuniform norm weights, and state across resets.
        // The larger captured 2,400-layer-case replay remains an external test.
        auto alpha_weight = mem.alloc<float>(32 * 2048), beta_weight = mem.alloc<float>(32 * 2048);
        auto scalar_reference = mem.alloc<float>(64);
        l.m[Alpha]            = Matrix{ alpha_weight, 0, 2048, 32 };
        l.m[Beta]             = Matrix{ beta_weight, 0, 2048, 32 };
        std::vector<float> aw(32 * 2048), bw(32 * 2048);
        for (int trial = 0; trial < 8; ++trial) {
            float dt[32], decay[32], norm_weight[128], input[2048]{};
            for (int h = 0; h < 32; ++h) {
                dt[h]    = trial == 2 ? 0.f : random(rng);
                decay[h] = -.01f - std::abs(random(rng));
            }
            for (float & x : norm_weight) {
                x = random(rng) * 3.f;
            }
            if (trial < 3) {
                std::fill(aw.begin(), aw.end(), 0.f);
                std::fill(bw.begin(), bw.end(), 0.f);
                input[0] = 1.f;
                for (int h = 0; h < 32; ++h) {
                    aw[h * 2048] = trial == 2 ? (h % 3 == 0 ? 20.f :
                                                 h % 3 == 1 ? std::nextafter(20.f, 0.f) :
                                                              std::nextafter(20.f, INFINITY)) :
                                                0.f;
                    bw[h * 2048] = trial == 2 ? float(h - 16) * 8.f : 0.f;
                }
            } else {
                for (float & x : input) {
                    x = random(rng);
                }
                for (size_t i = 0; i < aw.size(); ++i) {
                    aw[i] = random(rng);
                    bw[i] = random(rng);
                }
            }
            check(hipMemcpy(alpha_weight, aw.data(), aw.size() * 4, hipMemcpyHostToDevice));
            check(hipMemcpy(beta_weight, bw.data(), bw.size() * 4, hipMemcpyHostToDevice));
            check(hipMemcpy(l.v[Dt], dt, sizeof(dt), hipMemcpyHostToDevice));
            check(hipMemcpy(l.v[Decay], decay, sizeof(decay), hipMemcpyHostToDevice));
            check(hipMemcpy(l.v[SsmNorm], norm_weight, sizeof(norm_weight), hipMemcpyHostToDevice));
            for (int step = 0; step < 8; ++step) {
                reset();
                check(hipMemcpy(b->norm, input, sizeof(input), hipMemcpyHostToDevice));
                if (trial == 1) {
                    check(hipMemset(b->qkv, 0, sizeof(initial.qkv)));
                    check(hipMemset(b->z, 0, sizeof(initial.z)));
                }
                if (step % 4 == 0) {
                    if (trial == 1) {
                        check(hipMemset(history, 0, 8192 * 3 * 4));
                        check(hipMemset(state, 0, 4096 * 128 * 4));
                    } else {
                        fill(history, 8192 * 3);
                        fill(state, 4096 * 128);
                    }
                    check(hipMemcpy(l.v[ConvHistory], history, 8192 * 3 * 4, hipMemcpyDeviceToDevice));
                    check(hipMemcpy(l.v[Recurrent], state, 4096 * 128 * 4, hipMemcpyDeviceToDevice));
                }
                matvec_f32_hip(l.m[Alpha], b->norm, b->alpha);
                matvec_f32_hip(l.m[Beta], b->norm, b->beta);
                gdn_scalar_reference<<<1, 32>>>(b->alpha, b->beta, static_cast<float *>(l.v[Dt]),
                                                static_cast<float *>(l.v[Decay]), scalar_reference);
                check(hipGetLastError());
                gdn_step_hip({}, b->qkv, b->z, b->alpha, b->beta, static_cast<float *>(l.v[ConvWeight]),
                             static_cast<float *>(l.v[Dt]), static_cast<float *>(l.v[Decay]),
                             static_cast<float *>(l.v[SsmNorm]), history, state, refout, work, 1.e-6f);
                launch(14);
                equal("gdn epilogue alpha", b->alpha, scalar_reference, 32);
                equal("gdn epilogue beta", b->beta, scalar_reference + 32, 32);
                equal("gdn epilogue output", b->mixed, refout, 4096);
                equal("gdn epilogue history", static_cast<float *>(l.v[ConvHistory]), history, 8192 * 3);
                equal("gdn epilogue state", static_cast<float *>(l.v[Recurrent]), state, 4096 * 128);
            }
        }
        std::printf("GDN projection epilogues: 64 recurrent differential cases across resets passed\n");
        auto kc = mem.alloc<__half>(512 * capacity), vc = mem.alloc<__half>(512 * capacity);
        l.v[KeyCache]   = mem.alloc<__half>(512 * capacity);
        l.v[ValueCache] = mem.alloc<__half>(512 * capacity);
        std::vector<__half> cache(512 * capacity);
        for (auto & x : cache) {
            x = __float2half(random(rng));
        }
        check(hipMemcpy(kc, cache.data(), cache.size() * sizeof(__half), hipMemcpyHostToDevice));
        check(hipMemcpy(l.v[KeyCache], kc, cache.size() * sizeof(__half), hipMemcpyDeviceToDevice));
        for (auto & x : cache) {
            x = __float2half(random(rng));
        }
        check(hipMemcpy(vc, cache.data(), cache.size() * sizeof(__half), hipMemcpyHostToDevice));
        check(hipMemcpy(l.v[ValueCache], vc, cache.size() * sizeof(__half), hipMemcpyDeviceToDevice));
        for (int pos : { 0, 1, 127, 255, 256, 511, 512, 767, 768, 1023, 1024, 1279, 1535, 1791, 2047 }) {
            reset();
            attention_step_hip({}, b->qkv, b->key, b->value, static_cast<float *>(l.v[QueryNorm]),
                               static_cast<float *>(l.v[KeyNorm]), pos, capacity, kc, vc, refout, work, 1.e-6f);
            launch(2, {}, pos);
            equal("attention output", b->mixed, refout, 4096, pos >= 256 ? 1.e-4f : 0.0f);
            equal("attention query", b->query, work, 4096);
            if (pos == 255 || pos == 767 || pos == 1279 || pos == 2047) {
                benchmark("attention", 2, {}, pos);
            }
        }
        int *  ids     = mem.alloc<int>(8);
        float *weights = mem.alloc<float>(8), *residual = mem.alloc<float>(2048);
        reset();
        check(hipMemcpy(residual, b->x, 2048 * 4, hipMemcpyDeviceToDevice));
        route_topk_hip_fused(b->router, ids, weights, 256, 8);
        combine_experts_hip(residual, b->eo, weights, b->so, b->gate, 2048, 8);
        launch(3);
        equal("routing weights", b->weights, weights, 8);
        equal("combine", b->x, residual, 2048);
        int expected[8], actual[8];
        check(hipMemcpy(expected, ids, sizeof(expected), hipMemcpyDeviceToHost));
        check(hipMemcpy(actual, b->ids, sizeof(actual), hipMemcpyDeviceToHost));
        require(!std::memcmp(expected, actual, sizeof(actual)), "routing ID mismatch");
        reset();
        for (int replay = 0; replay < 8; ++replay) {
            launch(4);
        }
        int errors;
        check(hipMemcpy(&errors, b->ids, sizeof(errors), hipMemcpyDeviceToHost));
        require(errors == 0, "barrier visibility/replay failed");
        std::printf("barrier: 8 launches x 2000 phases passed\n");
        benchmark("barrier_2000_phases", 4, {}, 0);
        require(size_t(blocks) * NT <= size_t(capacity) * 16, "lane publication fixture too small");
        launch(6);
        check(hipMemcpy(&errors, b->ids, sizeof(errors), hipMemcpyDeviceToHost));
        require(errors == 0, "all-lane release/acquire visibility failed");
        std::printf("barrier: all-lane release/acquire visibility passed\n");
        // Whole 40-layer launch on one shared, zero-filled compressed allocation.
        // This is a 516 MiB synthetic fixture, not a loaded model. Every matrix
        // still has its complete legal backing span, including all 256 experts.
        auto               zero_weights = mem.alloc<unsigned char>(size_t(248320) * 2176);
        auto               ones         = mem.alloc<float>(2048);
        std::vector<float> host_ones(2048, 1.f);
        check(hipMemcpy(ones, host_ones.data(), 2048 * 4, hipMemcpyHostToDevice));
        auto zero         = mem.alloc<float>(32768);
        auto zero_history = mem.alloc<float>(8192 * 3);
        auto zero_state   = mem.alloc<float>(4096 * 128);
        auto zero_k = mem.alloc<__half>(512 * capacity), zero_v = mem.alloc<__half>(512 * capacity);
        auto matrix = [&](int type, int cols, int rows, int experts = 1) {
            size_t pitch = size_t(cols) /
                           (type == 0 ? 1 :
                            type == 8 ? 32 :
                                        256) *
                           (type == 0  ? 4 :
                            type == 8  ? 34 :
                            type == 12 ? 144 :
                            type == 13 ? 176 :
                                         210);
            return Matrix{ zero_weights, type, cols, rows, experts, pitch * rows };
        };
        for (int layer = 0; layer < 40; ++layer) {
            bool attn = layer % 4 == 3;
            mk_set_layer(h, layer, attn);
            mk_set_vector(h, layer, AttnNorm, ones);
            mk_set_vector(h, layer, PostNorm, ones);
            auto set = [&](int role, int type, int cols, int rows, int experts = 1) {
                mk_set_matrix(h, layer, role, matrix(type, cols, rows, experts));
            };
            if (attn) {
                set(Q, 8, 2048, 8192);
                set(K, 8, 2048, 512);
                set(V, 8, 2048, 512);
                set(O, 8, 4096, 2048);
                mk_set_vector(h, layer, QueryNorm, ones);
                mk_set_vector(h, layer, KeyNorm, ones);
                mk_set_vector(h, layer, KeyCache, zero_k);
                mk_set_vector(h, layer, ValueCache, zero_v);
            } else {
                set(Qkv, 8, 2048, 8192);
                set(GateZ, 8, 2048, 4096);
                set(Alpha, 0, 2048, 32);
                set(Beta, 0, 2048, 32);
                set(SOut, 8, 4096, 2048);
                mk_set_vector(h, layer, ConvWeight, zero);
                mk_set_vector(h, layer, Dt, zero);
                mk_set_vector(h, layer, Decay, zero);
                mk_set_vector(h, layer, SsmNorm, ones);
                mk_set_vector(h, layer, ConvHistory, zero_history);
                mk_set_vector(h, layer, Recurrent, zero_state);
            }
            set(Router, 0, 2048, 256);
            set(SharedRouter, 0, 2048, 1);
            set(ExpertGate, layer == 39 ? 13 : 12, 2048, 512, 256);
            set(ExpertUp, layer == 39 ? 13 : 12, 2048, 512, 256);
            set(ExpertDown, layer == 34 || layer == 38 || layer == 39 ? 14 : 13, 512, 2048, 256);
            set(SharedGate, 8, 2048, 512);
            set(SharedUp, 8, 2048, 512);
            set(SharedDown, 8, 512, 2048);
        }
        mk_finalize(h, matrix(8, 2048, 248320), matrix(8, 2048, 248320), ones);
        auto               logits = mem.alloc<float>(248320);
        auto               argmax = mem.alloc<int>(1);
        std::vector<float> replay_logits(248320);
        for (int pos : { 0, 1, 0 }) {
            mk_step(h, 0, pos, logits, argmax);
            check(hipDeviceSynchronize());
            std::vector<float> output(248320);
            check(hipMemcpy(output.data(), logits, output.size() * 4, hipMemcpyDeviceToHost));
            for (float x : output) {
                require(x == 0.f, "synthetic whole-kernel logits are not zero");
            }
            int top;
            check(hipMemcpy(&top, argmax, sizeof(top), hipMemcpyDeviceToHost));
            require(top == 0, "whole-kernel argmax tie failure");
            Buffers routed;
            check(hipMemcpy(&routed, b, sizeof(routed), hipMemcpyDeviceToHost));
            for (int rank = 0; rank < 8; ++rank) {
                require(routed.ids[rank] == rank && routed.weights[rank] == .125f,
                        "synthetic whole-kernel route tie failure");
            }
            replay_logits = output;
        }
        std::printf("whole 40-layer cooperative decode, full head, argmax, repeated position: passed\n");
        {
            hipEvent_t start, stop;
            check(hipEventCreate(&start));
            check(hipEventCreate(&stop));
            float samples[7];
            for (float & sample : samples) {
                check(hipEventRecord(start));
                for (int i = 0; i < 8; ++i) {
                    mk_step(h, 0, 0, logits, argmax);
                }
                check(hipEventRecord(stop));
                check(hipEventSynchronize(stop));
                check(hipEventElapsedTime(&sample, start, stop));
                sample *= 1000.f / 8;
            }
            std::sort(samples, samples + 7);
            std::printf("synthetic_decode median_us=%.3f min_us=%.3f max_us=%.3f\n", samples[3], samples[0],
                        samples[6]);
            check(hipEventDestroy(start));
            check(hipEventDestroy(stop));
        }
        mk_profile_enable(h, true);
        mk_step(h, 0, 0, logits, argmax);
        auto                            profile = mk_profile_resources(h);
        std::vector<unsigned long long> ticks(size_t(profile.blocks) * MKProfileRows * MKPhaseCount);
        mk_profile_read(h, ticks.data(), ticks.size());
        require(std::any_of(ticks.begin(), ticks.end(), [](auto t) { return t != 0; }), "empty profile timeline");
        std::vector<float> profiled_logits(248320);
        check(hipMemcpy(profiled_logits.data(), logits, profiled_logits.size() * 4, hipMemcpyDeviceToHost));
        require(std::all_of(profiled_logits.begin(), profiled_logits.end(), [](float x) { return x == 0.f; }),
                "profiled synthetic logits are not zero");
        require(!std::memcmp(replay_logits.data(), profiled_logits.data(), profiled_logits.size() * sizeof(float)),
                "profiled synthetic replay is not bitexact");
        int profiled_top;
        check(hipMemcpy(&profiled_top, argmax, sizeof(profiled_top), hipMemcpyDeviceToHost));
        require(profiled_top == 0, "profiled synthetic argmax tie failure");
        auto phase_ticks = [&](int row, int phase) {
            unsigned long long total = 0;
            for (int block = 0; block < profile.blocks; ++block) {
                total += ticks[(size_t(block) * MKProfileRows + row) * MKPhaseCount + phase];
            }
            return total;
        };
        for (int phase : { MKInputQKV, MKGateZ, MKAlpha, MKBeta, MKMixerOut, MKExpertDown, MKSharedDown, MKExpertGate,
                           MKActivation }) {
            require(phase_ticks(0, phase) > 0, "missing GDN projection phase");
        }
        for (int phase : { MKInputQ, MKInputK, MKInputV }) {
            require(phase_ticks(3, phase) > 0, "missing attention projection phase");
        }
        require(phase_ticks(41, MKHead) > 0 && phase_ticks(41, MKBarrier + 1 + MKHead) > 0,
                "missing head or following barrier");
        require(phase_ticks(0, MKBarrier + 1 + MKBeta) > 0 && phase_ticks(3, MKBarrier + 1 + MKInputV) > 0 &&
                    phase_ticks(0, MKBarrier + 1 + MKExpertGate) > 0,
                "missing shared projection-group barrier");
        require(phase_ticks(0, MKBarrier + 1 + MKInputQKV) == 0 && phase_ticks(3, MKBarrier + 1 + MKInputQ) == 0 &&
                    phase_ticks(0, MKBarrier + 1 + MKSharedGU) == 0,
                "spurious barrier between independent projections");
        require(phase_ticks(0, MKBarrier + 1 + MKExpertDown) > 0 && phase_ticks(0, MKBarrier + 1 + MKSharedDown) > 0,
                "missing serial expert/shared down handoffs");
        std::printf("profiled synthetic decode and timeline: passed\n");
        mk_destroy(h);
        return failures ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
#endif
