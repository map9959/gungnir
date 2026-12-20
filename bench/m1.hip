#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#define HIP(call) do { hipError_t e = (call); if (e != hipSuccess) \
    throw std::runtime_error(std::string(#call) + ": " + hipGetErrorString(e)); } while (0)

// GGUF/ggml block_q4_K: two fp16 super-scales, 12 packed scale/min
// bytes, and 128 bytes containing 256 nibbles. No expanded weight buffer.
struct alignas(4) Q4K {
    __half d, dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q4K) == 144);
static_assert(offsetof(Q4K, qs) == 16);

__host__ __device__ uint32_t next_random(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}
__host__ __device__ uint32_t next_weight_random(uint64_t& s) {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return uint32_t((s * 0x2545f4914f6cdd1dULL) >> 32);
}
__host__ __device__ Q4K make_block(uint64_t index, uint32_t seed) {
    uint64_t z = index + (uint64_t(seed) << 32) + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    uint64_t s = z ^ (z >> 31);
    if (!s) s = 1;
    Q4K b;
    // Explicit FMA makes host reconstruction independent of FP contraction
    // choices in the host and device compilation passes.
    b.d = __float2half(fmaf(float(next_weight_random(s) % 1000), 0.00001f, 0.002f));
    b.dmin = __float2half(fmaf(float(next_weight_random(s) % 1000), 0.00007f, 0.014f));
    for (int j = 0; j < 12; ++j) b.scales[j] = uint8_t(next_weight_random(s));
    for (int j = 0; j < 128; ++j) b.qs[j] = uint8_t(next_weight_random(s));
    return b;
}
__global__ void generate(Q4K* w, size_t n, uint32_t seed) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) w[i] = make_block(i, seed);
}

__device__ __forceinline__ void scale_min(const Q4K& b, int g, int& s, int& m) {
    if (g < 4) { s = b.scales[g] & 63; m = b.scales[g + 4] & 63; }
    else {
        s = (b.scales[g + 4] & 15) | ((b.scales[g - 4] >> 6) << 4);
        m = (b.scales[g + 4] >> 4) | ((b.scales[g] >> 6) << 4);
    }
}
__device__ __forceinline__ int nibble(const Q4K& b, int k) {
    return (b.qs[(k / 64) * 32 + k % 32] >> ((k / 32 % 2) * 4)) & 15;
}
__device__ __forceinline__ float weight(const Q4K& b, int k) {
    int s, m; scale_min(b, k / 32, s, m);
    return __half2float(b.d) * float(s * nibble(b, k)) - __half2float(b.dmin) * float(m);
}
using half2v = _Float16 __attribute__((ext_vector_type(2)));
using half16v = _Float16 __attribute__((ext_vector_type(16)));
using float8v = float __attribute__((ext_vector_type(8)));

#include "dot4_native.cuh"
#include "dot2_register.cuh"

// One wave per row. Stage each compressed block once from global memory;
// every token consumes the same staged block and the same dequantized values.
template<int T, bool Integer>
__global__ __launch_bounds__(128) void wave_gemv(
    const Q4K* w, const __half* x, const int8_t* xq, const float* xs,
    float* y, size_t rows, int K) {
    __shared__ Q4K blocks[4];
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t row = size_t(blockIdx.x) * 4 + wave;
    float acc[T] = {};
    for (int kb = 0; kb < K / 256; ++kb) {
        auto* dst = reinterpret_cast<uint32_t*>(&blocks[wave]);
        if (row < rows) {
            auto* src = reinterpret_cast<const uint32_t*>(w + row * (K / 256) + kb);
            for (int i = lane; i < 36; i += 32) dst[i] = src[i];
        }
        __syncthreads();
        if (row < rows) {
            const Q4K& b = blocks[wave];
            if constexpr (Integer) {
                const int g = lane / 4;
                int s, m; scale_min(b, g, s, m);
                int dots[T] = {}, sums[T] = {};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int k = g * 32 + lane % 4 + j * 4;
                    const int q = nibble(b, k);
                    #pragma unroll
                    for (int t = 0; t < T; ++t) {
                        int a = int(xq[t * K + kb * 256 + k]);
                        dots[t] += q * a; sums[t] += a;
                    }
                }
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    // Actual integer multiply/add and wave subgroup reduction,
                    // not an assumed CUDA dp4a equivalent.
                    for (int delta = 2; delta; delta /= 2) {
                        dots[t] += __shfl_down(dots[t], delta, 4);
                        sums[t] += __shfl_down(sums[t], delta, 4);
                    }
                    if (lane % 4 == 0)
                        acc[t] += xs[t * (K / 32) + kb * 8 + g] *
                            (__half2float(b.d) * float(s * dots[t]) -
                             __half2float(b.dmin) * float(m * sums[t]));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int k = lane * 2 + j * 64;
                    half2v a = {(_Float16)weight(b, k), (_Float16)weight(b, k + 1)};
                    #pragma unroll
                    for (int t = 0; t < T; ++t) {
                        int p = t * K + kb * 256 + k;
                        half2v v = {(_Float16)__half2float(x[p]), (_Float16)__half2float(x[p + 1])};
                        acc[t] = __builtin_amdgcn_fdot2(a, v, acc[t], false);
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 16; d; d /= 2) acc[t] += __shfl_down(acc[t], d);
        if (lane == 0 && row < rows) y[row * T + t] = acc[t];
    }
}

// gfx11 WMMA: lanes 0..15 and 16..31 duplicate A/B fragments. Each
// lane's A is one row, B one column; D rows are 2*i + lane/16,
// and D columns are lane%16 (different from the A fragment lane mapping).
// T<16 intentionally exposes the utilization cost of GEMV-shaped WMMA.
template<int T>
__global__ __launch_bounds__(32) void wmma_gemv(
    const Q4K* w, const __half* x, float* y, size_t rows, int K) {
    __shared__ Q4K blocks[16];
    const int lane = threadIdx.x;
    const size_t row0 = size_t(blockIdx.x) * 16;
    float8v acc = {};
    for (int kb = 0; kb < K / 256; ++kb) {
        auto* dst = reinterpret_cast<uint32_t*>(blocks);
        for (int i = lane; i < 16 * 36; i += 32) {
            const int r = i / 36, word = i % 36;
            dst[i] = row0 + r < rows ?
                reinterpret_cast<const uint32_t*>(w + (row0 + r) * (K / 256) + kb)[word] : 0;
        }
        __syncthreads();
        for (int kk = 0; kk < 256; kk += 16) {
            half16v a, b;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                a[i] = (_Float16)weight(blocks[lane % 16], kk + i);
                b[i] = lane % 16 < T ?
                    (_Float16)__half2float(x[(lane % 16) * K + kb * 256 + kk + i]) : (_Float16)0;
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        }
        __syncthreads();
    }
    if (lane % 16 < T) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const size_t row = row0 + 2 * i + lane / 16;
            if (row < rows) y[row * T + lane % 16] = acc[i];
        }
    }
}

// Read every compressed word exactly once, with a small observable checksum
// per CTA. No full-size copy/output allocation and no expanded weights.
__global__ void stream_read(const uint32_t* w, size_t words, uint32_t* sums) {
    size_t i = size_t(blockIdx.x) * 4096 + threadIdx.x;
    uint32_t sum = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j, i += 256) if (i < words) sum ^= w[i];
    for (int d = 16; d; d /= 2) sum ^= __shfl_down(sum, d);
    __shared__ uint32_t warp[8];
    if (threadIdx.x % 32 == 0) warp[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        sum = 0; for (int j = 0; j < 8; ++j) sum ^= warp[j];
        sums[blockIdx.x] = sum;
    }
}

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { HIP(hipMalloc(&p, n * sizeof(T))); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
};
enum class Kind { Wmma, Dot2, Integer, NativeDot4, Dot2Register, Stream };
constexpr int candidate_count = int(Kind::Stream);
constexpr int task_count = 2 * candidate_count + 1;
bool quantized_activations(Kind kind) {
    return kind == Kind::Integer || kind == Kind::NativeDot4;
}
const char* name(Kind k) {
    switch (k) {
        case Kind::Wmma: return "q4k_fp16_wmma";
        case Kind::Dot2: return "q4k_fp16_dot2";
        case Kind::Integer: return "q4k_q8_wave_integer";
        case Kind::NativeDot4: return "q4k_q8_native_dot4";
        case Kind::Dot2Register: return "q4k_fp16_dot2_register";
        default: return "compressed_read";
    }
}
void launch(Kind kind, int T, const Q4K* w, const __half* x,
            const int8_t* xq, const float* xs, float* y, size_t rows, int K,
            uint32_t* checksum) {
    if (kind == Kind::Stream) {
        const size_t words = rows * (K / 256) * 36;
        stream_read<<<(words + 4095) / 4096, 256>>>(reinterpret_cast<const uint32_t*>(w), words, checksum);
    } else if (kind == Kind::Wmma) {
        if (T == 1) wmma_gemv<1><<<(rows + 15) / 16, 32>>>(w, x, y, rows, K);
        else wmma_gemv<4><<<(rows + 15) / 16, 32>>>(w, x, y, rows, K);
    } else if (kind == Kind::Dot2) {
        if (T == 1) wave_gemv<1, false><<<(rows + 3) / 4, 128>>>(w, x, xq, xs, y, rows, K);
        else wave_gemv<4, false><<<(rows + 3) / 4, 128>>>(w, x, xq, xs, y, rows, K);
    } else if (kind == Kind::NativeDot4) {
        launch_dot4_native(T, w, xq, xs, y, rows, K);
    } else if (kind == Kind::Dot2Register) {
        launch_dot2_register(T, w, x, y, rows, K);
    } else {
        if (T == 1) wave_gemv<1, true><<<(rows + 3) / 4, 128>>>(w, x, xq, xs, y, rows, K);
        else wave_gemv<4, true><<<(rows + 3) / 4, 128>>>(w, x, xq, xs, y, rows, K);
    }
    HIP(hipGetLastError());
}

struct Activations {
    std::vector<float> original, scale;
    std::vector<__half> half;
    std::vector<int8_t> quant;
    explicit Activations(int K, uint32_t seed)
        : original(4 * K), scale(4 * K / 32), half(4 * K), quant(4 * K) {
        uint32_t s = seed ^ 0xa341316cu;
        if (!s) s = 1;
        for (int i = 0; i < 4 * K; ++i) {
            // Symmetric, nonuniform bounded activations with occasional outliers.
            float v = float(int(next_random(s) % 20001) - 10000) / 10000.0f;
            v *= (i % 97 == 0 ? 4.0f : 1.0f);
            original[i] = v; half[i] = __float2half(v);
        }
        for (int g = 0; g < 4 * K / 32; ++g) {
            float amax = 0;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(original[g * 32 + j]));
            scale[g] = amax ? amax / 127.0f : 1.0f;
            for (int j = 0; j < 32; ++j)
                quant[g * 32 + j] = int8_t(std::lround(original[g * 32 + j] / scale[g]));
        }
    }
};

// Independent CPU decoding follows the GGUF layout in 64-element chunks,
// rather than reusing the GPU nibble/scale_min/weight helpers.
std::array<double, 256> decode_cpu(const Q4K& b) {
    std::array<double, 256> out;
    int scales[8], mins[8];
    for (int g = 0; g < 4; ++g) {
        scales[g] = b.scales[g] % 64; mins[g] = b.scales[g + 4] % 64;
        scales[g + 4] = b.scales[g + 8] % 16 + (b.scales[g] / 64) * 16;
        mins[g + 4] = b.scales[g + 8] / 16 + (b.scales[g + 4] / 64) * 16;
    }
    for (int c = 0; c < 4; ++c) for (int j = 0; j < 32; ++j) {
        int v = b.qs[c * 32 + j];
        out[c * 64 + j] = double(__half2float(b.d)) * scales[c * 2] * (v % 16) -
                            double(__half2float(b.dmin)) * mins[c * 2];
        out[c * 64 + 32 + j] = double(__half2float(b.d)) * scales[c * 2 + 1] * (v / 16) -
                                 double(__half2float(b.dmin)) * mins[c * 2 + 1];
    }
    return out;
}

struct Check {
    size_t count = 0, failures = 0;
    double max_abs = 0, max_numeric_abs = 0, max_scaled = 0, error2 = 0, reference2 = 0;
};
Check check(Kind kind, int T, size_t rows, int K, uint32_t seed,
            const Activations& a, const float* device_y, bool full, int samples) {
    std::vector<size_t> selected;
    if (full || rows <= size_t(samples)) {
        selected.resize(rows); std::iota(selected.begin(), selected.end(), 0);
    } else {
        // Boundaries plus stratified randomized samples across the entire allocation.
        selected = {0, 1, rows / 2, rows - 2, rows - 1};
        uint32_t rng = seed ^ 0x85ebca6bu; if (!rng) rng = 1;
        for (int i = 0; i < samples; ++i) {
            size_t lo = size_t(i) * rows / samples, hi = size_t(i + 1) * rows / samples;
            selected.push_back(lo + next_random(rng) % (hi - lo));
        }
        std::sort(selected.begin(), selected.end());
        selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    }
    Check result;
    for (size_t row : selected) {
        float actual[4]; HIP(hipMemcpy(actual, device_y + row * T, T * sizeof(float), hipMemcpyDeviceToHost));
        double ref[4] = {}, approx[4] = {}, sumabs[4] = {}, approx_budget[4] = {};
        for (int kb = 0; kb < K / 256; ++kb) {
            auto decoded = decode_cpu(make_block(row * (K / 256) + kb, seed));
            for (int j = 0; j < 256; ++j) {
                double w = decoded[j];
                double wa = quantized_activations(kind) ? w : double(__half2float(__float2half(float(w))));
                for (int t = 0; t < T; ++t) {
                    int p = t * K + kb * 256 + j;
                    double xa = quantized_activations(kind) ? double(a.quant[p]) * a.scale[p / 32] : __half2float(a.half[p]);
                    double exact_product = w * a.original[p], approx_product = wa * xa;
                    ref[t] += exact_product; approx[t] += approx_product;
                    sumabs[t] += std::abs(approx_product);
                    approx_budget[t] += std::abs(exact_product - approx_product);
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            ++result.count;
            double error = std::abs(double(actual[t]) - ref[t]);
            double numeric = std::abs(double(actual[t]) - approx[t]);
            double tol = 1e-5 + 2e-5 * sumabs[t];
            double cap = (quantized_activations(kind) ? 0.008 : 0.001) * sumabs[t] + 1e-5;
            if (!std::isfinite(actual[t]) || numeric > tol || error > approx_budget[t] + tol || error > cap + tol)
                ++result.failures;
            result.max_abs = std::max(result.max_abs, error);
            result.max_numeric_abs = std::max(result.max_numeric_abs, numeric);
            result.max_scaled = std::max(result.max_scaled, error / std::max(1e-12, sumabs[t]));
            result.error2 += error * error; result.reference2 += ref[t] * ref[t];
        }
    }
    if (std::sqrt(result.error2 / std::max(result.reference2, 1e-30)) >
        (quantized_activations(kind) ? 0.03 : 0.003)) ++result.failures;
    return result;
}

struct Options {
    uint64_t bytes = 1900000000ULL;
    size_t rows = 0;
    int K = 2048, repeats = 7, warmups = 2, seeds = 3, samples = 128;
    bool self_test_only = false;
};
uint64_t number(const std::string& s) {
    size_t end = 0; auto value = std::stoull(s, &end);
    if (s.empty() || s[0] == '-' || end != s.size()) throw std::runtime_error("invalid nonnegative integer: " + s);
    return value;
}
Options options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--help") {
            std::cout << "gungnir-m1 [--bytes 1900000000 | --rows N] [--k 2048] [--repeats 7] "
                         "[--warmups 2] [--seeds 3] [--samples 128] [--self-test-only]\n";
            std::exit(0);
        }
        if (flag == "--self-test-only") { o.self_test_only = true; continue; }
        if (++i == argc) throw std::runtime_error("missing value for " + flag);
        uint64_t n = number(argv[i]);
        if (flag == "--bytes") o.bytes = n;
        else if (flag == "--rows") o.rows = n;
        else {
            if (n > uint64_t(std::numeric_limits<int>::max())) throw std::runtime_error("option too large");
            if (flag == "--k") o.K = int(n);
            else if (flag == "--repeats") o.repeats = int(n);
            else if (flag == "--warmups") o.warmups = int(n);
            else if (flag == "--seeds") o.seeds = int(n);
            else if (flag == "--samples") o.samples = int(n);
            else throw std::runtime_error("unknown option: " + flag);
        }
    }
    if (o.K < 256 || o.K % 256 || o.K > 65536 || o.repeats < 2 || o.warmups < 1 ||
        o.seeds < 2 || o.samples < 8 || !o.bytes)
        throw std::runtime_error("require K a multiple of 256 in [256,65536], repeats>=2, warmups>=1, seeds>=2, samples>=8, bytes>0");
    if (!o.rows) {
        const uint64_t row_bytes = uint64_t(o.K / 256) * sizeof(Q4K);
        o.rows = o.bytes / row_bytes + (o.bytes % row_bytes != 0);
    }
    if (o.rows > size_t(std::numeric_limits<int>::max()) ||
        o.rows > std::numeric_limits<size_t>::max() / (size_t(o.K / 256) * sizeof(Q4K)))
        throw std::runtime_error("row count too large");
    return o;
}

void report_check(const char* phase, Kind kind, int T, size_t rows, int K, uint32_t seed, const Check& c) {
    std::cout << "{\"type\":\"correctness\",\"phase\":\"" << phase << "\",\"candidate\":\"" << name(kind)
        << "\",\"T\":" << T << ",\"rows\":" << rows << ",\"K\":" << K << ",\"seed\":" << seed
        << ",\"checked_outputs\":" << c.count << ",\"failures\":" << c.failures
        << ",\"max_abs_error\":" << c.max_abs << ",\"max_numeric_abs_error\":" << c.max_numeric_abs
        << ",\"max_error_over_sumabs\":" << c.max_scaled
        << ",\"relative_l2_error\":" << std::sqrt(c.error2 / std::max(c.reference2, 1e-30)) << "}\n";
}
void report_timing(const char* scope, Kind kind, int T, size_t rows, int K, uint32_t seed,
                   std::vector<double> ms) {
    std::sort(ms.begin(), ms.end());
    double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
    double median = (ms[(ms.size() - 1) / 2] + ms[ms.size() / 2]) / 2;
    double variance = 0; for (double x : ms) variance += (x - mean) * (x - mean);
    const size_t bytes = rows * (K / 256) * sizeof(Q4K);
    std::cout << "{\"type\":\"timing\",\"scope\":\"" << scope << "\",\"candidate\":\"" << name(kind)
        << "\",\"T\":" << T << ",\"rows\":" << rows << ",\"K\":" << K << ",\"seed\":" << seed
        << ",\"compressed_bytes\":" << bytes << ",\"samples\":" << ms.size()
        << ",\"mean_ms\":" << mean << ",\"median_ms\":" << median
        << ",\"min_ms\":" << ms.front() << ",\"max_ms\":" << ms.back()
        << ",\"spread_ms\":" << ms.back() - ms.front()
        << ",\"stddev_ms\":" << std::sqrt(variance / ms.size())
        << ",\"logical_weight_GBps_mean\":" << double(bytes) / mean / 1e6
        << ",\"logical_weight_GBps_median\":" << double(bytes) / median / 1e6
        << ",\"raw_ms\":[";
    for (size_t i = 0; i < ms.size(); ++i) std::cout << (i ? "," : "") << ms[i];
    std::cout << "]}\n";
}

// Every suite keeps one compressed allocation shared by all candidates and T.
bool suite(const Options& o, size_t rows, int K, bool small) {
    const size_t nblocks = rows * (K / 256);
    Device<Q4K> w(nblocks);
    Device<__half> x(4 * K); Device<int8_t> xq(4 * K); Device<float> xs(4 * K / 32);
    Device<float> y(rows * 4);
    Device<uint32_t> checksum((nblocks * 36 + 4095) / 4096);
    std::array<std::vector<double>, task_count> all_times;
    std::array<bool, 2 * candidate_count> bandwidth_pass;
    bandwidth_pass.fill(true);
    hipEvent_t begin, end; HIP(hipEventCreate(&begin)); HIP(hipEventCreate(&end));
    for (int seed_index = 0; seed_index < o.seeds; ++seed_index) {
        uint32_t seed = 12345u + uint32_t(seed_index) * 104729u;
        generate<<<(nblocks + 255) / 256, 256>>>(w.p, nblocks, seed);
        HIP(hipGetLastError()); HIP(hipDeviceSynchronize());
        Activations a(K, seed);
        HIP(hipMemcpy(x.p, a.half.data(), a.half.size() * sizeof(__half), hipMemcpyHostToDevice));
        HIP(hipMemcpy(xq.p, a.quant.data(), a.quant.size(), hipMemcpyHostToDevice));
        HIP(hipMemcpy(xs.p, a.scale.data(), a.scale.size() * sizeof(float), hipMemcpyHostToDevice));
        // Rotate ordering across seeds to reduce fixed-order thermal bias.
        for (int task = 0; task < task_count; ++task) {
            int index = (task + seed_index * 2) % task_count;
            Kind kind = index == task_count - 1 ? Kind::Stream : Kind(index / 2);
            int T = kind == Kind::Stream ? 0 : (index % 2 == 0 ? 1 : 4);
            auto run = [&] { launch(kind, T, w.p, x.p, xq.p, xs.p, y.p, rows, K, checksum.p); };
            HIP(hipMemset(y.p, 0xff, rows * 4 * sizeof(float)));
            for (int i = 0; i < o.warmups; ++i) run();
            HIP(hipDeviceSynchronize());
            if (kind != Kind::Stream) {
                Check c = check(kind, T, rows, K, seed, a, y.p, small, o.samples);
                report_check(small ? "full_small" : "sampled_stream", kind, T, rows, K, seed, c);
                if (c.failures) throw std::runtime_error("correctness failure in " + std::string(name(kind)));
            } else {
                // Read back the observable result; independently check first
                // and final CTA against CPU-generated native bytes.
                const size_t count = (nblocks * 36 + 4095) / 4096;
                for (size_t group : {size_t(0), count - 1}) {
                    uint32_t actual = 0, expected = 0;
                    HIP(hipMemcpy(&actual, checksum.p + group, sizeof(actual), hipMemcpyDeviceToHost));
                    size_t lo = group * 4096, hi = std::min(lo + 4096, nblocks * 36);
                    for (size_t b = lo / 36; b <= (hi - 1) / 36; ++b) {
                        Q4K block = make_block(b, seed);
                        std::array<uint32_t, 36> words;
                        std::memcpy(words.data(), &block, sizeof(block));
                        for (size_t j = std::max(lo, b * 36); j < std::min(hi, (b + 1) * 36); ++j)
                            expected ^= words[j - b * 36];
                    }
                    if (actual != expected) throw std::runtime_error("stream checksum mismatch");
                }
            }
            if (small) continue;
            std::vector<double> times;
            for (int repeat = 0; repeat < o.repeats; ++repeat) {
                HIP(hipEventRecord(begin)); run(); HIP(hipEventRecord(end)); HIP(hipEventSynchronize(end));
                float ms; HIP(hipEventElapsedTime(&ms, begin, end));
                if (!(ms > 0)) throw std::runtime_error("nonpositive HIP event timing");
                times.push_back(ms); all_times[index].push_back(ms);
            }
            // Also check the final timed output, outside the timing interval.
            if (kind != Kind::Stream) {
                Check c = check(kind, T, rows, K, seed, a, y.p, false, o.samples);
                report_check("post_timing", kind, T, rows, K, seed, c);
                if (c.failures) throw std::runtime_error("post-timing correctness failure");
            }
            report_timing("seed", kind, T, rows, K, seed, times);
            if (index < 2 * candidate_count) {
                double mean = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
                bandwidth_pass[index] = bandwidth_pass[index] &&
                    double(nblocks * sizeof(Q4K)) / mean / 1e6 >= 179.2;
            }
        }
    }
    if (!small) for (int i = 0; i < task_count; ++i)
        report_timing("all_seeds", i == task_count - 1 ? Kind::Stream : Kind(i / 2),
                      i == task_count - 1 ? 0 : (i % 2 == 0 ? 1 : 4), rows, K, 0, all_times[i]);
    HIP(hipEventDestroy(begin)); HIP(hipEventDestroy(end));
    bool t1_pass = false, t4_pass = false, same_path_pass = false;
    if (!small) {
        const bool eligible = nblocks * sizeof(Q4K) >= 1900000000ULL && o.seeds >= 3;
        for (int i = 0; i < 2 * candidate_count; i += 2) {
            t1_pass |= eligible && bandwidth_pass[i];
            t4_pass |= eligible && bandwidth_pass[i + 1];
            same_path_pass |= eligible && bandwidth_pass[i] && bandwidth_pass[i + 1];
        }
        std::cout << "{\"type\":\"bandwidth_gate\",\"threshold_GBps\":179.2,\"eligible\":"
                  << (eligible ? "true" : "false")
                  << ",\"criterion\":\"each seed mean; at least three seeds and 1.9GB\",\"T1_pass\":"
                  << (t1_pass ? "true" : "false") << ",\"T4_pass\":" << (t4_pass ? "true" : "false")
                  << ",\"same_path_T1_T4_pass\":" << (same_path_pass ? "true" : "false") << "}\n";
    }
    return same_path_pass;
}

int main(int argc, char** argv) {
    try {
        std::cout << std::setprecision(10);
        Options o = options(argc, argv);
        hipDeviceProp_t prop; HIP(hipGetDeviceProperties(&prop, 0));
        if (std::string(prop.gcnArchName).find("gfx1151") != 0 || prop.warpSize != 32)
            throw std::runtime_error("this executable requires gfx1151 with wave32");
        std::cout << "{\"type\":\"config\",\"architecture\":\"" << prop.gcnArchName
                  << "\",\"rows\":" << o.rows << ",\"K\":" << o.K
                  << ",\"compressed_bytes\":" << o.rows * (o.K / 256) * sizeof(Q4K)
                  << ",\"seeds\":" << o.seeds << ",\"repeats\":" << o.repeats
                  << ",\"warmups\":" << o.warmups << ",\"samples_per_seed\":" << o.samples
                  << ",\"weight_block_bytes\":144,\"weight_block_elements\":256"
                  << ",\"numeric_atol\":0.00001,\"numeric_sumabs_rtol\":0.00002"
                  << ",\"fp16_sumabs_error_cap\":0.001,\"q8_sumabs_error_cap\":0.008"
                  << ",\"fp16_relative_l2_cap\":0.003,\"q8_relative_l2_cap\":0.03"
                  << ",\"activation_preparation_timed\":false,\"candidate_count\":" << candidate_count
                  << ",\"integer_methods\":[\"explicit_i32_multiply_wave_reduce\",\"native_mixed_sign_dot4\"]}\n";
        for (int K : {256, 512, 2048}) suite(o, 33, K, true);
        bool bandwidth_pass = !o.self_test_only && suite(o, o.rows, o.K, false);
        std::cout << "{\"type\":\"result\",\"correctness_status\":\"pass\",\"bandwidth_status\":\""
                  << (o.self_test_only ? "not_run" : bandwidth_pass ? "pass" : "fail") << "\"}\n";
        return o.self_test_only || bandwidth_pass ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "gungnir-m1: " << e.what() << '\n';
        std::cout << "{\"type\":\"result\",\"correctness_status\":\"fail\",\"bandwidth_status\":\"invalid\"}\n";
        return 1;
    }
}
