#include "m4_quant.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gungnir;
#define HIP(x)                                              \
    do {                                                    \
        auto e = (x);                                       \
        if (e != hipSuccess)                                \
            throw std::runtime_error(hipGetErrorString(e)); \
    } while (0)

template <class T> struct Buffer {
    T *    p;
    size_t n;

    explicit Buffer(size_t count) : n(count) { HIP(hipMalloc(&p, n * sizeof(T))); }

    ~Buffer() { (void) hipFree(p); }

    Buffer(const Buffer &)             = delete;
    Buffer & operator=(const Buffer &) = delete;

    void put(const std::vector<T> & v) { HIP(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); }

    std::vector<T> get() const {
        std::vector<T> v(n);
        HIP(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

size_t checks = 0;

struct Timing {
    float baseline = 0, candidate = 0;
};

Timing measurements[15][2][4];

void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
    ++checks;
}

// Independent host enumeration of native fragment ownership, not a T-scaled
// byte estimate. Covers the 210-byte Q6 stride and 34-byte Q8 stride exactly.
void schedule_test(int type) {
    const int        bytes = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
    std::vector<int> seen(bytes);
    auto             load = [&](int offset, int size) {
        require(offset >= 0 && offset + size <= bytes, "native load bounds");
        for (int i = 0; i < size; ++i) {
            ++seen[offset + i];
        }
    };
    if (type == 8) {
        for (int sub = 0; sub < 4; ++sub) {
            if (!sub) {
                load(0, 2);
            }
            for (int j = 0; j < 2; ++j) {
                load(2 + 8 * sub + 4 * j, 4);
            }
        }
    } else if (type == 12 || type == 13) {
        for (int sub = 0; sub < 16; ++sub) {
            if (sub < 4) {
                load(sub * 4, 4);
            }
            if (type == 13 && sub < 8) {
                load((4 + sub) * 4, 4);
            }
            for (int j = 0; j < 2; ++j) {
                load(((type == 12 ? 4 : 12) + (sub / 4) * 8 + sub % 4 + j * 4) * 4, 4);
            }
        }
    } else {
        for (int sub = 0; sub < 32; ++sub) {
            load(sub * 4, 4);
            if (sub < 16) {
                load(128 + sub * 4, 4);
            }
            if (sub < 4) {
                load(192 + sub * 4, 4);
            }
            if (!sub) {
                load(208, 2);
            }
        }
    }
    for (int n : seen) {
        require(n == 1, "native byte multiplicity");
    }
}

template <class T> void equal(const std::vector<T> & a, const std::vector<T> & b, size_t n, const char * label) {
    for (size_t i = 0; i < n; ++i) {
        if (memcmp(&a[i], &b[i], sizeof(T))) {
            std::fprintf(stderr, "%s mismatch at %zu (%g != %g)\n", label, i, double(a[i]), double(b[i]));
            throw std::runtime_error(label);
        }
        ++checks;
    }
}

__device__ unsigned rng(unsigned & s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__global__ void generate(unsigned char * w, size_t blocks, int type) {
    const int bytes = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < blocks; i += size_t(gridDim.x) * blockDim.x) {
        unsigned state = unsigned(i) ^ 0x91e10da5u;
        if (!state) {
            state = 1;
        }
        auto * p = w + i * bytes;
        for (int j = 0; j < bytes; ++j) {
            p[j] = rng(state);
        }
        const int offset                        = type == 14 ? 208 : 0;
        *reinterpret_cast<__half *>(p + offset) = __float2half(.001f + float(rng(state) % 1000) * .00001f);
        if (type == 12 || type == 13) {
            *reinterpret_cast<__half *>(p + 2) = __float2half(.002f + float(rng(state) % 1000) * .00001f);
        }
    }
}

std::vector<int> selections(int tokens, int overlap, int seed) {
    std::vector<int> ids(32, -1234567);
    std::mt19937     random(seed);
    for (int t = 0; t < tokens; ++t) {
        std::array<int, 256> pool;
        std::iota(pool.begin(), pool.end(), 0);
        std::shuffle(pool.begin(), pool.end(), random);
        for (int s = 0; s < 8; ++s) {
            int id         = overlap == 0 ? t * 8 + s : overlap == 1 ? (s < 4 ? s : 4 + t * 4 + s - 4) : s;
            ids[t * 8 + s] = overlap == 3 ? pool[s] : (id * 17 + 255) % 256;
        }
        std::rotate(ids.begin() + t * 8, ids.begin() + t * 8 + (3 * t) % 8, ids.begin() + (t + 1) * 8);
    }
    return ids;
}

float timed(const std::function<void()> & fn) {
    hipEvent_t a, b;
    HIP(hipEventCreate(&a));
    HIP(hipEventCreate(&b));
    fn();
    HIP(hipEventRecord(a));
    for (int i = 0; i < 10; ++i) {
        fn();
    }
    HIP(hipEventRecord(b));
    HIP(hipEventSynchronize(b));
    float ms;
    HIP(hipEventElapsedTime(&ms, a, b));
    HIP(hipEventDestroy(a));
    HIP(hipEventDestroy(b));
    return ms * 100;
}

void map_check(const m4::ExpertUnion & u, const std::vector<int> & ids, int tokens) {
    require(!u.error, "union error");
    int seen[4][8] = {};
    for (int i = 0; i < u.count; ++i) {
        if (i) {
            require(u.entries[i - 1].id < u.entries[i].id, "union sorted IDs");
        }
        unsigned mask = 0;
        for (int t = 0; t < 4; ++t) {
            const int s = u.entries[i].slot[t];
            if (s < 0) {
                continue;
            }
            require(t < tokens && s < 8, "union slot bounds");
            require(ids[t * 8 + s] == u.entries[i].id, "union slot identity");
            ++seen[t][s];
            mask |= 1u << t;
        }
        require(mask == u.entries[i].token_mask, "union mask");
    }
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < 8; ++s) {
            require(seen[t][s] == 1, "union coverage");
        }
    }
}

void run_gdn() {
    constexpr int         cols = 2048, main_rows = 12288, aux_rows = 64, tokens = 16;
    constexpr size_t      pitch = cols / 32 * 34;
    Buffer<unsigned char> w(main_rows * pitch), ba(aux_rows * pitch);
    Buffer<int8_t>        q(tokens * cols);
    Buffer<float>         d(tokens * cols / 32), out(tokens * (main_rows + aux_rows)), ref(out.n);
    generate<<<160, 256>>>(w.p, w.n / 34, 8);
    generate<<<160, 256>>>(ba.p, ba.n / 34, 8);
    Matrix              main{ w.p, 8, cols, main_rows, 1, w.n }, aux{ ba.p, 8, cols, aux_rows, 1, ba.n };
    std::mt19937        rng(324);
    std::vector<int8_t> x(q.n);
    for (auto & v : x) {
        v = int(rng() % 255) - 127;
    }
    q.put(x);
    std::vector<float> scales(d.n);
    for (auto & v : scales) {
        v = float(rng() % 1024) / 32768.0f;
    }
    d.put(scales);
    for (int t : { 5, 6, 7, 8, 9, 12, 16 }) {
        const std::vector<float> sentinel(out.n, -1.e30f);
        ref.put(sentinel);
        out.put(sentinel);
        m4::project_wide(main, q.p, d.p, ref.p, t, nullptr);
        m4::project_wide(aux, q.p, d.p, ref.p + tokens * main_rows, t, nullptr);
        m4::project_gdn(main, aux, q.p, d.p, out.p, out.p + tokens * main_rows, t, nullptr);
        require(out.get() == ref.get(), "GDN projection mismatch or tail overwrite");
    }
    // Distinct weight slices and padded output strides expose K/V swaps and overruns.
    Matrix                   key{ w.p + 8192 * pitch, 8, cols, 512 }, value{ w.p + 8704 * pitch, 8, cols, 512 };
    Matrix                   query{ w.p, 8, cols, 8192 };
    const std::vector<float> sentinel(out.n, -1.e30f);
    for (int t : { 12, 16, 8 }) {
        const int key_offset = 8192 * t + 32, value_offset = key_offset + 512 * t + 32;
        ref.put(sentinel);
        out.put(sentinel);
        m4::project_wide(query, q.p, d.p, ref.p, t, nullptr);
        m4::project_wide(key, q.p, d.p, ref.p + key_offset, t, nullptr);
        m4::project_wide(value, q.p, d.p, ref.p + value_offset, t, nullptr);
        m4::project_qkv(query, key, value, q.p, d.p, out.p, out.p + key_offset, out.p + value_offset, t, nullptr);
        require(out.get() == ref.get(), "QKV projection mismatch or tail overwrite");
    }
    // project_wide also accepts inputs aligned to just four bytes.
    HIP(hipMemcpy(q.p + 4, x.data(), 8 * cols, hipMemcpyHostToDevice));
    out.put(sentinel);
    m4::project_wide(query, q.p + 4, d.p, out.p, 8, nullptr);
    const auto expected = ref.get(), actual = out.get();
    require(std::equal(expected.begin(), expected.begin() + 8192 * 8, actual.begin()), "unaligned Q mismatch");
}

void run_wide(int type, int rows, int cols, bool encoder = false) {
    const int             first = encoder ? 32 : 4, last = encoder ? 128 : 16, step = encoder ? 16 : 1;
    constexpr int         guard       = 16;
    constexpr float       sentinel    = -1.e30f;
    const int             groups      = cols / 32;
    const int             block_bytes = type == 8 ? 34 : type == 100 ? 144 : 272;
    const int             scales      = type == 8 ? 1 : 8;
    const int             stride      = last * rows + 2 * guard;
    Buffer<unsigned char> w(size_t(rows) * groups / scales * block_bytes);
    Buffer<int8_t>        q(last * cols);
    Buffer<float>         d(last * groups), ref(last * rows), out(((last - first) / step + 1) * stride);
    Buffer<m4::Control>   one(1);
    Matrix                matrix{ w.p, type, cols, rows, 1, w.n };

    // Random packed payloads with finite FP16 scales in each block header.
    std::mt19937               random(73 + type + cols);
    std::vector<unsigned char> weights(w.n);
    for (auto & v : weights) {
        v = random() & 255;
    }
    for (size_t offset = 0; offset < w.n; offset += block_bytes) {
        for (int i = 0; i < scales; ++i) {
            const uint16_t bits = 0x1800 + random() % 0x1000;
            std::memcpy(weights.data() + offset + 2 * i, &bits, sizeof(bits));
        }
    }
    std::vector<int8_t> input(q.n);
    std::vector<float>  scale(d.n);
    for (auto & v : input) {
        v = int(random() % 255) - 127;
    }
    for (auto & v : scale) {
        v = (1 + random() % 1000) * 0.00001f;
    }
    w.put(weights);
    q.put(input);
    d.put(scale);
    one.put({ { 1 } });
    out.put(std::vector<float>(out.n, sentinel));
    for (int invalid : { first - 1, last + 1 }) {
        bool rejected = false;
        try {
            m4::project_wide(matrix, q.p, d.p, out.p + guard, invalid, nullptr);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "project_wide accepted invalid token count");
    }
    for (int t = 0; t < last; t += step) {
        if (encoder) {
            m4::project_wide(matrix, q.p + t * cols, d.p + t * groups, ref.p + t * rows, step, nullptr);
        } else {
            m4::project(matrix, q.p + t * cols, d.p + t * groups, ref.p + t * rows, one.p);
        }
    }
    for (int tokens = first; tokens <= last; tokens += step) {
        m4::project_wide(matrix, q.p, d.p, out.p + (tokens - first) / step * stride + guard, tokens, nullptr);
    }
    const auto expected = ref.get(), actual = out.get();
    for (int tokens = first; tokens <= last; tokens += step) {
        for (int i = -guard; i < last * rows + guard; ++i) {
            const float want = i >= 0 && i < tokens * rows ? expected[i] : sentinel;
            const float got  = actual[(tokens - first) / step * stride + guard + i];
            if (!std::isfinite(got) || got != want) {
                std::fprintf(stderr, "project_wide type=%d K=%d N=%d T=%d index=%d: %a != %a\n", type, cols, rows,
                             tokens, i, got, want);
                throw std::runtime_error("wide projection mismatch or guard overwrite");
            }
            ++checks;
        }
    }
    if (encoder) {
        for (int invalid : { 0, 15, 17, 144 }) {
            bool rejected = false;
            try {
                m4::project_encoder(matrix, q.p, d.p, out.p + guard, invalid, nullptr);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            require(rejected, "invalid encoder batch");
        }
        Buffer<float> enc(last / step * stride);
        enc.put(std::vector<float>(enc.n, sentinel));
        for (int tokens = step; tokens <= last; tokens += step) {
            m4::project_encoder(matrix, q.p, d.p, enc.p + (tokens / step - 1) * stride + guard, tokens, nullptr);
        }
        const auto values = enc.get();
        for (int tokens = step; tokens <= last; tokens += step) {
            double signal = 0, noise = 0, peak = 0, err = 0;
            for (int i = -guard; i < last * rows + guard; ++i) {
                const float got = values[(tokens / step - 1) * stride + guard + i];
                if (i < 0 || i >= tokens * rows) {
                    require(got == sentinel, "encoder guard");
                    continue;
                }
                require(std::isfinite(got), "nonfinite encoder output");
                const double want = expected[i], delta = got - want;
                signal += want * want;
                noise += delta * delta;
                peak = std::max(peak, std::abs(want));
                err  = std::max(err, std::abs(delta));
                ++checks;
            }
            std::printf("encoder K=%d T=%d SNR=%.2f max_abs=%g peak=%g\n", cols, tokens,
                        10 * std::log10(signal / std::max(noise, 1.e-30)), err, peak);
            require(signal > 1.e12 * noise && err < 2.e-6 * peak, "encoder accuracy");
        }
    }
}

void run_mask_six(int cols, int rows) {
    constexpr int              guard  = 32;
    const size_t               blocks = size_t(cols) * rows / 32;
    Buffer<unsigned char>      w(blocks * 34), scratch(blocks * 13);
    Buffer<int8_t>             q(8 * cols);
    Buffer<float>              d(8 * cols / 32), out(8 * rows + 2 * guard);
    std::vector<unsigned char> data(w.n);
    std::vector<int8_t>        input(q.n);
    std::vector<float>         scales(d.n);
    std::mt19937               rng(908 + cols);
    for (auto & x : input) {
        x = int(rng() % 255) - 127;
    }
    for (auto & s : scales) {
        s = (rng() % 500 + 1) * 0.00001f;
    }
    for (size_t i = 0; i < blocks; ++i) {
        const uint16_t bits = i % 71 == 0 ? 0 : (0x1800 + rng() % 0x1000) | (rng() & 0x8000);
        std::memcpy(data.data() + 34 * i, &bits, 2);
        for (int j = 2; j < 34; ++j) {
            data[34 * i + j] = rng() & 255;
        }
    }
    q.put(input);
    d.put(scales);
    w.put(data);
    out.put(std::vector<float>(out.n, -9999.f));
    Matrix matrix{ w.p, 8, cols, rows, 1, w.n };
    m4::project_wide(matrix, q.p, d.p, out.p + guard, 8, nullptr);
    const auto original = out.get();
    m4::pack_mask_ffn(w.p, cols, scratch.p, scratch.n, nullptr);
    const auto packed = w.get();
    out.put(std::vector<float>(out.n, -9999.f));
    m4::project_mask_ffn(matrix, q.p, d.p, out.p + guard, nullptr);
    const auto got = out.get();

    // Independently round the source, preserving its ordinary Q8 layout.
    size_t bad_scales = 0, bad_codes = 0;
    for (size_t i = 0; i < blocks; ++i) {
        auto *       p      = data.data() + i * 34;
        const int    groups = cols / 32;
        const int    tile   = int(i) / (16 * groups) * groups + int(i) % groups;
        const int    row    = int(i) / groups % 16;
        const auto * bytes  = packed.data() + tile * 416;
        _Float16     scale;
        std::memcpy(&scale, p, 2);
        scale = float(scale) * (127.f / 124.f);
        std::memcpy(p, &scale, 2);
        if (std::memcmp(p, bytes + 384 + row * 2, 2)) {
            if (++bad_scales <= 3) {
                std::fprintf(stderr, "scale block=%zu expected=%02x%02x actual=%02x%02x\n", i, p[1], p[0],
                             bytes[385 + row * 2], bytes[384 + row * 2]);
            }
        }
        for (int j = 2; j < 34; ++j) {
            p[j]              = static_cast<unsigned char>(4 * int(std::round(int8_t(p[j]) * 31.0 / 127)));
            const int    k    = j - 2;
            const auto * lane = bytes + (row + k / 16 * 16) * 4 + k % 4;
            const int    word = k / 4 % 4;
            const int    unpacked =
                word < 3 ? lane[128 * word] & 252 : (lane[0] & 3) * 4 + (lane[128] & 3) * 16 + (lane[256] & 3) * 64;
            bad_codes += unpacked != p[j];
        }
    }
    std::fprintf(stderr, "mask FFN mismatched scales=%zu codes=%zu\n", bad_scales, bad_codes);
    require(!bad_scales && !bad_codes, "mask FFN compressed layout");
    w.put(data);
    out.put(std::vector<float>(out.n, -9999.f));
    m4::project_wide(matrix, q.p, d.p, out.p + guard, 8, nullptr);
    const auto expected = out.get();
    double     signal = 0, noise = 0;
    for (size_t i = 0; i < out.n; ++i) {
        require(std::isfinite(got[i]) && got[i] == expected[i], "mask FFN packing or guard");
        if (i >= guard && i < out.n - guard) {
            signal += double(original[i]) * original[i];
            noise += std::pow(double(original[i]) - got[i], 2);
        }
    }
    const double snr = 10 * std::log10(signal / noise);
    std::printf("mask FFN cols=%d rows=%d SNR=%.2f dB\n", cols, rows, snr);
    require(snr > 32, "mask FFN SNR");
}

void run_quant(int type, int rows, int cols, bool expert, bool down, bool benchmark) {
    const int               bytes = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
    const int               block = type == 8 ? 32 : 256, experts = expert ? 256 : 1;
    const size_t            pitch = size_t(cols / block) * bytes;
    Buffer<unsigned char>   w(size_t(experts) * rows * pitch);
    Buffer<m4::Control>     control(1);
    Buffer<m4::ExpertUnion> map(1);
    Buffer<int>             ids(32);
    const int               input_rows = down ? 32 : 4, output_rows = expert ? 32 : 4;
    Buffer<float>           xf(size_t(input_rows) * cols), d(xf.n / 32), s(xf.n / 32), dr(d.n), sr(s.n),
        out(size_t(output_rows) * rows), ref(out.n);
    Buffer<int8_t>             q(xf.n), qr(q.n);
    Buffer<unsigned long long> counter(1);
    const size_t allocation_bytes = w.n + (xf.n + 4 * d.n + 2 * out.n) * sizeof(float) + 2 * q.n + sizeof(m4::Control) +
                                    sizeof(m4::ExpertUnion) + 32 * sizeof(int) + sizeof(unsigned long long);
    require(allocation_bytes < 1000000000, "device allocation budget");
    generate<<<160, 256>>>(w.p, w.n / bytes, type);
    std::mt19937       random(19 + type + rows);
    std::vector<float> hx(xf.n);
    for (auto & v : hx) {
        v = float(int(random() % 20001) - 10000) / 2000.f;
    }
    std::fill_n(hx.begin(), 32, 0.f);
    // fp16 scale ties, signed rounding and very small (fp16-zero) scales.
    for (int i = 32; i < 64; ++i) {
        hx[i] = (i % 2 ? -1.f : 1.f) * 0x1p-24f;
    }
    xf.put(hx);
    Matrix matrix{ w.p, type, cols, rows, experts, size_t(rows) * pitch };
    for (int tokens = 1; tokens <= 4; ++tokens) {
        control.put({ { tokens } });
        const size_t active   = size_t(tokens) * (down ? 8 : 1) * cols;
        auto         poisoned = hx;
        std::fill(poisoned.begin() + active, poisoned.end(), NAN);
        xf.put(poisoned);
        HIP(hipMemset(q.p, 0x5a, q.n));
        HIP(hipMemset(d.p, 0x5a, d.n * 4));
        HIP(hipMemset(s.p, 0x5a, s.n * 4));
        m4::quantize(xf.p, q.p, d.p, s.p, cols, down, control.p);
        quantize_q8_1_hip(xf.p, qr.p, dr.p, sr.p, cols, tokens * (down ? 8 : 1));
        equal(q.get(), qr.get(), active, "quant bytes");
        equal(d.get(), dr.get(), active / 32, "quant scales");
        equal(s.get(), sr.get(), active / 32, "quant sums");
        const auto hq = q.get();
        for (size_t i = active; i < hq.size(); ++i) {
            require(hq[i] == 0x5a, "inactive quant write");
        }
        for (int overlap = 0; overlap < (expert ? 4 : 1); ++overlap) {
            auto hi = selections(tokens, overlap, 919 + tokens);
            ids.put(hi);
            if (expert) {
                m4::compact(ids.p, control.p, experts, map.p);
            }
            m4::ExpertUnion hu{};
            if (expert) {
                hu = map.get()[0];
                map_check(hu, hi, tokens);
            }
            auto baseline = [&] {
                for (int t = 0; t < tokens; ++t) {
                    const size_t base = size_t(t) * (down ? 8 : 1) * cols;
                    matvec_q8_1_hip(matrix, q.p + base, d.p + base / 32, s.p + base / 32,
                                    ref.p + size_t(t) * (expert ? 8 : 1) * rows, expert ? ids.p + t * 8 : nullptr,
                                    expert ? 8 : 1, down);
                }
            };
            auto candidate = [&] {
                if (expert) {
                    m4::compact(ids.p, control.p, experts, map.p);
                }
                m4::project(matrix, q.p, d.p, out.p, control.p, expert ? map.p : nullptr, down);
            };
            baseline();
            HIP(hipMemset(out.p, 0x5a, out.n * 4));
            HIP(hipMemset(counter.p, 0, 8));
            m4::project(matrix, q.p, d.p, out.p, control.p, expert ? map.p : nullptr, down, counter.p);
            const size_t n      = size_t(tokens) * (expert ? 8 : 1) * rows;
            const auto   actual = out.get(), expected = ref.get();
            equal(actual, expected, n, "quant projection");
            for (size_t i = n; i < actual.size(); ++i) {
                unsigned bits;
                memcpy(&bits, &actual[i], 4);
                require(bits == 0x5a5a5a5a, "inactive output write");
            }
            const auto logical = static_cast<unsigned long long>(expert ? hu.count : 1) * rows * pitch;
            require(counter.get()[0] == logical, "logical unique bytes");
            candidate();
            equal(out.get(), expected, n, "uninstrumented projection");
            if (benchmark && tokens == 4) {
                std::array<float, 5> a, b;
                for (int round = 0; round < 5; ++round) {
                    if (round % 2) {
                        b[round] = timed(candidate);
                        a[round] = timed(baseline);
                    } else {
                        a[round] = timed(baseline);
                        b[round] = timed(candidate);
                    }
                }
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                const float base = a[2], joined = b[2];
                if (expert) {
                    measurements[type][down][overlap] = { base, joined };
                }
                std::printf(
                    "timing,%s,%d,%d,%d,T4,overlap=%d,union=%d,logical_bytes=%llu,baseline_us=%.3f,total_us=%.3f\n",
                    down   ? "down" :
                    expert ? "gu" :
                             "dense",
                    type, rows, cols, overlap, expert ? hu.count : 1, logical, base, joined);
            }
            if (expert && overlap == 2) {
                for (int bad = 0; bad < 3; ++bad) {
                    auto invalid = hi;
                    invalid[7]   = bad == 0 ? -1 : bad == 1 ? experts : invalid[0];
                    ids.put(invalid);
                    HIP(hipMemset(out.p, 0x5a, out.n * 4));
                    candidate();
                    const auto rejected = map.get()[0];
                    require(rejected.count == 0 && rejected.error == (bad == 2 ? 2 : 1), "invalid union rejection");
                    const auto guard = out.get();
                    for (float v : guard) {
                        unsigned bits;
                        memcpy(&bits, &v, 4);
                        require(bits == 0x5a5a5a5a, "invalid union store");
                    }
                }
            }
        }
    }
    // Device T rejection must not read poisoned selection or activation buffers.
    for (int bad : { 0, 5 }) {
        control.put({ { bad } });
        HIP(hipMemset(out.p, 0x5a, out.n * 4));
        if (expert) {
            m4::compact(ids.p, control.p, experts, map.p);
            require(map.get()[0].error == 3, "invalid T map");
        }
        m4::project(matrix, q.p, d.p, out.p, control.p, expert ? map.p : nullptr, down);
        for (float v : out.get()) {
            unsigned bits;
            memcpy(&bits, &v, 4);
            require(bits == 0x5a5a5a5a, "invalid T store");
        }
    }
    std::printf("pass,quant,type=%d,N=%d,K=%d,expert=%d,down=%d,weight_bytes=%zu,device_buffer_bytes=%zu\n", type, rows,
                cols, expert, down, w.n, allocation_bytes);
}

void run_f32(int rows, int cols) {
    Buffer<float>              w(size_t(rows) * cols), x(size_t(4) * cols), y(size_t(4) * rows), ref(y.n);
    Buffer<m4::Control>        c(1);
    Buffer<unsigned long long> counter(1);
    std::mt19937               random(21 + cols);
    std::vector<float>         hw(w.n), hx(x.n);
    for (auto & v : hw) {
        v = float(int(random() % 20001) - 10000) / 2000.f;
    }
    for (auto & v : hx) {
        v = float(int(random() % 20001) - 10000) / 2000.f;
    }
    w.put(hw);
    Matrix matrix{ w.p, 0, cols, rows, 1, 0 };
    for (int tokens = 1; tokens <= 4; ++tokens) {
        c.put({ { tokens } });
        auto poisoned = hx;
        std::fill(poisoned.begin() + tokens * cols, poisoned.end(), NAN);
        x.put(poisoned);
        for (int t = 0; t < tokens; ++t) {
            matvec_f32_hip(matrix, x.p + t * cols, ref.p + t * rows);
        }
        HIP(hipMemset(y.p, 0x5a, y.n * 4));
        HIP(hipMemset(counter.p, 0, 8));
        m4::project_f32(matrix, x.p, y.p, c.p, counter.p);
        const auto actual = y.get();
        equal(actual, ref.get(), size_t(tokens) * rows, "F32 projection");
        for (size_t i = size_t(tokens) * rows; i < actual.size(); ++i) {
            unsigned bits;
            memcpy(&bits, &actual[i], 4);
            require(bits == 0x5a5a5a5a, "F32 inactive output");
        }
        require(counter.get()[0] == w.n * 4, "F32 logical bytes");
    }
    std::printf("pass,f32,N=%d,K=%d\n", rows, cols);
}

#ifdef GUNGNIR_M4_STAGED_EXPERT_DOWN
// Explicit correctness-only mode. The parent supplies/binds the maintained
// 43-route fixture; no timing or implicit promotion follows from this test.
struct StagedRoute {
    int              tokens, count, index;
    std::vector<int> ids = std::vector<int>(32, -1234567);
};

std::vector<StagedRoute> staged_routes(const char * path) {
    std::ifstream input(path);
    require(input.good(), "staged route fixture unavailable");
    std::vector<StagedRoute> routes;
    std::string              line;
    size_t                   bytes = 0;
    while (std::getline(input, line)) {
        bytes += line.size() + 1;
        require(bytes <= (1u << 20), "staged route fixture exceeds bound");
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::replace(line.begin(), line.end(), '|', ' ');
        std::istringstream fields(line);
        StagedRoute        route{};
        require(bool(fields >> route.tokens >> route.count >> route.index), "staged route header");
        require(route.tokens >= 1 && route.tokens <= 4 && route.index == int(routes.size()) && routes.size() < 43,
                "staged route index/T");
        std::set<int> all;
        for (int t = 0; t < route.tokens; ++t) {
            std::set<int> selected;
            for (int s = 0; s < 8; ++s) {
                int & id = route.ids[t * 8 + s];
                require(bool(fields >> id) && id >= 0 && id < 256, "staged route ID");
                selected.insert(id);
                all.insert(id);
            }
            require(selected.size() == 8, "staged duplicate route");
        }
        std::string extra;
        require(!(fields >> extra) && int(all.size()) == route.count, "staged route extent/union");
        routes.push_back(route);
    }
    require(input.eof() && !input.bad() && routes.size() == 43, "staged requires all 43 routes");
    // The retained 43 routes stop at union24. Exercise the actual grid bound too.
    StagedRoute maximum{ 4, 32, 43 };
    std::iota(maximum.ids.begin(), maximum.ids.end(), 224);
    routes.push_back(maximum);
    return routes;
}

template <class T> struct StagedBuffer {
    static constexpr size_t Guard = 64;
    Buffer<T>               storage;
    T *                     p;
    size_t                  n;

    explicit StagedBuffer(size_t count) : storage(count + 2 * Guard), p(storage.p + Guard), n(count) { fill(); }

    void fill() { HIP(hipMemset(storage.p, 0x5a, storage.n * sizeof(T))); }

    void put(const std::vector<T> & values) {
        require(values.size() == n && n * sizeof(T) <= (8u << 20), "staged input extent");
        HIP(hipMemcpy(p, values.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }

    std::vector<T> get() const {
        require(n * sizeof(T) <= (8u << 20), "staged readback bound");
        std::vector<T> values(n);
        HIP(hipMemcpy(values.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return values;
    }

    void guards() const {
        std::array<unsigned char, Guard * sizeof(T)> bytes;
        for (const T * side : { storage.p, p + n }) {
            HIP(hipMemcpy(bytes.data(), side, bytes.size(), hipMemcpyDeviceToHost));
            for (unsigned char value : bytes) {
                require(value == 0x5a, "staged allocation redzone");
            }
        }
    }
};

struct StagedStream {
    hipStream_t stream;

    StagedStream() { HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking)); }

    ~StagedStream() { (void) hipStreamDestroy(stream); }
};

void staged_refusals(Matrix                  matrix,
                     const int8_t *          q,
                     const float *           d,
                     float *                 out,
                     const m4::Control *     control,
                     const m4::ExpertUnion * map) {
    for (int bad = 0; bad < 13; ++bad) {
        Matrix w = matrix;
        if (bad == 0) {
            w.type = 8;
        }
        if (bad == 1) {
            w.type = 12;
        }
        if (bad == 2) {
            w.rows = 2047;
        }
        if (bad == 3) {
            w.cols = 256;
        }
        if (bad == 4) {
            w.experts = 255;
        }
        if (bad == 5) {
            w.expert_stride = 2;
        }
        if (bad == 6) {
            w.expert_stride = SIZE_MAX & ~size_t(3);
        }
        if (bad == 7) {
            w.data = static_cast<const unsigned char *>(w.data) + 1;
        }
        bool refused = false;
        try {
            m4::project_staged_down(w, bad == 8 ? q + 1 : q, d, bad == 9 ? nullptr : out, bad == 10 ? nullptr : control,
                                    bad == 11 ? nullptr : map, bad != 12);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        require(refused, "staged unsupported/invalid host input accepted");
    }
}

void run_staged_down(const char * path) {
    const auto    routes = staged_routes(path);
    constexpr int K = 512, N = 2048;
    for (int type : { 13, 14 }) {
        const int    bytes            = type == 13 ? 176 : 210;
        const size_t weight_bytes     = size_t(256) * N * 2 * bytes;
        // Conservative total for this model-free fixture, including redzones.
        const size_t allocation_bound = weight_bytes + (8u << 20);
        size_t       free, total;
        HIP(hipMemGetInfo(&free, &total));
        require(allocation_bound < 1000000000 && allocation_bound <= (size_t(32) << 30) &&
                    free >= allocation_bound + (size_t(2) << 30),
                "staged native cap/reserve");
        StagedBuffer<unsigned char> w(weight_bytes);
        StagedBuffer<float>       x(32 * K), d(32 * K / 32), sum(d.n), dr(d.n), sr(d.n), out(32 * N), reference(out.n);
        StagedBuffer<int8_t>      q(32 * K), qr(q.n);
        StagedBuffer<int>         ids(32);
        StagedBuffer<m4::Control> control(1);
        StagedBuffer<m4::ExpertUnion>    map(1);
        StagedBuffer<unsigned long long> counter(1);
        StagedStream                     stream;
        Matrix                           matrix{ w.p, type, K, N, 256, size_t(N) * 2 * bytes };
        generate<<<160, 256>>>(w.p, w.n / bytes, type);
        HIP(hipGetLastError());
        std::mt19937       random(19 + type + N);
        std::vector<float> input(x.n);
        for (float & value : input) {
            value = float(int(random() % 20001) - 10000) / 2000.f;
        }
        std::fill_n(input.begin(), 32, 0.f);
        for (int i = 32; i < 64; ++i) {
            input[i] = (i % 2 ? -1.f : 1.f) * 0x1p-24f;
        }
        staged_refusals(matrix, q.p, d.p, out.p, control.p, map.p);
        for (const auto & route : routes) {
            control.put({ { route.tokens } });
            ids.put(route.ids);
            auto         poisoned = input;
            const size_t active   = size_t(route.tokens) * 8 * K;
            std::fill(poisoned.begin() + active, poisoned.end(), NAN);
            x.put(poisoned);
            q.fill();
            d.fill();
            sum.fill();
            qr.fill();
            dr.fill();
            sr.fill();
            reference.fill();
            m4::quantize(x.p, q.p, d.p, sum.p, K, true, control.p);
            m4::compact(ids.p, control.p, 256, map.p);
            // Independent quantization AND matvec per token/slot: no tested
            // quantization buffers, union helper or staged gather are reused.
            for (int t = 0; t < route.tokens; ++t) {
                for (int s = 0; s < 8; ++s) {
                    const size_t row = size_t(t) * 8 + s, base = row * K;
                    quantize_q8_1_hip(x.p + base, qr.p + base, dr.p + base / 32, sr.p + base / 32, K, 1);
                    matvec_q8_1_hip(matrix, qr.p + base, dr.p + base / 32, sr.p + base / 32, reference.p + row * N,
                                    ids.p + row, 1, true);
                }
            }
            HIP(hipDeviceSynchronize());
            const auto expected = reference.get(), hd = d.get(), hs = sum.get();
            const auto hq = q.get();
            for (size_t i = 0; i < size_t(route.tokens) * 8 * N; ++i) {
                require(std::isfinite(expected[i]), "staged nonfinite independent reference");
            }
            equal(hq, qr.get(), q.n, "staged independent quant bytes");
            equal(hd, dr.get(), d.n, "staged independent quant scales");
            equal(hs, sr.get(), sum.n, "staged independent quant sums");
            const auto original_map = map.get();
            map_check(original_map[0], route.ids, route.tokens);
            require(original_map[0].count == route.count, "staged union count");
            for (int arm = 0; arm < 3; ++arm) {
                out.fill();
                counter.put({ 0 });
                HIP(hipDeviceSynchronize());
                if (arm == 0) {
                    m4::project(matrix, q.p, d.p, out.p, control.p, map.p, true, counter.p);
                } else {
                    m4::project_staged_down(matrix, q.p, d.p, out.p, control.p, map.p, true,
                                            arm == 1 ? counter.p : nullptr, stream.stream);
                    HIP(hipStreamSynchronize(stream.stream));
                }
                equal(out.get(), expected, out.n, "staged full output/inactive equality");
                const auto logical = static_cast<unsigned long long>(route.count) * matrix.expert_stride;
                require(counter.get()[0] == (arm == 2 ? 0 : logical), "staged actual compressed-load count");
                equal(q.get(), hq, q.n, "staged changed quant input");
                equal(d.get(), hd, d.n, "staged changed scales");
                equal(sum.get(), hs, sum.n, "staged changed sums");
                equal(x.get(), poisoned, x.n, "staged changed activation");
                equal(ids.get(), route.ids, ids.n, "staged changed IDs");
                require(std::memcmp(map.get().data(), original_map.data(), sizeof(m4::ExpertUnion)) == 0,
                        "staged changed map");
                require(control.get()[0].tokens == route.tokens, "staged changed control");
                w.guards();
                x.guards();
                q.guards();
                qr.guards();
                d.guards();
                sum.guards();
                dr.guards();
                sr.guards();
                out.guards();
                reference.guards();
                ids.guards();
                control.guards();
                map.guards();
                counter.guards();
            }
            // Invalid IDs/duplicates and invalid T flow through the SAME compact
            // primitive as production. A rejected map must cause zero work.
            for (int bad = 0; bad < 5; ++bad) {
                auto invalid = route.ids;
                if (bad < 3) {
                    invalid[7] = bad == 0 ? -1 : bad == 1 ? 256 : invalid[0];
                }
                ids.put(invalid);
                control.put({ { bad < 3 ? route.tokens : bad == 3 ? 0 : 5 } });
                m4::compact(ids.p, control.p, 256, map.p);
                const auto rejected = map.get()[0];
                require(rejected.count == 0 && rejected.error == (bad == 2 ? 2 :
                                                                  bad < 3  ? 1 :
                                                                             3),
                        "staged invalid route/T map");
                out.fill();
                counter.put({ 0 });
                const auto untouched = out.get();
                m4::project_staged_down(matrix, q.p, d.p, out.p, control.p, map.p, true, counter.p);
                equal(out.get(), untouched, out.n, "staged invalid route/T store");
                require(counter.get()[0] == 0, "staged invalid route/T counted bytes");
                equal(q.get(), hq, q.n, "staged rejected input changed");
                equal(d.get(), hd, d.n, "staged rejected scales changed");
                out.guards();
                q.guards();
                d.guards();
                w.guards();
                counter.guards();
            }
            std::printf("pass,staged-down,type=%d,route=%d,T=%d,union=%d,correctness-only\n", type, route.index,
                        route.tokens, route.count);
        }
    }
    HIP(hipDeviceSynchronize());
}
#endif

int main(int argc, char ** argv) {
    try {
        if (argc > 1 && std::strcmp(argv[1], "--staged-expert-routes") == 0) {
#ifdef GUNGNIR_M4_STAGED_EXPERT_DOWN
            require(argc == 3, "staged mode requires the parent-bound route fixture path");
            run_staged_down(argv[2]);
            std::printf("PASS staged expert correctness only; checks=%zu (not admission or timing)\n", checks);
            return 0;
#else
            throw std::invalid_argument("staged expert candidate was not compiled");
#endif
        }
        hipDeviceProp_t p;
        HIP(hipGetDeviceProperties(&p, 0));
        size_t free, total;
        HIP(hipMemGetInfo(&free, &total));
        std::printf("device,%s,%s,CUs=%d,free=%zu,total=%zu,union_bytes=%zu\n", p.name, p.gcnArchName,
                    p.multiProcessorCount, free, total, sizeof(m4::ExpertUnion));
        m4::report_resources();
        for (int type : { 8, 100, 101 }) {
            if (type == 8) {
                run_gdn();
                run_mask_six(2048, 6144);
                run_mask_six(6144, 2048);
                run_wide(type, 8192, 2048);
                for (int n : { 256, 512, 2048, 6144 }) {
                    run_wide(type, n, 2048);
                }
                run_wide(type, 2048, 6144);
                run_wide(type, 2048, 10240);
                run_wide(type, 2048, 10240, true);
                run_wide(type, 256, 2048, true);
                run_wide(type, 2048, 4096);
                run_wide(type, 2048, 512);
            }
            run_wide(type, 7, type == 8 ? 288 : 256);
            run_wide(type, 33, 2048);
            if (type == 100) {
                // Qwen4 MQ4 verifier: compare every query to solo decode on
                // shapes that also select the four-token WMMA path in project().
                run_wide(type, 512, 2048);
                run_wide(type, 2048, 512);
                run_wide(type, 2048, 4096);
            }
        }
        for (int type : { 8, 12, 13, 14 }) {
            schedule_test(type);
            run_quant(type, 7, 256, false, false, false);
            run_quant(type, 513, 2048, false, false, true);
            run_quant(type, 7, 512, true, false, false);
            run_quant(type, 7, 512, true, true, false);
            if (type == 12 || type == 13) {
                run_quant(type, 512, 2048, true, false, true);
            }
            if (type == 13 || type == 14) {
                run_quant(type, 2048, 512, true, true, true);
            }
        }
        run_quant(8, 2048, 2048, false, false, true);
        for (int gu : { 12, 13 }) {
            for (int overlap = 0; overlap < 4; ++overlap) {
                const auto  a = measurements[gu][0][overlap], b = measurements[gu + 1][1][overlap];
                const float base = 2 * a.baseline + b.baseline, candidate = 2 * a.candidate + b.candidate;
                std::printf(
                    "weighted,2GU+down,GU=%d,down=%d,T4,overlap=%d,baseline_us=%.3f,total_us=%.3f,speedup=%.3f\n", gu,
                    gu + 1, overlap, base, candidate, base / candidate);
            }
        }
        for (int cols : { 2, 64, 66, 128, 256, 512, 2048 }) {
            run_f32(33, cols);
        }
        run_f32(256, 2048);
        run_f32(16, 2048);
        // Full vocabulary allocation: 540,344,320 bytes; process stays <1GB.
        if (argc == 1) {
            run_quant(8, 248320, 2048, false, false, true);
        }
        HIP(hipDeviceSynchronize());
        std::printf("PASS checks=%zu (component only)\n", checks);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
