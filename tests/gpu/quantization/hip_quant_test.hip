#include "backend.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void check(hipError_t error) {
    if (error != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(error));
    }
}

void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <class T> struct Device {
    T *    p;
    size_t n;

    explicit Device(size_t count) : n(count) { check(hipMalloc(reinterpret_cast<void **>(&p), n * sizeof(T))); }

    explicit Device(const std::vector<T> & v) : Device(v.size()) {
        check(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }

    ~Device() { (void) hipFree(p); }

    std::vector<T> get() const {
        std::vector<T> v(n);
        check(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

float half_at(const unsigned char * p) {
    const unsigned h        = p[0] + 256u * p[1];
    const int      exponent = h / 1024 % 32;
    const float value = exponent ? std::ldexp(float(1024 + h % 1024), exponent - 25) : std::ldexp(float(h % 1024), -24);
    return h & 32768 ? -value : value;
}

void put16(unsigned char * p, unsigned h) {
    p[0] = h;
    p[1] = h >> 8;
}

int signed_byte(unsigned x) {
    return x < 128 ? int(x) : int(x) - 256;
}

float half(float x) {
    return float(static_cast<_Float16>(x));
}

// Decode each individual GGUF weight to its multiplicative and offset parts.
// Scalar arithmetic and indexing are deliberately independent of packed GPU dots.
void decode(const unsigned char * p, int type, int i, double & a, double & offset) {
    offset = 0;
    if (type == 8) {
        a = double(half_at(p)) * signed_byte(p[2 + i]);
    } else if (type == 14) {
        const int half_block = i / 128, index = i % 128;
        const int low_index = half_block * 64 + index % 64;
        const int low       = index < 64 ? p[low_index] % 16 : p[low_index] / 16;
        const int high      = p[128 + half_block * 32 + index % 32] / (1 << (2 * (index / 32))) % 4;
        a                   = double(half_at(p + 208)) * signed_byte(p[192 + i / 16]) * (low + 16 * high - 32);
    } else {
        const int g = i / 32;
        int       scales[8], mins[8];
        for (int j = 0; j < 4; ++j) {
            scales[j]     = p[4 + j] % 64;
            mins[j]       = p[8 + j] % 64;
            scales[4 + j] = p[12 + j] % 16 + p[4 + j] / 64 * 16;
            mins[4 + j]   = p[12 + j] / 16 + p[8 + j] / 64 * 16;
        }
        const int packed = p[(type == 12 ? 16 : 48) + i / 64 * 32 + i % 32];
        int       q      = g % 2 ? packed / 16 : packed % 16;
        if (type == 13) {
            q += (p[16 + i % 32] / (1 << g) % 2) * 16;
        }
        a      = double(half_at(p)) * scales[g] * q;
        offset = double(half_at(p + 2)) * mins[g];
    }
}

template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "invalid arguments accepted");
}

void run(int type, int cols, int rows, bool separate, bool dense, hipStream_t stream) {
    const int                  count = dense ? 1 : 8, experts = dense ? 1 : 11;
    const int                  block_size = type == 8 ? 32 : 256;
    const int                  bytes      = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
    const size_t               pitch = size_t(cols / block_size) * bytes, stride = pitch * rows + 67;
    std::mt19937               rng(391 + type + cols + rows);
    std::vector<unsigned char> raw(stride * experts, 0xA5);
    for (int expert = 0; expert < experts; ++expert) {
        for (int row = 0; row < rows; ++row) {
            for (int block = 0; block < cols / block_size; ++block) {
                auto p = raw.data() + expert * stride + row * pitch + block * bytes;
                for (int i = 0; i < bytes; ++i) {
                    p[i] = rng() % 256;
                }
                put16(p + (type == 14 ? 208 : 0), 0x1800 + rng() % 1024);
                if (type == 12 || type == 13) {
                    put16(p + 2, 0x2000 + rng() % 1024);
                }
                if (type == 14) {
                    // Include both signed extremes and zero, independent of random luck.
                    p[192] = 128;
                    p[193] = 127;
                    p[194] = 0;
                    p[195] = 255;
                }
            }
        }
    }
    const int          inputs = separate ? count : 1;
    std::vector<float> input(size_t(cols) * inputs);
    for (auto & v : input) {
        v = (int(rng() % 2001) - 731) / 997.f;
    }
    for (int slot = 0; slot < inputs; ++slot) {
        auto p = input.data() + size_t(slot) * cols;
        std::fill(p, p + 32, 0.f);
        if (cols >= 96) {
            for (int j = 32; j < 64; ++j) {
                p[j] = -0.0317f * (j - 31);
            }
            p[64] = 127.f;
            p[65] = 0.5f;
            p[66] = -0.5f;
            p[67] = 1.5f;
            p[68] = -1.5f;
        }
    }
    std::vector<int8_t> quant(input.size());
    std::vector<float>  scales(input.size() / 32), sums(scales.size());
    bool                distinct = false;
    for (size_t g = 0; g < scales.size(); ++g) {
        float maximum = 0, tree[32];
        for (int j = 0; j < 32; ++j) {
            tree[j] = input[g * 32 + j];
            maximum = std::max(maximum, std::abs(tree[j]));
        }
        const float d     = maximum / 127.f;
        int         total = 0;
        for (int j = 0; j < 32; ++j) {
            quant[g * 32 + j] = maximum == 0 ? 0 : int8_t(std::round(input[g * 32 + j] / d));
            total += quant[g * 32 + j];
        }
        // Lane zero's descending butterfly sum, without quantization error.
        for (int step = 16; step; step /= 2) {
            for (int j = 0; j < step; ++j) {
                tree[j] += tree[j + step];
            }
        }
        scales[g] = half(d);
        sums[g]   = half(tree[0]);
        distinct |= sums[g] != half(d * total);
    }
    require(cols < 96 || distinct, "fixture does not distinguish HIP and Vulkan sums");
    Device<float>  dx(input), ds(scales.size()), dm(sums.size()), dy(size_t(rows) * count + 1);
    Device<int8_t> dq(quant.size());
    check(hipMemsetAsync(dy.p, 0, dy.n * sizeof(float), stream));
    gungnir::quantize_q8_1_hip(dx.p, dq.p, ds.p, dm.p, cols, inputs, stream);
    check(hipStreamSynchronize(stream));
    require(dq.get() == quant, "HIP activation integer mismatch");
    require(ds.get() == scales, "HIP activation half-scale mismatch");
    require(dm.get() == sums, "HIP original floating sum mismatch");
    const std::vector<int> ids = dense ? std::vector<int>{ 0 } : std::vector<int>{ 10, 3, 8, 1, 9, 0, 5, 7 };
    Device<int>            selected(ids);
    Device<unsigned char>  weights(raw);
    gungnir::Matrix        w{ weights.p, type, cols, rows, experts, dense ? 0 : stride };
    auto                   launch = [&](gungnir::Matrix matrix, const int * selection, int n) {
        gungnir::matvec_q8_1_hip(matrix, dq.p, ds.p, dm.p, dy.p, selection, n, separate, stream);
    };
    launch(w, dense ? nullptr : selected.p, count);
    check(hipStreamSynchronize(stream));
    const auto got = dy.get();
    for (int slot = 0; slot < count; ++slot) {
        for (int row = 0; row < rows; ++row) {
            double reference = 0, magnitude = 0;
            for (int i = 0; i < cols; ++i) {
                const auto p = raw.data() + stride * ids[slot] + pitch * row + (i / block_size) * bytes;
                double     a, offset;
                decode(p, type, i % block_size, a, offset);
                const size_t ix         = size_t(separate ? slot : 0) * cols + i;
                const double term       = a * scales[ix / 32] * quant[ix];
                // K-quant MMVQ uses reconstructed integer sums, not Q8_1 ds.y.
                const double correction = offset * scales[ix / 32] * quant[ix];
                reference += term - correction;
                magnitude += std::abs(term) + std::abs(correction);
            }
            const double error = got[size_t(slot) * rows + row] - reference;
            require(std::isfinite(error) && std::abs(error) < 5e-7 * magnitude + 2e-6, "native GGUF dot mismatch");
        }
    }
    require(got.back() == 0, "output overrun");
    rejects([&] { gungnir::quantize_q8_1_hip(dx.p, dq.p, ds.p, dm.p, 31, inputs, stream); });
    rejects([&] { gungnir::quantize_q8_1_hip(dx.p, dq.p, ds.p, dm.p, cols, 0, stream); });
    rejects([&] { gungnir::quantize_q8_1_hip(nullptr, dq.p, ds.p, dm.p, cols, inputs, stream); });
    auto bad          = w;
    bad.expert_stride = pitch * rows - 1;
    rejects([&] { launch(bad, selected.p, count); });
    bad               = w;
    bad.expert_stride = std::numeric_limits<size_t>::max();
    bad.experts       = 2;
    rejects([&] { launch(bad, selected.p, 1); });
    bad      = w;
    bad.cols = 31;
    rejects([&] { launch(bad, selected.p, count); });
    bad      = w;
    bad.type = 2;
    rejects([&] { launch(bad, selected.p, count); });
    rejects([&] { launch(w, selected.p, 0); });
    if (!dense) {
        rejects([&] { launch(w, nullptr, count); });
        rejects([&] { launch(w, selected.p, 12); });
        std::vector<int> invalid{ -1, experts, 8, 1, 9, 0, 5, 7 };
        Device<int>      invalid_ids(invalid);
        launch(w, invalid_ids.p, count);
        check(hipStreamSynchronize(stream));
        const auto invalid_out = dy.get();
        for (int i = 0; i < 2 * rows; ++i) {
            require(std::isnan(invalid_out[i]), "invalid ID must produce NaN");
        }
    }
    std::cout << "PASS HIP type=" << type << " K=" << cols << " rows=" << rows << " separate=" << separate
              << " dense=" << dense << '\n';
}
}  // namespace

int main() {
    try {
        hipStream_t stream;
        check(hipStreamCreate(&stream));
        for (int type : { 8, 12, 13, 14 }) {
            for (int cols : { 256, 512, 2048, 4096 }) {
                for (int rows : { 1, 7 }) {
                    run(type, cols, rows, false, true, stream);
                    run(type, cols, rows, false, false, stream);
                    run(type, cols, rows, true, false, stream);
                }
            }
        }
        run(8, 32, 7, false, true, stream);
        run(8, 96, 7, true, false, stream);
        check(hipStreamDestroy(stream));
        std::cout << "PASS HIP original-sum Q8_1, four native formats, dense/experts and validation\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
