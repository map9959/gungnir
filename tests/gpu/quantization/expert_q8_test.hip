#include "backend.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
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
        std::vector<T> out(n);
        check(hipMemcpy(out.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }
};

// Host IEEE half conversion is independent of HIP's device conversion helpers.
float rounded_half(float value) {
    return float(static_cast<_Float16>(value));
}

float half_at(const unsigned char * p) {
    const unsigned h        = p[0] + 256u * p[1];
    const int      exponent = (h / 1024) % 32;
    const float value = exponent ? std::ldexp(float(1024 + h % 1024), exponent - 25) : std::ldexp(float(h % 1024), -24);
    return h & 32768 ? -value : value;
}

void put16(unsigned char * p, unsigned value) {
    p[0] = value;
    p[1] = value >> 8;
}

void run(int type, int cols, int rows, bool separate, hipStream_t stream) {
    constexpr int              count = 8, experts = 11;
    const int                  bytes  = type == 12 ? 144 : 176;
    const size_t               pitch  = size_t(cols / 256) * bytes;
    const size_t               stride = pitch * rows + 67;  // Also exercise unaligned expert bases.
    std::mt19937               rng(197 + cols + rows);
    std::vector<unsigned char> raw(stride * experts, 0xA5);
    for (int expert = 0; expert < experts; ++expert) {
        for (int row = 0; row < rows; ++row) {
            auto p = raw.data() + stride * expert + pitch * row;
            for (size_t i = 0; i < pitch; ++i) {
                p[i] = rng() % 256;
            }
            for (size_t i = 0; i < pitch; i += bytes) {
                put16(p + i, 0x1800 + rng() % 1024);
                put16(p + i + 2, 0x2000 + rng() % 1024);
            }
        }
    }
    const int          inputs = separate ? count : 1;
    std::vector<float> input(size_t(cols) * inputs);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = (int(rng() % 2001) - 731) / 997.f;
    }
    // Zero blocks, all-negative blocks, and exact positive/negative halfway values.
    for (int slot = 0; slot < inputs; ++slot) {
        auto p = input.data() + size_t(slot) * cols;
        std::fill(p, p + 32, 0.f);
        for (int j = 32; j < 64; ++j) {
            p[j] = -0.0317f * (j - 31);
        }
        p[64] = 127.f;
        p[65] = 0.5f;
        p[66] = -0.5f;
        p[67] = 1.5f;
        p[68] = -1.5f;
    }
    std::vector<int8_t> quant(input.size());
    std::vector<float>  scales(input.size() / 32), sums(scales.size());
    bool                distinguish_sum = false;
    for (size_t g = 0; g < scales.size(); ++g) {
        float maximum = 0;
        for (int j = 0; j < 32; ++j) {
            maximum = std::max(maximum, std::abs(input[g * 32 + j]));
        }
        const float d     = maximum / 127.f;
        const float inv   = d ? 1.f / d : 0.f;
        int         total = 0;
        for (int j = 0; j < 32; ++j) {
            quant[g * 32 + j] = int8_t(std::round(input[g * 32 + j] * inv));
            total += quant[g * 32 + j];
        }
        scales[g] = rounded_half(d);
        sums[g]   = rounded_half(d * float(total));
        distinguish_sum |= sums[g] != rounded_half(scales[g] * float(total));
    }
    require(distinguish_sum, "fixture must distinguish independently rounded scaled sums");
    Device<float>  dx(input), ds(scales.size()), dm(sums.size()), dy(size_t(rows) * count + 1);
    Device<int8_t> dq(quant.size());
    check(hipMemsetAsync(dy.p, 0, dy.n * sizeof(float), stream));
    gungnir::quantize_q8_1(dx.p, dq.p, ds.p, dm.p, cols, inputs, stream);
    check(hipStreamSynchronize(stream));
    require(dq.get() == quant, "Q8_1 integer rounding mismatch");
    require(ds.get() == scales, "Q8_1 fp16 scale mismatch");
    require(dm.get() == sums, "Q8_1 fp16 scaled sum mismatch");

    const std::vector<int> ids{ 10, 3, 8, 1, 9, 0, 5, 7 };
    Device<int>            selected(ids);
    Device<unsigned char>  weights(raw);
    gungnir::Matrix        w{ weights.p, type, cols, rows, experts, stride };
    gungnir::expert_matvec_q8_1(w, dq.p, ds.p, dm.p, dy.p, selected.p, count, separate, stream);
    check(hipStreamSynchronize(stream));
    const auto got    = dy.get();
    double     error2 = 0, reference2 = 0;
    for (int slot = 0; slot < count; ++slot) {
        for (int row = 0; row < rows; ++row) {
            double reference = 0, magnitude = 0;
            for (int block = 0; block < cols / 256; ++block) {
                const auto p = raw.data() + stride * ids[slot] + pitch * row + block * bytes;
                int        scale[8], minimum[8];
                for (int j = 0; j < 4; ++j) {
                    scale[j]       = p[4 + j] % 64;
                    minimum[j]     = p[8 + j] % 64;
                    scale[j + 4]   = p[12 + j] % 16 + p[4 + j] / 64 * 16;
                    minimum[j + 4] = p[12 + j] / 16 + p[8 + j] / 64 * 16;
                }
                for (int g = 0; g < 8; ++g) {
                    const size_t group = size_t(separate ? slot : 0) * (cols / 32) + block * 8 + g;
                    int          dot   = 0;
                    for (int j = 0; j < 32; ++j) {
                        const unsigned packed = p[(type == 12 ? 16 : 48) + (g / 2) * 32 + j];
                        int            q      = g % 2 ? packed / 16 : packed % 16;
                        if (type == 13) {
                            q += (p[16 + j] / (1 << g) % 2) * 16;
                        }
                        dot += q * int(quant[group * 32 + j]);
                    }
                    const double a = double(half_at(p)) * scale[g] * scales[group] * dot;
                    const double b = double(half_at(p + 2)) * minimum[g] * sums[group];
                    reference += a - b;
                    magnitude += std::abs(a) + std::abs(b);
                }
            }
            const double error = got[size_t(slot) * rows + row] - reference;
            require(std::isfinite(error) && std::abs(error) < 4e-7 * magnitude + 2e-6,
                    "Q4_K/Q5_K Q8_1 expert dot mismatch");
            error2 += error * error;
            reference2 += reference * reference;
        }
    }
    require(got.back() == 0, "row-tail write overrun");
    std::cout << "PASS type=" << type << " K=" << cols << " rows=" << rows << " separate=" << separate
              << " relative_L2=" << std::sqrt(error2 / reference2) << '\n';

    auto rejects = [](auto call) {
        bool rejected = false;
        try {
            call();
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "invalid shape/stride was accepted");
    };
    rejects([&] { gungnir::quantize_q8_1(dx.p, dq.p, ds.p, dm.p, 255, inputs, stream); });
    rejects([&] { gungnir::quantize_q8_1(dx.p, dq.p, ds.p, dm.p, cols, 0, stream); });
    auto bad          = w;
    bad.expert_stride = pitch * rows - 1;
    rejects([&] { gungnir::expert_matvec_q8_1(bad, dq.p, ds.p, dm.p, dy.p, selected.p, count, separate, stream); });
    bad      = w;
    bad.cols = 255;
    rejects([&] { gungnir::expert_matvec_q8_1(bad, dq.p, ds.p, dm.p, dy.p, selected.p, count, separate, stream); });
    rejects([&] { gungnir::expert_matvec_q8_1(w, dq.p, ds.p, dm.p, dy.p, selected.p, 12, separate, stream); });
}
}  // namespace

int main() {
    try {
        hipStream_t stream;
        check(hipStreamCreate(&stream));
        for (int type : { 12, 13 }) {
            for (int cols : { 256, 512, 2048 }) {
                for (int rows : { 1, 7 }) {
                    for (bool separate : { false, true }) {
                        run(type, cols, rows, separate, stream);
                    }
                }
            }
        }
        check(hipStreamDestroy(stream));
        std::cout << "PASS Q8_1 preparation, native expert dots, validation, eight IDs and row tails\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
