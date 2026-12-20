#include "backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace gungnir;

void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

template <class T> struct Device {
    T *    p;
    size_t n;

    explicit Device(size_t count) : n(count) { check(hipMalloc(reinterpret_cast<void **>(&p), n * sizeof(T))); }

    explicit Device(const std::vector<T> & v) : Device(v.size()) { put(v); }

    ~Device() { (void) hipFree(p); }

    void put(const std::vector<T> & v) { check(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice)); }

    std::vector<T> get() {
        std::vector<T> v(n);
        check(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

void near(const std::vector<float> & got, const std::vector<float> & expected, const char * label, float tol = 3e-5f) {
    if (got.size() < expected.size()) {
        throw std::runtime_error("size mismatch");
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(got[i]) || std::abs(got[i] - expected[i]) > tol * (1 + std::abs(expected[i]))) {
            throw std::runtime_error(std::string(label) + " at " + std::to_string(i) + ": " + std::to_string(got[i]) +
                                     " vs " + std::to_string(expected[i]));
        }
    }
}

// CPU conversion uses integer IEEE fields, independently of HIP half helpers.
float half(const unsigned char * p) {
    unsigned h   = p[0] | unsigned(p[1]) << 8;
    int      exp = (h >> 10) & 31;
    float    v   = exp ? std::ldexp(float(1024 + (h & 1023)), exp - 25) : std::ldexp(float(h & 1023), -24);
    return h & 32768 ? -v : v;
}

void put16(unsigned char * p, unsigned v) {
    p[0] = v;
    p[1] = v >> 8;
}

int block_size(int t) {
    return t == 8 ? 32 : t >= 12 && t <= 14 ? 256 : 1;
}

int block_bytes(int t) {
    switch (t) {
        case 0:
            return 4;
        case 1:
        case 30:
            return 2;
        case 8:
            return 34;
        case 12:
            return 144;
        case 13:
            return 176;
        default:
            return 210;
    }
}

std::vector<float> decode(const unsigned char * p, int t, int cols) {
    int                bs = block_size(t), bytes = block_bytes(t);
    std::vector<float> out(((cols + bs - 1) / bs) * bs);
    for (size_t base = 0; base < out.size(); base += bs, p += bytes) {
        if (t == 0) {
            std::memcpy(&out[base], p, 4);
            continue;
        }
        if (t == 1) {
            out[base] = half(p);
            continue;
        }
        if (t == 30) {
            unsigned u = (unsigned(p[0]) | unsigned(p[1]) << 8) << 16;
            std::memcpy(&out[base], &u, 4);
            continue;
        }
        if (t == 8) {
            for (int j = 0; j < 32; ++j) {
                out[base + j] = half(p) * int(static_cast<int8_t>(p[2 + j]));
            }
            continue;
        }
        if (t == 12 || t == 13) {
            int scales[8], mins[8];
            for (int j = 0; j < 4; ++j) {
                scales[j]     = p[4 + j] % 64;
                mins[j]       = p[8 + j] % 64;
                scales[j + 4] = (p[12 + j] % 16) + (p[4 + j] / 64) * 16;
                mins[j + 4]   = (p[12 + j] / 16) + (p[8 + j] / 64) * 16;
            }
            const auto q = p + (t == 12 ? 16 : 48);
            for (int pair = 0; pair < 4; ++pair) {
                for (int j = 0; j < 32; ++j) {
                    int a = q[32 * pair + j] % 16, b = q[32 * pair + j] / 16;
                    if (t == 13) {
                        a += ((p[16 + j] / (1 << (2 * pair))) % 2) * 16;
                        b += ((p[16 + j] / (1 << (2 * pair + 1))) % 2) * 16;
                    }
                    out[base + 64 * pair + j] = half(p) * scales[2 * pair] * a - half(p + 2) * mins[2 * pair];
                    out[base + 64 * pair + 32 + j] =
                        half(p) * scales[2 * pair + 1] * b - half(p + 2) * mins[2 * pair + 1];
                }
            }
        } else {
            for (int h = 0; h < 2; ++h) {
                for (int l = 0; l < 32; ++l) {
                    const int high = p[128 + h * 32 + l];
                    const int q[4] = { (p[h * 64 + l] & 15) | ((high & 3) << 4),
                                       (p[h * 64 + l + 32] & 15) | (((high >> 2) & 3) << 4),
                                       (p[h * 64 + l] >> 4) | (((high >> 4) & 3) << 4),
                                       (p[h * 64 + l + 32] >> 4) | (((high >> 6) & 3) << 4) };
                    for (int j = 0; j < 4; ++j) {
                        out[base + h * 128 + j * 32 + l] =
                            half(p + 208) * int(static_cast<int8_t>(p[192 + h * 8 + 2 * j + l / 16])) * (q[j] - 32);
                    }
                }
            }
        }
    }
    out.resize(cols);
    return out;
}

void matrix_tests(hipStream_t stream) {
    std::mt19937 rng(119);
    for (int type : { 0, 1, 30, 8, 12, 13, 14 }) {
        for (int cols : { 1, 31, 32, 33, 255, 256, 259, 512 }) {
            const int    rows = 7, experts = 11, count = 8;
            const size_t pitch  = size_t((cols + block_size(type) - 1) / block_size(type)) * block_bytes(type);
            const size_t stride = ((pitch * rows + 63) / 64) * 64 + 64;
            std::vector<unsigned char>      raw(stride * experts, 0xA5);
            std::vector<std::vector<float>> dense;
            for (int e = 0; e < experts; ++e) {
                for (int r = 0; r < rows; ++r) {
                    auto row = raw.data() + stride * e + pitch * r;
                    for (size_t j = 0; j < pitch; ++j) {
                        row[j] = rng() & 255;
                    }
                    for (size_t j = 0; j < pitch; j += block_bytes(type)) {
                        auto p = row + j;
                        if (type == 0) {
                            float f = (int(rng() % 2001) - 1000) / 773.f;
                            std::memcpy(p, &f, 4);
                        } else if (type == 30) {
                            put16(p, 0x3e00 + rng() % 384 + (rng() % 2) * 0x8000);
                        } else if (type == 1) {
                            put16(p, 0x3000 + rng() % 2048 + (rng() % 2) * 0x8000);
                        } else if (type == 14) {
                            put16(p + 208, 0x1400 + rng() % 1024);
                        } else {
                            put16(p, 0x1800 + rng() % 1024);
                            if (type != 8) {
                                put16(p + 2, 0x2000 + rng() % 1024);
                            }
                        }
                    }
                    dense.push_back(decode(row, type, cols));
                }
            }
            Device<unsigned char> data(raw);
            Matrix                w{ data.p, type, cols, rows, experts, stride };
            std::vector<float>    x(cols * count);
            for (auto & v : x) {
                v = (int(rng() % 2001) - 1000) / 997.f;
            }
            Device<float> dx(x), dy(rows * count), de(cols);
            embedding(w, 5, de.p, stream);
            check(hipStreamSynchronize(stream));
            near(de.get(), dense[5], "embedding", 1e-6f);
            auto reference = [&](const std::vector<int> & ids, bool separate) {
                std::vector<float> result(ids.size() * rows);
                for (size_t s = 0; s < ids.size(); ++s) {
                    for (int r = 0; r < rows; ++r) {
                        double sum = 0;
                        for (int k = 0; k < cols; ++k) {
                            sum += double(dense[ids[s] * rows + r][k]) * x[(separate ? s * cols : 0) + k];
                        }
                        result[s * rows + r] = sum;
                    }
                }
                return result;
            };
            matvec(w, dx.p, dy.p, stream);
            check(hipStreamSynchronize(stream));
            near(dy.get(), reference({ 0 }, false), "matvec");
            std::vector<int> ids{ 10, 3, 8, 1, 9, 0, 5, 7 };
            Device<int>      selected(ids);
            for (bool separate : { false, true }) {
                expert_matvec(w, dx.p, dy.p, selected.p, count, separate, stream);
                check(hipStreamSynchronize(stream));
                near(dy.get(), reference(ids, separate), "expert matvec");
            }
        }
    }
    std::cout << "PASS native matrix/dequant: 7 types x 8 K sizes, row tails, padded expert stride, 8 "
                 "selected IDs, both input layouts\n";
}

void vector_tests(hipStream_t stream) {
    for (int n : { 1, 31, 257, 1027 }) {
        std::vector<float> x(n), w(n), expected(n);
        for (int i = 0; i < n; ++i) {
            x[i] = std::sin(float(i + 1)) * 4;
            w[i] = std::cos(float(i)) * 0.7f;
        }
        Device<float> dx(x), dw(w), out(n);
        double        squares = 0;
        for (float v : x) {
            squares += double(v) * v;
        }
        for (int i = 0; i < n; ++i) {
            expected[i] = x[i] / std::sqrt(squares / n + 1e-5) * w[i];
        }
        rms_norm(dx.p, dw.p, out.p, n, 1e-5f, stream);
        check(hipStreamSynchronize(stream));
        near(out.get(), expected, "rms");
        rms_norm(dx.p, dw.p, dx.p, n, 1e-5f, stream);
        check(hipStreamSynchronize(stream));
        near(dx.get(), expected, "rms alias x");
        dx.put(x);
        rms_norm(dx.p, dw.p, dw.p, n, 1e-5f, stream);
        check(hipStreamSynchronize(stream));
        near(dw.get(), expected, "rms alias weight");
        dw.put(w);
        for (int i = 0; i < n; ++i) {
            expected[i] = x[i] + w[i];
        }
        residual_add(dx.p, dw.p, n, stream);
        check(hipStreamSynchronize(stream));
        near(dx.get(), expected, "residual");
        for (auto & v : expected) {
            v *= 2;
        }
        residual_add(dx.p, dx.p, n, stream);
        check(hipStreamSynchronize(stream));
        near(dx.get(), expected, "residual alias");
        for (int alias = 0; alias < 3; ++alias) {
            dx.put(x);
            dw.put(w);
            for (int i = 0; i < n; ++i) {
                expected[i] = x[i] / (1 + std::exp(-x[i])) * w[i];
            }
            float * dest = alias == 0 ? out.p : alias == 1 ? dx.p : dw.p;
            silu_product(dx.p, dw.p, dest, n, stream);
            check(hipStreamSynchronize(stream));
            near(alias == 0 ? out.get() : alias == 1 ? dx.get() : dw.get(), expected, "silu alias");
        }
    }
    std::cout << "PASS vector tails and in-place aliases\n";
}

void routing_tests(hipStream_t stream) {
    for (int experts : { 8, 11, 257 }) {
        for (int count : { 1, 8 }) {
            for (bool extreme : { false, true }) {
                std::vector<float> logits(experts);
                for (int i = 0; i < experts; ++i) {
                    logits[i] = float((i * 17) % 23) - 12;
                }
                if (!extreme) {
                    for (float & v : logits) {
                        v *= .125f;
                    }
                }
                const float maximum = extreme ? 80.f : 2.f;
                logits[experts - 1] = maximum;
                logits[2]           = maximum;  // nonconsecutive tie
                Device<float> dl(logits), weights(count);
                Device<int>   ids(count);
                route_topk(dl.p, ids.p, weights.p, experts, count, stream);
                check(hipStreamSynchronize(stream));
                std::vector<int> order(experts);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return logits[a] > logits[b]; });
                order.resize(count);
                if (ids.get() != order) {
                    throw std::runtime_error("topk order mismatch");
                }
                std::vector<double> softmax(experts);
                double              all = 0, chosen = 0;
                for (int i = 0; i < experts; ++i) {
                    all += softmax[i] = std::exp(double(logits[i]) - maximum);
                }
                for (int i : order) {
                    chosen += softmax[i] / all;
                }
                std::vector<float> expected(count);
                for (int k = 0; k < count; ++k) {
                    expected[k] = (softmax[order[k]] / all) / chosen;
                }
                near(weights.get(), expected, "route softmax", 1e-6f);
                const int          dim = 259;
                std::vector<float> outputs(count * dim), shared(dim), residual(dim), gate{ -.7f };
                for (int i = 0; i < dim; ++i) {
                    residual[i] = std::sin(float(i));
                    shared[i]   = std::cos(float(i));
                }
                for (int k = 0; k < count; ++k) {
                    for (int i = 0; i < dim; ++i) {
                        outputs[k * dim + i] = (k + 1) * std::sin(float(i + 3 * k));
                    }
                }
                Device<float> dout(outputs), ds(shared), dr(residual), dg(gate);
                for (bool has_shared : { false, true }) {
                    dr.put(residual);
                    std::vector<float> result(dim);
                    for (int i = 0; i < dim; ++i) {
                        double sum = 0;
                        for (int k = 0; k < count; ++k) {
                            sum += double(expected[k]) * outputs[k * dim + i];
                        }
                        if (has_shared) {
                            sum += shared[i] / (1 + std::exp(-double(gate[0])));
                        }
                        result[i] = residual[i] + sum;
                    }
                    combine_experts(dr.p, dout.p, weights.p, has_shared ? ds.p : nullptr, has_shared ? dg.p : nullptr,
                                    dim, count, stream);
                    check(hipStreamSynchronize(stream));
                    near(dr.get(), result, "combine");
                }
                // Residual may be the shared vector or the first expert output vector.
                for (bool shared_alias : { false, true }) {
                    ds.put(shared);
                    dout.put(outputs);
                    std::vector<float> result(dim);
                    for (int i = 0; i < dim; ++i) {
                        double sum = 0;
                        for (int k = 0; k < count; ++k) {
                            sum += double(expected[k]) * outputs[k * dim + i];
                        }
                        sum += shared[i] / (1 + std::exp(-double(gate[0])));
                        result[i] = (shared_alias ? shared[i] : outputs[i]) + sum;
                    }
                    combine_experts(shared_alias ? ds.p : dout.p, dout.p, weights.p, ds.p, dg.p, dim, count, stream);
                    check(hipStreamSynchronize(stream));
                    near(shared_alias ? ds.get() : dout.get(), result, "combine alias");
                }
            }
        }
    }
    std::cout << "PASS GPU topk lower-ID ties, selected full-softmax renormalization, "
                 "weighted/shared/residual combine\n";
}

int main() {
    try {
        hipStream_t stream;
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        matrix_tests(stream);
        vector_tests(stream);
        routing_tests(stream);
        {
            const float   d = std::ldexp(1.0f, -13);
            Device<float> experts(std::vector<float>{ -1.0f, 1.0f + d });
            Device<float> weights(std::vector<float>{ 1.0f, 1.0f - d });
            Device<float> residual(std::vector<float>{ 0.0f });
            combine_experts_hip(residual.p, experts.p, weights.p, nullptr, nullptr, 1, 2, stream);
            check(hipStreamSynchronize(stream));
            if (residual.get()[0] != std::fma(1.0f + d, 1.0f - d, -1.0f)) {
                throw std::runtime_error("HIP expert reduction lost its FMA rounding");
            }
            residual.put(std::vector<float>{ 0.0f });
            combine_experts(residual.p, experts.p, weights.p, nullptr, nullptr, 1, 2, stream);
            check(hipStreamSynchronize(stream));
            if (residual.get()[0] != 0.0f) {
                throw std::runtime_error("unfused expert reduction contracted its product/add");
            }
        }
        for (int t : { 2, 3, 9, 15, 29, 31 }) {
            bool failed = false;
            try {
                matvec(Matrix{ reinterpret_cast<void *>(1), t, 256, 1, 1, 0 }, nullptr, nullptr, stream);
            } catch (const std::invalid_argument &) {
                failed = true;
            }
            if (!failed) {
                throw std::runtime_error("unsupported type accepted");
            }
        }
        check(hipStreamDestroy(stream));
        std::cout << "PASS unsupported types; all ops tests passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
