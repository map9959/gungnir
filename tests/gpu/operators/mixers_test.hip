#include "backend.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace gungnir;
using Vec = std::vector<float>;

void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

template <class T> struct Buffer {
    T *    p;
    size_t n;

    explicit Buffer(size_t count) : n(count) { check(hipMalloc(&p, std::max(n, size_t(1)) * sizeof(T))); }

    explicit Buffer(const std::vector<T> & v) : Buffer(v.size()) { put(v); }

    ~Buffer() { (void) hipFree(p); }

    void put(const std::vector<T> & v) { check(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice)); }

    std::vector<T> get() {
        std::vector<T> v(n);
        check(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

std::mt19937 rng(7421);

Vec randoms(size_t n, float scale = 1) {
    Vec                                   v(n);
    std::uniform_real_distribution<float> d(-scale, scale);
    for (auto & x : v) {
        x = d(rng);
    }
    return v;
}

double sig(double x) {
    return 1 / (1 + std::exp(-x));
}

void near(const Vec & got, const Vec & want, float atol, const char * name) {
    float maxerr = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        float e = std::abs(got[i] - want[i]);
        maxerr  = std::max(e, maxerr);
        if (!std::isfinite(got[i]) || e > atol * (1 + std::abs(want[i]))) {
            throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(i) +
                                     " got=" + std::to_string(got[i]) + " want=" + std::to_string(want[i]));
        }
    }
    std::cout << name << " max_abs=" << maxerr << '\n';
}

void gdn_test(GDNConfig c, bool tiny) {
    const int   d = c.head_dim, nk = c.key_heads * d, nv = c.value_heads * d, n = 2 * nk + nv;
    const float eps     = 1e-5f;
    Vec         history = randoms(n * (c.conv_width - 1), tiny ? 1e-6f : .3f);
    Vec         state = randoms(nv * d, .1f), w = randoms(n * c.conv_width, .4f);
    Vec         dt = randoms(c.value_heads), decay(c.value_heads), norm = randoms(d);
    for (int h = 0; h < c.value_heads; ++h) {
        decay[h] = -.03f * (h + 1);
    }
    Buffer<float> dh(history), ds(state), dw(w), dd(dt), da(decay), dn(norm);
    Buffer<float> dx(n), dz(nv), dal(c.value_heads), db(c.value_heads), out(nv), ws(gdn_workspace_floats(c));
    for (int step = 0; step < 5; ++step) {
        Vec x = randoms(n, tiny ? 1e-6f : .7f), z = randoms(nv), alpha = randoms(c.value_heads),
            beta = randoms(c.value_heads);
        if (step == 2) {
            alpha[0]    = 100;
            beta.back() = -100;
        }
        dx.put(x);
        dz.put(z);
        dal.put(alpha);
        db.put(beta);
        gdn_step(c, dx.p, dz.p, dal.p, db.p, dw.p, dd.p, da.p, dn.p, dh.p, ds.p, out.p, ws.p, eps);
        std::vector<double> mix(n), raw(nv);
        for (int ch = 0; ch < n; ++ch) {
            double v = 0;
            for (int j = 0; j < c.conv_width; ++j) {
                v += double(w[ch * c.conv_width + j]) *
                     (j == c.conv_width - 1 ? x[ch] : history[ch * (c.conv_width - 1) + j]);
            }
            mix[ch] = v * sig(v);
            for (int j = 0; j < c.conv_width - 2; ++j) {
                history[ch * (c.conv_width - 1) + j] = history[ch * (c.conv_width - 1) + j + 1];
            }
            if (c.conv_width > 1) {
                history[ch * (c.conv_width - 1) + c.conv_width - 2] = x[ch];
            }
        }
        for (int h = 0; h < 2 * c.key_heads; ++h) {
            double ss = eps;
            for (int i = 0; i < d; ++i) {
                ss += mix[h * d + i] * mix[h * d + i];
            }
            for (int i = 0; i < d; ++i) {
                mix[h * d + i] /= std::sqrt(ss);
            }
        }
        Vec expected(nv);
        for (int h = 0; h < c.value_heads; ++h) {
            const int kh = h % c.key_heads;
            double    a  = double(alpha[h]) + dt[h];
            double    g  = std::exp((std::max(a, 0.0) + std::log1p(std::exp(-std::abs(a)))) * decay[h]);
            for (int col = 0; col < d; ++col) {
                double prediction = 0;
                for (int row = 0; row < d; ++row) {
                    prediction += g * state[(h * d + col) * d + row] * mix[nk + kh * d + row];
                }
                double delta = (mix[2 * nk + h * d + col] - prediction) * sig(beta[h]);
                for (int row = 0; row < d; ++row) {
                    int index    = (h * d + col) * d + row;
                    state[index] = g * state[index] + mix[nk + kh * d + row] * delta;
                    raw[h * d + col] += state[index] * mix[kh * d + row] / std::sqrt(double(d));
                }
            }
            double ss = 0;
            for (int i = 0; i < d; ++i) {
                ss += raw[h * d + i] * raw[h * d + i];
            }
            for (int i = 0; i < d; ++i) {
                int j       = h * d + i;
                expected[j] = raw[j] / std::sqrt(ss / d + eps) * norm[i] * z[j] * sig(z[j]);
            }
        }
        near(out.get(), expected, 3e-5f, "GDN output");
        near(ds.get(), state, 3e-6f, "GDN state");
        near(dh.get(), history, 0, "GDN history");
    }
}

void attention_test(AttentionConfig c, int capacity, int start) {
    const int           d = c.head_dim, nq = c.query_heads * d, nk = c.kv_heads * d;
    const float         eps = 1e-5f;
    Vec                 qw = randoms(d), kw = randoms(d);
    std::vector<__half> kc(size_t(nk) * capacity), vc(kc.size());
    Vec                 initial = randoms(kc.size());
    for (size_t i = 0; i < kc.size(); ++i) {
        kc[i] = __float2half(initial[i]);
        vc[i] = __float2half(initial[i] * .7f);
    }
    Buffer<__half> dkc(kc), dvc(vc);
    Buffer<float>  dqw(qw), dkw(kw), dq(2 * nq), dk(nk), dv(nk), out(nq), ws(attention_workspace_floats(c, capacity));
    for (int pos = start; pos < capacity; ++pos) {
        Vec qgate = randoms(2 * nq), key = randoms(nk), value = randoms(nk);
        dq.put(qgate);
        dk.put(key);
        dv.put(value);
        attention_step(c, dq.p, dk.p, dv.p, dqw.p, dkw.p, pos, capacity, dkc.p, dvc.p, out.p, ws.p, eps);
        auto transform = [&](const float * x, const Vec & w) {
            std::vector<double> result(d);
            double              ss = 0;
            for (int i = 0; i < d; ++i) {
                ss += double(x[i]) * x[i];
            }
            for (int i = 0; i < d; ++i) {
                result[i] = x[i] / std::sqrt(ss / d + eps) * w[i];
            }
            for (int i = 0; i < c.rope_dim / 2; ++i) {
                double angle = pos * std::pow(double(c.rope_base), -2.0 * i / c.rope_dim);
                double a = result[i], b = result[i + c.rope_dim / 2];
                result[i]                  = a * std::cos(angle) - b * std::sin(angle);
                result[i + c.rope_dim / 2] = a * std::sin(angle) + b * std::cos(angle);
            }
            return result;
        };
        for (int h = 0; h < c.kv_heads; ++h) {
            auto k = transform(key.data() + h * d, kw);
            for (int i = 0; i < d; ++i) {
                size_t index = (size_t(h) * capacity + pos) * d + i;
                kc[index]    = __float2half(float(k[i]));
                vc[index]    = __float2half(value[h * d + i]);
            }
        }
        Vec expected(nq);
        for (int h = 0; h < c.query_heads; ++h) {
            auto                q  = transform(qgate.data() + 2 * h * d, qw);
            int                 kh = h / (c.query_heads / c.kv_heads);
            std::vector<double> p(pos + 1);
            for (int t = 0; t <= pos; ++t) {
                for (int i = 0; i < d; ++i) {
                    p[t] += q[i] * __half2float(kc[(size_t(kh) * capacity + t) * d + i]) / std::sqrt(double(d));
                }
            }
            double mx = *std::max_element(p.begin(), p.end()), sum = 0;
            for (auto & x : p) {
                x = std::exp(x - mx);
                sum += x;
            }
            for (int i = 0; i < d; ++i) {
                double result = 0;
                for (int t = 0; t <= pos; ++t) {
                    result += p[t] / sum * __half2float(vc[(size_t(kh) * capacity + t) * d + i]);
                }
                expected[h * d + i] = result * sig(qgate[(2 * h + 1) * d + i]);
            }
        }
        near(out.get(), expected, 3e-5f, "attention output");
        auto gotk = dkc.get(), gotv = dvc.get();
        for (size_t i = 0; i < kc.size(); ++i) {
            const int   slot      = int(i / d % capacity);
            const float tolerance = slot >= start && slot <= pos ? .002f : 0;
            if (std::abs(__half2float(gotk[i]) - __half2float(kc[i])) > tolerance ||
                __half2float(gotv[i]) != __half2float(vc[i])) {
                throw std::runtime_error("KV cache mismatch");
            }
        }
    }
}

template <class F> void invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("invalid configuration accepted");
}

int main() {
    try {
        invalid([] { gdn_workspace_floats({ 3, 4, 8, 4 }); });
        invalid([] { gdn_workspace_floats({ 1, 1, 0, 4 }); });
        invalid([] { attention_workspace_floats({ 3, 2, 8, 4, 10000 }, 16); });
        invalid([] { attention_workspace_floats({ 4, 2, 8, 9, 10000 }, 16); });
        invalid([] {
            attention_step({}, nullptr, nullptr, nullptr, nullptr, nullptr, -1, 4, nullptr, nullptr, nullptr, nullptr,
                           1e-5f);
        });
        invalid([] {
            attention_step({}, nullptr, nullptr, nullptr, nullptr, nullptr, 4, 4, nullptr, nullptr, nullptr, nullptr,
                           1e-5f);
        });
        gdn_test({}, false);
        gdn_test({ 2, 4, 7, 4 }, true);
        gdn_test({ 2, 2, 9, 1 }, false);
        attention_test({}, 5, 0);
        attention_test({}, 259, 256);
        attention_test({ 6, 2, 14, 6, 10000 }, 7, 3);
        check(hipDeviceSynchronize());
        std::cout << "mixers: PASS\n";
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
