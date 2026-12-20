#include "backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Vec = std::vector<float>;

void check(hipError_t error) {
    if (error != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(error));
    }
}

template <typename T> struct Buffer {
    T *    p = nullptr;
    size_t n;

    explicit Buffer(size_t size) : n(size) { check(hipMalloc(&p, n * sizeof(T))); }

    explicit Buffer(const std::vector<T> & values) : Buffer(values.size()) {
        check(hipMemcpy(p, values.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }

    ~Buffer() { (void) hipFree(p); }

    Buffer(const Buffer &)             = delete;
    Buffer & operator=(const Buffer &) = delete;

    std::vector<T> get() const {
        std::vector<T> values(n);
        check(hipMemcpy(values.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return values;
    }
};

Vec randoms(size_t n) {
    static std::mt19937                   generator(731);
    std::uniform_real_distribution<float> distribution(-1, 1);
    Vec                                   values(n);
    for (float & v : values) {
        v = distribution(generator);
    }
    return values;
}

void near(const Vec & actual, const Vec & expected, float tolerance, const char * label) {
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > tolerance * (1 + std::abs(expected[i]))) {
            throw std::runtime_error(std::string(label) + " mismatch at " + std::to_string(i));
        }
    }
}

void exact(const Vec & actual, const Vec & expected, const std::string & label) {
    size_t count   = 0;
    float  maximum = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        count += std::memcmp(&actual[i], &expected[i], sizeof(float)) == 0;
        maximum = std::max(maximum, std::abs(actual[i] - expected[i]));
    }
    std::cout << label << ": bitmatch " << count << '/' << actual.size() << ", max_abs " << maximum << '\n';
    if (count != actual.size()) {
        throw std::runtime_error(label + " is not bit-exact");
    }
}

void matrix_test(int cols, int rows) {
    Vec matrix = randoms(size_t(cols) * rows), input = randoms(cols), expected(rows);
    for (int row = 0; row < rows; ++row) {
        double sum = 0;
        for (int col = 0; col < cols; ++col) {
            sum += double(matrix[size_t(row) * cols + col]) * input[col];
        }
        expected[row] = float(sum);
    }
    Buffer<float> dm(matrix), dx(input), dy(rows);
    gungnir::matvec_f32_hip({ dm.p, 0, cols, rows }, dx.p, dy.p);
    near(dy.get(), expected, 2e-5f, "independent double matvec");
}

// CPU bitonic ordering checks the reference's non-stable ties, independently
// of the GPU reduction/math. Padded IDs are sent to the end.
std::vector<int> bitonic(const Vec & values) {
    int padded = 1;
    while (padded < int(values.size())) {
        padded *= 2;
    }
    std::vector<int> ids(padded);
    std::iota(ids.begin(), ids.end(), 0);
    for (int size = 2; size <= padded; size *= 2) {
        for (int stride = size / 2; stride; stride /= 2) {
            for (int i = 0; i < padded; ++i) {
                const int j = i ^ stride;
                if (j <= i) {
                    continue;
                }
                const int  a = ids[i], b = ids[j], n = values.size();
                const bool swap = (i & size) ? (b >= n || (a < n && values[a] > values[b])) :
                                               (a >= n || (b < n && values[a] < values[b]));
                if (swap) {
                    std::swap(ids[i], ids[j]);
                }
            }
        }
    }
    ids.resize(values.size());
    return ids;
}

void route_test(int n, int k, int ties) {
    Vec logits = randoms(n);
    for (int i = 0; i < n; ++i) {
        logits[i] = ties == 2 ? 0.0f : ties == 1 ? float((i * 13) % 5) : logits[i] * 8;
    }
    const auto   order   = bitonic(logits);
    const double maximum = *std::max_element(logits.begin(), logits.end());
    double       sum     = 0;
    for (int i = 0; i < k; ++i) {
        sum += std::exp(double(logits[order[i]]) - maximum);
    }
    Vec expected(k);
    for (int i = 0; i < k; ++i) {
        expected[i] = std::exp(double(logits[order[i]]) - maximum) / sum;
    }
    Buffer<float> dx(logits), dy(k);
    Buffer<int>   ids(k);
    gungnir::route_topk_hip(dx.p, ids.p, dy.p, n, k);
    const auto actual = ids.get();
    if (!std::equal(actual.begin(), actual.end(), order.begin())) {
        throw std::runtime_error("routing IDs/ties mismatch");
    }
    near(dy.get(), expected, 3e-7f, "independent double routing");
}

Vec read(const std::string & path, size_t n) {
    std::ifstream file(path, std::ios::binary);
    Vec           values(n);
    if (!file.read(reinterpret_cast<char *>(values.data()), n * sizeof(float)) || file.peek() != EOF) {
        throw std::runtime_error("invalid replay file: " + path);
    }
    return values;
}

// Optional captured-input replay directory. manifest.txt lines:
//   label cols rows matrix.f32 input.f32 expected.f32
// Only these tiny F32 matrices are staged, never a full GPU model.
// route_logits.f32 (256), route_weights.f32 (8) are required as well.
void replay(const std::string & directory) {
    std::ifstream manifest(directory + "/manifest.txt");
    if (!manifest) {
        throw std::runtime_error("missing replay manifest");
    }
    std::string label, matrix, input, output;
    int         cols, rows, cases = 0;
    while (manifest >> label >> cols >> rows >> matrix >> input >> output) {
        if (cols <= 0 || cols > 8192 || rows <= 0 || rows > 1024) {
            throw std::runtime_error("invalid replay dimensions");
        }
        Buffer<float> dm(read(directory + '/' + matrix, size_t(cols) * rows));
        Buffer<float> dx(read(directory + '/' + input, cols)), dy(rows);
        gungnir::matvec_f32_hip({ dm.p, 0, cols, rows }, dx.p, dy.p);
        exact(dy.get(), read(directory + '/' + output, rows), label);
        ++cases;
    }
    if (!manifest.eof() || cases < 4) {
        throw std::runtime_error("incomplete replay manifest");
    }
    const Vec     logits = read(directory + "/route_logits.f32", 256);
    Buffer<float> dx(logits), dy(8);
    Buffer<int>   ids(8);
    gungnir::route_topk_hip(dx.p, ids.p, dy.p, 256, 8);
    exact(dy.get(), read(directory + "/route_weights.f32", 8), "captured route weights");
    const auto order = bitonic(logits), actual = ids.get();
    if (!std::equal(actual.begin(), actual.end(), order.begin())) {
        throw std::runtime_error("captured routing IDs mismatch");
    }
    std::cout << "captured route IDs: 8/8\n";
}

template <typename F> void invalid(F call) {
    try {
        call();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("invalid arguments accepted");
}

void fused_route_regression() {
    Vec logits(256);
    for (int i = 0; i < 256; ++i) {
        logits[i] = float((i * 73) % 251 - 125) / 32.0f;
    }
    Buffer<float> x(logits), w(8);
    Buffer<int>   ids(8);
    gungnir::route_topk_hip_fused(x.p, ids.p, w.p, 256, 8);
    check(hipDeviceSynchronize());
    // Captured from the pinned HIP oracle's default fused graph, on gfx1151.
    const std::vector<int> expected_ids{ 55, 110, 165, 220, 24, 79, 134, 189 };
    const uint32_t         expected_bits[]{ 0x3e0e6dce, 0x3e0a0bfe, 0x3e05ccb2, 0x3e01aeda,
                                            0x3dfb62dd, 0x3df3a6de, 0x3dec27cc, 0x3de4e3c5 };
    if (ids.get() != expected_ids) {
        throw std::runtime_error("fused router IDs differ from oracle");
    }
    const auto actual = w.get();
    for (int i = 0; i < 8; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &actual[i], sizeof(bits));
        if (bits != expected_bits[i]) {
            throw std::runtime_error("fused router rounding differs from oracle");
        }
    }
}
}  // namespace

int main(int argc, char ** argv) {
    try {
        invalid([] { gungnir::matvec_f32_hip({}, nullptr, nullptr); });
        invalid([] { gungnir::route_topk_hip(nullptr, nullptr, nullptr, 256, 8); });
        fused_route_regression();
        Buffer<float> values(4);
        Buffer<int>   ids(4);
        for (int n : { -1, 0, 1025 }) {
            invalid([&] { gungnir::route_topk_hip(values.p, ids.p, values.p, n, 1); });
        }
        for (int k : { -1, 0, 5 }) {
            invalid([&] { gungnir::route_topk_hip(values.p, ids.p, values.p, 4, k); });
        }
        for (int rows : { 1, 32, 256 }) {
            matrix_test(2048, rows);
        }
        for (int cols : { 1, 2, 7, 64, 66, 190, 258, 514, 1026, 2050 }) {
            matrix_test(cols, 9);
        }
        for (int n : { 1, 7, 31, 32, 33, 128, 255, 256, 513, 1024 }) {
            for (int k : { 1, std::min(n, 8), n }) {
                for (int ties = 0; ties < 3; ++ties) {
                    route_test(n, k, ties);
                }
            }
        }
        if (argc == 2) {
            replay(argv[1]);
        } else if (argc != 1) {
            throw std::invalid_argument("usage: hip-f32-test [replay-directory]");
        }
        check(hipDeviceSynchronize());
        std::cout << "HIP F32: PASS\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
