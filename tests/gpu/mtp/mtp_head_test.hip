// Head-only masked-reference test. Optional real-GGUF mode loads output.weight
// alone: mtp-head-test MODEL ABSOLUTE_OFFSET VOCAB CONTROL_IDS_TEXT_FILE.
#include "../../../src/mtp/mtp.hip"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

using namespace gungnir;

namespace {
float cpu_row(const unsigned char * weights, const float * x) {
    int8_t q[2048];
    float  d[64], partial[32]{};
    for (int g = 0; g < 64; ++g) {
        float maximum = 0;
        for (int i = 0; i < 32; ++i) {
            maximum = std::max(maximum, std::fabs(x[g * 32 + i]));
        }
        float scale = maximum / 127.f;
        d[g]        = __half2float(__float2half_rn(scale));
        for (int i = 0; i < 32; ++i) {
            q[g * 32 + i] = maximum == 0 ? 0 : int8_t(std::round(x[g * 32 + i] / scale));
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        for (int g = lane / 4; g < 64; g += 8) {
            const auto * w = weights + g * 34;
            uint16_t     bits;
            std::memcpy(&bits, w, 2);
            float scale = __half2float(__ushort_as_half(bits));
            int   dot   = 0;
            for (int i = 0; i < 8; ++i) {
                int col = (lane % 4) * 8 + i;
                dot += int(int8_t(w[2 + col])) * int(q[g * 32 + col]);
            }
            partial[lane] = std::fma(scale * d[g], float(dot), partial[lane]);
        }
    }
    for (int delta = 16; delta; delta /= 2) {
        float prior[32];
        std::memcpy(prior, partial, sizeof(prior));
        for (int lane = 0; lane < 32; ++lane) {
            partial[lane] = prior[lane] + prior[lane ^ delta];
        }
    }
    return partial[0];
}
}  // namespace

int main(int argc, char ** argv) {
    try {
        require(argc == 1 || argc == 5, "usage: mtp-head-test [GGUF OFFSET VOCAB CONTROL_IDS_FILE]");
        int vocab = argc == 5 ? std::stoi(argv[3]) : 65569;
        require(vocab > 65536, "head fixture vocabulary too small");
        std::vector<int> controls;
        if (argc == 5) {
            std::ifstream input(argv[4]);
            int           id;
            while (input >> id) {
                controls.push_back(id);
            }
        } else {
            controls = { vocab - 1, vocab - 7, vocab - 3 };
        }
        require(!controls.empty(), "missing controls");
        size_t                     bytes = size_t(vocab) * 2176;
        std::vector<unsigned char> data(bytes);
        if (argc == 5) {
            std::ifstream file(argv[1], std::ios::binary);
            file.seekg(std::stoull(argv[2]));
            file.read(reinterpret_cast<char *>(data.data()), bytes);
            require(size_t(file.gcount()) == bytes, "short head read");
        } else {
            uint32_t seed = 19;
            for (size_t block = 0; block < data.size(); block += 34) {
                data[block]     = 0;
                data[block + 1] = 0x18;
                for (int i = 2; i < 34; ++i) {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    data[block + i] = seed;
                }
            }
        }
        void * weight = nullptr;
        float *x = nullptr, *y = nullptr;
        int *  top = nullptr;
        check(hipMalloc(&weight, bytes));
        check(hipMemcpy(weight, data.data(), bytes, hipMemcpyHostToDevice));
        check(hipMalloc(&x, 4 * 2048 * 4));
        check(hipMalloc(&y, size_t(4) * vocab * 4));
        check(hipMalloc(&top, 16));
        std::unique_ptr<MTPHandle> h(mtp_create(4));
        // Fixture borrows a genuine head only; no other block is ever executed.
        h->head              = { weight, 8, 2048, vocab, 1, bytes };
        h->ready             = true;
        h->head_weight_bytes = bytes;
        std::vector<float> hidden(4 * 2048);
        for (size_t i = 0; i < hidden.size(); ++i) {
            hidden[i] = std::sin(float(i) * .117f) + .3f * std::cos(float(i) * .071f);
        }
        check(hipMemcpy(x, hidden.data(), hidden.size() * 4, hipMemcpyHostToDevice));
        int checks = 0;
        for (int rows = 1; rows <= 4; ++rows) {
            m4::Control c{ rows };
            check(hipMemcpy(&h->batch->control, &c, sizeof(c), hipMemcpyHostToDevice));
            std::vector<float> full(size_t(rows) * vocab);
            for (int limit : { 0, 32768, 65536 }) {
                mtp_configure_draft_vocab(h.get(), limit, controls.data(), int(controls.size()));
                h->draft_head(x, y, rows, rows > 1);
                for (int t = 0; t < rows; ++t) {
                    argmax_kernel<<<1, 256, 0, h->stream>>>(y + size_t(t) * vocab, vocab, top + t);
                }
                mtp_sync(h.get());
                std::vector<float> output(size_t(rows) * vocab);
                check(hipMemcpy(output.data(), y, output.size() * 4, hipMemcpyDeviceToHost));
                if (!limit) {
                    full = output;
                    for (int t = 0; t < rows; ++t) {
                        for (int id : { 0, 32767, 65535, controls.back() }) {
                            float cpu = cpu_row(data.data() + size_t(id) * 2176, hidden.data() + t * 2048);
                            require(std::fabs(cpu - full[size_t(t) * vocab + id]) <= 2e-5f * (1 + std::fabs(cpu)),
                                    "CPU native-Q8 reference mismatch");
                            ++checks;
                        }
                    }
                }
                std::vector<bool> allowed(vocab, !limit);
                for (int id = 0; id < limit; ++id) {
                    allowed[id] = true;
                }
                for (int id : controls) {
                    allowed[id] = true;
                }
                for (size_t i = 0; i < output.size(); ++i) {
                    float want = allowed[i % vocab] ? full[i] : -INFINITY;
                    require(std::memcmp(&want, &output[i], 4) == 0, "native full-head masked mismatch");
                }
                std::vector<int> prediction(rows);
                check(hipMemcpy(prediction.data(), top, rows * 4, hipMemcpyDeviceToHost));
                for (int t = 0; t < rows; ++t) {
                    require(prediction[t] == int(std::max_element(output.begin() + size_t(t) * vocab,
                                                                  output.begin() + size_t(t + 1) * vocab) -
                                                 (output.begin() + size_t(t) * vocab)),
                            "true-ID argmax mismatch");
                }
                ++checks;
            }
        }
        h.reset();
        check(hipFree(x));
        check(hipFree(y));
        check(hipFree(top));
        check(hipFree(weight));
        std::printf("MTP head-only: %d CPU/native masked checks passed (%s, Q8 bytes=%zu)\n", checks,
                    argc == 5 ? "GGUF" : "synthetic", bytes);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "mtp_head_test: %s\n", e.what());
        return 1;
    }
}
