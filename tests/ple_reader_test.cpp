#include "ple_reader.hpp"

#include <cstdio>
#include <memory>
#include <stdexcept>

static int check(size_t stride) {
    constexpr size_t                       offset = 11;
    std::unique_ptr<FILE, int (*)(FILE *)> file(std::tmpfile(), std::fclose);
    std::vector<uint8_t>                   data(offset + 257 * stride);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = uint8_t(i ^ (i >> 8) ^ (i >> 16));
    }
    if (!file || std::fwrite(data.data(), 1, data.size(), file.get()) != data.size() || std::fflush(file.get())) {
        return 1;
    }
    gungnir::qwen4::PleReader reader;
    for (int pass = 0; pass < 10; ++pass) {
        for (size_t count : { 0, 7, 8, 62, 128, 513, 16 }) {
            std::vector<uint32_t> keys(count);
            std::vector<uint8_t>  dst(count * stride);
            for (size_t i = 0; i < count; ++i) {
                keys[i] = (pass + 37 * i) % 257;
            }
            auto read = [&] {
                reader.read(fileno(file.get()), offset, dst.data(), keys.data(), count, stride);
            };
            read();
            for (size_t i = 0; i < count; ++i) {
                const auto row = data.begin() + offset + keys[i] * stride;
                if (!std::equal(row, row + stride, dst.begin() + i * stride)) {
                    return 2;
                }
            }
            if (count == 7 || count == 62 || count == 513) {
                keys[count / 2] = 257;  // EOF: propagate to caller and drain before buffer reuse.
                try {
                    read();
                    return 3;
                } catch (const std::runtime_error &) {
                }
            }
        }
    }
    // Force every worker that gets a row to fail, then destroy immediately.
    std::vector<uint32_t> keys(128);
    std::vector<uint8_t>  dst(keys.size() * stride);
    try {
        reader.read(-1, offset, dst.data(), keys.data(), keys.size(), stride);
        return 4;
    } catch (const std::runtime_error &) {
        return 0;
    }
}

int main() {
    // Cached IQ4_NL, smaller IQ4_NL and F32 fallback. Recreate the pool each time.
    for (size_t stride : { 72, 36, 512 }) {
        if (int rc = check(stride)) {
            return rc;
        }
    }
}
