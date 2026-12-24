#include "dflash2_gguf.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

// dflash2_q8.header is bytes 0..5983 (directory only, no weights) of
// https://huggingface.co/loom-fun/Qwen4-35B-A3B-dflash2-GGUF/resolve/fa5e3c75a6f798427e28345ae7716dc4c0af20f9/Qwen4-35B-A3B-DFlash2-Q8_0.gguf
// Apache-2.0. Back the declared payload with sparse pages for mmap tests.
int main(int argc, char ** argv) try {
    if (argc != 2) {
        throw std::runtime_error("expected path to dflash2_q8.header");
    }
    std::ifstream     input(argv[1], std::ios::binary);
    const std::string header(std::istreambuf_iterator<char>(input), {});
    const int         fd = memfd_create("dflash2-test", MFD_CLOEXEC);
    if (header.size() != 5984 || fd < 0 || ftruncate(fd, 420178784) != 0) {
        throw std::runtime_error("failed to prepare GGUF fixture");
    }
    const auto path = "/proc/self/fd/" + std::to_string(fd);
    auto       load = [&](const std::string & bytes) {
        if (pwrite(fd, bytes.data(), bytes.size(), 0) != ssize_t(bytes.size())) {
            throw std::runtime_error("header write failed");
        }
        return gungnir::load_qwen4_dflash2(path);
    };
    {
        auto file = load(header);
        if (!file.is_single_file()) {
            throw std::runtime_error("expected single DFlash2 bank");
        }
        const auto & fc = file.tensor("fc.weight");
        if (file.payload_span_bytes() != 420172800 || fc.nbytes != 22282240 ||
            file.tensor_bytes(fc) != file.mapped_data() + 5984 + 135643136) {
            throw std::runtime_error("incorrect DFlash2 tensor mapping");
        }
        file.release_shard0();
        if (file.mapped_data() || file.shard_fd(0) != -1 || file.tensor("fc.weight").offset != 135643136) {
            throw std::runtime_error("incorrect DFlash2 lifetime after upload");
        }
    }
    auto reject = [&](const std::string & field, size_t skip, auto value, const std::string & error) {
        auto       bytes = header;
        const auto pos   = bytes.find(field);
        if (pos == std::string::npos) {
            throw std::runtime_error("fixture missing " + field);
        }
        bytes.replace(pos + field.size() + skip, sizeof(value), reinterpret_cast<const char *>(&value), sizeof(value));
        try {
            load(bytes);
        } catch (const std::runtime_error & e) {
            if (std::string(e.what()).find(error) != std::string::npos) {
                return;
            }
            throw;
        }
        throw std::runtime_error("accepted invalid " + field);
    };
    // Skip metadata type or tensor rank, then dimensions for type/offset edits.
    reject("dflash2.is_causal", 4, 0u, "is_causal");
    reject("qwen3.rope.freq_base", 4, 10000.f, "freq_base");
    reject("fc.weight", 4, uint64_t(2048), "fc.weight");
    reject("blk.4.ffn_conv_base", 4 + 16, uint64_t(1), "ffn_conv_base");
    reject("selector_hidden.weight", 4 + 16, 1u, "selector_hidden");
    reject("selector_successor.weight", 4 + 16 + 4, uint64_t(32), "offset");
    close(fd);
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
