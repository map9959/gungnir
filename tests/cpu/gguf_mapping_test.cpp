#include "gguf.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace gungnir;

namespace {
void check(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

struct Fixture {
    char dir[32] = "gguf-mapping-XXXXXX";

    Fixture() { check(mkdtemp(dir), "mkdtemp failed"); }

    ~Fixture() { std::filesystem::remove_all(dir); }

    std::string path(int shard) const {
        return std::string(dir) + "/model-0000" + std::to_string(shard + 1) + "-of-00002.gguf";
    }

    void check_released() const {
        for (const auto & entry : std::filesystem::directory_iterator("/proc/self/fd")) {
            check(std::filesystem::read_symlink(entry).string().find(dir) == std::string::npos, "leaked GGUF fd");
        }
        std::ifstream maps("/proc/self/maps");
        check(maps.good(), "cannot inspect mappings");
        for (std::string line; std::getline(maps, line);) {
            check(line.find(dir) == std::string::npos, "leaked GGUF mapping");
        }
    }

    void write(int shard, uint64_t offset = 0, uint64_t width = 1) const {
        std::ofstream out(path(shard), std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        auto put = [&](auto v) {
            out.write(reinterpret_cast<const char *>(&v), sizeof(v));
        };
        auto text = [&](const std::string & s) {
            put(uint64_t(s.size()));
            out << s;
        };
        out << "GGUF";
        put(3u);
        put(uint64_t(1));
        put(uint64_t(2));
        text("split.count");
        put(4u);
        put(2u);
        text("split.no");
        put(4u);
        put(uint32_t(shard));
        text(shard ? "table" : "weight");
        put(1u);
        put(width);
        put(uint32_t(GGML_TYPE_F32));
        put(offset);
        while (out.tellp() % 32) {
            out.put(0);
        }
        put(42u + shard);
    }
};
}  // namespace

int main() try {
    Fixture f;
    f.write(0);
    f.write(1);
    int borrowed;
    {
        GGUFFile original(f.path(0));
        GGUFFile moved(std::move(original));
        GGUFFile file(f.path(0));
        file = std::move(moved);
        check(!file.is_single_file(), "split model accepted for a single weight bank");
        check(file.tensor_bytes(file.tensor("weight"))[0] == 42, "wrong primary mapping");
        const auto & table = file.tensor("table");
        check(file.tensor_bytes(table)[0] == 43, "wrong split mapping");
        borrowed = file.shard_fd(1);
        for (unsigned i : { 0u, 1u }) {
            const int flags = fcntl(file.shard_fd(i), F_GETFD);
            check(flags >= 0 && (flags & FD_CLOEXEC), "descriptor survives exec");
        }
        file.release_shard0();
        file.release_shard0();
        check(!file.mapped_data() && file.shard_fd(0) == -1, "primary shard still open");
        file.unmap_shard(1, false, false);
        bool rejected = false;
        try {
            file.tensor_bytes(table);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        check(rejected, "view returned after unmap");
        uint32_t value = 0;
        pread_exact(borrowed, &value, sizeof(value), file.tensor_file_offset(table));
        check(value == 43, "split pread failed");
    }
    check(fcntl(borrowed, F_GETFD) == -1 && errno == EBADF, "split descriptor leaked");
    f.check_released();
    for (int shard : { 0, 1 }) {
        auto reject = [&](uint64_t offset, uint64_t width) {
            f.write(shard, offset, width);
            try {
                GGUFFile file(f.path(0));
            } catch (const std::runtime_error &) {
                f.check_released();
                return;
            }
            throw std::runtime_error("accepted invalid tensor range");
        };
        reject(UINT64_MAX - 31, 1);
        reject(0, (uint64_t(1) << 62) + 1);
        f.write(shard);
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
