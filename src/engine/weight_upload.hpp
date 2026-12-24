#pragma once

#include "gguf.hpp"

#include <fcntl.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <memory>
#include <stdexcept>

namespace gungnir {

// The caller owns the device allocation. Keep only the upload window in
// host memory, even on a unified-memory system where both copies compete.
inline void upload_weight_bank(GGUFFile & file, uint8_t * dst, uint64_t span, bool retain_fd = false) {
    const uint64_t base = file.tensor_data_offset();
    file.unmap_shard(0, /*drop_cache=*/false, /*close_fd=*/false);
    const int fd = file.shard_fd(0);
    if (fd < 0 || !span || span > file.payload_span_bytes()) {
        throw std::runtime_error("invalid GGUF weight bank");
    }
    constexpr uint64_t chunk  = uint64_t(64) << 20;
    const size_t       bytes  = std::min(chunk, span);
    uint8_t *          pinned = nullptr;
    if (hipHostMalloc(&pinned, bytes) != hipSuccess) {
        (void) hipGetLastError();
        pinned = nullptr;
    }
    const auto release = [](uint8_t * p) {
        (void) hipHostFree(p);
    };
    std::unique_ptr<uint8_t, decltype(release)> guard(pinned, release);
    std::unique_ptr<uint8_t[]>                  fallback(pinned ? nullptr : new uint8_t[bytes]);
    auto *                                      stage = pinned ? pinned : fallback.get();
    for (uint64_t off = 0; off < span; off += chunk) {
        const size_t n = std::min(chunk, span - off);
        pread_exact(fd, stage, n, base + off);
        const auto status = hipMemcpy(dst + off, stage, n, hipMemcpyHostToDevice);
        if (status != hipSuccess) {
            throw std::runtime_error(std::string("weight upload: ") + hipGetErrorString(status));
        }
        (void) ::posix_fadvise(fd, static_cast<off_t>(base + off), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
    }
    file.unmap_shard(0, /*drop_cache=*/true, /*close_fd=*/!retain_fd);
}

}  // namespace gungnir
