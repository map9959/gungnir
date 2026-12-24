#pragma once

#include "gguf.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

namespace gungnir::qwen4 {

// One synchronous caller per engine. Workers only borrow the pinned bank and
// key list until read() returns, including on a short read or other failure.
class PleReader {
    std::mutex               mutex;
    std::condition_variable  ready, done;
    std::vector<std::thread> workers;
    size_t                   generation = 0, pending = 0;
    bool                     stopping = false;
    std::exception_ptr       error;

    struct Batch {
        int              fd;
        uint64_t         offset;
        uint8_t *        dst;
        const uint32_t * keys;
        size_t           count, stride;
    } batch{};

    std::vector<uint32_t> order;
    std::atomic<size_t>   next{ 0 };

    void drain() {
        try {
            // Individual decode reads balance uneven page-cache hit rates.
            // Keep sorted runs together for larger prefill batches.
            const size_t chunk = order.empty() ? 1 : 8;
            for (;;) {
                const size_t first = next.fetch_add(chunk, std::memory_order_relaxed);
                if (first >= batch.count) {
                    break;
                }
                for (size_t j = first; j < std::min(first + chunk, batch.count); ++j) {
                    const size_t i = order.empty() ? j : order[j];
                    pread_exact(batch.fd, batch.dst + i * batch.stride, batch.stride,
                                batch.offset + uint64_t(batch.keys[i]) * batch.stride);
                }
            }
        } catch (...) {
            next.store(batch.count, std::memory_order_relaxed);
            std::lock_guard lock(mutex);
            if (!error) {
                error = std::current_exception();
            }
        }
    }

    void worker() {
        std::unique_lock lock(mutex);
        size_t           seen = 0;
        for (;;) {
            ready.wait(lock, [&] { return stopping || generation != seen; });
            if (stopping) {
                return;
            }
            seen = generation;
            lock.unlock();
            drain();
            lock.lock();
            if (--pending == 0) {
                done.notify_one();
            }
        }
    }

  public:
    ~PleReader() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto & thread : workers) {
            thread.join();
        }
    }

    void read(int fd, uint64_t offset, uint8_t * dst, const uint32_t * keys, size_t count, size_t stride) {
        if (count < 8) {
            for (size_t i = 0; i < count; ++i) {
                pread_exact(fd, dst + i * stride, stride, offset + uint64_t(keys[i]) * stride);
            }
            return;
        }
        if (workers.empty()) {
            const unsigned n = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
            workers.reserve(n - 1);
            for (unsigned i = 1; i < n; ++i) {
                workers.emplace_back(&PleReader::worker, this);
            }
        }
        order.clear();
        if (count >= 128) {
            order.resize(count);
            std::iota(order.begin(), order.end(), uint32_t(0));
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return keys[a] < keys[b]; });
        }
        std::unique_lock lock(mutex);
        batch = { fd, offset, dst, keys, count, stride };
        next.store(0, std::memory_order_relaxed);
        error   = nullptr;
        pending = workers.size();
        ++generation;
        lock.unlock();
        ready.notify_all();
        drain();
        lock.lock();
        done.wait(lock, [&] { return pending == 0; });
        if (error) {
            std::rethrow_exception(error);
        }
    }
};

}  // namespace gungnir::qwen4
