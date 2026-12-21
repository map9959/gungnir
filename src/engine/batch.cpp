#include "batch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace gungnir {
namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

struct Request {
    std::vector<int32_t>    prompt;
    int                     limit, cursor = 0, pending = -1;
    bool                    speculative = false;
    std::atomic<bool>       cancelled{ false };
    std::mutex              mu;
    std::condition_variable cv;
    GenerationResult        result;
    size_t                  consumed = 0;
    bool                    done     = false;
    std::exception_ptr      error;
    Clock::time_point       start = Clock::now(), last_progress = start;

    double elapsed() const { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

    void finish(std::exception_ptr e = {}) {
        std::lock_guard lock(mu);
        error           = e;
        result.total_ms = elapsed();
        if (result.tokens.size() > 1 && result.decode_ms > 0) {
            result.decode_tps = 1000.0 * (result.tokens.size() - 1) / result.decode_ms;
        }
        if (result.prefill_ms > 0) {
            result.prefill_tps = 1000.0 * result.prompt_tokens / result.prefill_ms;
        }
        done = true;
        cv.notify_one();
    }

    bool paused() {
        std::lock_guard lock(mu);
        if (result.tokens.size() - consumed < 32) {
            return false;
        }
        if (Clock::now() - last_progress > 10s) {
            cancelled = true;
        }
        return true;
    }
};

using Job = std::shared_ptr<Request>;
}  // namespace

struct BatchScheduler::Impl {
    Engine &                engine;
    int                     depth;
    std::mutex              mu;
    std::condition_variable cv;
    std::deque<Job>         waiting;
    std::vector<Job>        active;
    bool                    stop = false;
    std::exception_ptr      failure;
    size_t                  next_prefill = 0, next_decode = 0;
    std::thread             owner;

    Impl(Engine & e, int d) : engine(e), depth(d), active(e.config().parallel) {
        if (active.size() < 2 || d < 0 || d > 3 || (d && !e.has_mtp())) {
            throw std::invalid_argument("invalid batch configuration or unavailable predictor");
        }
        owner = std::thread([this] { run(); });
    }

    ~Impl() {
        {
            std::lock_guard lock(mu);
            stop = true;
        }
        cv.notify_one();
        owner.join();
    }

    void publish(Job & job, int token) {
        auto & r = *job;
        bool   finished;
        {
            std::lock_guard lock(r.mu);
            auto &          res = r.result;
            if (res.tokens.empty()) {
                res.ttft_ms = r.elapsed();
            }
            res.decode_ms = r.elapsed() - res.ttft_ms;
            res.tokens.push_back(token);
            r.pending       = token;
            res.stopped_eog = engine.tokenizer().is_eog(token);
            finished        = res.stopped_eog || int(res.tokens.size()) >= r.limit || r.cancelled;
            if (!finished) {
                r.cv.notify_one();
            }
        }
        if (finished) {
            job->finish();
            job.reset();
        }
    }

    void run() noexcept {
        try {
            for (;;) {
                int live = 0;
                for (auto & j : active) {
                    if (j && j->cancelled) {
                        j->finish();
                        j.reset();
                    }
                    live += bool(j);
                }
                {
                    std::unique_lock lock(mu);
                    if (!live) {
                        cv.wait(lock, [&] { return stop || !waiting.empty(); });
                    }
                    if (stop) {
                        return;
                    }
                    for (auto & j : active) {
                        if (j) {
                            continue;
                        }
                        while (!waiting.empty() && waiting.front()->cancelled) {
                            waiting.pop_front();
                        }
                        if (waiting.empty()) {
                            break;
                        }
                        j = std::move(waiting.front());
                        waiting.pop_front();
                        ++live;
                    }
                }
                // Each iteration ends with synchronous readback. Job identity
                // therefore stays stable through publication and slot reuse.
                bool         advanced = false;
                const auto & cfg      = engine.config();
                int          slots[16], inputs[16], positions[16], out[16];
                int          rows = 0;
                for (size_t k = 0; k < active.size() && rows < cfg.max_batch_rows; ++k) {
                    const int s = (next_decode + k) % active.size();
                    auto &    j = active[s];
                    if (!j || j->pending < 0 || j->paused()) {
                        continue;
                    }
                    if (j->speculative) {
                        // Finish any deferred journal replay with a one-row
                        // verification before switching the slot to shared AR.
                        const int budget    = live == 1 ? std::min(depth + 1, cfg.max_batch_rows) : 1;
                        const int requested = std::min(budget, j->limit - int(j->result.tokens.size()));
                        const int n         = engine.batch_speculate(j->pending, j->cursor, requested, out);
                        if (n < 1 || n > requested) {
                            throw std::runtime_error("invalid speculative result count");
                        }
                        ++j->result.spec_cycles;
                        j->result.spec_drafted += requested - 1;
                        j->result.spec_accepted += n - 1;
                        j->cursor += n;
                        j->speculative = live == 1;
                        for (int i = 0; i < n && j; ++i) {
                            publish(j, out[i]);
                        }
                        advanced = true;
                        continue;
                    }
                    slots[rows]       = s;
                    inputs[rows]      = j->pending;
                    positions[rows++] = j->cursor;
                }
                if (rows) {
                    engine.batch_decode(slots, inputs, positions, rows, out, nullptr, live == 1 && !depth);
                    for (int i = 0; i < rows; ++i) {
                        auto & j = active[slots[i]];
                        ++j->cursor;
                        publish(j, out[i]);
                    }
                    next_decode = (slots[rows - 1] + 1) % active.size();
                    advanced    = true;
                }
                // Amortize decode rounds during bursts of short prompts. Bound
                // the total token budget and never split a second prompt just
                // to fill leftover space: chunk boundaries affect numerics.
                int          budget     = cfg.prefill_chunk;
                int          admissions = 0;
                const size_t first      = next_prefill;
                for (size_t k = 0; k < active.size(); ++k) {
                    const int s = (first + k) % active.size();
                    auto &    j = active[s];
                    if (!j || j->pending >= 0 || j->cancelled) {
                        continue;
                    }
                    const int remaining = int(j->prompt.size()) - j->cursor;
                    const int n         = std::min(cfg.prefill_chunk, remaining);
                    if (n > budget || (admissions && n > 64)) {
                        break;
                    }
                    if (!j->cursor) {
                        engine.batch_reset(s);
                    }
                    const double before = j->elapsed();
                    const int    token =
                        engine.batch_prefill(s, j->prompt.data() + j->cursor, n, j->cursor, n == remaining);
                    j->result.prefill_ms += j->elapsed() - before;
                    j->cursor += n;
                    if (n == remaining) {
                        j->speculative = depth > 0 && cfg.max_batch_rows > 1 && s == 0 && live == 1 && j->cursor >= 2;
                        publish(j, token);
                    }
                    next_prefill = (s + 1) % active.size();
                    advanced     = true;
                    budget -= n;
                    if (++admissions == 3 || n > 64 || !budget) {
                        break;
                    }
                }
                if (!advanced) {
                    std::unique_lock lock(mu);
                    cv.wait_for(lock, 2ms);
                }
            }
        } catch (...) {
            std::lock_guard lock(mu);
            failure = std::current_exception();
            for (auto & j : active) {
                if (j) {
                    j->finish(failure);
                }
            }
            for (auto & j : waiting) {
                j->finish(failure);
            }
        }
    }
};

BatchScheduler::BatchScheduler(Engine & e, int d) : impl_(std::make_unique<Impl>(e, d)) {}

BatchScheduler::~BatchScheduler() = default;

GenerationResult BatchScheduler::generate(const std::vector<int32_t> &  prompt,
                                          int                           limit,
                                          const TokenCallback &         callback,
                                          const std::function<bool()> & cancelled) {
    if (prompt.empty() || limit < 0 || prompt.size() + size_t(limit) > size_t(impl_->engine.capacity()) ||
        std::any_of(prompt.begin(), prompt.end(), [&](int id) { return id < 0 || id >= impl_->engine.vocab_size(); })) {
        throw std::invalid_argument("invalid batch request length");
    }
    auto j                  = std::make_shared<Request>();
    j->result.prompt_tokens = int(prompt.size());
    if (!limit) {
        return j->result;
    }
    j->prompt = prompt;
    j->limit  = limit;
    {
        std::lock_guard lock(impl_->mu);
        if (impl_->failure) {
            std::rethrow_exception(impl_->failure);
        }
        if (impl_->waiting.size() >= 2 * impl_->active.size()) {
            throw BatchQueueFull();
        }
        impl_->waiting.push_back(j);
    }
    impl_->cv.notify_one();
    // Socket I/O and cancellation probes run on the caller, never the GPU owner.
    try {
        for (;;) {
            if (cancelled && cancelled()) {
                break;
            }
            std::unique_lock lock(j->mu);
            j->cv.wait_for(lock, 50ms, [&] { return j->done || j->consumed < j->result.tokens.size(); });
            if (j->error) {
                std::rethrow_exception(j->error);
            }
            if (j->consumed == j->result.tokens.size()) {
                if (j->done) {
                    return std::move(j->result);
                }
                continue;
            }
            const int  token = j->result.tokens[j->consumed++];
            const bool eos   = j->result.stopped_eog && j->consumed == j->result.tokens.size();
            j->last_progress = Clock::now();
            lock.unlock();
            if (callback && !eos && !callback(token)) {
                break;
            }
        }
    } catch (...) {
        j->cancelled = true;
        throw;
    }
    j->cancelled = true;
    std::lock_guard  lock(j->mu);
    GenerationResult partial;
    partial.prompt_tokens = int(prompt.size());
    partial.tokens.assign(j->result.tokens.begin(), j->result.tokens.begin() + j->consumed);
    partial.total_ms = j->elapsed();
    return partial;
}
}  // namespace gungnir
