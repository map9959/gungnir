#include "batch.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <thread>

namespace gungnir {
namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

struct Request {
    std::string                        session;
    std::shared_ptr<std::atomic<bool>> cache_valid;
    std::vector<int32_t>    prompt;
    int                     limit, cursor = 0, pending = -1;
    bool                    speculative = false;
    bool                    stats       = false;
    int                     draft_depth = 0;
    uint32_t                           first_hits  = 0;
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
            result.prefill_tps = 1000.0 * (result.prompt_tokens - result.cached_tokens) / result.prefill_ms;
        }
        if (stats) {
            std::fprintf(stderr,
                         "batch prompt=%d output=%zu queue_ms=%.3f prefill_ms=%.3f ttft_ms=%.3f total_ms=%.3f "
                         "decode_tps=%.2f peak_rows=%d drafted=%d accepted=%d cancelled=%d error=%d\n",
                         result.prompt_tokens, result.tokens.size(), result.queue_ms, result.prefill_ms, result.ttft_ms,
                         result.total_ms, result.decode_tps, result.peak_batch_rows, result.spec_drafted,
                         result.spec_accepted, int(cancelled.load()), int(bool(error)));
        }
        done = true;
        cv.notify_one();
    }

    int available() {
        std::lock_guard lock(mu);
        int             remaining = 32 - int(result.tokens.size() - consumed);
        if (remaining > 0) {
            return remaining;
        }
        if (Clock::now() - last_progress > 10s) {
            if (cache_valid) {
                *cache_valid = false;
            }
            cancelled   = true;
            throw_stall = true;
        }
        return 0;
    }

    bool throw_stall = false;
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
    // A late disconnect can invalidate the checkpoint without retaining a whole request.
    std::shared_ptr<std::atomic<bool>> checkpoint_valid;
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

    void cancel(const Job & job) {
        if (job->cache_valid) {
            *job->cache_valid = false;
        }
        job->cancelled = true;
        // The owner may be busy or have no free slots. Release queue capacity
        // now; only the owner can retire an already admitted request.
        std::lock_guard lock(mu);
        auto            it = std::find(waiting.begin(), waiting.end(), job);
        if (it != waiting.end()) {
            waiting.erase(it);
        }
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
                        j->finish(j->throw_stall ? std::make_exception_ptr(std::runtime_error("consumer stalled")) :
                                                   nullptr);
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
                        j->result.queue_ms = j->elapsed();
                        ++live;
                    }
                }
                // Each iteration ends with synchronous readback. Job identity
                // therefore stays stable through publication and slot reuse.
                bool         advanced = false;
                const auto & cfg      = engine.config();
                int          slots[16], inputs[16], positions[16], out[16];
                int          ready[16], room[16];
                int          count = 0;
                for (size_t k = 0; k < active.size() && count < cfg.max_batch_rows; ++k) {
                    const int s = (next_decode + k) % active.size();
                    auto &    j = active[s];
                    if (!j || j->pending < 0 || !(room[s] = j->available())) {
                        continue;
                    }
                    ready[count++] = s;
                }
                // Reserve one row per decoder first. A rotating first slot
                // gets first choice of any leftover draft rows.
                int rows = 0, spare = cfg.max_batch_rows - count;
                int speculative = 0;
                for (int i = 0; i < count; ++i) {
                    speculative += active[ready[i]]->speculative;
                }
                if (count) {
                    next_decode =
                        (ready[count < cfg.max_batch_rows && speculative ? 0 : count - 1] + 1) % active.size();
                }
                SpecRequest spec_reqs[16]{};
                bool        spec_keep[16]{};
                int         n_spec    = 0;
                const int   snapshots = engine.batch_memory().snapshot_rows;
                // Price a full 16-row pass only for four predictable streams.
                // Count the first proposal at either width so the signal
                // remains comparable after switching. New jobs start cold.
                bool        wide      = live == 4 && speculative == 4 && depth == 3 && cfg.max_batch_rows >= 16 &&
                            snapshots >= 12 && cfg.mtp_min_prob == 0;
                if (wide) {
                    int hits = 0;
                    for (int i = 0; i < count; ++i) {
                        const int    s = ready[i];
                        const auto & j = active[s];
                        hits += __builtin_popcount(j->first_hits);
                        wide &= room[s] >= 4 && j->limit - int(j->result.tokens.size()) >= 4;
                    }
                    wide &= hits >= 116;
                }
                const int   multi_cap = wide ? 3 : speculative >= 4 ? 1 : (speculative >= 2 ? 2 : depth);
                const bool  shared    = snapshots && speculative > 1;
                // Water-fill in rotating order. A blocked or finishing request
                // yields its unused share before the next depth is considered.
                int         drafts[16]{};
                if (shared && live <= cfg.speculative_slots && live < cfg.max_batch_rows) {
                    int budget = std::min(spare, snapshots);
                    for (int d = 1; d <= multi_cap && budget; ++d) {
                        for (int i = 0; i < count && budget; ++i) {
                            const int    s = ready[i];
                            const auto & j = active[s];
                            if (j->speculative && (wide || d <= j->draft_depth) && d < room[s] &&
                                d < j->limit - int(j->result.tokens.size())) {
                                ++drafts[s];
                                --budget;
                            }
                        }
                    }
                }
                for (int i = 0; i < count; ++i) {
                    const int s = ready[i];
                    auto &    j = active[s];
                    if (j->speculative) {
                        // One final verification commits deferred replay on
                        // transition to shared autoregressive decode.
                        const bool keep      = live <= cfg.speculative_slots && live < cfg.max_batch_rows;
                        const int  share     = shared ? drafts[s] :
                                               keep   ? std::min(multi_cap, (spare + speculative - 1) / speculative) :
                                                        0;
                        const int  requested = std::min({ 1 + (wide ? share : std::min(share, j->draft_depth)), room[s],
                                                          j->limit - int(j->result.tokens.size()) });
                        spare -= requested - 1;
                        --speculative;
                        spec_reqs[n_spec] = { s, j->pending, j->cursor, requested };
                        spec_keep[n_spec] = keep;
                        ++n_spec;
                        continue;
                    }
                    slots[rows]       = s;
                    inputs[rows]      = j->pending;
                    positions[rows++] = j->cursor;
                }
                if (n_spec > 0) {
                    int spec_out[64]{};
                    int spec_counts[16]{};
                    int verified_rows[16]{};
                    if (n_spec == 1) {
                        spec_counts[0] =
                            engine.batch_speculate(spec_reqs[0].slot, spec_reqs[0].token, spec_reqs[0].position,
                                                   spec_reqs[0].rows, spec_out, verified_rows);
                    } else {
                        engine.batch_speculate_multi(spec_reqs, n_spec, spec_out, spec_counts, verified_rows);
                    }
                    int total_spec_rows = 0;
                    for (int i = 0; i < n_spec; ++i) {
                        total_spec_rows += verified_rows[i];
                    }
                    for (int idx = 0; idx < n_spec; ++idx) {
                        const auto & r = spec_reqs[idx];
                        auto &       j = active[r.slot];
                        const int    n = spec_counts[idx];
                        const int    width = verified_rows[idx];
                        if (n < 1 || n > width || width > r.rows) {
                            throw std::runtime_error("invalid speculative result count");
                        }
                        ++j->result.spec_cycles;
                        j->result.peak_batch_rows = std::max(j->result.peak_batch_rows, total_spec_rows);
                        j->result.spec_drafted += width - 1;
                        j->result.spec_accepted += n - 1;
                        j->cursor += n;
                        j->speculative = spec_keep[idx];
                        if (live > 1 && width > 1) {
                            j->first_hits = (j->first_hits << 1) | unsigned(n > 1);
                            if (n == width) {
                                j->draft_depth = std::min(depth, j->draft_depth + 1);
                            } else {
                                j->draft_depth = std::max(1, j->draft_depth - 1);
                            }
                        }
                        for (int k = 0; k < n && j; ++k) {
                            publish(j, spec_out[idx * 4 + k]);
                        }
                    }
                    advanced = true;
                }
                if (rows) {
                    engine.batch_decode(slots, inputs, positions, rows, out, nullptr, live == 1 && !depth);
                    for (int i = 0; i < rows; ++i) {
                        auto & j                  = active[slots[i]];
                        j->result.peak_batch_rows = std::max(j->result.peak_batch_rows, rows);
                        ++j->cursor;
                        publish(j, out[i]);
                    }
                    advanced = true;
                }
                // Pack multiple waiting short prompts into one shared multi-sequence
                // prefill batch (1 weight pass instead of N), while keeping long prompts
                // chunked at cfg.prefill_chunk so active decoders keep bounded gaps.
                const int                short_budget = std::max(cfg.prefill_chunk, 1024);
                int                      budget       = short_budget;
                std::vector<PrefillSpan> spans;
                const size_t             first = next_prefill;
                for (size_t k = 0; k < active.size(); ++k) {
                    const int s = (first + k) % active.size();
                    auto &    j = active[s];
                    if (!j || j->pending >= 0 || j->cancelled) {
                        continue;
                    }
                    const int initial = std::min(cfg.prefill_chunk, int(j->prompt.size()) - j->cursor);
                    if (!spans.empty() && (initial > budget || initial > 64)) {
                        break;
                    }
                    if (!j->cursor) {
                        engine.batch_reset(s);
                    }
                    // Full 256-row chunks always run alone. Leave at least
                    // one row for normal seed generation, even on exact repeats.
                    if (!s && !j->cursor && j->cache_valid && checkpoint_valid && *checkpoint_valid && spans.empty()) {
                        const auto start        = Clock::now();
                        j->cursor               = engine.batch_restore_prefix(j->prompt, j->session);
                        j->result.cached_tokens = j->cursor;
                        j->result.prefill_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                        if (j->cursor) {
                            checkpoint_valid = j->cache_valid;
                        }
                    }
                    const int remaining = int(j->prompt.size()) - j->cursor;
                    const int n         = std::min(cfg.prefill_chunk, remaining);
                    spans.push_back({ s, j->prompt.data() + j->cursor, n, j->cursor, n == remaining });
                    next_prefill = (s + 1) % active.size();
                    budget -= n;
                    if (n > 64 || budget <= 0) {
                        break;
                    }
                }
                if (!spans.empty()) {
                    std::vector<int32_t> seeds(spans.size(), -1);
                    const auto           t0 = Clock::now();
                    engine.batch_prefill_multi(spans.data(), int(spans.size()), seeds.data());
                    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    for (size_t idx = 0; idx < spans.size(); ++idx) {
                        const auto & sp = spans[idx];
                        auto &       j  = active[sp.slot];
                        j->result.prefill_ms += elapsed;
                        j->cursor += sp.count;
                        if (!sp.slot && j->cache_valid && !sp.last &&
                            j->cursor == std::min(4096, (int(j->prompt.size()) - 1) / 256 * 256)) {
                            const auto start = Clock::now();
                            engine.batch_save_prefix(j->session);
                            checkpoint_valid = j->cache_valid;
                            j->result.prefill_ms +=
                                std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                        }
                        if (sp.last) {
                            j->speculative = depth > 0 && live < cfg.max_batch_rows &&
                                             sp.slot < cfg.speculative_slots && live <= cfg.speculative_slots &&
                                             j->cursor >= 2;
                            j->draft_depth = depth;
                            publish(j, seeds[idx]);
                        }
                    }
                    advanced = true;
                }
                if (!advanced) {
                    std::unique_lock lock(mu);
                    cv.wait_for(lock, 2ms);
                }
            }
        } catch (...) {
            std::lock_guard lock(mu);
            failure = std::current_exception();
            // A streaming worker cannot send another HTTP status after its
            // first delta. Preserve the reason for a truncated stream here.
            try {
                std::rethrow_exception(failure);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "Batch scheduler stopped: %s\n", e.what());
            } catch (...) {
                std::fprintf(stderr, "Batch scheduler stopped: unknown error\n");
            }
            for (auto & j : active) {
                if (j) {
                    j->finish(failure);
                    j.reset();
                }
            }
            for (auto & j : waiting) {
                j->finish(failure);
            }
            waiting.clear();
        }
    }
};

BatchScheduler::BatchScheduler(Engine & e, int d) : impl_(std::make_unique<Impl>(e, d)) {}

BatchScheduler::~BatchScheduler() = default;

bool BatchScheduler::healthy() const {
    std::lock_guard lock(impl_->mu);
    return !impl_->failure;
}

GenerationResult BatchScheduler::generate(const std::vector<int32_t> &  prompt,
                                          int                           limit,
                                          const TokenCallback &         callback,
                                          const std::function<bool()> & cancelled,
                                          const std::string &           session) {
    if (prompt.empty() || limit < 0 || prompt.size() + size_t(limit) > size_t(impl_->engine.capacity()) ||
        std::any_of(prompt.begin(), prompt.end(), [&](int id) { return id < 0 || id >= impl_->engine.vocab_size(); })) {
        throw std::invalid_argument("invalid batch request length");
    }
    auto j                  = std::make_shared<Request>();
    if (impl_->engine.config().prefix_cache && !session.empty()) {
        j->session     = session;
        j->cache_valid = std::make_shared<std::atomic<bool>>(true);
    }
    j->stats                = impl_->engine.config().batch_stats;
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
        impl_->cancel(j);
        throw;
    }
    impl_->cancel(j);
    std::lock_guard  lock(j->mu);
    GenerationResult partial;
    partial.prompt_tokens = int(prompt.size());
    partial.tokens.assign(j->result.tokens.begin(), j->result.tokens.begin() + j->consumed);
    partial.total_ms = j->elapsed();
    return partial;
}
}  // namespace gungnir
