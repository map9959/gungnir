#include "batch.hpp"

#include <cstdio>
#include <future>

// Link the real scheduler to a CPU engine whose first prefill stays in flight
// until the test submits a replacement request. No timing assumptions.
namespace gungnir {
struct Engine::Impl {
    EngineConfig config;
    Tokenizer    tokenizer;
};

static std::promise<void> entered, resume;

Engine::Engine(const EngineConfig & cfg) : impl_(std::make_unique<Impl>()) {
    impl_->config = cfg;
}

Engine::~Engine()       = default;
Tokenizer::~Tokenizer() = default;

bool Tokenizer::is_eog(int32_t) const {
    return false;
}

const EngineConfig & Engine::config() const {
    return impl_->config;
}

const Tokenizer & Engine::tokenizer() const {
    return impl_->tokenizer;
}

int Engine::capacity() const {
    return config().capacity;
}

int Engine::vocab_size() const {
    return 8;
}

bool Engine::has_mtp() const {
    return false;
}

BatchMemory Engine::batch_memory() const {
    return {};
}

void Engine::batch_reset(int) {}

void Engine::batch_prefill_multi(const PrefillSpan * spans, int count, int32_t * seeds) {
    if (count != 1) {
        throw std::logic_error("unexpected prefill count");
    }
    seeds[0] = spans[0].tokens[0];
    if (seeds[0] == 1) {
        entered.set_value();
        resume.get_future().wait();
    }
}

void Engine::batch_decode(const int *, const int *, const int *, int, int *, float *, bool) {
    throw std::logic_error("unexpected decode");
}

int Engine::batch_speculate(int, int, int, int, int *, int *) {
    throw std::logic_error("unexpected MTP");
}

void Engine::batch_speculate_multi(const SpecRequest *, int, int *, int *, int *) {
    throw std::logic_error("unexpected MTP");
}
}  // namespace gungnir

int main() try {
    using namespace gungnir;
    EngineConfig cfg;
    cfg.parallel = 2;
    Engine         engine(cfg);
    BatchScheduler scheduler(engine, 0);
    auto           first = std::async(std::launch::async, [&] { return scheduler.generate({ 1 }, 1); });
    entered.get_future().wait();
    bool released = false;
    try {
        for (int i = 0; i < 2 * cfg.parallel; ++i) {
            scheduler.generate({ 2 }, 1, {}, [] { return true; });
        }
        const auto result = scheduler.generate({ 3 }, 1, {}, [&] {
            if (!released) {
                released = true;
                resume.set_value();
            }
            return false;
        });
        if (result.tokens != std::vector<int32_t>{ 3 } || first.get().tokens != std::vector<int32_t>{ 1 }) {
            throw std::logic_error("wrong result");
        }
    } catch (...) {
        if (!released) {
            resume.set_value();
        }
        throw;
    }
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "batch queue: %s\n", e.what());
    return 1;
}
