#include "batch.hpp"

#include <algorithm>
#include <cstdio>
#include <future>

// Link the real scheduler to a CPU engine whose first prefill stays in flight
// until the test submits a replacement request. No timing assumptions.
namespace gungnir {
struct Engine::Impl {
    EngineConfig config;
    Tokenizer    tokenizer;
    std::vector<int32_t> live, saved;
    std::string          session;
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

void Engine::batch_reset(int) {
    impl_->live.clear();
}

int Engine::batch_restore_prefix(const std::vector<int32_t> & prompt, const std::string & session) {
    const auto & saved = impl_->saved;
    if (session == impl_->session && saved.size() < prompt.size() &&
        std::equal(saved.begin(), saved.end(), prompt.begin())) {
        impl_->live = saved;
        return int(saved.size());
    }
    return 0;
}

void Engine::batch_save_prefix(const std::string & session) {
    if (session.empty() || impl_->live.size() % 256 || impl_->live.size() > 4096) {
        throw std::logic_error("bad checkpoint");
    }
    impl_->session = session;
    impl_->saved   = impl_->live;
}

void Engine::batch_prefill_multi(const PrefillSpan * spans, int count, int32_t * seeds) {
    if (count != 1) {
        throw std::logic_error("unexpected prefill count");
    }
    if (config().prefix_cache) {
        if (spans[0].position != int(impl_->live.size())) {
            throw std::logic_error("wrong cursor");
        }
        impl_->live.insert(impl_->live.end(), spans[0].tokens, spans[0].tokens + spans[0].count);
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
    cfg.prefix_cache = true;
    Engine               second(cfg);
    BatchScheduler       cached(second, 0);
    std::vector<int32_t> ids(512, 3);
    auto                 check = [&](const std::string & session, int expected) {
        auto r = cached.generate(ids, 1, {}, {}, session);
        if (r.cached_tokens != expected || r.prompt_tokens != int(ids.size()) ||
            r.tokens != std::vector<int32_t>{ 3 }) {
            throw std::logic_error("wrong prefix result");
        }
    };
    check("one", 0);
    check("one", 256);
    ids.push_back(3);
    check("one", 256);
    check("", 0);
    check("one", 512);
    check("two", 0);
    ids[50] = 2;
    check("two", 0);
    cached.generate(ids, 1, [](int32_t) { return false; }, {}, "two");
    check("two", 0);
    ids.resize(4200, 3);
    check("two", 512);
    check("two", 4096);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "batch queue: %s\n", e.what());
    return 1;
}
