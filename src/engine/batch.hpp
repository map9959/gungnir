#pragma once

#include "engine.hpp"

#include <memory>
#include <stdexcept>

namespace gungnir {
struct BatchQueueFull : std::runtime_error {
    BatchQueueFull() : std::runtime_error("inference queue full") {}
};

// Construct after loading the engine; destroy after joining all client threads.
class BatchScheduler {
  public:
    BatchScheduler(Engine & engine, int depth);
    ~BatchScheduler();
    bool             healthy() const;
    GenerationResult generate(const std::vector<int32_t> &  prompt,
                              int                           max_tokens,
                              const TokenCallback &         on_token  = {},
                              const std::function<bool()> & cancelled = {},
                              const std::string &           session   = {});
  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace gungnir
