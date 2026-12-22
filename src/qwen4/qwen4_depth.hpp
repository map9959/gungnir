#pragma once

#include <algorithm>

namespace gungnir::qwen4 {

// Request-local policy. Compare elapsed time / committed tokens, so a cycle
// committing four tokens carries four times the weight of a miss.
class DraftDepth {
    struct Cost {
        double ms     = 0;
        double tokens = 0;

        void add(double elapsed, int committed) {
            ms     = 0.75 * ms + elapsed;
            tokens = 0.75 * tokens + committed;
        }

        double per_token() const { return ms / tokens; }
    };

    Cost costs[4]{};
    int  limit;
    int  current;
    int  misses       = 0;
    int  remaining_ar = 0;
    int  backoff      = 8;
    int  held         = 0;

  public:
    explicit DraftDepth(int maximum) : limit(std::clamp(maximum, 1, 3)), current(std::min(limit, 2)) {}

    int depth() const { return current; }

    void observe(int accepted, double ms) {
        auto & cost = costs[current];
        if (ms > 0) {
            cost.add(ms, 1 + accepted);
        }
        if (current == 0) {
            if (--remaining_ar == 0) {
                current = 1;
            }
            return;
        }

        misses = accepted ? 0 : misses + 1;
        if (accepted) {
            backoff = 8;
        }
        if (current == 1 && misses >= 8 && cost.tokens &&
            (!costs[0].tokens || cost.per_token() > 1.03 * costs[0].per_token())) {
            // Sample AR once after sustained misses. Bound discovery latency
            // when the stream becomes predictable again.
            current      = 0;
            remaining_ar = backoff;
            backoff      = std::min(32, backoff * 2);
            held         = 0;
            return;
        }

        if (accepted == current && current < limit) {
            const auto & deeper = costs[current + 1];
            // During recovery, periodically re-test an expensive depth. Before
            // the first pause, retain the fast ramp for mixed-acceptance text.
            if (!costs[0].tokens || !deeper.tokens || !cost.tokens || deeper.per_token() <= 1.03 * cost.per_token() ||
                ++held >= 3) {
                ++current;
                held = 0;
            }
        } else if (current > 1 && (accepted == 0 || (current == 3 && accepted == 1))) {
            const auto & shallower = costs[current - 1];
            if (!costs[0].tokens || !accepted || !shallower.tokens || !cost.tokens ||
                shallower.per_token() < cost.per_token()) {
                --current;
                held = 0;
            }
        }
    }
};

}  // namespace gungnir::qwen4
