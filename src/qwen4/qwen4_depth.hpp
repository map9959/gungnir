#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace gungnir::qwen4 {

inline constexpr int kDraftPrefillRows = 6144;

// Preserve tiny decode tails and short GDN scans. Only merge DFlash2
// chunks for a complete cold prompt; shifting a later chunk would also
// move attention and draft ring boundaries.
inline constexpr int prefill_chunk_rows(int remaining, int limit, bool draft, bool cold_prompt) {
    if (limit <= 4096) {
        return std::min(remaining, limit);
    }
    if (draft) {
        if (cold_prompt && remaining > 4096 + 128 && remaining <= std::min(limit, kDraftPrefillRows)) {
            return remaining;
        }
        return std::min(remaining, 4096);
    }
    return std::min(remaining, remaining < 7936 ? 4096 : limit);
}

// Draft KV is a circular window. Skip only whole encoder groups so
// retained rows keep their original projection shapes and positions.
inline constexpr int draft_warm_start(int rows, int following, bool checkpoint) {
    if (!checkpoint && following >= 2048) {
        return rows;
    }
    const int needed = checkpoint ? 2048 : 2048 - following;
    return std::max(0, rows - needed) / 16 * 16;
}

// Request-local DFlash2 budget calibrated on gfx1151. Weight every
// committed token equally, even when block lengths vary.
class BlockBudget {
    static constexpr int extended_cycles = 48;
    int                  min_cycles      = 3;
    double ms     = 0;
    int    tokens = 0, cycles = 0;
    int    missing = 0;
    bool   trial   = false;

  public:
    // The first few blocks can precede much more predictable output.
    // Keep the short trial for small requests and near the sparse boundary.
    BlockBudget() = default;

    // Only at the end of the dense trial, when at least half of the
    // committed IDs were missing from the compact head.
    bool prefer_full_mtp() const {
        return min_cycles == extended_cycles && cycles == extended_cycles && 2 * missing >= tokens;
    }

    BlockBudget(int output_limit, int dense_positions) {
        if (output_limit >= 512 && dense_positions >= 8 * extended_cycles) {
            min_cycles = extended_cycles;
        }
    }

    bool fallback(int depth, int accepted, double elapsed, bool warm, const int32_t * committed = nullptr) {
        // Substitute estimated cycle times by depth for cold graph captures.
        constexpr double cold[] = { 17.2, 22, 23.6, 25.3, 29.8, 31.8, 33.2, 32.2 };
        const double     estimate = depth > 11 ? 42.0 : depth > 7 ? 36.0 : cold[depth];
        ms += warm && std::isfinite(elapsed) && elapsed > 0 ? elapsed : estimate;
        tokens += accepted + 1;
        ++cycles;
        // Relax the initial 125 tok/s requirement
        // for established runs to tolerate short low-yield spans.
        double budget = cycles <= 8 ? 8.0 : 9.0;
        if (committed) {
            // The anchor and accepted prefix are final. Never count rejected
            // proposals or the control tail included in the compact MTP head.
            for (int i = 0; i <= accepted; ++i) {
                missing += committed[i] >= 65536 && committed[i] < 248044;
            }
            // Frequent exclusions force MTP toward one commit per pass.
            // Interpolate toward its ~18 ms single-token cost. Allow a
            // short trial for noisy starts, then reassess on every block.
            if (missing >= 2 && 4 * missing >= tokens) {
                trial  = true;
                budget = std::min(18.0, budget + 12.0 * missing / tokens);
            }
        }
        const int required = committed ? std::max(min_cycles, trial ? 12 : 3) : 3;
        return cycles >= required && ms > budget * tokens;
    }
};

// All seven mask rows are already available. Estimate how many target
// rows to spend on them from the conditional top-16 selector scores.
// Keep the first proposal even when confidence is unavailable.
inline int block_prefix(const float * confidence, int limit) {
    if (limit <= 0) {
        return 0;
    }
    float joint = confidence[0], tail = 0;
    int   narrow = 1;
    for (int i = 1; i < limit; ++i) {
        joint *= confidence[i];
        if (i >= 3) {
            tail += joint;
        } else if (joint >= 0.32f) {
            narrow = i + 1;
        }
    }
    // Widths 5–7 cost nearly as much as 8. Spend the extra pass
    // time only when positions four through seven offer enough hits.
    return limit == 7 && tail >= 1.5f ? 7 : narrow;
}

// The target's bonus prediction verifies a proposed stop or supplies
// its replacement. Only shorten to a cheap verification width (1–4).
template <class IsStop> int before_stop(const int32_t * proposals, int depth, IsStop is_stop) {
    for (int i = 0; i < std::min(4, depth); ++i) {
        if (is_stop(proposals[i])) {
            return i;
        }
    }
    return depth;
}

enum class DraftBudget { Off, Pair, Sequential };

// Add only distinct IDs missing from the compact prefix and control tail.
// Keep the graph width fixed across chains, including an empty history.
using RecentDraft = std::array<int32_t, 64>;

inline RecentDraft recent_draft(const std::vector<int32_t> & history, int32_t anchor) {
    RecentDraft ids;
    ids.fill(-1);
    auto end = ids.begin();
    auto add = [&](int32_t id) {
        if (id >= 65536 && id < 248044 && std::find(ids.begin(), end, id) == end) {
            *end++ = id;
        }
    };
    add(anchor);
    for (int i = 0; end != ids.end() && i < std::min(512, int(history.size())); ++i) {
        add(history[history.size() - 1 - i]);
    }
    return ids;
}

// Select at the first full-vocabulary MTP step using only verified
// output. Reopen a skipped band permanently on its first occurrence.
struct MtpGap {
    int begin = 0;
    int end   = 0;

    static MtpGap select(const std::vector<int32_t> & output) {
        constexpr int first = 98304, split = 147456, last = 245760;
        int           mid = 0, high = 0;
        for (int id : output) {
            mid += id >= first && id < split;
            high += id >= split && id < last;
        }
        if (mid >= 32 && !high) {
            return { split, last };
        }
        if (high >= 32 && !mid) {
            return { first, split };
        }
        return {};
    }

    void observe(int id) {
        if (id >= begin && id < end) {
            *this = {};
        }
    }
};

inline DraftBudget draft_budget(const char * option, int prompt_tokens) {
    if (option) {
        if (option[0] == '2' && !option[1]) {
            return DraftBudget::Sequential;
        }
        return option[0] == '1' && !option[1] ? DraftBudget::Pair : DraftBudget::Off;
    }
    return prompt_tokens >= 4096 ? DraftBudget::Sequential : DraftBudget::Off;
}

// Keep the first proposal. Estimate joint survival of the remaining
// prefix from the compact head, before spending target rows on it.
inline int verification_prefix(const float * probabilities, int depth, float floor = 0.5f) {
    float joint = probabilities[0];
    for (int i = 1; i < depth; ++i) {
        joint *= probabilities[i];
        if (!(joint >= floor)) {
            return i;
        }
    }
    return depth;
}

// A third sequential step pays for another predictor pass and head read.
// Keep the ordinary verification floor for proposals already computed.
inline bool launch_third(float first, float second) {
    return first * second >= 0.9f;
}

// Count only published target IDs, including the pending anchor. Ignore
// prompt language, unverified proposals and the always-present control tail.
class DraftCoverage {
    int limit = 65536;

  public:
    int prefix(const std::vector<int32_t> & output) {
        int missing = 0, distant = 0;
        for (int i = std::max(0, int(output.size()) - 24); i < int(output.size()); ++i) {
            const int id = output[i];
            missing += id >= 65536 && id < 248044;
            distant += id >= 131072 && id < 248044;
        }
        // Hysteresis avoids recapturing graphs on isolated exclusions.
        if (distant >= 3 || (limit == 248044 && distant >= 2)) {
            limit = 248044;
        } else if (missing >= 3 || (limit > 65536 && missing >= 2)) {
            limit = 131072;
        } else {
            limit = 65536;
        }
        return limit;
    }
};

// Restrict only the proposal filter after a run of covered tokens.
// Keep the last 2,048-ID partition containing all control tokens.
inline constexpr int kBlockPrefix = 98304;
inline constexpr int kBlockTail   = 247808;

inline int proposal_prefix(const std::vector<int32_t> & output) {
    if (output.size() < 16) {
        return 0;
    }
    const auto first = output.end() - std::min<size_t>(output.size(), 32);
    if (std::any_of(first, output.end(), [](int id) { return id >= kBlockPrefix && id < kBlockTail; })) {
        return 0;
    }
    // Require a longer run before using the smallest filter. One
    // out-of-range output immediately restores the wider search.
    constexpr int small = 16384;
    if (output.size() >= 64 &&
        std::none_of(output.end() - 64, output.end(), [](int id) { return id >= small && id < kBlockTail; })) {
        return small;
    }
    return kBlockPrefix;
}

// Match a generated suffix (including the pending anchor) against the prompt.
// Require agreement on the entire proposed span; a repeated heading alone
// cannot disambiguate two different continuations.
inline bool prompt_draft(const std::vector<int32_t> & history, int prompt, int32_t anchor, int depth, int32_t * out) {
    constexpr int match = 24;
    const int     n     = int(history.size());
    if (depth < 1 || prompt < match + depth || n - prompt < match - 1) {
        return false;
    }
    const int32_t * found = nullptr;
    for (int i = match - 1; i < prompt; ++i) {
        if (history[i] != anchor ||
            !std::equal(history.end() - (match - 1), history.end(), history.begin() + (i - match + 1))) {
            continue;
        }
        const auto * next = history.data() + i + 1;
        if (i + depth >= prompt || (found && !std::equal(found, found + depth, next))) {
            return false;
        }
        found = next;
    }
    if (found) {
        std::copy_n(found, depth, out);
    }
    return found != nullptr;
}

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

    // An external prefix decision replaces the suggested depth. Charge
    // its actual width and retain the same sustained-miss AR backoff.
    void observe_width(int width, int accepted, double ms) {
        current = width;
        observe(accepted, ms);
    }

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
