#pragma once

#include <algorithm>
#include <chrono>
#include <optional>
#include <vector>

namespace concurrent {
using Clock = std::chrono::steady_clock;
using Time  = Clock::time_point;

struct Trace {
    std::vector<Time> arrivals;
    int               tokens = -1;
};

struct Window {
    double seconds;
    double tokens;
};

// Each trace records nonempty content deltas in receive order.
template <class Stream> std::optional<Window> overlap(const std::vector<Stream> & streams) {
    if (streams.empty()) {
        return std::nullopt;
    }
    Time start = Time::min(), end = Time::max();
    for (const Trace & s : streams) {
        if (s.arrivals.empty() || s.tokens <= 0) {
            return std::nullopt;
        }
        start = std::max(start, s.arrivals.front());
        end   = std::min(end, s.arrivals.back());
    }
    if (end <= start) {
        return std::nullopt;
    }
    // Like Loom's c4_steady.py, include both endpoints and estimate each
    // speculative delta's token count using its own stream's usage.
    double tokens = 0;
    for (const Trace & s : streams) {
        auto inside =
            std::count_if(s.arrivals.begin(), s.arrivals.end(), [&](Time t) { return start <= t && t <= end; });
        tokens += double(s.tokens) * inside / s.arrivals.size();
    }
    return Window{ std::chrono::duration<double>(end - start).count(), tokens };
}
}  // namespace concurrent
