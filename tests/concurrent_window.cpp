#include "../bench/concurrent_window.hpp"

#include <iostream>

int main() {
    using namespace std::chrono_literals;
    using concurrent::Time;
    using Traces = std::vector<concurrent::Trace>;
    const Time a{}, b = a + 1s, c = a + 1500ms, d = a + 2s;

    // Window [b,c]: include both deltas received together at b. The
    // two streams contribute 3 * 10/4 and 2 * 3/3 tokens respectively.
    auto window = concurrent::overlap(Traces{
        { { a, b, b, c }, 10 },
        { { b, c, d },    3  }
    });
    if (!window || window->seconds != 0.5 || window->tokens != 9.5) {
        std::cerr << "Wrong window or per-stream token weighting\n";
        return 1;
    }
    auto single = concurrent::overlap(Traces{
        { { a, b, d }, 64 }
    });
    if (!single || single->seconds != 2 || single->tokens != 64) {
        std::cerr << "Single stream must include all completion tokens\n";
        return 1;
    }
    if (concurrent::overlap(Traces{
    }) ||
        concurrent::overlap(Traces{ { {}, 1 } }) || concurrent::overlap(Traces{ { { a, b }, -1 } }) ||
        concurrent::overlap(Traces{ { { a, a }, 2 } }) ||
        concurrent::overlap(Traces{ { { a, b }, 2 }, { { b, d }, 2 } }) ||
        concurrent::overlap(Traces{ { { a, b }, 2 }, { { c, d }, 2 } })) {
        std::cerr << "Invalid or empty overlap yielded a measurement\n";
        return 1;
    }
}
