#include "m4_verify.hpp"

#include <iostream>
#include <stdexcept>

using namespace gungnir;

namespace {
void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

M4Verification run(M4Verification * device, M4Verification c) {
    check(hipMemcpy(device, &c, sizeof(c), hipMemcpyHostToDevice));
    m4_verify_greedy(device);
    check(hipMemcpy(&c, device, sizeof(c), hipMemcpyDeviceToHost));
    return c;
}
}  // namespace

int main() {
    M4Verification * device = nullptr;
    try {
        check(hipMalloc(&device, sizeof(*device)));
        int cases = 0;
        for (int rows = 1; rows <= 4; ++rows) {
            for (int prefix = 0; prefix < rows; ++prefix) {
                for (int eos_index = -1; eos_index <= prefix; ++eos_index) {
                    M4Verification c{};
                    c.rows     = rows;
                    c.position = 7;
                    c.capacity = 64;
                    c.vocab    = 100;
                    c.eos      = -1;
                    for (int i = 0; i < rows; ++i) {
                        c.inputs[i]     = 10 + i;
                        c.target_top[i] = i < prefix ? 11 + i : 50 + i;
                    }
                    if (eos_index >= 0) {
                        c.eos = c.target_top[eos_index];
                    }
                    const auto got   = run(device, c);
                    const int  count = eos_index < 0 ? prefix + 1 : eos_index + 1;
                    require(got.error == 0 && got.emitted_count == count, "wrong emitted prefix");
                    require(got.accepted == (count < prefix ? count : prefix), "wrong accepted count");
                    require(got.replay_rows == count - 1, "wrong lazy replay prefix");
                    require(got.next_position == 7 + count && got.next_anchor == c.target_top[count - 1],
                            "wrong next anchor position/token");
                    require(got.stopped == (eos_index >= 0), "wrong EOS stop status");
                    for (int i = 0; i < 4; ++i) {
                        require(got.emitted[i] == (i < count ? c.target_top[i] : -1), "rejected token escaped");
                    }
                    ++cases;
                }
            }
        }
        M4Verification c{};
        c.rows          = 1;
        c.position      = 63;
        c.capacity      = 64;
        c.vocab         = 100;
        c.eos           = -1;
        c.inputs[0]     = 7;
        c.target_top[0] = 42;
        auto got        = run(device, c);
        require(got.error == 0 && got.next_position == 64 && got.stopped == 1, "capacity boundary");
        for (int bad : { 0, 5 }) {
            c.rows = bad;
            got    = run(device, c);
            require(got.error == 1 && got.emitted_count == 0, "invalid rows accepted");
        }
        c.rows          = 1;
        c.target_top[0] = 100;
        got             = run(device, c);
        require(got.error == 2 && got.emitted_count == 0, "invalid target token accepted");
        check(hipFree(device));
        device = nullptr;
        std::cout << cases << " prefix/EOS cases and capacity/invalid controls passed\n";
    } catch (const std::exception & e) {
        if (device) {
            (void) hipFree(device);
        }
        std::cerr << e.what() << '\n';
        return 1;
    }
}
