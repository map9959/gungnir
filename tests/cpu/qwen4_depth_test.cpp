#include "qwen4_depth.hpp"

#include <stdexcept>

using gungnir::qwen4::DraftDepth;

static void expect(const DraftDepth & policy, int depth) {
    if (policy.depth() != depth) {
        throw std::runtime_error("unexpected Qwen4 draft depth");
    }
}

int main() {
    DraftDepth policy(3);
    expect(policy, 2);
    policy.observe(2, 30);
    expect(policy, 3);
    policy.observe(0, 40);
    expect(policy, 2);
    policy.observe(2, 30);
    expect(policy, 3);

    for (int i = 0; i < 8; ++i) {
        policy.observe(0, 32);
    }
    for (int pause : { 8, 16, 32 }) {
        for (int i = 0; i < pause; ++i) {
            expect(policy, 0);
            policy.observe(0, 24);
        }
        expect(policy, 1);
        if (pause == 32) {
            // A probe that commits a draft immediately leaves fallback.
            policy.observe(1, 32);
            expect(policy, 2);
            policy.observe(2, 30);
            expect(policy, 2);  // Higher measured cost at three. Reprobe after three successes.
            policy.observe(2, 30);
            policy.observe(2, 30);
            expect(policy, 3);
            break;
        }
        policy.observe(0, 32);
    }

    DraftDepth capped(1);
    for (int i = 0; i < 8; ++i) {
        capped.observe(0, 25);
    }
    for (int i = 0; i < 8; ++i) {
        expect(capped, 0);
        capped.observe(0, 30);
    }
    capped.observe(0, 25);
    expect(capped, 1);  // AR costs more, even for the same rejection pattern.
    capped.observe(1, 25);
    expect(capped, 1);
}
