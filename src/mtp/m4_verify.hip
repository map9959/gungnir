#include "m4_verify.hpp"

#include <stdexcept>
#include <string>

namespace gungnir {
namespace {
__global__ void verify(M4Verification * c) {
    c->accepted = c->emitted_count = c->replay_rows = 0;
    c->next_position                                = c->position;
    c->next_anchor                                  = -1;
    c->stopped                                      = 0;
    c->error                                        = 0;
    for (int i = 0; i < M4MaxRows; ++i) {
        c->emitted[i] = -1;
    }
    if (c->rows < 1 || c->rows > M4MaxRows || c->position < 0 || c->capacity < c->rows ||
        c->position > c->capacity - c->rows || c->vocab <= 0 || c->eos < -1 || c->eos >= c->vocab) {
        c->error = 1;
        return;
    }
    for (int i = 0; i < c->rows; ++i) {
        if (c->inputs[i] < 0 || c->inputs[i] >= c->vocab || c->target_top[i] < 0 || c->target_top[i] >= c->vocab) {
            c->error = 2;
            return;
        }
    }
    int matched = 0;
    while (matched + 1 < c->rows && c->target_top[matched] == c->inputs[matched + 1]) {
        ++matched;
    }
    for (int i = 0; i <= matched; ++i) {
        c->emitted[i] = c->target_top[i];
        ++c->emitted_count;
        if (i < matched) {
            ++c->accepted;
        }
        if (c->target_top[i] == c->eos) {
            c->stopped = 1;
            break;
        }
    }
    // Replay only accepted *inputs before* the next anchor. An accepted EOS may
    // be emitted without having been consumed as a target input yet.
    c->replay_rows   = c->emitted_count - 1;
    c->next_position = c->position + c->emitted_count;
    c->next_anchor   = c->emitted[c->emitted_count - 1];
    if (c->next_position == c->capacity) {
        c->stopped = 1;
    }
}
}  // namespace

void m4_verify_greedy(M4Verification * control, hipStream_t stream) {
    if (!control) {
        throw std::invalid_argument("null M4 verification control");
    }
    verify<<<1, 1, 0, stream>>>(control);
    const auto error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(error));
    }
}
}  // namespace gungnir

namespace {
thread_local std::string verify_error;
}

extern "C" const char * g_m4_verify_last_error() {
    return verify_error.c_str();
}

extern "C" int g_m4_verify_greedy(gungnir::M4Verification * control) {
    try {
        gungnir::m4_verify_greedy(control);
        verify_error.clear();
        return 0;
    } catch (const std::exception & error) {
        verify_error = error.what();
        return 1;
    }
}
