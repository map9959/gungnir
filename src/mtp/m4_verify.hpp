#pragma once

#include <hip/hip_runtime.h>

namespace gungnir {
constexpr int M4MaxRows = 4;

// Verification inputs are anchor, draft1, ... . Target row i predicts input i+1.
// The final emitted token is a correction or bonus and becomes the next anchor.
struct M4Verification {
    int inputs[M4MaxRows];
    int target_top[M4MaxRows];
    int emitted[M4MaxRows];
    int rows;
    int position;
    int capacity;
    int vocab;
    int eos;  // -1 disables EOS stopping.
    int accepted;
    int emitted_count;
    int replay_rows;
    int next_position;
    int next_anchor;
    int stopped;
    int error;
};

// Control and predictions remain on device. No state or KV is modified here.
void m4_verify_greedy(M4Verification * device_control, hipStream_t stream = nullptr);
}  // namespace gungnir

extern "C" {
const char * g_m4_verify_last_error();
int          g_m4_verify_greedy(gungnir::M4Verification * device_control);
}
