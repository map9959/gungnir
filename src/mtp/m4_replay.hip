#include "m4_replay.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace gungnir::m4 {
namespace {
void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("M4 replay: ") + hipGetErrorString(e));
    }
}

void validate(ReplayView v, ReplayCycle c, ReplayInput in, float * raw, int blocks, int threads) {
    if (c.rows < 1 || c.rows > 4 || c.old_bank < 0 || c.old_bank > 1 || blocks < 1 || threads < 128 || threads > 1024 ||
        threads % 32 || !v.state || !v.journal[0] || !v.journal[1] || v.journal[0] == v.journal[1] || !in.qkv ||
        !in.g || !in.beta || !raw || (in.gates != ReplayGates::transformed && in.gates != ReplayGates::logits) ||
        (in.gates == ReplayGates::logits && (!in.dt || !in.decay))) {
        throw std::invalid_argument("invalid M4 replay buffers/shape/gates/parity");
    }
}

__global__ void recur_kernel(ReplayView v, ReplayCycle c, ReplayInput in, float * raw) {
    replay_save(v, c, in);
    replay_recur(v, c, in, raw);
}

__global__ void conv_kernel(ReplayView v, ReplayCycle c, const float * x, const float * w, float * y) {
    replay_conv(v, c, x, w, y);
}

__global__ void norm_kernel(ReplayCycle c, float * qkv, float epsilon) {
    __shared__ float scratch[32];
    replay_normalize(c, qkv, epsilon, scratch);
}
}  // namespace

void replay_qkv_hip(ReplayView  v,
                    ReplayCycle c,
                    ReplayInput in,
                    float *     raw,
                    hipStream_t stream,
                    int         blocks,
                    int         threads) {
    validate(v, c, in, raw, blocks, threads);
    recur_kernel<<<blocks, threads, 0, stream>>>(v, c, in, raw);
    check(hipGetLastError());
}

void replay_raw_hip(ReplayView    v,
                    ReplayCycle   c,
                    const float * input,
                    const float * weight,
                    ReplayInput   gates,
                    float *       workspace,
                    float *       raw,
                    float         epsilon,
                    hipStream_t   stream,
                    int           blocks,
                    int           threads) {
    gates.qkv = workspace;
    validate(v, c, gates, raw, blocks, threads);
    if (!v.convhistory || !input || !weight || input == workspace || !std::isfinite(epsilon) || epsilon <= 0) {
        throw std::invalid_argument("invalid M4 replay convolution buffers/epsilon");
    }
    conv_kernel<<<blocks, threads, 0, stream>>>(v, c, input, weight, workspace);
    check(hipGetLastError());
    norm_kernel<<<blocks, threads, 0, stream>>>(c, workspace, epsilon);
    check(hipGetLastError());
    replay_qkv_hip(v, c, gates, raw, stream, blocks, threads);
}

void replay_reset_hip(ReplayView v, hipStream_t stream) {
    if (!v.state || !v.journal[0] || !v.journal[1] || v.journal[0] == v.journal[1]) {
        throw std::invalid_argument("invalid M4 replay reset buffers");
    }
    check(hipMemsetAsync(v.state, 0, replay_state_floats * sizeof(float), stream));
    if (v.convhistory) {
        check(hipMemsetAsync(v.convhistory, 0, replay_history_floats * sizeof(float), stream));
    }
    for (float * bank : v.journal) {
        check(hipMemsetAsync(bank, 0, replay_journal_floats * sizeof(float), stream));
    }
}
}  // namespace gungnir::m4
