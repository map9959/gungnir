#include "m4_replay.hpp"

#include <hip/hip_cooperative_groups.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace gungnir;
using namespace gungnir::m4;
using Vec = std::vector<float>;

namespace {
void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

struct Buffer {
    float * p = nullptr;
    size_t  n;

    explicit Buffer(size_t count) : n(count) {
        check(hipMalloc(&p, n * sizeof(float)));
        check(hipMemset(p, 0, n * sizeof(float)));
    }

    ~Buffer() { (void) hipFree(p); }

    Buffer(const Buffer &)             = delete;
    Buffer & operator=(const Buffer &) = delete;

    void set(const Vec & x) {
        if (x.size() != n) {
            throw std::runtime_error("test buffer shape");
        }
        check(hipMemcpy(p, x.data(), n * sizeof(float), hipMemcpyHostToDevice));
    }

    Vec get() const {
        Vec x(n);
        check(hipMemcpy(x.data(), p, n * sizeof(float), hipMemcpyDeviceToHost));
        return x;
    }
};

Vec randoms(size_t n, float scale = 1.f) {
    static std::mt19937                   rng(947);
    std::uniform_real_distribution<float> dist(-scale, scale);
    Vec                                   x(n);
    for (auto & v : x) {
        v = dist(rng);
    }
    return x;
}

void exact(const Vec & a, const Vec & b, const char * label) {
    if (a.size() != b.size()) {
        throw std::runtime_error("comparison shape");
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float))) {
            std::cerr << label << " mismatch " << i << ": " << std::hexfloat << a[i] << " != " << b[i]
                      << std::defaultfloat << '\n';
            throw std::runtime_error(label);
        }
    }
}

struct OwnedReplay {
    Buffer state{ replay_state_floats }, history{ replay_history_floats };
    Buffer j0{ replay_journal_floats }, j1{ replay_journal_floats };

    ReplayView view() {
        return {
            state.p, history.p, { j0.p, j1.p }
        };
    }
};

__global__ void gates_kernel(const float * alpha,
                             const float * beta,
                             const float * dt,
                             const float * decay,
                             float *       g,
                             float *       b) {
    int         i = threadIdx.x;
    const float a = alpha[i] + dt[i % 32];
    g[i]          = expf((a > 20.f ? a : logf(1.f + expf(a))) * decay[i % 32]);
    b[i]          = 1.f / (1.f + expf(-beta[i]));
}

__global__ void cooperative_replay(ReplayView    v,
                                   ReplayCycle   c,
                                   const float * x,
                                   const float * w,
                                   ReplayInput   in,
                                   float *       workspace,
                                   float *       raw) {
    __shared__ float scratch[32];
    auto             grid = cooperative_groups::this_grid();
    replay_conv(v, c, x, w, workspace);
    grid.sync();
    replay_normalize(c, workspace, 1.e-6f, scratch);
    grid.sync();
    in.qkv = workspace;
    replay_save(v, c, in);
    replay_recur(v, c, in, raw);
    grid.sync();
}

void poison(OwnedReplay & owned, ReplayCycle c) {
    Buffer & bank    = c.old_bank ? owned.j1 : owned.j0;
    Vec      journal = bank.get();
    for (size_t i = size_t(replay_accepted(c)) * journal_stride; i < journal.size(); ++i) {
        journal[i] = std::numeric_limits<float>::quiet_NaN();
    }
    bank.set(journal);
}

void run_chain(int acceptance, int blocks, int threads, bool cooperative) {
    OwnedReplay replay, direct;
    Buffer      ref_state(replay_state_floats), ref_history(replay_history_floats);
    Buffer      input(4 * replay_channels), alpha(128), beta(128), dt(32), decay(32), cw(4 * replay_channels);
    Buffer      z(replay_values), nw(128), out(replay_values), ref_workspace(replay_channels + replay_values);
    Buffer      workspace(4 * replay_channels), raw(4 * replay_values), direct_raw(4 * replay_values);
    Buffer      tg(128), tb(128);
    dt.set(randoms(32, .1f));
    Vec d(32);
    for (int i = 0; i < 32; ++i) {
        d[i] = -.05f - .01f * i;
    }
    decay.set(d);
    cw.set(randoms(4 * replay_channels, .3f));
    z.set(Vec(replay_values, 1.f));
    nw.set(Vec(128, 1.f));
    auto initial_state   = randoms(replay_state_floats, .02f);
    auto initial_history = randoms(replay_history_floats, .2f);
    replay.state.set(initial_state);
    direct.state.set(initial_state);
    replay.history.set(initial_history);
    ref_state.set(initial_state);
    ref_history.set(initial_history);
    std::vector<Vec> states(4), histories(4);
    ReplayCycle      c;
    const int        lengths[] = { 4, 4, 4, 2, 3, 1, 4, 3, 4, 4, 2, 1 };
    for (int cycle = 0; cycle < 12; ++cycle) {
        c.rows     = lengths[cycle];
        c.accepted = cycle % 5 == 4 ? 99 : acceptance;
        if (cycle % 7 == 6) {
            c.accepted = -5;
        }
        if (cycle == 8) {
            replay_reset_hip(replay.view());
            replay_reset_hip(direct.view());
            c = { lengths[cycle], 0, 99, 0 };
            ref_state.set(Vec(replay_state_floats));
            ref_history.set(Vec(replay_history_floats));
            exact(replay.j0.get(), Vec(replay_journal_floats), "reset journal");
            exact(replay.j1.get(), Vec(replay_journal_floats), "reset journal parity");
        } else if (cycle) {
            ref_state.set(states[replay_accepted(c)]);
            ref_history.set(histories[replay_accepted(c)]);
        }
        poison(replay, c);
        poison(direct, c);
        input.set(randoms(4 * replay_channels, .8f));
        Vec al = randoms(128, 3.f), be = randoms(128, 2.f);
        al[0] = 25.f;
        al[1] = -25.f;
        be[0] = 30.f;
        be[1] = -30.f;
        alpha.set(al);
        beta.set(be);
        gates_kernel<<<1, 128>>>(alpha.p, beta.p, dt.p, decay.p, tg.p, tb.p);
        ReplayInput in{ nullptr, alpha.p, beta.p, dt.p, decay.p, ReplayGates::logits };
        if (cycle % 2) {
            in.g     = tg.p;
            in.beta  = tb.p;
            in.gates = ReplayGates::transformed;
        }
        if (cooperative) {
            ReplayView view   = replay.view();
            void *     args[] = { &view, &c, &input.p, &cw.p, &in, &workspace.p, &raw.p };
            check(hipLaunchCooperativeKernel(reinterpret_cast<void *>(cooperative_replay), dim3(blocks), dim3(threads),
                                             args, 0, nullptr));
        } else {
            replay_raw_hip(replay.view(), c, input.p, cw.p, in, workspace.p, raw.p, 1.e-6f, nullptr, blocks, threads);
        }
        in.qkv = workspace.p;
        replay_qkv_hip(direct.view(), c, in, direct_raw.p, nullptr, blocks, threads);
        check(hipDeviceSynchronize());
        Vec expected_raw, expected_conv;
        for (int r = 0; r < c.rows; ++r) {
            gdn_step_hip({}, input.p + r * replay_channels, z.p, alpha.p + r * 32, beta.p + r * 32, cw.p, dt.p, decay.p,
                         nw.p, ref_history.p, ref_state.p, out.p, ref_workspace.p, 1.e-6f);
            states[r]    = ref_state.get();
            histories[r] = ref_history.get();
            Vec w        = ref_workspace.get();
            expected_conv.insert(expected_conv.end(), w.begin(), w.begin() + replay_channels);
            expected_raw.insert(expected_raw.end(), w.begin() + replay_channels, w.end());
        }
        Vec actual_raw = raw.get(), actual_direct = direct_raw.get(), actual_conv = workspace.get();
        actual_raw.resize(c.rows * replay_values);
        actual_direct.resize(c.rows * replay_values);
        actual_conv.resize(c.rows * replay_channels);
        exact(actual_conv, expected_conv, "conv and normalized q/k");
        exact(replay.state.get(), states[0], "anchor state");
        exact(direct.state.get(), states[0], "qkv anchor state");
        exact(replay.history.get(), histories[0], "anchor history");
        exact(actual_raw, expected_raw, "all speculative raw outputs");
        exact(actual_direct, expected_raw, "qkv-only raw outputs");
        c.old_bank ^= 1;
        c.previous_rows = c.rows - 1;
    }
}

// White-box inputs make pending recurrent transitions identities while retaining
// distinct raw-convolution journal rows. The independent single-row GDN oracle
// starts from the last three values of the concatenated history/journal, never
// from the independently poisoned dead committed-history slots.
void history_selection_tests() {
    constexpr int guard  = 16;
    const float   canary = -777.125f;
    Buffer        state(replay_state_floats + 2 * guard), history(replay_history_floats + 2 * guard);
    Buffer        j0(replay_journal_floats + 2 * guard), j1(replay_journal_floats + 2 * guard);
    Buffer        workspace(4 * replay_channels + 2 * guard), raw(4 * replay_values + 2 * guard);
    Buffer        input(4 * replay_channels), weight(4 * replay_channels), alpha(128), beta(128), dt(32), decay(32);
    Buffer        ref_state(replay_state_floats), ref_history(replay_history_floats);
    Buffer     z(replay_values), norm(128), ref_output(replay_values), ref_workspace(replay_channels + replay_values);
    ReplayView view{
        state.p + guard, history.p + guard, { j0.p + guard, j1.p + guard }
    };
    const Vec initial_state = randoms(replay_state_floats, .02f);
    const Vec committed = randoms(replay_history_floats, .2f), x = randoms(4 * replay_channels, .8f);
    input.set(x);
    weight.set(randoms(4 * replay_channels, .3f));
    alpha.set(Vec(128));
    beta.set(Vec(128));
    dt.set(Vec(32));
    decay.set(Vec(32));
    z.set(Vec(replay_values, 1.f));
    norm.set(Vec(128, 1.f));
    auto guarded = [&](const Vec & values) {
        Vec result(guard, canary);
        result.insert(result.end(), values.begin(), values.end());
        result.insert(result.end(), guard, canary);
        return result;
    };
    auto payload = [&](const Buffer & buffer) {
        const Vec values = buffer.get();
        exact(Vec(values.begin(), values.begin() + guard), Vec(guard, canary), "history test leading guard");
        exact(Vec(values.end() - guard, values.end()), Vec(guard, canary), "history test trailing guard");
        return Vec(values.begin() + guard, values.end() - guard);
    };
    int cases = 0;
    for (int bank = 0; bank < 2; ++bank) {
        for (int previous : { -5, 0, 1, 2, 3, 99 }) {
            for (int accepted : { -5, 0, 1, 2, 3, 99 }) {
                for (int rows = 1; rows <= 4; ++rows) {
                    const ReplayCycle cycle{ rows, previous, accepted, bank };
                    // Independent clamp, not the implementation's helper.
                    const int         valid = previous < 0 ? 0 : (previous > 3 ? 3 : previous);
                    const int         take  = accepted < 0 ? 0 : (accepted > valid ? valid : accepted);
                    Vec               old(replay_journal_floats);
                    for (int r = 0; r < replay_capacity; ++r) {
                        for (int head = 0; head < replay_value_heads; ++head) {
                            old[r * journal_stride + journal_g + head] = 1.f;
                        }
                        for (int ch = 0; ch < replay_channels; ++ch) {
                            old[r * journal_stride + journal_conv + ch] = float((ch + 17 * r) % 61 - 30) / 32.f;
                        }
                    }
                    Vec oracle_history(replay_history_floats);
                    for (int ch = 0; ch < replay_channels; ++ch) {
                        Vec sequence{ committed[ch * 3], committed[ch * 3 + 1], committed[ch * 3 + 2] };
                        for (int r = 0; r < take; ++r) {
                            sequence.push_back(old[r * journal_stride + journal_conv + ch]);
                        }
                        for (int slot = 0; slot < 3; ++slot) {
                            oracle_history[ch * 3 + slot] = sequence[sequence.size() - 3 + slot];
                        }
                    }
                    ref_state.set(initial_state);
                    ref_history.set(oracle_history);
                    Vec expected_workspace(4 * replay_channels, canary), expected_raw(4 * replay_values, canary);
                    Vec anchor_state, anchor_history, next(replay_journal_floats, canary);
                    for (int r = 0; r < rows; ++r) {
                        gdn_step_hip({}, input.p + r * replay_channels, z.p, alpha.p + r * 32, beta.p + r * 32,
                                     weight.p, dt.p, decay.p, norm.p, ref_history.p, ref_state.p, ref_output.p,
                                     ref_workspace.p, 1.e-6f);
                        const Vec values = ref_workspace.get();
                        std::copy(values.begin(), values.begin() + replay_channels,
                                  expected_workspace.begin() + r * replay_channels);
                        std::copy(values.begin() + replay_channels, values.end(),
                                  expected_raw.begin() + r * replay_values);
                        if (r == 0) {
                            anchor_state   = ref_state.get();
                            anchor_history = ref_history.get();
                        } else {
                            std::copy(values.begin() + replay_keys, values.begin() + replay_channels,
                                      next.begin() + (r - 1) * journal_stride);
                            for (int head = 0; head < replay_value_heads; ++head) {
                                next[(r - 1) * journal_stride + journal_g + head]    = 1.f;
                                next[(r - 1) * journal_stride + journal_beta + head] = .5f;
                            }
                            std::copy(x.begin() + r * replay_channels, x.begin() + (r + 1) * replay_channels,
                                      next.begin() + (r - 1) * journal_stride + journal_conv);
                        }
                    }
                    // Each dead slot is poisoned separately; -1 is the clean case.
                    // In particular, take=3/rows=1 exercises a complete journal drain.
                    for (int dead_slot = -1; dead_slot < take; ++dead_slot) {
                        Vec poisoned = committed;
                        if (dead_slot >= 0) {
                            for (int ch = 0; ch < replay_channels; ++ch) {
                                poisoned[ch * 3 + dead_slot] = std::numeric_limits<float>::quiet_NaN();
                            }
                        }
                        state.set(guarded(initial_state));
                        history.set(guarded(poisoned));
                        j0.set(guarded(bank == 0 ? old : Vec(replay_journal_floats, canary)));
                        j1.set(guarded(bank == 1 ? old : Vec(replay_journal_floats, canary)));
                        workspace.set(guarded(Vec(4 * replay_channels, canary)));
                        raw.set(guarded(Vec(4 * replay_values, canary)));
                        ReplayInput gates{ nullptr, alpha.p, beta.p, dt.p, decay.p, ReplayGates::logits };
                        replay_raw_hip(view, cycle, input.p, weight.p, gates, workspace.p + guard, raw.p + guard);
                        check(hipDeviceSynchronize());
                        exact(payload(state), anchor_state, "history selection anchor state");
                        exact(payload(history), anchor_history, "history selection anchor history");
                        exact(payload(workspace), expected_workspace, "history selection workspace and unused tail");
                        exact(payload(raw), expected_raw, "history selection raw and unused tail");
                        exact(payload(bank == 0 ? j0 : j1), old, "history selection immutable old bank");
                        exact(payload(bank == 0 ? j1 : j0), next, "history selection full new bank and unused tail");
                        ++cases;
                    }
                }
            }
        }
    }
    std::cout << "history selection: " << cases
              << " guarded stock-oracle cases, both parities, independent dead-slot "
                 "poison, T=1..4, accepted/previous clamps, a3 one-row drain\n";
}

void invalid_tests() {
    if (replay_accepted({ 4, 99, 99, 0 }) != 3 || replay_accepted({ 4, -2, 99, 0 }) != 0 ||
        replay_accepted({ 4, 3, -1, 0 }) != 0 || replay_accepted({ 4, 1, 3, 0 }) != 1) {
        throw std::runtime_error("count clamping");
    }
    OwnedReplay v;
    Buffer      qkv(4 * replay_channels), gates(128), raw(4 * replay_values);
    ReplayInput in{ qkv.p, gates.p, gates.p };
    auto        invalid = [](auto call) {
        try {
            call();
        } catch (const std::invalid_argument &) {
            return;
        }
        throw std::runtime_error("missing validation");
    };
    invalid([&] { replay_qkv_hip(v.view(), { 0, 0, 0, 0 }, in, raw.p); });
    invalid([&] { replay_qkv_hip(v.view(), { 5, 0, 0, 0 }, in, raw.p); });
    invalid([&] { replay_qkv_hip(v.view(), { 4, 0, 0, 2 }, in, raw.p); });
    invalid([&] { replay_qkv_hip(v.view(), {}, in, raw.p, nullptr, 1, 129); });
    invalid([&] {
        auto view       = v.view();
        view.journal[1] = view.journal[0];
        replay_qkv_hip(view, {}, in, raw.p);
    });
    invalid([&] {
        in.gates = ReplayGates::logits;
        replay_qkv_hip(v.view(), {}, in, raw.p);
    });
}
}  // namespace

int main() {
    try {
        invalid_tests();
        history_selection_tests();
        hipFuncAttributes attributes{};
        check(hipFuncGetAttributes(&attributes, reinterpret_cast<void *>(cooperative_replay)));
        int active = 0;
        check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, cooperative_replay, 1024, 0));
        std::cout << "cooperative replay: registers=" << attributes.numRegs << " local=" << attributes.localSizeBytes
                  << " shared=" << attributes.sharedSizeBytes << " active blocks/CU=" << active << '\n';
        for (int acceptance = 0; acceptance <= 3; ++acceptance) {
            run_chain(acceptance, 20, 1024, false);
            run_chain(acceptance, 7, 128, false);
            run_chain(acceptance, 20, 1024, true);
        }
        check(hipDeviceSynchronize());
        std::cout << "M4 replay: PASS (144 cycles, T=1..4, acceptance=0..3, reset, poisoned rejected rows, "
                     "clamped counts, logits/transformed, qkv/raw, standalone/cooperative; bit-exact oracle)\n";
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
