#include "dflash2_gguf.hpp"
#include "dflash2_kernels.hpp"
#include "flash_attention.hpp"
#include "m4_attention.hpp"
#include "m4_megakernel.hpp"
#include "m4_quant.hpp"
#include "m4_router.hpp"
#include "ple_cache.hpp"
#include "ple_metadata.hpp"
#include "ple_reader.hpp"
#include "prefill_gdn.hpp"
#include "prefill_wmma.hpp"
#include "qwen4_depth.hpp"
#include "qwen4_down.hpp"
#include "qwen4_engine.hpp"
#include "qwen4_forecast.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_prefill.hpp"
#include "repack.hpp"
#include "weight_upload.hpp"

#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

namespace gungnir::qwen4 {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void hip_check(hipError_t e, const char * what) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
    }
}

bool pack_hc(Matrix down, Matrix up, int tokens) {
    return tokens > 128 && down.type == 8 && down.rows == kHCDownRows && down.cols == kHCDim && up.type == 8;
}

// One wave per 16x16 tile gives short, narrow projections enough blocks
// to distribute across CUs. Preserve the full K reduction in each wave.
template <int Type> __global__ void narrow_prefill(Matrix w, const uint16_t * x, float * y, int tokens) {
    using namespace prefill_fast;
    __shared__ uint16_t weights[16][40];
    const int           lane = threadIdx.x, col = blockIdx.x * 16, row = blockIdx.y * 16;
    const int           t = row + (lane & 15);
    F8                  acc{};
    for (int k = 0; k < w.cols; k += 32) {
        load_w_tile_rx32_bf16<Type, 16>(static_cast<const unsigned char *>(w.data), w.cols, w.rows, col, k, weights);
        __syncthreads();
#pragma unroll
        for (int half = 0; half < 32; half += 16) {
            const B16 a = *reinterpret_cast<const B16 *>(&weights[lane & 15][half]);
            const B16 b = t < tokens ? *reinterpret_cast<const B16 *>(x + size_t(t) * w.cols + k + half) : B16{};
            acc         = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a, acc);
        }
        __syncthreads();
    }
    const int n = col + (lane & 15);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = row + 2 * i + (lane >> 4);
        if (m < tokens && n < w.rows) {
            y[size_t(m) * w.rows + n] = acc[i];
        }
    }
}

template <int Type, int Ep>
void launch_dense_bf16_impl(Matrix           w,
                            const uint16_t * x_bf16,
                            float *          y,
                            const float *    gate,
                            int              tokens,
                            bool             use_128,
                            hipStream_t      stream) {
    if constexpr (Ep == 0) {
        if constexpr (Type == 30) {
            if (tokens <= 128 && w.cols == kDim && w.rows == 256) {
                narrow_router<<<dim3(16, (tokens + 15) / 16), 32, 0, stream>>>(w, x_bf16, y, tokens);
                return;
            }
        }
        if (tokens <= 128 && Type == 8 && w.rows == kHCDownRows && w.cols == kHCDim) {
            narrow_quant<8, kHCDim>
                <<<dim3((kHCDownRows + 15) / 16, (tokens + 15) / 16), 32, 0, stream>>>(w, x_bf16, y, tokens);
            return;
        }
        if (tokens <= 64 && w.rows <= 2048) {
            const dim3 grid((w.rows + 15) / 16, (tokens + 15) / 16);
            if constexpr (Type == 8 || Type == 13) {
                if (w.cols == 8192) {
                    narrow_quant<Type, 8192><<<grid, 32, 0, stream>>>(w, x_bf16, y, tokens);
                    return;
                }
                if (w.cols == 4096) {
                    narrow_quant<Type, 4096><<<grid, 32, 0, stream>>>(w, x_bf16, y, tokens);
                    return;
                }
                if (w.cols == 2048) {
                    narrow_quant<Type, 2048><<<grid, 32, 0, stream>>>(w, x_bf16, y, tokens);
                    return;
                }
            }
            narrow_prefill<Type><<<grid, 32, 0, stream>>>(w, x_bf16, y, tokens);
            return;
        }
    }
    if (use_128) {
        const dim3 grid((w.rows + 127) / 128, (tokens + 127) / 128);
        if constexpr (Type == 8 && Ep == 0) {
            // Spread short or narrow grids over more CUs without splitting K.
            if (w.cols == kDim && w.rows == 512 && tokens <= 256) {
                prefill_fast::dense_bf16_wmma_128x128<Type, Ep, true, false, 64>
                    <<<dim3(grid.x, (tokens + 63) / 64), 256, 0, stream>>>(w, x_bf16, y, gate, tokens);
                return;
            }
            // Larger K projections benefit from retaining both LDS stages.
            if (w.cols <= kDim && tokens >= 1024) {
                if (w.cols == kDim && w.rows == 8192) {
                    prefill_fast::dense_bf16_wmma_128x128<Type, Ep, true, false, 128, true>
                        <<<grid, 256, 0, stream>>>(w, x_bf16, y, gate, tokens);
                    return;
                }
                prefill_fast::dense_bf16_wmma_128x128<Type, Ep, true>
                    <<<grid, 256, 0, stream>>>(w, x_bf16, y, gate, tokens);
                return;
            }
        }
        prefill_fast::dense_bf16_wmma_128x128<Type, Ep><<<grid, 256, 0, stream>>>(w, x_bf16, y, gate, tokens);
    } else {
        const dim3 grid((w.rows + 63) / 64, (tokens + 63) / 64);
        prefill_fast::dense_bf16_wmma_64x64<Type, Ep><<<grid, 128, 0, stream>>>(w, x_bf16, y, gate, tokens);
    }
}

template <int Type>
void launch_dense_bf16_ep(Matrix           w,
                          const uint16_t * x_bf16,
                          float *          y,
                          const float *    gate,
                          int              tokens,
                          int              epilogue,
                          bool             use_128,
                          hipStream_t      stream) {
    if (epilogue == 0) {
        launch_dense_bf16_impl<Type, 0>(w, x_bf16, y, gate, tokens, use_128, stream);
    } else if (epilogue == 1) {
        launch_dense_bf16_impl<Type, 1>(w, x_bf16, y, gate, tokens, use_128, stream);
    } else {
        launch_dense_bf16_impl<Type, 2>(w, x_bf16, y, gate, tokens, use_128, stream);
    }
}

void dispatch_dense_bf16(Matrix           w,
                         const uint16_t * x_bf16,
                         float *          y,
                         const float *    gate,
                         int              tokens,
                         int              epilogue,
                         hipStream_t      stream) {
    const bool use_128 = (tokens > 64 && w.rows >= 256 && w.cols >= 256);
    switch (w.type) {
        case 0:
            launch_dense_bf16_ep<0>(w, x_bf16, y, gate, tokens, epilogue, use_128, stream);
            break;
        case 8:
            launch_dense_bf16_ep<8>(w, x_bf16, y, gate, tokens, epilogue, use_128, stream);
            break;
        case 12:
            launch_dense_bf16_ep<12>(w, x_bf16, y, gate, tokens, epilogue, use_128, stream);
            break;
        case 13:
            launch_dense_bf16_ep<13>(w, x_bf16, y, gate, tokens, epilogue, use_128, stream);
            break;
        case 14:
            launch_dense_bf16_ep<14>(w, x_bf16, y, gate, tokens, epilogue, use_128, stream);
            break;
        case 30:
            if (w.cols == 2048 && epilogue == 0 && w.rows == 256 && tokens >= 3840) {
                prefill_fast::dense_narrow_bf16<256>
                    <<<dim3(4, (tokens + 31) / 32), 128, 0, stream>>>(w, x_bf16, y, tokens);
                break;
            }
            if (w.cols == 2048 && epilogue == 0 && w.rows == 512 && tokens >= 1984 && tokens <= 2048) {
                prefill_fast::dense_narrow_bf16<512>
                    <<<dim3(4, (tokens + 63) / 64), 256, 0, stream>>>(w, x_bf16, y, tokens);
                break;
            }
            launch_dense_bf16_ep<30>(w, x_bf16, y, gate, tokens, epilogue, use_128, stream);
            break;
        case 100:
            launch_dense_bf16_ep<100>(w, x_bf16, y, gate, tokens, epilogue, use_128, stream);
            break;
        case 101:
            launch_dense_bf16_ep<101>(w, x_bf16, y, gate, tokens, epilogue, use_128, stream);
            break;
        default:
            throw std::runtime_error("unsupported Qwen4 prefill weight type: " + std::to_string(w.type));
    }
    hip_check(hipGetLastError(), "dispatch_dense_bf16");
}

void dispatch_hc_up_collapse_decode(Matrix         w_up,
                                    const int8_t * lo_q8,
                                    const float *  lo_d,
                                    const float *  xn,
                                    float *        mixed,
                                    int8_t *       mixed_q8,
                                    float *        mixed_d,
                                    int            n_tokens,
                                    hipStream_t    stream) {
    if (n_tokens > 4 && n_tokens <= 16 && (w_up.type == 8 || w_up.type == 100 || w_up.type == 101)) {
        const dim3 grid(kDim / 32, 1);
        auto       launch_wmma = [&](auto max_t) {
            constexpr int MaxT = decltype(max_t)::value;
            if (w_up.type == 100) {
                hc_up_collapse_wmma_kernel<100, MaxT>
                    <<<grid, 256, 0, stream>>>(w_up, lo_q8, lo_d, xn, mixed, mixed_q8, mixed_d, n_tokens);
            } else if (w_up.type == 101) {
                hc_up_collapse_wmma_kernel<101, MaxT>
                    <<<grid, 256, 0, stream>>>(w_up, lo_q8, lo_d, xn, mixed, mixed_q8, mixed_d, n_tokens);
            } else {
                hc_up_collapse_wmma_kernel<8, MaxT>
                    <<<grid, 256, 0, stream>>>(w_up, lo_q8, lo_d, xn, mixed, mixed_q8, mixed_d, n_tokens);
            }
        };
        if (w_up.type == 8 && n_tokens == 16) {
            hc_up_collapse_wmma_kernel<8, 8, 16>
                <<<kDim / 16, 256, 0, stream>>>(w_up, lo_q8, lo_d, xn, mixed, mixed_q8, mixed_d, n_tokens);
        } else if (w_up.type == 8 && n_tokens == 12) {
            hc_up_collapse_wmma_kernel<8, 8, 12>
                <<<kDim / 16, 256, 0, stream>>>(w_up, lo_q8, lo_d, xn, mixed, mixed_q8, mixed_d, n_tokens);
        } else if (n_tokens == 8 && w_up.type == 8) {
            hc_up_collapse_wmma_kernel<8, 8, 8>
                <<<grid, 256, 0, stream>>>(w_up, lo_q8, lo_d, xn, mixed, mixed_q8, mixed_d, n_tokens);
        } else if (n_tokens <= 8) {
            launch_wmma(std::integral_constant<int, 8>{});
        } else {
            launch_wmma(std::integral_constant<int, 16>{});
        }
        hip_check(hipGetLastError(), "hc_up_collapse_wmma");
        return;
    }
    const dim3 grid(kDim / 32, (n_tokens + 3) / 4);
    switch (w_up.type) {
        case 8:
            hc_up_collapse_decode_kernel<8>
                <<<grid, 256, 0, stream>>>(w_up, lo_q8, lo_d, xn, mixed, mixed_q8, mixed_d, n_tokens);
            break;
        case 12:
            hc_up_collapse_decode_kernel<12>
                <<<grid, 256, 0, stream>>>(w_up, lo_q8, lo_d, xn, mixed, mixed_q8, mixed_d, n_tokens);
            break;
        case 13:
            hc_up_collapse_decode_kernel<13>
                <<<grid, 256, 0, stream>>>(w_up, lo_q8, lo_d, xn, mixed, mixed_q8, mixed_d, n_tokens);
            break;
        case 100:
            hc_up_collapse_decode_kernel<100>
                <<<grid, 256, 0, stream>>>(w_up, lo_q8, lo_d, xn, mixed, mixed_q8, mixed_d, n_tokens);
            break;
        case 101:
            hc_up_collapse_decode_kernel<101>
                <<<grid, 256, 0, stream>>>(w_up, lo_q8, lo_d, xn, mixed, mixed_q8, mixed_d, n_tokens);
            break;
        default:
            throw std::runtime_error("unsupported Qwen4 hc_up weight type: " + std::to_string(w_up.type));
    }
    hip_check(hipGetLastError(), "hc_up_collapse_decode");
}

void dispatch_hc_down_splitk(Matrix              w_down,
                             const int8_t *      x_q8,
                             const float *       x_d,
                             float *             out,
                             const m4::Control * d_ctrl,
                             const m4::Control * d_ctrl4,
                             int                 n_tokens,
                             hipStream_t         stream) {
    if (n_tokens == 1 && w_down.type == 13 && w_down.cols == kHCDim) {
        hc_draft_down_q5_kernel<<<(w_down.rows + 3) / 4, 128, 0, stream>>>(w_down, x_q8, x_d, out);
        hip_check(hipGetLastError(), "hc_draft_down_q5");
        return;
    }
    if (w_down.cols == kHCDim && (w_down.type == 8 || w_down.type == 100 || w_down.type == 101)) {
        if (w_down.type == 8) {
            auto full = [&](auto width) {
                constexpr int T = decltype(width)::value;
                const dim3    grid(w_down.rows, n_tokens / T);
                hc_down_splitk_kernel<8, T, true><<<grid, 128, 0, stream>>>(w_down, x_q8, x_d, out, n_tokens);
                hip_check(hipGetLastError(), "hc_down_splitk_full");
            };
            // Two independent 8-row tiles beat one full 16-row tile.
            switch (n_tokens) {
                case 1:
                    return full(std::integral_constant<int, 1>{});
                case 2:
                    return full(std::integral_constant<int, 2>{});
                case 3:
                    return full(std::integral_constant<int, 3>{});
                case 4:
                    return full(std::integral_constant<int, 4>{});
                case 5:
                    return full(std::integral_constant<int, 5>{});
                case 6:
                    return full(std::integral_constant<int, 6>{});
                case 7:
                    return full(std::integral_constant<int, 7>{});
                case 8:
                    hc_down_folded_kernel<8><<<w_down.rows, 128, 0, stream>>>(w_down, x_q8, x_d, out);
                    hip_check(hipGetLastError(), "hc_down_folded8");
                    return;
                case 9:
                    return full(std::integral_constant<int, 9>{});
                case 10:
                    return full(std::integral_constant<int, 10>{});
                case 11:
                    return full(std::integral_constant<int, 11>{});
                case 12:
                    hc_down_folded_kernel<12><<<w_down.rows, 128, 0, stream>>>(w_down, x_q8, x_d, out);
                    hip_check(hipGetLastError(), "hc_down_folded12");
                    return;
                case 13:
                case 14:
                case 15:
                    hc_down_splitk_kernel<8, 8, true, true>
                        <<<dim3(w_down.rows, 2), 128, 0, stream>>>(w_down, x_q8, x_d, out, n_tokens);
                    hip_check(hipGetLastError(), "hc_down_splitk_tail");
                    return;
                case 16:
                    if (w_down.rows % 2 == 0) {
                        hc_down_folded_kernel<16><<<dim3(w_down.rows / 2, 2), 128, 0, stream>>>(w_down, x_q8, x_d, out);
                        hip_check(hipGetLastError(), "hc_down_folded16");
                        return;
                    }
                    return full(std::integral_constant<int, 8>{});
            }
        }
        if (n_tokens > 4 && n_tokens <= 16) {
            const dim3 grid(w_down.rows, 1);
            if (w_down.type == 100) {
                hc_down_splitk_kernel<100, 16><<<grid, 128, 0, stream>>>(w_down, x_q8, x_d, out, n_tokens);
            } else if (w_down.type == 101) {
                hc_down_splitk_kernel<101, 16><<<grid, 128, 0, stream>>>(w_down, x_q8, x_d, out, n_tokens);
            } else {
                hc_down_splitk_kernel<8, 16><<<grid, 128, 0, stream>>>(w_down, x_q8, x_d, out, n_tokens);
            }
            hip_check(hipGetLastError(), "hc_down_splitk_wide");
            return;
        }
        const dim3 grid(w_down.rows, (n_tokens + 3) / 4);
        if (w_down.type == 100) {
            hc_down_splitk_kernel<100><<<grid, 128, 0, stream>>>(w_down, x_q8, x_d, out, n_tokens);
        } else if (w_down.type == 101) {
            hc_down_splitk_kernel<101><<<grid, 128, 0, stream>>>(w_down, x_q8, x_d, out, n_tokens);
        } else {
            hc_down_splitk_kernel<8><<<grid, 128, 0, stream>>>(w_down, x_q8, x_d, out, n_tokens);
        }
        hip_check(hipGetLastError(), "hc_down_splitk");
        return;
    }
    for (int r = 0; r < n_tokens; r += 4) {
        m4::project(w_down, x_q8 + r * kHCDim, x_d + r * kHCDim / 32, out + r * w_down.rows,
                    n_tokens - r >= 4 ? d_ctrl4 : d_ctrl, nullptr, false, nullptr, stream);
    }
}

// Slice an output row range [row_start, row_start + sub_rows) from a row-major quantized Matrix (zero copy!).
Matrix slice_rows(Matrix m, int row_start, int sub_rows) {
    uint64_t be = 0, bb = 0;
    if (m.type == repack::TypeMQ4) {
        be = 256;
        bb = 144;
    } else if (m.type == repack::TypeRQ8) {
        be = 256;
        bb = 272;
    } else {
        ggml_type_info(static_cast<uint32_t>(m.type), be, bb);
    }
    const size_t row_bytes = size_t(m.cols / be) * bb;
    Matrix       out       = m;
    out.data               = static_cast<const uint8_t *>(m.data) + size_t(row_start) * row_bytes;
    out.rows               = sub_rows;
    out.expert_stride      = size_t(sub_rows) * row_bytes;
    return out;
}

// Split merged qkv_gate [T, 12288] -> qkv [T, 8192] and z [T, 4096], and beta_alpha [T, 64] -> beta [T, 32] & alpha [T, 32]
// for prefill_gdn_ordered (which expects contiguous qkv, z, alpha, beta arrays).
// float4-vectorized split of fused QKV+Gate [T, 12288] -> qkv [T, 8192] + z [T, 4096].
__global__ __launch_bounds__(256) void split_qkv_z_prefill_kernel(const float * __restrict__ qkv_gate,
                                                                  float * __restrict__ qkv_out,
                                                                  float * __restrict__ z_out,
                                                                  int n_tokens) {
    const int c4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t  = int(blockIdx.y);
    if (t >= n_tokens || c4 >= 3072) {
        return;
    }
    const float4 v = reinterpret_cast<const float4 *>(qkv_gate + size_t(t) * 12288)[c4];
    if (c4 < 2048) {
        reinterpret_cast<float4 *>(qkv_out + size_t(t) * 8192)[c4] = v;
    } else {
        reinterpret_cast<float4 *>(z_out + size_t(t) * 4096)[c4 - 2048] = v;
    }
}

// At eight or more token tiles, amortize weight conversion across the grid.
// The unused merged projection has 24576 BF16 words per token, enough for
// packed X and one 8192 x 2048 weight matrix. Z reuses both buffers.
constexpr int kPackProjectionRows = prefill_fast::kPackedQ8Rows;
static_assert(kPackProjectionRows * (24576 - kDim) >= 8192 * kDim);
// After the scan or attention, the split QKV tail can hold both the
// 4096-wide packed input and one 4096 x 2048 BF16 output projection.
static_assert(kPackProjectionRows * ((kHCDim - kDim) * 2 - 4096) >= 4096 * kDim);

void project_wide_q8(Matrix           w,
                     const uint16_t * x,
                     float *          scratch,
                     float *          q,
                     float *          z,
                     int              tokens,
                     hipStream_t      stream,
                     bool             packed_input = false) {
    auto * temp    = reinterpret_cast<uint16_t *>(scratch);
    auto * weights = temp + tokens * kDim;
    if (!packed_input) {
        prefill_fast::pack_activation_tiles<<<tokens, 256, 0, stream>>>(x, temp, tokens, kDim);
    }
    const auto * tiles = packed_input ? x : temp;
    w.rows             = 8192;
    prefill_fast::project_packed_q8(w, tiles, weights, q, tokens, stream);
    if (z) {
        w.data = static_cast<const unsigned char *>(w.data) + size_t(w.rows) * (w.cols / 32) * 34;
        w.rows = 4096;
        prefill_fast::project_packed_q8(w, tiles, weights, z, tokens, stream);
    }
    hip_check(hipGetLastError(), "project_wide_q8");
}

// Split the Q8 weight rows instead of copying 12288 floats per token after GEMM.
// Both projections end on full WMMA tile boundaries.
void project_qkv_z_prefill(Matrix           w,
                           const uint16_t * x,
                           float *          merged,
                           float *          qkv,
                           float *          z,
                           int              tokens,
                           hipStream_t      stream) {
    if (w.type == 8 && w.rows == 12288 && w.cols == kDim && tokens > 64) {
        w.rows = 8192;
        dispatch_dense_bf16(w, x, qkv, nullptr, tokens, 0, stream);
        w.data = static_cast<const unsigned char *>(w.data) + size_t(w.rows) * (w.cols / 32) * 34;
        w.rows = 4096;
        dispatch_dense_bf16(w, x, z, nullptr, tokens, 0, stream);
        return;
    }
    dispatch_dense_bf16(w, x, merged, nullptr, tokens, 0, stream);
    split_qkv_z_prefill_kernel<<<dim3(12288 / 1024, tokens), 256, 0, stream>>>(merged, qkv, z, tokens);
}

__global__ __launch_bounds__(64) void split_ba_prefill_kernel(const float * __restrict__ ba,
                                                              float * __restrict__ beta_out,
                                                              float * __restrict__ alpha_out,
                                                              int n_tokens) {
    const int c = int(threadIdx.x);
    const int t = int(blockIdx.x);
    if (t >= n_tokens) {
        return;
    }
    if (c < 32) {
        beta_out[size_t(t) * 32 + c] = ba[size_t(t) * 64 + c];
    } else {
        alpha_out[size_t(t) * 32 + (c - 32)] = ba[size_t(t) * 64 + c];
    }
}

// Fused expert combine + shared expert gated add -> block_out [T, 2048] (decode T=1..4)
__global__ __launch_bounds__(256) void qwen4_ffn_combine_decode_kernel(const float * __restrict__ eo,
                                                                       const float * __restrict__ weights,
                                                                       const float * __restrict__ so,
                                                                       const float * __restrict__ sgate,
                                                                       float * __restrict__ out,
                                                                       int n_tokens) {
    const int d = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t = int(blockIdx.y);
    if (d >= kDim || t >= n_tokens) {
        return;
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        sum = fmaf(eo[(size_t(t) * 8 + k) * kDim + d], weights[size_t(t) * 8 + k], sum);
    }
    const float g             = 1.0f / (1.0f + expf(-sgate[t]));
    out[size_t(t) * kDim + d] = fmaf(so[size_t(t) * kDim + d], g, sum);
}

// Fused SiLU(gate)*up + Q8_1 quantize for routed experts [T, 8, 512] or shared expert [T, 512].
__global__ __launch_bounds__(256) void qwen4_silu_mul_quant_kernel(const float * __restrict__ gate,
                                                                   const float * __restrict__ up,
                                                                   int8_t * __restrict__ out_q8,
                                                                   float * __restrict__ out_d,
                                                                   int total_groups) {
    const int grp  = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (grp >= total_groups) {
        return;
    }
    const size_t pos = size_t(grp) * 32 + lane;
    const float  g   = gate[pos];
    const float  v   = (g / (1.0f + expf(-g))) * up[pos];
    const float  mx  = q4_wave_max(fabsf(v));
    const float  d   = mx / 127.0f;
    out_q8[pos]      = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(v / d));
    if (lane == 0) {
        out_d[grp] = __half2float(__float2half_rn(d));
    }
}

// Quantize F32 [rows, cols] -> Q8_1 (q8, d) directly on GPU (cols % 32 == 0).
__global__ __launch_bounds__(256) void qwen4_quant_f32_kernel(const float * __restrict__ x,
                                                              int8_t * __restrict__ q8,
                                                              float * __restrict__ d_out,
                                                              int total_groups) {
    const int grp  = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (grp >= total_groups) {
        return;
    }
    const size_t pos = size_t(grp) * 32 + lane;
    const float  v   = x[pos];
    const float  mx  = q4_wave_max(fabsf(v));
    const float  d   = mx / 127.0f;
    q8[pos]          = (mx == 0.0f) ? int8_t(0) : int8_t(roundf(v / d));
    if (lane == 0) {
        d_out[grp] = __half2float(__float2half_rn(d));
    }
}

// Compute shared router dot [T] from F32 x [T, 2048] and F32 w [2048].
__global__ __launch_bounds__(256) void qwen4_shared_router_kernel(const float * __restrict__ x,
                                                                  const float * __restrict__ w,
                                                                  float * __restrict__ out,
                                                                  int n_tokens) {
    __shared__ float sm[8];
    const int        t = int(blockIdx.x);
    if (t >= n_tokens) {
        return;
    }
    const int     tid  = int(threadIdx.x);
    const int     wave = tid >> 5;
    const int     lane = tid & 31;
    float         s    = 0.0f;
    const float * xp   = x + size_t(t) * kDim;
    for (int i = tid; i < kDim; i += 256) {
        s = fmaf(xp[i], w[i], s);
    }
    s = q4_wave_sum(s);
    if (lane == 0) {
        sm[wave] = s;
    }
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        tot       = q4_wave_sum(tot);
        if (lane == 0) {
            out[t] = tot;
        }
    }
}

}  // namespace

struct Qwen4LayerWeights {
    bool is_attn = false;
    bool has_ple = false;

    // Hyper-Connections
    const float * hc_attn_norm = nullptr;  // [8192]
    Matrix        hc_attn_down_inject{};   // [8192, 260] (repackable!)
    Matrix        hc_attn_up{};            // [256, 8192] (repackable!)
    const float * hc_ffn_norm = nullptr;   // [8192]
    Matrix        hc_ffn_down_inject{};    // [8192, 260] (repackable!)
    Matrix        hc_ffn_up{};             // [256, 8192] (repackable!)

    // PLE (blk.1 only)
    Matrix         ple_key{};
    Matrix         ple_value{};
    const float *  ple_norm_key   = nullptr;
    const float *  ple_norm_query = nullptr;
    const float *  ple_norm_conv  = nullptr;
    const __half * ple_conv1d     = nullptr;

    // GDN (30 layers)
    Matrix        qkv_gate{};    // [2048, 12288] (repackable!)
    Matrix        beta_alpha{};  // [2048, 64]    (repackable!)
    Matrix        ssm_out{};     // [4096, 2048]  (repackable!)
    const float * conv_w   = nullptr;
    const float * dt_bias  = nullptr;
    const float * decay_a  = nullptr;
    const float * ssm_norm = nullptr;

    // Full Attention + QSA Indexer (10 layers + blk.40)
    Matrix        wq{};
    Matrix        wk{};
    Matrix        wv{};
    Matrix        wo{};
    const float * q_norm = nullptr;
    const float * k_norm = nullptr;
    Matrix        idx_q_proj{};
    Matrix        idx_k_proj{};
    const float * idx_q_norm = nullptr;
    const float * idx_k_norm = nullptr;

    // MoE + Shared Expert
    Matrix router{};
    Matrix shared_router{};
    Matrix exp_gate{};
    Matrix exp_up{};
    Matrix exp_down{};
    Matrix sh_gate{};
    Matrix sh_up{};
    Matrix sh_down{};
};

struct Qwen4LayerState {
    bool       is_attn     = false;
    int        gdn_ordinal = -1;
    float *    conv_hist   = nullptr;  // [8192, 3]
    float *    gdn_state   = nullptr;  // [32, 128, 128]
    GDNRingRef ring{};
    void *     kc          = nullptr;
    void *     vc          = nullptr;
    __half *   idx_k_cache = nullptr;  // [capacity, 128]
    __half *   idx_k_blk   = nullptr;  // [capacity / 4, 128]
    int        pooled_blks = 0;
};

struct Qwen4Slot {
    Qwen4LayerState      states[40]{};
    float *              gdn_state_bank = nullptr;
    float *              conv_hist_bank = nullptr;
    float *              ring_k_bank    = nullptr;
    float *              ring_v_bank    = nullptr;
    float *              ring_gb_bank   = nullptr;
    int *                ring_cnt_bank  = nullptr;
    bool                 ring_dirty     = false;
    float *              ple_conv_hist  = nullptr;
    std::vector<int32_t> token_history;
    int                  prompt_size = 0;
    Qwen4LayerState      mtp_state{};
    float *              mtp_h     = nullptr;
    int                  mtp_pos   = 0;
    int                  mtp_token = -1;
    hipGraphExec_t       draft_chain[3]{};
    hipGraphExec_t       draft_chain_qsa[3]{};
    // Slots 0..2 are individual steps. Slot 3 captures the two-step prefix.
    hipGraphExec_t       draft_step[4]{};
    hipGraphExec_t       draft_step_qsa[4]{};
    hipGraphExec_t       kv_fill_graph = nullptr;
    int                  draft_limit   = -1;
    MtpGap               draft_gap{};
    bool                 contextual    = false;
};

struct SpecSpan {
    Qwen4Slot * seq        = nullptr;
    int         row_offset = 0;
    int         rows       = 1;
    int         snap_base  = 0;
};

struct DecodeTile {
    Qwen4Slot *      sequences[kMaxARRows]{};
    const int *      positions    = nullptr;
    const SpecSpan * spec_spans   = nullptr;
    int              n_spec_spans = 0;
};

struct TileGraph {
    hipGraphExec_t exec   = nullptr;
    hipGraphExec_t prefix = nullptr;
    uint64_t       key    = 0;
    uint64_t       used   = 0;
};

struct Qwen4Engine::Impl {
    struct Draft {
        static constexpr int encoder_rows = 128;
        GGUFFile  file;
        uint8_t * bank = nullptr;
        float *   features, *x, *norm, *conv, *dyn, *q, *k, *v, *attn, *out, *gate, *up, *scale, *logits, *selector;
        int8_t *  quant;
        int *     partial, *ids;
        __half *  ring;

        Matrix matrix(const std::string & name) const {
            const auto & t = file.tensor(name);
            return { bank + t.offset, 8, int(t.dims[0]), int(t.dims[1]) };
        }

        const float * weight(const std::string & name) const {
            return reinterpret_cast<const float *>(bank + file.tensor(name).offset);
        }
    } draft{};

    bool           adaptive_block = false;
    bool           assist_block   = false;
    bool           compact_block  = false;
    bool           relative_block = false;
    hipGraphExec_t assist_exec    = nullptr;

    BatchMemory  memory{};
    EngineConfig cfg;
    GGUFFile     gguf;
    Tokenizer    tok;

    int   vocab      = 248320;
    int   n_layers   = 40;
    int   prefill_ub = 1024;
    float rms_eps    = 1.0e-6f;
    float freq_base  = 10000000.0f;

    // PLE raw-fd metadata (shard 1 unmapped) + always-on 80 MiB GPU 8-way cache
    bool                   has_ple         = false;
    bool                   ple_gpu_cache   = false;
    int                    ple_fd          = -1;
    uint64_t               ple_file_offset = 0;
    uint32_t               ple_table_type  = 20;
    int                    ple_head_dim    = 128;
    int                    ple_ngram_size  = 3;
    int                    ple_heads_per   = 8;
    int                    ple_n_heads     = 16;
    int64_t                ple_eos_id      = 248044;
    std::vector<uint64_t>  ple_multipliers;
    std::vector<uint64_t>  ple_head_offsets;
    std::vector<uint64_t>  ple_head_vocabs;
    std::vector<Qwen4Slot> slots;
    uint8_t *              ple_pinned[2]{};
    hipEvent_t             ple_uploaded[2]{};
    int                    ple_pinned_bank     = 0;
    uint32_t *             ple_host_row_ids    = nullptr;
    uint32_t *             ple_host_miss_keys  = nullptr;
    uint32_t *             ple_host_miss_count = nullptr;
    PleReader              ple_reader;
    uint64_t *             d_ple_tags           = nullptr;  // 8.00 MiB (131,072 x 8)
    uint8_t *              d_ple_payload        = nullptr;  // 72.00 MiB (131,072 x 8 x 72 B)
    uint8_t *              d_ple_miss_payload   = nullptr;  // [ub * 16 * 72 B]
    uint32_t *             d_ple_row_ids        = nullptr;  // [ub * 16]
    uint32_t *             d_ple_slot_map       = nullptr;  // [ub * 16]
    uint32_t *             d_ple_miss_keys      = nullptr;  // [ub * 16]
    uint32_t *             d_ple_miss_slots     = nullptr;  // [ub * 16]
    uint32_t *             d_ple_miss_count     = nullptr;  // [1]
    uint32_t               ple_epoch            = 0;
    bool                   ple_miss_count_dirty = false;

    struct PlePending {
        size_t   n_rows     = 0;
        uint32_t miss_count = 0;
        uint32_t epoch      = 0;
        size_t   row_sz     = 0;
        bool     active     = false;
        bool     write_f32  = true;
        bool     also_bf16  = false;
    };

    // GPU allocations
    std::vector<std::pair<void *, size_t>> owned;
    size_t                                 allocated_bytes = 0;
    uint8_t *                              device_weights  = nullptr;

    // Weights
    Matrix            embedding{};
    Matrix            head{};
    const float *     output_hc_norm = nullptr;
    Matrix            output_hc_down{};
    Matrix            output_hc_up{};
    Qwen4LayerWeights layers[40]{};
    float *           d_all_dt_bias = nullptr;  // [30, 32] contiguous for single-launch commit
    float *           d_all_decay_a = nullptr;  // [30, 32] contiguous for single-launch commit

    // Optional in-file blk.40 MTP drafter
    bool              has_mtp_block = false;
    Qwen4LayerWeights mtp_layer{};
    Matrix            mtp_eh_proj{};
    const float *     mtp_enorm        = nullptr;
    const float *     mtp_hnorm        = nullptr;
    const float *     mtp_hc_head_norm = nullptr;
    Matrix            mtp_hc_head_down{};
    Matrix            mtp_hc_head_up{};

    // Shared workspace uses ub >= 64; decode-only buffers use dec rows.
    int32_t *                  d_tokens     = nullptr;
    float *                    d_res_hc     = nullptr;  // [ub, 8192]
    float *                    d_xn         = nullptr;  // [dec, 8192]
    int8_t *                   d_xn_q8      = nullptr;  // [dec, 8192]
    float *                    d_xn_d       = nullptr;  // [dec, 256]
    uint16_t *                 d_xn_bf16    = nullptr;  // [ub, 8192]
    float *                    d_lo_inj     = nullptr;  // [ub, 260]
    int8_t *                   d_lo_q8      = nullptr;  // [dec, 256]
    float *                    d_lo_d       = nullptr;  // [dec, 8]
    uint16_t *                 d_lo_bf16    = nullptr;  // [ub, 256]
    float *                    d_inject     = nullptr;  // [ub, 4]
    float *                    d_hc_gate    = nullptr;  // [ub, 8192] (prefill only)
    float *                    d_mixed      = nullptr;  // [dec, 2048]
    int8_t *                   d_mixed_q8   = nullptr;  // [dec, 2048]
    float *                    d_mixed_d    = nullptr;  // [dec, 64]
    uint16_t *                 d_mixed_bf16 = nullptr;  // [ub, 2048]
    float *                    d_block_out  = nullptr;  // [ub, 2048]
    float *                    d_ffn_block  = nullptr;
    float *                    d_ffn_inject = nullptr;
    // PLE scratch
    float *                    d_ple_emb    = nullptr;  // [ub, 2048]
    uint16_t *                 d_ple_emb16  = nullptr;  // [ub, 2048]
    float *                    d_ple_key    = nullptr;  // [ub, 8192]
    float *                    d_ple_val    = nullptr;  // [ub, 2048]
    float *                    d_ple_gated  = nullptr;  // [ub, 8192]
    float *                    d_ple_normed = nullptr;  // [ub, 8192]
    // GDN / Attention / QSA scratch
    float *                    d_qkv_gate   = nullptr;  // [ub, 12288]
    float *                    d_qkv_split  = nullptr;  // [ub, 8192]
    float *                    d_z_split    = nullptr;  // [ub, 4096]
    float *                    d_ba         = nullptr;  // [ub, 64]
    float *                    d_beta_s     = nullptr;  // [ub, 32]
    float *                    d_alpha_s    = nullptr;  // [ub, 32]
    float *                    d_gdn_work   = nullptr;
    size_t                     gdn_work_fl  = 0;
    float *                    d_attn_k     = nullptr;  // [ub, 512]
    float *                    d_attn_v     = nullptr;  // [ub, 512]
    float *                    d_attn_q     = nullptr;  // [attn_rows, 4096]
    float *                    d_attn_out   = nullptr;  // [dec, 4096]
    float *                    d_attn_work  = nullptr;  // flash_attention / splitkv workspace
    float *                    d_attn_norm  = nullptr;  // [dec, 4608]
    size_t                     attn_work_fl = 0;
    int *                      d_attn_base  = nullptr;  // [dec] device base positions
    int8_t *                   d_out4k_q8   = nullptr;  // [dec, 4096]
    float *                    d_out4k_d    = nullptr;  // [dec, 128]
    float *                    d_out4k_sum  = nullptr;  // [dec, 128]
    uint16_t *                 d_out4k_bf16 = nullptr;  // [ub, 4096]
    // QSA indexer scratch
    float *                    d_idx_q      = nullptr;  // [ub, 512]
    float *                    d_idx_k      = nullptr;  // [ub, 128]
    float *                    d_qsa_scores = nullptr;  // [attn_rows, cap/4]
    int32_t *                  d_qsa_sel    = nullptr;  // [attn_rows, 2052]
    int32_t *                  d_qsa_cnt    = nullptr;  // [ub]
    // MoE scratch
    float *                    d_router     = nullptr;  // [ub, 256]
    float *                    d_sh_router  = nullptr;  // [ub]
    int32_t *                  d_top_ids    = nullptr;  // [ub, 8]
    float *                    d_top_w      = nullptr;  // [ub, 8]
    prefill_fast::MoERouting * d_pf_route   = nullptr;
    uint16_t *                 d_ea_bf16    = nullptr;  // [ub * 8, 512]
    uint16_t *                 d_eo_bf16    = nullptr;  // [ub * 8, 2048]
    float *                    d_sg         = nullptr;  // [ub, 512]
    float *                    d_su         = nullptr;  // [ub, 512]
    uint16_t *                 d_sa_bf16    = nullptr;  // [ub, 512]
    float *                    d_eg         = nullptr;  // [dec, 8, 512]
    float *                    d_eu         = nullptr;  // [dec, 8, 512]
    int8_t *                   d_ea_q8      = nullptr;  // [dec, 8, 512]
    float *                    d_ea_d       = nullptr;  // [dec, 8, 16]
    float *                    d_eo         = nullptr;  // [dec, 8, 2048]
    float *                    d_so         = nullptr;  // [dec, 2048]
    int8_t *                   d_sa_q8      = nullptr;  // [dec, 512]
    float *                    d_sa_d       = nullptr;  // [dec, 16]
    int *                      d_sh_done = nullptr;  // [16] self-resetting arrival counters for shared_gu_silu_128cta
    m4::Control *              d_ctrl    = nullptr;
    m4::Control *              d_ctrl1   = nullptr;
    m4::Control *              d_ctrl4   = nullptr;
    m4::Control *              d_ctrl_k  = nullptr;  // [4] constant controls for 1..4 rows
    m4::ExpertUnion *          d_union   = nullptr;
    ExpertGroups *             d_groups  = nullptr;
    uint32_t *                 d_router_done    = nullptr;
    // Deferred GDN/PLE capture slices (live inside arena beyond dec_bytes)
    float *                    d_cap_qkv_gate   = nullptr;  // [30, dec, 12288]
    float *                    d_cap_conv_out   = nullptr;  // [30, dec, 8192]
    float *                    d_cap_ba         = nullptr;  // [30, dec, 64]
    float *                    d_cap_ple_normed = nullptr;  // [dec, 8192]
    // MTP scratch
    float *                    d_mtp_emb        = nullptr;  // [2048]
    int8_t *                   d_mtp_eh_q8      = nullptr;  // [draft rows, 4, 4096]
    float *                    d_mtp_eh_d       = nullptr;  // [draft rows, 4, 128]
    float *                    d_trunk_last     = nullptr;  // [max(dec, parallel), 8192] MTP or prefill seeds
    int *                      d_draft_pos      = nullptr;  // [3, kMaxARRows] multi-round draft positions
    // Logits & argmax
    float *                    d_logits         = nullptr;  // [dec, vocab]
    static constexpr int       kHeadParts       = 128;
    float *                    d_amx_val        = nullptr;  // [dec, max(kHeadParts, mtp_q4_head.chunks())]
    int32_t *                  d_amx_idx        = nullptr;  // [dec, max(kHeadParts, mtp_q4_head.chunks())]
    float *                    d_amx_sum        = nullptr;  // [dec, max(kHeadParts, mtp_q4_head.chunks())]
    float *                    d_draft_prob     = nullptr;  // [dec] draft top-1 softmax probability
    int32_t *                  d_draft_ids      = nullptr;
    int32_t *                  d_argmax         = nullptr;  // [dec]

    CompactQ4Head mtp_q4_head{};  // Load-time 75.8 MB Q4_0 MTP shortlist (target head untouched)
    CompactQ4Head draft_extension{};
    float *       extension_values = nullptr;
    int32_t *     extension_ids    = nullptr;
    TargetScreen  screen{};
    TargetScreen  block_screen{};

    hipStream_t    stream       = nullptr;
    hipStream_t    index_stream = nullptr;
    hipEvent_t     index_ready  = nullptr;
    hipEvent_t     index_done   = nullptr;
    hipEvent_t     seed_ready   = nullptr;
    int32_t *      host_seed    = nullptr;
    TileGraph      tile_graphs[32]{};
    TileGraph      draft_graphs[32]{};
    unsigned       last_dense_mask        = 0;
    uint64_t       graph_clock            = 0;
    uint64_t       draft_graph_clock      = 0;
    int            max_snaps              = 3;
    hipGraphExec_t graph_exec[kMaxARRows]          = {};
    hipGraphExec_t qsa_graph_exec[kMaxARRows]      = {};
    hipGraphExec_t spec_graph_exec[kMaxARRows]     = {};
    hipGraphExec_t spec_prefix[kMaxARRows]         = {};
    hipGraphExec_t spec_qsa_graph_exec[kMaxARRows] = {};

    // Captures bind history addresses. Canonical slot order makes a bit mask
    // sufficient for AR. Disjoint keys identify sequential verification spans.
    TileGraph * graph_for(uint64_t key) {
        auto * entry = &tile_graphs[0];
        for (auto & g : tile_graphs) {
            if (g.key == key) {
                entry = &g;
                break;
            }
            if (g.used < entry->used) {
                entry = &g;
            }
        }
        if (entry->key != key && entry->exec) {
            hip_check(hipGraphExecDestroy(entry->exec), "retire Qwen4 graph");
            entry->exec = nullptr;
        }
        if (entry->key != key && entry->prefix) {
            hip_check(hipGraphExecDestroy(entry->prefix), "retire Qwen4 prefix");
            entry->prefix = nullptr;
        }
        entry->key  = key;
        entry->used = ++graph_clock;
        return entry;
    }

    TileGraph * draft_graph_for(uint64_t key) {
        auto * entry = &draft_graphs[0];
        for (auto & g : draft_graphs) {
            if (g.key == key) {
                entry = &g;
                break;
            }
            if (g.used < entry->used) {
                entry = &g;
            }
        }
        if (entry->key != key && entry->exec) {
            hip_check(hipGraphExecDestroy(entry->exec), "retire Qwen4 draft graph");
            entry->exec = nullptr;
        }
        entry->key  = key;
        entry->used = ++draft_graph_clock;
        return entry;
    }

    void check_allocation(size_t aligned) const {
        if (cfg.memory_cap_bytes && (aligned > cfg.memory_cap_bytes || allocated_bytes > cfg.memory_cap_bytes - aligned)) {
            throw std::runtime_error("Qwen4 GPU memory cap exceeded (" + std::to_string(allocated_bytes + aligned) +
                                     " > " + std::to_string(cfg.memory_cap_bytes) + ")");
        }
        if (cfg.memory_reserve_bytes) {
            size_t available = 0, total = 0;
            hip_check(hipMemGetInfo(&available, &total), "Qwen4 free memory");
            if (aligned > available || available - aligned < cfg.memory_reserve_bytes) {
                throw std::runtime_error("Qwen4 allocation requires " + std::to_string(aligned) +
                                         " bytes plus reserve " + std::to_string(cfg.memory_reserve_bytes) +
                                         ", available " + std::to_string(available));
            }
        }
    }

    void * alloc_bytes(size_t bytes, bool zero = false) {
        const size_t aligned = (bytes + 255u) & ~size_t(255u);
        check_allocation(aligned);
        void * p = nullptr;
        hip_check(hipMalloc(&p, aligned), "hipMalloc");
        owned.push_back({ p, aligned });
        if (zero) {
            hip_check(hipMemset(p, 0, aligned), "hipMemset");
        }
        allocated_bytes += aligned;
        return p;
    }

    template <typename T> T * alloc(size_t count, bool zero = false) {
        return static_cast<T *>(alloc_bytes(count * sizeof(T), zero));
    }

    Matrix mat_from_shard0(const std::string & name,
                           int                 expected_cols = 0,
                           int                 expected_rows = 0,
                           int                 expected_exp  = 1) {
        const auto & t = gguf.tensor(name);
        if (t.shard != 0) {
            throw std::runtime_error("unexpected non-shard-0 tensor on GPU: " + name);
        }
        const int cols = int(t.dims[0]);
        const int rows = (t.dims.size() >= 2) ? int(t.dims[1]) : 1;
        const int exps = (t.dims.size() >= 3) ? int(t.dims[2]) : 1;
        if ((expected_cols && cols != expected_cols) || (expected_rows && rows != expected_rows) ||
            (expected_exp && exps != expected_exp)) {
            throw std::runtime_error("unexpected shape for " + name);
        }
        return Matrix{ device_weights + t.offset, int(t.type), cols, rows, exps, t.nbytes / size_t(exps) };
    }

    const float * f32_from_shard0(const std::string & name) {
        const auto & t = gguf.tensor(name);
        if (t.shard != 0 || t.type != GGML_TYPE_F32) {
            throw std::runtime_error("expected F32 shard-0 tensor: " + name);
        }
        return reinterpret_cast<const float *>(device_weights + t.offset);
    }

    const __half * f16_from_shard0(const std::string & name) {
        const auto & t = gguf.tensor(name);
        if (t.shard != 0 || t.type != GGML_TYPE_F16) {
            throw std::runtime_error("expected F16 shard-0 tensor: " + name);
        }
        return reinterpret_cast<const __half *>(device_weights + t.offset);
    }

    Impl(const EngineConfig & config, GGUFFile && g, Tokenizer && t) :
        cfg(config),
        gguf(std::move(g)),
        tok(std::move(t)) {}

    void init() {
        if (cfg.capacity < 256 || cfg.capacity % 256 != 0) {
            throw std::invalid_argument("capacity must be >= 256 and a multiple of 256");
        }
        if (cfg.parallel < 1 || cfg.parallel > kMaxARRows || cfg.max_batch_rows < 1 ||
            cfg.max_batch_rows > kMaxARRows || cfg.prefill_chunk < 1 || (cfg.enable_mtp && cfg.speculative_slots < 1)) {
            throw std::invalid_argument("invalid Qwen4 batch configuration");
        }
        if (!cfg.dflash2_path.empty() &&
            (cfg.parallel != 1 || !cfg.enable_mtp || !gguf.has_tensor("blk.40.nextn.eh_proj.weight"))) {
            throw std::invalid_argument("DFlash2 requires single-stream Qwen4 MTP");
        }
        has_ple = gguf.has_tensor("per_layer_token_embd.weight");
        if (has_ple != gguf.has_kv("qwen4exp.ple.layer_multipliers")) {
            throw std::runtime_error("incomplete Qwen4 PLE table or metadata");
        }
        if (has_ple) {
            const auto & pt        = gguf.tensor("per_layer_token_embd.weight");
            const auto   ngram     = gguf.kv_int("qwen4exp.ple.ngram_size", 3);
            const auto   heads_per = gguf.kv_int("qwen4exp.ple.heads_per_ngram", 8);
            ple_multipliers        = gguf.kv("qwen4exp.ple.layer_multipliers").as_uint64_array();
            ple_head_offsets       = gguf.kv("qwen4exp.ple.head_offsets").as_uint64_array();
            ple_head_vocabs        = gguf.kv("qwen4exp.ple.head_vocab_sizes").as_uint64_array();
            validate_ple_metadata(pt, kDim, ngram, heads_per, ple_multipliers, ple_head_offsets, ple_head_vocabs);
            ple_table_type = pt.type;
            ple_head_dim   = int(pt.dims[0]);
            ple_ngram_size = int(ngram);
            ple_heads_per  = int(heads_per);
            ple_n_heads    = (ple_ngram_size - 1) * ple_heads_per;
            ple_eos_id     = gguf.kv_int("qwen4exp.ple.eos_token_id", 248044);
        }
        slots.resize(cfg.parallel);
        hip_check(hipStreamCreate(&stream), "hipStreamCreate");

        hip_check(hipStreamCreateWithFlags(&index_stream, hipStreamNonBlocking), "index stream");
        hip_check(hipEventCreateWithFlags(&index_ready, hipEventDisableTiming), "index input");
        hip_check(hipEventCreateWithFlags(&index_done, hipEventDisableTiming), "index output");
        if (cfg.enable_mtp && cfg.parallel == 1) {
            hip_check(hipEventCreateWithFlags(&seed_ready, hipEventDisableTiming), "seed event");
            hip_check(hipHostMalloc(&host_seed, sizeof(int32_t)), "seed readback");
        }
        rms_eps             = static_cast<float>(gguf.kv_double("qwen4exp.attention.layer_norm_rms_epsilon", 1.0e-6));
        freq_base           = static_cast<float>(gguf.kv_double("qwen4exp.rope.freq_base", 10000000.0));
        vocab               = int(gguf.tensor("token_embd.weight").dims[1]);
        const int cap_bound = cfg.parallel > 1 ? std::max(cfg.capacity, 1024) : cfg.capacity;
        prefill_ub          = std::min(cap_bound, std::min(cfg.prefill_block_rows, 4096));
        if (prefill_ub < 64) {
            prefill_ub = 64;
        }

        // Stream shard 0 contiguous weight bank (~23.02 GiB) to GPU in 64 MiB chunks via pread
        // and drop host page cache immediately so Linux host VmRSS stays <1 GiB.
        const bool ple_on_shard0 = has_ple && gguf.tensor("per_layer_token_embd.weight").shard == 0;
        const uint64_t span = ple_on_shard0 ? resident_weight_span(gguf.tensors()) : gguf.payload_span_bytes();
        device_weights          = static_cast<uint8_t *>(alloc_bytes(static_cast<size_t>(span)));
        memory.weights          = allocated_bytes;
        upload_weight_bank(gguf, device_weights, span, ple_on_shard0);

        // PLE raw-fd table metadata (unmap shard 1 VMA; read deduplicated misses via pread + POSIX_FADV_RANDOM).
        if (has_ple) {
            const auto & pt  = gguf.tensor("per_layer_token_embd.weight");
            ple_fd           = gguf.shard_fd(pt.shard);
            ple_file_offset  = gguf.tensor_file_offset(pt);
            if (pt.shard != 0) {
                gguf.unmap_shard(pt.shard, /*drop_cache=*/false, /*close_fd=*/false);
            }
            if (ple_fd >= 0) {
                (void) ::posix_fadvise(ple_fd, 0, 0, POSIX_FADV_RANDOM);
            }
        }

        // Load-time weight repacking (Phase 6 MQ4 / RQ8) on dense, HC, blk.40 MTP (Q5_K->MQ4), and LM head (Q6_K->MQ4)!
        const int repack_dense_type = (cfg.repack_mode == "rq8")                                   ? repack::TypeRQ8 :
                                      (cfg.repack_mode == "mq4-dense" || cfg.repack_mode == "mq4") ? repack::TypeMQ4 :
                                                                                                     0;
        const int repack_head_type  = (cfg.repack_mode == "mq4") ? repack::TypeMQ4 : 0;
        auto      maybe_repack      = [&](Matrix m, bool is_mtp = false) -> Matrix {
            // Keep the single blk.40 MTP predictor layer lossless (no lossy MQ4) to preserve draft acceptance!
            const int target =
                is_mtp ? (repack_dense_type == repack::TypeRQ8 ? repack::TypeRQ8 : 0) : repack_dense_type;
            if (!target || m.experts != 1 || (m.cols % 256) != 0) {
                return m;
            }
            if (m.type != 8) {
                return m;
            }
            check_allocation(repack::repacked_bytes(m, target));
            void * dst       = nullptr;
            size_t out_bytes = 0;
            Matrix rm        = repack::repack_matrix(m, target, dst, out_bytes, stream);
            owned.push_back({ dst, out_bytes });
            allocated_bytes += out_bytes;
            memory.weights += out_bytes;
            return rm;
        };

        embedding = mat_from_shard0("token_embd.weight", kDim, vocab);
        head      = mat_from_shard0("output.weight", kDim, vocab);
        if (repack_head_type && (head.type == 8 || head.type == 13 || head.type == 14)) {
            check_allocation(repack::repacked_bytes(head, repack_head_type));
            void * dst       = nullptr;
            size_t out_bytes = 0;
            head             = repack::repack_matrix(head, repack_head_type, dst, out_bytes, stream);
            owned.push_back({ dst, out_bytes });
            allocated_bytes += out_bytes;
            memory.weights += out_bytes;
        }
        output_hc_norm = f32_from_shard0("output_hc_norm.weight");
        output_hc_down = maybe_repack(mat_from_shard0("output_hc_down.weight", kHCDim, kHCLowRank));
        output_hc_up   = maybe_repack(mat_from_shard0("output_hc_up.weight", kHCLowRank, kHCDim));

        std::vector<uint16_t> router_pack_buf(size_t(256) * kDim);
        std::vector<float>    router_f32_buf(size_t(256) * kDim);
        std::vector<float>    sh_router_f32_buf(kDim);
        auto load_layer = [&](int i, Qwen4LayerWeights & lw, bool is_attn, bool is_ple, bool is_mtp = false) {
            const std::string p = "blk." + std::to_string(i) + ".";
            lw.is_attn          = is_attn;
            lw.has_ple          = is_ple;
            lw.hc_attn_norm     = f32_from_shard0(p + "hc_attn_norm.weight");
            lw.hc_attn_down_inject =
                maybe_repack(mat_from_shard0(p + "hc_attn_down_inject.weight", kHCDim, kHCDownRows), is_mtp);
            lw.hc_attn_up  = maybe_repack(mat_from_shard0(p + "hc_attn_up.weight", kHCLowRank, kHCDim), is_mtp);
            lw.hc_ffn_norm = f32_from_shard0(p + "hc_ffn_norm.weight");
            lw.hc_ffn_down_inject =
                maybe_repack(mat_from_shard0(p + "hc_ffn_down_inject.weight", kHCDim, kHCDownRows), is_mtp);
            lw.hc_ffn_up = maybe_repack(mat_from_shard0(p + "hc_ffn_up.weight", kHCLowRank, kHCDim), is_mtp);

            if (is_ple) {
                lw.ple_key        = mat_from_shard0(p + "ple_key.weight", kDim, kHCDim);
                lw.ple_value      = mat_from_shard0(p + "ple_value.weight", kDim, kDim);
                lw.ple_norm_key   = f32_from_shard0(p + "ple_norm_key.weight");
                lw.ple_norm_query = f32_from_shard0(p + "ple_norm_query.weight");
                lw.ple_norm_conv  = f32_from_shard0(p + "ple_norm_conv.weight");
                lw.ple_conv1d     = f16_from_shard0(p + "ple_conv1d.weight");
            }
            if (!is_attn) {
                lw.qkv_gate   = maybe_repack(mat_from_shard0(p + "attn_qkv_gate.weight", kDim, 12288), is_mtp);
                lw.beta_alpha = maybe_repack(mat_from_shard0(p + "ssm_beta_alpha.weight", kDim, 64), is_mtp);
                lw.ssm_out    = maybe_repack(mat_from_shard0(p + "ssm_out.weight", 4096, kDim), is_mtp);
                lw.conv_w     = f32_from_shard0(p + "ssm_conv1d.weight");
                lw.dt_bias    = f32_from_shard0(p + "ssm_dt.bias");
                lw.decay_a    = f32_from_shard0(p + "ssm_a");
                lw.ssm_norm   = f32_from_shard0(p + "ssm_norm.weight");
            } else {
                lw.wq         = maybe_repack(mat_from_shard0(p + "attn_q.weight", kDim, 8192), is_mtp);
                lw.wk         = maybe_repack(mat_from_shard0(p + "attn_k.weight", kDim, 512), is_mtp);
                lw.wv         = maybe_repack(mat_from_shard0(p + "attn_v.weight", kDim, 512), is_mtp);
                lw.wo         = maybe_repack(mat_from_shard0(p + "attn_output.weight", 4096, kDim), is_mtp);
                lw.q_norm     = f32_from_shard0(p + "attn_q_norm.weight");
                lw.k_norm     = f32_from_shard0(p + "attn_k_norm.weight");
                lw.idx_q_proj = mat_from_shard0(p + "indexer.q_proj.weight", kDim, kIdxHeads * kIdxDim);
                lw.idx_k_proj = mat_from_shard0(p + "indexer.k_proj.weight", kDim, kIdxDim);
                lw.idx_q_norm = f32_from_shard0(p + "indexer.q_norm.weight");
                lw.idx_k_norm = f32_from_shard0(p + "indexer.k_norm.weight");
            }

            lw.router        = mat_from_shard0(p + "ffn_gate_inp.weight", kDim, 256);
            lw.shared_router = mat_from_shard0(p + "ffn_gate_inp_shexp.weight", kDim, 1);
            {
                const auto &  tr     = gguf.tensor(p + "ffn_gate_inp.weight");
                const auto &  ts     = gguf.tensor(p + "ffn_gate_inp_shexp.weight");
                const float * host_r = nullptr;
                const float * host_s = nullptr;
                if (tr.type == GGML_TYPE_F32) {
                    hip_check(hipMemcpy(router_f32_buf.data(), lw.router.data, router_f32_buf.size() * sizeof(float),
                                        hipMemcpyDeviceToHost),
                              "copy router f32 for bf16 check");
                    host_r = router_f32_buf.data();
                }
                if (ts.type == GGML_TYPE_F32) {
                    hip_check(hipMemcpy(sh_router_f32_buf.data(), lw.shared_router.data,
                                        sh_router_f32_buf.size() * sizeof(float), hipMemcpyDeviceToHost),
                              "copy shared_router f32 for bf16 check");
                    host_s = sh_router_f32_buf.data();
                }
                qwen4_try_pack_router_bf16_inplace(lw.router, host_r, lw.shared_router, host_s, router_pack_buf.data());
            }
            lw.exp_gate = mat_from_shard0(p + "ffn_gate_exps.weight", kDim, 512, 256);
            lw.exp_up   = mat_from_shard0(p + "ffn_up_exps.weight", kDim, 512, 256);
            lw.exp_down = mat_from_shard0(p + "ffn_down_exps.weight", 512, kDim, 256);
            lw.sh_gate  = maybe_repack(mat_from_shard0(p + "ffn_gate_shexp.weight", kDim, 512), is_mtp);
            lw.sh_up    = maybe_repack(mat_from_shard0(p + "ffn_up_shexp.weight", kDim, 512), is_mtp);
            lw.sh_down  = maybe_repack(mat_from_shard0(p + "ffn_down_shexp.weight", 512, kDim), is_mtp);
        };

        // Allocate contiguous 30-layer GDN state, conv history, and 8-slot deferred ring banks per slot.
        for (auto & seq : slots) {
            const auto before  = allocated_bytes;
            seq.conv_hist_bank = alloc<float>(size_t(kGdnLayers) * kConvHistLayerFloats, true);
            seq.gdn_state_bank = alloc<float>(size_t(kGdnLayers) * kGdnStateLayerFloats, true);
            seq.ring_k_bank    = alloc<float>(size_t(kGdnLayers) * kRingKLayerFloats, true);
            seq.ring_v_bank    = alloc<float>(size_t(kGdnLayers) * kRingVLayerFloats, true);
            seq.ring_gb_bank   = alloc<float>(size_t(kGdnLayers) * kRingGBLayerFloats, true);
            seq.ring_cnt_bank  = alloc<int>(size_t(kGdnLayers) * 32, true);
            memory.histories += allocated_bytes - before;
        }
        d_all_dt_bias = alloc<float>(size_t(kGdnLayers) * 32);
        d_all_decay_a = alloc<float>(size_t(kGdnLayers) * 32);

        int gdn_ord = 0;
        for (int i = 0; i < n_layers; ++i) {
            const bool is_attn = ((i + 1) % 4 == 0);
            const bool is_ple  = (has_ple && i == 1);
            load_layer(i, layers[i], is_attn, is_ple);

            if (!is_attn) {
                hip_check(hipMemcpyAsync(d_all_dt_bias + size_t(gdn_ord) * 32, layers[i].dt_bias, 32 * sizeof(float),
                                         hipMemcpyDeviceToDevice, stream),
                          "copy dt_bias");
                hip_check(hipMemcpyAsync(d_all_decay_a + size_t(gdn_ord) * 32, layers[i].decay_a, 32 * sizeof(float),
                                         hipMemcpyDeviceToDevice, stream),
                          "copy decay_a");
            }

            for (auto & seq : slots) {
                auto & states     = seq.states;
                states[i].is_attn = is_attn;
                if (!is_attn) {
                    states[i].gdn_ordinal   = gdn_ord;
                    states[i].conv_hist     = seq.conv_hist_bank + size_t(gdn_ord) * kConvHistLayerFloats;
                    states[i].gdn_state     = seq.gdn_state_bank + size_t(gdn_ord) * kGdnStateLayerFloats;
                    states[i].ring.ring_k   = seq.ring_k_bank + size_t(gdn_ord) * kRingKLayerFloats;
                    states[i].ring.ring_v   = seq.ring_v_bank + size_t(gdn_ord) * kRingVLayerFloats;
                    states[i].ring.ring_gb  = seq.ring_gb_bank + size_t(gdn_ord) * kRingGBLayerFloats;
                    states[i].ring.ring_cnt = seq.ring_cnt_bank + size_t(gdn_ord) * 32;
                } else {
                    const size_t kv_bytes = cfg.kv_q8 ? (size_t(2) * cfg.capacity * 272) :
                                                        (size_t(2) * cfg.capacity * 256 * sizeof(__half));
                    const auto   before   = allocated_bytes;
                    states[i].kc          = alloc_bytes(kv_bytes, true);
                    states[i].vc          = alloc_bytes(kv_bytes, true);
                    states[i].idx_k_cache = alloc<__half>(size_t(cfg.capacity) * kIdxDim, true);
                    states[i].idx_k_blk   = alloc<__half>(size_t(cfg.capacity / kQSARatio) * kIdxDim, true);
                    memory.histories += allocated_bytes - before;
                }
            }
            if (!is_attn) {
                ++gdn_ord;
            }
        }

        if (has_ple) {
            for (auto & seq : slots) {
                seq.ple_conv_hist = alloc<float>(size_t(9) * kHCDim, true);
                memory.histories += size_t(9) * kHCDim * sizeof(float);
            }
        }

        // Load in-file blk.40 MTP block if requested and present (repacks Q5_K -> MQ4 when enabled!)
        if (cfg.enable_mtp && gguf.has_tensor("blk.40.nextn.eh_proj.weight")) {
            has_mtp_block = true;
            load_layer(40, mtp_layer, true, false, /*is_mtp=*/true);
            mtp_eh_proj      = maybe_repack(mat_from_shard0("blk.40.nextn.eh_proj.weight", 4096, kDim), true);
            mtp_enorm        = f32_from_shard0("blk.40.nextn.enorm.weight");
            mtp_hnorm        = f32_from_shard0("blk.40.nextn.hnorm.weight");
            mtp_hc_head_norm = f32_from_shard0("blk.40.nextn.hc_head_norm.weight");
            mtp_hc_head_down =
                maybe_repack(mat_from_shard0("blk.40.nextn.hc_head_down.weight", kHCDim, kHCLowRank), true);
            mtp_hc_head_up = maybe_repack(mat_from_shard0("blk.40.nextn.hc_head_up.weight", kHCLowRank, kHCDim), true);

            const size_t kv_bytes =
                cfg.kv_q8 ? (size_t(2) * cfg.capacity * 272) : (size_t(2) * cfg.capacity * 256 * sizeof(__half));
            const int predictors = std::min(cfg.speculative_slots, cfg.parallel);
            for (int i = 0; i < predictors; ++i) {
                auto & seq        = slots[i];
                auto & state      = seq.mtp_state;
                state.is_attn     = true;
                state.kc          = alloc_bytes(kv_bytes, true);
                state.vc          = alloc_bytes(kv_bytes, true);
                state.idx_k_cache = alloc<__half>(size_t(cfg.capacity) * kIdxDim, true);
                state.idx_k_blk   = alloc<__half>(size_t(cfg.capacity / kQSARatio) * kIdxDim, true);
                seq.mtp_h         = alloc<float>(kHCDim);
            }
        }

        if (repack_dense_type) {
            hip_check(hipStreamSynchronize(stream), "qwen4 repack sync");
        }

        // Allow a larger single-stream arena only with room for PLE,
        // draft head, screens and decode scratch. DFlash2 also needs its
        // weights and feature bank, and keeps 4K checkpoint boundaries.
        // The ordinary per-allocation cap and reserve checks still apply.
        const bool with_draft = !cfg.dflash2_path.empty();
        const int  large      = with_draft ? kDraftPrefillRows : prefill_fast::MaxBlockRows;
        if (cfg.parallel == 1 && cfg.capacity >= large && cfg.prefill_block_rows >= large &&
            (!with_draft || !cfg.prefix_cache) && !cfg.kv_q8) {
            size_t available, total;
            hip_check(hipMemGetInfo(&available, &total), "Qwen4 long prefill memory");
            const size_t need = bind_workspace(large, true) + (size_t(with_draft ? 3 : 1) << 30);
            if ((!cfg.memory_cap_bytes ||
                 (need <= cfg.memory_cap_bytes && allocated_bytes <= cfg.memory_cap_bytes - need &&
                  (!with_draft || cfg.memory_cap_bytes - need - allocated_bytes >= cfg.memory_reserve_bytes))) &&
                need <= available && available - need >= cfg.memory_reserve_bytes) {
                prefill_ub = large;
            }
        }
        // Allocate shared workspaces
        const size_t ub         = static_cast<size_t>(prefill_ub);
        // Verification packs several rows per predictor, even with only two clients.
        const int    predictors = has_mtp_block ? std::min(cfg.parallel, cfg.speculative_slots) : 0;
        const bool   forecast =
            with_draft && cfg.parallel == 1 && !cfg.kv_q8 && cfg.mtp_min_prob == 0 && cfg.draft_vocab_limit == 65536;
        const int    block_rows = forecast ? std::max(8, cfg.max_batch_rows / 4 * 4) : with_draft ? 8 : 4;
        const size_t dec = std::max(block_rows, std::min(std::max(cfg.parallel, 4 * predictors), cfg.max_batch_rows));
        d_tokens   = alloc<int32_t>(ub);
        d_xn       = alloc<float>(dec * kHCDim);
        d_xn_q8    = alloc<int8_t>(dec * kHCDim);
        d_xn_d     = alloc<float>(dec * 256);
        d_lo_q8    = alloc<int8_t>(dec * kHCLowRank);
        d_lo_d     = alloc<float>(dec * 8);
        d_mixed    = alloc<float>(dec * kDim);
        d_mixed_q8 = alloc<int8_t>(dec * kDim);
        d_mixed_d  = alloc<float>(dec * 64);
        if (has_ple) {
            const size_t row_sz =
                (ple_table_type == GGML_TYPE_IQ4_NL) ? size_t(ple_head_dim / 32) * 18 : size_t(ple_head_dim) * 4;
            const size_t max_rows  = ub * size_t(ple_n_heads);
            const size_t pin_bytes = max_rows * row_sz;
            for (int b = 0; b < 2; ++b) {
                hip_check(hipHostMalloc(&ple_pinned[b], pin_bytes), "ple pinned alloc");
                hip_check(hipEventCreateWithFlags(&ple_uploaded[b], hipEventDisableTiming), "ple upload event");
            }
            hip_check(hipHostMalloc(&ple_host_row_ids, max_rows * sizeof(uint32_t)), "ple host row_ids");
            hip_check(hipHostMalloc(&ple_host_miss_keys, max_rows * sizeof(uint32_t)), "ple host miss_keys");
            hip_check(hipHostMalloc(&ple_host_miss_count, sizeof(uint32_t)), "ple host miss_count");

            // Always-on 80 MiB GPU-resident 8-way set-associative PLE cache
            // (131,072 x 8 = 1,048,576 slots: 8 MiB atomic tags + 72 MiB IQ4_NL payloads)
            // active at all context lengths and batch sizes (prefill and decode).
            ple_gpu_cache = (ple_table_type == GGML_TYPE_IQ4_NL && ple_head_dim == 128 && row_sz == kPleRowBytes);
            if (ple_gpu_cache) {
                d_ple_tags         = alloc<uint64_t>(kPleCacheSlots, true);
                d_ple_payload      = alloc<uint8_t>(size_t(kPleCacheSlots) * kPleRowBytes);
                d_ple_miss_payload = alloc<uint8_t>(max_rows * kPleRowBytes);
                d_ple_row_ids      = alloc<uint32_t>(max_rows);
                d_ple_slot_map     = alloc<uint32_t>(max_rows);
                d_ple_miss_keys    = alloc<uint32_t>(max_rows);
                d_ple_miss_slots   = alloc<uint32_t>(max_rows);
                d_ple_miss_count   = alloc<uint32_t>(1, true);
            }
        }
        d_attn_out    = alloc<float>(dec * 4096);
        d_attn_norm   = alloc<float>(dec * 4608);
        d_attn_base   = alloc<int>(dec);
        d_out4k_q8    = alloc<int8_t>(dec * 4096);
        d_out4k_d     = alloc<float>(dec * 128);
        d_out4k_sum   = alloc<float>(dec * 128);
        d_groups      = alloc<ExpertGroups>(1);
        d_router_done = alloc<uint32_t>(1, true);
        d_eg          = alloc<float>(dec * 8 * 512);
        d_eu          = alloc<float>(dec * 8 * 512);
        d_ea_q8       = alloc<int8_t>(dec * 8 * 512);
        d_ea_d        = alloc<float>(dec * 8 * 16);
        d_eo          = alloc<float>(dec * 8 * kDim);
        d_so          = alloc<float>(dec * kDim);
        d_sa_q8       = alloc<int8_t>(dec * 512);
        d_sa_d        = alloc<float>(dec * 16);
        d_sh_done     = alloc<int>(16, true);
        d_ctrl        = alloc<m4::Control>(1);
        d_ctrl1       = alloc<m4::Control>(1);
        d_ctrl4       = alloc<m4::Control>(1);
        d_ctrl_k      = alloc<m4::Control>(4);
        {
            m4::Control ck[4]{};
            for (int k = 0; k < 4; ++k) {
                ck[k].tokens = k + 1;
            }
            hip_check(hipMemcpy(d_ctrl1, &ck[0], sizeof(m4::Control), hipMemcpyHostToDevice), "init ctrl1");
            hip_check(hipMemcpy(d_ctrl4, &ck[3], sizeof(m4::Control), hipMemcpyHostToDevice), "init ctrl4");
            hip_check(hipMemcpy(d_ctrl_k, ck, sizeof(ck), hipMemcpyHostToDevice), "init ctrl_k");
        }
        d_union      = alloc<m4::ExpertUnion>(1);
        d_mtp_emb    = alloc<float>(kDim);
        d_mtp_eh_q8  = alloc<int8_t>((cfg.parallel >= 4 ? 4 : 1) * kHC * 4096);
        d_mtp_eh_d   = alloc<float>((cfg.parallel >= 4 ? 4 : 1) * kHC * 128);
        d_trunk_last = alloc<float>(std::max(dec, size_t(cfg.parallel)) * kHCDim);
        d_draft_pos  = alloc<int>(3 * kMaxARRows);
        d_logits     = alloc<float>(dec * vocab);
        if (has_mtp_block && cfg.parallel == 1 && head.type == 14 &&
            (cfg.draft_vocab_limit == 16384 || cfg.draft_vocab_limit == 32768) &&
            cfg.draft_vocab_limit >= (vocab + 31) / 32 + draft_history_rows() && cfg.draft_vocab_limit < vocab) {
            d_draft_ids = alloc<int32_t>((vocab + 31) / 32 + draft_history_rows());
        }
        // Build load-time compact split-scale Q4_0 MTP draft head (75.8 MB vs 110.1 MB Q6_K).
        // Target head `head` (417.18 MB Q6_K) remains 100% untouched for lossless target verification.
        if (has_mtp_block && head.type == 14 && head.cols == kDim && cfg.draft_vocab_limit > 0 &&
            cfg.draft_vocab_limit < vocab && !d_draft_ids) {
            const int    prefix_rows   = cfg.draft_vocab_limit;
            const int    special_start = (vocab == 248320 && prefix_rows == 65536) ? 248044 : vocab;
            const int    tail_rows     = vocab - special_start;
            const int    total_rows    = prefix_rows + tail_rows;
            const int    skip_rows     = tail_rows > 0 ? (special_start - prefix_rows) : 0;
            const size_t q4_bytes      = size_t(total_rows) * 1152;
            mtp_q4_head.data           = alloc_bytes(q4_bytes);
            mtp_q4_head.rows           = total_rows;
            mtp_q4_head.prefix_rows    = prefix_rows;
            mtp_q4_head.skip_rows      = skip_rows;
            memory.weights += q4_bytes;
            qwen4_prepare_mtp_q4_0_head_kernel<<<total_rows, 64, 0, stream>>>(
                static_cast<const unsigned char *>(head.data), static_cast<unsigned char *>(mtp_q4_head.data),
                total_rows, prefix_rows, skip_rows);
            hip_check(hipGetLastError(), "prepare mtp q4_0 head");
            hip_check(hipStreamSynchronize(stream), "prepare mtp q4_0 head sync");
        }
        const char * opt = std::getenv("GUNGNIR_EXPERIMENTAL_TARGET_SCREEN");
        const bool   compact = opt && !std::strcmp(opt, "compact");
        if (opt && (compact || !std::strcmp(opt, "1")) && mtp_q4_head.data && head.type == 14 && vocab == 248320 &&
            cfg.draft_vocab_limit == 65536 && cfg.dflash2_path.empty()) {
            screen.bank    = { alloc_bytes(size_t(vocab) * 1152), vocab, vocab, 0 };
            screen.radius  = alloc<float>(vocab);
            if (compact) {
                screen.list = alloc<int32_t>(vocab + 1);
            } else {
                screen.open = alloc<uint8_t>(vocab);
            }
            screen.scratch = alloc<float>(20);
            memory.weights += size_t(vocab) * (1152 + sizeof(float));
            qwen4_prepare_mtp_q4_0_head_kernel<true><<<vocab, 64, 0, stream>>>(
                static_cast<const unsigned char *>(head.data), static_cast<unsigned char *>(screen.bank.data), vocab,
                vocab, 0, screen.radius);
            hip_check(hipStreamSynchronize(stream), "prepare target screen");
        }
        const int amx_parts = std::max({ kHeadParts, mtp_q4_head.chunks(), screen.bank.chunks() });
        d_amx_val           = alloc<float>(dec * amx_parts);
        d_amx_idx           = alloc<int32_t>(dec * amx_parts);
        d_amx_sum           = alloc<float>(dec * amx_parts);
        d_draft_prob        = alloc<float>(dec);
        d_argmax            = alloc<int32_t>(dec);
        allocate_workspace(dec, predictors);
        if (!cfg.dflash2_path.empty()) {
            allocate_draft();
            const char * mode = std::getenv("GUNGNIR_ADAPTIVE_DFLASH2");
            adaptive_block = (!mode || !std::strcmp(mode, "1") || !std::strcmp(mode, "2")) && cfg.mtp_min_prob == 0 &&
                             cfg.draft_vocab_limit == 65536 && mtp_q4_head.data;
            assist_block          = adaptive_block && (!mode || !std::strcmp(mode, "2"));
            const char * compact  = std::getenv("GUNGNIR_COMPACT_DFLASH2");
            compact_block         = adaptive_block && (compact ? !std::strcmp(compact, "1") : assist_block);
            const char * relative = std::getenv("GUNGNIR_RELATIVE_DFLASH2");
            relative_block        = assist_block && (!relative || !std::strcmp(relative, "1"));
        }
        if (cfg.prefix_cache) {
            if (!slots[0].mtp_h || cfg.kv_q8 ||
                (cfg.parallel == 1 ? cfg.capacity <= 4096 : cfg.prefill_chunk != 256 || cfg.capacity <= 256)) {
                throw std::invalid_argument("prefix cache requires Qwen4 M4, FP16 KV and a non-final chunk");
            }
            const auto before = allocated_bytes;
            checkpoint.data =
                alloc<uint8_t>(transfer_prefix(cfg.parallel == 1 ? prefill_ub : std::min(4096, cfg.capacity), false));
            if (cfg.parallel == 1 && draft.bank) {
                checkpoint.logits = alloc<float>(vocab);
            }
            memory.histories += allocated_bytes - before;
        }
        // Install the exact greedy screen only after all required allocations.
        // Failure to fit this optional cache must leave dense dispatch intact.
        auto install_screen = [&](TargetScreen & screen, bool wide_screen) {
            const size_t bank_bytes = size_t(vocab) * (wide_screen ? kWideFilterStride : kFilterStride);
            // Count and T*T + T floats need 292 bytes at width eight.
            const size_t bytes =
                bank_bytes + size_t(vocab) * (sizeof(float) + sizeof(int32_t)) + (wide_screen ? 512 : 256);
            size_t       available, total;
            hip_check(hipMemGetInfo(&available, &total), "Qwen4 screen memory");
            if ((!cfg.memory_cap_bytes ||
                 (bytes <= cfg.memory_cap_bytes && allocated_bytes <= cfg.memory_cap_bytes - bytes)) &&
                bytes <= available && available - bytes >= cfg.memory_reserve_bytes) {
                unsigned char * data   = nullptr;
                auto            status = hipMalloc(&data, bytes);
                if (status == hipErrorOutOfMemory) {
                    (void) hipGetLastError();
                    return;
                }
                hip_check(status, "allocate Qwen4 screen");
                owned.push_back({ data, bytes });
                allocated_bytes += bytes;
                memory.weights += bank_bytes + size_t(vocab) * 4;
                screen.bank      = { data, vocab, vocab, 0 };
                screen.radius    = reinterpret_cast<float *>(data + bank_bytes);
                screen.list      = reinterpret_cast<int32_t *>(screen.radius + vocab);
                screen.scratch   = reinterpret_cast<float *>(screen.list + vocab + 1);
                screen.wide      = wide_screen;
                screen.three_bit = !wide_screen;
                if (wide_screen) {
                    qwen4_prepare_mtp_q4_0_head_kernel<true, true, true><<<vocab, 64, 0, stream>>>(
                        static_cast<const unsigned char *>(head.data), data, vocab, vocab, 0, screen.radius);
                } else {
                    qwen4_prepare_mtp_q4_0_head_kernel<true, true><<<vocab, 64, 0, stream>>>(
                        static_cast<const unsigned char *>(head.data), data, vocab, vocab, 0, screen.radius);
                }
                hip_check(hipStreamSynchronize(stream), "prepare Qwen4 screen");
            }
        };
        const bool wide_screen = predictors >= 2 && dec >= 8;
        if (!opt && (cfg.parallel == 1 || wide_screen) && mtp_q4_head.data && cfg.draft_vocab_limit == 65536 &&
            vocab == 248320 && (cfg.dflash2_path.empty() || adaptive_block)) {
            install_screen(screen, wide_screen);
            // DFlash2 uses the narrow bank for mask ranking and short passes.
            // Only a full eight-row greedy verification needs the second layout.
            if (draft.bank && screen.three_bit && dec >= 8) {
                install_screen(block_screen, true);
            }
        }
        // At 8192 and beyond generation uses MTP. Keep one more full
        // chunk boundary without displacing the first or either screen.
        if (checkpoint.logits && prefill_ub == 4096 && cfg.capacity > 8192) {
            const int    rows  = std::min(16384, (cfg.capacity - 1) / 4096 * 4096);
            const size_t bytes = transfer_prefix(rows, false, &extended) + size_t(vocab) * sizeof(float);
            size_t       available, total;
            hip_check(hipMemGetInfo(&available, &total), "extended checkpoint memory");
            if ((!cfg.memory_cap_bytes ||
                 (bytes <= cfg.memory_cap_bytes && allocated_bytes <= cfg.memory_cap_bytes - bytes)) &&
                bytes <= available && available - bytes >= cfg.memory_reserve_bytes) {
                auto status = hipMalloc(&extended.data, bytes);
                if (status == hipErrorOutOfMemory) {
                    (void) hipGetLastError();
                    extended.data = nullptr;
                } else {
                    hip_check(status, "extended checkpoint");
                    owned.push_back({ extended.data, bytes });
                    allocated_bytes += bytes;
                    memory.histories += bytes;
                    extended.logits = reinterpret_cast<float *>(extended.data + bytes) - vocab;
                }
            }
        }
        const char * adaptive = std::getenv("GUNGNIR_ADAPTIVE_DRAFT");
        if (adaptive && !std::strcmp(adaptive, "1") && cfg.parallel == 1 && cfg.mtp_min_prob == 0 &&
            cfg.dflash2_path.empty() && mtp_q4_head.data && cfg.draft_vocab_limit == 65536 && vocab == 248320) {
            prepare_draft_extension();
        }
    }

    // Optional, lower priority than the exact target screen. Keep partials
    // here too so opting in cannot enlarge any required allocations.
    void prepare_draft_extension() {
        CompactQ4Head extra{ nullptr, 248044 - 65536, 0, 65536 };
        const size_t  parts   = mtp_q4_head.chunks() + extra.chunks();
        const size_t  weights = size_t(extra.rows) * 1152;
        const size_t  bytes   = (weights + parts * (sizeof(float) + sizeof(int32_t)) + 255) & ~size_t(255);
        size_t        available, total;
        hip_check(hipMemGetInfo(&available, &total), "draft extension memory");
        if ((cfg.memory_cap_bytes &&
             (bytes > cfg.memory_cap_bytes || allocated_bytes > cfg.memory_cap_bytes - bytes)) ||
            bytes > available || available - bytes < cfg.memory_reserve_bytes) {
            return;
        }
        unsigned char * data   = nullptr;
        const auto      status = hipMalloc(&data, bytes);
        if (status == hipErrorOutOfMemory) {
            (void) hipGetLastError();
            return;
        }
        hip_check(status, "allocate draft extension");
        owned.push_back({ data, bytes });
        allocated_bytes += bytes;
        memory.weights += weights;
        extra.data       = data;
        draft_extension  = extra;
        extension_values = reinterpret_cast<float *>(data + weights);
        extension_ids    = reinterpret_cast<int32_t *>(extension_values + parts);
        qwen4_prepare_mtp_q4_0_head_kernel<<<extra.rows, 64, 0, stream>>>(static_cast<const unsigned char *>(head.data),
                                                                          data, extra.rows, 0, extra.skip_rows);
        hip_check(hipStreamSynchronize(stream), "prepare draft extension");
    }

    // The same layout pass measures and binds each shape. Copies of a cursor
    // fork at a stream dependency; only the largest branch needs storage.
    struct Cursor {
        uint8_t * base;
        size_t    offset = 0;

        template <class T> void take(T *& p, size_t count) {
            p = base ? reinterpret_cast<T *>(base + offset) : nullptr;
            offset += (count * sizeof(T) + 255) & ~size_t(255);
        }
    };

    uint8_t *  arena       = nullptr;
    size_t     decode_rows = 0;
    uint16_t * d_gdn_out   = nullptr;

    size_t bind_workspace(size_t rows, bool prefill) {
        Cursor common{ arena };
        common.take(d_res_hc, rows * kHCDim);
        common.take(d_inject, rows * kHC);
        if (has_ple) {
            // Only one representation survives the gather through layer 1.
            if (prefill) {
                common.take(d_ple_emb16, rows * kDim);
            } else {
                common.take(d_ple_emb, rows * kDim);
            }
        }
        auto ple = common;
        if (has_ple) {
            // F32 staging is dead before the first layer. Raw IQ4 uses
            // d_qkv_gate, beyond the full split projection below.
            if (prefill) {
                d_ple_emb = reinterpret_cast<float *>(arena ? arena + ple.offset : nullptr);
            }
            ple.take(d_ple_key, rows * kHCDim);
            ple.take(d_ple_val, rows * kDim);
            ple.take(d_ple_gated, rows * kHCDim);
            ple.take(d_ple_normed, rows * kHCDim);
        }
        common.take(d_mixed_bf16, rows * kDim);
        auto projection = common;
        projection.take(d_qkv_split, rows * kHCDim);
        auto gdn = projection;
        gdn.take(d_z_split, rows * 4096);
        auto scan = gdn;
        gdn.take(d_qkv_gate, rows * 12288);
        // After splitting, reuse the merged projection for both the
        // convolution workspace and the BF16 output of all spans.
        gdn_work_fl = prefill ? prefill_gdn_workspace_floats({}, int(rows)) : rows * 12288;
        scan.take(d_gdn_work, gdn_work_fl);
        if (prefill) {
            scan.take(d_gdn_out, rows * 4096);
            gdn.offset = std::max(gdn.offset, scan.offset);
        }
        gdn.take(d_ba, rows * 64);
        gdn.take(d_beta_s, rows * 32);
        gdn.take(d_alpha_s, rows * 32);
        if (!prefill) {
            gdn.take(d_gdn_out, rows * 4096);
        }

        auto         attn = projection;
        const size_t span = std::min(rows, size_t(kQSATopK));
        attn.take(d_attn_k, rows * 512);
        attn.take(d_attn_v, rows * 512);
        attn.take(d_idx_k, rows * kIdxDim);
        attn.take(d_idx_q, span * kIdxHeads * kIdxDim);
        if (prefill) {
            attn.take(d_out4k_bf16, rows * 4096);
        }
        // Dense flash and sparse QSA are mutually exclusive per span.
        auto dense   = attn;
        attn_work_fl = prefill ? span * 4608 : rows * 20 * 16 * 258;
        dense.take(d_attn_work, attn_work_fl);
        if (cfg.capacity >= kQSATopK + kQSARatio) {
            attn.take(d_attn_q, span * 4096);
            attn.take(d_qsa_sel, span * (kQSATopK + kQSARatio));
            attn.take(d_qsa_cnt, span);
            // Selection finishes before grouped union or split-KV pass 1.
            auto scores = attn;
            scores.take(d_qsa_scores, span * (cfg.capacity / kQSARatio));
            const size_t blocks = (size_t(cfg.capacity) + kQSARatio - 1) / kQSARatio;
            attn.take(d_sparse_work,
                      prefill ? std::min(attn_work_fl, ((span + 15) / 16) * (2 * blocks + 1)) : attn_work_fl);
            attn.offset = std::max(attn.offset, scores.offset);
        }

        // Block output is read while the next grouped norm is written.
        common.take(d_block_out, rows * kDim);
        auto hc = projection;
        hc.take(d_xn_bf16, rows * kHCDim);
        const size_t xn_end = hc.offset;
        hc.take(d_lo_inj, rows * kHCDownRows);
        hc.take(d_lo_bf16, rows * kHCLowRank);
        hc.take(d_hc_gate, rows * kHCDim);
        auto ffn = common;
        ffn.take(d_router, rows * 256);
        ffn.take(d_sh_router, rows);
        ffn.take(d_top_ids, rows * 8);
        ffn.take(d_top_w, rows * 8);
        ffn.take(d_ea_bf16, rows * 8 * 512);
        if (prefill) {
            ffn.take(d_pf_route, 1);
        }
        // Fused routed HC reads the expert rows while writing packed X.
        // The weights precede X; keep expert rows beyond its other end.
        if (prefill && rows >= kPackProjectionRows) {
            // Preserve block_out and inject across the FFN. Both extra
            // arrays fit between the routed activations and packed X.
            ffn.take(d_ffn_block, rows * kDim);
            ffn.take(d_ffn_inject, rows * kHC);
            assert(ffn.offset <= projection.offset);
            ffn.offset = std::max(ffn.offset, xn_end);
        }
        ffn.take(d_eo_bf16, rows * 8 * kDim);
        ffn.take(d_sg, rows * 512);
        ffn.take(d_su, rows * 512);
        ffn.take(d_sa_bf16, rows * 512);
        return std::max({ ple.offset, gdn.offset, dense.offset, attn.offset, hc.offset, ffn.offset });
    }

    float * d_sparse_work = nullptr;

    // Tiny prefill already runs the decode path. Larger prefill cannot
    // interleave with verification/restore; graph addresses never change.
    struct PrefillWorkspace {
        Impl & engine;

        explicit PrefillWorkspace(Impl & e) : engine(e) { e.bind_workspace(e.prefill_ub, true); }

        ~PrefillWorkspace() { engine.bind_workspace(engine.decode_rows, false); }
    };

    void allocate_workspace(size_t dec, int predictors) {
        decode_rows            = dec;
        const size_t pf_bytes  = bind_workspace(prefill_ub, true);
        const size_t dec_bytes = bind_workspace(dec, false);
        max_snaps              = predictors ? std::max(3, std::min(3 * predictors, 3 * cfg.max_batch_rows / 4)) : 0;
        if (!cfg.dflash2_path.empty()) {
            max_snaps = int(dec) - 1;
        }
        // Deferred GDN/PLE capture slices replace the old 63-755 MB FP32 snapshot pool:
        // ~10 MB at dec=4, ~40 MB at dec=16, fitting inside the prefill arena high-water mark.
        Cursor cap_measure{ nullptr, dec_bytes };
        if (max_snaps) {
            float *q = nullptr, *c = nullptr, *b = nullptr, *p = nullptr;
            cap_measure.take(q, size_t(kGdnLayers) * dec * 12288);
            cap_measure.take(c, size_t(kGdnLayers) * dec * 8192);
            cap_measure.take(b, size_t(kGdnLayers) * dec * 64);
            if (has_ple) {
                cap_measure.take(p, dec * kHCDim);
            }
        }
        arena = alloc<uint8_t>(std::max(pf_bytes, cap_measure.offset));
        bind_workspace(dec, false);
        if (!max_snaps) {
            return;
        }
        Cursor pool{ arena, dec_bytes };
        memory.snapshot_rows = max_snaps;
        pool.take(d_cap_qkv_gate, size_t(kGdnLayers) * dec * 12288);
        pool.take(d_cap_conv_out, size_t(kGdnLayers) * dec * 8192);
        pool.take(d_cap_ba, size_t(kGdnLayers) * dec * 64);
        if (has_ple) {
            pool.take(d_cap_ple_normed, dec * kHCDim);
        }
    }

    void allocate_draft() {
        if (vocab != 248320 || (head.type != 14 && head.type != 8 && head.type != repack::TypeMQ4)) {
            throw std::runtime_error("DFlash2 needs a 248320-row Qwen4 Q6_K, Q8_0 or MQ4 head");
        }
        auto & d           = draft;
        d.file             = load_qwen4_dflash2(cfg.dflash2_path);
        const size_t bytes = d.file.payload_span_bytes();
        size_t       available, total;
        hip_check(hipMemGetInfo(&available, &total), "DFlash2 memory");
        // Include the prefill feature bank, F16 ring, block scratch and logits.
        // The ring and logits use <18 MiB, encoder buffers <4 MiB and
        // remaining block and selector buffers <1 MiB.
        static_assert(Draft::encoder_rows * (10240 + 4 * (2 * 2048 + 2 * 256 + 320)) < (4 << 20));
        const size_t need   = bytes + size_t(prefill_ub) * 10240 * 4 + (size_t(24) << 20);
        const size_t budget = cfg.memory_cap_bytes ? std::min(cfg.memory_cap_bytes, total) : total;
        if (budget < cfg.memory_reserve_bytes || available < cfg.memory_reserve_bytes ||
            allocated_bytes + need > budget - cfg.memory_reserve_bytes || need > available - cfg.memory_reserve_bytes) {
            throw std::runtime_error("insufficient memory for DFlash2 plus reserve");
        }
        d.bank = alloc<uint8_t>(bytes);
        hip_check(hipMemcpy(d.bank, d.file.mapped_data() + d.file.tensor_data_offset(), bytes, hipMemcpyHostToDevice),
                  "upload DFlash2");
        d.file.release_shard0();
        memory.weights += bytes;
        d.features = alloc<float>(size_t(prefill_ub) * 10240);
        d.ring     = alloc<__half>(5 * 2048 * 512);
        memory.histories += 5 * 2048 * 512 * sizeof(__half);
        d.x        = alloc<float>(Draft::encoder_rows * 2048);
        d.norm     = alloc<float>(Draft::encoder_rows * 2048);
        d.conv     = alloc<float>(8 * 2048);
        d.dyn      = alloc<float>(8 * 512);
        d.q        = alloc<float>(8 * 2048);
        d.k        = alloc<float>(Draft::encoder_rows * 256);
        d.v        = alloc<float>(Draft::encoder_rows * 256);
        d.attn     = alloc<float>(8 * 2048);
        d.out      = alloc<float>(8 * 2048);
        d.gate     = alloc<float>(8 * 6144);
        d.up       = alloc<float>(8 * 6144);
        d.quant    = alloc<int8_t>(Draft::encoder_rows * 10240);
        d.scale    = alloc<float>(Draft::encoder_rows * 320);
        d.logits   = alloc<float>(8 * vocab);
        d.selector = alloc<float>(8 * 256);
        d.partial  = alloc<int>(7 * 128 * 16);
        d.ids      = alloc<int>(7 * 16);
        for (int l = 0; l < 5; ++l) {
            for (const char * suffix : { "gate.weight", "up.weight", "down.weight" }) {
                const auto & t = d.file.tensor("blk." + std::to_string(l) + ".ffn_" + suffix);
                if (t.dims[0] * t.dims[1] != 2048 * 6144) {
                    throw std::runtime_error("invalid draft FFN shape");
                }
                m4::pack_mask_ffn(d.bank + t.offset, int(t.dims[0]), d.logits, 8 * vocab * sizeof(float), stream);
            }
        }
        hip_check(hipStreamSynchronize(stream), "pack draft FFN");
    }

    void draft_quant(const float * x, int rows, int cols) {
        qwen4_quant_f32_kernel<<<rows * cols / 256, 256, 0, stream>>>(x, draft.quant, draft.scale, rows * cols / 32);
    }

    void draft_linear(const std::string & name, float * out, int rows) {
        project_dense(draft.matrix(name), draft.quant, draft.scale, out, rows);
    }

    void warm_draft(int pos, int count, int start = 0) {
        auto & d = draft;
        // Scaling a full integer dot changes draft rounding. Use it only
        // for complete batches during a full refresh of the KV ring.
        const bool full_ring = count - start >= 2048;
        for (int off = start; off < count;) {
            // Batch complete groups only. Keep the original projection
            // dispatch for partial tails and accepted decode positions.
            const int left = std::min(count - off, Draft::encoder_rows);
            const int n    = left < 16 ? left : left / 16 * 16;
            auto      encode = [&](const std::string & name, float * out) {
                if (full_ring && n == Draft::encoder_rows) {
                    m4::project_encoder(d.matrix(name), d.quant, d.scale, out, n, stream);
                } else {
                    draft_linear(name, out, n);
                }
            };
            draft_quant(d.features + off * 10240, n, 10240);
            encode("fc.weight", d.x);
            df2::norm<<<n, 256, 0, stream>>>(d.x, d.weight("enc.output_norm.weight"), d.norm);
            draft_quant(d.norm, n, 2048);
            for (int l = 0; l < 5; ++l) {
                const auto p = "blk." + std::to_string(l) + ".attn_";
                encode(p + "k.weight", d.k);
                encode(p + "v.weight", d.v);
                df2::rotate<<<n * 2, 32, 0, stream>>>(d.k, d.weight(p + "k_norm.weight"), 2, pos + off);
                df2::store<<<n, 256, 0, stream>>>(d.k, d.v, d.ring + l * 2048 * 512, pos + off);
            }
            off += n;
        }
        hip_check(hipGetLastError(), "DFlash2 warm");
    }

    void score_first_candidates(Qwen4Slot & seq) {
        // The anchor is already in d_tokens. The committed KV fill overwrites
        // this one provisional position. Keep the verified hidden row intact.
        hip_check(hipMemcpyAsync(d_attn_base, &seq.mtp_pos, sizeof(int), hipMemcpyHostToDevice, stream), "assist pos");
        if (!assist_exec) {
            hipGraph_t graph = nullptr;
            hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "assist begin");
            emit_mtp_hidden(seq, 0, 0, nullptr);
            // Reuse the dead mask buffer beyond the seven confidence outputs.
            qwen4_q6k_gemv_kernel<1, true, false, true>
                <<<4, 128, 0, stream>>>(head, d_mixed_q8, d_mixed_d, draft.norm + 16, draft.ids);
            hip_check(hipStreamEndCapture(stream, &graph), "assist end");
            hip_check(hipGraphInstantiate(&assist_exec, graph, nullptr, nullptr, 0), "assist instantiate");
            (void) hipGraphDestroy(graph);
        }
        hip_check(hipGraphLaunch(assist_exec, stream), "assist launch");
    }

    int propose(int pos, int * batch, int limit, bool adaptive, int covered, float (&confidence)[7]) {
        auto & d = draft;
        std::fill(batch + 1, batch + 8, 248077);
        hip_check(hipMemcpyAsync(d_tokens, batch, 8 * sizeof(int), hipMemcpyHostToDevice, stream), "DFlash2 anchor");
        embed_init_kernel<false><<<dim3(8, 8), 256, 0, stream>>>(embedding, d_tokens, d.x, 8);
        for (int l = 0; l < 5; ++l) {
            const auto p = "blk." + std::to_string(l) + ".";
            for (bool ffn : { false, true }) {
                const auto b = p + (ffn ? "ffn_" : "attn_");
                df2::norm<<<8, 256, 0, stream>>>(d.x, d.weight(b + "norm.weight"), d.norm);
                draft_quant(d.norm, 8, 2048);
                draft_linear(b + "conv_proj.weight", d.dyn, 8);
                df2::conv<false><<<64, 256, 0, stream>>>(d.norm, d.dyn, d.weight(b + "conv_base"), d.conv);
                draft_quant(d.conv, 8, 2048);
                if (ffn) {
                    m4::project_mask_ffn(d.matrix(b + "gate.weight"), d.quant, d.scale, d.gate, stream);
                    m4::project_mask_ffn(d.matrix(b + "up.weight"), d.quant, d.scale, d.up, stream);
                    qwen4_silu_mul_quant_kernel<<<192, 256, 0, stream>>>(d.gate, d.up, d.quant, d.scale, 8 * 192);
                    m4::project_mask_ffn(d.matrix(b + "down.weight"), d.quant, d.scale, d.out, stream);
                } else {
                    draft_linear(b + "q.weight", d.q, 8);
                    draft_linear(b + "k.weight", d.k, 8);
                    draft_linear(b + "v.weight", d.v, 8);
                    df2::rotate<<<128, 32, 0, stream>>>(d.q, d.weight(b + "q_norm.weight"), 16, pos);
                    df2::rotate<<<16, 32, 0, stream>>>(d.k, d.weight(b + "k_norm.weight"), 2, pos);
                    df2::attention<<<128, 256, 0, stream>>>(d.q, d.k, d.v, d.ring + l * 2048 * 512, d.attn, pos);
                    draft_quant(d.attn, 8, 2048);
                    draft_linear(b + "output.weight", d.out, 8);
                }
                df2::conv<true><<<64, 256, 0, stream>>>(d.out, d.dyn, d.weight(b + "conv_base"), d.x);
            }
        }
        df2::norm<<<7, 256, 0, stream>>>(d.x + 2048, d.weight("output_norm.weight"), d.norm);
        draft_quant(d.norm, 7, 2048);
        draft_linear("selector_hidden.weight", d.selector, 7);
        // The solo screen bank is optional. Use it only for proposals;
        // the target's exact screen and dense export paths are unchanged.
        const bool compact = adaptive && compact_block && screen.three_bit && screen.bank.data && vocab == 248320;
        const int  prefix  = compact ? covered : 0;
        const int  tail    = prefix ? kBlockTail : 0;
        if (compact) {
            filter_scores<7><<<(vocab - tail + prefix + 31) / 32, 128, 0, stream>>>(
                static_cast<const unsigned char *>(screen.bank.data), d.quant, d.scale, d.logits, vocab, prefix, tail);
        } else {
            project_dense(head, d.quant, d.scale, d.logits, 7);
        }
        df2::top16<false><<<dim3(128, 7), 256, 0, stream>>>(d.logits, vocab, d.partial, d.ids, prefix, tail);
        if (compact) {
            // Reuse the dead FFN gate and the eighth logit row. Q6_K
            // evaluates every gathered row against all seven masks.
            static_assert(df2::kGatherRows * sizeof(int) <= 8 * 6144 * sizeof(float));
            static_assert(7 * df2::kGatherRows <= 248320 && df2::kGatherRows % 256 == 0);
            auto *  rows      = reinterpret_cast<int *>(d.gate);
            float * scores    = d.logits + 7 * vocab;
            Matrix  shortlist = head;
            shortlist.rows    = df2::kGatherRows;
            df2::gather_ids<<<df2::kGatherRows / 256, 256, 0, stream>>>(d.partial, rows, vocab);
            qwen4_q6k_wmma_kernel<false, true>
                <<<df2::kGatherRows / 32, 64, 0, stream>>>(shortlist, d.quant, d.scale, scores, 7, rows);
            df2::restore_scores<<<df2::kGatherRows / 256, 256, 0, stream>>>(d.partial, scores, d.logits, vocab);
        }
        df2::top16<true><<<dim3(1, 7), 256, 0, stream>>>(d.logits, vocab, d.partial, d.ids);
        const bool assist = adaptive && assist_block && pos <= kQSATopK + kQSARatio - 1;
        if (assist) {
            score_first_candidates(slots[0]);
        }
        df2::select<<<1, 256, 0, stream>>>(
            d.logits, d.ids, d.selector, static_cast<const int8_t *>(d.matrix("selector_predecessor.weight").data),
            static_cast<const int8_t *>(d.matrix("selector_successor.weight").data), d_tokens, vocab,
            adaptive ? d.norm : nullptr, assist ? d.norm + 16 : nullptr);
        hip_check(hipGetLastError(), "DFlash2 propose");
        hip_check(hipMemcpyAsync(batch + 1, d_tokens + 1, 7 * sizeof(int), hipMemcpyDeviceToHost, stream),
                  "DFlash2 ids");
        if (adaptive) {
            // The selector no longer needs the normalized mask rows.
            hip_check(hipMemcpyAsync(confidence, d.norm, sizeof(confidence), hipMemcpyDeviceToHost, stream),
                      "DFlash2 confidence");
        }
        hip_check(hipStreamSynchronize(stream), "DFlash2 sync");
        return adaptive ? block_prefix(confidence, limit) : limit;
    }

    ~Impl() {
        if (assist_exec) {
            (void) hipGraphExecDestroy(assist_exec);
        }
        for (auto & g : tile_graphs) {
            if (g.prefix) {
                (void) hipGraphExecDestroy(g.prefix);
            }
            if (g.exec) {
                (void) hipGraphExecDestroy(g.exec);
            }
        }
        for (auto & g : draft_graphs) {
            if (g.exec) {
                (void) hipGraphExecDestroy(g.exec);
            }
        }
        for (int i = 0; i < kMaxARRows; ++i) {
            if (graph_exec[i]) {
                (void) hipGraphExecDestroy(graph_exec[i]);
                graph_exec[i] = nullptr;
            }
            if (qsa_graph_exec[i]) {
                (void) hipGraphExecDestroy(qsa_graph_exec[i]);
                qsa_graph_exec[i] = nullptr;
            }
            if (spec_graph_exec[i]) {
                (void) hipGraphExecDestroy(spec_graph_exec[i]);
                spec_graph_exec[i] = nullptr;
            }
            if (spec_prefix[i]) {
                (void) hipGraphExecDestroy(spec_prefix[i]);
                spec_prefix[i] = nullptr;
            }
            if (spec_qsa_graph_exec[i]) {
                (void) hipGraphExecDestroy(spec_qsa_graph_exec[i]);
                spec_qsa_graph_exec[i] = nullptr;
            }
        }
        for (auto & seq : slots) {
            for (auto & g : seq.draft_chain) {
                if (g) {
                    (void) hipGraphExecDestroy(g);
                }
            }
            for (auto & g : seq.draft_chain_qsa) {
                if (g) {
                    (void) hipGraphExecDestroy(g);
                }
            }
            for (auto & g : seq.draft_step) {
                if (g) {
                    (void) hipGraphExecDestroy(g);
                }
            }
            for (auto & g : seq.draft_step_qsa) {
                if (g) {
                    (void) hipGraphExecDestroy(g);
                }
            }
            if (seq.kv_fill_graph) {
                (void) hipGraphExecDestroy(seq.kv_fill_graph);
            }
        }
        if (stream) {
            (void) hipStreamSynchronize(stream);
            (void) hipStreamDestroy(stream);
        }
        if (index_stream) {
            (void) hipStreamDestroy(index_stream);
        }
        if (index_ready) {
            (void) hipEventDestroy(index_ready);
        }
        if (seed_ready) {
            (void) hipEventDestroy(seed_ready);
        }
        if (host_seed) {
            (void) hipHostFree(host_seed);
        }
        if (index_done) {
            (void) hipEventDestroy(index_done);
        }
        for (int b = 0; b < 2; ++b) {
            if (ple_uploaded[b]) {
                (void) hipEventDestroy(ple_uploaded[b]);
            }
            if (ple_pinned[b]) {
                (void) hipHostFree(ple_pinned[b]);
            }
        }
        if (ple_host_row_ids) {
            (void) hipHostFree(ple_host_row_ids);
        }
        if (ple_host_miss_keys) {
            (void) hipHostFree(ple_host_miss_keys);
        }
        if (ple_host_miss_count) {
            (void) hipHostFree(ple_host_miss_count);
        }
        for (auto & [p, _] : owned) {
            if (p) {
                (void) hipFree(p);
            }
        }
    }

    void reset(int slot = 0) {
        auto & seq    = slots.at(slot);
        auto & states = seq.states;
        seq.token_history.clear();
        seq.prompt_size           = 0;
        seq.mtp_token             = -1;
        seq.mtp_pos               = 0;
        seq.mtp_state.pooled_blks = 0;
        seq.ring_dirty            = false;
        hip_check(
            hipMemsetAsync(seq.conv_hist_bank, 0, size_t(kGdnLayers) * kConvHistLayerFloats * sizeof(float), stream),
            "reset conv");
        hip_check(
            hipMemsetAsync(seq.gdn_state_bank, 0, size_t(kGdnLayers) * kGdnStateLayerFloats * sizeof(float), stream),
            "reset gdn");
        hip_check(hipMemsetAsync(seq.ring_cnt_bank, 0, size_t(kGdnLayers) * 32 * sizeof(int), stream), "reset ring");
        for (int i = 0; i < n_layers; ++i) {
            if (states[i].is_attn) {
                states[i].pooled_blks = 0;
            }
        }
        if (has_ple) {
            hip_check(hipMemsetAsync(seq.ple_conv_hist, 0, size_t(9) * kHCDim * sizeof(float), stream), "reset ple");
        }
        hip_check(hipStreamSynchronize(stream), "reset sync");
    }

    // Flush any deferred ring entries into gdn_state before prefill_gdn_ordered reads gdn_state directly.
    void flush_gdn_ring(Qwen4Slot & seq) {
        if (!seq.ring_dirty) {
            return;
        }
        qwen4_gdn_ring_flush_kernel<<<dim3(32, kGdnLayers), 512, 0, stream>>>(
            seq.gdn_state_bank, seq.ring_k_bank, seq.ring_v_bank, seq.ring_gb_bank, seq.ring_cnt_bank);
        hip_check(hipGetLastError(), "flush gdn ring");
        seq.ring_dirty = false;
    }

    // Commit accepted speculative prefixes across all 30 GDN layers + PLE in one fused launch.
    void commit_spec_state(const SpecSpan * spans, const int * committed, int count) {
        GdnCommitParams p{};
        p.n_gdn_layers = kGdnLayers;
        p.cap_rows     = int(decode_rows);
        for (int i = 0; i < count; ++i) {
            if (committed[i] <= 0) {
                continue;
            }
            auto &    seq   = *spans[i].seq;
            const int s     = p.n_spans++;
            p.gdn_state[s]  = seq.gdn_state_bank;
            p.conv_hist[s]  = seq.conv_hist_bank;
            p.ring_k[s]     = seq.ring_k_bank;
            p.ring_v[s]     = seq.ring_v_bank;
            p.ring_gb[s]    = seq.ring_gb_bank;
            p.ring_cnt[s]   = seq.ring_cnt_bank;
            p.ple_hist[s]   = has_ple ? seq.ple_conv_hist : nullptr;
            p.row_offset[s] = spans[i].row_offset;
            p.committed[s]  = committed[i];
            seq.ring_dirty  = true;
        }
        if (p.n_spans <= 0) {
            return;
        }
        const int blocks_y = p.n_spans * kGdnLayers + (has_ple ? p.n_spans : 0);
        qwen4_gdn_commit_fused_kernel<<<dim3(4, blocks_y), 256, 0, stream>>>(
            p, d_cap_qkv_gate, d_cap_conv_out, d_cap_ba, d_all_dt_bias, d_all_decay_a, d_cap_ple_normed);
        hip_check(hipGetLastError(), "commit spec state");
    }

    void commit_spec_state(Qwen4Slot & seq, int row_offset, int committed) {
        SpecSpan sp{ &seq, row_offset, committed, 0 };
        commit_spec_state(&sp, &committed, 1);
    }

    uint8_t * acquire_ple_bank() {
        // Several prefill chunks can be queued before the final logits sync.
        // Wait only for the previous DMA from this bank, not its consumers.
        hip_check(hipEventSynchronize(ple_uploaded[ple_pinned_bank]), "ple bank reuse");
        return ple_pinned[ple_pinned_bank];
    }

    void upload_ple_bank(void * dst, size_t bytes) {
        hip_check(hipMemcpyAsync(dst, ple_pinned[ple_pinned_bank], bytes, hipMemcpyHostToDevice, stream), "ple h2d");
        hip_check(hipEventRecord(ple_uploaded[ple_pinned_bank], stream), "ple bank uploaded");
        ple_pinned_bank ^= 1;
    }

    void fill_ple_row_ids_single(int base_pos, int n_tokens, int slot, const DecodeTile * tile) {
        const int n_heads = ple_n_heads;  // 16
        for (int i = 0; i < n_tokens; ++i) {
            const auto & token_history = (tile ? *tile->sequences[i] : slots[slot]).token_history;
            const int    pos           = tile ? tile->positions[i] : base_pos + i;
            int64_t      ctx[kPleMaxNgram];
            ctx[0]   = token_history[pos];
            bool cut = false;
            for (int s = 1; s < ple_ngram_size; ++s) {
                const int64_t prev = (pos - s >= 0) ? token_history[pos - s] : -1;
                cut                = cut || prev < 0 || prev == ple_eos_id;
                ctx[s]             = cut ? ple_eos_id : prev;
            }
            for (int n = 2; n <= ple_ngram_size; ++n) {
                uint64_t mixed = uint64_t(ctx[0]) * ple_multipliers[0];
                for (int j = 1; j < n; ++j) {
                    mixed ^= uint64_t(ctx[j]) * ple_multipliers[j];
                }
                const int base_h = (n - 2) * ple_heads_per;
                for (int g = 0; g < ple_heads_per; ++g) {
                    const int h = base_h + g;
                    ple_host_row_ids[size_t(i) * n_heads + h] =
                        static_cast<uint32_t>(mixed % ple_head_vocabs[h] + ple_head_offsets[h]);
                }
            }
        }
    }

    void fill_ple_row_ids_multi(const PrefillSpan * spans, const int * offsets, int n_spans) {
        const int n_heads = ple_n_heads;
        for (int k = 0; k < n_spans; ++k) {
            const auto & sp            = spans[k];
            const auto & token_history = slots[sp.slot].token_history;
            const int    off           = offsets[k];
            for (int i = 0; i < sp.count; ++i) {
                const int pos = sp.position + i;
                int64_t   ctx[kPleMaxNgram];
                ctx[0]   = token_history[pos];
                bool cut = false;
                for (int s = 1; s < ple_ngram_size; ++s) {
                    const int64_t prev = (pos - s >= 0) ? token_history[pos - s] : -1;
                    cut                = cut || prev < 0 || prev == ple_eos_id;
                    ctx[s]             = cut ? ple_eos_id : prev;
                }
                for (int n = 2; n <= ple_ngram_size; ++n) {
                    uint64_t mixed = uint64_t(ctx[0]) * ple_multipliers[0];
                    for (int j = 1; j < n; ++j) {
                        mixed ^= uint64_t(ctx[j]) * ple_multipliers[j];
                    }
                    const int base_h = (n - 2) * ple_heads_per;
                    for (int g = 0; g < ple_heads_per; ++g) {
                        const int h = base_h + g;
                        ple_host_row_ids[size_t(off + i) * n_heads + h] =
                            static_cast<uint32_t>(mixed % ple_head_vocabs[h] + ple_head_offsets[h]);
                    }
                }
            }
        }
    }

    void pread_ple_rows(uint8_t * dst, const uint32_t * keys, size_t count, size_t row_sz) {
        if (count == 0) {
            return;
        }
        if (ple_fd < 0) {
            throw std::runtime_error("missing PLE file descriptor");
        }
        ple_reader.read(ple_fd, ple_file_offset, dst, keys, count, row_sz);
    }

    PlePending begin_ple_plan(size_t n_rows, bool write_f32, bool also_bf16) {
        PlePending p{};
        p.n_rows    = n_rows;
        p.write_f32 = write_f32;
        p.also_bf16 = also_bf16;
        p.row_sz    = (ple_table_type == GGML_TYPE_IQ4_NL) ? size_t(ple_head_dim / 32) * 18 : size_t(ple_head_dim) * 4;
        if (!has_ple || !ple_gpu_cache || n_rows == 0) {
            return p;
        }
        if (ple_epoch == 0xFFFFFFFFu) {
            hip_check(hipMemsetAsync(d_ple_tags, 0, size_t(kPleCacheSlots) * sizeof(uint64_t), stream),
                      "reset ple tags");
            ple_epoch = 0;
        }
        const uint32_t ep = ++ple_epoch;
        if (ple_miss_count_dirty) {
            hip_check(hipMemsetAsync(d_ple_miss_count, 0, sizeof(uint32_t), stream), "zero ple miss count");
        }
        ple_miss_count_dirty = true;
        hip_check(
            hipMemcpyAsync(d_ple_row_ids, ple_host_row_ids, n_rows * sizeof(uint32_t), hipMemcpyHostToDevice, stream),
            "ple row_ids h2d");
        const int blocks = int((n_rows + 255) / 256);
        ple_cache_plan_kernel<<<blocks, 256, 0, stream>>>(d_ple_row_ids, d_ple_tags, d_ple_slot_map, d_ple_miss_keys,
                                                          d_ple_miss_slots, d_ple_miss_count, uint32_t(n_rows), ep);
        hip_check(hipGetLastError(), "ple_cache_plan");
        hip_check(
            hipMemcpyAsync(ple_host_miss_count, d_ple_miss_count, sizeof(uint32_t), hipMemcpyDeviceToHost, stream),
            "ple miss_count d2h");
        // For decode-sized batches (<= 256 rows), copy miss_keys in the same
        // round-trip so cold decode rows pay only one stream sync.
        const bool eager_keys = (n_rows <= 256);
        if (eager_keys) {
            hip_check(hipMemcpyAsync(ple_host_miss_keys, d_ple_miss_keys, n_rows * sizeof(uint32_t),
                                     hipMemcpyDeviceToHost, stream),
                      "ple miss_keys eager d2h");
        }
        hip_check(hipStreamSynchronize(stream), "ple plan sync");
        const uint32_t mc = *ple_host_miss_count;
        if (mc == 0) {
            ple_miss_count_dirty = false;
        } else if (!eager_keys) {
            hip_check(hipMemcpyAsync(ple_host_miss_keys, d_ple_miss_keys, size_t(mc) * sizeof(uint32_t),
                                     hipMemcpyDeviceToHost, stream),
                      "ple miss_keys d2h");
            hip_check(hipStreamSynchronize(stream), "ple miss_keys sync");
        }
        p.miss_count = mc;
        p.epoch      = ep;
        p.active     = true;
        return p;
    }

    void fetch_ple_misses(const PlePending & p) {
        if (!p.active || p.miss_count == 0) {
            return;
        }
        uint8_t * pin = acquire_ple_bank();
        pread_ple_rows(pin, ple_host_miss_keys, p.miss_count, kPleRowBytes);
    }

    void finish_ple_upload(const PlePending & p) {
        if (!p.active) {
            return;
        }
        if (p.miss_count > 0) {
            upload_ple_bank(d_ple_miss_payload, size_t(p.miss_count) * kPleRowBytes);
            const int blocks = int((p.miss_count + 3u) / 4u);
            ple_cache_publish_kernel<<<blocks, 128, 0, stream>>>(d_ple_miss_payload, d_ple_miss_keys, d_ple_miss_slots,
                                                                 d_ple_tags, d_ple_payload, p.miss_count, p.epoch);
            hip_check(hipGetLastError(), "ple_cache_publish");
        }
        ple_cache_dequant_kernel<<<int(p.n_rows), 32, 0, stream>>>(
            d_ple_slot_map, d_ple_payload, d_ple_miss_payload, p.write_f32 ? d_ple_emb : nullptr,
            p.also_bf16 ? d_ple_emb16 : nullptr, ple_head_dim, int(p.n_rows));
        hip_check(hipGetLastError(), "ple finish");
    }

    // Fallback for non-IQ4_NL or non-128-dim PLE tables (still uses pread, zero mmap).
    void gather_ple_fallback(size_t n_rows, bool write_f32, bool also_bf16) {
        if (!has_ple || n_rows == 0) {
            return;
        }
        const size_t row_sz =
            (ple_table_type == GGML_TYPE_IQ4_NL) ? size_t(ple_head_dim / 32) * 18 : size_t(ple_head_dim) * 4;
        uint8_t * pin = acquire_ple_bank();
        pread_ple_rows(pin, ple_host_row_ids, n_rows, row_sz);
        if (ple_table_type == GGML_TYPE_IQ4_NL) {
            auto * d_raw = reinterpret_cast<uint8_t *>(d_qkv_gate);
            upload_ple_bank(d_raw, n_rows * row_sz);
            qwen4_ple_dequant_iq4nl_kernel<<<int(n_rows), 32, 0, stream>>>(
                d_raw, write_f32 ? d_ple_emb : d_ple_emb, also_bf16 ? d_ple_emb16 : nullptr, ple_head_dim, int(n_rows));
        } else {
            upload_ple_bank(d_ple_emb, n_rows * row_sz);
            if (also_bf16) {
                const int count4 = int((n_rows * size_t(ple_head_dim)) / 4);
                prefill_fast::f32_to_bf16_vec_kernel<<<(count4 + 255) / 256, 256, 0, stream>>>(d_ple_emb, d_ple_emb16,
                                                                                               count4);
            }
        }
    }

    // PLE lookup + deduplicated pread + 80 MiB GPU cache publish + dequant for decode.
    void gather_ple_upload(int base_pos, int n_tokens, bool also_bf16, int slot, const DecodeTile * tile = nullptr) {
        if (!has_ple) {
            return;
        }
        const size_t n_rows = size_t(n_tokens) * size_t(ple_n_heads);
        fill_ple_row_ids_single(base_pos, n_tokens, slot, tile);
        if (ple_gpu_cache) {
            const PlePending ple = begin_ple_plan(n_rows, /*write_f32=*/true, also_bf16);
            fetch_ple_misses(ple);
            finish_ple_upload(ple);
        } else {
            gather_ple_fallback(n_rows, /*write_f32=*/true, also_bf16);
        }
    }

    // Run PLE block on blk.1 (modifies d_res_hc [n_tokens, 8192] in place).
    void run_ple(const Qwen4LayerWeights & lw,
                 int                       n_tokens,
                 bool                      is_prefill,
                 bool                      update_hist,
                 int                       slot,
                 const DecodeTile *        tile         = nullptr,
                 bool                      deferred_gdn = false) {
        if (!lw.has_ple) {
            return;
        }
        if (is_prefill) {
            dispatch_dense_bf16(lw.ple_key, d_ple_emb16, d_ple_key, nullptr, n_tokens, 0, stream);
            dispatch_dense_bf16(lw.ple_value, d_ple_emb16, d_ple_val, nullptr, n_tokens, 0, stream);
        } else {
            project_bf16(lw.ple_key, d_ple_emb, d_ple_key, n_tokens);
            project_bf16(lw.ple_value, d_ple_emb, d_ple_val, n_tokens);
        }
        float * normed_buf = (deferred_gdn && d_cap_ple_normed) ? d_cap_ple_normed : d_ple_normed;
        ple_gate_norm_kernel<<<dim3(kHC, n_tokens), 256, 0, stream>>>(d_ple_key, d_ple_val, d_res_hc, lw.ple_norm_key,
                                                                      lw.ple_norm_query, lw.ple_norm_conv, d_ple_gated,
                                                                      normed_buf, n_tokens, rms_eps);
        const bool upd = update_hist && !deferred_gdn;
        if (tile && tile->spec_spans) {
            for (int s = 0; s < tile->n_spec_spans; ++s) {
                const auto & sp  = tile->spec_spans[s];
                const int    off = sp.row_offset * kHCDim;
                ple_dilated_conv_add_kernel<<<kHCDim / 256, 256, 0, stream>>>(normed_buf + off, d_ple_gated + off,
                                                                              lw.ple_conv1d, sp.seq->ple_conv_hist,
                                                                              nullptr, d_res_hc + off, sp.rows, upd);
            }
        } else {
            for (int r = 0; r < (tile ? n_tokens : 1); ++r) {
                auto &    seq = tile ? *tile->sequences[r] : slots[slot];
                const int off = r * kHCDim;
                ple_dilated_conv_add_kernel<<<kHCDim / 256, 256, 0, stream>>>(normed_buf + off, d_ple_gated + off,
                                                                              lw.ple_conv1d, seq.ple_conv_hist, nullptr,
                                                                              d_res_hc + off, tile ? 1 : n_tokens, upd);
            }
        }
        hip_check(hipGetLastError(), "run_ple");
    }

    void project_bf16(Matrix w, const float * x, float * out, int rows) {
        dispatch_bf16_projection(w, x, out, rows, stream);
    }

    // Full tiles share a constant control. d_ctrl holds the final tile's count.
    const m4::Control * tile_control(int rows) const { return rows == 4 ? d_ctrl4 : d_ctrl; }

    // The M4 T=4 MQ4 specialization groups adjacent bytes before scaling, whereas
    // T=1..3 pair the two nibble planes. Preserve the latter reduction tree across
    // tile sizes and solo verification: a rounding change can alter the next Q8
    // quantization and expert selection, including in single-request MTP.
    void project_dense(Matrix w, const int8_t * q, const float * scale, float * out, int rows) {
        if (w.type == 14 && rows > 4) {
            dispatch_q6k_wmma(w, q, scale, out, rows, stream);
            return;
        }
        if (w.type == 14 && rows >= 1 && rows <= 4) {
            const int blocks = (w.rows + 3) / 4;
            if (rows == 1) {
                qwen4_q6k_gemv_kernel<1><<<blocks, 128, 0, stream>>>(w, q, scale, out);
            } else if (rows == 2) {
                qwen4_q6k_gemv_kernel<2><<<blocks, 128, 0, stream>>>(w, q, scale, out);
            } else if (rows == 3) {
                qwen4_q6k_gemv_kernel<3><<<blocks, 128, 0, stream>>>(w, q, scale, out);
            } else {
                qwen4_q6k_gemv_kernel<4><<<blocks, 128, 0, stream>>>(w, q, scale, out);
            }
            return;
        }
        if (w.type == 8 && rows >= 1 && rows <= 4) {
            const int blocks = (w.rows + 3) / 4;
            if (rows == 1) {
                qwen4_q8_gemv_kernel<1><<<blocks, 128, 0, stream>>>(w, q, scale, out);
            } else if (rows == 2) {
                qwen4_q8_gemv_kernel<2><<<blocks, 128, 0, stream>>>(w, q, scale, out);
            } else if (rows == 3) {
                qwen4_q8_gemv_kernel<3><<<blocks, 128, 0, stream>>>(w, q, scale, out);
            } else {
                qwen4_q8_gemv_kernel<4><<<blocks, 128, 0, stream>>>(w, q, scale, out);
            }
            return;
        }
        if ((rows > 4 && (w.type == 8 || w.type == repack::TypeRQ8)) || (rows >= 4 && w.type == repack::TypeMQ4)) {
            m4::project_wide(w, q, scale, out, rows, stream);
            return;
        }
        // Native K-quants (including the unrepacked Q6_K head) have no wide kernel.
        for (int r = 0; r < rows; r += 4) {
            const int n = std::min(4, rows - r);
            if (w.type == 14) {
                const int    blocks = (w.rows + 3) / 4;
                const auto * qr     = q + size_t(r) * w.cols;
                const auto * sr     = scale + size_t(r) * (w.cols / 32);
                auto *       yr     = out + size_t(r) * w.rows;
                if (n == 1) {
                    qwen4_q6k_gemv_kernel<1><<<blocks, 128, 0, stream>>>(w, qr, sr, yr);
                } else if (n == 2) {
                    qwen4_q6k_gemv_kernel<2><<<blocks, 128, 0, stream>>>(w, qr, sr, yr);
                } else if (n == 3) {
                    qwen4_q6k_gemv_kernel<3><<<blocks, 128, 0, stream>>>(w, qr, sr, yr);
                } else {
                    qwen4_q6k_gemv_kernel<4><<<blocks, 128, 0, stream>>>(w, qr, sr, yr);
                }
            } else {
                m4::project(w, q + r * w.cols, scale + r * w.cols / 32, out + r * w.rows, tile_control(n), nullptr,
                            false, nullptr, stream);
            }
        }
    }

    void ensure_qsa_pooled(Qwen4LayerState & st, const Qwen4LayerWeights & lw, int base_pos) {
        const int target_blks = base_pos / kQSARatio;
        if (target_blks > st.pooled_blks) {
            const int n_new = target_blks - st.pooled_blks;
            qsa_pool_norm_rope_kernel<<<n_new, kIdxDim, 0, stream>>>(st.idx_k_cache, lw.idx_k_norm, st.idx_k_blk,
                                                                     st.pooled_blks, n_new, freq_base, rms_eps);
            st.pooled_blks = target_blks;
        }
    }

    void project_block_output(Matrix w, int rows) {
        if (w.type != 8 || w.cols != 4096 || w.rows != kDim || rows < 1 || rows > 4) {
            return project_dense(w, d_out4k_q8, d_out4k_d, d_block_out, rows);
        }
        const auto * weights = static_cast<const uint8_t *>(w.data);
        if (rows == 1) {
            qwen4_output_q8_kernel<1><<<kDim, 32, 0, stream>>>(weights, d_out4k_q8, d_out4k_d, d_block_out);
        } else if (rows == 2) {
            qwen4_output_q8_kernel<2><<<kDim, 32, 0, stream>>>(weights, d_out4k_q8, d_out4k_d, d_block_out);
        } else if (rows == 3) {
            qwen4_output_q8_kernel<3><<<kDim, 32, 0, stream>>>(weights, d_out4k_q8, d_out4k_d, d_block_out);
        } else {
            qwen4_output_q8_kernel<4><<<kDim, 32, 0, stream>>>(weights, d_out4k_q8, d_out4k_d, d_block_out);
        }
    }

    // Run Full Attention + QSA Sparse Indexer for a layer (shared between prefill and decode!).
    void run_attention(const Qwen4LayerWeights & lw,
                       Qwen4LayerState &         st,
                       int                       base_pos,
                       int                       n_tokens,
                       bool                      is_prefill,
                       const DecodeTile *        tile        = nullptr,
                       int                       layer       = 0,
                       const int *               dev_pos_ptr = nullptr,
                       bool                      fork_index  = false) {
        const int * d_pos     = dev_pos_ptr ? dev_pos_ptr : d_attn_base;
        bool        sparse    = false;
        auto        row_state = [&](int r) -> Qwen4LayerState & {
            auto & seq = *tile->sequences[r];
            return &lw == &mtp_layer ? seq.mtp_state : seq.states[layer];
        };
        // 1. Always project and store raw indexer K into cache so sparse selection is ready past 2051 tokens.
        if (is_prefill) {
            dispatch_dense_bf16(lw.idx_k_proj, d_mixed_bf16, d_idx_k, nullptr, n_tokens, 0, stream);
            qsa_store_k_kernel<<<n_tokens, kIdxDim, 0, stream>>>(d_idx_k, st.idx_k_cache, base_pos, n_tokens);
        } else {
            // Index K reads FP32 while QKV reads the quantized copy.
            if (fork_index) {
                hip_check(hipEventRecord(index_ready, stream), "index input");
                hip_check(hipStreamWaitEvent(index_stream, index_ready, 0), "fork index");
            }
            auto index = fork_index ? index_stream : stream;
            dispatch_bf16_projection(lw.idx_k_proj, d_mixed, d_idx_k, n_tokens, index);
            if (tile) {
                IndexCaches idx{};
                for (int r = 0; r < n_tokens; ++r) {
                    idx.rows[r] = row_state(r).idx_k_cache;
                    sparse |= tile->positions[r] + 1 > kQSATopK + kQSARatio - 1;
                }
                store_index_rows<<<n_tokens, kIdxDim, 0, stream>>>(d_idx_k, idx, d_pos);
            } else {
                sparse = base_pos + n_tokens > kQSATopK + kQSARatio - 1;
                qsa_store_k_dev_kernel<<<n_tokens, kIdxDim, 0, index>>>(d_idx_k, st.idx_k_cache, d_pos, n_tokens);
            }
            if (fork_index) {
                hip_check(hipEventRecord(index_done, index_stream), "finish index");
            }
        }

        // 2. Project Q (+gate), K, V
        if (is_prefill) {
            const bool packed =
                n_tokens >= kPackProjectionRows && lw.wq.type == 8 && lw.wq.rows == 8192 && lw.wq.cols == kDim;
            if (packed) {
                // Attention span scratch is still dead; only mixed X and Q are live.
                project_wide_q8(lw.wq, d_mixed_bf16, d_qkv_gate, d_qkv_split, nullptr, n_tokens, stream);
            } else {
                dispatch_dense_bf16(lw.wq, d_mixed_bf16, d_qkv_split, nullptr, n_tokens, 0, stream);
            }
            // K and V occupy the first 1024 floats per row beyond Q;
            // the packed input starts 4096 floats per row beyond Q.
            auto project_kv = [&](Matrix w, float * dst) {
                if (packed && w.type == 8 && w.rows == 512 && w.cols == kDim) {
                    auto * tiles = reinterpret_cast<uint16_t *>(d_qkv_gate);
                    prefill_fast::project_packed_q8(w, tiles, tiles + n_tokens * kDim, dst, n_tokens, stream);
                    hip_check(hipGetLastError(), "project packed KV");
                } else {
                    dispatch_dense_bf16(w, d_mixed_bf16, dst, nullptr, n_tokens, 0, stream);
                }
            };
            project_kv(lw.wk, d_attn_k);
            project_kv(lw.wv, d_attn_v);
        } else {
            if (&lw == &mtp_layer && n_tokens == 4 && lw.wq.type == 13 && lw.wk.type == 13 && lw.wv.type == 13) {
                draft_q5_kernel<kDim, 3, 4><<<(8192 + 512 + 512) / 4, 128, 0, stream>>>(
                    d_mixed_q8, d_mixed_d, lw.wq, d_qkv_split, lw.wk, d_attn_k, lw.wv, d_attn_v);
            } else if (&lw == &mtp_layer && n_tokens == 1 && lw.wq.type == 13 && lw.wk.type == 13 && lw.wv.type == 13) {
                draft_q5_kernel<kDim, 3><<<(8192 + 512 + 512) / 4, 128, 0, stream>>>(
                    d_mixed_q8, d_mixed_d, lw.wq, d_qkv_split, lw.wk, d_attn_k, lw.wv, d_attn_v);
            } else if ((n_tokens == 8 || n_tokens == 12 || n_tokens == 16) && lw.wq.type == 8 && lw.wk.type == 8 &&
                       lw.wv.type == 8) {
                m4::project_qkv(lw.wq, lw.wk, lw.wv, d_mixed_q8, d_mixed_d, d_qkv_split, d_attn_k, d_attn_v, n_tokens,
                                stream);
            } else if (n_tokens >= 1 && n_tokens <= 4 && lw.wq.type == 8 && lw.wk.type == 8 && lw.wv.type == 8) {
                auto launch = [&](auto width) {
                    constexpr int T = decltype(width)::value;
                    qwen4_qkv_gemv_kernel<T><<<(8192 + 512 + 512) / 4, 128, 0, stream>>>(
                        lw.wq, lw.wk, lw.wv, d_mixed_q8, d_mixed_d, d_qkv_split, d_attn_k, d_attn_v);
                };
                switch (n_tokens) {
                    case 1:
                        launch(std::integral_constant<int, 1>{});
                        break;
                    case 2:
                        launch(std::integral_constant<int, 2>{});
                        break;
                    case 3:
                        launch(std::integral_constant<int, 3>{});
                        break;
                    case 4:
                        launch(std::integral_constant<int, 4>{});
                        break;
                }
            } else {
                project_dense(lw.wq, d_mixed_q8, d_mixed_d, d_qkv_split, n_tokens);
                project_dense(lw.wk, d_mixed_q8, d_mixed_d, d_attn_k, n_tokens);
                project_dense(lw.wv, d_mixed_q8, d_mixed_d, d_attn_v, n_tokens);
            }
            if (fork_index) {
                hip_check(hipStreamWaitEvent(stream, index_done, 0), "join index");
            }
            if (sparse) {
                project_bf16(lw.idx_q_proj, d_mixed, d_idx_q, n_tokens);
            }
        }

        if (!is_prefill && !sparse && ((tile && n_tokens > 1) || n_tokens > 4)) {
            // Wide sequential verification shares a cache across rows. KV
            // preparation precedes attention and each row has its own causal end.
            m4::AttentionCaches caches{};
            for (int r = 0; r < n_tokens; ++r) {
                auto & state    = tile ? row_state(r) : st;
                caches.key[r]   = state.kc;
                caches.value[r] = state.vc;
            }
            m4::attention_batch_splitkv_dev(d_qkv_split, d_attn_k, d_attn_v, lw.q_norm, lw.k_norm, n_tokens, d_pos,
                                            cfg.capacity, nullptr, nullptr, d_attn_out, d_out4k_q8, d_out4k_d,
                                            d_out4k_sum, d_attn_work, d_attn_norm, cfg.kv_q8, rms_eps, stream, &caches);
        } else if (tile) {
            // Match isolated verification when a span crosses the QSA boundary:
            // all its queries use the same attention path, including the first.
            // AR and draft tiles have one independent query per slot.
            const int spans = tile->n_spec_spans ? tile->n_spec_spans : n_tokens;
            for (int i = 0; i < spans; ++i) {
                const int  r       = tile->n_spec_spans ? tile->spec_spans[i].row_offset : i;
                const int  rows    = tile->n_spec_spans ? tile->spec_spans[i].rows : 1;
                auto &     state   = row_state(r);
                const int  end     = tile->positions[r] + rows;
                const bool use_qsa = end > kQSATopK + kQSARatio - 1;
                if (use_qsa) {
                    ensure_qsa_pooled(state, lw, tile->positions[r]);
                }
                attention_span(lw, state, tile->positions[r], rows, false, r,
                               dev_pos_ptr ? (dev_pos_ptr + r) : nullptr);
                if (use_qsa) {
                    state.pooled_blks = std::max(state.pooled_blks, end / kQSARatio);
                }
            }
        } else if (is_prefill) {
            prefill_attention_spans(lw, st, base_pos, n_tokens, 0);
        } else {
            attention_span(lw, st, base_pos, n_tokens, false, 0, d_pos);
        }
        if (is_prefill) {
            project_attention_output(lw.wo, n_tokens);
        } else if (&lw == &mtp_layer && n_tokens == 4 && lw.wo.type == 13) {
            draft_q5_kernel<4096, 1, 4><<<kDim / 4, 128, 0, stream>>>(d_out4k_q8, d_out4k_d, lw.wo, d_block_out);
        } else if (&lw == &mtp_layer && n_tokens == 1 && lw.wo.type == 13) {
            draft_q5_kernel<4096><<<kDim / 4, 128, 0, stream>>>(d_out4k_q8, d_out4k_d, lw.wo, d_block_out);
        } else {
            project_block_output(lw.wo, n_tokens);
        }
    }

    static bool pack_qkv(const Qwen4LayerWeights & lw, int tokens) {
        const auto w = lw.qkv_gate;
        return tokens >= kPackProjectionRows && w.type == 8 && w.rows == 12288 && w.cols == kDim;
    }

    static bool pack_ba(Matrix ba) { return ba.type == 8 && ba.rows == 64 && ba.cols == kDim; }

    void project_gdn_inputs(const Qwen4LayerWeights & lw, int tokens, bool packed_input = false) {
        const bool packed = pack_qkv(lw, tokens);
        if (packed) {
            project_wide_q8(lw.qkv_gate, d_mixed_bf16, d_qkv_gate, d_qkv_split, d_z_split, tokens, stream,
                            packed_input);
        } else {
            project_qkv_z_prefill(lw.qkv_gate, d_mixed_bf16, d_qkv_gate, d_qkv_split, d_z_split, tokens, stream);
        }
        const auto ba = lw.beta_alpha;
        if (packed && pack_ba(ba)) {
            // The packed activations survive Z. Replace its dead expanded
            // weights with the 256 KiB beta/alpha matrix before convolution.
            auto * temp    = reinterpret_cast<uint16_t *>(d_qkv_gate);
            auto * tiles   = packed_input ? d_mixed_bf16 : temp;
            auto * weights = temp + tokens * kDim;
            prefill_fast::pack_q8_weight_tiles<<<32, 256, 0, stream>>>(ba, weights, Matrix{});
            project_beta_alpha<<<dim3(2, (tokens + 15) / 16), 32, 0, stream>>>(weights, tiles, d_beta_s, d_alpha_s,
                                                                               tokens);
            hip_check(hipGetLastError(), "project_beta_alpha");
            return;
        }
        dispatch_dense_bf16(ba, d_mixed_bf16, d_ba, nullptr, tokens, 0, stream);
        split_ba_prefill_kernel<<<tokens, 64, 0, stream>>>(d_ba, d_beta_s, d_alpha_s, tokens);
    }

    void project_attention_output(Matrix w, int tokens) {
        if (tokens < kPackProjectionRows || w.type != 8 || w.cols != 4096 || w.rows != kDim) {
            dispatch_dense_bf16(w, d_out4k_bf16, d_block_out, nullptr, tokens, 0, stream);
            return;
        }
        // All spans have consumed Q. Block output aliases the first kDim
        // columns' worth of its arena. The remaining 6144 floats per row
        // hold the packed input and 16 MiB of transient BF16 weights.
        auto * tiles = reinterpret_cast<uint16_t *>(d_qkv_split + prefill_ub * kDim);
        prefill_fast::pack_activation_tiles<<<tokens * 2, 256, 0, stream>>>(d_out4k_bf16, tiles, tokens, w.cols);
        prefill_fast::project_packed_q8(w, tiles, tiles + tokens * w.cols, d_block_out, tokens, stream);
        hip_check(hipGetLastError(), "project_attention_output");
    }

    // Preserve the dense first 2K and bound per-query scratch independently
    // of the larger projections and FFN. Cache updates follow sequence order.
    void prefill_attention_spans(const Qwen4LayerWeights & lw, Qwen4LayerState & st, int base_pos, int count, int row) {
        for (int off = 0; off < count; off += kQSATopK) {
            attention_span(lw, st, base_pos + off, std::min(kQSATopK, count - off), true, row + off);
        }
    }

    void attention_span(const Qwen4LayerWeights & lw,
                        Qwen4LayerState &         st,
                        int                       base_pos,
                        int                       n_tokens,
                        bool                      is_prefill,
                        int                       row,
                        const int *               dev_pos_ptr = nullptr) {
        const int  n_kv    = base_pos + n_tokens;
        const bool use_qsa = (n_kv > kQSATopK + kQSARatio - 1);
        if (!use_qsa && is_prefill) {
            // Fast path: FlashAttention FP16 WMMA prefill (exact match for n_kv <= 2051!)
            hipError_t fa_err =
                cfg.kv_q8 ?
                    gungnir_flash_attention_bf16_kvq8(
                        d_qkv_split + size_t(row) * 8192, d_attn_k + size_t(row) * 512, d_attn_v + size_t(row) * 512,
                        lw.q_norm, lw.k_norm, n_tokens, base_pos, cfg.capacity, 16, 2, 256, 64, freq_base, st.kc, st.vc,
                        d_out4k_bf16 + size_t(row) * 4096, d_attn_work, attn_work_fl, rms_eps, stream) :
                    gungnir_flash_attention_bf16(
                        d_qkv_split + size_t(row) * 8192, d_attn_k + size_t(row) * 512, d_attn_v + size_t(row) * 512,
                        lw.q_norm, lw.k_norm, n_tokens, base_pos, cfg.capacity, 16, 2, 256, 64, freq_base, st.kc, st.vc,
                        d_out4k_bf16 + size_t(row) * 4096, d_attn_work, attn_work_fl, rms_eps, stream);
            hip_check(fa_err, "qwen4 flash_attention_bf16");
            return;
        }

        if (!use_qsa && !is_prefill) {
            // Fast Batched Split-KV GQA decode path (n_kv <= 2051): graph-capture-safe via d_attn_base!
            const int * d_pos = dev_pos_ptr ? dev_pos_ptr : (d_attn_base + row);
            m4::attention_batch_splitkv_dev(
                d_qkv_split + row * 8192, d_attn_k + row * 512, d_attn_v + row * 512, lw.q_norm, lw.k_norm, n_tokens,
                d_pos, cfg.capacity, st.kc, st.vc, d_attn_out, d_out4k_q8 + row * 4096, d_out4k_d + row * 128,
                d_out4k_sum + row * 128, d_attn_work, d_attn_norm, cfg.kv_q8, rms_eps, stream);
            return;
        }

        if (!is_prefill) {
            // Graph-capture-safe Split-KV QSA sparse decode path (n_kv > 2051): 40 CTAs + fused gate/Q8_1!
            const int * d_pos    = dev_pos_ptr ? dev_pos_ptr : (d_attn_base + row);
            const int   max_blks = cfg.capacity / kQSARatio;
            qwen4_attn_prep_kv_dev_kernel<<<dim3(18, n_tokens), 256, 0, stream>>>(
                d_qkv_split + row * 8192, d_attn_k + row * 512, d_attn_v + row * 512, lw.q_norm, lw.k_norm, d_attn_q,
                st.kc, st.vc, d_pos, cfg.capacity, n_tokens, cfg.kv_q8, freq_base, rms_eps);
            auto * idx_q = d_idx_q + row * kIdxHeads * kIdxDim;
            qsa_prepare_indexer_dev_kernel<<<dim3(kIdxHeads + 1, n_tokens), kIdxDim, 0, stream>>>(
                idx_q, lw.idx_q_norm, d_pos, n_tokens, freq_base, rms_eps, st.idx_k_cache, lw.idx_k_norm, st.idx_k_blk);
            qsa_score_blocks_dev_kernel<<<dim3(192, n_tokens), 128, 0, stream>>>(idx_q, st.idx_k_blk, d_qsa_scores,
                                                                                 d_pos, n_tokens, max_blks);
            qsa_select_topk_dev_kernel<<<n_tokens, kQsaSelectThreads, 0, stream>>>(d_qsa_scores, d_qsa_sel, d_qsa_cnt,
                                                                                   d_pos, n_tokens, max_blks);
            qsa_sparse_splitkv_pass1_dev<<<dim3(kQsaSplits, 2, n_tokens), 256, 0, stream>>>(
                d_attn_q, static_cast<const __half *>(st.kc), static_cast<const __half *>(st.vc), d_qsa_sel, d_qsa_cnt,
                d_sparse_work, cfg.capacity, n_tokens, kQsaSplits, cfg.kv_q8);
            qsa_sparse_splitkv_reduce_quant<<<dim3(16, n_tokens), 256, 0, stream>>>(
                d_sparse_work, d_qkv_split + row * 8192, d_out4k_q8 + row * 4096, d_out4k_d + row * 128, n_tokens);
            hip_check(hipGetLastError(), "run_attention_qsa_decode");
            return;
        }

        const int    n_groups  = (n_tokens + 15) / 16;
        const int    max_blks  = (n_kv + kQSARatio - 1) / kQSARatio;
        const size_t need_work = size_t(n_groups) * (2 * size_t(max_blks) + 1);
        const bool   grouped   = n_tokens >= 16 && need_work <= attn_work_fl;
        // Store the shared-KV kernel's scaled FP16 queries directly. Gates stay in the projection.
        auto *       scaled_q  = grouped && !cfg.kv_q8 ? reinterpret_cast<_Float16 *>(d_attn_q) : nullptr;
        qwen4_attn_prep_kv_kernel<<<dim3(18, n_tokens), 256, 0, stream>>>(
            d_qkv_split + row * 8192, d_attn_k + row * 512, d_attn_v + row * 512, lw.q_norm, lw.k_norm, d_attn_q,
            scaled_q, st.kc, st.vc, base_pos, cfg.capacity, n_tokens, cfg.kv_q8, freq_base, rms_eps);

        // QSA Sparse Attention path (n_kv > 2051): pool newly completed 4-token blocks, score, select top-512 blocks!
        const int complete_blks = n_kv / kQSARatio;
        if (complete_blks > st.pooled_blks) {
            const int n_new = complete_blks - st.pooled_blks;
            qsa_pool_norm_rope_kernel<<<n_new, kIdxDim, 0, stream>>>(st.idx_k_cache, lw.idx_k_norm, st.idx_k_blk,
                                                                     st.pooled_blks, n_new, freq_base, rms_eps);
            st.pooled_blks = complete_blks;
        }
        auto * idx_q = d_idx_q;
        if (is_prefill) {
            dispatch_dense_bf16(lw.idx_q_proj, d_mixed_bf16 + size_t(row) * kDim, idx_q, nullptr, n_tokens, 0, stream);
        }
        qsa_norm_rope_q_kernel<<<dim3(kIdxHeads, n_tokens), kIdxDim, 0, stream>>>(idx_q, lw.idx_q_norm, base_pos,
                                                                                  n_tokens, freq_base, rms_eps);
        if (is_prefill && n_tokens >= 512 && complete_blks <= kQsaLocalBlocks) {
            qsa_score_select_kernel<<<n_tokens, 256, complete_blks * sizeof(float), stream>>>(
                idx_q, st.idx_k_blk, d_qsa_sel, d_qsa_cnt, base_pos, n_tokens);
        } else {
            qsa_score_blocks_kernel<<<dim3((complete_blks + kScoreTile - 1) / kScoreTile, n_tokens), 128, 0, stream>>>(
                idx_q, st.idx_k_blk, d_qsa_scores, base_pos, n_tokens, complete_blks);
            qsa_select_topk_kernel<true, true>
                <<<n_tokens, 256, 0, stream>>>(d_qsa_scores, d_qsa_sel, d_qsa_cnt, base_pos, n_tokens, complete_blks);
        }
        uint16_t * out_bf16 = d_out4k_bf16 + size_t(row) * 4096;
        if (grouped) {
            auto *       u_blks     = reinterpret_cast<int32_t *>(d_sparse_work);
            auto *       u_masks    = reinterpret_cast<uint32_t *>(u_blks + size_t(n_groups) * max_blks);
            auto *       u_cnt      = reinterpret_cast<int32_t *>(u_masks + size_t(n_groups) * max_blks);
            const size_t mask_bytes = ((max_blks + 1) / 2) * sizeof(uint32_t);
            if (mask_bytes <= 16384) {
                qsa_group_union_kernel<true><<<n_groups, 256, mask_bytes, stream>>>(d_qsa_sel, d_qsa_cnt, u_blks,
                                                                                    u_masks, u_cnt, n_tokens, max_blks);
            } else {
                qsa_group_union_kernel<false>
                    <<<n_groups, 256, 0, stream>>>(d_qsa_sel, d_qsa_cnt, u_blks, u_masks, u_cnt, n_tokens, max_blks);
            }
            if (cfg.kv_q8) {
                qsa_sparse_grouped_wmma_prefill<true><<<dim3(4, n_groups), 256, 0, stream>>>(
                    d_attn_q, d_qkv_split + size_t(row) * 8192, st.kc, st.vc, u_blks, u_masks, u_cnt, out_bf16,
                    base_pos, cfg.capacity, n_tokens, max_blks);
            } else {
                qsa_shared_kv_prefill<<<dim3(n_groups, 2), 512, 0, stream>>>(
                    scaled_q, d_qkv_split + size_t(row) * 8192, st.kc, st.vc, u_blks, u_masks, u_cnt, out_bf16,
                    base_pos, cfg.capacity, n_tokens, max_blks);
            }
        } else if (cfg.kv_q8) {
            qsa_sparse_gqa_wmma_prefill<true>
                <<<dim3(2, n_tokens), 128, 0, stream>>>(d_attn_q, d_qkv_split + size_t(row) * 8192, st.kc, st.vc,
                                                        d_qsa_sel, d_qsa_cnt, out_bf16, cfg.capacity, n_tokens);
        } else {
            qsa_sparse_gqa_wmma_prefill<false>
                <<<dim3(2, n_tokens), 128, 0, stream>>>(d_attn_q, d_qkv_split + size_t(row) * 8192, st.kc, st.vc,
                                                        d_qsa_sel, d_qsa_cnt, out_bf16, cfg.capacity, n_tokens);
        }
        hip_check(hipGetLastError(), "run_attention_qsa");
    }

    // Run HC mix for PREFILL (T > 4): grouped norm (if not fused) -> down_inject -> silu -> up -> BF16 pre_gated.
    void run_hc_mix_prefill(const float * w_norm,
                            Matrix        w_down,
                            Matrix        w_up,
                            float *       inject_out,
                            int           n_tokens,
                            const float * src_res_hc     = nullptr,
                            bool          already_normed = false,
                            bool          packed_output  = false) {
        if (!already_normed) {
            hc_grouped_norm_quant_kernel<<<dim3(kHC, n_tokens), 256, 0, stream>>>(
                src_res_hc ? src_res_hc : d_res_hc, w_norm, nullptr, nullptr, nullptr, d_xn_bf16, n_tokens, rms_eps);
        }
        const bool    packed           = already_normed && pack_hc(w_down, w_up, n_tokens);
        static_assert(kHCExpandRows == kPackProjectionRows);
        if (packed && n_tokens >= kHCExpandRows) {
            // The fused gate never materializes its FP32 matrix. Reuse that
            // scratch for one K32-major BF16 copy of the down weights.
            constexpr int tile = 96;
            static_assert(kHCExpandRows * sizeof(float) >= kHCDownRows * sizeof(uint16_t));
            hc_expand_q8<kHCDim, kHCDownRows><<<kHCDim * kHCDownRows / 8192, 256, 0, stream>>>(
                static_cast<const unsigned char *>(w_down.data), reinterpret_cast<uint16_t *>(d_hc_gate));
            q8_projection<tile, kHCDim, kHCDownRows, true, true, 128>
                <<<dim3((kHCDownRows + tile - 1) / tile, (n_tokens + tile - 1) / tile), tile * 2, 0, stream>>>(
                    reinterpret_cast<const unsigned char *>(d_hc_gate), d_xn_bf16, d_lo_inj, n_tokens);
        } else if (packed) {
            constexpr int tile = 96;
            q8_projection<tile, kHCDim, kHCDownRows, true>
                <<<dim3((kHCDownRows + tile - 1) / tile, (n_tokens + tile - 1) / tile), tile * 2, 0, stream>>>(
                    static_cast<const unsigned char *>(w_down.data), d_xn_bf16, d_lo_inj, n_tokens);
        } else {
            dispatch_dense_bf16(w_down, d_xn_bf16, d_lo_inj, nullptr, n_tokens, 0, stream);
        }
        hc_down_post_kernel<<<n_tokens, 256, 0, stream>>>(d_lo_inj, nullptr, nullptr, d_lo_bf16, inject_out,
                                                          w_down.rows, n_tokens);
        if (packed && n_tokens >= kHCExpandRows) {
            if (packed_output) {
                expanded_hc_gate<true>(w_up, d_lo_bf16, d_xn_bf16, d_mixed_bf16, n_tokens, stream);
            } else {
                expanded_hc_gate<false>(w_up, d_lo_bf16, d_xn_bf16, d_mixed_bf16, n_tokens, stream);
            }
            return;
        }
        if (packed) {
            gated_prefill<8, true, true><<<dim3(kDim / 32, (n_tokens + 127) / 128), 256, 0, stream>>>(
                w_up, {}, d_lo_bf16, d_xn_bf16, d_mixed_bf16, n_tokens);
            return;
        }
        if (n_tokens > 64 && w_up.type == 8) {
            gated_prefill<8, true><<<dim3(kDim / 32, (n_tokens + 127) / 128), 256, 0, stream>>>(
                w_up, {}, d_lo_bf16, d_xn_bf16, d_mixed_bf16, n_tokens);
            return;
        }
        if (n_tokens >= 48 && n_tokens <= 64 && w_up.type == 8) {
            hc_short_prefill<<<kDim / 16, 128, 0, stream>>>(w_up, d_lo_bf16, d_xn_bf16, d_mixed_bf16, n_tokens);
            hip_check(hipGetLastError(), "hc_short_prefill");
            return;
        }
        dispatch_dense_bf16(w_up, d_lo_bf16, d_hc_gate, nullptr, n_tokens, 0, stream);
        hc_pre_gated_bf16_kernel<<<dim3(kDim / 1024, n_tokens), 256, 0, stream>>>(d_xn_bf16, d_hc_gate, d_mixed_bf16,
                                                                                  n_tokens);
    }

    // Keep the residual producer and collapse consumer on the same layout.
    // For narrow Q8, reuse the front of d_xn for [row, stream] inverse RMS.
    void run_hc_mix_decode(const float * w_norm,
                           Matrix        w_down,
                           Matrix        w_up,
                           bool          has_inject,
                           bool          combine,
                           int           n_tokens,
                           bool          keep_mixed = true,
                           float *       snapshot   = nullptr,
                           float *       norm_input = nullptr) {
        const bool replay_norm = combine && w_up.type == 8 && n_tokens <= 4;
        if (replay_norm) {
            hc_decode_norm_kernel<true><<<dim3(kHC, n_tokens), 512, 0, stream>>>(
                d_res_hc, d_block_out, d_inject, w_norm, d_xn, d_xn_q8, d_xn_d, rms_eps, snapshot);
        } else if (combine) {
            hc_decode_norm_kernel<true, false><<<dim3(kHC, n_tokens), 512, 0, stream>>>(
                d_res_hc, d_block_out, d_inject, w_norm, d_xn, d_xn_q8, d_xn_d, rms_eps, snapshot);
        } else {
            hc_decode_norm_kernel<false><<<dim3(kHC, n_tokens), 512, 0, stream>>>(
                norm_input ? norm_input : d_res_hc, nullptr, nullptr, w_norm, d_xn, d_xn_q8, d_xn_d, rms_eps);
        }
        if (n_tokens == 4 && w_down.type == 13 && w_up.type == 13 &&
            (w_norm == mtp_layer.hc_attn_norm || w_norm == mtp_layer.hc_ffn_norm || w_norm == mtp_hc_head_norm)) {
            draft_q5_kernel<kHCDim, 1, 4><<<w_down.rows / 4, 128, 0, stream>>>(d_xn_q8, d_xn_d, w_down, d_lo_inj);
            hc_post_up_q8_kernel<4, true><<<kDim / 32, 256, 0, stream>>>(
                w_up, d_lo_inj, w_down.rows, has_inject ? d_inject : nullptr, d_xn, d_mixed, d_mixed_q8, d_mixed_d);
            hip_check(hipGetLastError(), "hc_packed_draft_q5");
            return;
        }
        dispatch_hc_down_splitk(w_down, d_xn_q8, d_xn_d, d_lo_inj, d_ctrl, d_ctrl4, n_tokens, stream);
        if (w_up.type == 13 && n_tokens == 1) {
            hc_post_up_q8_kernel<1, true><<<kDim / 32, 256, 0, stream>>>(
                w_up, d_lo_inj, w_down.rows, has_inject ? d_inject : nullptr, d_xn, d_mixed, d_mixed_q8, d_mixed_d);
            hip_check(hipGetLastError(), "hc_draft_post_up_q5");
            return;
        }
        if (w_up.type == 8 && n_tokens <= 4) {
            auto launch = [&](auto rows) {
                hc_post_up_q8_kernel<decltype(rows)::value><<<kDim / 32, 256, 0, stream>>>(
                    w_up, d_lo_inj, w_down.rows, has_inject ? d_inject : nullptr,
                    replay_norm ? (snapshot ? snapshot : d_res_hc) : d_xn, keep_mixed ? d_mixed : nullptr, d_mixed_q8,
                    d_mixed_d, replay_norm ? w_norm : nullptr, replay_norm ? d_xn : nullptr);
            };
            switch (n_tokens) {
                case 1:
                    launch(std::integral_constant<int, 1>{});
                    break;
                case 2:
                    launch(std::integral_constant<int, 2>{});
                    break;
                case 3:
                    launch(std::integral_constant<int, 3>{});
                    break;
                case 4:
                    launch(std::integral_constant<int, 4>{});
                    break;
            }
            hip_check(hipGetLastError(), "hc_post_up_q8");
            return;
        }
        hc_down_post_kernel<<<n_tokens, 256, 0, stream>>>(d_lo_inj, d_lo_q8, d_lo_d, nullptr,
                                                          has_inject ? d_inject : nullptr, w_down.rows, n_tokens);
        dispatch_hc_up_collapse_decode(w_up, d_lo_q8, d_lo_d, d_xn, d_mixed, d_mixed_q8, d_mixed_d, n_tokens, stream);
    }

    // Apply both experts to the residual and prepare the next HC input.
    void run_ffn_prefill(const Qwen4LayerWeights & lw, int n_tokens, const Qwen4LayerWeights * next) {
        const bool packed   = next && pack_hc(next->hc_attn_down_inject, next->hc_attn_up, n_tokens);
        const bool fused    = packed && n_tokens >= kPackProjectionRows;
        const bool pack_ffn = pack_hc(lw.hc_ffn_down_inject, lw.hc_ffn_up, n_tokens);
        const bool defer    = fused && pack_ffn;
        if (defer) {
            routed_hc_prefill<false, false, 128><<<n_tokens, 1024, 0, stream>>>(
                d_res_hc, d_block_out, d_inject, lw.hc_ffn_norm, d_xn_bf16, n_tokens, nullptr, nullptr, rms_eps);
        } else {
            hc_combine_norm_quant_kernel<<<dim3(kHC, n_tokens), 256, 0, stream>>>(
                d_res_hc, d_block_out, d_inject, lw.hc_ffn_norm, nullptr, nullptr, nullptr, d_xn_bf16, n_tokens,
                rms_eps, pack_ffn);
        }
        const bool reuse = n_tokens >= kPackProjectionRows && lw.router.type == GGML_TYPE_BF16 &&
                           lw.router.rows == 256 && lw.router.cols == kDim && lw.sh_gate.type == 8 &&
                           lw.sh_up.type == 8;
        const bool direct = reuse && pack_ffn && lw.shared_router.type == GGML_TYPE_BF16 &&
                            (lw.exp_gate.type == 12 || lw.exp_gate.type == 13) && lw.exp_up.type == lw.exp_gate.type;
        run_hc_mix_prefill(lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up, defer ? d_ffn_inject : d_inject,
                           n_tokens, nullptr, true, direct);
        // HC has finished reading Xn. The packed arena keeps expert
        // outputs beyond Xn and preserves the mixed input throughout.
        auto * tiles_x = direct ? d_mixed_bf16 : d_xn_bf16;
        auto * weights = direct ? d_xn_bf16 : d_xn_bf16 + n_tokens * kDim;
        if (reuse) {
            if (!direct) {
                prefill_fast::pack_activation_tiles<<<n_tokens, 256, 0, stream>>>(d_mixed_bf16, tiles_x, n_tokens,
                                                                                  kDim);
            }
            prefill_fast::packed_router(lw.router, tiles_x, weights, d_router, n_tokens, stream);
        } else {
            dispatch_dense_bf16(lw.router, d_mixed_bf16, d_router, nullptr, n_tokens, 0, stream);
        }
        prefill_fast::route_topk_batch_kernel<<<n_tokens, 32, 0, stream>>>(d_router, d_top_ids, d_top_w);
        if (lw.shared_router.type == GGML_TYPE_BF16) {
            prefill_fast::shared_router_dot_bf16_kernel<<<(n_tokens + 7) / 8, 256, 0, stream>>>(
                static_cast<const uint16_t *>(lw.shared_router.data), d_mixed_bf16, d_sh_router, n_tokens, direct);
        } else {
            prefill_fast::shared_router_dot_kernel<<<(n_tokens + 7) / 8, 256, 0, stream>>>(
                static_cast<const float *>(lw.shared_router.data), d_mixed_bf16, d_sh_router, n_tokens);
        }
        // Amortize weight decoding over more assignments on large chunks.
        auto routed = [&](auto tile) {
            constexpr int bm = decltype(tile)::value;
            prefill_fast::moe_build_routing_kernel<<<1, 256, 0, stream>>>(d_top_ids, n_tokens, d_pf_route, bm);
            // At most one partial tile per expert, and no more tiles than assignments.
            const int pairs = 8 * n_tokens;
            const int tiles = std::min(pairs, 256 + pairs / bm);
            if (direct) {
                prefill_fast::launch_packed_gate_up<bm>(lw.exp_gate, lw.exp_up, tiles_x, d_ea_bf16, d_pf_route, tiles,
                                                        n_tokens, stream);
            } else {
                prefill_fast::launch_moe_regstream<true, bm>(lw.exp_gate, lw.exp_up, d_mixed_bf16, d_ea_bf16,
                                                             d_pf_route, tiles, stream);
            }
            prefill_fast::launch_moe_regstream<false, bm>(lw.exp_down, {}, d_ea_bf16, d_eo_bf16, d_pf_route, tiles,
                                                          stream);
        };
        if (n_tokens >= 3840) {
            routed(std::integral_constant<int, 160>{});
        } else {
            routed(std::integral_constant<int, 128>{});
        }

        float * shared = defer ? d_ffn_block : d_block_out;
        // Routed down has finished reading d_ea_bf16. Its 4096 elements per token
        // cover packed X and both expanded weights for any batch >= 1024.
        if (n_tokens >= kPackProjectionRows && lw.sh_gate.type == 8 && lw.sh_up.type == 8) {
            if (!reuse) {
                tiles_x = d_ea_bf16;
                weights = tiles_x + n_tokens * kDim;
                prefill_fast::pack_activation_tiles<<<n_tokens, 256, 0, stream>>>(d_mixed_bf16, tiles_x, n_tokens,
                                                                                  kDim);
            }
            prefill_fast::shared_packed_q8(lw.sh_gate, lw.sh_up, tiles_x, weights, d_sa_bf16, n_tokens, stream);
        } else if (n_tokens > 64 && lw.sh_gate.type == 8 && lw.sh_up.type == 8) {
            gated_prefill<8, false><<<dim3(8, (n_tokens + 127) / 128), 256, 0, stream>>>(
                lw.sh_gate, lw.sh_up, d_mixed_bf16, nullptr, d_sa_bf16, n_tokens);
        } else {
            dispatch_dense_bf16(lw.sh_gate, d_mixed_bf16, d_sg, nullptr, n_tokens, 0, stream);
            dispatch_dense_bf16(lw.sh_up, d_mixed_bf16, d_su, nullptr, n_tokens, 0, stream);
            const int sa_cnt4 = (n_tokens * 512) / 4;
            prefill_fast::silu_mul_to_bf16_kernel<<<(sa_cnt4 + 255) / 256, 256, 0, stream>>>(d_sg, d_su, d_sa_bf16,
                                                                                             sa_cnt4);
        }
        if (n_tokens >= kPackProjectionRows && lw.sh_down.type == 8) {
            prefill_fast::shared_down_packed_q8(lw.sh_down, d_sa_bf16, d_ea_bf16, shared, d_sh_router, n_tokens, stream);
        } else if (n_tokens > 64 && lw.sh_down.type == 8) {
            prefill_fast::dense_bf16_wmma_128x128<8, 3><<<dim3(kDim / 128, (n_tokens + 127) / 128), 256, 0, stream>>>(
                lw.sh_down, d_sa_bf16, shared, d_sh_router, n_tokens);
        } else {
            hip_check(hipMemsetAsync(shared, 0, size_t(n_tokens) * kDim * sizeof(float), stream),
                      "zero block_out");
            dispatch_dense_bf16(lw.sh_down, d_sa_bf16, shared, d_sh_router, n_tokens, 2, stream);
        }
        if (defer) {
            routed_hc_prefill<true, true, 128>
                <<<n_tokens, 1024, 0, stream>>>(d_res_hc, shared, d_ffn_inject, next->hc_attn_norm, d_xn_bf16, n_tokens,
                                                d_eo_bf16, d_top_w, rms_eps, d_block_out, d_inject);
            return;
        }
        if (fused) {
            routed_hc_prefill<true, false, 128><<<n_tokens, 1024, 0, stream>>>(
                d_res_hc, shared, d_inject, next->hc_attn_norm, d_xn_bf16, n_tokens, d_eo_bf16, d_top_w, rms_eps);
            return;
        }
        prefill_fast::combine_bf16_vec_kernel<<<dim3(1, n_tokens), 256, 0, stream>>>(d_block_out, d_eo_bf16, d_top_w,
                                                                                     n_tokens);
        hc_combine_norm_quant_kernel<<<dim3(kHC, n_tokens), 256, 0, stream>>>(
            d_res_hc, d_block_out, d_inject, next ? next->hc_attn_norm : nullptr, nullptr, nullptr, nullptr,
            next ? d_xn_bf16 : nullptr, n_tokens, rms_eps, packed);
    }

    template <bool Down> void project_groups(Matrix w, const int8_t * q, const float * d, float * out, int tokens) {
        const dim3 grid(1280);
        switch (w.type) {
            case 12:
                grouped_projection<12, Down><<<grid, 128, 0, stream>>>(w, q, d, out, d_groups);
                break;
            case 13:
                if constexpr (Down) {
                    launch_stream_down<13>(w, q, d, out, d_groups, tokens, stream);
                } else {
                    grouped_projection<13, false><<<grid, 128, 0, stream>>>(w, q, d, out, d_groups);
                }
                break;
            case 14:
                if constexpr (Down) {
                    launch_stream_down<14>(w, q, d, out, d_groups, tokens, stream);
                } else {
                    grouped_projection<14, false><<<grid, 128, 0, stream>>>(w, q, d, out, d_groups);
                }
                break;
            default:
                throw std::logic_error("unsupported grouped expert type");
        }
    }

    template <int Mode, bool Stage = false, bool Stream = false, bool Adjacent = false>
    void dispatch_moe_gu_fused(Matrix wg, Matrix wu, const int8_t * q, const float * d, int n_tokens, int max_entries) {
        const dim3 grid(16, max_entries);
        switch (wg.type) {
            case 12:
                qwen4_moe_gu_silu_quant_kernel<12, Mode, Stage, Stream, Adjacent>
                    <<<grid, 256, 0, stream>>>(wg, wu, q, d, d_top_ids, d_union, d_groups, d_ea_q8, d_ea_d, n_tokens);
                break;
            case 13:
                qwen4_moe_gu_silu_quant_kernel<13, Mode, Stage, Stream, Adjacent>
                    <<<grid, 256, 0, stream>>>(wg, wu, q, d, d_top_ids, d_union, d_groups, d_ea_q8, d_ea_d, n_tokens);
                break;
            case 14:
                qwen4_moe_gu_silu_quant_kernel<14, Mode>
                    <<<grid, 256, 0, stream>>>(wg, wu, q, d, d_top_ids, d_union, d_groups, d_ea_q8, d_ea_d, n_tokens);
                break;
            default:
                throw std::logic_error("unsupported fused moe gu type");
        }
    }

    void dispatch_moe_down_combine_t1(Matrix wd, float * out) {
        switch (wd.type) {
            case 12:
                qwen4_moe_down_combine_t1_kernel<12>
                    <<<kDim / 4, 128, 0, stream>>>(wd, d_ea_q8, d_ea_d, d_top_ids, d_top_w, d_so, d_sh_router, out);
                break;
            case 13:
                qwen4_moe_down_combine_t1_kernel<13>
                    <<<kDim / 4, 128, 0, stream>>>(wd, d_ea_q8, d_ea_d, d_top_ids, d_top_w, d_so, d_sh_router, out);
                break;
            case 14:
                qwen4_moe_down_combine_t1_kernel<14>
                    <<<kDim / 4, 128, 0, stream>>>(wd, d_ea_q8, d_ea_d, d_top_ids, d_top_w, d_so, d_sh_router, out);
                break;
            default:
                throw std::logic_error("unsupported fused moe down type");
        }
    }

    static bool combine_shared_down(Matrix w, int rows) {
        return ((rows >= 2 && rows <= 4) || rows == 8) && w.type == 8 && w.cols == 512 && w.rows == kDim;
    }

    template <int T> void shared_down(Matrix w) {
        qwen4_q8_gemv_kernel<T, false, true>
            <<<kDim / 8, 256, 0, stream>>>(w, d_sa_q8, d_sa_d, d_block_out, {}, nullptr, d_eo, d_top_w, d_sh_router);
    }

    void run_ffn_decode(const Qwen4LayerWeights & lw, int n_tokens, bool overlap_router = false) {
        auto supported = [](Matrix w) {
            return w.type >= 12 && w.type <= 14;
        };
        const bool grouped = n_tokens > 1 && supported(lw.exp_gate) && supported(lw.exp_up) && supported(lw.exp_down);
        const bool fused_bf16_router = (lw.router.type == GGML_TYPE_BF16 && lw.shared_router.type == GGML_TYPE_BF16 &&
                                        n_tokens >= 1 && n_tokens <= kMaxARRows);
        if (grouped) {
            run_ffn_tile(lw, 0, n_tokens, true, overlap_router);
            if (!fused_bf16_router) {
                if (n_tokens <= 8) {
                    route_and_group<<<1, n_tokens * 32, 0, stream>>>(d_router, d_top_ids, d_top_w, d_groups);
                } else {
                    qwen4_route_kernel<<<n_tokens, 32, 0, stream>>>(d_router, d_top_ids, d_top_w);
                    group_experts<<<1, 256, 0, stream>>>(d_top_ids, n_tokens, d_groups);
                }
            }
            if (lw.exp_gate.type == lw.exp_up.type) {
                const int entries = std::min(128, n_tokens * 8);
                if (n_tokens == 8 || n_tokens == 16) {
                    // Four-slot verification reuses registers across both projections.
                    dispatch_moe_gu_fused<2, false, true, true>(lw.exp_gate, lw.exp_up, d_mixed_q8, d_mixed_d, n_tokens,
                                                                entries);
                } else if (n_tokens > 8) {
                    dispatch_moe_gu_fused<2, true>(lw.exp_gate, lw.exp_up, d_mixed_q8, d_mixed_d, n_tokens, entries);
                } else if (overlap_router && n_tokens <= 4 && lw.exp_gate.type == 13) {
                    qwen4_moe_gu_silu_quant_kernel<13, 2, false, true, true>
                        <<<dim3(16, entries), 256, 0, stream>>>(lw.exp_gate, lw.exp_up, d_mixed_q8, d_mixed_d,
                                                                d_top_ids, d_union, d_groups, d_ea_q8, d_ea_d, n_tokens);
                } else if (n_tokens >= 3 || lw.exp_gate.type == 12) {
                    dispatch_moe_gu_fused<2, false, true>(lw.exp_gate, lw.exp_up, d_mixed_q8, d_mixed_d, n_tokens,
                                                          entries);
                } else {
                    dispatch_moe_gu_fused<2>(lw.exp_gate, lw.exp_up, d_mixed_q8, d_mixed_d, n_tokens, entries);
                }
            } else {
                project_groups<false>(lw.exp_gate, d_mixed_q8, d_mixed_d, d_eg, n_tokens);
                project_groups<false>(lw.exp_up, d_mixed_q8, d_mixed_d, d_eu, n_tokens);
                qwen4_silu_mul_quant_kernel<<<n_tokens * 16, 256, 0, stream>>>(d_eg, d_eu, d_ea_q8, d_ea_d,
                                                                               n_tokens * 8 * 16);
            }
            project_groups<true>(lw.exp_down, d_ea_q8, d_ea_d, d_eo, n_tokens);
            if (combine_shared_down(lw.sh_down, n_tokens)) {
                if (n_tokens == 8) {
                    m4::shared_down_eight(lw.sh_down, d_sa_q8, d_sa_d, d_block_out, d_eo, d_top_w, d_sh_router, stream);
                } else if (n_tokens == 2) {
                    shared_down<2>(lw.sh_down);
                } else if (n_tokens == 3) {
                    shared_down<3>(lw.sh_down);
                } else {
                    shared_down<4>(lw.sh_down);
                }
                return;
            }
            qwen4_ffn_combine_decode_kernel<<<dim3(kDim / 256, n_tokens), 256, 0, stream>>>(
                d_eo, d_top_w, d_so, d_sh_router, d_block_out, n_tokens);
        } else {
            for (int r = 0; r < n_tokens; r += 4) {
                run_ffn_tile(lw, r, std::min(4, n_tokens - r), false, false);
            }
        }
    }

    void run_ffn_tile(const Qwen4LayerWeights & lw, int first, int n_tokens, bool grouped, bool overlap_router) {
        const auto * ctrl  = tile_control(n_tokens);
        const auto * mixed = d_mixed + first * kDim;
        const auto * q     = d_mixed_q8 + first * kDim;
        const auto * scale = d_mixed_d + first * kDim / 32;
        const int    tiles = (n_tokens + 3) / 4;
        auto         k_ok  = [](Matrix w) {
            return w.type >= 12 && w.type <= 14;
        };
        const bool fused_gu          = !grouped && lw.exp_gate.type == lw.exp_up.type && k_ok(lw.exp_gate);
        const bool fused_t1          = (n_tokens == 1) && fused_gu && k_ok(lw.exp_down);
        const bool fused_bf16_router = (lw.router.type == GGML_TYPE_BF16 && lw.shared_router.type == GGML_TYPE_BF16 &&
                                        n_tokens >= 1 && n_tokens <= kMaxARRows);
        const bool join_grouped =
            grouped && (n_tokens == 8 || (overlap_router && combine_shared_down(lw.sh_down, n_tokens)));
        const bool joined =
            (fused_t1 || join_grouped) && fused_bf16_router && lw.sh_gate.type == 8 && lw.sh_up.type == 8;
        if (joined) {
            auto launch = [&](auto width) {
                qwen4_router_shared_q8_kernel<decltype(width)::value><<<129 + 64, 256, 0, stream>>>(
                    lw.router, lw.shared_router, lw.sh_gate, lw.sh_up, mixed, q, scale, d_router, d_sh_router,
                    d_top_ids, d_top_w, d_groups, d_router_done, d_sg, d_sa_q8, d_sa_d, d_sh_done);
            };
            if (n_tokens == 1) {
                launch(std::integral_constant<int, 1>{});
            } else if (n_tokens == 8) {
                launch(std::integral_constant<int, 8>{});
            } else if (n_tokens == 2) {
                launch(std::integral_constant<int, 2>{});
            } else if (n_tokens == 3) {
                launch(std::integral_constant<int, 3>{});
            } else {
                launch(std::integral_constant<int, 4>{});
            }
        } else if (fused_bf16_router) {
            if (grouped) {
                launch_qwen4_router_bf16_fused<true>(lw.router, lw.shared_router, mixed, d_router, d_sh_router,
                                                     d_top_ids, d_top_w, d_groups, d_router_done, n_tokens, stream);
            } else {
                launch_qwen4_router_bf16_fused<false>(lw.router, lw.shared_router, mixed, d_router, d_sh_router,
                                                      d_top_ids, d_top_w, nullptr, d_router_done, n_tokens, stream);
                if (!fused_t1) {
                    m4::compact(d_top_ids, ctrl, 256, d_union, stream);
                }
            }
        } else {
            const auto * w_sh_f32 = static_cast<const float *>(lw.shared_router.data);
            if (n_tokens == 1) {
                qwen4_router_shared_f32_kernel<1>
                    <<<dim3(257, 1), 128, 0, stream>>>(lw.router, w_sh_f32, mixed, d_router, d_sh_router, 1);
            } else if (n_tokens > 4 && n_tokens <= 16) {
                qwen4_router_shared_f32_kernel<16>
                    <<<dim3(257, 1), 128, 0, stream>>>(lw.router, w_sh_f32, mixed, d_router, d_sh_router, n_tokens);
            } else {
                qwen4_router_shared_f32_kernel<4>
                    <<<dim3(257, tiles), 128, 0, stream>>>(lw.router, w_sh_f32, mixed, d_router, d_sh_router, n_tokens);
            }
            if (!grouped) {
                qwen4_route_kernel<<<n_tokens, 32, 0, stream>>>(d_router, d_top_ids, d_top_w);
                if (!fused_t1) {
                    m4::compact(d_top_ids, ctrl, 256, d_union, stream);
                }
            }
        }

        // Shared expert gate + up + silu + Q8_1:
        // 128-CTA full-CU-saturation kernel with atomic-epilogue Q8_1 quantization for T=1..16 (0-ULP exact).
        if (!joined && n_tokens >= 1 && n_tokens <= 16 && lw.sh_gate.type == lw.sh_up.type &&
            (lw.sh_gate.type == 8 || lw.sh_gate.type == 100 || lw.sh_gate.type == 101)) {
            if (lw.sh_gate.type == 100) {
                launch_shared_gu_silu_128cta<100>(lw.sh_gate, lw.sh_up, q, scale, d_sg, d_sa_q8, d_sa_d, d_sh_done,
                                                  n_tokens, stream);
            } else if (lw.sh_gate.type == 101) {
                launch_shared_gu_silu_128cta<101>(lw.sh_gate, lw.sh_up, q, scale, d_sg, d_sa_q8, d_sa_d, d_sh_done,
                                                  n_tokens, stream);
            } else {
                launch_shared_gu_silu_128cta<8>(lw.sh_gate, lw.sh_up, q, scale, d_sg, d_sa_q8, d_sa_d, d_sh_done,
                                                n_tokens, stream);
            }
        } else if (!joined) {
            if (&lw == &mtp_layer && n_tokens == 4 && lw.sh_gate.type == 13 && lw.sh_up.type == 13) {
                draft_q5_kernel<kDim, 2, 4><<<256, 128, 0, stream>>>(q, scale, lw.sh_gate, d_sg, lw.sh_up, d_su);
            } else if (&lw == &mtp_layer && n_tokens == 1 && lw.sh_gate.type == 13 && lw.sh_up.type == 13) {
                draft_q5_kernel<kDim, 2><<<256, 128, 0, stream>>>(q, scale, lw.sh_gate, d_sg, lw.sh_up, d_su);
            } else {
                project_dense(lw.sh_gate, q, scale, d_sg, n_tokens);
                project_dense(lw.sh_up, q, scale, d_su, n_tokens);
            }
            qwen4_silu_mul_quant_kernel<<<(n_tokens * 16 + 7) / 8, 256, 0, stream>>>(d_sg, d_su, d_sa_q8, d_sa_d,
                                                                                     n_tokens * 16);
        }
        if (&lw == &mtp_layer && n_tokens == 4 && lw.sh_down.type == 13) {
            draft_q5_kernel<512, 1, 4><<<kDim / 4, 128, 0, stream>>>(d_sa_q8, d_sa_d, lw.sh_down, d_so);
        } else if (&lw == &mtp_layer && n_tokens == 1 && lw.sh_down.type == 13) {
            draft_q5_kernel<512><<<kDim / 4, 128, 0, stream>>>(d_sa_q8, d_sa_d, lw.sh_down, d_so);
        } else if (!grouped || !combine_shared_down(lw.sh_down, n_tokens)) {
            project_dense(lw.sh_down, d_sa_q8, d_sa_d, d_so, n_tokens);
        }
        if (grouped) {
            return;
        }

        // Routed experts gate + up + silu + down (+ combine)
        if (fused_t1) {
            dispatch_moe_gu_fused<0>(lw.exp_gate, lw.exp_up, q, scale, 1, 8);
            dispatch_moe_down_combine_t1(lw.exp_down, d_block_out + first * kDim);
            return;
        }
        if (fused_gu) {
            dispatch_moe_gu_fused<1>(lw.exp_gate, lw.exp_up, q, scale, n_tokens, 32);
        } else {
            m4::project(lw.exp_gate, q, scale, d_eg, ctrl, d_union, false, nullptr, stream);
            m4::project(lw.exp_up, q, scale, d_eu, ctrl, d_union, false, nullptr, stream);
            qwen4_silu_mul_quant_kernel<<<(n_tokens * 8 * 16 + 7) / 8, 256, 0, stream>>>(d_eg, d_eu, d_ea_q8, d_ea_d,
                                                                                         n_tokens * 8 * 16);
        }
        m4::project(lw.exp_down, d_ea_q8, d_ea_d, d_eo, ctrl, d_union, true, nullptr, stream);

        qwen4_ffn_combine_decode_kernel<<<dim3(kDim / 256, n_tokens), 256, 0, stream>>>(
            d_eo, d_top_w, d_so, d_sh_router, d_block_out + first * kDim, n_tokens);
    }

    enum class MtpFill { Normal, SuffixOnly, BackfillPrompt };

    // Prefill blk.40 (MTP) KV + indexer cache from shifted trunk hidden states (h_{p-1}, token_p).
    // Expects d_tokens[0..n_tokens-1] to hold the current chunk's tokens and trunk_h[0..n_tokens-1]
    // to hold its post-layer-39 res_hc states. Does not touch d_trunk_last or d_argmax.
    void prefill_mtp_kv(Qwen4Slot &   seq,
                        const float * trunk_h,
                        int           base_pos,
                        int           n_tokens,
                        int           tok_off = 0,
                        MtpFill       fill    = MtpFill::Normal) {
        if (!has_mtp_block || !seq.mtp_h || n_tokens <= 0) {
            return;
        }
        const bool use_prev = (base_pos > 0);
        const int  m_count  = use_prev ? n_tokens : (n_tokens - 1);
        const int  m_base   = use_prev ? (base_pos - 1) : 0;
        if (m_count > 0) {
            embed_init_kernel<false><<<dim3(kDim / 256, m_count), 256, 0, stream>>>(
                embedding, d_tokens + tok_off + (use_prev ? 0 : 1), d_z_split, m_count);
            auto * eh_bf16 = reinterpret_cast<uint16_t *>(d_qkv_gate);
            qwen4_mtp_eh_prep_prefill_kernel<<<dim3(kHC, m_count), 256, 0, stream>>>(
                d_z_split, seq.mtp_h, trunk_h, mtp_enorm, mtp_hnorm, eh_bf16, m_count, use_prev, rms_eps);
            dispatch_dense_bf16(mtp_eh_proj, eh_bf16, d_qkv_split, nullptr, m_count * kHC, 0, stream);
            run_hc_mix_prefill(mtp_layer.hc_attn_norm, mtp_layer.hc_attn_down_inject, mtp_layer.hc_attn_up, nullptr,
                               m_count, d_qkv_split);
            dispatch_dense_bf16(mtp_layer.idx_k_proj, d_mixed_bf16, d_idx_k, nullptr, m_count, 0, stream);
            qsa_store_k_kernel<<<m_count, kIdxDim, 0, stream>>>(d_idx_k, seq.mtp_state.idx_k_cache, m_base, m_count);
            dispatch_dense_bf16(mtp_layer.wk, d_mixed_bf16, d_attn_k, nullptr, m_count, 0, stream);
            dispatch_dense_bf16(mtp_layer.wv, d_mixed_bf16, d_attn_v, nullptr, m_count, 0, stream);
            qwen4_kv_store_only_kernel<false><<<dim3(2, m_count), 256, 0, stream>>>(
                d_attn_k, d_attn_v, mtp_layer.k_norm, seq.mtp_state.kc, seq.mtp_state.vc, m_base, nullptr, cfg.capacity,
                m_count, cfg.kv_q8, freq_base, rms_eps);
            const int n_kv = m_base + m_count;
            // Pool only a contiguous history. The first MTP chain after
            // backfill will pool the suffix, including any straddling group.
            if (fill != MtpFill::SuffixOnly && n_kv > kQSATopK + kQSARatio - 1) {
                ensure_qsa_pooled(seq.mtp_state, mtp_layer, n_kv);
            }
            hip_check(hipGetLastError(), "prefill_mtp_kv");
        }
        if (fill == MtpFill::BackfillPrompt) {
            return;  // The suffix already supplied the current hidden row and position.
        }
        hip_check(hipMemcpyAsync(seq.mtp_h, trunk_h + size_t(n_tokens - 1) * kHCDim, kHCDim * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream),
                  "save chunk mtp_h");
        seq.mtp_pos = base_pos + n_tokens - 1;
    }

    // Only sparse prompts defer MTP. Sparse verification never widens
    // beyond eight rows, leaving the rest of the feature buffer free.
    float * save_mtp_prompt(int n) {
        constexpr size_t skip = 8 * 10240;
        assert(skip + size_t(n) * kHCDim <= size_t(prefill_ub) * 10240);
        auto * saved = draft.features + skip;
        // d_res_hc starts at the arena base in both workspace layouts.
        hip_check(hipMemcpyAsync(saved, d_res_hc, size_t(n) * kHCDim * sizeof(float), hipMemcpyDeviceToDevice, stream),
                  "save MTP prompt");
        save_mtp_hidden(slots[0], 0);
        slots[0].mtp_pos = n - 1;
        return saved;
    }

    void restore_mtp_prompt(const float * saved, const std::vector<int32_t> & prompt) {
        PrefillWorkspace workspace(*this);
        hip_check(
            hipMemcpyAsync(d_tokens, prompt.data(), prompt.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream),
            "restore MTP prompt tokens");
        prefill_mtp_kv(slots[0], saved, 0, int(prompt.size()), 0, MtpFill::BackfillPrompt);
    }

    // Within the short GDN scan, keep BF16 projections on continuations
    // as in multi-span prefill. Beyond 64 rows the contiguous scan changes
    // arithmetic, so preserve the original tiny-tail dispatch there.
    static bool use_decode_prefill(int base, int count) { return count <= 4 && (base == 0 || base + count > 64); }

    // Prefill a chunk of `n_tokens` starting at `base_pos`, computing logits for the LAST token if `want_logits`.
    void prefill_chunk(const int32_t * tokens,
                       int             base_pos,
                       int             n_tokens,
                       bool            want_logits,
                       int             slot         = 0,
                       bool            fill_mtp     = false,
                       bool            seed_only    = false,
                       bool            publish_seed = false) {
        auto & states = slots[slot].states;
        if (use_decode_prefill(base_pos, n_tokens)) {
            decode_batch(tokens, base_pos, n_tokens, want_logits, true, slot);
            if (fill_mtp) {
                prefill_mtp_kv(slots[slot], d_trunk_last, base_pos, n_tokens);
            }
            return;
        }
        flush_gdn_ring(slots[slot]);
        PrefillWorkspace workspace(*this);
        PlePending       ple{};
        if (has_ple) {
            const size_t n_rows = size_t(n_tokens) * size_t(ple_n_heads);
            fill_ple_row_ids_single(base_pos, n_tokens, slot, nullptr);
            if (ple_gpu_cache) {
                ple = begin_ple_plan(n_rows, /*write_f32=*/false, /*also_bf16=*/true);
            } else {
                gather_ple_fallback(n_rows, /*write_f32=*/false, /*also_bf16=*/true);
            }
        }
        hip_check(hipMemcpyAsync(d_tokens, tokens, size_t(n_tokens) * sizeof(int32_t), hipMemcpyHostToDevice, stream),
                  "pf tokens h2d");
        embed_init_kernel<true>
            <<<dim3(kDim / 256, n_tokens), 256, 0, stream>>>(embedding, d_tokens, d_res_hc, n_tokens);

        GDNConfig gc{ 16, 32, 128, 4 };
        for (int i = 0; i < n_layers; ++i) {
            const auto & lw = layers[i];
            if (lw.has_ple) {
                if (ple.active) {
                    // Flush Layer 0 onto the GPU queue so host pread overlaps Layer 0 compute.
                    (void) hipStreamQuery(stream);
                    fetch_ple_misses(ple);
                    finish_ple_upload(ple);
                    ple.active = false;
                }
                run_ple(lw, n_tokens, true, true, slot);
            }
            const bool already_normed = (i > 0 && !lw.has_ple);
            // Emit K32 tiles only when every mixed-input reader accepts
            // them. Draft feature taps and attention need row-major X.
            const bool tap            = draft.bank && i >= 20 && i <= 36 && i % 4 == 0;
            const bool packed_mix     = !lw.is_attn && !tap && already_normed && pack_qkv(lw, n_tokens) &&
                                    pack_ba(lw.beta_alpha) && pack_hc(lw.hc_attn_down_inject, lw.hc_attn_up, n_tokens);
            run_hc_mix_prefill(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, d_inject, n_tokens, nullptr,
                               already_normed, packed_mix);
            if (tap) {
                df2::tap<<<n_tokens * 8, 256, 0, stream>>>(d_mixed_bf16, draft.features, (i - 20) / 4);
            }
            if (!lw.is_attn) {
                project_gdn_inputs(lw, n_tokens, packed_mix);
                // The scan can write a whole single-span projection in K-major tiles.
                const bool packed =
                    n_tokens > 64 && lw.ssm_out.type == 8 && lw.ssm_out.cols == 4096 && lw.ssm_out.rows == kDim;
                prefill_gdn_ordered(gc, d_qkv_split, d_z_split, d_alpha_s, d_beta_s, lw.conv_w, lw.dt_bias, lw.decay_a,
                                    lw.ssm_norm, states[i].conv_hist, states[i].gdn_state, nullptr, d_gdn_work,
                                    gdn_work_fl, n_tokens, base_pos, cfg.capacity, rms_eps, stream, d_gdn_out,
                                    /*sigmoid_gate=*/true, packed);
                if (packed && n_tokens >= kPackProjectionRows) {
                    // Z has room for the expanded weights at 2048 rows.
                    // In smaller arenas use the dead QKV tail past block_out.
                    auto * scratch = prefill_ub >= 2048 ? d_z_split : d_qkv_split + prefill_ub * kDim;
                    prefill_fast::project_packed_q8(lw.ssm_out, d_gdn_out, reinterpret_cast<uint16_t *>(scratch),
                                                    d_block_out, n_tokens, stream);
                    hip_check(hipGetLastError(), "project_packed_q8");
                } else if (packed) {
                    const dim3 grid(kDim / 128, (n_tokens + 127) / 128);
                    prefill_fast::dense_bf16_wmma_128x128<8, 0, true, true>
                        <<<grid, 256, 0, stream>>>(lw.ssm_out, d_gdn_out, d_block_out, nullptr, n_tokens);
                } else {
                    dispatch_dense_bf16(lw.ssm_out, d_gdn_out, d_block_out, nullptr, n_tokens, 0, stream);
                }
            } else {
                run_attention(lw, states[i], base_pos, n_tokens, true);
            }
            const bool fuse_next = (i + 1 < n_layers) && !layers[i + 1].has_ple;
            run_ffn_prefill(lw, n_tokens, fuse_next ? &layers[i + 1] : nullptr);
        }

        if (want_logits) {
            hip_check(hipMemcpyAsync(d_trunk_last, d_res_hc + size_t(n_tokens - 1) * kHCDim, kHCDim * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream),
                      "save trunk last");
            // Read the saved final row directly: the predictor below still
            // needs the first row of the unmodified trunk residuals.
            m4::Control ctrl{};
            ctrl.tokens = 1;
            hip_check(hipMemcpyAsync(d_ctrl, &ctrl, sizeof(ctrl), hipMemcpyHostToDevice, stream), "ctrl=1");
            run_hc_mix_decode(output_hc_norm, output_hc_down, output_hc_up, false, false, 1, true, nullptr,
                              d_trunk_last);
            target_head(1, seed_only);
            if (publish_seed) {
                hip_check(hipMemcpyAsync(host_seed, d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, stream),
                          "seed d2h");
                hip_check(hipEventRecord(seed_ready, stream), "record seed");
            }
        }
        if (fill_mtp) {
            prefill_mtp_kv(slots[slot], d_res_hc, base_pos, n_tokens);
        }
    }

    template <int T> void screened_head() {
        screen_target<T>(screen, head, d_mixed_q8, d_mixed_d, d_logits, d_amx_val, d_amx_idx, d_argmax, stream);
    }

    void target_head(int rows, bool greedy_verify = false) {
        if (greedy_verify && rows == 8 && (screen.wide || block_screen.wide)) {
            screen_wide_target(screen.wide ? screen : block_screen, head, d_mixed_q8, d_mixed_d, d_logits, d_amx_val,
                               d_amx_idx, d_argmax, stream);
            return;
        }
        if (greedy_verify && screen.bank.data && rows <= 4 && !screen.wide) {
            switch (rows) {
                case 1:
                    screened_head<1>();
                    break;
                case 2:
                    screened_head<2>();
                    break;
                case 3:
                    screened_head<3>();
                    break;
                case 4:
                    screened_head<4>();
                    break;
            }
            if (screen.list) {
                return;  // Compact rescoring has already reduced the exact survivors.
            }
        } else {
            project_dense(head, d_mixed_q8, d_mixed_d, d_logits, rows);
        }
        qwen4_argmax_stage1_kernel<<<dim3(kHeadParts, rows), 256, 0, stream>>>(d_logits, d_amx_val, d_amx_idx, vocab);
        qwen4_argmax_stage2_kernel<<<rows, 256, 0, stream>>>(d_amx_val, d_amx_idx, d_argmax, kHeadParts);
    }

    // Emit the full 40-layer Qwen 4 decode body + logits + argmax onto `stream` (graph-capture-safe!).
    void emit_decode_body(int                base_pos,
                          int                n_tokens,
                          bool               want_logits,
                          bool               commit_state,
                          int                slot,
                          const DecodeTile * tile         = nullptr,
                          bool               deferred_gdn = false,
                          hipGraphExec_t *   prefix       = nullptr) {
        auto & states = slots[slot].states;
        embed_init_kernel<true>
            <<<dim3(kDim / 256, n_tokens), 256, 0, stream>>>(embedding, d_tokens, d_res_hc, n_tokens);
        for (int i = 0; i < n_layers; ++i) {
            const auto & lw = layers[i];
            if (i == 1 && prefix) {
                // Layer zero has published the raw residual. PLE consumes it
                // in the suffix, after the stream-ordered cache upload.
                hipGraph_t graph = nullptr;
                hip_check(hipStreamEndCapture(stream, &graph), "end prefix");
                hip_check(hipGraphInstantiate(prefix, graph, nullptr, nullptr, 0), "instantiate prefix");
                (void) hipGraphDestroy(graph);
                hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "begin suffix");
            }
            if (lw.has_ple) {
                run_ple(lw, n_tokens, false, commit_state, slot, tile, deferred_gdn);
            }
            const bool combine = (i > 0 && !lw.has_ple);
            // GDN projections use only Q8. Keep FP32 for attention and every live draft tap.
            const bool tap     = draft.bank && i >= 20 && i <= 36 && i % 4 == 0;
            run_hc_mix_decode(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, true, combine, n_tokens,
                              lw.is_attn || tap);
            if (tap) {
                df2::tap<<<n_tokens * 8, 256, 0, stream>>>(d_mixed, draft.features, (i - 20) / 4);
            }

            if (!lw.is_attn) {
                const int  gdn_ord  = states[i].gdn_ordinal;
                const bool use_cap  = deferred_gdn && d_cap_qkv_gate != nullptr;
                float *    qkv_buf  = use_cap ? (d_cap_qkv_gate + size_t(gdn_ord) * decode_rows * 12288) : d_qkv_gate;
                float *    conv_buf = use_cap ? (d_cap_conv_out + size_t(gdn_ord) * decode_rows * 8192) : d_qkv_split;
                float *    ba_buf   = use_cap ? (d_cap_ba + size_t(gdn_ord) * decode_rows * 64) : d_ba;

                const bool verify_conv =
                    !tile && deferred_gdn && n_tokens <= 4 && lw.qkv_gate.type == 8 && lw.beta_alpha.type == 8;
                if (lw.qkv_gate.type != 8 || lw.beta_alpha.type != 8 || n_tokens > 16) {
                    project_dense(lw.qkv_gate, d_mixed_q8, d_mixed_d, qkv_buf, n_tokens);
                    project_dense(lw.beta_alpha, d_mixed_q8, d_mixed_d, ba_buf, n_tokens);
                } else if (n_tokens > 4) {
                    m4::project_gdn(lw.qkv_gate, lw.beta_alpha, d_mixed_q8, d_mixed_d, qkv_buf, ba_buf, n_tokens,
                                    stream);
                } else {
                    auto launch = [&](auto width) {
                        constexpr int T = decltype(width)::value;
                        if (verify_conv) {
                            qwen4_gdn_verify_q8_kernel<T><<<64 + (4096 + 64) / 16, 512, 0, stream>>>(
                                lw.qkv_gate.data, lw.beta_alpha.data, d_mixed_q8, d_mixed_d, lw.conv_w,
                                states[i].conv_hist, qkv_buf, ba_buf, conv_buf, rms_eps);
                        } else {
                            qwen4_q8_gemv_kernel<T, true><<<(12288 + 64) / 4, 128, 0, stream>>>(
                                lw.qkv_gate, d_mixed_q8, d_mixed_d, qkv_buf, lw.beta_alpha, ba_buf);
                        }
                    };
                    switch (n_tokens) {
                        case 1:
                            launch(std::integral_constant<int, 1>{});
                            break;
                        case 2:
                            launch(std::integral_constant<int, 2>{});
                            break;
                        case 3:
                            launch(std::integral_constant<int, 3>{});
                            break;
                        case 4:
                            launch(std::integral_constant<int, 4>{});
                            break;
                    }
                }
                if (tile && tile->spec_spans) {
                    GDNMultiSpan ms{};
                    for (int s = 0; s < tile->n_spec_spans; ++s) {
                        const auto & sp  = tile->spec_spans[s];
                        const auto & st  = sp.seq->states[i];
                        ms.conv_hist[s]  = st.conv_hist;
                        ms.gdn_state[s]  = st.gdn_state;
                        ms.ring_k[s]     = st.ring.ring_k;
                        ms.ring_v[s]     = st.ring.ring_v;
                        ms.ring_gb[s]    = st.ring.ring_gb;
                        ms.ring_cnt[s]   = st.ring.ring_cnt;
                        ms.row_offset[s] = sp.row_offset;
                        ms.rows[s]       = sp.rows;
                    }
                    qwen4_gdn_conv_norm_kernel<<<dim3(64, tile->n_spec_spans), 128, 0, stream>>>(
                        qkv_buf, lw.conv_w, ms, nullptr, conv_buf, 0, false, rms_eps);
                    qwen4_gdn_recur_sigmoid_quant_kernel<<<dim3(32, tile->n_spec_spans), 512, 0, stream>>>(
                        conv_buf, qkv_buf, ba_buf, lw.dt_bias, lw.decay_a, lw.ssm_norm, ms, nullptr, d_out4k_q8,
                        d_out4k_d, 0, false, rms_eps);
                } else if (tile) {
                    GDNHistories conv{}, gdn{};
                    for (int r = 0; r < n_tokens; ++r) {
                        const auto & st = tile->sequences[r]->states[i];
                        conv.rows[r]    = st.conv_hist;
                        gdn.rows[r]     = st.gdn_state;
                        gdn.ring_k[r]   = st.ring.ring_k;
                        gdn.ring_v[r]   = st.ring.ring_v;
                        gdn.ring_gb[r]  = st.ring.ring_gb;
                        gdn.ring_cnt[r] = st.ring.ring_cnt;
                    }
                    qwen4_gdn_conv_norm_kernel<<<dim3(64, n_tokens), 128, 0, stream>>>(
                        qkv_buf, lw.conv_w, conv, nullptr, conv_buf, 1, true, rms_eps);
                    qwen4_gdn_recur_sigmoid_quant_kernel<<<dim3(32, n_tokens), 512, 0, stream>>>(
                        conv_buf, qkv_buf, ba_buf, lw.dt_bias, lw.decay_a, lw.ssm_norm, gdn, nullptr, d_out4k_q8,
                        d_out4k_d, 1, true, rms_eps);
                } else if (n_tokens > 8) {
                    // A single forecast can span the whole tile. The committed
                    // prefix still uses the ordinary ring overflow path.
                    qwen4_gdn_conv_norm_kernel<16><<<64, 128, 0, stream>>>(qkv_buf, lw.conv_w, states[i].conv_hist,
                                                                           nullptr, conv_buf, n_tokens, false, rms_eps);
                    qwen4_gdn_recur_sigmoid_quant_kernel<16><<<32, 512, 0, stream>>>(
                        conv_buf, qkv_buf, ba_buf, lw.dt_bias, lw.decay_a, lw.ssm_norm, states[i].gdn_state, nullptr,
                        d_out4k_q8, d_out4k_d, n_tokens, false, rms_eps, states[i].ring);
                } else if (n_tokens > 4) {
                    const bool upd = commit_state && !deferred_gdn;
                    qwen4_gdn_conv_norm_kernel<8><<<64, 128, 0, stream>>>(qkv_buf, lw.conv_w, states[i].conv_hist,
                                                                          nullptr, conv_buf, n_tokens, upd, rms_eps);
                    qwen4_gdn_recur_sigmoid_quant_kernel<8><<<32, 512, 0, stream>>>(
                        conv_buf, qkv_buf, ba_buf, lw.dt_bias, lw.decay_a, lw.ssm_norm, states[i].gdn_state, nullptr,
                        d_out4k_q8, d_out4k_d, n_tokens, upd, rms_eps, states[i].ring);
                } else {
                    const bool upd = commit_state && !deferred_gdn;
                    if (!verify_conv) {
                        qwen4_gdn_conv_norm_kernel<<<64, 128, 0, stream>>>(qkv_buf, lw.conv_w, states[i].conv_hist,
                                                                           nullptr, conv_buf, n_tokens, upd, rms_eps);
                    }
                    qwen4_gdn_recur_sigmoid_quant_kernel<4, 1024><<<32, 1024, 0, stream>>>(
                        conv_buf, qkv_buf, ba_buf, lw.dt_bias, lw.decay_a, lw.ssm_norm, states[i].gdn_state, nullptr,
                        d_out4k_q8, d_out4k_d, n_tokens, upd, rms_eps, states[i].ring);
                }
                project_block_output(lw.ssm_out, n_tokens);
            } else {
                const bool fork_index = !tile && want_logits && deferred_gdn && n_tokens >= 2 && n_tokens <= 4 &&
                                        lw.wq.type == 8 && lw.wk.type == 8 && lw.wv.type == 8;
                run_attention(lw, states[i], base_pos, n_tokens, false, tile, i, nullptr, fork_index);
            }

            run_hc_mix_decode(lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up, true, true, n_tokens);
            run_ffn_decode(lw, n_tokens, !tile && want_logits && deferred_gdn);

            // PLE needs the raw update. Without logits there is no head to publish it.
            if (i + 1 == n_layers ? !want_logits : layers[i + 1].has_ple) {
                hc_combine_norm_quant_kernel<<<dim3(kHC, n_tokens), 256, 0, stream>>>(
                    d_res_hc, d_block_out, d_inject, nullptr, nullptr, nullptr, nullptr, nullptr, n_tokens, rms_eps);
            }
        }

        if (want_logits) {
            // Publish every verification row: commit may select any accepted prefix.
            run_hc_mix_decode(output_hc_norm, output_hc_down, output_hc_up, false, true, n_tokens, false, d_trunk_last);
            // Only deferred speculative graphs consume just winner IDs.
            target_head(n_tokens, deferred_gdn);
        } else {
            hip_check(hipMemcpyAsync(d_trunk_last, d_res_hc, size_t(n_tokens) * kHCDim * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream),
                      "save trunk res_hc");
        }
    }

    // Decode one verification span or a packed tile of up to sixteen rows.
    void decode_batch(const int32_t *    tokens,
                      int                base_pos,
                      int                n_tokens,
                      bool               want_logits,
                      bool               commit_state,
                      int                slot         = 0,
                      const DecodeTile * tile         = nullptr,
                      TileGraph *        cached       = nullptr,
                      bool               deferred_gdn = false) {
        m4::Control ctrl{};
        ctrl.tokens = (n_tokens - 1) % 4 + 1;
        hip_check(hipMemcpyAsync(d_ctrl, &ctrl, sizeof(ctrl), hipMemcpyHostToDevice, stream), "ctrl h2d");
        int positions[kMaxARRows];
        if (!tile) {
            const bool wide = (n_tokens == 12 || n_tokens == 16) && deferred_gdn && !commit_state && slot == 0 &&
                              base_pos + n_tokens < kQSATopK + kQSARatio;
            if (n_tokens > int(decode_rows) || (n_tokens > 4 && (!draft.bank || (n_tokens > 8 && !wide)))) {
                throw std::invalid_argument("invalid verification width");
            }
            for (int r = 0; r < n_tokens; ++r) {
                positions[r] = base_pos + r;
            }
        }
        hip_check(hipMemcpyAsync(d_attn_base, tile ? tile->positions : positions, sizeof(int) * n_tokens,
                                 hipMemcpyHostToDevice, stream),
                  "base h2d");
        hip_check(hipMemcpyAsync(d_tokens, tokens, size_t(n_tokens) * sizeof(int32_t), hipMemcpyHostToDevice, stream),
                  "dec tokens h2d");
        // A dense verification graph may replay with either hits or misses.
        // The split must stay fixed for the lifetime of each graph.
        const bool is_sparse = !tile && (base_pos + n_tokens > kQSATopK + kQSARatio - 1);
        const bool graphable = want_logits && (commit_state || deferred_gdn) && n_tokens >= 1 &&
                               n_tokens <= kMaxARRows && (!tile || cached);
        hipGraphExec_t * prefix = nullptr;
        if (graphable && deferred_gdn && ple_gpu_cache && !layers[0].has_ple && layers[1].has_ple) {
            if (tile && cached) {
                prefix = &cached->prefix;
            } else if (!tile && !is_sparse && cfg.parallel == 1) {
                prefix = &spec_prefix[n_tokens - 1];
            }
        }
        PlePending pending{};
        if (prefix) {
            fill_ple_row_ids_single(base_pos, n_tokens, slot, tile);
            pending = begin_ple_plan(size_t(n_tokens) * ple_n_heads, true, false);
        } else if (has_ple) {
            gather_ple_upload(base_pos, n_tokens, false, slot, tile);
        }

        if (is_sparse) {
            auto & states = slots[slot].states;
            for (int i = 0; i < n_layers; ++i) {
                if (layers[i].is_attn) {
                    ensure_qsa_pooled(states[i], layers[i], base_pos);
                }
            }
        }

        if (graphable) {
            if (!tile && slot) {
                const uint64_t key = (deferred_gdn ? (1ull << 18) : 0ull) | (is_sparse ? (1ull << 17) : (1ull << 16)) |
                                     (uint64_t(slot) << 3) | uint64_t(n_tokens);
                cached = graph_for(key);
            }
            hipGraphExec_t & exec =
                cached       ? cached->exec :
                deferred_gdn ? (is_sparse ? spec_qsa_graph_exec[n_tokens - 1] : spec_graph_exec[n_tokens - 1]) :
                               (is_sparse ? qsa_graph_exec[n_tokens - 1] : graph_exec[n_tokens - 1]);
            if (!exec) {
                hipGraph_t graph = nullptr;
                hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "qwen4 graph begin");
                emit_decode_body(is_sparse ? (kQSATopK + kQSARatio) : 0, n_tokens, true, commit_state, slot, tile,
                                 deferred_gdn, prefix);
                hip_check(hipStreamEndCapture(stream, &graph), "qwen4 graph end");
                hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "qwen4 graph instantiate");
                (void) hipGraphDestroy(graph);
            }
            if (prefix) {
                hip_check(hipGraphLaunch(*prefix, stream), "launch prefix");
                if (pending.miss_count) {
                    // Submit the prefix before blocking in the host reader.
                    auto status = hipStreamQuery(stream);
                    if (status != hipErrorNotReady) {
                        hip_check(status, "prefix query");
                    }
                    fetch_ple_misses(pending);
                }
                finish_ple_upload(pending);
            }
            hip_check(hipGraphLaunch(exec, stream), "qwen4 graph launch");
            if (is_sparse) {
                auto & states = slots[slot].states;
                for (int i = 0; i < n_layers; ++i) {
                    if (layers[i].is_attn) {
                        states[i].pooled_blks = std::max(states[i].pooled_blks, (base_pos + n_tokens) / kQSARatio);
                    }
                }
            }
            if (!deferred_gdn && commit_state) {
                if (tile && !tile->spec_spans) {
                    for (int r = 0; r < n_tokens; ++r) {
                        tile->sequences[r]->ring_dirty = false;
                    }
                } else if (!tile) {
                    slots[slot].ring_dirty = false;
                }
            }
            return;
        }
        emit_decode_body(base_pos, n_tokens, want_logits, commit_state, slot, tile, deferred_gdn);
        if (is_sparse && (commit_state || deferred_gdn)) {
            auto & states = slots[slot].states;
            for (int i = 0; i < n_layers; ++i) {
                if (layers[i].is_attn) {
                    states[i].pooled_blks = std::max(states[i].pooled_blks, (base_pos + n_tokens) / kQSARatio);
                }
            }
        }
        if (!deferred_gdn && commit_state) {
            if (tile && !tile->spec_spans) {
                for (int r = 0; r < n_tokens; ++r) {
                    tile->sequences[r]->ring_dirty = false;
                }
            } else if (!tile) {
                slots[slot].ring_dirty = false;
            }
        }
    }

    void project_mtp_eh(float * out) {
        if (mtp_eh_proj.type == 13) {
            draft_eh_q5_kernel<<<kDim / 4, 128, 0, stream>>>(mtp_eh_proj, d_mtp_eh_q8, d_mtp_eh_d, out);
        } else {
            m4::project(mtp_eh_proj, d_mtp_eh_q8, d_mtp_eh_d, out, d_ctrl4, nullptr, false, nullptr, stream);
        }
    }

    void packed_eh(DraftInputs inputs, int n) {
        qwen4_mtp_eh_prep_kernel<true><<<dim3(kHC, n), 256, 0, stream>>>(
            nullptr, nullptr, mtp_enorm, mtp_hnorm, d_mtp_eh_q8, d_mtp_eh_d, rms_eps, embedding, d_tokens, inputs);
        draft_eh_q5_kernel<true><<<dim3(kDim / 4, n), 128, 0, stream>>>(mtp_eh_proj, d_mtp_eh_q8, d_mtp_eh_d, d_res_hc);
    }

    // Only the four canonical two-row spans use this graph. The accepted proposal is
    // still in the odd token row. Its predictor position equals the target anchor's
    // position, and its input is that anchor's verified hidden state, not the bonus.
    void packed_kv_fill(int mask) {
        auto & exec = draft_graph_for((1ull << 63) | mask)->exec;
        if (!exec) {
            DraftInputs inputs{};
            int         n = 0;
            for (int i = 0; i < 4; i++) {
                if (mask & (1 << i)) {
                    inputs.token_row[n] = 2 * i + 1;
                    inputs.hidden[n++]  = d_trunk_last + 2 * i * kHCDim;
                }
            }
            hipGraph_t g = nullptr;
            hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "packed fill begin");
            packed_eh(inputs, n);
            hc_decode_norm_kernel<false><<<dim3(kHC, n), 512, 0, stream>>>(
                d_res_hc, nullptr, nullptr, mtp_layer.hc_attn_norm, d_xn, d_xn_q8, d_xn_d, rms_eps);
            auto project = [&](auto rows) {
                constexpr int N    = decltype(rows)::value;
                auto          down = mtp_layer.hc_attn_down_inject;
                draft_q5_kernel<kHCDim, 1, N><<<down.rows / 4, 128, 0, stream>>>(d_xn_q8, d_xn_d, down, d_lo_inj);
                hc_post_up_q8_kernel<N, true><<<kDim / 32, 256, 0, stream>>>(
                    mtp_layer.hc_attn_up, d_lo_inj, down.rows, nullptr, d_xn, d_mixed, d_mixed_q8, d_mixed_d);
                project_bf16(mtp_layer.idx_k_proj, d_mixed, d_idx_k, N);
                draft_q5_kernel<kDim, 2, N>
                    <<<256, 128, 0, stream>>>(d_mixed_q8, d_mixed_d, mtp_layer.wk, d_attn_k, mtp_layer.wv, d_attn_v);
            };
            switch (n) {
                case 1:
                    project(std::integral_constant<int, 1>{});
                    break;
                case 2:
                    project(std::integral_constant<int, 2>{});
                    break;
                case 3:
                    project(std::integral_constant<int, 3>{});
                    break;
                case 4:
                    project(std::integral_constant<int, 4>{});
                    break;
            }
            for (int r = 0; r < n; r++) {
                const int anchor = inputs.token_row[r] - 1;
                auto &    st     = slots[anchor / 2].mtp_state;
                qsa_store_k_dev_kernel<<<1, kIdxDim, 0, stream>>>(d_idx_k + r * kIdxDim, st.idx_k_cache,
                                                                  d_attn_base + anchor, 1);
                qwen4_kv_store_only_kernel<true><<<dim3(2, 1), 256, 0, stream>>>(
                    d_attn_k + r * 512, d_attn_v + r * 512, mtp_layer.k_norm, st.kc, st.vc, 0, d_attn_base + anchor,
                    cfg.capacity, 1, cfg.kv_q8, freq_base, rms_eps);
            }
            hip_check(hipStreamEndCapture(stream, &g), "packed fill end");
            hip_check(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0), "packed fill instantiate");
            (void) hipGraphDestroy(g);
        }
        hip_check(hipGraphLaunch(exec, stream), "packed fill launch");
    }

    // Graphed KV-only catch-up for blk.40 on full speculative acceptance (skips Q/attn/Wo/FFN/head).
    void run_mtp_kv_fill(Qwen4Slot & seq, int32_t token_id, int pos) {
        hip_check(hipMemcpyAsync(d_tokens, &token_id, sizeof(int32_t), hipMemcpyHostToDevice, stream), "mtp kv tok");
        hip_check(hipMemcpyAsync(d_attn_base, &pos, sizeof(int), hipMemcpyHostToDevice, stream), "mtp kv pos");
        if (!seq.kv_fill_graph) {
            hipGraph_t g = nullptr;
            hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtp kv graph begin");
            embed_init_kernel<false><<<dim3(kDim / 256, 1), 256, 0, stream>>>(embedding, d_tokens, d_mtp_emb, 1);
            qwen4_mtp_eh_prep_kernel<<<kHC, 256, 0, stream>>>(d_mtp_emb, seq.mtp_h, mtp_enorm, mtp_hnorm, d_mtp_eh_q8,
                                                              d_mtp_eh_d, rms_eps);
            project_mtp_eh(d_res_hc);
            hip_check(hipMemcpyAsync(d_ctrl, d_ctrl1, sizeof(m4::Control), hipMemcpyDeviceToDevice, stream),
                      "mtp kv c1");
            run_hc_mix_decode(mtp_layer.hc_attn_norm, mtp_layer.hc_attn_down_inject, mtp_layer.hc_attn_up, false, false,
                              1);
            project_bf16(mtp_layer.idx_k_proj, d_mixed, d_idx_k, 1);
            qsa_store_k_dev_kernel<<<1, kIdxDim, 0, stream>>>(d_idx_k, seq.mtp_state.idx_k_cache, d_attn_base, 1);
            if (mtp_layer.wk.type == 13 && mtp_layer.wv.type == 13) {
                draft_q5_kernel<kDim, 2><<<256, 128, 0, stream>>>(d_mixed_q8, d_mixed_d, mtp_layer.wk, d_attn_k,
                                                                  mtp_layer.wv, d_attn_v);
            } else {
                project_dense(mtp_layer.wk, d_mixed_q8, d_mixed_d, d_attn_k, 1);
                project_dense(mtp_layer.wv, d_mixed_q8, d_mixed_d, d_attn_v, 1);
            }
            qwen4_kv_store_only_kernel<true><<<dim3(2, 1), 256, 0, stream>>>(
                d_attn_k, d_attn_v, mtp_layer.k_norm, seq.mtp_state.kc, seq.mtp_state.vc, 0, d_attn_base, cfg.capacity,
                1, cfg.kv_q8, freq_base, rms_eps);
            hip_check(hipStreamEndCapture(stream, &g), "mtp kv graph end");
            hip_check(hipGraphInstantiate(&seq.kv_fill_graph, g, nullptr, nullptr, 0), "mtp kv graph inst");
            (void) hipGraphDestroy(g);
        }
        hip_check(hipGraphLaunch(seq.kv_fill_graph, stream), "mtp kv graph launch");
    }

    int draft_history_rows() const { return cfg.draft_vocab_limit == 32768 ? 512 : 0; }

    void emit_mtp_hidden(Qwen4Slot & seq, int d, int host_pos, float * snapshot) {
        embed_init_kernel<false><<<dim3(kDim / 256, 1), 256, 0, stream>>>(embedding, d_tokens + d, d_mtp_emb, 1);
        qwen4_mtp_eh_prep_kernel<<<kHC, 256, 0, stream>>>(d_mtp_emb, seq.mtp_h, mtp_enorm, mtp_hnorm, d_mtp_eh_q8,
                                                          d_mtp_eh_d, rms_eps);
        project_mtp_eh(d_res_hc);
        hip_check(hipMemcpyAsync(d_ctrl, d_ctrl1, sizeof(m4::Control), hipMemcpyDeviceToDevice, stream), "mtp c1");
        run_hc_mix_decode(mtp_layer.hc_attn_norm, mtp_layer.hc_attn_down_inject, mtp_layer.hc_attn_up, true, false, 1);
        run_attention(mtp_layer, seq.mtp_state, host_pos, 1, false, nullptr, 0, d_attn_base + d);
        run_hc_mix_decode(mtp_layer.hc_ffn_norm, mtp_layer.hc_ffn_down_inject, mtp_layer.hc_ffn_up, true, true, 1);
        run_ffn_decode(mtp_layer, 1);
        run_hc_mix_decode(mtp_hc_head_norm, mtp_hc_head_down, mtp_hc_head_up, false, true, 1, false, snapshot);
    }

    // Run up to `depth` chained blk.40 MTP draft steps on GPU.
    // Returns the actual number of drafted tokens (1..depth), stopping early when
    // cfg.mtp_min_prob > 0 and a draft token's softmax probability drops below the floor.
    int run_mtp_chain(Qwen4Slot & seq,
                      int32_t     seed_token,
                      int         start_pos,
                      int         depth,
                      int         head_rows_limit,
                      int32_t *   out_drafts,
                      int         logit_row = -1,
                      DraftBudget budget    = DraftBudget::Off,
                      MtpGap      gap       = {}) {
        if (depth <= 0) {
            return 0;
        }
        int positions[4]{};
        for (int d = 0; d < depth; ++d) {
            positions[d] = start_pos + d;
        }
        hip_check(hipMemcpyAsync(d_tokens, &seed_token, sizeof(int32_t), hipMemcpyHostToDevice, stream),
                  "mtp seed h2d");
        hip_check(hipMemcpyAsync(d_attn_base, positions, size_t(depth) * sizeof(int), hipMemcpyHostToDevice, stream),
                  "mtp pos h2d");

        Matrix hmat = head;
        if (head_rows_limit > 0 && head_rows_limit < vocab) {
            hmat = slice_rows(head, 0, head_rows_limit);
        }
        const bool contextual = logit_row >= 0 && d_draft_ids;
        int        prefix     = hmat.rows;
        if (contextual) {
            // Each bucket saves up to 31 rows. Keep exactly the requested total,
            // reading the last committed target distribution before drafting overwrites it.
            const int recent  = draft_history_rows();
            const int buckets = (vocab - hmat.rows + recent + 30) / 31;
            prefix -= buckets + recent;
            qwen4_draft_ids<<<(buckets + 7) / 8, 256, 0, stream>>>(d_logits + size_t(logit_row) * vocab, d_draft_ids,
                                                                   prefix, vocab);
            if (recent) {
                // Preserve copy candidates even when their previous target score was low.
                // Fixed width keeps the same graph across prompt lengths and rollbacks.
                const int count = std::min(recent, int(seq.token_history.size()));
                auto *    tail  = d_draft_ids + buckets;
                hip_check(hipMemcpyAsync(tail, seq.token_history.data() + seq.token_history.size() - count,
                                         count * sizeof(int32_t), hipMemcpyHostToDevice, stream),
                          "mtp recent ids");
                if (count < recent) {
                    hip_check(hipMemsetAsync(tail + count, 0, (recent - count) * sizeof(int32_t), stream), "mtp pad");
                }
            }
        }
        // The sequential graphs are separate from fixed chains. Their
        // solo head uses only the first of eight rows of argmax scratch.
        // Only the compact head needs the extra IDs. The full-vocabulary
        // handoff already scores them and uses a different graph key.
        const bool extend = adaptive_block && vocab == 248320 && budget == DraftBudget::Sequential && depth >= 2 &&
                            head_rows_limit == mtp_q4_head.prefix_rows && !contextual;
        RecentDraft recent;
        if (extend) {
            recent = recent_draft(seq.token_history, seed_token);
            hip_check(hipMemcpyAsync(d_amx_idx + mtp_q4_head.chunks(), recent.data(), sizeof(recent),
                                     hipMemcpyHostToDevice, stream),
                      "recent proposal IDs");
        }
        auto emit_step = [&](int d, int host_pos, bool compute_prob) {
            emit_mtp_hidden(seq, d, host_pos, seq.mtp_h);
            if (draft_extension.data && head_rows_limit > mtp_q4_head.prefix_rows) {
                auto extra = draft_extension;
                extra.rows = head_rows_limit - mtp_q4_head.prefix_rows;
                dispatch_extended_draft(mtp_q4_head, extra, d_mixed_q8, d_mixed_d, extension_values, extension_ids,
                                        d_tokens + d + 1, stream);
            } else if (mtp_q4_head.data && !contextual && head_rows_limit == mtp_q4_head.prefix_rows) {
                if (extend && compute_prob) {
                    const int n = mtp_q4_head.chunks();
                    qwen4_mtp_q4_0_head_argmax_kernel<1, true>
                        <<<n, 256, 0, stream>>>(mtp_q4_head, d_mixed_q8, d_mixed_d, d_amx_val, d_amx_idx, d_amx_sum);
                    recent_draft_parts<<<recent.size() / 4, 128, 0, stream>>>(
                        head, d_mixed_q8, d_mixed_d, d_amx_idx + n, d_amx_val + n, d_amx_sum + n);
                    qwen4_argmax_stage2_kernel<true><<<1, 256, 0, stream>>>(
                        d_amx_val, d_amx_idx, d_tokens + d + 1, n + recent.size(), d_amx_sum, d_draft_prob + d);
                } else if (compute_prob) {
                    dispatch_mtp_q4_0_head_argmax<true>(mtp_q4_head, d_mixed_q8, d_mixed_d, d_amx_val, d_amx_idx,
                                                        d_amx_sum, d_tokens + d + 1, d_draft_prob + d, 1, stream);
                } else {
                    dispatch_mtp_q4_0_head_argmax<false>(mtp_q4_head, d_mixed_q8, d_mixed_d, d_amx_val, d_amx_idx,
                                                         nullptr, d_tokens + d + 1, nullptr, 1, stream);
                }
            } else {
                if (head_rows_limit == vocab && adaptive_block && screen.three_bit && !contextual) {
                    // Approximate scores are for proposing only. The target
                    // still verifies the selected IDs with its ordinary head.
                    hip_check(mtp_filter_scores(static_cast<const unsigned char *>(screen.bank.data), d_mixed_q8,
                                                d_mixed_d, d_logits, vocab, gap.begin, gap.end, stream),
                              "mask inactive MTP logits");
                } else if (contextual) {
                    qwen4_q6k_gemv_kernel<1, true><<<(hmat.rows + 3) / 4, 128, 0, stream>>>(
                        hmat, d_mixed_q8, d_mixed_d, d_logits, d_draft_ids, prefix);
                } else {
                    project_dense(hmat, d_mixed_q8, d_mixed_d, d_logits, 1);
                }
                if (compute_prob) {
                    qwen4_argmax_stage1_kernel<true><<<128, 256, 0, stream>>>(d_logits, d_amx_val, d_amx_idx, hmat.rows,
                                                                              contextual ? d_draft_ids : nullptr,
                                                                              prefix, d_amx_sum);
                    qwen4_argmax_stage2_kernel<true><<<1, 256, 0, stream>>>(d_amx_val, d_amx_idx, d_tokens + d + 1, 128,
                                                                            d_amx_sum, d_draft_prob + d);
                } else {
                    qwen4_argmax_stage1_kernel<false><<<128, 256, 0, stream>>>(
                        d_logits, d_amx_val, d_amx_idx, hmat.rows, contextual ? d_draft_ids : nullptr, prefix);
                    qwen4_argmax_stage2_kernel<false>
                        <<<1, 256, 0, stream>>>(d_amx_val, d_amx_idx, d_tokens + d + 1, 128);
                }
            }
        };

        const bool is_sparse = (start_pos + depth > kQSATopK + kQSARatio - 1);
        if (is_sparse) {
            ensure_qsa_pooled(seq.mtp_state, mtp_layer, start_pos);
        }
        if (seq.draft_limit != head_rows_limit || seq.contextual != contextual || seq.draft_gap.begin != gap.begin ||
            seq.draft_gap.end != gap.end) {
            seq.draft_gap  = gap;
            seq.contextual = contextual;
            for (auto & g : seq.draft_chain) {
                if (g) {
                    (void) hipGraphExecDestroy(g);
                    g = nullptr;
                }
            }
            for (auto & g : seq.draft_chain_qsa) {
                if (g) {
                    (void) hipGraphExecDestroy(g);
                    g = nullptr;
                }
            }
            for (auto & g : seq.draft_step) {
                if (g) {
                    (void) hipGraphExecDestroy(g);
                    g = nullptr;
                }
            }
            for (auto & g : seq.draft_step_qsa) {
                if (g) {
                    (void) hipGraphExecDestroy(g);
                    g = nullptr;
                }
            }
            seq.draft_limit = head_rows_limit;
        }

        // The explicit probability floor is disabled, so its step graph slots
        // are available. Keep the paired opt-in graph distinct across requests.
        if (budget != DraftBudget::Off && depth >= 2) {
            float       probs[3]{};
            const bool  paired = budget == DraftBudget::Pair;
            const float floor  = paired ? 0.5f : 0.4f;
            for (int end = paired ? 2 : 1; end <= depth; ++end) {
                const int first = paired && end == 2 ? 0 : end - 1;
                auto &    exec  = (is_sparse ? seq.draft_step_qsa : seq.draft_step)[end - first == 2 ? 3 : first];
                if (!exec) {
                    hipGraph_t g = nullptr;
                    hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "budget graph begin");
                    for (int d = first; d < end; ++d) {
                        emit_step(d, is_sparse ? (kQSATopK + kQSARatio) : 0, true);
                    }
                    hip_check(hipStreamEndCapture(stream, &g), "budget graph end");
                    hip_check(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0), "budget graph instantiate");
                    (void) hipGraphDestroy(g);
                }
                hip_check(hipGraphLaunch(exec, stream), "budget launch");
                hip_check(hipMemcpyAsync(out_drafts + first, d_tokens + first + 1, (end - first) * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream),
                          "budget ids");
                hip_check(hipMemcpyAsync(probs + first, d_draft_prob + first, (end - first) * sizeof(float),
                                         hipMemcpyDeviceToHost, stream),
                          "budget probabilities");
                hip_check(hipStreamSynchronize(stream), "budget sync");
                const int keep = verification_prefix(probs, end, floor);
                const bool skip_third = extend && !is_sparse && end == 2 && !launch_third(probs[0], probs[1]);
                if (keep < end || end == depth || (end == 1 && !(probs[0] >= floor)) || skip_third) {
                    if (is_sparse) {
                        // Catch-up can overwrite the first discarded key with a
                        // verified hidden state. Re-pool its block on next use.
                        seq.mtp_state.pooled_blks = (start_pos + keep) / kQSARatio;
                    }
                    return keep;
                }
            }
        }

        if (cfg.mtp_min_prob > 0.0f && depth >= 2) {
            int drafted = 0;
            for (int d = 0; d < depth; ++d) {
                const bool need_prob = (d + 1 < depth);
                auto &     exec      = is_sparse ? seq.draft_step_qsa[d] : seq.draft_step[d];
                if (!exec) {
                    hipGraph_t g = nullptr;
                    hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtp step graph begin");
                    emit_step(d, is_sparse ? (kQSATopK + kQSARatio) : 0, d < 2);
                    hip_check(hipStreamEndCapture(stream, &g), "mtp step graph end");
                    hip_check(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0), "mtp step graph inst");
                    (void) hipGraphDestroy(g);
                }
                hip_check(hipGraphLaunch(exec, stream), "mtp step graph launch");
                float prob = 1.0f;
                hip_check(
                    hipMemcpyAsync(out_drafts + d, d_tokens + d + 1, sizeof(int32_t), hipMemcpyDeviceToHost, stream),
                    "mtp step tok d2h");
                if (need_prob) {
                    hip_check(hipMemcpyAsync(&prob, d_draft_prob + d, sizeof(float), hipMemcpyDeviceToHost, stream),
                              "mtp step prob d2h");
                }
                hip_check(hipStreamSynchronize(stream), "mtp step sync");
                drafted = d + 1;
                if (need_prob && prob < cfg.mtp_min_prob) {
                    break;
                }
            }
            if (is_sparse) {
                seq.mtp_state.pooled_blks = std::max(seq.mtp_state.pooled_blks, (start_pos + drafted) / kQSARatio);
            }
            return drafted;
        }

        auto & exec = is_sparse ? seq.draft_chain_qsa[depth - 1] : seq.draft_chain[depth - 1];
        if (!exec) {
            hipGraph_t g = nullptr;
            hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtp chain graph begin");
            for (int d = 0; d < depth; ++d) {
                emit_step(d, is_sparse ? (kQSATopK + kQSARatio) : 0, false);
            }
            hip_check(hipStreamEndCapture(stream, &g), "mtp chain graph end");
            hip_check(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0), "mtp chain graph inst");
            (void) hipGraphDestroy(g);
        }
        hip_check(hipGraphLaunch(exec, stream), "mtp chain graph launch");
        if (is_sparse) {
            seq.mtp_state.pooled_blks = std::max(seq.mtp_state.pooled_blks, (start_pos + depth) / kQSARatio);
        }
        hip_check(
            hipMemcpyAsync(out_drafts, d_tokens + 1, size_t(depth) * sizeof(int32_t), hipMemcpyDeviceToHost, stream),
            "mtp chain d2h");
        hip_check(hipStreamSynchronize(stream), "mtp chain sync");
        return depth;
    }

    // Keep tokens in verification order on device. Graphed across all rounds when dense,
    // with optional per-round confidence early-stop (`cfg.mtp_min_prob > 0`).
    // Updates `spans[i].rows`/`row_offset`, `flat_pos`, `tile.sequences`, and returns compacted `total_rows`.
    int draft_spans(SpecSpan *   spans,
                    int          count,
                    int32_t *    tokens,
                    int          rows,
                    uint64_t     graph_key,
                    int *        flat_pos,
                    DecodeTile & tile) {
        if (rows == count) {
            return rows;
        }
        int max_depth = 0;
        for (int i = 0; i < count; ++i) {
            max_depth = std::max(max_depth, spans[i].rows - 1);
        }
        // A solo draft graph selects QSA for the entire chain when it
        // straddles the boundary. Match that choice on the transition cycle.
        constexpr int first_sparse = kQSATopK + kQSARatio - 1;
        bool          draft_dense  = true;
        bool          straddles    = false;
        for (int i = 0; i < count; ++i) {
            const auto & sp    = spans[i];
            const int    start = sp.seq->mtp_pos;
            draft_dense &= (start + sp.rows - 1) <= first_sparse;
            if (start < first_sparse && start + sp.rows - 1 > first_sparse) {
                straddles = true;
            }
        }
        if (straddles) {
            int32_t span_toks[kMaxARRows][4]{};
            int     new_rows[kMaxARRows]{};
            for (int j = 0; j < count; ++j) {
                const auto & chain = spans[j];
                span_toks[j][0]    = tokens[chain.row_offset];
                const int d        = run_mtp_chain(*chain.seq, span_toks[j][0], chain.seq->mtp_pos, chain.rows - 1,
                                                   cfg.draft_vocab_limit, span_toks[j] + 1);
                new_rows[j]        = 1 + d;
            }
            int new_off = 0;
            for (int j = 0; j < count; ++j) {
                const int base_p    = flat_pos[spans[j].row_offset];
                spans[j].row_offset = new_off;
                spans[j].rows       = new_rows[j];
                for (int k = 0; k < new_rows[j]; ++k) {
                    tokens[new_off + k]         = span_toks[j][k];
                    flat_pos[new_off + k]       = base_p + k;
                    tile.sequences[new_off + k] = spans[j].seq;
                }
                new_off += new_rows[j];
            }
            return new_off;
        }

        Matrix hmat = head;
        if (cfg.draft_vocab_limit > 0 && cfg.draft_vocab_limit < vocab) {
            hmat = slice_rows(head, 0, cfg.draft_vocab_limit);
        }

        // Confidence early-stop path for multi-round multi-span drafting (max_depth >= 2).
        if (cfg.mtp_min_prob > 0.0f && max_depth >= 2) {
            int32_t span_toks[kMaxARRows][4]{};
            int     span_base_pos[kMaxARRows]{};
            int     actual_rows[kMaxARRows]{};
            bool    stopped[kMaxARRows]{};
            for (int i = 0; i < count; ++i) {
                span_toks[i][0]  = tokens[spans[i].row_offset];
                span_base_pos[i] = flat_pos[spans[i].row_offset];
                actual_rows[i]   = 1;
                stopped[i]       = (spans[i].rows <= 1);
            }
            for (int d = 0; d < max_depth; ++d) {
                DecodeTile rt{};
                int        pos_arr[kMaxARRows]{};
                int32_t    in_tok[kMaxARRows]{};
                int        act[kMaxARRows]{};
                rt.positions      = pos_arr;
                uint64_t slot_msk = 0;
                int      n        = 0;
                bool     r_dense  = true;
                for (int i = 0; i < count; ++i) {
                    if (stopped[i] || spans[i].rows <= d + 1) {
                        continue;
                    }
                    const int slot_id = int(spans[i].seq - slots.data());
                    slot_msk |= (1ull << slot_id);
                    act[n]          = i;
                    rt.sequences[n] = spans[i].seq;
                    pos_arr[n]      = spans[i].seq->mtp_pos + d;
                    in_tok[n]       = span_toks[i][d];
                    r_dense &= (pos_arr[n] < first_sparse);
                    ++n;
                }
                if (!n) {
                    break;
                }
                const bool compute_prob = (d + 1 < max_depth);
                const bool save_h       = (d + 1 < max_depth);
                hip_check(hipMemcpyAsync(d_tokens, in_tok, size_t(n) * sizeof(int32_t), hipMemcpyHostToDevice, stream),
                          "draft round seeds");
                hip_check(hipMemcpyAsync(d_draft_pos + size_t(d) * kMaxARRows, pos_arr, size_t(n) * sizeof(int),
                                         hipMemcpyHostToDevice, stream),
                          "draft round pos");

                auto emit_round = [&]() {
                    hip_check(hipMemcpyAsync(d_ctrl, d_ctrl_k + ((n - 1) % 4), sizeof(m4::Control),
                                             hipMemcpyDeviceToDevice, stream),
                              "draft round ctrl");
                    for (int r = 0; r < n; ++r) {
                        embed_init_kernel<false>
                            <<<dim3(kDim / 256, 1), 256, 0, stream>>>(embedding, d_tokens + r, d_mtp_emb, 1);
                        qwen4_mtp_eh_prep_kernel<<<kHC, 256, 0, stream>>>(d_mtp_emb, rt.sequences[r]->mtp_h, mtp_enorm,
                                                                          mtp_hnorm, d_mtp_eh_q8, d_mtp_eh_d, rms_eps);
                        project_mtp_eh(d_res_hc + r * kHCDim);
                    }
                    run_hc_mix_decode(mtp_layer.hc_attn_norm, mtp_layer.hc_attn_down_inject, mtp_layer.hc_attn_up, true,
                                      false, n);
                    run_attention(mtp_layer, rt.sequences[0]->mtp_state, 0, n, false, &rt, 0,
                                  d_draft_pos + size_t(d) * kMaxARRows);
                    run_hc_mix_decode(mtp_layer.hc_ffn_norm, mtp_layer.hc_ffn_down_inject, mtp_layer.hc_ffn_up, true,
                                      true, n);
                    run_ffn_decode(mtp_layer, n);
                    hc_combine_norm_quant_kernel<<<dim3(kHC, n), 256, 0, stream>>>(
                        d_res_hc, d_block_out, d_inject, nullptr, nullptr, nullptr, nullptr, nullptr, n, rms_eps);
                    if (save_h) {
                        for (int r = 0; r < n; ++r) {
                            hip_check(hipMemcpyAsync(rt.sequences[r]->mtp_h, d_res_hc + r * kHCDim,
                                                     kHCDim * sizeof(float), hipMemcpyDeviceToDevice, stream),
                                      "draft round hidden");
                        }
                    }
                    run_hc_mix_decode(mtp_hc_head_norm, mtp_hc_head_down, mtp_hc_head_up, false, false, n);
                    if (mtp_q4_head.data) {
                        if (compute_prob) {
                            dispatch_mtp_q4_0_head_argmax<true>(mtp_q4_head, d_mixed_q8, d_mixed_d, d_amx_val,
                                                                d_amx_idx, d_amx_sum, d_argmax, d_draft_prob, n,
                                                                stream);
                        } else {
                            dispatch_mtp_q4_0_head_argmax<false>(mtp_q4_head, d_mixed_q8, d_mixed_d, d_amx_val,
                                                                 d_amx_idx, nullptr, d_argmax, nullptr, n, stream);
                        }
                    } else {
                        project_dense(hmat, d_mixed_q8, d_mixed_d, d_logits, n);
                        if (compute_prob) {
                            qwen4_argmax_stage1_kernel<true><<<dim3(128, n), 256, 0, stream>>>(
                                d_logits, d_amx_val, d_amx_idx, hmat.rows, nullptr, 0, d_amx_sum);
                            qwen4_argmax_stage2_kernel<true>
                                <<<n, 256, 0, stream>>>(d_amx_val, d_amx_idx, d_argmax, 128, d_amx_sum, d_draft_prob);
                        } else {
                            qwen4_argmax_stage1_kernel<false>
                                <<<dim3(128, n), 256, 0, stream>>>(d_logits, d_amx_val, d_amx_idx, hmat.rows);
                            qwen4_argmax_stage2_kernel<false>
                                <<<n, 256, 0, stream>>>(d_amx_val, d_amx_idx, d_argmax, 128);
                        }
                    }
                };

                if (r_dense) {
                    const uint64_t rkey = (1ull << 61) | (uint64_t(d) << 56) | (uint64_t(compute_prob) << 55) |
                                          (uint64_t(save_h) << 54) | slot_msk;
                    TileGraph * g = draft_graph_for(rkey);
                    if (!g->exec) {
                        hipGraph_t gr = nullptr;
                        hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
                                  "draft round graph begin");
                        emit_round();
                        hip_check(hipStreamEndCapture(stream, &gr), "draft round graph end");
                        hip_check(hipGraphInstantiate(&g->exec, gr, nullptr, nullptr, 0), "draft round graph inst");
                        (void) hipGraphDestroy(gr);
                    }
                    hip_check(hipGraphLaunch(g->exec, stream), "draft round graph launch");
                } else {
                    emit_round();
                }

                int32_t out_tok[kMaxARRows]{};
                float   out_prob[kMaxARRows]{};
                hip_check(hipMemcpyAsync(out_tok, d_argmax, size_t(n) * sizeof(int32_t), hipMemcpyDeviceToHost, stream),
                          "draft round tok d2h");
                if (compute_prob) {
                    hip_check(hipMemcpyAsync(out_prob, d_draft_prob, size_t(n) * sizeof(float), hipMemcpyDeviceToHost,
                                             stream),
                              "draft round prob d2h");
                }
                hip_check(hipStreamSynchronize(stream), "draft round sync");
                for (int r = 0; r < n; ++r) {
                    const int i         = act[r];
                    span_toks[i][d + 1] = out_tok[r];
                    actual_rows[i]      = d + 2;
                    if (compute_prob && out_prob[r] < cfg.mtp_min_prob) {
                        stopped[i] = true;
                    }
                }
            }
            int new_off = 0;
            for (int i = 0; i < count; ++i) {
                spans[i].row_offset = new_off;
                spans[i].rows       = actual_rows[i];
                for (int k = 0; k < actual_rows[i]; ++k) {
                    tokens[new_off + k]         = span_toks[i][k];
                    flat_pos[new_off + k]       = span_base_pos[i] + k;
                    tile.sequences[new_off + k] = spans[i].seq;
                }
                new_off += actual_rows[i];
            }
            return new_off;
        }

        // Standard multi-span drafting: capture ALL rounds into ONE single HIP graph when dense!
        int positions[3][kMaxARRows]{};
        for (int d = 0; d < max_depth; ++d) {
            int n = 0;
            for (int i = 0; i < count; ++i) {
                if (spans[i].rows <= d + 1) {
                    continue;
                }
                positions[d][n++] = spans[i].seq->mtp_pos + d;
            }
        }
        hip_check(hipMemcpyAsync(d_tokens, tokens, size_t(rows) * sizeof(int32_t), hipMemcpyHostToDevice, stream),
                  "draft seeds");
        hip_check(hipMemcpyAsync(d_draft_pos, positions, size_t(max_depth) * kMaxARRows * sizeof(int),
                                 hipMemcpyHostToDevice, stream),
                  "draft positions");

        auto emit_all_rounds = [&]() {
            for (int d = 0; d < max_depth; ++d) {
                DecodeTile rt{};
                rt.positions = positions[d];
                DraftOffsets dst_off{};
                int          offsets[kMaxARRows]{};
                bool         needs_h[kMaxARRows]{};
                int          n = 0;
                for (int i = 0; i < count; ++i) {
                    const auto & sp = spans[i];
                    if (sp.rows <= d + 1) {
                        continue;
                    }
                    rt.sequences[n] = sp.seq;
                    offsets[n]      = sp.row_offset + d;
                    dst_off.dst[n]  = sp.row_offset + d + 1;
                    needs_h[n]      = (sp.rows > d + 2);
                    ++n;
                }
                if (!n) {
                    break;
                }
                hip_check(hipMemcpyAsync(d_ctrl, d_ctrl_k + ((n - 1) % 4), sizeof(m4::Control), hipMemcpyDeviceToDevice,
                                         stream),
                          "draft ctrl");
                if (n == 4 && embedding.type == 20 && mtp_eh_proj.type == 13) {
                    DraftInputs inputs{};
                    for (int r = 0; r < n; r++) {
                        inputs.token_row[r] = offsets[r];
                        inputs.hidden[r]    = rt.sequences[r]->mtp_h;
                    }
                    packed_eh(inputs, n);
                } else {
                    for (int r = 0; r < n; ++r) {
                        embed_init_kernel<false>
                            <<<dim3(kDim / 256, 1), 256, 0, stream>>>(embedding, d_tokens + offsets[r], d_mtp_emb, 1);
                        qwen4_mtp_eh_prep_kernel<<<kHC, 256, 0, stream>>>(d_mtp_emb, rt.sequences[r]->mtp_h, mtp_enorm,
                                                                          mtp_hnorm, d_mtp_eh_q8, d_mtp_eh_d, rms_eps);
                        project_mtp_eh(d_res_hc + r * kHCDim);
                    }
                }
                run_hc_mix_decode(mtp_layer.hc_attn_norm, mtp_layer.hc_attn_down_inject, mtp_layer.hc_attn_up, true,
                                  false, n);
                run_attention(mtp_layer, rt.sequences[0]->mtp_state, 0, n, false, &rt, 0,
                              d_draft_pos + size_t(d) * kMaxARRows);
                run_hc_mix_decode(mtp_layer.hc_ffn_norm, mtp_layer.hc_ffn_down_inject, mtp_layer.hc_ffn_up, true, true,
                                  n);
                run_ffn_decode(mtp_layer, n);
                hc_combine_norm_quant_kernel<<<dim3(kHC, n), 256, 0, stream>>>(
                    d_res_hc, d_block_out, d_inject, nullptr, nullptr, nullptr, nullptr, nullptr, n, rms_eps);
                // The last draft hidden state for a span is replaced by verified trunk output.
                for (int r = 0; r < n; ++r) {
                    if (needs_h[r]) {
                        hip_check(hipMemcpyAsync(rt.sequences[r]->mtp_h, d_res_hc + r * kHCDim, kHCDim * sizeof(float),
                                                 hipMemcpyDeviceToDevice, stream),
                                  "draft hidden");
                    }
                }
                run_hc_mix_decode(mtp_hc_head_norm, mtp_hc_head_down, mtp_hc_head_up, false, false, n);
                if (mtp_q4_head.data) {
                    dispatch_mtp_q4_0_head_argmax<false>(mtp_q4_head, d_mixed_q8, d_mixed_d, d_amx_val, d_amx_idx,
                                                         nullptr, d_argmax, nullptr, n, stream);
                } else {
                    project_dense(hmat, d_mixed_q8, d_mixed_d, d_logits, n);
                    qwen4_argmax_stage1_kernel<false>
                        <<<dim3(128, n), 256, 0, stream>>>(d_logits, d_amx_val, d_amx_idx, hmat.rows);
                    qwen4_argmax_stage2_kernel<false><<<n, 256, 0, stream>>>(d_amx_val, d_amx_idx, d_argmax, 128);
                }
                qwen4_scatter_draft_tokens_kernel<<<1, 32, 0, stream>>>(d_argmax, d_tokens, dst_off, n);
            }
        };

        if (draft_dense) {
            const uint64_t dkey = (1ull << 62) | graph_key;
            TileGraph *    g    = draft_graph_for(dkey);
            if (!g->exec) {
                hipGraph_t gr = nullptr;
                hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "draft spans graph begin");
                emit_all_rounds();
                hip_check(hipStreamEndCapture(stream, &gr), "draft spans graph end");
                hip_check(hipGraphInstantiate(&g->exec, gr, nullptr, nullptr, 0), "draft spans graph inst");
                (void) hipGraphDestroy(gr);
            }
            hip_check(hipGraphLaunch(g->exec, stream), "draft spans graph launch");
        } else {
            emit_all_rounds();
        }
        hip_check(hipMemcpyAsync(tokens, d_tokens, size_t(rows) * sizeof(int32_t), hipMemcpyDeviceToHost, stream),
                  "draft tokens");
        hip_check(hipStreamSynchronize(stream), "shared draft sync");
        return rows;
    }

    int chunk_rows(int remaining, bool whole_prompt = false) const {
        return prefill_chunk_rows(remaining, prefill_ub, draft.bank != nullptr, whole_prompt && !checkpoint.data);
    }

    struct Checkpoint {
        uint8_t *            data = nullptr;
        std::string          session;
        std::vector<int32_t> ids;
        int                  pooled[41]{};
        bool                 warmed = false;
        float *              logits   = nullptr;
        bool                 complete = false;
        int32_t              seed     = -1;
    } checkpoint, extended;

    // The same walk sizes, saves and restores a prefill boundary.
    // Reset has cleared deferred decode rings. MTP trails the trunk by one.
    size_t transfer_prefix(int rows, bool restore, Checkpoint * target = nullptr) {
        auto & checkpoint = target ? *target : this->checkpoint;
        auto & seq   = slots[0];
        size_t bytes = 0;
        auto   copy  = [&](auto * ptr, size_t count) {
            size_t n = count * sizeof(*ptr);
            if (checkpoint.data && n) {
                void * bank = checkpoint.data + bytes;
                void * live = ptr;
                hip_check(
                    hipMemcpyAsync(restore ? live : bank, restore ? bank : live, n, hipMemcpyDeviceToDevice, stream),
                    "prefix checkpoint");
            }
            bytes += n;
        };
        copy(seq.gdn_state_bank, size_t(kGdnLayers) * kGdnStateLayerFloats);
        copy(seq.conv_hist_bank, size_t(kGdnLayers) * kConvHistLayerFloats);
        if (has_ple) {
            copy(seq.ple_conv_hist, 9 * kHCDim);
        }
        copy(seq.mtp_h, kHCDim);
        for (int i = 0; i <= n_layers; ++i) {
            const bool mtp = i == n_layers;
            auto &     st  = mtp ? seq.mtp_state : seq.states[i];
            if (!st.is_attn) {
                continue;
            }
            const size_t len = rows - int(mtp);
            // K and V are head-major with a full capacity stride.
            for (auto * base : { st.kc, st.vc }) {
                for (int h = 0; h < 2; ++h) {
                    copy(static_cast<__half *>(base) + size_t(h) * cfg.capacity * 256, len * 256);
                }
            }
            copy(st.idx_k_cache, len * kIdxDim);
            if (restore) {
                st.pooled_blks = checkpoint.pooled[i];
            } else {
                checkpoint.pooled[i] = st.pooled_blks;
            }
            copy(st.idx_k_blk, (checkpoint.data ? size_t(st.pooled_blks) : len / kQSARatio) * kIdxDim);
        }
        if (restore) {
            seq.mtp_pos = rows - 1;
        }
        if (draft.bank && !target && (!checkpoint.data || checkpoint.warmed)) {
            copy(draft.ring, 5 * 2048 * 512);
        }
        return bytes;
    }

    int32_t run_prefill_all(const std::vector<int32_t> & prompt,
                            bool                         fill_mtp        = false,
                            int *                        last_row_out    = nullptr,
                            bool                         fill_draft      = false,
                            const std::string &          session         = {},
                            int *                        cached          = nullptr,
                            bool                         greedy          = false,
                            bool *                       published_early = nullptr) {
        reset();
        const int n = int(prompt.size());
        if (n <= 0 || n >= cfg.capacity) {
            throw std::invalid_argument("invalid Qwen4 prompt length");
        }
        slots[0].token_history = prompt;
        int last_cnt           = 0;
        const int  first              = chunk_rows(n, /*whole_prompt=*/true);
        // A short prompt is one indivisible cold prefill. Reuse its final
        // distribution only for an exact retry, never for an edited suffix.
        const bool complete           = checkpoint.logits && first == n && n >= 256;
        const bool eligible =
            cfg.parallel == 1 && checkpoint.data && fill_mtp && !session.empty() && (first < n || complete);
        const bool warm               = fill_draft && first > n - 2048;
        const bool hit                = eligible && session == checkpoint.session && (!warm || checkpoint.warmed) &&
                         (!complete || checkpoint.complete) && checkpoint.ids.size() == size_t(first) &&
                         std::equal(checkpoint.ids.begin(), checkpoint.ids.end(), prompt.begin());
        const int  boundary = eligible && extended.data && n >= 8192 ? std::min(n / 4096 * 4096, 16384) : 0;
        const int  saved    = int(extended.ids.size());
        const bool long_hit = hit && saved >= 8192 && saved <= boundary && (saved < n || extended.complete) &&
                              std::equal(extended.ids.begin(), extended.ids.end(), prompt.begin());
        const int reused = long_hit ? saved : hit ? first : 0;
        // Both snapshots share one session. Publish only after synchronization.
        if (eligible) {
            checkpoint.session.clear();
            if (!long_hit) {
                extended.ids.clear();
            }
        }
        if (hit) {
            transfer_prefix(reused, true, long_hit ? &extended : nullptr);
        }
        if (cached) {
            *cached = reused;
        }
        if (reused == n) {
            auto & snapshot = long_hit ? extended : checkpoint;
            hip_check(hipMemcpyAsync(d_logits, snapshot.logits, size_t(vocab) * sizeof(float), hipMemcpyDeviceToDevice,
                                     stream),
                      "restore prompt logits");
            hip_check(hipStreamSynchronize(stream), "restore prompt");
            if (last_row_out) {
                *last_row_out = 0;
            }
            checkpoint.session = session;
            return snapshot.seed;
        }
        // The compact screen preserves the winner but reuses the logits
        // buffer. Exports, checkpoints and contextual proposals need it.
        const bool seed_only = greedy && n >= 16 && !eligible && !d_draft_ids && screen.three_bit;
        bool       early     = false;
        for (int off = reused; off < n;) {
            const int cnt = off ? chunk_rows(n - off) : first;
            early = published_early && host_seed && !eligible && off + cnt == n && !use_decode_prefill(off, cnt);
            prefill_chunk(prompt.data() + off, off, cnt, (off + cnt == n), 0, fill_mtp, seed_only, early);
            if (fill_draft) {
                const bool save_ring = eligible && off == 0 && warm;
                const int  start     = draft_warm_start(cnt, n - off - cnt, save_ring);
                if (start < cnt) {
                    warm_draft(off, cnt, start);
                }
            }
            if (eligible && (off == 0 || off + cnt == boundary)) {
                auto & snapshot   = off ? extended : checkpoint;
                snapshot.warmed   = !off && warm;
                snapshot.complete = off + cnt == n;
                if (snapshot.complete) {
                    hip_check(hipMemcpyAsync(snapshot.logits, d_logits, size_t(vocab) * sizeof(float),
                                             hipMemcpyDeviceToDevice, stream),
                              "save prompt logits");
                }
                snapshot.ids.assign(prompt.begin(), prompt.begin() + off + cnt);
                transfer_prefix(off + cnt, false, off ? &extended : nullptr);
            }
            last_cnt = cnt;
            off += cnt;
        }
        const int row = use_decode_prefill(n - last_cnt, last_cnt) ? (last_cnt - 1) : 0;
        if (last_row_out) {
            *last_row_out = row;
        }
        if (early) {
            // Both caches are queued before the first proposal on this
            // stream. Generation drains it even on cancellation or EOG.
            hip_check(hipEventSynchronize(seed_ready), "wait for seed");
            *published_early = true;
            return *host_seed;
        }
        int32_t first_tok = 0;
        hip_check(hipMemcpyAsync(&first_tok, d_argmax + row, sizeof(int32_t), hipMemcpyDeviceToHost, stream),
                  "first tok d2h");
        hip_check(hipStreamSynchronize(stream), "prefill sync");
        if (eligible) {
            if (complete) {
                checkpoint.seed = first_tok;
            }
            if (boundary == n) {
                extended.seed = first_tok;
            }
            checkpoint.session = session;
        }
        return first_tok;
    }

    void check_span(int slot, const int * tokens, int count, int position) const {
        if (slot < 0 || slot >= cfg.parallel || !tokens || position < 0 ||
            size_t(position) != slots[slot].token_history.size() || count <= 0 || count > cfg.capacity - position ||
            std::any_of(tokens, tokens + count, [&](int t) { return t < 0 || t >= vocab; })) {
            throw std::invalid_argument("invalid Qwen4 slot, position, length or token");
        }
    }

    void read_tokens(int * out, int n) {
        hip_check(hipMemcpyAsync(out, d_argmax, n * sizeof(int), hipMemcpyDeviceToHost, stream), "batch results");
        hip_check(hipStreamSynchronize(stream), "batch sync");
    }

    void save_mtp_hidden(Qwen4Slot & seq, int row) {
        hip_check(hipMemcpyAsync(seq.mtp_h, d_trunk_last + row * kHCDim, kHCDim * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream),
                  "save MTP hidden");
    }

    // Lookup bypassed every neural step, so even a first-token miss needs
    // the anchor KV. The caller saves the final hidden and advances mtp_pos.
    void fill_copied_prefix(Qwen4Slot & seq, const int32_t * batch, int committed) {
        for (int i = 0; i < committed; ++i) {
            if (i) {
                save_mtp_hidden(seq, i - 1);
            }
            run_mtp_kv_fill(seq, batch[i], seq.mtp_pos + i);
        }
    }
};

Qwen4Engine::Qwen4Engine(const EngineConfig & cfg, GGUFFile && gguf, Tokenizer && tok) :
    impl_(std::make_unique<Impl>(cfg, std::move(gguf), std::move(tok))) {
    // Keep partial allocations owned if a later slot exceeds the memory budget.
    impl_->init();
}

Qwen4Engine::~Qwen4Engine() = default;

const Tokenizer & Qwen4Engine::tokenizer() const {
    return impl_->tok;
}

const EngineConfig & Qwen4Engine::config() const {
    return impl_->cfg;
}

int Qwen4Engine::vocab_size() const {
    return impl_->vocab;
}

int Qwen4Engine::capacity() const {
    return impl_->cfg.capacity;
}

bool Qwen4Engine::has_mtp() const {
    return impl_->has_mtp_block;
}

size_t Qwen4Engine::gpu_allocated_bytes() const {
    return impl_->allocated_bytes;
}

BatchMemory Qwen4Engine::batch_memory() const {
    return impl_->memory;
}

bool Qwen4Engine::release_wide_screen() {
    auto & e = *impl_;
    if (!e.screen.wide) {
        return false;
    }
    auto it = std::find_if(e.owned.begin(), e.owned.end(),
                           [&](const auto & allocation) { return allocation.first == e.screen.bank.data; });
    if (it == e.owned.end()) {
        throw std::logic_error("missing wide screen allocation");
    }
    hip_check(hipFree(it->first), "release wide screen");
    e.allocated_bytes -= it->second;
    e.memory.weights -= size_t(e.vocab) * (kWideFilterStride + sizeof(float));
    e.owned.erase(it);
    e.screen = {};
    return true;
}

void Qwen4Engine::reset() {
    impl_->reset();
}

void Qwen4Engine::batch_reset(int slot) {
    impl_->reset(slot);
}

int Qwen4Engine::batch_restore_prefix(const std::vector<int32_t> & prompt, const std::string & session) {
    auto & e   = *impl_;
    auto & c   = e.checkpoint;
    auto & seq = e.slots[0];
    if (e.cfg.parallel < 2 || !seq.token_history.empty()) {
        throw std::logic_error("expected reset batch slot");
    }
    if (!c.data || session.empty() || c.session != session || c.ids.size() >= prompt.size() ||
        !std::equal(c.ids.begin(), c.ids.end(), prompt.begin())) {
        return 0;
    }
    seq.token_history = c.ids;
    seq.prompt_size   = int(c.ids.size());
    e.transfer_prefix(seq.prompt_size, true);
    hip_check(hipStreamSynchronize(e.stream), "batch prefix restore");
    return seq.prompt_size;
}

void Qwen4Engine::batch_save_prefix(const std::string & session) {
    auto &       e   = *impl_;
    auto &       c   = e.checkpoint;
    const auto & seq = e.slots[0];
    int          n   = int(seq.token_history.size());
    if (!c.data || e.cfg.parallel < 2 || session.empty() || n <= 0 || n > 4096 || n % 256 || seq.mtp_pos != n - 1 ||
        seq.ring_dirty) {
        throw std::logic_error("invalid batch checkpoint boundary");
    }
    c.session.clear();
    c.ids = seq.token_history;
    e.transfer_prefix(n, false);
    hip_check(hipStreamSynchronize(e.stream), "batch prefix save");
    c.session = session;
}

int32_t Qwen4Engine::batch_prefill(int slot, const int32_t * tokens, int count, int position, bool last) {
    auto & e = *impl_;
    e.check_span(slot, tokens, count, position);
    auto & seq     = e.slots[slot];
    auto & history = seq.token_history;
    history.insert(history.end(), tokens, tokens + count);
    int        seed     = -1;
    // Admission controls chunk size; the kernel only needs its workspace bound.
    const bool fill_mtp = (seq.mtp_h != nullptr);
    for (int off = 0; off < count;) {
        const int  n      = e.chunk_rows(count - off);
        const bool finish = last && off + n == count;
        e.prefill_chunk(tokens + off, position + off, n, finish, slot, fill_mtp);
        if (finish) {
            // Only verification kernels produce one result per input.
            const int row = Impl::use_decode_prefill(position + off, n) ? n - 1 : 0;
            hip_check(hipMemcpyAsync(&seed, e.d_argmax + row, sizeof(seed), hipMemcpyDeviceToHost, e.stream),
                      "batch prefill seed");
        }
        // The next chunk can resize the host PLE staging buffer.
        hip_check(hipStreamSynchronize(e.stream), "batch prefill sync");
        off += n;
    }
    seq.mtp_token = seq.mtp_h ? seed : -1;
    seq.prompt_size = int(history.size());
    return seed;
}

void Qwen4Engine::batch_prefill_multi(const PrefillSpan * spans, int n_spans, int32_t * out_seeds) {
    auto & e = *impl_;
    if (!spans || n_spans < 1 || !out_seeds) {
        throw std::invalid_argument("invalid Qwen4 multi-prefill arguments");
    }
    if (n_spans == 1) {
        out_seeds[0] = batch_prefill(spans[0].slot, spans[0].tokens, spans[0].count, spans[0].position, spans[0].last);
        return;
    }
    unsigned         seen  = 0;
    int              total = 0;
    std::vector<int> offsets(static_cast<size_t>(n_spans));
    for (int k = 0; k < n_spans; ++k) {
        const auto & s = spans[k];
        e.check_span(s.slot, s.tokens, s.count, s.position);
        const unsigned bit = 1u << s.slot;
        if (seen & bit) {
            throw std::invalid_argument("duplicate Qwen4 slot in multi-prefill");
        }
        seen |= bit;
        offsets[k] = total;
        total += s.count;
    }
    if (total > e.prefill_ub) {
        for (int beg = 0; beg < n_spans;) {
            int end = beg, sub = 0;
            while (end < n_spans && (end == beg || sub + spans[end].count <= e.prefill_ub)) {
                sub += spans[end].count;
                ++end;
            }
            batch_prefill_multi(spans + beg, end - beg, out_seeds + beg);
            beg = end;
        }
        return;
    }

    for (int k = 0; k < n_spans; ++k) {
        e.flush_gdn_ring(e.slots[spans[k].slot]);
    }
    Impl::PrefillWorkspace workspace(e);
    std::vector<int32_t>   all_tokens;
    all_tokens.reserve(size_t(total));
    for (int k = 0; k < n_spans; ++k) {
        auto & hist = e.slots[spans[k].slot].token_history;
        hist.insert(hist.end(), spans[k].tokens, spans[k].tokens + spans[k].count);
        all_tokens.insert(all_tokens.end(), spans[k].tokens, spans[k].tokens + spans[k].count);
    }

    Impl::PlePending ple{};
    if (e.has_ple) {
        const size_t n_rows = size_t(total) * size_t(e.ple_n_heads);
        e.fill_ple_row_ids_multi(spans, offsets.data(), n_spans);
        if (e.ple_gpu_cache) {
            ple = e.begin_ple_plan(n_rows, /*write_f32=*/false, /*also_bf16=*/true);
        } else {
            e.gather_ple_fallback(n_rows, /*write_f32=*/false, /*also_bf16=*/true);
        }
    }
    hip_check(
        hipMemcpyAsync(e.d_tokens, all_tokens.data(), size_t(total) * sizeof(int32_t), hipMemcpyHostToDevice, e.stream),
        "multi pf tokens h2d");
    embed_init_kernel<true><<<dim3(kDim / 256, total), 256, 0, e.stream>>>(e.embedding, e.d_tokens, e.d_res_hc, total);

    GDNConfig gc{ 16, 32, 128, 4 };
    for (int i = 0; i < e.n_layers; ++i) {
        const auto & lw = e.layers[i];
        if (lw.has_ple) {
            if (ple.active) {
                (void) hipStreamQuery(e.stream);
                e.fetch_ple_misses(ple);
                e.finish_ple_upload(ple);
                ple.active = false;
            }
            dispatch_dense_bf16(lw.ple_key, e.d_ple_emb16, e.d_ple_key, nullptr, total, 0, e.stream);
            dispatch_dense_bf16(lw.ple_value, e.d_ple_emb16, e.d_ple_val, nullptr, total, 0, e.stream);
            ple_gate_norm_kernel<<<dim3(kHC, total), 256, 0, e.stream>>>(
                e.d_ple_key, e.d_ple_val, e.d_res_hc, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                e.d_ple_gated, e.d_ple_normed, total, e.rms_eps);
            for (int k = 0; k < n_spans; ++k) {
                const size_t off = size_t(offsets[k]) * kHCDim;
                ple_dilated_conv_add_kernel<<<kHCDim / 256, 256, 0, e.stream>>>(
                    e.d_ple_normed + off, e.d_ple_gated + off, lw.ple_conv1d, e.slots[spans[k].slot].ple_conv_hist,
                    nullptr, e.d_res_hc + off, spans[k].count, true);
            }
        }
        const bool already_normed = (i > 0 && !lw.has_ple);
        e.run_hc_mix_prefill(lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, e.d_inject, total, nullptr,
                             already_normed);
        if (!lw.is_attn) {
            e.project_gdn_inputs(lw, total);
            for (int k = 0; k < n_spans; ++k) {
                const size_t off = size_t(offsets[k]);
                auto &       st  = e.slots[spans[k].slot].states[i];
                prefill_gdn_ordered(gc, e.d_qkv_split + off * 8192, e.d_z_split + off * 4096, e.d_alpha_s + off * 32,
                                    e.d_beta_s + off * 32, lw.conv_w, lw.dt_bias, lw.decay_a, lw.ssm_norm, st.conv_hist,
                                    st.gdn_state, nullptr, e.d_gdn_work, e.gdn_work_fl, spans[k].count,
                                    spans[k].position, e.cfg.capacity, e.rms_eps, e.stream, e.d_gdn_out + off * 4096,
                                    /*sigmoid_gate=*/true);
            }
            dispatch_dense_bf16(lw.ssm_out, e.d_gdn_out, e.d_block_out, nullptr, total, 0, e.stream);
        } else {
            dispatch_dense_bf16(lw.idx_k_proj, e.d_mixed_bf16, e.d_idx_k, nullptr, total, 0, e.stream);
            dispatch_dense_bf16(lw.wq, e.d_mixed_bf16, e.d_qkv_split, nullptr, total, 0, e.stream);
            dispatch_dense_bf16(lw.wk, e.d_mixed_bf16, e.d_attn_k, nullptr, total, 0, e.stream);
            dispatch_dense_bf16(lw.wv, e.d_mixed_bf16, e.d_attn_v, nullptr, total, 0, e.stream);
            for (int k = 0; k < n_spans; ++k) {
                const int off = offsets[k];
                auto &    st  = e.slots[spans[k].slot].states[i];
                qsa_store_k_kernel<<<spans[k].count, kIdxDim, 0, e.stream>>>(
                    e.d_idx_k + size_t(off) * kIdxDim, st.idx_k_cache, spans[k].position, spans[k].count);
                e.prefill_attention_spans(lw, st, spans[k].position, spans[k].count, off);
            }
            e.project_attention_output(lw.wo, total);
        }
        const bool fuse_next = (i + 1 < e.n_layers) && !e.layers[i + 1].has_ple;
        e.run_ffn_prefill(lw, total, fuse_next ? &e.layers[i + 1] : nullptr);
    }

    int              n_fin = 0;
    std::vector<int> fin_idx;
    for (int k = 0; k < n_spans; ++k) {
        out_seeds[k] = -1;
        if (spans[k].last) {
            const size_t last_row = size_t(offsets[k] + spans[k].count - 1);
            hip_check(hipMemcpyAsync(e.d_trunk_last + size_t(n_fin) * kHCDim, e.d_res_hc + last_row * kHCDim,
                                     kHCDim * sizeof(float), hipMemcpyDeviceToDevice, e.stream),
                      "multi save fin res");
            fin_idx.push_back(k);
            ++n_fin;
        }
    }
    for (int k = 0; k < n_spans; ++k) {
        auto & seq = e.slots[spans[k].slot];
        if (seq.mtp_h) {
            e.prefill_mtp_kv(seq, e.d_res_hc + size_t(offsets[k]) * kHCDim, spans[k].position, spans[k].count,
                             offsets[k]);
        }
    }
    // All resident prompts can finish together even when decode has fewer rows.
    // Keep the shared trunk pass and tile only the output head.
    int32_t fin_seeds[kMaxARRows]{};
    for (int off = 0; off < n_fin; off += int(e.decode_rows)) {
        const int n = std::min(n_fin - off, int(e.decode_rows));
        hip_check(hipMemcpyAsync(e.d_res_hc, e.d_trunk_last + size_t(off) * kHCDim, size_t(n) * kHCDim * sizeof(float),
                                 hipMemcpyDeviceToDevice, e.stream),
                  "multi copy fin res");
        hip_check(
            hipMemcpyAsync(e.d_ctrl, e.d_ctrl_k + (n - 1) % 4, sizeof(m4::Control), hipMemcpyDeviceToDevice, e.stream),
            "multi ctrl");
        e.run_hc_mix_decode(e.output_hc_norm, e.output_hc_down, e.output_hc_up, false, false, n);
        e.target_head(n);
        hip_check(
            hipMemcpyAsync(fin_seeds + off, e.d_argmax, size_t(n) * sizeof(int32_t), hipMemcpyDeviceToHost, e.stream),
            "multi seeds d2h");
    }
    hip_check(hipStreamSynchronize(e.stream), "multi prefill sync");
    for (int f = 0; f < n_fin; ++f) {
        const int k   = fin_idx[f];
        out_seeds[k]  = fin_seeds[f];
        auto & seq    = e.slots[spans[k].slot];
        seq.mtp_token   = seq.mtp_h ? fin_seeds[f] : -1;
        seq.prompt_size = int(seq.token_history.size());
    }
}

void Qwen4Engine::batch_decode(const int * slots,
                               const int * tokens,
                               const int * positions,
                               int         count,
                               int *       out,
                               float *     logits) {
    auto & e = *impl_;
    if (!slots || !tokens || !positions || !out || count < 1 || count > e.cfg.parallel) {
        throw std::invalid_argument("invalid Qwen4 decode batch");
    }
    unsigned seen = 0;
    int      source[kMaxARRows]{};
    for (int i = 0; i < count; ++i) {
        e.check_span(slots[i], tokens + i, 1, positions[i]);
        const unsigned bit = 1u << slots[i];
        if (seen & bit) {
            throw std::invalid_argument("duplicate Qwen4 slot");
        }
        seen |= bit;
        source[slots[i]] = i;
    }
    for (int i = 0; i < count; ++i) {
        e.slots[slots[i]].mtp_token = -1;
    }
    const int width     = e.cfg.max_batch_rows;
    // Canonical order keeps the graph reusable across scheduler rotations.
    int       next_slot = 0;
    int       results[kMaxARRows];
    for (int off = 0; off < count; off += width) {
        const int  n = std::min(width, count - off);
        DecodeTile tile{};
        int        tile_positions[kMaxARRows], tile_tokens[kMaxARRows], indices[kMaxARRows], selected[kMaxARRows];
        unsigned   mask = 0;
        tile.positions  = tile_positions;
        bool dense      = true;
        for (int r = 0; r < n; ++r) {
            while (!(seen & (1u << next_slot))) {
                ++next_slot;
            }
            mask |= 1u << next_slot;
            const int i       = source[next_slot];
            indices[r]        = i;
            tile_positions[r] = positions[i];
            tile_tokens[r]    = tokens[i];
            auto & seq        = e.slots[next_slot++];
            seq.token_history.push_back(tokens[i]);
            tile.sequences[r] = &seq;
            dense &= tile.positions[r] < kQSATopK + kQSARatio - 1;
        }
        // During admission the row set often changes every step. Avoid
        // building and evicting large graphs for these one-off batches.
        TileGraph * cache = dense && mask == e.last_dense_mask ? e.graph_for(mask) : nullptr;
        e.last_dense_mask = dense ? mask : 0;
        e.decode_batch(tile_tokens, 0, n, true, true, slots[indices[0]], &tile, cache);
        if (logits) {
            for (int r = 0; r < n; ++r) {
                hip_check(hipMemcpyAsync(logits + size_t(indices[r]) * e.vocab, e.d_logits + size_t(r) * e.vocab,
                                         size_t(e.vocab) * sizeof(float), hipMemcpyDeviceToHost, e.stream),
                          "Qwen4 diagnostic logits");
            }
        }
        e.read_tokens(selected, n);
        for (int r = 0; r < n; ++r) {
            results[indices[r]] = selected[r];
        }
    }
    std::copy_n(results, count, out);
}

int Qwen4Engine::batch_speculate(int slot, int token, int position, int rows, int * out, int * verified_rows) {
    auto & e = *impl_;
    e.check_span(slot, &token, 1, position);
    auto & seq = e.slots[slot];
    if (!out || !seq.mtp_h || token != seq.mtp_token || rows < 1 || rows > 4 || rows > e.cfg.capacity - position) {
        throw std::invalid_argument("invalid Qwen4 speculative verification");
    }
    int        batch[4]  = { token };
    const int  req_depth = rows - 1;
    const bool copied    = e.cfg.mtp_min_prob == 0 && e.cfg.draft_vocab_limit == 65536 &&
                        prompt_draft(seq.token_history, seq.prompt_size, token, req_depth, batch + 1);
    const int actual_depth =
        req_depth && !copied ? e.run_mtp_chain(seq, token, seq.mtp_pos, req_depth, e.cfg.draft_vocab_limit, batch + 1) :
                               req_depth;
    const int  actual_rows = 1 + actual_depth;
    const bool deferred    = (actual_rows > 1);
    seq.token_history.insert(seq.token_history.end(), batch, batch + actual_rows);
    e.decode_batch(batch, position, actual_rows, true, !deferred, slot, nullptr, nullptr, deferred);
    int verified[4];
    e.read_tokens(verified, actual_rows);
    int committed = 1;
    while (committed < actual_rows && verified[committed - 1] == batch[committed]) {
        ++committed;
    }
    if (deferred) {
        e.commit_spec_state(seq, 0, committed);
    }
    if (committed < actual_rows) {
        seq.token_history.resize(position + committed);
        // Re-pool the boundary block after its rejected suffix is overwritten.
        for (auto & state : seq.states) {
            state.pooled_blks = std::min(state.pooled_blks, (position + committed) / kQSARatio);
        }
    }
    // Full acceptance leaves the final verified input unseen by blk.40. Fill
    // its KV from the preceding trunk hidden state before advancing the cursor.
    if (copied) {
        e.fill_copied_prefix(seq, batch, committed);
    } else if (committed == actual_rows) {
        if (actual_depth) {
            e.save_mtp_hidden(seq, actual_depth - 1);
        }
        e.run_mtp_kv_fill(seq, batch[actual_depth], seq.mtp_pos + actual_depth);
    }
    seq.mtp_pos += committed;
    seq.mtp_state.pooled_blks = std::min(seq.mtp_state.pooled_blks, seq.mtp_pos / kQSARatio);
    e.save_mtp_hidden(seq, committed - 1);
    // Async commit / kv_fill / save_mtp_hidden overlap with host token publication on the single stream.
    std::copy_n(verified, committed, out);
    seq.mtp_token = out[committed - 1];
    if (verified_rows) {
        *verified_rows = actual_rows;
    }
    return committed;
}

void Qwen4Engine::batch_speculate_multi(const SpecRequest * reqs, int count, int * out_tokens, int * out_counts, int * verified_rows) {
    auto & e = *impl_;
    if (!reqs || !out_tokens || !out_counts || count < 1 || count > e.cfg.parallel) {
        throw std::invalid_argument("invalid Qwen4 multi-slot speculative request");
    }
    int      total_rows = 0;
    int      source[kMaxARRows]{};
    // Canonical order gives scheduler rotations one graph. Three bits per
    // physical slot encode absence or width 1..4 without losing early spans.
    uint64_t graph_key = 1ull << 60;
    for (int i = 0; i < count; ++i) {
        const auto & r = reqs[i];
        e.check_span(r.slot, &r.token, 1, r.position);
        const auto & seq = e.slots[r.slot];
        if (!seq.mtp_h || r.token != seq.mtp_token || r.rows < 1 || r.rows > 4 ||
            r.rows > e.cfg.capacity - r.position || source[r.slot]) {
            throw std::invalid_argument("invalid Qwen4 multi-slot speculative span");
        }
        total_rows += r.rows;
        source[r.slot] = i + 1;
        graph_key |= uint64_t(r.rows) << (3 * r.slot);
    }
    if (count == 1 || total_rows > e.cfg.max_batch_rows || total_rows - count > e.max_snaps) {
        for (int i = 0; i < count; ++i) {
            out_counts[i] =
                batch_speculate(reqs[i].slot, reqs[i].token, reqs[i].position, reqs[i].rows, out_tokens + i * 4, verified_rows ? verified_rows + i : nullptr);
        }
        return;
    }

    int32_t    flat_tokens[kMaxARRows]{};
    int        flat_pos[kMaxARRows]{};
    SpecSpan   spans[kMaxARRows]{};
    DecodeTile tile{};
    tile.positions    = flat_pos;
    tile.spec_spans   = spans;
    tile.n_spec_spans = count;

    bool dense    = true;
    int  row_off  = 0;
    int  snap_off = 0;
    int  indices[kMaxARRows]{};
    int  slot = 0;
    for (int i = 0; i < count; ++i) {
        while (!source[slot]) {
            ++slot;
        }
        indices[i]           = source[slot++] - 1;
        const auto & r       = reqs[indices[i]];
        auto &       seq     = e.slots[r.slot];
        const int    depth   = r.rows - 1;
        flat_tokens[row_off] = r.token;
        spans[i]             = { &seq, row_off, r.rows, snap_off };
        for (int k = 0; k < r.rows; ++k) {
            flat_pos[row_off + k]       = r.position + k;
            tile.sequences[row_off + k] = &seq;
            dense &= (r.position + k) < kQSATopK + kQSARatio - 1;
        }
        row_off += r.rows;
        snap_off += depth;
    }

    total_rows = e.draft_spans(spans, count, flat_tokens, total_rows, graph_key, flat_pos, tile);
    // Recompute canonical graph_key & density after potential confidence early-stop compaction.
    graph_key  = 1ull << 60;
    dense      = true;
    for (int i = 0; i < count; ++i) {
        const auto & r       = reqs[indices[i]];
        const auto & sp      = spans[i];
        auto &       history = sp.seq->token_history;
        auto *       begin   = flat_tokens + sp.row_offset;
        history.insert(history.end(), begin, begin + sp.rows);
        graph_key |= uint64_t(sp.rows) << (3 * r.slot);
        for (int k = 0; k < sp.rows; ++k) {
            dense &= (flat_pos[sp.row_offset + k]) < kQSATopK + kQSARatio - 1;
        }
    }
    TileGraph * cache = dense ? e.graph_for(graph_key) : nullptr;
    e.decode_batch(flat_tokens, 0, total_rows, true, false, reqs[0].slot, &tile, cache, /*deferred_gdn=*/true);
    int verified[kMaxARRows]{};
    e.read_tokens(verified, total_rows);

    bool packed_fill = dense && count == 4 && e.embedding.type == 20 && e.mtp_eh_proj.type == 13 &&
                       e.mtp_layer.hc_attn_down_inject.type == 13 && e.mtp_layer.hc_attn_up.type == 13 &&
                       e.mtp_layer.wk.type == 13 && e.mtp_layer.wv.type == 13;
    for (int i = 0; i < count && packed_fill; i++) {
        packed_fill = spans[i].seq == &e.slots[i] && spans[i].rows == 2 && spans[i].seq->mtp_pos + 1 == flat_pos[2 * i];
    }
    int mask = 0;
    int span_committed[kMaxARRows]{};
    for (int i = 0; i < count; ++i) {
        const int    idx       = indices[i];
        const auto & r         = reqs[idx];
        const auto & sp        = spans[i];
        auto &       seq       = *sp.seq;
        const int    sp_rows   = sp.rows;
        if (verified_rows) {
            verified_rows[idx] = sp_rows;
        }
        const int    depth     = sp_rows - 1;
        int          committed = 1;
        while (committed < sp_rows &&
               verified[sp.row_offset + committed - 1] == flat_tokens[sp.row_offset + committed]) {
            ++committed;
        }
        span_committed[i] = committed;
        if (committed < sp_rows) {
            seq.token_history.resize(r.position + committed);
            for (auto & state : seq.states) {
                state.pooled_blks = std::min(state.pooled_blks, (r.position + committed) / kQSARatio);
            }
        }
        if (packed_fill && committed == sp_rows) {
            mask |= 1 << i;
        } else if (committed == sp_rows) {
            if (depth) {
                e.save_mtp_hidden(seq, sp.row_offset + depth - 1);
            }
            e.run_mtp_kv_fill(seq, flat_tokens[sp.row_offset + depth], seq.mtp_pos + depth);
        }
        seq.mtp_pos += committed;
        seq.mtp_state.pooled_blks = std::min(seq.mtp_state.pooled_blks, seq.mtp_pos / kQSARatio);
        e.save_mtp_hidden(seq, sp.row_offset + committed - 1);
        std::copy_n(verified + sp.row_offset, committed, out_tokens + idx * 4);
        out_counts[idx] = committed;
        seq.mtp_token   = out_tokens[idx * 4 + committed - 1];
    }
    if (mask) {
        e.packed_kv_fill(mask);
    }
    // Single fused 30-layer GDN + PLE commit for all spans; executes asynchronously while host publishes tokens!
    e.commit_spec_state(spans, span_committed, count);
}

std::vector<float> Qwen4Engine::eval_last_logits(const std::vector<int32_t> & prompt_tokens,
                                                 const std::string &          session) {
    int row = 0;
    (void) impl_->run_prefill_all(prompt_tokens, !session.empty(), &row,
                                  impl_->draft.bank && prompt_tokens.size() < 8192 && !session.empty(), session);
    std::vector<float> out(size_t(impl_->vocab));
    hip_check(hipMemcpy(out.data(), impl_->d_logits + size_t(row) * impl_->vocab, out.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              "eval_last_logits d2h");
    return out;
}

GenerationResult Qwen4Engine::generate_ar(const std::vector<int32_t> & prompt_tokens,
                                          int                          max_tokens,
                                          bool                         ignore_eos,
                                          const TokenCallback &        on_token) {
    GenerationResult res{};
    res.prompt_tokens = int(prompt_tokens.size());
    if (max_tokens <= 0) {
        return res;
    }
    const auto t0      = Clock::now();
    int32_t    token   = impl_->run_prefill_all(prompt_tokens);
    const auto t_first = Clock::now();
    res.prefill_ms     = elapsed_ms(t0, t_first);
    res.ttft_ms        = res.prefill_ms;
    res.prefill_tps    = (res.prefill_ms > 0.0) ? (1000.0 * res.prompt_tokens / res.prefill_ms) : 0.0;

    res.tokens.reserve(size_t(max_tokens));
    res.tokens.push_back(token);
    if (!ignore_eos && impl_->tok.is_eog(token)) {
        res.stopped_eog = true;
    }
    bool cancelled = on_token && !on_token(token);

    int pos = res.prompt_tokens;
    if (!res.stopped_eog && !cancelled) {
        while (int(res.tokens.size()) < max_tokens && pos < impl_->cfg.capacity) {
            impl_->slots[0].token_history.push_back(token);
            impl_->decode_batch(&token, pos, 1, true, true);
            hip_check(hipMemcpyAsync(&token, impl_->d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream),
                      "ar tok d2h");
            hip_check(hipStreamSynchronize(impl_->stream), "ar sync");
            ++pos;
            res.tokens.push_back(token);
            if (!ignore_eos && impl_->tok.is_eog(token)) {
                res.stopped_eog = true;
                break;
            }
            if (on_token && !on_token(token)) {
                break;
            }
        }
    }

    const auto t_end = Clock::now();
    res.total_ms     = elapsed_ms(t0, t_end);
    res.decode_ms    = elapsed_ms(t_first, t_end);
    const int gen    = int(res.tokens.size()) - 1;
    res.decode_tps   = (gen > 0 && res.decode_ms > 0.0) ? (1000.0 * gen / res.decode_ms) : 0.0;
    return res;
}

GenerationResult Qwen4Engine::generate_mtp(const std::vector<int32_t> & prompt_tokens,
                                           int                          max_tokens,
                                           int                          draft_depth,
                                           bool                         ignore_eos,
                                           const TokenCallback &        on_token,
                                           const std::string &          session) {
    if (draft_depth < 0 || draft_depth > (impl_->draft.bank ? 7 : 3) || (impl_->draft.bank && draft_depth < 4)) {
        throw std::invalid_argument("Expected MTP depth 0..3 or DFlash2 depth 4..7");
    }
    if (!impl_->has_mtp_block || draft_depth <= 0) {
        return generate_ar(prompt_tokens, max_tokens, ignore_eos, on_token);
    }
    bool        use_block  = impl_->draft.bank && prompt_tokens.size() < 8192;
    const bool  trim_block = use_block && draft_depth == 7 && impl_->adaptive_block;
    BlockBudget cost(max_tokens, kQSATopK + kQSARatio - 1 - int(prompt_tokens.size()));

    GenerationResult res{};
    res.prompt_tokens = int(prompt_tokens.size());
    if (max_tokens <= 0) {
        return res;
    }
    const auto t0        = Clock::now();
    int        logit_row = 0;
    bool       early     = false;
    // Sparse DFlash2 never consults the MTP voter. Only defer a whole
    // cold prompt: a checkpoint or another chunk needs its state now.
    const bool defer = trim_block && session.empty() && max_tokens > 1 && res.prompt_tokens >= kQSATopK + kQSARatio &&
                       impl_->chunk_rows(res.prompt_tokens, true) == res.prompt_tokens;
    int32_t    token = impl_->run_prefill_all(prompt_tokens, !defer, &logit_row, use_block, session, &res.cached_tokens,
                                              /*greedy=*/true, on_token ? &early : nullptr);
    const auto t_first   = Clock::now();
    res.prefill_ms       = elapsed_ms(t0, t_first);
    res.ttft_ms          = res.prefill_ms;
    res.prefill_tps = res.prefill_ms > 0.0 ? 1000.0 * (res.prompt_tokens - res.cached_tokens) / res.prefill_ms : 0.0;

    res.tokens.reserve(size_t(max_tokens));
    res.tokens.push_back(token);
    if (!ignore_eos && impl_->tok.is_eog(token)) {
        res.stopped_eog = true;
    }
    bool cancelled = on_token && !on_token(token);

    int           pos = res.prompt_tokens;
    auto &        seq = impl_->slots[0];
    DraftDepth    policy(std::min(3, draft_depth));
    DraftCoverage coverage;
    bool          full_mtp = false;
    MtpGap        gap{};
    const bool    eligible = draft_depth == 3 && impl_->cfg.parallel == 1 && impl_->cfg.mtp_min_prob == 0 &&
                          !impl_->draft.bank && !impl_->draft_extension.data && impl_->cfg.draft_vocab_limit == 65536 &&
                          impl_->mtp_q4_head.data && !impl_->d_draft_ids;
    const auto budget = trim_block ? DraftBudget::Sequential :
                        eligible   ? draft_budget(std::getenv("GUNGNIR_BUDGET_DRAFT"), res.prompt_tokens) :
                                     DraftBudget::Off;

    if (!res.stopped_eog && !cancelled) {
        const float * pending = defer ? impl_->save_mtp_prompt(res.prompt_tokens) : nullptr;
        while (int(res.tokens.size()) < max_tokens && pos < impl_->cfg.capacity) {
            const bool backfill = pending && !use_block;
            if (backfill) {
                impl_->restore_mtp_prompt(pending, prompt_tokens);
                pending = nullptr;
            }
            const int  rem = std::min(max_tokens - int(res.tokens.size()), impl_->cfg.capacity - pos);
            const bool use_confidence =
                impl_->cfg.mtp_min_prob > 0.0f || (budget != DraftBudget::Off && policy.depth() > 0);
            const int target_d = use_block ? draft_depth : (use_confidence ? std::min(3, draft_depth) : policy.depth());
            const int req_depth =
                std::min({ target_d, std::max(0, rem - 1), std::max(0, impl_->cfg.capacity - seq.mtp_pos - 1) });
            const auto start       = Clock::now();
            const bool block_cycle = use_block;
            int32_t    batch[kMaxARRows] = { token };
            int        depth       = req_depth;
            const bool copied = !block_cycle && impl_->cfg.mtp_min_prob == 0 && impl_->cfg.draft_vocab_limit == 65536 &&
                                prompt_draft(seq.token_history, res.prompt_tokens, token, req_depth, batch + 1);
            if (use_block && req_depth > 0) {
                depth     = 0;
                int limit = 7;
                if (trim_block && req_depth == 7) {
                    limit = forecast::proposal_limit(impl_->max_snaps, rem, impl_->cfg.capacity - seq.mtp_pos,
                                                     kQSATopK + kQSARatio - 1 - pos);
                    depth = forecast::propose_block(res.tokens, batch + 1, limit);
                }
                if (!depth) {
                    float confidence[7]{};
                    depth = impl_->propose(pos, batch, req_depth, trim_block, proposal_prefix(res.tokens), confidence);
                    if (depth == 7 && limit >= 11) {
                        depth = forecast::extend_neural(res.tokens, batch + 1, limit, confidence);
                    }
                }
                if (trim_block && !ignore_eos) {
                    depth = before_stop(batch + 1, depth, [&](int32_t id) { return impl_->tok.is_eog(id); });
                }
            } else if (req_depth > 0 && !copied) {
                const int limit = full_mtp                    ? impl_->vocab :
                                  impl_->draft_extension.data ? coverage.prefix(res.tokens) :
                                                                impl_->cfg.draft_vocab_limit;
                depth =
                    impl_->run_mtp_chain(seq, token, seq.mtp_pos, req_depth, limit, batch + 1, logit_row, budget, gap);
            }
            const bool sparse = pos + depth + 1 > kQSATopK + kQSARatio - 1;
            // The first interval can include pending predictor setup.
            // Use the cold estimate instead of charging it to proposal work.
            const bool warm   = !backfill && !(early && !res.spec_cycles) &&
                              (depth > 0 ? (sparse ? impl_->spec_qsa_graph_exec : impl_->spec_graph_exec) :
                                           (sparse ? impl_->qsa_graph_exec : impl_->graph_exec))[depth] != nullptr;
            static_assert(std::size(res.by_depth) == kMaxARRows);
            const bool trace = impl_->cfg.spec_stats;

            // 2. Verify all `rows` tokens in one trunk pass (deferred GDN/PLE capture, zero 63 MB snapshots).
            const auto   verify_start = trace ? Clock::now() : Clock::time_point{};
            const int    rows         = 1 + depth;
            const bool   deferred     = (rows > 1);
            const size_t hist_sz      = seq.token_history.size();
            for (int r = 0; r < rows; ++r) {
                seq.token_history.push_back(batch[r]);
            }
            impl_->decode_batch(batch, pos, rows, true, !deferred, 0, nullptr, nullptr, deferred);
            int verified[kMaxARRows];
            impl_->read_tokens(verified, rows);
            const auto commit_start = trace ? Clock::now() : Clock::time_point{};

            // 3. Greedy speculative acceptance check.
            int accepted = 0;
            while (accepted < depth && verified[accepted] == batch[accepted + 1]) {
                ++accepted;
            }
            const int32_t next_tok = verified[accepted];
            logit_row              = accepted;

            // 4. Single-launch deferred GDN/PLE ring commit + graphed KV catch-up on full acceptance.
            if (deferred) {
                impl_->commit_spec_state(seq, 0, accepted + 1);
            }
            if (accepted < depth) {
                seq.token_history.resize(hist_sz + size_t(accepted + 1));
                for (auto & state : seq.states) {
                    state.pooled_blks = std::min(state.pooled_blks, (pos + accepted + 1) / kQSARatio);
                }
            }
            if (use_block) {
                // Only a later proposal needs these caches. Check the
                // verified prefix and bonus, never the rejected suffix.
                const bool last =
                    accepted + 1 == rem || (!ignore_eos && std::any_of(verified, verified + accepted + 1,
                                                                       [&](int id) { return impl_->tok.is_eog(id); }));
                if (!last) {
                    impl_->warm_draft(pos, accepted + 1);
                    impl_->prefill_mtp_kv(seq, impl_->d_trunk_last, pos, accepted + 1, 0,
                                          pending ? Impl::MtpFill::SuffixOnly : Impl::MtpFill::Normal);
                }
            } else if (copied) {
                impl_->fill_copied_prefix(seq, batch, accepted + 1);
            } else if (accepted == depth && depth > 0) {
                impl_->save_mtp_hidden(seq, depth - 1);
                impl_->run_mtp_kv_fill(seq, batch[depth], seq.mtp_pos + depth);
            } else if (depth == 0 && rem > 1) {
                // AR pause: pair this token with the previous trunk hidden
                // before save_mtp_hidden overwrites it. Keep blk.40 ready to probe.
                impl_->run_mtp_kv_fill(seq, token, seq.mtp_pos);
            }

            res.spec_cycles += 1;
            res.spec_drafted += depth;
            res.spec_accepted += accepted;
            pos += (accepted + 1);
            if (use_block) {
                const bool fallback = impl_->assist_block && trim_block ?
                                          cost.fallback(depth, accepted, elapsed_ms(start, Clock::now()), warm,
                                                        impl_->relative_block ? batch : nullptr) :
                                          res.spec_cycles >= 4 && res.spec_accepted < 2 * res.spec_cycles;
                full_mtp = trim_block && impl_->relative_block && impl_->screen.three_bit && !impl_->d_draft_ids &&
                           impl_->cfg.parallel == 1 && cost.prefer_full_mtp();
                if (fallback || full_mtp || pos >= 8192) {
                    use_block = false;
                }
            } else {
                seq.mtp_pos += (accepted + 1);
                seq.mtp_state.pooled_blks = std::min(seq.mtp_state.pooled_blks, seq.mtp_pos / kQSARatio);
                impl_->save_mtp_hidden(seq, accepted);
            }
            const auto finish = Clock::now();
            if (!block_cycle && budget != DraftBudget::Off && depth > 0) {
                policy.observe_width(depth, accepted, warm ? elapsed_ms(start, finish) : 0.0);
            } else if (!block_cycle && impl_->cfg.mtp_min_prob <= 0.0f && depth == policy.depth()) {
                policy.observe(accepted, warm ? elapsed_ms(start, finish) : 0.0);
            }
            if (trace) {
                // Wall time between existing synchronization points. Deferred GPU work
                // from commit can be charged to the next draft; never fence for stats.
                auto & s = res.by_depth[depth];
                if (block_cycle && depth > 0) {
                    ++s.dflash_cycles;
                    for (int i = 0; i < accepted; ++i) {
                        ++s.dflash_accepted[i];
                    }
                }
                ++s.cycles;
                s.accepted += accepted;
                if (accepted < depth) {
                    ++s.rejected;
                    const int limit = impl_->cfg.draft_vocab_limit;
                    s.above_prefix += !block_cycle && limit > 0 && next_tok >= limit;
                }
                s.draft_ms += elapsed_ms(start, verify_start);
                s.verify_ms += elapsed_ms(verify_start, commit_start);
                s.commit_ms += elapsed_ms(commit_start, finish);
            }

            // Publish accepted drafts + bonus verified token
            for (int a = 0; a < accepted; ++a) {
                const int32_t t_pub = batch[1 + a];
                res.tokens.push_back(t_pub);
                if (!ignore_eos && impl_->tok.is_eog(t_pub)) {
                    res.stopped_eog = true;
                    break;
                }
                if (on_token && !on_token(t_pub)) {
                    cancelled = true;
                    break;
                }
            }
            if (res.stopped_eog || cancelled) {
                break;
            }
            if (int(res.tokens.size()) < max_tokens) {
                res.tokens.push_back(next_tok);
                token = next_tok;
                if (!ignore_eos && impl_->tok.is_eog(next_tok)) {
                    res.stopped_eog = true;
                    break;
                }
                if (on_token && !on_token(next_tok)) {
                    cancelled = true;
                    break;
                }
            }
            if (block_cycle && full_mtp) {
                gap = MtpGap::select(res.tokens);
            } else if (gap.end) {
                for (int i = 0; i <= accepted; ++i) {
                    gap.observe(verified[i]);
                }
            }
        }
    }

    // Include the last asynchronous rollback and cache updates in request
    // timing without adding a synchronization between speculative cycles.
    hip_check(hipStreamSynchronize(impl_->stream), "speculative generation completion");
    if (cancelled && !session.empty() && session == impl_->checkpoint.session) {
        impl_->checkpoint.session.clear();
    }
    const auto t_end = Clock::now();
    res.total_ms     = elapsed_ms(t0, t_end);
    res.decode_ms    = elapsed_ms(t_first, t_end);
    const int gen    = int(res.tokens.size()) - 1;
    res.decode_tps   = (gen > 0 && res.decode_ms > 0.0) ? (1000.0 * gen / res.decode_ms) : 0.0;
    return res;
}

}  // namespace gungnir::qwen4
