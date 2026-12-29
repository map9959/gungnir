#include "m4_quant.hpp"
#include "m4_union_kernel.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace gungnir::m4 {
namespace {
#include "m4_wmma.hpp"

void check(hipError_t e = hipGetLastError()) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

size_t multiply(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b) {
        throw std::invalid_argument("M4 size overflow");
    }
    return a * b;
}

int projection_blocks(int, bool, int, int) {
    return 320;
}

bool wmma_shape(int type, bool expert, int cols, int rows) {
    if ((type != 8 && type != 100 && type != 101) || expert) {
        return false;
    }
    if (cols == 2048 && rows >= 512) {
        return true;
    }
    if (cols == 512 && rows == 2048) {
        return true;
    }
    return cols == 4096 && rows == 2048;
}

using union_detail::compact_kernel;

__global__ __launch_bounds__(128) void
quantize_kernel(const float * x, int8_t * q, float * d, float * s, int cols, bool separate, const Control * c) {
    const size_t groups = size_t(device::ready(c)) * (separate ? 8 : 1) * (cols / 32);
    for (size_t group = size_t(blockIdx.x) * 4 + threadIdx.x / 32; group < groups; group += size_t(gridDim.x) * 4) {
        device::quantize_group(x, q, d, s, group);
    }
}

template <int Type, bool Count>
__global__ __launch_bounds__(128) void project_repacked_kernel(Matrix               w,
                                                               const int8_t *       q,
                                                               const float *        scale,
                                                               float *              y,
                                                               const Control *      c,
                                                               unsigned long long * counter) {
    const int tokens = device::ready(c);
    if (!tokens) {
        return;
    }
    for (int row = int(blockIdx.x) * 4 + int(threadIdx.x) / 32; row < w.rows; row += int(gridDim.x) * 4) {
        device::repacked_row_task<Type, Count>(w, q, scale, y, tokens, row, counter);
    }
}

template <int Type, bool Count, bool Expert, int Cols = 0, int Rows = 0>
__global__ __launch_bounds__(128) void project_kernel(Matrix               w,
                                                      const int8_t *       q,
                                                      const float *        scale,
                                                      float *              y,
                                                      const Control *      c,
                                                      const ExpertUnion *  u,
                                                      bool                 separate,
                                                      unsigned long long * counter) {
    if constexpr (Cols) {
        w.cols = Cols;
    }
    if constexpr (Rows) {
        w.rows = Rows;
    }
    const int tokens = device::ready(c);
    if (!tokens || (Expert && u->error)) {
        return;
    }
    const size_t tasks = size_t(Expert ? u->count : 1) * w.rows;
    for (size_t task = size_t(blockIdx.x) * 4 + threadIdx.x / 32; task < tasks; task += size_t(gridDim.x) * 4) {
        device::union_row_task<Type, Count>(w, q, scale, y, tokens, Expert ? &u->entries[task / w.rows] : nullptr,
                                            separate, Expert ? int(task % w.rows) : int(task), counter);
    }
}

__global__ __launch_bounds__(256) void f32_kernel(Matrix               w,
                                                  const float *        x,
                                                  float *              y,
                                                  const Control *      c,
                                                  int                  threads,
                                                  unsigned long long * counter) {
    __shared__ float scratch[32];
    const int        tokens = device::ready(c);
    if (!tokens) {
        return;
    }
    for (size_t row = blockIdx.x; row < size_t(w.rows); row += gridDim.x) {
        device::f32_row_task(w, x, y, tokens, int(row), threads, scratch);
        if (counter && !threadIdx.x) {
            atomicAdd(counter, static_cast<unsigned long long>(w.cols) * 4);
        }
    }
}

template <int Type, bool Expert, int Cols = 0, int Rows = 0>
void launch_shape(Matrix               w,
                  const int8_t *       q,
                  const float *        scale,
                  float *              out,
                  const Control *      c,
                  const ExpertUnion *  u,
                  bool                 separate,
                  unsigned long long * counter,
                  hipStream_t          stream) {
    // Only public matrix geometry selects the opt-in grid. T/union stay on device.
    const int blocks = projection_blocks(Type, Expert, Cols ? Cols : w.cols, Rows ? Rows : w.rows);
    if (counter) {
        project_kernel<Type, true, Expert, Cols, Rows>
            <<<blocks, 128, 0, stream>>>(w, q, scale, out, c, u, separate, counter);
    } else {
        project_kernel<Type, false, Expert, Cols, Rows>
            <<<blocks, 128, 0, stream>>>(w, q, scale, out, c, u, separate, nullptr);
    }
}

template <int Type>
void launch(Matrix               w,
            const int8_t *       q,
            const float *        scale,
            float *              out,
            const Control *      c,
            const ExpertUnion *  u,
            bool                 separate,
            unsigned long long * counter,
            hipStream_t          stream) {
    if (u) {
        if (w.cols == 2048 && w.rows == 512) {
            launch_shape<Type, true, 2048, 512>(w, q, scale, out, c, u, separate, counter, stream);
            return;
        }
        if (w.cols == 512 && w.rows == 2048) {
            launch_shape<Type, true, 512, 2048>(w, q, scale, out, c, u, separate, counter, stream);
            return;
        }
        launch_shape<Type, true>(w, q, scale, out, c, u, separate, counter, stream);
    } else {
        if constexpr (Type == 8) {
            if (w.cols == 2048) {
                launch_shape<Type, false, 2048>(w, q, scale, out, c, u, separate, counter, stream);
                return;
            }
            if (w.cols == 4096) {
                launch_shape<Type, false, 4096>(w, q, scale, out, c, u, separate, counter, stream);
                return;
            }
            if (w.cols == 512) {
                launch_shape<Type, false, 512>(w, q, scale, out, c, u, separate, counter, stream);
                return;
            }
        }
        launch_shape<Type, false>(w, q, scale, out, c, u, separate, counter, stream);
    }
}

template <class F> void resource(const char * name, F f, int threads) {
    hipFuncAttributes a{};
    int               blocks = 0;
    check(hipFuncGetAttributes(&a, reinterpret_cast<const void *>(f)));
    check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, threads, 0));
    std::printf("resource,%s,threads=%d,regs=%d,static_shared=%zu,local=%zu,blocks_per_CU=%d\n", name, threads,
                a.numRegs, a.sharedSizeBytes, a.localSizeBytes, blocks);
}
}  // namespace

void compact(const int * ids, const Control * c, int experts, ExpertUnion * u, hipStream_t stream) {
    if (!ids || !c || !u || experts < 8) {
        throw std::invalid_argument("invalid M4 union arguments");
    }
    compact_kernel<<<1, 32, 0, stream>>>(ids, c, experts, u);
    check();
}

void quantize(const float *   x,
              int8_t *        q,
              float *         d,
              float *         s,
              int             cols,
              bool            separate,
              const Control * c,
              hipStream_t     stream) {
    if (!x || !q || !d || !s || !c || cols <= 0 || cols % 32) {
        throw std::invalid_argument("invalid M4 quantize arguments");
    }
    multiply(size_t(cols), 32 * sizeof(float));
    quantize_kernel<<<160, 128, 0, stream>>>(x, q, d, s, cols, separate, c);
    check();
}

Matrix detail::validate_project(Matrix              w,
                                const int8_t *      q,
                                const float *       scale,
                                float *             out,
                                const Control *     c,
                                const ExpertUnion * u,
                                bool                separate) {
    const bool is_rep = (w.type == 100 || w.type == 101);
    if (!w.data || !q || !scale || !out || !c || w.cols <= 0 || w.rows <= 0 || w.experts <= 0 ||
        (w.type != 8 && w.type != 12 && w.type != 13 && w.type != 14 && !is_rep) ||
        w.cols % ((w.type == 8 || is_rep) ? 32 : 256) || (!u && (w.experts != 1 || separate)) ||
        (is_rep && (u || w.experts != 1 || separate)) ||
        reinterpret_cast<uintptr_t>(w.data) % ((w.type == 12 || w.type == 13 || is_rep) ? 4 : 2) ||
        reinterpret_cast<uintptr_t>(q) % 4) {
        throw std::invalid_argument("invalid M4 projection arguments");
    }
    const size_t bytes = multiply(multiply(size_t(w.cols / ((w.type == 8 || is_rep) ? 32 : 256)), w.type == 8   ? 34 :
                                                                                                  w.type == 100 ? 18 :
                                                                                                  w.type == 101 ? 34 :
                                                                                                  w.type == 12  ? 144 :
                                                                                                  w.type == 13  ? 176 :
                                                                                                                  210),
                                  w.rows);
    if (!w.expert_stride && w.experts == 1) {
        w.expert_stride = bytes;
    }
    if (w.expert_stride < bytes || w.expert_stride % ((w.type == 12 || w.type == 13 || is_rep) ? 4 : 2)) {
        throw std::invalid_argument("invalid M4 expert stride");
    }
    multiply(w.expert_stride, w.experts);
    multiply(size_t(w.rows), 32 * sizeof(float));
    return w;
}

static bool valid_q8_2048(Matrix m, int n) {
    return m.data && m.type == 8 && m.experts == 1 && m.cols == 2048 && m.rows == n &&
           reinterpret_cast<uintptr_t>(m.data) % 2 == 0 && (!m.expert_stride || m.expert_stride >= size_t(n) * 64 * 34);
}

void project_gdn(Matrix         w,
                 Matrix         ba,
                 const int8_t * q,
                 const float *  scale,
                 float *        out,
                 float *        aux,
                 int            rows,
                 hipStream_t    stream) {
    if (rows < 5 || rows > 16 || !valid_q8_2048(w, 12288) || !valid_q8_2048(ba, 64) || !q || !scale || !out || !aux ||
        reinterpret_cast<uintptr_t>(q) % 16) {
        throw std::invalid_argument("invalid Qwen4 GDN projection arguments");
    }
    if (rows == 8) {
        wmma_dense_eight<64, DenseSet::GDN><<<(12288 + 64) / 16, 256, 0, stream>>>(w, q, scale, out, ba, aux);
    } else if (rows == 12) {
        wmma_wide_kernel<8, DenseSet::GDN, 6, 4, 64>
            <<<(12288 + 64) / 16, 256, 0, stream>>>(w, q, scale, out, rows, ba, aux);
    } else if (rows == 16) {
        wmma_wide_kernel<8, DenseSet::GDN, 8, 4, 64>
            <<<(12288 + 64) / 16, 256, 0, stream>>>(w, q, scale, out, rows, ba, aux);
    } else if (rows <= 8) {
        wmma_wide_kernel<8, DenseSet::GDN, 4, 2>
            <<<(12288 + 64) / 16, 256, 0, stream>>>(w, q, scale, out, rows, ba, aux);
    } else {
        wmma_wide_kernel<8, DenseSet::GDN><<<(12288 + 64) / 16, 256, 0, stream>>>(w, q, scale, out, rows, ba, aux);
    }
    check();
}

void project_qkv(Matrix         wq,
                 Matrix         wk,
                 Matrix         wv,
                 const int8_t * q,
                 const float *  scale,
                 float *        out_q,
                 float *        out_k,
                 float *        out_v,
                 int            rows,
                 hipStream_t    stream) {
    if (!valid_q8_2048(wq, 8192) || !valid_q8_2048(wk, 512) || !valid_q8_2048(wv, 512) || !q ||
        (rows != 8 && rows != 12 && rows != 16) || reinterpret_cast<uintptr_t>(q) % (rows == 8 ? 8 : 16) || !scale ||
        !out_q || !out_k || !out_v) {
        throw std::invalid_argument("invalid Qwen4 QKV projection arguments");
    }
    if (rows == 8) {
        wmma_dense_eight<64, DenseSet::QKV><<<9216 / 16, 256, 0, stream>>>(wq, q, scale, out_q, wk, out_k, wv, out_v);
    } else if (rows == 12) {
        wmma_wide_kernel<8, DenseSet::QKV, 6, 4, 64>
            <<<9216 / 16, 256, 0, stream>>>(wq, q, scale, out_q, rows, wk, out_k, wv, out_v);
    } else {
        wmma_wide_kernel<8, DenseSet::QKV, 8, 4, 64>
            <<<9216 / 16, 256, 0, stream>>>(wq, q, scale, out_q, rows, wk, out_k, wv, out_v);
    }
    check();
}

void shared_down_eight(Matrix         w,
                       const int8_t * q,
                       const float *  scale,
                       float *        out,
                       const float *  experts,
                       const float *  weights,
                       const float *  gate,
                       hipStream_t    stream) {
    if (w.type != 8 || w.cols != 512 || w.rows != 2048 || w.experts != 1 || !w.data ||
        (w.expert_stride && w.expert_stride < 2048 * 16 * 34) || reinterpret_cast<uintptr_t>(w.data) % 2 || !q ||
        reinterpret_cast<uintptr_t>(q) % 8 || !scale || !out || !experts || !weights || !gate) {
        throw std::invalid_argument("invalid shared down projection arguments");
    }
    wmma_dense_eight<16, DenseSet::SharedDown>
        <<<128, 256, 0, stream>>>(w, q, scale, out, {}, nullptr, {}, nullptr, experts, weights, gate);
    check();
}

void pack_mask_ffn(unsigned char * weights, int cols, void * scratch, size_t bytes, hipStream_t stream) {
    // Pack each half through the unused draft logits. The compressed first
    // half ends before the remaining Q8 source, so the copies can be in place.
    constexpr int half = 2048 * 6144 / 32 / 2;
    if ((cols != 2048 && cols != 6144) || bytes < half * 26) {
        throw std::invalid_argument("invalid mask FFN packing");
    }
    for (int i = 0; i < 2; ++i) {
        pack_mask_six<<<half * 2 / 256, 256, 0, stream>>>(weights + i * half * 34,
                                                          static_cast<unsigned char *>(scratch), cols / 32);
        check();
        check(hipMemcpyAsync(weights + i * half * 26, scratch, half * 26, hipMemcpyDeviceToDevice, stream));
    }
}

void project_mask_ffn(Matrix w, const int8_t * q, const float * scale, float * out, hipStream_t stream) {
    if (w.cols == 2048 && w.rows == 6144) {
        wmma_dense_eight<64, DenseSet::Single, true><<<384, 256, 0, stream>>>(w, q, scale, out);
    } else if (w.cols == 6144 && w.rows == 2048) {
        wmma_dense_eight<192, DenseSet::Single, true><<<128, 256, 0, stream>>>(w, q, scale, out);
    } else {
        throw std::invalid_argument("invalid mask FFN projection");
    }
    check();
}

void project_encoder(Matrix w, const int8_t * q, const float * scale, float * out, int rows, hipStream_t stream) {
    if (rows < 16 || rows > 128 || rows % 16 || w.type != 8 || w.experts != 1 ||
        !((w.cols == 10240 && w.rows == 2048) || (w.cols == 2048 && w.rows == 256)) || !w.data ||
        reinterpret_cast<uintptr_t>(w.data) % 2 || !q || reinterpret_cast<uintptr_t>(q) % 16 || !scale || !out ||
        (w.expert_stride && w.expert_stride < size_t(w.rows) * (w.cols / 32) * 34)) {
        throw std::invalid_argument("invalid DFlash2 encoder projection");
    }
    const dim3 grid(rows / 16, w.rows / 16);
    if (w.cols == 10240) {
        wmma_encoder<320><<<grid, 256, 0, stream>>>(w, q, scale, out);
    } else {
        wmma_encoder<64><<<grid, 256, 0, stream>>>(w, q, scale, out);
    }
    check();
}

void project_wide(Matrix w, const int8_t * q, const float * scale, float * out, int rows, hipStream_t stream) {
    const bool repacked = w.type == 100 || w.type == 101;
    const bool encoder  = rows > 16 && rows <= 128 && rows % 16 == 0 && w.type == 8 &&
                         ((w.cols == 10240 && w.rows == 2048) || (w.cols == 2048 && w.rows == 256)) &&
                         reinterpret_cast<uintptr_t>(q) % 16 == 0;
    if (rows < 4 || (rows > 16 && !encoder) || !w.data || !q || !scale || !out || w.experts != 1 || w.rows <= 0 ||
        (w.type != 8 && !repacked) || w.cols <= 0 || w.cols % (repacked ? 256 : 32) ||
        reinterpret_cast<uintptr_t>(w.data) % (repacked ? 16 : 2) || reinterpret_cast<uintptr_t>(q) % 4) {
        throw std::invalid_argument("invalid M4 wide projection arguments");
    }
    const size_t bytes = multiply(multiply(size_t(w.cols / 32), w.type == 100 ? 18 : 34), w.rows);
    if (w.expert_stride && w.expert_stride < bytes) {
        throw std::invalid_argument("invalid M4 wide projection stride");
    }
    const int tiles = 1 + (w.rows - 1) / 16;
    if (encoder) {
        const dim3 grid(rows / 16, tiles);
        if (w.cols == 10240) {
            wmma_wide_kernel<8, DenseSet::Single, 8, 2, 320, true><<<grid, 256, 0, stream>>>(w, q, scale, out, rows);
        } else {
            wmma_wide_kernel<8, DenseSet::Single, 8, 2, 64, true><<<grid, 256, 0, stream>>>(w, q, scale, out, rows);
        }
    } else if (w.type == 8 && rows == 8 &&
               ((w.cols == 2048 &&
                 (w.rows == 256 || w.rows == 512 || w.rows == 2048 || w.rows == 6144 || w.rows == 8192)) ||
                (w.rows == 2048 && (w.cols == 512 || w.cols == 4096 || w.cols == 6144 || w.cols == 10240)))) {
        if (reinterpret_cast<uintptr_t>(q) % 8) {
            wmma_dense_eight<0><<<tiles, 256, 0, stream>>>(w, q, scale, out);
        } else if (w.cols == 2048) {
            wmma_dense_eight<64><<<tiles, 256, 0, stream>>>(w, q, scale, out);
        } else if (w.cols == 4096) {
            wmma_dense_eight<128><<<tiles, 256, 0, stream>>>(w, q, scale, out);
        } else if (w.cols == 6144) {
            wmma_dense_eight<192><<<tiles, 256, 0, stream>>>(w, q, scale, out);
        } else if (w.cols == 10240) {
            wmma_dense_eight<320><<<tiles, 256, 0, stream>>>(w, q, scale, out);
        } else {
            wmma_dense_eight<16><<<tiles, 256, 0, stream>>>(w, q, scale, out);
        }
    } else if (w.type == 8 && w.rows == 2048 && w.cols == 4096 && rows == 12 &&
               reinterpret_cast<uintptr_t>(q) % 16 == 0) {
        wmma_wide_kernel<8, DenseSet::Single, 6, 2, 128><<<tiles, 256, 0, stream>>>(w, q, scale, out, rows);
    } else if (w.type == 8 && w.rows == 2048 && w.cols == 4096 && rows == 16 &&
               reinterpret_cast<uintptr_t>(q) % 16 == 0) {
        wmma_wide_kernel<8, DenseSet::Single, 8, 4, 128><<<tiles, 256, 0, stream>>>(w, q, scale, out, rows);
    } else if (w.type == 8 && rows <= 8) {
        wmma_wide_kernel<8, DenseSet::Single, 4, 2><<<tiles, 256, 0, stream>>>(w, q, scale, out, rows);
    } else if (w.type == 8) {
        wmma_wide_kernel<8><<<tiles, 256, 0, stream>>>(w, q, scale, out, rows);
    } else if (w.type == 100 && rows == 4) {
        wmma_repacked_kernel<100, false, true><<<tiles, 256, 0, stream>>>(w, q, scale, out, nullptr, nullptr);
    } else if (w.type == 100) {
        wmma_wide_kernel<100><<<tiles, 256, 0, stream>>>(w, q, scale, out, rows);
    } else {
        wmma_wide_kernel<101><<<tiles, 256, 0, stream>>>(w, q, scale, out, rows);
    }
    check();
}

void project(Matrix               w,
             const int8_t *       q,
             const float *        scale,
             float *              out,
             const Control *      c,
             const ExpertUnion *  u,
             bool                 separate,
             unsigned long long * counter,
             hipStream_t          stream) {
    w = detail::validate_project(w, q, scale, out, c, u, separate);
    if (wmma_shape(w.type, u || separate, w.cols, w.rows)) {
        const unsigned tiles = unsigned((size_t(w.rows) + 15) / 16);
        if (w.type == 100) {
            if (counter) {
                wmma_repacked_kernel<100, true><<<tiles, 256, 0, stream>>>(w, q, scale, out, c, counter);
            } else {
                wmma_repacked_kernel<100, false><<<tiles, 256, 0, stream>>>(w, q, scale, out, c, nullptr);
            }
        } else if (w.type == 101) {
            if (counter) {
                wmma_repacked_kernel<101, true><<<tiles, 256, 0, stream>>>(w, q, scale, out, c, counter);
            } else {
                wmma_repacked_kernel<101, false><<<tiles, 256, 0, stream>>>(w, q, scale, out, c, nullptr);
            }
        } else if (counter) {
            wmma_q8_kernel<true><<<tiles, 256, 0, stream>>>(w, q, scale, out, c, counter);
        } else {
            wmma_q8_kernel<false><<<tiles, 256, 0, stream>>>(w, q, scale, out, c, nullptr);
        }
        check();
        return;
    }
    if (w.type == 100) {
        const int blocks = std::min(1024, (w.rows + 3) / 4);
        if (counter) {
            project_repacked_kernel<100, true><<<blocks, 128, 0, stream>>>(w, q, scale, out, c, counter);
        } else {
            project_repacked_kernel<100, false><<<blocks, 128, 0, stream>>>(w, q, scale, out, c, nullptr);
        }
        check();
        return;
    }
    if (w.type == 101) {
        const int blocks = std::min(1024, (w.rows + 3) / 4);
        if (counter) {
            project_repacked_kernel<101, true><<<blocks, 128, 0, stream>>>(w, q, scale, out, c, counter);
        } else {
            project_repacked_kernel<101, false><<<blocks, 128, 0, stream>>>(w, q, scale, out, c, nullptr);
        }
        check();
        return;
    }
    switch (w.type) {
        case 8:
            launch<8>(w, q, scale, out, c, u, separate, counter, stream);
            break;
        case 12:
            launch<12>(w, q, scale, out, c, u, separate, counter, stream);
            break;
        case 13:
            launch<13>(w, q, scale, out, c, u, separate, counter, stream);
            break;
        case 14:
            launch<14>(w, q, scale, out, c, u, separate, counter, stream);
            break;
    }
    check();
}

void project_f32(Matrix               w,
                 const float *        x,
                 float *              out,
                 const Control *      c,
                 unsigned long long * counter,
                 hipStream_t          stream) {
    if (!w.data || !x || !out || !c || w.type != 0 || w.experts != 1 || w.cols <= 0 || w.cols % 2 || w.rows <= 0) {
        throw std::invalid_argument("invalid M4 F32 arguments");
    }
    multiply(multiply(size_t(w.cols), w.rows), sizeof(float));
    int     threads    = 32;
    int64_t iterations = (int64_t(w.cols) + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t count = (int64_t(w.cols) + 2 * candidate - 1) / (2 * candidate);
        if (count < iterations) {
            threads    = candidate;
            iterations = count;
        }
    }
    f32_kernel<<<std::min(w.rows, 160), 256, 0, stream>>>(w, x, out, c, threads, counter);
    check();
}

void report_resources() {
    resource("q8-wmma", wmma_q8_kernel<false>, 256);
    resource("q8-wmma-count", wmma_q8_kernel<true>, 256);
    resource("q8", project_kernel<8, false, true>, 128);
    resource("q4", project_kernel<12, false, true>, 128);
    resource("q5", project_kernel<13, false, true>, 128);
    resource("q6", project_kernel<14, false, true>, 128);
    resource("dense-8", project_kernel<8, false, false>, 128);
    resource("expert-8-2048-512", project_kernel<8, false, true, 2048, 512>, 128);
    resource("expert-8-512-2048", project_kernel<8, false, true, 512, 2048>, 128);
    resource("dense-12", project_kernel<12, false, false>, 128);
    resource("expert-12-2048-512", project_kernel<12, false, true, 2048, 512>, 128);
    resource("expert-12-512-2048", project_kernel<12, false, true, 512, 2048>, 128);
    resource("dense-13", project_kernel<13, false, false>, 128);
    resource("expert-13-2048-512", project_kernel<13, false, true, 2048, 512>, 128);
    resource("expert-13-512-2048", project_kernel<13, false, true, 512, 2048>, 128);
    resource("dense-14", project_kernel<14, false, false>, 128);
    resource("expert-14-2048-512", project_kernel<14, false, true, 2048, 512>, 128);
    resource("expert-14-512-2048", project_kernel<14, false, true, 512, 2048>, 128);
    resource("dense-8-2048", project_kernel<8, false, false, 2048>, 128);
    resource("dense-8-4096", project_kernel<8, false, false, 4096>, 128);
    resource("dense-8-512", project_kernel<8, false, false, 512>, 128);
    resource("f32", f32_kernel, 256);
    resource("compact", compact_kernel, 32);
    resource("quantize", quantize_kernel, 128);
}
}  // namespace gungnir::m4
