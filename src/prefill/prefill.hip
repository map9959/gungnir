#include "flash_attention.hpp"
#include "m4_attention.hpp"
#include "m4_quant.hpp"
#include "prefill.hpp"
#include "prefill_gdn.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gungnir::dense_wmma {
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));

// Selected geometry: sixteen waves, two T16 teams. The first team stages
// each compressed fragment once for both teams. Instantiate only Teams=2.
// Keep the validated dot8 partitions, g+=8 accumulation, and XOR reduction.
template <int Teams>
__global__ __launch_bounds__(256 * Teams) void kernel(Matrix         w,
                                                      const int8_t * x,
                                                      const float *  dx,
                                                      float *        y,
                                                      int            tokens) {
    static_assert(Teams == 2, "only the validated nonspilling geometry is enabled");
    constexpr int    Pipes = 8 / Teams;
    const int        lane = threadIdx.x % 32, wave = (threadIdx.x / 32) % 8, team = threadIdx.x / 256;
    const int        tile = blockIdx.x * 16, row = tile + lane % 16, groups = w.cols / 32;
    float            acc[Pipes][8] = {};
    __shared__ float partial[Teams][8][16][16];
    __shared__ int   staged[Teams == 2 ? 8 : 1][32][4];
    __shared__ float scales[Teams == 2 ? 8 : 1][16];
    for (int g = wave; g < groups; g += 8) {
        I4       loaded = {};
        unsigned dh     = 0;
        if (team == 0 && row < w.rows) {
            const auto * p = reinterpret_cast<const uint16_t *>(static_cast<const unsigned char *>(w.data) +
                                                                (size_t(row) * groups + g) * 34);
            if (lane < 16) {
                dh = p[0];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int at = 1 + (lane / 16) * 8 + j * 2;
                loaded[j]    = int(unsigned(p[at]) | (unsigned(p[at + 1]) << 16));
            }
        }
        float dw = 0;
        if constexpr (Teams == 2) {
            if (team == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    staged[wave][lane][j] = loaded[j];
                }
                if (lane < 16) {
                    scales[wave][lane] = __half2float(__ushort_as_half(dh));
                }
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                loaded[j] = staged[wave][lane][j];
            }
            dw = scales[wave][lane % 16];
        } else {
            dw = __half2float(__ushort_as_half(__shfl(dh, lane % 16, 32)));
        }
#pragma unroll
        for (int pipe = 0; pipe < Pipes; ++pipe) {
            const int base = (team * Pipes + pipe) * 4;
            const int col = lane % 16, t = base + col / 4, h = col % 4;
            int       q0 = 0, q1 = 0;
            if (t < tokens) {
                const auto * xp = reinterpret_cast<const int *>(x + (size_t(t) * groups + g) * 32 + h * 8);
                q0              = xp[0];
                q1              = xp[1];
            }
            I8 dot = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                I4 a = {}, b = {};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    a[j] = __shfl(loaded[j], lane % 16 + half * 16, 32);
                    b[j] = (h / 2 == half && j / 2 == h % 2) ? (j % 2 ? q1 : q0) : 0;
                }
                dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, dot, false);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int   c = 2 * i + lane / 16, token = base + c / 4;
                const float d = token < tokens ? dx[size_t(token) * groups + g] : 0.f;
                acc[pipe][i] += (dw * d) * float(dot[i]);
            }
        }
        if constexpr (Teams == 2) {
            __syncthreads();
        }
    }
#pragma unroll
    for (int pipe = 0; pipe < Pipes; ++pipe) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            partial[team][wave][lane % 16][2 * i + lane / 16] = acc[pipe][i];
        }
        __syncthreads();
        for (int output = wave; output < 64; output += 8) {
            const int r = output / 4, t = output % 4, token = (team * Pipes + pipe) * 4 + t;
            float     v = partial[team][lane / 4][r][t * 4 + lane % 4];
            for (int delta = 16; delta; delta /= 2) {
                v += __shfl_xor(v, delta, 32);
            }
            if (!lane && tile + r < w.rows && token < tokens) {
                y[size_t(token) * w.rows + tile + r] = v;
            }
        }
        __syncthreads();
    }
}

template <int Teams> inline void launch(Matrix w, const int8_t * x, const float * dx, float * y, int tokens) {
    kernel<Teams><<<(w.rows + 15) / 16, 256 * Teams>>>(w, x, dx, y, tokens);
}
}  // namespace gungnir::dense_wmma

namespace gungnir {
namespace prefill {
void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

void require(bool b, const char * s) {
    if (!b) {
        throw std::invalid_argument(s);
    }
}

// Each expert has at most one slot per row, as guaranteed by canonical top-k.
__global__ void compact_kernel(const int * ids, int rows, Routing * map) {
    int expert = threadIdx.x;
    int n      = 0;
    for (int row = 0; row < rows; ++row) {
        for (int slot = 0; slot < 8; ++slot) {
            if (ids[row * 8 + slot] == expert) {
                map->consumer[expert][n++] = row * 8 + slot;
            }
        }
    }
    map->count[expert] = n;
}

void compact(const int * ids, int rows, Routing * map) {
    require(ids && map && rows >= 1 && rows <= 64, "invalid prefill routing");
    compact_kernel<<<1, 256>>>(ids, rows, map);
    check(hipGetLastError());
}

// Extended M4 native fragment schedule. A wave owns one output channel of one
// selected expert. Each compressed fragment is loaded ONCE outside the consumer
// loop. The plane/block/FMA/reduction order for each consumer is unchanged.
template <int Type, int Consumers>
__global__ void
projection(Matrix w, const int8_t * x, const float * scale, float * y, int rows, const Routing * map, bool separate) {
    using F          = m4::device::Format<Type>;
    const int row    = blockIdx.x * 4 + threadIdx.x / 32;
    const int expert = blockIdx.y;
    const int tokens = map ? map->count[expert] : rows;
    if (row >= w.rows || tokens == 0) {
        return;
    }
    const int    lane = threadIdx.x % 32, sub = lane % F::lanes;
    const size_t pitch = size_t(w.cols / F::block) * F::bytes;
    const auto * weights =
        static_cast<const unsigned char *>(w.data) + (map ? size_t(expert) * w.expert_stride : 0) + size_t(row) * pitch;
    float acc[Consumers] = {};
    for (int block = lane / F::lanes; block < w.cols / F::block; block += 32 / F::lanes) {
        const m4::device::Fragment<Type> f(weights + size_t(block) * F::bytes, sub);
        const float                      d             = f.scale(Type == 14 ? 208 : 0);
        const float                      dm            = (Type == 12 || Type == 13) ? f.scale(2) : 0;
        float                            sd[Consumers] = {}, sm[Consumers] = {};
#pragma unroll
        for (int plane = 0; plane < (Type == 8 ? 1 : 2); ++plane) {
            const int g         = Type == 8  ? 0 :
                                  Type == 14 ? 4 * (sub / 16) + (sub % 16) / 8 + 2 * plane :
                                               2 * (sub / 4) + plane;
            unsigned  packed[2] = {};
            int       sc = 0, mn = 0;
            if constexpr (Type == 14) {
                sc = f.sc(g, sub);
            }
            if constexpr (Type == 12 || Type == 13) {
                sc = f.sc(g);
                mn = f.mn(g);
            }
#pragma unroll
            for (int j = 0; j < (Type == 14 ? 1 : 2); ++j) {
                if constexpr (Type == 12 || Type == 13) {
                    packed[j] = f.packed(g, j);
                } else if constexpr (Type == 14) {
                    packed[j] = f.packed(g, sub);
                } else {
                    packed[j] = f.packed(j);
                }
            }
#pragma unroll
            for (int t = 0; t < Consumers; ++t) {
                if (t < tokens) {
                    const int    consumer = map ? map->consumer[expert][t] : t;
                    const int    input    = map ? (separate ? consumer : consumer / 8) : t;
                    const size_t group    = size_t(input) * (w.cols / 32) + block * (F::block / 32) + g;
                    int          dot = 0, sum = 0;
#pragma unroll
                    for (int j = 0; j < (Type == 14 ? 1 : 2); ++j) {
                        const int      start = Type == 8  ? 8 * sub + 4 * j :
                                               Type == 14 ? 4 * (sub % 8) :
                                                            4 * (sub % 4) + 16 * j;
                        const unsigned xv    = *reinterpret_cast<const unsigned *>(x + group * 32 + start);
                        dot = __builtin_amdgcn_sudot4(Type == 8 || Type == 14, packed[j], true, xv, dot, false);
                        if constexpr (Type == 12 || Type == 13) {
                            sum = __builtin_amdgcn_sudot4(false, 0x01010101, true, xv, sum, false);
                        }
                    }
                    const float dx = scale[group];
                    if constexpr (Type == 8) {
                        acc[t] += (d * dx) * float(dot);
                    } else {
                        sd[t] += dx * float(dot * sc);
                        if constexpr (Type != 14) {
                            sm[t] += dx * float(sum * mn);
                        }
                    }
                }
            }
        }
        if constexpr (Type != 8) {
#pragma unroll
            for (int t = 0; t < Consumers; ++t) {
                if (t < tokens) {
                    if constexpr (Type == 14) {
                        acc[t] += d * sd[t];
                    } else {
                        acc[t] += d * sd[t] - dm * sm[t];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Consumers; ++t) {
        if (t < tokens) {
            for (int delta = 16; delta; delta /= 2) {
                acc[t] += __shfl_xor(acc[t], delta, 32);
            }
            if (!lane) {
                const int output                 = map ? map->consumer[expert][t] : t;
                y[size_t(output) * w.rows + row] = acc[t];
            }
        }
    }
}

template <int N>
void dispatch(Matrix w, const int8_t * x, const float * s, float * y, int rows, const Routing * m, bool separate) {
    dim3 grid((w.rows + 3) / 4, m ? w.experts : 1);
    switch (w.type) {
        case 8:
            projection<8, N><<<grid, 128>>>(w, x, s, y, rows, m, separate);
            break;
        case 12:
            projection<12, N><<<grid, 128>>>(w, x, s, y, rows, m, separate);
            break;
        case 13:
            projection<13, N><<<grid, 128>>>(w, x, s, y, rows, m, separate);
            break;
        case 14:
            projection<14, N><<<grid, 128>>>(w, x, s, y, rows, m, separate);
            break;
        default:
            throw std::invalid_argument("unsupported prefill quantization");
    }
}

bool dense_q8_uses_wmma(Matrix w, int rows, const Routing * map) {
    return !map && w.type == 8 && w.cols >= 2048 && rows >= 2 && rows <= 32 && w.rows <= 8192;
}

DenseQ8Resources dense_q8_resources() {
    hipFuncAttributes attr{};
    int               blocks = 0;
    check(hipFuncGetAttributes(&attr, reinterpret_cast<const void *>(dense_wmma::kernel<2>)));
    check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, dense_wmma::kernel<2>, 512, 0));
    return { 512, attr.numRegs, blocks, attr.sharedSizeBytes, attr.localSizeBytes };
}

void project(Matrix w, const int8_t * x, const float * s, float * y, int rows, const Routing * m, bool separate) {
    require(rows >= 1 && rows <= 64 && w.data && x && s && y && w.cols % 256 == 0 && w.rows > 0 &&
                (m ? w.experts == 256 : w.experts == 1) && (!separate || m),
            "invalid prefill projection");
    // Literal geometry 2: no private build flag or validation hook in serving.
    // Singleton/head, K=512, routed experts and T>32 retain native dispatch.
    if (dense_q8_uses_wmma(w, rows, m)) {
        dense_wmma::launch<2>(w, x, s, y, rows);
        check(hipGetLastError());
        return;
    }
    if (rows <= 16) {
        dispatch<16>(w, x, s, y, rows, m, separate);
    } else if (rows <= 32) {
        dispatch<32>(w, x, s, y, rows, m, separate);
    } else {
        dispatch<64>(w, x, s, y, rows, m, separate);
    }
    check(hipGetLastError());
}

// Small F32 matrices retain M4's pair/FMA/CTA reduction and share weights
// across four rows at a time. The high-byte-volume native projections use 16-64.
__global__ void f32_kernel(Matrix w, const float * x, float * y, int rows) {
    __shared__ float scratch[32];
    const int        first = blockIdx.y * 4;
    m4::device::f32_row_task(w, x + size_t(first) * w.cols, y + size_t(first) * w.rows, min(4, rows - first),
                             blockIdx.x, 256, scratch);
}

void project_f32(Matrix w, const float * x, float * y, int rows) {
    require(w.type == 0 && w.cols == 2048 && rows >= 1 && rows <= 64, "invalid prefill F32");
    f32_kernel<<<dim3(w.rows, (rows + 3) / 4), 256>>>(w, x, y, rows);
    check(hipGetLastError());
}

__global__ void norm_kernel(const float * x, const float * w, float * y) {
    __shared__ float scratch[32];
    const int        i = threadIdx.x, lane = i % 32;
    const size_t     base = size_t(blockIdx.x) * 2048;
    const float      a = x[base + i], b = x[base + i + 1024];
    float            sum = fmaf(a, a, 0.f);
    sum                  = fmaf(b, b, sum);
    for (int d = 16; d; d /= 2) {
        sum += __shfl_xor(sum, d, 32);
    }
    if (!lane) {
        scratch[i / 32] = sum;
    }
    __syncthreads();
    sum = scratch[lane];
    for (int d = 16; d; d /= 2) {
        sum += __shfl_xor(sum, d, 32);
    }
    const float scale  = rsqrtf(sum / 2048.f + 1.e-6f);
    y[base + i]        = (scale * a) * w[i];
    y[base + i + 1024] = (scale * b) * w[i + 1024];
}

void norm_rows(const float * x, const float * w, float * y, int rows) {
    norm_kernel<<<rows, 1024>>>(x, w, y);
    check(hipGetLastError());
}

__global__ void embed(Matrix w, const int * tokens, float * out) {
    const int    i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    const auto * p    = static_cast<const unsigned char *>(w.data) + (size_t(tokens[t]) * 64 + i / 32) * 34;
    out[t * 2048 + i] = __half2float(__ushort_as_half(unsigned(p[0]) | unsigned(p[1]) << 8)) *
                        reinterpret_cast<const int8_t *>(p + 2)[i % 32];
}

struct Layer {
    Matrix m[MKMatrixCount];
    void * v[MKVectorCount]{};
    bool   set = false, attention = false;
};

struct Buffers {
    float   x[64 * 2048], norm[64 * 2048], update[64 * 2048], qkv[64 * 8192], z[64 * 4096];
    float   alpha[64 * 32], beta[64 * 32], key[64 * 512], value[64 * 512], mixed[64 * 4096];
    float   router[64 * 256], weights[64 * 8], eg[64 * 4096], eu[64 * 4096], ea[64 * 4096], eo[64 * 16384];
    float   sg[64 * 512], su[64 * 512], sa[64 * 512], so[64 * 2048], gate[64];
    int     ids[64 * 8], tokens[64];
    int8_t  quant[64 * 4096];
    float   scale[64 * 128], sum[64 * 128], attention_normalized[64 * 4608];
    Routing map;
};

void shape(Matrix & m, int cols, int rows, int experts, int type) {
    require(m.data && m.cols == cols && m.rows == rows && m.experts == experts && m.type == type,
            "prefill matrix shape/type mismatch");
    const size_t bytes = size_t(cols) /
                         (type == 0 ? 1 :
                          type == 8 ? 32 :
                                      256) *
                         (type == 0  ? 4 :
                          type == 8  ? 34 :
                          type == 12 ? 144 :
                          type == 13 ? 176 :
                                       210) *
                         rows;
    if (!m.expert_stride && experts == 1) {
        m.expert_stride = bytes;
    }
    require(m.expert_stride >= bytes, "prefill matrix stride mismatch");
}
}  // namespace prefill

class PrefillHandle {
  public:
    int                capacity, block_rows, position = 0, gpu = 0;
    bool               ready = false, poisoned = false;
    int                attention_mode = 0;
    int                gdn_mode       = 0;
    prefill::Layer     layers[40];
    Matrix             embedding, head;
    const float *      norm             = nullptr;
    prefill::Buffers * b                = nullptr;
    float *            workspace        = nullptr;
    size_t             workspace_floats = 0;

    ~PrefillHandle() {
        if (b) {
            (void) hipFree(b);
        }
        if (workspace) {
            (void) hipFree(workspace);
        }
    }
};

namespace prefill {
void valid(PrefillHandle * h) {
    require(h, "null prefill handle");
    int gpu;
    check(hipGetDevice(&gpu));
    require(gpu == h->gpu, "prefill device mismatch");
}

void editable(PrefillHandle * h, int l) {
    valid(h);
    require(!h->ready && l >= 0 && l < 40, "invalid/finalized prefill layer");
}
}  // namespace prefill

PrefillHandle * prefill_create(int capacity, int rows) {
    using namespace prefill;
    require(capacity >= 256 && capacity % 256 == 0 && capacity <= 262144, "invalid prefill capacity");
    require(rows == 16 || rows == 32 || rows == 64, "prefill block must be 16, 32 or 64");
    auto h        = std::make_unique<PrefillHandle>();
    h->capacity   = capacity;
    h->block_rows = rows;
    check(hipGetDevice(&h->gpu));
    check(hipMalloc(&h->b, sizeof(Buffers)));
    // One bounded pool reused across all layers/blocks and both mixer kinds.
    h->workspace_floats = std::max(
        { gdn_workspace_floats({}), attention_workspace_floats({}, capacity), prefill_gdn_workspace_floats({}, rows) });
    check(hipMalloc(&h->workspace, sizeof(float) * h->workspace_floats));
    return h.release();
}

void prefill_set_attention_mode(PrefillHandle * h, int mode) {
    prefill::valid(h);
    prefill::require(!h->ready && (mode == 0 || mode == 1), "invalid/finalized attention mode");
    prefill::require(mode == 0 || h->capacity <= 32768, "flash capacity exceeds 32768");
    h->attention_mode = mode;
}

void prefill_set_gdn_mode(PrefillHandle * h, int mode) {
    prefill::valid(h);
    prefill::require(!h->ready && (mode == 0 || mode == 1), "invalid/finalized GDN mode");
    h->gdn_mode = mode;
}

void prefill_layer(PrefillHandle * h, int l, bool a) {
    prefill::editable(h, l);
    prefill::require(a == (l % 4 == 3), "invalid prefill layer mix");
    h->layers[l].set       = true;
    h->layers[l].attention = a;
}

void prefill_matrix(PrefillHandle * h, int l, int r, Matrix m) {
    prefill::editable(h, l);
    prefill::require(r >= 0 && r < MKMatrixCount, "invalid prefill matrix role");
    h->layers[l].m[r] = m;
}

void prefill_vector(PrefillHandle * h, int l, int r, void * p) {
    prefill::editable(h, l);
    prefill::require(r >= 0 && r < MKVectorCount && p, "invalid prefill vector role");
    h->layers[l].v[r] = p;
}

void prefill_finalize(PrefillHandle * h, Matrix embedding, Matrix head, const float * norm) {
    using namespace prefill;
    valid(h);
    require(!h->ready && norm, "invalid prefill finalize");
    shape(embedding, 2048, 248320, 1, 8);
    shape(head, 2048, 248320, 1, 8);
    for (int i = 0; i < 40; ++i) {
        auto & l = h->layers[i];
        require(l.set && l.v[AttnNorm] && l.v[PostNorm], "missing prefill layer/norm");
        if (l.attention) {
            shape(l.m[Q], 2048, 8192, 1, 8);
            shape(l.m[K], 2048, 512, 1, 8);
            shape(l.m[V], 2048, 512, 1, 8);
            shape(l.m[O], 4096, 2048, 1, 8);
            require(l.v[QueryNorm] && l.v[KeyNorm] && l.v[KeyCache] && l.v[ValueCache], "missing prefill KV/norm");
        } else {
            shape(l.m[Qkv], 2048, 8192, 1, 8);
            shape(l.m[GateZ], 2048, 4096, 1, 8);
            shape(l.m[Alpha], 2048, 32, 1, 0);
            shape(l.m[Beta], 2048, 32, 1, 0);
            shape(l.m[SOut], 4096, 2048, 1, 8);
            require(l.v[ConvWeight] && l.v[Dt] && l.v[Decay] && l.v[SsmNorm] && l.v[ConvHistory] && l.v[Recurrent],
                    "missing prefill GDN buffers");
        }
        shape(l.m[Router], 2048, 256, 1, 0);
        shape(l.m[SharedRouter], 2048, 1, 1, 0);
        shape(l.m[ExpertGate], 2048, 512, 256, i == 39 ? 13 : 12);
        shape(l.m[ExpertUp], 2048, 512, 256, i == 39 ? 13 : 12);
        shape(l.m[ExpertDown], 512, 2048, 256, i == 34 || i == 38 || i == 39 ? 14 : 13);
        shape(l.m[SharedGate], 2048, 512, 1, 8);
        shape(l.m[SharedUp], 2048, 512, 1, 8);
        shape(l.m[SharedDown], 512, 2048, 1, 8);
    }
    h->embedding = embedding;
    h->head      = head;
    h->norm      = norm;
    h->ready     = true;
}

void prefill_reset(PrefillHandle * h, int p) {
    prefill::valid(h);
    prefill::require(p >= 0 && p <= h->capacity, "invalid prefill position");
    prefill::check(hipStreamSynchronize(nullptr));
    h->position = p;
    h->poisoned = false;
}

void prefill_run(PrefillHandle * h,
                 const int *     tokens,
                 int             rows,
                 int             base,
                 float *         hidden,
                 float *         logits,
                 float *         trace) {
    using namespace prefill;
    valid(h);
    require(h->ready && !h->poisoned && tokens && hidden && rows > 0 && base == h->position && base >= 0 &&
                rows <= h->capacity - base,
            "invalid prefill run/position/capacity");
    for (int i = 0; i < rows; ++i) {
        require(tokens[i] >= 0 && tokens[i] < h->embedding.rows, "invalid prefill token");
    }
    h->poisoned = true;
    auto b      = h->b;
    for (int first = 0; first < rows; first += h->block_rows) {
        const int n = std::min(h->block_rows, rows - first);
        check(hipMemcpy(b->tokens, tokens + first, n * sizeof(int), hipMemcpyHostToDevice));
        embed<<<dim3(8, n), 256>>>(h->embedding, b->tokens, b->x);
        auto quant = [&](const float * x, int cols, bool separate = false) {
            quantize_q8_1_hip(x, b->quant, b->scale, b->sum, cols, n * (separate ? 8 : 1));
        };
        auto project = [&](Matrix w, float * out, bool expert = false, bool separate = false) {
            prefill::project(w, b->quant, b->scale, out, n, expert ? &b->map : nullptr, separate);
        };
        for (int index = 0; index < 40; ++index) {
            auto & l = h->layers[index];
            auto   v = [&](int r) {
                return static_cast<float *>(l.v[r]);
            };
            norm_rows(b->x, v(AttnNorm), b->norm, n);
            quant(b->norm, 2048);
            if (l.attention) {
                project(l.m[Q], b->qkv);
                project(l.m[K], b->key);
                project(l.m[V], b->value);
                if (h->attention_mode == 1) {
                    check(gungnir_flash_attention(b->qkv, b->key, b->value, v(QueryNorm), v(KeyNorm), n, base + first,
                                                  h->capacity, 16, 2, 256, 64, 10000000.f, l.v[KeyCache],
                                                  l.v[ValueCache], b->mixed, b->attention_normalized, 64 * 4608, 1.e-6f,
                                                  nullptr));
                } else {
                    for (int t = 0; t < n; t += 4) {
                        m4::attention_batch(b->qkv + t * 8192, b->key + t * 512, b->value + t * 512, v(QueryNorm),
                                            v(KeyNorm), std::min(4, n - t), base + first + t, h->capacity,
                                            l.v[KeyCache], l.v[ValueCache], b->mixed + t * 4096, h->workspace,
                                            b->attention_normalized);
                    }
                }
            } else {
                project(l.m[Qkv], b->qkv);
                project(l.m[GateZ], b->z);
                project_f32(l.m[Alpha], b->norm, b->alpha, n);
                project_f32(l.m[Beta], b->norm, b->beta, n);
                if (h->gdn_mode == 1) {
                    prefill_gdn_ordered({}, b->qkv, b->z, b->alpha, b->beta, v(ConvWeight), v(Dt), v(Decay), v(SsmNorm),
                                        v(ConvHistory), v(Recurrent), b->mixed, h->workspace, h->workspace_floats, n,
                                        base + first, h->capacity, 1.e-6f, nullptr);
                } else {
                    for (int t = 0; t < n; ++t) {
                        gdn_step_hip({}, b->qkv + t * 8192, b->z + t * 4096, b->alpha + t * 32, b->beta + t * 32,
                                     v(ConvWeight), v(Dt), v(Decay), v(SsmNorm), v(ConvHistory), v(Recurrent),
                                     b->mixed + t * 4096, h->workspace, 1.e-6f);
                    }
                }
            }
            quant(b->mixed, 4096);
            project(l.m[l.attention ? O : SOut], b->update);
            residual_add(b->x, b->update, n * 2048);
            norm_rows(b->x, v(PostNorm), b->norm, n);
            project_f32(l.m[Router], b->norm, b->router, n);
            project_f32(l.m[SharedRouter], b->norm, b->gate, n);
            for (int t = 0; t < n; ++t) {
                route_topk_hip_fused(b->router + t * 256, b->ids + t * 8, b->weights + t * 8, 256, 8);
            }
            compact(b->ids, n, &b->map);
            quant(b->norm, 2048);
            project(l.m[ExpertGate], b->eg, true);
            project(l.m[ExpertUp], b->eu, true);
            project(l.m[SharedGate], b->sg);
            project(l.m[SharedUp], b->su);
            silu_product(b->eg, b->eu, b->ea, n * 4096);
            quant(b->ea, 512, true);
            project(l.m[ExpertDown], b->eo, true, true);
            silu_product(b->sg, b->su, b->sa, n * 512);
            quant(b->sa, 512);
            project(l.m[SharedDown], b->so);
            for (int t = 0; t < n; ++t) {
                combine_experts_hip(b->x + t * 2048, b->eo + t * 16384, b->weights + t * 8, b->so + t * 2048,
                                    b->gate + t, 2048, 8);
            }
            if (trace) {
                check(hipMemcpyAsync(trace + (size_t(index) * rows + first) * 2048, b->x,
                                     size_t(n) * 2048 * sizeof(float), hipMemcpyDeviceToDevice));
            }
        }
        norm_rows(b->x, h->norm, b->norm, n);
        check(hipMemcpyAsync(hidden + size_t(first) * 2048, b->norm, size_t(n) * 2048 * sizeof(float),
                             hipMemcpyDeviceToDevice));
        if (logits && first + n == rows) {
            quantize_q8_1_hip(b->norm + (n - 1) * 2048, b->quant, b->scale, b->sum, 2048, 1);
            prefill::project(h->head, b->quant, b->scale, logits, 1);
        }
    }
    check(hipGetLastError());
    check(hipStreamSynchronize(nullptr));
    h->position = base + rows;
    h->poisoned = false;
}

void prefill_destroy(PrefillHandle * h) {
    if (h) {
        prefill::valid(h);
        prefill::check(hipStreamSynchronize(nullptr));
        delete h;
    }
}
}  // namespace gungnir

namespace {
thread_local std::string error;

template <class F> int guard(F f) {
    try {
        f();
        error.clear();
        return 0;
    } catch (const std::exception & e) {
        error = e.what();
        return -1;
    }
}
}  // namespace

extern "C" {
const char * g_prefill_last_error() {
    return error.c_str();
}

int g_prefill_create(int c, int b, gungnir::PrefillHandle ** h) {
    return guard([&] {
        gungnir::prefill::require(h, "null output handle");
        *h = gungnir::prefill_create(c, b);
    });
}

int g_prefill_set_attention_mode(gungnir::PrefillHandle * h, int mode) {
    return guard([&] { gungnir::prefill_set_attention_mode(h, mode); });
}

int g_prefill_set_gdn_mode(gungnir::PrefillHandle * h, int mode) {
    return guard([&] { gungnir::prefill_set_gdn_mode(h, mode); });
}

int g_prefill_layer(gungnir::PrefillHandle * h, int l, bool a) {
    return guard([&] { gungnir::prefill_layer(h, l, a); });
}

int g_prefill_matrix(gungnir::PrefillHandle * h, int l, int r, gungnir::Matrix m) {
    return guard([&] { gungnir::prefill_matrix(h, l, r, m); });
}

int g_prefill_vector(gungnir::PrefillHandle * h, int l, int r, void * p) {
    return guard([&] { gungnir::prefill_vector(h, l, r, p); });
}

int g_prefill_finalize(gungnir::PrefillHandle * h, gungnir::Matrix e, gungnir::Matrix w, const float * n) {
    return guard([&] { gungnir::prefill_finalize(h, e, w, n); });
}

int g_prefill_reset(gungnir::PrefillHandle * h, int p) {
    return guard([&] { gungnir::prefill_reset(h, p); });
}

int g_prefill_run(gungnir::PrefillHandle * h, const int * t, int n, int p, float * out, float * logits, float * trace) {
    return guard([&] { gungnir::prefill_run(h, t, n, p, out, logits, trace); });
}

int g_prefill_destroy(gungnir::PrefillHandle * h) {
    return guard([&] { gungnir::prefill_destroy(h); });
}
}
