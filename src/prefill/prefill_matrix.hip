#include "prefill_matrix.hpp"

#include <hip/hip_fp16.h>

#include <stdexcept>

namespace gungnir::matrix_prefill {
namespace {
using B16 = unsigned short __attribute__((ext_vector_type(16)));
using F8  = float __attribute__((ext_vector_type(8)));

void check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(e));
    }
}

__device__ unsigned short bf16(float x) {
    unsigned v = __float_as_uint(x);
    return (v + 0x7fff + ((v >> 16) & 1)) >> 16;
}

__device__ float half_at(const unsigned char * p) {
    return __half2float(__ushort_as_half(unsigned(p[0]) | unsigned(p[1]) << 8));
}

template <int Type> __device__ float dequant(const unsigned char * p, int k) {
    if constexpr (Type == 8) {
        p += (k / 32) * 34;
        return half_at(p) * float(reinterpret_cast<const int8_t *>(p + 2)[k % 32]);
    } else if constexpr (Type == 12 || Type == 13) {
        int          g  = k / 32;
        const auto * s  = p + 4;
        int          sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
        int          mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
        int          q  = (p[(Type == 12 ? 16 : 48) + (g / 2) * 32 + k % 32] >> ((g % 2) * 4)) & 15;
        if constexpr (Type == 13) {
            q |= ((p[16 + k % 32] >> g) & 1) << 4;
        }
        return (half_at(p) * float(sc)) * float(q) - half_at(p + 2) * float(mn);
    } else {
        int h = k / 128, j = k % 32, plane = (k % 128) / 32;
        int q = ((p[h * 64 + (plane % 2) * 32 + j] >> ((plane / 2) * 4)) & 15) |
                (((p[128 + h * 32 + j] >> (2 * plane)) & 3) << 4);
        int sc = reinterpret_cast<const int8_t *>(p + 192)[k / 16];
        return (half_at(p + 208) * float(sc)) * float(q - 32);
    }
}

__global__ void compact_kernel(const int * ids, int rows, Routing * map) {
    int e = threadIdx.x, count = 0;
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < 8; ++s) {
            if (ids[r * 8 + s] == e) {
                map->consumer[e][count++] = r * 8 + s;
            }
        }
    }
    map->count[e] = count;
}

template <int Type, int Tile>
__global__ __launch_bounds__(2 * Tile) void matrix_kernel(Matrix               w,
                                                          const int8_t *       x,
                                                          const float *        scale,
                                                          float *              y,
                                                          int                  rows,
                                                          const Routing *      map,
                                                          bool                 separate,
                                                          unsigned long long * bytes) {
    constexpr int Bytes  = Type == 8 ? 272 : Type == 12 ? 144 : Type == 13 ? 176 : 210;
    const int     expert = blockIdx.z, first_tile = map ? 0 : int(blockIdx.y) * Tile;
    const int     count = map ? map->count[expert] : rows;
    if (first_tile >= count) {
        return;
    }
    __shared__ unsigned char  compressed[16][Bytes];
    __shared__ unsigned short weights[16][256];
    __shared__ unsigned short activations[Tile][256];
    const int                 lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int                 output = blockIdx.x * 16, remaining = min(16, w.rows - output);
    // A routed CTA owns one expert/output tile and visits only its nonempty
    // consumer tiles. Dense work keeps its parallel consumer-tile grid. Weight
    // bytes still reload for each consumer tile; accumulator storage is bounded.
    const int                 last = map ? count : min(count, first_tile + Tile);
    for (int first = first_tile; first < last; first += Tile) {
        F8 acc = {};
        for (int kb = 0; kb < w.cols / 256; ++kb) {
            for (int i = threadIdx.x; i < 16 * Bytes; i += 2 * Tile) {
                int r = i / Bytes, b = i % Bytes;
                compressed[r][b] = r < remaining ?
                                       static_cast<const unsigned char *>(
                                           w.data)[(map ? size_t(expert) * w.expert_stride : 0) +
                                                   size_t(output + r) * (w.cols / 256) * Bytes + kb * Bytes + b] :
                                       0;
            }
            __syncthreads();
            for (int i = threadIdx.x; i < 16 * 256; i += 2 * Tile) {
                weights[i / 256][i % 256] = bf16(dequant<Type>(compressed[i / 256], i % 256));
            }
            for (int i = threadIdx.x; i < Tile * 256; i += 2 * Tile) {
                int   t = first + i / 256, k = kb * 256 + i % 256;
                float v = 0;
                if (t < count) {
                    int c     = map ? map->consumer[expert][t] : t;
                    int input = map && !separate ? c / 8 : c;
                    v         = float(x[size_t(input) * w.cols + k]) * scale[size_t(input) * (w.cols / 32) + k / 32];
                }
                activations[i / 256][i % 256] = bf16(v);
            }
            __syncthreads();
            for (int k = 0; k < 256; k += 16) {
                B16 a, b;
                for (int j = 0; j < 16; ++j) {
                    a[j] = weights[lane % 16][k + j];
                    b[j] = activations[wave * 16 + lane % 16][k + j];
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a, acc);
            }
            __syncthreads();
        }
        for (int i = 0; i < 8; ++i) {
            int t = first + wave * 16 + 2 * i + lane / 16;
            if (t < count && lane % 16 < remaining) {
                int c                                      = map ? map->consumer[expert][t] : t;
                y[size_t(c) * w.rows + output + lane % 16] = acc[i];
            }
        }
        if (bytes && !threadIdx.x) {
            atomicAdd(bytes, static_cast<unsigned long long>(remaining) * (w.cols / 256) * Bytes);
        }
    }
}

template <int Type, int Tile>
void launch(Matrix               w,
            const int8_t *       x,
            const float *        s,
            float *              y,
            int                  rows,
            const Routing *      map,
            bool                 separate,
            unsigned long long * bytes,
            hipStream_t          stream) {
    matrix_kernel<Type, Tile>
        <<<dim3((w.rows + 15) / 16, map ? 1 : (rows + Tile - 1) / Tile, map ? w.experts : 1), 2 * Tile, 0, stream>>>(
            w, x, s, y, rows, map, separate, bytes);
}

template <int Tile>
void dispatch(Matrix               w,
              const int8_t *       x,
              const float *        s,
              float *              y,
              int                  rows,
              const Routing *      map,
              bool                 separate,
              unsigned long long * bytes,
              hipStream_t          stream) {
    switch (w.type) {
        case 8:
            launch<8, Tile>(w, x, s, y, rows, map, separate, bytes, stream);
            break;
        case 12:
            launch<12, Tile>(w, x, s, y, rows, map, separate, bytes, stream);
            break;
        case 13:
            launch<13, Tile>(w, x, s, y, rows, map, separate, bytes, stream);
            break;
        case 14:
            launch<14, Tile>(w, x, s, y, rows, map, separate, bytes, stream);
            break;
        default:
            throw std::invalid_argument("unsupported matrix quantization");
    }
}

template <int Type, int Tile> Resources info() {
    hipFuncAttributes a{};
    int               blocks = 0;
    check(hipFuncGetAttributes(&a, reinterpret_cast<const void *>(matrix_kernel<Type, Tile>)));
    check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, matrix_kernel<Type, Tile>, Tile * 2, 0));
    return { Tile * 2, a.numRegs, blocks, a.sharedSizeBytes, a.localSizeBytes };
}

template <int Tile> Resources info_type(int type) {
    switch (type) {
        case 8:
            return info<8, Tile>();
        case 12:
            return info<12, Tile>();
        case 13:
            return info<13, Tile>();
        case 14:
            return info<14, Tile>();
        default:
            throw std::invalid_argument("unsupported resource type");
    }
}
}  // namespace

void compact(const int * ids, int rows, Routing * map, hipStream_t stream) {
    if (!ids || !map || rows < 1 || rows > MaxRows) {
        throw std::invalid_argument("invalid matrix routing");
    }
    compact_kernel<<<1, 256, 0, stream>>>(ids, rows, map);
    check(hipGetLastError());
}

void project_bf16(Matrix               w,
                  const int8_t *       x,
                  const float *        s,
                  float *              y,
                  int                  rows,
                  const Routing *      map,
                  bool                 separate,
                  int                  tile,
                  unsigned long long * bytes,
                  hipStream_t          stream) {
    int block_bytes = w.type == 8 ? 272 : w.type == 12 ? 144 : w.type == 13 ? 176 : 210;
    if (!w.data || !x || !s || !y || rows < 1 || rows > MaxRows || w.rows < 1 || w.cols < 256 || w.cols % 256 ||
        (map ? w.experts != 256 : w.experts != 1) || (separate && !map) ||
        (map && w.expert_stride < size_t(w.rows) * (w.cols / 256) * block_bytes)) {
        throw std::invalid_argument("invalid BF16 matrix projection");
    }
    if (tile == 32) {
        dispatch<32>(w, x, s, y, rows, map, separate, bytes, stream);
    } else if (tile == 64) {
        dispatch<64>(w, x, s, y, rows, map, separate, bytes, stream);
    } else {
        throw std::invalid_argument("matrix tile must be 32 or 64");
    }
    check(hipGetLastError());
}

Resources resources(int type, int tile) {
    if (tile == 32) {
        return info_type<32>(type);
    }
    if (tile == 64) {
        return info_type<64>(type);
    }
    throw std::invalid_argument("matrix tile must be 32 or 64");
}
}  // namespace gungnir::matrix_prefill
