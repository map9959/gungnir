#pragma once

#include "backend.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace gungnir::repack {

// Native gfx1151-coalesced CONTIGUOUS 256-element superblock formats (100% 16-byte aligned, ZERO split-plane!):
//   - TypeMQ4 (100): 256 elems = 144 bytes (16B: 8 x fp16 scales d[0..7] + 128B: 8 x 16B packed 4-bit blocks).
//                    1.89x smaller than Q8_0 (144 B vs 272 B per 256 elems), single 128B+16B DRAM burst!
//   - TypeRQ8 (101): 256 elems = 272 bytes (16B: 8 x fp16 scales d[0..7] + 256B: 8 x 32B int8 blocks).
//                    Lossless 16-byte aligned Q8_0, single contiguous 272B DRAM burst!
inline constexpr int TypeMQ4 = 100;
inline constexpr int TypeRQ8 = 101;

inline size_t mq4_bytes(int rows, int cols) {
    return size_t(rows) * (size_t(cols) / 256) * 144;
}

inline size_t rq8_bytes(int rows, int cols) {
    return size_t(rows) * (size_t(cols) / 256) * 272;
}

// Convert Q8_0 [rows, cols] (cols % 256 == 0) -> contiguous 272-byte RQ8 superblocks on GPU.
// 1 wave32 per 32-element sub-group (8 waves = 1 superblock of 256 elems!).
[[maybe_unused]] static __global__ __launch_bounds__(256) void
q8_to_rq8_sb_kernel(const unsigned char * __restrict__ src, unsigned char * __restrict__ dst, size_t total_sbs) {
    const size_t sb   = size_t(blockIdx.x);
    const int    g    = int(threadIdx.x) >> 5;  // 0..7 (group inside 256-elem superblock)
    const int    lane = int(threadIdx.x) & 31;  // 0..31
    if (sb >= total_sbs) {
        return;
    }
    const unsigned char * sp = src + (sb * 8 + size_t(g)) * 34;
    unsigned char *       dp = dst + sb * 272;
    dp[16 + g * 32 + lane]   = sp[2 + lane];
    if (lane == 0) {
        reinterpret_cast<uint16_t *>(dp)[g] = static_cast<uint16_t>(unsigned(sp[0]) | (unsigned(sp[1]) << 8));
    }
}

__device__ __forceinline__ void pack_wave_mq4(float val, int g, int lane, unsigned char * dp) {
    float mx = fabsf(val);
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, m, 32));
    }
    const __half d4h  = __float2half_rn(mx / 7.0f);
    const float  d4f  = __half2float(d4h);
    const float  inv  = (d4f > 0.0f) ? (1.0f / d4f) : 0.0f;
    int          q    = max(0, min(15, int(roundf(val * inv)) + 8));
    const int    q_hi = __shfl_xor(q, 16, 32);
    if (lane < 16) {
        dp[16 + g * 16 + lane] = static_cast<unsigned char>((q & 0x0F) | ((q_hi & 0x0F) << 4));
    }
    if (lane == 0) {
        reinterpret_cast<uint16_t *>(dp)[g] = __half_as_ushort(d4h);
    }
}

// Convert Q8_0 [rows, cols] (cols % 256 == 0) -> contiguous 144-byte MQ4 superblocks on GPU.
[[maybe_unused]] static __global__ __launch_bounds__(256) void
q8_to_mq4_sb_kernel(const unsigned char * __restrict__ src, unsigned char * __restrict__ dst, size_t total_sbs) {
    const size_t sb   = size_t(blockIdx.x);
    const int    g    = int(threadIdx.x) >> 5;  // 0..7
    const int    lane = int(threadIdx.x) & 31;  // 0..31
    if (sb >= total_sbs) {
        return;
    }
    const unsigned char * sp  = src + (sb * 8 + size_t(g)) * 34;
    const float           d8  = __half2float(__ushort_as_half(unsigned(sp[0]) | (unsigned(sp[1]) << 8)));
    const float           val = d8 * float(reinterpret_cast<const int8_t *>(sp + 2)[lane]);
    pack_wave_mq4(val, g, lane, dst + sb * 144);
}

// Convert Q5_K (Type 13, 176 B / 256) -> contiguous 144-byte MQ4 superblocks on GPU.
[[maybe_unused]] static __global__ __launch_bounds__(256) void
q5k_to_mq4_sb_kernel(const unsigned char * __restrict__ src, unsigned char * __restrict__ dst, size_t total_sbs) {
    const size_t sb   = size_t(blockIdx.x);
    const int    g    = int(threadIdx.x) >> 5;
    const int    lane = int(threadIdx.x) & 31;
    if (sb >= total_sbs) {
        return;
    }
    const unsigned char * sp  = src + sb * 176;
    const float           d   = __half2float(__ushort_as_half(unsigned(sp[0]) | (unsigned(sp[1]) << 8)));
    const float           dm  = __half2float(__ushort_as_half(unsigned(sp[2]) | (unsigned(sp[3]) << 8)));
    const unsigned char * s   = sp + 4;
    const int             sc  = (g < 4) ? (s[g] & 63) : ((s[g + 4] & 15) | ((s[g - 4] >> 6) << 4));
    const int             mn  = (g < 4) ? (s[g + 4] & 63) : ((s[g + 4] >> 4) | ((s[g] >> 6) << 4));
    const int             qlo = (sp[48 + (g >> 1) * 32 + lane] >> ((g & 1) * 4)) & 15;
    const int             qhi = (sp[16 + lane] >> g) & 1;
    const float           val = fmaf(d * float(sc), float(qlo | (qhi << 4)), -(dm * float(mn)));
    pack_wave_mq4(val, g, lane, dst + sb * 144);
}

// Convert Q6_K (Type 14, 210 B / 256) -> contiguous 144-byte MQ4 superblocks on GPU.
[[maybe_unused]] static __global__ __launch_bounds__(256) void
q6k_to_mq4_sb_kernel(const unsigned char * __restrict__ src, unsigned char * __restrict__ dst, size_t total_sbs) {
    const size_t sb   = size_t(blockIdx.x);
    const int    g    = int(threadIdx.x) >> 5;
    const int    lane = int(threadIdx.x) & 31;
    if (sb >= total_sbs) {
        return;
    }
    const unsigned char * sp    = src + sb * 210;
    const float           d     = __half2float(__ushort_as_half(unsigned(sp[208]) | (unsigned(sp[209]) << 8)));
    const int             hblk  = g >> 2;
    const int             plane = g & 3;
    const int8_t *        scs   = reinterpret_cast<const int8_t *>(sp + 192);
    const float           sc    = float(scs[g * 2 + (lane >> 4)]);
    const int             qlo   = (sp[hblk * 64 + (plane & 1) * 32 + lane] >> ((plane >> 1) * 4)) & 15;
    const int             qhi   = (sp[128 + hblk * 32 + lane] >> (2 * plane)) & 3;
    const float           val   = (d * sc) * float((qlo | (qhi << 4)) - 32);
    pack_wave_mq4(val, g, lane, dst + sb * 144);
}

inline size_t repacked_bytes(Matrix src, int target_type) {
    return target_type == TypeMQ4 ? mq4_bytes(src.rows, src.cols) : rq8_bytes(src.rows, src.cols);
}

inline Matrix repack_matrix(Matrix      src,
                            int         target_type,
                            void *&     dst_out,
                            size_t &    out_bytes,
                            hipStream_t stream = nullptr) {
    if (src.experts != 1 || src.cols % 256 != 0 || (target_type != TypeMQ4 && target_type != TypeRQ8)) {
        throw std::invalid_argument("repack_matrix expects single-expert matrix (cols%256==0) and MQ4/RQ8 target");
    }
    if (target_type == TypeRQ8 && src.type != 8) {
        throw std::invalid_argument("TypeRQ8 repacking requires Q8_0 source");
    }
    if (target_type == TypeMQ4 && src.type != 8 && src.type != 13 && src.type != 14) {
        throw std::invalid_argument("TypeMQ4 repacking requires Q8_0, Q5_K, or Q6_K source");
    }
    const size_t total_sbs = size_t(src.rows) * (size_t(src.cols) / 256);
    out_bytes              = repacked_bytes(src, target_type);
    void * dst             = nullptr;
    if (hipMalloc(&dst, out_bytes) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed during load-time weight repacking");
    }
    const dim3 grid(static_cast<unsigned>(total_sbs));
    if (target_type == TypeRQ8) {
        q8_to_rq8_sb_kernel<<<grid, 256, 0, stream>>>(static_cast<const unsigned char *>(src.data),
                                                      static_cast<unsigned char *>(dst), total_sbs);
    } else if (src.type == 8) {
        q8_to_mq4_sb_kernel<<<grid, 256, 0, stream>>>(static_cast<const unsigned char *>(src.data),
                                                      static_cast<unsigned char *>(dst), total_sbs);
    } else if (src.type == 13) {
        q5k_to_mq4_sb_kernel<<<grid, 256, 0, stream>>>(static_cast<const unsigned char *>(src.data),
                                                       static_cast<unsigned char *>(dst), total_sbs);
    } else {
        q6k_to_mq4_sb_kernel<<<grid, 256, 0, stream>>>(static_cast<const unsigned char *>(src.data),
                                                       static_cast<unsigned char *>(dst), total_sbs);
    }
    if (hipGetLastError() != hipSuccess) {
        (void) hipFree(dst);
        throw std::runtime_error("load-time weight repack kernel failed");
    }
    dst_out = dst;
    return Matrix{ dst, target_type, src.cols, src.rows, 1, out_bytes };
}

inline Matrix repack_q8_matrix(Matrix      src,
                               int         target_type,
                               void *&     dst_out,
                               size_t &    out_bytes,
                               hipStream_t stream = nullptr) {
    return repack_matrix(src, target_type, dst_out, out_bytes, stream);
}

}  // namespace gungnir::repack
