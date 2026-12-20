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

// Convert Q8_0 [rows, cols] (cols % 256 == 0) -> contiguous 144-byte MQ4 superblocks on GPU.
// 1 CTA (256 threads = 8 waves) per 256-element superblock!
// Exact zero at q=8, signed range [-8..+7], d = max_abs / 7.0f; byte[0..15] packs (q[i] | q[i+16]<<4).
[[maybe_unused]] static __global__ __launch_bounds__(256) void
q8_to_mq4_sb_kernel(const unsigned char * __restrict__ src, unsigned char * __restrict__ dst, size_t total_sbs) {
    const size_t sb   = size_t(blockIdx.x);
    const int    g    = int(threadIdx.x) >> 5;  // 0..7
    const int    lane = int(threadIdx.x) & 31;  // 0..31
    if (sb >= total_sbs) {
        return;
    }
    const unsigned char * sp  = src + (sb * 8 + size_t(g)) * 34;
    unsigned char *       dp  = dst + sb * 144;
    const float           d8  = __half2float(__ushort_as_half(unsigned(sp[0]) | (unsigned(sp[1]) << 8)));
    const float           val = d8 * float(reinterpret_cast<const int8_t *>(sp + 2)[lane]);
    float                 mx  = fabsf(val);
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

inline Matrix repack_q8_matrix(Matrix      src,
                               int         target_type,
                               void *&     dst_out,
                               size_t &    out_bytes,
                               hipStream_t stream = nullptr) {
    if (src.type != 8 || src.experts != 1 || src.cols % 256 != 0 ||
        (target_type != TypeMQ4 && target_type != TypeRQ8)) {
        throw std::invalid_argument("repack_q8_matrix expects single-expert Q8_0 (cols%256==0) and MQ4/RQ8 target");
    }
    const size_t total_sbs = size_t(src.rows) * (size_t(src.cols) / 256);
    out_bytes              = (target_type == TypeMQ4) ? mq4_bytes(src.rows, src.cols) : rq8_bytes(src.rows, src.cols);
    void * dst             = nullptr;
    if (hipMalloc(&dst, out_bytes) != hipSuccess) {
        throw std::runtime_error("hipMalloc failed during load-time weight repacking");
    }
    const dim3 grid(static_cast<unsigned>(total_sbs));
    if (target_type == TypeMQ4) {
        q8_to_mq4_sb_kernel<<<grid, 256, 0, stream>>>(static_cast<const unsigned char *>(src.data),
                                                      static_cast<unsigned char *>(dst), total_sbs);
    } else {
        q8_to_rq8_sb_kernel<<<grid, 256, 0, stream>>>(static_cast<const unsigned char *>(src.data),
                                                      static_cast<unsigned char *>(dst), total_sbs);
    }
    if (hipGetLastError() != hipSuccess) {
        (void) hipFree(dst);
        throw std::runtime_error("load-time weight repack kernel failed");
    }
    dst_out = dst;
    return Matrix{ dst, target_type, src.cols, src.rows, 1, out_bytes };
}

}  // namespace gungnir::repack
