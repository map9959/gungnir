#pragma once

// gfx1151/wave32; requires Q4K and HIP definitions before inclusion.
// One wave per row, with independent subgroups striding over K blocks.
// Every native weight word is loaded once and reused across all tokens.
// No expanded weights, scratch allocation, LDS, atomics, or CTA barriers.
namespace dot4_native_detail {
__device__ __forceinline__ int dot(unsigned q, unsigned x) {
    return __builtin_amdgcn_sudot4(false, q, true, x, 0, false);
}
template<int T>
__global__ __launch_bounds__(128) void gemv(
    const Q4K* __restrict__ w, const int8_t* __restrict__ xq,
    const float* __restrict__ xs, float* __restrict__ y, size_t rows, int K) {
    const int lane = threadIdx.x & 31;
    const size_t row = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    float acc[T] = {};
    // Eight lanes expose four independent K blocks for T1. Sixteen lanes
    // balance register pressure and instruction parallelism for T4.
    constexpr int subgroup = T == 1 ? 8 : 16;
    const int sublane = lane % subgroup, pos = (lane & 7) * 4;
    for (int kb = lane / subgroup; kb < K / 256; kb += 32 / subgroup) {
        const unsigned* p = reinterpret_cast<const unsigned*>(w + row * (K / 256) + kb);
        // Four coalesced header words; subgroup broadcasts replace repeated
        // metadata loads. Inactive K subgroups never supply an active shuffle.
        unsigned meta = sublane < 4 ? p[sublane] : 0;
        unsigned dh = __shfl(meta, 0, subgroup);
        unsigned a = __shfl(meta, 1, subgroup), b = __shfl(meta, 2, subgroup), c = __shfl(meta, 3, subgroup);
        float d = __half2float(__ushort_as_half(dh & 65535));
        float dm = __half2float(__ushort_as_half(dh >> 16));
        #pragma unroll
        for (int chunk = 0; chunk < 32 / subgroup; ++chunk) {
            const int pair = chunk * (subgroup / 8) + sublane / 8;
            int g = pair * 2, shift = (g & 3) * 8;
            unsigned s = g < 4 ? (a >> shift) & 0x3f3f :
                ((c >> shift) & 0x0f0f) | (((a >> shift) >> 6) & 0x0303) * 16;
            unsigned m = g < 4 ? (b >> shift) & 0x3f3f :
                (((c >> shift) >> 4) & 0x0f0f) | (((b >> shift) >> 6) & 0x0303) * 16;
            unsigned q = p[4 + chunk * subgroup + sublane];
            unsigned lo = q & 0x0f0f0f0f, hi = (q >> 4) & 0x0f0f0f0f;
            float dl = d * float(s & 255), dhigh = d * float(s >> 8);
            float ml = dm * float(m & 255), mh = dm * float(m >> 8);
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const unsigned* xp = reinterpret_cast<const unsigned*>(xq + t * K + kb * 256 + pair * 64 + pos);
                unsigned xl = xp[0], xh = xp[8];
                float sl = xs[t * (K / 32) + kb * 8 + g];
                float sh = xs[t * (K / 32) + kb * 8 + g + 1];
                // Unsigned nibble bytes times signed Q8 bytes. The dot of
                // byte-wise ones supplies the exact asymmetric-min correction.
                acc[t] += sl * (dl * float(dot(lo, xl)) - ml * float(dot(0x01010101, xl)));
                acc[t] += sh * (dhigh * float(dot(hi, xh)) - mh * float(dot(0x01010101, xh)));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int delta = 16; delta; delta /= 2) acc[t] += __shfl_down(acc[t], delta);
        if (lane == 0) y[row * T + t] = acc[t];
    }
}
} // namespace dot4_native_detail
inline void launch_dot4_native(int T, const Q4K* w, const int8_t* xq,
                               const float* xs, float* y, size_t rows, int K) {
    if (!rows) return;
    if (T == 1) dot4_native_detail::gemv<1><<<(rows + 3) / 4, 128>>>(w, xq, xs, y, rows, K);
    else dot4_native_detail::gemv<4><<<(rows + 3) / 4, 128>>>(w, xq, xs, y, rows, K);
}
