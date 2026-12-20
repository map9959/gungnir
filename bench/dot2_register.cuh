#pragma once

// Eight Q4_K blocks of activations are cooperatively staged per CTA. Weight
// payload stays in registers: lane i loads qs word i, and lanes 0..3 each
// load one distinct header word. Shuffles distribute the four header words.
// Thus all 36 compressed words are loaded once per row/block, independent of T.
// Each wave computes four rows, reusing its activation registers across them.
// The LDS permutation makes each half2 read contiguous across a wave. Only
// activation staging needs CTA barriers (two per 2048 K, including tails).
namespace dot2_register_detail {
template<int T, int Waves = 4, int Chunk = 8, int RowsPerWave = 4>
__global__ __launch_bounds__(Waves * 32) void gemv(
    const Q4K* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, size_t rows, int K) {
    __shared__ half2v ax[T][Chunk * 128];
    const int lane = threadIdx.x % 32;
    const size_t row0 = (size_t(blockIdx.x) * Waves + threadIdx.x / 32) * RowsPerWave;
    const int nb = K / 256;
    const int c = lane / 8;
    float acc[RowsPerWave][T] = {};
    for (int base = 0; base < nb; base += Chunk) {
        const int count = nb - base < Chunk ? nb - base : Chunk;
        for (int i = threadIdx.x; i < T * count * 128; i += Waves * 32) {
            const int t = i / (count * 128), k = i % (count * 128);
            const int l = k % 32, part = (k / 32) % 4;
            const int source = (k / 128) * 128 + (l / 8) * 32 +
                               (part / 2) * 16 + (l % 8) * 2 + part % 2;
            ax[t][k] = reinterpret_cast<const half2v*>(x)[t * (K / 2) + base * 128 + source];
        }
        __syncthreads();
        if (row0 < rows) {
            for (int b = 0; b < count; ++b) {
                half2v xv[T][4];
                #pragma unroll
                for (int t = 0; t < T; ++t)
                    #pragma unroll
                    for (int v = 0; v < 4; ++v)
                        xv[t][v] = ax[t][b * 128 + v * 32 + lane];
                #pragma unroll
                for (int r = 0; r < RowsPerWave; ++r) {
                    const size_t row = row0 + r;
                    if (row < rows) {
                        const uint32_t* p = reinterpret_cast<const uint32_t*>(w + row * nb + base + b);
                        const uint32_t q = p[4 + lane];
                        const uint32_t h = lane < 4 ? p[lane] : 0;
                        const uint32_t dm = __shfl(h, 0);
                        const uint32_t s0 = __shfl(h, 1), m0 = __shfl(h, 2), sm = __shfl(h, 3);
                        union { uint32_t u; half2v v; } scales;
                        scales.u = dm;
                        const float d = float(scales.v[0]), dmin = float(scales.v[1]);
                        #pragma unroll
                        for (int hi = 0; hi < 2; ++hi) {
                            const int g = c * 2 + hi, shift = (g % 4) * 8;
                            const int ss = (s0 >> shift) & 255, mm = (m0 >> shift) & 255;
                            const int extra = (sm >> shift) & 255;
                            const int s = g < 4 ? ss & 63 : (extra & 15) | ((ss >> 6) << 4);
                            const int m = g < 4 ? mm & 63 : (extra >> 4) | ((mm >> 6) << 4);
                            const float ds = d * float(s), ms = dmin * float(m);
                            #pragma unroll
                            for (int pair = 0; pair < 2; ++pair) {
                                const int qa = (q >> (pair * 16 + hi * 4)) & 15;
                                const int qb = (q >> (pair * 16 + hi * 4 + 8)) & 15;
                                const half2v a = {(_Float16)(ds * float(qa) - ms), (_Float16)(ds * float(qb) - ms)};
                                #pragma unroll
                                for (int t = 0; t < T; ++t)
                                    acc[r][t] = __builtin_amdgcn_fdot2(a, xv[t][hi * 2 + pair], acc[r][t], false);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < RowsPerWave; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            for (int delta = 16; delta; delta /= 2) acc[r][t] += __shfl_down(acc[r][t], delta);
            if (lane == 0 && row0 + r < rows) y[(row0 + r) * T + t] = acc[r][t];
        }
}
} // namespace dot2_register_detail

inline void launch_dot2_register(int T, const Q4K* w, const __half* x,
                                float* y, size_t rows, int K) {
    if (T == 1) dot2_register_detail::gemv<1><<<(rows + 15) / 16, 128>>>(w, x, y, rows, K);
    else dot2_register_detail::gemv<4><<<(rows + 15) / 16, 128>>>(w, x, y, rows, K);
}
