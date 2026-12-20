// Exact dense-Q8 T4 specialization. Included inside m4's anonymous namespace.
using WmmaI4 = int __attribute__((ext_vector_type(4)));
using WmmaI8 = int __attribute__((ext_vector_type(8)));

template <bool Count>
__global__ __launch_bounds__(256) void wmma_q8_kernel(Matrix               w,
                                                      const int8_t *       x,
                                                      const float *        dx,
                                                      float *              y,
                                                      const Control *      control,
                                                      unsigned long long * counter) {
    const int tokens = device::ready(control);
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int tile = int(blockIdx.x) * 16;
    // CTA-uniform: protect guards and Count1 even for an erroneous empty-tail CTA.
    if (tile >= w.rows) {
        return;
    }
    if (tokens != 4) {
        if (tokens) {
            // Exactly this CTA's sixteen rows: each of eight waves owns two.
            for (int r = wave; r < 16 && tile + r < w.rows; r += 8) {
                device::union_row_task<8, Count>(w, x, dx, y, tokens, nullptr, false, tile + r, counter);
            }
        }
        return;
    }
    __shared__ float partial[8][16][16];
    const int        row = tile + lane % 16, groups = w.cols / 32;
    float            acc[8] = {};
    for (int g = wave; g < groups; g += 8) {
        WmmaI4   loaded = {};
        unsigned dh     = 0;
        if (row < w.rows) {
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
        const float  dw  = __half2float(__ushort_as_half(__shfl(dh, lane % 16, 32)));
        const int    col = lane % 16, t = col / 4, h = col % 4;
        const auto * xp = reinterpret_cast<const int *>(x + (t * groups + g) * 32 + h * 8);
        const int    q0 = xp[0], q1 = xp[1];
        WmmaI8       dot = {};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            WmmaI4 a = {}, b = {};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = __shfl(loaded[j], lane % 16 + half * 16, 32);
                b[j] = (h / 2 == half && j / 2 == h % 2) ? (j % 2 ? q1 : q0) : 0;
            }
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, dot, false);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = 2 * i + lane / 16;
            acc[i] += (dw * dx[(c / 4) * groups + g]) * float(dot[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        partial[wave][lane % 16][2 * i + lane / 16] = acc[i];
    }
    __syncthreads();
    for (int output = wave; output < 64; output += 8) {
        const int r = output / 4, t = output % 4;
        float     v = partial[lane / 4][r][t * 4 + lane % 4];
        for (int delta = 16; delta; delta /= 2) {
            v += __shfl_xor(v, delta, 32);
        }
        if (!lane && tile + r < w.rows) {
            y[size_t(t) * w.rows + tile + r] = v;
        }
    }
    if constexpr (Count) {
        if (!threadIdx.x) {
            const int rows = w.rows - tile < 16 ? w.rows - tile : 16;
            atomicAdd(counter, static_cast<unsigned long long>(rows) * groups * 34);
        }
    }
}
