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
    const int        col = lane % 16, t = col / 4, h = col % 4;
    float            acc[8]      = {};
    auto             load_q8_grp = [&](int g, WmmaI4 & out, unsigned & dh_out) __attribute__((always_inline)) {
        out    = {};
        dh_out = 0;
        if (row < w.rows) {
            const auto * p = reinterpret_cast<const uint16_t *>(static_cast<const unsigned char *>(w.data) +
                                                                            (size_t(row) * groups + g) * 34);
            if (lane < 16) {
                dh_out = p[0];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int at = 1 + (lane / 16) * 8 + j * 2;
                out[j]       = int(unsigned(p[at]) | (unsigned(p[at + 1]) << 16));
            }
        }
    };
    WmmaI4   loaded = {};
    unsigned dh     = 0;
    if (wave < groups) {
        load_q8_grp(wave, loaded, dh);
    }
    for (int g = wave; g < groups; g += 8) {
        WmmaI4   nxt_loaded = {};
        unsigned nxt_dh     = 0;
        if (g + 8 < groups) {
            load_q8_grp(g + 8, nxt_loaded, nxt_dh);
        }
        const float  dw = __half2float(__ushort_as_half(__shfl(dh, lane % 16, 32)));
        const auto * xp = reinterpret_cast<const int *>(x + (t * groups + g) * 32 + h * 8);
        const int    q0 = xp[0], q1 = xp[1];
        __builtin_amdgcn_sched_barrier(0);
        WmmaI8 dot = {};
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
        loaded = nxt_loaded;
        dh     = nxt_dh;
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

// Coalesced 16-byte aligned MQ4 (Type=100) / RQ8 (Type=101) INT8 WMMA T=4 dense kernel.
template <int Type, bool Count>
__global__ __launch_bounds__(256) void wmma_repacked_kernel(Matrix               w,
                                                            const int8_t *       x,
                                                            const float *        dx,
                                                            float *              y,
                                                            const Control *      control,
                                                            unsigned long long * counter) {
    static_assert(Type == 100 || Type == 101);
    const int tokens = device::ready(control);
    const int lane   = int(threadIdx.x) & 31;
    const int wave   = int(threadIdx.x) >> 5;
    const int tile   = int(blockIdx.x) * 16;
    if (tile >= w.rows) {
        return;
    }
    if (tokens != 4) {
        if (tokens) {
            for (int r = wave; r < 16 && tile + r < w.rows; r += 8) {
                device::repacked_row_task<Type, Count>(w, x, dx, y, tokens, tile + r, counter);
            }
        }
        return;
    }
    __shared__ float      partial[8][16][16];
    const int             row    = tile + (lane & 15);
    const int             groups = w.cols >> 5;
    const int             nsbs   = w.cols >> 8;
    constexpr size_t      sb_sz  = (Type == 100) ? 144 : 272;
    const unsigned char * rptr   = static_cast<const unsigned char *>(w.data) + size_t(row) * nsbs * sb_sz;
    float                 acc[8] = {};

    // Software-pipelined 1-superblock-ahead VMEM prefetch + RDNA 3.5 sched_barrier overlap!
    const int col = lane & 15, t = col >> 2, h = col & 3;
    if constexpr (Type == 100) {
        uint4    raw_cur = {};
        unsigned dh_cur  = 0;
        if (row < w.rows && lane < 16) {
            dh_cur  = reinterpret_cast<const uint16_t *>(rptr)[wave];
            raw_cur = *reinterpret_cast<const uint4 *>(rptr + 16 + wave * 16);
        }
        for (int sb = 0; sb < nsbs; ++sb) {
            uint4    raw_nxt = {};
            unsigned dh_nxt  = 0;
            if (sb + 1 < nsbs && row < w.rows && lane < 16) {
                const unsigned char * pn = rptr + size_t(sb + 1) * 144;
                dh_nxt                   = reinterpret_cast<const uint16_t *>(pn)[wave];
                raw_nxt                  = *reinterpret_cast<const uint4 *>(pn + 16 + wave * 16);
            }
            const int      g  = sb * 8 + wave;
            const auto *   xp = reinterpret_cast<const int *>(x + (t * groups + g) * 32 + h * 8);
            const int      q0 = xp[0], q1 = xp[1];
            const float    dw   = __half2float(__ushort_as_half(__shfl(dh_cur, lane & 15, 32)));
            const uint32_t r[4] = { __shfl(raw_cur.x, lane & 15, 32), __shfl(raw_cur.y, lane & 15, 32),
                                    __shfl(raw_cur.z, lane & 15, 32), __shfl(raw_cur.w, lane & 15, 32) };
            __builtin_amdgcn_sched_barrier(0);
            WmmaI8 dot = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                WmmaI4    a = {}, b = {};
                const int sh = half * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned nib = (r[j] >> sh) & 0x0F0F0F0Fu;
                    a[j]               = int(((nib | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                    b[j]               = (h / 2 == half && j / 2 == h % 2) ? (j % 2 ? q1 : q0) : 0;
                }
                dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, dot, false);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int c = 2 * i + (lane >> 4);
                acc[i] += (dw * dx[(c >> 2) * groups + g]) * float(dot[i]);
            }
            raw_cur = raw_nxt;
            dh_cur  = dh_nxt;
        }
    } else {
        uint4    q4_cur = {};
        unsigned dh_cur = 0;
        if (row < w.rows) {
            if (lane < 16) {
                dh_cur = reinterpret_cast<const uint16_t *>(rptr)[wave];
            }
            q4_cur = *reinterpret_cast<const uint4 *>(rptr + 16 + wave * 32 + (lane >> 4) * 16);
        }
        for (int sb = 0; sb < nsbs; ++sb) {
            uint4    q4_nxt = {};
            unsigned dh_nxt = 0;
            if (sb + 1 < nsbs && row < w.rows) {
                const unsigned char * pn = rptr + size_t(sb + 1) * 272;
                if (lane < 16) {
                    dh_nxt = reinterpret_cast<const uint16_t *>(pn)[wave];
                }
                q4_nxt = *reinterpret_cast<const uint4 *>(pn + 16 + wave * 32 + (lane >> 4) * 16);
            }
            const int    g  = sb * 8 + wave;
            const auto * xp = reinterpret_cast<const int *>(x + (t * groups + g) * 32 + h * 8);
            const int    q0 = xp[0], q1 = xp[1];
            const WmmaI4 loaded = { int(q4_cur.x), int(q4_cur.y), int(q4_cur.z), int(q4_cur.w) };
            const float  dw     = __half2float(__ushort_as_half(__shfl(dh_cur, lane & 15, 32)));
            __builtin_amdgcn_sched_barrier(0);
            WmmaI8 dot = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                WmmaI4 a = {}, b = {};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    a[j] = __shfl(loaded[j], (lane & 15) + half * 16, 32);
                    b[j] = (h / 2 == half && j / 2 == h % 2) ? (j % 2 ? q1 : q0) : 0;
                }
                dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, dot, false);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int c = 2 * i + (lane >> 4);
                acc[i] += (dw * dx[(c >> 2) * groups + g]) * float(dot[i]);
            }
            q4_cur = q4_nxt;
            dh_cur = dh_nxt;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        partial[wave][lane & 15][2 * i + (lane >> 4)] = acc[i];
    }
    __syncthreads();
    for (int output = wave; output < 64; output += 8) {
        const int r = output >> 2, t = output & 3;
        float     v = partial[lane >> 2][r][t * 4 + (lane & 3)];
        for (int delta = 16; delta; delta >>= 1) {
            v += __shfl_xor(v, delta, 32);
        }
        if (!lane && tile + r < w.rows) {
            y[size_t(t) * w.rows + tile + r] = v;
        }
    }
    if constexpr (Count) {
        if (!threadIdx.x) {
            const int rows = w.rows - tile < 16 ? w.rows - tile : 16;
            atomicAdd(counter, static_cast<unsigned long long>(rows) * nsbs * sb_sz);
        }
    }
}
