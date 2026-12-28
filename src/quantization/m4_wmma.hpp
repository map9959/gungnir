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
template <int Type, bool Count, bool FixedFour = false>
__global__ __launch_bounds__(256) void wmma_repacked_kernel(Matrix               w,
                                                            const int8_t *       x,
                                                            const float *        dx,
                                                            float *              y,
                                                            const Control *      control,
                                                            unsigned long long * counter) {
    static_assert(Type == 100 || Type == 101);
    const int tokens = FixedFour ? 4 : device::ready(control);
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
            // Wide verification must match repacked_row_task: pair both nibble
            // planes of word h in integer arithmetic before applying the scale.
            const auto *   xp = reinterpret_cast<const int *>(x + (t * groups + g) * 32 + h * (FixedFour ? 4 : 8));
            const int      q0 = xp[0], q1 = xp[FixedFour ? 4 : 1];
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
                    if constexpr (FixedFour) {
                        b[j] = j == h ? (half ? q1 : q0) : 0;
                    } else {
                        b[j] = (h / 2 == half && j / 2 == h % 2) ? (j % 2 ? q1 : q0) : 0;
                    }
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

enum class DenseSet { Single, GDN, QKV, SharedDown };

// A complete tile belongs to one matrix. Preserve each matrix's output stride.
template <DenseSet Set>
__device__ __forceinline__ void
select_dense(int & row, Matrix & w, float *& y, Matrix second, float * aux, Matrix v, float * out_v) {
    if constexpr (Set == DenseSet::GDN) {
        if (row >= 12288) {
            row -= 12288;
            w = second;
            y = aux;
        }
    } else if constexpr (Set == DenseSet::QKV) {
        if (row >= 8704) {
            row -= 8704;
            w = v;
            y = out_v;
        } else if (row >= 8192) {
            row -= 8192;
            w = second;
            y = aux;
        }
    }
}

// Fixed Q8 shapes have complete 16-row tiles. Each half-wave loads one
// 16-byte half of the same block and the original FP16 scale.
template <int Groups> __device__ __forceinline__ WmmaI4 dense_half(Matrix w, int row, int g, int plane, uint16_t & d) {
    const int    groups = Groups ? Groups : w.cols / 32;
    const auto * p      = static_cast<const unsigned char *>(w.data) + (row * groups + g) * 34;
    WmmaI4       weight;
    memcpy(&d, p, 2);
    memcpy(&weight, p + 2 + plane * 16, 16);
    return weight;
}

__device__ __forceinline__ int dense_word(int word, int plane, int half) {
    const int peer = __builtin_amdgcn_permlanex16(0, word, 0x76543210, 0xfedcba98, false, false);
    return half == plane ? word : peer;
}

// Each tile holds the same 32 input channels for 16 output rows.
// Store the fourth word in the low two bits of the other three.
__global__ void pack_mask_six(const unsigned char * src, unsigned char * dst, int groups) {
    const int i    = blockIdx.x * 256 + threadIdx.x;
    const int tile = i / 32, lane = i % 32;
    const int row = tile / groups * 16 + lane % 16;
    src += (row * groups + tile % groups) * 34;
    dst += tile * 416;
    if (lane < 16) {
        __half scale;
        memcpy(&scale, src, 2);
        // Preserve the FP32 rounding step before conversion to FP16.
        // A single mixed-precision FMA can put ties on the wrong side.
        float scaled = __half2float(scale) * (127.f / 124.f);
        asm("" : "+v"(scaled));
        scale = __float2half_rn(scaled);
        memcpy(dst + 384 + 2 * lane, &scale, 2);
    }
    const auto * q = reinterpret_cast<const int8_t *>(src + 2 + (lane / 16) * 16);
    unsigned     words[4]{};
    for (int j = 0; j < 16; ++j) {
        const int code = int(roundf(float(q[j]) * (31.f / 127.f)));
        words[j / 4] |= (unsigned(code * 4) & 255u) << (8 * (j % 4));
    }
    for (int j = 0; j < 3; ++j) {
        const unsigned bits = words[j] | ((words[3] >> (2 + j * 2)) & 0x03030303u);
        memcpy(dst + 128 * j + 4 * lane, &bits, 4);
    }
}

template <int Groups> __device__ __forceinline__ WmmaI4 mask_half(Matrix w, int row, int g, int plane, uint16_t & d) {
    const auto * p = static_cast<const unsigned char *>(w.data) + (row / 16 * Groups + g) * 416;
    memcpy(&d, p + 384 + row % 16 * 2, 2);
    WmmaI4   weight{};
    unsigned last = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        unsigned bits;
        memcpy(&bits, __builtin_assume_aligned(p + 128 * j + (plane * 16 + row % 16) * 4, 4), 4);
        weight[j] = int(bits & 0xfcfcfcfcu);
        last |= (bits & 0x03030303u) << (2 + 2 * j);
    }
    weight[3] = int(last);
    return weight;
}

// Prompt encoder only. Unlike the target, scale the full integer dot
// once per Q8_0 group. Its four sublane contributions share both scales.
template <int Groups>
__global__ __launch_bounds__(256) void wmma_encoder(Matrix w, const int8_t * x, const float * dx, float * y) {
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int col = lane % 16, plane = lane / 16;
    const int row = blockIdx.y * 16 + col, first = blockIdx.x * 16;
    float     acc[8] = {};
#pragma unroll 1
    for (int g = wave; g < Groups; g += 8) {
        uint16_t     dh;
        const WmmaI4 weight = dense_half<Groups>(w, row, g, plane, dh);
        const int    ix     = (first + col) * Groups + g;
        const WmmaI4 input  = reinterpret_cast<const WmmaI4 *>(x)[2 * ix + plane];
        const float  sx = dx[ix], dw = __half2float(__ushort_as_half(dh));
        WmmaI8       dot = {};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            WmmaI4 a, b;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = dense_word(weight[j], plane, h);
                b[j] = dense_word(input[j], plane, h);
            }
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, dot, false);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += (dw * __shfl(sx, 2 * i + plane, 32)) * float(dot[i]);
        }
    }
    __shared__ float partial[8][8][32];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        partial[wave][i][lane] = acc[i];
    }
    __syncthreads();
    const float a                                = partial[0][wave][lane] + partial[4][wave][lane];
    const float b                                = partial[1][wave][lane] + partial[5][wave][lane];
    const float c                                = partial[2][wave][lane] + partial[6][wave][lane];
    const float d                                = partial[3][wave][lane] + partial[7][wave][lane];
    y[(first + 2 * wave + plane) * w.rows + row] = (a + c) + (b + d);
}

// Exactly eight tokens and complete output tiles. Pack two independent
// eight-code dots into the low/high token rows of each integer WMMA.
// Fixed sizes guarantee eight-byte activation alignment at dispatch.
// The dynamic fallback preserves project_wide's four-byte contract.
template <int Groups, DenseSet Set = DenseSet::Single, bool Six = false>
__global__ __launch_bounds__(256) void wmma_dense_eight(Matrix         w,
                                                        const int8_t * x,
                                                        const float *  dx,
                                                        float *        y,
                                                        Matrix         second  = {},
                                                        float *        aux     = nullptr,
                                                        Matrix         v       = {},
                                                        float *        out_v   = nullptr,
                                                        const float *  experts = nullptr,
                                                        const float *  weights = nullptr,
                                                        const float *  gate    = nullptr) {
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int col = lane % 16, plane = lane / 16;
    int       row = int(blockIdx.x) * 16 + col;
    select_dense<Set>(row, w, y, second, aux, v, out_v);
    const int groups    = Groups ? Groups : w.cols / 32;
    float     acc[2][8] = {};
#pragma unroll 1
    for (int g = wave; g < groups; g += 8) {
        uint16_t     d;
        const WmmaI4 weight = Six ? mask_half<Groups>(w, row, g, plane, d) : dense_half<Groups>(w, row, g, plane, d);
        const int    ix     = (col % 8) * groups + g;
        const float  sx     = dx[ix];
        float        scale[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            scale[i] = __half2float(__ushort_as_half(d)) * __shfl(sx, 2 * i + plane, 32);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            WmmaI4 a;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = dense_word(weight[j], plane, h);
            }
            int2 pair;
            memcpy(&pair, __builtin_assume_aligned(x + ix * 32 + h * 16 + (col / 8) * 8, Groups ? 8 : 4), 8);
            const WmmaI4 b = { col < 8 ? pair.x : 0, col < 8 ? pair.y : 0, col >= 8 ? pair.x : 0,
                               col >= 8 ? pair.y : 0 };
            const WmmaI8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, WmmaI8{}, false);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[h][i] += scale[i % 4] * float(dot[i]);
            }
        }
    }
    __shared__ float partial[8][2][8][32];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            partial[wave][h][i][lane] = acc[h][i];
        }
    }
    __syncthreads();
    if (wave < 4) {
        float sum[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = wave + 4 * (j % 2);
                a[k]        = partial[k][j / 2][i][lane] + partial[k + 4][j / 2][i][lane];
            }
            sum[j] = (a[0] + a[2]) + (a[1] + a[3]);
        }
        const int token = wave * 2 + plane;
        float     value = (sum[0] + sum[2]) + (sum[1] + sum[3]);
        if constexpr (Set == DenseSet::SharedDown) {
            float routed = 0;
#pragma unroll
            for (int rank = 0; rank < 8; ++rank) {
                const int i = token * 8 + rank;
                routed      = fmaf(experts[i * 2048 + row], weights[i], routed);
            }
            value = fmaf(value, 1.f / (1.f + expf(-gate[token])), routed);
        }
        y[token * w.rows + row] = value;
    }
}

// Each wave computes a 16-token x 16-output tile for every eighth K group.
// Keep the four T1 sublane dots separate through scaling and accumulation.
// Each lane holds every other token, so dispatch requires tokens <= 2*Live.
// Stage planes together to amortize barriers without combining their dots.
template <int Type, DenseSet Set = DenseSet::Single, int Live = 8, int Stage = 1, int Groups = 0, bool Encoder = false>
__global__ __launch_bounds__(256) void wmma_wide_kernel(Matrix         w,
                                                        const int8_t * x,
                                                        const float *  dx,
                                                        float *        y,
                                                        int            tokens,
                                                        Matrix         ba    = {},
                                                        float *        aux   = nullptr,
                                                        Matrix         v     = {},
                                                        float *        out_v = nullptr) {
    static_assert(Type == 8 || Type == 100 || Type == 101);
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int col = lane % 16, plane = lane / 16;
    int       row = int(Encoder ? blockIdx.y : blockIdx.x) * 16 + col;
    if constexpr (Encoder) {
        static_assert(Set == DenseSet::Single && Groups > 0 && Live == 8);
        const int first = blockIdx.x * 16;
        x += first * Groups * 32;
        dx += first * Groups;
        y += first * w.rows;
    }
    select_dense<Set>(row, w, y, ba, aux, v, out_v);
    constexpr bool fixed = Groups != 0;
    if constexpr (fixed) {
        static_assert(Type == 8 && (Live == 6 || Live == 8));
        tokens = 2 * Live;
    }
    const int groups = fixed ? Groups : w.cols / 32;
    static_assert((Live == 4 || Live == 8 || fixed) && (Stage == 1 || Stage == 2 || Stage == 4));
    float acc[4][Live] = {};
    for (int g = wave; g < groups; g += 8) {
        WmmaI4   weight = {}, input = {};
        unsigned dh = 0;
        float    sx = 0;
        if constexpr (fixed) {
            uint16_t d;
            weight = dense_half<Groups>(w, row, g, plane, d);
            dh     = d;
        } else if (row < w.rows) {
            const auto * data = static_cast<const unsigned char *>(w.data);
            if constexpr (Type == 8) {
                const auto * p = data + (size_t(row) * groups + g) * 34;
                if (!plane) {
                    uint16_t hb;
                    memcpy(&hb, p, 2);
                    dh = hb;
                }
                uint64_t q0, q1;
                memcpy(&q0, p + 2 + plane * 16, 8);
                memcpy(&q1, p + 2 + plane * 16 + 8, 8);
                weight = WmmaI4{ int(q0 & 0xFFFFFFFFull), int(q0 >> 32), int(q1 & 0xFFFFFFFFull), int(q1 >> 32) };
            } else {
                constexpr int bytes = Type == 100 ? 144 : 272;
                const auto *  p     = data + (size_t(row) * (groups / 8) + g / 8) * bytes;
                if (!plane) {
                    dh = reinterpret_cast<const uint16_t *>(p)[wave];
                }
                if (Type == 101 || !plane) {
                    const int   index = Type == 100 ? wave : 2 * wave + plane;
                    const uint4 v     = reinterpret_cast<const uint4 *>(p + 16)[index];
                    weight            = WmmaI4{ int(v.x), int(v.y), int(v.z), int(v.w) };
                }
            }
        }
        if (fixed || col < tokens) {
            // T12 duplicates the first four inputs in unused WMMA columns.
            const size_t group = size_t(fixed ? col % (2 * Live) : col) * groups + g;
            const uint4  xv    = reinterpret_cast<const uint4 *>(x + group * 32)[plane];
            input              = WmmaI4{ int(xv.x), int(xv.y), int(xv.z), int(xv.w) };
            if (fixed || !plane) {
                sx = dx[group];
            }
        }
        const float dw = __half2float(__ushort_as_half(fixed ? dh : __shfl(dh, col, 32)));
        float       scale[Live];
#pragma unroll
        for (int i = 0; i < Live; ++i) {
            scale[i] = dw * __shfl(sx, 2 * i + plane, 32);
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            WmmaI4 a = {}, b = {};
            if constexpr (Type == 100) {
                const unsigned word = __shfl(unsigned(weight[h]), col, 32);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const unsigned nib = (word >> (4 * j)) & 0x0f0f0f0fu;
                    a[j]               = int(((nib | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                    b[j]               = __shfl(input[h], col + j * 16, 32);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int k = 2 * (h % 2) + j, src = col + (h / 2) * 16;
                    a[j] = fixed ? dense_word(weight[k], plane, h / 2) : __shfl(weight[k], src, 32);
                    b[j] = fixed ? dense_word(input[k], plane, h / 2) : __shfl(input[k], src, 32);
                }
            }
            const WmmaI8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, WmmaI8{}, false);
#pragma unroll
            for (int i = 0; i < Live; ++i) {
                acc[h][i] += scale[i] * float(dot[i]);
            }
        }
    }

    __shared__ float partial[Stage][8][Live][32];
    const int        token = 2 * wave + plane;
    float            sum[4];
#pragma unroll
    for (int h = 0; h < 4; h += Stage) {
#pragma unroll
        for (int j = 0; j < Stage; ++j) {
#pragma unroll
            for (int i = 0; i < Live; ++i) {
                partial[j][wave][i][lane] = acc[h + j][i];
            }
        }
        __syncthreads();
        if (token < tokens && (fixed || row < w.rows)) {
#pragma unroll
            for (int j = 0; j < Stage; ++j) {
                const auto & p  = partial[j];
                const float  p0 = p[0][wave][lane] + p[4][wave][lane];
                const float  p1 = p[1][wave][lane] + p[5][wave][lane];
                const float  p2 = p[2][wave][lane] + p[6][wave][lane];
                const float  p3 = p[3][wave][lane] + p[7][wave][lane];
                sum[h + j]      = (p0 + p2) + (p1 + p3);
            }
        }
        if (h + Stage < 4) {
            __syncthreads();
        }
    }
    if (token < tokens && (fixed || row < w.rows)) {
        y[size_t(token) * w.rows + row] = (sum[0] + sum[2]) + (sum[1] + sum[3]);
    }
}
