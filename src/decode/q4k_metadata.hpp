// Included in the decode implementation after Matrix, Buffers and dot helpers.
// A wave32 owns one row; its two 16-lane subgroups own independent Q4_K blocks.
// Gate and up retain separate canonical pointers. Only metadata is broadcast;
// quant loads, dot ordering and floating-point recurrence are unchanged.
__device__ unsigned metadata_byte(unsigned a, unsigned b, unsigned c, int i) {
    return ((i < 4 ? a : i < 8 ? b : c) >> (8 * (i % 4))) & 255;
}

template <int Type> __device__ float metadata_dot(Matrix w, int row, int expert, int slot, bool separate, Buffers * b) {
    static_assert(Type == 12);
    constexpr int bytes = 144, lanes = 16, bs = 256;
    int           lane = threadIdx.x % 32, sub = lane % lanes;
    const auto    weights = static_cast<const unsigned char *>(w.data) + size_t(expert) * w.expert_stride +
                         size_t(row) * (w.cols / bs) * bytes;
    size_t base = separate ? size_t(slot) * (w.cols / 32) : 0;
    float  acc  = 0;
#pragma unroll 2
    for (int block = lane / lanes; block < w.cols / bs; block += 32 / lanes) {
        const auto p  = weights + size_t(block) * bytes;
        float      sd = 0, sm = 0;
        unsigned   h = 0, s0 = 0, s1 = 0, s2 = 0;
        if (sub == 0) {
            h  = packed_at(p);
            s0 = packed_at(p + 4);
            s1 = packed_at(p + 8);
            s2 = packed_at(p + 12);
        }
        h  = __shfl(h, 0, 16);
        s0 = __shfl(s0, 0, 16);
        s1 = __shfl(s1, 0, 16);
        s2 = __shfl(s2, 0, 16);
        for (int plane = 0; plane < 2; ++plane) {
            int        g     = 2 * (sub / 4) + plane;
            int        group = block * (bs / 32) + g;
            const auto x     = b->quant + (base + group) * 32;
            int        prod = 0, isum = 0;
            for (int j = 0; j < 2; ++j) {
                int      start = 4 * (sub % 4) + 16 * j;
                unsigned px    = packed_at(x + start);
                unsigned pw    = (packed_at(p + 16 + (g / 2) * 32 + start) >> (4 * (g % 2))) & 0x0f0f0f0fu;
                isum           = __builtin_amdgcn_sudot4(false, 0x01010101u, true, px, isum, false);
                prod           = __builtin_amdgcn_sudot4(false, pw, true, px, prod, false);
            }
            float dx = b->scales[base + group];
            int   sc = g < 4 ? metadata_byte(s0, s1, s2, g) & 63 :
                               (metadata_byte(s0, s1, s2, g + 4) & 15) | ((metadata_byte(s0, s1, s2, g - 4) >> 6) << 4);
            int   mn = g < 4 ? metadata_byte(s0, s1, s2, g + 4) & 63 :
                               (metadata_byte(s0, s1, s2, g + 4) >> 4) | ((metadata_byte(s0, s1, s2, g) >> 6) << 4);
            sd += dx * float(prod * sc);
            sm += dx * float(isum * mn);
        }
        acc += __half2float(__ushort_as_half(h & 65535)) * sd - __half2float(__ushort_as_half(h >> 16)) * sm;
    }
    return wave(acc);
}
