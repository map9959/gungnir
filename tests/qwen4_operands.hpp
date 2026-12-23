#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

// Scalar audit of original GGUF rows, independent of runtime repacking and
// device quantization code. Caller supplies a full row and in-range column.
namespace qwen4_reference {
inline float half_value(const uint8_t * p) {
    _Float16 x;
    std::memcpy(&x, p, sizeof(x));
    return x;
}

inline float weight(const uint8_t * row, int type, size_t column) {
    if (type == 8) {  // Q8_0
        const auto * block = row + column / 32 * 34;
        return half_value(block) * int8_t(block[2 + column % 32]);
    }
    const int k = column % 256, group = k / 32, lane = k % 32;
    if (type == 14) {  // Q6_K: two halves, four groups per half.
        const auto * block = row + column / 256 * 210;
        const int    half = group / 4, pair = group % 2;
        const int    lo = (block[64 * half + 32 * pair + lane] >> (4 * ((group / 2) % 2))) & 15;
        const int    hi = (block[128 + 32 * half + lane] >> (2 * (group % 4))) & 3;
        return half_value(block + 208) * int8_t(block[192 + k / 16]) * (lo + 16 * hi - 32);
    }
    if (type != 12 && type != 13) {
        throw std::runtime_error("unsupported Qwen4 projection type");
    }
    const bool   q5      = type == 13;
    const auto * block   = row + column / 256 * (q5 ? 176 : 144);
    // Q4_K and Q5_K share 12 bytes of packed six-bit scales and minima.
    const auto * s       = block + 4;
    const int    scale   = group < 4 ? s[group] & 63 : (s[group + 4] & 15) + 16 * (s[group - 4] >> 6);
    const int    minimum = group < 4 ? s[group + 4] & 63 : (s[group + 4] >> 4) + 16 * (s[group] >> 6);
    const int    packed  = block[(q5 ? 48 : 16) + group / 2 * 32 + lane];
    int          code    = (packed >> (4 * (group % 2))) & 15;
    if (q5) {
        code += 16 * ((block[16 + lane] >> group) & 1);
    }
    return half_value(block) * scale * code - half_value(block + 2) * minimum;
}
}  // namespace qwen4_reference
