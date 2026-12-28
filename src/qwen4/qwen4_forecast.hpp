#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace gungnir::qwen4::forecast {

// Single-token digits and line break in the Qwen4 vocabulary.
constexpr int zero = 15, newline = 198;
constexpr int max_rows = 17, max_fields = 32, max_length = 96;

struct Field {
    const int32_t * data;
    int             size;

    bool operator==(Field other) const { return size == other.size && std::equal(data, data + size, other.data); }
};

inline bool digit(int id) {
    return id >= zero && id < zero + 10;
}

// Store boundaries of alternating runs of digits and literal tokens.
struct Row {
    const int32_t * data;
    uint8_t         offset[max_fields + 1];
    int             count;

    bool parse(const int32_t * start, int length) {
        if (length > max_length + 7) {
            return false;
        }
        data  = start;
        count = 0;
        for (int i = 0; i < length; ++i) {
            if (!i || digit(start[i]) != digit(start[i - 1])) {
                if (count == max_fields) {
                    return false;
                }
                offset[count++] = uint8_t(i);
            }
        }
        offset[count] = uint8_t(length);
        return true;
    }

    Field operator[](int j) const { return { data + offset[j], offset[j + 1] - offset[j] }; }
};

// Rows are newest first. Return a previous field for a periodic sequence,
// or write an extrapolated integer to the caller's scratch.
inline Field predict(const Row * rows, int n, int j, int32_t (&digits)[16]) {
    for (int lag = 1; lag <= 10 && lag + 5 <= n; ++lag) {
        int i = 0;
        while (i < 5 && rows[i][j] == rows[i + lag][j]) {
            ++i;
        }
        if (i == 5) {
            return rows[lag - 1][j];
        }
    }
    int64_t values[max_rows + 1]{};
    bool    padded = false;
    for (int i = 0; i < n; ++i) {
        const auto f = rows[i][j];
        if (!digit(f.data[0]) || f.size > 12) {
            return {};
        }
        padded |= f.size > 1 && f.data[0] == zero;
        for (int k = 0; k < f.size; ++k) {
            values[i] = 10 * values[i] + f.data[k] - zero;
        }
    }
    int i = 0;
    while (i + 2 < n && values[i] == values[i + 1] + values[i + 2]) {
        ++i;
    }
    int64_t next = 0;
    if (i >= 4) {
        next = values[0] + values[1];
    } else {
        // At most four differences of twelve-digit values. The absolute
        // sum is below 31 * 10^12, which also bounds the digit buffer.
        for (int order = 0;; ++order) {
            if (order > 4 || n < 5) {
                return {};
            }
            next += values[0];
            if (std::equal(values, values + 4, values + 1)) {
                break;
            }
            --n;
            for (int k = 0; k < n; ++k) {
                values[k] -= values[k + 1];
            }
        }
    }
    if (next < 0) {
        return {};
    }
    const int width = padded ? rows[0][j].size : 1;
    int       len   = 0;
    do {
        digits[15 - len++] = zero + int(next % 10);
        next /= 10;
    } while (next || len < width);
    return { digits + 16 - len, len };
}

// Only offer a complete seven-token block. The target verifies it just as
// it verifies neural proposals, including the bonus and any early stop.
inline bool propose(const std::vector<int32_t> & output, int32_t * out) {
    const int n = int(output.size());
    Row       history[max_rows + 1], partial{};
    Row *     rows = history + 1;
    int       end = n, count = 0, start = n;
    for (int i = n - 1; i >= std::max(0, n - 768) && count < max_rows; --i) {
        if (output[i] != newline) {
            continue;
        }
        if (end == n) {
            start = i + 1;
            if (n - start > max_length || !partial.parse(output.data() + start, n - start)) {
                return false;
            }
        } else {
            auto & row = rows[count];
            if (!row.parse(output.data() + i + 1, end - i - 1) || row.count < 3 ||
                (count && (row.count != rows[0].count || digit(row.data[0]) != digit(rows[0].data[0])))) {
                break;
            }
            ++count;
        }
        end = i;
    }
    if (count < 5 || partial.count > rows[0].count ||
        (partial.count && digit(partial.data[0]) != digit(rows[0].data[0]))) {
        return false;
    }
    int32_t   buffer[max_length + 7];
    const int used = n - start;
    std::copy_n(output.data() + start, used, buffer);
    int len = used;
    for (int pass = 0; pass < 2; ++pass) {
        for (int j = std::max(0, partial.count - 1); j < rows[0].count; ++j) {
            int32_t digits[16];
            auto    value = predict(rows, count, j, digits);
            if (!value.size) {
                return false;
            }
            if (j < partial.count) {
                const auto visible = partial[j];
                if (visible.size > value.size || !std::equal(visible.data, visible.data + visible.size, value.data)) {
                    return false;
                }
                len -= visible.size;
            }
            const int take = std::min(value.size, used + 7 - len);
            std::copy_n(value.data, take, buffer + len);
            len += take;
            if (len == used + 7) {
                break;
            }
        }
        if (len < used + 7) {
            buffer[len++] = newline;
        }
        if (len == used + 7) {
            std::copy_n(buffer + used, 7, out);
            return true;
        }
        if (pass || !history[0].parse(buffer, len - 1) || history[0].count != rows[0].count) {
            return false;
        }
        rows = history;
        ++count;
        partial.count = 0;
    }
    return false;
}

}  // namespace gungnir::qwen4::forecast
