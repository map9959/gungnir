#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gungnir::qwen4::forecast {

// Single-token digits and line break in the Qwen4 vocabulary.
constexpr int comma = 11, point = 13, zero = 15, newline = 198;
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

    bool parse(const int32_t * start, int length, bool formatted = false) {
        if (length > max_length + (formatted ? 0 : 7)) {
            return false;
        }
        data          = start;
        count         = 0;
        bool previous = false;
        for (int i = 0; i < length; ++i) {
            const bool numeric =
                digit(start[i]) || (formatted && previous && (start[i] == point || start[i] == comma) &&
                                    i + 1 < length && digit(start[i + 1]));
            if (!i || numeric != previous) {
                if (count == max_fields) {
                    return false;
                }
                offset[count++] = uint8_t(i);
            }
            previous = numeric;
        }
        offset[count] = uint8_t(length);
        return true;
    }

    Field operator[](int j) const { return { data + offset[j], offset[j + 1] - offset[j] }; }
};

// Newest first. Four differences of twelve-digit values give an
// absolute sum below 31 * 10^12, including the extrapolation.
inline int64_t polynomial(int64_t * values, int n) {
    int64_t next = 0;
    for (int order = 0; order <= 4 && n >= 5; ++order, --n) {
        next += values[0];
        if (std::equal(values, values + 4, values + 1)) {
            return next;
        }
        for (int k = 0; k + 1 < n; ++k) {
            values[k] -= values[k + 1];
        }
    }
    return -1;
}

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
    int64_t next = i >= 4 ? values[0] + values[1] : polynomial(values, n);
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
inline bool plain(const std::vector<int32_t> & output, int32_t * out) {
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

// Fit a rounded linear progression in units of the last decimal place.
// A pair of rounding errors differs by at most one unit. Intersect slope
// bounds with a common denominator divisible by all row distances.
inline bool rounded(const int64_t * values, int n, int64_t & low, int64_t & high) {
    constexpr int64_t den = 720720;  // lcm(1..16)
    static_assert(max_rows == 17);
    int64_t lo = INT64_MIN, hi = INT64_MAX;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const int64_t delta = values[i] - values[j], unit = den / (j - i);
            lo = std::max(lo, (delta - 1) * unit);
            hi = std::min(hi, (delta + 1) * unit);
        }
    }
    if (lo > hi) {
        return false;
    }
    // The oldest/newest pair limits either slope to 10^12/(n-1).
    auto floor_div = [](int64_t x) {
        return x / den - (x % den < 0);
    };
    low  = 0;
    high = INT64_MAX;
    for (int i = 0; i < n; ++i) {
        low  = std::max(low, values[i] - 1 - floor_div(-(i + 1) * lo));
        high = std::min(high, values[i] + 1 + floor_div((i + 1) * hi));
    }
    return low <= high;
}

struct Column {
    int64_t values[max_rows];
    int     scale;

    // A four-digit whole part must use grouping in every column.
    // This also avoids treating arbitrary comma-delimited data as a number.
    bool read(Field f, int index, bool & grouped) {
        int     digits = 0, width = 0, places = 0;
        bool    fraction = false, separated = false;
        int64_t value = 0;
        for (int i = 0; i < f.size; ++i) {
            const int id = f.data[i];
            if (digit(id)) {
                if (++digits > 12 || (!fraction && digits == 2 && !value)) {
                    return false;
                }
                value = value * 10 + id - zero;
                places += fraction;
                ++width;
            } else {
                if (fraction || width > 3 || (separated && width != 3)) {
                    return false;
                }
                fraction = id == point;
                separated |= id == comma;
                width = 0;
            }
        }
        if ((!fraction && (width > 3 || (separated && width != 3))) || (index && places != scale)) {
            return false;
        }
        grouped |= separated;
        values[index] = value;
        scale         = places;
        return true;
    }

    // Fourteen digits plus at most four grouping marks and a point.
    Field render(int64_t value, bool grouped, int32_t (&scratch)[20]) const {
        int n = 20, digits = 0;
        do {
            if (digits && digits == scale) {
                scratch[--n] = point;
            } else if (grouped && digits > scale && (digits - scale) % 3 == 0) {
                scratch[--n] = comma;
            }
            scratch[--n] = zero + int(value % 10);
            value /= 10;
            ++digits;
        } while (value || digits <= scale);
        return { scratch + n, 20 - n };
    }

    Field predict(int count, bool grouped, int need, Field visible, int32_t (&scratch)[20]) {
        int64_t low, high;
        if (!scale) {
            int64_t work[max_rows];
            std::copy_n(values, count, work);
            low = high = polynomial(work, count);
            if (low < 0) {
                return {};
            }
        } else if (!rounded(values, count, low, high)) {
            return {};
        }
        // A confirmed digit may already distinguish adjacent rounded
        // values. Otherwise offer only a prefix shared by all choices.
        if (high - low > 4) {
            return {};
        }
        Field   f{};
        int64_t selected = -1;
        for (int64_t value = low; value <= high; ++value) {
            int32_t    other[20];
            const auto candidate = render(value, grouped, other);
            const int  seen      = std::min(candidate.size, visible.size);
            if (seen && !std::equal(candidate.data, candidate.data + seen, visible.data)) {
                continue;
            }
            if (!f.size) {
                std::copy_n(candidate.data, candidate.size, scratch);
                f        = { scratch, candidate.size };
                selected = value;
            } else if (f.size != candidate.size || f.size < need ||
                       !std::equal(f.data, f.data + need, candidate.data)) {
                return {};
            }
        }
        if (f.size && f.size < need) {
            // The block may need the beginning of another row. Only
            // advance the local series when this value is unambiguous.
            if (selected >= 1000000000000LL) {
                return {};
            }
            const int kept = std::min(count, max_rows - 1);
            std::copy_backward(values, values + kept, values + kept + 1);
            values[0] = selected;
        }
        return f;
    }
};

// Recover columns split by decimal points and thousands separators.
// Require the same literals and decimal precision across complete rows.
inline bool formatted(const std::vector<int32_t> & output, int32_t * out) {
    const int n = int(output.size());
    Column    columns[max_fields / 2];
    Row       first{};
    int       count = 0, start = n, end = n;
    bool      grouped = false, decimal = false;
    for (int i = n - 1; i >= std::max(0, n - 768) && count < max_rows; --i) {
        if (output[i] != newline) {
            continue;
        }
        if (end == n) {
            start = i + 1;
            if (n - start > max_length) {
                return false;
            }
        } else {
            Row row{};
            if (!row.parse(output.data() + i + 1, end - i - 1, true) || row.count < 3 ||
                (count && row.count != first.count)) {
                break;
            }
            int  col = 0, j = 0;
            bool commas = false, points = false;
            for (; j < row.count; ++j) {
                const auto f = row[j];
                if (digit(f.data[0])) {
                    if ((count && !digit(first[j].data[0])) || !columns[col].read(f, count, commas)) {
                        break;
                    }
                    points |= columns[col++].scale != 0;
                } else if (count && !(f == first[j])) {
                    break;
                }
            }
            if (j != row.count || col < 2) {
                break;
            }
            if (!count) {
                first = row;
            }
            grouped |= commas;
            decimal |= points;
            ++count;
        }
        end = i;
    }
    if (count < 5 || !(decimal || grouped)) {
        return false;
    }

    // Match the whole partial line and stop at the first uncertain digit.
    int32_t   buffer[max_length + 7];
    const int used = n - start, need = used + 7;
    int       len = 0;
    for (int pass = 0; pass < 2 && len < need; ++pass) {
        int col = 0;
        for (int j = 0; j < first.count && len < need; ++j) {
            auto    f = first[j];
            int32_t scratch[20];
            if (digit(f.data[0])) {
                const Field visible = len < used ? Field{ output.data() + start + len, used - len } : Field{};
                f                   = columns[col++].predict(count, grouped, need - len, visible, scratch);
                if (!f.size) {
                    return false;
                }
            }
            const int take = std::min(f.size, need - len);
            std::copy_n(f.data, take, buffer + len);
            len += take;
        }
        if (len < need) {
            if (len < used || len > max_length) {
                return false;
            }
            buffer[len++] = newline;
            count         = std::min(count + 1, max_rows);
        }
    }
    if (len != need || !std::equal(output.begin() + start, output.end(), buffer)) {
        return false;
    }
    std::copy_n(buffer + used, 7, out);
    return true;
}

inline bool propose(const std::vector<int32_t> & output, int32_t * out) {
    return plain(output, out) || formatted(output, out);
}

// One verification row is the anchor, whose target prediction also
// supplies the bonus on a full hit. Only the original seven proposals
// may cross into sparse attention. Remaining rows include the anchor.
inline constexpr int proposal_limit(int capture_depth, int remaining, int mtp_rows, int dense_rows) {
    return std::min({ capture_depth, remaining - 1, mtp_rows - 1, std::max(7, dense_rows - 1) });
}

// Shift a seven-token proposal by four positions at a time. Keep the
// speculative suffix private until the target verifies the entire block.
inline int extend_block(const std::vector<int32_t> & output, int32_t * out, int limit) {
    if (limit < 11) {
        return 7;
    }
    // Both predictors inspect at most 768 preceding tokens.
    std::vector<int32_t> prefix;
    prefix.reserve(768 + 8);
    prefix.insert(prefix.end(), output.end() - std::min<std::size_t>(768, output.size()), output.end());
    int depth = 7;
    while (depth + 4 <= std::min(limit, 15)) {
        prefix.insert(prefix.end(), out + depth - 7, out + depth - 3);
        int32_t next[7];
        if (!propose(prefix, next) || !std::equal(next, next + 3, out + depth - 3)) {
            break;
        }
        std::copy_n(next + 3, 4, out + depth);
        depth += 4;
    }
    return depth;
}

inline int propose_block(const std::vector<int32_t> & output, int32_t * out, int limit) {
    return limit >= 7 && propose(output, out) ? extend_block(output, out, limit) : 0;
}

// Match five verified IDs and all seven neural choices to an earlier
// fragment. Allow one consistent substitution (e.g. a changed name).
// Only copy verified output; the target still checks the entire suffix.
inline int extend_repeat(const std::vector<int32_t> & output, int32_t * out, int limit) {
    constexpr int match = 12, tail = 8;
    if (limit < 15 || output.size() < match + tail) {
        return 7;
    }
    int32_t key[match];
    std::copy_n(output.end() - 5, 5, key);
    std::copy_n(out, 7, key + 5);
    auto excluded = [](int id) {
        return id < 0 || digit(id) || id >= 248044;
    };
    if (std::any_of(key, key + match, excluded)) {
        return 7;
    }
    const int n = int(std::min<std::size_t>(output.size(), 768));
    for (int back = match + tail; back <= n; ++back) {
        const auto * src  = output.data() + output.size() - back;
        int          from = -1, to = -1;
        int          i = 0;
        for (; i < match; ++i) {
            const int a = src[i], b = key[i];
            if (a == b) {
                continue;
            }
            if (from < 0 && a >= 256 && a < 248044 && b >= 256) {
                from = a;
                to   = b;
            }
            if (a != from || b != to) {
                break;
            }
        }
        if (i != match || std::any_of(src + match, src + match + tail, excluded)) {
            continue;
        }
        // An unchanged occurrence of either name would make the mapping ambiguous.
        if (from >= 0 &&
            (std::find(key, key + match, from) != key + match || std::find(src, src + match, to) != src + match)) {
            continue;
        }
        for (int j = 0; j < tail; ++j) {
            const int id = src[match + j];
            out[7 + j]   = id == from ? to : id;
        }
        return 15;
    }
    return 7;
}

// Preserve all seven neural choices. Prefer a numeric forecast with
// three matching IDs; try a repeated fragment only if that fails.
inline int extend_neural(const std::vector<int32_t> & output, int32_t * out, int limit, const float (&scores)[7]) {
    float joint = 1.f;
    for (float score : scores) {
        joint *= score;
    }
    if (!(joint >= 0.9f)) {
        return 7;
    }
    const int depth = extend_block(output, out, limit);
    return depth == 7 ? extend_repeat(output, out, limit) : depth;
}

}  // namespace gungnir::qwen4::forecast
