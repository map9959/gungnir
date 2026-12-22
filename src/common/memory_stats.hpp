#pragma once

#include <sys/resource.h>

#include <charconv>
#include <cstdint>
#include <fstream>
#include <optional>
#include <ostream>
#include <string>

namespace gungnir::bench {
using Counter = std::optional<uint64_t>;

inline Counter read_counter(std::istream & input, const std::string & prefix, const std::string & field = "") {
    std::string line;
    while (std::getline(input, line)) {
        if (line.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        const auto pos = line.find(field, prefix.size());
        if (pos == std::string::npos) {
            break;
        }
        const auto start = line.find_first_not_of(" \t", pos + field.size());
        if (start == std::string::npos) {
            break;
        }
        uint64_t   value;
        const auto end = line.data() + line.size();
        const auto res = std::from_chars(line.data() + start, end, value);
        if (res.ec == std::errc{} && res.ptr == end) {
            return value;
        }
    }
    return {};
}

struct MemoryStats {
    Counter minor, major, read_bytes, host_full_us;

    static MemoryStats capture() {
        MemoryStats   stats;
        std::ifstream io("/proc/self/io"), pressure("/proc/pressure/memory");
        stats.read_bytes   = read_counter(io, "read_bytes:");
        stats.host_full_us = read_counter(pressure, "full ", " total=");
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) == 0) {
            stats.minor = usage.ru_minflt;
            stats.major = usage.ru_majflt;
        }
        return stats;
    }

    void write_delta(std::ostream & out, const MemoryStats & before) const {
        const auto emit = [&](const char * name, Counter a, Counter b) {
            out << ",\"" << name << "\":";
            if (a && b && *b >= *a) {
                out << *b - *a;
            } else {
                out << "null";
            }
        };
        emit("minor_faults", before.minor, minor);
        emit("major_faults", before.major, major);
        emit("read_bytes", before.read_bytes, read_bytes);
        emit("host_memory_full_us", before.host_full_us, host_full_us);
    }

    void write_phases(std::ostream & out, const MemoryStats & before, const std::optional<MemoryStats> & first) const {
        out << '[';
        if (first) {
            out << R"({"phase":"prefill")";
            first->write_delta(out, before);
            out << R"(},{"phase":"decode")";
            write_delta(out, *first);
        } else {
            out << R"({"phase":"unsplit")";
            write_delta(out, before);
        }
        out << "}]";
    }
};
}  // namespace gungnir::bench
