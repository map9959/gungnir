#include "../../src/common/memory_stats.hpp"

#include <sstream>

int main() {
    using namespace gungnir::bench;
    std::istringstream io("rchar: 12\nread_bytes: 5368709120\nwrite_bytes: 0\n");
    std::istringstream psi("some avg10=1.0 total=456\nfull avg10=0.9 total=123\n");
    if (read_counter(io, "read_bytes:") != 5368709120ULL || read_counter(psi, "full ", " total=") != 123) {
        return 1;
    }
    for (const auto * line : { "", "read_bytes: -1", "read_bytes: 1x", "read_bytes: 18446744073709551616" }) {
        std::istringstream bad(line);
        if (read_counter(bad, "read_bytes:")) {
            return 2;
        }
    }
    std::ostringstream out;
    MemoryStats{ 10, 3, 16, {} }.write_delta(out, { 5, 3, 17, 0 });
    if (out.str() != R"(,"minor_faults":5,"major_faults":0,"read_bytes":null,"host_memory_full_us":null)") {
        return 3;
    }
    const MemoryStats  start{ 1, 0, 0, 0 }, first{ 2, 1, 4096, 10 }, end{ 4, 1, 12288, 11 };
    std::ostringstream split, unsplit;
    end.write_phases(split, start, first);
    end.write_phases(unsplit, start, {});
    if (split.str() !=
        R"([{"phase":"prefill","minor_faults":1,"major_faults":1,"read_bytes":4096,"host_memory_full_us":10},)"
        R"({"phase":"decode","minor_faults":2,"major_faults":0,"read_bytes":8192,"host_memory_full_us":1}])") {
        return 4;
    }
    return unsplit.str() ==
                   R"([{"phase":"unsplit","minor_faults":3,"major_faults":1,"read_bytes":12288,"host_memory_full_us":11}])" ?
               0 :
               5;
}
