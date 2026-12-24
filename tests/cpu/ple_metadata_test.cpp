#include "ple_metadata.hpp"

#include <cstdio>

using namespace gungnir;

struct Fixture {
    GGUFTensor            table;
    int64_t               ngram = 3, heads_per = 8;
    std::vector<uint64_t> multipliers{ 1, 3, 5 };
    std::vector<uint64_t> offsets, vocabs;

    Fixture() {
        table.dims = { 128, 160003584 };
        table.type = GGML_TYPE_IQ4_NL;
        for (size_t i = 0; i < 16; ++i) {
            offsets.push_back(i * 10000000);
            vocabs.push_back(10000000);
        }
    }

    void validate() const { qwen4::validate_ple_metadata(table, 2048, ngram, heads_per, multipliers, offsets, vocabs); }
};

int main() {
    GGUFTensor weight, ple, extra;
    weight.name   = "output.weight";
    weight.nbytes = 4096;
    ple.name      = "per_layer_token_embd.weight";
    ple.offset    = weight.nbytes;
    ple.nbytes    = uint64_t(11) << 30;
    extra.shard   = 1;
    extra.nbytes  = uint64_t(20) << 30;
    if (qwen4::resident_weight_span({ ple, extra, weight }) != weight.nbytes) {
        return 1;
    }
    weight.offset = ple.offset + ple.nbytes;
    if (qwen4::resident_weight_span({ weight, ple }) != weight.offset + weight.nbytes) {
        return 1;
    }
    Fixture{}.validate();
    Fixture fallback;
    fallback.table.type     = GGML_TYPE_F32;
    fallback.table.dims[1]  = uint64_t(1) << 32;
    fallback.offsets.back() = UINT32_MAX;
    fallback.vocabs.back()  = 1;
    fallback.validate();
    Fixture small;
    small.table.dims[0] = 64;
    small.heads_per     = 16;
    small.offsets.resize(32);
    small.vocabs.resize(32, 1);
    small.validate();
    Fixture boundary;
    boundary.table.dims[1]  = uint64_t(1) << 31;
    boundary.offsets.back() = INT32_MAX - 1;
    boundary.vocabs.back()  = 1;
    boundary.validate();

    int  failures = 0;
    auto reject   = [&](const char * name, auto change, Fixture f = {}) {
        change(f);
        try {
            f.validate();
            std::fprintf(stderr, "accepted invalid PLE metadata: %s\n", name);
            ++failures;
        } catch (const std::runtime_error &) {
        }
    };
    reject("F16", [](Fixture & f) { f.table.type = GGML_TYPE_F16; });
    reject("rank", [](Fixture & f) { f.table.dims.clear(); });
    reject("width", [](Fixture & f) { f.table.dims[0] = 256; });
    reject("partial IQ4 block", [](Fixture & f) {
        f.table.dims[0] = 16;
        f.heads_per     = 64;
        f.offsets.resize(128);
        f.vocabs.resize(128, 1);
    });
    reject("short context", [](Fixture & f) { f.ngram = 1; });
    reject("long context", [](Fixture & f) { f.ngram = 9; });
    reject("zero heads", [](Fixture & f) { f.heads_per = 0; });
    reject("narrowing", [](Fixture & f) { f.heads_per += int64_t(1) << 32; });
    reject("multipliers", [](Fixture & f) { f.multipliers.pop_back(); });
    reject("offsets", [](Fixture & f) { f.offsets.pop_back(); });
    reject("vocabs", [](Fixture & f) { f.vocabs.pop_back(); });
    reject("empty vocabulary", [](Fixture & f) { f.vocabs.back() = 0; });
    reject("past end", [](Fixture & f) { f.vocabs.back() += 3585; });
    reject("wrapped offset", [](Fixture & f) { f.offsets.back() = UINT64_MAX; });
    reject("wrapped count", [](Fixture & f) { f.vocabs.back() = UINT64_MAX; });
    reject("pending bit", [](Fixture & f) { ++f.offsets.back(); }, boundary);
    reject(
        "fallback key overflow",
        [](Fixture & f) {
            ++f.table.dims[1];
            ++f.offsets.back();
        },
        fallback);
    return failures != 0;
}
