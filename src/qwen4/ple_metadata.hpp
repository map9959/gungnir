#pragma once

#include "gguf.hpp"

#include <algorithm>
#include <stdexcept>

namespace gungnir::qwen4 {

inline constexpr int kPleMaxNgram = 8;

// Keep file-relative offsets for all resident weights. A trailing PLE table
// is served entirely by pread; an interior table cannot be elided this way.
inline uint64_t resident_weight_span(const std::vector<GGUFTensor> & tensors) {
    uint64_t end = 0;
    for (const auto & t : tensors) {
        if (t.shard == 0 && t.name != "per_layer_token_embd.weight") {
            end = std::max(end, t.offset + t.nbytes);
        }
    }
    return end;
}

inline void validate_ple_metadata(const GGUFTensor &            table,
                                  int                           embedding_dim,
                                  int64_t                       ngram,
                                  int64_t                       heads_per,
                                  const std::vector<uint64_t> & multipliers,
                                  const std::vector<uint64_t> & offsets,
                                  const std::vector<uint64_t> & vocabs) {
    const bool iq4 = table.type == GGML_TYPE_IQ4_NL;
    if (!iq4 && table.type != GGML_TYPE_F32) {
        throw std::runtime_error("Qwen4 PLE requires IQ4_NL or F32 rows");
    }
    if (ngram < 2 || ngram > kPleMaxNgram || heads_per < 1 || heads_per > embedding_dim) {
        throw std::runtime_error("invalid Qwen4 PLE n-gram or head count");
    }
    const size_t heads = size_t(ngram - 1) * size_t(heads_per);
    if (table.dims.size() != 2 || embedding_dim % heads != 0 || table.dims[0] != embedding_dim / heads ||
        (iq4 && table.dims[0] % 32)) {
        throw std::runtime_error("invalid Qwen4 PLE table dimensions");
    }
    if (multipliers.size() < size_t(ngram) || offsets.size() < heads || vocabs.size() < heads) {
        throw std::runtime_error("incomplete Qwen4 PLE hash metadata");
    }
    // Cached tags store row_id + 1 in 31 bits. Fallback reads use raw uint32_t row IDs.
    const uint64_t key_limit = iq4 && table.dims[0] == 128 ? (uint64_t(1) << 31) - 1 : uint64_t(1) << 32;
    const uint64_t limit     = std::min(table.dims[1], key_limit);
    for (size_t h = 0; h < heads; ++h) {
        const uint64_t start = offsets[h], count = vocabs[h];
        if (!count || start >= limit || count > limit - start) {
            throw std::runtime_error("invalid Qwen4 PLE head row range");
        }
    }
}

}  // namespace gungnir::qwen4
