#pragma once

#include "m4_quant.hpp"

#include <cstddef>

// Shared by the control implementation and the candidate-local trunk/predictor
// definitions. This header is never compiled into an OFF caller.
namespace gungnir::m4::union_detail {
static_assert(sizeof(UnionEntry) == 24 && offsetof(UnionEntry, token_mask) == 4 && offsetof(UnionEntry, slot) == 8,
              "parallel union requires the original entry layout");
static_assert(sizeof(ExpertUnion) == 776 && offsetof(ExpertUnion, entries) == 8,
              "parallel union requires the original map layout");

static __global__ void compact_kernel(const int * ids, const Control * c, int experts, ExpertUnion * u) {
    const int lane   = int(threadIdx.x);
    const int tokens = c->tokens;
    // Uniform branch before any route load. The unchanged helper owns all error
    // bytes, including partial mutations and lexical ID/duplicate precedence.
    if (tokens < 1 || tokens > 4) {
        if (!lane) {
            device::compact(ids, tokens, experts, u);
        }
        return;
    }

    const int  active_count = 8 * tokens;
    const bool active       = lane < active_count;
    const int  id           = active ? ids[lane] : 0;
    unsigned   matches      = 0;
    // Every lane reaches every shuffle, including inactive lanes. Inactive
    // values are excluded by the source predicate, not by an expert-ID sentinel.
#pragma unroll
    for (int source = 0; source < 32; ++source) {
        const int other = __shfl(id, source, 32);
        if (active && source < active_count && other == id) {
            matches |= 1u << source;
        }
    }
    const unsigned same_token = (matches >> (8 * (lane / 8))) & 255u;
    const bool     bad        = active && (id < 0 || id >= experts || (same_token & (same_token - 1u)));
    if (__ballot(bad)) {
        if (!lane) {
            device::compact(ids, tokens, experts, u);
        }
        return;
    }

    const bool     leader  = active && __ffs(matches) - 1 == lane;
    const unsigned leaders = unsigned(__ballot(leader));
    int            rank    = 0;
#pragma unroll
    for (int source = 0; source < 32; ++source) {
        const int other = __shfl(id, source, 32);
        rank += ((leaders >> source) & 1u) && other < id;
    }

    UnionEntry entry{
        id, 0, { -1, -1, -1, -1 }
    };
#pragma unroll
    for (int token = 0; token < 4; ++token) {
        const unsigned slots = (matches >> (8 * token)) & 255u;
        if (slots) {
            entry.token_mask |= 1u << token;
            entry.slot[token] = __ffs(slots) - 1;
        }
    }
    // One final 24-byte assignment per unique ID; unused entries are untouched.
    if (leader) {
        u->entries[rank] = entry;
    }
    if (!lane) {
        u->count = __popc(leaders);
        u->error = 0;
    }
}
}  // namespace gungnir::m4::union_detail
