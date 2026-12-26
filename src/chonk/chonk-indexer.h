#pragma once

#include "../llama-kv-cells.h"

#include <algorithm>
#include <cstdlib>

namespace chonk {

inline bool short_indexer_enabled(uint32_t lid, uint32_t mla, uint32_t top_k) {
    if (lid == 0 || lid > top_k || lid != mla) {
        return false;
    }
    const char * flag = std::getenv("CHONK_HY4_SHORT_INDEXER_SKIP");
    return flag && flag[0] == '1' && flag[1] == '\0';
}

inline bool strict_1d_cells(const llama_kv_cells & cells, llama_seq_id seq_id, uint32_t n_kv,
                            uint32_t n_tokens, bool is_2d) {
    const uint32_t limit = std::min<uint32_t>(n_kv, cells.size());
    uint32_t count = 0;
    llama_pos prev = -1; // empty cells never enter the index
    bool sorted = true;
    for (uint32_t idx = 0; idx < limit; ++idx) {
        if (cells.is_empty(idx) || !cells.seq_has(idx, seq_id)) {
            continue;
        }
        const llama_pos pos = cells.pos_get(idx);
        if (is_2d) {
            const auto & ext = cells.ext_get(idx);
            if (ext.x != pos || ext.y != pos) {
                return false;
            }
        }
        if (pos == prev) {
            return false;
        }
        sorted &= pos > prev;
        prev = pos;
        ++count;
    }
    if (count < n_tokens || count == 0) {
        return false;
    }
    // Wrapped slots can hide nonadjacent duplicates. Reuse the cache's ordered index only then.
    if (!sorted) {
        prev = -1;
        for (const auto & [pos, idx] : cells.seq_pos_get(seq_id)) {
            if (idx < limit) {
                if (pos == prev) {
                    return false;
                }
                prev = pos;
            }
        }
    }
    return true;
}

} // namespace chonk
