#pragma once

#include "chonk_bevy_scheduler.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace server_chonk {

inline bool bevy_eligible(bool enabled, bool target_only, int active_decoders, int graph_limit) {
    if (!enabled) {
        return false;
    }
    const chonk_bevy::Policy p {
        /* .target_only        = */ target_only,
        /* .independent_decode = */ true,
        /* .unbiased           = */ true,
        /* .no_pruning         = */ true,
        /* .stable_math        = */ true,
        /* .pins_reserved      = */ true,
    };
    return p.eligible(active_decoders, graph_limit);
}

inline bool bypass(bool priority, int active, int cutoff) {
    return priority && active >= cutoff;
}

// The message if a failed decode ends the batch, nullptr if it can be retried with fewer rows.
inline const char * decode_error(int ret, int n_batch) {
    if (ret == 1 && n_batch <= 1) {
        return "Context size has been exceeded.";
    }
    if (ret == 2) {
        return "Decode aborted, the prompt was not processed.";
    }
    if (ret == -1) {
        return "Invalid input batch.";
    }
    if (ret < -1) {
        return "Compute error.";
    }
    return nullptr;
}

// Keep only the first row of each span {first row, width}. Returns the new index of each old row, -1 if dropped.
template<class Row>
inline std::vector<int32_t> drop_drafts(std::vector<Row> & rows, const std::vector<std::pair<int32_t, int32_t>> & spans) {
    std::vector<int32_t> index(rows.size(), 0);
    for (const auto & span : spans) {
        std::fill_n(index.begin() + span.first + 1, span.second - 1, -1);
    }
    int32_t n = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (index[i] < 0) {
            continue;
        }
        if ((size_t) n != i) {
            rows[n] = std::move(rows[i]);
        }
        index[i] = n++;
    }
    rows.erase(rows.begin() + n, rows.end());
    return index;
}

// Apportion by outstanding work so mixed lengths reach decode together.
// Reserve one row for each later prompt when possible.
inline int share(int rows, int left, int64_t total, int need) {
    if (rows <= 0 || left <= 0 || total <= 0) {
        return 0;
    }
    const int fair = (int) (int64_t(rows) * need / total);
    return std::min(need, std::clamp(fair, 1, std::max(1, rows - left + 1)));
}

} // namespace server_chonk
