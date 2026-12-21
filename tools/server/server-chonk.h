#pragma once

#include "chonk_bevy_scheduler.h"

#include <algorithm>
#include <cstdint>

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
