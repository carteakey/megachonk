#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace chonk_pp {

inline bool enabled() {
    static const bool active = [] {
        const char * flag = std::getenv("CHONK_PP_LAYER_MAJOR");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return active;
}

inline int64_t fit_margin(int64_t requested, int64_t total, bool active) {
    constexpr int64_t MiB = 1024*1024;
    if (!active || total < 28000*MiB) {
        return requested;
    }
    return std::max(requested, (total >= 28*1024*MiB ? 7680 : 4096)*MiB);
}

inline uint32_t prompt_width(uint32_t chunk, uint32_t reserved, bool samplers, uint32_t outputs) {
    return reserved && outputs <= 1 && (!samplers || outputs == 0) ? reserved : chunk;
}

inline bool checkpoint_at(int remaining, int batch, int chunk, bool wide_prompt) {
    return remaining == std::min(batch, 4) || (!wide_prompt && remaining == std::min(batch, 4 + chunk));
}

// Bound each window to eight physical chunks and keep dense masks within 2^30 cells.
template<class Fits>
uint32_t reserve_width(uint32_t chunk, uint32_t batch, uint32_t ctx, Fits fits) {
    if (chunk < 2048 || chunk > 4096 || batch < 8192 || ctx == 0) {
        return 0;
    }
    const auto limit = std::min({batch, ctx, (1u << 30)/ctx});
    for (uint32_t n = std::min(8u, limit/chunk); n >= 2; --n) {
        if (fits(n*chunk)) {
            return n*chunk;
        }
    }
    return 0;
}

inline bool single_prompt(uint32_t n, const int32_t * counts, const int32_t * const * ids, const int32_t * pos) {
    if (n < 8192 || !counts || !ids || !pos) {
        return false;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (counts[i] != 1 || !ids[i] || ids[i][0] != ids[0][0] || pos[i] != int64_t(pos[0]) + i) {
            return false;
        }
    }
    return true;
}

// Union all rows of a MUL_MAT_ID input. Strides count int32 elements.
inline bool collect(std::vector<bool> & used, size_t experts, const int32_t * data,
                    int64_t picks, int64_t rows, size_t pick_stride, size_t row_stride) {
    used.assign(experts, false);
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t pick = 0; pick < picks; ++pick) {
            const int32_t id = data[row*row_stride + pick*pick_stride];
            if (id >= 0) {
                if (size_t(id) >= experts) {
                    return false;
                }
                used[id] = true;
            }
        }
    }
    return true;
}

} // namespace chonk_pp
