#include "loop-carry.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>

namespace chonk {

namespace {

constexpr size_t kMiB            = 1024ull * 1024ull;
constexpr size_t kGiB            = 1024ull * 1024ull * 1024ull;
constexpr size_t kOsReserveBytes = 4ull * kGiB;
constexpr size_t kAutoMinFree    = 512ull * kMiB;
constexpr size_t kAutoMinBudget  = 256ull * kMiB;
constexpr size_t kAutoMaxBudget  = 2048ull * kMiB;

size_t c1_miss_experts_estimate(int32_t n_expert_used) {
    if (n_expert_used <= 0) {
        return 0;
    }
    // ceil(0.75 * n_expert_used), at least 1 expert per row
    return std::max<size_t>(1, (size_t(n_expert_used) * 3u + 3u) / 4u);
}

bool eq_ascii_ci(const char * a, const char * b) {
    if (!a || !b) {
        return false;
    }
    while (*a && *b) {
        char ca = *a++;
        char cb = *b++;
        if (ca >= 'A' && ca <= 'Z') { ca = char(ca - 'A' + 'a'); }
        if (cb >= 'A' && cb <= 'Z') { cb = char(cb - 'A' + 'a'); }
        if (ca != cb) {
            return false;
        }
    }
    return *a == '\0' && *b == '\0';
}

} // namespace

LoopCarryConfig LoopCarryConfig::from_env() {
    LoopCarryConfig cfg;
    const char * mib_env = std::getenv("CHONK_LOOP_CARRY_MIB");
    if (mib_env != nullptr && *mib_env != '\0') {
        if (eq_ascii_ci(mib_env, "auto")) {
            cfg.budget_mib = -1;
        } else {
            char * end = nullptr;
            const long v = std::strtol(mib_env, &end, 10);
            if (end != mib_env && *end == '\0' && v > 0) {
                cfg.budget_mib = v > INT32_MAX ? INT32_MAX : int32_t(v);
            } else {
                cfg.budget_mib = 0;
            }
        }
    }

    const char * pin_env = std::getenv("CHONK_LOOP_CARRY_PINNED");
    if (pin_env != nullptr && *pin_env != '\0') {
        if (std::strcmp(pin_env, "0") == 0 || eq_ascii_ci(pin_env, "false") || eq_ascii_ci(pin_env, "off")) {
            cfg.pinned = false;
        } else {
            cfg.pinned = true;
        }
    }
    return cfg;
}

size_t LoopCarry::compute_auto_budget(const std::vector<RowDesc> & unpinned_looped_rows,
        int32_t n_expert_used, size_t free_ram_bytes) {
    if (unpinned_looped_rows.empty() || n_expert_used <= 0) {
        return 0;
    }
    const size_t usable = free_ram_bytes > kOsReserveBytes ? free_ram_bytes - kOsReserveBytes : 0;
    if (usable < kAutoMinFree) {
        return 0;
    }
    const size_t c1_exp = c1_miss_experts_estimate(n_expert_used);
    size_t c1_est_bytes = 0;
    for (const RowDesc & r : unpinned_looped_rows) {
        if (r.unpinned_expert_bytes == 0 || r.n_unpinned_tensors <= 0) {
            continue;
        }
        const size_t add = c1_exp * r.unpinned_expert_bytes;
        if (add > SIZE_MAX - c1_est_bytes) {
            c1_est_bytes = SIZE_MAX;
            break;
        }
        c1_est_bytes += add;
    }
    if (c1_est_bytes == 0) {
        return 0;
    }
    const size_t hi = std::min<size_t>(kAutoMaxBudget, usable / 2);
    if (hi < kAutoMinBudget) {
        return hi;
    }
    // 1.25x estimated Cycle-1 miss footprint for headroom across token boundaries
    const size_t target = c1_est_bytes <= (SIZE_MAX / 5) ? (c1_est_bytes * 5 + 3) / 4 : hi;
    return std::clamp(target, kAutoMinBudget, hi);
}

} // namespace chonk
