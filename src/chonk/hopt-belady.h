#pragma once

// Wave D2 Part B: H-OPT Draft-Horizon Belady Eviction (arXiv:2612.35846, CHONK_HOPT_BELADY=1).
// 100% lossless (0.000 KLD, bit-exact): purely reorders victim eviction priority using compact
// per-(phys_layer, expert) next-use horizon distance hints.
//
// Contract:
// - OFF by default (CHONK_HOPT_BELADY=0): zero allocations, zero overhead, baseline bit-exact.
// - Distance encoding (uint8_t):
//     1..254 : predicted next use in d steps (1 = immediate known revisit, e.g., looped Cycle-2 or repeated suffix)
//     255    : kHoptDistInf (not predicted within horizon -> evict BEFORE any predicted slot)
// - Victim selection prioritizes strictly furthest next_use distance (Belady's MIN), breaking ties
//   with the underlying ClassLRU / S3-FIFO / LRU order, while strictly respecting SLOT_PINNED,
//   cycle_pin, and AeonsBudget::n_dyn_free().

#include "psr-policy.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace chonk {

constexpr uint8_t kHoptDistInf        = 255;
constexpr uint8_t kHoptDefaultHorizon = 8;

struct HoptBeladyConfig {
    bool    enabled = false;               // CHONK_HOPT_BELADY=1 (default 0 = OFF)
    uint8_t horizon = kHoptDefaultHorizon; // CHONK_HOPT_HORIZON (default 8, clamped [1, 254])

    static HoptBeladyConfig parse_strings(
            const char * enabled_str,
            const char * horizon_str = nullptr) {
        HoptBeladyConfig cfg;
        cfg.enabled = detail::psr_parse_flag(enabled_str, false);
        cfg.horizon = static_cast<uint8_t>(
            detail::psr_parse_i32_clamped(horizon_str, kHoptDefaultHorizon, 1, 254));
        return cfg;
    }

    static HoptBeladyConfig from_env() {
        std::string s_en, s_h;
        const bool h_en = detail::psr_read_env("CHONK_HOPT_BELADY", s_en);
        const bool h_h  = detail::psr_read_env("CHONK_HOPT_HORIZON", s_h);
        return parse_strings(
            h_en ? s_en.c_str() : nullptr,
            h_h  ? s_h.c_str()  : nullptr);
    }
};

// Compact flat per-(phys_layer, expert) next-use distance table (1 byte per entry).
struct HoptBeladyHints {
    int32_t              n_layer  = 0;
    int32_t              n_expert = 0;
    uint8_t              horizon  = kHoptDefaultHorizon;
    bool                 active   = false;
    std::vector<uint8_t> next_use; // [n_layer * n_expert], kHoptDistInf = unpredicted
    uint64_t             updates  = 0;

    void init(int32_t layers, int32_t experts, bool enable, uint8_t max_horizon = kHoptDefaultHorizon) {
        n_layer  = layers > 0 ? layers : 0;
        n_expert = experts > 0 ? experts : 0;
        horizon  = max_horizon < 1 ? 1 : (max_horizon >= kHoptDistInf ? 254 : max_horizon);
        active   = enable && n_layer > 0 && n_expert > 0;
        updates  = 0;
        if (active) {
            next_use.assign(static_cast<size_t>(n_layer) * static_cast<size_t>(n_expert), kHoptDistInf);
        } else {
            next_use.clear();
        }
    }

    void clear() {
        if (!next_use.empty()) {
            std::fill(next_use.begin(), next_use.end(), kHoptDistInf);
        }
    }

    void clear_layer(int32_t phys_layer) {
        if (!active || phys_layer < 0 || phys_layer >= n_layer) {
            return;
        }
        const size_t base = static_cast<size_t>(phys_layer) * static_cast<size_t>(n_expert);
        std::fill(next_use.begin() + static_cast<ptrdiff_t>(base),
                  next_use.begin() + static_cast<ptrdiff_t>(base + static_cast<size_t>(n_expert)),
                  kHoptDistInf);
    }

    uint8_t distance(int32_t key) const {
        if (!active || key < 0 || static_cast<size_t>(key) >= next_use.size()) {
            return kHoptDistInf;
        }
        return next_use[static_cast<size_t>(key)];
    }

    uint8_t distance(int32_t phys_layer, int32_t expert) const {
        if (!active || phys_layer < 0 || phys_layer >= n_layer || expert < 0 || expert >= n_expert) {
            return kHoptDistInf;
        }
        return next_use[static_cast<size_t>(phys_layer) * static_cast<size_t>(n_expert) + static_cast<size_t>(expert)];
    }

    // Set minimum (nearest) next-use distance for (phys_layer, expert).
    void set_distance(int32_t phys_layer, int32_t expert, uint8_t dist) {
        if (!active || phys_layer < 0 || phys_layer >= n_layer || expert < 0 || expert >= n_expert) {
            return;
        }
        const size_t idx = static_cast<size_t>(phys_layer) * static_cast<size_t>(n_expert) + static_cast<size_t>(expert);
        if (dist < next_use[idx]) {
            next_use[idx] = dist;
        }
    }

    // Overwrite exact next-use distance (including kHoptDistInf to clear an entry).
    void set_distance_exact(int32_t phys_layer, int32_t expert, uint8_t dist) {
        if (!active || phys_layer < 0 || phys_layer >= n_layer || expert < 0 || expert >= n_expert) {
            return;
        }
        const size_t idx = static_cast<size_t>(phys_layer) * static_cast<size_t>(n_expert) + static_cast<size_t>(expert);
        next_use[idx] = dist;
    }

    // Advance one visit on phys_layer: finite hints count down by step; hints reaching <= 0 expire to kHoptDistInf.
    void age_layer(int32_t phys_layer, uint8_t step = 1) {
        if (!active || phys_layer < 0 || phys_layer >= n_layer || step == 0) {
            return;
        }
        const size_t base = static_cast<size_t>(phys_layer) * static_cast<size_t>(n_expert);
        for (int32_t e = 0; e < n_expert; ++e) {
            uint8_t & d = next_use[base + static_cast<size_t>(e)];
            if (d < kHoptDistInf) {
                d = (d <= step) ? kHoptDistInf : static_cast<uint8_t>(d - step);
            }
        }
    }

    // Record explicit horizon hint list for a physical layer at a given future distance.
    void record_horizon_experts(int32_t phys_layer, const int32_t * experts, size_t n, uint8_t dist) {
        if (!active || experts == nullptr || n == 0 || phys_layer < 0 || phys_layer >= n_layer) {
            return;
        }
        const uint8_t clamped = dist < 1 ? 1 : (dist > horizon ? horizon : dist);
        for (size_t i = 0; i < n; ++i) {
            set_distance(phys_layer, experts[i], clamped);
        }
        ++updates;
    }

    // Asynchronous update from the most recent speculative verify window / repeated suffix /
    // looped Cycle-1 -> Cycle-2 schedule:
    // - When looped_c1_to_c2 is true, this physical row will be revisited in Cycle 2 within the
    //   same forward pass, so all active experts receive distance = 1 (highest Belady retention).
    // - When n_tokens >= 2 (speculative verify window), experts recurring across multiple tokens
    //   receive distance = 1, and trailing speculative tokens t = 1..n_tokens-1 receive
    //   distance = min(t, horizon) so near-horizon experts survive evictions ahead of unpredicted ones.
    void record_verify_window(
            int32_t         phys_layer,
            const int32_t * ids,
            int32_t         n_tokens,
            int32_t         k,
            bool            looped_c1_to_c2 = false) {
        if (!active || ids == nullptr || n_tokens <= 0 || k <= 0 || phys_layer < 0 || phys_layer >= n_layer) {
            return;
        }
        const size_t base = static_cast<size_t>(phys_layer) * static_cast<size_t>(n_expert);
        if (looped_c1_to_c2) {
            const size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(k);
            for (size_t i = 0; i < total; ++i) {
                const int32_t e = ids[i];
                if (e >= 0 && e < n_expert) {
                    next_use[base + static_cast<size_t>(e)] = 1;
                }
            }
            ++updates;
            return;
        }
        if (n_tokens < 2) {
            return;
        }
        // Track first-seen token index for each expert in this verify window to detect repeats.
        // Repeated experts across tokens in the window indicate suffix/topic reuse -> distance = 1.
        for (int32_t t = 0; t < n_tokens; ++t) {
            const uint8_t tok_dist = t == 0
                ? static_cast<uint8_t>(std::min<int32_t>(2, horizon))
                : static_cast<uint8_t>(std::min<int32_t>(t, horizon));
            for (int32_t j = 0; j < k; ++j) {
                const int32_t e = ids[static_cast<size_t>(t) * static_cast<size_t>(k) + static_cast<size_t>(j)];
                if (e < 0 || e >= n_expert) {
                    continue;
                }
                uint8_t & cur = next_use[base + static_cast<size_t>(e)];
                if (t > 0 && cur < kHoptDistInf) {
                    // Seen in an earlier token of this verify window -> repeated suffix/burst reuse.
                    cur = 1;
                } else if (tok_dist < cur) {
                    cur = tok_dist;
                }
            }
        }
        ++updates;
    }
};

} // namespace chonk
