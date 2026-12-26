#pragma once

// Wave A1 Ostinato (arXiv:2611.11533):
// Per-layer skew-aware VRAM allocation + permanent hot-expert pinning + online session-adaptive pin swap.
// Pure C++17 header-only planner, zero CUDA dependencies, directly testable on CPU.

#include "expert-set.h"
#include "moe-cache-lru.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace chonk {

struct OstinatoConfig {
    bool        enabled          = false;  // CHONK_OSTINATO=1 (default OFF)
    float       pin_frac         = 0.65f;  // CHONK_OSTINATO_PIN_FRAC in [0.0, 0.85]
    int32_t     dyn_floor        = -1;     // CHONK_OSTINATO_DYN_FLOOR (<0 => auto: max(64, min(max_in_graph * n_used, n_expert)))
    int32_t     rebalance_tokens = 64;     // CHONK_OSTINATO_REBALANCE_TOKENS (0 disables online swaps)
    std::string trace_path;                // CHONK_OSTINATO_TRACE (optional CHONK_ROUTE_TRACE path)

    // Optional secondary tuning parameters with clean defaults
    int32_t     min_per_layer    = 0;      // CHONK_OSTINATO_MIN_PER_LAYER
    int32_t     max_per_layer    = 0;      // CHONK_OSTINATO_MAX_PER_LAYER (0 => n_expert)
    int32_t     max_swaps        = 64;     // CHONK_OSTINATO_MAX_SWAPS
    float       hysteresis       = 1.75f;  // CHONK_OSTINATO_HYSTERESIS (>= 1.0)
    float       min_promote_crf  = 3.0f;   // CHONK_OSTINATO_MIN_PROMOTE_CRF
    float       prior_half_life  = 512.0f; // CHONK_OSTINATO_PRIOR_HALF_LIFE
    float       prior_crf_scale  = 64.0f;  // CHONK_OSTINATO_PRIOR_CRF_SCALE
    float       zipf_alpha       = 1.0f;   // fallback Zipf prior exponent when ExpertSet lacks mass
    bool        allow_with_q81   = true;   // allow pinning alongside bit-exact Q8_1 CPU cold-miss path

    static OstinatoConfig from_env() {
        OstinatoConfig cfg;
        auto parse_flag = [](const char * name, bool def) {
            const char * v = std::getenv(name);
            if (!v || !*v) { return def; }
            return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0;
        };
        auto parse_f32 = [](const char * name, float def, float lo, float hi) {
            const char * v = std::getenv(name);
            if (!v || !*v) { return def; }
            char * end = nullptr;
            const float x = std::strtof(v, &end);
            if (end == v || *end != '\0' || !std::isfinite(x)) { return def; }
            return std::clamp(x, lo, hi);
        };
        auto parse_i32 = [](const char * name, int32_t def, int32_t lo, int32_t hi) {
            const char * v = std::getenv(name);
            if (!v || !*v) { return def; }
            char * end = nullptr;
            const long x = std::strtol(v, &end, 10);
            if (end == v || *end != '\0') { return def; }
            return (int32_t) std::clamp<long>(x, lo, hi);
        };

        cfg.enabled          = parse_flag("CHONK_OSTINATO", false);
        cfg.pin_frac         = parse_f32 ("CHONK_OSTINATO_PIN_FRAC", 0.65f, 0.0f, 0.85f);
        cfg.dyn_floor        = parse_i32 ("CHONK_OSTINATO_DYN_FLOOR", -1, -1, 1000000);
        cfg.rebalance_tokens = parse_i32 ("CHONK_OSTINATO_REBALANCE_TOKENS", 64, 0, 1000000);
        if (const char * t = std::getenv("CHONK_OSTINATO_TRACE"); t != nullptr && *t != '\0') {
            cfg.trace_path = t;
        }
        cfg.min_per_layer    = parse_i32 ("CHONK_OSTINATO_MIN_PER_LAYER", 0, 0, 1000000);
        cfg.max_per_layer    = parse_i32 ("CHONK_OSTINATO_MAX_PER_LAYER", 0, 0, 1000000);
        cfg.max_swaps        = parse_i32 ("CHONK_OSTINATO_MAX_SWAPS", 64, 0, 1000000);
        cfg.hysteresis       = parse_f32 ("CHONK_OSTINATO_HYSTERESIS", 1.75f, 1.0f, 100.0f);
        cfg.min_promote_crf  = parse_f32 ("CHONK_OSTINATO_MIN_PROMOTE_CRF", 3.0f, 0.0f, 1000.0f);
        cfg.prior_half_life  = parse_f32 ("CHONK_OSTINATO_PRIOR_HALF_LIFE", 512.0f, 0.0f, 1e6f);
        cfg.prior_crf_scale  = parse_f32 ("CHONK_OSTINATO_PRIOR_CRF_SCALE", 64.0f, 0.0f, 1e4f);
        return cfg;
    }
};

struct OstinatoPlan {
    struct Entry {
        int32_t row       = -1;
        int32_t expert    = -1;
        float   score     = 0.0f; // visit_weight * mass
        float   prior_crf = 0.0f; // initial CRF prior for online blending
    };

    std::vector<Entry>   pinned;          // exact top-P global entries to pin (size <= n_pin_budget)
    std::vector<int32_t> per_layer_count; // pinned count per input row (aligned with rows arg)
    int32_t              n_pin_budget = 0;
    int32_t              n_dyn_floor  = 0;
    int32_t              n_dyn_slots  = 0;
};

struct OstinatoPlanner {
    struct Budget {
        int32_t pin_budget = 0;
        int32_t dyn_floor  = 0;
    };

    struct RebalanceResult {
        int32_t promoted = 0; // resident dynamic slots promoted to pinned (fill phase)
        int32_t swaps    = 0; // pin <-> dyn swaps (hysteresis phase)
        int32_t demoted  = 0; // excess pinned slots demoted if n_pinned > pin_budget
        bool    changed() const { return promoted > 0 || swaps > 0 || demoted > 0; }
    };

    // pin_budget = min(floor(pin_frac * n_slots), n_slots - dyn_floor), clamped >= 0.
    // Default dyn_floor = max(64, min(max_in_graph_tokens * n_expert_used, n_expert)).
    static Budget compute_budget(
            const OstinatoConfig & cfg,
            int32_t n_slots,
            int32_t n_expert,
            int32_t n_expert_used,
            int64_t max_in_graph_tokens) {
        if (n_slots <= 0) {
            return { 0, 0 };
        }
        const int32_t n_exp   = std::max<int32_t>(1, n_expert);
        const int32_t n_used  = std::max<int32_t>(1, n_expert_used);
        const int64_t ig_tok  = std::max<int64_t>(1, max_in_graph_tokens);
        const int32_t ig_req  = (int32_t) std::min<int64_t>(ig_tok * n_used, n_exp);
        const int32_t def_flr = std::max<int32_t>(64, ig_req);
        const int32_t req_flr = cfg.dyn_floor >= 0
            ? std::max<int32_t>(cfg.dyn_floor, std::min<int32_t>(n_used, n_exp))
            : def_flr;
        const int32_t dyn_floor  = std::min<int32_t>(n_slots, std::max<int32_t>(0, req_flr));
        const float   frac       = std::clamp(cfg.pin_frac, 0.0f, 0.85f);
        const int32_t frac_cap   = (int32_t) std::floor((double) frac * (double) n_slots);
        const int32_t pin_budget = std::max<int32_t>(0, std::min<int32_t>(frac_cap, n_slots - dyn_floor));
        return { pin_budget, dyn_floor };
    }

    // Exact global optimum for unit-cost 0/1 knapsack over (row, expert):
    // maximize sum visit_weight(row) * p(row, rank) subject to total <= pin_budget.
    static OstinatoPlan plan_static(
            const OstinatoConfig & cfg,
            const ExpertSet & set,
            const std::vector<ExpertSet::Row> & rows,
            int32_t n_slots,
            int32_t n_expert,
            int32_t n_expert_used,
            int64_t max_in_graph_tokens) {
        OstinatoPlan plan;
        const Budget b = compute_budget(cfg, n_slots, n_expert, n_expert_used, max_in_graph_tokens);
        plan.n_pin_budget = b.pin_budget;
        plan.n_dyn_floor  = b.dyn_floor;
        plan.n_dyn_slots  = n_slots;
        plan.per_layer_count.assign(rows.size(), 0);
        if (b.pin_budget <= 0 || rows.empty() || set.n_expert != n_expert || n_expert <= 0) {
            return plan;
        }

        // Precompute fallback Zipf distribution if any row has no empirical mass.
        std::vector<float> zipf;
        const auto get_zipf = [&]() -> const std::vector<float> & {
            if (zipf.empty()) {
                zipf.resize(n_expert);
                double sum = 0.0;
                const double alpha = std::max(0.0, (double) cfg.zipf_alpha);
                for (int32_t r = 0; r < n_expert; ++r) {
                    const double w = std::pow((double) (r + 1), -alpha);
                    zipf[r] = (float) w;
                    sum += w;
                }
                if (sum > 0.0) {
                    for (float & w : zipf) {
                        w = (float) ((double) w / sum);
                    }
                }
            }
            return zipf;
        };

        struct Cand {
            size_t  row_idx;
            int32_t row;
            int32_t expert;
            int32_t visit_weight;
            int32_t rank;
            float   score;
            float   prior_crf;
        };

        const int32_t max_pl = cfg.max_per_layer > 0 ? std::min(cfg.max_per_layer, n_expert) : n_expert;
        const int32_t min_pl = std::clamp(cfg.min_per_layer, 0, max_pl);

        std::vector<Cand> cands;
        cands.reserve(rows.size() * (size_t) std::min<int32_t>(n_expert, b.pin_budget));

        for (size_t ri = 0; ri < rows.size(); ++ri) {
            const auto & r  = rows[ri];
            const auto it   = set.order.find(r.tensor);
            if (it == set.order.end() || (int32_t) it->second.size() != n_expert) {
                continue;
            }
            const auto * mass = set.mass_of(r.tensor);
            const auto & probs = (mass != nullptr && (int32_t) mass->size() == n_expert) ? *mass : get_zipf();
            const int32_t vw = std::max<int32_t>(1, r.visit_weight);

            for (int32_t rank = 0; rank < n_expert; ++rank) {
                const float p = probs[rank];
                if (p <= 0.0f) {
                    continue;
                }
                cands.push_back({
                    ri,
                    r.row,
                    it->second[rank],
                    vw,
                    rank,
                    (float) vw * p,
                    cfg.prior_crf_scale * p,
                });
            }
        }

        auto cmp = [](const Cand & a, const Cand & b) {
            if (a.score != b.score) { return a.score > b.score; }
            if (a.visit_weight != b.visit_weight) { return a.visit_weight > b.visit_weight; }
            if (a.rank != b.rank) { return a.rank < b.rank; }
            if (a.row != b.row) { return a.row < b.row; }
            return a.expert < b.expert;
        };
        std::sort(cands.begin(), cands.end(), cmp);

        std::vector<uint8_t> taken(cands.size(), 0);
        // Optional per-layer minimum floor first.
        if (min_pl > 0) {
            for (size_t i = 0; i < cands.size() && (int32_t) plan.pinned.size() < b.pin_budget; ++i) {
                const auto & c = cands[i];
                if (plan.per_layer_count[c.row_idx] < min_pl) {
                    taken[i] = 1;
                    plan.per_layer_count[c.row_idx]++;
                    plan.pinned.push_back({ c.row, c.expert, c.score, c.prior_crf });
                }
            }
        }
        // Global greedy knapsack fill up to pin_budget.
        for (size_t i = 0; i < cands.size() && (int32_t) plan.pinned.size() < b.pin_budget; ++i) {
            if (taken[i]) {
                continue;
            }
            const auto & c = cands[i];
            if (plan.per_layer_count[c.row_idx] >= max_pl) {
                continue;
            }
            taken[i] = 1;
            plan.per_layer_count[c.row_idx]++;
            plan.pinned.push_back({ c.row, c.expert, c.score, c.prior_crf });
        }

        plan.n_dyn_slots = n_slots - (int32_t) plan.pinned.size();
        return plan;
    }

    // Zero-copy online session-adaptive promotion and pin-swap rebalancing.
    // Operates purely on already-resident slots in lru (0 B PCIe / D2D copies).
    static RebalanceResult rebalance(
            const OstinatoConfig & cfg,
            moe_cache_lru & lru,
            int32_t pin_budget,
            int64_t tokens_seen,
            const std::vector<int32_t> & row_visit_weight,
            const std::vector<float> * prior_crf = nullptr) {
        RebalanceResult res;
        if (lru.evict_policy == 3 || lru.n_slots <= 0) {
            return res;
        }
        const int32_t budget = std::clamp(pin_budget, 0, lru.n_slots);
        const float beta = (prior_crf != nullptr && !prior_crf->empty() && cfg.prior_half_life > 0.0f)
            ? std::exp2(-(float) std::max<int64_t>(0, tokens_seen) / cfg.prior_half_life)
            : 0.0f;

        struct SlotScore {
            int32_t slot;
            float   score;
            float   live_crf;
        };

        std::vector<SlotScore> pinned_list;
        std::vector<SlotScore> dyn_list;
        lru.pin_budget = budget;
        pinned_list.reserve((size_t) std::max<int32_t>(0, lru.n_pinned));
        dyn_list.reserve((size_t) std::max<int32_t>(0, lru.n_filled - lru.n_pinned));

        for (int32_t s = 0; s < lru.n_slots; ++s) {
            const int32_t key = lru.key_of[s];
            if (key < 0) {
                continue;
            }
            const int32_t row = lru.key_layer(key);
            const float vw = (row >= 0 && (size_t) row < row_visit_weight.size())
                ? (float) std::max<int32_t>(1, row_visit_weight[row])
                : 1.0f;
            const float live = lru.eff_crf(key);
            const float pr   = (beta > 0.0f && (size_t) key < prior_crf->size()) ? (*prior_crf)[key] : 0.0f;
            const float sc   = vw * (live + beta * pr);
            if (lru.is_pinned(s)) {
                pinned_list.push_back({ s, sc, live });
            } else if (!lru.cycle_pin[s]) {
                dyn_list.push_back({ s, sc, live });
            }
        }

        // Coldest pinned first; hottest dynamic first.
        std::sort(pinned_list.begin(), pinned_list.end(), [](const SlotScore & a, const SlotScore & b) {
            return a.score != b.score ? a.score < b.score : a.slot < b.slot;
        });
        std::sort(dyn_list.begin(), dyn_list.end(), [](const SlotScore & a, const SlotScore & b) {
            return a.score != b.score ? a.score > b.score : a.slot < b.slot;
        });

        size_t pin_idx = 0;
        size_t dyn_idx = 0;

        // 1. Respect pin_budget ceiling if currently over budget.
        while (lru.n_pinned > budget && pin_idx < pinned_list.size()) {
            if (lru.unpin_resident(pinned_list[pin_idx].slot)) {
                res.demoted++;
            }
            pin_idx++;
        }

        // 2. Fill phase (traceless online warmup or under-budget): zero-copy promote hot resident slots.
        while (lru.can_ostinato_pin() && dyn_idx < dyn_list.size()) {
            const auto & d = dyn_list[dyn_idx++];
            if (d.live_crf < cfg.min_promote_crf) {
                continue;
            }
            if (lru.can_ostinato_pin() && lru.pin_resident(d.slot)) {
                res.promoted++;
            }
        }

        // 3. Hysteresis swap phase (multi-turn / session drift): swap hot dynamic with cold pinned.
        const float hyst = std::max(1.0f, cfg.hysteresis);
        while (res.swaps < cfg.max_swaps && pin_idx < pinned_list.size() && dyn_idx < dyn_list.size()) {
            const auto & d = dyn_list[dyn_idx];
            if (d.live_crf < cfg.min_promote_crf) {
                dyn_idx++;
                continue;
            }
            const auto & p = pinned_list[pin_idx];
            if (!(d.score > hyst * p.score)) {
                break; // pinned_list is ascending, dyn_list is descending
            }
            if (lru.unpin_resident(p.slot)) {
                if (lru.can_ostinato_pin() && lru.pin_resident(d.slot)) {
                    res.swaps++;
                } else {
                    lru.pin_resident(p.slot);
                }
            }
            pin_idx++;
            dyn_idx++;
        }

        return res;
    }
};

} // namespace chonk
