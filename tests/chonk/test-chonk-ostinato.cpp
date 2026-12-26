// Wave A1 Ostinato (arXiv:2611.11533) CPU unit tests:
// - ExpertSet mass / e=count / direct CHONK_ROUTE_TRACE single-pass loading
// - Skew-aware unit-cost knapsack allocation vs uniform layers + visit_weight priority
// - Dynamic floor clamping and pin budget invariants
// - SLOT_PINNED (0x40) immunity across all 4 eviction policies (class_lru, class_lru_mult, wtinylfu, s3fifo)
// - invalidate_range / reset_slots cleanup of pinned state
// - Traceless online promotion + session-adaptive hysteresis pin swap (0 B copy)

#include "chonk/expert-set.h"
#include "chonk/moe-cache-lru.h"
#include "chonk/ostinato.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#undef NDEBUG
#include <cassert>

using namespace chonk;

static std::string row_name(int32_t il) {
    return "blk." + std::to_string(il) + ".ffn_up_exps.weight";
}

// Verify full structural integrity of moe_cache_lru linked lists and pin counts.
static void verify_lru_invariants(const moe_cache_lru & lru) {
    int32_t pinned_cnt = 0;
    int32_t filled_cnt = 0;
    std::vector<int32_t> list_seen(lru.n_slots, 0);

    for (int32_t s = 0; s < lru.n_slots; ++s) {
        if (lru.key_of[s] >= 0) {
            filled_cnt++;
            const int32_t il = lru.key_layer(lru.key_of[s]);
            const int32_t e  = lru.key_expert(lru.key_of[s]);
            assert(lru.slot_map[il][e] == s);
        }
        if (lru.is_pinned(s)) {
            pinned_cnt++;
            assert(lru.key_of[s] >= 0);
            assert(lru.prev[s] == -1);
            assert(lru.next[s] == -1);
        }
    }
    assert(pinned_cnt == lru.n_pinned);
    assert(filled_cnt == lru.n_filled);

    const int n_lists = (lru.evict_policy == 2) ? 3 : (lru.evict_policy == 3 ? 2 : moe_cache_lru::n_class);
    int32_t unpinned_in_lists = 0;
    int32_t filled_in_lists   = 0;

    for (int c = 0; c < n_lists; ++c) {
        int32_t prev = -1;
        int32_t q_filled = 0;
        for (int32_t s = lru.head[c]; s >= 0; s = lru.next[s]) {
            assert(s >= 0 && s < lru.n_slots);
            assert(!lru.is_pinned(s));
            assert((lru.list_of[s] & 0x7) == c);
            assert(lru.prev[s] == prev);
            assert(list_seen[s] == 0);
            list_seen[s] = 1;
            prev = s;
            unpinned_in_lists++;
            if (lru.key_of[s] >= 0) {
                q_filled++;
                filled_in_lists++;
            }
        }
        assert(lru.tail[c] == prev);
        if (lru.evict_policy == 2 || lru.evict_policy == 3) {
            assert(lru.head[3 + c] == q_filled);
        }
    }
    assert(unpinned_in_lists == lru.n_slots - lru.n_pinned);
    assert(filled_in_lists == lru.n_filled - lru.n_pinned);
    if (lru.evict_policy == 2 || lru.evict_policy == 3) {
        assert(lru.head[7] == lru.n_pinned);
    }
}

struct LruHarness {
    moe_cache_lru lru;
    std::vector<std::vector<int32_t>> maps;

    LruHarness(int32_t n_layer, int32_t n_expert, int32_t n_slots, int32_t policy, int32_t mcap = 0) {
        lru.init(n_layer, n_expert, n_slots, policy, mcap);
        maps.assign((size_t) n_layer, std::vector<int32_t>((size_t) n_expert, lru.empty));
        for (int32_t il = 0; il < n_layer; ++il) {
            lru.slot_map[il] = maps[(size_t) il].data();
        }
    }

    void reset_all(int32_t n_slots) {
        lru.reset_slots(n_slots);
        for (auto & m : maps) {
            std::fill(m.begin(), m.end(), lru.empty);
        }
    }

    bool step(int32_t il, const std::vector<int32_t> & ids, int64_t n_tokens = 1, int32_t n_used = 0) {
        if (n_used <= 0) {
            n_used = (int32_t) (ids.size() / (size_t) std::max<int64_t>(1, n_tokens));
        }
        std::vector<moe_cache_lru::fill> fills, cpu;
        size_t n_hit = 0;
        return lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, 0,
            [](size_t) -> size_t { return 0; }, fills, cpu, n_hit);
    }
};

static std::optional<ExpertSet> load_tmp_text(const std::string & text) {
    const std::string path = "test-chonk-ostinato.tmp";
    {
        std::ofstream out(path, std::ios::binary);
        out << text;
    }
    auto res = ExpertSet::load(nullptr, path);
    std::remove(path.c_str());
    return res;
}

static void test_expert_set_mass_and_trace() {
    // 1. Legacy rank-only text has no mass.
    const auto legacy = load_tmp_text("blk.0.ffn_up_exps.weight 2 0 1 3\n");
    assert(legacy && legacy->n_expert == 4 && !legacy->has_mass());
    assert(legacy->mass_of("blk.0.ffn_up_exps.weight") == nullptr);

    // 2. Weighted e=count text sorts descending by count and normalizes mass.
    const auto weighted = load_tmp_text(
        "blk.0.ffn_up_exps.weight 0=5 2=90 1=4 3=1\n"
        "blk.1.ffn_up_exps.weight 0=25 1=25 2=25 3=25\n");
    assert(weighted && weighted->n_expert == 4 && weighted->has_mass());
    assert((weighted->order_of("blk.0.ffn_up_exps.weight") == std::vector<int32_t>{ 2, 0, 1, 3 }));
    const auto * m0 = weighted->mass_of("blk.0.ffn_up_exps.weight");
    const auto * m1 = weighted->mass_of("blk.1.ffn_up_exps.weight");
    assert(m0 && m1 && m0->size() == 4 && m1->size() == 4);
    assert(std::fabs((*m0)[0] - 0.90f) < 1e-5f);
    assert(std::fabs((*m0)[1] - 0.05f) < 1e-5f);
    assert(std::fabs((*m1)[0] - 0.25f) < 1e-5f);

    // Malformed weighted lines rejected cleanly.
    assert(!load_tmp_text("blk.0.ffn_up_exps.weight 0=-1 1=2 2=3 3=4\n"));
    assert(!load_tmp_text("blk.0.ffn_up_exps.weight 0=10 1 2=5 3=1\n"));

    // 3. Direct CHONK_ROUTE_TRACE single-pass reader.
    const std::string trace_txt =
        "# row 0 blk.0.ffn_up_exps.weight n_expert=8 visit_weight=1\n"
        "# row 1 blk.1.ffn_up_exps.weight n_expert=8 visit_weight=2\n"
        "tok=0 visit=0 row=0 cycle=0 hits=0 misses=2 direct_bytes=0 ids=5,2\n"
        "tok=1 visit=0 row=0 cycle=0 hits=2 misses=0 direct_bytes=0 ids=5,2\n"
        "tok=2 visit=0 row=0 cycle=0 hits=1 misses=1 direct_bytes=0 ids=5,7\n"
        "tok=0 visit=1 row=1 cycle=0 hits=0 misses=2 direct_bytes=0 ids=0,1\n"
        "tok=1 visit=1 row=1 cycle=0 hits=0 misses=2 direct_bytes=0 ids=2,3\n"
        "tok=2 visit=1 row=1 cycle=0 hits=0 misses=2 direct_bytes=0 ids=4,5\n"
        "tok=3 visit=1 row=1 cycle=0 hits=0 misses=2 direct_bytes=0 ids=6,7\n";
    const auto traced = load_tmp_text(trace_txt);
    assert(traced && traced->n_expert == 8 && traced->has_mass());
    const auto ord0 = traced->order_of("blk.0.ffn_up_exps.weight");
    assert(ord0[0] == 5 && ord0[1] == 2 && ord0[2] == 7);
    const auto * tm0 = traced->mass_of("blk.0.ffn_up_exps.weight");
    const auto * tm1 = traced->mass_of("blk.1.ffn_up_exps.weight");
    assert(tm0 && tm1);
    assert(std::fabs((*tm0)[0] - 3.0f / 6.0f) < 1e-5f);
    assert(std::fabs((*tm0)[1] - 2.0f / 6.0f) < 1e-5f);
    assert(std::fabs((*tm0)[2] - 1.0f / 6.0f) < 1e-5f);
    assert(std::fabs((*tm0)[3] - 0.0f) < 1e-5f);
    for (float p : *tm1) {
        assert(std::fabs(p - 0.125f) < 1e-5f);
    }

    // 4. GGUF sidecar with chonk.expert_set.mass.
    gguf_context_ptr ctx(gguf_init_empty());
    const char * names[1] = { "blk.0.ffn_up_exps.weight" };
    const int32_t ord[4]  = { 3, 1, 0, 2 };
    const float   mas[4]  = { 70.0f, 20.0f, 7.0f, 3.0f };
    gguf_set_val_u32 (ctx.get(), "chonk.expert_set.version",  1);
    gguf_set_val_u32 (ctx.get(), "chonk.expert_set.n_expert", 4);
    gguf_set_arr_str (ctx.get(), "chonk.expert_set.rows",     names, 1);
    gguf_set_arr_data(ctx.get(), "chonk.expert_set.order",    GGUF_TYPE_INT32, ord, 4);
    gguf_set_arr_data(ctx.get(), "chonk.expert_set.mass",     GGUF_TYPE_FLOAT32, mas, 4);
    const auto gset = ExpertSet::load(ctx.get(), "");
    assert(gset && gset->has_mass());
    const auto * gm = gset->mass_of("blk.0.ffn_up_exps.weight");
    assert(gm && std::fabs((*gm)[0] - 0.70f) < 1e-5f && std::fabs((*gm)[3] - 0.03f) < 1e-5f);

    printf("test_expert_set_mass_and_trace: OK\n");
}

static void test_knapsack_skew_and_visit_weight() {
    const int32_t n_expert = 64;
    const int32_t n_slots  = 64; // 25% of total 256 experts (realistic VRAM budget)

    ExpertSet set;
    set.n_expert = n_expert;

    auto make_row = [&](int32_t il, const std::vector<float> & raw) {
        std::vector<int32_t> ord((size_t) n_expert);
        std::iota(ord.begin(), ord.end(), 0);
        double sum = 0.0;
        for (float x : raw) { sum += x; }
        std::vector<float> norm(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) { norm[i] = (float) (raw[i] / sum); }
        set.order[row_name(il)] = std::move(ord);
        set.mass[row_name(il)]  = std::move(norm);
    };

    // Layer 0: heavily skewed (top-16 hold >90% mass, each > 1/64)
    std::vector<float> skew0(n_expert, 0.05f);
    for (int i = 0; i < 16; ++i) { skew0[(size_t) i] = 10.0f / (float) (i + 1); }
    make_row(0, skew0);

    // Layer 1: completely uniform (1/64 = 0.015625 each)
    std::vector<float> unif1(n_expert, 1.0f);
    make_row(1, unif1);

    // Layer 2: heavily skewed AND looped (visit_weight = 2)
    std::vector<float> skew2(n_expert, 0.05f);
    for (int i = 0; i < 20; ++i) { skew2[(size_t) i] = 10.0f / (float) (i + 1); }
    make_row(2, skew2);

    // Layer 3: moderately skewed
    std::vector<float> mod3(n_expert, 0.25f);
    for (int i = 0; i < 8; ++i) { mod3[(size_t) i] = 3.0f / (float) (i + 1); }
    make_row(3, mod3);

    std::vector<ExpertSet::Row> rows = {
        { 0, row_name(0), 1 },
        { 1, row_name(1), 1 },
        { 2, row_name(2), 2 },
        { 3, row_name(3), 1 },
    };

    OstinatoConfig cfg;
    cfg.enabled   = true;
    cfg.pin_frac  = 0.65f;
    cfg.dyn_floor = 24;

    const auto plan = OstinatoPlanner::plan_static(cfg, set, rows, n_slots, n_expert, 4, 4);
    // pin_budget = min(floor(0.65 * 64) = 41, 64 - 24 = 40) = 40
    assert(plan.n_pin_budget == 40);
    assert((int32_t) plan.pinned.size() == 40);
    assert(plan.n_dyn_slots == 64 - 40);
    assert(plan.n_dyn_slots >= cfg.dyn_floor);

    // Skewed layers must receive significantly more pinned slots than the uniform layer.
    const int32_t c_skew0 = plan.per_layer_count[0];
    const int32_t c_unif1 = plan.per_layer_count[1];
    const int32_t c_loop2 = plan.per_layer_count[2];
    const int32_t c_mod3  = plan.per_layer_count[3];
    assert(c_skew0 + c_unif1 + c_loop2 + c_mod3 == 40);
    assert(c_skew0 > 2 * c_unif1);
    assert(c_loop2 > c_skew0); // visit_weight=2 boosts looped skewed layer

    // Verify expected weighted hit mass strictly beats uniform top-K allocation at constant total slots
    // and matches brute-force global top-40 marginal gains.
    double ostinato_mass = 0.0;
    for (const auto & e : plan.pinned) {
        ostinato_mass += (double) e.score;
    }
    std::vector<double> all_gains;
    for (const auto & r : rows) {
        const auto * m = set.mass_of(r.tensor);
        for (float p : *m) {
            all_gains.push_back((double) r.visit_weight * (double) p);
        }
    }
    std::sort(all_gains.begin(), all_gains.end(), std::greater<double>());
    double oracle_mass = 0.0;
    for (int i = 0; i < 40; ++i) {
        oracle_mass += all_gains[(size_t) i];
    }
    assert(std::fabs(ostinato_mass - oracle_mass) < 1e-4);

    double uniform_mass = 0.0;
    for (size_t ri = 0; ri < rows.size(); ++ri) {
        const int32_t k = 40 / 4;
        const auto * m = set.mass_of(rows[ri].tensor);
        for (int32_t r = 0; r < k; ++r) {
            uniform_mass += (double) rows[ri].visit_weight * (double) (*m)[(size_t) r];
        }
    }
    assert(ostinato_mass > uniform_mass + 0.10);

    printf("test_knapsack_skew_and_visit_weight: OK (per_layer=[%d, %d, %d, %d], mass=%.4f vs unif=%.4f)\n",
        c_skew0, c_unif1, c_loop2, c_mod3, ostinato_mass, uniform_mass);
}

static void test_dyn_floor_and_budget_clamping() {
    // Default config is OFF with expected defaults.
    OstinatoConfig def;
    assert(!def.enabled);
    assert(std::fabs(def.pin_frac - 0.65f) < 1e-6f);
    assert(def.dyn_floor == -1);
    assert(def.rebalance_tokens == 64);

    // Auto dyn_floor = max(64, min(max_in_graph * n_used, n_expert)).
    {
        OstinatoConfig cfg;
        cfg.enabled  = true;
        cfg.pin_frac = 0.80f;
        // max_in_graph=32, n_used=10, n_expert=512 => dyn_floor = max(64, 320) = 320
        const auto b = OstinatoPlanner::compute_budget(cfg, 1000, 512, 10, 32);
        assert(b.dyn_floor == 320);
        // min(floor(0.80*1000)=800, 1000-320=680) = 680
        assert(b.pin_budget == 680);
    }
    {
        OstinatoConfig cfg;
        cfg.enabled  = true;
        cfg.pin_frac = 0.99f; // clamped to 0.85
        // max_in_graph=4, n_used=4, n_expert=128 => dyn_floor = max(64, 16) = 64
        const auto b = OstinatoPlanner::compute_budget(cfg, 1000, 128, 4, 4);
        assert(b.dyn_floor == 64);
        // min(floor(0.85*1000)=850, 1000-64=936) = 850
        assert(b.pin_budget == 850);
    }
    {
        // Tight cache: n_slots <= dyn_floor => pin_budget == 0
        OstinatoConfig cfg;
        cfg.enabled  = true;
        cfg.pin_frac = 0.65f;
        const auto b = OstinatoPlanner::compute_budget(cfg, 60, 128, 8, 16);
        assert(b.pin_budget == 0);
        assert(b.dyn_floor == 60);
    }

    printf("test_dyn_floor_and_budget_clamping: OK\n");
}

static void test_pinned_slot_immunity_all_policies() {
    const int32_t n_layer  = 4;
    const int32_t n_expert = 32;
    const int32_t n_slots  = 40;

    for (int32_t policy = 0; policy < 4; ++policy) {
        LruHarness h(n_layer, n_expert, n_slots, policy, policy == 1 ? 4 : 0);

        // Pin experts {0..4} on each of the 4 layers = 20 pinned slots, 20 dynamic slots.
        std::vector<std::pair<int32_t, int32_t>> pinned_keys;
        std::vector<int32_t> pinned_slots;
        for (int32_t il = 0; il < n_layer; ++il) {
            for (int32_t e = 0; e < 5; ++e) {
                const int32_t s = h.lru.warm_pin(il, e, 2.0f);
                assert(s >= 0 && s < n_slots);
                assert(h.lru.is_pinned(s));
                pinned_keys.push_back({ il, e });
                pinned_slots.push_back(s);
            }
        }
        assert(h.lru.n_pinned == 20);
        assert(h.lru.n_filled == 20);
        verify_lru_invariants(h.lru);

        // Hammer cache with 2,000 adversarial unpinned misses across all layers,
        // interspersed with hits on pinned experts.
        std::mt19937 rng(42 + (uint32_t) policy);
        for (int step = 0; step < 2000; ++step) {
            const int32_t il = step % n_layer;
            std::vector<int32_t> ids;
            for (int j = 0; j < 4; ++j) {
                if (j == 0 && (step % 17 == 0)) {
                    ids.push_back((step / 17) % 5); // hit a pinned expert
                } else {
                    ids.push_back(5 + (int32_t) (rng() % (n_expert - 5))); // unpinned
                }
            }
            const bool ok = h.step(il, ids, 1, 4);
            assert(ok);
        }

        // Every pinned expert must STILL occupy its exact original slot and remain SLOT_PINNED.
        for (size_t i = 0; i < pinned_keys.size(); ++i) {
            const int32_t il = pinned_keys[i].first;
            const int32_t e  = pinned_keys[i].second;
            const int32_t s  = pinned_slots[i];
            assert(h.maps[(size_t) il][(size_t) e] == s);
            assert(h.lru.key_of[s] == h.lru.make_key(il, e));
            assert(h.lru.is_pinned(s));
        }

        // Verify hitting a pinned expert updates crf and last_use cleanly (for policies 0..2).
        if (policy != 3) {
            const int32_t key0 = h.lru.make_key(0, 0);
            const float   crf_before = h.lru.crf[key0];
            const int64_t clk_before = h.lru.clock[0];
            assert(h.step(0, { 0, 1, 6, 7 }, 1, 4));
            assert(h.lru.last_use[key0] == clk_before);
            assert(h.lru.crf[key0] > 0.0f && (h.lru.crf[key0] != crf_before || crf_before == 0.0f));
        }

        verify_lru_invariants(h.lru);

        // Oversized dynamic demand exceeding n_dyn must return false cleanly without aborting.
        std::vector<int32_t> huge_unpinned;
        for (int32_t e = 5; e < 5 + 21; ++e) {
            huge_unpinned.push_back(e);
        }
        assert(!h.step(0, huge_unpinned, 1, (int32_t) huge_unpinned.size()));
    }

    printf("test_pinned_slot_immunity_all_policies: OK\n");
}

static void test_invalidate_and_reset_slots() {
    const int32_t n_layer  = 2;
    const int32_t n_expert = 16;
    const int32_t n_slots  = 20;

    for (int32_t policy = 0; policy < 4; ++policy) {
        LruHarness h(n_layer, n_expert, n_slots, policy);

        // Pin 10 slots (slots 0..9), fill remaining 10 dynamic slots.
        for (int32_t e = 0; e < 10; ++e) {
            assert(h.lru.warm_pin(0, e, 4.0f) == e);
        }
        for (int32_t e = 0; e < 10; ++e) {
            assert(h.step(1, { e }, 1, 1));
        }
        assert(h.lru.n_pinned == 10 && h.lru.n_filled == 20);
        verify_lru_invariants(h.lru);

        // Invalidate [4, 14): 6 pinned slots + 4 dynamic slots freed.
        h.lru.invalidate_range(4, 14);
        assert(h.lru.n_pinned == 4);
        assert(h.lru.n_filled == 10);
        for (int32_t s = 0; s < 4; ++s) {
            assert(h.lru.is_pinned(s));
        }
        for (int32_t s = 4; s < 14; ++s) {
            assert(!h.lru.is_pinned(s) && h.lru.key_of[s] == -1);
        }
        verify_lru_invariants(h.lru);

        // Refill dynamic slots after invalidation.
        for (int32_t e = 0; e < 12; ++e) {
            assert(h.step(1, { e }, 1, 1));
        }
        verify_lru_invariants(h.lru);

        // reset_slots clears all pinned state cleanly.
        h.reset_all(n_slots);
        assert(h.lru.n_pinned == 0 && h.lru.n_filled == 0);
        verify_lru_invariants(h.lru);
    }

    printf("test_invalidate_and_reset_slots: OK\n");
}

static void test_online_rebalance_traceless_and_hysteresis() {
    const int32_t n_layer  = 2;
    const int32_t n_expert = 32;
    const int32_t n_slots  = 24;
    const int32_t pin_budget = 6;
    const std::vector<int32_t> row_vw = { 1, 1 };

    OstinatoConfig cfg;
    cfg.enabled         = true;
    cfg.hysteresis      = 1.75f;
    cfg.min_promote_crf = 3.0f;
    cfg.max_swaps       = 16;

    for (int32_t policy : { 0, 2 }) {
        LruHarness h(n_layer, n_expert, n_slots, policy);

        // Phase 1 (traceless): heat experts {0, 1, 2, 3} on layer 0 heavily; touch cold experts once.
        for (int t = 0; t < 20; ++t) {
            assert(h.step(0, { 0, 1, 2, 3 }, 1, 4));
        }
        assert(h.step(1, { 10, 11, 12, 13 }, 1, 4)); // single hit -> eff_crf == 1.0 < min_promote_crf

        const auto r1 = OstinatoPlanner::rebalance(cfg, h.lru, pin_budget, 21, row_vw);
        assert(r1.promoted == 4 && r1.swaps == 0 && r1.demoted == 0);
        assert(h.lru.n_pinned == 4);
        for (int32_t e = 0; e < 4; ++e) {
            const int32_t s = h.maps[0][(size_t) e];
            assert(s < n_slots && h.lru.is_pinned(s));
        }
        for (int32_t e = 10; e < 14; ++e) {
            const int32_t s = h.maps[1][(size_t) e];
            assert(s < n_slots && !h.lru.is_pinned(s));
        }
        verify_lru_invariants(h.lru);

        // Fill remaining 2 pin slots with layer 1 experts {4, 5}.
        for (int t = 0; t < 20; ++t) {
            assert(h.step(1, { 4, 5 }, 1, 2));
        }
        const auto r2 = OstinatoPlanner::rebalance(cfg, h.lru, pin_budget, 41, row_vw);
        assert(r2.promoted == 2 && h.lru.n_pinned == pin_budget);
        verify_lru_invariants(h.lru);

        // Phase 2 (hysteresis guard): moderately heat dynamic experts {20, 21} on layer 0,
        // NOT yet exceeding hysteresis * S_pin. Verify zero swaps.
        for (int t = 0; t < 5; ++t) {
            assert(h.step(0, { 20, 21 }, 1, 2));
        }
        const auto r_hold = OstinatoPlanner::rebalance(cfg, h.lru, pin_budget, 46, row_vw);
        assert(r_hold.swaps == 0 && r_hold.promoted == 0);
        verify_lru_invariants(h.lru);

        // Phase 3 (topic shift): advance layer 0 clock heavily using new experts {20, 21, 22, 23}
        // while old pinned experts {0, 1, 2, 3} cool down -> S_dyn > hysteresis * S_pin.
        const int32_t old_slot_0 = h.maps[0][0];
        const int32_t dyn_slot_20 = h.maps[0][20];
        for (int t = 0; t < 220; ++t) {
            assert(h.step(0, { 20, 21, 22, 23 }, 1, 4));
        }
        const auto r_swap = OstinatoPlanner::rebalance(cfg, h.lru, pin_budget, 266, row_vw);
        assert(r_swap.swaps == 4);
        assert(h.lru.n_pinned == pin_budget);
        // New hot experts must now be pinned in their exact slots (0 B copy!).
        for (int32_t e = 20; e < 24; ++e) {
            const int32_t s = h.maps[0][(size_t) e];
            assert(s < n_slots && h.lru.is_pinned(s));
        }
        assert(h.maps[0][20] == dyn_slot_20);
        // Old cooled experts must be demoted back to dynamic pool while staying resident!
        assert(h.maps[0][0] == old_slot_0 && !h.lru.is_pinned(old_slot_0));
        verify_lru_invariants(h.lru);
    }

    // S3-FIFO (policy=3) must cleanly skip online rebalance.
    {
        LruHarness h(n_layer, n_expert, n_slots, 3);
        assert(h.lru.warm_pin(0, 0, 1.0f) >= 0);
        assert(h.step(0, { 1, 2 }, 1, 2));
        const auto r = OstinatoPlanner::rebalance(cfg, h.lru, pin_budget, 100, row_vw);
        assert(!r.changed() && h.lru.n_pinned == 1);
        verify_lru_invariants(h.lru);
    }

    printf("test_online_rebalance_traceless_and_hysteresis: OK\n");
}

int main() {
    test_expert_set_mass_and_trace();
    test_knapsack_skew_and_visit_weight();
    test_dyn_floor_and_budget_clamping();
    test_pinned_slot_immunity_all_policies();
    test_invalidate_and_reset_slots();
    test_online_rebalance_traceless_and_hysteresis();
    printf("test-chonk-ostinato: all tests OK\n");
    return 0;
}
