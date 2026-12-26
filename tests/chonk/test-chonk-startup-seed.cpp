// CPU-only unit tests for Lossless Startup Expert-Pool Seeding (src/chonk/startup-seed.h).
// Verifies:
//   1. Default OFF (CHONK_STARTUP_SEED=0 / unset) is a strict no-op.
//   2. Bias ranking picks exact top-M experts by descending exp_probs_b with deterministic tie-breaking.
//   3. Trace JSON/binary parser reads --chonk-dump-reap-trace and {layer: [ids...]} formats,
//      ranking by call_count / saliency_sum and skipping out-of-range or unpinned/NVMe-only experts.
//   4. seed_frac budgeting respects per-layer slot counts, pool capacity, visit weights, and uniqueness.
//   5. Full moe_cache_lru consistency across ClassLRU, ClassLRU_mult, W-TinyLFU, S3-FIFO, and H-OPT Belady.

#include "chonk/moe-cache-lru.h"
#include "chonk/reap-trace.h"
#include "chonk/startup-seed.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace chonk;

static int n_checks = 0;
static int n_failed = 0;

#define CHECK(x) do { \
    ++n_checks; \
    if (!(x)) { \
        ++n_failed; \
        std::fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #x); \
    } \
} while (0)

namespace {

void set_env_var(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value && *value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct ScopedEnv {
    std::string name;
    std::string old_val;
    bool        had_old = false;

    ScopedEnv(const char * key, const char * val) : name(key) {
        const char * prev = std::getenv(key);
        if (prev != nullptr) {
            had_old = true;
            old_val = prev;
        }
        set_env_var(key, val);
    }
    ~ScopedEnv() {
        set_env_var(name.c_str(), had_old ? old_val.c_str() : "");
    }
};

std::string temp_file_path(const char * suffix) {
    const char * tmp = std::getenv("TEMP");
    if (!tmp || !*tmp) {
        tmp = std::getenv("TMP");
    }
    if (!tmp || !*tmp) {
        tmp = "/tmp";
    }
    std::string dir(tmp);
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') {
        dir.push_back('/');
    }
    return dir + "chonk_startup_seed_test_" + suffix;
}

// 1. Default OFF (CHONK_STARTUP_SEED unset or 0) must be a strict no-op.
void test_default_off_noop() {
    ScopedEnv e0("CHONK_STARTUP_SEED", "");
    ScopedEnv e1("CHONK_STARTUP_SEED_MODE", "");
    ScopedEnv e2("CHONK_STARTUP_SEED_FILE", "");
    ScopedEnv e3("CHONK_STARTUP_SEED_FRAC", "");

    const auto cfg_unset = StartupSeedConfig::from_env();
    CHECK(!cfg_unset.enabled);
    CHECK(cfg_unset.mode == StartupSeedMode::Auto);
    CHECK(std::fabs(cfg_unset.seed_frac - 0.85f) < 1e-6f);
    CHECK(!cfg_unset.invalid_mode);
    CHECK(!cfg_unset.invalid_frac);

    StartupSeedLayerInput li;
    li.row         = 0;
    li.n_expert    = 8;
    li.row_pinned  = true;
    li.exp_probs_b = { 0.1f, 0.9f, 0.2f, 0.8f, 0.3f, 0.7f, 0.4f, 0.6f };

    const auto plan_unset = StartupSeedPlanner::plan_group(cfg_unset, { li }, /*n_slots=*/ 8);
    CHECK(plan_unset.entries.empty());
    CHECK(plan_unset.target_slots == 0);
    CHECK(plan_unset.seeded_layers == 0);

    ScopedEnv e_zero("CHONK_STARTUP_SEED", "0");
    const auto cfg_zero = StartupSeedConfig::from_env();
    CHECK(!cfg_zero.enabled);
    const auto plan_zero = StartupSeedPlanner::plan_group(cfg_zero, { li }, /*n_slots=*/ 8);
    CHECK(plan_zero.entries.empty());
    CHECK(plan_zero.seeded_layers == 0);
}

// 2. Bias ranking picks exact top-M experts by descending exp_probs_b with deterministic tie-breaking.
void test_bias_ranking_and_tie_break() {
    StartupSeedConfig cfg;
    cfg.enabled   = true;
    cfg.mode      = StartupSeedMode::Bias;
    cfg.seed_frac = 1.0f;

    StartupSeedLayerInput li;
    li.row        = 3;
    li.n_expert   = 8;
    li.row_pinned = true;
    // Deliberate ties: experts 2 & 5 tie at +0.75; experts 0 & 4 tie at -0.10; expert 7 is NaN.
    li.exp_probs_b = {
        -0.10f, // e0
         0.95f, // e1 (#1)
         0.75f, // e2 (#2, beats e5 by lower id)
        -0.50f, // e3 (#7)
        -0.10f, // e4 (#6, loses to e0 by higher id)
         0.75f, // e5 (#3)
         0.20f, // e6 (#4)
         std::numeric_limits<float>::quiet_NaN(), // e7 (#8, non-finite last)
    };

    const auto plan = StartupSeedPlanner::plan_group(cfg, { li }, /*n_slots=*/ 5);
    CHECK(plan.entries.size() == 5);
    CHECK(plan.seeded_layers == 1);
    CHECK(plan.n_bias_layers == 1);
    CHECK(plan.entries[0].row == 3 && plan.entries[0].expert == 1);
    CHECK(plan.entries[1].row == 3 && plan.entries[1].expert == 2);
    CHECK(plan.entries[2].row == 3 && plan.entries[2].expert == 5);
    CHECK(plan.entries[3].row == 3 && plan.entries[3].expert == 6);
    CHECK(plan.entries[4].row == 3 && plan.entries[4].expert == 0);

    // Full 8 slots verify NaN sorts strictly last after finite negative values.
    const auto plan_all = StartupSeedPlanner::plan_group(cfg, { li }, /*n_slots=*/ 8);
    CHECK(plan_all.entries.size() == 8);
    CHECK(plan_all.entries[5].expert == 4);
    CHECK(plan_all.entries[6].expert == 3);
    CHECK(plan_all.entries[7].expert == 7);

    // Auto mode: layer 0 has bias, layer 1 lacks bias -> layer 0 uses bias, layer 1 falls back to stride.
    StartupSeedConfig cfg_auto;
    cfg_auto.enabled   = true;
    cfg_auto.mode      = StartupSeedMode::Auto;
    cfg_auto.seed_frac = 1.0f;

    StartupSeedLayerInput l0;
    l0.row         = 0;
    l0.n_expert    = 4;
    l0.row_pinned  = true;
    l0.exp_probs_b = { 0.1f, 0.9f, 0.5f, 0.2f }; // top: 1, 2, 3, 0

    StartupSeedLayerInput l1;
    l1.row        = 1;
    l1.n_expert   = 4;
    l1.row_pinned = true;
    // no exp_probs_b -> stride: 0, 1, 2, 3

    const auto plan_auto = StartupSeedPlanner::plan_group(cfg_auto, { l0, l1 }, /*n_slots=*/ 4);
    CHECK(plan_auto.entries.size() == 4);
    CHECK(plan_auto.n_bias_layers == 1);
    CHECK(plan_auto.n_stride_layers == 1);
    CHECK(StartupSeedPlanner::format_mode_label(cfg_auto.mode, 0, plan_auto.n_bias_layers, plan_auto.n_stride_layers) == "bias+stride");
    // Round-robin: (l0:1), (l1:0), (l0:2), (l1:1)
    CHECK(plan_auto.entries[0].row == 0 && plan_auto.entries[0].expert == 1);
    CHECK(plan_auto.entries[1].row == 1 && plan_auto.entries[1].expert == 0);
    CHECK(plan_auto.entries[2].row == 0 && plan_auto.entries[2].expert == 2);
    CHECK(plan_auto.entries[3].row == 1 && plan_auto.entries[3].expert == 1);
}

// 3. Trace JSON & binary parser: REAP trace format + simple {layer: [ids...]} + unpinned/NVMe skip.
void test_trace_reap_and_simple_json() {
    // 3a: Generate a real --chonk-dump-reap-trace file via ReapTracer and test JSON + binary loading.
    const std::string reap_json_path = temp_file_path("reap.json");
    const std::string reap_bin_path  = temp_file_path("reap.reap");
    {
        ReapTracer tracer;
        tracer.configure(reap_json_path, /*think_tok_id=*/ 99);
        // Layer 0 (6 experts):
        //   e4: called 5x, low saliency
        //   e2: called 3x, saliency 30.0 (beats e5 on saliency tie-break!)
        //   e5: called 3x, saliency 10.0
        //   e1: called 1x, saliency 50.0 (will be marked unpinned/NVMe-only in mask)
        //   e0: called 1x, saliency 5.0
        //   e3: called 0x
        const int32_t ids0[]   = { 4, 4, 4, 4, 4, 2, 2, 2, 5, 5, 5, 1, 0 };
        const float   gates0[] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
        const float   norms0[] = { 1, 1, 1, 1, 1, 10, 10, 10, 3, 3, 4, 50, 5 };
        tracer.record_layer_host(0, 6, 0, "blk.0.ffn_up_exps.weight", 13, 1, ids0, gates0, norms0, nullptr);

        // Layer 1 (6 experts): will be marked completely unpinned (NVMe-only layer).
        const int32_t ids1[]   = { 5, 5, 2 };
        const float   gates1[] = { 1, 1, 1 };
        const float   norms1[] = { 9, 9, 4 };
        tracer.record_layer_host(1, 6, 0, "blk.1.ffn_up_exps.weight", 3, 1, ids1, gates1, norms1, nullptr);

        CHECK(tracer.save_json(reap_json_path));
        CHECK(tracer.save_binary(reap_bin_path));
    }

    for (const std::string & path : { reap_json_path, reap_bin_path }) {
        StartupSeedTrace trace;
        CHECK(trace.load(path));
        CHECK(!trace.empty());

        StartupSeedConfig cfg;
        cfg.enabled   = true;
        cfg.mode      = StartupSeedMode::Trace;
        cfg.seed_frac = 1.0f;

        // Layer 0: e1 is unpinned (NVMe-only), rest pinned. Also pretend model has n_expert=6.
        StartupSeedLayerInput l0;
        l0.row           = 0;
        l0.n_expert      = 6;
        l0.tensor_name   = "blk.0.ffn_up_exps.weight";
        l0.row_pinned    = true;
        l0.expert_pinned = { 1, 0, 1, 1, 1, 1 }; // e1 unpinned!

        // Layer 1: entire layer unpinned (NVMe-only, e.g. GLM-5.4 tail layer).
        StartupSeedLayerInput l1;
        l1.row         = 1;
        l1.n_expert    = 6;
        l1.tensor_name = "blk.1.ffn_up_exps.weight";
        l1.row_pinned  = false;

        const auto plan = StartupSeedPlanner::plan_group(cfg, { l0, l1 }, /*n_slots=*/ 10, /*already_filled=*/ 0, &trace);
        CHECK(plan.skipped_unpinned_layers == 1);
        CHECK(plan.skipped_unpinned_experts == 1);
        CHECK(plan.seeded_layers == 1);
        CHECK(plan.n_trace_layers == 1);
        // Only 5 pinned experts exist in l0 (l1 skipped completely), so plan has exactly 5 entries (never overflows).
        CHECK(plan.entries.size() == 5);
        CHECK(plan.entries[0].row == 0 && plan.entries[0].expert == 4); // 5 calls
        CHECK(plan.entries[1].row == 0 && plan.entries[1].expert == 2); // 3 calls, sal=30
        CHECK(plan.entries[2].row == 0 && plan.entries[2].expert == 5); // 3 calls, sal=10
        CHECK(plan.entries[3].row == 0 && plan.entries[3].expert == 0); // 1 call (e1 skipped!)
        CHECK(plan.entries[4].row == 0 && plan.entries[4].expert == 3); // 0 calls
        for (const auto & ek : plan.entries) {
            CHECK(ek.row != 1);
            CHECK(ek.expert != 1);
        }
    }
    std::remove(reap_json_path.c_str());
    std::remove(reap_bin_path.c_str());

    // 3b: REAP JSON with call_count == 0 ranks purely by saliency_sum descending.
    {
        const std::string sal_json = R"({
            "format": "chonk.reap_trace",
            "version": 1,
            "layers": [
                {
                    "phys_layer": 2,
                    "n_expert": 4,
                    "call_count": [0, 0, 0, 0],
                    "saliency_sum": [1.5, 9.25, 4.0, 9.25]
                }
            ]
        })";
        StartupSeedTrace trace;
        CHECK(trace.parse_json(sal_json));

        StartupSeedConfig cfg;
        cfg.enabled   = true;
        cfg.mode      = StartupSeedMode::Trace;
        cfg.seed_frac = 1.0f;

        StartupSeedLayerInput l2;
        l2.row        = 2;
        l2.n_expert   = 4;
        l2.row_pinned = true;

        const auto plan = StartupSeedPlanner::plan_group(cfg, { l2 }, /*n_slots=*/ 4, 0, &trace);
        CHECK(plan.entries.size() == 4);
        CHECK(plan.entries[0].expert == 1); // 9.25, lower id than 3
        CHECK(plan.entries[1].expert == 3); // 9.25
        CHECK(plan.entries[2].expert == 2); // 4.0
        CHECK(plan.entries[3].expert == 0); // 1.5
    }

    // 3c: Simple {layer: [expert_ids...]} JSON mapping with out-of-range, negative, duplicate, and unpinned IDs.
    {
        const std::string simple_json = R"({
            "0": [99, -1, 3, 1, 3, 2, 0],
            "blk.1.ffn_up_exps.weight": [2, 2, 100, 0]
        })";
        StartupSeedTrace trace;
        CHECK(trace.parse_json(simple_json));

        StartupSeedConfig cfg;
        cfg.enabled   = true;
        cfg.mode      = StartupSeedMode::Trace;
        cfg.seed_frac = 1.0f;

        StartupSeedLayerInput l0;
        l0.row           = 0;
        l0.n_expert      = 4;
        l0.row_pinned    = true;
        l0.expert_pinned = { 1, 0, 1, 1 }; // e1 unpinned

        StartupSeedLayerInput l1;
        l1.row         = 1;
        l1.n_expert    = 4;
        l1.tensor_name = "blk.1.ffn_up_exps.weight";
        l1.row_pinned  = true;

        const auto plan = StartupSeedPlanner::plan_group(cfg, { l0, l1 }, /*n_slots=*/ 8, 0, &trace);
        // l0 valid pinned unique order: [3, 2, 0] (99, -1 OOB; 1 unpinned; dup 3 skipped)
        // l1 valid pinned unique order: [2, 0]    (dup 2 skipped; 100 OOB)
        CHECK(plan.entries.size() == 5);
        CHECK(plan.per_layer_count[0] == 3);
        CHECK(plan.per_layer_count[1] == 2);
        // Round-robin: (0,3), (1,2), (0,2), (1,0), (0,0)
        CHECK(plan.entries[0].row == 0 && plan.entries[0].expert == 3);
        CHECK(plan.entries[1].row == 1 && plan.entries[1].expert == 2);
        CHECK(plan.entries[2].row == 0 && plan.entries[2].expert == 2);
        CHECK(plan.entries[3].row == 1 && plan.entries[3].expert == 0);
        CHECK(plan.entries[4].row == 0 && plan.entries[4].expert == 0);
    }
}

// 4. seed_frac budgeting, capacity bounds, visit_weight, already_filled, and strict uniqueness.
void test_seed_frac_budgeting_and_uniqueness() {
    StartupSeedConfig cfg;
    cfg.enabled   = true;
    cfg.mode      = StartupSeedMode::Stride;
    cfg.seed_frac = 0.85f;

    // 4 layers, 32 experts each, pool has 100 slots -> floor(100 * 0.85) = 85 slots.
    std::vector<StartupSeedLayerInput> layers;
    for (int32_t il = 0; il < 4; ++il) {
        StartupSeedLayerInput li;
        li.row          = il;
        li.n_expert     = 32;
        li.visit_weight = (il == 1) ? 2 : 1; // looped layer 1 gets 2x weight
        li.row_pinned   = true;
        layers.push_back(li);
    }

    const auto plan = StartupSeedPlanner::plan_group(cfg, layers, /*n_slots=*/ 100, /*already_filled=*/ 0);
    CHECK(plan.target_slots == 85);
    CHECK((int32_t) plan.entries.size() == 85);
    CHECK(plan.seeded_layers == 4);
    CHECK(plan.per_layer_count[1] <= 32);
    CHECK(plan.per_layer_count[1] > plan.per_layer_count[0]); // 2x visit_weight layer gets more slots

    int32_t sum = 0;
    for (int32_t c : plan.per_layer_count) {
        CHECK(c >= 0 && c <= 32);
        sum += c;
    }
    CHECK(sum == 85);

    std::set<std::pair<int32_t, int32_t>> uniq;
    for (const auto & ek : plan.entries) {
        CHECK(ek.row >= 0 && ek.row < 4);
        CHECK(ek.expert >= 0 && ek.expert < 32);
        CHECK(uniq.insert({ ek.row, ek.expert }).second); // zero duplicates
    }

    // Respects already_filled: pool=100, already_filled=90 -> at most 10 free slots even if frac=0.85!
    const auto plan_partial = StartupSeedPlanner::plan_group(cfg, layers, /*n_slots=*/ 100, /*already_filled=*/ 90);
    CHECK(plan_partial.target_slots == 10);
    CHECK((int32_t) plan_partial.entries.size() == 10);

    // Pool larger than total available experts (4 * 8 = 32 < 100): never overflows total experts.
    for (auto & li : layers) {
        li.n_expert = 8;
    }
    cfg.seed_frac = 1.0f;
    const auto plan_capped = StartupSeedPlanner::plan_group(cfg, layers, /*n_slots=*/ 100, /*already_filled=*/ 0);
    CHECK((int32_t) plan_capped.entries.size() == 32);
    CHECK(plan_capped.per_layer_count[0] == 8);
    CHECK(plan_capped.per_layer_count[1] == 8);
    CHECK(plan_capped.per_layer_count[2] == 8);
    CHECK(plan_capped.per_layer_count[3] == 8);
}

// 5. Verify moe_cache_lru consistency across ALL 4 eviction policies + H-OPT Belady.
void test_lru_consistency_all_policies() {
    constexpr int32_t n_layer  = 2;
    constexpr int32_t n_expert = 16;
    constexpr int32_t n_slots  = 20; // 0.85 * 20 = 17 seeded, 3 headroom slots

    StartupSeedConfig cfg;
    cfg.enabled   = true;
    cfg.mode      = StartupSeedMode::Bias;
    cfg.seed_frac = 0.85f;

    std::vector<StartupSeedLayerInput> layers(n_layer);
    for (int32_t il = 0; il < n_layer; ++il) {
        layers[il].row        = il;
        layers[il].n_expert   = n_expert;
        layers[il].row_pinned = true;
        layers[il].exp_probs_b.resize(n_expert);
        for (int32_t e = 0; e < n_expert; ++e) {
            // Higher expert ID has higher bias -> top experts are 15, 14, 13, ...
            layers[il].exp_probs_b[e] = (float) e * 0.1f + (float) il * 0.01f;
        }
    }

    const auto plan = StartupSeedPlanner::plan_group(cfg, layers, n_slots);
    CHECK((int32_t) plan.entries.size() == 17);
    // Layer 0 gets 9 (experts 15..7), Layer 1 gets 8 (experts 15..8)
    CHECK(plan.per_layer_count[0] == 9);
    CHECK(plan.per_layer_count[1] == 8);

    for (int32_t policy = 0; policy <= 3; ++policy) {
        moe_cache_lru lru;
        lru.init(n_layer, n_expert, n_slots, policy, policy == 1 ? 4 : 0);
        std::vector<int32_t> slot_storage((size_t) n_layer * n_expert, lru.empty);
        for (int32_t il = 0; il < n_layer; ++il) {
            lru.slot_map[il] = slot_storage.data() + (size_t) il * n_expert;
        }

        // Warm in reverse priority order (lowest priority first, highest priority last -> MRU tail).
        for (auto it = plan.entries.rbegin(); it != plan.entries.rend(); ++it) {
            const int32_t s = lru.warm(it->row, it->expert);
            CHECK(s >= 0 && s < n_slots);
        }

        CHECK(lru.n_filled == 17);
        CHECK(lru.n_pinned == 0);
        // Empty headroom slots remain at head[0] for all policies!
        CHECK(lru.head[0] >= 0 && lru.key_of[lru.head[0]] < 0);
        if (policy == 2 || policy == 3) {
            CHECK(lru.head[3] == 0);  // Window / Small count = 0
            CHECK(lru.head[4] == 17); // Probation / Main count = 17
            CHECK(lru.head[5] == 0);  // Protected count = 0
        }

        // Token 1: hits on top seeded experts (15, 14) of layer 0 -> 100% hit, 0 fills, 0 evictions!
        std::vector<moe_cache_lru::fill> fills, cpu;
        size_t n_hit = 0, n_evict = 0;
        const int32_t tok1_hits[] = { 15, 14 };
        CHECK(lru.plan(0, tok1_hits, 2, 1, 2, 0, [](size_t) { return size_t(0); }, fills, cpu, n_hit, nullptr, &n_evict));
        CHECK(n_hit == 2);
        CHECK(fills.empty());
        CHECK(n_evict == 0);

        // Token 2: 3 cold misses (0, 1, 2) on layer 0 -> fill the 3 empty headroom slots with 0 evictions!
        const int32_t tok2_misses[] = { 0, 1, 2 };
        CHECK(lru.plan(0, tok2_misses, 3, 1, 3, 0, [](size_t) { return size_t(0); }, fills, cpu, n_hit, nullptr, &n_evict));
        CHECK(n_hit == 0);
        CHECK(fills.size() == 3);
        CHECK(n_evict == 0);
        CHECK(lru.n_filled == n_slots);

        // Token 3: 1 more cold miss (3) ->
        //   - ClassLRU / ClassLRU_mult / W-TinyLFU evict lowest-priority seeded expert (0, 7) first.
        //   - S3-FIFO (Small cap=2, Small has 3 one-hit misses 0,1,2) evicts one-hit miss (0, 0) from Small first,
        //     protecting seeded Main entries; the next miss when Small == s_cap then evicts (0, 7) from Main head!
        const int32_t tok3_miss[] = { 3 };
        CHECK(lru.plan(0, tok3_miss, 1, 1, 1, 0, [](size_t) { return size_t(0); }, fills, cpu, n_hit, nullptr, &n_evict));
        CHECK(n_evict == 1);
        CHECK(lru.slot_map[0][15] < n_slots); // hottest seeded expert survived
        CHECK(lru.slot_map[0][3] < n_slots);
        if (policy == 3) {
            CHECK(lru.slot_map[0][0] == lru.empty); // one-hit cold miss evicted from Small
            CHECK(lru.slot_map[0][7] < n_slots);    // seeded Main expert protected from 1-hit scan
            // One more miss (4): Small drops from 3->2 (evicts 1), then miss (5) evicts Main head (0, 7)!
            const int32_t tok4_miss[] = { 4 };
            CHECK(lru.plan(0, tok4_miss, 1, 1, 1, 0, [](size_t) { return size_t(0); }, fills, cpu, n_hit, nullptr, &n_evict));
            CHECK(n_evict == 1);
            CHECK(lru.slot_map[0][1] == lru.empty);
            // Force Small <= s_cap by hitting (2) so (2) promotes to Main, then miss (5) must evict Main head (0, 7).
            const int32_t tok5_hit[] = { 2 };
            CHECK(lru.plan(0, tok5_hit, 1, 1, 1, 0, [](size_t) { return size_t(0); }, fills, cpu, n_hit, nullptr, &n_evict));
            CHECK(n_hit == 1);
            const int32_t tok6_miss[] = { 5 };
            CHECK(lru.plan(0, tok6_miss, 1, 1, 1, 0, [](size_t) { return size_t(0); }, fills, cpu, n_hit, nullptr, &n_evict));
            CHECK(n_evict == 1);
            CHECK(lru.slot_map[0][7] == lru.empty); // lowest-priority seeded expert at Main head evicted
            CHECK(lru.slot_map[0][15] < n_slots);   // rank-0 hottest seeded expert still resident
        } else {
            CHECK(lru.slot_map[0][7] == lru.empty); // lowest-priority seeded expert evicted first
        }
    }

    // Also verify with H-OPT Belady active on top of ClassLRU.
    {
        moe_cache_lru lru;
        HoptBeladyHints hints;
        hints.init(n_layer, n_expert, true, 4);
        lru.init(n_layer, n_expert, n_slots, 0, 0);
        lru.hopt_hints = &hints;
        std::vector<int32_t> slot_storage((size_t) n_layer * n_expert, lru.empty);
        for (int32_t il = 0; il < n_layer; ++il) {
            lru.slot_map[il] = slot_storage.data() + (size_t) il * n_expert;
        }
        for (auto it = plan.entries.rbegin(); it != plan.entries.rend(); ++it) {
            CHECK(lru.warm(it->row, it->expert) >= 0);
        }
        std::vector<moe_cache_lru::fill> fills, cpu;
        size_t n_hit = 0, n_evict = 0;
        const int32_t cold_ids[] = { 0, 1, 2 };
        CHECK(lru.plan(0, cold_ids, 3, 1, 3, 0, [](size_t) { return size_t(0); }, fills, cpu, n_hit, nullptr, &n_evict));
        CHECK(n_evict == 0);
        CHECK(lru.n_filled == n_slots);
    }
}

// 6. Env var parsing edge cases.
void test_env_parsing() {
    {
        ScopedEnv e0("CHONK_STARTUP_SEED", "1");
        ScopedEnv e1("CHONK_STARTUP_SEED_MODE", "TRACE");
        ScopedEnv e2("CHONK_STARTUP_SEED_FILE", "/tmp/my_reap.json");
        ScopedEnv e3("CHONK_STARTUP_SEED_FRAC", "0.70");

        const auto cfg = StartupSeedConfig::from_env();
        CHECK(cfg.enabled);
        CHECK(cfg.mode == StartupSeedMode::Trace);
        CHECK(cfg.file_path == "/tmp/my_reap.json");
        CHECK(std::fabs(cfg.seed_frac - 0.70f) < 1e-6f);
        CHECK(!cfg.invalid_mode);
        CHECK(!cfg.invalid_frac);
    }
    {
        ScopedEnv e0("CHONK_STARTUP_SEED", "1");
        ScopedEnv e1("CHONK_STARTUP_SEED_MODE", "bogus");
        ScopedEnv e2("CHONK_STARTUP_SEED_FRAC", "1.5");

        const auto cfg = StartupSeedConfig::from_env();
        CHECK(cfg.enabled);
        CHECK(cfg.mode == StartupSeedMode::Auto);
        CHECK(cfg.invalid_mode);
        CHECK(std::fabs(cfg.seed_frac - 1.0f) < 1e-6f);
        CHECK(!cfg.invalid_frac);
    }
    {
        ScopedEnv e0("CHONK_STARTUP_SEED", "1");
        ScopedEnv e1("CHONK_STARTUP_SEED_FRAC", "-0.2");

        const auto cfg = StartupSeedConfig::from_env();
        CHECK(cfg.invalid_frac);
        CHECK(std::fabs(cfg.seed_frac - 0.85f) < 1e-6f);
    }
}

} // namespace

int main() {
    test_default_off_noop();
    test_bias_ranking_and_tie_break();
    test_trace_reap_and_simple_json();
    test_seed_frac_budgeting_and_uniqueness();
    test_lru_consistency_all_policies();
    test_env_parsing();

    if (n_failed > 0) {
        std::fprintf(stderr, "test-chonk-startup-seed: %d/%d checks FAILED\n", n_failed, n_checks);
        return 1;
    }
    std::printf("test-chonk-startup-seed: all %d checks PASSED\n", n_checks);
    return 0;
}
