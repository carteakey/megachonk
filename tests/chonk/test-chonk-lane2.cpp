// Self-contained C++17 CPU unit tests for v30-aeons Lane 2:
//   1. Multiplicity-aware Hybrid CPU+PCIe RAM-Expert Split (CHONK_HYBRID_MULT_SPLIT)
//   2. Looped-layer 1.5-2x HostTier / VRAM slot weighting (CHONK_LOOP_SLOT_WEIGHT)
//   3. MoE-CORE coding hot-set warm-seeding into HostTier / ExpertSet (CHONK_MOE_CORE_SET)
//   4. Lightweight REAP saliency (g_j * ||f_j||_2) & </think> tracer across looped pass 1 + pass 2
//      with JSON + binary serialization round-trip

#include "chonk/aeons-budget.h"
#include "chonk/expert-set.h"
#include "chonk/host-tier.h"
#include "chonk/hybrid-mult-split.h"
#include "chonk/moe-cache-lru.h"
#include "chonk/reap-trace.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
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

#define CHECK_NEAR(a, b, eps) do { \
    ++n_checks; \
    const double _a = double(a); \
    const double _b = double(b); \
    if (!(std::fabs(_a - _b) <= double(eps))) { \
        ++n_failed; \
        std::fprintf(stderr, "%s:%d: FAILED: |%.12g - %.12g| > %.12g (%s vs %s)\n", \
            __FILE__, __LINE__, _a, _b, double(eps), #a, #b); \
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
    return dir + std::string("chonk_lane2_test_") + suffix;
}

VisitSchedule make_loop_schedule(int32_t n_phys, int32_t loop_start, int32_t loop_end, int32_t loop_cycles) {
    VisitSchedule s;
    s.n_phys      = n_phys;
    s.loop_start  = loop_start;
    s.loop_end    = loop_end;
    s.loop_cycles = loop_cycles;
    const int32_t width = loop_end - loop_start;
    auto push = [&](int32_t phys, int32_t cycle) {
        const int32_t slot = cycle == 0 ? phys : n_phys + (cycle - 1) * width + (phys - loop_start);
        s.steps.push_back({ phys, slot, cycle, -1, true });
    };
    for (int32_t p = 0; p < loop_start; ++p) {
        push(p, 0);
    }
    for (int32_t c = 0; c < loop_cycles; ++c) {
        for (int32_t p = loop_start; p < loop_end; ++p) {
            push(p, c);
        }
    }
    for (int32_t p = loop_end; p < n_phys; ++p) {
        push(p, 0);
    }
    return s;
}

const ggml_tensor * fake_weight(size_t idx) {
    static const char anchor[2048] = {};
    return reinterpret_cast<const ggml_tensor *>(anchor + (idx % sizeof(anchor)));
}

void fill_pattern(uint8_t * dst, size_t n, uint32_t seed) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = uint8_t((seed * 131u + uint32_t(i) * 37u + 0x5Au) & 0xFFu);
    }
}

bool check_pattern(const uint8_t * ptr, size_t n, uint32_t seed) {
    for (size_t i = 0; i < n; ++i) {
        const uint8_t want = uint8_t((seed * 131u + uint32_t(i) * 37u + 0x5Au) & 0xFFu);
        if (ptr[i] != want) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Test 1: Multiplicity-aware Hybrid CPU+PCIe RAM-Expert Split
// ---------------------------------------------------------------------------
void test_hybrid_mult_split() {
    // 1a. Default env config is OFF (0), defaults min_gpu_mult=3, cpu_cap=8, min_tokens=2.
    {
        ScopedEnv e1("CHONK_HYBRID_MULT_SPLIT", "");
        ScopedEnv e2("CHONK_HYBRID_MIN_GPU_MULT", "");
        ScopedEnv e3("CHONK_HYBRID_CPU_CAP", "");
        ScopedEnv e4("CHONK_HYBRID_MIN_TOKENS", "");
        const HybridMultConfig cfg = HybridMultConfig::from_env();
        CHECK(!cfg.enabled);
        CHECK(cfg.min_gpu_mult == 3);
        CHECK(cfg.cpu_cap == 8);
        CHECK(cfg.min_tokens == 2);
        CHECK(cfg.max_cpu_rows() == 2);
    }
    // 1b. Explicit env overrides parse cleanly.
    {
        ScopedEnv e1("CHONK_HYBRID_MULT_SPLIT", "1");
        ScopedEnv e2("CHONK_HYBRID_MIN_GPU_MULT", "4");
        ScopedEnv e3("CHONK_HYBRID_CPU_CAP", "6");
        ScopedEnv e4("CHONK_HYBRID_MIN_TOKENS", "3");
        const HybridMultConfig cfg = HybridMultConfig::from_env();
        CHECK(cfg.enabled);
        CHECK(cfg.min_gpu_mult == 4);
        CHECK(cfg.cpu_cap == 6);
        CHECK(cfg.min_tokens == 3);
        CHECK(cfg.max_cpu_rows() == 3);
    }

    // 1c. W=8 verify batch (n_used=2, n_expert=32):
    //   expert 1: m=5 (>=3 -> GPU)
    //   expert 2: m=3 (>=3 -> GPU)
    //   expert 3: m=2 (<3 -> CPU candidate)
    //   expert 4: m=2 (<3 -> CPU candidate)
    //   expert 5: m=1 (<3 -> CPU candidate)
    //   expert 6: m=1 (<3 -> CPU candidate)
    //   expert 7: m=1 (<3 -> CPU candidate)
    //   expert 8: m=1 (<3 -> NVMe-only -> forced GPU!)
    const int32_t ids[16] = {
        1, 2, // tok 0
        1, 2, // tok 1
        1, 2, // tok 2
        1, 3, // tok 3
        1, 3, // tok 4
        4, 5, // tok 5
        4, 6, // tok 6
        7, 8, // tok 7
    };
    const std::vector<int32_t> misses = { 1, 2, 3, 4, 5, 6, 7, 8 };

    // Single-token batch bypasses split even when enabled.
    {
        HybridMultConfig cfg;
        cfg.enabled      = true;
        cfg.min_gpu_mult = 3;
        cfg.cpu_cap      = 8;
        cfg.min_tokens   = 2;
        const int32_t ids1[2] = { 5, 6 };
        const HybridMultResult r = hybrid_mult_split(cfg, ids1, 1, 2, 32, { 5, 6 });
        CHECK(!r.engaged);
        CHECK(r.cpu_experts.empty());
        CHECK(r.gpu_experts.size() == 2);
        CHECK(r.cpu_routed == 0 && r.gpu_routed == 0);
    }

    // W=8 with cpu_cap=4 and expert 8 non-RAM-resident:
    //   m=1 RAM candidates: {5, 6, 7} (3 experts)
    //   m=2 RAM candidates: {3, 4} (2 experts; sorted ascending m then expert id -> 3 taken, 4 overflows to GPU!)
    //   m>=3 GPU: {1, 2}
    //   NVMe-only GPU: {8}
    {
        HybridMultConfig cfg;
        cfg.enabled      = true;
        cfg.min_gpu_mult = 3;
        cfg.cpu_cap      = 4;
        cfg.min_tokens   = 2;
        auto is_ram = [](int32_t e) { return e != 8; };
        const HybridMultResult r = hybrid_mult_split(cfg, ids, 8, 2, 32, misses, 64, is_ram);
        CHECK(r.engaged);
        CHECK(r.cpu_routed == 4);
        CHECK(r.gpu_routed == 4);
        CHECK(r.cpu_experts == std::vector<int32_t>({ 5, 6, 7, 3 }));
        // GPU gets {1, 2, 8, 4}
        CHECK(r.gpu_experts.size() == 4);
        CHECK(std::find(r.gpu_experts.begin(), r.gpu_experts.end(), 1) != r.gpu_experts.end());
        CHECK(std::find(r.gpu_experts.begin(), r.gpu_experts.end(), 2) != r.gpu_experts.end());
        CHECK(std::find(r.gpu_experts.begin(), r.gpu_experts.end(), 8) != r.gpu_experts.end());
        CHECK(std::find(r.gpu_experts.begin(), r.gpu_experts.end(), 4) != r.gpu_experts.end());
    }

    // 1d. Integration with moe_cache_lru::plan() + AeonsAccounting counters.
    {
        moe_cache_lru lru;
        lru.init(/*n_layer=*/ 1, /*n_expert=*/ 32, /*n_slots=*/ 12, /*policy=*/ 0, /*mcap=*/ 0);
        std::vector<int32_t> smap(32, lru.empty);
        lru.slot_map[0] = smap.data();

        // Pre-fill all 12 slots with experts 20..31 so cache is full (n_filled == n_slots).
        for (int32_t e = 20; e < 32; ++e) {
            CHECK(lru.warm(0, e) >= 0);
        }
        CHECK(lru.n_filled == lru.n_slots);

        AeonsAccounting acct;
        moe_cache_lru::cold_opts copt;
        copt.hybrid_mult         = true;
        copt.hybrid_min_gpu_mult = 3;
        copt.hybrid_cpu_cap      = 4;
        copt.hybrid_min_tokens   = 2;
        copt.hybrid_cpu_routed   = &acct.hybrid_cpu_routed;
        copt.hybrid_gpu_routed   = &acct.hybrid_gpu_routed;

        std::vector<moe_cache_lru::fill> fills, cpu;
        size_t n_hit = 0;
        const bool ok = lru.plan(0, ids, 16, 8, 2, /*n_zero=*/ 4,
            [](size_t) -> size_t { return 0; }, fills, cpu, n_hit, nullptr, nullptr, copt);
        CHECK(ok);
        CHECK(n_hit == 0);
        CHECK(cpu.size() == 4);
        CHECK(fills.size() == 4);
        CHECK(acct.hybrid_cpu_routed == 4);
        CHECK(acct.hybrid_gpu_routed == 4);
        // Verify m>=3 experts (1 and 2) were routed to GPU fills, never CPU!
        for (const auto & f : cpu) {
            CHECK(f.expert != 1 && f.expert != 2);
        }
        bool saw_e1 = false, saw_e2 = false;
        for (const auto & f : fills) {
            if (f.expert == 1) { saw_e1 = true; }
            if (f.expert == 2) { saw_e2 = true; }
        }
        CHECK(saw_e1 && saw_e2);
    }
}

// ---------------------------------------------------------------------------
// Test 2: Looped-Layer 1.5-2x HostTier & VRAM Slot Weighting
// ---------------------------------------------------------------------------
void test_loop_slot_weighting() {
    // 2a. Env config defaults to 1.0 (off) and parses 1.75 cleanly.
    {
        ScopedEnv e1("CHONK_LOOP_SLOT_WEIGHT", "");
        const HostTierConfig cfg = HostTierConfig::from_env();
        CHECK_NEAR(cfg.loop_slot_weight, 1.0f, 1e-6);
    }
    {
        ScopedEnv e1("CHONK_LOOP_SLOT_WEIGHT", "1.75");
        const HostTierConfig cfg = HostTierConfig::from_env();
        CHECK_NEAR(cfg.loop_slot_weight, 1.75f, 1e-6);
    }

    // 2b. Simulate GLM-5.4-like layout: 10 prelude (0..9), 10 looped middle (10..19, 2 cycles), 10 coda (20..29).
    //     Equal number of looped (10) vs non-looped (20) layers -> per-layer retention ratio!
    //     Use HostTier under BOTH S3-FIFO and ClassLRU with weight=1.0 vs weight=1.75.
    const int32_t n_phys = 30;
    const int32_t loop_s = 10;
    const int32_t loop_e = 20;
    const VisitSchedule sched = make_loop_schedule(n_phys, loop_s, loop_e, 2);

    const size_t stride = 4096;
    std::vector<HostTier::RowDesc> rows;
    rows.reserve(size_t(n_phys));
    for (int32_t pil = 0; pil < n_phys; ++pil) {
        HostTier::RowDesc rd;
        rd.phys_layer            = pil;
        rd.unpinned_expert_bytes = stride;
        rd.max_tensor_stride     = stride;
        rd.n_unpinned_tensors    = 1;
        rd.tensor_strides        = { stride };
        rd.weights               = { fake_weight(size_t(pil)) };
        rows.push_back(rd);
    }

    auto run_sim = [&](HostTierPolicy pol, float weight, double & per_layer_ratio_out) {
        // 300 slots total across 30 layers (~10 slots/layer average).
        // Budget = 300 * 4096 bytes > 1.5 * one_token_miss_bytes (30 * 3 * 4096 = 368 KiB) -> admits all layers!
        const size_t budget = 300u * stride;
        HostTier::Options opts;
        opts.policy           = pol;
        opts.loop_slot_weight = weight;
        opts.chunk_bytes      = 64u * stride;
        HostTier ht(sched, rows, /*n_expert_used=*/ 4, budget, nullptr, opts);
        CHECK(ht.active());
        CHECK(!ht.stats().looped_only);
        CHECK_NEAR(ht.stats().loop_slot_weight, weight, 1e-6);

        // Stream 40 synthetic tokens through all 30 physical layers (identical access distribution per physical layer
        // so any retention difference comes purely from loop_slot_weight!).
        std::mt19937 rng(20261224u);
        uint64_t epoch = 1;
        for (int tok = 0; tok < 40; ++tok) {
            for (int32_t pil = 0; pil < n_phys; ++pil) {
                ht.begin_layer(++epoch);
                const ggml_tensor * w = fake_weight(size_t(pil));
                // 2 hot experts (from [0..7]) + 2 cold experts (from [8..63]) per layer per token
                for (int k = 0; k < 4; ++k) {
                    const int32_t e = (k < 2) ? int32_t(rng() % 8u) : int32_t(8u + (rng() % 56u));
                    if (ht.lookup(w, e, 0) == nullptr) {
                        uint8_t * dst = nullptr;
                        const int32_t h = ht.stage(w, e, stride, dst, pil);
                        if (h >= 0 && dst != nullptr) {
                            dst[0] = uint8_t(e);
                            ht.complete(h, true);
                        }
                    }
                }
            }
        }
        const double looped_per_layer    = double(ht.count_valid_looped()) / double(loop_e - loop_s);
        const double nonlooped_per_layer = double(ht.count_valid_nonlooped()) / double(n_phys - (loop_e - loop_s));
        CHECK(nonlooped_per_layer > 0.0);
        per_layer_ratio_out = looped_per_layer / nonlooped_per_layer;
    };

    double s3_base = 0.0, s3_weighted = 0.0;
    run_sim(HostTierPolicy::S3Fifo, 1.0f,  s3_base);
    run_sim(HostTierPolicy::S3Fifo, 1.75f, s3_weighted);
    CHECK(s3_base > 0.75 && s3_base < 1.25);
    CHECK(s3_weighted >= 1.50);
    CHECK(s3_weighted > s3_base * 1.45);

    double clru_base = 0.0, clru_weighted = 0.0;
    run_sim(HostTierPolicy::ClassLru, 1.0f,  clru_base);
    run_sim(HostTierPolicy::ClassLru, 1.75f, clru_weighted);
    CHECK(clru_base > 0.75 && clru_base < 1.25);
    CHECK(clru_weighted >= 1.45);
    CHECK(clru_weighted > clru_base * 1.40);

    // 2c. VRAM moe_cache_lru ClassLRU looped-layer retention weighting.
    {
        auto run_vram_sim = [&](float weight) -> double {
            moe_cache_lru lru;
            lru.init(/*n_layer=*/ 10, /*n_expert=*/ 32, /*n_slots=*/ 80, /*policy=*/ 0, /*mcap=*/ 0);
            lru.loop_slot_weight = weight;
            for (int32_t il = 3; il < 7; ++il) {
                lru.is_looped_layer[size_t(il)] = 1; // 4 looped layers vs 6 non-looped layers
            }
            std::vector<std::vector<int32_t>> smaps(10, std::vector<int32_t>(32, lru.empty));
            for (int32_t il = 0; il < 10; ++il) {
                lru.slot_map[size_t(il)] = smaps[size_t(il)].data();
            }
            std::mt19937 rng(424242u);
            std::vector<moe_cache_lru::fill> fills, cpu;
            size_t n_hit = 0;
            for (int tok = 0; tok < 50; ++tok) {
                for (int32_t il = 0; il < 10; ++il) {
                    int32_t sel[4];
                    sel[0] = int32_t(rng() % 6u);
                    sel[1] = int32_t(rng() % 6u);
                    sel[2] = int32_t(6u + (rng() % 26u));
                    sel[3] = int32_t(6u + (rng() % 26u));
                    CHECK(lru.plan(il, sel, 4, 1, 4, 0, [](size_t) -> size_t { return 0; }, fills, cpu, n_hit));
                }
            }
            size_t looped_slots = 0, nonloop_slots = 0;
            for (int32_t s = 0; s < lru.n_slots; ++s) {
                if (lru.key_of[size_t(s)] < 0) { continue; }
                const int32_t il = lru.key_layer(lru.key_of[size_t(s)]);
                if (lru.is_looped_layer[size_t(il)]) { ++looped_slots; } else { ++nonloop_slots; }
            }
            return (double(looped_slots) / 4.0) / (double(nonloop_slots) / 6.0);
        };
        const double v_base     = run_vram_sim(1.0f);
        const double v_weighted = run_vram_sim(1.75f);
        CHECK(v_base > 0.70 && v_base < 1.30);
        CHECK(v_weighted >= 1.40);
        CHECK(v_weighted > v_base * 1.35);
    }
}

// ---------------------------------------------------------------------------
// Test 3: MoE-CORE Coding Hot-Set Warm-Seeding (CHONK_MOE_CORE_SET)
// ---------------------------------------------------------------------------
void test_moe_core_warm_seed() {
    const std::string core_path = temp_file_path("moe_core.txt");
    {
        std::ofstream out(core_path, std::ios::binary | std::ios::trunc);
        CHECK(bool(out));
        // Compact partial coding hot-set (only top-4 hot experts per row out of 16)
        out << "# MoE-CORE coding hot set\n";
        out << "blk.0.ffn_up_exps.weight 9=500 3=300 12=200 1=100\n";
        out << "blk.1.ffn_up_exps.weight 14=900 2=700 7=400 0=50\n";
    }

    {
        ScopedEnv e1("CHONK_MOE_CORE_SET", core_path.c_str());
        const HostTierConfig cfg = HostTierConfig::from_env();
        CHECK(cfg.core_set_path == core_path);
    }

    auto core_set = ExpertSet::load_core_set(core_path, /*n_expert_hint=*/ 16);
    CHECK(core_set.has_value());
    CHECK(core_set->n_expert == 16);
    CHECK(core_set->order_of("blk.0.ffn_up_exps.weight")[0] == 9);
    CHECK(core_set->order_of("blk.0.ffn_up_exps.weight")[1] == 3);
    CHECK(core_set->order_of("blk.1.ffn_up_exps.weight")[0] == 14);
    CHECK(core_set->order_of("blk.1.ffn_up_exps.weight")[1] == 2);

    // Looped row 1 (visit_weight=2) comes ahead of non-looped row 0 (visit_weight=1) in warm_order.
    const VisitSchedule sched = make_loop_schedule(2, 1, 2, 2);
    std::vector<ExpertSet::Row> erows = {
        { 0, "blk.0.ffn_up_exps.weight", sched.visit_weight(0) },
        { 1, "blk.1.ffn_up_exps.weight", sched.visit_weight(1) },
    };
    const auto warm_keys = core_set->warm_order(erows, 6);
    CHECK(warm_keys.size() == 6);
    CHECK(warm_keys[0].row == 1 && warm_keys[0].expert == 14);
    CHECK(warm_keys[1].row == 0 && warm_keys[1].expert == 9);
    CHECK(warm_keys[2].row == 1 && warm_keys[2].expert == 2);

    // Warm-seed into HostTier and verify 100% immediate byte-exact hits + survival against cold traffic.
    const size_t stride = 2048;
    std::vector<HostTier::RowDesc> hrows;
    for (int32_t pil = 0; pil < 2; ++pil) {
        HostTier::RowDesc rd;
        rd.phys_layer            = pil;
        rd.unpinned_expert_bytes = stride;
        rd.max_tensor_stride     = stride;
        rd.n_unpinned_tensors    = 1;
        rd.tensor_strides        = { stride };
        rd.weights               = { fake_weight(size_t(100 + pil)) };
        hrows.push_back(rd);
    }
    HostTier::Options opts;
    opts.policy      = HostTierPolicy::S3Fifo;
    opts.chunk_bytes = 32u * stride;
    HostTier ht(sched, hrows, /*n_expert_used=*/ 2, 16u * stride, nullptr, opts);
    CHECK(ht.active());

    std::vector<HostTier::SeedItem> items;
    for (const auto & ek : warm_keys) {
        items.push_back({ fake_weight(size_t(100 + ek.row)), ek.row, ek.expert, stride });
    }
    const size_t n_seeded = ht.warm_seed(items, [](const HostTier::SeedItem & it, uint8_t * dst, size_t sz) {
        fill_pattern(dst, sz, uint32_t(it.phys_layer * 100 + it.expert));
        return true;
    });
    CHECK(n_seeded == 6);
    CHECK(ht.stats().warm_seeded == 6);
    CHECK(ht.stats().n_valid == 6);

    // Immediate lookup hits with byte-exact parity!
    for (const auto & ek : warm_keys) {
        size_t sz_out = 0;
        const uint8_t * ptr = ht.lookup(fake_weight(size_t(100 + ek.row)), ek.expert, 0, &sz_out);
        CHECK(ptr != nullptr);
        CHECK(sz_out == stride);
        if (ptr != nullptr) {
            CHECK(check_pattern(ptr, stride, uint32_t(ek.row * 100 + ek.expert)));
        }
    }

    // Stream 12 cold one-hit misses in new epochs: warm-seeded coding hot experts in MAIN survive!
    uint64_t ep = ht.current_epoch();
    for (int32_t e = 4; e < 16; ++e) {
        if (e == 9 || e == 12) { continue; }
        ht.begin_layer(++ep);
        uint8_t * dst = nullptr;
        const int32_t h = ht.stage(fake_weight(100), e, stride, dst, 0);
        CHECK(h >= 0 && dst != nullptr);
        if (h >= 0) {
            fill_pattern(dst, stride, uint32_t(e));
            ht.complete(h, true);
        }
    }
    // Top warm-seeded expert (row 1, expert 14) must still be resident!
    CHECK(ht.lookup(fake_weight(101), 14, 1) != nullptr);

    std::remove(core_path.c_str());
}

// ---------------------------------------------------------------------------
// Test 4: REAP Saliency & </think> Tracer (looped pass 1 + pass 2 + round-trip)
// ---------------------------------------------------------------------------
void test_reap_trace() {
    // 4a. Default OFF = zero overhead.
    {
        ScopedEnv e1("CHONK_REAP_TRACE_PATH", "");
        ReapTracer::global().init_from_env();
        CHECK(!reap_trace_enabled());
    }

    const std::string json_path = temp_file_path("reap_trace.json");
    const std::string bin_path  = temp_file_path("reap_trace.reap");
    const int32_t kThinkEndId   = 154820; // GLM-5.4 </think>

    // 4b. Accumulate across BOTH passes (cycle 0 and cycle 1) of GLM-5.4 looped layer 26
    //     and non-looped layer 5, including </think> tokens!
    ReapTracer tr;
    tr.configure(json_path, kThinkEndId);
    CHECK(tr.enabled());
    CHECK(tr.get_think_token_id() == kThinkEndId);

    // Batch of 3 tokens: tok 0 = normal (100), tok 1 = </think> (154820), tok 2 = normal (200)
    const int32_t tokens[3] = { 100, kThinkEndId, 200 };
    tr.note_tokens(tokens, 3);

    // Looped layer pil=26, Pass 1 (cycle=0), n_expert=8, n_used=2:
    //   tok 0 (normal):  e=1 (g=0.6, norm=2.0 -> sal=1.2), e=3 (g=0.4, norm=3.0 -> sal=1.2)
    //   tok 1 (</think>): e=1 (g=0.7, norm=4.0 -> sal=2.8), e=5 (g=0.3, norm=5.0 -> sal=1.5)
    //   tok 2 (normal):  e=3 (g=0.8, norm=1.5 -> sal=1.2), e=5 (g=0.2, norm=2.5 -> sal=0.5)
    const int32_t ids_p1[6]   = { 1, 3,  1, 5,  3, 5 };
    const float   gates_p1[6] = { 0.6f, 0.4f,  0.7f, 0.3f,  0.8f, 0.2f };
    const float   norms_p1[6] = { 2.0f, 3.0f,  4.0f, 5.0f,  1.5f, 2.5f };
    tr.record_layer_host(26, 8, /*cycle=*/ 0, "blk.26.ffn_up_exps.weight", 3, 2, ids_p1, gates_p1, norms_p1, tokens);

    // Looped layer pil=26, Pass 2 (cycle=1), n_expert=8, n_used=2:
    //   tok 0 (normal):  e=1 (g=0.5, norm=6.0 -> sal=3.0), e=7 (g=0.5, norm=2.0 -> sal=1.0)
    //   tok 1 (</think>): e=5 (g=0.9, norm=3.0 -> sal=2.7), e=7 (g=0.1, norm=4.0 -> sal=0.4)
    //   tok 2 (normal):  e=1 (g=0.4, norm=2.5 -> sal=1.0), e=3 (g=0.6, norm=5.0 -> sal=3.0)
    const int32_t ids_p2[6]   = { 1, 7,  5, 7,  1, 3 };
    const float   gates_p2[6] = { 0.5f, 0.5f,  0.9f, 0.1f,  0.4f, 0.6f };
    const float   norms_p2[6] = { 6.0f, 2.0f,  3.0f, 4.0f,  2.5f, 5.0f };
    tr.record_layer_host(26, 8, /*cycle=*/ 1, "blk.26.ffn_up_exps.weight", 3, 2, ids_p2, gates_p2, norms_p2, tokens);

    // Non-looped layer pil=5, Pass 1 only (cycle=0):
    const int32_t ids_l5[6]   = { 0, 2,  2, 4,  0, 4 };
    const float   gates_l5[6] = { 0.5f, 0.5f,  0.6f, 0.4f,  0.3f, 0.7f };
    const float   norms_l5[6] = { 2.0f, 2.0f,  3.0f, 1.0f,  4.0f, 2.0f };
    tr.record_layer_host(5, 8, /*cycle=*/ 0, "blk.5.ffn_up_exps.weight", 3, 2, ids_l5, gates_l5, norms_l5, tokens);

    auto verify_tracer = [&](const ReapTracer & t) {
        CHECK(t.get_think_token_id() == kThinkEndId);
        CHECK(t.get_total_tokens() == 3);
        CHECK(t.get_think_end_tokens() == 1);
        CHECK(t.num_layers() == 2);

        const ReapLayerStats * l26 = t.find_layer(26);
        CHECK(l26 != nullptr);
        if (l26 != nullptr) {
            CHECK(l26->n_expert == 8);
            CHECK(l26->passes_mask == 0x3u); // BOTH pass 1 (bit 0) AND pass 2 (bit 1)!
            CHECK(l26->tensor_name == "blk.26.ffn_up_exps.weight");
            // Expert 1: P1(tok0, tok1) + P2(tok0, tok2) -> calls=4, gate=0.6+0.7+0.5+0.4=2.2, sal=1.2+2.8+3.0+1.0=8.0, think=1
            CHECK(l26->call_count[1] == 4);
            CHECK_NEAR(l26->gate_sum[1],     2.2, 1e-5);
            CHECK_NEAR(l26->saliency_sum[1], 8.0, 1e-5);
            CHECK(l26->think_end_count[1] == 1);
            // Expert 3: P1(tok0, tok2) + P2(tok2) -> calls=3, gate=0.4+0.8+0.6=1.8, sal=1.2+1.2+3.0=5.4, think=0
            CHECK(l26->call_count[3] == 3);
            CHECK_NEAR(l26->gate_sum[3],     1.8, 1e-5);
            CHECK_NEAR(l26->saliency_sum[3], 5.4, 1e-5);
            CHECK(l26->think_end_count[3] == 0);
            // Expert 5: P1(tok1, tok2) + P2(tok1) -> calls=3, gate=0.3+0.2+0.9=1.4, sal=1.5+0.5+2.7=4.7, think=2 (both passes!)
            CHECK(l26->call_count[5] == 3);
            CHECK_NEAR(l26->gate_sum[5],     1.4, 1e-5);
            CHECK_NEAR(l26->saliency_sum[5], 4.7, 1e-5);
            CHECK(l26->think_end_count[5] == 2);
            // Expert 7: P2(tok0, tok1) -> calls=2, gate=0.5+0.1=0.6, sal=1.0+0.4=1.4, think=1
            CHECK(l26->call_count[7] == 2);
            CHECK_NEAR(l26->gate_sum[7],     0.6, 1e-5);
            CHECK_NEAR(l26->saliency_sum[7], 1.4, 1e-5);
            CHECK(l26->think_end_count[7] == 1);
            // Unused expert 0: all zeros
            CHECK(l26->call_count[0] == 0 && l26->think_end_count[0] == 0);
        }

        const ReapLayerStats * l5 = t.find_layer(5);
        CHECK(l5 != nullptr);
        if (l5 != nullptr) {
            CHECK(l5->passes_mask == 0x1u); // pass 1 only
            CHECK(l5->call_count[2] == 2);
            CHECK(l5->think_end_count[2] == 1);
            CHECK(l5->think_end_count[4] == 1);
            CHECK_NEAR(l5->saliency_sum[2], 2.8, 1e-5); // 0.5*2.0 + 0.6*3.0 = 2.8
        }
    };

    verify_tracer(tr);

    // 4c. JSON flush + auto load round-trip.
    CHECK(tr.flush());
    ReapTracer loaded_json;
    CHECK(loaded_json.load(json_path));
    verify_tracer(loaded_json);

    // 4d. Binary save + auto load round-trip.
    CHECK(tr.save(bin_path));
    ReapTracer loaded_bin;
    CHECK(loaded_bin.load(bin_path));
    verify_tracer(loaded_bin);

    // 4e. Verify compact size (<50 MB) at full GLM-5.4 scale (78 physical layers x 256 experts).
    {
        const std::string scale_json = temp_file_path("reap_scale78.json");
        const std::string scale_bin  = temp_file_path("reap_scale78.reap");
        ReapTracer big;
        big.configure(scale_json, kThinkEndId);
        std::vector<int32_t> eids(8);
        std::vector<float>   eg(8, 0.125f);
        std::vector<float>   en(8, 1.5f);
        for (int i = 0; i < 8; ++i) { eids[size_t(i)] = i * 17; }
        for (int32_t pil = 0; pil < 78; ++pil) {
            big.record_layer_host(pil, 256, 0, "blk." + std::to_string(pil) + ".ffn_up_exps.weight",
                1, 8, eids.data(), eg.data(), en.data(), tokens);
        }
        CHECK(big.save_json(scale_json));
        CHECK(big.save_binary(scale_bin));
        auto file_size = [](const std::string & p) -> size_t {
            std::ifstream f(p, std::ios::binary | std::ios::ate);
            return f ? size_t(f.tellg()) : 0;
        };
        const size_t sz_json = file_size(scale_json);
        const size_t sz_bin  = file_size(scale_bin);
        CHECK(sz_json > 0 && sz_json < 50ull * 1024ull * 1024ull);
        CHECK(sz_bin  > 0 && sz_bin  < 50ull * 1024ull * 1024ull);
        std::remove(scale_json.c_str());
        std::remove(scale_bin.c_str());
    }

    std::remove(json_path.c_str());
    std::remove(bin_path.c_str());
}

} // namespace

int main() {
    test_hybrid_mult_split();
    test_loop_slot_weighting();
    test_moe_core_warm_seed();
    test_reap_trace();

    std::printf("test-chonk-lane2: %d/%d checks passed\n", n_checks - n_failed, n_checks);
    return n_failed == 0 ? 0 : 1;
}
