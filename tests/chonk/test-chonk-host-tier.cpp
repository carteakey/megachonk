// Self-contained C++17 CPU unit tests for chonk::HostTier (Wave C1).
// Covers: env config parsing, 2-size-class chunked allocation, S3-FIFO + ghost ring + ClassLRU eviction,
// phase-aware scan-resistance gate, epoch-guarded async H2D safety, byte-exact parity, invalidation,
// and AeonsBudget clamping (>= 4 GiB OS margin floor + static pin handoff).

#include "chonk/aeons-budget.h"
#include "chonk/host-copy-plan.h"
#include "chonk/host-tier.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

VisitSchedule make_schedule(int32_t n_phys, int32_t loop_start, int32_t loop_end, int32_t loop_cycles) {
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
    if (loop_cycles <= 1 || width <= 0) {
        s.loop_start  = 0;
        s.loop_end    = 0;
        s.loop_cycles = 1;
        for (int32_t p = 0; p < n_phys; ++p) {
            push(p, 0);
        }
        return s;
    }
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

const ggml_tensor * fake_weight(uintptr_t tag) {
    static const char anchor[512] = {};
    return reinterpret_cast<const ggml_tensor *>(anchor + (tag % sizeof(anchor)));
}

void fill_pattern(uint8_t * dst, size_t n, uint32_t seed) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = uint8_t((seed * 131u + uint32_t(i) * 29u + 0xA5u) & 0xFFu);
    }
}

bool check_pattern(const uint8_t * ptr, size_t n, uint32_t seed) {
    for (size_t i = 0; i < n; ++i) {
        const uint8_t expect = uint8_t((seed * 131u + uint32_t(i) * 29u + 0xA5u) & 0xFFu);
        if (ptr[i] != expect) {
            return false;
        }
    }
    return true;
}

bool insert_entry(HostTier & ht, const ggml_tensor * w, int32_t e, size_t sz, uint32_t seed) {
    uint8_t * dst = nullptr;
    const int32_t h = ht.stage(w, e, sz, dst);
    if (h < 0 || dst == nullptr) {
        return false;
    }
    CHECK((reinterpret_cast<uintptr_t>(dst) & 63u) == 0);
    fill_pattern(dst, sz, seed);
    ht.complete(h, true);
    return true;
}

void test_env_config() {
    {
        ScopedEnv e1("CHONK_HOST_TIER_MIB", "");
        ScopedEnv e2("CHONK_HOST_TIER_POLICY", "");
        ScopedEnv e3("CHONK_HOST_TIER_PINNED", "");
        ScopedEnv e4("CHONK_HOST_TIER_STATIC_PIN", "");
        const HostTierConfig cfg = HostTierConfig::from_env();
        CHECK(cfg.budget_mib == 0);
        CHECK(cfg.policy == HostTierPolicy::S3Fifo);
        CHECK(cfg.pinned == true);
        CHECK(cfg.static_pin == -1);
    }
    {
        ScopedEnv e1("CHONK_HOST_TIER_MIB", "24576");
        ScopedEnv e2("CHONK_HOST_TIER_POLICY", "class_lru");
        ScopedEnv e3("CHONK_HOST_TIER_PINNED", "0");
        ScopedEnv e4("CHONK_HOST_TIER_STATIC_PIN", "1");
        const HostTierConfig cfg = HostTierConfig::from_env();
        CHECK(cfg.budget_mib == 24576);
        CHECK(cfg.policy == HostTierPolicy::ClassLru);
        CHECK(cfg.pinned == false);
        CHECK(cfg.static_pin == 1);
    }
    {
        ScopedEnv e1("CHONK_HOST_TIER_MIB", "auto");
        ScopedEnv e2("CHONK_HOST_TIER_POLICY", "lru");
        ScopedEnv e3("CHONK_HOST_TIER_STATIC_PIN", "0");
        const HostTierConfig cfg = HostTierConfig::from_env();
        CHECK(cfg.budget_mib == -1);
        CHECK(cfg.policy == HostTierPolicy::Lru);
        CHECK(cfg.static_pin == 0);
    }
    {
        ScopedEnv e1("CHONK_HOST_TIER_MIB", "bogus");
        const HostTierConfig cfg = HostTierConfig::from_env();
        CHECK(cfg.budget_mib == 0);
    }
}

void test_two_size_class_chunked_alloc_and_parity() {
    // Model GLM-5.4's exact 2-size-class ratio (IQ1_M vs IQ2_XXS, scaled by 1/1024 for fast CPU tests).
    const size_t sz_iq1 = 2688; // 42 * 64B (exact IQ1_M ratio)
    const size_t sz_iq2 = 3168; // 49.5 * 64B -> aligns to 3200B (tests 64B alignment too)
    const size_t align_iq2 = 3200;

    const VisitSchedule sched = make_schedule(8, 2, 6, 2);
    std::vector<HostTier::RowDesc> rows;
    for (int32_t il = 0; il < 5; ++il) {
        rows.push_back({ il, 3 * sz_iq1, sz_iq1, 3, { sz_iq1, sz_iq1, sz_iq1 } });
    }
    for (int32_t il = 5; il < 8; ++il) {
        rows.push_back({ il, 3 * sz_iq2, sz_iq2, 3, { sz_iq2, sz_iq2, sz_iq2 } });
    }

    // Budget = 512 KiB (> 1.5 * one_tok_miss_bytes -> all 8 layers admitted) with 32 KiB chunks.
    HostTier::Options opts;
    opts.policy      = HostTierPolicy::S3Fifo;
    opts.chunk_bytes = 32 * 1024;
    const size_t budget = 512 * 1024;

    HostTier ht(sched, rows, 4, budget, nullptr, opts);
    CHECK(ht.active());
    CHECK(ht.num_classes() == 2);
    CHECK(ht.class_stride_bytes(0) == sz_iq1);
    CHECK(ht.class_stride_bytes(1) == align_iq2);
    CHECK(ht.class_slots(0) > 0 && ht.class_slots(1) > 0);

    const HostTierStats st0 = ht.stats();
    CHECK(!st0.looped_only);
    CHECK(st0.n_rows_admit == 8);
    CHECK(st0.n_classes == 2);
    CHECK(st0.used_bytes <= budget);
    CHECK(st0.used_bytes == ht.class_slots(0) * sz_iq1 + ht.class_slots(1) * align_iq2);
    CHECK(st0.n_chunks >= 10); // chunked into <= 32 KiB slabs
    CHECK(st0.n_pageable_chunks == st0.n_chunks);
    CHECK(st0.n_pinned_chunks == 0);
    CHECK(st0.pageable_bytes == st0.used_bytes);
    CHECK(!st0.is_pinned);

    // Byte-exact parity across both size classes and Cycle 2 accounting.
    const ggml_tensor * w_iq1 = fake_weight(1);
    const ggml_tensor * w_iq2 = fake_weight(2);
    ht.begin_layer(1);
    CHECK(insert_entry(ht, w_iq1, 10, sz_iq1, 110));
    CHECK(insert_entry(ht, w_iq2, 20, sz_iq2, 220));

    ht.begin_layer(2);
    size_t got_sz1 = 0, got_sz2 = 0;
    const uint8_t * p1 = ht.lookup(w_iq1, 10, /*cycle=*/0, &got_sz1);
    const uint8_t * p2 = ht.lookup(w_iq2, 20, /*cycle=*/1, &got_sz2);
    CHECK(p1 != nullptr && got_sz1 == sz_iq1 && check_pattern(p1, sz_iq1, 110));
    CHECK(p2 != nullptr && got_sz2 == sz_iq2 && check_pattern(p2, sz_iq2, 220));

    const HostTierStats st1 = ht.stats();
    CHECK(st1.hits == 2 && st1.c2_hits == 1);
    CHECK(st1.saved_bytes == sz_iq1 + sz_iq2);
    CHECK(st1.c2_saved_bytes == sz_iq2);
}

void test_many_strides_merge_and_margin_fallback() {
    // 6 distinct strides must merge down to <= kMaxClasses (4).
    const VisitSchedule sched = make_schedule(6, 0, 0, 1);
    const size_t strides[6] = { 1024, 1088, 2048, 2112, 4096, 8192 };
    std::vector<HostTier::RowDesc> rows;
    for (int32_t i = 0; i < 6; ++i) {
        rows.push_back({ i, strides[i], strides[i], 1, { strides[i] } });
    }
    HostTier::Options opts;
    opts.chunk_bytes     = 16 * 1024;
    opts.os_margin_bytes = 4ull * AeonsBudget::GiB;
    // Simulate OS free RAM below 4 GiB margin -> must cleanly fall back to pageable without crashing.
    opts.free_ram_fn = []() -> size_t { return 3ull * AeonsBudget::GiB; };

    HostTier ht(sched, rows, 2, 256 * 1024, nullptr, opts);
    CHECK(ht.active());
    CHECK(ht.num_classes() <= HostTier::kMaxClasses);
    CHECK(ht.class_stride_bytes(ht.num_classes() - 1) >= 8192);
    CHECK(ht.stats().n_pinned_chunks == 0);
    CHECK(ht.stats().n_pageable_chunks == ht.stats().n_chunks);
}

void test_s3fifo_scan_resistance_and_ghost() {
    // Single size class of 20 slots (SMALL cap = 2, MAIN cap = 18).
    const VisitSchedule sched = make_schedule(2, 0, 0, 1);
    const size_t sz = 1024;
    std::vector<HostTier::RowDesc> rows = {
        { 0, sz, sz, 1, { sz } },
        { 1, sz, sz, 1, { sz } },
    };
    HostTier::Options opts;
    opts.policy = HostTierPolicy::S3Fifo;
    HostTier ht(sched, rows, 1, 20 * sz, nullptr, opts);
    CHECK(ht.active() && ht.class_slots(0) == 20);

    const ggml_tensor * w = fake_weight(42);
    uint64_t ep = 1;

    // Insert 8 hot keys and touch each once (freq = 1) so S3-FIFO promotes them from SMALL -> MAIN.
    for (int32_t e = 0; e < 8; ++e) {
        ht.begin_layer(ep++);
        CHECK(insert_entry(ht, w, e, sz, uint32_t(100 + e)));
        ht.begin_layer(ep++);
        CHECK(ht.lookup(w, e) != nullptr);
    }

    // Stream 60 cold 1-hit scan keys: hot keys (promoted to MAIN) must survive while cold keys churn in SMALL.
    for (int32_t e = 100; e < 160; ++e) {
        ht.begin_layer(ep++);
        CHECK(insert_entry(ht, w, e, sz, uint32_t(1000 + e)));
    }

    int hot_survived = 0;
    ht.begin_layer(ep++);
    for (int32_t e = 0; e < 8; ++e) {
        const uint8_t * ptr = ht.lookup(w, e);
        if (ptr != nullptr && check_pattern(ptr, sz, uint32_t(100 + e))) {
            ++hot_survived;
        }
    }
    CHECK(hot_survived == 8);

    // Re-insert a recently evicted scan key (e = 155, still within ghost window of 20) -> must register ghost_hit!
    const uint64_t ghosts_before = ht.stats().ghost_hits;
    bool saw_ghost = false;
    for (int32_t e = 145; e < 158; ++e) {
        ht.begin_layer(ep++);
        if (ht.lookup(w, e) == nullptr) {
            CHECK(insert_entry(ht, w, e, sz, uint32_t(2000 + e)));
            if (ht.stats().ghost_hits > ghosts_before) {
                saw_ghost = true;
                break;
            }
        }
    }
    CHECK(saw_ghost);
}

void test_class_lru_eviction() {
    // 10-slot single-class ClassLRU pool.
    const VisitSchedule sched = make_schedule(2, 0, 0, 1);
    const size_t sz = 1024;
    std::vector<HostTier::RowDesc> rows = {
        { 0, sz, sz, 1, { sz } },
    };
    HostTier::Options opts;
    opts.policy = HostTierPolicy::ClassLru;
    HostTier ht(sched, rows, 1, 10 * sz, nullptr, opts);
    CHECK(ht.active() && ht.class_slots(0) == 10);

    const ggml_tensor * w = fake_weight(77);
    uint64_t ep = 1;

    // Insert 4 hot keys (0..3) and access them repeatedly to build high CRF class.
    for (int32_t e = 0; e < 4; ++e) {
        ht.begin_layer(ep++);
        CHECK(insert_entry(ht, w, e, sz, uint32_t(500 + e)));
    }
    for (int rep = 0; rep < 12; ++rep) {
        ht.begin_layer(ep++);
        for (int32_t e = 0; e < 4; ++e) {
            CHECK(ht.lookup(w, e) != nullptr);
        }
    }

    // Insert 20 cold keys (10..29) touched only once: hot keys 0..3 must remain resident!
    for (int32_t e = 10; e < 30; ++e) {
        ht.begin_layer(ep++);
        CHECK(insert_entry(ht, w, e, sz, uint32_t(600 + e)));
    }

    ht.begin_layer(ep++);
    for (int32_t e = 0; e < 4; ++e) {
        const uint8_t * p = ht.lookup(w, e);
        CHECK(p != nullptr && check_pattern(p, sz, uint32_t(500 + e)));
    }
    CHECK(ht.stats().evictions >= 14);
}

void test_phase_aware_scan_gate() {
    // 20-layer model with loop [6, 14) x2 (8 looped rows, 12 non-looped rows).
    const VisitSchedule looped = make_schedule(20, 6, 14, 2);
    const size_t sz = 4096;
    std::vector<HostTier::RowDesc> rows;
    for (int32_t il = 0; il < 20; ++il) {
        rows.push_back({ il, 2 * sz, sz, 2, { sz, sz } });
    }
    // n_expert_used = 4 -> ceil(0.75 * 4) = 3 experts/row * 8192 B = 24,576 B/row.
    // Across 20 rows: one_tok_miss_bytes = 491,520 B; 1.5x threshold = 737,280 B.
    const size_t one_tok = HostTier::one_token_miss_bytes(rows, 4);
    CHECK(one_tok == 20u * 3u * 2u * sz);

    // 1. Small budget (< 1.5x one_tok): must lock strictly to looped rows [6, 14).
    {
        HostTier ht(looped, rows, 4, one_tok, nullptr, {});
        CHECK(ht.active());
        CHECK(ht.stats().looped_only == true);
        for (int32_t il = 0; il < 20; ++il) {
            if (il < 6 || il >= 14) {
                CHECK(!ht.admits_row(il));
            }
        }
        CHECK(ht.stats().n_rows_admit > 0 && ht.stats().n_rows_admit <= 8);
    }

    // 2. Large budget (>= 1.5x one_tok): must admit ALL 20 unpinned rows across prelude, loop, and coda.
    {
        HostTier ht(looped, rows, 4, (one_tok * 3u) / 2u, nullptr, {});
        CHECK(ht.active());
        CHECK(ht.stats().looped_only == false);
        CHECK(ht.stats().n_rows_admit == 20);
        for (int32_t il = 0; il < 20; ++il) {
            CHECK(ht.admits_row(il));
        }
    }

    // 3. Non-looped model: normal HostTier admits all rows; force_looped_only stays inactive.
    const VisitSchedule flat = make_schedule(12, 0, 0, 1);
    std::vector<HostTier::RowDesc> flat_rows(rows.begin(), rows.begin() + 12);
    {
        HostTier ht(flat, flat_rows, 4, one_tok, nullptr, {});
        CHECK(ht.active());
        CHECK(ht.stats().looped_only == false);
        CHECK(ht.stats().n_rows_admit == 12);
    }
    {
        HostTier::Options opts;
        opts.force_looped_only = true;
        HostTier ht(flat, flat_rows, 4, one_tok, nullptr, opts);
        CHECK(!ht.active());
    }
}

void test_epoch_safety_abort_and_invalidation() {
    const VisitSchedule sched = make_schedule(2, 0, 0, 1);
    const size_t sz = 1024;
    std::vector<HostTier::RowDesc> rows = { { 0, sz, sz, 1, { sz } } };

    for (HostTierPolicy pol : { HostTierPolicy::S3Fifo, HostTierPolicy::ClassLru, HostTierPolicy::Lru }) {
        HostTier::Options opts;
        opts.policy = pol;
        HostTier ht(sched, rows, 1, 3 * sz, nullptr, opts);
        CHECK(ht.active() && ht.class_slots(0) == 3);

        const ggml_tensor * w = fake_weight(90 + size_t(pol));

        // Epoch 1: fill all 3 slots.
        ht.begin_layer(1);
        CHECK(insert_entry(ht, w, 0, sz, 1));
        CHECK(insert_entry(ht, w, 1, sz, 2));
        CHECK(insert_entry(ht, w, 2, sz, 3));

        // Still in epoch 1: all 3 slots are epoch-guarded -> staging a 4th key MUST fail safely!
        uint8_t * dst = nullptr;
        CHECK(ht.stage(w, 3, sz, dst) == -1 && dst == nullptr);
        CHECK(ht.stats().stage_full == 1);

        // Epoch 2: read slot 0 and 1 (re-guarding them in epoch 2); slot 2 is now evictable.
        ht.begin_layer(2);
        CHECK(ht.lookup(w, 0) != nullptr);
        CHECK(ht.lookup(w, 1) != nullptr);
        CHECK(insert_entry(ht, w, 3, sz, 4));
        CHECK(ht.lookup(w, 0) != nullptr);
        CHECK(ht.lookup(w, 1) != nullptr);
        CHECK(ht.lookup(w, 3) != nullptr);

        // Epoch 3: stage key 4 and abort (ok = false) -> must never become visible.
        ht.begin_layer(3);
        uint8_t * bad_dst = nullptr;
        const int32_t h_bad = ht.stage(w, 4, sz, bad_dst);
        CHECK(h_bad >= 0 && bad_dst != nullptr);
        CHECK(ht.lookup(w, 4) == nullptr);
        ht.complete(h_bad, false);
        CHECK(ht.lookup(w, 4) == nullptr);
        CHECK(ht.stats().stage_aborts == 1);

        // Epoch 4: refill the freed slot so all 3 slots (0, 1, 3) are resident and touched in epoch 4.
        // Invalidating slot 0 must keep s.epoch == 4 so stage() in epoch 4 cannot overwrite an in-flight H2D DMA buffer.
        ht.begin_layer(4);
        CHECK(insert_entry(ht, w, 0, sz, 1));
        CHECK(ht.lookup(w, 0) != nullptr);
        CHECK(ht.lookup(w, 1) != nullptr);
        CHECK(ht.lookup(w, 3) != nullptr);
        CHECK(ht.invalidate(w, 0));
        CHECK(ht.lookup(w, 0) == nullptr);
        uint8_t * guarded_dst = nullptr;
        CHECK(ht.stage(w, 99, sz, guarded_dst) == -1 && guarded_dst == nullptr);
        ht.begin_layer(5);
        CHECK(insert_entry(ht, w, 99, sz, 999));
        CHECK(ht.invalidate_tensor(w) >= 1);
        ht.invalidate_all();
        CHECK(ht.stats().n_valid == 0);
    }
}

void test_aeons_budget_clamping_and_handoff() {
    constexpr size_t G = AeonsBudget::GiB;
    auto b = host_budget({}, 34 * G, 64 * G, 0, 1); // host_pin_limit = 28G, host_ram_free = 34G, remain = 28G
    CHECK(b.host_remain() == 28 * G);

    bool skip_static = false;
    // 1. Default OFF (0)
    CHECK(b.host_tier_reservation(0, 156 * G, true, -1, false, skip_static) == 0);
    CHECK(!skip_static);

    // 2. Large explicit MiB (24 GiB >= 4 GiB, static_pin = -1) -> reserves 24 GiB, skips static pin!
    CHECK(b.host_tier_reservation(24576, 156 * G, true, -1, false, skip_static) == 24 * G);
    CHECK(skip_static == true);

    // 3. Large explicit MiB with explicit static_pin = 1 -> reserves 24 GiB, allows ExpertStore::pin on 4 GiB remainder!
    CHECK(b.host_tier_reservation(24576, 156 * G, true, 1, false, skip_static) == 24 * G);
    CHECK(skip_static == false);

    // 4. Small explicit MiB (2 GiB < 4 GiB, static_pin = -1) -> reserves 2 GiB, lets ExpertStore::pin use remainder!
    CHECK(b.host_tier_reservation(2048, 156 * G, true, -1, false, skip_static) == 2 * G);
    CHECK(skip_static == false);

    // 5. Auto on NVMe-spilling model (156 GiB > 34 GiB) -> claims 100% of host_remain() (28 GiB), skips static pin!
    CHECK(b.host_tier_reservation(-1, 156 * G, true, -1, false, skip_static) == 28 * G);
    CHECK(skip_static == true);

    // 6. Auto on RAM-fitting non-looped model (20 GiB <= 34 GiB) -> auto-disables (0 bytes), keeps static pin!
    CHECK(b.host_tier_reservation(-1, 20 * G, false, -1, false, skip_static) == 0);
    CHECK(skip_static == false);

    // 7. Strict 4 GiB OS margin floor clamping.
    b.host_ram_free_bytes = 4 * G + G / 4; // only 256 MiB above 4 GiB floor
    CHECK(b.host_tier_reservation(24576, 156 * G, true, -1, false, skip_static) == G / 4);
    b.host_ram_free_bytes = 4 * G; // exactly at 4 GiB floor -> 0 bytes allowed
    CHECK(b.host_tier_reservation(24576, 156 * G, true, -1, false, skip_static) == 0);
    CHECK(b.host_tier_reservation(-1, 156 * G, true, -1, false, skip_static) == 0);
    b.host_ram_free_bytes = 3 * G; // below 4 GiB floor -> 0 bytes allowed
    CHECK(b.host_tier_reservation(24576, 156 * G, true, -1, false, skip_static) == 0);
}

void test_in_place_schedule_update() {
    // Verify P2-1: linear -> looped schedule update with same (n_phys, size_classes, all-layers mode)
    // updates visit_weights / loop_slot_weight in-place without reallocating slab chunks.
    const size_t sz0 = 2688;
    const size_t sz1 = 3200;
    const VisitSchedule linear = make_schedule(16, 0, 0, 1);
    const VisitSchedule looped = make_schedule(16, 4, 12, 2);

    std::vector<HostTier::RowDesc> rows;
    for (int32_t il = 0; il < 16; ++il) {
        const size_t s = il < 10 ? sz0 : sz1;
        HostTier::RowDesc rd;
        rd.phys_layer            = il;
        rd.unpinned_expert_bytes = s;
        rd.max_tensor_stride     = s;
        rd.n_unpinned_tensors    = 1;
        rd.tensor_strides        = { s };
        rd.weights               = { fake_weight(size_t(300 + il)) };
        rows.push_back(rd);
    }

    const size_t one_tok = HostTier::one_token_miss_bytes(rows, 4);
    const size_t large_budget = one_tok * 3u;

    HostTier::Options opts;
    opts.policy           = HostTierPolicy::S3Fifo;
    opts.loop_slot_weight = 1.0f;
    opts.chunk_bytes      = 32 * 1024;

    HostTier ht(linear, rows, 4, large_budget, nullptr, opts);
    CHECK(ht.active() && !ht.stats().looped_only && ht.num_classes() == 2);

    const ggml_tensor * w4  = fake_weight(304);
    const ggml_tensor * w12 = fake_weight(312);
    ht.begin_layer(1);
    CHECK(insert_entry(ht, w4,  3, sz0, 403));
    CHECK(insert_entry(ht, w12, 7, sz1, 1207));
    ht.begin_layer(2);
    const uint8_t * ptr4_before  = ht.lookup(w4, 3);
    const uint8_t * ptr12_before = ht.lookup(w12, 7);
    CHECK(ptr4_before != nullptr && ptr12_before != nullptr);
    CHECK(ht.count_valid_looped() == 0 && ht.count_valid_nonlooped() == 2);

    // Compatible update: same n_phys=16, same 2 size classes, still all-layers, updating visit_weight + loop_slot_weight.
    opts.loop_slot_weight = 1.75f;
    CHECK(ht.try_update_schedule(looped, rows, 4, large_budget, opts));
    CHECK(ht.is_looped_row(4) && !ht.is_looped_row(12));
    CHECK(ht.stats().loop_slot_weight == 1.75f);
    CHECK(ht.count_valid_looped() == 1 && ht.count_valid_nonlooped() == 1);

    // Verify ZERO reallocation: exact same slab pointers and byte-exact contents preserved!
    ht.begin_layer(3);
    const uint8_t * ptr4_after  = ht.lookup(w4, 3);
    const uint8_t * ptr12_after = ht.lookup(w12, 7);
    CHECK(ptr4_after == ptr4_before && check_pattern(ptr4_after, sz0, 403));
    CHECK(ptr12_after == ptr12_before && check_pattern(ptr12_after, sz1, 1207));

    // Incompatible updates must return false so caller destroys & rebuilds:
    // (a) Admission mode flips from all-layers to looped-only under small budget.
    CHECK(!ht.try_update_schedule(looped, rows, 4, one_tok, opts));
    // (b) n_phys mismatch.
    CHECK(!ht.try_update_schedule(make_schedule(18, 4, 12, 2), rows, 4, large_budget, opts));
    // (c) Policy mismatch.
    HostTier::Options bad_pol = opts;
    bad_pol.policy = HostTierPolicy::Lru;
    CHECK(!ht.try_update_schedule(looped, rows, 4, large_budget, bad_pol));
    // (d) Size class stride mismatch.
    std::vector<HostTier::RowDesc> bad_rows = rows;
    bad_rows[15].tensor_strides = { 4096 };
    bad_rows[15].max_tensor_stride = 4096;
    bad_rows[15].unpinned_expert_bytes = 4096;
    CHECK(!ht.try_update_schedule(looped, bad_rows, 4, large_budget, opts));
}

} // namespace

int main() {
    test_env_config();
    test_two_size_class_chunked_alloc_and_parity();
    test_many_strides_merge_and_margin_fallback();
    test_s3fifo_scan_resistance_and_ghost();
    test_class_lru_eviction();
    test_phase_aware_scan_gate();
    test_epoch_safety_abort_and_invalidation();
    test_aeons_budget_clamping_and_handoff();
    test_in_place_schedule_update();

    if (n_failed != 0) {
        std::fprintf(stderr, "test-chonk-host-tier: %d/%d checks FAILED\n", n_failed, n_checks);
        return 1;
    }
    std::printf("test-chonk-host-tier: all %d checks PASSED\n", n_checks);
    return 0;
}
