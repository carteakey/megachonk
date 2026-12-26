// CPU unit tests for Lane A: EOT-safe Suffix/PLD+ matcher and Self-Verifying
// Copy-Lock Draft-Skip (src/chonk/suffix-anchor.h + common/speculative.cpp).
// Runs strictly on CPU (CUDA_VISIBLE_DEVICES=-1, zero GPU calls).

#include "chonk/suffix-anchor.h"
#include "speculative.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

namespace {

thread_local bool     g_track_allocs = false;
thread_local uint64_t g_alloc_count  = 0;

} // namespace

// Count heap allocations only when g_track_allocs is enabled in the hot-path test.
void * operator new(std::size_t size) {
    if (g_track_allocs) {
        ++g_alloc_count;
    }
    void * p = std::malloc(size == 0 ? 1 : size);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void operator delete(void * p) noexcept {
    std::free(p);
}

void operator delete(void * p, std::size_t) noexcept {
    std::free(p);
}

namespace {

int g_fail = 0;

void check_impl(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check_impl((x), #x, __LINE__)

void set_env_var(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val == nullptr || val[0] == '\0') {
        unsetenv(key);
    } else {
        setenv(key, val, 1);
    }
#endif
}

// 1. Default-OFF behavior and environment variable parsing + common_speculative_n_max parity.
void test_default_off_and_env_config() {
    set_env_var("CHONK_SUFFIX_COPY_LOCK", "");
    set_env_var("CHONK_SUFFIX_MAX_DRAFT", "");
    set_env_var("CHONK_SUFFIX_MIN_LEN",   "");
    set_env_var("CHONK_SUFFIX_MAX_LEN",   "");
    set_env_var("CHONK_SUFFIX_WINDOW",    "");

    CHECK(!chonk::suffix_copy_lock_enabled());

    const auto cfg_off = chonk::suffix_anchor_config_from_env(8);
    CHECK(!cfg_off.enabled);
    CHECK(cfg_off.min_len == 4);
    CHECK(cfg_off.max_len == 16);
    CHECK(cfg_off.max_copy_draft == 8);
    CHECK(cfg_off.max_window == 8192);

    // When OFF, propose() must emit 0 tokens and touch 0 counters even on a 12-token exact match.
    chonk::SuffixAnchor anchor_off(cfg_off);
    std::vector<int32_t> prompt = {
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120,
        501, 502, 503, 504, 505, 506, 507, 508,
        999, 998,
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110
    };
    int32_t out[16] = {};
    const auto r_off = anchor_off.propose(prompt.data(), prompt.size(), 120, 16, out);
    CHECK(!r_off.found);
    CHECK(r_off.n_draft == 0);
    CHECK(anchor_off.copy_lock_drafts == 0);
    CHECK(anchor_off.copy_lock_skips == 0);

    // Verify common_speculative_n_max is untouched when CHONK_SUFFIX_COPY_LOCK=0.
    common_params_speculative sp;
    sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21 };
    sp.draft.n_max = 7;
    CHECK(common_speculative_n_max(&sp) == 7);

    // Enable CHONK_SUFFIX_COPY_LOCK=1 and verify defaults: 8 for DFly2.1/DFlash-2, 16 for MTP/pure.
    set_env_var("CHONK_SUFFIX_COPY_LOCK", "1");
    CHECK(chonk::suffix_copy_lock_enabled());

    const auto cfg_dfly = chonk::suffix_anchor_config_from_env(8);
    CHECK(cfg_dfly.enabled);
    CHECK(cfg_dfly.max_copy_draft == 8);

    const auto cfg_pure = chonk::suffix_anchor_config_from_env(16);
    CHECK(cfg_pure.enabled);
    CHECK(cfg_pure.max_copy_draft == 16);

    CHECK(common_speculative_n_max(&sp) == 8);
    sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    sp.draft.n_max = 7;
    CHECK(common_speculative_n_max(&sp) == 8);
    sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    sp.draft.n_max = 4;
    CHECK(common_speculative_n_max(&sp) == 16);

    // Explicit env overrides + clamping + garbage fallback.
    set_env_var("CHONK_SUFFIX_MAX_DRAFT", "12");
    set_env_var("CHONK_SUFFIX_MIN_LEN",   "5");
    set_env_var("CHONK_SUFFIX_MAX_LEN",   "20");
    set_env_var("CHONK_SUFFIX_WINDOW",    "4096");
    const auto cfg_ov = chonk::suffix_anchor_config_from_env(8);
    CHECK(cfg_ov.min_len == 5);
    CHECK(cfg_ov.max_len == 20);
    CHECK(cfg_ov.max_copy_draft == 12);
    CHECK(cfg_ov.max_window == 4096);
    CHECK(common_speculative_n_max(&sp) == 12);

    set_env_var("CHONK_SUFFIX_MAX_DRAFT", "not_a_number");
    const auto cfg_bad = chonk::suffix_anchor_config_from_env(8);
    CHECK(cfg_bad.max_copy_draft == 8);

    // Restore default OFF for subsequent tests.
    set_env_var("CHONK_SUFFIX_COPY_LOCK", "");
    set_env_var("CHONK_SUFFIX_MAX_DRAFT", "");
    set_env_var("CHONK_SUFFIX_MIN_LEN",   "");
    set_env_var("CHONK_SUFFIX_MAX_LEN",   "");
    set_env_var("CHONK_SUFFIX_WINDOW",    "");
    std::printf("[PASS] test_default_off_and_env_config\n");
}

// 2. Exact single-occurrence vs ambiguous multi-occurrence suffix behavior.
void test_single_vs_ambiguous_suffix() {
    chonk::SuffixAnchorConfig cfg;
    cfg.enabled        = true;
    cfg.min_len        = 4;
    cfg.max_len        = 16;
    cfg.max_copy_draft = 16;
    chonk::SuffixAnchor anchor(cfg);

    int32_t out[16] = {};

    // 2a. Exact single occurrence (L = 4) -> matches cleanly and returns exact continuation.
    {
        const std::vector<int32_t> prompt = {
            10, 20, 30, 40, 501, 502, 503, 504, 505,
            900, 901, 902,
            10, 20, 30
        };
        const auto r = anchor.match_suffix(prompt.data(), prompt.size(), 40, 8, out);
        CHECK(r.found);
        CHECK(!r.ambiguous);
        CHECK(!r.stopped_at_eot);
        CHECK(r.match_len == 4);
        CHECK(r.occurrences == 1);
        CHECK(r.n_draft == 8);
        CHECK(out[0] == 501 && out[1] == 502 && out[2] == 503 && out[3] == 504 && out[4] == 505);

        // Verify contiguous history overload produces bit-exact identical output.
        std::vector<int32_t> full = prompt;
        full.push_back(40);
        int32_t out2[16] = {};
        const auto r2 = anchor.match_suffix_history(full.data(), full.size(), 8, out2);
        CHECK(r2.found == r.found && r2.match_len == r.match_len && r2.n_draft == r.n_draft);
        CHECK(std::memcmp(out, out2, (size_t) r.n_draft * sizeof(int32_t)) == 0);
    }

    // 2b. Suffix shorter than min_len (L = 3 < 4) -> rejected.
    {
        const std::vector<int32_t> prompt = {
            11, 20, 30, 40, 501, 502,
            900, 901,
            20, 30
        };
        const auto r = anchor.match_suffix(prompt.data(), prompt.size(), 40, 8, out);
        CHECK(!r.found);
        CHECK(r.n_draft == 0);
        CHECK(r.match_len == 0);
    }

    // 2c. Ambiguous multi-occurrence (two occurrences of [10,20,30,40] with diverging next token 501 vs 601).
    {
        const std::vector<int32_t> prompt = {
            10, 20, 30, 40, 501, 502, 503,
            900,
            10, 20, 30, 40, 601, 602, 603,
            901,
            10, 20, 30
        };
        const auto r = anchor.match_suffix(prompt.data(), prompt.size(), 40, 8, out);
        CHECK(!r.found);
        CHECK(r.ambiguous);
        CHECK(r.match_len == 4);
        CHECK(r.occurrences == 2);
        CHECK(r.n_draft == 0);
    }

    // 2d. Multi-occurrence with partially agreeing continuation -> emits ONLY agreed prefix [501, 502].
    {
        const std::vector<int32_t> prompt = {
            10, 20, 30, 40, 501, 502, 777, 778,
            900,
            10, 20, 30, 40, 501, 502, 888, 889,
            901,
            10, 20, 30
        };
        const auto r = anchor.match_suffix(prompt.data(), prompt.size(), 40, 8, out);
        CHECK(r.found);
        CHECK(!r.ambiguous);
        CHECK(r.match_len == 4);
        CHECK(r.occurrences == 2);
        CHECK(r.n_draft == 2);
        CHECK(out[0] == 501 && out[1] == 502);
    }

    // 2e. Longer unique suffix (L = 6) cleanly disambiguates a shorter ambiguous suffix (L = 4).
    {
        const std::vector<int32_t> prompt = {
            1, 2, 10, 20, 30, 40, 501, 502, 503, 504,
            900,
            3, 4, 10, 20, 30, 40, 601, 602, 603, 604,
            901,
            1, 2, 10, 20, 30
        };
        const auto r = anchor.match_suffix(prompt.data(), prompt.size(), 40, 4, out);
        CHECK(r.found);
        CHECK(!r.ambiguous);
        CHECK(r.match_len == 6);
        CHECK(r.occurrences == 1);
        CHECK(r.n_draft == 4);
        CHECK(out[0] == 501 && out[1] == 502 && out[2] == 503 && out[3] == 504);
    }

    std::printf("[PASS] test_single_vs_ambiguous_suffix\n");
}

// 3. EOT/EOS/control stop-token safety (never emits or crosses turn boundaries).
void test_eot_eos_stop_safety() {
    constexpr int32_t kEOS = 2;
    constexpr int32_t kEOT = 107;
    constexpr int32_t kSpecialFloor = 200000;

    chonk::SuffixAnchorConfig cfg;
    cfg.enabled        = true;
    cfg.min_len        = 4;
    cfg.max_len        = 16;
    cfg.max_copy_draft = 16;
    chonk::SuffixAnchor anchor(cfg);

    chonk::SuffixStopTokens stop_pred;
    stop_pred.eos           = kEOS;
    stop_pred.eot           = kEOT;
    stop_pred.special_floor = kSpecialFloor;

    int32_t out[16] = {};

    // 3a. Continuation hits EOT after 3 tokens -> must stop strictly before EOT.
    {
        const std::vector<int32_t> prompt = {
            10, 20, 30, 40, 501, 502, 503, kEOT, 701, 702, 703,
            900, 901,
            10, 20, 30
        };
        const auto r = anchor.match_suffix(prompt.data(), prompt.size(), 40, 12, out, stop_pred);
        CHECK(r.found);
        CHECK(r.stopped_at_eot);
        CHECK(r.n_draft == 3);
        CHECK(out[0] == 501 && out[1] == 502 && out[2] == 503);
        for (int32_t i = 0; i < r.n_draft; ++i) {
            CHECK(out[i] != kEOT && out[i] != 701);
        }
    }

    // 3b. Continuation begins immediately with EOS or high special control token -> 0 tokens drafted.
    {
        const std::vector<int32_t> prompt_eos = {
            10, 20, 30, 40, kEOS, 701, 702, 703,
            900, 901,
            10, 20, 30
        };
        const auto r_eos = anchor.match_suffix(prompt_eos.data(), prompt_eos.size(), 40, 8, out, stop_pred);
        CHECK(!r_eos.found);
        CHECK(r_eos.stopped_at_eot);
        CHECK(r_eos.n_draft == 0);

        const std::vector<int32_t> prompt_ctrl = {
            10, 20, 30, 40, 200001, 701, 702, 703,
            900, 901,
            10, 20, 30
        };
        const auto r_ctrl = anchor.match_suffix(prompt_ctrl.data(), prompt_ctrl.size(), 40, 8, out, stop_pred);
        CHECK(!r_ctrl.found);
        CHECK(r_ctrl.stopped_at_eot);
        CHECK(r_ctrl.n_draft == 0);
    }

    // 3c. Current anchor token id_last IS EOT -> never speculate from a turn boundary.
    {
        const std::vector<int32_t> prompt = {
            10, 20, 30, kEOT, 501, 502, 503,
            900, 901,
            10, 20, 30
        };
        const auto r = anchor.match_suffix(prompt.data(), prompt.size(), kEOT, 8, out, stop_pred);
        CHECK(!r.found);
        CHECK(r.stopped_at_eot);
        CHECK(r.n_draft == 0);
    }

    // 3d. Suffix match must NOT cross EOT backwards into the previous turn.
    {
        const std::vector<int32_t> prompt = {
            10, 20, kEOT, 30, 40, 501, 502, 503,
            900, 901,
            10, 20, kEOT, 30
        };
        // Only [30, 40] (len 2 < min_len 4) lies after kEOT -> must NOT match across kEOT!
        const auto r = anchor.match_suffix(prompt.data(), prompt.size(), 40, 8, out, stop_pred);
        CHECK(!r.found);
        CHECK(r.n_draft == 0);
    }

    std::printf("[PASS] test_eot_eos_stop_safety\n");
}

// 4. Self-Verifying Copy-Lock lifecycle: engage -> skip neural draft -> mismatch unlock -> seamless neural fallback.
void test_copy_lock_lifecycle_and_neural_fallback() {
    chonk::SuffixAnchorConfig cfg;
    cfg.enabled        = true;
    cfg.min_len        = 4;
    cfg.max_len        = 16;
    cfg.max_copy_draft = 8;
    cfg.probe_draft    = 4;
    cfg.strong_len     = 6;
    chonk::SuffixAnchor anchor(cfg);

    int32_t out[16] = {};

    // Build a prompt containing a 40-token unique code span [1000..1039].
    std::vector<int32_t> history;
    for (int32_t t = 1000; t < 1040; ++t) {
        history.push_back(t);
    }
    // Separator tokens before generation begins.
    history.push_back(50);
    history.push_back(51);
    history.push_back(52);

    // Step 1: Short unique suffix match L = 4 ([1000, 1001, 1002], id_last = 1003).
    // Should probe conservatively with probe_draft = 4 tokens and skip the neural drafter.
    history.push_back(1000);
    history.push_back(1001);
    history.push_back(1002);
    auto r1 = anchor.propose(history.data(), history.size(), 1003, 16, out);
    CHECK(r1.found);
    CHECK(r1.match_len == 4);
    CHECK(r1.n_draft == 4);
    CHECK(out[0] == 1004 && out[1] == 1005 && out[2] == 1006 && out[3] == 1007);
    CHECK(!anchor.is_locked()); // not yet verified
    CHECK(anchor.copy_lock_drafts == 1);
    CHECK(anchor.copy_lock_skips == 1);
    CHECK(anchor.copy_lock_tokens == 4);

    // Target verifies all 4 tokens -> engages Copy-Lock after 1 verified copy hit!
    anchor.observe_accept(4);
    CHECK(anchor.is_locked());
    CHECK(!anchor.in_cooldown());
    CHECK(anchor.copy_lock_locks == 1);
    CHECK(anchor.copy_lock_accepted_tokens == 4);
    CHECK(anchor.consecutive_hits() == 1);

    // Commit anchor + 4 verified tokens + target bonus token 1008 into history.
    for (int32_t t = 1003; t <= 1007; ++t) {
        history.push_back(t);
    }

    // Step 2: Now in Copy-Lock! Should emit full max_copy_draft = 8 tokens and skip neural draft.
    auto r2 = anchor.propose(history.data(), history.size(), 1008, 16, out);
    CHECK(r2.found);
    CHECK(r2.n_draft == 8);
    CHECK(out[0] == 1009 && out[7] == 1016);
    CHECK(anchor.is_locked());
    CHECK(anchor.copy_lock_drafts == 2);
    CHECK(anchor.copy_lock_skips == 2);
    CHECK(anchor.copy_lock_tokens == 12);

    // Test truncation before verification (e.g., outer bucket caps 8 -> 6).
    anchor.on_draft_truncated(6);
    CHECK(anchor.pending_draft_len() == 6);
    CHECK(anchor.copy_lock_tokens == 10);

    // Target accepts all 6 verified tokens -> stays locked!
    anchor.observe_accept(6);
    CHECK(anchor.is_locked());
    CHECK(anchor.copy_lock_unlocks == 0);
    CHECK(anchor.copy_lock_accepted_tokens == 10);

    for (int32_t t = 1008; t <= 1014; ++t) {
        history.push_back(t);
    }

    // Step 3: Copy-Lock proposes 8 tokens [1016..1023], target has a single mismatch at pos 3 (accepts 3 < 8).
    auto r3 = anchor.propose(history.data(), history.size(), 1015, 16, out);
    CHECK(r3.found);
    CHECK(r3.n_draft == 8);
    CHECK(anchor.copy_lock_drafts == 3);
    CHECK(anchor.copy_lock_skips == 3);

    anchor.observe_accept(3);
    CHECK(!anchor.is_locked());         // cleanly unlocked on single mismatch!
    CHECK(anchor.in_cooldown());        // 1-step cooldown for seamless neural fallback
    CHECK(anchor.copy_lock_unlocks == 1);
    CHECK(anchor.copy_lock_accepted_tokens == 13);

    // Commit accepted tokens + diverging edit token 7777.
    for (int32_t t = 1015; t <= 1018; ++t) {
        history.push_back(t);
    }

    // Step 4: Cooldown active -> returns 0 tokens so neural drafter runs seamlessly!
    auto r4 = anchor.propose(history.data(), history.size(), 7777, 16, out);
    CHECK(!r4.found);
    CHECK(r4.n_draft == 0);
    CHECK(!anchor.in_cooldown());       // cooldown consumed
    CHECK(anchor.copy_lock_drafts == 3);
    CHECK(anchor.copy_lock_skips == 3);

    // Step 5: High-confidence long unique match L = 8 >= strong_len (6) immediately re-engages Copy-Lock!
    history.push_back(7777);
    for (int32_t t = 1020; t <= 1026; ++t) {
        history.push_back(t);
    }
    auto r5 = anchor.propose(history.data(), history.size(), 1027, 16, out);
    CHECK(r5.found);
    CHECK(r5.match_len == 8);
    CHECK(r5.n_draft == 8);
    CHECK(out[0] == 1028 && out[7] == 1035);
    CHECK(anchor.is_locked());
    CHECK(anchor.copy_lock_locks == 2);
    CHECK(anchor.copy_lock_drafts == 4);
    CHECK(anchor.copy_lock_skips == 4);

    // End-to-end lossless edit simulation with mock neural drafter.
    constexpr int32_t kEOT = 107;
    chonk::SuffixStopTokens stop_pred;
    stop_pred.eot = kEOT;

    chonk::SuffixAnchor sim_anchor(cfg);
    std::vector<int32_t> sim_hist;
    for (int32_t t = 2000; t < 2080; ++t) {
        sim_hist.push_back(t);
    }
    sim_hist.push_back(kEOT); // turn boundary after prompt span
    sim_hist.push_back(88);
    sim_hist.push_back(89);

    // Ground-truth target response: copies [2000..2039], edits 3 tokens [9100,9101,9102],
    // copies [2048..2079], then stops with kEOT (final copy-lock window reaches kEOT and stops cleanly).
    std::vector<int32_t> truth;
    for (int32_t t = 2000; t < 2040; ++t) truth.push_back(t);
    truth.push_back(9100);
    truth.push_back(9101);
    truth.push_back(9102);
    for (int32_t t = 2048; t < 2080; ++t) truth.push_back(t);
    truth.push_back(kEOT);

    std::vector<int32_t> emitted;
    emitted.push_back(truth[0]);
    size_t idx = 1;
    uint64_t neural_calls = 0;

    while (idx < truth.size()) {
        const int32_t id_last = emitted.back();
        int32_t draft_buf[16] = {};
        int32_t n_draft = 0;

        const auto res = sim_anchor.propose(
                sim_hist.data(), sim_hist.size(), id_last, 16, draft_buf, stop_pred);
        bool used_copy_lock = false;
        if (res.found && res.n_draft > 0) {
            used_copy_lock = true;
            n_draft = res.n_draft;
            // Verify zero EOT tokens ever appear in a suffix draft!
            for (int32_t k = 0; k < n_draft; ++k) {
                CHECK(draft_buf[k] != kEOT);
            }
        } else {
            // Mock neural drafter (simulating DFly2.1 / DFlash-2 / MTP fallback)
            ++neural_calls;
            n_draft = 2;
            draft_buf[0] = truth[idx];
            draft_buf[1] = (idx + 1 < truth.size()) ? truth[idx + 1] : kEOT;
        }

        // Lossless target verification against ground truth.
        sim_hist.push_back(id_last);
        uint16_t n_acc = 0;
        while (n_acc < (uint16_t) n_draft && idx < truth.size() && draft_buf[n_acc] == truth[idx]) {
            emitted.push_back(draft_buf[n_acc]);
            if (idx + 1 < truth.size()) {
                sim_hist.push_back(draft_buf[n_acc]);
            }
            ++idx;
            ++n_acc;
        }
        // Target bonus/correction token on first mismatch (or after all drafts accepted).
        if (idx < truth.size()) {
            emitted.push_back(truth[idx]);
            ++idx;
        }

        if (used_copy_lock) {
            sim_anchor.observe_accept(n_acc);
        }
    }

    CHECK(emitted == truth); // 100% bit-exact lossless!
    CHECK(sim_anchor.copy_lock_drafts >= 6);
    CHECK(sim_anchor.copy_lock_skips == sim_anchor.copy_lock_drafts);
    CHECK(sim_anchor.copy_lock_unlocks >= 1); // unlocked at the 9100 edit divergence
    CHECK(sim_anchor.copy_lock_eot_stops >= 1); // stopped cleanly before kEOT
    CHECK(neural_calls >= 3 && neural_calls < 15); // neural ran on start + edit fallback, skipped during copies!

    std::printf("[PASS] test_copy_lock_lifecycle_and_neural_fallback (skips=%llu, neural_calls=%llu, acc_toks=%llu)\n",
            (unsigned long long) sim_anchor.copy_lock_skips,
            (unsigned long long) neural_calls,
            (unsigned long long) sim_anchor.copy_lock_accepted_tokens);
}

// 5. Zero-allocation + O(N) tail scan speed check (< 50 us on 8K token history).
void test_zero_alloc_and_8k_speed() {
    constexpr size_t kHistLen = 8192;

    chonk::SuffixAnchorConfig cfg;
    cfg.enabled        = true;
    cfg.min_len        = 4;
    cfg.max_len        = 16;
    cfg.max_copy_draft = 16;
    cfg.max_window     = 8192;
    chonk::SuffixAnchor anchor(cfg);

    // 5a. 8K history with a unique 12-token match placed near the very beginning
    //     so the backwards tail scan traverses the full 8192-token window.
    std::vector<int32_t> hist_match(kHistLen);
    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < kHistLen; ++i) {
        rng = rng * 1664525u + 1013904223u;
        hist_match[i] = 1000 + (int32_t) (rng % 50000u);
    }
    // Plant unique 12-token suffix at offset 32 and repeat its first 11 tokens at the tail.
    for (int32_t k = 0; k < 12; ++k) {
        hist_match[32 + (size_t) k] = 90000 + k;
    }
    for (int32_t k = 0; k < 16; ++k) {
        hist_match[44 + (size_t) k] = 80000 + k;
    }
    for (int32_t k = 0; k < 11; ++k) {
        hist_match[kHistLen - 11 + (size_t) k] = 90000 + k;
    }
    const int32_t id_last_match = 90011;

    // 5b. 8K history with NO match and a high-frequency tail token (~10% hit rate on tail0).
    std::vector<int32_t> hist_freq(kHistLen);
    for (size_t i = 0; i < kHistLen; ++i) {
        rng = rng * 1664525u + 1013904223u;
        hist_freq[i] = (i % 10 == 0) ? 777 : (1000 + (int32_t) (rng % 50000u));
    }
    const int32_t id_last_freq = 777;

    int32_t out[16] = {};
    chonk::SuffixStopTokens stop_pred;
    stop_pred.eos = 2;
    stop_pred.eot = 107;

    // Prove ZERO heap allocations during propose() hot path!
    g_alloc_count  = 0;
    g_track_allocs = true;
    const auto r_alloc = anchor.propose(
            hist_match.data(), hist_match.size(), id_last_match, 16, out, stop_pred);
    g_track_allocs = false;
    const uint64_t hot_allocs = g_alloc_count;

    CHECK(hot_allocs == 0);
    CHECK(r_alloc.found);
    CHECK(r_alloc.match_len == 12);
    CHECK(r_alloc.n_draft == 16);
    CHECK(out[0] == 80000 && out[15] == 80015);

    // Warmup + timed 500 iterations on both 8K workloads.
    constexpr int kIters = 500;
    volatile int32_t sink = 0;

    for (int i = 0; i < 20; ++i) {
        auto r = anchor.match_suffix(hist_match.data(), hist_match.size(), id_last_match, 16, out, stop_pred);
        sink += r.n_draft;
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        auto r = anchor.match_suffix(hist_match.data(), hist_match.size(), id_last_match, 16, out, stop_pred);
        sink += r.n_draft;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_match = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) kIters;

    const auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        auto r = anchor.match_suffix(hist_freq.data(), hist_freq.size(), id_last_freq, 16, out, stop_pred);
        sink += r.n_draft;
    }
    const auto t3 = std::chrono::steady_clock::now();
    const double us_freq = std::chrono::duration<double, std::micro>(t3 - t2).count() / (double) kIters;

    (void) sink;
    CHECK(us_match < 50.0);
    CHECK(us_freq  < 50.0);

    std::printf("[PASS] test_zero_alloc_and_8k_speed (allocs=%llu, 8k_match=%.2f us, 8k_freq_miss=%.2f us)\n",
            (unsigned long long) hot_allocs, us_match, us_freq);
}

} // namespace

int main() {
    test_default_off_and_env_config();
    test_single_vs_ambiguous_suffix();
    test_eot_eos_stop_safety();
    test_copy_lock_lifecycle_and_neural_fallback();
    test_zero_alloc_and_8k_speed();

    if (g_fail != 0) {
        std::fprintf(stderr, "test-chonk-suffix-anchor: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("test-chonk-suffix-anchor: ALL TESTS PASSED\n");
    return 0;
}
