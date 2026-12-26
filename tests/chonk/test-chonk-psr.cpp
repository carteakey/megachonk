// Wave A4 PSR (--chonk-fast) standalone C++17 CPU unit tests.

#include "chonk/psr-policy.h"
#include "chonk/router-policy.h"
#include "ggml-chonk-psr.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace chonk;

namespace {

int g_checks = 0;

void check_fail(const char * expr, const char * file, int line) {
    std::fprintf(stderr, "FAIL: %s (%s:%d)\n", expr, file, line);
    std::exit(1);
}

#define CHECK(cond) do { ++g_checks; if (!(cond)) { check_fail(#cond, __FILE__, __LINE__); } } while (0)

void set_env_var(const char * name, const char * val) {
#ifdef _MSC_VER
    _putenv_s(name, val ? val : "");
#else
    if (val && *val) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

double sum_probs(const float * probs, int32_t k) {
    double s = 0.0;
    for (int32_t i = 0; i < k; ++i) {
        s += static_cast<double>(probs[i]);
    }
    return s;
}

bool has_unique_ids(const int32_t * ids, int32_t k) {
    for (int32_t i = 0; i < k; ++i) {
        for (int32_t j = i + 1; j < k; ++j) {
            if (ids[i] == ids[j]) {
                return false;
            }
        }
    }
    return true;
}

void set_bit(std::vector<uint64_t> & words, int32_t id) {
    const uint32_t u = static_cast<uint32_t>(id);
    words[u >> 6] |= (uint64_t(1) << (u & 63u));
}

void test_env_and_config_defaults() {
    // Default struct values
    PsrConfig def;
    CHECK(!def.enabled);
    CHECK(std::fabs(def.tau - 0.45f) < 1e-7f);
    CHECK(def.protect_top == 2);
    CHECK(def.max_replace == 2);
    CHECK(def.min_layer == 2);
    CHECK(def.expert_bytes == 0);
    CHECK(!def.layer_allowed(0));
    CHECK(!def.layer_allowed(2));

    // parse_strings valid values
    const PsrConfig c1 = PsrConfig::parse_strings("1", "0.35", "3", "1", "4", "3342336");
    CHECK(c1.enabled);
    CHECK(std::fabs(c1.tau - 0.35f) < 1e-7f);
    CHECK(c1.protect_top == 3);
    CHECK(c1.max_replace == 1);
    CHECK(c1.min_layer == 4);
    CHECK(c1.expert_bytes == 3342336ULL);
    CHECK(!c1.layer_allowed(0));
    CHECK(!c1.layer_allowed(3));
    CHECK(c1.layer_allowed(4));

    // parse_strings safety clamping and invalid fallback
    const PsrConfig c2 = PsrConfig::parse_strings("bogus", "1.25", "1", "99", "-5", "-10");
    CHECK(!c2.enabled);
    CHECK(std::fabs(c2.tau - 0.45f) < 1e-7f); // invalid tau falls back to default 0.45
    CHECK(c2.protect_top == 2);               // clamped to floor 2
    CHECK(c2.max_replace == kPsrMaxReplaceCap);
    CHECK(c2.min_layer == 0);
    CHECK(c2.expert_bytes == 0);

    const PsrConfig c3 = PsrConfig::parse_strings("true", "-0.1", "0", "0", "2", "1024");
    CHECK(c3.enabled);
    CHECK(std::fabs(c3.tau - 0.45f) < 1e-7f);
    CHECK(c3.protect_top == 2);
    CHECK(c3.max_replace == 0);
    CHECK(c3.expert_bytes == 1024ULL);

    const PsrConfig c4 = PsrConfig::parse_strings("0", "0.0", "2", "2");
    CHECK(!c4.enabled);
    CHECK(std::fabs(c4.tau - 0.0f) < 1e-7f);

    // Live environment round-trip (unset => OFF by default)
    set_env_var("CHONK_FAST_PSR", nullptr);
    set_env_var("CHONK_FAST_PSR_TAU", nullptr);
    set_env_var("CHONK_FAST_PSR_PROTECT_TOP", nullptr);
    set_env_var("CHONK_FAST_PSR_MAX_REPLACE", nullptr);
    set_env_var("CHONK_FAST_PSR_MIN_LAYER", nullptr);
    set_env_var("CHONK_FAST_PSR_EXPERT_BYTES", nullptr);

    const PsrConfig env_def = PsrConfig::from_env();
    CHECK(!env_def.enabled);
    CHECK(std::fabs(env_def.tau - 0.45f) < 1e-7f);
    CHECK(env_def.protect_top == 2);
    CHECK(env_def.max_replace == 2);

    set_env_var("CHONK_FAST_PSR", "1");
    set_env_var("CHONK_FAST_PSR_TAU", "0.50");
    set_env_var("CHONK_FAST_PSR_PROTECT_TOP", "3");
    set_env_var("CHONK_FAST_PSR_MAX_REPLACE", "1");
    set_env_var("CHONK_FAST_PSR_EXPERT_BYTES", "3342336");

    const PsrConfig env_on = PsrConfig::from_env();
    CHECK(env_on.enabled);
    CHECK(std::fabs(env_on.tau - 0.50f) < 1e-7f);
    CHECK(env_on.protect_top == 3);
    CHECK(env_on.max_replace == 1);
    CHECK(env_on.expert_bytes == 3342336ULL);

    // Clean up env
    set_env_var("CHONK_FAST_PSR", nullptr);
    set_env_var("CHONK_FAST_PSR_TAU", nullptr);
    set_env_var("CHONK_FAST_PSR_PROTECT_TOP", nullptr);
    set_env_var("CHONK_FAST_PSR_MAX_REPLACE", nullptr);
    set_env_var("CHONK_FAST_PSR_EXPERT_BYTES", nullptr);

    std::printf("test_env_and_config_defaults: OK\n");
}

void test_off_by_default_identity() {
    const PsrConfig cfg; // enabled == false
    const int32_t in_ids[4]    = { 10, 20, 30, 40 };
    const float   in_probs[4]  = { 0.40f, 0.30f, 0.20f, 0.10f };
    int32_t       out_ids[4]   = { -1, -1, -1, -1 };
    float         out_probs[4] = { -1.0f, -1.0f, -1.0f, -1.0f };

    // All selected are cold, candidates are resident with high probs.
    std::vector<int32_t> slot_map(64, -1);
    slot_map[1] = 0;
    slot_map[2] = 1;
    const PsrSlotMapLookup lookup{ slot_map.data(), 64 };
    const PsrExpert cands[2] = { { 1, 0.10f }, { 2, 0.20f } };

    PsrStats stats;
    const int32_t rep = psr_select_tail(cfg, 4, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs, &stats, 3342336ULL);
    CHECK(rep == 0);
    CHECK(stats.calls == 1);
    CHECK(stats.candidates_checked == 0);
    CHECK(stats.tail_replaced == 0);
    CHECK(stats.bytes_saved_est == 0);
    for (int32_t i = 0; i < 4; ++i) {
        CHECK(out_ids[i] == in_ids[i]);
        CHECK(psr_float_bits(out_probs[i]) == psr_float_bits(in_probs[i]));
    }

    // Also verify PsrExpert struct overload identity when OFF.
    PsrExpert in_sel[4];
    PsrExpert out_sel[4];
    for (int32_t i = 0; i < 4; ++i) {
        in_sel[i] = { in_ids[i], in_probs[i] };
    }
    const int32_t rep2 = psr_select_tail(cfg, 4, in_sel, lookup, cands, 2, out_sel, &stats);
    CHECK(rep2 == 0);
    CHECK(stats.calls == 2);
    for (int32_t i = 0; i < 4; ++i) {
        CHECK(out_sel[i].id == in_ids[i]);
        CHECK(psr_float_bits(out_sel[i].prob) == psr_float_bits(in_probs[i]));
    }

    std::printf("test_off_by_default_identity: OK\n");
}

void test_top1_top2_never_replaced() {
    PsrConfig cfg;
    cfg.enabled     = true;
    cfg.tau         = 0.90f; // very loose
    cfg.protect_top = 0;     // attempt to bypass floor -> must enforce floor 2
    cfg.max_replace = 4;

    // Top-1 (id=5) and Top-2 (id=6) are COLD; tail (id=7, id=8) are RESIDENT.
    const int32_t in_ids[4]    = { 5, 6, 7, 8 };
    const float   in_probs[4]  = { 0.50f, 0.30f, 0.12f, 0.08f };
    int32_t       out_ids[4]   = {};
    float         out_probs[4] = {};

    std::vector<int32_t> slot_map(32, -1);
    slot_map[7]  = 0;
    slot_map[8]  = 1;
    slot_map[1]  = 2;
    slot_map[2]  = 3;
    const PsrSlotMapLookup lookup{ slot_map.data(), 32 };
    const PsrExpert cands[2] = { { 1, 0.50f }, { 2, 0.30f } };

    PsrStats stats;
    const int32_t rep = psr_select_tail(cfg, 4, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs, &stats);
    CHECK(rep == 0);
    CHECK(out_ids[0] == 5 && out_ids[1] == 6 && out_ids[2] == 7 && out_ids[3] == 8);
    CHECK(stats.candidates_checked == 0); // tail slots were both resident, top-2 never touched

    // Even when k == 2 and both are cold, zero replacements.
    const int32_t rep_k2 = psr_select_tail(cfg, 2, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs, &stats);
    CHECK(rep_k2 == 0);
    CHECK(out_ids[0] == 5 && out_ids[1] == 6);

    // When all 4 are cold, ONLY slots 2 and 3 can be replaced; top-1 (5) and top-2 (6) stay fixed.
    slot_map[7] = -1;
    slot_map[8] = -1;
    const int32_t rep_all = psr_select_tail(cfg, 4, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs, &stats);
    CHECK(rep_all == 2);
    CHECK(out_ids[0] == 5);
    CHECK(out_ids[1] == 6);
    CHECK(out_ids[3] == 1); // lightest tail gets highest-prob candidate (1, 0.50)
    CHECK(out_ids[2] == 2); // second tail gets next candidate (2, 0.30)

    // Higher protect_top = 3 protects rank 2 as well.
    cfg.protect_top = 3;
    const int32_t rep_p3 = psr_select_tail(cfg, 4, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs, &stats);
    CHECK(rep_p3 == 1);
    CHECK(out_ids[0] == 5);
    CHECK(out_ids[1] == 6);
    CHECK(out_ids[2] == 7); // protected!
    CHECK(out_ids[3] == 1); // replaced!

    std::printf("test_top1_top2_never_replaced: OK\n");
}

void test_cold_tail_threshold_and_true_prob_renorm() {
    // 1. Exact binary boundary: tau = 0.5, cold = 0.25 -> cutoff = 0.125 exactly.
    CHECK(psr_threshold_passes(0.25f, 0.125f, 0.5f));
    CHECK(!psr_threshold_passes(0.25f, 0.124999f, 0.5f));
    CHECK(!psr_threshold_passes(0.25f, 0.0f, 0.5f));
    CHECK(!psr_threshold_passes(0.25f, -0.1f, 0.5f));
    CHECK(!psr_threshold_passes(0.25f, std::numeric_limits<float>::quiet_NaN(), 0.5f));
    CHECK(!psr_threshold_passes(0.25f, 0.20f, 1.0f));
    CHECK(!psr_threshold_passes(0.25f, 0.20f, -0.01f));

    // 2. Default tau = 0.45 => cand_prob >= 0.55 * cold_prob.
    PsrConfig cfg;
    cfg.enabled     = true;
    cfg.tau         = 0.45f;
    cfg.protect_top = 2;
    cfg.max_replace = 2;

    // Selected top-4 (sum_old = 1.00):
    //   slot 0: id=0, prob=0.50 (resident)
    //   slot 1: id=1, prob=0.30 (cold, protected)
    //   slot 2: id=2, prob=0.12 (cold, cutoff = 0.55 * 0.12 = 0.066)
    //   slot 3: id=3, prob=0.08 (cold, cutoff = 0.55 * 0.08 = 0.044)
    const int32_t in_ids[4]   = { 0, 1, 2, 3 };
    const float   in_probs[4] = { 0.50f, 0.30f, 0.12f, 0.08f };
    int32_t       out_ids[4]  = {};
    float         out_probs[4] = {};

    std::vector<int32_t> slot_map(64, -1);
    slot_map[0]  = 0;
    slot_map[10] = 1; // prob 0.05 -> passes slot 3 (>= 0.044), fails slot 2 (< 0.066)
    slot_map[11] = 2; // prob 0.04 -> fails both (< 0.044)
    const PsrSlotMapLookup lookup{ slot_map.data(), 64 };
    const PsrExpert cands[2] = { { 11, 0.04f }, { 10, 0.05f } };

    PsrStats stats;
    const int32_t rep = psr_select_tail(cfg, 4, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs, &stats, 3342336ULL);
    CHECK(rep == 1);
    CHECK(out_ids[0] == 0 && out_ids[1] == 1 && out_ids[2] == 2 && out_ids[3] == 10);

    // Replaced expert 10 MUST receive its TRUE router probability (0.05), renormalized to sum_old = 1.00.
    // sum_raw = 0.50 + 0.30 + 0.12 + 0.05 = 0.97; scale = 1.00 / 0.97.
    const double sum_old = sum_probs(in_probs, 4);
    const double sum_new = sum_probs(out_probs, 4);
    CHECK(std::fabs(sum_new - sum_old) < 1e-6);
    const float expected_w0 = static_cast<float>(0.50 / 0.97);
    const float expected_w3 = static_cast<float>(0.05 / 0.97);
    CHECK(std::fabs(out_probs[0] - expected_w0) < 1e-6f);
    CHECK(std::fabs(out_probs[3] - expected_w3) < 1e-6f);
    // Verify weight ratio reflects candidate's true prob (0.05/0.50 = 0.10), NOT cold expert's old weight (0.08/0.50 = 0.16).
    CHECK(std::fabs((out_probs[3] / out_probs[0]) - (0.05f / 0.50f)) < 1e-6f);
    CHECK(std::fabs((out_probs[3] / out_probs[0]) - (0.08f / 0.50f)) > 0.05f);

    // 3. Non-unit top-k probability mass preservation (e.g., sum_old = 0.625).
    const int32_t in_ids_nu[4]   = { 0, 1, 2, 3 };
    const float   in_probs_nu[4] = { 0.30f, 0.175f, 0.10f, 0.05f }; // sum = 0.625
    slot_map[12] = 3;
    const PsrExpert cands_nu[2] = { { 10, 0.04f }, { 12, 0.06f } };
    // slot 3 (0.05, cutoff 0.0275) takes best candidate 12 (0.06).
    // slot 2 (0.10, cutoff 0.055) checks remaining candidate 10 (0.04 < 0.055) -> NOT replaced.
    const int32_t rep_nu = psr_select_tail(cfg, 4, in_ids_nu, in_probs_nu, lookup, cands_nu, 2, out_ids, out_probs);
    CHECK(rep_nu == 1);
    CHECK(out_ids[3] == 12 && out_ids[2] == 2);
    const double sum_old_nu = sum_probs(in_probs_nu, 4);
    const double sum_new_nu = sum_probs(out_probs, 4);
    CHECK(std::fabs(sum_old_nu - 0.625) < 1e-6);
    CHECK(std::fabs(sum_new_nu - sum_old_nu) < 1e-6);
    CHECK(std::fabs((out_probs[3] / out_probs[0]) - (0.06f / 0.30f)) < 1e-6f);

    // 4. max_replace = 2 cap with 4 cold tail slots (k = 6): only lightest 2 slots (5 and 4) replaced.
    const int32_t in_ids6[6]    = { 0, 1, 2, 3, 4, 5 };
    const float   in_probs6[6]  = { 0.35f, 0.25f, 0.15f, 0.10f, 0.08f, 0.07f };
    int32_t       out_ids6[6]   = {};
    float         out_probs6[6] = {};
    slot_map[20] = 4;
    slot_map[21] = 5;
    slot_map[22] = 6;
    slot_map[23] = 7;
    const PsrExpert cands6[4] = { { 20, 0.065f }, { 21, 0.064f }, { 22, 0.063f }, { 23, 0.062f } };
    const int32_t rep6 = psr_select_tail(cfg, 6, in_ids6, in_probs6, lookup, cands6, 4, out_ids6, out_probs6);
    CHECK(rep6 == 2);
    CHECK(out_ids6[0] == 0 && out_ids6[1] == 1);
    CHECK(out_ids6[2] == 2 && out_ids6[3] == 3); // untouched due to max_replace == 2
    CHECK(out_ids6[5] == 20);                    // lightest cold tail gets best candidate
    CHECK(out_ids6[4] == 21);                    // second lightest gets second best
    CHECK(std::fabs(sum_probs(out_probs6, 6) - sum_probs(in_probs6, 6)) < 1e-6);

    std::printf("test_cold_tail_threshold_and_true_prob_renorm: OK\n");
}

void test_zero_duplicates_bitmask_and_aliasing() {
    PsrConfig cfg;
    cfg.enabled     = true;
    cfg.tau         = 0.45f;
    cfg.protect_top = 2;
    cfg.max_replace = 2;

    // 256 experts using multi-word 64-bit bitmask (tests IDs > 64 and > 128).
    const int32_t n_expert = 256;
    std::vector<uint64_t> bits((n_expert + 63) / 64, 0);
    set_bit(bits, 10);  // already selected at rank 0
    set_bit(bits, 70);  // already selected at rank 2
    set_bit(bits, 150); // resident candidate
    set_bit(bits, 200); // resident candidate
    // id=180 is NOT resident!

    const PsrBitmaskLookup bm{ bits.data(), n_expert };

    const int32_t in_ids[5]    = { 10, 20, 70, 90, 110 };
    const float   in_probs[5]  = { 0.40f, 0.25f, 0.15f, 0.11f, 0.09f };
    // Resident: 10 (slot 0), 70 (slot 2). Cold: 20 (protected), 90 (slot 3), 110 (slot 4).

    const PsrExpert cands[9] = {
        { 10,  0.40f },                                     // already selected -> skip
        { 70,  0.15f },                                     // already selected -> skip
        { 180, 0.09f },                                     // NOT resident -> skip
        { -3,  0.09f },                                     // invalid negative ID -> skip
        { 150, std::numeric_limits<float>::quiet_NaN() },   // NaN prob -> skip
        { 150, 0.08f },                                     // valid resident
        { 150, 0.08f },                                     // duplicate entry of 150 -> must not be picked twice!
        { 200, 0.07f },                                     // valid resident
        { 200, 0.00f },                                     // zero prob -> skip
    };

    int32_t out_ids[5]   = {};
    float   out_probs[5] = {};
    const int32_t rep = psr_select_tail(cfg, 5, in_ids, in_probs, bm, cands, 9, out_ids, out_probs);
    CHECK(rep == 2);
    CHECK(out_ids[0] == 10 && out_ids[1] == 20 && out_ids[2] == 70);
    CHECK(out_ids[4] == 150);
    CHECK(out_ids[3] == 200);
    CHECK(has_unique_ids(out_ids, 5));
    CHECK(std::fabs(sum_probs(out_probs, 5) - sum_probs(in_probs, 5)) < 1e-6);

    // In-place aliasing check: out_ids == in_ids and out_probs == in_probs.
    int32_t alias_ids[5];
    float   alias_probs[5];
    std::memcpy(alias_ids, in_ids, sizeof(in_ids));
    std::memcpy(alias_probs, in_probs, sizeof(in_probs));
    const int32_t rep_alias = psr_select_tail(cfg, 5, alias_ids, alias_probs, bm, cands, 9, alias_ids, alias_probs);
    CHECK(rep_alias == rep);
    for (int32_t i = 0; i < 5; ++i) {
        CHECK(alias_ids[i] == out_ids[i]);
        CHECK(psr_float_bits(alias_probs[i]) == psr_float_bits(out_probs[i]));
    }

    // Dense overload equivalence check.
    std::vector<float> dense_probs(static_cast<size_t>(n_expert), 0.001f);
    dense_probs[10]  = 0.40f;
    dense_probs[20]  = 0.25f;
    dense_probs[70]  = 0.15f;
    dense_probs[90]  = 0.11f;
    dense_probs[110] = 0.09f;
    dense_probs[150] = 0.08f;
    dense_probs[180] = 0.09f; // cold
    dense_probs[200] = 0.07f;
    int32_t dense_ids[5]   = {};
    float   dense_out[5]   = {};
    const int32_t rep_dense = psr_select_tail_dense(cfg, 5, n_expert, in_ids, dense_probs.data(), bm, dense_ids, dense_out);
    CHECK(rep_dense == rep);
    for (int32_t i = 0; i < 5; ++i) {
        CHECK(dense_ids[i] == out_ids[i]);
        CHECK(psr_float_bits(dense_out[i]) == psr_float_bits(out_probs[i]));
    }

    std::printf("test_zero_duplicates_bitmask_and_aliasing: OK\n");
}

void test_deterministic_tie_breaking_and_permutations() {
    PsrConfig cfg;
    cfg.enabled     = true;
    cfg.tau         = 0.45f;
    cfg.protect_top = 2;
    cfg.max_replace = 2;

    const int32_t in_ids[4]   = { 100, 101, 102, 103 };
    const float   in_probs[4] = { 0.50f, 0.30f, 0.11f, 0.09f };

    std::vector<int32_t> slot_map(128, -1);
    slot_map[100] = 0;
    slot_map[101] = 1;
    slot_map[90]  = 2;
    slot_map[12]  = 3;
    slot_map[45]  = 4;
    slot_map[7]   = 5; // lower prob than the 3-way tie
    const PsrSlotMapLookup lookup{ slot_map.data(), 128 };

    // Three candidates tied at 0.08 (ids 90, 12, 45) plus one lower candidate (id 7, prob 0.075).
    // Deterministic rule: highest cand_prob, then lowest ID.
    // Slot 3 (lightest cold) MUST get id=12; slot 2 MUST get id=45; id=90 and id=7 remain unused.
    std::vector<PsrExpert> cands = {
        { 90, 0.08f },
        { 45, 0.08f },
        { 12, 0.08f },
        { 7,  0.075f },
    };

    std::vector<int> perm = { 0, 1, 2, 3 };
    int32_t ref_ids[4]   = {};
    float   ref_probs[4] = {};
    bool    have_ref     = false;

    do {
        PsrExpert ordered[4];
        for (int i = 0; i < 4; ++i) {
            ordered[i] = cands[static_cast<size_t>(perm[static_cast<size_t>(i)])];
        }
        int32_t out_ids[4]   = {};
        float   out_probs[4] = {};
        const int32_t rep = psr_select_tail(cfg, 4, in_ids, in_probs, lookup, ordered, 4, out_ids, out_probs);
        CHECK(rep == 2);
        CHECK(out_ids[0] == 100 && out_ids[1] == 101);
        CHECK(out_ids[3] == 12);
        CHECK(out_ids[2] == 45);
        CHECK(has_unique_ids(out_ids, 4));
        CHECK(std::fabs(sum_probs(out_probs, 4) - 1.0) < 1e-6);

        if (!have_ref) {
            std::memcpy(ref_ids, out_ids, sizeof(ref_ids));
            std::memcpy(ref_probs, out_probs, sizeof(ref_probs));
            have_ref = true;
        } else {
            for (int i = 0; i < 4; ++i) {
                CHECK(out_ids[i] == ref_ids[i]);
                CHECK(psr_float_bits(out_probs[i]) == psr_float_bits(ref_probs[i]));
            }
        }
    } while (std::next_permutation(perm.begin(), perm.end()));

    std::printf("test_deterministic_tie_breaking_and_permutations: OK\n");
}

void test_stats_and_fail_closed_edge_cases() {
    PsrConfig cfg;
    cfg.enabled      = true;
    cfg.tau          = 0.45f;
    cfg.protect_top  = 2;
    cfg.max_replace  = 2;
    cfg.expert_bytes = 3342336ULL;

    std::vector<int32_t> slot_map(32, -1);
    slot_map[0]  = 0;
    slot_map[1]  = 1;
    slot_map[10] = 2;
    slot_map[11] = 3;
    const PsrSlotMapLookup lookup{ slot_map.data(), 32 };
    const PsrExpert cands[2] = { { 10, 0.08f }, { 11, 0.07f } };

    const int32_t in_ids[4]   = { 0, 1, 2, 3 };
    const float   in_probs[4] = { 0.50f, 0.30f, 0.11f, 0.09f };
    int32_t       out_ids[4]  = {};
    float         out_probs[4] = {};

    PsrStats stats;
    // Call 1: replaces 2 cold tails using cfg.expert_bytes.
    CHECK(psr_select_tail(cfg, 4, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs, &stats) == 2);
    CHECK(stats.calls == 1);
    CHECK(stats.candidates_checked == 4); // 2 cold tail slots * 2 candidates
    CHECK(stats.tail_replaced == 2);
    CHECK(stats.bytes_saved_est == 2ULL * 3342336ULL);

    // Call 2: override expert_bytes explicitly.
    CHECK(psr_select_tail(cfg, 4, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs, &stats, 1000ULL) == 2);
    CHECK(stats.calls == 2);
    CHECK(stats.candidates_checked == 8);
    CHECK(stats.tail_replaced == 4);
    CHECK(stats.bytes_saved_est == 2ULL * 3342336ULL + 2000ULL);

    stats.reset();
    CHECK(stats.calls == 0 && stats.candidates_checked == 0 && stats.tail_replaced == 0 && stats.bytes_saved_est == 0);

    // Fail-closed: unsorted input probs
    const float unsorted_probs[4] = { 0.30f, 0.50f, 0.11f, 0.09f };
    CHECK(psr_select_tail(cfg, 4, in_ids, unsorted_probs, lookup, cands, 2, out_ids, out_probs) == 0);
    CHECK(out_ids[2] == 2 && out_ids[3] == 3);

    // Fail-closed: duplicate input IDs
    const int32_t dup_ids[4] = { 0, 1, 2, 2 };
    CHECK(psr_select_tail(cfg, 4, dup_ids, in_probs, lookup, cands, 2, out_ids, out_probs) == 0);

    // Fail-closed: negative input ID
    const int32_t neg_ids[4] = { 0, 1, -1, 3 };
    CHECK(psr_select_tail(cfg, 4, neg_ids, in_probs, lookup, cands, 2, out_ids, out_probs) == 0);

    // Fail-closed: NaN input prob
    const float nan_probs[4] = { 0.50f, 0.30f, std::numeric_limits<float>::quiet_NaN(), 0.09f };
    CHECK(psr_select_tail(cfg, 4, in_ids, nan_probs, lookup, cands, 2, out_ids, out_probs) == 0);

    // Fail-closed: zero total mass
    const float zero_probs[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    CHECK(psr_select_tail(cfg, 4, in_ids, zero_probs, lookup, cands, 2, out_ids, out_probs) == 0);

    // Fail-closed: invalid tau (NaN, negative, >= 1.0)
    PsrConfig bad_tau = cfg;
    bad_tau.tau = std::numeric_limits<float>::quiet_NaN();
    CHECK(psr_select_tail(bad_tau, 4, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs) == 0);
    bad_tau.tau = 1.0f;
    CHECK(psr_select_tail(bad_tau, 4, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs) == 0);
    bad_tau.tau = -0.2f;
    CHECK(psr_select_tail(bad_tau, 4, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs) == 0);

    // Fail-closed: null/empty candidates, invalid k
    CHECK(psr_select_tail(cfg, 4, in_ids, in_probs, lookup, nullptr, 0, out_ids, out_probs) == 0);
    CHECK(psr_select_tail(cfg, 0, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs) == 0);
    CHECK(psr_select_tail(cfg, kPsrMaxK + 1, in_ids, in_probs, lookup, cands, 2, out_ids, out_probs) == 0);

    std::printf("test_stats_and_fail_closed_edge_cases: OK\n");
}

void test_randomized_invariants() {
    std::mt19937 rng(20261224u);
    const int32_t n_expert = 128;
    const float   taus[5]  = { 0.20f, 0.35f, 0.45f, 0.50f, 0.65f };
    const int32_t ks[3]    = { 4, 8, 10 };

    uint64_t total_replaced = 0;

    for (int trial = 0; trial < 1000; ++trial) {
        const int32_t k = ks[trial % 3];
        PsrConfig cfg;
        cfg.enabled     = true;
        cfg.tau         = taus[trial % 5];
        cfg.protect_top = 2 + (trial % 2); // 2 or 3
        cfg.max_replace = 1 + (trial % 3); // 1, 2, or 3

        // Generate random positive router logits -> softmax probabilities.
        std::vector<float> probs(static_cast<size_t>(n_expert));
        double exp_sum = 0.0;
        std::normal_distribution<float> dist(0.0f, 1.5f);
        for (int32_t e = 0; e < n_expert; ++e) {
            const float v = std::exp(dist(rng));
            probs[static_cast<size_t>(e)] = v;
            exp_sum += static_cast<double>(v);
        }
        for (int32_t e = 0; e < n_expert; ++e) {
            probs[static_cast<size_t>(e)] = static_cast<float>(static_cast<double>(probs[static_cast<size_t>(e)]) / exp_sum);
        }

        // Exact top-k sorted descending (tie-break by lower ID).
        std::vector<int32_t> order(static_cast<size_t>(n_expert));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
            const float pa = probs[static_cast<size_t>(a)];
            const float pb = probs[static_cast<size_t>(b)];
            return pa > pb || (pa == pb && a < b);
        });

        std::vector<int32_t> in_ids(static_cast<size_t>(k));
        std::vector<float>   in_probs(static_cast<size_t>(k));
        for (int32_t i = 0; i < k; ++i) {
            in_ids[static_cast<size_t>(i)]   = order[static_cast<size_t>(i)];
            in_probs[static_cast<size_t>(i)] = probs[static_cast<size_t>(order[static_cast<size_t>(i)])];
        }

        // Random ~50% VRAM residency.
        std::vector<int32_t>  slot_map(static_cast<size_t>(n_expert), -1);
        std::vector<uint64_t> bits((n_expert + 63) / 64, 0);
        std::vector<PsrExpert> cands;
        for (int32_t e = 0; e < n_expert; ++e) {
            if ((rng() & 1u) != 0u) {
                slot_map[static_cast<size_t>(e)] = e;
                set_bit(bits, e);
                cands.push_back({ e, probs[static_cast<size_t>(e)] });
            }
        }
        std::shuffle(cands.begin(), cands.end(), rng);

        const PsrSlotMapLookup sm{ slot_map.data(), n_expert };
        const PsrBitmaskLookup bm{ bits.data(), n_expert };

        std::vector<int32_t> out_ids(static_cast<size_t>(k), -1);
        std::vector<float>   out_probs(static_cast<size_t>(k), 0.0f);
        std::vector<int32_t> dense_ids(static_cast<size_t>(k), -1);
        std::vector<float>   dense_probs(static_cast<size_t>(k), 0.0f);

        const int32_t rep = psr_select_tail(
            cfg, k, in_ids.data(), in_probs.data(), sm,
            cands.data(), static_cast<int32_t>(cands.size()),
            out_ids.data(), out_probs.data());

        const int32_t rep_dense = psr_select_tail_dense(
            cfg, k, n_expert, in_ids.data(), probs.data(), bm,
            dense_ids.data(), dense_probs.data());

        CHECK(rep == rep_dense);
        CHECK(rep >= 0 && rep <= cfg.max_replace);
        CHECK(has_unique_ids(out_ids.data(), k));

        // Exact equivalence between sparse candidate list and dense scan.
        for (int32_t i = 0; i < k; ++i) {
            CHECK(out_ids[static_cast<size_t>(i)] == dense_ids[static_cast<size_t>(i)]);
            CHECK(psr_float_bits(out_probs[static_cast<size_t>(i)]) == psr_float_bits(dense_probs[static_cast<size_t>(i)]));
        }

        // Top protect_top NEVER move.
        for (int32_t i = 0; i < cfg.protect_top; ++i) {
            CHECK(out_ids[static_cast<size_t>(i)] == in_ids[static_cast<size_t>(i)]);
        }

        // Verify mass preservation and true-probability ratios.
        const double s_old = sum_probs(in_probs.data(), k);
        const double s_new = sum_probs(out_probs.data(), k);
        CHECK(std::fabs(s_new - s_old) < 1e-6);

        int32_t changed = 0;
        for (int32_t i = 0; i < k; ++i) {
            const int32_t old_id = in_ids[static_cast<size_t>(i)];
            const int32_t new_id = out_ids[static_cast<size_t>(i)];
            if (new_id != old_id) {
                changed += 1;
                CHECK(i >= cfg.protect_top);
                CHECK(!sm(old_id));
                CHECK(sm(new_id));
                CHECK(psr_threshold_passes(probs[static_cast<size_t>(old_id)], probs[static_cast<size_t>(new_id)], cfg.tau));
            }
            // True probability proportionality relative to rank 0.
            const double expected_ratio = static_cast<double>(probs[static_cast<size_t>(new_id)]) /
                                          static_cast<double>(probs[static_cast<size_t>(out_ids[0])]);
            const double actual_ratio   = static_cast<double>(out_probs[static_cast<size_t>(i)]) /
                                          static_cast<double>(out_probs[0]);
            CHECK(std::fabs(actual_ratio - expected_ratio) < 1e-5);
        }
        CHECK(changed == rep);
        total_replaced += static_cast<uint64_t>(rep);
    }

    CHECK(total_replaced > 0); // ensure the randomized suite exercised real replacements
    std::printf("test_randomized_invariants: OK (1000 trials, total_replaced=%llu)\n",
        static_cast<unsigned long long>(total_replaced));
}

void test_router_guard() {
    const char * key = "CHONK_FAST_ALLOW_UNVERIFIED_ROUTER";
    for (const char * value : { "", "0", "true", "01", "1" }) {
        set_env_var(key, value);
        const bool opt_in = allow_unverified_router();
        CHECK(opt_in == (std::strcmp(value, "1") == 0));
        auto allowed = [&](uint32_t gate, bool biased, uint32_t groups, llm_arch arch = LLM_ARCH_UNKNOWN) {
            return fast_router_block_reason(arch, gate, biased, groups, opt_in) == nullptr;
        };
        CHECK(allowed(LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, false, 0));
        CHECK(allowed(LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, false, 1));
        CHECK(allowed(LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, true, 1) == opt_in);
        CHECK(allowed(LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, false, 2) == opt_in);
        CHECK(allowed(LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID, false, 1) == opt_in);
        CHECK(allowed(LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID, true, 1) == opt_in);
        CHECK(allowed(LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT, false, 1) == opt_in);
        CHECK(allowed(LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS, false, 1) == opt_in);
        CHECK(allowed(LLAMA_EXPERT_GATING_FUNC_TYPE_NONE, false, 1) == opt_in);

        auto biased_sigmoid = [&](llm_arch arch, uint32_t groups) {
            return fast_router_block_reason(arch, LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID, true, groups, opt_in);
        };
        CHECK(biased_sigmoid(LLM_ARCH_NEMOCHONK, 0) == nullptr);
        CHECK(biased_sigmoid(LLM_ARCH_NEMOCHONK, 1) == nullptr);
        CHECK(allowed(LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID, false, 1, LLM_ARCH_NEMOCHONK));
        CHECK(allowed(LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, true, 0, LLM_ARCH_NEMOCHONK) == opt_in);
        const char * grouped = biased_sigmoid(LLM_ARCH_NEMOCHONK, 2);
        CHECK(opt_in ? !grouped : grouped && std::strcmp(grouped, "n_expert_groups > 1") == 0);

        const char * hy = biased_sigmoid(LLM_ARCH_HY_V4_FLASH, 0);
        CHECK(opt_in ? !hy : hy && std::strcmp(hy, "exp_probs_b") == 0);
        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_GLM4_MOE, LLM_ARCH_GLM_DSA }) {
            CHECK((biased_sigmoid(arch, 1) == nullptr) == opt_in);
        }
    }
    set_env_var(key, nullptr);
}

void test_selection_scores() {
    PsrConfig cfg;
    cfg.enabled = true;
    cfg.tau = 0.35f;
    const int32_t ids[] = { 0, 1, 2 };
    const float probs[] = { 0.80f, 0.70f, 0.20f, 0.90f, 0.05f };
    float scores[] = { 0.80f, 0.70f, probs[2] + 0.20f, probs[3] - 0.80f, probs[4] + 0.30f };
    int32_t resident[] = { -1, -1, -1, 0, -1 };
    int32_t out[3];
    float scale;
    auto route = [&]() {
        return chonk_psr::route_row(cfg, 3, 5, ids, probs, resident, out, &scale, nullptr, scores);
    };
    CHECK(route() == 0 && out[2] == 2 && scale == 1.0f);
    resident[4] = 1;
    CHECK(route() == 1 && out[2] == 4);
    CHECK(std::fabs(scale - 1.70f / 1.55f) < 1e-6f);

    // CUDA uses the sparse candidate overload. Raw rank would incorrectly protect expert 2.
    const float inverted[] = { 0.01f, 0.70f, 0.20f, 0.90f, 0.05f };
    const PsrExpert candidates[] = { { 3, inverted[3] }, { 4, inverted[4] } };
    float weights[3];
    CHECK(psr_select_tail(cfg, 3, ids, inverted, PsrSlotMapLookup{ resident, 5 }, candidates, 2,
            out, weights, nullptr, 0, scores) == 1);
    CHECK(out[0] == 0 && out[1] == 1 && out[2] == 4);
    CHECK(std::fabs(weights[2] - 0.05f * 0.91f / 0.76f) < 1e-6f);

    scores[4] = -std::numeric_limits<float>::infinity();
    CHECK(route() == 0 && out[2] == 2);
    scores[4] = -0.01f;
    CHECK(route() == 0);
    scores[2] = -0.40f;
    scores[3] = -0.41f;
    scores[4] = -0.42f;
    CHECK(route() == 0 && out[2] == 2 && scale == 1.0f);
    CHECK(!psr_threshold_passes(-0.40f, -0.41f, cfg.tau));
    CHECK(!psr_threshold_passes(-0.40f, 0.01f, cfg.tau));
}

void test_router_bias_unsorted_rank_wrapper() {
    PsrConfig cfg;
    cfg.enabled     = true;
    cfg.tau         = 0.45f;
    cfg.protect_top = 2;
    cfg.max_replace = 2;

    const int32_t n_expert = 64;
    std::vector<float> probs(static_cast<size_t>(n_expert), 0.001f);
    // Biased router (exp_probs_b != nullptr) inverted ranks vs unbiased probs:
    //   selected_experts = { 10 (p=0.12), 20 (p=0.50), 30 (p=0.08), 40 (p=0.30) }
    // Sorted descending by unbiased probs: { 20 (0.50), 40 (0.30), 10 (0.12), 30 (0.08) }.
    probs[10] = 0.12f;
    probs[20] = 0.50f;
    probs[30] = 0.08f;
    probs[40] = 0.30f;
    probs[5]  = 0.07f;  // resident candidate: >= 0.55 * 0.12 (0.066) and >= 0.55 * 0.08 (0.044)
    probs[6]  = 0.05f;  // resident candidate: >= 0.55 * 0.08 (0.044), < 0.55 * 0.12 (0.066)

    const int32_t biased_ids[4] = { 10, 20, 30, 40 };

    // All 4 biased picks are cold (including unbiased top-2: 20 and 40); 5 and 6 are resident.
    std::vector<int32_t> slot_map(static_cast<size_t>(n_expert), -1);
    slot_map[5] = 0;
    slot_map[6] = 1;
    const PsrSlotMapLookup sm{ slot_map.data(), n_expert };

    // Confirm raw psr_select_tail_dense bails out on unsorted probs.
    int32_t raw_ids[4]   = {};
    float   raw_probs[4] = {};
    CHECK(psr_select_tail_dense(cfg, 4, n_expert, biased_ids, probs.data(), sm, raw_ids, raw_probs) == 0);

    // Confirm chonk_psr::route_row sorts by unbiased probs, protects top-2 (20, 40),
    // and replaces cold tail (30 -> 5, then 10 cannot take 6 since 0.05 < 0.066 -> stays 10).
    int32_t out_ids[4] = {};
    float   scale      = 0.0f;
    const int32_t rep = chonk_psr::route_row(cfg, 4, n_expert, biased_ids, probs.data(), slot_map.data(), out_ids, &scale);
    CHECK(rep == 1);
    CHECK(out_ids[0] == 20); // unbiased top-1 protected even though cold!
    CHECK(out_ids[1] == 40); // unbiased top-2 protected even though cold!
    CHECK(out_ids[2] == 10); // 6 (0.05) < 0.55 * 0.12 (0.066), so 10 stays
    CHECK(out_ids[3] == 5);  // lightest tail 30 (0.08) replaced by best resident 5 (0.07)
    CHECK(has_unique_ids(out_ids, 4));

    // Verify scale_weights preserves sum_old = 1.00 using substitute's true prob (0.07).
    // sum_raw = 0.50 + 0.30 + 0.12 + 0.07 = 0.99; scale = 1.00 / 0.99.
    CHECK(std::fabs(scale - static_cast<float>(1.0 / 0.99)) < 1e-6f);

    // Multi-token route_rows + scale_weights check (token 0 replaces 1, token 1 is identity).
    std::vector<int32_t> batch_ids = { 10, 20, 30, 40,  10, 20, 5, 40 };
    std::vector<float>   batch_probs(static_cast<size_t>(2 * n_expert));
    std::memcpy(batch_probs.data(), probs.data(), static_cast<size_t>(n_expert) * sizeof(float));
    std::memcpy(batch_probs.data() + n_expert, probs.data(), static_cast<size_t>(n_expert) * sizeof(float));
    // Make token 1's unbiased tail {10, 5} both resident -> identity must preserve exact biased_ids order!
    std::vector<int32_t> slot_map2 = slot_map;
    slot_map2[10] = 2; // now token 0 has 10 resident (only 30 cold -> rep=1), token 1 has 10 & 5 resident (rep=0)

    int32_t state[chonk_psr::n_state] = {};
    int32_t dst[2 * (4 + chonk_psr::n_extra)] = {};
    chonk_psr::route_rows(cfg, 4, n_expert, 2, batch_ids.data(), batch_probs.data(), slot_map2.data(), state, dst);
    CHECK(state[0] == 2); // 2 token calls
    CHECK(state[1] == 1); // 1 replacement total
    // Token 0 replaced 30 -> 5
    CHECK(dst[0] == 20 && dst[1] == 40 && dst[2] == 10 && dst[3] == 5);
    CHECK(dst[4 + 1] == 1);
    // Token 1 had 0 replacements -> original biased order { 10, 20, 5, 40 } preserved bit-exact and scale == 1.0f!
    const int32_t * row1 = dst + (4 + chonk_psr::n_extra);
    CHECK(row1[0] == 10 && row1[1] == 20 && row1[2] == 5 && row1[3] == 40);
    CHECK(psr_float_bits(chonk_psr::to_float(row1[4])) == psr_float_bits(1.0f));
    CHECK(row1[5] == 0);

    // Check scale_weights on both tokens.
    float raw_w[8] = {
        probs[dst[0]], probs[dst[1]], probs[dst[2]], probs[dst[3]],
        probs[row1[0]], probs[row1[1]], probs[row1[2]], probs[row1[3]],
    };
    float scaled_w[8] = {};
    chonk_psr::scale_weights(4, 2, raw_w, dst, scaled_w);
    CHECK(std::fabs(sum_probs(scaled_w, 4) - 1.0) < 1e-6);
    for (int i = 0; i < 4; ++i) {
        CHECK(psr_float_bits(scaled_w[4 + i]) == psr_float_bits(raw_w[4 + i]));
    }

    std::printf("test_router_bias_unsorted_rank_wrapper: OK\n");
}

} // namespace

int main() {
    test_env_and_config_defaults();
    test_off_by_default_identity();
    test_top1_top2_never_replaced();
    test_cold_tail_threshold_and_true_prob_renorm();
    test_zero_duplicates_bitmask_and_aliasing();
    test_deterministic_tie_breaking_and_permutations();
    test_stats_and_fail_closed_edge_cases();
    test_randomized_invariants();
    test_router_guard();
    test_selection_scores();
    test_router_bias_unsorted_rank_wrapper();
    std::printf("test-chonk-psr: ALL PASS (%d checks)\n", g_checks);
    return 0;
}
