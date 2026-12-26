// Wave D2 unit tests: LuckySpec CoPrune-Cost (CHONK_COPRUNE=1) + H-OPT Belady Eviction (CHONK_HOPT_BELADY=1).
// CPU-only, zero GPU dependency, pure ASCII + LF.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-chonk-coprune.h"
#include "ggml-chonk-psr.h"
#include "chonk/aeons-budget.h"
#include "chonk/coprune-policy.h"
#include "chonk/hopt-belady.h"
#include "chonk/host-tier.h"
#include "chonk/moe-cache-lru.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_pass;                                                              \
        } else {                                                                   \
            ++g_fail;                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);   \
        }                                                                          \
    } while (0)

#define CHECK_NEAR(a, b, eps, msg)                                                 \
    CHECK(std::fabs(double(a) - double(b)) <= double(eps), msg)

static void test_config_and_mutators() {
    // Default OFF and auto-tier lambda resolution.
    const chonk::CoPruneConfig def = chonk::CoPruneConfig::parse_strings(nullptr);
    CHECK(!def.enabled, "CoPrune default OFF");
    CHECK(def.b_miss == 0, "default budget is 0 (lambda-only)");
    CHECK(def.k_min == 2, "default k_min is 2");
    CHECK(def.min_layer == 2 && def.tail_protect == 2, "default boundary protection 2/2");
    CHECK_NEAR(def.effective_lambda(true),  0.20f, 1e-6f, "NVMe default lambda 0.20");
    CHECK_NEAR(def.effective_lambda(false), 0.50f, 1e-6f, "host-RAM default lambda 0.50");

    // Budget-only mode defaults lambda to 0.0 when CHONK_COPRUNE_LAMBDA is unset.
    const chonk::CoPruneConfig bud_only = chonk::CoPruneConfig::parse_strings("1", nullptr, "12", "1", "3", "4", "0.12");
    CHECK(bud_only.enabled, "CoPrune enabled=1 parsed");
    CHECK(bud_only.b_miss == 12, "budget parsed");
    CHECK(bud_only.k_min == 2, "k_min hard floor >= 2 enforced");
    CHECK_NEAR(bud_only.effective_lambda(true),  0.0f, 1e-6f, "budget-only NVMe lambda 0.0");
    CHECK_NEAR(bud_only.effective_lambda(false), 0.0f, 1e-6f, "budget-only host lambda 0.0");
    CHECK_NEAR(bud_only.effective_cost_host(), 0.12f, 1e-6f, "cost_host parsed");

    // Explicit lambda composes with budget.
    const chonk::CoPruneConfig both = chonk::CoPruneConfig::parse_strings("1", "0.35", "10", "3");
    CHECK(both.lambda_set && both.b_miss == 10 && both.k_min == 3, "explicit lambda + budget + k_min=3");
    CHECK_NEAR(both.effective_lambda(true),  0.35f, 1e-6f, "explicit lambda overrides NVMe default");
    CHECK_NEAR(both.effective_lambda(false), 0.35f, 1e-6f, "explicit lambda overrides host default");

    // RouteMutator precedence & Ostinato exclusion.
    CHECK(chonk::route_mutator(false, false, false) == chonk::RouteMutator::None, "RouteMutator::None");
    CHECK(chonk::route_mutator(false, true,  false) == chonk::RouteMutator::Psr, "RouteMutator::Psr");
    CHECK(chonk::route_mutator(false, true,  true)  == chonk::RouteMutator::CoPrune, "CoPrune wins over PSR");
    CHECK(chonk::route_mutator(true,  true,  true)  == chonk::RouteMutator::CacheBias, "CacheBias wins over CoPrune");
    CHECK(!chonk::allow_ostinato(chonk::RouteMutator::CoPrune), "Ostinato disabled when CoPrune active");

    // H-OPT Belady config default OFF.
    const chonk::HoptBeladyConfig hdef = chonk::HoptBeladyConfig::parse_strings(nullptr);
    CHECK(!hdef.enabled && hdef.horizon == 8, "H-OPT default OFF with horizon=8");
    const chonk::HoptBeladyConfig hon = chonk::HoptBeladyConfig::parse_strings("1", "16");
    CHECK(hon.enabled && hon.horizon == 16, "H-OPT enabled with horizon=16");
}

static void test_boundary_layers() {
    chonk::CoPruneConfig cfg;
    cfg.enabled      = true;
    cfg.min_layer    = 2;
    cfg.tail_protect = 2;

    // Standard 40-layer model (NemoChonk-95B).
    CHECK(!cfg.layer_allowed(0, 40) && !cfg.layer_allowed(1, 40), "first 2 layers exact");
    CHECK( cfg.layer_allowed(2, 40) &&  cfg.layer_allowed(37, 40), "interior layers eligible");
    CHECK(!cfg.layer_allowed(38, 40) && !cfg.layer_allowed(39, 40), "last 2 layers exact");

    // Looped GLM-5.4: max_phys = min(schedule.n_phys=78, n_layer_main=106) = 78; MTP layer 78 exact.
    const int32_t max_phys_glm = 78;
    CHECK(!cfg.layer_allowed(0, max_phys_glm) && !cfg.layer_allowed(1, max_phys_glm), "GLM first 2 exact");
    CHECK( cfg.layer_allowed(2, max_phys_glm) &&  cfg.layer_allowed(75, max_phys_glm), "GLM trunk interior eligible");
    CHECK(!cfg.layer_allowed(76, max_phys_glm) && !cfg.layer_allowed(77, max_phys_glm), "GLM tail 76/77 exact");
    CHECK(!cfg.layer_allowed(78, max_phys_glm), "GLM MTP layer 78 exact");
}

static void test_root_exact_and_identity_guards() {
    constexpr int32_t E = 16;
    constexpr int32_t k = 6;
    constexpr int32_t W = 3;

    std::vector<int32_t> ids = {
        0, 1, 2, 3, 4, 5,       // t=0 root (all cold NVMe)
        6, 7, 8, 9, 10, 11,     // t=1 spec
        6, 7, 12, 13, 14, 15,   // t=2 spec
    };
    std::vector<float> probs(W * E, 0.0f);
    const float row_p[k] = { 0.40f, 0.25f, 0.15f, 0.10f, 0.06f, 0.04f };
    for (int32_t t = 0; t < W; ++t) {
        for (int32_t j = 0; j < k; ++j) {
            probs[t * E + ids[t * k + j]] = row_p[j];
        }
    }
    std::vector<int32_t> tier_map(E, -1); // all NVMe cold

    chonk::CoPruneConfig cfg;
    cfg.enabled = false;
    std::vector<int32_t> out_ids(W * k, -99);
    std::vector<float>   out_scales(W, 0.0f);
    std::vector<uint64_t> out_masks(W, 0);
    std::vector<int32_t> out_pruned(W, -1);

    // OFF -> bit-exact identity.
    int32_t pruned = chonk::coprune_select_batch(
        cfg, W, k, E, ids.data(), probs.data(), tier_map.data(), 1.0f, 1e6f,
        out_ids.data(), out_scales.data(), out_masks.data(), out_pruned.data());
    CHECK(pruned == 0 && out_ids == ids, "CHONK_COPRUNE=0 is exact identity");
    CHECK(out_scales[0] == 1.0f && out_scales[1] == 1.0f && out_masks[1] == ((1ULL << k) - 1ULL),
          "OFF scales=1 and full masks");

    // W=1 -> exact identity even when enabled with huge lambda.
    cfg.enabled = true;
    cfg.b_miss  = 1;
    pruned = chonk::coprune_select_batch(
        cfg, 1, k, E, ids.data(), probs.data(), tier_map.data(), 1.0f, 1e6f,
        out_ids.data(), out_scales.data(), out_masks.data(), out_pruned.data());
    CHECK(pruned == 0 && out_scales[0] == 1.0f && out_masks[0] == ((1ULL << k) - 1ULL),
          "W=1 is exact identity");

    // W=3, extreme lambda=1e6 & B_miss=1: root token t=0 MUST stay 100% exact!
    chonk::CoPruneBatchStats bs;
    bs.reset();
    pruned = chonk::coprune_select_batch(
        cfg, W, k, E, ids.data(), probs.data(), tier_map.data(), 1.0f, 1e6f,
        out_ids.data(), out_scales.data(), out_masks.data(), out_pruned.data(), &bs);
    CHECK(pruned == 8, "all 8 optional NVMe experts pruned under extreme lambda");
    CHECK(bs.nvme_pruned == 8 && bs.slots_zeroed == 8, "accounting tracks 8 NVMe experts and 8 zeroed slots");
    bool root_exact = (out_scales[0] == 1.0f && out_masks[0] == ((1ULL << k) - 1ULL) && out_pruned[0] == 0);
    for (int32_t j = 0; j < k; ++j) {
        root_exact = root_exact && (out_ids[j] == ids[j]);
    }
    CHECK(root_exact, "root token t=0 is 100% exact regardless of B_miss/lambda");

    // Spec tokens t=1,2 keep only top-2 (6, 7), alias remaining 4 slots to 6.
    CHECK(out_pruned[1] == 4 && out_pruned[2] == 4, "spec tokens keep exact top k_min=2");
    CHECK(out_masks[1] == 0x3ULL && out_masks[2] == 0x3ULL, "keep_mask marks bits 0 and 1");
    for (int32_t j = 2; j < k; ++j) {
        CHECK(out_ids[1 * k + j] == 6 && out_ids[2 * k + j] == 6, "pruned slots aliased to kept_id[0]=6");
    }

    // Invalid NaN row -> safe identity fallback for whole batch.
    std::vector<float> bad_probs = probs;
    bad_probs[1 * E + 8] = std::numeric_limits<float>::quiet_NaN();
    pruned = chonk::coprune_select_batch(
        cfg, W, k, E, ids.data(), bad_probs.data(), tier_map.data(), 1.0f, 1e6f,
        out_ids.data(), out_scales.data(), out_masks.data(), out_pruned.data());
    CHECK(pruned == 0 && out_ids == ids && out_scales[1] == 1.0f && out_masks[1] == ((1ULL << k) - 1ULL),
          "NaN prob falls back to exact identity");
}

static void test_unbiased_kmin_with_bias_inversion() {
    // Simulate exp_probs_b != nullptr inverting slot order in selected_experts:
    // Slot 0..3 have LOW unbiased probs; slot 4 & 5 have HIGHEST unbiased probs (top-2 unbiased)!
    constexpr int32_t E = 16;
    constexpr int32_t k = 6;
    constexpr int32_t W = 2;

    std::vector<int32_t> ids = {
        0, 1, 2, 3, 4, 5,       // t=0 root
        10, 11, 12, 13, 14, 15, // t=1 biased order: 14 (slot 4) and 15 (slot 5) are TRUE unbiased top-2!
    };
    std::vector<float> probs(W * E, 0.0f);
    for (int32_t j = 0; j < k; ++j) {
        probs[0 * E + j] = 0.20f - 0.02f * j;
    }
    probs[1 * E + 10] = 0.03f; // slot 0 (biased high, unbiased low)
    probs[1 * E + 11] = 0.05f; // slot 1
    probs[1 * E + 12] = 0.07f; // slot 2
    probs[1 * E + 13] = 0.10f; // slot 3
    probs[1 * E + 14] = 0.30f; // slot 4 (unbiased rank 1)
    probs[1 * E + 15] = 0.45f; // slot 5 (unbiased rank 0 -> kept_id[0] = 15!)

    std::vector<int32_t> tier_map(E, -1); // all cold
    chonk::CoPruneConfig cfg;
    cfg.enabled = true;
    cfg.k_min   = 2;

    std::vector<int32_t>  out_ids(W * k);
    std::vector<float>    out_scales(W);
    std::vector<uint64_t> out_masks(W);
    std::vector<int32_t>  out_pruned(W);

    const int32_t pruned = chonk::coprune_select_batch(
        cfg, W, k, E, ids.data(), probs.data(), tier_map.data(), 1.0f, 1e6f,
        out_ids.data(), out_scales.data(), out_masks.data(), out_pruned.data());

    CHECK(pruned == 4 && out_pruned[1] == 4, "4 biased-high/unbiased-low slots pruned");
    // Kept slots MUST be slot 4 (id=14) and slot 5 (id=15); pruned slots 0..3 aliased to kept_id[0]=15!
    CHECK(out_masks[1] == ((1ULL << 4) | (1ULL << 5)), "keep_mask preserves unbiased top-2 at original slots 4,5");
    CHECK(out_ids[1 * k + 4] == 14 && out_ids[1 * k + 5] == 15, "unbiased top-2 experts 14 and 15 protected");
    for (int32_t j = 0; j < 4; ++j) {
        CHECK(out_ids[1 * k + j] == 15, "pruned slots 0..3 aliased to true unbiased top-1 expert 15");
    }
    const float expected_scale = (0.03f + 0.05f + 0.07f + 0.10f + 0.30f + 0.45f) / (0.30f + 0.45f);
    CHECK_NEAR(out_scales[1], expected_scale, 1e-5f, "renorm scale equals sum_old / sum_kept");
}

static void test_three_tier_cost_and_budget_lambda_compose() {
    // 3-tier cost preference: VRAM (>=0, c=0.0) < HostTier (-2, c=0.15) < NVMe (-1, c=1.0).
    constexpr int32_t E = 16;
    constexpr int32_t k = 6;
    constexpr int32_t W = 2;

    // t=0 root uses {0..5} (all in VRAM -> 0 mandatory misses).
    // t=1 spec uses:
    //   top-2 mandatory: 6 (VRAM), 7 (VRAM)
    //   optional experts with IDENTICAL benefit = 0.10f:
    //     8  -> VRAM     (map=5,  c=0.00 -> free, mandatory!)
    //     9  -> HostTier (map=-2, c=0.15 -> score = 0.6667)
    //     10 -> HostTier (map=-2, c=0.15 -> score = 0.6667, higher ID tie-break after 9)
    //     11 -> NVMe     (map=-1, c=1.00 -> score = 0.1000)
    std::vector<int32_t> ids = {
        0, 1, 2, 3, 4, 5,
        6, 7, 8, 9, 10, 11,
    };
    std::vector<float> probs(W * E, 0.0f);
    for (int32_t j = 0; j < k; ++j) {
        probs[0 * E + j] = 1.0f / k;
    }
    probs[1 * E + 6]  = 0.35f;
    probs[1 * E + 7]  = 0.25f;
    probs[1 * E + 8]  = 0.10f; // VRAM
    probs[1 * E + 9]  = 0.10f; // HostTier
    probs[1 * E + 10] = 0.10f; // HostTier
    probs[1 * E + 11] = 0.10f; // NVMe

    std::vector<int32_t> tier_map(E, -1);
    for (int32_t e = 0; e <= 8; ++e) {
        tier_map[e] = e; // VRAM resident
    }
    tier_map[9]  = -2; // HostTier
    tier_map[10] = -2; // HostTier
    tier_map[11] = -1; // NVMe

    std::vector<int32_t>  out_ids(W * k);
    std::vector<float>    out_scales(W);
    std::vector<uint64_t> out_masks(W);
    std::vector<int32_t>  out_pruned(W);

    // Case 1: lambda = 0.20, B_miss = 0 (lambda-only):
    //   8 (VRAM) kept free; 9 & 10 (HostTier, score=0.667 >= 0.20) kept; 11 (NVMe, score=0.10 < 0.20) PRUNED!
    chonk::CoPruneConfig cfg;
    cfg.enabled   = true;
    cfg.k_min     = 2;
    cfg.cost_host = 0.15f;
    cfg.b_miss    = 0;

    int32_t pruned = chonk::coprune_select_batch(
        cfg, W, k, E, ids.data(), probs.data(), tier_map.data(), 1.0f, 0.20f,
        out_ids.data(), out_scales.data(), out_masks.data(), out_pruned.data());
    CHECK(pruned == 1, "lambda=0.20 prunes NVMe (11) while keeping VRAM (8) and HostTier (9,10)");
    CHECK(out_masks[1] == 0x1FULL, "slots 0..4 kept, slot 5 (NVMe 11) zeroed");
    CHECK(out_ids[1 * k + 5] == 6, "NVMe slot 5 aliased to kept_id[0]=6");

    // Case 2: B_miss = 1, lambda = 0.0 (budget-only):
    //   VRAM hits (0..8) do NOT count against B_miss! So 1 non-VRAM expert may be kept -> HostTier 9 wins
    //   over HostTier 10 (lower ID tie-break) and strictly over NVMe 11 (higher score).
    cfg.b_miss = 1;
    pruned = chonk::coprune_select_batch(
        cfg, W, k, E, ids.data(), probs.data(), tier_map.data(), 1.0f, 0.0f,
        out_ids.data(), out_scales.data(), out_masks.data(), out_pruned.data());
    CHECK(pruned == 2, "B_miss=1 keeps 1 paid HostTier expert (9), prunes 10 & 11");
    CHECK(out_masks[1] == 0x0FULL, "VRAM (6,7,8) + HostTier (9) kept; 10 and 11 pruned");

    // Case 3: Composability B_miss = 3 + lambda = 0.20:
    //   Even though B_miss=3 allows all 3 paid experts, lambda=0.20 STILL prunes NVMe (11)!
    cfg.b_miss = 3;
    pruned = chonk::coprune_select_batch(
        cfg, W, k, E, ids.data(), probs.data(), tier_map.data(), 1.0f, 0.20f,
        out_ids.data(), out_scales.data(), out_masks.data(), out_pruned.data());
    CHECK(pruned == 1 && out_masks[1] == 0x1FULL, "B_miss=3 + lambda=0.20 composes both constraints");
}

static void test_selection_scores() {
    constexpr int k = 4, E = 8, W = 2;
    const int32_t ids[] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    const int32_t tiers[] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    const float probs[] = { 0.4f, 0.3f, 0.2f, 0.1f, 0, 0, 0, 0,
                            0, 0, 0, 0, 0.20f, 0.10f, 0.05f, 0.90f };
    float scores[] = { 0.4f, 0.3f, 0.2f, 0.1f, 0, 0, 0, 0,
                       0, 0, 0, 0, probs[12] + 0.20f, 0.38f, 0.35f, probs[15] - 0.80f };
    chonk::CoPruneConfig cfg;
    cfg.enabled = true;
    int32_t rows[W * (k + chonk_coprune::n_extra)];
    const int32_t * row = rows + k + chonk_coprune::n_extra;
    auto prune = [&](float lambda) {
        chonk_coprune::coprune_rows(cfg, k, E, W, 1.0f, lambda, ids, probs, tiers, nullptr, rows, scores);
        return chonk_coprune::unpack_mask(row[k + 2], row[k + 3]);
    };
    CHECK(prune(0.50f) == 3, "protect adjusted top two despite raw rank inversion");
    CHECK(prune(0.30f) == 7, "keep 0.35 benefit and prune suppressed 0.10");
    CHECK_NEAR(chonk_coprune::to_float(row[k]), 1.25f / 0.35f, 1e-6f, "scale preserves raw probability mass");
    scores[15] = -0.10f;
    CHECK(prune(0.30f) == 15 && chonk_coprune::to_float(row[k]) == 1.0f, "negative benefit leaves batch intact");
}

static void test_biased_cooperation_graph() {
    constexpr int k = 3, E = 8, W = 2;
    const float raw[W * E] = {
        0.80f, 0.70f, 0.20f, 0.90f, 0.05f, 0, 0, 0,
        0, 0, 0, 0, 0, 0.10f, 0.09f, 0.90f,
    };
    const float bias[W * E] = {
        0, 0, 0.20f, -0.80f, 0.30f, 0, 0, 0,
        0, 0, 0, 0, 0, 0.50f, 0.40f, -0.80f,
    };
    const int32_t tiers[E] = { -1, -1, -1, 0, 1, -1, -1, -1 };
    ggml_context * ctx = ggml_init({ 4u * 1024u * 1024u, nullptr, false });
    auto * probs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, W);
    auto * delta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, W);
    auto * snap  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, E);
    std::memcpy(probs->data, raw, sizeof(raw));
    std::memcpy(delta->data, bias, sizeof(bias));
    std::memcpy(snap->data, tiers, sizeof(tiers));
    auto * scores = ggml_add(ctx, probs, delta);
    auto * ids = ggml_argsort_top_k(ctx, scores, k);
    auto * cs = ggml_set_zero(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, chonk_coprune::n_state));
    auto * ps = ggml_set_zero(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, chonk_psr::n_state));
    chonk::CoPruneConfig ccfg;
    chonk::PsrConfig pcfg;
    ccfg.enabled = pcfg.enabled = true;
    pcfg.tau = 0.35f;
    auto * cp = chonk_coprune::build(ctx, ccfg, 0, 0.30f, 1.0f, ids, probs, snap, cs, scores);
    auto * pr = chonk_psr::build(ctx, pcfg, 0, chonk_coprune::ids_view(ctx, cp), probs, snap, ps, scores);
    CHECK(chonk_coprune::op_valid(cp) && chonk_psr::op_valid(pr), "both score inputs valid");
    auto * w = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, E, W), chonk_psr::ids_view(ctx, pr));
    w = chonk_coprune::build_scale(ctx, w, cp, true);
    w = chonk_psr::build_scale(ctx, w, pr);
    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, w);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "biased cooperation graph runs");
    const auto * weights = static_cast<const float *>(w->data);
    CHECK(static_cast<const int32_t *>(pr->data)[2] == 4, "PSR picks close adjusted candidate over suppressed expert");
    CHECK_NEAR(weights[2], 0.05f * 1.70f / 1.55f, 1e-6f, "PSR scales true candidate probability");
    CHECK_NEAR(weights[3], 0.10f * 1.09f / 0.19f, 1e-6f, "CoPrune scales protected raw weight");
    CHECK(weights[5] == 0.0f, "CoPrune masks high raw, low score expert before PSR");
    ggml_free(ctx);
}

static void test_ggml_cpu_graph_pre_norm_w_and_renorm() {
    // End-to-end CPU ggml graph verification of BOTH norm_w=true and norm_w=false paths!
    constexpr int32_t E = 16;
    constexpr int32_t k = 6;
    constexpr int32_t W = 3;
    constexpr int32_t n_layer = 4;
    constexpr int32_t il = 2;

    std::vector<int32_t> h_ids = {
        0, 1, 2, 3, 4, 5,       // t=0 root
        6, 7, 8, 9, 10, 11,     // t=1 spec (6,7 top-2 kept; 8..11 NVMe pruned)
        6, 7, 12, 13, 14, 15,   // t=2 spec (6,7 top-2 kept; 12..15 NVMe pruned)
    };
    std::vector<float> h_probs(W * E, 0.0f);
    const float raw_p[k] = { 0.30f, 0.20f, 0.12f, 0.08f, 0.06f, 0.04f }; // sum_old = 0.80f (intentionally != 1.0!)
    for (int32_t t = 0; t < W; ++t) {
        for (int32_t j = 0; j < k; ++j) {
            h_probs[t * E + h_ids[t * k + j]] = raw_p[j];
        }
    }
    std::vector<int32_t> h_snap(n_layer * E, -1); // all NVMe
    std::vector<int32_t> h_state(n_layer * chonk_coprune::n_state, 0);

    chonk::CoPruneConfig cfg;
    cfg.enabled = true;
    cfg.k_min   = 2;
    cfg.b_miss  = 0;

    for (bool norm_w : { false, true }) {
        std::fill(h_state.begin(), h_state.end(), 0);

        ggml_init_params params = { 16u * 1024u * 1024u, nullptr, false };
        ggml_context * ctx = ggml_init(params);
        CHECK(ctx != nullptr, "ggml_init succeeded");

        ggml_tensor * t_ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, W);
        ggml_tensor * t_probs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, W);
        ggml_tensor * t_snap  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, E, n_layer);
        ggml_tensor * t_state = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, chonk_coprune::n_state, n_layer);
        std::memcpy(t_ids->data,   h_ids.data(),   h_ids.size() * sizeof(int32_t));
        std::memcpy(t_probs->data, h_probs.data(), h_probs.size() * sizeof(float));
        std::memcpy(t_snap->data,  h_snap.data(),  h_snap.size() * sizeof(int32_t));
        std::memcpy(t_state->data, h_state.data(), h_state.size() * sizeof(int32_t));

        ggml_tensor * cp_op = chonk_coprune::build(ctx, cfg, il, 1.0f, 1.0f, t_ids, t_probs, t_snap, t_state);
        CHECK(chonk_coprune::op_valid(cp_op), "coprune op_valid");

        ggml_tensor * sel   = chonk_coprune::ids_view(ctx, cp_op);
        ggml_tensor * p3d   = ggml_reshape_3d(ctx, t_probs, 1, E, W);
        ggml_tensor * w     = ggml_get_rows(ctx, p3d, sel); // [1, k, W] -- pruned slots hold probs[t, kept_id[0]]!
        // Mandatory pre-norm_w masking + optional scaling (apply_scale = !norm_w):
        w = chonk_coprune::build_scale(ctx, w, cp_op, /*apply_scale=*/ !norm_w);
        CHECK(chonk_coprune::scale_op_valid(w), "coprune scale_op_valid");

        if (norm_w) {
            w = ggml_reshape_2d(ctx, w, k, W);
            ggml_tensor * w_sum = ggml_sum_rows(ctx, w);
            w = ggml_div(ctx, w, w_sum);
            w = ggml_reshape_3d(ctx, w, 1, k, W);
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, w);
        ggml_graph_compute_with_ctx(ctx, gf, 1);

        const float * out_w = static_cast<const float *>(w->data);
        // Verify root token t=0 weights:
        float sum0 = 0.0f;
        for (int32_t j = 0; j < k; ++j) {
            sum0 += out_w[j];
            const float exp_w0 = norm_w ? (raw_p[j] / 0.80f) : raw_p[j];
            CHECK_NEAR(out_w[j], exp_w0, 1e-5f, norm_w ? "root t=0 exact (norm_w=true)" : "root t=0 exact (norm_w=false)");
        }
        CHECK_NEAR(sum0, norm_w ? 1.0f : 0.80f, 1e-5f, "root t=0 weight sum exact");

        // Verify spec tokens t=1,2: slots 2..5 MUST be exact 0.0f (no double-counting of kept_id[0]!),
        // and slots 0..1 renormalized to sum_old (0.80) when norm_w=false or 1.0 when norm_w=true!
        for (int32_t t = 1; t < W; ++t) {
            const float * wt = out_w + t * k;
            const float target_sum = norm_w ? 1.0f : 0.80f;
            const float exp0 = raw_p[0] * (target_sum / (raw_p[0] + raw_p[1]));
            const float exp1 = raw_p[1] * (target_sum / (raw_p[0] + raw_p[1]));
            CHECK_NEAR(wt[0], exp0, 1e-5f, "spec kept slot 0 renormalized");
            CHECK_NEAR(wt[1], exp1, 1e-5f, "spec kept slot 1 renormalized");
            for (int32_t j = 2; j < k; ++j) {
                CHECK(wt[j] == 0.0f, "pruned aliased slot has exact 0.0f weight (no double count)");
            }
            CHECK_NEAR(wt[0] + wt[1], target_sum, 1e-5f, "spec kept weight sum matches target mass");
        }

        // Verify per-layer accounting state[il]:
        const int32_t * st = static_cast<const int32_t *>(t_state->data) + il * chonk_coprune::n_state;
        CHECK(st[0] == 1 && st[1] == 8 && st[2] == 8 && st[3] == 8, "per-layer coprune state counters exact");

        ggml_free(ctx);
    }
}

static void test_host_tier_flat_residency_and_hopt() {
    // Verify HostTier O(1) flat per-(phys_layer, expert) residency counter + zero mutation on query,
    // plus H-OPT Belady furthest-next-use eviction ordering in HostTier.
    chonk::VisitSchedule sched;
    sched.n_phys = 2;
    sched.steps.push_back({ 0, 0, 0, -1, true });
    sched.steps.push_back({ 1, 1, 0, -1, true });

    ggml_tensor t_gate = {};
    ggml_tensor t_up   = {};
    ggml_tensor t_down = {};
    t_gate.ne[2] = 16; t_gate.nb[2] = 4096;
    t_up.ne[2]   = 16; t_up.nb[2]   = 4096;
    t_down.ne[2] = 16; t_down.nb[2] = 4096;

    chonk::HostTier::RowDesc rd;
    rd.phys_layer            = 0;
    rd.unpinned_expert_bytes = 3 * 4096;
    rd.max_tensor_stride     = 4096;
    rd.n_unpinned_tensors    = 3;
    rd.tensor_strides        = { 4096, 4096, 4096 };
    rd.tensors               = { &t_gate, &t_up, &t_down };

    chonk::HostTier::Options opts;
    opts.policy   = chonk::HostTierPolicy::S3Fifo;
    opts.n_expert = 16;

    // 4 slots of 4096 bytes each (16 KiB)
    chonk::HostTier ht(sched, { rd }, 2, 4 * 4096, nullptr, opts);
    CHECK(ht.active() && ht.stats().n_slots == 4, "HostTier initialized with 4 slots");

    // Stage + complete 2 of 3 tensors for expert 5 -> contains=true for those 2, has_full_expert=false.
    uint8_t * dst = nullptr;
    int32_t h0 = ht.stage(&t_gate, 5, 4096, dst);
    CHECK(h0 >= 0 && !ht.contains(&t_gate, 5), "staging slot not yet resident");
    ht.complete(h0, true);
    int32_t h1 = ht.stage(&t_up, 5, 4096, dst);
    ht.complete(h1, true);
    CHECK(ht.contains(&t_gate, 5) && ht.contains(&t_up, 5) && !ht.contains(&t_down, 5),
          "contains() accurate per tensor");
    CHECK(!ht.has_full_expert(0, 5), "2/3 tensors is NOT full expert");
    CHECK(ht.stats().lookups == 0, "contains/has_full_expert do NOT mutate lookup stats");

    // Complete 3rd tensor -> has_full_expert becomes true!
    int32_t h2 = ht.stage(&t_down, 5, 4096, dst);
    ht.complete(h2, true);
    CHECK(ht.has_full_expert(0, 5), "3/3 tensors -> has_full_expert(0, 5) == true");
    CHECK(ht.stats().lookups == 0, "still zero lookup side-effects");

    // Stage expert 7 gate into 4th slot, then test H-OPT Belady eviction on HostTier!
    ht.begin_layer(2);
    int32_t h3 = ht.stage(&t_gate, 7, 4096, dst);
    ht.complete(h3, true);
    CHECK(ht.stats().n_valid == 4, "all 4 HostTier slots occupied");

    // Set H-OPT hints: expert 5 has next_use = 1 (imminent), expert 7 has next_use = 255 (unpredicted).
    chonk::HoptBeladyHints hints;
    hints.init(2, 16, true, 8);
    hints.set_distance(0, 5, 1);
    ht.set_hopt_hints(0, &hints);

    // Advance epoch so all 4 slots are eligible for eviction, then stage expert 9:
    // H-OPT Belady MUST evict expert 7 (dist=255) instead of any of expert 5's tensors (dist=1)!
    ht.begin_layer(3);
    int32_t h4 = ht.stage(&t_gate, 9, 4096, dst);
    CHECK(h4 >= 0, "HostTier H-OPT stage succeeded");
    ht.complete(h4, true);
    CHECK(ht.has_full_expert(0, 5), "H-OPT protected dist=1 expert 5 in HostTier");
    CHECK(!ht.contains(&t_gate, 7), "H-OPT evicted dist=INF expert 7 in HostTier");

    // Invalidating 1 tensor of expert 5 drops has_full_expert back to false.
    CHECK(ht.invalidate(&t_up, 5), "invalidate succeeded");
    CHECK(!ht.has_full_expert(0, 5), "has_full_expert decrements to false on invalidate");
}

static void test_hopt_belady_lru_eviction() {
    // Test H-OPT Belady furthest-next-use victim ordering across all 4 moe_cache_lru policies
    // while strictly respecting SLOT_PINNED, cycle_pin, and n_dyn_free().
    for (int policy = 0; policy < 4; ++policy) {
        chonk::moe_cache_lru lru;
        lru.init(2, 16, 4, policy);
        std::vector<int32_t> m0(16, 4), m1(16, 4);
        lru.slot_map = { m0.data(), m1.data() };

        chonk::HoptBeladyHints hints;
        hints.init(2, 16, true, 8);
        lru.hopt_hints = &hints;

        auto step = [&](int32_t row, const std::vector<int32_t> & ids) {
            std::vector<chonk::moe_cache_lru::fill> fills, cpu;
            size_t hits = 0;
            return lru.plan(row, ids.data(), ids.size(), 1, (int32_t) ids.size(), 0,
                [](size_t) -> size_t { return 0; }, fills, cpu, hits);
        };

        // Fill all 4 slots on layer 0 with experts {0, 1, 2, 3}.
        CHECK(step(0, { 0, 1, 2, 3 }), "initial fill of 4 slots");
        // Make expert 3 very hot (high CRF) and expert 0 cold (oldest), then assign Belady distances:
        //   0 -> dist = 1   (imminent next use -> MUST survive!)
        //   1 -> dist = 3   (medium)
        //   2 -> dist = 6   (furthest predicted)
        //   3 -> dist = INF (unpredicted -> MUST be evicted first despite highest CRF!)
        for (int r = 0; r < 5; ++r) {
            CHECK(step(0, { 3 }), "boost CRF of expert 3");
        }
        hints.set_distance(0, 0, 1);
        hints.set_distance(0, 1, 3);
        hints.set_distance(0, 2, 6);
        // expert 3 remains kHoptDistInf (255).

        // Request new expert 4 on layer 1 -> must evict expert 3 (dist=255)!
        CHECK(step(1, { 4 }), "miss expert 4 evicts dist=INF expert 3");
        CHECK(m0[3] == 4, "dist=INF expert 3 evicted first despite hot CRF");
        CHECK(m0[0] < 4 && m0[1] < 4 && m0[2] < 4, "predicted experts 0,1,2 survived");

        // Request new expert 5 on layer 1 -> among {0(d=1), 1(d=3), 2(d=6), 4(d=255)},
        // set 4 to dist=2 so all 4 are predicted; furthest is expert 2 (d=6)!
        hints.set_distance(1, 4, 2);
        CHECK(step(1, { 5 }), "miss expert 5 evicts furthest predicted expert 2 (d=6)");
        CHECK(m0[2] == 4, "furthest predicted expert 2 (d=6) evicted");
        CHECK(m0[0] < 4 && m0[1] < 4 && m1[4] < 4, "nearer experts (d=1,2,3) survived");

        // Verify SLOT_PINNED and cycle_pin immunity even when dist == INF!
        hints.clear();
        lru.dyn_floor = 1;
        CHECK(lru.pin_resident(m0[0]), "Ostinato pin expert 0");
        lru.set_cycle_pin(m0[1], true);
        CHECK(lru.n_pinned == 1 && lru.n_cycle_pinned == 1 && lru.n_dyn_free() == 2,
              "AeonsBudget slot counts intact with H-OPT");
        // Put dist=1 on remaining dynamic slots {1:4, 1:5}, leave pinned/cycle_pinned at dist=INF:
        hints.set_distance(1, 4, 1);
        hints.set_distance(1, 5, 2);
        CHECK(step(1, { 6 }), "evict dynamic expert 5 (d=2), NEVER pinned/cycle_pinned");
        CHECK(m0[0] < 4 && m0[1] < 4, "SLOT_PINNED and cycle_pin strictly respected");
        CHECK(m1[5] == 4 && lru.cycle_pin_broken == 0, "cycle_pin_broken remains 0");
        CHECK(lru.hopt_belady_evicts >= 3, "hopt_belady_evicts counter incremented");
    }

    // Verify looped Cycle-1 -> Cycle-2 record_verify_window + age_layer lifecycle.
    chonk::HoptBeladyHints h;
    h.init(4, 16, true, 8);
    const int32_t win[6] = { 2, 5, 9,  2, 7, 11 }; // W=2, k=3; expert 2 repeats across tokens
    h.record_verify_window(1, win, 2, 3, /*looped_c1_to_c2=*/ true);
    CHECK(h.distance(1, 2) == 1 && h.distance(1, 11) == 1, "looped C1->C2 sets all active experts to dist=1");
    h.age_layer(1, 1);
    CHECK(h.distance(1, 2) == chonk::kHoptDistInf && h.distance(1, 11) == chonk::kHoptDistInf,
          "age_layer expires consumed dist=1 hints to INF");

    // Speculative verify window (non-looped): repeated expert 2 gets dist=1, trailing spec gets dist=t.
    h.record_verify_window(2, win, 2, 3, /*looped_c1_to_c2=*/ false);
    CHECK(h.distance(2, 2) == 1, "repeated expert across spec window gets dist=1");
    CHECK(h.distance(2, 5) == 2, "root-only expert gets dist=2");
    CHECK(h.distance(2, 7) == 1, "spec t=1 expert gets dist=1");
}

static void test_hopt_belady_aging_and_loop_weight() {
    // 1. HostTier H-OPT Belady: verify zombie-freq aging fix (once-hit / looped slots age cleanly
    //    and are evicted once cold instead of sticking permanently at freq >= 1).
    {
        chonk::VisitSchedule sched;
        sched.n_phys      = 4;
        sched.loop_start  = 1;
        sched.loop_end    = 3;
        sched.loop_cycles = 2;
        sched.steps.push_back({ 0, 0, 0, -1, true });
        sched.steps.push_back({ 1, 1, 0, -1, true });
        sched.steps.push_back({ 2, 2, 0, -1, true });
        sched.steps.push_back({ 1, 4, 1, -1, true });
        sched.steps.push_back({ 2, 5, 1, -1, true });
        sched.steps.push_back({ 3, 3, 0, -1, true });

        ggml_tensor tw[4] = {};
        std::vector<chonk::HostTier::RowDesc> rows;
        for (int32_t pil = 0; pil < 4; ++pil) {
            tw[pil].ne[2] = 256;
            tw[pil].nb[2] = 1024;
            chonk::HostTier::RowDesc rd;
            rd.phys_layer            = pil;
            rd.unpinned_expert_bytes = 1024;
            rd.max_tensor_stride     = 1024;
            rd.n_unpinned_tensors    = 1;
            rd.tensor_strides        = { 1024 };
            rd.tensors               = { &tw[pil] };
            rows.push_back(rd);
        }

        chonk::HostTier::Options opts;
        opts.policy           = chonk::HostTierPolicy::S3Fifo;
        opts.loop_slot_weight = 1.75f;
        opts.n_expert         = 256;
        // 16 slots (> 1.5 * one_tok_miss_bytes=12 slots for n_used=4 -> all-layers mode)
        chonk::HostTier ht(sched, rows, 1, 16 * 1024, nullptr, opts);
        CHECK(ht.active() && !ht.stats().looped_only && ht.stats().n_slots == 16,
              "HostTier 16-slot all-layers active for aging test");

        chonk::HoptBeladyHints hints;
        hints.init(4, 256, true, 8);
        ht.set_hopt_hints_all(&hints);

        // Insert looped layer 1 expert 0 and hit it once (freq >= 2), then never touch it again.
        uint64_t ep = 1;
        uint8_t * dst = nullptr;
        ht.begin_layer(ep++);
        int32_t h0 = ht.stage(&tw[1], 0, 1024, dst, 1);
        CHECK(h0 >= 0, "stage looped slot succeeded");
        ht.complete(h0, true);
        ht.begin_layer(ep++);
        CHECK(ht.lookup(&tw[1], 0) != nullptr, "boost looped slot freq >= 2");

        // Stream 120 cold non-looped inserts with dist=INF: old untouched looped slot MUST age out!
        for (int32_t e = 1; e <= 120; ++e) {
            ht.begin_layer(ep++);
            int32_t h = ht.stage(&tw[0], e, 1024, dst, 0);
            if (h >= 0) {
                ht.complete(h, true);
            }
        }
        CHECK(!ht.contains(&tw[1], 0), "H-OPT aging evicts stale once-hit looped slot (no zombie freq)");
    }

    // 2. HostTier H-OPT Belady + loop_slot_weight: looped layers retain more slots than unweighted,
    //    while explicit Belady dist=1 still strictly protects predicted slots on non-looped layers.
    {
        const int32_t n_phys = 20;
        const int32_t ls = 6, le = 14; // 8 looped, 12 non-looped
        chonk::VisitSchedule sched;
        sched.n_phys      = n_phys;
        sched.loop_start  = ls;
        sched.loop_end    = le;
        sched.loop_cycles = 2;
        for (int32_t p = 0; p < ls; ++p) { sched.steps.push_back({ p, p, 0, -1, true }); }
        for (int32_t c = 0; c < 2; ++c) {
            for (int32_t p = ls; p < le; ++p) {
                const int32_t sl = c == 0 ? p : n_phys + (p - ls);
                sched.steps.push_back({ p, sl, c, -1, true });
            }
        }
        for (int32_t p = le; p < n_phys; ++p) { sched.steps.push_back({ p, p, 0, -1, true }); }

        std::vector<ggml_tensor> tw(static_cast<size_t>(n_phys), ggml_tensor{});
        std::vector<chonk::HostTier::RowDesc> rows;
        for (int32_t p = 0; p < n_phys; ++p) {
            tw[size_t(p)].ne[2] = 64;
            tw[size_t(p)].nb[2] = 1024;
            chonk::HostTier::RowDesc rd;
            rd.phys_layer            = p;
            rd.unpinned_expert_bytes = 1024;
            rd.max_tensor_stride     = 1024;
            rd.n_unpinned_tensors    = 1;
            rd.tensor_strides        = { 1024 };
            rd.tensors               = { &tw[size_t(p)] };
            rows.push_back(rd);
        }

        auto run_ht_hopt = [&](float lw) -> double {
            chonk::HostTier::Options opts;
            opts.policy           = chonk::HostTierPolicy::S3Fifo;
            opts.loop_slot_weight = lw;
            opts.n_expert         = 64;
            chonk::HostTier ht(sched, rows, 4, 200 * 1024, nullptr, opts);
            chonk::HoptBeladyHints hints;
            hints.init(n_phys, 64, true, 8);
            ht.set_hopt_hints_all(&hints);

            uint64_t ep = 1;
            uint32_t state = 0x12345678u;
            auto next_u32 = [&]() {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                return state;
            };
            for (int tok = 0; tok < 35; ++tok) {
                for (int32_t p = 0; p < n_phys; ++p) {
                    ht.begin_layer(ep++);
                    for (int j = 0; j < 4; ++j) {
                        const int32_t e = (j < 2) ? int32_t(next_u32() % 6u) : int32_t(6u + (next_u32() % 58u));
                        if (ht.lookup(&tw[size_t(p)], e) == nullptr) {
                            uint8_t * dst = nullptr;
                            const int32_t h = ht.stage(&tw[size_t(p)], e, 1024, dst, p);
                            if (h >= 0) {
                                ht.complete(h, true);
                            }
                        }
                    }
                }
            }
            const double lp = double(ht.count_valid_looped()) / double(le - ls);
            const double np = double(ht.count_valid_nonlooped()) / double(n_phys - (le - ls));
            return np > 0.0 ? (lp / np) : 0.0;
        };

        const double ratio_base = run_ht_hopt(1.0f);
        const double ratio_w    = run_ht_hopt(1.75f);
        CHECK(ratio_base > 0.70 && ratio_base < 1.30, "HostTier H-OPT unweighted ratio near 1.0");
        CHECK(ratio_w >= 1.35 && ratio_w > ratio_base * 1.30,
              "HostTier H-OPT loop_slot_weight=1.75 boosts looped retention");
    }

    // 3. VRAM moe_cache_lru::victim_hopt_belady() with loop_slot_weight = 1.75 across ClassLRU and S3-FIFO.
    for (int policy : { 0, 3 }) {
        auto run_vram_hopt = [&](float lw) -> double {
            chonk::moe_cache_lru lru;
            lru.init(10, 32, 80, policy, 0);
            lru.loop_slot_weight = lw;
            for (int32_t il = 3; il < 7; ++il) {
                lru.is_looped_layer[size_t(il)] = 1;
            }
            std::vector<std::vector<int32_t>> smaps(10, std::vector<int32_t>(32, lru.empty));
            for (int32_t il = 0; il < 10; ++il) {
                lru.slot_map[size_t(il)] = smaps[size_t(il)].data();
            }
            chonk::HoptBeladyHints hints;
            hints.init(10, 32, true, 8);
            lru.hopt_hints = &hints;

            uint32_t state = 0x5A5A1357u;
            auto next_u32 = [&]() {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                return state;
            };
            std::vector<chonk::moe_cache_lru::fill> fills, cpu;
            size_t hits = 0;
            for (int tok = 0; tok < 45; ++tok) {
                for (int32_t il = 0; il < 10; ++il) {
                    int32_t sel[4];
                    sel[0] = int32_t(next_u32() % 6u);
                    sel[1] = int32_t(next_u32() % 6u);
                    sel[2] = int32_t(6u + (next_u32() % 26u));
                    sel[3] = int32_t(6u + (next_u32() % 26u));
                    CHECK(lru.plan(il, sel, 4, 1, 4, 0, [](size_t) -> size_t { return 0; }, fills, cpu, hits),
                          "VRAM H-OPT plan succeeded");
                }
            }
            size_t looped_slots = 0, nonloop_slots = 0;
            for (int32_t s = 0; s < lru.n_slots; ++s) {
                if (lru.key_of[size_t(s)] < 0) { continue; }
                const int32_t il = lru.key_layer(lru.key_of[size_t(s)]);
                if (lru.is_looped_layer[size_t(il)]) { ++looped_slots; } else { ++nonloop_slots; }
            }
            return nonloop_slots > 0 ? ((double(looped_slots) / 4.0) / (double(nonloop_slots) / 6.0)) : 0.0;
        };

        const double v_base = run_vram_hopt(1.0f);
        const double v_w    = run_vram_hopt(1.75f);
        CHECK(v_base > 0.70 && v_base < 1.30, "VRAM H-OPT unweighted ratio near 1.0");
        CHECK(v_w >= 1.35 && v_w > v_base * 1.30, "VRAM H-OPT loop_slot_weight=1.75 boosts looped retention");
    }
}

static void test_coprune_psr_cooperation_math() {
    constexpr int32_t W        = 3;
    constexpr int32_t k        = 6;
    constexpr int32_t n_expert = 16;

    // Default-OFF check when CHONK_COPRUNE_PSR_COOP is unset.
    if (std::getenv("CHONK_COPRUNE_PSR_COOP") == nullptr) {
        CHECK(!chonk::CoPruneConfig::psr_coop_from_env(), "CHONK_COPRUNE_PSR_COOP default OFF");
    }

    // Tier map:
    //   VRAM hits (>=0): experts {0, 1, 10, 11}
    //   NVMe cold (-1):  all other experts
    int32_t tier_map[n_expert];
    for (int32_t e = 0; e < n_expert; ++e) {
        tier_map[e] = -1;
    }
    tier_map[0]  = 0;
    tier_map[1]  = 1;
    tier_map[10] = 2;
    tier_map[11] = 3;

    // Construct probabilities & top-k IDs:
    // t=0 (root anchor): top-6 = [0(VRAM), 2(cold), 3(cold), 4(cold), 5(cold), 6(cold)]
    //   VRAM candidates {10, 11} have probs close to cold tail {5, 6} -> PSR replaces {5, 6} on t=0.
    // t=1 (spec tok 1): top-6 = [0(VRAM), 1(VRAM), 12(cold, tiny), 13(cold, tiny), 14(cold, tiny), 15(cold, tiny)]
    //   CoPrune prunes {12, 13, 14, 15} (<= 0.04 < lambda=0.06) while keeping {0, 1}.
    // t=2 (spec tok 2): top-6 = [0(VRAM), 1(VRAM), 2(shared w/ t=0), 3(shared w/ t=0), 4(shared w/ t=0), 9(cold, 0.07 > 0.06)]
    //   CoPrune keeps all 6 on t=2 (0 pruned), then PSR replaces cold tail 9 with VRAM 10 (0.06)!
    float probs[W * n_expert];
    std::memset(probs, 0, sizeof(probs));
    // t=0
    probs[0 * n_expert + 0]  = 0.30f;
    probs[0 * n_expert + 2]  = 0.25f;
    probs[0 * n_expert + 3]  = 0.15f;
    probs[0 * n_expert + 4]  = 0.12f;
    probs[0 * n_expert + 5]  = 0.09f;
    probs[0 * n_expert + 6]  = 0.08f;
    probs[0 * n_expert + 10] = 0.075f; // VRAM resident, >= (1 - 0.45) * 0.09 = 0.0495
    probs[0 * n_expert + 11] = 0.070f; // VRAM resident, >= (1 - 0.45) * 0.08 = 0.0440
    // t=1
    probs[1 * n_expert + 0]  = 0.45f;
    probs[1 * n_expert + 1]  = 0.43f;
    probs[1 * n_expert + 12] = 0.04f;
    probs[1 * n_expert + 13] = 0.03f;
    probs[1 * n_expert + 14] = 0.03f;
    probs[1 * n_expert + 15] = 0.02f;
    // t=2
    probs[2 * n_expert + 0]  = 0.30f;
    probs[2 * n_expert + 1]  = 0.25f;
    probs[2 * n_expert + 2]  = 0.16f;
    probs[2 * n_expert + 3]  = 0.12f;
    probs[2 * n_expert + 4]  = 0.10f;
    probs[2 * n_expert + 9]  = 0.07f; // > lambda=0.06 -> CoPrune keeps it; PSR replaces 9 with VRAM 10 (0.06)
    probs[2 * n_expert + 10] = 0.06f;

    const int32_t ids[W * k] = {
        0, 2, 3, 4, 5, 6,
        0, 1, 12, 13, 14, 15,
        0, 1, 2, 3, 4, 9,
    };

    const chonk::CoPruneConfig ccfg = chonk::CoPruneConfig::parse_strings("1", "0.06", "0", "2", "0", "0", "0.15", "0");
    const chonk::PsrConfig     pcfg = chonk::PsrConfig::parse_strings("1", "0.45", "2", "2", "0", "0");

    // Step 1: CoPrune
    int32_t coprune_out[W * (k + chonk_coprune::n_extra)];
    int32_t coprune_state[chonk_coprune::n_state] = {};
    chonk_coprune::coprune_rows(ccfg, k, n_expert, W, 1.0f, 0.06f, ids, probs, tier_map, coprune_state, coprune_out);
    CHECK(coprune_state[0] == 1, "coop coprune_state calls == 1");
    CHECK(coprune_state[1] == 4, "coop coprune_state pruned == 4 ({12,13,14,15} on t=1)");
    CHECK(coprune_out[0 * (k + chonk_coprune::n_extra) + k + 1] == 0, "coop t=0 root anchor untouched by CoPrune");
    CHECK(coprune_out[1 * (k + chonk_coprune::n_extra) + k + 1] == 4, "coop t=1 pruned 4 slots");
    CHECK(coprune_out[2 * (k + chonk_coprune::n_extra) + k + 1] == 0, "coop t=2 kept all 6 in CoPrune");

    // Extract selected_experts view after CoPrune
    int32_t after_coprune[W * k];
    for (int32_t t = 0; t < W; ++t) {
        for (int32_t j = 0; j < k; ++j) {
            after_coprune[t * k + j] = coprune_out[t * (k + chonk_coprune::n_extra) + j];
        }
    }

    // Step 2: PSR on resulting selected_experts (CHONK_COPRUNE_PSR_COOP=1)
    int32_t psr_out[W * (k + chonk_psr::n_extra)];
    int32_t psr_state[chonk_psr::n_state] = {};
    chonk_psr::route_rows(pcfg, k, n_expert, W, after_coprune, probs, tier_map, psr_state, psr_out);
    CHECK(psr_state[0] == W, "coop psr_state calls == W");
    CHECK(psr_state[1] == 3, "coop psr_state replaced == 3 (2 on t=0 + 1 on t=2)");
    CHECK(psr_out[0 * (k + chonk_psr::n_extra) + k + 1] == 2, "coop t=0 root anchor replaced 2 cold tail experts");
    CHECK(psr_out[1 * (k + chonk_psr::n_extra) + k + 1] == 0, "coop t=1 CoPrune-pruned row stayed identity in PSR");
    CHECK(chonk_psr::to_float(psr_out[1 * (k + chonk_psr::n_extra) + k]) == 1.0f, "coop t=1 PSR scale == 1.0");
    CHECK(psr_out[2 * (k + chonk_psr::n_extra) + k + 1] == 1, "coop t=2 unpruned row replaced cold tail 9 with VRAM 10");

    // Step 3: Weight gather + CoPrune scale + PSR scale (non-norm_w path) preserves exact original top-k mass!
    float w_raw[W * k];
    float w_after_cp[W * k];
    float w_final[W * k];
    for (int32_t t = 0; t < W; ++t) {
        for (int32_t j = 0; j < k; ++j) {
            const int32_t eid = psr_out[t * (k + chonk_psr::n_extra) + j];
            w_raw[t * k + j] = probs[t * n_expert + eid];
        }
    }
    chonk_coprune::scale_weights(k, W, w_raw, coprune_out, /*apply_scale=*/ true, w_after_cp);
    chonk_psr::scale_weights(k, W, w_after_cp, psr_out, w_final);

    for (int32_t t = 0; t < W; ++t) {
        double orig_sum = 0.0;
        double new_sum  = 0.0;
        for (int32_t j = 0; j < k; ++j) {
            orig_sum += probs[t * n_expert + ids[t * k + j]];
            new_sum  += w_final[t * k + j];
        }
        CHECK_NEAR(new_sum, orig_sum, 1e-5, "coop final weight sum preserves original top-k mass");
    }
    for (int32_t j = 2; j < k; ++j) {
        CHECK(w_final[1 * k + j] == 0.0f, "coop pruned slots on t=1 are exact 0.0f");
    }

    // Step 4: norm_w=true path (CoPrune masks pruned slots with apply_scale=false, PSR scale skipped, row norm -> 1.0)
    float w_norm[W * k];
    chonk_coprune::scale_weights(k, W, w_raw, coprune_out, /*apply_scale=*/ false, w_norm);
    for (int32_t j = 2; j < k; ++j) {
        CHECK(w_norm[1 * k + j] == 0.0f, "coop norm_w=true pruned slots on t=1 are exact 0.0f");
    }
    for (int32_t t = 0; t < W; ++t) {
        double row_sum = 0.0;
        for (int32_t j = 0; j < k; ++j) {
            row_sum += w_norm[t * k + j];
        }
        CHECK(row_sum > 0.0, "coop norm_w=true row sum positive");
        double renorm_sum = 0.0;
        for (int32_t j = 0; j < k; ++j) {
            w_norm[t * k + j] = static_cast<float>(double(w_norm[t * k + j]) / row_sum);
            renorm_sum += w_norm[t * k + j];
        }
        CHECK_NEAR(renorm_sum, 1.0, 1e-5, "coop norm_w=true renormalized row sum == 1.0");
    }
}

static void set_test_env(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val != nullptr ? val : "");
#else
    if (val != nullptr) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static void test_env_budget_and_deprecated_b_miss_fallback() {
    auto save_env = [](const char * name) -> std::pair<bool, std::string> {
        std::string v;
        const bool had = chonk::detail::psr_read_env(name, v);
        return { had, v };
    };
    const auto old_en    = save_env("CHONK_COPRUNE");
    const auto old_bud   = save_env("CHONK_COPRUNE_BUDGET");
    const auto old_bmiss = save_env("CHONK_COPRUNE_B_MISS");
    const auto old_lam   = save_env("CHONK_COPRUNE_LAMBDA");

    // 1. Canonical CHONK_COPRUNE_BUDGET honored; legacy flag stays false.
    set_test_env("CHONK_COPRUNE", "1");
    set_test_env("CHONK_COPRUNE_LAMBDA", nullptr);
    set_test_env("CHONK_COPRUNE_BUDGET", "14");
    set_test_env("CHONK_COPRUNE_B_MISS", "9");
    bool used_legacy = true;
    const chonk::CoPruneConfig c_canon = chonk::CoPruneConfig::from_env(&used_legacy);
    CHECK(c_canon.enabled && c_canon.b_miss == 14 && !used_legacy,
          "CHONK_COPRUNE_BUDGET takes precedence over deprecated CHONK_COPRUNE_B_MISS");
    CHECK_NEAR(c_canon.effective_lambda(true), 0.0f, 1e-6f, "budget-only canonical lambda defaults to 0.0");

    // 2. When CHONK_COPRUNE_BUDGET is unset and CHONK_COPRUNE_B_MISS is set, honor fallback and warn.
    set_test_env("CHONK_COPRUNE_BUDGET", nullptr);
    set_test_env("CHONK_COPRUNE_B_MISS", "11");
    used_legacy = false;
    const chonk::CoPruneConfig c_legacy = chonk::CoPruneConfig::from_env(&used_legacy);
    CHECK(c_legacy.enabled && c_legacy.b_miss == 11 && used_legacy,
          "deprecated CHONK_COPRUNE_B_MISS fallback honors value instead of defaulting budget=0");
    CHECK_NEAR(c_legacy.effective_lambda(true), 0.0f, 1e-6f, "deprecated B_MISS budget-only lambda defaults to 0.0");

    // 3. When both are unset, budget defaults to 0.
    set_test_env("CHONK_COPRUNE_BUDGET", nullptr);
    set_test_env("CHONK_COPRUNE_B_MISS", nullptr);
    used_legacy = true;
    const chonk::CoPruneConfig c_unset = chonk::CoPruneConfig::from_env(&used_legacy);
    CHECK(c_unset.enabled && c_unset.b_miss == 0 && !used_legacy,
          "unset budget and B_MISS defaults to budget=0");

    // Restore caller environment.
    set_test_env("CHONK_COPRUNE",        old_en.first    ? old_en.second.c_str()    : nullptr);
    set_test_env("CHONK_COPRUNE_BUDGET", old_bud.first   ? old_bud.second.c_str()   : nullptr);
    set_test_env("CHONK_COPRUNE_B_MISS", old_bmiss.first ? old_bmiss.second.c_str() : nullptr);
    set_test_env("CHONK_COPRUNE_LAMBDA", old_lam.first   ? old_lam.second.c_str()   : nullptr);
}

int main() {
    test_config_and_mutators();
    test_env_budget_and_deprecated_b_miss_fallback();
    test_boundary_layers();
    test_root_exact_and_identity_guards();
    test_unbiased_kmin_with_bias_inversion();
    test_three_tier_cost_and_budget_lambda_compose();
    test_selection_scores();
    test_biased_cooperation_graph();
    test_ggml_cpu_graph_pre_norm_w_and_renorm();
    test_host_tier_flat_residency_and_hopt();
    test_hopt_belady_lru_eviction();
    test_hopt_belady_aging_and_loop_weight();
    test_coprune_psr_cooperation_math();

    std::printf("test-chonk-coprune: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
