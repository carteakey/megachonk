// Self-contained C++17 CPU unit tests for Wave A2 footprint-aware chonk::DraftPolicy.
// Strictly clock-free: verifies env parsing, 100% bit-identical fallback when CHONK_SPEC_FOOTPRINT=0,
// hot-hit width expansion, sublinear H2D/NVMe verify cost model, asymmetric EWMA, cold-spike clamp,
// hysteresis release, shape_stable invariance, and deterministic replay across begin_request().

#include "chonk-draft-policy.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

DraftPolicy::Limits make_limits(int32_t mtp_max, int32_t wide_max = 31, bool shape_stable = false,
        int32_t mtp_min = 1, bool adaptive = true) {
    return { mtp_max, wide_max, 0, shape_stable, mtp_min, 0, adaptive };
}

DraftOffer mtp_offer(int32_t width, float conf = 1.0f) {
    return { DraftSource::mtp, width, 0, conf };
}

DraftOffer suffix_offer(int32_t width, int32_t match = 8) {
    return { DraftSource::suffix, width, match, 1.0f };
}

ExpertFootprint make_fp(uint64_t hits, uint64_t misses, bool nvme = false, int32_t rows = 2) {
    return { hits, nvme ? 0 : misses, 0, nvme ? misses : 0, misses * 4096ull, 0, 0, rows, true };
}

bool near(double a, double b, double tol = 1e-9) {
    return std::fabs(a - b) <= tol;
}

void test_env_defaults_and_parsing() {
    {
        ScopedEnv e0("CHONK_SPEC_FOOTPRINT", "");
        ScopedEnv e1("CHONK_SPEC_SHAPE_STABLE", "");
        ScopedEnv e2("CHONK_SPEC_FOOTPRINT_BETA", "");
        ScopedEnv e3("CHONK_SPEC_SPIKE_THRESH", "");
        ScopedEnv e4("CHONK_SPEC_RELEASE_THRESH", "");
        const FootprintConfig cfg = FootprintConfig::from_env();
        CHECK(!cfg.enabled);
        CHECK(!draft_policy_shape_stable_from_env());
        CHECK(near(cfg.alpha_up,       0.50, 1e-6));
        CHECK(near(cfg.alpha_down,     0.15, 1e-6));
        CHECK(near(cfg.union_gamma,    0.85, 1e-6));
        CHECK(near(cfg.spike_thresh,   0.35, 1e-6));
        CHECK(near(cfg.release_thresh, 0.25, 1e-6));
    }
    {
        ScopedEnv e0("CHONK_SPEC_FOOTPRINT", "0");
        ScopedEnv e1("CHONK_SPEC_SHAPE_STABLE", "0");
        CHECK(!FootprintConfig::from_env().enabled);
        CHECK(!draft_policy_shape_stable_from_env());
    }
    {
        ScopedEnv e0("CHONK_SPEC_FOOTPRINT", "1");
        ScopedEnv e1("CHONK_SPEC_SHAPE_STABLE", "1");
        ScopedEnv e2("CHONK_SPEC_FOOTPRINT_BETA", "3.25");
        ScopedEnv e3("CHONK_SPEC_FOOTPRINT_BETA_NVME", "7.5");
        ScopedEnv e4("CHONK_SPEC_SPIKE_THRESH", "0.40");
        ScopedEnv e5("CHONK_SPEC_RELEASE_THRESH", "0.20");
        const FootprintConfig cfg = FootprintConfig::from_env();
        CHECK(cfg.enabled);
        CHECK(draft_policy_shape_stable_from_env());
        CHECK(near(cfg.beta_h2d,       3.25, 1e-6));
        CHECK(near(cfg.beta_nvme,      7.50, 1e-6));
        CHECK(near(cfg.spike_thresh,   0.40, 1e-6));
        CHECK(near(cfg.release_thresh, 0.20, 1e-6));
    }
    {
        // release_thresh > spike_thresh must clamp release_thresh <= spike_thresh
        ScopedEnv e0("CHONK_SPEC_FOOTPRINT", "1");
        ScopedEnv e1("CHONK_SPEC_SPIKE_THRESH", "0.30");
        ScopedEnv e2("CHONK_SPEC_RELEASE_THRESH", "0.50");
        const FootprintConfig cfg = FootprintConfig::from_env();
        CHECK(near(cfg.spike_thresh,   0.30, 1e-6));
        CHECK(near(cfg.release_thresh, 0.30, 1e-6));
    }
}

void test_bit_identical_fallback_when_off() {
    ScopedEnv e0("CHONK_SPEC_FOOTPRINT", "0");
    const auto lim = make_limits(6, 24, false, 0, true);

    DraftPolicy baseline(lim, DraftCostTable{});
    DraftPolicy off_policy(lim, DraftCostTable{}, FootprintConfig::from_env());
    CHECK(!baseline.footprint_enabled());
    CHECK(!off_policy.footprint_enabled());

    FootprintConfig enabled_cfg;
    enabled_cfg.enabled = true;
    DraftPolicy invalid_fp_policy(lim, DraftCostTable{}, enabled_cfg);

    uint32_t seed = 98765u;
    for (int r = 0; r < 200; ++r) {
        const DraftOffer offers[] = {
            mtp_offer(6, 0.85f),
            suffix_offer((r % 5 == 0) ? 12 : 0),
        };
        const size_t n_off = (r % 5 == 0) ? 2 : 1;

        for (int32_t w = 1; w <= 6; ++w) {
            CHECK(baseline.verify_cost(w) == off_policy.verify_cost(w));
            CHECK(baseline.rate(DraftSource::mtp, w, 0.85f) == off_policy.rate(DraftSource::mtp, w, 0.85f));
            CHECK(baseline.rate(DraftSource::mtp, w, 0.85f) == invalid_fp_policy.rate(DraftSource::mtp, w, 0.85f));
        }

        const DraftDecision d_base = baseline.next(offers, n_off, 64);
        const DraftDecision d_off  = off_policy.next(offers, n_off, 64);
        const DraftDecision d_inv  = invalid_fp_policy.next(offers, n_off, 64);

        CHECK(d_base.source == d_off.source && d_base.width == d_off.width && d_base.rows == d_off.rows);
        CHECK(d_base.source == d_inv.source && d_base.width == d_inv.width && d_base.rows == d_inv.rows);

        int32_t acc = 0;
        const double p = (r < 100) ? 0.80 : 0.25;
        while (acc < d_base.width && ((seed = seed * 1664525u + 1013904223u) >> 8) / 16777216.0 < p) {
            ++acc;
        }
        baseline.observe(d_base, acc);
        off_policy.observe(d_off, acc);
        invalid_fp_policy.observe(d_inv, acc);

        // Hammer the disabled policy with wild cold spikes; it must ignore them completely.
        off_policy.observe_footprint(make_fp(10, 90, /*nvme=*/true, d_off.rows));
        // Feed invalid footprints (dense / VRAM-fit model) to the enabled policy; must stay bit-identical.
        invalid_fp_policy.observe_footprint({ 10, 0, 0, 90, 0, 0, 0, d_inv.rows, /*valid=*/false });
    }

    CHECK(baseline.width_trace() == off_policy.width_trace());
    CHECK(baseline.trace_hash()  == off_policy.trace_hash());
    CHECK(baseline.width_trace() == invalid_fp_policy.width_trace());
    CHECK(baseline.trace_hash()  == invalid_fp_policy.trace_hash());
    CHECK(!off_policy.footprint_clamped());
    CHECK(off_policy.footprint_stats().rounds == 0);
}

void test_hot_hit_expansion() {
    // At uniform geometric acceptance (p = 0.72), static 0.12 row_step peaks narrower than
    // hot VRAM-resident rho_hit = 0.06, so footprint-aware policy expands width on hot hits.
    const auto lim = make_limits(8, 31, false, 1, true);
    DraftPolicy base(lim, DraftCostTable{});

    FootprintConfig cfg;
    cfg.enabled = true;
    DraftPolicy fp(lim, DraftCostTable{}, cfg);

    // Train both identically with a deterministic geometric acceptance sequence (p = 0.72).
    const DraftDecision probe{ DraftSource::mtp, 8, 9 };
    uint32_t seed = 13579u;
    for (int i = 0; i < 400; ++i) {
        int32_t acc = 0;
        while (acc < 8 && ((seed = seed * 1664525u + 1013904223u) >> 8) / 16777216.0 < 0.72) {
            ++acc;
        }
        base.observe(probe, acc);
        fp.observe(probe, acc);
    }

    // Feed 100% VRAM hit footprint to fp.
    for (int i = 0; i < 5; ++i) {
        fp.observe_footprint(make_fp(128, 0, false, 4));
    }
    CHECK(!fp.footprint_clamped());
    CHECK(near(fp.footprint_miss_ewma(), 0.0));

    for (int32_t w = 1; w <= 8; ++w) {
        CHECK(fp.verify_cost(w) < base.verify_cost(w));
        CHECK(fp.rate(DraftSource::mtp, w) > base.rate(DraftSource::mtp, w));
    }

    const DraftOffer offer = mtp_offer(8);
    const DraftDecision d_base = base.next(&offer, 1, 64);
    const DraftDecision d_fp   = fp.next(&offer, 1, 64);
    CHECK(d_fp.width > d_base.width);
}

void test_sublinear_h2d_cost_and_nvme_scaling() {
    const auto lim = make_limits(8, 31, false, 1, true);
    FootprintConfig cfg;
    cfg.enabled = true;

    DraftPolicy pcie_pol(lim, DraftCostTable{}, cfg);
    DraftPolicy nvme_pol(lim, DraftCostTable{}, cfg);

    // Single observation at miss_rate = 0.20 (below spike_thresh = 0.35, so no clamp).
    pcie_pol.observe_footprint(make_fp(80, 20, /*nvme=*/false, 4));
    nvme_pol.observe_footprint(make_fp(80, 20, /*nvme=*/true,  4));

    CHECK(!pcie_pol.footprint_clamped());
    CHECK(!nvme_pol.footprint_clamped());
    CHECK(near(pcie_pol.footprint_miss_ewma(), 0.20));
    CHECK(near(nvme_pol.footprint_miss_ewma(), 0.20));

    for (int32_t w = 1; w <= 8; ++w) {
        const double r = double(w + 1);
        const double c_base = 1.0 + double(cfg.rho_hit) * (r - 1.0);
        const double sublin = std::pow(r - 1.0, double(cfg.union_gamma));
        const double exp_pcie = c_base + double(cfg.beta_h2d)  * 0.20 * sublin;
        const double exp_nvme = c_base + double(cfg.beta_nvme) * 0.20 * sublin;
        CHECK(near(pcie_pol.verify_cost(w), exp_pcie, 1e-9));
        CHECK(near(nvme_pol.verify_cost(w), exp_nvme, 1e-9));
        CHECK(nvme_pol.verify_cost(w) > pcie_pol.verify_cost(w));
    }

    // Train high acceptance: NVMe penalty must contract width at least as aggressively as PCIe.
    const DraftDecision full{ DraftSource::mtp, 8, 9 };
    for (int i = 0; i < 40; ++i) {
        pcie_pol.observe(full, 7);
        nvme_pol.observe(full, 7);
    }
    const DraftOffer offer = mtp_offer(8);
    const DraftDecision d_pcie = pcie_pol.next(&offer, 1, 64);
    const DraftDecision d_nvme = nvme_pol.next(&offer, 1, 64);
    CHECK(d_nvme.width <= d_pcie.width);
    CHECK(d_nvme.width < 8);
}

void test_asymmetric_ewma_attack_release() {
    const auto lim = make_limits(6, 31, false, 1, true);
    FootprintConfig cfg;
    cfg.enabled = true;
    DraftPolicy fp(lim, DraftCostTable{}, cfg);

    // Round 1: initial observation seeds EWMA directly to 0.0.
    fp.observe_footprint(make_fp(100, 0));
    CHECK(near(fp.footprint_miss_ewma(), 0.0));

    // Round 2: upward jump to 0.80 uses alpha_up = 0.50 -> 0.40.
    fp.observe_footprint(make_fp(20, 80));
    CHECK(near(fp.footprint_miss_ewma(), 0.40, 1e-7));

    // Round 3: downward drop to 0.00 uses alpha_down = 0.15 -> 0.40 * 0.85 = 0.34.
    fp.observe_footprint(make_fp(100, 0));
    CHECK(near(fp.footprint_miss_ewma(), 0.34, 1e-7));

    // Round 4: another drop to 0.00 -> 0.34 * 0.85 = 0.289.
    fp.observe_footprint(make_fp(100, 0));
    CHECK(near(fp.footprint_miss_ewma(), 0.289, 1e-7));
}

void test_cold_spike_clamp_and_hysteresis_release() {
    const auto lim = make_limits(6, 20, false, 1, true);
    FootprintConfig cfg;
    cfg.enabled = true;
    DraftPolicy fp(lim, DraftCostTable{}, cfg);

    // Warm up high acceptance + hot VRAM hits so MTP reaches 6 and suffix reaches 16.
    const DraftDecision d_mtp_hi{ DraftSource::mtp, 6, 7 };
    const DraftDecision d_suf_hi{ DraftSource::suffix, 16, 17 };
    for (int i = 0; i < 30; ++i) {
        fp.observe(d_mtp_hi, 6);
        fp.observe(d_suf_hi, 16);
        fp.observe_footprint(make_fp(100, 0));
    }
    const DraftOffer off_mtp = mtp_offer(6);
    const DraftOffer off_suf = suffix_offer(16);
    CHECK(fp.next(&off_mtp, 1, 64).width == 6);
    CHECK(fp.next(&off_suf, 1, 64).width == 16);
    CHECK(!fp.footprint_clamped());

    // Single-round cold spike (miss_rate = 0.40 >= spike_thresh = 0.35):
    // EWMA rises from 0.0 to 0.20, AND single-round miss_rate >= 0.35 -> MUST clamp immediately!
    fp.observe_footprint(make_fp(60, 40));
    CHECK(fp.footprint_clamped());
    CHECK(near(fp.footprint_miss_ewma(), 0.20, 1e-12));

    const DraftDecision clamped_mtp = fp.next(&off_mtp, 1, 64);
    const DraftDecision clamped_suf = fp.next(&off_suf, 1, 64);
    CHECK(clamped_mtp.width == cfg.clamp_mtp);  // 1
    CHECK(clamped_suf.width == cfg.clamp_wide); // 4
    CHECK(fp.footprint_stats().clamp_rounds == 2);

    // Hysteresis check 1: miss_rate = 0.30 is in deadband (0.25 < 0.30 < 0.35) -> MUST stay clamped!
    fp.observe_footprint(make_fp(70, 30));
    CHECK(fp.footprint_clamped());

    // Push EWMA above 0.35 via another spike (0.60 -> ewma = 0.25 + 0.5*(0.60 - 0.25) = 0.425).
    fp.observe_footprint(make_fp(40, 60));
    CHECK(fp.footprint_clamped());
    CHECK(fp.footprint_miss_ewma() > 0.35);

    // Hysteresis check 2: single hot round (miss_rate = 0.0) brings EWMA to 0.425 * 0.85 = 0.36125 (> 0.25) -> STILL clamped!
    fp.observe_footprint(make_fp(100, 0));
    CHECK(fp.footprint_clamped());
    CHECK(fp.footprint_miss_ewma() > cfg.release_thresh);

    // Keep feeding hot hits (0.0) until EWMA decays to <= 0.25: must release cleanly and expand back up!
    int release_round = -1;
    for (int i = 0; i < 20; ++i) {
        fp.observe_footprint(make_fp(100, 0));
        if (!fp.footprint_clamped()) {
            release_round = i;
            break;
        }
    }
    CHECK(release_round >= 0);
    CHECK(fp.footprint_miss_ewma() <= cfg.release_thresh);
    const DraftDecision recovered_mtp = fp.next(&off_mtp, 1, 64);
    const DraftDecision recovered_suf = fp.next(&off_suf, 1, 64);
    CHECK(recovered_mtp.width > cfg.clamp_mtp);
    CHECK(recovered_suf.width > cfg.clamp_wide);
}

void test_shape_stable_under_clamp() {
    // With shape_stable = true, rows must NEVER equal 2 even when cold-spike clamp is active.
    const auto lim = make_limits(6, 20, /*shape_stable=*/true, 1, true);
    FootprintConfig cfg;
    cfg.enabled   = true;
    cfg.clamp_mtp = 1;
    DraftPolicy fp(lim, DraftCostTable{}, cfg);
    CHECK(fp.shape_stable());

    const DraftDecision hi{ DraftSource::mtp, 6, 7 };
    for (int i = 0; i < 20; ++i) {
        fp.observe(hi, 6);
    }

    // Trigger cold-spike clamp.
    fp.observe_footprint(make_fp(40, 60));
    CHECK(fp.footprint_clamped());

    const DraftOffer off6 = mtp_offer(6);
    const DraftDecision d6 = fp.next(&off6, 1, 64);
    CHECK(d6.width >= 1 && d6.width <= 2);
    CHECK(d6.rows != 2);
    CHECK(d6.rows == 3);

    const DraftOffer off1 = mtp_offer(1);
    const DraftDecision d1 = fp.next(&off1, 1, 64);
    CHECK(d1.width == 1 && d1.rows == 3);
}

void test_determinism_and_begin_request_reset() {
    const auto lim = make_limits(6, 20, false, 1, true);
    FootprintConfig cfg;
    cfg.enabled = true;
    DraftPolicy fp(lim, DraftCostTable{}, cfg);

    auto run_episode = [&](DraftPolicy & p) {
        uint32_t seed = 424242u;
        for (int i = 0; i < 80; ++i) {
            const DraftOffer offers[] = {
                mtp_offer(6, 0.9f),
                suffix_offer((i % 4 == 0) ? 14 : 0),
            };
            const DraftDecision d = p.next(offers, (i % 4 == 0) ? 2 : 1, 64);
            int32_t acc = 0;
            while (acc < d.width && ((seed = seed * 1664525u + 1013904223u) >> 8) / 16777216.0 < 0.78) {
                ++acc;
            }
            p.observe(d, acc);
            const bool spike = (i >= 25 && i < 32);
            p.observe_footprint(make_fp(spike ? 50 : 95, spike ? 50 : 5, false, d.rows));
        }
    };

    fp.begin_request();
    run_episode(fp);
    const auto trace1 = fp.width_trace();
    const uint32_t hash1 = fp.trace_hash();
    const FootprintStats st1 = fp.footprint_stats();
    CHECK(st1.rounds == 80 && st1.clamp_rounds > 0);

    // Pollute state with an unrelated regime, then reset via begin_request().
    for (int i = 0; i < 30; ++i) {
        fp.observe_footprint(make_fp(0, 100, true, 4));
    }
    CHECK(fp.footprint_clamped());

    fp.begin_request();
    const FootprintStats st_reset = fp.footprint_stats();
    CHECK(!st_reset.clamped && !st_reset.nvme);
    CHECK(st_reset.rounds == 0 && st_reset.clamp_rounds == 0);
    CHECK(near(st_reset.miss_ewma, 0.0) && near(st_reset.last_miss, 0.0));
    CHECK(fp.width_trace().empty());

    run_episode(fp);
    CHECK(fp.width_trace() == trace1);
    CHECK(fp.trace_hash()  == hash1);
}

} // namespace

int main() {
    test_env_defaults_and_parsing();
    test_bit_identical_fallback_when_off();
    test_hot_hit_expansion();
    test_sublinear_h2d_cost_and_nvme_scaling();
    test_asymmetric_ewma_attack_release();
    test_cold_spike_clamp_and_hysteresis_release();
    test_shape_stable_under_clamp();
    test_determinism_and_begin_request_reset();

    std::printf("test-chonk-draft-policy-fp: %d checks, %d failed\n", n_checks, n_failed);
    return n_failed != 0 ? 1 : 0;
}
