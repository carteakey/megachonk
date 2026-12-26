// Wave 0.2 (PR #15 @carteakey bounded whole-layer CUDA_Host copy planner)
// Standalone C++17 CPU unit tests.
// Self-contained: only depends on src/chonk/host-copy-plan.h and standard C++17 headers.

#include "chonk/host-copy-plan.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

void clear_all_pin_env() {
    set_env_var("LLAMA_MOE_PIN_LAYERS", nullptr);
    set_env_var("LLAMA_MOE_PIN_RESERVE_MIB", nullptr);
    set_env_var("LLAMA_MOE_PIN_ORDER", nullptr);
    set_env_var("LLAMA_MOE_PIN_WINDOWS", nullptr);
    set_env_var("LLAMA_MOE_PIN_EXPERTS", nullptr);
    set_env_var("CHONK_PIN_BUDGET_GIB", nullptr);
}

std::vector<HostCopyLayer> make_uniform_layers(int32_t count, size_t bytes_per_layer) {
    std::vector<HostCopyLayer> out;
    out.reserve(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        out.push_back({ i, bytes_per_layer, 1.0 });
    }
    return out;
}

void test_env_parsing_and_invalid_values() {
    const size_t G = kHostCopyGiB;
    const size_t M = kHostCopyMiB;

    // 1. All unset -> inactive.
    {
        clear_all_pin_env();
        const auto cfg  = HostCopyConfig::from_env();
        const auto plan = plan_host_copy(cfg, make_uniform_layers(28, 1600 * M), 50 * G, 0, 64 * G, 1);
        CHECK(!cfg.requested());
        CHECK(!cfg.reserve_set);
        CHECK(!cfg.cap_set);
        CHECK(!cfg.pin_budget_set);
        CHECK(!cfg.invalid_reserve);
        CHECK(!cfg.invalid_layers);
        CHECK(!cfg.invalid_order);
        CHECK(!cfg.invalid_budget);
        CHECK(!plan.active);
        CHECK(!plan.layer_capped);
        CHECK(!plan.windows_blocked);
        CHECK(plan.order.empty());
        CHECK(plan.host_copy_bytes() == 0);
        CHECK(!plan.skip_inplace_pin());
        CHECK(!plan.should_skip_full_prefetch());
    }

    // 2. Invalid env values -> flagged as invalid, safely treated as unset / default.
    {
        const auto cfg = HostCopyConfig::parse_strings("3x", "abc", "side", "yes", "true", "0", false, false);
        CHECK(!cfg.cap_set);
        CHECK(cfg.invalid_layers);
        CHECK(!cfg.reserve_set);
        CHECK(cfg.invalid_reserve);
        CHECK(cfg.order == HostCopyOrder::Front);
        CHECK(cfg.invalid_order);
        CHECK(!cfg.windows_opt_in); // strictly "1"
        CHECK(!cfg.pin_experts);    // strictly "1"
        CHECK(!cfg.pin_budget_set);
        CHECK(cfg.invalid_budget);
        CHECK(!cfg.requested());

        const auto cfg_neg = HostCopyConfig::parse_strings("-1", "-512", "front", "0", "0", "-4.5", false, false);
        CHECK(!cfg_neg.cap_set && cfg_neg.invalid_layers);
        CHECK(!cfg_neg.reserve_set && cfg_neg.invalid_reserve);
        CHECK(!cfg_neg.pin_budget_set && cfg_neg.invalid_budget);

        const auto cfg_nan = HostCopyConfig::parse_strings("10", "6144", "back", "1", "0", "nan", false, false);
        CHECK(cfg_nan.cap_set && cfg_nan.pin_layers == 10 && !cfg_nan.invalid_layers);
        CHECK(cfg_nan.reserve_set && cfg_nan.reserve_mib == 6144 && !cfg_nan.invalid_reserve);
        CHECK(cfg_nan.order == HostCopyOrder::Back && !cfg_nan.invalid_order);
        CHECK(cfg_nan.windows_opt_in);
        CHECK(!cfg_nan.pin_budget_set && cfg_nan.invalid_budget);

        const auto cfg_inf = HostCopyConfig::parse_strings(nullptr, nullptr, nullptr, nullptr, nullptr, "inf", false, false);
        CHECK(!cfg_inf.pin_budget_set && cfg_inf.invalid_budget);

        const auto cfg_junk = HostCopyConfig::parse_strings(nullptr, nullptr, nullptr, nullptr, nullptr, "20GiB", false, false);
        CHECK(!cfg_junk.pin_budget_set && cfg_junk.invalid_budget);
    }

    // 3. RESERVE_MIB=0 and LAYERS unset -> inactive.
    {
        const auto cfg  = HostCopyConfig::parse_strings(nullptr, "0", nullptr, "1", nullptr, nullptr, false, false);
        const auto plan = plan_host_copy(cfg, make_uniform_layers(8, 1 * G), 50 * G, 0, 64 * G, 1);
        CHECK(cfg.reserve_set && cfg.reserve_mib == 0);
        CHECK(!cfg.requested());
        CHECK(!plan.active);
        CHECK(plan.order.empty());
    }

    // 4. Live from_env() round-trip on all env knobs.
    {
        clear_all_pin_env();
        set_env_var("LLAMA_MOE_PIN_LAYERS", "12");
        set_env_var("LLAMA_MOE_PIN_RESERVE_MIB", "6144");
        set_env_var("LLAMA_MOE_PIN_ORDER", "back");
        set_env_var("LLAMA_MOE_PIN_WINDOWS", "1");
        set_env_var("LLAMA_MOE_PIN_EXPERTS", "0");
        set_env_var("CHONK_PIN_BUDGET_GIB", "20.5");

        const auto cfg = HostCopyConfig::from_env();
        CHECK(cfg.cap_set && cfg.pin_layers == 12);
        CHECK(cfg.reserve_set && cfg.reserve_mib == 6144);
        CHECK(cfg.order == HostCopyOrder::Back);
        CHECK(cfg.windows_opt_in);
        CHECK(!cfg.pin_experts);
        CHECK(cfg.pin_budget_set && std::fabs(cfg.pin_budget_gib - 20.5) < 1e-9);
        clear_all_pin_env();
    }
}

void test_windows_gate() {
    const size_t G = kHostCopyGiB;
    const size_t M = kHostCopyMiB;
    const auto layers = make_uniform_layers(28, 1600 * M);

    // 1. Windows default (LLAMA_MOE_PIN_WINDOWS unset): partial pin is completely ignored.
    {
        const auto cfg  = HostCopyConfig::parse_strings("16", "6144", "front", nullptr, nullptr, nullptr, false, true);
        const auto plan = plan_host_copy(cfg, layers, 50 * G, 0, 64 * G, 1);
        CHECK(cfg.is_windows);
        CHECK(!cfg.windows_ok());
        CHECK(!plan.active);
        CHECK(plan.windows_blocked);
        CHECK(!plan.layer_capped);
        CHECK(plan.order.empty());
        CHECK(plan.host_copy_bytes() == 0);
        CHECK(!plan.skip_inplace_pin());
        CHECK(!plan.should_skip_full_prefetch());
    }

    // 2. Windows with LLAMA_MOE_PIN_WINDOWS=0 or non-"1": still blocked.
    {
        const auto cfg0  = HostCopyConfig::parse_strings("16", "6144", nullptr, "0", nullptr, nullptr, false, true);
        const auto plan0 = plan_host_copy(cfg0, layers, 50 * G, 0, 64 * G, 1);
        CHECK(!plan0.active && plan0.windows_blocked);

        const auto cfgt  = HostCopyConfig::parse_strings("16", "6144", nullptr, "true", nullptr, nullptr, false, true);
        const auto plant = plan_host_copy(cfgt, layers, 50 * G, 0, 64 * G, 1);
        CHECK(!plant.active && plant.windows_blocked);
    }

    // 3. Windows with LLAMA_MOE_PIN_WINDOWS=1: enabled and active.
    {
        const auto cfg  = HostCopyConfig::parse_strings("10", "6144", "front", "1", nullptr, nullptr, false, true);
        const auto plan = plan_host_copy(cfg, layers, 50 * G, 0, 64 * G, 1);
        CHECK(cfg.is_windows && cfg.windows_ok());
        CHECK(plan.active);
        CHECK(!plan.windows_blocked);
        CHECK(plan.layer_capped);
        CHECK(plan.order.size() == 10);
        CHECK(plan.host_copy_bytes() == 10 * 1600 * M);
        CHECK(plan.skip_inplace_pin());
        CHECK(plan.should_skip_full_prefetch());
    }

    // 4. Windows WDDM deferred commit: already_reg_bytes reduces avail_eff as well as limit.
    {
        // ram_total=64G, avail=16G, already_reg=6G, reserve=6G, CHONK_PIN_BUDGET_GIB=30:
        // On Windows: avail_eff = 16G - 6G = 10G -> avail_eff - margin(6G) = 4G -> min(30-6, 4) = 4G.
        // On Linux:   avail_eff = 16G            -> avail_eff - margin(6G) = 10G -> min(30-6, 10) = 10G.
        const auto cfg_win = HostCopyConfig::parse_strings(nullptr, "6144", nullptr, "1", nullptr, "30", false, true);
        const auto cfg_lin = HostCopyConfig::parse_strings(nullptr, "6144", nullptr, nullptr, nullptr, "30", false, false);
        const auto plan_win = plan_host_copy(cfg_win, make_uniform_layers(20, 1 * G), 16 * G, 6 * G, 64 * G, 1);
        const auto plan_lin = plan_host_copy(cfg_lin, make_uniform_layers(20, 1 * G), 16 * G, 6 * G, 64 * G, 1);
        CHECK(plan_win.budget_bytes == 4 * G);
        CHECK(plan_win.order.size() == 4);
        CHECK(plan_lin.budget_bytes == 10 * G);
        CHECK(plan_lin.order.size() == 10);
    }

    // 5. Real process-env check on _WIN32 (compiled with MSVC on Windows).
#ifdef _WIN32
    {
        clear_all_pin_env();
        set_env_var("LLAMA_MOE_PIN_LAYERS", "8");
        set_env_var("LLAMA_MOE_PIN_RESERVE_MIB", "6144");
        const auto cfg_off  = HostCopyConfig::from_env();
        const auto plan_off = plan_host_copy(cfg_off, layers, 50 * G, 0, 64 * G, 1);
        CHECK(cfg_off.is_windows);
        CHECK(!plan_off.active);
        CHECK(plan_off.windows_blocked);

        set_env_var("LLAMA_MOE_PIN_WINDOWS", "1");
        const auto cfg_on  = HostCopyConfig::from_env();
        const auto plan_on = plan_host_copy(cfg_on, layers, 50 * G, 0, 64 * G, 1);
        CHECK(cfg_on.is_windows && cfg_on.windows_opt_in);
        CHECK(plan_on.active);
        CHECK(!plan_on.windows_blocked);
        CHECK(plan_on.order.size() == 8);
        clear_all_pin_env();
    }
#endif
}

void test_pin_experts_precedence_and_loader_gates() {
    const size_t G = kHostCopyGiB;
    const auto layers = make_uniform_layers(16, 1 * G);

    // 1. LLAMA_MOE_PIN_EXPERTS=1 takes precedence over partial env.
    {
        const auto cfg  = HostCopyConfig::parse_strings("8", "6144", "front", "1", "1", "20", false, false);
        const auto plan = plan_host_copy(cfg, layers, 50 * G, 0, 64 * G, 1);
        CHECK(cfg.pin_experts);
        CHECK(!plan.active);
        CHECK(plan.pin_experts_override);
        CHECK(!plan.layer_capped);
        CHECK(plan.order.empty());
        CHECK(plan.host_copy_bytes() == 0);
        CHECK(!plan.skip_inplace_pin());
        CHECK(!plan.should_skip_full_prefetch());
    }

    // 2. CLI --pin-experts flag takes precedence even when LLAMA_MOE_PIN_EXPERTS is unset.
    {
        clear_all_pin_env();
        set_env_var("LLAMA_MOE_PIN_LAYERS", "8");
        set_env_var("LLAMA_MOE_PIN_WINDOWS", "1");
        const auto cfg  = HostCopyConfig::from_env(/*pin_experts_cli=*/true);
        const auto plan = plan_host_copy(cfg, layers, 50 * G, 0, 64 * G, 1);
        CHECK(cfg.pin_experts);
        CHECK(!plan.active);
        CHECK(plan.pin_experts_override);
        CHECK(plan.order.empty());
        clear_all_pin_env();
    }

    // 3. Loader context gates: -lm mmap (!load_auto), !use_mmap, no_host, no_alloc, !has_host_buft.
    {
        const auto base = HostCopyConfig::parse_strings("8", "6144", "front", "1", nullptr, nullptr, false, false);
        CHECK(plan_host_copy(base, layers, 50 * G, 0, 64 * G, 1).active);

        auto c1 = base; c1.load_auto = false;
        CHECK(!plan_host_copy(c1, layers, 50 * G, 0, 64 * G, 1).active);

        auto c2 = base; c2.use_mmap = false;
        CHECK(!plan_host_copy(c2, layers, 50 * G, 0, 64 * G, 1).active);

        auto c3 = base; c3.no_host = true;
        CHECK(!plan_host_copy(c3, layers, 50 * G, 0, 64 * G, 1).active);

        auto c4 = base; c4.no_alloc = true;
        CHECK(!plan_host_copy(c4, layers, 50 * G, 0, 64 * G, 1).active);

        auto c5 = base; c5.has_host_buft = false;
        CHECK(!plan_host_copy(c5, layers, 50 * G, 0, 64 * G, 1).active);
    }

    // 4. avail_bytes == 0 -> active policy, empty layer set, prefetch NOT skipped.
    {
        const auto cfg  = HostCopyConfig::parse_strings("8", "6144", "front", "1", nullptr, nullptr, false, false);
        const auto plan = plan_host_copy(cfg, layers, 0, 0, 64 * G, 1);
        CHECK(plan.active);
        CHECK(plan.layer_capped);
        CHECK(plan.budget_bytes == 0);
        CHECK(plan.order.empty());
        CHECK(plan.host_copy_bytes() == 0);
        CHECK(plan.skip_inplace_pin());
        CHECK(!plan.should_skip_full_prefetch());
    }
}

void test_layers_zero_vs_nonzero_inplace_pin_rule() {
    const size_t G = kHostCopyGiB;
    const size_t M = kHostCopyMiB;
    const auto layers = make_uniform_layers(28, 1600 * M);

    // 1. LAYERS=0 + RESERVE_MIB=6144 -> active, 0 whole layers, does NOT skip in-place pin!
    {
        const auto cfg  = HostCopyConfig::parse_strings("0", "6144", "front", "1", nullptr, nullptr, false, false);
        const auto plan = plan_host_copy(cfg, layers, 50 * G, 0, 64 * G, 1);
        CHECK(cfg.cap_set && cfg.pin_layers == 0);
        CHECK(cfg.reserve_set && cfg.reserve_mib == 6144);
        CHECK(plan.active);
        CHECK(!plan.layer_capped);
        CHECK(plan.order.empty());
        CHECK(plan.host_copy_bytes() == 0);
        CHECK(!plan.skip_inplace_pin());
        CHECK(!host_copy_skip_inplace(plan));
        CHECK(!plan.should_skip_full_prefetch());
        CHECK(plan.margin_bytes == 6 * G);
    }

    // 2. LAYERS=4 (with or without reserve) -> active, layer_capped=true, DOES skip in-place pin!
    {
        const auto cfg  = HostCopyConfig::parse_strings("4", "6144", "front", "1", nullptr, nullptr, false, false);
        const auto plan = plan_host_copy(cfg, layers, 50 * G, 0, 64 * G, 1);
        CHECK(plan.active);
        CHECK(plan.layer_capped);
        CHECK(plan.order.size() == 4);
        CHECK(plan.host_copy_bytes() == 4 * 1600 * M);
        CHECK(plan.skip_inplace_pin());
        CHECK(host_copy_skip_inplace(plan));
        CHECK(plan.should_skip_full_prefetch());
        CHECK(host_copy_should_skip_full_prefetch(plan));
    }

    // 3. LAYERS=26 with no reserve -> active, layer_capped=true, DOES skip in-place pin!
    {
        const auto cfg  = HostCopyConfig::parse_strings("26", nullptr, "front", "1", nullptr, nullptr, false, false);
        const auto plan = plan_host_copy(cfg, layers, 50 * G, 0, 64 * G, 1);
        CHECK(plan.active);
        CHECK(plan.layer_capped);
        CHECK(plan.skip_inplace_pin());
        CHECK(plan.margin_bytes == 4 * G);
        CHECK(plan.should_skip_full_prefetch());
    }

    // 4. Reserve only (LAYERS unset) -> active, layer_capped=false, does NOT skip in-place pin!
    {
        const auto cfg  = HostCopyConfig::parse_strings(nullptr, "6144", "front", "1", nullptr, nullptr, false, false);
        const auto plan = plan_host_copy(cfg, layers, 50 * G, 0, 64 * G, 1);
        CHECK(plan.active);
        CHECK(!plan.layer_capped);
        CHECK(!plan.order.empty());
        CHECK(!plan.skip_inplace_pin());
        CHECK(plan.should_skip_full_prefetch());
    }
}

void test_budget_coupling_and_worked_examples() {
    const size_t G = kHostCopyGiB;
    const size_t M = kHostCopyMiB;
    // Design doc worked example: 64 GiB RAM, 50 GiB available, n_dev=1, 28 layers of 1.6 GiB (1638.4 MiB ~ 1600 MiB).
    const size_t layer_1p6g = static_cast<size_t>(1.6 * static_cast<double>(G));
    const auto layers = make_uniform_layers(28, layer_1p6g);

    // 1. Default 4 GiB margin pin_budget: pin_budget(60G, 64G, 0, 1) == 28G.
    {
        const auto cfg = HostCopyConfig::parse_strings(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false, false);
        CHECK(host_copy_pin_budget(cfg, 60 * G, 64 * G, 0, 1) == 28 * G);
        CHECK(host_copy_pin_budget(cfg, 60 * G, 64 * G, 0, 2) == 14 * G);
    }

    // 2. Raised margin 6 GiB: pin_budget(60G, 64G, 0, 1, 6G) == 26G; ram_free=6G -> 0.
    {
        const auto cfg = HostCopyConfig::parse_strings(nullptr, "6144", nullptr, "1", nullptr, nullptr, false, false);
        CHECK(host_copy_pin_budget(cfg, 60 * G, 64 * G, 0, 1) == 26 * G);
        CHECK(host_copy_pin_budget(cfg, 6 * G, 64 * G, 0, 1) == 0);
        CHECK(host_copy_pin_budget(cfg, 5 * G, 64 * G, 0, 1) == 0);
    }

    // 3. Worked example A: RESERVE_MIB=6144, no CHONK_PIN_BUDGET_GIB -> budget = min(50-6, 32-6) = 26 GiB -> 16 layers.
    {
        const auto cfg  = HostCopyConfig::parse_strings(nullptr, "6144", "front", "1", nullptr, nullptr, false, false);
        const auto plan = plan_host_copy(cfg, layers, 50 * G, 0, 64 * G, 1);
        CHECK(plan.budget_bytes == 26 * G);
        CHECK(plan.order.size() == 16);
        CHECK(plan.host_copy_bytes() == 16 * layer_1p6g);
        CHECK(plan.host_copy_bytes() <= 26 * G);
        CHECK(plan.host_copy_bytes() + layer_1p6g > 26 * G);
    }

    // 4. Worked example B: RESERVE_MIB=6144 + CHONK_PIN_BUDGET_GIB=20 -> budget = min(44, 20) = 20 GiB -> 12 layers.
    {
        const auto cfg  = HostCopyConfig::parse_strings(nullptr, "6144", "front", "1", nullptr, "20", false, false);
        const auto plan = plan_host_copy(cfg, layers, 50 * G, 0, 64 * G, 1);
        CHECK(plan.budget_bytes == 20 * G);
        CHECK(plan.order.size() == 12);
        CHECK(plan.host_copy_bytes() == 12 * layer_1p6g);
        CHECK(plan.host_copy_bytes() <= 20 * G);
    }

    // 5. 4 GiB floor dominates smaller reserve (RESERVE_MIB=2048 < 4 GiB):
    //    ram_free=50G, CHONK_PIN_BUDGET_GIB=48 -> min(48G, 50G - max(4G, 2G)) = min(48G, 46G) = 46G.
    {
        const auto cfg  = HostCopyConfig::parse_strings(nullptr, "2048", "front", "1", nullptr, "48", false, false);
        const auto plan = plan_host_copy(cfg, make_uniform_layers(60, 1 * G), 50 * G, 0, 64 * G, 1);
        CHECK(plan.reserve_bytes == 2 * G);
        CHECK(plan.margin_bytes == 4 * G);
        CHECK(plan.budget_bytes == 46 * G);
        CHECK(plan.order.size() == 46);
    }

    // 6. CHONK_PIN_BUDGET_GIB with ram_total=0 still couples against ram_free - max(4 GiB, reserve).
    {
        const auto cfg  = HostCopyConfig::parse_strings(nullptr, "6144", "front", "1", nullptr, "20", false, false);
        const auto plan = plan_host_copy(cfg, make_uniform_layers(30, 1 * G), 24 * G, 0, 0, 1);
        // min(20G, 24G - 6G) = 18G
        CHECK(plan.budget_bytes == 18 * G);
        CHECK(plan.order.size() == 18);
    }

    // 7. Coupled remainder after CUDA_Host copy: n_pinned includes host_copy_bytes().
    {
        const auto cfg  = HostCopyConfig::parse_strings(nullptr, "6144", "front", "1", nullptr, "20", false, false);
        const auto plan = plan_host_copy(cfg, make_uniform_layers(10, 1 * G), 50 * G, 0, 64 * G, 1);
        CHECK(plan.host_copy_bytes() == 10 * G);
        // Remainder budget for in-place pin when 2 GiB already in table + 10 GiB in CUDA_Host = 8 GiB.
        const size_t rem = host_copy_pin_budget(cfg, 40 * G, 64 * G, 2 * G + plan.host_copy_bytes(), 1);
        CHECK(rem == 8 * G);
    }

    // 8. Multi-device division: n_dev=2 halves the CHONK_PIN_BUDGET_GIB ceiling.
    {
        const auto cfg  = HostCopyConfig::parse_strings(nullptr, "6144", "front", "1", nullptr, "20", false, false);
        const auto plan = plan_host_copy(cfg, make_uniform_layers(20, 1 * G), 50 * G, 0, 64 * G, 2);
        CHECK(plan.budget_bytes == 10 * G);
        CHECK(plan.order.size() == 10);
    }

    // 9. Zero remaining budget when already_reg_bytes >= limit.
    {
        const auto cfg  = HostCopyConfig::parse_strings(nullptr, "6144", "front", "1", nullptr, "20", false, false);
        const auto plan = plan_host_copy(cfg, make_uniform_layers(10, 1 * M), 50 * G, 20 * G, 64 * G, 1);
        CHECK(plan.active);
        CHECK(plan.budget_bytes == 0);
        CHECK(plan.order.empty());
    }
}

void test_ordering_visit_weight_and_first_overflow_stop() {
    const size_t G = kHostCopyGiB;
    const size_t M = kHostCopyMiB;

    // 1. Front order vs Back order with equal visit weights.
    {
        const auto layers = make_uniform_layers(6, 2 * G);
        const auto cfg_f  = HostCopyConfig::parse_strings("3", nullptr, "front", "1", nullptr, "20", false, false);
        const auto cfg_b  = HostCopyConfig::parse_strings("3", nullptr, "back",  "1", nullptr, "20", false, false);
        const auto pf = plan_host_copy(cfg_f, layers, 40 * G, 0, 64 * G, 1);
        const auto pb = plan_host_copy(cfg_b, layers, 40 * G, 0, 64 * G, 1);

        CHECK(pf.order == std::vector<int32_t>({ 0, 1, 2 }));
        CHECK(pb.order == std::vector<int32_t>({ 5, 4, 3 }));
        CHECK(host_copy_wants_layer(pf, 0) && host_copy_wants_layer(pf, 2) && !host_copy_wants_layer(pf, 3));
        CHECK(host_copy_wants_layer(pb, 5) && host_copy_wants_layer(pb, 3) && !host_copy_wants_layer(pb, 2));
    }

    // 2. Visit-weight ordering (e.g., looped middle layers visited 2x/3x per token).
    {
        std::vector<HostCopyLayer> layers = {
            { 0, 2 * G, 1.0 },
            { 1, 2 * G, 1.0 },
            { 2, 2 * G, 2.0 },
            { 3, 2 * G, 3.0 },
            { 4, 2 * G, 2.0 },
            { 5, 2 * G, 1.0 },
        };
        const auto cfg_f = HostCopyConfig::parse_strings("4", nullptr, "front", "1", nullptr, "20", false, false);
        const auto cfg_b = HostCopyConfig::parse_strings("4", nullptr, "back",  "1", nullptr, "20", false, false);
        const auto pf = plan_host_copy(cfg_f, layers, 40 * G, 0, 64 * G, 1);
        const auto pb = plan_host_copy(cfg_b, layers, 40 * G, 0, 64 * G, 1);

        // Front tie-break: 3 (w=3), 2 (w=2), 4 (w=2), 0 (w=1).
        CHECK(pf.order == std::vector<int32_t>({ 3, 2, 4, 0 }));
        // Back tie-break: 3 (w=3), 4 (w=2), 2 (w=2), 5 (w=1).
        CHECK(pb.order == std::vector<int32_t>({ 3, 4, 2, 5 }));
    }

    // 3. Planning-time first-overflow stop rule: a small later layer MUST NOT be picked after an overflow.
    {
        std::vector<HostCopyLayer> layers = {
            { 0, 4 * G, 1.0 },
            { 1, 4 * G, 1.0 },
            { 2, 5 * G, 1.0 }, // overflows 10 GiB budget (4 + 4 + 5 = 13 > 10)
            { 3, 100 * M, 1.0 }, // tiny layer that WOULD fit in leftover 2 GiB, must NOT be taken!
        };
        const auto cfg  = HostCopyConfig::parse_strings(nullptr, "4096", "front", "1", nullptr, "10", false, false);
        const auto plan = plan_host_copy(cfg, layers, 40 * G, 0, 64 * G, 1);
        CHECK(plan.budget_bytes == 10 * G);
        CHECK(plan.order == std::vector<int32_t>({ 0, 1 }));
        CHECK(plan.host_copy_bytes() == 8 * G);
        CHECK(!plan.wants_layer(2));
        CHECK(!plan.wants_layer(3));
    }

    // 4. Invalid/zero-byte and duplicate layer entries are ignored cleanly.
    {
        std::vector<HostCopyLayer> layers = {
            { -1, 1 * G, 1.0 },
            { 0, 0, 1.0 },
            { 1, 1 * G, 1.0 },
            { 1, 1 * G, 1.0 },
            { 2, 1 * G, 1.0 },
        };
        const auto cfg  = HostCopyConfig::parse_strings("5", nullptr, "front", "1", nullptr, "10", false, false);
        const auto plan = plan_host_copy(cfg, layers, 40 * G, 0, 64 * G, 1);
        CHECK(plan.order == std::vector<int32_t>({ 1, 2 }));
        CHECK(plan.host_copy_bytes() == 2 * G);
    }
}

void test_first_fallback_stop_rule_and_byte_tracking() {
    const size_t G = kHostCopyGiB;
    const auto layers = make_uniform_layers(6, 2 * G);
    const auto cfg    = HostCopyConfig::parse_strings("6", nullptr, "front", "1", nullptr, "20", false, false);

    // 1. Mid-plan allocation failure at layer 3 reverts layers 3, 4, 5 and never attempts 4 or 5.
    {
        auto plan = plan_host_copy(cfg, layers, 40 * G, 0, 64 * G, 1);
        CHECK(plan.order == std::vector<int32_t>({ 0, 1, 2, 3, 4, 5 }));
        CHECK(plan.host_copy_bytes() == 12 * G);
        CHECK(!plan.fallback_triggered);

        std::vector<int32_t> attempted;
        const size_t pinned = plan.execute_alloc([&](int32_t il, size_t bytes) {
            attempted.push_back(il);
            CHECK(bytes == 2 * G);
            return il < 3; // layer 3 fails CUDA_Host alloc
        });

        CHECK(pinned == 3);
        CHECK(attempted == std::vector<int32_t>({ 0, 1, 2, 3 })); // 4 and 5 never attempted
        CHECK(plan.fallback_triggered);
        CHECK(plan.order == std::vector<int32_t>({ 0, 1, 2 }));
        CHECK(plan.reverted == std::vector<int32_t>({ 3, 4, 5 }));
        CHECK(plan.host_copy_bytes() == 6 * G);
        CHECK(plan.wants_layer(0) && plan.wants_layer(1) && plan.wants_layer(2));
        CHECK(!plan.wants_layer(3) && !plan.wants_layer(4) && !plan.wants_layer(5));
        CHECK(plan.should_skip_full_prefetch());
    }

    // 2. Failure at the very first layer reverts ALL layers to mmap.
    {
        auto plan = plan_host_copy(cfg, layers, 40 * G, 0, 64 * G, 1);
        const size_t pinned = plan.execute_alloc([](int32_t, size_t) { return false; });
        CHECK(pinned == 0);
        CHECK(plan.fallback_triggered);
        CHECK(plan.order.empty());
        CHECK(plan.layers.empty());
        CHECK(plan.reverted == std::vector<int32_t>({ 0, 1, 2, 3, 4, 5 }));
        CHECK(plan.host_copy_bytes() == 0);
        CHECK(!plan.should_skip_full_prefetch());
    }

    // 3. Direct revert_from_layer(il) API + unknown layer is a no-op.
    {
        auto plan = plan_host_copy(cfg, layers, 40 * G, 0, 64 * G, 1);
        CHECK(plan.revert_from_layer(99) == 0);
        CHECK(!plan.fallback_triggered);
        CHECK(plan.order.size() == 6);

        const size_t n_rev = plan.revert_from_layer(4);
        CHECK(n_rev == 2);
        CHECK(plan.order == std::vector<int32_t>({ 0, 1, 2, 3 }));
        CHECK(plan.reverted == std::vector<int32_t>({ 4, 5 }));
        CHECK(plan.host_copy_bytes() == 8 * G);
        CHECK(host_copy_bytes(plan) == 8 * G);
    }

    // 4. Process-wide byte counter round-trip and double-sub clamp at 0.
    {
        host_copy_reset_bytes();
        CHECK(host_copy_bytes() == 0);
        host_copy_add_bytes(10 * G);
        CHECK(host_copy_bytes() == 10 * G);
        host_copy_sub_bytes(4 * G);
        CHECK(host_copy_bytes() == 6 * G);
        host_copy_sub_bytes(10 * G); // must clamp at 0, never underflow/wrap
        CHECK(host_copy_bytes() == 0);
        host_copy_sub_bytes(1);
        CHECK(host_copy_bytes() == 0);
    }

    // 5. Thread-local bind_host_copy / host_copy().
    {
        CHECK(host_copy() == nullptr);
        auto plan = plan_host_copy(cfg, layers, 40 * G, 0, 64 * G, 1);
        bind_host_copy(&plan);
        CHECK(host_copy() == &plan);
        CHECK(host_copy()->wants_layer(0));
        bind_host_copy(nullptr);
        CHECK(host_copy() == nullptr);
    }
}

void test_effective_max_in_graph() {
    // 1. 2-group partial pin: pinned dev_ok group (max=8) + pageable mmap tail (!dev_ok, max=0) -> 8!
    {
        const std::vector<InGraphGroupInfo> groups = {
            { true, true,  8, 1097, 128, false }, // 26-layer pinned CUDA_Host group
            { true, false, 0,   28, 128, false }, // 2-layer pageable mmap tail
        };
        CHECK(effective_max_in_graph(groups, 8, 0, 512) == 8);
    }

    // 2. Reversed group order (pageable tail first, tiny n_slots=4) still yields 8.
    {
        const std::vector<InGraphGroupInfo> groups = {
            { true, false, 0,    4, 128, false }, // tiny pageable tail must not zero or clamp!
            { true, true,  8, 1097, 128, false },
        };
        CHECK(effective_max_in_graph(groups, 8, 0, 512) == 8);
    }

    // 3. Two dev_ok groups: min strictly across dev_ok groups (min(8, 4) == 4).
    {
        const std::vector<InGraphGroupInfo> groups = {
            { true, true,  8, 512, 128, false },
            { true, true,  4, 512, 128, false },
            { true, false, 0,  16, 128, false },
        };
        CHECK(effective_max_in_graph(groups, 8, 0, 512) == 4);
    }

    // 4. All pageable (!dev_ok) -> 0 (matches mmap default).
    {
        const std::vector<InGraphGroupInfo> groups = {
            { true, false, 0, 512, 128, false },
            { true, false, 8, 512, 128, false }, // dev_ok=false ignores max_in_graph
        };
        CHECK(effective_max_in_graph(groups, 8, 0, 512) == 0);
    }

    // 5. Empty groups / max_batch == 0 -> 0.
    {
        const std::vector<InGraphGroupInfo> empty;
        CHECK(effective_max_in_graph(empty, 8, 0, 512) == 0);
        const std::vector<InGraphGroupInfo> no_layers = {
            { false, true, 8, 512, 128, false },
        };
        CHECK(effective_max_in_graph(no_layers, 8, 0, 512) == 0);
        const std::vector<InGraphGroupInfo> ok_group = {
            { true, true, 8, 512, 128, false },
        };
        CHECK(effective_max_in_graph(ok_group, 8, 0, 0) == 0);
    }

    // 6. Borrowed dev_ok group with borrow_n_tokens == 0: skipped when sibling is ok, 0 when alone.
    {
        const std::vector<InGraphGroupInfo> with_sibling = {
            { true, true, 8, 512, 128, false },
            { true, true, 8, 512, 128, true  },
        };
        CHECK(effective_max_in_graph(with_sibling, 8, 0, 512) == 8);
        CHECK(effective_max_in_graph(with_sibling, 8, 3, 512) == 3);
        CHECK(effective_max_in_graph(with_sibling, 8, 12, 512) == 8);

        const std::vector<InGraphGroupInfo> borrowed_only = {
            { true, true, 8, 512, 128, true },
        };
        CHECK(effective_max_in_graph(borrowed_only, 8, 0, 512) == 0);
        CHECK(effective_max_in_graph(borrowed_only, 8, 5, 512) == 5);
    }

    // 7. Slot clamp on a slot-starved dev_ok group: n_slots=16, n_expert=128, n_expert_used=8, max=8 -> 2.
    {
        const std::vector<InGraphGroupInfo> groups = {
            { true, true, 8, 16, 128, false },
        };
        CHECK(effective_max_in_graph(groups, 8, 0, 512) == 2);

        // Severely starved dev_ok group (4 / 8 == 0) legitimately clamps to 0.
        const std::vector<InGraphGroupInfo> starved = {
            { true, true, 8, 4, 128, false },
        };
        CHECK(effective_max_in_graph(starved, 8, 0, 512) == 0);
    }

    // 8. max_batch cap is respected.
    {
        const std::vector<InGraphGroupInfo> groups = {
            { true, true, 16, 512, 128, false },
        };
        CHECK(effective_max_in_graph(groups, 8, 0, 6) == 6);
    }
}

void test_select_prefill_pool_group() {
    // 1. Two non-borrowed groups {1097, 28} -> selects 1097 (index 0).
    {
        const std::vector<PrefillPoolGroup> groups = {
            { 0, 1097, 2, false, true },
            { 1,   28, 2, false, true },
        };
        const auto sel = select_prefill_pool_group(groups);
        CHECK(sel.pool_index == 0);
        CHECK(sel.pool_slots == 1097);
        CHECK(sel.multi_non_borrowed);
        CHECK(sel.banks_ok);
    }

    // 2. Reversed {28, 1097} -> selects 1097 (index 1).
    {
        const std::vector<PrefillPoolGroup> groups = {
            { 0,   28, 2, false, true },
            { 1, 1097, 2, false, true },
        };
        const auto sel = select_prefill_pool_group(groups);
        CHECK(sel.pool_index == 1);
        CHECK(sel.pool_slots == 1097);
        CHECK(sel.multi_non_borrowed);
        CHECK(sel.banks_ok);
    }

    // 3. Tie {100, 100} -> first group wins deterministically (index 0).
    {
        const std::vector<PrefillPoolGroup> groups = {
            { -1, 100, 2, false, true },
            { -1, 100, 2, false, true },
        };
        const auto sel = select_prefill_pool_group(groups);
        CHECK(sel.pool_index == 0);
        CHECK(sel.pool_slots == 100);
        CHECK(sel.multi_non_borrowed);
        CHECK(sel.banks_ok);
    }

    // 4. Borrowed group with larger slots is ignored.
    {
        const std::vector<PrefillPoolGroup> groups = {
            { 0, 5000, 2, true,  true }, // borrowed: ineligible
            { 1,  512, 2, false, true }, // non-borrowed: selected
            { 2,   64, 2, false, true },
        };
        const auto sel = select_prefill_pool_group(groups);
        CHECK(sel.pool_index == 1);
        CHECK(sel.pool_slots == 512);
        CHECK(sel.multi_non_borrowed);
        CHECK(sel.banks_ok);
    }

    // 5. All borrowed or empty -> pool_index == -1, banks_ok == false.
    {
        const std::vector<PrefillPoolGroup> borrowed = {
            { 0, 1024, 2, true,  true  },
            { 1, 2048, 2, false, false }, // empty layers ignored
        };
        const auto sel = select_prefill_pool_group(borrowed);
        CHECK(sel.pool_index == -1);
        CHECK(sel.pool_slots == 0);
        CHECK(!sel.multi_non_borrowed);
        CHECK(!sel.banks_ok);

        const std::vector<PrefillPoolGroup> empty;
        const auto sel_empty = select_prefill_pool_group(empty);
        CHECK(sel_empty.pool_index == -1);
    }

    // 6. Selected largest pool without 2 banks reports banks_ok == false.
    {
        const std::vector<PrefillPoolGroup> groups = {
            { 0, 1024, 1, false, true },
            { 1,  128, 2, false, true },
        };
        const auto sel = select_prefill_pool_group(groups);
        CHECK(sel.pool_index == 0);
        CHECK(sel.pool_slots == 1024);
        CHECK(!sel.banks_ok);
    }

    // 7. Per-route scan with repeated identical group_id does not falsely flag multi_non_borrowed.
    {
        const std::vector<PrefillPoolGroup> routes = {
            { 0, 1024, 2, false, true },
            { 0, 1024, 2, false, true },
            { 0, 1024, 2, false, true },
        };
        const auto sel = select_prefill_pool_group(routes);
        CHECK(sel.pool_index == 0);
        CHECK(!sel.multi_non_borrowed);
        CHECK(sel.banks_ok);
    }
}

void test_group_key_and_expert_name_parser() {
    // 1. Group key splits pinned_host=true vs pinned_host=false on same device+layout+scales.
    {
        const HostCopyGroupKey k_pinned{ 0, 1, 16, true  };
        const HostCopyGroupKey k_mmap  { 0, 1, 16, false };
        const HostCopyGroupKey k_same  { 0, 1, 16, true  };
        CHECK(k_pinned != k_mmap);
        CHECK(k_pinned == k_same);
    }

    // 2. Expert weight and scale tensor name parser.
    {
        int32_t il       = -1;
        bool    is_scale = false;

        CHECK(host_copy_parse_expert_layer("blk.0.ffn_gate_exps.weight", il, is_scale));
        CHECK(il == 0 && !is_scale);
        CHECK(host_copy_is_expert_weight("blk.0.ffn_gate_exps.weight"));

        CHECK(host_copy_parse_expert_layer("blk.27.ffn_gate_up_exps.weight", il, is_scale));
        CHECK(il == 27 && !is_scale);

        CHECK(host_copy_parse_expert_layer("blk.12.ffn_up_exps.scale", il, is_scale));
        CHECK(il == 12 && is_scale);
        CHECK(!host_copy_is_expert_weight("blk.12.ffn_up_exps.scale"));

        CHECK(host_copy_parse_expert_layer("blk.5.ffn_down_exps.input_scale", il, is_scale));
        CHECK(il == 5 && is_scale);
        CHECK(!host_copy_is_expert_weight("blk.5.ffn_down_exps.input_scale"));

        CHECK(!host_copy_parse_expert_layer("blk.5.ffn_down_exps.bias", il, is_scale));
        CHECK(!host_copy_parse_expert_layer("blk.5.attn_q.weight", il, is_scale));
        CHECK(!host_copy_parse_expert_layer("token_embd.weight", il, is_scale));
        CHECK(!host_copy_parse_expert_layer("blk.-1.ffn_gate_exps.weight", il, is_scale));
        CHECK(!host_copy_parse_expert_layer(nullptr, il, is_scale));
    }
}

} // namespace

int main() {
    test_env_parsing_and_invalid_values();
    test_windows_gate();
    test_pin_experts_precedence_and_loader_gates();
    test_layers_zero_vs_nonzero_inplace_pin_rule();
    test_budget_coupling_and_worked_examples();
    test_ordering_visit_weight_and_first_overflow_stop();
    test_first_fallback_stop_rule_and_byte_tracking();
    test_effective_max_in_graph();
    test_select_prefill_pool_group();
    test_group_key_and_expert_name_parser();

    std::printf("test-chonk-partial-pin: ALL PASS (%d checks)\n", g_checks);
    return 0;
}
