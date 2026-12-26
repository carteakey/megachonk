#include "chonk/moe-cache-lru.h"
#include "chonk/ostinato.h"
#include "chonk/host-copy-plan.h"
#include "chonk-draft-policy.h"

#undef NDEBUG
#include <cassert>

using namespace chonk;

static void slots(int policy) {
    moe_cache_lru lru;
    lru.init(2, 8, 4, policy);
    std::vector<int32_t> a(8, 4), b(8, 4);
    lru.slot_map = { a.data(), b.data() };
    auto step = [&](int row, std::vector<int32_t> ids) {
        std::vector<moe_cache_lru::fill> fills, cpu;
        size_t hits = 0;
        return lru.plan(row, ids.data(), ids.size(), 1, ids.size(), 0,
            [](size_t) -> size_t { return 0; }, fills, cpu, hits);
    };
    assert(step(0, {0, 1, 2, 3}));
    lru.dyn_floor = 2;
    assert(lru.pin_resident(a[0]));
    lru.set_cycle_pin(a[1], true);
    lru.set_cycle_pin(a[2], true);
    assert(lru.n_dyn_free() == 2 && lru.dyn_floor_rejects == 1);
    assert(!step(1, {0, 1, 2}));
    assert(step(1, {0, 1}));
    assert(step(0, {0, 1, 4, 5}));
    assert(lru.cycle_pin_c2_hits == 1 && lru.ostinato_pin_hits == 1);
    OstinatoConfig cfg;
    cfg.min_promote_crf = 0;
    cfg.max_swaps = 0;
    OstinatoPlanner::rebalance(cfg, lru, 4, 1, {1, 1});
    assert(lru.n_pinned == 1 && lru.n_cycle_pinned == 1 && lru.cycle_pin_broken == 0);
    if (policy >= 2) { assert(lru.head[7] == 1); }
    lru.clear_cycle_pin(0);
    assert(lru.n_dyn_free() == 3 && lru.cycle_pin_broken == 0);
}

int main() {
    for (int policy = 0; policy < 4; ++policy) { slots(policy); }
    constexpr size_t G = AeonsBudget::GiB;
    auto b = host_budget({}, 34*G, 64*G, 0, 1);
    b.host_copy_bytes = 3*G;
    assert(b.pin_remaining(0) == 25*G);
    assert(b.pin_remaining(-1) == 23*G);
    b.expert_store_pin_bytes = b.pin_remaining(1024);
    assert(b.loop_carry_request(2*G) == G);
    b.host_ram_free_bytes = 4*G + G/4;
    assert(b.carry_reservation(1024) == G/4);
    b.host_ram_free_bytes = 3*G;
    assert(!b.carry_reservation(-1) && !b.carry_reservation(1024));
    assert(AeonsBudget::deferred_registration(12*G, 10*G, 5*G) == 3*G);
    assert(AeonsBudget::deferred_registration(12*G, 6*G, 5*G) == 0);
    HostCopyConfig hc;
    hc.cap_set = hc.is_windows = hc.windows_opt_in = true;
    hc.pin_layers = 10;
    const std::vector<HostCopyLayer> layers = {{0, 2*G}, {1, 2*G}};
    const auto plan = plan_host_copy(hc, layers, 10*G, 2*G, 64*G, 1, 1024);
    assert(plan.budget_bytes == 3*G && plan.total_bytes == 2*G);
    {
        CarryCharge charge;
        charge.reset(G);
        assert(plan_host_copy(hc, layers, 40*G, 2*G, 64*G, 1, 1024, 3*G).budget_bytes == 21*G);
    }
    assert(CarryCharge::total.load() == 0);
    FillSource sources[] = {FillSource::Carry, FillSource::Carry, FillSource::Host};
    mark_direct_slices(sources, 128, 120, 136);
    assert(sources[0] == FillSource::Nvme && sources[1] == FillSource::Nvme && sources[2] == FillSource::Host);
    assert(route_mutator(true, true) == RouteMutator::CacheBias);
    assert(allow_ostinato(route_mutator(false, false)));
    assert(!allow_ostinato(route_mutator(false, true)));
    assert(!allow_ostinato(route_mutator(true, false)));
    AeonsAccounting acc;
    for (auto src : {FillSource::Host, FillSource::Carry, FillSource::Nvme}) { acc.fill(src); }
    acc.cpu_misses = 2;
    assert(acc.gpu_fills() == 3 && acc.misses() == 5);
    FootprintConfig cfg;
    cfg.enabled = true;
    DraftPolicy p({8, 8, 31, false}, {}, cfg);
    AeonsDraftObservation obs{7, 1, 1, 1, 300, 100, 2, 2, true};
    assert(obs.gpu_fills_before_psr() == 5);
    p.observe_footprint(obs);
    const double expected = 1.0 + cfg.rho_hit + 0.2 * cfg.beta_h2d + 0.1 * cfg.beta_nvme;
    assert(std::abs(p.verify_cost(1) - expected) < 1e-9);
    obs.delta_miss_h2d_carry++;
    obs.delta_miss_nvme = 0;
    p.observe_footprint(obs);
    const double nvme = 0.1 * (1.0 - cfg.alpha_down);
    const double next = 1.0 + cfg.rho_hit + (0.3 - nvme) * cfg.beta_h2d + nvme * cfg.beta_nvme;
    assert(std::abs(p.verify_cost(1) - next) < 1e-9);
}
