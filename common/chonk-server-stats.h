#pragma once

// GET /chonk_stats: the live counters of the MoE cache, the prefill and the waves of the server. Read-only.

#include "chonk-server-waves.h"

#include "json.h"
#include "../src/chonk/chonk-ext.h"

namespace server_chonk {

struct stats {
    llama_chonk_live_stats context;
    wave_counters          waves;
    bool    phase_pure    = false;
    double  prefill_part  = 0;
    int     n_generating  = 0;
    int     n_prompts     = 0;
    bool    sleeping      = false; // the model is unloaded, these are the last counters before that
};

// with or without an --api-prefix
inline bool is_stats_path(const std::string & path) {
    static const std::string route = "/chonk_stats";
    return path.size() >= route.size() && path.compare(path.size() - route.size(), route.size(), route) == 0;
}

inline common_json stats_json(const stats & s) {
    const auto mib = [](uint64_t bytes) { return double(bytes)/1048576.0; };
    const auto & c = s.context;
    const auto & w = s.waves;

    const uint64_t lookups = c.hits + c.misses;
    common_json res = {
        {"object",   "chonk.stats"},
        {"version",  1},
        {"sleeping", s.sleeping},
        {"moe_cache", {
            {"enabled",      c.moe_cache},
            {"cache_mib",    mib(c.cache_bytes)},
            {"borrow_mib",   mib(c.borrow_bytes)},
            {"layers",       c.layers},
            {"slots",        c.slots},
            {"lookups",      lookups},
            {"hits",         c.hits},
            {"misses",       c.misses},
            {"cpu_misses",   c.cpu_misses},
            {"hit_rate_pct", lookups ? 100.0*c.hits/lookups : 0.0},
            {"n_dyn_free", c.n_dyn_free},
            {"n_cycle_pinned", c.n_cycle_pinned},
            {"dyn_floor", c.dyn_floor},
            {"vram_miss_h2d_host", c.vram_miss_h2d_host},
            {"vram_miss_h2d_carry", c.vram_miss_h2d_carry},
            {"vram_miss_nvme", c.vram_miss_nvme},
            {"nvme_bytes", c.nvme_bytes},
            {"carry_saved_bytes", c.carry_saved_bytes},
            {"psr_calls", c.psr_calls},
            {"psr_replaced", c.psr_replaced},
            {"psr_bytes_saved_est", c.psr_bytes_saved_est},
            {"coprune_calls", c.coprune_calls},
            {"coprune_pruned", c.coprune_pruned},
            {"coprune_bytes_saved_est", c.coprune_bytes_saved_est},
            {"ostinato_pin_hits", c.ostinato_pin_hits},
            {"cycle_pin_c2_hits", c.cycle_pin_c2_hits},
            {"cycle_pin_broken", c.cycle_pin_broken},
            {"dyn_floor_rejects", c.dyn_floor_rejects},
            {"hybrid_cpu_routed", c.hybrid_cpu_routed},
            {"hybrid_gpu_routed", c.hybrid_gpu_routed},
            {"host_remain_mib", mib(c.host_remain_bytes)},
            {"h2d_mib",      mib(c.h2d_bytes)},
            {"nvme_direct_bytes", c.nvme_direct_bytes},
            {"nvme_direct_reads", c.nvme_direct_reads},
            {"nvme_direct_gbps",  c.nvme_direct_us ? double(c.nvme_direct_bytes)/1000.0/double(c.nvme_direct_us) : 0.0}, // 1e9 bytes/s
            {"ostinato",              c.ostinato},
            {"ostinato_pinned_slots", c.ostinato_pinned_slots},
            {"ostinato_rebalances",   c.ostinato_rebalances},
            {"ostinato_swaps",        c.ostinato_swaps},
            {"loop_vram_protect",       c.loop_vram_protect},
            {"loop_carry",              c.loop_carry},
            {"loop_carry_pinned",       c.loop_carry_pinned},
            {"loop_carry_mib",          mib(c.loop_carry_bytes)},
            {"loop_carry_slots",        c.loop_carry_slots},
            {"loop_carry_rows_admit",   c.loop_carry_rows_admit},
            {"loop_carry_lookups",      c.loop_carry_lookups},
            {"loop_carry_hits",         c.loop_carry_hits},
            {"loop_carry_c2_hits",      c.loop_carry_c2_hits},
            {"loop_carry_saved_mib",    mib(c.loop_carry_saved_bytes)},
            {"loop_carry_c2_saved_mib", mib(c.loop_carry_c2_saved_bytes)},
            {"loop_carry_evictions",    c.loop_carry_evictions},
            {"host_tier",               c.host_tier},
            {"host_tier_pinned",        c.host_tier_pinned},
            {"host_tier_looped_only",   c.host_tier_looped_only},
            {"host_tier_policy",        c.host_tier_policy},
            {"host_tier_mib",           mib(c.host_tier_bytes)},
            {"host_tier_pinned_mib",    mib(c.host_tier_pinned_bytes)},
            {"host_tier_pageable_mib",  mib(c.host_tier_pageable_bytes)},
            {"host_tier_slots",         c.host_tier_slots},
            {"host_tier_classes",       c.host_tier_classes},
            {"host_tier_chunks",        c.host_tier_chunks},
            {"host_tier_rows_admit",    c.host_tier_rows_admit},
            {"host_tier_lookups",       c.host_tier_lookups},
            {"host_tier_hits",          c.host_tier_hits},
            {"host_tier_misses",        c.host_tier_misses},
            {"host_tier_c2_hits",       c.host_tier_c2_hits},
            {"host_tier_saved_mib",     mib(c.host_tier_saved_bytes)},
            {"host_tier_evictions",     c.host_tier_evictions},
            {"host_tier_ghost_hits",    c.host_tier_ghost_hits},
        }},
        {"prefill", {
            {"sweeps",        c.sweeps},
            {"sweep_tokens",  c.sweep_tokens},
            {"sweep_failed",  c.sweep_failed},
            {"sweep_ms",      c.sweep_ms},
            {"sweep_h2d_mib", mib(c.sweep_h2d_bytes)},
            {"bulk_batches",  c.prefill_batches},
            {"bulk_layers",   c.prefill_layers},
            {"bulk_h2d_mib",  mib(c.prefill_h2d_bytes)},
            {"bulk_d2d_mib",  mib(c.prefill_d2d_bytes)},
        }},
        {"decode", {
            {"steps", w.decode + w.mixed},
            {"rows",  w.decode_rows},
        }},
        {"waves", {
            {"phase_pure",        s.phase_pure},
            {"last",              wave_name(w.last)},
            {"last_rows",         w.last_rows},
            {"generating",        s.n_generating},
            {"prompts",           s.n_prompts},
            {"decode",            w.decode},
            {"prefill",           w.prefill},
            {"mixed",             w.mixed},
            {"mixed_avoided",     w.mixed_avoided},
            {"prefill_overdue",   w.overdue},
            {"prefill_rows",      w.prefill_rows},
            {"trickle_rows",      w.trickle_rows},
            {"max_decode_skip",   w.max_skip},
            {"decode_ms",         w.decode_us/1000.0},
            {"prefill_ms",        w.prefill_us/1000.0},
            {"prefill_part",      s.prefill_part},
        }},
    };
    // what LLAMA_MOE_CACHE_STATS=1 prints at exit, for scripts that end the server with TerminateProcess
    const common_json receipt = common_json::parse_no_throw(c.receipt);
    if (receipt.is_object()) {
        res["moe_cache_stats"] = receipt;
    } else {
        res["moe_cache_stats"] = nullptr;
    }
    res["moe_cache_stats_tokens_counted"] = c.tokens_counted;
    return res;
}

} // namespace server_chonk
