#pragma once

// Wave 0.2: bounded whole-layer CUDA_Host copy planner and mixed-group helpers.
// Pure C++17 header-only, zero CUDA or ggml dependencies, directly testable on CPU.
//
// Based on V3sr/chonk.cpp#15 (@carteakey)
// Co-authored-by: Kartikey Chauhan <kartikeychauhan27@gmail.com>

#include "aeons-budget.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace chonk {

constexpr size_t kHostCopyMiB           = 1024ull * 1024ull;
constexpr size_t kHostCopyGiB           = 1024ull * 1024ull * 1024ull;
constexpr size_t kHostCopyDefaultMargin = 4ull * kHostCopyGiB;

enum class HostCopyOrder {
    Front = 0,
    Back  = 1,
};

struct HostCopyLayer {
    int32_t il           = -1;
    size_t  bytes        = 0;   // sum of expert weights + .scale + .input_scale of that layer
    double  visit_weight = 1.0; // relative visit weight (>0); equal weights break ties by layer index
};

namespace detail {

inline bool host_copy_read_env(const char * name, std::string & out) {
    out.clear();
    if (name == nullptr || *name == '\0') {
        return false;
    }
#ifdef _MSC_VER
    char * buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) {
        return false;
    }
    out.assign(buf);
    std::free(buf);
    return !out.empty();
#else
    const char * val = std::getenv(name);
    if (val == nullptr || *val == '\0') {
        return false;
    }
    out.assign(val);
    return true;
#endif
}

struct ParsedInt64 {
    bool    present = false;
    bool    valid   = false;
    int64_t value   = 0;
};

// Strict non-negative base-10 integer parser (rejects whitespace, sign, trailing junk, overflow).
inline ParsedInt64 host_copy_parse_nonneg_i64(const char * s) {
    ParsedInt64 r;
    if (s == nullptr || *s == '\0') {
        return r;
    }
    r.present = true;
    uint64_t acc = 0;
    const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    for (const char * p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return r;
        }
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (acc > (max_i64 - d) / 10ull) {
            return r;
        }
        acc = acc * 10ull + d;
    }
    r.valid = true;
    r.value = static_cast<int64_t>(acc);
    return r;
}

struct ParsedDouble {
    bool   present = false;
    bool   valid   = false;
    double value   = 0.0;
};

// Strict positive finite double parser for CHONK_PIN_BUDGET_GIB.
inline ParsedDouble host_copy_parse_pos_double(const char * s) {
    ParsedDouble r;
    if (s == nullptr || *s == '\0') {
        return r;
    }
    r.present = true;
    char * end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v) || v <= 0.0) {
        return r;
    }
    r.valid = true;
    r.value = v;
    return r;
}

inline bool host_copy_is_one(const char * s) {
    return s != nullptr && std::strcmp(s, "1") == 0;
}

inline double host_copy_norm_weight(double w) {
    return (std::isfinite(w) && w > 0.0) ? w : 0.0;
}

inline std::atomic<size_t> & host_copy_global_bytes_storage() {
    static std::atomic<size_t> total{ 0 };
    return total;
}

} // namespace detail

struct HostCopyConfig {
    bool          reserve_set     = false;
    int64_t       reserve_mib     = 0;                   // LLAMA_MOE_PIN_RESERVE_MIB
    bool          cap_set         = false;
    int64_t       pin_layers      = 0;                   // LLAMA_MOE_PIN_LAYERS
    HostCopyOrder order           = HostCopyOrder::Front; // LLAMA_MOE_PIN_ORDER (front|back)
    bool          windows_opt_in  = false;               // LLAMA_MOE_PIN_WINDOWS=1
    bool          is_windows      =
#ifdef _WIN32
        true;
#else
        false;
#endif
    bool          pin_experts     = false;               // --pin-experts or LLAMA_MOE_PIN_EXPERTS=1
    bool          pin_budget_set  = false;
    double        pin_budget_gib  = 0.0;                 // CHONK_PIN_BUDGET_GIB

    // Loader context gates required for active partial CUDA_Host copy.
    bool          load_auto       = true;
    bool          use_mmap        = true;
    bool          no_host         = false;
    bool          no_alloc        = false;
    bool          has_host_buft   = true;

    // Parse diagnostics for warning/logging at the integration layer.
    bool          invalid_reserve = false;
    bool          invalid_layers  = false;
    bool          invalid_order   = false;
    bool          invalid_budget  = false;

    bool requested() const {
        return (reserve_set && reserve_mib > 0) || (cap_set && pin_layers > 0);
    }

    bool windows_ok() const {
        return !is_windows || windows_opt_in;
    }

    size_t reserve_bytes() const {
        if (!reserve_set || reserve_mib <= 0) {
            return 0;
        }
        const uint64_t mib = static_cast<uint64_t>(reserve_mib);
        if (mib > std::numeric_limits<size_t>::max() / kHostCopyMiB) {
            return std::numeric_limits<size_t>::max();
        }
        return static_cast<size_t>(mib) * kHostCopyMiB;
    }

    size_t effective_margin() const {
        return (std::max)(kHostCopyDefaultMargin, reserve_bytes());
    }

    static HostCopyConfig parse_strings(
            const char * pin_layers_str,
            const char * reserve_mib_str,
            const char * order_str,
            const char * windows_str,
            const char * pin_experts_str,
            const char * pin_budget_gib_str,
            bool         pin_experts_cli = false,
            bool         is_windows_platform =
#ifdef _WIN32
                true
#else
                false
#endif
    ) {
        HostCopyConfig cfg;
        cfg.is_windows     = is_windows_platform;
        cfg.windows_opt_in = detail::host_copy_is_one(windows_str);
        cfg.pin_experts    = pin_experts_cli || detail::host_copy_is_one(pin_experts_str);

        const auto p_layers = detail::host_copy_parse_nonneg_i64(pin_layers_str);
        if (p_layers.present) {
            if (p_layers.valid) {
                cfg.cap_set    = true;
                cfg.pin_layers = p_layers.value;
            } else {
                cfg.invalid_layers = true;
            }
        }

        const auto p_reserve = detail::host_copy_parse_nonneg_i64(reserve_mib_str);
        if (p_reserve.present) {
            if (p_reserve.valid) {
                cfg.reserve_set = true;
                cfg.reserve_mib = p_reserve.value;
            } else {
                cfg.invalid_reserve = true;
            }
        }

        if (order_str != nullptr && *order_str != '\0') {
            if (std::strcmp(order_str, "front") == 0) {
                cfg.order = HostCopyOrder::Front;
            } else if (std::strcmp(order_str, "back") == 0) {
                cfg.order = HostCopyOrder::Back;
            } else {
                cfg.order         = HostCopyOrder::Front;
                cfg.invalid_order = true;
            }
        }

        const auto p_budget = detail::host_copy_parse_pos_double(pin_budget_gib_str);
        if (p_budget.present) {
            if (p_budget.valid) {
                cfg.pin_budget_set = true;
                cfg.pin_budget_gib = p_budget.value;
            } else {
                cfg.invalid_budget = true;
            }
        }

        return cfg;
    }

    static HostCopyConfig from_env(bool pin_experts_cli = false) {
        std::string s_layers, s_reserve, s_order, s_win, s_experts, s_budget;
        const bool h_layers  = detail::host_copy_read_env("LLAMA_MOE_PIN_LAYERS", s_layers);
        const bool h_reserve = detail::host_copy_read_env("LLAMA_MOE_PIN_RESERVE_MIB", s_reserve);
        const bool h_order   = detail::host_copy_read_env("LLAMA_MOE_PIN_ORDER", s_order);
        const bool h_win     = detail::host_copy_read_env("LLAMA_MOE_PIN_WINDOWS", s_win);
        const bool h_experts = detail::host_copy_read_env("LLAMA_MOE_PIN_EXPERTS", s_experts);
        const bool h_budget  = detail::host_copy_read_env("CHONK_PIN_BUDGET_GIB", s_budget);
        return parse_strings(
            h_layers  ? s_layers.c_str()  : nullptr,
            h_reserve ? s_reserve.c_str() : nullptr,
            h_order   ? s_order.c_str()   : nullptr,
            h_win     ? s_win.c_str()     : nullptr,
            h_experts ? s_experts.c_str() : nullptr,
            h_budget  ? s_budget.c_str()  : nullptr,
            pin_experts_cli);
    }
};

// Coupled host-pin budget shared by whole-layer CUDA_Host copy and ExpertStore::pin:
// min(limit - n_pinned, ram_free - margin), where margin = max(4 GiB, reserve_bytes) and
// limit = (CHONK_PIN_BUDGET_GIB if set else ram_total/2 - margin) / max(1, n_dev).
inline AeonsBudget host_budget(
        const HostCopyConfig & cfg,
        size_t                 ram_free,
        size_t                 ram_total,
        size_t                 n_pinned,
        size_t                 n_dev,
        size_t                 margin_override = 0) {
    const size_t margin    = (std::max)(kHostCopyDefaultMargin, margin_override > 0 ? margin_override : cfg.effective_margin());
    const size_t devs      = (std::max)(n_dev, size_t(1));
    const size_t limit_def = (ram_total / 2 > margin ? ram_total / 2 - margin : 0) / devs;

    size_t limit = limit_def;
    if (cfg.pin_budget_set && std::isfinite(cfg.pin_budget_gib) && cfg.pin_budget_gib > 0.0) {
        const double raw_bytes = cfg.pin_budget_gib * static_cast<double>(kHostCopyGiB);
        const double cap_bytes = ram_total > 0
            ? (std::min)(raw_bytes, static_cast<double>(ram_total))
            : raw_bytes;
        const size_t cap_sz = cap_bytes >= static_cast<double>(std::numeric_limits<size_t>::max())
            ? std::numeric_limits<size_t>::max()
            : static_cast<size_t>(cap_bytes);
        limit = cap_sz / devs;
    }

    AeonsBudget b;
    b.host_margin_bytes = margin;
    b.host_ram_free_bytes = ram_free;
    b.host_pin_limit_bytes = limit;
    b.expert_store_pin_bytes = n_pinned;
    return b;
}

inline size_t host_copy_pin_budget(const HostCopyConfig & cfg, size_t ram_free, size_t ram_total,
                                   size_t n_pinned, size_t n_dev, size_t margin_override = 0) {
    return host_budget(cfg, ram_free, ram_total, n_pinned, n_dev, margin_override).host_remain();
}

// Both pageable and pinned carry pools consume the shared physical memory budget.
struct CarryCharge {
    inline static std::atomic<size_t> total{0};
    size_t bytes = 0;

    CarryCharge() = default;
    CarryCharge(const CarryCharge &) = delete;
    CarryCharge & operator=(const CarryCharge &) = delete;
    ~CarryCharge() { reset(0); }

    void reset(size_t n) {
        if (n > bytes) {
            total.fetch_add(n - bytes);
        } else {
            total.fetch_sub(bytes - n);
        }
        bytes = n;
    }
};

struct HostCopyPlan {
    bool                        active               = false; // partial policy active (even if 0 layers fit)
    bool                        layer_capped         = false; // cap_set && pin_layers > 0
    bool                        windows_blocked      = false; // ignored on Windows without LLAMA_MOE_PIN_WINDOWS=1
    bool                        pin_experts_override = false; // ignored because --pin-experts / LLAMA_MOE_PIN_EXPERTS=1
    bool                        fallback_triggered   = false; // true after any allocation fallback revert
    size_t                      reserve_bytes        = 0;
    size_t                      margin_bytes         = kHostCopyDefaultMargin;
    size_t                      budget_bytes         = 0;
    size_t                      total_bytes          = 0;     // exact sum of bytes for currently selected layers
    std::vector<int32_t>        order;                        // selected layer IDs in allocation order
    std::vector<size_t>         order_bytes;                  // parallel byte sizes for each layer in `order`
    std::unordered_set<int32_t> layers;                       // fast membership test for selected layers
    std::vector<int32_t>        reverted;                     // layer IDs reverted to mmap by first-fallback stop

    // Bytes currently planned/committed to CUDA_Host whole-layer copy.
    size_t host_copy_bytes() const {
        return total_bytes;
    }

    // LLAMA_MOE_PIN_LAYERS > 0 skips post-init in-place mmap pinning.
    // LLAMA_MOE_PIN_LAYERS == 0 plus a reserve does NOT skip in-place pinning.
    bool skip_inplace_pin() const {
        return active && layer_capped;
    }

    // Skip full mmap prefetch (MAP_POPULATE / MADV_WILLNEED) whenever whole layers will be copied to CUDA_Host.
    bool should_skip_full_prefetch() const {
        return active && !order.empty();
    }

    bool wants_layer(int32_t il) const {
        return active && layers.count(il) != 0;
    }

    // First-fallback stop rule: if allocation of layer at index `idx` fails (or falls back to pageable CPU),
    // revert layer `idx` and ALL subsequent layers in `order` to mmap. Returns count of reverted layers.
    size_t revert_from_index(size_t idx) {
        if (idx >= order.size()) {
            return 0;
        }
        const size_t n_rev = order.size() - idx;
        for (size_t i = idx; i < order.size(); ++i) {
            layers.erase(order[i]);
            reverted.push_back(order[i]);
            if (i < order_bytes.size()) {
                total_bytes = total_bytes > order_bytes[i] ? total_bytes - order_bytes[i] : 0;
            }
        }
        order.resize(idx);
        if (order_bytes.size() > idx) {
            order_bytes.resize(idx);
        }
        fallback_triggered = true;
        return n_rev;
    }

    // First-fallback stop rule by layer ID: finds `failed_il` in `order` and reverts it plus all subsequent layers.
    size_t revert_from_layer(int32_t failed_il) {
        for (size_t i = 0; i < order.size(); ++i) {
            if (order[i] == failed_il) {
                return revert_from_index(i);
            }
        }
        return 0;
    }

    // Drive layer-by-layer allocation in planned order, enforcing the first-fallback stop rule.
    // `alloc_layer(int32_t il, size_t bytes) -> bool`: returns true iff CUDA_Host allocation succeeded.
    // On the first false return, reverts that layer and every subsequent layer without attempting later layers.
    // Returns the number of layers that remain allocated in CUDA_Host.
    template <typename AllocFn>
    size_t execute_alloc(AllocFn && alloc_layer) {
        for (size_t i = 0; i < order.size(); ++i) {
            const size_t sz = i < order_bytes.size() ? order_bytes[i] : 0;
            if (!alloc_layer(order[i], sz)) {
                revert_from_index(i);
                break;
            }
        }
        return order.size();
    }
};

// Pure whole-layer greedy CUDA_Host copy planner.
// Precedence:
//   1. Partial env unset -> inactive.
//   2. Windows guard (is_windows && !windows_opt_in) -> inactive (windows_blocked=true).
//   3. --pin-experts / LLAMA_MOE_PIN_EXPERTS=1 -> inactive (pin_experts_override=true).
//   4. Loader gates (!load_auto || !use_mmap || no_host || no_alloc || !has_host_buft) -> inactive.
//   5. Active: budget = min(avail_eff - reserve, host_copy_pin_budget(..., max(4 GiB, reserve))).
//      Order candidates by descending visit_weight, then Front (ascending il) or Back (descending il).
//      Greedy whole-layer selection stops at the first layer that exceeds remaining budget.
inline HostCopyPlan plan_host_copy(
        const HostCopyConfig &             cfg,
        const std::vector<HostCopyLayer> & layers_bytes,
        size_t                             avail_bytes,
        size_t                             already_reg_bytes = 0,
        size_t                             ram_total         = 0,
        size_t                             n_dev             = 1,
        int32_t                            carry_mib         = 0,
        size_t                             copied_bytes      = 0) {
    HostCopyPlan plan;

    if (!cfg.requested()) {
        return plan;
    }

    if (!cfg.windows_ok()) {
        plan.windows_blocked = true;
        return plan;
    }

    if (cfg.pin_experts) {
        plan.pin_experts_override = true;
        return plan;
    }

    if (!cfg.load_auto || !cfg.use_mmap || cfg.no_host || cfg.no_alloc || !cfg.has_host_buft) {
        return plan;
    }

    plan.active        = true;
    plan.layer_capped  = cfg.cap_set && cfg.pin_layers > 0;
    plan.reserve_bytes = cfg.reserve_bytes();
    plan.margin_bytes  = cfg.effective_margin();

    if (avail_bytes == 0) {
        plan.budget_bytes = 0;
        return plan;
    }

    // On Windows WDDM defers cudaHostRegister commit, so subtract already-registered bytes from avail.
    const size_t avail_eff = cfg.is_windows
        ? (avail_bytes > already_reg_bytes ? avail_bytes - already_reg_bytes : 0)
        : avail_bytes;
    auto ledger = host_budget(cfg, avail_eff, ram_total, already_reg_bytes, n_dev, plan.margin_bytes);
    ledger.host_copy_bytes = copied_bytes;
    ledger.loop_carry_bytes = CarryCharge::total.load();
    plan.budget_bytes = ledger.pin_remaining(carry_mib);

    const size_t max_layers = cfg.cap_set
        ? static_cast<size_t>((std::max)(int64_t(0), cfg.pin_layers))
        : layers_bytes.size();

    if (max_layers == 0 || plan.budget_bytes == 0 || layers_bytes.empty()) {
        return plan;
    }

    std::vector<HostCopyLayer> candidates;
    candidates.reserve(layers_bytes.size());
    for (const auto & layer : layers_bytes) {
        if (layer.il >= 0 && layer.bytes > 0) {
            candidates.push_back(layer);
        }
    }

    const bool back = (cfg.order == HostCopyOrder::Back);
    std::sort(candidates.begin(), candidates.end(), [back](const HostCopyLayer & a, const HostCopyLayer & b) {
        const double wa = detail::host_copy_norm_weight(a.visit_weight);
        const double wb = detail::host_copy_norm_weight(b.visit_weight);
        if (wa != wb) {
            return wa > wb;
        }
        return back ? (a.il > b.il) : (a.il < b.il);
    });

    for (const auto & c : candidates) {
        if (plan.order.size() >= max_layers) {
            break;
        }
        if (plan.layers.count(c.il) != 0) {
            continue;
        }
        // First-overflow stop rule: never skip ahead to a smaller later layer.
        if (c.bytes > plan.budget_bytes - plan.total_bytes) {
            break;
        }
        plan.order.push_back(c.il);
        plan.order_bytes.push_back(c.bytes);
        plan.layers.insert(c.il);
        plan.total_bytes += c.bytes;
    }

    return plan;
}

// Free-function accessors mirroring the ExpertStore seam surface.
inline bool host_copy_wants_layer(const HostCopyPlan & plan, int32_t il) {
    return plan.wants_layer(il);
}

inline bool host_copy_skip_inplace(const HostCopyPlan & plan) {
    return plan.skip_inplace_pin();
}

inline bool host_copy_should_skip_full_prefetch(const HostCopyPlan & plan) {
    return plan.should_skip_full_prefetch();
}

inline size_t host_copy_bytes(const HostCopyPlan & plan) {
    return plan.host_copy_bytes();
}

// Process-wide committed CUDA_Host copy byte counter (saturating subtract, safe against double-sub).
inline void host_copy_add_bytes(size_t n) {
    detail::host_copy_global_bytes_storage().fetch_add(n, std::memory_order_relaxed);
}

inline void host_copy_sub_bytes(size_t n) {
    auto & storage = detail::host_copy_global_bytes_storage();
    size_t cur = storage.load(std::memory_order_relaxed);
    while (true) {
        const size_t next = cur > n ? cur - n : 0;
        if (storage.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
            break;
        }
    }
}

inline size_t host_copy_bytes() {
    return detail::host_copy_global_bytes_storage().load(std::memory_order_relaxed);
}

inline void host_copy_reset_bytes() {
    detail::host_copy_global_bytes_storage().store(0, std::memory_order_relaxed);
}

// Thread-local binding for the duration of load_tensors (avoids modifying llama-model-loader.h).
inline const HostCopyPlan * & host_copy_tls_slot() {
    static thread_local const HostCopyPlan * current = nullptr;
    return current;
}

inline void bind_host_copy(const HostCopyPlan * plan) {
    host_copy_tls_slot() = plan;
}

inline const HostCopyPlan * host_copy() {
    return host_copy_tls_slot();
}

// Parses MoE expert tensor names: blk.<N>.ffn_{gate,up,down,gate_up}_exps.{weight,scale,input_scale}.
// Returns true if `tensor_name` is an expert weight or scale tensor and populates `il_out` and `is_scale_out`.
inline bool host_copy_parse_expert_layer(const char * tensor_name, int32_t & il_out, bool & is_scale_out) {
    il_out       = -1;
    is_scale_out = false;
    if (tensor_name == nullptr || std::strncmp(tensor_name, "blk.", 4) != 0) {
        return false;
    }
    const char * p = tensor_name + 4;
    if (*p < '0' || *p > '9') {
        return false;
    }
    uint64_t il = 0;
    const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    while (*p >= '0' && *p <= '9') {
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (il > (max_i32 - d) / 10ull) {
            return false;
        }
        il = il * 10ull + d;
        ++p;
    }
    if (*p != '.') {
        return false;
    }
    ++p;

    static const char * const kPrefixes[] = {
        "ffn_gate_exps.",
        "ffn_up_exps.",
        "ffn_down_exps.",
        "ffn_gate_up_exps.",
    };
    const char * suffix = nullptr;
    for (const char * pref : kPrefixes) {
        const size_t len = std::strlen(pref);
        if (std::strncmp(p, pref, len) == 0) {
            suffix = p + len;
            break;
        }
    }
    if (suffix == nullptr) {
        return false;
    }
    if (std::strcmp(suffix, "weight") == 0) {
        il_out       = static_cast<int32_t>(il);
        is_scale_out = false;
        return true;
    }
    if (std::strcmp(suffix, "scale") == 0 || std::strcmp(suffix, "input_scale") == 0) {
        il_out       = static_cast<int32_t>(il);
        is_scale_out = true;
        return true;
    }
    return false;
}

inline bool host_copy_is_expert_weight(const char * tensor_name) {
    int32_t il       = -1;
    bool    is_scale = false;
    return host_copy_parse_expert_layer(tensor_name, il, is_scale) && !is_scale;
}

// ---- Mixed-group cache helpers (group split, in-graph limit, streaming prefill pool) ----

struct HostCopyGroupKey {
    int32_t device_id   = 0;
    int32_t layout_id   = 0;
    int64_t scale_rows  = 0;
    bool    pinned_host = false;

    bool operator==(const HostCopyGroupKey & other) const {
        return device_id == other.device_id &&
               layout_id == other.layout_id &&
               scale_rows == other.scale_rows &&
               pinned_host == other.pinned_host;
    }

    bool operator!=(const HostCopyGroupKey & other) const {
        return !(*this == other);
    }
};

struct PrefillPoolGroup {
    int32_t group_id    = -1;    // optional stable group id (<0 => use array index)
    int64_t n_slots     = 0;
    size_t  n_banks     = 2;
    bool    is_borrowed = false;
    bool    has_layers  = true;
};

struct PrefillPoolSelection {
    int32_t pool_index         = -1;    // index in input span/vector, or -1 if no eligible group
    int64_t pool_slots         = 0;
    bool    multi_non_borrowed = false; // true when >= 2 distinct non-borrowed groups exist
    bool    banks_ok           = false; // true iff selected pool owns exactly 2 banks
};

// Select the prefill streaming pool: largest `n_slots` among non-borrowed groups.
// Strict `>` comparison: first eligible group wins ties deterministically.
inline PrefillPoolSelection select_prefill_pool_group(
        const PrefillPoolGroup * groups,
        size_t                   n_groups) {
    PrefillPoolSelection res;
    if (groups == nullptr || n_groups == 0) {
        return res;
    }
    bool    has_first_id = false;
    int32_t first_id     = -1;
    for (size_t i = 0; i < n_groups; ++i) {
        const auto & g = groups[i];
        if (!g.has_layers || g.is_borrowed) {
            continue;
        }
        const int32_t eff_id = g.group_id >= 0 ? g.group_id : static_cast<int32_t>(i);
        if (!has_first_id) {
            has_first_id = true;
            first_id     = eff_id;
        } else if (eff_id != first_id) {
            res.multi_non_borrowed = true;
        }
        if (res.pool_index < 0 || g.n_slots > res.pool_slots) {
            res.pool_index = static_cast<int32_t>(i);
            res.pool_slots = g.n_slots;
            res.banks_ok   = (g.n_banks == 2);
        }
    }
    return res;
}

inline PrefillPoolSelection select_prefill_pool_group(const std::vector<PrefillPoolGroup> & groups) {
    return select_prefill_pool_group(groups.data(), groups.size());
}

struct InGraphGroupInfo {
    bool    has_layers   = true;  // !g.layers.empty()
    bool    dev_ok       = false; // g.dev.ok
    int64_t max_in_graph = 0;     // g.dev.max_in_graph
    int64_t n_slots      = 0;     // g.n_slots
    int64_t n_expert     = 0;     // g.ref[0]->ne[2]
    bool    is_borrowed  = false; // pimpl->is_borrowed(ig)
};

// Effective model-wide in-graph token limit: min strictly across `dev_ok` groups.
// Pageable tail groups (!dev_ok or max_in_graph <= 0) are ignored so a small mmap tail
// cannot zero speculative draft width or borrowing for pinned groups.
// Borrowed groups with borrow_n_tokens == 0 are skipped (returning 0 only if no other group is ok).
inline uint32_t effective_max_in_graph(
        const InGraphGroupInfo * groups,
        size_t                   n_groups,
        int64_t                  n_expert_used,
        uint32_t                 borrow_n_tokens,
        uint32_t                 max_batch) {
    if (groups == nullptr || n_groups == 0 || max_batch == 0) {
        return 0;
    }
    uint32_t lim    = max_batch;
    bool     any_ok = false;
    for (size_t i = 0; i < n_groups; ++i) {
        const auto & g = groups[i];
        if (!g.has_layers) {
            continue;
        }
        if (!g.dev_ok || g.max_in_graph <= 0) {
            continue;
        }
        int64_t n_max = g.max_in_graph;
        if (g.is_borrowed) {
            if (borrow_n_tokens == 0) {
                continue;
            }
            n_max = (std::min)(n_max, static_cast<int64_t>(borrow_n_tokens));
        }
        if (g.n_slots < g.n_expert && n_expert_used > 0) {
            n_max = (std::min)(n_max, g.n_slots / n_expert_used);
        }
        any_ok = true;
        const int64_t  clamped = (std::max)(int64_t(0), n_max);
        const uint32_t u_max   = clamped >= static_cast<int64_t>(max_batch)
            ? max_batch
            : static_cast<uint32_t>(clamped);
        lim = (std::min)(lim, u_max);
    }
    return any_ok ? lim : 0;
}

inline uint32_t effective_max_in_graph(
        const std::vector<InGraphGroupInfo> & groups,
        int64_t                               n_expert_used,
        uint32_t                              borrow_n_tokens,
        uint32_t                              max_batch) {
    return effective_max_in_graph(groups.data(), groups.size(), n_expert_used, borrow_n_tokens, max_batch);
}

} // namespace chonk
