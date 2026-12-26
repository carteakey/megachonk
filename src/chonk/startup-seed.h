#pragma once

// Lossless Startup Expert-Pool Seeding (0.000 KLD cold-start booster).
// Pure C++17 header-only planner, zero CUDA/ggml dependencies, directly testable on CPU.
//
// Env vars (default OFF for clean A/B):
//   CHONK_STARTUP_SEED       = 0 | 1   (default 0)
//   CHONK_STARTUP_SEED_MODE  = auto | bias | stride | trace (default auto)
//   CHONK_STARTUP_SEED_FILE  = <path>  (optional REAP trace JSON/bin or {layer: [expert_ids...]} JSON)
//   CHONK_STARTUP_SEED_FRAC  = (0, 1]  (default 0.85, leaves headroom for cold-miss fills)
//
// Safety guarantees:
//   - Strictly skips unpinned / NVMe-only layers and experts (ZERO NVMe reads at startup).
//   - Skips groups using cpu_share, cold tail, hetero MoE, or route_state; compatible with --chonk-fast (PSR/CoPrune).
//   - Pure cache residency pre-warming; never alters routing or weights (0.000 KLD).
//   - Never overflows pool capacity or duplicates (row, expert) entries.

#include "expert-key.h"
#include "reap-trace.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace chonk {

enum class StartupSeedMode {
    Auto,
    Bias,
    Stride,
    Trace,
};

inline const char * startup_seed_mode_name(StartupSeedMode mode) {
    switch (mode) {
        case StartupSeedMode::Auto:   return "auto";
        case StartupSeedMode::Bias:   return "bias";
        case StartupSeedMode::Stride: return "stride";
        case StartupSeedMode::Trace:  return "trace";
    }
    return "auto";
}

struct StartupSeedConfig {
    bool            enabled      = false;
    StartupSeedMode mode         = StartupSeedMode::Auto;
    std::string     file_path;
    float           seed_frac    = 0.85f;
    bool            invalid_mode = false;
    bool            invalid_frac = false;

    static StartupSeedConfig from_env() {
        StartupSeedConfig cfg;

        auto to_lower = [](const char * s) {
            std::string out;
            if (!s) {
                return out;
            }
            for (const unsigned char * p = (const unsigned char *) s; *p; ++p) {
                out.push_back((char) std::tolower(*p));
            }
            return out;
        };

        if (const char * v = std::getenv("CHONK_STARTUP_SEED"); v != nullptr && *v != '\0') {
            const std::string low = to_lower(v);
            cfg.enabled = (low == "1" || low == "true" || low == "on" || low == "yes");
        }

        if (const char * m = std::getenv("CHONK_STARTUP_SEED_MODE"); m != nullptr && *m != '\0') {
            const std::string low = to_lower(m);
            if (low == "auto") {
                cfg.mode = StartupSeedMode::Auto;
            } else if (low == "bias") {
                cfg.mode = StartupSeedMode::Bias;
            } else if (low == "stride") {
                cfg.mode = StartupSeedMode::Stride;
            } else if (low == "trace") {
                cfg.mode = StartupSeedMode::Trace;
            } else {
                cfg.mode         = StartupSeedMode::Auto;
                cfg.invalid_mode = true;
            }
        }

        if (const char * f = std::getenv("CHONK_STARTUP_SEED_FILE"); f != nullptr && *f != '\0') {
            cfg.file_path = f;
        }

        if (const char * fr = std::getenv("CHONK_STARTUP_SEED_FRAC"); fr != nullptr && *fr != '\0') {
            char * end = nullptr;
            const double val = std::strtod(fr, &end);
            if (end != fr && *end == '\0' && std::isfinite(val) && val > 0.0) {
                cfg.seed_frac = val > 1.0 ? 1.0f : (float) val;
            } else {
                cfg.seed_frac    = 0.85f;
                cfg.invalid_frac = true;
            }
        }

        return cfg;
    }
};

struct StartupSeedLayerTrace {
    int32_t               layer   = -1;
    std::string           tensor_name;
    bool                  is_reap = false;
    std::vector<int32_t>  ordered_experts; // simple {layer: [e0, e1, ...]} format
    std::vector<uint64_t> call_count;      // REAP trace format
    std::vector<double>   saliency_sum;    // REAP trace format
};

struct StartupSeedTrace {
    std::unordered_map<int32_t, StartupSeedLayerTrace>     by_layer;
    std::unordered_map<std::string, StartupSeedLayerTrace> by_tensor;

    bool empty() const {
        return by_layer.empty() && by_tensor.empty();
    }

    const StartupSeedLayerTrace * find(int32_t layer, const std::string & tensor_name = "") const {
        if (!tensor_name.empty()) {
            const auto it_t = by_tensor.find(tensor_name);
            if (it_t != by_tensor.end()) {
                return &it_t->second;
            }
        }
        const auto it_l = by_layer.find(layer);
        return it_l != by_layer.end() ? &it_l->second : nullptr;
    }

    static bool parse_layer_key(const std::string & key, int32_t & out_layer) {
        if (key.empty()) {
            return false;
        }
        // Pure non-negative integer key: "0", "12"
        {
            char * end = nullptr;
            const long v = std::strtol(key.c_str(), &end, 10);
            if (end != key.c_str() && *end == '\0' && v >= 0 && v <= 1000000L) {
                out_layer = (int32_t) v;
                return true;
            }
        }
        // Tensor name key: "blk.<N>...."
        if (key.size() > 4 && key.compare(0, 4, "blk.") == 0) {
            char * end = nullptr;
            const long v = std::strtol(key.c_str() + 4, &end, 10);
            if (end != key.c_str() + 4 && (*end == '.' || *end == '\0') && v >= 0 && v <= 1000000L) {
                out_layer = (int32_t) v;
                return true;
            }
        }
        return false;
    }

    bool parse_json(const std::string & text) {
        by_layer.clear();
        by_tensor.clear();
        if (text.empty()) {
            return false;
        }

        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < text.size() &&
                   (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
                ++pos;
            }
        };
        auto consume = [&](char c) -> bool {
            skip_ws();
            if (pos < text.size() && text[pos] == c) {
                ++pos;
                return true;
            }
            return false;
        };
        auto parse_str = [&](std::string & out) -> bool {
            skip_ws();
            if (pos >= text.size() || text[pos] != '"') {
                return false;
            }
            ++pos;
            out.clear();
            while (pos < text.size()) {
                const char c = text[pos++];
                if (c == '"') {
                    return true;
                }
                if (c == '\\' && pos < text.size()) {
                    const char esc = text[pos++];
                    if (esc == 'n') { out.push_back('\n'); }
                    else if (esc == 't') { out.push_back('\t'); }
                    else if (esc == 'r') { out.push_back('\r'); }
                    else { out.push_back(esc); }
                } else {
                    out.push_back(c);
                }
            }
            return false;
        };
        auto parse_i64 = [&](int64_t & out) -> bool {
            skip_ws();
            if (pos >= text.size()) {
                return false;
            }
            char * end = nullptr;
            const long long v = std::strtoll(text.c_str() + pos, &end, 10);
            if (end == text.c_str() + pos) {
                return false;
            }
            pos = (size_t) (end - text.c_str());
            out = (int64_t) v;
            return true;
        };
        auto parse_u64 = [&](uint64_t & out) -> bool {
            skip_ws();
            if (pos >= text.size() || text[pos] == '-') {
                return false;
            }
            char * end = nullptr;
            const unsigned long long v = std::strtoull(text.c_str() + pos, &end, 10);
            if (end == text.c_str() + pos) {
                return false;
            }
            pos = (size_t) (end - text.c_str());
            out = (uint64_t) v;
            return true;
        };
        auto parse_f64 = [&](double & out) -> bool {
            skip_ws();
            if (pos >= text.size()) {
                return false;
            }
            char * end = nullptr;
            const double v = std::strtod(text.c_str() + pos, &end);
            if (end == text.c_str() + pos) {
                return false;
            }
            pos = (size_t) (end - text.c_str());
            out = v;
            return true;
        };

        // Generic recursive JSON value skipper for ignored metadata fields.
        auto skip_value = [&](auto & self, int depth) -> bool {
            if (depth > 32) {
                return false;
            }
            skip_ws();
            if (pos >= text.size()) {
                return false;
            }
            const char c = text[pos];
            if (c == '"') {
                std::string dummy;
                return parse_str(dummy);
            }
            if (c == '{') {
                ++pos;
                skip_ws();
                if (pos < text.size() && text[pos] == '}') {
                    ++pos;
                    return true;
                }
                while (true) {
                    std::string k;
                    if (!parse_str(k) || !consume(':') || !self(self, depth + 1)) {
                        return false;
                    }
                    if (consume(',')) {
                        continue;
                    }
                    return consume('}');
                }
            }
            if (c == '[') {
                ++pos;
                skip_ws();
                if (pos < text.size() && text[pos] == ']') {
                    ++pos;
                    return true;
                }
                while (true) {
                    if (!self(self, depth + 1)) {
                        return false;
                    }
                    if (consume(',')) {
                        continue;
                    }
                    return consume(']');
                }
            }
            if (text.compare(pos, 4, "true") == 0)  { pos += 4; return true; }
            if (text.compare(pos, 5, "false") == 0) { pos += 5; return true; }
            if (text.compare(pos, 4, "null") == 0)  { pos += 4; return true; }
            double num = 0.0;
            return parse_f64(num);
        };

        auto parse_i32_array = [&](std::vector<int32_t> & out) -> bool {
            if (!consume('[')) {
                return false;
            }
            out.clear();
            skip_ws();
            if (pos < text.size() && text[pos] == ']') {
                ++pos;
                return true;
            }
            while (true) {
                int64_t v = 0;
                if (!parse_i64(v)) {
                    return false;
                }
                if (v < INT32_MIN) { v = INT32_MIN; }
                if (v > INT32_MAX) { v = INT32_MAX; }
                out.push_back((int32_t) v);
                if (consume(',')) {
                    continue;
                }
                return consume(']');
            }
        };
        auto parse_u64_array = [&](std::vector<uint64_t> & out) -> bool {
            if (!consume('[')) {
                return false;
            }
            out.clear();
            skip_ws();
            if (pos < text.size() && text[pos] == ']') {
                ++pos;
                return true;
            }
            while (true) {
                uint64_t v = 0;
                if (!parse_u64(v)) {
                    return false;
                }
                out.push_back(v);
                if (consume(',')) {
                    continue;
                }
                return consume(']');
            }
        };
        auto parse_f64_array = [&](std::vector<double> & out) -> bool {
            if (!consume('[')) {
                return false;
            }
            out.clear();
            skip_ws();
            if (pos < text.size() && text[pos] == ']') {
                ++pos;
                return true;
            }
            while (true) {
                double v = 0.0;
                if (!parse_f64(v)) {
                    return false;
                }
                out.push_back(v);
                if (consume(',')) {
                    continue;
                }
                return consume(']');
            }
        };

        if (!consume('{')) {
            return false;
        }
        skip_ws();
        if (pos < text.size() && text[pos] == '}') {
            return false;
        }

        bool saw_reap_layers = false;
        bool saw_simple_entry = false;

        while (pos < text.size() && text[pos] != '}') {
            std::string key;
            if (!parse_str(key) || !consume(':')) {
                return false;
            }
            skip_ws();
            if (key == "layers" && pos < text.size() && text[pos] == '[') {
                // REAP trace format: {"format":"chonk.reap_trace", ..., "layers":[{...}, ...]}
                saw_reap_layers = true;
                ++pos; // consume '['
                skip_ws();
                while (pos < text.size() && text[pos] != ']') {
                    if (!consume('{')) {
                        return false;
                    }
                    StartupSeedLayerTrace lt;
                    lt.is_reap = true;
                    skip_ws();
                    while (pos < text.size() && text[pos] != '}') {
                        std::string lk;
                        if (!parse_str(lk) || !consume(':')) {
                            return false;
                        }
                        if (lk == "phys_layer" || lk == "layer") {
                            int64_t v = -1;
                            if (!parse_i64(v)) { return false; }
                            lt.layer = (int32_t) v;
                        } else if (lk == "tensor") {
                            if (!parse_str(lt.tensor_name)) { return false; }
                        } else if (lk == "call_count") {
                            if (!parse_u64_array(lt.call_count)) { return false; }
                        } else if (lk == "saliency_sum") {
                            if (!parse_f64_array(lt.saliency_sum)) { return false; }
                        } else {
                            if (!skip_value(skip_value, 0)) { return false; }
                        }
                        if (!consume(',')) {
                            break;
                        }
                    }
                    if (!consume('}')) {
                        return false;
                    }
                    if (lt.layer < 0 && !lt.tensor_name.empty()) {
                        parse_layer_key(lt.tensor_name, lt.layer);
                    }
                    if ((!lt.call_count.empty() || !lt.saliency_sum.empty()) &&
                        (lt.layer >= 0 || !lt.tensor_name.empty())) {
                        if (!lt.tensor_name.empty()) {
                            by_tensor[lt.tensor_name] = lt;
                        }
                        if (lt.layer >= 0) {
                            by_layer[lt.layer] = std::move(lt);
                        }
                    }
                    if (!consume(',')) {
                        break;
                    }
                }
                if (!consume(']')) {
                    return false;
                }
            } else if (pos < text.size() && text[pos] == '[') {
                // Simple mapping format: {"0": [5, 12, 3], "blk.1.ffn_up_exps.weight": [7, 2]}
                StartupSeedLayerTrace lt;
                lt.is_reap = false;
                if (!parse_i32_array(lt.ordered_experts)) {
                    return false;
                }
                int32_t layer_id = -1;
                const bool has_layer = parse_layer_key(key, layer_id);
                lt.layer = layer_id;
                if (key.find('.') != std::string::npos) {
                    lt.tensor_name = key;
                    by_tensor[key] = lt;
                }
                if (has_layer) {
                    by_layer[layer_id] = std::move(lt);
                } else if (lt.tensor_name.empty()) {
                    lt.tensor_name = key;
                    by_tensor[key] = std::move(lt);
                }
                saw_simple_entry = true;
            } else {
                // Metadata fields in REAP JSON ("format", "version", "think_token_id", etc.)
                if (!skip_value(skip_value, 0)) {
                    return false;
                }
            }
            if (!consume(',')) {
                break;
            }
        }

        if (!consume('}')) {
            return false;
        }
        return (saw_reap_layers || saw_simple_entry) && !empty();
    }

    bool load(const std::string & path) {
        by_layer.clear();
        by_tensor.clear();
        if (path.empty()) {
            return false;
        }
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            return false;
        }
        uint32_t magic = 0;
        in.read(reinterpret_cast<char *>(&magic), sizeof(magic));
        if (in.gcount() == (std::streamsize) sizeof(magic) && magic == ReapTracer::kBinaryMagic) {
            in.close();
            ReapTracer tracer;
            if (!tracer.load_binary(path)) {
                return false;
            }
            for (const auto & kv : tracer.all_layers()) {
                const ReapLayerStats & ls = kv.second;
                StartupSeedLayerTrace lt;
                lt.layer        = ls.phys_layer;
                lt.tensor_name  = ls.tensor_name;
                lt.is_reap      = true;
                lt.call_count   = ls.call_count;
                lt.saliency_sum = ls.saliency_sum;
                if (!lt.tensor_name.empty()) {
                    by_tensor[lt.tensor_name] = lt;
                }
                if (lt.layer >= 0) {
                    by_layer[lt.layer] = std::move(lt);
                }
            }
            return !empty();
        }

        in.clear();
        in.seekg(0, std::ios::beg);
        std::ostringstream ss;
        ss << in.rdbuf();
        return parse_json(ss.str());
    }
};

struct StartupSeedLayerInput {
    int32_t              row          = -1;
    int32_t              n_expert     = 0;
    int32_t              visit_weight = 1;
    std::string          tensor_name;
    bool                 row_pinned   = false; // true iff all weight tensors of this layer are pinned in host RAM
    std::vector<uint8_t> expert_pinned;        // optional [n_expert] per-expert pinned mask (empty => use row_pinned)
    std::vector<float>   exp_probs_b;          // optional [n_expert] learned router bias
};

struct StartupSeedPlan {
    // Priority order: MOST important expert first (index 0).
    // Callers insert into moe_cache_lru::warm() in reverse order (rbegin..rend) so rank-0 experts sit at MRU tail.
    std::vector<ExpertKey> entries;
    std::vector<int32_t>   per_layer_count; // aligned with input layers
    int32_t                target_slots             = 0;
    int32_t                seeded_layers            = 0;
    int32_t                skipped_unpinned_layers  = 0;
    int32_t                skipped_unpinned_experts = 0;
    int32_t                n_trace_layers           = 0;
    int32_t                n_bias_layers            = 0;
    int32_t                n_stride_layers          = 0;
};

struct StartupSeedPlanner {
    static bool is_expert_pinned(const StartupSeedLayerInput & layer, int32_t e) {
        if (e < 0 || e >= layer.n_expert) {
            return false;
        }
        if (!layer.expert_pinned.empty()) {
            return (size_t) e < layer.expert_pinned.size() && layer.expert_pinned[(size_t) e] != 0;
        }
        return layer.row_pinned;
    }

    static bool layer_has_any_pinned(const StartupSeedLayerInput & layer) {
        if (layer.n_expert <= 0) {
            return false;
        }
        if (!layer.expert_pinned.empty()) {
            const size_t lim = std::min<size_t>((size_t) layer.n_expert, layer.expert_pinned.size());
            for (size_t i = 0; i < lim; ++i) {
                if (layer.expert_pinned[i] != 0) {
                    return true;
                }
            }
            return false;
        }
        return layer.row_pinned;
    }

    static std::vector<int32_t> rank_by_bias(const StartupSeedLayerInput & layer, int32_t * skipped_unpinned_out = nullptr) {
        std::vector<int32_t> ids;
        if (layer.n_expert <= 0 || layer.exp_probs_b.size() < (size_t) layer.n_expert) {
            return ids;
        }
        ids.reserve((size_t) layer.n_expert);
        for (int32_t e = 0; e < layer.n_expert; ++e) {
            if (is_expert_pinned(layer, e)) {
                ids.push_back(e);
            } else if (skipped_unpinned_out) {
                (*skipped_unpinned_out)++;
            }
        }
        const std::vector<float> & b = layer.exp_probs_b;
        std::sort(ids.begin(), ids.end(), [&](int32_t lhs, int32_t rhs) {
            const float bl = b[(size_t) lhs];
            const float br = b[(size_t) rhs];
            const bool fl = std::isfinite(bl);
            const bool fr = std::isfinite(br);
            if (fl != fr) {
                return fl;
            }
            if (fl && bl != br) {
                return bl > br;
            }
            return lhs < rhs;
        });
        return ids;
    }

    static std::vector<int32_t> rank_by_stride(const StartupSeedLayerInput & layer, int32_t * skipped_unpinned_out = nullptr) {
        std::vector<int32_t> ids;
        if (layer.n_expert <= 0) {
            return ids;
        }
        ids.reserve((size_t) layer.n_expert);
        for (int32_t e = 0; e < layer.n_expert; ++e) {
            if (is_expert_pinned(layer, e)) {
                ids.push_back(e);
            } else if (skipped_unpinned_out) {
                (*skipped_unpinned_out)++;
            }
        }
        return ids;
    }

    static std::vector<int32_t> rank_by_trace(
            const StartupSeedLayerInput & layer,
            const StartupSeedLayerTrace & tr,
            int32_t * skipped_unpinned_out = nullptr) {
        std::vector<int32_t> ids;
        if (layer.n_expert <= 0) {
            return ids;
        }
        if (tr.is_reap) {
            const int32_t n = std::min<int32_t>(
                layer.n_expert,
                (int32_t) std::max(tr.call_count.size(), tr.saliency_sum.size()));
            ids.reserve((size_t) std::max<int32_t>(0, n));
            for (int32_t e = 0; e < n; ++e) {
                if (is_expert_pinned(layer, e)) {
                    ids.push_back(e);
                } else if (skipped_unpinned_out) {
                    (*skipped_unpinned_out)++;
                }
            }
            std::sort(ids.begin(), ids.end(), [&](int32_t lhs, int32_t rhs) {
                const uint64_t cl = (size_t) lhs < tr.call_count.size() ? tr.call_count[(size_t) lhs] : 0u;
                const uint64_t cr = (size_t) rhs < tr.call_count.size() ? tr.call_count[(size_t) rhs] : 0u;
                if (cl != cr) {
                    return cl > cr;
                }
                const double sl = (size_t) lhs < tr.saliency_sum.size() ? tr.saliency_sum[(size_t) lhs] : 0.0;
                const double sr = (size_t) rhs < tr.saliency_sum.size() ? tr.saliency_sum[(size_t) rhs] : 0.0;
                const bool fl = std::isfinite(sl);
                const bool fr = std::isfinite(sr);
                if (fl != fr) {
                    return fl;
                }
                if (fl && sl != sr) {
                    return sl > sr;
                }
                return lhs < rhs;
            });
            return ids;
        }

        // Explicit ordered list: preserve priority order, deduplicate, skip out-of-range and unpinned.
        std::vector<uint8_t> seen((size_t) layer.n_expert, 0);
        ids.reserve(std::min<size_t>(tr.ordered_experts.size(), (size_t) layer.n_expert));
        for (int32_t e : tr.ordered_experts) {
            if (e < 0 || e >= layer.n_expert) {
                continue;
            }
            if (seen[(size_t) e]) {
                continue;
            }
            seen[(size_t) e] = 1;
            if (!is_expert_pinned(layer, e)) {
                if (skipped_unpinned_out) {
                    (*skipped_unpinned_out)++;
                }
                continue;
            }
            ids.push_back(e);
        }
        return ids;
    }

    static std::string format_mode_label(
            StartupSeedMode requested,
            int32_t n_trace,
            int32_t n_bias,
            int32_t n_stride) {
        std::string label;
        auto add = [&](const char * part) {
            if (!label.empty()) {
                label.push_back('+');
            }
            label += part;
        };
        if (n_trace > 0)  { add("trace");  }
        if (n_bias > 0)   { add("bias");   }
        if (n_stride > 0) { add("stride"); }
        if (label.empty()) {
            return startup_seed_mode_name(requested);
        }
        return label;
    }

    static StartupSeedPlan plan_group(
            const StartupSeedConfig & cfg,
            const std::vector<StartupSeedLayerInput> & layers,
            int32_t n_slots,
            int32_t already_filled = 0,
            const StartupSeedTrace * trace = nullptr) {
        StartupSeedPlan plan;
        plan.per_layer_count.assign(layers.size(), 0);
        if (!cfg.enabled || n_slots <= 0 || layers.empty()) {
            return plan;
        }

        const int32_t free_slots = std::max<int32_t>(0, n_slots - std::max<int32_t>(0, already_filled));
        const double frac = (std::isfinite(cfg.seed_frac) && cfg.seed_frac > 0.0f)
            ? std::min(1.0, (double) cfg.seed_frac)
            : 0.85;
        const int32_t target_slots = std::min<int32_t>(
            free_slots,
            (int32_t) std::floor((double) n_slots * frac));
        plan.target_slots = target_slots;
        if (target_slots <= 0) {
            return plan;
        }

        std::vector<std::vector<int32_t>> ranked(layers.size());
        std::vector<int32_t> layer_mode(layers.size(), 0); // 1=trace, 2=bias, 3=stride
        std::unordered_set<int32_t> seen_rows;

        for (size_t i = 0; i < layers.size(); ++i) {
            const StartupSeedLayerInput & li = layers[i];
            if (li.row < 0 || li.n_expert <= 0) {
                continue;
            }
            if (!seen_rows.insert(li.row).second) {
                continue;
            }
            if (!layer_has_any_pinned(li)) {
                plan.skipped_unpinned_layers++;
                continue;
            }

            const StartupSeedLayerTrace * tr = (trace != nullptr) ? trace->find(li.row, li.tensor_name) : nullptr;
            const bool has_bias = li.exp_probs_b.size() >= (size_t) li.n_expert;

            if (cfg.mode == StartupSeedMode::Trace) {
                if (tr != nullptr) {
                    ranked[i]     = rank_by_trace(li, *tr, &plan.skipped_unpinned_experts);
                    layer_mode[i] = 1;
                }
            } else if (cfg.mode == StartupSeedMode::Bias) {
                if (has_bias) {
                    ranked[i]     = rank_by_bias(li, &plan.skipped_unpinned_experts);
                    layer_mode[i] = 2;
                }
            } else if (cfg.mode == StartupSeedMode::Stride) {
                ranked[i]     = rank_by_stride(li, &plan.skipped_unpinned_experts);
                layer_mode[i] = 3;
            } else {
                // Auto: trace -> bias -> stride
                if (tr != nullptr) {
                    ranked[i]     = rank_by_trace(li, *tr, &plan.skipped_unpinned_experts);
                    layer_mode[i] = 1;
                } else if (has_bias) {
                    ranked[i]     = rank_by_bias(li, &plan.skipped_unpinned_experts);
                    layer_mode[i] = 2;
                } else {
                    ranked[i]     = rank_by_stride(li, &plan.skipped_unpinned_experts);
                    layer_mode[i] = 3;
                }
            }
        }

        // Weighted round-robin across layers (higher visit_weight layers first, preserving layer order on ties).
        std::vector<size_t> order;
        order.reserve(layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!ranked[i].empty()) {
                order.push_back(i);
            }
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return std::max<int32_t>(1, layers[a].visit_weight) > std::max<int32_t>(1, layers[b].visit_weight);
        });

        std::vector<size_t> cursor(layers.size(), 0);
        plan.entries.reserve((size_t) target_slots);

        while ((int32_t) plan.entries.size() < target_slots) {
            bool progressed = false;
            for (size_t idx : order) {
                const int32_t w = std::max<int32_t>(1, layers[idx].visit_weight);
                for (int32_t step = 0; step < w && (int32_t) plan.entries.size() < target_slots; ++step) {
                    if (cursor[idx] < ranked[idx].size()) {
                        plan.entries.push_back({ layers[idx].row, ranked[idx][cursor[idx]++] });
                        plan.per_layer_count[idx]++;
                        progressed = true;
                    }
                }
            }
            if (!progressed) {
                break;
            }
        }

        for (size_t i = 0; i < layers.size(); ++i) {
            if (plan.per_layer_count[i] > 0) {
                plan.seeded_layers++;
                if (layer_mode[i] == 1)      { plan.n_trace_layers++;  }
                else if (layer_mode[i] == 2) { plan.n_bias_layers++;   }
                else if (layer_mode[i] == 3) { plan.n_stride_layers++; }
            }
        }
        return plan;
    }
};

} // namespace chonk
