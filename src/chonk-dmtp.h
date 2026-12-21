#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace chonk_dmtp {

static constexpr int32_t MAX_ADAPTIVE_N   = 5;
static constexpr int32_t MAX_SUFFIX_DRAFT = 23; // anchor + 23 = 24 <= mmq-few 24-col max

inline int32_t parse_cap(const char * env, int32_t on_default, int32_t min_v, int32_t max_v) {
    if (!env || !*env || std::strcmp(env, "0") == 0) return 0;
    if (std::strcmp(env, "1") == 0) return on_default;
    int32_t v = 0;
    const auto * end = env + std::strlen(env);
    const auto r = std::from_chars(env, end, v);
    return (r.ec == std::errc() && r.ptr == end && v >= min_v) ? std::min(v, max_v) : 0;
}

inline int32_t adaptive_n_max(const char * env) {
    return parse_cap(env, MAX_ADAPTIVE_N, 2, MAX_ADAPTIVE_N);
}

inline int32_t suffix_extend_cap(const char * env) {
    return parse_cap(env, MAX_SUFFIX_DRAFT, 1, MAX_SUFFIX_DRAFT);
}

inline float adaptive_p_min(const char * env, float fallback = 0.55f) {
    if (!env || !*env) return fallback;
    char * end = nullptr;
    const float v = std::strtof(env, &end);
    return (end != env && *end == '\0' && std::isfinite(v)) ? std::clamp(v, 0.0f, 1.0f) : fallback;
}

inline bool should_chain(int depth, int cap, float p_top1, float cum_p, float p_min, float cum_p_min = 0.20f) {
    return depth < cap && std::isfinite(p_top1) && std::isfinite(cum_p) && p_top1 >= p_min && cum_p >= cum_p_min;
}

inline int32_t resolve_tail_cap(int32_t n_parallel, int32_t cap, int32_t dp_n_max, int32_t rs_seq, int32_t graph_limit) {
    if (n_parallel != 1 || cap <= 0) return 0;
    int32_t out = std::min(cap, MAX_SUFFIX_DRAFT);
    if (dp_n_max > 0) out = std::min(out, dp_n_max);
    if (rs_seq > 0) out = std::min(out, rs_seq);
    if (graph_limit > 0) out = std::min(out, graph_limit - 1);
    return std::max<int32_t>(0, out);
}

// Newest first. Ignore prefix tokens and refresh duplicates without losing a slot.
template<size_t N>
inline void remember(int32_t (&ids)[N], int32_t id) {
    if (id < 32768) return;
    auto * end = std::find(ids, ids+N, id);
    if (end == ids+N) --end;
    std::move_backward(ids, end, end+1);
    ids[0] = id;
}

template<size_t N>
inline void seed_recent(int32_t (&ids)[N], const std::vector<int32_t> * prompt, int32_t last) {
    std::fill_n(ids, N, -1);
    size_t n = 0;
    if (last >= 32768) ids[n++] = last;
    if (!prompt) return;
    for (auto it = prompt->rbegin(); it != prompt->rend() && n < N; ++it) {
        if (*it >= 32768 && std::find(ids, ids+n, *it) == ids+n) ids[n++] = *it;
    }
}

// Normalized costs: one target decode, marginal verify row, one draft pass.
// Compare expected accepted prefix + bonus per unit time, including sunk work.
inline int best_k(int depth, int cap, float p, float cumulative, float reward, float draft = 0.04f, float verify = 0.12f) {
    int best = depth;
    float survival = cumulative;
    float rate = reward / (1 + depth*(draft + verify));
    for (int k = depth + 1; k <= cap; ++k) {
        survival *= p;
        if (survival < 0.20f) break;
        reward += survival;
        const float next = reward / (1 + k*(draft + verify));
        if (next > rate) {
            best = k;
            rate = next;
        }
    }
    return best;
}

inline bool keep(int depth, int minimum, float p, float threshold) {
    return p >= 0.20f && (depth < minimum || p >= threshold);
}

inline uint32_t hot_count(const char * value, uint32_t total) {
    if (!value || !*value) return 0;
    uint32_t n = 64;
    if (std::strcmp(value, "auto")) {
        const auto end = value + std::strlen(value);
        const auto parsed = std::from_chars(value, end, n);
        if (parsed.ec != std::errc() || parsed.ptr != end || n > total) {
            throw std::invalid_argument("CHONK_PARTIAL_MTP_HOT must be auto or 0..expert_count");
        }
    }
    return n < total ? n : 0;
}

inline std::vector<size_t> rank_hot(const std::vector<float> & scores, size_t n) {
    if (n > scores.size() || !std::all_of(scores.begin(), scores.end(), [](float f) { return std::isfinite(f); })) {
        throw std::invalid_argument("invalid MTP expert scores");
    }
    std::vector<size_t> ids(scores.size());
    std::iota(ids.begin(), ids.end(), size_t(0));
    std::stable_sort(ids.begin(), ids.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
    ids.resize(n);
    return ids;
}

inline size_t saved_bytes(size_t total, size_t hot, size_t up, size_t down) {
    return (total - hot)*(up + down);
}

} // namespace chonk_dmtp
