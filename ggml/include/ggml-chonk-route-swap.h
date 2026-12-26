#pragma once

// Bounded resident substitution after the exact MoE top-k (--moe-cache-bias, LLAMA_CHONK_ROUTE_BIAS).
// A picked expert that is not in the cache can be replaced by a resident one with almost the same router score.
// NON-EXACT: off by default, and then no op is built. The rule, the CPU reference and the watchdog live here, so
// the CUDA kernel, the CPU op and the tests share one definition. No CUDA dependency.

#include "ggml.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifdef __CUDACC__
#define CHONK_SWAP_HD __host__ __device__ __forceinline__
#else
#define CHONK_SWAP_HD inline
#endif

namespace chonk_swap {

constexpr const char * op_id = "ggml_internal_moe_route_swap";

constexpr float beta_max      = 0.10f; // hard ceiling of the log-probability gap, whatever the user asks for
constexpr int   max_k         = 64;
constexpr int   max_swaps_cap = 8;
constexpr int   max_experts   = 1024;
constexpr int   max_layers    = 1024;

// Per-layer state [n_state, n_layer] I32: EWMA (float bits), swaps, rows, rows skipped by a guard.
constexpr int n_state = 4;
// Each output row holds k expert IDs, then the relative score mass lost (float bits) and the swaps (-1: skipped).
constexpr int n_extra = 2;

struct rule {
    int   k;
    int   protect_top;
    int   max_swaps;
    float beta; // effective: ceiling and watchdog scale applied
    float entropy_min;
};

// ---- Shared by the CUDA kernel and the CPU reference ----

CHONK_SWAP_HD float to_float(int32_t x) { float f; memcpy(&f, &x, sizeof(f)); return f; }
CHONK_SWAP_HD int32_t to_bits(float f)  { int32_t x; memcpy(&x, &f, sizeof(x)); return x; }

// These read the bits, since the CUDA kernels are built with fast math. usable: positive, normal and finite.
CHONK_SWAP_HD bool usable(float s) { return to_bits(s) >= 0x00800000 && to_bits(s) < 0x7f800000; }
CHONK_SWAP_HD bool is_nan(float s) { return (to_bits(s) & 0x7fffffff) > 0x7f800000; }

// 1 without losses, 0 once the EWMA reaches the budget. Fails closed on NaN and on an empty budget.
CHONK_SWAP_HD float watchdog_scale(float ewma, float budget) {
    if (!(budget > 0.0f)) { return 0.0f; }
    const float s = 1.0f - ewma/budget;
    return s > 0.0f ? (s < 1.0f ? s : 1.0f) : 0.0f;
}

CHONK_SWAP_HD float beta_eff(float beta, float scale) {
    if (!(beta > 0.0f) || !(scale > 0.0f)) { return 0.0f; }
    return (beta < beta_max ? beta : beta_max)*(scale < 1.0f ? scale : 1.0f);
}

CHONK_SWAP_HD float ewma_next(float ewma, float lost, float alpha) {
    return ewma + alpha*(lost - ewma);
}

// true if candidate c with score sc sorts before candidate b with score sb: higher score, then lower ID
CHONK_SWAP_HD bool better(float sc, int c, float sb, int b) {
    return b < 0 || sc > sb || (sc == sb && c < b);
}

// The picks must be in range, sorted, and usable in both scores. A confident router (low entropy of the picked
// scores, relative to a uniform pick) is left alone.
CHONK_SWAP_HD bool row_usable(const rule & r, int n_expert, const int32_t * ids, const float * score, const float * prob) {
    // Use IEEE-754 double for log/div so CUDA --use_fast_math matches CPU bit-for-bit on threshold boundaries.
    double sum = 0.0;
    for (int i = 0; i < r.k; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= n_expert || !usable(score[e]) || !usable(prob[e])) { return false; }
        if (i > 0 && !(score[ids[i - 1]] >= score[e])) { return false; }
        sum += (double) prob[e];
    }
    if (!usable((float) sum)) { return false; }
    double h = 0.0;
    for (int i = 0; i < r.k; ++i) {
        const double p = (double) prob[ids[i]]/sum;
        h -= p > 0.0 ? p*log(p) : 0.0;
    }
    return r.k < 2 || h >= (double) r.entropy_min*log((double) r.k);
}

// true if an unprotected pick is not resident
CHONK_SWAP_HD bool row_needs(const rule & r, const int32_t * ids, const int32_t * resident) {
    for (int i = r.protect_top; i < r.k; ++i) {
        if (resident[ids[i]] < 0) { return true; }
    }
    return false;
}

// cand holds the best resident unpicked experts in order. The gap must hold for the score that ranked the experts
// and for the router probability that weighs them (they differ if the router has a selection bias).
// Returns the number of swaps, or -1 if the row was skipped. out always holds a valid row.
CHONK_SWAP_HD int apply(const rule & r, const int32_t * ids, const float * score, const float * prob,
        const int32_t * resident, const int32_t * cand, int n_cand, int32_t * out, float * lost) {
    *lost = 0.0f;
    float total = 0.0f, removed = 0.0f;
    for (int i = 0; i < r.k; ++i) {
        out[i] = ids[i];
        total += prob[ids[i]];
    }
    int swaps = 0;
    for (int i = r.k - 1; i >= r.protect_top && swaps < r.max_swaps && swaps < n_cand; --i) {
        const int e = ids[i];
        if (resident[e] >= 0) { continue; }
        const int c = cand[swaps];
        if (!usable(score[c]) || !usable(prob[c])) {
            for (int j = 0; j < r.k; ++j) { out[j] = ids[j]; }
            return -1;
        }
        if (!(log((double) score[e]) - log((double) score[c]) <= (double) r.beta) ||
            !(log((double) prob[e]) - log((double) prob[c]) <= (double) r.beta)) { continue; }
        out[i] = c;
        removed += prob[e] - prob[c];
        ++swaps;
    }
    if (swaps > 0 && removed > 0.0f) { *lost = removed/total; }
    return swaps;
}

// ---- CPU reference ----

inline int route_row(const rule & r, int n_expert, const int32_t * ids, const float * score, const float * prob,
        const int32_t * resident, int32_t * out, float * lost) {
    for (int i = 0; i < r.k; ++i) { out[i] = ids[i]; }
    *lost = 0.0f;
    if (!(r.beta > 0.0f)) { return 0; }
    if (!row_usable(r, n_expert, ids, score, prob)) { return -1; }
    if (!row_needs(r, ids, resident)) { return 0; }

    int32_t cand[max_swaps_cap];
    int n_cand = 0;
    for (; n_cand < std::min(r.max_swaps, max_swaps_cap); ++n_cand) {
        int best = -1;
        for (int e = 0; e < n_expert; ++e) {
            if (resident[e] < 0 || std::find(ids, ids + r.k, e) != ids + r.k ||
                    std::find(cand, cand + n_cand, e) != cand + n_cand) {
                continue;
            }
            if (is_nan(score[e]) || is_nan(prob[e])) { return -1; }
            if (better(score[e], e, best < 0 ? 0.0f : score[best], best)) { best = e; }
        }
        if (best < 0) { break; }
        cand[n_cand] = best;
    }
    return apply(r, ids, score, prob, resident, cand, n_cand, out, lost);
}

// One ubatch of one layer. All rows use the EWMA from before the op, then the rows are folded in token order.
inline void route_rows(rule r, float budget, float alpha, int n_expert, int n_tokens, const int32_t * ids,
        const float * score, const float * prob, const int32_t * resident, int32_t * state, int32_t * dst) {
    r.beta = beta_eff(r.beta, watchdog_scale(to_float(state[0]), budget));
    float ewma = to_float(state[0]);
    for (int t = 0; t < n_tokens; ++t) {
        int32_t * row = dst + (int64_t) t*(r.k + n_extra);
        float lost;
        const int swaps = route_row(r, n_expert, ids + (int64_t) t*r.k, score + (int64_t) t*n_expert,
                prob + (int64_t) t*n_expert, resident, row, &lost);
        row[r.k]     = to_bits(lost);
        row[r.k + 1] = swaps;
        ewma = ewma_next(ewma, lost, alpha);
        state[1] += swaps > 0 ? swaps : 0;
        state[2] += 1;
        state[3] += swaps < 0;
    }
    state[0] = to_bits(ewma);
}

// ---- Configuration ----

struct config {
    float    beta        = 0.0f;   // requested, see beta_eff
    int      protect_top = 0;      // 0: 1, or 2 with at least 256 experts
    int      max_swaps   = 1;
    float    ewma_budget = 0.01f;  // relative score mass per row at which the scale reaches 0
    float    ewma_alpha  = 1.0f/32;
    float    entropy_min = 0.10f;  // normalized entropy of the picked scores
    uint32_t shadow_every = 256;   // generated tokens between two exact checks
    uint64_t layers[max_layers/64] = {}; // layers that can substitute

    bool layer(int il) const { return il >= 0 && il < max_layers && (layers[il/64] >> (il%64) & 1); }
    int  protect(int n_expert) const { return protect_top > 0 ? protect_top : n_expert >= 256 ? 2 : 1; }
};

// "2-", "4-10,12", "all" or "none". false (and no layers) if the text is invalid.
inline bool parse_layers(const char * text, config & cfg) {
    std::fill(std::begin(cfg.layers), std::end(cfg.layers), 0);
    if (text == nullptr || *text == '\0') { return false; }
    if (!std::strcmp(text, "none")) { return true; }
    if (!std::strcmp(text, "all")) { text = "0-"; }
    uint64_t mask[max_layers/64] = {};
    auto number = [&](long & v) {
        if (*text < '0' || *text > '9') { return false; }
        char * end = nullptr;
        v = std::strtol(text, &end, 10);
        text = end;
        return v < max_layers;
    };
    for (;;) {
        long a = 0;
        if (!number(a)) { return false; }
        long b = a;
        if (*text == '-') {
            ++text;
            b = max_layers - 1;
            if (*text != '\0' && *text != ',' && !number(b)) { return false; }
        }
        if (b < a) { return false; }
        for (long i = a; i <= b; ++i) { mask[i/64] |= uint64_t(1) << (i%64); }
        if (*text == '\0') { break; }
        if (*text++ != ',') { return false; }
    }
    std::copy(std::begin(mask), std::end(mask), std::begin(cfg.layers));
    return true;
}

inline float number(const char * text, float lo, float hi, float fallback) {
    if (text == nullptr || *text == '\0') { return fallback; }
    char * end = nullptr;
    const float v = std::strtof(text, &end);
    return end != text && *end == '\0' && v >= lo && v <= hi ? v : fallback;
}

// A negative parameter means not given: LLAMA_CHONK_ROUTE_BIAS decides. Invalid values turn the feature off.
inline float requested_beta(float param) {
    if (!(param < 0.0f)) { return param > 0.0f && param <= FLT_MAX ? param : 0.0f; }
    return number(std::getenv("LLAMA_CHONK_ROUTE_BIAS"), 0.0f, FLT_MAX, 0.0f);
}

// *ok is false if the layer list is invalid. Then no layer can substitute.
inline config resolve(float beta, const char * layers, bool * ok = nullptr) {
    config cfg;
    cfg.beta = requested_beta(beta);
    if (layers == nullptr || *layers == '\0') { layers = std::getenv("LLAMA_MOE_CACHE_BIAS_LAYERS"); }
    if (layers == nullptr || *layers == '\0') { layers = "2-"; }
    const bool valid = parse_layers(layers, cfg);
    if (ok) { *ok = valid; }
    cfg.protect_top  = (int) number(std::getenv("LLAMA_MOE_CACHE_BIAS_PROTECT_TOP"), 1, max_k, 0);
    cfg.max_swaps    = (int) number(std::getenv("LLAMA_MOE_CACHE_BIAS_MAX_SWAPS"), 0, max_swaps_cap, 1);
    cfg.ewma_budget  = number(std::getenv("LLAMA_MOE_CACHE_BIAS_EWMA_BUDGET"), 0.0f, 1.0f, cfg.ewma_budget);
    cfg.ewma_alpha   = number(std::getenv("LLAMA_MOE_CACHE_BIAS_EWMA_ALPHA"), 0.0f, 1.0f, cfg.ewma_alpha);
    cfg.entropy_min  = number(std::getenv("LLAMA_MOE_CACHE_BIAS_ENTROPY_MIN"), 0.0f, 1.0f, cfg.entropy_min);
    // The checks can be made more frequent, never less.
    cfg.shadow_every = (uint32_t) number(std::getenv("LLAMA_MOE_CACHE_BIAS_SHADOW_EVERY"), 1, 256, 256);
    return cfg;
}

// ---- Graph ----

inline bool op_valid(const ggml_tensor * op) {
    const ggml_tensor * ids   = op->src[0];
    const ggml_tensor * score = op->src[1];
    const ggml_tensor * prob  = op->src[2];
    const ggml_tensor * snap  = op->src[3];
    const ggml_tensor * state = op->src[4];
    if (!ids || !score || !prob || !snap || !state) { return false; }
    const int32_t * p = op->op_params + GGML_INTERNAL_OP_PARAMS;
    const int64_t k = ids->ne[0], n_tokens = ids->ne[1], n_expert = score->ne[0];
    for (const ggml_tensor * t : { ids, score, prob, snap, state, op }) {
        if (!ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1) { return false; }
    }
    return ids->type == GGML_TYPE_I32 && score->type == GGML_TYPE_F32 && prob->type == GGML_TYPE_F32 &&
        snap->type == GGML_TYPE_I32 && state->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32 &&
        k > 0 && k <= max_k && k <= n_expert && n_expert <= max_experts && n_tokens > 0 &&
        ggml_are_same_shape(score, prob) && score->ne[1] == n_tokens && snap->ne[0] == n_expert &&
        state->ne[0] == n_state && op->ne[0] == k + n_extra && op->ne[1] == n_tokens &&
        p[0] >= 0 && p[0] < snap->ne[1] && p[0] < state->ne[1] &&
        p[1] >= 1 && p[2] >= 0 && p[2] <= max_swaps_cap;
}

struct op_args {
    int32_t il;
    rule    r;
    float   budget, alpha;
};

inline op_args get_args(const ggml_tensor * op) {
    const int32_t * p = op->op_params + GGML_INTERNAL_OP_PARAMS;
    return { p[0], { (int) op->src[0]->ne[0], p[1], p[2], to_float(p[3]), to_float(p[6]) }, to_float(p[4]), to_float(p[5]) };
}

// ids [k, n_tokens] of the exact top-k, score [n_expert, n_tokens] that ranked them, prob: the router output that
// weighs them, snapshot [n_expert, n_layer]: a slot or -1, state [n_state, n_layer].
// The first k values of each row of the result are the expert IDs, see ids_view.
inline ggml_tensor * build(ggml_context * ctx, const config & cfg, float beta, int32_t il, ggml_tensor * ids, ggml_tensor * score,
        ggml_tensor * prob, ggml_tensor * snapshot, ggml_tensor * state) {
    ggml_tensor * args[] = {
        ggml_is_contiguous(ids)   ? ids   : ggml_cont(ctx, ids),
        ggml_is_contiguous(score) ? score : ggml_cont(ctx, score),
        ggml_is_contiguous(prob)  ? prob  : ggml_cont(ctx, prob),
        snapshot, state,
    };
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ids->ne[0] + n_extra, ids->ne[1], 1, 1,
        args, 5, nullptr, 1, const_cast<char *>(op_id));
    int32_t * p = res->op_params + GGML_INTERNAL_OP_PARAMS;
    p[0] = il;
    p[1] = cfg.protect((int) score->ne[0]);
    p[2] = cfg.max_swaps;
    p[3] = to_bits(beta);
    p[4] = to_bits(cfg.ewma_budget);
    p[5] = to_bits(cfg.ewma_alpha);
    p[6] = to_bits(cfg.entropy_min);
    return res;
}

inline ggml_tensor * ids_view(ggml_context * ctx, ggml_tensor * op) {
    return ggml_view_2d(ctx, op, op->ne[0] - n_extra, op->ne[1], op->nb[1], 0);
}

// ---- Shadow check ----

// KL(exact || routed) over the k most likely tokens of the exact distribution, with the rest as one more outcome.
// Infinite if a logit is not finite, so that a broken pass latches.
inline double topk_kld(const float * exact, const float * routed, int n, int k) {
    const double inf = std::numeric_limits<double>::infinity();
    if (n <= 0 || k <= 0) { return inf; }
    float max_p = -FLT_MAX, max_q = -FLT_MAX;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(exact[i]) || !std::isfinite(routed[i])) { return inf; }
        max_p = std::max(max_p, exact[i]);
        max_q = std::max(max_q, routed[i]);
    }
    double sum_p = 0, sum_q = 0;
    for (int i = 0; i < n; ++i) {
        sum_p += std::exp(double(exact[i])  - max_p);
        sum_q += std::exp(double(routed[i]) - max_q);
    }
    k = std::min(k, n);
    std::vector<int> top(n);
    for (int i = 0; i < n; ++i) { top[i] = i; }
    std::partial_sort(top.begin(), top.begin() + k, top.end(), [&](int a, int b) {
        return exact[a] > exact[b] || (exact[a] == exact[b] && a < b);
    });
    double kld = 0, tail_p = 0, tail_q = 0;
    for (int i = 0; i < n; ++i) {
        const double lp = double(exact[top[i]])  - max_p - std::log(sum_p);
        const double lq = double(routed[top[i]]) - max_q - std::log(sum_q);
        if (i < k) {
            kld += std::exp(lp)*(lp - lq);
        } else {
            tail_p += std::exp(lp);
            tail_q += std::exp(lq);
        }
    }
    if (tail_p > 0) { kld += tail_q > 0 ? tail_p*std::log(tail_p/tail_q) : inf; }
    return std::max(kld, 0.0);
}

// One per request. Once latched, the request stays exact.
struct watchdog {
    static constexpr double step_max = 0.10;  // one check
    static constexpr double mean_max = 0.005; // mean of the last checks, from the first one on
    static constexpr int    window   = 8;
    static constexpr int    top_k    = 64;

    enum latch_reason { LATCH_NONE, LATCH_STEP, LATCH_MEAN, LATCH_UNVERIFIED };

    latch_reason latch  = LATCH_NONE;
    uint64_t     tokens = 0; // routed with the substitution on
    uint64_t     since  = 0; // of these, since the last check
    uint32_t     checks = 0;
    double       last   = 0, worst = 0;
    double       recent[window] = {};

    bool latched() const { return latch != LATCH_NONE; }
    float scale() const { return latched() ? 0.0f : 1.0f; }

    void advance(uint32_t n) { tokens += n; since += n; }
    // true if the next n tokens complete an interval
    bool due(uint32_t n, uint32_t every) const { return !latched() && since + n >= every; }

    double mean() const {
        const int n = (int) std::min<uint32_t>(checks, window);
        double sum = 0;
        for (int i = 0; i < n; ++i) { sum += recent[i]; }
        return n ? sum/n : 0;
    }

    void observe(double kld) {
        since = 0;
        last  = kld;
        worst = std::max(worst, kld);
        recent[checks++ % window] = kld;
        if (latched()) { return; }
        if (!(kld <= step_max)) {
            latch = LATCH_STEP;
        } else if (!(mean() <= mean_max)) {
            latch = LATCH_MEAN;
        }
    }

    // the check could not be made, so the substitution cannot stay on
    void unverified() {
        since = 0;
        if (!latched()) { latch = LATCH_UNVERIFIED; }
    }

    const char * reason() const {
        switch (latch) {
            case LATCH_STEP:       return "step";
            case LATCH_MEAN:       return "mean";
            case LATCH_UNVERIFIED: return "unverified";
            default:               return "none";
        }
    }
};

} // namespace chonk_swap
