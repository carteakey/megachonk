#pragma once

// Wave A4a PSR (--chonk-fast, CHONK_FAST_PSR=1): tail-only cache-steered routing op.
// Reuses src/chonk/psr-policy.h on both host (CPU op + tests) and device (CUDA kernel).
// Optional selection scores control ranking and substitution. Probabilities determine weights.
// OFF by default: zero ops built and zero overhead when CHONK_FAST_PSR=0.

#include "ggml.h"
#include "../../src/chonk/psr-policy.h"

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define CHONK_PSR_OP_HD __host__ __device__ __forceinline__
#else
#define CHONK_PSR_OP_HD inline
#endif

namespace chonk_psr {

constexpr const char * op_id       = "ggml_internal_moe_psr";
constexpr const char * scale_op_id = "ggml_internal_moe_psr_scale";

constexpr int max_experts = 1024;
// Per-layer state [n_state, n_layer] I32: calls, replaced, candidates_checked, reserved.
constexpr int n_state = 4;
// Each output row holds k expert IDs, then scale (float bits, 1.0f if identity) and replaced count.
constexpr int n_extra = 2;

CHONK_PSR_OP_HD float to_float(int32_t x) {
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

CHONK_PSR_OP_HD int32_t to_bits(float f) {
    int32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    return x;
}

// Sort by selection score, breaking ties by lower expert ID.
CHONK_PSR_OP_HD void sort_row_desc(int32_t k, int32_t * ids, float * probs) {
    for (int32_t i = 1; i < k; ++i) {
        const int32_t key_id = ids[i];
        const float   key_p  = probs[i];
        int32_t j = i - 1;
        while (j >= 0 && (probs[j] < key_p || (probs[j] == key_p && ids[j] > key_id))) {
            ids[j + 1]   = ids[j];
            probs[j + 1] = probs[j];
            --j;
        }
        ids[j + 1]   = key_id;
        probs[j + 1] = key_p;
    }
}

// Returns true iff any unprotected tail rank [protect_top, k) is cold (resident[id] < 0).
CHONK_PSR_OP_HD bool row_needs_tail(int32_t k, int32_t protect_top, const int32_t * sorted_ids, const int32_t * resident) {
    for (int32_t i = protect_top; i < k; ++i) {
        if (resident[sorted_ids[i]] < 0) {
            return true;
        }
    }
    return false;
}

// Validates row IDs/probs (non-negative in-range unique IDs, finite non-negative probs, positive mass),
// sorts by selection score, and returns aligned true probabilities.
// Returns true iff valid; writes original sum into *out_sum_old.
CHONK_PSR_OP_HD bool prepare_sorted_row(
        int32_t         k,
        int32_t         n_expert,
        const int32_t * in_ids,
        const float *   probs,
        int32_t *       out_sorted_ids,
        float *         out_sorted_probs,
        double *        out_sum_old,
        const float *   scores = nullptr) {
    if (k <= 0 || k > chonk::kPsrMaxK || n_expert <= 0) {
        return false;
    }
    double sum_old = 0.0;
    for (int32_t i = 0; i < k; ++i) {
        const int32_t eid = in_ids[i];
        if (eid < 0 || eid >= n_expert) {
            return false;
        }
        const float p = probs[eid];
        if (!chonk::psr_is_finite_nonneg(p) || (scores && !chonk::psr_is_finite_nonneg(scores[eid]))) {
            return false;
        }
        for (int32_t q = 0; q < i; ++q) {
            if (out_sorted_ids[q] == eid) {
                return false;
            }
        }
        out_sorted_ids[i]   = eid;
        out_sorted_probs[i] = scores ? scores[eid] : p;
        sum_old += static_cast<double>(p);
    }
    if (!(sum_old > 0.0)) {
        return false;
    }
    sort_row_desc(k, out_sorted_ids, out_sorted_probs);
    if (scores) {
        for (int32_t i = 0; i < k; ++i) {
            out_sorted_probs[i] = probs[out_sorted_ids[i]];
        }
    }
    if (out_sum_old != nullptr) {
        *out_sum_old = sum_old;
    }
    return true;
}

// ---- CPU / host reference ----

// Routes one token row with router-bias unsorted-rank handling.
// Preserves exact original in_ids order and scale=1.0f whenever replaced == 0.
inline int32_t route_row(
        const chonk::PsrConfig & cfg,
        int32_t                  k,
        int32_t                  n_expert,
        const int32_t *          in_ids,
        const float *            probs,
        const int32_t *          resident,
        int32_t *                out_ids,
        float *                  out_scale,
        uint64_t *               out_checked = nullptr,
        const float *            scores = nullptr) {
    for (int32_t i = 0; i < k; ++i) {
        out_ids[i] = in_ids[i];
    }
    if (out_scale != nullptr) {
        *out_scale = 1.0f;
    }
    if (out_checked != nullptr) {
        *out_checked = 0;
    }
    const int32_t protect_top = cfg.effective_protect_top();
    const int32_t max_replace = cfg.effective_max_replace();
    if (!cfg.enabled || max_replace <= 0 || k <= protect_top || !chonk::psr_is_valid_tau(cfg.tau)) {
        return 0;
    }

    int32_t sorted_ids[chonk::kPsrMaxK];
    float   sorted_probs[chonk::kPsrMaxK];
    double  sum_old = 0.0;
    if (!prepare_sorted_row(k, n_expert, in_ids, probs, sorted_ids, sorted_probs, &sum_old, scores)) {
        return 0;
    }
    if (!row_needs_tail(k, protect_top, sorted_ids, resident)) {
        return 0;
    }

    int32_t cand_out_ids[chonk::kPsrMaxK];
    float   cand_out_probs[chonk::kPsrMaxK];
    chonk::PsrStats row_stats;
    const chonk::PsrSlotMapLookup lookup{ resident, n_expert };
    const int32_t replaced = chonk::psr_select_tail_dense(
        cfg, k, n_expert, sorted_ids, probs, lookup, cand_out_ids, cand_out_probs, &row_stats, 0, scores);
    if (out_checked != nullptr) {
        *out_checked = row_stats.candidates_checked;
    }
    if (replaced <= 0) {
        return 0;
    }

    double sum_raw = 0.0;
    for (int32_t i = 0; i < k; ++i) {
        sum_raw += static_cast<double>(probs[cand_out_ids[i]]);
    }
    if (!(sum_raw > 0.0)) {
        return 0;
    }

    for (int32_t i = 0; i < k; ++i) {
        out_ids[i] = cand_out_ids[i];
    }
    if (out_scale != nullptr) {
        *out_scale = static_cast<float>(sum_old / sum_raw);
    }
    return replaced;
}

inline void route_rows(
        const chonk::PsrConfig & cfg,
        int32_t                  k,
        int32_t                  n_expert,
        int32_t                  n_tokens,
        const int32_t *          ids,
        const float *            probs,
        const int32_t *          resident,
        int32_t *                state,
        int32_t *                dst,
        const float *            scores = nullptr) {
    for (int32_t t = 0; t < n_tokens; ++t) {
        int32_t * row = dst + (int64_t) t * (k + n_extra);
        float scale = 1.0f;
        uint64_t checked = 0;
        const int32_t replaced = route_row(
            cfg, k, n_expert,
            ids + (int64_t) t * k,
            probs + (int64_t) t * n_expert,
            resident, row, &scale, &checked, scores ? scores + (int64_t) t * n_expert : nullptr);
        row[k]     = to_bits(scale);
        row[k + 1] = replaced;
        state[0] += 1;
        state[1] += replaced;
        state[2] += static_cast<int32_t>(checked);
    }
}

inline void scale_weights(
        int32_t         k,
        int32_t         n_tokens,
        const float *   weights,
        const int32_t * psr_rows,
        float *         dst) {
    for (int32_t t = 0; t < n_tokens; ++t) {
        const float *   w_in  = weights + (int64_t) t * k;
        float *         w_out = dst + (int64_t) t * k;
        const int32_t * row   = psr_rows + (int64_t) t * (k + n_extra);
        const float     scale = to_float(row[k]);
        if (scale == 1.0f) {
            for (int32_t i = 0; i < k; ++i) {
                w_out[i] = w_in[i];
            }
        } else {
            for (int32_t i = 0; i < k; ++i) {
                w_out[i] = w_in[i] * scale;
            }
        }
    }
}

// ---- Graph helpers ----

struct op_args {
    int32_t          il;
    int32_t          k;
    chonk::PsrConfig cfg;
};

inline bool op_valid(const ggml_tensor * op) {
    const ggml_tensor * ids   = op->src[0];
    const ggml_tensor * probs = op->src[1];
    const ggml_tensor * snap  = op->src[2];
    const ggml_tensor * state = op->src[3];
    const ggml_tensor * scores = op->src[4];
    if (!ids || !probs || !snap || !state ||
            (scores && (scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(scores) || !ggml_are_same_shape(scores, probs)))) {
        return false;
    }
    const int32_t * p = op->op_params + GGML_INTERNAL_OP_PARAMS;
    const int64_t k = ids->ne[0], n_tokens = ids->ne[1], n_expert = probs->ne[0];
    for (const ggml_tensor * t : { ids, probs, snap, state, op }) {
        if (!ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1) {
            return false;
        }
    }
    return ids->type == GGML_TYPE_I32 && probs->type == GGML_TYPE_F32 &&
        snap->type == GGML_TYPE_I32 && state->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32 &&
        k > 0 && k <= chonk::kPsrMaxK && k <= n_expert && n_expert <= max_experts && n_tokens > 0 &&
        probs->ne[1] == n_tokens && snap->ne[0] == n_expert && state->ne[0] == n_state &&
        op->ne[0] == k + n_extra && op->ne[1] == n_tokens &&
        p[0] >= 0 && p[0] < snap->ne[1] && p[0] < state->ne[1] &&
        p[1] >= chonk::kPsrMinProtectTop && p[1] <= chonk::kPsrMaxK &&
        p[2] >= 0 && p[2] <= chonk::kPsrMaxReplaceCap &&
        chonk::psr_is_valid_tau(to_float(p[3]));
}

inline op_args get_args(const ggml_tensor * op) {
    const int32_t * p = op->op_params + GGML_INTERNAL_OP_PARAMS;
    chonk::PsrConfig cfg;
    cfg.enabled     = p[4] != 0;
    cfg.protect_top = p[1];
    cfg.max_replace = p[2];
    cfg.tau         = to_float(p[3]);
    return { p[0], (int32_t) op->src[0]->ne[0], cfg };
}

inline ggml_tensor * build(
        ggml_context *           ctx,
        const chonk::PsrConfig & cfg,
        int32_t                  il,
        ggml_tensor *            ids,
        ggml_tensor *            probs,
        ggml_tensor *            snapshot,
        ggml_tensor *            state,
        ggml_tensor *            scores = nullptr) {
    // Preserve the four-input op for routers whose selection and weight tensors coincide.
    if (scores == probs) {
        scores = nullptr;
    }
    ggml_tensor * args[] = {
        ggml_is_contiguous(ids)   ? ids   : ggml_cont(ctx, ids),
        ggml_is_contiguous(probs) ? probs : ggml_cont(ctx, probs),
        snapshot,
        state,
        scores && !ggml_is_contiguous(scores) ? ggml_cont(ctx, scores) : scores,
    };
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ids->ne[0] + n_extra, ids->ne[1], 1, 1,
        args, scores ? 5 : 4, nullptr, 1, const_cast<char *>(op_id));
    int32_t * p = res->op_params + GGML_INTERNAL_OP_PARAMS;
    p[0] = il;
    p[1] = cfg.effective_protect_top();
    p[2] = cfg.effective_max_replace();
    p[3] = to_bits(cfg.tau);
    p[4] = cfg.enabled ? 1 : 0;
    return res;
}

inline ggml_tensor * ids_view(ggml_context * ctx, ggml_tensor * op) {
    return ggml_view_2d(ctx, op, op->ne[0] - n_extra, op->ne[1], op->nb[1], 0);
}

inline bool scale_op_valid(const ggml_tensor * op) {
    const ggml_tensor * weights = op->src[0];
    const ggml_tensor * psr_op  = op->src[1];
    if (!weights || !psr_op) {
        return false;
    }
    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(psr_op) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (weights->type != GGML_TYPE_F32 || psr_op->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(weights, op)) {
        return false;
    }
    const int64_t k = weights->ne[1];
    const int64_t n_tokens = weights->ne[2];
    return weights->ne[0] == 1 && weights->ne[3] == 1 &&
        psr_op->ne[0] == k + n_extra && psr_op->ne[1] == n_tokens &&
        psr_op->ne[2] == 1 && psr_op->ne[3] == 1 &&
        k > 0 && k <= chonk::kPsrMaxK && n_tokens > 0;
}

inline ggml_tensor * build_scale(ggml_context * ctx, ggml_tensor * weights, ggml_tensor * psr_op) {
    ggml_tensor * w = ggml_is_contiguous(weights) ? weights : ggml_cont(ctx, weights);
    ggml_tensor * args[] = { w, psr_op };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3],
        args, 2, nullptr, 1, const_cast<char *>(scale_op_id));
}

} // namespace chonk_psr

#undef CHONK_PSR_OP_HD
