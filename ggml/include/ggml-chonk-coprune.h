#pragma once

// Wave D2: LuckySpec CoPrune-Cost (arXiv:2612.19204, CHONK_COPRUNE=1) internal ggml op descriptors
// and CPU reference implementation.
// Reuses src/chonk/coprune-policy.h on both host (CPU op + tests) and device (CUDA kernel).
// OFF by default: zero ops built and zero overhead when CHONK_COPRUNE=0.

#include "ggml.h"
#include "../../src/chonk/coprune-policy.h"

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define CHONK_COPRUNE_OP_HD __host__ __device__ __forceinline__
#else
#define CHONK_COPRUNE_OP_HD inline
#endif

namespace chonk_coprune {

constexpr const char * op_id       = "ggml_internal_moe_coprune";
constexpr const char * scale_op_id = "ggml_internal_moe_coprune_scale";

constexpr int max_experts = chonk::kCoPruneMaxExperts;
constexpr int max_w       = chonk::kCoPruneMaxW;
// Per-layer state [n_state, n_layer] I32: calls (batches), experts_pruned, slots_zeroed, nvme_pruned.
// Matches chonk_psr::n_state == 4 so grp.psr_state is reused with zero extra VRAM allocation.
constexpr int n_state     = 4;
// Each output row holds k expert IDs, then [scale_bits, pruned_cnt, mask_lo, mask_hi].
constexpr int n_extra     = 4;

CHONK_COPRUNE_OP_HD float to_float(int32_t x) {
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

CHONK_COPRUNE_OP_HD int32_t to_bits(float f) {
    int32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    return x;
}

CHONK_COPRUNE_OP_HD uint64_t unpack_mask(int32_t lo, int32_t hi) {
    return static_cast<uint64_t>(static_cast<uint32_t>(lo)) |
           (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32);
}

// ---- CPU / host reference ----

inline void coprune_rows(
        const chonk::CoPruneConfig & cfg,
        int32_t                      k,
        int32_t                      n_expert,
        int32_t                      n_tokens,
        float                        c_cold,
        float                        lambda,
        const int32_t *              ids,
        const float *                probs,
        const int32_t *              tier_map,
        int32_t *                    state,
        int32_t *                    dst,
        const float *                scores = nullptr) {
    if (n_tokens <= 0 || k <= 0) {
        return;
    }

    int32_t  out_ids[chonk::kCoPruneMaxW * chonk::kCoPruneMaxK];
    float    out_scales[chonk::kCoPruneMaxW];
    uint64_t out_masks[chonk::kCoPruneMaxW];
    int32_t  out_pruned[chonk::kCoPruneMaxW];

    if (n_tokens > chonk::kCoPruneMaxW || k > chonk::kCoPruneMaxK) {
        const uint64_t full_mask = chonk::coprune_full_mask(k);
        for (int32_t t = 0; t < n_tokens; ++t) {
            const int32_t * in_row = ids + static_cast<int64_t>(t) * k;
            int32_t *       row    = dst + static_cast<int64_t>(t) * (k + n_extra);
            for (int32_t j = 0; j < k; ++j) {
                row[j] = in_row[j];
            }
            row[k + 0] = to_bits(1.0f);
            row[k + 1] = 0;
            row[k + 2] = static_cast<int32_t>(full_mask & 0xffffffffULL);
            row[k + 3] = static_cast<int32_t>(full_mask >> 32);
        }
        if (state != nullptr) {
            state[0] += 1;
        }
        return;
    }

    chonk::CoPruneBatchStats bs;
    bs.reset();
    chonk::coprune_select_batch(
        cfg, n_tokens, k, n_expert, ids, probs, tier_map, c_cold, lambda,
        out_ids, out_scales, out_masks, out_pruned, &bs, scores);

    for (int32_t t = 0; t < n_tokens; ++t) {
        int32_t * row = dst + static_cast<int64_t>(t) * (k + n_extra);
        for (int32_t j = 0; j < k; ++j) {
            row[j] = out_ids[t * k + j];
        }
        row[k + 0] = to_bits(out_scales[t]);
        row[k + 1] = out_pruned[t];
        row[k + 2] = static_cast<int32_t>(out_masks[t] & 0xffffffffULL);
        row[k + 3] = static_cast<int32_t>(out_masks[t] >> 32);
    }

    if (state != nullptr) {
        state[0] += static_cast<int32_t>(bs.batches);
        state[1] += static_cast<int32_t>(bs.experts_pruned);
        state[2] += static_cast<int32_t>(bs.slots_zeroed);
        state[3] += static_cast<int32_t>(bs.nvme_pruned);
    }
}

// Pre-norm_w weight masking and optional renormalization (apply_scale = !norm_w).
// Zeroes every pruned slot (bit j == 0 in keep_mask) so norm_w sums only kept slots when norm_w=true,
// or scales kept slots by sum_old / sum_kept when norm_w=false.
inline void scale_weights(
        int32_t         k,
        int32_t         n_tokens,
        const float *   weights,
        const int32_t * coprune_rows_in,
        bool            apply_scale,
        float *         dst) {
    for (int32_t t = 0; t < n_tokens; ++t) {
        const float *   w_in  = weights + static_cast<int64_t>(t) * k;
        float *         w_out = dst + static_cast<int64_t>(t) * k;
        const int32_t * row   = coprune_rows_in + static_cast<int64_t>(t) * (k + n_extra);
        const uint64_t  mask  = unpack_mask(row[k + 2], row[k + 3]);
        const float     scale = apply_scale ? to_float(row[k + 0]) : 1.0f;
        for (int32_t j = 0; j < k; ++j) {
            if (((mask >> j) & 1ULL) == 0ULL) {
                w_out[j] = 0.0f;
            } else {
                w_out[j] = (scale == 1.0f) ? w_in[j] : (w_in[j] * scale);
            }
        }
    }
}

// ---- Graph helpers ----

struct op_args {
    int32_t              il;
    int32_t              k;
    chonk::CoPruneConfig cfg;
    float                lambda;
    float                c_cold;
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
        k > 0 && k <= chonk::kCoPruneMaxK && k <= n_expert && n_expert <= max_experts &&
        n_tokens > 0 && n_tokens <= max_w &&
        probs->ne[1] == n_tokens && snap->ne[0] == n_expert && state->ne[0] == n_state &&
        op->ne[0] == k + n_extra && op->ne[1] == n_tokens &&
        p[0] >= 0 && p[0] < snap->ne[1] && p[0] < state->ne[1] &&
        p[1] >= chonk::kCoPruneMinKMin && p[1] <= chonk::kCoPruneMaxK &&
        p[2] >= 0 && p[2] <= max_experts &&
        chonk::coprune_is_valid_nonneg_finite(to_float(p[3])) &&
        chonk::coprune_is_valid_cost(to_float(p[4])) &&
        chonk::coprune_is_valid_cost(to_float(p[5]));
}

inline op_args get_args(const ggml_tensor * op) {
    const int32_t * p = op->op_params + GGML_INTERNAL_OP_PARAMS;
    chonk::CoPruneConfig cfg;
    cfg.k_min      = p[1];
    cfg.b_miss     = p[2];
    cfg.lambda     = to_float(p[3]);
    cfg.lambda_set = true;
    cfg.cost_host  = to_float(p[4]);
    cfg.enabled    = p[6] != 0;
    return { p[0], static_cast<int32_t>(op->src[0]->ne[0]), cfg, to_float(p[3]), to_float(p[5]) };
}

inline ggml_tensor * build(
        ggml_context *               ctx,
        const chonk::CoPruneConfig & cfg,
        int32_t                      il,
        float                        lambda,
        float                        c_cold,
        ggml_tensor *                ids,
        ggml_tensor *                probs,
        ggml_tensor *                snapshot,
        ggml_tensor *                state,
        ggml_tensor *                scores = nullptr) {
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
    const int32_t k = static_cast<int32_t>(ids->ne[0]);
    p[0] = il;
    p[1] = cfg.effective_k_min(k);
    p[2] = cfg.effective_b_miss();
    p[3] = to_bits(lambda);
    p[4] = to_bits(cfg.effective_cost_host());
    p[5] = to_bits(c_cold);
    p[6] = cfg.enabled ? 1 : 0;
    return res;
}

inline ggml_tensor * ids_view(ggml_context * ctx, ggml_tensor * op) {
    return ggml_view_2d(ctx, op, op->ne[0] - n_extra, op->ne[1], op->nb[1], 0);
}

inline bool scale_op_valid(const ggml_tensor * op) {
    const ggml_tensor * weights    = op->src[0];
    const ggml_tensor * coprune_op = op->src[1];
    if (!weights || !coprune_op) {
        return false;
    }
    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(coprune_op) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (weights->type != GGML_TYPE_F32 || coprune_op->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(weights, op)) {
        return false;
    }
    const int64_t k = weights->ne[1];
    const int64_t n_tokens = weights->ne[2];
    return weights->ne[0] == 1 && weights->ne[3] == 1 &&
        coprune_op->ne[0] == k + n_extra && coprune_op->ne[1] == n_tokens &&
        coprune_op->ne[2] == 1 && coprune_op->ne[3] == 1 &&
        k > 0 && k <= chonk::kCoPruneMaxK && n_tokens > 0 && n_tokens <= max_w;
}

inline bool scale_apply_flag(const ggml_tensor * op) {
    return op->op_params[GGML_INTERNAL_OP_PARAMS + 0] != 0;
}

inline ggml_tensor * build_scale(ggml_context * ctx, ggml_tensor * weights, ggml_tensor * coprune_op, bool apply_scale) {
    ggml_tensor * w = ggml_is_contiguous(weights) ? weights : ggml_cont(ctx, weights);
    ggml_tensor * args[] = { w, coprune_op };
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3],
        args, 2, nullptr, 1, const_cast<char *>(scale_op_id));
    res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = apply_scale ? 1 : 0;
    return res;
}

} // namespace chonk_coprune

#undef CHONK_COPRUNE_OP_HD
