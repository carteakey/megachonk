#pragma once

// Graph ops of chonk that are variants of an upstream op, so that ggml.h and ggml.c stay as they are upstream.

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// gated delta product (GDP): R Householder delta updates per token on a rectangular [S_k, S_v] state, one decay and
// one read per token (Mistral NemoChonk GDP, R = 3). Inputs use the GGML fastest-first layout:
//   q     : [S_k, H, n_tokens, n_seqs]       contiguous rows
//   k     : [S_k, H, R*n_tokens, n_seqs]     update-major: row 3*t + r is update r of token t
//   v     : [S_v, H, R, n_tokens*n_seqs]     may be a strided view: nb[2] is the update stride and nb[3] the
//                                            token stride, both in bytes; the two are never merged
//   g     : [1, H, n_tokens, n_seqs]         log decay, applied once before update 0
//   beta  : [1, H, R*n_tokens, n_seqs]
//   state : [S_k, S_v, H, n_seqs]            initial state, rows of S_k contiguous, nb[1..3] may be strided
//                                            (a square padded state can be read through a view)
// q, k and v are F32 or BF16 (one type for the three), the other inputs and the output are F32.
// The output packs the read [S_v, H, n_tokens, n_seqs] (scaled by 1/sqrt(S_k)) followed by the final
// contiguous state [S_k, S_v, H, n_seqs].
//
// The node is a GGML_OP_GATED_DELTA_NET with op_params[0] = -R. A gated delta net has its number of state slots there,
// which is positive. Check ggml_chonk_is_gdp before you treat a node as a gated delta net.
// Only the CPU and CUDA backends know the variant, see ggml_backend_dev_supports_op.

static inline bool ggml_chonk_is_gdp(const struct ggml_tensor * t) {
    return t->op == GGML_OP_GATED_DELTA_NET && t->op_params[0] < 0;
}

// updates per token
static inline int32_t ggml_chonk_gdp_r(const struct ggml_tensor * t) {
    return -t->op_params[0];
}

static inline void ggml_chonk_gdp_mark(struct ggml_tensor * t, int32_t r, int32_t n_slots) {
    t->op           = GGML_OP_GATED_DELTA_NET;
    t->op_params[0] = -r;
    t->op_params[1] = n_slots;
}

// Retain the last n_slots states (1..n_tokens), newest first, each [S_k, S_v, H, n_seqs].
static inline struct ggml_tensor * ggml_gated_delta_product_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * g,
        struct ggml_tensor  * beta,
        struct ggml_tensor  * state,
        int32_t               n_slots) {
    GGML_ASSERT(q->type == GGML_TYPE_F32 || q->type == GGML_TYPE_BF16);
    GGML_ASSERT(k->type == q->type && v->type == q->type);
    GGML_ASSERT(g->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 && state->type == GGML_TYPE_F32);

    const int64_t S_k      = q->ne[0];
    const int64_t H        = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];
    const int64_t S_v      = v->ne[0];
    const int64_t R        = v->ne[2];

    GGML_ASSERT(R >= 1);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H && k->ne[2] == R*n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[1] == H && v->ne[3] == n_tokens*n_seqs);
    GGML_ASSERT(g->ne[0] == 1 && g->ne[1] == H && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(beta->ne[0] == 1 && beta->ne[1] == H && beta->ne[2] == R*n_tokens && beta->ne[3] == n_seqs);
    GGML_ASSERT(state->ne[0] == S_k && state->ne[1] == S_v && state->ne[2] == H && state->ne[3] == n_seqs);

    // rows are contiguous; v keeps its own update and token strides (a merged R*T reshape of the NemoChonk
    // value view would cross into the next token's channels)
    GGML_ASSERT(q->nb[0] == ggml_type_size(q->type) && k->nb[0] == ggml_type_size(k->type) && v->nb[0] == ggml_type_size(v->type));
    GGML_ASSERT(ggml_is_contiguous_rows(q) && ggml_is_contiguous_rows(k));
    GGML_ASSERT(ggml_is_contiguous(g) && ggml_is_contiguous(beta));
    GGML_ASSERT(state->nb[0] == sizeof(float));
    GGML_ASSERT(v->nb[1] >= S_v*v->nb[0] && v->nb[2] >= H*v->nb[1] && v->nb[3] >= R*v->nb[2]);

    GGML_ASSERT(n_slots >= 1 && n_slots <= n_tokens);
    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S_v*H, n_tokens*n_seqs + S_k*n_seqs*n_slots);

    ggml_chonk_gdp_mark(result, (int32_t) R, n_slots);
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = g;
    result->src[4] = beta;
    result->src[5] = state;

    return result;
}

static inline struct ggml_tensor * ggml_gated_delta_product(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * g,
        struct ggml_tensor  * beta,
        struct ggml_tensor  * state) {
    return ggml_gated_delta_product_ext(ctx, q, k, v, g, beta, state, 1);
}

#ifdef __cplusplus
}
#endif
