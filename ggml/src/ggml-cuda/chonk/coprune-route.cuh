#pragma once

// Wave D2: LuckySpec CoPrune-Cost (arXiv:2612.19204, CHONK_COPRUNE=1) CUDA kernels and dispatch.
// Included inside the GGML_CUDA_INTERNAL_CACHE_OPS region of ggml/src/ggml-cuda/internal-ops.cu.
// Preserves in_graph=1 and CUDA Graph capture (static topology, zero host sync, zero alloc).

#include "ggml-chonk-coprune.h"

// Single-CTA (256 threads) batch-union CoPrune-Cost kernel.
// Exact bit-for-bit parity with chonk::coprune_select_batch() in src/chonk/coprune-policy.h:
// - Phase 0: parallel init of per-expert state, benefit, and 3-tier fetch cost.
// - Phase 1: parallel per-token validation and descending selection score sort (t = 0..W-1).
// - Phase 2: deterministic union/mandatory/benefit accumulation + optional compaction.
// - Phase 3: warp-reduced iterative greedy selection by benefit(e) / cost(e) under (B_miss, lambda).
// - Phase 4: parallel per-token slot aliasing to kept_id[0], 64-bit keep_mask, scale, and accounting.
static __global__ void moe_coprune_kernel(
        const int32_t * __restrict__ ids,
        const float * __restrict__   probs,
        const float * __restrict__   scores,
        const int32_t * __restrict__ resident,
        int32_t * __restrict__       state,
        int32_t * __restrict__       dst,
        const int                    n_expert,
        const int                    n_tokens,
        const int                    k,
        const int                    k_min,
        const int                    b_miss,
        const float                  lambda,
        const float                  c_host,
        const float                  c_cold,
        const int                    enabled) {
    constexpr int n_warps = 256 / 32;
    constexpr uint8_t kInUnion   = 1u << 0;
    constexpr uint8_t kMandatory = 1u << 1;
    constexpr uint8_t kKept      = 1u << 2;

    __shared__ int32_t s_ids[chonk::kCoPruneMaxW][chonk::kCoPruneMaxK];
    __shared__ float   s_probs[chonk::kCoPruneMaxW][chonk::kCoPruneMaxK];
    __shared__ double  s_sum_old[chonk::kCoPruneMaxW];
    __shared__ int32_t s_pruned_tok[chonk::kCoPruneMaxW];
    __shared__ uint8_t s_state[chonk::kCoPruneMaxExperts];
    __shared__ float   s_cost[chonk::kCoPruneMaxExperts];
    __shared__ double  s_benefit[chonk::kCoPruneMaxExperts];
    __shared__ int32_t s_opt_ids[chonk::kCoPruneMaxExperts];
    __shared__ double  warp_score[n_warps];
    __shared__ double  warp_ben[n_warps];
    __shared__ int32_t warp_idx[n_warps];
    __shared__ int32_t warp_id[n_warps];
    __shared__ int     s_all_valid;
    __shared__ int     s_n_opt;
    __shared__ int     s_n_miss_kept;
    __shared__ int     s_n_opt_kept;
    __shared__ int     s_stop;

    const int tid = threadIdx.x;
    const uint64_t full_mask = chonk::coprune_full_mask(k);

    // Phase 0: parallel init of per-expert state, benefit, and 3-tier fetch cost.
    for (int e = tid; e < n_expert; e += 256) {
        s_state[e]   = 0;
        s_benefit[e] = 0.0;
        s_cost[e]    = chonk::coprune_tier_cost(resident[e], c_host, c_cold);
    }
    if (tid == 0) {
        s_all_valid = (enabled != 0 && n_tokens >= 2 && n_tokens <= chonk::kCoPruneMaxW &&
                       k > k_min && k <= chonk::kCoPruneMaxK &&
                       n_expert > 0 && n_expert <= chonk::kCoPruneMaxExperts &&
                       chonk::coprune_is_valid_nonneg_finite(lambda) &&
                       chonk::coprune_is_valid_cost(c_host) &&
                       chonk::coprune_is_valid_cost(c_cold)) ? 1 : 0;
    }
    __syncthreads();

    // Phase 1: parallel per-token validation and descending selection score sort.
    if (s_all_valid != 0 && tid < n_tokens) {
        double sum_old = 0.0;
        const bool ok = chonk::coprune_prepare_sorted_row(
            k, n_expert,
            ids + (int64_t) tid * k,
            probs + (int64_t) tid * n_expert,
            s_ids[tid], s_probs[tid], &sum_old, scores ? scores + (int64_t) tid * n_expert : nullptr);
        s_sum_old[tid] = sum_old;
        if (!ok) {
            atomicExch(&s_all_valid, 0);
        }
    }
    __syncthreads();

    // Identity fallback (disabled, W < 2, k <= k_min, or invalid row).
    if (s_all_valid == 0) {
        if (tid < n_tokens) {
            const int32_t * in_row = ids + (int64_t) tid * k;
            int32_t *       row    = dst + (int64_t) tid * (k + chonk_coprune::n_extra);
            for (int j = 0; j < k; ++j) {
                row[j] = in_row[j];
            }
            row[k + 0] = chonk_coprune::to_bits(1.0f);
            row[k + 1] = 0;
            row[k + 2] = static_cast<int32_t>(full_mask & 0xffffffffULL);
            row[k + 3] = static_cast<int32_t>(full_mask >> 32);
        }
        if (tid == 0 && state != nullptr) {
            state[0] += 1;
        }
        return;
    }

    // Phase 2: deterministic union, mandatory set, benefit sum, and optional list compaction.
    if (tid == 0) {
        for (int r = 0; r < k; ++r) {
            const int32_t e = s_ids[0][r];
            s_state[e] |= (kInUnion | kMandatory);
        }
        for (int t = 1; t < n_tokens; ++t) {
            for (int r = 0; r < k; ++r) {
                const int32_t e = s_ids[t][r];
                s_state[e] |= kInUnion;
                if (r < k_min) {
                    s_state[e] |= kMandatory;
                }
                s_benefit[e] += static_cast<double>(s_probs[t][r]);
            }
        }
        int n_miss_mand = 0;
        int n_opt       = 0;
        for (int e = 0; e < n_expert; ++e) {
            if ((s_state[e] & kInUnion) == 0) {
                continue;
            }
            if (s_cost[e] == 0.0f) {
                s_state[e] |= kMandatory;
            }
            if ((s_state[e] & kMandatory) != 0) {
                s_state[e] |= kKept;
                if (s_cost[e] > 0.0f) {
                    ++n_miss_mand;
                }
            } else {
                s_opt_ids[n_opt++] = e;
            }
        }
        s_n_opt       = n_opt;
        s_n_miss_kept = n_miss_mand;
        s_n_opt_kept  = 0;
        s_stop        = (n_opt == 0 || (b_miss > 0 && n_miss_mand >= b_miss)) ? 1 : 0;
    }
    __syncthreads();

    // Phase 3: iterative greedy selection by benefit(e) / cost(e) with 256-thread warp reduction.
    const double lam_d = static_cast<double>(lambda);
    const int n_opt_total = s_n_opt;

    while (s_stop == 0) {
        int32_t best_idx   = -1;
        int32_t best_id    = -1;
        double  best_score = -1.0;
        double  best_ben   = -1.0;

        for (int i = tid; i < n_opt_total; i += 256) {
            const int32_t e = s_opt_ids[i];
            if (e < 0) {
                continue;
            }
            const double ben   = s_benefit[e];
            const double score = ben / static_cast<double>(s_cost[e]);
            if (chonk::coprune_candidate_better(score, ben, e, best_score, best_ben, best_id)) {
                best_idx   = i;
                best_id    = e;
                best_score = score;
                best_ben   = ben;
            }
        }

        for (int d = 16; d > 0; d >>= 1) {
            const int32_t o_idx   = __shfl_xor_sync(0xffffffffu, best_idx, d);
            const int32_t o_id    = __shfl_xor_sync(0xffffffffu, best_id, d);
            const double  o_score = __shfl_xor_sync(0xffffffffu, best_score, d);
            const double  o_ben   = __shfl_xor_sync(0xffffffffu, best_ben, d);
            if (o_id >= 0 && chonk::coprune_candidate_better(o_score, o_ben, o_id, best_score, best_ben, best_id)) {
                best_idx   = o_idx;
                best_id    = o_id;
                best_score = o_score;
                best_ben   = o_ben;
            }
        }

        if ((tid & 31) == 0) {
            const int w = tid >> 5;
            warp_idx[w]   = best_idx;
            warp_id[w]    = best_id;
            warp_score[w] = best_score;
            warp_ben[w]   = best_ben;
        }
        __syncthreads();

        if (tid == 0) {
            int32_t g_idx   = -1;
            int32_t g_id    = -1;
            double  g_score = -1.0;
            double  g_ben   = -1.0;
            for (int w = 0; w < n_warps; ++w) {
                const int32_t wid = warp_id[w];
                if (wid >= 0 && chonk::coprune_candidate_better(warp_score[w], warp_ben[w], wid, g_score, g_ben, g_id)) {
                    g_idx   = warp_idx[w];
                    g_id    = wid;
                    g_score = warp_score[w];
                    g_ben   = warp_ben[w];
                }
            }
            if (g_idx < 0 || (lam_d > 0.0 && g_score < lam_d)) {
                s_stop = 1;
            } else {
                s_state[g_id]   |= kKept;
                s_opt_ids[g_idx] = -1;
                s_n_miss_kept   += 1;
                s_n_opt_kept    += 1;
                if (s_n_opt_kept >= n_opt_total || (b_miss > 0 && s_n_miss_kept >= b_miss)) {
                    s_stop = 1;
                }
            }
        }
        __syncthreads();
    }

    // Phase 4: parallel per-token slot aliasing, 64-bit keep_mask, scale, and accounting.
    if (tid < n_tokens) {
        const int32_t * in_row   = ids + (int64_t) tid * k;
        const float *   prob_row = probs + (int64_t) tid * n_expert;
        int32_t *       row      = dst + (int64_t) tid * (k + chonk_coprune::n_extra);

        if (tid == 0) {
            for (int j = 0; j < k; ++j) {
                row[j] = in_row[j];
            }
            row[k + 0]      = chonk_coprune::to_bits(1.0f);
            row[k + 1]      = 0;
            row[k + 2]      = static_cast<int32_t>(full_mask & 0xffffffffULL);
            row[k + 3]      = static_cast<int32_t>(full_mask >> 32);
            s_pruned_tok[0] = 0;
        } else {
            const int32_t kept_id0 = s_ids[tid][0];
            uint64_t mask     = 0ULL;
            double   sum_kept = 0.0;
            int32_t  pruned   = 0;

            for (int j = 0; j < k; ++j) {
                const int32_t e = in_row[j];
                if ((s_state[e] & kKept) != 0) {
                    row[j] = e;
                    mask |= (uint64_t(1) << j);
                    sum_kept += static_cast<double>(prob_row[e]);
                } else {
                    row[j] = kept_id0;
                    ++pruned;
                }
            }

            if (pruned == 0 || !(sum_kept > 0.0)) {
                for (int j = 0; j < k; ++j) {
                    row[j] = in_row[j];
                }
                row[k + 0]        = chonk_coprune::to_bits(1.0f);
                row[k + 1]        = 0;
                row[k + 2]        = static_cast<int32_t>(full_mask & 0xffffffffULL);
                row[k + 3]        = static_cast<int32_t>(full_mask >> 32);
                s_pruned_tok[tid] = 0;
            } else {
                const float scale = static_cast<float>(s_sum_old[tid] / sum_kept);
                row[k + 0]        = chonk_coprune::to_bits(scale);
                row[k + 1]        = pruned;
                row[k + 2]        = static_cast<int32_t>(mask & 0xffffffffULL);
                row[k + 3]        = static_cast<int32_t>(mask >> 32);
                s_pruned_tok[tid] = pruned;
            }
        }
    }
    __syncthreads();

    if (tid == 0 && state != nullptr) {
        int32_t slots_zeroed = 0;
        for (int t = 1; t < n_tokens; ++t) {
            slots_zeroed += s_pruned_tok[t];
        }
        int32_t n_opt_pruned  = 0;
        int32_t n_nvme_pruned = 0;
        for (int i = 0; i < n_opt_total; ++i) {
            const int32_t e = s_opt_ids[i];
            if (e >= 0) {
                ++n_opt_pruned;
                if (resident[e] != -2 && resident[e] < 0 && c_cold > c_host) {
                    ++n_nvme_pruned;
                }
            }
        }
        state[0] += 1;
        state[1] += n_opt_pruned;
        state[2] += slots_zeroed;
        state[3] += n_nvme_pruned;
    }
}

static __global__ void moe_coprune_scale_kernel(
        const float * __restrict__   weights,
        const int32_t * __restrict__ coprune_rows,
        float * __restrict__         dst,
        const int                    k,
        const int                    apply_scale) {
    const int t = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= k) {
        return;
    }
    const int64_t idx = (int64_t) t * k + j;
    const int32_t * row = coprune_rows + (int64_t) t * (k + chonk_coprune::n_extra);
    const uint64_t mask = chonk_coprune::unpack_mask(row[k + 2], row[k + 3]);
    if (((mask >> j) & 1ULL) == 0ULL) {
        dst[idx] = 0.0f;
        return;
    }
    const float w     = weights[idx];
    const float scale = apply_scale ? chonk_coprune::to_float(row[k + 0]) : 1.0f;
    dst[idx] = (scale == 1.0f) ? w : (w * scale);
}

static bool ggml_cuda_internal_moe_coprune_supported(const ggml_tensor * op) {
    return chonk_coprune::op_valid(op);
}

static void ggml_cuda_internal_moe_coprune(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const chonk_coprune::op_args args = chonk_coprune::get_args(dst);
    const int n_expert = (int) dst->src[1]->ne[0];
    const int n_tokens = (int) dst->ne[1];
    int32_t * state = (int32_t *) dst->src[3]->data + (int64_t) args.il * chonk_coprune::n_state;
    ggml_cuda_kernel_launch(moe_coprune_kernel,
        ggml_cuda_kernel_launch_params(dim3(1), dim3(256), 0, ctx.stream()),
        (const int32_t *) dst->src[0]->data,
        (const float *) dst->src[1]->data,
        dst->src[4] ? (const float *) dst->src[4]->data : nullptr,
        (const int32_t *) dst->src[2]->data + (int64_t) args.il * n_expert,
        state,
        (int32_t *) dst->data,
        n_expert, n_tokens, args.k,
        args.cfg.effective_k_min(args.k),
        args.cfg.effective_b_miss(),
        args.lambda,
        args.cfg.effective_cost_host(),
        args.c_cold,
        args.cfg.enabled ? 1 : 0);
}

static bool ggml_cuda_internal_moe_coprune_scale_supported(const ggml_tensor * op) {
    return chonk_coprune::scale_op_valid(op);
}

static void ggml_cuda_internal_moe_coprune_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int k           = (int) dst->ne[1];
    const int n_tokens    = (int) dst->ne[2];
    const int apply_scale = chonk_coprune::scale_apply_flag(dst) ? 1 : 0;
    const int threads     = k <= 32 ? 32 : 64;
    ggml_cuda_kernel_launch(moe_coprune_scale_kernel,
        ggml_cuda_kernel_launch_params(dim3(n_tokens), dim3(threads), 0, ctx.stream()),
        (const float *) dst->src[0]->data,
        (const int32_t *) dst->src[1]->data,
        (float *) dst->data,
        k, apply_scale);
}
