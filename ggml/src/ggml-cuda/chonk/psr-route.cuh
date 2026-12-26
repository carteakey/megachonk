#pragma once

// Wave A4a PSR (--chonk-fast, CHONK_FAST_PSR=1) CUDA kernels and dispatch.
// Included inside the GGML_CUDA_INTERNAL_CACHE_OPS region of ggml/src/ggml-cuda/internal-ops.cu.
// Preserves in_graph=1 and CUDA Graph capture (static topology, zero host sync, zero alloc).

#include "ggml-chonk-psr.h"

// One block of 256 threads per token:
// - Thread 0 sorts by selection score and accumulates true probability mass.
// - All 256 threads scan resident unpicked experts in parallel to collect the top max_replace
//   candidates under chonk::psr_candidate_better.
// - Thread 0 calls chonk::psr_select_tail verbatim from src/chonk/psr-policy.h.
// - Writes dst[0..k-1] = out_ids, dst[k] = float_bits(scale), dst[k+1] = replaced.
static __global__ void moe_psr_kernel(
        const int32_t * __restrict__ ids,
        const float * __restrict__   probs,
        const float * __restrict__   scores,
        const int32_t * __restrict__ resident,
        int32_t * __restrict__       state,
        int32_t * __restrict__       dst,
        const int                    n_expert,
        const int                    n_tokens,
        const int                    k,
        chonk::PsrConfig             cfg) {
    constexpr int n_warps = 256 / 32;
    __shared__ uint32_t         taken[chonk_psr::max_experts / 32];
    __shared__ int32_t          s_sorted_ids[chonk::kPsrMaxK];
    __shared__ float            s_sorted_probs[chonk::kPsrMaxK];
    __shared__ chonk::PsrExpert s_cand[chonk::kPsrMaxReplaceCap];
    __shared__ int32_t          warp_best_id[n_warps];
    __shared__ float            warp_best_prob[n_warps];
    __shared__ int              phase; // 0: exact identity, 1: search, 2: search done
    __shared__ int              n_cand;
    __shared__ double           s_sum_old;

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    ids   += (int64_t) t * k;
    probs += (int64_t) t * n_expert;
    if (scores) {
        scores += (int64_t) t * n_expert;
    }
    dst   += (int64_t) t * (k + chonk_psr::n_extra);

    const int32_t protect_top = cfg.effective_protect_top();
    const int32_t max_replace = cfg.effective_max_replace();

    if (tid < chonk_psr::max_experts / 32) {
        taken[tid] = 0;
    }
    __syncthreads();

    if (tid == 0) {
        n_cand    = 0;
        phase     = 0;
        s_sum_old = 0.0;
        if (cfg.enabled && max_replace > 0 && k > protect_top && chonk::psr_is_valid_tau(cfg.tau)) {
            double sum_old = 0.0;
            if (chonk_psr::prepare_sorted_row(k, n_expert, ids, probs, s_sorted_ids, s_sorted_probs, &sum_old, scores)) {
                s_sum_old = sum_old;
                if (chonk_psr::row_needs_tail(k, protect_top, s_sorted_ids, resident)) {
                    phase = 1;
                    for (int i = 0; i < k; ++i) {
                        const int32_t eid = s_sorted_ids[i];
                        taken[eid >> 5] |= 1u << (eid & 31);
                    }
                }
            }
        }
    }
    __syncthreads();

    for (int m = 0; m < max_replace; ++m) {
        const int searching = phase;
        __syncthreads();
        if (searching != 1) {
            break;
        }
        int32_t best_id   = -1;
        float   best_prob = 0.0f;
        for (int e = tid; e < n_expert; e += 256) {
            if (resident[e] < 0 || ((taken[e >> 5] >> (e & 31)) & 1u)) {
                continue;
            }
            const float p = scores ? scores[e] : probs[e];
            if (!chonk::psr_is_positive_finite(p) || (scores && !chonk::psr_is_positive_finite(probs[e]))) {
                continue;
            }
            if (chonk::psr_candidate_better(p, e, best_prob, best_id)) {
                best_id   = e;
                best_prob = p;
            }
        }
        for (int d = 16; d > 0; d >>= 1) {
            const int32_t other_id   = __shfl_xor_sync(0xffffffffu, best_id, d);
            const float   other_prob = __shfl_xor_sync(0xffffffffu, best_prob, d);
            if (other_id >= 0 && chonk::psr_candidate_better(other_prob, other_id, best_prob, best_id)) {
                best_id   = other_id;
                best_prob = other_prob;
            }
        }
        if ((tid & 31) == 0) {
            warp_best_id[tid >> 5]   = best_id;
            warp_best_prob[tid >> 5] = best_prob;
        }
        __syncthreads();
        if (tid == 0) {
            int32_t g_id   = -1;
            float   g_prob = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                const int32_t wid = warp_best_id[w];
                const float   wp  = warp_best_prob[w];
                if (wid >= 0 && chonk::psr_candidate_better(wp, wid, g_prob, g_id)) {
                    g_id   = wid;
                    g_prob = wp;
                }
            }
            if (g_id < 0) {
                phase = 2;
            } else {
                s_cand[n_cand].id   = g_id;
                s_cand[n_cand].prob = scores ? probs[g_id] : g_prob;
                n_cand += 1;
                taken[g_id >> 5] |= 1u << (g_id & 31);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int32_t replaced = 0;
        float   scale    = 1.0f;
        chonk::PsrStats row_stats;
        row_stats.reset();

        if (phase > 0 && n_cand > 0) {
            int32_t out_ids[chonk::kPsrMaxK];
            float   out_probs[chonk::kPsrMaxK];
            const chonk::PsrSlotMapLookup lookup{ resident, n_expert };
            replaced = chonk::psr_select_tail(
                cfg, k, s_sorted_ids, s_sorted_probs, lookup, s_cand, n_cand, out_ids, out_probs, &row_stats, 0, scores);
            if (replaced > 0) {
                double sum_raw = 0.0;
                for (int i = 0; i < k; ++i) {
                    sum_raw += static_cast<double>(probs[out_ids[i]]);
                }
                if (sum_raw > 0.0) {
                    scale = static_cast<float>(s_sum_old / sum_raw);
                    for (int i = 0; i < k; ++i) {
                        dst[i] = out_ids[i];
                    }
                } else {
                    replaced = 0;
                }
            }
        }

        if (replaced == 0) {
            for (int i = 0; i < k; ++i) {
                dst[i] = ids[i];
            }
            scale = 1.0f;
        }

        dst[k]     = chonk_psr::to_bits(scale);
        dst[k + 1] = replaced;

        if (n_tokens == 1) {
            state[0] += 1;
            state[1] += replaced;
            state[2] += static_cast<int32_t>(row_stats.candidates_checked);
        }
    }
}

static __global__ void moe_psr_fold(
        const int32_t * __restrict__ rows,
        int32_t * __restrict__       state,
        const int                    k,
        const int                    n_tokens) {
    int32_t sum_replaced = 0;
    for (int t = 0; t < n_tokens; ++t) {
        const int32_t * row = rows + (int64_t) t * (k + chonk_psr::n_extra);
        const int32_t rep   = row[k + 1];
        sum_replaced += rep > 0 ? rep : 0;
    }
    state[0] += n_tokens;
    state[1] += sum_replaced;
}

static __global__ void moe_psr_scale_kernel(
        const float * __restrict__   weights,
        const int32_t * __restrict__ psr_rows,
        float * __restrict__         dst,
        const int                    k) {
    const int t = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= k) {
        return;
    }
    const int64_t idx = (int64_t) t * k + j;
    const float scale = chonk_psr::to_float(psr_rows[(int64_t) t * (k + chonk_psr::n_extra) + k]);
    const float w     = weights[idx];
    dst[idx] = (scale == 1.0f) ? w : (w * scale);
}

static bool ggml_cuda_internal_moe_psr_supported(const ggml_tensor * op) {
    return chonk_psr::op_valid(op);
}

static void ggml_cuda_internal_moe_psr(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const chonk_psr::op_args args = chonk_psr::get_args(dst);
    const int n_expert = (int) dst->src[1]->ne[0];
    const int n_tokens = (int) dst->ne[1];
    int32_t * state = (int32_t *) dst->src[3]->data + (int64_t) args.il * chonk_psr::n_state;
    ggml_cuda_kernel_launch(moe_psr_kernel,
        ggml_cuda_kernel_launch_params(dim3(n_tokens), dim3(256), 0, ctx.stream()),
        (const int32_t *) dst->src[0]->data,
        (const float *) dst->src[1]->data,
        dst->src[4] ? (const float *) dst->src[4]->data : nullptr,
        (const int32_t *) dst->src[2]->data + (int64_t) args.il * n_expert,
        state,
        (int32_t *) dst->data,
        n_expert, n_tokens, args.k, args.cfg);
    if (n_tokens > 1) {
        ggml_cuda_kernel_launch(moe_psr_fold,
            ggml_cuda_kernel_launch_params(dim3(1), dim3(1), 0, ctx.stream()),
            (const int32_t *) dst->data, state, args.k, n_tokens);
    }
}

static bool ggml_cuda_internal_moe_psr_scale_supported(const ggml_tensor * op) {
    return chonk_psr::scale_op_valid(op);
}

static void ggml_cuda_internal_moe_psr_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int k        = (int) dst->ne[1];
    const int n_tokens = (int) dst->ne[2];
    const int threads  = k <= 32 ? 32 : 64;
    ggml_cuda_kernel_launch(moe_psr_scale_kernel,
        ggml_cuda_kernel_launch_params(dim3(n_tokens), dim3(threads), 0, ctx.stream()),
        (const float *) dst->src[0]->data,
        (const int32_t *) dst->src[1]->data,
        (float *) dst->data,
        k);
}
