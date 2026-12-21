#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/convert.cuh"

#include <cstdint>
#include <type_traits>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
static __device__ __forceinline__ float gdn_rms_norm_scale(const float * row, const int lane, const float eps) {
    const float4 x = ((const float4 *) row)[lane % 32];
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// T: type of q, k and v
// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <typename T, int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const T *     q,
                                     const T *     k,
                                     const T *     v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128 && std::is_same_v<T, float>), "the prologue is for F32, S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const T * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = ggml_cuda_cast<float>(k_t[i]);
            q_reg[r] = ggml_cuda_cast<float>(q_t[i]);
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r]  = scale_k * k_reg[r];
                k_reg[r] *= rep.qk_scale;
                q_reg[r]  = scale_q * q_reg[r];
                q_reg[r] *= rep.qk_scale;
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = ggml_cuda_cast<float>(v_t[col]);
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

template <typename T, bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const T *     q_d, const T *     k_d, const T *     v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t && std::is_same_v<T, float>) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T>
static ggml_cuda_gdn_mma_args<T> ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const T *) q->data,
        (const T *) k->data,
        (const T *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(T)),
        (int64_t) (q->nb[2] / sizeof(T)),
        (int64_t) (q->nb[3] / sizeof(T)),
        (int64_t) (v->nb[1] / sizeof(T)),
        (int64_t) (v->nb[2] / sizeof(T)),
        (int64_t) (v->nb[3] / sizeof(T)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1 || dst->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    ggml_cuda_gdn_mma_args<float> args = ggml_cuda_gdn_mma_args_from_tensor<float>(dst);
    args.state_out = cache.data;
    return !ggml_cuda_gdn_mma_supported(device, args);
}

template <typename T>
static void ggml_cuda_op_gated_delta_net_t(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const T *     q_d = (const T *) src_q->data;
    const T *     k_d = (const T *) src_k->data;
    const T *     v_d = (const T *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;
    if constexpr (std::is_same_v<T, float>) {
        // with a prologue the kernel reads what the q, k, g and beta nodes read
        if (pro) {
            q_d = pro->q;
            k_d = pro->k;
            g_d = pro->alpha;
            b_d = pro->beta;
        }
    } else {
        GGML_ASSERT(pro == nullptr);
    }

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in elements (beta strides used for both g and beta offset computation)
    const int64_t sq1 = pro ? pro->sq1 : nbq1 / sizeof(T);
    const int64_t sq2 = pro ? pro->sq2 : nbq2 / sizeof(T);
    const int64_t sq3 = pro ? pro->sq3 : nbq3 / sizeof(T);
    const int64_t sv1 = nbv1 / sizeof(T);
    const int64_t sv2 = nbv2 / sizeof(T);
    const int64_t sv3 = nbv3 / sizeof(T);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<T, KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        if (src_pend) {
            launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<T, false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_gated_delta_net_t<float>(ctx, dst, cache, pro);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_gated_delta_net_t<nv_bfloat16>(ctx, dst, cache, pro);
            break;
        default:
            GGML_ABORT("unsupported type %s", ggml_type_name(dst->src[0]->type));
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}

// gated delta product (ggml_gated_delta_product): NemoChonk GDP with R Householder updates per token on a
// rectangular [S_k = 128, S_v] state, without the R-fold token expansion and the S_v -> S_k padding.
//
// grid (H, n_seqs, S_v / gdp_warps), block (32, gdp_warps): warp w owns value column gdp_warps*blockIdx.z + w,
// lane l holds the four state values of rows l + 32*j of that column. Every dot product is a lane-local partial
// sum followed by a 5-stage shfl_xor all-reduce. No shared memory, no CTA barrier, no atomics. The state is read
// once at entry and written once at exit (coalesced 128 B rows of S_k).
constexpr int gdp_warps         = 4;
constexpr int gdp_s_k           = 128;
constexpr int gdp_rows_per_lane = gdp_s_k / WARP_SIZE;

static __device__ __forceinline__ float gdp_to_f32(const float x) {
    return x;
}

static __device__ __forceinline__ float gdp_to_f32(const nv_bfloat16 x) {
    return __bfloat162float(x);
}

static __device__ __forceinline__ float gdp_warp_sum(float x) {
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP_SIZE);
    }
    return x;
}

// M21: capture the actual rounded operands at the update, including fused-prologue cases.
// One writer per element. All columns share K and decay, all lanes share e.
struct gdp_journal {
    float * data;
    int stride;

    __device__ int slot(int t, int n, int count) const {
        if (!data || t == n - 1) {
            return n - 1 - t;
        }
        return count > 1 && t%stride == 0 ? 1 + t/stride : count;
    }

    __device__ void record(int t, int n, int h, int col, int lane, int r,
                           float decay, const float * k, float e) const {
        if (!data || t == n - 1) {
            return;
        }
        float * p = data + (t*24 + h)*577;
        if (col == 0) {
            if (lane == 0 && r == 0) {
                p[0] = decay;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                p[1 + r*192 + lane + j*32] = k[j];
            }
        }
        if (lane == 0) {
            p[1 + r*192 + 128 + col] = e;
        }
    }
};

static gdp_journal gdp_updates(ggml_tensor * dst) {
    const auto * log = dst->src[6];
    if (!log) {
        return {};
    }
    const int n = (int) dst->src[0]->ne[2];
    const int stride = dst->op_params[2];
    const int count = dst->op_params[1];
    GGML_ASSERT(log->data && log->type == GGML_TYPE_F32 && ggml_is_contiguous(log) &&
                log->ne[0] == 24*577 && log->ne[1] >= n - 1 && n >= 2 && n <= 64 &&
                dst->src[0]->ne[1] == 24 && dst->src[0]->ne[3] == 1 && dst->src[2]->ne[0] == 64 &&
                stride > 1 && (count == 1 || count == 2 + (n - 2)/stride));
    return { (float *) log->data, stride };
}

// strides in elements; v keeps the update stride sv2 and the token stride sv3 separate
struct gdp_cuda_args {
    gdp_journal journal;
    int64_t sq1, sq2, sq3;
    int64_t sk1, sk2, sk3;
    int64_t sv1, sv2, sv3;
    int64_t sg1, sg2, sg3;
    int64_t sb1, sb2, sb3;
    int64_t ss1, ss2, ss3;
    int     H;
    int     S_v;
    int     n_tokens;
    int     n_slots;
    float   scale;
};

template <typename T, int R>
__global__ void __launch_bounds__(WARP_SIZE*gdp_warps)
gated_delta_product_cuda(const T * __restrict__ q, const T * __restrict__ k, const T * __restrict__ v,
        const float * __restrict__ g, const float * __restrict__ beta, const float * __restrict__ state_in,
        float * __restrict__ dst, float * __restrict__ state_out, const gdp_cuda_args a) {
    const int h    = blockIdx.x;
    const int b    = blockIdx.y;
    const int col  = blockIdx.z*gdp_warps + threadIdx.y;
    const int lane = threadIdx.x;

    if (col >= a.S_v) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float * s_in = state_in + b*a.ss3 + h*a.ss2 + col*a.ss1;
    float s[gdp_rows_per_lane];
#pragma unroll
    for (int j = 0; j < gdp_rows_per_lane; ++j) {
        s[j] = s_in[lane + WARP_SIZE*j];
    }

    const T *     q_h = q    + b*a.sq3 + h*a.sq1;
    const T *     k_h = k    + b*a.sk3 + h*a.sk1;
    const T *     v_h = v    + (int64_t) b*a.n_tokens*a.sv3 + h*a.sv1 + col;
    const float * g_h = g    + b*a.sg3 + h*a.sg1;
    const float * b_h = beta + b*a.sb3 + h*a.sb1;
    float *       o_h = dst  + ((int64_t) b*a.n_tokens*a.H + h)*a.S_v + col;

    for (int t = 0; t < a.n_tokens; ++t) {
        // one decay per real token, before update 0
        const float decay = __shfl_sync(0xffffffff, lane == 0 ? expf(g_h[t*a.sg2]) : 0.0f, 0, WARP_SIZE);
#pragma unroll
        for (int j = 0; j < gdp_rows_per_lane; ++j) {
            s[j] *= decay;
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int64_t i   = (int64_t) R*t + r;
            const T *     k_i = k_h + i*a.sk2;

            float kr[gdp_rows_per_lane];
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < gdp_rows_per_lane; ++j) {
                kr[j] = gdp_to_f32(k_i[lane + WARP_SIZE*j]);
                dot   = fmaf(s[j], kr[j], dot);
            }
            dot = gdp_warp_sum(dot);

            float vb[2] = { 0.0f, 0.0f };
            if (lane == 0) {
                vb[0] = gdp_to_f32(v_h[t*a.sv3 + r*a.sv2]);
                vb[1] = b_h[i*a.sb2];
            }
            const float v_val = __shfl_sync(0xffffffff, vb[0], 0, WARP_SIZE);
            const float b_val = __shfl_sync(0xffffffff, vb[1], 0, WARP_SIZE);

            // e = beta*(v - S^T k), S += k e^T
            const float e = b_val*(v_val - dot);
            a.journal.record(t, a.n_tokens, h, col, lane, r, decay, kr, e);
#pragma unroll
            for (int j = 0; j < gdp_rows_per_lane; ++j) {
                s[j] = fmaf(kr[j], e, s[j]);
            }
        }

        // one read per real token, after update R - 1
        const T * q_t = q_h + t*a.sq2;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < gdp_rows_per_lane; ++j) {
            dot = fmaf(s[j], gdp_to_f32(q_t[lane + WARP_SIZE*j]), dot);
        }
        dot = gdp_warp_sum(dot);
        if (lane == 0) {
            o_h[(int64_t) t*a.H*a.S_v] = dot*a.scale;
        }

        // One snapshot per real token, after all R updates. Slot 0 is the final state.
        const int slot = a.journal.slot(t, a.n_tokens, a.n_slots);
        if (slot < a.n_slots) {
            const int64_t seq = (int64_t) slot*gridDim.y + b;
            float * s_out = state_out + ((seq*a.H + h)*a.S_v + col)*gdp_s_k;
#pragma unroll
            for (int j = 0; j < gdp_rows_per_lane; ++j) {
                s_out[lane + WARP_SIZE*j] = s[j];
            }
        }
    }
}

bool ggml_cuda_gated_delta_product_supported(const ggml_tensor * op) {
#if defined(GGML_USE_HIP)
    // the kernel uses full 0xffffffff shuffle masks on 32-lane warps
    GGML_UNUSED(op);
    return false;
#else
    static_assert(WARP_SIZE == 32, "gated_delta_product_cuda needs 32-lane warps");
    const ggml_tensor * q     = op->src[0];
    const ggml_tensor * k     = op->src[1];
    const ggml_tensor * v     = op->src[2];
    const ggml_tensor * g     = op->src[3];
    const ggml_tensor * beta  = op->src[4];
    const ggml_tensor * state = op->src[5];
    if (!(q->type == GGML_TYPE_F32 || q->type == GGML_TYPE_BF16) || k->type != q->type || v->type != q->type ||
            g->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 || state->type != GGML_TYPE_F32) {
        return false;
    }
    // the kernel indexes every tensor in elements
    const auto strides_ok = [](const ggml_tensor * t, size_t size) {
        return t->nb[1] % size == 0 && t->nb[2] % size == 0 && t->nb[3] % size == 0;
    };
    const size_t ts = ggml_type_size(q->type);
    // the kernel is specialized for S_k = 128 and R = 3 on one 32-lane warp per column; grid (H, B, S_v/4)
    return q->ne[0] == gdp_s_k && ggml_get_op_params_i32(op, 0) == 3 &&
        v->ne[0] > 0 && v->ne[0] % gdp_warps == 0 && v->ne[0]/gdp_warps <= 65535 &&
        q->ne[1] > 0 && q->ne[1] <= 65535 && q->ne[3] > 0 && q->ne[3] <= 65535 && q->ne[2] <= INT_MAX &&
        state->nb[0] == sizeof(float) &&
        strides_ok(q, ts) && strides_ok(k, ts) && strides_ok(v, ts) &&
        strides_ok(g, sizeof(float)) && strides_ok(beta, sizeof(float)) && strides_ok(state, sizeof(float));
#endif // defined(GGML_USE_HIP)
}

template <typename T>
static void ggml_cuda_op_gated_delta_product_t(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src_q     = dst->src[0];
    const ggml_tensor * src_k     = dst->src[1];
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_g     = dst->src[3];
    const ggml_tensor * src_beta  = dst->src[4];
    const ggml_tensor * src_state = dst->src[5];

    const int64_t S_k      = src_q->ne[0];
    const int64_t H        = src_q->ne[1];
    const int64_t n_tokens = src_q->ne[2];
    const int64_t n_seqs   = src_q->ne[3];
    const int64_t S_v      = src_v->ne[0];

    GGML_ASSERT(ggml_cuda_gated_delta_product_supported(dst));
    GGML_ASSERT(src_v->nb[1] % sizeof(T) == 0 && src_v->nb[2] % sizeof(T) == 0 && src_v->nb[3] % sizeof(T) == 0);
    GGML_ASSERT(src_state->nb[1] % sizeof(float) == 0 && src_state->nb[2] % sizeof(float) == 0 && src_state->nb[3] % sizeof(float) == 0);

    gdp_cuda_args a;
    a.journal = gdp_updates(dst);
    a.sq1 = src_q->nb[1]/sizeof(T);        a.sq2 = src_q->nb[2]/sizeof(T);        a.sq3 = src_q->nb[3]/sizeof(T);
    a.sk1 = src_k->nb[1]/sizeof(T);        a.sk2 = src_k->nb[2]/sizeof(T);        a.sk3 = src_k->nb[3]/sizeof(T);
    a.sv1 = src_v->nb[1]/sizeof(T);        a.sv2 = src_v->nb[2]/sizeof(T);        a.sv3 = src_v->nb[3]/sizeof(T);
    a.sg1 = src_g->nb[1]/sizeof(float);    a.sg2 = src_g->nb[2]/sizeof(float);    a.sg3 = src_g->nb[3]/sizeof(float);
    a.sb1 = src_beta->nb[1]/sizeof(float); a.sb2 = src_beta->nb[2]/sizeof(float); a.sb3 = src_beta->nb[3]/sizeof(float);
    a.ss1 = src_state->nb[1]/sizeof(float); a.ss2 = src_state->nb[2]/sizeof(float); a.ss3 = src_state->nb[3]/sizeof(float);
    a.H        = (int) H;
    a.S_v      = (int) S_v;
    a.n_tokens = (int) n_tokens;
    a.n_slots  = ggml_get_op_params_i32(dst, 1);
    a.scale    = 1.0f/sqrtf((float) S_k);

    float * dst_d   = (float *) dst->data;
    float * state_d = dst_d + S_v*H*n_tokens*n_seqs;

    const dim3 grid_dims(H, n_seqs, (S_v + gdp_warps - 1)/gdp_warps);
    const dim3 block_dims(WARP_SIZE, gdp_warps, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());
    ggml_cuda_kernel_launch(gated_delta_product_cuda<T, 3>, launch_params,
        (const T *) src_q->data, (const T *) src_k->data, (const T *) src_v->data,
        (const float *) src_g->data, (const float *) src_beta->data, (const float *) src_state->data,
        dst_d, state_d, a);
}


// [TAG_CHONK_MEGAFUSE] GDP3 megafused kernel:
// 1. Cooperative shared-memory caching of q, k[R], g, beta[R] across the 4 value-column warps (4x fewer L1/L2 loads).
// 2. Direct snapshot writes to state_dst (eliminates 2 * slots * 24 MiB HBM bounce + 32 cpy launches/round!).
// 3. __stcs cache-streaming store on rollback slots > 0 (protects RTX 3090 6 MiB L2 from 216-312 MiB thrashing).
// 4. Optional fused prologue: L2-norm(q), L2-norm(k[R]), sigmoid(beta[R]), softplus(alpha+dt)*a [+ clamp].
//    Eliminates 192-224 kernel launches/round across 32 GDP3 layers!
template <typename T, int R, bool has_prologue>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
// Give PTXAS room above 48 registers for the rollback journal on SM 12.0.
__global__ void __launch_bounds__(WARP_SIZE*gdp_warps, 8)
#else
__global__ void __launch_bounds__(WARP_SIZE*gdp_warps)
#endif
gated_delta_product_megafuse_cuda(
        const T * __restrict__ q, const T * __restrict__ k, const T * __restrict__ v,
        const float * __restrict__ g, const float * __restrict__ beta, const float * __restrict__ state_in,
        float * __restrict__ dst, float * __restrict__ state_out,
        const int64_t ss_out_head, const int64_t ss_out_seq, const int64_t ss_out_slot,
        const gdp_cuda_args a,
        const ggml_cuda_gated_delta_product_prologue pro) {
    static_assert(!has_prologue || std::is_same_v<T, float>, "GDP3 prologue requires F32 q/k");
    const int h    = blockIdx.x;
    const int b    = blockIdx.y;
    const int col  = blockIdx.z*gdp_warps + threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = threadIdx.y*WARP_SIZE + lane; // 0..127 (matches gdp_s_k = 128!)

    __shared__ float s_q[gdp_s_k];
    __shared__ float s_k[R][gdp_s_k];
    __shared__ float s_b[R];
    __shared__ float s_decay;
    __shared__ float s_qscale;
    __shared__ float s_kscale[R];

    ggml_cuda_pdl_sync();

    const bool active_col = col < a.S_v;
    float s[gdp_rows_per_lane] = { 0.0f };
    if (active_col) {
        const float * s_in = state_in + b*a.ss3 + h*a.ss2 + col*a.ss1;
#pragma unroll
        for (int j = 0; j < gdp_rows_per_lane; ++j) {
            s[j] = s_in[lane + WARP_SIZE*j];
        }
    }

    const T *     q_h = has_prologue ? (const T *) pro.q_raw    + (int64_t) b*a.n_tokens*pro.sq_tok + h*pro.sq_head : q    + b*a.sq3 + h*a.sq1;
    const T *     k_h = has_prologue ? (const T *) pro.k_raw    + (int64_t) b*a.n_tokens*pro.sk_tok + h*pro.sk_head : k    + b*a.sk3 + h*a.sk1;
    const T *     v_h = v + (int64_t) b*a.n_tokens*a.sv3 + h*a.sv1 + col;
    const float * g_h = has_prologue ? pro.alpha                + (int64_t) b*a.n_tokens*pro.sa_tok + h             : g    + b*a.sg3 + h*a.sg1;
    const float * b_h = has_prologue ? pro.beta_raw             + (int64_t) b*a.n_tokens*pro.sb_tok + h             : beta + b*a.sb3 + h*a.sb1;
    float *       o_h = dst + ((int64_t) b*a.n_tokens*a.H + h)*a.S_v + col;

    for (int t = 0; t < a.n_tokens; ++t) {
        // Cooperatively load q (128 floats) and k[0..R-1] (R*128 floats) across all 128 threads
        const T * q_t = has_prologue ? (q_h + (int64_t) t*pro.sq_tok) : (q_h + (int64_t) t*a.sq2);
        if constexpr (has_prologue) {
            // Exact warp-order RMS norm scale matching gdn_rms_norm_scale / build_gdn_l2_norm
            const float qv = gdp_to_f32(q_t[tid]);
            float kv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                kv[r] = gdp_to_f32(k_h[(int64_t) t*pro.sk_tok + (int64_t) r*pro.sk_step + tid]);
            }
            if (threadIdx.y == 0) {
                const float4 q4 = ((const float4 *) q_t)[lane];
                const float qsum = warp_reduce_sum<32>(q4.x*q4.x + q4.y*q4.y + q4.z*q4.z + q4.w*q4.w);
                if (lane == 0) {
                    s_qscale = rsqrtf(qsum / (float) gdp_s_k + pro.eps_rms) * pro.qk_scale;
                    const float alpha_raw = g_h[(int64_t) t*pro.sa_tok] + pro.dt[h];
                    float g_log = ((alpha_raw > 20.0f) ? alpha_raw : log1pf(expf(alpha_raw))) * pro.a[h];
                    if (pro.has_clamp) {
                        g_log = fminf(fmaxf(g_log, pro.decay_min), 0.0f);
                    }
                    s_decay = expf(g_log);
                }
            } else if (threadIdx.y <= R) {
                const int r = threadIdx.y - 1;
                const float * k_i = (const float *) k_h + (int64_t) t*pro.sk_tok + (int64_t) r*pro.sk_step;
                const float4 k4 = ((const float4 *) k_i)[lane];
                const float ksum = warp_reduce_sum<32>(k4.x*k4.x + k4.y*k4.y + k4.z*k4.z + k4.w*k4.w);
                if (lane == 0) {
                    s_kscale[r] = rsqrtf(ksum / (float) gdp_s_k + pro.eps_rms) * pro.qk_scale;
                    const float beta_logit = b_h[(int64_t) t*pro.sb_tok + (int64_t) r*pro.sb_step];
                    s_b[r] = 1.0f / (1.0f + expf(-beta_logit));
                }
            }
            __syncthreads();
            s_q[tid] = qv * s_qscale;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                s_k[r][tid] = kv[r] * s_kscale[r];
            }
            __syncthreads();
        } else {
            s_q[tid] = gdp_to_f32(q_t[tid]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const T * k_i = k_h + ((int64_t) R*t + r)*a.sk2;
                s_k[r][tid] = gdp_to_f32(k_i[tid]);
            }
            if (tid == 0) {
                s_decay = expf(g_h[(int64_t) t*a.sg2]);
            }
            if (tid < R) {
                s_b[tid] = b_h[((int64_t) R*t + tid)*a.sb2];
            }
            __syncthreads();
        }

        const float decay = s_decay;
        if (active_col) {
#pragma unroll
            for (int j = 0; j < gdp_rows_per_lane; ++j) {
                s[j] *= decay;
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
                float kr[gdp_rows_per_lane];
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < gdp_rows_per_lane; ++j) {
                    kr[j] = s_k[r][lane + WARP_SIZE*j];
                    dot   = fmaf(s[j], kr[j], dot);
                }
                dot = gdp_warp_sum(dot);

                const float v_val = __shfl_sync(0xffffffff, lane == 0 ? gdp_to_f32(v_h[t*a.sv3 + r*a.sv2]) : 0.0f, 0, WARP_SIZE);
                const float e     = s_b[r] * (v_val - dot);
                a.journal.record(t, a.n_tokens, h, col, lane, r, decay, kr, e);
#pragma unroll
                for (int j = 0; j < gdp_rows_per_lane; ++j) {
                    s[j] = fmaf(kr[j], e, s[j]);
                }
            }

            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < gdp_rows_per_lane; ++j) {
                dot = fmaf(s[j], s_q[lane + WARP_SIZE*j], dot);
            }
            dot = gdp_warp_sum(dot);
            if (lane == 0) {
                o_h[(int64_t) t*a.H*a.S_v] = dot * a.scale;
            }

            const int slot = a.journal.slot(t, a.n_tokens, a.n_slots);
            if (slot < a.n_slots) {
                float * s_out = state_out + (int64_t) slot*ss_out_slot + (int64_t) b*ss_out_seq + (int64_t) h*ss_out_head + (int64_t) col*gdp_s_k;
                if (slot > 0) {
                    // Cache-streaming store for rollback snapshots so 216-312 MiB of writes do not evict trunk weights from 6 MiB L2
#pragma unroll
                    for (int j = 0; j < gdp_rows_per_lane; ++j) {
                        __stcs(s_out + lane + WARP_SIZE*j, s[j]);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < gdp_rows_per_lane; ++j) {
                        s_out[lane + WARP_SIZE*j] = s[j];
                    }
                }
            }
        }
        __syncthreads();
    }
}


template <typename T, bool has_prologue>
static void ggml_cuda_op_gated_delta_product_megafuse_t(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_gated_delta_product_fused_cache * cache,
        const ggml_cuda_gated_delta_product_prologue * pro) {
    const ggml_tensor * src_q     = dst->src[0];
    const ggml_tensor * src_k     = dst->src[1];
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_g     = dst->src[3];
    const ggml_tensor * src_beta  = dst->src[4];
    const ggml_tensor * src_state = dst->src[5];

    const int64_t S_k      = src_q->ne[0];
    const int64_t H        = src_q->ne[1];
    const int64_t n_tokens = src_q->ne[2];
    const int64_t n_seqs   = src_q->ne[3];
    const int64_t S_v      = src_v->ne[0];

    GGML_ASSERT(ggml_cuda_gated_delta_product_supported(dst));

    gdp_cuda_args a;
    a.journal = gdp_updates(dst);
    a.sq1 = src_q->nb[1]/sizeof(T);        a.sq2 = src_q->nb[2]/sizeof(T);        a.sq3 = src_q->nb[3]/sizeof(T);
    a.sk1 = src_k->nb[1]/sizeof(T);        a.sk2 = src_k->nb[2]/sizeof(T);        a.sk3 = src_k->nb[3]/sizeof(T);
    a.sv1 = src_v->nb[1]/sizeof(T);        a.sv2 = src_v->nb[2]/sizeof(T);        a.sv3 = src_v->nb[3]/sizeof(T);
    a.sg1 = src_g->nb[1]/sizeof(float);    a.sg2 = src_g->nb[2]/sizeof(float);    a.sg3 = src_g->nb[3]/sizeof(float);
    a.sb1 = src_beta->nb[1]/sizeof(float); a.sb2 = src_beta->nb[2]/sizeof(float); a.sb3 = src_beta->nb[3]/sizeof(float);
    a.ss1 = src_state->nb[1]/sizeof(float); a.ss2 = src_state->nb[2]/sizeof(float); a.ss3 = src_state->nb[3]/sizeof(float);
    a.H        = (int) H;
    a.S_v      = (int) S_v;
    a.n_tokens = (int) n_tokens;
    a.n_slots  = ggml_get_op_params_i32(dst, 1);
    a.scale    = 1.0f/sqrtf((float) S_k);

    float * dst_d   = (float *) dst->data;
    float * state_d = dst_d + S_v*H*n_tokens*n_seqs;
    int64_t ss_out_head = (int64_t) S_v*gdp_s_k;
    int64_t ss_out_seq  = (int64_t) H*S_v*gdp_s_k;
    int64_t ss_out_slot = (int64_t) n_seqs*H*S_v*gdp_s_k;
    if (cache != nullptr && cache->data != nullptr) {
        state_d     = cache->data;
        ss_out_head = cache->ss_head;
        ss_out_seq  = cache->ss_seq;
        ss_out_slot = cache->ss_slot;
    }

    ggml_cuda_gated_delta_product_prologue pro_arg = pro ? *pro : ggml_cuda_gated_delta_product_prologue{};
    const dim3 grid_dims(H, n_seqs, (S_v + gdp_warps - 1)/gdp_warps);
    const dim3 block_dims(WARP_SIZE, gdp_warps, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());
    ggml_cuda_kernel_launch(gated_delta_product_megafuse_cuda<T, 3, has_prologue>, launch_params,
        (const T *) src_q->data, (const T *) src_k->data, (const T *) src_v->data,
        (const float *) src_g->data, (const float *) src_beta->data, (const float *) src_state->data,
        dst_d, state_d, ss_out_head, ss_out_seq, ss_out_slot, a, pro_arg);
}

// Reconstruct the last three conv columns and the state after [first,end).
// No model recomputation, resampling or reductions. Compile with the producer's FP flags.
static __device__ float gdp_resume(const float * log, int i, float x, int first, int end) {
    const int h = i/(64*128), col = (i/128)%64, row = i%128;
    for (int t = first; t < end; ++t) {
        const float * p = log + (t*24 + h)*577;
        x *= *p++;
#pragma unroll
        for (int r = 0; r < 3; ++r, p += 192) {
            x = fmaf(p[row], p[128 + col], x);
        }
    }
    return x;
}

static __device__ float gdp_window(const float * hist, int i, int end) {
    const int j = end + i%3;
    return j < 3 ? hist[i/3*3 + j] : hist[j*16896 + i/3];
}

static __global__ void gdp_restore(float * r, float * s, const float * hist, const float * log,
                                   int plane, int first, int end) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < 50688) {
        r[i] = gdp_window(hist, i, end);
    }
    s[i] = gdp_resume(log, i, s[plane*196608 + i], first, end);
}

void ggml_cuda_gdp_restore_layers(int layers, ggml_tensor ** r, ggml_tensor ** s,
        ggml_tensor ** history, ggml_tensor ** log, int plane, int first, int end) {
    // seq_rm can occur outside a scheduler graph. Fence producers and immediate state readers.
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int l = 0; l < layers; ++l) {
        if (!r[l]) {
            continue;
        }
        GGML_ASSERT(plane > 0 && plane < s[l]->ne[1] && first >= 0 && first <= end && end <= log[l]->ne[1]);
        gdp_restore<<<196608/256, 256>>>((float *) r[l]->data, (float *) s[l]->data,
                (const float *) history[l]->data, (const float *) log[l]->data, plane, first, end);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

void ggml_cuda_op_gated_delta_product_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        ggml_cuda_gated_delta_product_fused_cache cache) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_gated_delta_product_megafuse_t<float, false>(ctx, dst, &cache, nullptr);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_gated_delta_product_megafuse_t<nv_bfloat16, false>(ctx, dst, &cache, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type %s", ggml_type_name(dst->src[0]->type));
    }
}

void ggml_cuda_op_gated_delta_product_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        ggml_cuda_gated_delta_product_fused_cache cache,
        ggml_cuda_gated_delta_product_prologue pro) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    ggml_cuda_op_gated_delta_product_megafuse_t<float, true>(ctx, dst, &cache, &pro);
}

void ggml_cuda_op_gated_delta_product(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_gated_delta_product_t<float>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_gated_delta_product_t<nv_bfloat16>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type %s", ggml_type_name(dst->src[0]->type));
    }
}
