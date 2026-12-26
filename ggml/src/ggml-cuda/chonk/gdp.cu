#include "gdp.cuh"
#include "gdp-mma.cuh"
#include "chonk-prefill.cuh"
#include "../common-context.cuh"
#include "../common-launch.cuh"
#include "../common-reduce.cuh"
#include "../convert.cuh"

#include <cstdint>
#include <type_traits>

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

struct gdp_cuda_args : ggml_cuda_gdp_layout {
    gdp_journal journal;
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
    return q->ne[0] == gdp_s_k && ggml_chonk_gdp_r(op) == 3 &&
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

    {
        chonk_timing::scope timer(chonk_timing::gdp, ctx.stream(),
                chonk_timing::current && ggml_cuda_gdp_mma_supported(ctx.device, dst));
        auto * pool = n_tokens >= 64 && (ggml_cuda_gdp_v3_enabled() || ggml_cuda_gdp_v4_enabled()) ? &ctx.pool() : nullptr;
        if (ggml_cuda_gdp_mma_launch(ctx.device, dst, a, ctx.stream(), pool)) {
            return;
        }
    }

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
