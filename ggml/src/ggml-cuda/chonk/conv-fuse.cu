#include "conv-fuse.cuh"
#include "../common-context.cuh"
#include "../common-launch.cuh"
#include "../convert.cuh"
#include "../unary.cuh"

// [TAG_CHONK_MEGAFUSE] Fuses build_conv_state + build_conv_state_store (n_rs_seq > 0) + ssm_conv + silu.
// Eliminates 5 launches/layer (arange + scale_bias + cast + concat + set_rows) = 160 launches/round on NemoChonk!
template <size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state_rs_f32(
        const ggml_cuda_ssm_conv_state_rs args,
        const float * __restrict__ w_ptr,
        const int src1_nb1,
        float * __restrict__ dst,
        const int dst_nb1,
        const int dst_nb2,
        const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const int64_t c        = (int64_t) bidy * split_d_inner + tid;
    const int     stride_w = src1_nb1 / sizeof(float);
    const int     stride_y = dst_nb1 / sizeof(float);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * x_seq   = args.x + bidx * args.x_ss + c;

    float w[d_conv];
    float win[d_conv - 1];
    float x[d_conv];

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; ++j) {
        w[j] = w_block[tid * stride_w + j];
    }
    // Read all window columns BEFORE writing any rollback slot (safe if store aliases state at slot 0)
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; ++j) {
        win[j] = s_seq[j * args.state_sj];
    }

    auto col = [&](const int64_t k) -> float {
        return k < (int64_t) (d_conv - 1) ? win[k] : x_seq[(k - (int64_t) (d_conv - 1)) * args.x_st];
    };

    for (int64_t i = 0; i < n_t; ++i) {
        float sumf = 0.0f;
        if (i == 0) {
#pragma unroll
            for (size_t j = 0; j < d_conv; ++j) {
                x[j] = col(j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + (int64_t) d_conv - 1);
        }
#pragma unroll
        for (size_t j = 0; j < d_conv; ++j) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        y_block[i * stride_y + tid] = ggml_cuda_op_silu_single(sumf);
    }

    // Exact match to llama-graph.cpp:4456-4467:
    // window w starts at column n_t - (Kw - 1) + w and writes rollback slot Kw - 1 - w.
    const int64_t n_cols = (int64_t) (d_conv - 1);
    float * store_base = args.store + bidx * args.store_ss + c * args.store_sc;
    for (int64_t ww = 0; ww < args.Kw; ++ww) {
        const int64_t slot = args.Kw - 1 - ww;
        const int64_t col0 = n_t - (args.Kw - 1) + ww;
        float * s_dst = store_base + slot * args.store_slot;
#pragma unroll
        for (int64_t j = 0; j < n_cols; ++j) {
            s_dst[j * args.store_sj] = col(col0 + j);
        }
    }
}

void ggml_cuda_op_ssm_conv_state_rs(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_ssm_conv_state_rs & args,
        const ggml_tensor * conv_w,
        ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];
    const int threads = 128;

    GGML_ASSERT(nc == 4 && n_t <= 32 && nr % threads == 0 && args.Kw >= 1 && args.Kw <= n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->type == GGML_TYPE_F32 && silu_dst->nb[0] == sizeof(float));

    const dim3 blocks((unsigned int) n_s, (unsigned int) (nr / threads), 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state_rs_f32<threads, 4>, launch_params,
        args, (const float *) conv_w->data, (int) conv_w->nb[1],
        (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
}
