#include "../common-context.cuh"
#include "../common-reduce.cuh"
#include "chonk-prefill.cuh"
#include "chonk-models-cuda.cuh"

#include <cstdint>

bool ggml_cuda_fused_wide_step_enabled() {
    chonk_turbo_apply();
    static const bool cached = [] {
        const char * env = std::getenv("CHONK_FUSED_WIDE_STEP");
        if (env != nullptr && env[0] != '\0') {
            return env[0] == '1' && env[1] == '\0';
        }
        return chonk_turbo_enabled() || ggml_cuda_megafuse_enabled();
    }();
    return cached;
}

// Same write math as hc_write_3stream_f32, same read+RMSNorm math as
// hc_read_rms_norm_mul_f32<1024, 3, false>. One block per token row.
template <int block_size, int vpt, int nreads>
static __global__ void __launch_bounds__(block_size) chonk_wide_step_f32(
        const float * __restrict__ mix,         // [3, 3]
        const float * __restrict__ streams_in,  // [3, ncols * n_tokens]
        const float * __restrict__ w,           // [3]
        const float * __restrict__ update,      // [ncols * n_tokens]
        float       * __restrict__ streams_out, // [3, ncols * n_tokens]
        const float * __restrict__ read_w0,     // [3]
        const float * __restrict__ norm_w0,     // [ncols]
        float       * __restrict__ read_out0,   // [ncols, n_tokens]
        const float * __restrict__ read_w1,     // [3] or nullptr
        const float * __restrict__ norm_w1,     // [ncols] or nullptr
        float       * __restrict__ read_out1,   // [ncols, n_tokens] or nullptr
        const int     ncols,
        const int64_t sm1,
        const float   eps0,
        const float   eps1) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float s_sum[];

    const float m00 = mix[0 * sm1 + 0];
    const float m01 = mix[0 * sm1 + 1];
    const float m02 = mix[0 * sm1 + 2];
    const float m10 = mix[1 * sm1 + 0];
    const float m11 = mix[1 * sm1 + 1];
    const float m12 = mix[1 * sm1 + 2];
    const float m20 = mix[2 * sm1 + 0];
    const float m21 = mix[2 * sm1 + 1];
    const float m22 = mix[2 * sm1 + 2];
    const float ww0 = w[0];
    const float ww1 = w[1];
    const float ww2 = w[2];

    const float rw00 = read_w0[0];
    const float rw01 = read_w0[1];
    const float rw02 = read_w0[2];

    const int64_t d0 = (int64_t) row * ncols;
    float vals0[vpt];
    float tmp0 = 0.0f;

#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int c = tid + k * block_size;
        if (c < ncols) {
            const int64_t d = d0 + c;
            const float s0 = streams_in[3 * d + 0];
            const float s1 = streams_in[3 * d + 1];
            const float s2 = streams_in[3 * d + 2];
            const float u  = update[d];

            const float o0 = m00 * s0 + m01 * s1 + m02 * s2 + ww0 * u;
            const float o1 = m10 * s0 + m11 * s1 + m12 * s2 + ww1 * u;
            const float o2 = m20 * s0 + m21 * s1 + m22 * s2 + ww2 * u;

            streams_out[3 * d + 0] = o0;
            streams_out[3 * d + 1] = o1;
            streams_out[3 * d + 2] = o2;

            const float v0 = rw00 * o0 + rw01 * o1 + rw02 * o2;
            vals0[k] = v0;
            tmp0 += v0 * v0;
        }
    }

    tmp0 = block_reduce<block_reduce_method::SUM, block_size>(tmp0, s_sum);
    const float scale0 = rsqrtf(tmp0 / (float) ncols + eps0);

    float * dst0 = read_out0 + (int64_t) row * ncols;
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int c = tid + k * block_size;
        if (c < ncols) {
            dst0[c] = (scale0 * vals0[k]) * norm_w0[c];
        }
    }

    if constexpr (nreads >= 2) {
        const float rw10 = read_w1[0];
        const float rw11 = read_w1[1];
        const float rw12 = read_w1[2];
        float vals1[vpt];
        float tmp1 = 0.0f;
#pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int c = tid + k * block_size;
            if (c < ncols) {
                const int64_t d = d0 + c;
                const float o0 = streams_out[3 * d + 0];
                const float o1 = streams_out[3 * d + 1];
                const float o2 = streams_out[3 * d + 2];
                const float v1 = rw10 * o0 + rw11 * o1 + rw12 * o2;
                vals1[k] = v1;
                tmp1 += v1 * v1;
            }
        }
        __syncthreads();
        tmp1 = block_reduce<block_reduce_method::SUM, block_size>(tmp1, s_sum);
        const float scale1 = rsqrtf(tmp1 / (float) ncols + eps1);
        float * dst1 = read_out1 + (int64_t) row * ncols;
#pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int c = tid + k * block_size;
            if (c < ncols) {
                dst1[c] = (scale1 * vals1[k]) * norm_w1[c];
            }
        }
    }
}

void ggml_cuda_op_wide_step_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mix,
        const ggml_tensor * streams_in,
        const ggml_tensor * w,
        const ggml_tensor * update,
        ggml_tensor *       streams_out,
        const ggml_tensor * read_w0,
        const ggml_tensor * norm_w0,
        ggml_tensor *       read_out0,
        float               eps0,
        const ggml_tensor * read_w1,
        const ggml_tensor * norm_w1,
        ggml_tensor *       read_out1,
        float               eps1) {
    GGML_ASSERT(mix->type == GGML_TYPE_F32 && streams_in->type == GGML_TYPE_F32);
    GGML_ASSERT(w->type == GGML_TYPE_F32 && update->type == GGML_TYPE_F32);
    GGML_ASSERT(streams_out->type == GGML_TYPE_F32);
    GGML_ASSERT(read_w0->type == GGML_TYPE_F32 && norm_w0->type == GGML_TYPE_F32);
    GGML_ASSERT(read_out0->type == GGML_TYPE_F32);
    GGML_ASSERT(read_w0->ne[0] == 3 && streams_in->ne[0] == 3);

    const int ncols    = (int) read_out0->ne[0];
    const int n_tokens = (int) (read_out0->ne[1] * read_out0->ne[2] * read_out0->ne[3]);
    GGML_ASSERT(ncols == 3072);
    GGML_ASSERT(streams_in->ne[1] == (int64_t) ncols * n_tokens);

    const int64_t sm1 = (int64_t) (mix->nb[1] / sizeof(float));
    const dim3 grid(n_tokens, 1, 1);
    const dim3 block(1024, 1, 1);
    const size_t shmem = 32 * sizeof(float);

    chonk_timing::scope timer(chonk_timing::hc, ctx.stream());
    if (read_out1 != nullptr) {
        GGML_ASSERT(read_w1 != nullptr && norm_w1 != nullptr);
        GGML_ASSERT(read_w1->type == GGML_TYPE_F32 && norm_w1->type == GGML_TYPE_F32);
        GGML_ASSERT(read_out1->type == GGML_TYPE_F32 && read_out1->ne[0] == ncols);
        chonk_wide_step_f32<1024, 3, 2><<<grid, block, shmem, ctx.stream()>>>(
            (const float *) mix->data, (const float *) streams_in->data,
            (const float *) w->data, (const float *) update->data,
            (float *) streams_out->data,
            (const float *) read_w0->data, (const float *) norm_w0->data, (float *) read_out0->data,
            (const float *) read_w1->data, (const float *) norm_w1->data, (float *) read_out1->data,
            ncols, sm1, eps0, eps1);
    } else {
        chonk_wide_step_f32<1024, 3, 1><<<grid, block, shmem, ctx.stream()>>>(
            (const float *) mix->data, (const float *) streams_in->data,
            (const float *) w->data, (const float *) update->data,
            (float *) streams_out->data,
            (const float *) read_w0->data, (const float *) norm_w0->data, (float *) read_out0->data,
            nullptr, nullptr, nullptr,
            ncols, sm1, eps0, eps1);
    }
}
