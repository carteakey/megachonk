#include "norm-fuse.cuh"
#include "chonk-prefill.cuh"
#include "../common-context.cuh"
#include "../common-launch.cuh"
#include "../common-reduce.cuh"
#include "../common-fastdiv.cuh"
#include "../common-math.cuh"
#include "../convert.cuh"

#include <cstdint>

// converted copy of dst, see [TAG_CONVERT_SCRATCH]; strides in blocks. Same layout as rms_norm_convert_dst in norm.cu.
struct hc_norm_convert_dst {
    block_q8_1 * data          = nullptr;
    int64_t     stride_row     = 0;
    int64_t     stride_channel = 0;
    int64_t     stride_sample  = 0;
};

// [TAG_CHONK_MEGAFUSE] NemoChonk HC_READ (3 streams) -> RMS_NORM -> MUL(weight) [-> Q8_1 convert_scratch]
// Eliminates 101 hc_read mul_mat launches + 101 intermediate [3072, W] FP32 HBM round-trips per decode round.
template <int block_size, int vpt, bool do_convert>
static __global__ void hc_read_rms_norm_mul_f32(
        const float * __restrict__ weights, // [3]
        const float * __restrict__ streams, // [3, n_embd * n_tokens]
        const float * __restrict__ norm_w,  // [n_embd]
        float       * __restrict__ dst,     // [n_embd, n_tokens]
        const int ncols,
        const float eps,
        const hc_norm_convert_dst convert) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const float w0 = weights[0];
    const float w1 = weights[1];
    const float w2 = weights[2];

    const float * s_row = streams + (int64_t) row * ncols * 3;
    float *       d_row = dst     + (int64_t) row * ncols;

    float vals[vpt];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int c = tid + k * block_size;
        if (c < ncols) {
            const int base = 3 * c;
            const float v = w0 * s_row[base + 0] + w1 * s_row[base + 1] + w2 * s_row[base + 2];
            vals[k] = v;
            tmp += v * v;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / (float) ncols + eps);

#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int c = tid + k * block_size;
        if (c < ncols) {
            const float r = (scale * vals[k]) * norm_w[c];
            d_row[c] = r;
            if constexpr (do_convert) {
                vals[k] = r;
            }
        }
    }

    if constexpr (do_convert) {
        // 1 q8_1 block = 32 lanes (one warp per QK8_1 block, ncols % 32 == 0)
        block_q8_1 * q8c = convert.data + (int64_t) row * convert.stride_row;
#pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int c = tid + k * block_size;
            const bool valid = c < ncols;
            const float v = valid ? vals[k] : 0.0f;
            float amax = warp_reduce_max<WARP_SIZE>(fabsf(v));
            const float d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
            const int sum = warp_reduce_sum<WARP_SIZE>((int) q);
            if (valid) {
                block_q8_1 * b = q8c + c / QK8_1;
                b->qs[c % QK8_1] = q;
                if ((c % QK8_1) == 0) {
                    b->ds = make_half2(d, d * sum);
                }
            }
        }
        for (int ib = ncols / QK8_1 + tid; ib < GGML_PAD(ncols, MATRIX_ROW_PADDING) / QK8_1; ib += block_size) {
            block_q8_1 * b = q8c + ib;
#pragma unroll
            for (int j = 0; j < QK8_1 / 4; ++j) {
                ((int *) b->qs)[j] = 0;
            }
            b->ds = make_half2(0.0f, 0.0f);
        }
    }
}

// [TAG_CHONK_MEGAFUSE] NemoChonk HC_WRITE (3 streams): streams = mix @ streams + w * update
// Replaces 3 launches (mul_mat(mix,streams) + mul_mat(w,u) + add) with 1 launch (eliminates 144 launches/round).
static __global__ void hc_write_3stream_f32(
        const float * __restrict__ mix,        // [3, 3] column-major
        const float *              streams_in, // [3, N]
        const float * __restrict__ w,          // [3]
        const float * __restrict__ update,     // [N]
        float       *              dst,        // [3, N] (may alias streams_in)
        const int64_t N,
        const int64_t sm1) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= N) {
        return;
    }
    const float s0 = streams_in[3 * d + 0];
    const float s1 = streams_in[3 * d + 1];
    const float s2 = streams_in[3 * d + 2];
    const float u  = update[d];

    const float o0 = mix[0*sm1 + 0]*s0 + mix[0*sm1 + 1]*s1 + mix[0*sm1 + 2]*s2 + w[0]*u;
    const float o1 = mix[1*sm1 + 0]*s0 + mix[1*sm1 + 1]*s1 + mix[1*sm1 + 2]*s2 + w[1]*u;
    const float o2 = mix[2*sm1 + 0]*s0 + mix[2*sm1 + 1]*s1 + mix[2*sm1 + 2]*s2 + w[2]*u;

    dst[3 * d + 0] = o0;
    dst[3 * d + 1] = o1;
    dst[3 * d + 2] = o2;
}

// [TAG_CHONK_MEGAFUSE] GDP3 output: (silu(wg) * gdn_out) -> per-head RMSNorm(v=64) -> mul(ssm_norm) [-> Q8_1]
// Fixes ggml_reshape_2d fusion breaker in nemochonk.cpp:483-484 (eliminates 96 launches/round + 6x HBM round-trips).
template <bool do_convert>
static __global__ void silu_mul_ssm_norm_v64_f32(
        const float * __restrict__ wg,         // [v*H, n_tokens]
        const float * __restrict__ gdn_out,    // [v*H, n_tokens]
        const float * __restrict__ ssm_norm_w, // [v*H]
        float       * __restrict__ dst,        // [v*H, n_tokens]
        const int n_head,
        const int n_tokens,
        const float eps,
        const hc_norm_convert_dst convert) {
    // 1 warp per head (v = 64 -> 2 elements per lane = 2 block_q8_1 blocks per head, zero shared memory!)
    const int lane   = threadIdx.x; // 0..31
    const int h      = blockIdx.y * blockDim.y + threadIdx.y;
    const int tok    = blockIdx.x;
    if (tok >= n_tokens || h >= n_head) {
        return;
    }
    const int row_elems = n_head * 64;
    const int base      = tok * row_elems + h * 64;

    const float g0 = wg[base + lane];
    const float g1 = wg[base + 32 + lane];
    const float x0 = gdn_out[base + lane]      * (g0 / (1.0f + expf(-g0)));
    const float x1 = gdn_out[base + 32 + lane] * (g1 / (1.0f + expf(-g1)));

    const float sq = warp_reduce_sum<32>(x0 * x0 + x1 * x1);
    const float scale = rsqrtf(sq / 64.0f + eps);

    const float r0 = (scale * x0) * ssm_norm_w[h * 64 + lane];
    const float r1 = (scale * x1) * ssm_norm_w[h * 64 + 32 + lane];
    dst[base + lane]      = r0;
    dst[base + 32 + lane] = r1;

    if constexpr (do_convert) {
        block_q8_1 * q8h = convert.data + (int64_t) tok * convert.stride_row + h * 2;
        // Block 0 (elements 0..31)
        const float amax0 = warp_reduce_max<32>(fabsf(r0));
        const float d0    = amax0 / 127.0f;
        const int8_t q0   = amax0 == 0.0f ? 0 : (int8_t) roundf(r0 / d0);
        const int sum0    = warp_reduce_sum<32>((int) q0);
        q8h[0].qs[lane]   = q0;
        if (lane == 0) {
            q8h[0].ds = make_half2(d0, d0 * sum0);
        }
        // Block 1 (elements 32..63)
        const float amax1 = warp_reduce_max<32>(fabsf(r1));
        const float d1    = amax1 / 127.0f;
        const int8_t q1   = amax1 == 0.0f ? 0 : (int8_t) roundf(r1 / d1);
        const int sum1    = warp_reduce_sum<32>((int) q1);
        q8h[1].qs[lane]   = q1;
        if (lane == 0) {
            q8h[1].ds = make_half2(d1, d1 * sum1);
        }
    }
}

void ggml_cuda_op_hc_read_rms_norm_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weights,
        const ggml_tensor * streams,
        const ggml_tensor * norm_w,
        ggml_tensor * dst,
        float eps) {
    GGML_ASSERT(weights->type == GGML_TYPE_F32 && streams->type == GGML_TYPE_F32 && norm_w->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->ne[0] == 3 && streams->ne[0] == 3);
    const int ncols    = (int) dst->ne[0];
    const int n_tokens = (int) (dst->ne[1] * dst->ne[2] * dst->ne[3]);
    GGML_ASSERT(ncols == 3072 && ncols % QK8_1 == 0);

    ggml_tensor * scratch = ggml_cuda_convert_scratch(dst);
    hc_norm_convert_dst convert = {};
    bool do_conv = false;
    if (scratch != nullptr && ctx.curr_stream_no == 0) {
        convert.data       = (block_q8_1 *) scratch->data;
        convert.stride_row = GGML_PAD(ncols, MATRIX_ROW_PADDING) / QK8_1;
        do_conv = (int64_t) n_tokens * convert.stride_row * (int64_t) sizeof(block_q8_1) <= (int64_t) ggml_nbytes(scratch);
    }

    chonk_timing::scope timer(chonk_timing::hc, ctx.stream());
    const dim3 grid(n_tokens, 1, 1);
    const dim3 block(1024, 1, 1);
    const size_t shmem = 32 * sizeof(float);
    if (do_conv) {
        hc_read_rms_norm_mul_f32<1024, 3, true><<<grid, block, shmem, ctx.stream()>>>(
            (const float *) weights->data, (const float *) streams->data, (const float *) norm_w->data,
            (float *) dst->data, ncols, eps, convert);
        ctx.convert_scratch_set(scratch, n_tokens, GGML_TYPE_Q8_1);
    } else {
        hc_read_rms_norm_mul_f32<1024, 3, false><<<grid, block, shmem, ctx.stream()>>>(
            (const float *) weights->data, (const float *) streams->data, (const float *) norm_w->data,
            (float *) dst->data, ncols, eps, convert);
    }
}

void ggml_cuda_op_hc_write_f32(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mix,
        const ggml_tensor * streams_in,
        const ggml_tensor * w,
        const ggml_tensor * update,
        ggml_tensor * dst) {
    GGML_ASSERT(mix->type == GGML_TYPE_F32 && streams_in->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && update->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    const int64_t N = streams_in->ne[1];
    const int64_t sm1 = (int64_t) (mix->nb[1] / sizeof(float));
    const int threads = 256;
    const dim3 grid((N + threads - 1) / threads, 1, 1);
    chonk_timing::scope timer(chonk_timing::hc, ctx.stream());
    hc_write_3stream_f32<<<grid, threads, 0, ctx.stream()>>>(
        (const float *) mix->data, (const float *) streams_in->data,
        (const float *) w->data, (const float *) update->data,
        (float *) dst->data, N, sm1);
}

void ggml_cuda_op_silu_mul_ssm_norm_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * wg,
        const ggml_tensor * gdn_out,
        const ggml_tensor * ssm_norm_w,
        ggml_tensor * dst,
        float eps,
        int64_t head_dim,
        int64_t n_head) {
    GGML_ASSERT(head_dim == 64 && wg->type == GGML_TYPE_F32 && gdn_out->type == GGML_TYPE_F32 && ssm_norm_w->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    const int n_tokens = (int) (dst->ne[1] * dst->ne[2] * dst->ne[3]);
    const int ncols    = (int) (head_dim * n_head);
    GGML_ASSERT(ncols == dst->ne[0] && ncols % MATRIX_ROW_PADDING == 0);

    ggml_tensor * scratch = ggml_cuda_convert_scratch(dst);
    hc_norm_convert_dst convert = {};
    bool do_conv = false;
    if (scratch != nullptr && ctx.curr_stream_no == 0) {
        convert.data       = (block_q8_1 *) scratch->data;
        convert.stride_row = GGML_PAD(ncols, MATRIX_ROW_PADDING) / QK8_1;
        do_conv = (int64_t) n_tokens * convert.stride_row * (int64_t) sizeof(block_q8_1) <= (int64_t) ggml_nbytes(scratch);
    }

    const int warps = 4;
    const dim3 block(32, warps, 1);
    const dim3 grid(n_tokens, (int) ((n_head + warps - 1) / warps), 1);
    if (do_conv) {
        silu_mul_ssm_norm_v64_f32<true><<<grid, block, 0, ctx.stream()>>>(
            (const float *) wg->data, (const float *) gdn_out->data, (const float *) ssm_norm_w->data,
            (float *) dst->data, (int) n_head, n_tokens, eps, convert);
        ctx.convert_scratch_set(scratch, n_tokens, GGML_TYPE_Q8_1);
    } else {
        silu_mul_ssm_norm_v64_f32<false><<<grid, block, 0, ctx.stream()>>>(
            (const float *) wg->data, (const float *) gdn_out->data, (const float *) ssm_norm_w->data,
            (float *) dst->data, (int) n_head, n_tokens, eps, convert);
    }
}
