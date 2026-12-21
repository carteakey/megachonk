// Fused DFlash-2 Dynamic Depthwise-Grouped Conv ("chonk_dflash2_conv")
// Replaces 14 ggml ops per call x 20 calls/draft = 280 CUDA launches with 20 single-launch kernels (-260 launches/draft!)
// Preserves exact F32 math: dst[c, pos, b] = sum_{tap=0}^{n_taps-1} (dynamic[c/G, tap, side, tok] + base[c, tap, side]) * hidden[c, pos-tap, b]
// Zero shared memory, zero syncs, 100% CUDA Graph compatible.
#pragma once

#include "common-context.cuh"
#include "ggml.h"

#include <algorithm>
#include <cstdint>

namespace chonk_dflash2_conv {

template <int N_TAPS_STATIC>
__launch_bounds__(256, 2)
static __global__ void chonk_dflash2_conv_kernel(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base,
        float       * __restrict__ dst,
        int32_t hidden_size,
        int32_t block_size,
        int32_t n_tokens,
        int32_t kernel_size,
        int32_t group_size,
        int32_t n_groups,
        int32_t side,
        int32_t n_taps_dyn) {
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) hidden_size * (int64_t) n_tokens;
    if (idx >= total) {
        return;
    }
    const int32_t tok = (int32_t) (idx / hidden_size);
    const int32_t c   = (int32_t) (idx - (int64_t) tok * hidden_size);
    const int32_t pos = tok % block_size;
    const int32_t g   = c / group_size;

    const int64_t dyn_tok_stride = (int64_t) 2 * (int64_t) kernel_size * (int64_t) n_groups;
    const int64_t dyn_side_off   = (int64_t) side * (int64_t) kernel_size * (int64_t) n_groups;
    const float * dyn_base       = dynamic + (int64_t) tok * dyn_tok_stride + dyn_side_off + g;
    const float * base_side      = base + (int64_t) side * (int64_t) kernel_size * (int64_t) hidden_size + c;

    float acc = 0.0f;
    if constexpr (N_TAPS_STATIC > 0) {
#pragma unroll
        for (int tap = 0; tap < N_TAPS_STATIC; ++tap) {
            const float w = dyn_base[(int64_t) tap * n_groups] + base_side[(int64_t) tap * hidden_size];
            const float h = (pos >= tap) ? hidden[(int64_t) (tok - tap) * hidden_size + c] : 0.0f;
            acc = (tap == 0) ? (w * h) : (acc + w * h);
        }
    } else {
        for (int tap = 0; tap < n_taps_dyn; ++tap) {
            const float w = dyn_base[(int64_t) tap * n_groups] + base_side[(int64_t) tap * hidden_size];
            const float h = (pos >= tap) ? hidden[(int64_t) (tok - tap) * hidden_size + c] : 0.0f;
            acc = (tap == 0) ? (w * h) : (acc + w * h);
        }
    }
    dst[idx] = acc;
}

static bool supported(const ggml_tensor * op) {
    if (!op || !op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    return op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 &&
           op->src[1]->type == GGML_TYPE_F32 &&
           op->src[2]->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op) &&
           ggml_is_contiguous(op->src[0]) &&
           ggml_is_contiguous(op->src[1]) &&
           ggml_is_contiguous(op->src[2]);
}

static void forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * hidden  = dst->src[0];
    const ggml_tensor * dynamic = dst->src[1];
    const ggml_tensor * base    = dst->src[2];

    const int32_t hidden_size = (int32_t) dst->ne[0];
    const int32_t n_tokens    = (int32_t) dst->ne[1];
    const int32_t block_size  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t kernel_size = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int32_t group_size  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 2);
    const int32_t side        = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 3);
    const int32_t n_groups    = hidden_size / group_size;
    const int32_t n_taps      = std::min(kernel_size, block_size);

    const int64_t total  = (int64_t) hidden_size * (int64_t) n_tokens;
    const int threads    = 256;
    const int blocks     = (int) ((total + threads - 1) / threads);

    if (n_taps == 2) {
        chonk_dflash2_conv_kernel<2><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) hidden->data, (const float *) dynamic->data, (const float *) base->data, (float *) dst->data,
            hidden_size, block_size, n_tokens, kernel_size, group_size, n_groups, side, 2);
    } else if (n_taps == 1) {
        chonk_dflash2_conv_kernel<1><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) hidden->data, (const float *) dynamic->data, (const float *) base->data, (float *) dst->data,
            hidden_size, block_size, n_tokens, kernel_size, group_size, n_groups, side, 1);
    } else {
        chonk_dflash2_conv_kernel<0><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) hidden->data, (const float *) dynamic->data, (const float *) base->data, (float *) dst->data,
            hidden_size, block_size, n_tokens, kernel_size, group_size, n_groups, side, n_taps);
    }
}

} // namespace chonk_dflash2_conv
