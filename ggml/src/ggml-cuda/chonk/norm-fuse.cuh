#pragma once

#include "../common-context.cuh"

// [TAG_CHONK_MEGAFUSE] NemoChonk hyper-connection & GDP3 ssm_norm megafusions
void ggml_cuda_op_hc_read_rms_norm_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weights,
        const ggml_tensor * streams,
        const ggml_tensor * norm_w,
        ggml_tensor * dst,
        float eps);

void ggml_cuda_op_hc_write_f32(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mix,
        const ggml_tensor * streams_in,
        const ggml_tensor * w,
        const ggml_tensor * update,
        ggml_tensor * dst);

void ggml_cuda_op_silu_mul_ssm_norm_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * wg,
        const ggml_tensor * gdn_out,
        const ggml_tensor * ssm_norm_w,
        ggml_tensor * dst,
        float eps,
        int64_t head_dim,
        int64_t n_head);
