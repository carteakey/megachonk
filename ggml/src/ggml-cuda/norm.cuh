#include "common-context.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample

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

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
