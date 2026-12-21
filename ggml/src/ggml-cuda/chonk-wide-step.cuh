#pragma once

#include "common-context.cuh"

// [TAG_CHONK_WIDE_STEP] Fused NemoChonk WideResidual step:
//   HC_WRITE (mix @ streams + w * update) + 1 or 2 HC_READ RMSNorms
// in one launch. Guarded by CHONK_FUSED_WIDE_STEP=1 (or CHONK_TURBO=1).
// Row-invariant across T=1..8 and -np 8/-np 32 (one independent block per token).

bool ggml_cuda_fused_wide_step_enabled();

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
        float               eps1);
