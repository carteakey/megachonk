#pragma once

#include "../common-context.cuh"

void ggml_cuda_chonk_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [TAG_CHONK_MEGAFUSE] Single-pass online-softmax argmax + p_top1 (8 B D2H for GPU-gated MTP!)
void ggml_cuda_argmax_prob(ggml_backend_cuda_context & ctx, const ggml_tensor * logits, int32_t * dst_id, float * dst_prob);

// [TAG_CHONK_MEGAFUSE] Lossless exact 2-stage Q8_0 5-bit/3-bit bit-plane LM head + greedy argmax.
// Splits 816 MiB Q8_0 output.weight into d(48) + hi5(480) + lo3(288) + err_norm(1 MiB) = 817 MiB.
// Guaranteed bit-exact greedy argmax via Cauchy-Schwarz upper bound; saves 170-285 MiB/round HBM read!
bool ggml_cuda_q8_bitplane_lmhead_argmax(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight_q8,
        const ggml_tensor * x_f32,
        ggml_tensor * dst_argmax);
