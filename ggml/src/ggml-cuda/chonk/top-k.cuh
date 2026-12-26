#pragma once

#include "../common-context.cuh"

// The top-k kernels of chonk. Returns false when none of them takes the shape, then use ggml_cuda_op_top_k.
bool ggml_cuda_chonk_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
