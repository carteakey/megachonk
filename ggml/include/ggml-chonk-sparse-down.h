#pragma once
#include "ggml-backend.h"

// Reserved final op word on MUL_MAT_ID and plain cache fills only.
#define CHONK_SPARSE_DOWN_TAG 0x53444e31
#ifdef __cplusplus
extern "C" {
#endif
GGML_BACKEND_API void ggml_cuda_sparse_down_flip(ggml_backend_t backend, struct ggml_tensor * bank, bool reverse);
#ifdef __cplusplus
}
#endif
