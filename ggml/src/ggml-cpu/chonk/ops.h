#pragma once

// The CPU ops of chonk, next to the ones in ../ops.h

#include "ggml.h"
#include "ggml-chonk.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

void ggml_compute_forward_gated_delta_product(const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
