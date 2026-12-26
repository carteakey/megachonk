#pragma once

#include "../common-context.cuh"
#include "ggml-backend-impl.h"

#include <cstdlib>

// Opt-in feature flag for Hy4.1-flash (hy_v4_flash) capture-safe CUDA op fusions.
// Default 0 (OFF) until Canary parity verification; set CHONK_HY4_FUSED_OPS=1 to enable.
// Parsed once before graph capture (zero per-replay host overhead).
static inline bool chonk_hy4_fused_ops_enabled() {
    static const bool enabled = []() {
        const char * val = std::getenv("CHONK_HY4_FUSED_OPS");
        return val != nullptr && val[0] != '\0' && std::atoi(val) != 0;
    }();
    return enabled;
}

// Try to fuse a Hy4.1-flash subgraph starting at node i on cuda_ctx->stream().
// Returns nodes_to_skip (> 0) on match, or 0 to fall through to generic fusion / unfused compute.
// Strictly CUDA-Graph capture safe: zero dynamic allocations, zero host syncs.
int chonk_hy4_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// Register ggml-alloc input lifetime dependencies for fusible Hy4.1-flash subgraphs
// (called from ggml_backend_cuda_graph_optimize when chonk_hy4_fused_ops_enabled()).
void chonk_hy4_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
