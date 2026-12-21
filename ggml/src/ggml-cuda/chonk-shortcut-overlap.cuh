#pragma once

#include "common-context.cuh"

// Dual-stream ShortcutMoE overlap: GDP/DSA mixer + shared expert on aux_stream
// beside routed MoE + PCIe copies. Guarded by CHONK_SHORTCUT_OVERLAP=1
// (or CHONK_TURBO=1). Uses cudaEventRecord / cudaStreamWaitEvent via the
// existing concurrent-event fork/join path. Zero cross-stream races.

bool ggml_cuda_shortcut_overlap_enabled();

void ggml_cuda_setup_shortcut_overlap(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph);
