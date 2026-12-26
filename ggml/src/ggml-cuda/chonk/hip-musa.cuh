#pragma once

// The HIP and MUSA backends compile ../../ggml-cuda/*.cu only, so internal-ops.cu gives them the sources of this
// folder. The sources that are left out here are for CUDA alone.
#include "argmax.cu"
#include "chonk-grouped.cu"
#include "chonk-shortcut-overlap.cu"
#include "chonk-wide-step.cu"
#include "conv-fuse.cu"
#include "gated-delta-net-mma.cu"
#include "gdp.cu"
#include "norm-fuse.cu"
#include "top-k.cu"
