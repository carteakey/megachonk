#pragma once

#include "../gated-delta-net-mma.cuh"

// strides in elements; v keeps the update stride sv2 and the token stride sv3 separate
struct ggml_cuda_gdp_layout {
    int64_t sq1, sq2, sq3;
    int64_t sk1, sk2, sk3;
    int64_t sv1, sv2, sv3;
    int64_t sg1, sg2, sg3;
    int64_t sb1, sb2, sb3;
    int64_t ss1, ss2, ss3;
    int     H;
    int     S_v;
    int     n_tokens;
    int     n_slots;
    float   scale;
};

bool ggml_cuda_gdp_v3_enabled();
bool ggml_cuda_gdp_v4_enabled();
bool ggml_cuda_gdp_mma_launch(int device, ggml_tensor * dst, const ggml_cuda_gdp_layout & layout, cudaStream_t stream,
                              struct ggml_cuda_pool * pool, bool sweep = false);
