#pragma once

#include <cstddef>
#include <cstdint>

// Opt-in A03 multi-token FP32 AVX-512/AVX2 MXFP4 cold-miss kernels (CHONK_A03_AVX512_COLD=1, default OFF).
// Compiled in its own AVX-512 translation unit with runtime CPUID gating so non-AVX-512 CPUs stay safe.
bool chonk_a03_avx512_available();

void chonk_a03_cold_up_chunk(
    const uint8_t * w_exp, size_t nb1,
    int32_t row0, int32_t row1, int32_t n_in, float clamp,
    int32_t m, const float * const * x_ptrs, float * const * h_ptrs);

void chonk_a03_cold_dn_chunk(
    const uint8_t * w_exp, size_t nb1,
    int32_t row0, int32_t row1, int32_t n_ff,
    int32_t m, const float * const * h_ptrs, float * const * out_ptrs);

// n is a multiple of 32. Input and output use the GGML block layouts.
void chonk_q8_1_quantize_row(const float * x, void * dst, int64_t n);
float chonk_mxfp4_q8_1_dot(const void * weights, const void * input, int64_t n);
