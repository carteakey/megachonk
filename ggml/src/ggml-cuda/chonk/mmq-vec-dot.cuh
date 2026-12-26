#pragma once

// A streaming schedule for the IQ2_S tiles on Blackwell. The upstream template gets another name, and the one that
// mmq.cuh uses is defined here. Included at the end of ../mmq-config.cuh, which is before any use of ../mmq-vec-dot.cuh.

#if __CUDA_ARCH__ == 1200 && (defined(GGML_CUDA_GENERIC_SM120) || defined(BLACKWELL_MMA_AVAILABLE))

#define ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma_upstream
#include "../mmq-vec-dot.cuh"
#undef ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    // Stream a single 32-weight K slice through the registers, in the original sum order.
    if constexpr (type == GGML_TYPE_IQ2_S && (fallback ? J == 128 : J >= 64)) {
        typedef tile<16, 4, int> tile_A;
        typedef tile<16, 8, int> tile_A_8;
        typedef tile< 8, 4, int> tile_B;
        typedef tile<16, 8, int> tile_C;

        constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);
        constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
        constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.
        static_assert(ntx == 1 && tile_C::ne == 4 && QI8_1 == 8);

        const int   * x_qs = (const int   *) x;
        const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
        const int   * y_qs = (const int   *) y + 4;
        const float * y_df = (const float *) y;

        const int i0 = threadIdx.y*tile_A::I;

#pragma unroll 1
        for (int k = 0; k < MMQ_TILE_NE_K; k += 8) {
            tile_A_8 a;
            load_ldmatrix(a, x_qs + i0*sram_stride + k00 + k, sram_stride);
            const tile_A * parts = (const tile_A *) &a;
#pragma unroll
            for (int j = 0; j < J; j += tile_C::J) {
                tile_B b[2];
                tile_C c[2];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    load_generic(b[p], y_qs + j*MMQ_TILE_Y_K + k + p*tile_B::J, MMQ_TILE_Y_K);
                    mma(c[p], parts[p], b[p]);
                }
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int row = i0 + tile_C::get_i(2*(l/2));
                    const int col = j + tile_C::get_j(l%2);
                    const float * d = x_df + row*sram_stride + (k00+k)/4;
                    sum[j/tile_C::J*tile_C::ne + l] += y_df[col*MMQ_TILE_Y_K + k/8]*
                        (c[0].x[l]*d[0] + c[1].x[l]*d[1]);
                }
            }
        }
    } else {
        ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma_upstream<type, J, fallback, prec_src1>(x, y, sum, k00);
    }
}

#endif
