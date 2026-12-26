#pragma once

#include "../common-context.cuh"
#include "../convert.cuh"

#include <cstdlib>
#include <cstring>

namespace chonk {

static constexpr int MM_SMALL_K_MAX_K = 8;
static constexpr int MM_SMALL_K_MAX_M = 16;

static inline bool mm_small_k_enabled() {
    static const bool on = []() {
        const char * env = std::getenv("CHONK_MM_SMALL_K");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    return on;
}

template <typename T>
static __device__ __forceinline__ float mm_small_k_load_f32(const T * ptr) {
    return ggml_cuda_cast<float>(*ptr);
}

template <>
__device__ __forceinline__ float mm_small_k_load_f32<float>(const float * ptr) {
    return __ldg(ptr);
}

template <>
__device__ __forceinline__ float mm_small_k_load_f32<half>(const half * ptr) {
    return __half2float(*ptr);
}

// Fast register-resident specialization for NemoChonk HC shapes: (K=3,M=1), (K=3,M=3), (K=1,M=3).
template <typename src0_t, typename src1_t, typename dst_t, int K_S, int M_S>
static __global__ void k_mul_mat_small_k_fixed(
        const src0_t * __restrict__ src0,
        const src1_t * __restrict__ src1,
        dst_t        * __restrict__ dst,
        const int64_t N,
        const int64_t s01,
        const int64_t s11,
        const int64_t ldc) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) {
        return;
    }

    float x[K_S];
    const src1_t * x_col = src1 + col * s11;
#pragma unroll
    for (int k = 0; k < K_S; ++k) {
        x[k] = mm_small_k_load_f32(x_col + k);
    }

    dst_t * y_col = dst + col * ldc;
#pragma unroll
    for (int m = 0; m < M_S; ++m) {
        const src0_t * w_row = src0 + (int64_t) m * s01;
        float acc = mm_small_k_load_f32(w_row + 0) * x[0];
#pragma unroll
        for (int k = 1; k < K_S; ++k) {
            acc = fmaf(mm_small_k_load_f32(w_row + k), x[k], acc);
        }
        y_col[m] = ggml_cuda_cast<dst_t>(acc);
    }
}

// General path for any 1 <= K <= 8, 1 <= M <= 16.
template <typename src0_t, typename src1_t, typename dst_t>
static __global__ void k_mul_mat_small_k_gen(
        const src0_t * __restrict__ src0,
        const src1_t * __restrict__ src1,
        dst_t        * __restrict__ dst,
        const int K,
        const int M,
        const int64_t N,
        const int64_t s01,
        const int64_t s11,
        const int64_t ldc) {
    __shared__ float s_w[MM_SMALL_K_MAX_M * MM_SMALL_K_MAX_K];
    const int mk = M * K;
    for (int idx = threadIdx.x; idx < mk; idx += blockDim.x) {
        const int m = idx / K;
        const int k = idx - m * K;
        s_w[idx] = mm_small_k_load_f32(src0 + (int64_t) m * s01 + k);
    }
    __syncthreads();

    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) {
        return;
    }

    float x[MM_SMALL_K_MAX_K];
    const src1_t * x_col = src1 + col * s11;
    for (int k = 0; k < K; ++k) {
        x[k] = mm_small_k_load_f32(x_col + k);
    }

    dst_t * y_col = dst + col * ldc;
    for (int m = 0; m < M; ++m) {
        const float * w_row = s_w + m * K;
        float acc = w_row[0] * x[0];
        for (int k = 1; k < K; ++k) {
            acc = fmaf(w_row[k], x[k], acc);
        }
        y_col[m] = ggml_cuda_cast<dst_t>(acc);
    }
}

template <typename src0_t, typename src1_t, typename dst_t>
static inline void launch_mm_small_k_typed(
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, cudaStream_t stream) {
    const int     K   = (int) src0->ne[0];
    const int     M   = (int) src0->ne[1];
    const int64_t N   = src1->ne[1];
    const int64_t s01 = (int64_t) (src0->nb[1] / src0->nb[0]);
    const int64_t s11 = (int64_t) (src1->nb[1] / src1->nb[0]);
    const int64_t ldc = (int64_t) (dst->nb[1]  / dst->nb[0]);

    constexpr int BLOCK = 256;
    const dim3 grid((unsigned int) ((N + BLOCK - 1) / BLOCK), 1, 1);
    const dim3 block(BLOCK, 1, 1);

    const auto * a = (const src0_t *) src0->data;
    const auto * b = (const src1_t *) src1->data;
    auto       * c = (      dst_t  *) dst->data;

    if (K == 3 && M == 1) {
        k_mul_mat_small_k_fixed<src0_t, src1_t, dst_t, 3, 1><<<grid, block, 0, stream>>>(a, b, c, N, s01, s11, ldc);
    } else if (K == 3 && M == 3) {
        k_mul_mat_small_k_fixed<src0_t, src1_t, dst_t, 3, 3><<<grid, block, 0, stream>>>(a, b, c, N, s01, s11, ldc);
    } else if (K == 1 && M == 3) {
        k_mul_mat_small_k_fixed<src0_t, src1_t, dst_t, 1, 3><<<grid, block, 0, stream>>>(a, b, c, N, s01, s11, ldc);
    } else {
        k_mul_mat_small_k_gen<src0_t, src1_t, dst_t><<<grid, block, 0, stream>>>(a, b, c, K, M, N, s01, s11, ldc);
    }
    CUDA_CHECK(cudaGetLastError());
}

static inline bool should_use_mm_small_k(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!mm_small_k_enabled()) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] < 1 || src0->ne[0] > MM_SMALL_K_MAX_K ||
        src0->ne[1] < 1 || src0->ne[1] > MM_SMALL_K_MAX_M ||
        src1->ne[1] < 1 || src1->ne[0] != src0->ne[0] ||
        dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1]) {
        return false;
    }
    if ((src1->ne[1] + 255) / 256 > 2147483647LL) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) || (src0->nb[1] % src0->nb[0]) != 0 ||
        src1->nb[0] != ggml_type_size(src1->type) || (src1->nb[1] % src1->nb[0]) != 0 ||
        dst->nb[0]  != ggml_type_size(dst->type)  || (dst->nb[1]  % dst->nb[0])  != 0) {
        return false;
    }
    return true;
}

static inline bool try_mul_mat_small_k(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!should_use_mm_small_k(src0, src1, dst)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        launch_mm_small_k_typed<float, float, float>(src0, src1, dst, stream);
        return true;
    }
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        if (src0->type == GGML_TYPE_F16) {
            launch_mm_small_k_typed<half, float, float>(src0, src1, dst, stream);
            return true;
        }
        if (src0->type == GGML_TYPE_BF16) {
            launch_mm_small_k_typed<nv_bfloat16, float, float>(src0, src1, dst, stream);
            return true;
        }
    }
    if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
        launch_mm_small_k_typed<nv_bfloat16, nv_bfloat16, nv_bfloat16>(src0, src1, dst, stream);
        return true;
    }
    if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        launch_mm_small_k_typed<nv_bfloat16, nv_bfloat16, float>(src0, src1, dst, stream);
        return true;
    }
    return false;
}

} // namespace chonk
