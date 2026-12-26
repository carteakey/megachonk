#define CHONK_ESE_GROUPED_MMVQ_KERNELS
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "chonk/ese-grouped-mmvq.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static __device__ __forceinline__ float vec_dot_mxfp4_fast(
        const void * x, const block_q8_1 * y, const int & k, const int & i) {
    return mxfp4_dot(x, y, k, i, true);
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    static const int override_max = []() {
        const char * env = std::getenv("LLAMA_MMVQ_MMID_MAX_BATCH");
        if (env == nullptr || *env == '\0') {
            return -1;
        }
        char * end = nullptr;
        const long val = std::strtol(env, &end, 10);
        if (end != env && *end == '\0' && val >= 0 && val <= MMVQ_MAX_BATCH_SIZE) {
            return (int) val;
        }
        return -1;
    }();
    // Clamp diagnostic override to the arch/type cap so __launch_bounds__ is never exceeded.
    auto apply_override = [&](int arch_max) {
        return override_max >= 0 ? std::min(override_max, arch_max) : arch_max;
    };

    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return apply_override(MMVQ_MAX_BATCH_SIZE);
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return apply_override(get_mmvq_mmid_max_batch_turing_plus(type));
        }
        return apply_override(get_mmvq_mmid_max_batch_pascal_older(type));
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, ggml_type type_shared = type, bool fast_mx = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = fast_mx ? vec_dot_mxfp4_fast : get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                const int64_t i_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    if constexpr (has_fusion && ncols_dst == 1 && type_shared != type) {
        if (shared_expert) {
            constexpr int qk_sh  = ggml_cuda_type_traits<type_shared>::qk;
            constexpr int qi_sh  = ggml_cuda_type_traits<type_shared>::qi;
            constexpr int vdr_sh = get_vdr_mmvq(type_shared);
            constexpr vec_dot_q_cuda_t vec_dot_q_sh = get_vec_dot_q_cuda(type_shared);
            const int blocks_per_row_sh = ncols_x / qk_sh;
            constexpr int blocks_per_iter_sh = vdr_sh * nwarps * warp_size / qi_sh;
            const uint32_t stride_row_sh = fusion.shared_stride_row_x;
            const int kbx_offset_sh = row0 * stride_row_sh;

            for (int kbx = tid / (qi_sh / vdr_sh); kbx < blocks_per_row_sh; kbx += blocks_per_iter_sh) {
                const int kby = kbx * (qk_sh / QK8_1);
                const int kqs = vdr_sh * (tid % (qi_sh / vdr_sh));
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst) {
                        tmp[0][i] += vec_dot_q_sh(
                            vx, &y[kby], kbx_offset_sh + i * stride_row_sh + kbx, kqs);
                        if (use_gate) {
                            tmp_gate[0][i] += vec_dot_q_sh(
                                vgate, &y[kby], kbx_offset_sh + i * stride_row_sh + kbx, kqs);
                        }
                    }
                }
            }
        } else {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[0][i] += vec_dot_q_cuda(
                        vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if (use_gate) {
                        tmp_gate[0][i] += vec_dot_q_cuda(
                            vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    } else {
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }

                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                    float result = tmp[j][i];
                    if constexpr (has_fusion) {
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            result *= x_scales;
                        }
                        result += x_biases[j];
                        if (use_gate) {
                            float gate_value = tmp_gate[j][i];
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                gate_value *= gate_scales;
                            }
                            gate_value += gate_biases[j];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Keep the lane mapping and arithmetic of vec_dot_mxfp4_q8_1. Unpack once
// outside the token loop, including for the optional fused gate.
template<int nt>
static __device__ __forceinline__ void mxfp4_accumulate(bool fast,
        const block_mxfp4 & x, const block_q8_1 * y, int k, int iqs,
        const int (&slot)[nt], const uint32_t (&offset)[nt], float (&sum)[nt]) {
    constexpr int vdr = VDR_MXFP4_Q8_1_MMVQ;
    int2 v[vdr];
#pragma unroll
    for (int l = 0; l < vdr; ++l) {
        const int q = get_int_b1(x.qs, iqs + l);
        v[l] = fast ? mxfp4_unpack<true>(q) : mxfp4_unpack<false>(q);
    }
    const float scale = ggml_cuda_e8m0_to_fp32(x.e) * 0.5f;
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        if (slot[t] >= 0) {
            const block_q8_1 & b = y[offset[t] + k];
            const int * q8 = (const int *) b.qs + iqs;
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < vdr; ++l) {
                sumi = ggml_cuda_dp4a(v[l].x, q8[l], sumi);
                sumi = ggml_cuda_dp4a(v[l].y, q8[l + 4], sumi);
            }
            sum[t] += (scale * __low2float(b.ds)) * (fast ? mxfp4_dot_float<true>(sumi) : float(sumi));
        }
    }
}

// One warp per (row, routing slot, token). The first token selecting an
// expert owns its first occurrence in every token, even if the rank changes.
// Additional occurrences within a token compute their own outputs.
template<int nt, bool gated, typename dst_t, bool fast_mx>
static __global__ void mul_mat_vec_q_mxfp4_reuse(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device f,
        dst_t * dst, uint32_t ncols_x, uint3 nchannels_y, uint32_t nrows_x,
        uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint32_t nchannels_dst, uint32_t ids_stride) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= nrows_x) {
        return;
    }
    ggml_cuda_pdl_sync();
    const bool shared = blockIdx.y == nchannels_dst;
    const int channel = shared ? 0 : blockIdx.y;
    const int token = blockIdx.z;
    if (shared) {
        vx = f.shared_up;
        dst = (dst_t *) f.shared_dst;
        stride_col_dst = f.shared_stride_col_dst;
    }
    const int id = shared ? 0 : ids[token * ids_stride + channel];
    if (id < 0) {
        if (threadIdx.x == 0) {
            dst[channel * stride_channel_dst + token * stride_col_dst + row] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }

    int slot[nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const bool match = !shared && threadIdx.x < nchannels_dst && ids[t * ids_stride + threadIdx.x] == id;
        slot[t] = shared ? 0 : __ffs(__ballot_sync(0xffffffffu, match)) - 1;
    }
    // Avoid indexing a register array with a runtime index.
    bool duplicate = false;
    bool owned = false;
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        duplicate |= t == token && channel != slot[t];
        owned |= t < token && slot[t] >= 0;
    }
    if (owned && !duplicate) {
        return;
    }
    uint32_t offset[nt] = {};
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        if (duplicate) {
            slot[t] = t == token ? channel : -1;
        }
        if (slot[t] >= 0) {
            offset[t] = fastmodulo(slot[t], nchannels_y) * stride_channel_y + t * stride_col_y;
        }
    }

    static_assert(QK_MXFP4 == QK8_1, "one activation block per weight block");
    constexpr int lanes = QI_MXFP4 / VDR_MXFP4_Q8_1_MMVQ;
    const int iqs = VDR_MXFP4_Q8_1_MMVQ * (threadIdx.x % lanes);
    const uint32_t base = id * stride_channel_x + row * stride_row_x;
    const block_q8_1 * y = (const block_q8_1 *) vy;
    float up[nt] = {};
    [[maybe_unused]] float gate[nt] = {};
    for (uint32_t k = threadIdx.x / lanes; k < ncols_x / QK_MXFP4; k += 32 / lanes) {
        mxfp4_accumulate(fast_mx, ((const block_mxfp4 *) vx)[base + k], y, k, iqs, slot, offset, up);
        if constexpr (gated) {
            const void * vg = shared ? f.shared_gate : f.gate;
            mxfp4_accumulate(fast_mx, ((const block_mxfp4 *) vg)[base + k], y, k, iqs, slot, offset, gate);
        }
    }
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        if (slot[t] < 0) {
            continue;
        }
        // Match the two-row kernel's reduction and writer lane.
        float result = (row & 1) ? warp_reduce_sum<32>(up[t]) : warp_reduce_sum<32, true>(up[t]);
        [[maybe_unused]] float g = 0.0f;
        if constexpr (gated) {
            g = (row & 1) ? warp_reduce_sum<32>(gate[t]) : warp_reduce_sum<32, true>(gate[t]);
        }
        if (threadIdx.x == (row & 1)) {
            const uint32_t bias = id * stride_channel_dst + row;
            if (f.x_bias) {
                result += ((const float *) f.x_bias)[bias];
            }
            if constexpr (gated) {
                if (f.gate_bias) {
                    g += ((const float *) f.gate_bias)[bias];
                }
                switch (f.glu_op) {
                    case GGML_GLU_OP_SWIGLU:       result *= ggml_cuda_op_silu_single(g); break;
                    case GGML_GLU_OP_GEGLU:        result *= ggml_cuda_op_gelu_single(g); break;
                    case GGML_GLU_OP_SWIGLU_OAI:   result = ggml_cuda_op_swiglu_oai_single(g, result); break;
                    case GGML_GLU_OP_SWIGLU_CLAMP: result = ggml_cuda_op_swiglu_clamp_single(g, result, f.glu_limit); break;
                    default:                       result *= g; break;
                }
            }
            dst[slot[t] * stride_channel_dst + t * stride_col_dst + row] = ggml_cuda_cast<dst_t>(result);
        }
    }
}
#endif

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst, ggml_type type_shared = type, bool fast_mx = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = fast_mx ? vec_dot_mxfp4_fast : get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    if constexpr (has_fusion && type_shared != type) {
        if (shared_expert) {
            constexpr int qk_sh  = ggml_cuda_type_traits<type_shared>::qk;
            constexpr int qi_sh  = ggml_cuda_type_traits<type_shared>::qi;
            constexpr int vdr_sh = get_vdr_mmvq(type_shared);
            constexpr vec_dot_q_cuda_t vec_dot_q_sh = get_vec_dot_q_cuda(type_shared);
            const int blocks_per_row_sh = ncols_x / qk_sh;
            constexpr int blocks_per_iter_sh = vdr_sh * warp_size / qi_sh;
            const uint32_t stride_row_sh = fusion.shared_stride_row_x;
            const int kbx_offset_sh = row0 * stride_row_sh;

            for (int kbx = threadIdx.x / (qi_sh / vdr_sh); kbx < blocks_per_row_sh; kbx += blocks_per_iter_sh) {
                const int kby = kbx * (qk_sh / QK8_1);
                const int kqs = vdr_sh * (threadIdx.x % (qi_sh / vdr_sh));
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    if (c_rows_per_block == 1 || uint32_t(row0 + i) < nrows_x) {
                        tmp[i] += vec_dot_q_sh(vx, &y[kby], kbx_offset_sh + i * stride_row_sh + kbx, kqs);
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q_sh(vgate, &y[kby], kbx_offset_sh + i * stride_row_sh + kbx, kqs);
                        }
                    }
                }
            }
        } else {
            for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (threadIdx.x % (qi/vdr));
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    } else {
    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

// mm_ids_compact_entry is defined in chonk/ese-grouped-mmvq.cuh.

// Zero-atomic single-block compaction of ids[slot + tok * ids_stride] into expert-grouped entries.
// Generalizes to any n_experts <= 256 and n_pairs <= 128.
__launch_bounds__(256, 1)
static __global__ void mm_ids_compact_sm86(
        const int32_t * __restrict__ ids,
        mm_ids_compact_entry * __restrict__ entries,
        const int n_experts,
        const int ncols_dst,
        const int nchannels_dst,
        const int ids_stride) {
    __shared__ int32_t s_ids[128];
    __shared__ int32_t s_warp_totals[8];
    __shared__ int32_t s_neg_warp[4];

    const int tid = threadIdx.x;
    const int n_pairs = ncols_dst * nchannels_dst;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    bool is_neg = false;
    if (tid < n_pairs) {
        const int tok  = tid / nchannels_dst;
        const int slot = tid - tok * nchannels_dst;
        const int32_t id = ids[slot + tok * ids_stride];
        s_ids[tid] = id;
        is_neg = (id < 0);
    }
    if (warp < 4) {
        const uint32_t neg_mask = (uint32_t) ggml_cuda_ballot((int) is_neg);
        if (lane == 0) {
            s_neg_warp[warp] = __popc(neg_mask);
        }
    }
    __syncthreads();

    const int n_neg = s_neg_warp[0] + s_neg_warp[1] + s_neg_warp[2] + s_neg_warp[3];
    const int neg_chunks = (n_neg + 7) >> 3;

    int cnt = 0;
    uint8_t toks[8];
    uint8_t slots[8];

    if (tid < n_experts) {
        for (int p = 0; p < n_pairs; ++p) {
            if (s_ids[p] == tid) {
                if (cnt < 8) {
                    const int tok = p / nchannels_dst;
                    toks[cnt]  = (uint8_t) tok;
                    slots[cnt] = (uint8_t) (p - tok * nchannels_dst);
                }
                ++cnt;
            }
        }
    }

    const int n_chunks = (cnt + 7) >> 3;

    int val = n_chunks;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int other = ggml_cuda_shfl_up(val, d, 32);
        if (lane >= d) {
            val += other;
        }
    }
    if (lane == 31) {
        s_warp_totals[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        int wt = (lane < 8) ? s_warp_totals[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int other = ggml_cuda_shfl_up(wt, d, 32);
            if (lane >= d) {
                wt += other;
            }
        }
        if (lane < 8) {
            s_warp_totals[lane] = wt;
        }
    }
    __syncthreads();

    const int warp_base = (warp > 0) ? s_warp_totals[warp - 1] : 0;
    const int excl_pos  = warp_base + val - n_chunks;
    const int total_out = s_warp_totals[7];

    if (cnt > 0 && cnt <= 8) {
        mm_ids_compact_entry e;
        e.expert_id = tid;
        e.n_tokens  = cnt;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            e.token_idx[k] = (k < cnt) ? toks[k]  : 0;
            e.slot_idx[k]  = (k < cnt) ? slots[k] : 0;
        }
        entries[excl_pos] = e;
    } else if (cnt > 8) {
        int seen = 0;
        int chunk = 0;
        mm_ids_compact_entry e{};
        e.expert_id = tid;
        for (int p = 0; p < n_pairs; ++p) {
            if (s_ids[p] == tid) {
                const int tok = p / nchannels_dst;
                const int local = seen & 7;
                e.token_idx[local] = (uint8_t) tok;
                e.slot_idx[local]  = (uint8_t) (p - tok * nchannels_dst);
                ++seen;
                if ((seen & 7) == 0 || seen == cnt) {
                    e.n_tokens = local + 1;
                    entries[excl_pos + chunk] = e;
                    ++chunk;
                }
            }
        }
    }

    // Negative masked IDs (two-pass LLAMA_MOE_CACHE_IN_GRAPH=1) emit zero-fill entries
    // with expert_id = -1 and n_tokens > 0 so mul_mat_vec_q_moe_coalesced zeroes those dst rows.
    if (n_neg > 0 && tid == 0) {
        int seen = 0;
        int chunk = 0;
        mm_ids_compact_entry e{};
        e.expert_id = -1;
        for (int p = 0; p < n_pairs; ++p) {
            if (s_ids[p] < 0) {
                const int tok = p / nchannels_dst;
                const int local = seen & 7;
                e.token_idx[local] = (uint8_t) tok;
                e.slot_idx[local]  = (uint8_t) (p - tok * nchannels_dst);
                ++seen;
                if ((seen & 7) == 0 || seen == n_neg) {
                    e.n_tokens = local + 1;
                    entries[total_out + chunk] = e;
                    ++chunk;
                }
            }
        }
    }

    const int total_all = total_out + neg_chunks;
    if (tid >= total_all && tid < n_pairs) {
        entries[tid].expert_id = -1;
        entries[tid].n_tokens  = 0;
    }
}

// SM86 expert-coalesced B=2..8 MoE kernel: rows_per_block=2, 4 warps/block (1 compacted expert entry per warp).
// Zero shared-memory barriers, zero idle warps inside active entries, and direct L1 weight reuse across tokens sharing an expert.
template <ggml_type type, bool has_fusion, ggml_type type_dst, ggml_type type_shared = type, bool fast_mx = false>
__launch_bounds__(128, 2)
static __global__ void mul_mat_vec_q_moe_coalesced(
        const void * vx_ptr, const void * vy_ptr, const mm_ids_compact_entry * compact_entries,
        const ggml_cuda_mm_fusion_args_device fusion, ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void * GGML_CUDA_RESTRICT vy  = vy_ptr;
    dst_t      * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int c_rows_per_block = 2;
    constexpr int warp_size = 32;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = fast_mx ? vec_dot_mxfp4_fast : get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const int  row0 = c_rows_per_block * blockIdx.x;
    const int  blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    auto apply_epilogue = [&](float result, float gate_value, uint32_t channel_x_id) -> float {
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x_id * stride_channel_dst + row0 + threadIdx.x;
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x_id];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x_id];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        } else {
            GGML_UNUSED_VARS(gate_value, channel_x_id);
        }
        return result;
    };

    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;

        for (uint32_t token_idx = threadIdx.y; token_idx < ncols_dst; token_idx += blockDim.y) {
            const block_q8_1 * y = ((const block_q8_1 *) vy) + token_idx * stride_col_y;

            float tmp[c_rows_per_block] = {0.0f};
            float tmp_gate[c_rows_per_block] = {0.0f};

            if constexpr (has_fusion && type_shared != type) {
                constexpr int qk_sh  = ggml_cuda_type_traits<type_shared>::qk;
                constexpr int qi_sh  = ggml_cuda_type_traits<type_shared>::qi;
                constexpr int vdr_sh = get_vdr_mmvq(type_shared);
                constexpr vec_dot_q_cuda_t vec_dot_q_sh = get_vec_dot_q_cuda(type_shared);
                const int blocks_per_row_sh = ncols_x / qk_sh;
                constexpr int blocks_per_iter_sh = vdr_sh * warp_size / qi_sh;
                const uint32_t stride_row_sh = fusion.shared_stride_row_x;
                const int kbx_offset_sh = row0 * stride_row_sh;

                for (int kbx = threadIdx.x / (qi_sh / vdr_sh); kbx < blocks_per_row_sh; kbx += blocks_per_iter_sh) {
                    const int kby = kbx * (qk_sh / QK8_1);
                    const int kqs = vdr_sh * (threadIdx.x % (qi_sh / vdr_sh));
#pragma unroll
                    for (int i = 0; i < c_rows_per_block; ++i) {
                        if (uint32_t(row0 + i) < nrows_x) {
                            tmp[i] += vec_dot_q_sh(vx, &y[kby], kbx_offset_sh + i * stride_row_sh + kbx, kqs);
                            if (use_gate) {
                                tmp_gate[i] += vec_dot_q_sh(vgate, &y[kby], kbx_offset_sh + i * stride_row_sh + kbx, kqs);
                            }
                        }
                    }
                }
            } else {
                const int kbx_offset_sh = row0 * stride_row_x;
                for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                    const int kby = kbx * (qk / QK8_1);
                    const int kqs = vdr * (threadIdx.x % (qi / vdr));
#pragma unroll
                    for (int i = 0; i < c_rows_per_block; ++i) {
                        if (uint32_t(row0 + i) < nrows_x) {
                            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset_sh + i * stride_row_x + kbx, kqs);
                            if constexpr (has_fusion) {
                                if (use_gate) {
                                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset_sh + i * stride_row_x + kbx, kqs);
                                }
                            }
                        }
                    }
                }
            }

#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
                    }
                }
            }
            if (threadIdx.x < c_rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
                dst[token_idx * stride_col_dst + row0 + threadIdx.x] =
                    ggml_cuda_cast<dst_t>(apply_epilogue(tmp[threadIdx.x], tmp_gate[threadIdx.x], 0));
            }
        }
        return;
    }

    const uint32_t entry_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (entry_idx >= fusion.moe_compact_max_entries) {
        return;
    }
    const mm_ids_compact_entry entry = compact_entries[entry_idx];
    if (entry.n_tokens <= 0) {
        return;
    }
    if (entry.expert_id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
            const int nt = entry.n_tokens;
            const dst_t zero = ggml_cuda_cast<dst_t>(0.0f);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < nt) {
                    const uint32_t token_idx   = entry.token_idx[t];
                    const uint32_t channel_dst = entry.slot_idx[t];
                    dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0 + threadIdx.x] = zero;
                }
            }
        }
        return;
    }

    const uint32_t channel_x = (uint32_t) entry.expert_id;
    const int kbx_offset = channel_x * stride_channel_x + row0 * stride_row_x;

    if (entry.n_tokens == 1) {
        const uint32_t token_idx   = entry.token_idx[0];
        const uint32_t channel_dst = entry.slot_idx[0];
        const uint32_t channel_y   = fastmodulo(channel_dst, nchannels_y);
        const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y * stride_channel_y + token_idx * stride_col_y;

        float tmp[c_rows_per_block] = {0.0f};
        float tmp_gate[c_rows_per_block] = {0.0f};

        for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi / vdr));
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
                    }
                }
            }
        }

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
                }
            }
        }
        if (threadIdx.x < c_rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
            dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0 + threadIdx.x] =
                ggml_cuda_cast<dst_t>(apply_epilogue(tmp[threadIdx.x], tmp_gate[threadIdx.x], channel_x));
        }
        return;
    }

    // Coalesced multi-token path: single warp reuses L1-resident expert weight block across all n_tokens <= 8 tokens.
    // Compile-time unrolled over 8 slots so tmp/tmp_gate/y_ptrs stay in registers (zero local-memory spill & exact FMA parity).
    const int nt = entry.n_tokens;
    const block_q8_1 * y_ptrs[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < nt) {
            const uint32_t channel_y = fastmodulo((uint32_t) entry.slot_idx[t], nchannels_y);
            y_ptrs[t] = ((const block_q8_1 *) vy) + channel_y * stride_channel_y + (uint32_t) entry.token_idx[t] * stride_col_y;
        }
    }

    float tmp[8][c_rows_per_block];
    float tmp_gate[8][c_rows_per_block];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[t][i] = 0.0f;
            tmp_gate[t][i] = 0.0f;
        }
    }

    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            const int idx_x = kbx_offset + i * stride_row_x + kbx;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < nt) {
                    tmp[t][i] += vec_dot_q_cuda(vx, &y_ptrs[t][kby], idx_x, kqs);
                }
            }
            if constexpr (has_fusion) {
                if (use_gate) {
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t < nt) {
                            tmp_gate[t][i] += vec_dot_q_cuda(vgate, &y_ptrs[t][kby], idx_x, kqs);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < nt) {
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[t][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[t][i]) : warp_reduce_sum<warp_size>(tmp[t][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[t][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[t][i]) : warp_reduce_sum<warp_size>(tmp_gate[t][i]);
                    }
                }
            }
            if (threadIdx.x < c_rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
                const uint32_t token_idx   = entry.token_idx[t];
                const uint32_t channel_dst = entry.slot_idx[t];
                dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0 + threadIdx.x] =
                    ggml_cuda_cast<dst_t>(apply_epilogue(tmp[t][threadIdx.x], tmp_gate[t][threadIdx.x], channel_x));
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

// Match stock mul_mat_vec_q_moe PTX under nvcc 13.5 -use_fast_math.
// On sm_86/89/90 the up product crosses the gate/no-gate branch join
// before addition. The gate contracts, as do both projections on sm_120.
// Keep K512 on its original FMA path.
template <int nt, bool is_up = false>
static __device__ __forceinline__ void iq4_xs_accumulate(
        const block_iq4_xs & bq4, const block_q8_1 * y,
        const int kby, const int iqs,
        const int (&slot)[nt], const uint32_t (&offset)[nt], float (&sum)[nt]) {
    int2 v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4.qs, iqs + j);
        v[j] = get_int_from_table_16(aux_q4, kvalues_iq4nl);
    }
    const int ls_m32 = (((bq4.scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4.scales_h >> (iqs / 2)) & 0x03) << 4)) - 32;
    const float d4 = __half2float(bq4.d);
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        if (slot[t] >= 0) {
            const block_q8_1 & bq8 = y[offset[t] + kby + iqs / 4];
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int u0 = get_int_b4(bq8.qs, j + 0);
                const int u1 = get_int_b4(bq8.qs, j + 4);
                sumi = ggml_cuda_dp4a(v[j].x, u0, sumi);
                sumi = ggml_cuda_dp4a(v[j].y, u1, sumi);
            }
            sumi *= ls_m32;
            const float d = __fmul_rn(d4, __low2float(bq8.ds));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
            constexpr bool round_product = false;
#else
            constexpr bool round_product = is_up;
#endif
            if constexpr (round_product) {
                sum[t] = __fadd_rn(sum[t], __fmul_rn(d, (float) sumi));
            } else {
                sum[t] = fmaf(d, (float) sumi, sum[t]);
            }
        }
    }
}

template <int nt>
static __device__ __forceinline__ void q8_0_accumulate_all(
        const block_q8_0 & bq8_0, const block_q8_1 * y,
        const uint32_t stride_col_y, const int kbx, const int iqs, float (&sum)[nt]) {
    int v[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        v[i] = get_int_b2(bq8_0.qs, iqs + i);
    }
    const half d8 = bq8_0.d;
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const block_q8_1 & bq8_1 = y[(uint32_t) t * stride_col_y + (uint32_t) kbx];
        int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
        for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
            u[i] = get_int_b4(bq8_1.qs, iqs + i);
        }
        sum[t] += vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, d8, __low2half(bq8_1.ds));
    }
}

// Zero-compaction __ballot_sync expert-reuse + half-warp kernel for IQ4_XS down_exps (ncols_x == 512).
// Grid: (ceil(nrows_x / 8), nchannels_dst, nt), Block: (32, 4).
// 100% active warp lanes (2 half-warps/warp) + reads/unpacks each duplicate expert weight block ONCE.
template <int nt>
static __launch_bounds__(4 * 32, 2)
__global__ void mul_mat_vec_q_moe_iq4_xs_k512_halfwarp_reuse(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, float * dst_ptr,
        const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nchannels_dst, const uint32_t ids_stride) {
    const uint32_t row_base = 8u * blockIdx.x + 2u * threadIdx.y;
    if (row_base >= nrows_x) {
        return;
    }

    const uint32_t subwarp = threadIdx.x >> 4; // 0 or 1
    const uint32_t sublane = threadIdx.x & 15; // 0..15
    const uint32_t row     = row_base + subwarp;
    const bool     row_ok  = row < nrows_x;

    const uint32_t channel = blockIdx.y;
    const uint32_t token   = blockIdx.z;

    ggml_cuda_pdl_sync();
    const int32_t id = ids_ptr[token * ids_stride + channel];
    if (id < 0) {
        if (sublane == 0 && row_ok) {
            dst_ptr[channel * stride_channel_dst + token * stride_col_dst + row] = 0.0f;
        }
        return;
    }

    int slot[nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const bool match = threadIdx.x < nchannels_dst && ids_ptr[t * ids_stride + threadIdx.x] == id;
        slot[t] = __ffs(__ballot_sync(0xffffffffu, match)) - 1;
    }
    bool duplicate = false;
    bool owned = false;
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        duplicate |= (t == (int) token) && ((int) channel != slot[t]);
        owned     |= (t <  (int) token) && (slot[t] >= 0);
    }
    if (owned && !duplicate) {
        return;
    }
    uint32_t offset[nt] = {};
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        if (duplicate) {
            slot[t] = (t == (int) token) ? (int) channel : -1;
        }
        if (slot[t] >= 0) {
            offset[t] = fastmodulo((uint32_t) slot[t], nchannels_y) * stride_channel_y + (uint32_t) t * stride_col_y;
        }
    }

    const block_iq4_xs * vx = (const block_iq4_xs *) vx_ptr;
    const block_q8_1   * y  = (const block_q8_1 *) vy_ptr;

    const int kbx = (int) (sublane >> 3); // 0 or 1
    const int kby = kbx * (QK_K / QK8_1); // 0 or 8
    const int iqs = VDR_IQ4_XS_Q8_1_MMVQ * (int) (sublane & 7);

    float sum[nt] = {};
    if (row_ok) {
        const uint32_t idx_x = (uint32_t) id * stride_channel_x + row * stride_row_x + (uint32_t) kbx;
        iq4_xs_accumulate<nt>(vx[idx_x], y, kby, iqs, slot, offset, sum);
    }

    ggml_cuda_pdl_lc();

#pragma unroll
    for (int t = 0; t < nt; ++t) {
        if (slot[t] < 0) {
            continue;
        }
        const float val = warp_reduce_sum<16>(sum[t]);
        if (sublane == 0 && row_ok) {
            dst_ptr[(uint32_t) slot[t] * stride_channel_dst + (uint32_t) t * stride_col_dst + row] = val;
        }
    }
}

template <int nt, bool persistent>
static __device__ __forceinline__ void iq4_xs_k2048_shared_row(
        const ggml_cuda_mm_fusion_args_device & fusion, const block_q8_1 * y,
        const uint32_t row, const uint32_t stride_col_y) {
    const block_q8_0 * sh_up   = (const block_q8_0 *) fusion.shared_up   + row * fusion.shared_stride_row_x;
    const block_q8_0 * sh_gate = (const block_q8_0 *) fusion.shared_gate + row * fusion.shared_stride_row_x;
    const int iqs = VDR_Q8_0_Q8_1_MMVQ * (int) (threadIdx.x & 3);
    const int kbx0 = (int) (threadIdx.x >> 2); // 0..7
    float up[nt]   = {};
    float gate[nt] = {};
#pragma unroll 1
    for (int iter = 0; iter < 8; ++iter) { // 2048 / 32 = 64 blocks, 8 blocks/iter -> 8 iters
        const int kbx = kbx0 + iter * 8;
        q8_0_accumulate_all<nt>(sh_up[kbx],   y, stride_col_y, kbx, iqs, up);
        q8_0_accumulate_all<nt>(sh_gate[kbx], y, stride_col_y, kbx, iqs, gate);
    }
    if constexpr (!persistent) {
        ggml_cuda_pdl_lc();
    }
    float * sh_dst = (float *) fusion.shared_dst;
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const float u = warp_reduce_sum<32, true>(up[t]);
        const float g = warp_reduce_sum<32, true>(gate[t]);
        if (threadIdx.x == 0) {
            sh_dst[(uint32_t) t * fusion.shared_stride_col_dst + row] = u * ggml_cuda_op_silu_single(g);
        }
    }
}

template <int nt, bool persistent>
static __device__ __forceinline__ void iq4_xs_k2048_routed_row(
        const void * vx_ptr, const block_q8_1 * y, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst_ptr, const int id, const uint32_t row,
        const uint32_t stride_row_x, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_dst,
        const int (&slot)[nt], const uint32_t (&offset)[nt]) {
    const block_iq4_xs * vx    = (const block_iq4_xs *) vx_ptr;
    const block_iq4_xs * vgate = (const block_iq4_xs *) fusion.gate;
    const uint32_t base = (uint32_t) id * stride_channel_x + row * stride_row_x;
    const int kbx0 = (int) (threadIdx.x >> 3); // 0..3
    const int kbx1 = kbx0 + 4;                 // 4..7
    const int iqs  = VDR_IQ4_XS_Q8_1_MMVQ * (int) (threadIdx.x & 7);

    float up[nt]   = {};
    float gate[nt] = {};
    iq4_xs_accumulate<nt, true>(vx[base + (uint32_t) kbx0],    y, kbx0 * (QK_K / QK8_1), iqs, slot, offset, up);
    iq4_xs_accumulate<nt>(vgate[base + (uint32_t) kbx0], y, kbx0 * (QK_K / QK8_1), iqs, slot, offset, gate);
    iq4_xs_accumulate<nt, true>(vx[base + (uint32_t) kbx1],    y, kbx1 * (QK_K / QK8_1), iqs, slot, offset, up);
    iq4_xs_accumulate<nt>(vgate[base + (uint32_t) kbx1], y, kbx1 * (QK_K / QK8_1), iqs, slot, offset, gate);

    if constexpr (!persistent) {
        ggml_cuda_pdl_lc();
    }

#pragma unroll
    for (int t = 0; t < nt; ++t) {
        if (slot[t] < 0) {
            continue;
        }
        const float u = warp_reduce_sum<32, true>(up[t]);
        const float g = warp_reduce_sum<32, true>(gate[t]);
        if (threadIdx.x == 0) {
            dst_ptr[(uint32_t) slot[t] * stride_channel_dst + (uint32_t) t * stride_col_dst + row] = u * ggml_cuda_op_silu_single(g);
        }
    }
}

// Zero-compaction __ballot_sync expert-reuse + 1-read Q8_0 shared-expert kernel for IQ4_XS gate+up+swiglu (ncols_x == 2048).
// Grid: (ceil(nrows_x / 4), nchannels_dst + has_q8_0_shared, nt), Block: (32, 4).
// Unrolled 2-iter K=2048, 1 row/warp for low registers, reads each duplicate expert AND Q8_0 shared expert ONCE.
template <int nt, bool has_q8_0_shared, bool fast_q8_0_shared = true>
static __launch_bounds__(4 * 32, 2)
__global__ void mul_mat_vec_q_moe_iq4_xs_k2048_reuse(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nchannels_dst, const uint32_t ids_stride) {
    const uint32_t row = 4u * blockIdx.x + threadIdx.y;
    if (row >= nrows_x) {
        return;
    }

    const uint32_t token = blockIdx.z;
    const block_q8_1 * y = (const block_q8_1 *) vy_ptr;

    ggml_cuda_pdl_sync();

    if constexpr (has_q8_0_shared) {
        if (blockIdx.y == nchannels_dst) {
            if constexpr (!fast_q8_0_shared) {
                const block_q8_1 * yt = y + token * stride_col_y;
                const int kbx_off = (int) (row * fusion.shared_stride_row_x);
                const int iqs = VDR_Q8_0_Q8_1_MMVQ * (int) (threadIdx.x & 3);
                float u_acc = 0.0f;
                float g_acc = 0.0f;
                for (int kbx = (int) (threadIdx.x >> 2); kbx < 64; kbx += 8) {
                    u_acc += vec_dot_q8_0_q8_1(fusion.shared_up,   &yt[kbx], kbx_off + kbx, iqs);
                    g_acc += vec_dot_q8_0_q8_1(fusion.shared_gate, &yt[kbx], kbx_off + kbx, iqs);
                }
                ggml_cuda_pdl_lc();
                const float u = warp_reduce_sum<32, true>(u_acc);
                const float g = warp_reduce_sum<32, true>(g_acc);
                if (threadIdx.x == 0) {
                    ((float *) fusion.shared_dst)[token * fusion.shared_stride_col_dst + row] = u * ggml_cuda_op_silu_single(g);
                }
                return;
            }
            if (token != 0) {
                return;
            }
            iq4_xs_k2048_shared_row<nt, false>(fusion, y, row, stride_col_y);
            return;
        }
    }

    const uint32_t channel = blockIdx.y;
    const int32_t id = ids_ptr[token * ids_stride + channel];
    if (id < 0) {
        if (threadIdx.x == 0) {
            dst_ptr[channel * stride_channel_dst + token * stride_col_dst + row] = 0.0f;
        }
        return;
    }

    int slot[nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const bool match = threadIdx.x < nchannels_dst && ids_ptr[t * ids_stride + threadIdx.x] == id;
        slot[t] = __ffs(__ballot_sync(0xffffffffu, match)) - 1;
    }
    bool duplicate = false;
    bool owned = false;
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        duplicate |= (t == (int) token) && ((int) channel != slot[t]);
        owned     |= (t <  (int) token) && (slot[t] >= 0);
    }
    if (owned && !duplicate) {
        return;
    }
    uint32_t offset[nt] = {};
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        if (duplicate) {
            slot[t] = (t == (int) token) ? (int) channel : -1;
        }
        if (slot[t] >= 0) {
            offset[t] = fastmodulo((uint32_t) slot[t], nchannels_y) * stride_channel_y + (uint32_t) t * stride_col_y;
        }
    }

    iq4_xs_k2048_routed_row<nt, false>(vx_ptr, y, fusion, dst_ptr, id, row,
        stride_row_x, stride_col_dst, stride_channel_x, stride_channel_dst, slot, offset);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Qwen4 verify: 5 tokens, top-8, one contiguous activation per token.
// Each CTA builds the same ordered list. A static grid stride partitions it
// without a counter, a second launch, or mutable state across graph replays.
static __launch_bounds__(128, 2)
__global__ void mul_mat_vec_q_moe_iq4_xs_k2048_persistent(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst, const uint32_t stride_row_x, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_dst, const uint32_t ids_stride) {
    constexpr int nt = 5, top_k = 8, pairs = nt * top_k, blocks = 2048 / QK8_1;
    constexpr int tiles = 512 / 4;
    __shared__ block_q8_1 y[nt * blocks];
    __shared__ int route[pairs];
    __shared__ int2 work[pairs];
    __shared__ int counts[2];

    ggml_cuda_pdl_sync();
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid < pairs) {
        route[tid] = ids[(tid / top_k) * ids_stride + tid % top_k];
    }
    // Stage all five tokens once. Copy aligned words so adjacent lanes
    // issue adjacent loads even though each Q8_1 block occupies 36 bytes.
    for (int i = tid; i < int(sizeof(y) / sizeof(uint32_t)); i += 128) {
        memcpy((char *) y + 4 * i, (const char *) vy + 4 * i, 4);
    }
    __syncthreads();

    const int id = tid < pairs ? route[tid] : -1;
    int slots = 0;
    bool owner = tid < pairs;
    int rank = 0;
    if (threadIdx.y < 2) {
        if (id >= 0) {
            // Each nibble holds the first matching slot + 1, or zero.
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                int first = -1;
#pragma unroll
                for (int j = top_k - 1; j >= 0; --j) {
                    if (route[t * top_k + j] == id) {
                        first = j;
                    }
                }
                slots |= (first + 1) << (4 * t);
                owner &= t >= tid / top_k || first < 0;
            }
        }
        // A repeated id within a token still needs its own output. Keep
        // negative sentinels as independent zero-fill jobs too.
        const int shift = 4 * (tid / top_k);
        if (tid < pairs && ((slots >> shift) & 15) != tid % top_k + 1) {
            slots = (tid % top_k + 1) << shift;
            owner = true;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, owner);
        if (threadIdx.x == 0) {
            counts[threadIdx.y] = __popc(mask);
        }
        rank = __popc(mask & ((1u << threadIdx.x) - 1));
    }
    __syncthreads();
    if (owner) {
        work[(threadIdx.y ? counts[0] : 0) + rank] = make_int2(id, slots);
    }
    __syncthreads();

    const int count = counts[0] + counts[1];
    const int jobs = (count + (fusion.shared_up != nullptr)) * tiles;
    for (int i = blockIdx.x; i < jobs; i += gridDim.x) {
        const int entry = i / tiles;
        const uint32_t row = 4 * (i % tiles) + threadIdx.y;
        if (entry == count) {
            iq4_xs_k2048_shared_row<nt, true>(fusion, y, row, blocks);
            continue;
        }
        const int2 item = work[entry];
        int slot[nt];
        uint32_t offset[nt];
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            slot[t] = ((item.y >> (4 * t)) & 15) - 1;
            offset[t] = t * blocks;
        }
        if (item.x < 0) {
            if (threadIdx.x == 0) {
#pragma unroll
                for (int t = 0; t < nt; ++t) {
                    if (slot[t] >= 0) {
                        dst[t * stride_col_dst + slot[t] * stride_channel_dst + row] = 0.0f;
                    }
                }
            }
            continue;
        }
        iq4_xs_k2048_routed_row<nt, true>(vx, y, fusion, dst, item.x, row,
            stride_row_x, stride_col_dst, stride_channel_x, stride_channel_dst, slot, offset);
    }
    ggml_cuda_pdl_lc();
}
#endif

// Half-warp MoE kernel for IQ4_XS when ncols_x == 512 (blocks_per_row_x == 2, blocks_per_iter == 4).
// Eliminates 50% idle warp lanes (lanes 16..31) in standard mul_mat_vec_q_moe by assigning
// subwarp 0 (lanes 0..15) -> rows row0+0..1 and subwarp 1 (lanes 16..31) -> rows row0+2..3.
// Uses warp_reduce_sum<16> matching lanes 0..15 of warp_reduce_sum<32> bit-for-bit (0-ULP exact).
static __launch_bounds__(8*32, 1)
__global__ void mul_mat_vec_q_moe_iq4_xs_k512_halfwarp(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, float * dst_ptr,
        const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    const uint32_t token_idx = threadIdx.y;
    if (token_idx >= ncols_dst) {
        return;
    }

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t subwarp     = threadIdx.x >> 4; // 0 or 1
    const uint32_t sublane     = threadIdx.x & 15; // 0..15
    const uint32_t row0        = 4u * blockIdx.x + 2u * subwarp;

    ggml_cuda_pdl_sync();
    const int32_t id = ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        if (sublane < 2 && (row0 + sublane) < nrows_x) {
            dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0 + sublane] = 0.0f;
        }
        return;
    }

    const uint32_t channel_x = (uint32_t) id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y * stride_channel_y + token_idx * stride_col_y;

    const int kbx = (int) (sublane >> 3);         // 0 or 1
    const int kby = kbx * (QK_K / QK8_1);         // 0 or 8
    const int kqs = VDR_IQ4_XS_Q8_1_MMVQ * (int) (sublane & 7);
    const int kbx_offset = (int) (channel_x * stride_channel_x + row0 * stride_row_x);

    float tmp0 = (row0     < nrows_x) ? vec_dot_iq4_xs_q8_1(vx, &y[kby], kbx_offset + kbx,                    kqs) : 0.0f;
    float tmp1 = (row0 + 1 < nrows_x) ? vec_dot_iq4_xs_q8_1(vx, &y[kby], kbx_offset + stride_row_x + kbx,     kqs) : 0.0f;

    ggml_cuda_pdl_lc();

    tmp0 = warp_reduce_sum<16, true>(tmp0);
    tmp1 = warp_reduce_sum<16, false>(tmp1);

    if (sublane == 0 && row0 < nrows_x) {
        dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0] = tmp0;
    } else if (sublane == 1 && (row0 + 1) < nrows_x) {
        dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0 + 1] = tmp1;
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, bool fast_mx = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            if (fusion.shared_up != nullptr && fusion.shared_type != type) {
                if constexpr (chonk_ese::ese_shared_mixed_quant_pair_supported(type, GGML_TYPE_Q8_0)) {
                    if (fusion.shared_type == GGML_TYPE_Q8_0) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, GGML_TYPE_Q8_0>, launch_params,
                             vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                             channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                             sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
                        return;
                    }
                }
                if constexpr (chonk_ese::ese_shared_mixed_quant_pair_supported(type, GGML_TYPE_Q5_K)) {
                    if (fusion.shared_type == GGML_TYPE_Q5_K) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, GGML_TYPE_Q5_K>, launch_params,
                             vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                             channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                             sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
                        return;
                    }
                }
                GGML_ABORT("unsupported mixed shared_type in mul_mat_vec_q");
            }
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, type, fast_mx>, launch_params,
                 vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, type, fast_mx>, launch_params,
        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type, bool fast_mx>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (type == GGML_TYPE_MXFP4) {
        static const bool reuse = [] {
            const char * value = std::getenv("LLAMA_MMVQ_MXFP4_REUSE");
            return value && value[0] == '1' && value[1] == '\0';
        }();
        if (reuse && fusion.moe_compact_entries == nullptr && ncols_dst >= 2 && ncols_dst <= 4 && nchannels_dst <= 32 &&
                ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_AMPERE_GA10X) {
            const dim3 grid((nrows_x + 3) / 4, block_nums.y, ncols_dst);
            const ggml_cuda_kernel_launch_params params(grid, dim3(32, 4), 0, stream);
            const auto run = [&](auto * out, auto count) {
                using dst_t = std::remove_pointer_t<decltype(out)>;
                constexpr int nt = decltype(count)::value;
                auto kernel = fusion.gate ? mul_mat_vec_q_mxfp4_reuse<nt, true, dst_t, fast_mx>
                                          : mul_mat_vec_q_mxfp4_reuse<nt, false, dst_t, fast_mx>;
                ggml_cuda_kernel_launch(kernel, params, vx, vy, ids, fusion, out, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                    uint32_t(nchannels_dst), ids_stride);
            };
            const auto dispatch = [&](auto * out) {
                switch (ncols_dst) {
                    case 2: run(out, std::integral_constant<int, 2>{}); break;
                    case 3: run(out, std::integral_constant<int, 3>{}); break;
                    case 4: run(out, std::integral_constant<int, 4>{}); break;
                }
            };
            if (type_dst == GGML_TYPE_F32) {
                dispatch((float *) dst);
            } else {
                GGML_ASSERT(type_dst == GGML_TYPE_BF16);
                dispatch((nv_bfloat16 *) dst);
            }
            return;
        }
    }
#endif

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    if constexpr (type == GGML_TYPE_IQ4_XS) {
        static const bool use_moe_reuse = chonk_nova_env_flag_impl("CHONK_NOVA_MOE_REUSE", true);
        static const bool use_moe_reuse_k512 = []() {
            const char * v = std::getenv("CHONK_NOVA_MOE_REUSE_K512");
            return (v && v[0]) ? (std::atoi(v) != 0) : use_moe_reuse;
        }();
        // K2048 reuse defaults OFF under CHONK_NOVA_ALL until 5/5 bit-exact parity is locked (explicit =1 opts in).
        static const bool use_moe_reuse_k2048 = []() {
            const char * v = std::getenv("CHONK_NOVA_MOE_REUSE_K2048");
            return (v && v[0]) ? (std::atoi(v) != 0) : false;
        }();
        static const bool use_moe_reuse_k2048_shexp = []() {
            const char * v = std::getenv("CHONK_NOVA_MOE_REUSE_K2048_SHEXP");
            return (v && v[0]) ? (std::atoi(v) != 0) : true;
        }();
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        static const bool persistent_k2048 = []() {
            const char * v = std::getenv("CHONK_NOVA_MOE_PERSISTENT_K2048");
            return v && v[0] == '1' && v[1] == '\0';
        }();
#endif
        if (fusion.moe_compact_entries == nullptr && type_dst == GGML_TYPE_F32 &&
                warp_size == 32 && nchannels_dst <= 32 && ncols_dst >= 4 && ncols_dst <= 6) {
            if (use_moe_reuse_k512 && !has_fusion && fusion.shared_up == nullptr && ncols_x == 512) {
                const dim3 r_blocks((nrows_x + 7) / 8, nchannels_dst, ncols_dst);
                const dim3 r_threads(32, 4);
                const ggml_cuda_kernel_launch_params r_params(r_blocks, r_threads, 0, stream);
                auto run_k512 = [&](auto count) {
                    constexpr int nt = decltype(count)::value;
                    ggml_cuda_kernel_launch(mul_mat_vec_q_moe_iq4_xs_k512_halfwarp_reuse<nt>, r_params,
                        vx, vy, ids, (float *) dst, nchannels_y, nrows_x,
                        stride_row_x, stride_col_y, stride_col_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        uint32_t(nchannels_dst), ids_stride);
                };
                switch (ncols_dst) {
                    case 4: run_k512(std::integral_constant<int, 4>{}); return;
                    case 5: run_k512(std::integral_constant<int, 5>{}); return;
                    case 6: run_k512(std::integral_constant<int, 6>{}); return;
                }
            }
            if (use_moe_reuse_k2048 && has_fusion && fusion.gate != nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                    fusion.x_scale == nullptr && fusion.gate_scale == nullptr && fusion.glu_op == GGML_GLU_OP_SWIGLU &&
                    ncols_x == 2048 && (fusion.shared_up == nullptr || fusion.shared_type == GGML_TYPE_Q8_0)) {
                const bool has_sh = fusion.shared_up != nullptr;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if (persistent_k2048 && ncols_dst == 5 && nchannels_dst == 8 && nrows_x == 512 &&
                        nchannels_y.z == 1 && stride_col_y == 2048 / QK8_1 && (!has_sh || use_moe_reuse_k2048_shexp)) {
                    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
                    const ggml_cuda_kernel_launch_params params(dim3(2 * nsm), dim3(32, 4), 0, stream);
                    ggml_cuda_kernel_launch(mul_mat_vec_q_moe_iq4_xs_k2048_persistent, params,
                        vx, vy, ids, fusion, (float *) dst, stride_row_x, stride_col_dst,
                        stride_channel_x, stride_channel_dst, ids_stride);
                    return;
                }
#endif
                const dim3 r_blocks((nrows_x + 3) / 4, nchannels_dst + (has_sh ? 1 : 0), ncols_dst);
                const dim3 r_threads(32, 4);
                const ggml_cuda_kernel_launch_params r_params(r_blocks, r_threads, 0, stream);
                auto run_k2048 = [&](auto count) {
                    constexpr int nt = decltype(count)::value;
                    if (has_sh) {
                        if (use_moe_reuse_k2048_shexp) {
                            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_iq4_xs_k2048_reuse<nt, true, true>, r_params,
                                vx, vy, ids, fusion, (float *) dst, nchannels_y, nrows_x,
                                stride_row_x, stride_col_y, stride_col_dst,
                                stride_channel_x, stride_channel_y, stride_channel_dst,
                                uint32_t(nchannels_dst), ids_stride);
                        } else {
                            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_iq4_xs_k2048_reuse<nt, true, false>, r_params,
                                vx, vy, ids, fusion, (float *) dst, nchannels_y, nrows_x,
                                stride_row_x, stride_col_y, stride_col_dst,
                                stride_channel_x, stride_channel_y, stride_channel_dst,
                                uint32_t(nchannels_dst), ids_stride);
                        }
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_iq4_xs_k2048_reuse<nt, false>, r_params,
                            vx, vy, ids, fusion, (float *) dst, nchannels_y, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst,
                            uint32_t(nchannels_dst), ids_stride);
                    }
                };
                switch (ncols_dst) {
                    case 4: run_k2048(std::integral_constant<int, 4>{}); return;
                    case 5: run_k2048(std::integral_constant<int, 5>{}); return;
                    case 6: run_k2048(std::integral_constant<int, 6>{}); return;
                }
            }
        }
        static const bool use_halfwarp = chonk_nova_env_flag_impl("CHONK_NOVA_MOE_HALFWARP", true);
        if (use_halfwarp && !has_fusion && fusion.shared_up == nullptr && fusion.moe_compact_entries == nullptr &&
                type_dst == GGML_TYPE_F32 && warp_size == 32 && ncols_x == 512 && ncols_dst <= 8) {
            const dim3 hw_blocks((nrows_x + 3) / 4, nchannels_dst);
            const dim3 hw_threads(32, ncols_dst);
            const ggml_cuda_kernel_launch_params hw_params(hw_blocks, hw_threads, 0, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_iq4_xs_k512_halfwarp, hw_params,
                vx, vy, ids, (float *) dst, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride);
            return;
        }
    }

    if (fusion.moe_compact_entries != nullptr && warp_size == 32 && ncols_dst <= chonk_ese::CHONK_ESE_MAX_TOKENS) {
        constexpr uint32_t warps_per_block = 4;
        const uint32_t compact_y = (fusion.moe_compact_max_entries + warps_per_block - 1) / warps_per_block;
        const dim3 compact_block_nums(nblocks_rows, compact_y + (fusion.shared_up != nullptr));
        const dim3 compact_block_dims(32, warps_per_block);
        const ggml_cuda_kernel_launch_params compact_params(compact_block_nums, compact_block_dims, 0, stream);
        const mm_ids_compact_entry * entries_ptr = (const mm_ids_compact_entry *) fusion.moe_compact_entries;

        const auto launch_compact = [&](auto kernel, auto * dst_d) {
            ggml_cuda_kernel_launch(kernel, compact_params,
                vx, vy, entries_ptr, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst);
        };

        switch (type_dst) {
            case GGML_TYPE_F32:
                if (has_fusion) {
                    if (fusion.shared_up != nullptr && fusion.shared_type != type) {
                        if constexpr (chonk_ese::ese_shared_mixed_quant_pair_supported(type, GGML_TYPE_Q8_0)) {
                            if (fusion.shared_type == GGML_TYPE_Q8_0) {
                                launch_compact(mul_mat_vec_q_moe_coalesced<type, true, GGML_TYPE_F32, GGML_TYPE_Q8_0>, (float *) dst);
                                return;
                            }
                        }
                        if constexpr (chonk_ese::ese_shared_mixed_quant_pair_supported(type, GGML_TYPE_Q5_K)) {
                            if (fusion.shared_type == GGML_TYPE_Q5_K) {
                                launch_compact(mul_mat_vec_q_moe_coalesced<type, true, GGML_TYPE_F32, GGML_TYPE_Q5_K>, (float *) dst);
                                return;
                            }
                        }
                        GGML_ABORT("unsupported mixed shared_type in mul_mat_vec_q_moe_coalesced");
                    }
                    launch_compact(mul_mat_vec_q_moe_coalesced<type, true, GGML_TYPE_F32, type, fast_mx>, (float *) dst);
                } else {
                    launch_compact(mul_mat_vec_q_moe_coalesced<type, false, GGML_TYPE_F32, type, fast_mx>, (float *) dst);
                }
                return;
            case GGML_TYPE_BF16:
                GGML_ASSERT(fusion.shared_up == nullptr || fusion.shared_type == type);
                if (has_fusion) {
                    launch_compact(mul_mat_vec_q_moe_coalesced<type, true, GGML_TYPE_BF16, type, fast_mx>, (nv_bfloat16 *) dst);
                } else {
                    launch_compact(mul_mat_vec_q_moe_coalesced<type, false, GGML_TYPE_BF16, type, fast_mx>, (nv_bfloat16 *) dst);
                }
                return;
            default:
                GGML_ABORT("fatal error");
        }
    }

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                if (fusion.shared_up != nullptr && fusion.shared_type != type) {
                    if constexpr (chonk_ese::ese_shared_mixed_quant_pair_supported(type, GGML_TYPE_Q8_0)) {
                        if (fusion.shared_type == GGML_TYPE_Q8_0) {
                            launch(mul_mat_vec_q_moe<type, rows_per_block, true, GGML_TYPE_F32, GGML_TYPE_Q8_0>, (float *) dst);
                            return;
                        }
                    }
                    if constexpr (chonk_ese::ese_shared_mixed_quant_pair_supported(type, GGML_TYPE_Q5_K)) {
                        if (fusion.shared_type == GGML_TYPE_Q5_K) {
                            launch(mul_mat_vec_q_moe<type, rows_per_block, true, GGML_TYPE_F32, GGML_TYPE_Q5_K>, (float *) dst);
                            return;
                        }
                    }
                    GGML_ABORT("unsupported mixed shared_type in mul_mat_vec_q_moe");
                }
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32, type, fast_mx>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32, type, fast_mx>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            GGML_ASSERT(fusion.shared_up == nullptr || fusion.shared_type == type);
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16, type, fast_mx>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16, type, fast_mx>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type, bool fast_mx = false>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE ||
        (ids != nullptr && fusion.moe_compact_entries != nullptr && ncols_dst <= chonk_ese::CHONK_ESE_MAX_TOKENS));

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                if (!(chonk_nova_flag_iq3_small_k() && cc >= GGML_CUDA_CC_AMPERE)) {
                    use = false;
                }
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type, fast_mx>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters, fast_mx>(
                    vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            // Decide before launch. Branching between dots in the K loop
            // can split the baseline FMA when nvcc unrolls multiple rows.
            (ids && ggml_cuda_zero_i2f_mxfp4() ? mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4, true>
                                                : mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>)
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const bool use_ese_grouped = chonk_ese_flag_grouped_mmvq() &&
        ids != nullptr && ne12 == ne2 &&
        chonk_ese::ese_grouped_can_dispatch(
            true,
            src0->type,
            dst->type,
            fusion != nullptr && fusion->shared_up != nullptr,
            (fusion != nullptr && fusion->shared_up != nullptr) ? fusion->shared_up->type : src0->type,
            ne2, ne1, ne02, ne03, ne13,
            ggml_cuda_info().devices[ctx.device].warp_size);

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE || use_ese_grouped);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc) || use_ese_grouped);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == fusion->shared_gate->type);
            GGML_ASSERT(ggml_cuda_shared_expert_mixed_supported(src0->type, fusion->shared_up->type));
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            const size_t ts_sh = ggml_type_size(fusion->shared_up->type);
            GGML_ASSERT(fusion->shared_up->nb[0] == ts_sh && fusion->shared_up->nb[1] == fusion->shared_gate->nb[1] && ggml_is_matrix(fusion->shared_up));
            if (fusion->shared_up->type == src0->type) {
                GGML_ASSERT(fusion->shared_up->nb[1] == nb01);
            } else {
                GGML_ASSERT(dst->type == GGML_TYPE_F32);
            }
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
            fusion_local.shared_stride_row_x   = fusion->shared_up->nb[1] / ts_sh;
            fusion_local.shared_type           = fusion->shared_up->type;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_1_bytes  = (size_t) ne13 * ne12 * ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1;
    const int64_t total_rows  = ne13 * ne12 * ne11;
    // [TAG_CONVERT_SCRATCH] the producer of src1 may have written the q8_1 rows already
    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    if (src1_q8_1_d == nullptr && ids != nullptr) {
        src1_q8_1_d = ctx.wide_mxfp4_consume_act_mmvq(dst, src0->type, ids->data, ne10, ne11, ne12, ne13);
        GGML_ASSERT(ctx.wide_mxfp4.act_dst_node != dst || src1_q8_1_d != nullptr);
    }
    if (src1_q8_1_d == nullptr && chonk_nova_flag_q8_1_cache() && ctx.q8_1_cache.active &&
            ggml_is_contiguous(src1) && q8_1_bytes <= ctx.q8_1_cache.SLOT_BYTES) {
        char * cached = ctx.q8_1_cache.lookup(src1->data, (int) src1->type, ne10, total_rows);
        if (cached != nullptr) {
            src1_q8_1_d = cached;
        } else {
            char * slot = ctx.q8_1_cache.allocate_slot(src1->data, ggml_nbytes(src1), (int) src1->type, ne10, total_rows);
            if (slot != nullptr) {
                const int64_t s11 = src1->nb[1] / ts_src1;
                const int64_t s12 = src1->nb[2] / ts_src1;
                const int64_t s13 = src1->nb[3] / ts_src1;
                quantize_row_q8_1_cuda(src1->data, src1->type, slot, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
                src1_q8_1_d = slot;
            }
        }
    }
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        src1_q8_1.alloc(q8_1_bytes);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        src1_q8_1_d = src1_q8_1.get();
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    ggml_cuda_pool_alloc<mm_ids_compact_entry> moe_compact_buf(ctx.pool());
    static const bool moe_compact_explicit = []() {
        const char * val = std::getenv("CHONK_NOVA_MOE_COMPACT");
        return val != nullptr && val[0] != '\0' && std::atoi(val) != 0;
    }();
    const bool use_moe_compact = moe_compact_explicit || (chonk_nova_flag_moe_compact() && ne02 <= 96);
    if (use_ese_grouped) {
        const int n_pairs = (int) (ncols_dst * nchannels_dst);
        moe_compact_buf.alloc(n_pairs);
        chonk_ese::ese_ids_compact_smem<<<1, 256, 0, stream>>>(
            ids_d, moe_compact_buf.get(), (int) ncols_dst, (int) nchannels_dst, (int) ids_stride);
        CUDA_CHECK(cudaGetLastError());
        ctx.nova_moe_compact_count++;
        fusion_local.moe_compact_entries     = moe_compact_buf.get();
        fusion_local.moe_compact_max_entries = (uint32_t) n_pairs;
    } else if (use_moe_compact && ids != nullptr &&
            ncols_dst >= 2 && ncols_dst <= 8 &&
            nchannels_dst >= 1 && nchannels_dst <= 16 &&
            ne02 >= 1 && ne02 <= 256 && ne03 == 1 && ne13 == 1 &&
            ncols_dst * nchannels_dst <= 128 &&
            ggml_cuda_info().devices[ctx.device].warp_size == 32) {
        const int n_pairs = (int) (ncols_dst * nchannels_dst);
        moe_compact_buf.alloc(n_pairs);
        mm_ids_compact_sm86<<<1, 256, 0, stream>>>(
            ids_d, moe_compact_buf.get(), (int) ne02, (int) ncols_dst, (int) nchannels_dst, (int) ids_stride);
        CUDA_CHECK(cudaGetLastError());
        ctx.nova_moe_compact_count++;
        fusion_local.moe_compact_entries     = moe_compact_buf.get();
        fusion_local.moe_compact_max_entries = (uint32_t) n_pairs;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ids && !fusion && fusion_local.moe_compact_entries == nullptr &&
            (src0->type==GGML_TYPE_IQ3_XXS || src0->type==GGML_TYPE_IQ2_S)) {
        extern bool chonk_iq_mmvq(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                                  const void *, ggml_tensor *, int, cudaStream_t);
        if (chonk_iq_mmvq(src0, src1, ids, src1_q8_1_d, dst, int(s11), stream)) return;
    }
#endif
    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
