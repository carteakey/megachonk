#pragma once
#include <cstdint>
#include <cstring>

namespace chonk_mx {
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define CHONK_MX_INLINE __device__ __forceinline__
using Pair = int2;
#else
#define CHONK_MX_INLINE inline
struct Pair { int x, y; };
#endif

// Unlike __byte_perm, PTX prmt replicates the selected sign bit for selectors 8..15.
CHONK_MX_INLINE uint32_t select4(uint32_t lo, uint32_t hi, uint32_t codes) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    uint32_t result;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(lo), "r"(hi), "r"(codes));
    return result;
#else
    uint32_t result = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned c = (codes >> (4*i)) & 15;
        const unsigned b = ((c & 4 ? hi : lo) >> (8*(c & 3))) & 255;
        result |= (c & 8 ? (b & 128 ? 255u : 0u) : b) << (8*i);
    }
    return result;
#endif
}

CHONK_MX_INLINE uint32_t unpack4(uint32_t codes) {
    // Both tables have clear sign bits. The inactive lookup gives zero.
    // Encode -m as 128-m, then extend bit 6. Both signed zero codes give zero.
    const uint32_t pos = select4(0x03020100, 0x0c080604, codes);
    const uint32_t neg = select4(0x7d7e7f00, 0x74787a7c, codes ^ 0x8888);
    const uint32_t v = pos | neg;
    return v | ((v << 1) & 0x80808080u);
}

CHONK_MX_INLINE Pair unpack(uint32_t q) {
    const uint32_t a = unpack4(q), b = unpack4(q >> 16);
    // ggml stores K[j] and K[j+16] in the same byte.
    return {int(select4(a, b, 0x6420)), int(select4(a, b, 0x7531))};
}

// Each accumulation resets at a scale boundary. Even a full QK=32 block
// has |dot| <= 32*12*128 = 49152 < 2^22. ULP(bias + dot) is exactly one.
constexpr int bias = 0x4b400000;
CHONK_MX_INLINE float from_biased(int u) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __fsub_rn(__int_as_float(u), 12582912.0f);
#else
    float x;
    std::memcpy(&x, &u, sizeof x);
    return x - 12582912.0f;
#endif
}
#undef CHONK_MX_INLINE
} // namespace chonk_mx
