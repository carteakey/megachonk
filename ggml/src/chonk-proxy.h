#pragma once

#include "ggml.h"
#ifndef __CUDACC__
#include "ggml-quants.h"
#include <cmath>
#include <cstring>
#define PROXY_INLINE inline
#else
#define PROXY_INLINE __device__ __forceinline__
#endif

namespace chonk_proxy {
constexpr int hot = 32768, recent = 512, active = hot + recent, keep = 64;
constexpr int group = 256, words = group/16;
constexpr int output_size = 3 + active; // token, confidence, arrival counter, scores

inline bool supported_type(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q3_K;
}

#ifndef __CUDACC__
// Four interleaved groups of four codes per word. Preserve the energy of each group.
inline void pack(const float * w, uint32_t * codes, ggml_fp16_t & scale) {
    float energy = 0;
    for (int j = 0; j < group; ++j) energy += w[j]*w[j];
    const float threshold = std::sqrt(energy/group);
    int norm = 0;
    for (int i = 0; i < words; ++i) {
        uint32_t bits = 0;
        for (int j = 0; j < 16; ++j) {
            const float v = w[16*i+j];
            const int q = (v < 0 ? -1 : 1)*(std::fabs(v) > threshold ? 3 : 1);
            norm += q*q;
            bits |= uint32_t((q+3)/2) << (8*(j%4)+2*(j/4));
        }
        codes[i] = bits;
    }
    scale = ggml_fp32_to_fp16(std::sqrt(energy/norm));
}
#endif

// Unsigned lexicographic order, breaking score ties by the lower active slot.
PROXY_INLINE uint64_t key(float score, int slot) {
#ifdef __CUDACC__
    unsigned b = __float_as_uint(score);
#else
    unsigned b;
    std::memcpy(&b, &score, sizeof(b));
#endif
    b ^= b >> 31 ? 0xffffffffu : 0x80000000u;
    return (uint64_t(b) << 16) | (65535-slot);
}

PROXY_INLINE unsigned select_digit(const unsigned * bins, unsigned & rank) {
    unsigned digit = 255;
    while (rank > bins[digit]) rank -= bins[digit--];
    return digit;
}

PROXY_INLINE void finish(const float * exact, const int * ids, float * out) {
    int best = 0;
    for (int k = 1; k < keep; ++k) {
        if (exact[k] > exact[best] || (exact[k] == exact[best] && ids[k] < ids[best])) best = k;
    }
    float z = 0;
    for (int k = 0; k < keep; ++k) z += expf(exact[k]-exact[best]);
    out[0] = float(ids[best]);
    out[1] = 1.0f/z; // Conditional on the exact shortlist, not a target probability.
}

PROXY_INLINE float fp(ggml_half v) {
#ifdef __CUDACC__
    return __half2float(v);
#else
    return ggml_fp16_to_fp32(v);
#endif
}

PROXY_INLINE float weight(const block_q8_0 * row, int i) {
    const auto & b = row[i/32];
    return fp(b.d)*b.qs[i%32];
}

PROXY_INLINE float weight(const block_q6_K * row, int i) {
    const auto & b = row[i/256];
    const int j = i%256, lane = j%32, part = j/128;
    const int lo = (b.ql[64*part+j%64] >> (4*((j/64)%2))) & 15;
    const int hi = (b.qh[32*part+lane] >> (2*((j/32)%4))) & 3;
    return fp(b.d)*b.scales[j/16]*((lo | (hi << 4))-32);
}

PROXY_INLINE float weight(const block_q3_K * row, int i) {
    const auto & b = row[i/256];
    const int j = i%256, lane = j%32, s = j/16;
    const int lo = (b.scales[s%8] >> (4*(s/8))) & 15;
    const int hi = (b.scales[8+s%4] >> (2*(s/4))) & 3;
    const int q = (b.qs[32*(j/128)+lane] >> (2*((j/32)%4))) & 3;
    return fp(b.d)*((lo | (hi << 4))-32)*(q - ((b.hmask[lane] >> (j/32)) & 1 ? 0 : 4));
}
} // namespace chonk_proxy
#undef PROXY_INLINE
