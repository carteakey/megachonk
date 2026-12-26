#pragma once

// ---- Prefill policy ----

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace chonk_pp {

inline bool opt_in(const char * name) {
    const char * value = std::getenv(name);
    return value && !std::strcmp(value, "1");
}

inline int sparse_width(const char * value) {
    return value && !std::strcmp(value, "8") ? 8 : value && !std::strcmp(value, "4") ? 4 : 1;
}

// Each list must fit the worst-case union, even on a partial query tile.
inline int sparse_tile(int64_t keys, int64_t cap, int preferred) {
    if (cap <= 0 || keys < 4096 || cap > keys/2) { return 0; }
    return cap <= keys/(2*preferred) ? preferred : 1;
}

} // namespace chonk_pp

// ---- Environment switches ----

// Shared rule for the on/off environment switches of the engine. Plain C++, so the
// CUDA backend, the library and the CPU unit tests all use the same code.

#if defined(_MSC_VER)
#pragma warning(disable : 4996) // getenv is the project-wide env switch path
#endif

// Off for an unset, an empty and a "0" value, on for everything else.
inline bool chonk_env_value_on(const char * value) {
    return value != nullptr && value[0] != '\0' && !(value[0] == '0' && value[1] == '\0');
}

inline bool chonk_env_flag_default_off(const char * name) {
    return chonk_env_value_on(std::getenv(name));
}

// Both the model graph and CUDA scheduler must opt in. Overlap breaks contiguous fusions.
inline bool chonk_shortcut_overlap_requested() {
    return chonk_pp::opt_in("CHONK_SHORTCUT_OVERLAP");
}

// ---- Convolution ----

#include <cmath>

namespace chonk_pp {

constexpr int nq = 3072, nk = 9216, nv = 4608, nc = nq + nk + nv;
constexpr int chunk = 16;

// One channel per lane. The first chunk reads the three previous raw samples from state.
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
void conv_chunk(const float * q, const float * k, const float * v, const float * history,
                const float * weights, float * out, int c, int first, int tokens, int tail) {
    const int stride = c < nq ? nq : c < nq + nk ? nk : nv;
    const float * x = c < nq ? q + c : c < nq + nk ? k + (c - nq) : v + (c - nq - nk);
    const float * w = weights + 4*c;
    float a = first ? x[(first-3)*stride] : history[3*c];
    float b = first ? x[(first-2)*stride] : history[3*c+1];
    float d = first ? x[(first-1)*stride] : history[3*c+2];
    for (int i = first; i < first + chunk && i < tokens; ++i) {
        const float e = x[i*stride];
        float y = 0.0f;
        y += a*w[0];
        y += b*w[1];
        y += d*w[2];
        y += e*w[3];
        y += 0.0f;
        out[i*nc+c] = y / (1.0f + expf(-y));
        a = b;
        b = d;
        d = e;
    }
    if (first == 0) {
        for (int j = 0; j < tail; ++j) {
            out[tokens*nc+c*tail+j] = x[(tokens-tail+j)*stride];
        }
    }
}

} // namespace chonk_pp

// ---- Proxy scoring ----

// Standalone policy users do not need the quantization block definitions.
#ifdef CHONK_PP_PROXY

#include "ggml.h"
#ifndef __CUDACC__
#include "../src/ggml-quants.h"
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
#endif
