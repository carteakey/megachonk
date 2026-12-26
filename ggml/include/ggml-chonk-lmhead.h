#pragma once

#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace chonk_head {
constexpr int cap = 1024, group = 64, slot = GGML_MAX_OP_PARAMS/4 - 1;
constexpr int tag = 0x32484d4c; // private MUL_MAT marker, never inferred from a tensor name

inline bool enabled() {
    const char * s = std::getenv("CHONK_LM_HEAD_2BIT_SCREEN");
    return s && !std::strcmp(s, "1");
}

// Zero selects the conservative residual bound. Never enable the
// statistical shortcut implicitly on malformed input.
inline float margin_sigma(const char * mode, const char * value) {
    if (!mode || std::strcmp(mode, "sigma")) return 0;
    if (!value) return 6.0f;
    char * end = nullptr;
    const float sigma = std::strtof(value, &end);
    return !*end && sigma > 0 && std::isfinite(sigma) ? sigma : 0;
}

inline float margin_sigma() {
    return margin_sigma(std::getenv("CHONK_LM_HEAD_2BIT_MARGIN"), std::getenv("CHONK_LM_HEAD_2BIT_SIGMA"));
}

inline bool eligible(const ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_MUL_MAT || dst->src[2] || dst->src[3] ||
        !dst->src[0] || !dst->src[1] || dst->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(dst) || !ggml_is_contiguous(dst)) return false;
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    return (w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q8_0 ||
            w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K ||
            w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) &&
        ggml_is_matrix(w) && ggml_is_contiguous(w) && !w->view_src &&
        w->ne[0] > 0 && w->ne[0] <= 16384 && w->ne[0]%32 == 0 &&
        w->ne[1] >= 65536 && w->ne[1] <= 16777216 && w->ne[1] == dst->ne[0] &&
        x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && ggml_is_contiguous(x) &&
        x->ne[0] == w->ne[0] && x->ne[1] == dst->ne[1] && x->ne[1] >= 1 && x->ne[1] <= 4;
}

// Recognize only the exact positive softcap graph built by Gemma 4. The
// postprocessing remains in the graph and is applied to the scattered logits.
inline ggml_tensor * raw_head(ggml_tensor * out, float softcap) {
    if (!softcap) return out;
    auto scale = [](ggml_tensor * node, float expected) {
        const float params[2] = {expected, 0};
        return node && node->op == GGML_OP_SCALE && !std::memcmp(node->op_params, params, sizeof(params));
    };
    if (!(softcap >= 0.001f && softcap <= 1e6f) || !scale(out, softcap)) return nullptr;
    auto * mid = out->src[0];
    if (!mid || mid->op != GGML_OP_UNARY || ggml_get_unary_op(mid) != GGML_UNARY_OP_TANH ||
            !scale(mid->src[0], 1.0f/softcap)) return nullptr;
    return mid->src[0]->src[0];
}

struct stats {
    float rms;
    float norm;
};

inline size_t table_bytes(size_t v, size_t k) {
    return v*((k+63)/64*20 + sizeof(stats));
}

// Store codes and metadata separately so every 64-weight load is aligned.
inline stats pack_row(const float * w, int k, uint32_t * bits, ggml_fp16_t * meta) {
    double err = 0, norm = 0;
    for (int j = 0; j < k; j += group, bits += 4, meta += 2) {
        const int n = std::min(group, k-j);
        const auto limits = std::minmax_element(w+j, w+j+n);
        meta[0] = ggml_fp32_to_fp16((*limits.second - *limits.first)/3);
        meta[1] = ggml_fp32_to_fp16(*limits.first);
        const float d = ggml_fp16_to_fp32(meta[0]), z = ggml_fp16_to_fp32(meta[1]);
        std::fill_n(bits, 4, 0u);
        for (int i = 0; i < n; ++i) {
            const float a = w[j+i];
            const unsigned q = d > 0 ? unsigned(fminf(3, fmaxf(0, (a-z)/d+0.5f))) : 0;
            bits[i/16] |= q << (2*(i%16));
            const double e = double(a) - (double(d)*q + z);
            err += e*e;
            norm += double(a)*a;
        }
    }
    return {float(std::sqrt(err/k)), float(std::sqrt(norm))};
}

#ifdef __CUDACC__
#define HEAD_INLINE __host__ __device__ inline
#else
#define HEAD_INLINE inline
#endif

// For each DP4A, line up one two-bit field from each byte of a
// 16-weight word with the corresponding four signed activation bytes.
HEAD_INLINE int activation_index(int word, int byte) {
    return (word/4)*16 + word%4 + byte*4;
}

HEAD_INLINE int code_bytes(unsigned bits, int word) {
    return (bits >> (2*(word%4))) & 0x03030303;
}

// W.x - W2.x8 = (W-W2).x + W2.(x-x8). Bound ||W2|| by the
// triangle inequality, even when sigma replaces the first residual term.
HEAD_INLINE float radius(stats s, int k, float xnorm, float rel, float absolute,
                         float dx = 0, float sigma = 0) {
    const float residual = sqrtf(float(k))*s.rms;
    const float margin = sigma > 0 ? sigma*s.rms : 1.002f*residual;
    return (margin + rel*s.norm)*xnorm + (s.norm + residual)*dx + absolute*(1+s.norm);
}

HEAD_INLINE float threshold(float lower, float softcap) {
    if (softcap > 0) {
        // Preserve rounded tanh ties. Force dense fallback near zero.
        if (!(lower > softcap*1e-5f)) return -INFINITY;
        return 0.5f*fminf(softcap, lower);
    }
    return lower;
}

HEAD_INLINE bool sparse(int count) { return count > 0 && count <= cap; }
#undef HEAD_INLINE
} // namespace chonk_head
