#include "chonk-runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(_M_X64) || defined(__x86_64__)
#include "chonk_avx512_mxfp4_cold.hpp"
#define GGML_COMMON_DECL_CPP
#include "../../ggml/src/ggml-common.h"
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif

bool chonk_a03_avx512_available() {
    // The Q8_1 path also uses F16C and FMA on both SIMD targets.
    constexpr unsigned required = (1u << 29) | (1u << 12);
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 1);
    if ((regs[2] & required) != required) { return false; }
#elif defined(__GNUC__) || defined(__clang__)
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & required) != required) { return false; }
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
#if defined(_MSC_VER)
    int info1[4] = {};
    __cpuid(info1, 1);
    if ((info1[2] & (1 << 27)) == 0) {
        return false; // OSXSAVE disabled
    }
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xe6ull) != 0xe6ull) {
        return false; // OS does not save AVX-512 ZMM/opmask state
    }
    int info7[4] = {};
    __cpuidex(info7, 7, 0);
    const bool avx512f  = (info7[1] & (1 << 16)) != 0;
    const bool avx512bw = (info7[1] & (1 << 30)) != 0;
    return avx512f && avx512bw;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
#else
    return false;
#endif
#elif defined(__AVX2__)
#if defined(_MSC_VER)
    int info1[4] = {};
    __cpuid(info1, 1);
    if ((info1[2] & (1 << 27)) == 0 || (_xgetbv(0) & 0x6ull) != 0x6ull) {
        return false;
    }
    int info7[4] = {};
    __cpuidex(info7, 7, 0);
    return (info7[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
#else
    return false;
#endif
}

static inline uint16_t chonk_f32_to_f16_rn(float f) {
    return (uint16_t) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0);
}

static inline float chonk_f16_to_f32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

void chonk_q8_1_quantize_row(const float * x, void * dst, int64_t n) {
    auto * out = static_cast<uint8_t *>(dst);
    for (; n > 0; n -= 32, x += 32, out += sizeof(block_q8_1)) {
        __m256 peak = _mm256_setzero_ps();
        for (int i = 0; i < 32; i += 8) {
            peak = _mm256_max_ps(peak, _mm256_andnot_ps(_mm256_set1_ps(-0.f), _mm256_loadu_ps(x + i)));
        }
        float peaks[8];
        _mm256_storeu_ps(peaks, peak);
        const float d = *std::max_element(peaks, peaks + 8) / 127.f;
        block_q8_1 b = {};
        int sum = 0;
        // A nonzero subnormal maximum can also underflow to a zero divisor.
        if (d > 0.f) {
            for (int i = 0; i < 32; i += 8) {
                float q[8];
                _mm256_storeu_ps(q, _mm256_div_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(d)));
                for (int j = 0; j < 8; ++j) {
                    b.qs[i+j] = (int8_t) std::clamp(std::round(q[j]), -128.f, 127.f);
                    sum += b.qs[i+j];
                }
            }
        }
        b.data.data.d = chonk_f32_to_f16_rn(d);
        b.data.data.s = chonk_f32_to_f16_rn(d * sum);
        memcpy(out, &b, sizeof(b));
    }
}

// One warp per row, two lanes per block (VDR_MXFP4_Q8_1_MMVQ = 2).
float chonk_mxfp4_q8_1_dot(const void * weights, const void * input, int64_t n) {
    const auto * w = static_cast<const uint8_t *>(weights);
    const auto * q = static_cast<const uint8_t *>(input);
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    float lanes[32] = {};
    for (int64_t k = 0; k < n/32; ++k, w += sizeof(block_mxfp4), q += sizeof(block_q8_1)) {
        const __m128i packed = _mm_loadu_si128((const __m128i *) (w + 1));
        const __m256i bits = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
        const __m256i vals = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut),
                                                 _mm256_and_si256(bits, _mm256_set1_epi8(15)));
        const __m256i act = _mm256_loadu_si256((const __m256i *) (q + 4));
#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m512i pairs = _mm512_madd_epi16(_mm512_cvtepi8_epi16(vals), _mm512_cvtepi8_epi16(act));
        const __m256i sums = _mm256_add_epi32(_mm512_castsi512_si256(pairs), _mm512_extracti64x4_epi64(pairs, 1));
        const __m128i parts = _mm_hadd_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
#else
        const __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(act), _mm256_sign_epi8(vals, act));
        const __m256i sums = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
        const __m128i parts = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
#endif
        const __m128i dot = _mm_hadd_epi32(parts, parts);
        const uint32_t bits_e = w[0] ? uint32_t(w[0]) << 23 : 0x00400000u;
        float scale;
        uint16_t half;
        memcpy(&scale, &bits_e, sizeof(scale));
        memcpy(&half, q, sizeof(half));
        scale = (scale * 0.5f) * chonk_f16_to_f32(half);
        const int i = (k % 16) * 2;
        lanes[i]   = std::fma(scale, (float) _mm_cvtsi128_si32(dot), lanes[i]);
        lanes[i+1] = std::fma(scale, (float) _mm_extract_epi32(dot, 1), lanes[i+1]);
    }
    for (int step = 16; step; step >>= 1) {
        for (int i = 0; i < step; ++i) {
            lanes[i] += lanes[i + step];
        }
    }
    return lanes[0];
}

namespace {
inline float apply_up_act(float v, float clamp, float inv_c) {
    if (v <= 0.0f) {
        return 0.0f;
    }
    if (clamp > 0.0f) {
        v = std::tanh(v * inv_c) * clamp;
    }
    return v * v;
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
// Zen 5 AVX-512 v2: single 128-bit weight load + single cvtepu8_epi32 per 32-weight MXFP4 block,
// fused scale on M=1, and 2-row activation reuse across M={1,2,4,8} (24 ZMM regs max, 0 spills).
inline void dot_mx_m1_2rows(
        const uint8_t * p0, const uint8_t * p1, const float * x, int k, float & out0, float & out1) {
    const __m512 lut = _mm512_setr_ps(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (int i = 0; i < k; i += 32, p0 += 17, p1 += 17) {
        const __m512 xl = _mm512_loadu_ps(x + i);
        const __m512 xh = _mm512_loadu_ps(x + i + 16);

        const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 1)));
        const __m512 lo0 = _mm512_permutexvar_ps(b0, lut);
        const __m512 hi0 = _mm512_permutexvar_ps(_mm512_srli_epi32(b0, 4), lut);
        const __m512 pr0 = _mm512_fmadd_ps(hi0, xh, _mm512_mul_ps(lo0, xl));
        acc0 = _mm512_fmadd_ps(pr0, _mm512_set1_ps(chonk_pipe::mx_scale(*p0)), acc0);

        const __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 1)));
        const __m512 lo1 = _mm512_permutexvar_ps(b1, lut);
        const __m512 hi1 = _mm512_permutexvar_ps(_mm512_srli_epi32(b1, 4), lut);
        const __m512 pr1 = _mm512_fmadd_ps(hi1, xh, _mm512_mul_ps(lo1, xl));
        acc1 = _mm512_fmadd_ps(pr1, _mm512_set1_ps(chonk_pipe::mx_scale(*p1)), acc1);
    }
    out0 = _mm512_reduce_add_ps(acc0);
    out1 = _mm512_reduce_add_ps(acc1);
}

template<int M>
inline void dot_mx_mN_2rows(
        const uint8_t * p0, const uint8_t * p1, const float * const * x_ptrs, int k, float * out0, float * out1) {
    const __m512 lut = _mm512_setr_ps(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    __m512 a0[M], a1[M];
    for (int m = 0; m < M; ++m) {
        a0[m] = _mm512_setzero_ps();
        a1[m] = _mm512_setzero_ps();
    }
    for (int i = 0; i < k; i += 32, p0 += 17, p1 += 17) {
        const __m512 s0  = _mm512_set1_ps(chonk_pipe::mx_scale(*p0));
        const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 1)));
        const __m512 lo0 = _mm512_permutexvar_ps(b0, lut);
        const __m512 hi0 = _mm512_permutexvar_ps(_mm512_srli_epi32(b0, 4), lut);

        const __m512 s1  = _mm512_set1_ps(chonk_pipe::mx_scale(*p1));
        const __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 1)));
        const __m512 lo1 = _mm512_permutexvar_ps(b1, lut);
        const __m512 hi1 = _mm512_permutexvar_ps(_mm512_srli_epi32(b1, 4), lut);

        for (int m = 0; m < M; ++m) {
            const __m512 xl = _mm512_loadu_ps(x_ptrs[m] + i);
            const __m512 xh = _mm512_loadu_ps(x_ptrs[m] + i + 16);
            // Preserve exact M=1 rounding order so M=1..8 are bit-for-bit identical (B1-02 batch invariance).
            const __m512 pr0 = _mm512_fmadd_ps(hi0, xh, _mm512_mul_ps(lo0, xl));
            a0[m] = _mm512_fmadd_ps(pr0, s0, a0[m]);
            const __m512 pr1 = _mm512_fmadd_ps(hi1, xh, _mm512_mul_ps(lo1, xl));
            a1[m] = _mm512_fmadd_ps(pr1, s1, a1[m]);
        }
    }
    for (int m = 0; m < M; ++m) {
        out0[m] = _mm512_reduce_add_ps(a0[m]);
        out1[m] = _mm512_reduce_add_ps(a1[m]);
    }
}

template<int M>
inline void dot_mx_ptrs(const uint8_t * p, const float * const * x_ptrs, int k, float * result) {
    const __m512 lut = _mm512_setr_ps(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    __m512 a[M];
    for (int m = 0; m < M; ++m) {
        a[m] = _mm512_setzero_ps();
    }
    for (int i = 0; i < k; i += 32, p += 17) {
        const __m512 s  = _mm512_set1_ps(chonk_pipe::mx_scale(*p));
        const __m512i bi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 1)));
        const __m512 lo = _mm512_permutexvar_ps(bi, lut);
        const __m512 hi = _mm512_permutexvar_ps(_mm512_srli_epi32(bi, 4), lut);
        for (int m = 0; m < M; ++m) {
            const __m512 xl = _mm512_loadu_ps(x_ptrs[m] + i);
            const __m512 xh = _mm512_loadu_ps(x_ptrs[m] + i + 16);
            const __m512 pr = _mm512_fmadd_ps(hi, xh, _mm512_mul_ps(lo, xl));
            a[m] = _mm512_fmadd_ps(pr, s, a[m]);
        }
    }
    for (int m = 0; m < M; ++m) {
        result[m] = _mm512_reduce_add_ps(a[m]);
    }
}
#else
template<int M>
inline void dot_mx_ptrs(const uint8_t * p, const float * const * x_ptrs, int k, float * result) {
    using chonk_pipe::V;
    using chonk_pipe::lanes;
    using chonk_pipe::mx_scale;
    using chonk_pipe::mx16;
    using chonk_pipe::load;
    using chonk_pipe::mac;
    using chonk_pipe::sum;

    V a[M]{}, b[M]{};
    for (int i = 0; i < k; i += 32, p += 17) {
        const float scale = mx_scale(*p);
        for (int j = 0; j < 16; j += lanes) {
            const V lo = mx16<false>(p + 1 + j, scale);
            const V hi = mx16<true>(p + 1 + j, scale);
            for (int m = 0; m < M; ++m) {
                a[m] = mac(lo, load(x_ptrs[m] + i + j),      a[m]);
                b[m] = mac(hi, load(x_ptrs[m] + i + j + 16), b[m]);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        result[m] = sum(a[m]) + sum(b[m]);
    }
}
#endif

template<int M>
inline void run_up_tile(const uint8_t * w_exp, size_t nb1, int32_t row0, int32_t row1, int32_t n_in,
                        float clamp, float inv_c, const float * const * x_ptrs, float * const * h_ptrs) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    int32_t r = row0;
    if constexpr (M == 1) {
        for (; r + 1 < row1; r += 2) {
            float u0, u1;
            dot_mx_m1_2rows(w_exp + (size_t) r * nb1, w_exp + (size_t) (r + 1) * nb1, x_ptrs[0], n_in, u0, u1);
            h_ptrs[0][r]     = apply_up_act(u0, clamp, inv_c);
            h_ptrs[0][r + 1] = apply_up_act(u1, clamp, inv_c);
        }
    } else {
        for (; r + 1 < row1; r += 2) {
            float u0[M], u1[M];
            dot_mx_mN_2rows<M>(w_exp + (size_t) r * nb1, w_exp + (size_t) (r + 1) * nb1, x_ptrs, n_in, u0, u1);
            for (int m = 0; m < M; ++m) {
                h_ptrs[m][r]     = apply_up_act(u0[m], clamp, inv_c);
                h_ptrs[m][r + 1] = apply_up_act(u1[m], clamp, inv_c);
            }
        }
    }
    for (; r < row1; ++r) {
        float u[M];
        dot_mx_ptrs<M>(w_exp + (size_t) r * nb1, x_ptrs, n_in, u);
        for (int m = 0; m < M; ++m) {
            h_ptrs[m][r] = apply_up_act(u[m], clamp, inv_c);
        }
    }
#else
    for (int32_t r = row0; r < row1; ++r) {
        float u[M];
        dot_mx_ptrs<M>(w_exp + (size_t) r * nb1, x_ptrs, n_in, u);
        for (int m = 0; m < M; ++m) {
            h_ptrs[m][r] = apply_up_act(u[m], clamp, inv_c);
        }
    }
#endif
}

template<int M>
inline void run_dn_tile(const uint8_t * w_exp, size_t nb1, int32_t row0, int32_t row1, int32_t n_ff,
                        const float * const * h_ptrs, float * const * out_ptrs) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    int32_t r = row0;
    if constexpr (M == 1) {
        for (; r + 1 < row1; r += 2) {
            float v0, v1;
            dot_mx_m1_2rows(w_exp + (size_t) r * nb1, w_exp + (size_t) (r + 1) * nb1, h_ptrs[0], n_ff, v0, v1);
            out_ptrs[0][r]     = v0;
            out_ptrs[0][r + 1] = v1;
        }
    } else {
        for (; r + 1 < row1; r += 2) {
            float v0[M], v1[M];
            dot_mx_mN_2rows<M>(w_exp + (size_t) r * nb1, w_exp + (size_t) (r + 1) * nb1, h_ptrs, n_ff, v0, v1);
            for (int m = 0; m < M; ++m) {
                out_ptrs[m][r]     = v0[m];
                out_ptrs[m][r + 1] = v1[m];
            }
        }
    }
    for (; r < row1; ++r) {
        float v[M];
        dot_mx_ptrs<M>(w_exp + (size_t) r * nb1, h_ptrs, n_ff, v);
        for (int m = 0; m < M; ++m) {
            out_ptrs[m][r] = v[m];
        }
    }
#else
    for (int32_t r = row0; r < row1; ++r) {
        float v[M];
        dot_mx_ptrs<M>(w_exp + (size_t) r * nb1, h_ptrs, n_ff, v);
        for (int m = 0; m < M; ++m) {
            out_ptrs[m][r] = v[m];
        }
    }
#endif
}
} // namespace

void chonk_a03_cold_up_chunk(
        const uint8_t * w_exp, size_t nb1,
        int32_t row0, int32_t row1, int32_t n_in, float clamp,
        int32_t m, const float * const * x_ptrs, float * const * h_ptrs) {
    const float inv_c = clamp > 0.0f ? 1.0f / clamp : 0.0f;
    int32_t i = 0;
    while (i < m) {
        const int32_t left = m - i;
        if (left >= 8)      { run_up_tile<8>(w_exp, nb1, row0, row1, n_in, clamp, inv_c, x_ptrs + i, h_ptrs + i); i += 8; }
        else if (left >= 4) { run_up_tile<4>(w_exp, nb1, row0, row1, n_in, clamp, inv_c, x_ptrs + i, h_ptrs + i); i += 4; }
        else if (left >= 2) { run_up_tile<2>(w_exp, nb1, row0, row1, n_in, clamp, inv_c, x_ptrs + i, h_ptrs + i); i += 2; }
        else                { run_up_tile<1>(w_exp, nb1, row0, row1, n_in, clamp, inv_c, x_ptrs + i, h_ptrs + i); i += 1; }
    }
}

void chonk_a03_cold_dn_chunk(
        const uint8_t * w_exp, size_t nb1,
        int32_t row0, int32_t row1, int32_t n_ff,
        int32_t m, const float * const * h_ptrs, float * const * out_ptrs) {
    int32_t i = 0;
    while (i < m) {
        const int32_t left = m - i;
        if (left >= 8)      { run_dn_tile<8>(w_exp, nb1, row0, row1, n_ff, h_ptrs + i, out_ptrs + i); i += 8; }
        else if (left >= 4) { run_dn_tile<4>(w_exp, nb1, row0, row1, n_ff, h_ptrs + i, out_ptrs + i); i += 4; }
        else if (left >= 2) { run_dn_tile<2>(w_exp, nb1, row0, row1, n_ff, h_ptrs + i, out_ptrs + i); i += 2; }
        else                { run_dn_tile<1>(w_exp, nb1, row0, row1, n_ff, h_ptrs + i, out_ptrs + i); i += 1; }
    }
}

// ---- Neuron-major ffn_down view for exact-zero ReLU^2 skipping (CHONK_CPU_SPARSE_DOWN=1) ----
//
// The row-major block stores weight j in the low and weight j+16 in the high nibble of byte j, and the dense kernels
// above accumulate exactly that pair in lane j. A plane therefore holds the pair (j, j+16) of one group for every
// output row, copied byte for byte, and one accumulator per lane reproduces the dense rounding order bit for bit:
// a pair with two zero activations only ever adds a zero to its lane.

void chonk_relu2_view_build(const uint8_t * w_exp, size_t nb1, int32_t n_ff, int32_t n_out, uint8_t * view) {
    for (int32_t g = 0; g < n_ff / 32; ++g, view += 17 * (size_t) n_out) {
        const uint8_t * src = w_exp + 17 * (size_t) g;
        for (int32_t r = 0; r < n_out; r += 16) {
            __m128i a[16], b[16];
            for (int i = 0; i < 16; ++i) {
                const uint8_t * blk = src + (size_t) (r + i) * nb1;
                view[r + i] = blk[0];
                a[i] = _mm_loadu_si128((const __m128i *) (blk + 1));
            }
            for (int round = 0; round < 4; ++round) { // 16x16 byte transpose
                for (int i = 0; i < 8; ++i) {
                    b[2*i]     = _mm_unpacklo_epi8(a[i], a[i + 8]);
                    b[2*i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]);
                }
                memcpy(a, b, sizeof(a));
            }
            for (int i = 0; i < 16; ++i) {
                _mm_storeu_si128((__m128i *) (view + (size_t) (i + 1) * n_out + r), a[i]);
            }
        }
    }
}

int32_t chonk_relu2_scan(const float * h, int32_t n_ff, uint16_t * pairs) {
    int32_t n = 0;
    for (int32_t g = 0; g < n_ff / 32; ++g, h += 32) {
        // NEQ_UQ keeps NaN activations, so they propagate as in the dense kernel
#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m512 zero = _mm512_setzero_ps();
        uint32_t m = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(h), zero, _CMP_NEQ_UQ) |
                     (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(h + 16), zero, _CMP_NEQ_UQ);
#else
        const __m256 zero = _mm256_setzero_ps();
        const auto ne = [&](int i) { return (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(h + i), zero, _CMP_NEQ_UQ)); };
        uint32_t m = ne(0) | ne(16) | (ne(8) | ne(24)) << 8;
#endif
        for (; m; m &= m - 1) {
#if defined(_MSC_VER)
            unsigned long p;
            _BitScanForward(&p, m);
#else
            const int p = __builtin_ctz(m);
#endif
            pairs[n++] = (uint16_t) (g * 16 + (int32_t) p);
        }
    }
    return n;
}

namespace {
// Rows [row, row + W*lanes) of one expert. W is chosen so that a full tile reads whole cache lines of each plane.
template<int W>
inline void relu2_dn_tile(const uint8_t * view, int32_t n_out, int32_t row, const float * h,
                          const uint16_t * pairs, int32_t n_pairs, float * out) {
    constexpr int AHEAD = 12;
    const size_t stride = (size_t) n_out;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 lut = _mm512_setr_ps(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m512i one = _mm512_set1_epi32(1), sub = _mm512_set1_epi32(0x200000);
    __m512 acc[16][W];
#else
    const __m256 lut = _mm256_setr_ps(0, 1, 2, 3, 4, 6, 8, 12);
    const __m256i one = _mm256_set1_epi32(1), sub = _mm256_set1_epi32(0x200000), sign = _mm256_set1_epi32(8);
    __m256 acc[16][W];
#endif
    memset(acc, 0, sizeof(acc));
    for (int32_t i = 0; i < n_pairs; ) {
        const int32_t g = pairs[i] >> 4;
        const uint8_t * grp = view + (size_t) g * 17 * stride + row;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        __m512 scale[W];
        for (int w = 0; w < W; ++w) { // mx_scale
            const __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (grp + 16*w)));
            const __m512i v = _mm512_slli_epi32(_mm512_sub_epi32(e, one), 23);
            scale[w] = _mm512_castsi512_ps(_mm512_mask_sllv_epi32(v, _mm512_cmple_epu32_mask(e, one), sub, e));
        }
#else
        __m256 scale[W];
        for (int w = 0; w < W; ++w) { // mx_scale
            const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (grp + 8*w)));
            const __m256i v = _mm256_slli_epi32(_mm256_sub_epi32(e, one), 23);
            scale[w] = _mm256_castsi256_ps(_mm256_blendv_epi8(_mm256_sllv_epi32(sub, e), v, _mm256_cmpgt_epi32(e, one)));
        }
#endif
        do {
            if (i + AHEAD < n_pairs) {
                const int32_t next = pairs[i + AHEAD];
                _mm_prefetch((const char *) (view + ((size_t) (next >> 4) * 17 + 1 + (next & 15)) * stride + row), _MM_HINT_T0);
            }
            const int p = pairs[i] & 15;
            const uint8_t * q = grp + (size_t) (1 + p) * stride;
            const float * x = h + 32 * (size_t) g + p;
#if defined(__AVX512F__) && defined(__AVX512BW__)
            const __m512 lo = _mm512_mul_ps(lut, _mm512_set1_ps(x[0]));
            const __m512 xh = _mm512_set1_ps(x[16]);
            for (int w = 0; w < W; ++w) {
                const __m512i b  = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (q + 16*w)));
                const __m512  pr = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b, 4), lut), xh, _mm512_permutexvar_ps(b, lo));
                acc[p][w] = _mm512_fmadd_ps(pr, scale[w], acc[p][w]);
            }
#else
            // lanes 0..7 are the low-nibble accumulator of the dense kernel, 8..15 the high-nibble one
            const __m256 xl = _mm256_set1_ps(x[0]);
            const __m256 xh = _mm256_set1_ps(x[16]);
            __m256 * al = acc[p & 7], * ah = acc[8 + (p & 7)];
            const auto weight = [&](__m256i n, __m256 s) {
                const __m256 sg = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(n, sign), 28));
                return _mm256_mul_ps(_mm256_xor_ps(_mm256_permutevar8x32_ps(lut, n), sg), s);
            };
            for (int w = 0; w < W; ++w) {
                const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (q + 8*w)));
                al[w] = _mm256_fmadd_ps(weight(b, scale[w]), xl, al[w]);
                ah[w] = _mm256_fmadd_ps(weight(_mm256_srli_epi32(b, 4), scale[w]), xh, ah[w]);
            }
#endif
        } while (++i < n_pairs && (pairs[i] >> 4) == g);
    }
    for (int w = 0; w < W; ++w) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
        for (int step = 8; step; step >>= 1) { // the tree of _mm512_reduce_add_ps
            for (int l = 0; l < step; ++l) {
                acc[l][w] = _mm512_add_ps(acc[l][w], acc[l + step][w]);
            }
        }
        _mm512_storeu_ps(out + row + 16*w, acc[0][w]);
#else
        const auto sum = [&](int a) { // the tree of chonk_pipe::sum
            __m256 s[4];
            for (int l = 0; l < 4; ++l) { s[l] = _mm256_add_ps(acc[a + l][w], acc[a + l + 4][w]); }
            return _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]));
        };
        _mm256_storeu_ps(out + row + 8*w, _mm256_add_ps(sum(0), sum(8)));
#endif
    }
}
} // namespace

void chonk_relu2_dn_chunk(const uint8_t * view, int32_t n_out, int32_t row0, int32_t row1,
                          const float * h, const uint16_t * pairs, int32_t n_pairs, float * out) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    constexpr int U = 1;
#else
    constexpr int U = 2;
#endif
    int32_t r = row0;
    for (; r + 64 <= row1; r += 64) { relu2_dn_tile<4*U>(view, n_out, r, h, pairs, n_pairs, out); }
    for (; r + 16 <= row1; r += 16) { relu2_dn_tile<U>(view, n_out, r, h, pairs, n_pairs, out); }
}
#else
bool chonk_a03_avx512_available() { return false; }
void chonk_q8_1_quantize_row(const float *, void *, int64_t) { std::abort(); }
float chonk_mxfp4_q8_1_dot(const void *, const void *, int64_t) { std::abort(); }
void chonk_a03_cold_up_chunk(const uint8_t *, size_t, int32_t, int32_t, int32_t, float, int32_t, const float * const *, float * const *) {}
void chonk_a03_cold_dn_chunk(const uint8_t *, size_t, int32_t, int32_t, int32_t, int32_t, const float * const *, float * const *) {}
void chonk_relu2_view_build(const uint8_t *, size_t, int32_t, int32_t, uint8_t *) { std::abort(); }
int32_t chonk_relu2_scan(const float *, int32_t, uint16_t *) { std::abort(); }
void chonk_relu2_dn_chunk(const uint8_t *, int32_t, int32_t, int32_t, const float *, const uint16_t *, int32_t, float *) { std::abort(); }
#endif
