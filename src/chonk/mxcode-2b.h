#pragma once

// Lane 4 (v30-aeons): MXCode_2B (d=4, K=256, 2.0625 BPE, 1 KB codebook LUT per QBlock).
// Pure C++17 header-only host+device block layout + CPU reference quant/pack/dequant/vec_dot/GEMV.
// Zero Blackwell FP4 hardware dependency: designed for native Ampere sm_86 shared-memory LUT decode
// and 4 KB NVMe Direct I/O alignment.
//
// Exact MXCode_2B QBlock byte math (alignas(4096), zero padding bytes):
//   Vector dimension d              = 4        (4 weights per 1-byte codeword = 2.000000 BPE)
//   Codebook cardinality K_cb       = 256      (8-bit codeword index)
//   Micro-block scale group G       = 256      (64 codewords per micro-scale, matches QK_K=256)
//   QBlock tile geometry            = 512 x 1024 = 524,288 weights per QBlock
//
//   Offset      0 ..   1023 (  1,024 B): int8_t   codebook[256][4]    (1 KB LUT; 0.015625 BPE)
//   Offset   1024 ..   2047 (  1,024 B): uint16_t super_scales[512]   (1 KB fp16; 0.015625 BPE)
//   Offset   2048 ..   4095 (  2,048 B): uint8_t  micro_scales[2048]  (2 KB u8;   0.031250 BPE)
//   Offset   4096 .. 135167 (131,072 B): uint8_t  codes[131072]       (128 KB;    2.000000 BPE)
//   -------------------------------------------------------------------------------------------
//   Total sizeof(mxcode2b_qblock)   = 135,168 bytes = 33 * 4,096 bytes (exact 4 KB NVMe aligned)
//                                                   = 1,056 * 128 bytes (exact Ampere coalesced)
//                                                   = 2,112 * 64 bytes  (exact CPU cacheline)
//   Exact Bits Per Element (BPE)    = (135,168 * 8) / 524,288 = 1,081,344 / 524,288 = 2.0625 BPE.
//
// Dequantization formula for local row r in [0, 512), local col c in [0, 1024):
//   cw    = c >> 2
//   lane  = c & 3
//   g     = c >> 8   (micro-block index in [0, 4))
//   code  = codes[r * 256 + cw]
//   D     = fp16_to_f32(super_scales[r])
//   m     = float(micro_scales[r * 4 + g]) * (1.0f / 255.0f)
//   cb    = fp16_to_f32(f32_to_fp16(float(codebook[code][lane]) * (1.0f / 127.0f)))
//   w     = (D * m) * cb
//
// Matrix layout for W [N, K] (row-major in K):
//   n_rb = (N + 511) / 512, n_kb = (K + 1023) / 1024.
//   QBlocks are stored in row-block-major order: qblocks[rb * n_kb + kb].
//   Tail rows (row >= N) and tail cols (col >= K) inside boundary QBlocks are zero-padded.
//
// GEMV layout for W [N, K] * x [K, T] -> y [N, T] (T in [1, 16]):
//   x[t * K + k] (each token t is contiguous along K),
//   y[t * N + row] (each token t is contiguous along N).

#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef __CUDACC__
#  include <algorithm>
#  include <cmath>
#  include <limits>
#  include <vector>
#  if defined(__AVX2__)
#    include <immintrin.h>
#  endif
#endif

#ifdef __CUDACC__
#  define CHONK_MXCODE2B_HD __host__ __device__ __forceinline__
#else
#  define CHONK_MXCODE2B_HD inline
#endif

namespace chonk {

constexpr int32_t MXCODE2B_DIM              = 4;
constexpr int32_t MXCODE2B_CODEBOOK_SIZE    = 256;
constexpr int32_t MXCODE2B_MICRO_SIZE       = 256;
constexpr int32_t MXCODE2B_QBLOCK_ROWS      = 512;
constexpr int32_t MXCODE2B_QBLOCK_COLS      = 1024;
constexpr int32_t MXCODE2B_ROW_CODEWORDS    = MXCODE2B_QBLOCK_COLS / MXCODE2B_DIM;        // 256
constexpr int32_t MXCODE2B_ROW_MICROS       = MXCODE2B_QBLOCK_COLS / MXCODE2B_MICRO_SIZE; // 4
constexpr int32_t MXCODE2B_QBLOCK_WEIGHTS   = MXCODE2B_QBLOCK_ROWS * MXCODE2B_QBLOCK_COLS; // 524288
constexpr int32_t MXCODE2B_QBLOCK_CODEWORDS = MXCODE2B_QBLOCK_ROWS * MXCODE2B_ROW_CODEWORDS; // 131072
constexpr int32_t MXCODE2B_NVME_PAGE_BYTES  = 4096;
constexpr int32_t MXCODE2B_MAX_GEMV_TOKENS  = 16;

constexpr float MXCODE2B_INV_127 = 1.0f / 127.0f;
constexpr float MXCODE2B_INV_255 = 1.0f / 255.0f;

struct alignas(4096) mxcode2b_qblock {
    int8_t   codebook[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM];
    uint16_t super_scales[MXCODE2B_QBLOCK_ROWS];
    uint8_t  micro_scales[MXCODE2B_QBLOCK_ROWS * MXCODE2B_ROW_MICROS];
    uint8_t  codes[MXCODE2B_QBLOCK_CODEWORDS];
};

static_assert(sizeof(mxcode2b_qblock) == 135168, "mxcode2b_qblock must be exact 33 * 4096 = 135168 bytes");
static_assert(alignof(mxcode2b_qblock) == 4096, "mxcode2b_qblock must be 4 KB NVMe Direct I/O aligned");
static_assert(sizeof(mxcode2b_qblock) % MXCODE2B_NVME_PAGE_BYTES == 0, "QBlock must be 4 KB page multiple");
static_assert(sizeof(mxcode2b_qblock) % 128 == 0, "QBlock must be 128-byte Ampere cacheline aligned");
static_assert(sizeof(mxcode2b_qblock) % 64 == 0, "QBlock must be 64-byte CPU cacheline aligned");
static_assert(offsetof(mxcode2b_qblock, codebook) == 0, "codebook offset must be 0");
static_assert(offsetof(mxcode2b_qblock, super_scales) == 1024, "super_scales offset must be 1024");
static_assert(offsetof(mxcode2b_qblock, micro_scales) == 2048, "micro_scales offset must be 2048");
static_assert(offsetof(mxcode2b_qblock, codes) == 4096, "codes offset must be 4096");
static_assert(sizeof(mxcode2b_qblock) * 8ULL * 10000ULL == 20625ULL * static_cast<uint64_t>(MXCODE2B_QBLOCK_WEIGHTS),
              "Exact BPE must be 2.0625");

constexpr double MXCODE2B_EXACT_BPE =
    (static_cast<double>(sizeof(mxcode2b_qblock)) * 8.0) / static_cast<double>(MXCODE2B_QBLOCK_WEIGHTS);

CHONK_MXCODE2B_HD double mxcode2b_bpe() {
    return MXCODE2B_EXACT_BPE;
}

CHONK_MXCODE2B_HD int32_t mxcode2b_num_row_blocks(int32_t N) {
    return N > 0 ? (N + MXCODE2B_QBLOCK_ROWS - 1) / MXCODE2B_QBLOCK_ROWS : 0;
}

CHONK_MXCODE2B_HD int32_t mxcode2b_num_col_blocks(int32_t K) {
    return K > 0 ? (K + MXCODE2B_QBLOCK_COLS - 1) / MXCODE2B_QBLOCK_COLS : 0;
}

CHONK_MXCODE2B_HD size_t mxcode2b_num_qblocks(int32_t N, int32_t K) {
    return static_cast<size_t>(mxcode2b_num_row_blocks(N)) *
           static_cast<size_t>(mxcode2b_num_col_blocks(K));
}

// Bit-exact IEEE-754 binary16 <-> binary32 conversion (round-to-nearest-even).
// Matches Ampere __float2half_rn / __half2float bit-for-bit on all finite inputs.
CHONK_MXCODE2B_HD uint16_t mxcode2b_f32_to_fp16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;

    // NaN or Inf
    if (abs_bits >= 0x7F800000u) {
        if (abs_bits > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u | ((abs_bits >> 13) & 0x01FFu));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Clamp overflow above max finite FP16 (65504.0f -> 0x7BFF) to Inf per IEEE-754 RNE
    if (abs_bits >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Subnormal or underflow in FP16 (exp < -14, i.e., float exp < 113 -> 0x38800000)
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp = abs_bits >> 23;
        const uint32_t mant = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 113u - exp; // in [1, 11]
        // Round-to-nearest-even at bit (shift + 13)
        const uint32_t rshift = shift + 13u;
        const uint32_t half_ulp = 1u << (rshift - 1u);
        const uint32_t lsb = (mant >> rshift) & 1u;
        const uint32_t rounded = (mant + (half_ulp - 1u) + lsb) >> rshift;
        return static_cast<uint16_t>(sign | rounded);
    }

    // Normal FP16 with round-to-nearest-even
    const uint32_t exp = (abs_bits >> 23) - 112u;
    const uint32_t mant = abs_bits & 0x007FFFFFu;
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rounded = mant + 0x00000FFFu + lsb;
    if (rounded & 0x00800000u) {
        const uint32_t new_exp = exp + 1u;
        if (new_exp >= 31u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | (new_exp << 10));
    }
    return static_cast<uint16_t>(sign | (exp << 10) | (rounded >> 13));
}

CHONK_MXCODE2B_HD float mxcode2b_fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            // Normalize subnormal FP16
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

// Convert one int8 codebook coordinate in [-127, 127] through IEEE-754 FP16 to match
// the Ampere sm_86 shared-memory half2 LUT bit-for-bit.
CHONK_MXCODE2B_HD float mxcode2b_decode_cb_coord(int8_t q) {
    const float raw = static_cast<float>(q) * MXCODE2B_INV_127;
    return mxcode2b_fp16_to_f32(mxcode2b_f32_to_fp16(raw));
}

CHONK_MXCODE2B_HD void mxcode2b_unpack_lut_f32(
        const mxcode2b_qblock & qb,
        float lut[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM]) {
    for (int32_t k = 0; k < MXCODE2B_CODEBOOK_SIZE; ++k) {
        lut[k][0] = mxcode2b_decode_cb_coord(qb.codebook[k][0]);
        lut[k][1] = mxcode2b_decode_cb_coord(qb.codebook[k][1]);
        lut[k][2] = mxcode2b_decode_cb_coord(qb.codebook[k][2]);
        lut[k][3] = mxcode2b_decode_cb_coord(qb.codebook[k][3]);
    }
}

#ifndef __CUDACC__

namespace detail {

inline uint64_t mxcode2b_xorshift64(uint64_t & state) {
    uint64_t x = state ? state : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

inline double mxcode2b_rand_unit(uint64_t & state) {
    const uint64_t r = mxcode2b_xorshift64(state) >> 11;
    return static_cast<double>(r) * (1.0 / 9007199254740992.0);
}

inline int8_t mxcode2b_f32_to_cb_i8(float v) {
    const float clamped = std::max(-1.0f, std::min(1.0f, v));
    const int32_t q = static_cast<int32_t>(std::lrintf(clamped * 127.0f));
    return static_cast<int8_t>(std::max(-127, std::min(127, q)));
}

inline uint8_t mxcode2b_find_nearest_4d(
        const float v[4],
        const float lut[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM]) {
    float best_dist = std::numeric_limits<float>::infinity();
    uint8_t best_idx = 0;
    const float v0 = v[0];
    const float v1 = v[1];
    const float v2 = v[2];
    const float v3 = v[3];

    for (int32_t k = 0; k < MXCODE2B_CODEBOOK_SIZE; ++k) {
        const float d0 = v0 - lut[k][0];
        const float d1 = v1 - lut[k][1];
        const float d2 = v2 - lut[k][2];
        const float d3 = v3 - lut[k][3];
        const float dist = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        if (dist < best_dist) {
            best_dist = dist;
            best_idx = static_cast<uint8_t>(k);
        }
    }
    return best_idx;
}

inline void mxcode2b_compute_scales_and_normalize(
        const float * src,
        int32_t rows,
        int32_t cols,
        int32_t ld,
        mxcode2b_qblock * dst,
        std::vector<float> & norm_vecs) {
    const int32_t active_rows = std::max(0, std::min(rows, MXCODE2B_QBLOCK_ROWS));
    const int32_t active_cols = std::max(0, std::min(cols, MXCODE2B_QBLOCK_COLS));

    std::memset(dst->super_scales, 0, sizeof(dst->super_scales));
    std::memset(dst->micro_scales, 0, sizeof(dst->micro_scales));
    norm_vecs.assign(static_cast<size_t>(MXCODE2B_QBLOCK_WEIGHTS), 0.0f);

    for (int32_t r = 0; r < active_rows; ++r) {
        const float * row_ptr = src + static_cast<size_t>(r) * static_cast<size_t>(ld);
        float row_max = 0.0f;
        for (int32_t c = 0; c < active_cols; ++c) {
            const float a = std::fabs(row_ptr[c]);
            if (a > row_max) {
                row_max = a;
            }
        }
        if (!(row_max > 0.0f)) {
            continue;
        }
        // Clamp row super-scale to max finite FP16 (65504.0f)
        const float row_scale_in = std::min(row_max, 65504.0f);
        const uint16_t super_h = mxcode2b_f32_to_fp16(row_scale_in);
        dst->super_scales[r] = super_h;
        const float super_f = mxcode2b_fp16_to_f32(super_h);
        if (!(super_f > 0.0f)) {
            dst->super_scales[r] = 0;
            continue;
        }

        for (int32_t g = 0; g < MXCODE2B_ROW_MICROS; ++g) {
            const int32_t c0 = g * MXCODE2B_MICRO_SIZE;
            if (c0 >= active_cols) {
                break;
            }
            const int32_t c1 = std::min(c0 + MXCODE2B_MICRO_SIZE, active_cols);
            float grp_max = 0.0f;
            for (int32_t c = c0; c < c1; ++c) {
                const float a = std::fabs(row_ptr[c]);
                if (a > grp_max) {
                    grp_max = a;
                }
            }
            if (!(grp_max > 0.0f)) {
                dst->micro_scales[r * MXCODE2B_ROW_MICROS + g] = 0;
                continue;
            }
            int32_t m_int = static_cast<int32_t>(std::lrintf((grp_max / super_f) * 255.0f));
            m_int = std::max(1, std::min(255, m_int));
            dst->micro_scales[r * MXCODE2B_ROW_MICROS + g] = static_cast<uint8_t>(m_int);

            const float eff_scale = super_f * (static_cast<float>(m_int) * MXCODE2B_INV_255);
            const float inv_scale = 1.0f / eff_scale;
            float * out_row = norm_vecs.data() + static_cast<size_t>(r) * static_cast<size_t>(MXCODE2B_QBLOCK_COLS);
            for (int32_t c = c0; c < c1; ++c) {
                out_row[c] = std::max(-1.0f, std::min(1.0f, row_ptr[c] * inv_scale));
            }
        }
    }
}

} // namespace detail

// Train a 256-entry 4D codebook (1 KB int8 LUT) using deterministic k-means++ seeding
// followed by Lloyd iterations. Entry 0 is anchored at (0, 0, 0, 0) for exact-zero representation.
inline void mxcode2b_train_codebook_4d(
        const float * norm_vecs,
        size_t n_vecs,
        int8_t codebook[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM],
        int32_t lloyd_iters = 8,
        uint64_t seed = 0x517CC1B727220A95ULL) {
    // Subsample up to 4096 non-zero 4D vectors evenly so CPU quantization stays fast and deterministic.
    constexpr size_t kMaxTrainSamples = 4096;
    std::vector<float> samples;
    samples.reserve(kMaxTrainSamples * 4);

    if (n_vecs > 0 && norm_vecs != nullptr) {
        const size_t stride = std::max<size_t>(1, n_vecs / kMaxTrainSamples);
        for (size_t i = 0; i < n_vecs && (samples.size() / 4) < kMaxTrainSamples; i += stride) {
            const float * v = norm_vecs + i * 4;
            const float mag2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
            if (mag2 > 1e-12f) {
                samples.push_back(v[0]);
                samples.push_back(v[1]);
                samples.push_back(v[2]);
                samples.push_back(v[3]);
            }
        }
    }

    const size_t n_samples = samples.size() / 4;
    float centers[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM];
    std::memset(centers, 0, sizeof(centers));

    if (n_samples == 0) {
        std::memset(codebook, 0, sizeof(int8_t) * MXCODE2B_CODEBOOK_SIZE * MXCODE2B_DIM);
        return;
    }

    uint64_t rng = seed;

    // Entry 0 is fixed at zero vector (0, 0, 0, 0) for exact zero padding and sparse zeros.
    // Remaining entries 1..255 are seeded via deterministic k-means++.
    std::vector<float> min_d2(n_samples, std::numeric_limits<float>::infinity());
    for (size_t s = 0; s < n_samples; ++s) {
        const float * v = samples.data() + s * 4;
        min_d2[s] = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    }

    for (int32_t k = 1; k < MXCODE2B_CODEBOOK_SIZE; ++k) {
        double sum_d2 = 0.0;
        for (size_t s = 0; s < n_samples; ++s) {
            sum_d2 += static_cast<double>(min_d2[s]);
        }

        size_t chosen = 0;
        if (sum_d2 > 1e-12) {
            const double target = detail::mxcode2b_rand_unit(rng) * sum_d2;
            double acc = 0.0;
            chosen = n_samples - 1;
            for (size_t s = 0; s < n_samples; ++s) {
                acc += static_cast<double>(min_d2[s]);
                if (acc >= target) {
                    chosen = s;
                    break;
                }
            }
        } else {
            chosen = static_cast<size_t>(detail::mxcode2b_xorshift64(rng) % n_samples);
        }

        const float * cv = samples.data() + chosen * 4;
        centers[k][0] = cv[0];
        centers[k][1] = cv[1];
        centers[k][2] = cv[2];
        centers[k][3] = cv[3];

        for (size_t s = 0; s < n_samples; ++s) {
            const float * v = samples.data() + s * 4;
            const float d0 = v[0] - centers[k][0];
            const float d1 = v[1] - centers[k][1];
            const float d2 = v[2] - centers[k][2];
            const float d3 = v[3] - centers[k][3];
            const float dist = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            if (dist < min_d2[s]) {
                min_d2[s] = dist;
            }
        }
    }

    // Lloyd refinement iterations
    std::vector<uint8_t> assign(n_samples, 0);
    double sum_c[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM];
    uint32_t counts[MXCODE2B_CODEBOOK_SIZE];

    for (int32_t iter = 0; iter < lloyd_iters; ++iter) {
        std::memset(sum_c, 0, sizeof(sum_c));
        std::memset(counts, 0, sizeof(counts));

        for (size_t s = 0; s < n_samples; ++s) {
            const float * v = samples.data() + s * 4;
            const uint8_t best = detail::mxcode2b_find_nearest_4d(v, centers);
            assign[s] = best;
            counts[best] += 1;
            sum_c[best][0] += static_cast<double>(v[0]);
            sum_c[best][1] += static_cast<double>(v[1]);
            sum_c[best][2] += static_cast<double>(v[2]);
            sum_c[best][3] += static_cast<double>(v[3]);
        }

        // Keep entry 0 anchored at exact zero
        centers[0][0] = 0.0f;
        centers[0][1] = 0.0f;
        centers[0][2] = 0.0f;
        centers[0][3] = 0.0f;

        for (int32_t k = 1; k < MXCODE2B_CODEBOOK_SIZE; ++k) {
            if (counts[k] > 0u) {
                const double inv_cnt = 1.0 / static_cast<double>(counts[k]);
                centers[k][0] = static_cast<float>(sum_c[k][0] * inv_cnt);
                centers[k][1] = static_cast<float>(sum_c[k][1] * inv_cnt);
                centers[k][2] = static_cast<float>(sum_c[k][2] * inv_cnt);
                centers[k][3] = static_cast<float>(sum_c[k][3] * inv_cnt);
            }
        }
    }

    // Quantize centroids to symmetric int8 in [-127, 127]
    codebook[0][0] = 0;
    codebook[0][1] = 0;
    codebook[0][2] = 0;
    codebook[0][3] = 0;
    for (int32_t k = 1; k < MXCODE2B_CODEBOOK_SIZE; ++k) {
        codebook[k][0] = detail::mxcode2b_f32_to_cb_i8(centers[k][0]);
        codebook[k][1] = detail::mxcode2b_f32_to_cb_i8(centers[k][1]);
        codebook[k][2] = detail::mxcode2b_f32_to_cb_i8(centers[k][2]);
        codebook[k][3] = detail::mxcode2b_f32_to_cb_i8(centers[k][3]);
    }
}

// Pack one QBlock (up to 512 x 1024 weights) using a caller-supplied 1 KB int8 codebook.
inline void mxcode2b_pack_qblock_with_codebook(
        const float * src,
        int32_t rows,
        int32_t cols,
        int32_t ld,
        const int8_t codebook[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM],
        mxcode2b_qblock * dst) {
    std::memcpy(dst->codebook, codebook, sizeof(dst->codebook));

    std::vector<float> norm_vecs;
    detail::mxcode2b_compute_scales_and_normalize(src, rows, cols, ld, dst, norm_vecs);

    float lut[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM];
    mxcode2b_unpack_lut_f32(*dst, lut);

    std::memset(dst->codes, 0, sizeof(dst->codes));
    const int32_t active_rows = std::max(0, std::min(rows, MXCODE2B_QBLOCK_ROWS));
    const int32_t active_cw   = (std::max(0, std::min(cols, MXCODE2B_QBLOCK_COLS)) + MXCODE2B_DIM - 1) / MXCODE2B_DIM;

    for (int32_t r = 0; r < active_rows; ++r) {
        if (dst->super_scales[r] == 0) {
            continue;
        }
        const float * row_norm = norm_vecs.data() + static_cast<size_t>(r) * static_cast<size_t>(MXCODE2B_QBLOCK_COLS);
        uint8_t * row_codes = dst->codes + static_cast<size_t>(r) * static_cast<size_t>(MXCODE2B_ROW_CODEWORDS);
        for (int32_t cw = 0; cw < active_cw; ++cw) {
            const int32_t g = cw >> 6; // 64 codewords per micro-block
            if (dst->micro_scales[r * MXCODE2B_ROW_MICROS + g] == 0) {
                row_codes[cw] = 0;
                continue;
            }
            row_codes[cw] = detail::mxcode2b_find_nearest_4d(row_norm + cw * 4, lut);
        }
    }
}

// Quantize one QBlock (up to 512 x 1024 weights) via k-means++ + Lloyd training and codebook packing.
inline void mxcode2b_quantize_qblock(
        const float * src,
        int32_t rows,
        int32_t cols,
        int32_t ld,
        mxcode2b_qblock * dst,
        int32_t lloyd_iters = 8,
        uint64_t seed = 0x517CC1B727220A95ULL) {
    std::vector<float> norm_vecs;
    detail::mxcode2b_compute_scales_and_normalize(src, rows, cols, ld, dst, norm_vecs);

    const int32_t active_rows = std::max(0, std::min(rows, MXCODE2B_QBLOCK_ROWS));
    const size_t active_vecs = static_cast<size_t>(active_rows) * static_cast<size_t>(MXCODE2B_ROW_CODEWORDS);
    mxcode2b_train_codebook_4d(norm_vecs.data(), active_vecs, dst->codebook, lloyd_iters, seed);

    float lut[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM];
    mxcode2b_unpack_lut_f32(*dst, lut);

    std::memset(dst->codes, 0, sizeof(dst->codes));
    const int32_t active_cw = (std::max(0, std::min(cols, MXCODE2B_QBLOCK_COLS)) + MXCODE2B_DIM - 1) / MXCODE2B_DIM;

    for (int32_t r = 0; r < active_rows; ++r) {
        if (dst->super_scales[r] == 0) {
            continue;
        }
        const float * row_norm = norm_vecs.data() + static_cast<size_t>(r) * static_cast<size_t>(MXCODE2B_QBLOCK_COLS);
        uint8_t * row_codes = dst->codes + static_cast<size_t>(r) * static_cast<size_t>(MXCODE2B_ROW_CODEWORDS);
        for (int32_t cw = 0; cw < active_cw; ++cw) {
            const int32_t g = cw >> 6;
            if (dst->micro_scales[r * MXCODE2B_ROW_MICROS + g] == 0) {
                row_codes[cw] = 0;
                continue;
            }
            row_codes[cw] = detail::mxcode2b_find_nearest_4d(row_norm + cw * 4, lut);
        }
    }
}

// Quantize a full row-major matrix W [N, K] into dst_qblocks[n_rb * n_kb].
inline void mxcode2b_quantize_matrix(
        const float * W,
        int32_t N,
        int32_t K,
        mxcode2b_qblock * dst_qblocks,
        int32_t lloyd_iters = 8,
        uint64_t base_seed = 0x517CC1B727220A95ULL) {
    const int32_t n_rb = mxcode2b_num_row_blocks(N);
    const int32_t n_kb = mxcode2b_num_col_blocks(K);

    for (int32_t rb = 0; rb < n_rb; ++rb) {
        const int32_t r0 = rb * MXCODE2B_QBLOCK_ROWS;
        const int32_t r_cnt = std::min(MXCODE2B_QBLOCK_ROWS, N - r0);
        for (int32_t kb = 0; kb < n_kb; ++kb) {
            const int32_t c0 = kb * MXCODE2B_QBLOCK_COLS;
            const int32_t c_cnt = std::min(MXCODE2B_QBLOCK_COLS, K - c0);
            const float * tile = W + static_cast<size_t>(r0) * static_cast<size_t>(K) + static_cast<size_t>(c0);
            const uint64_t tile_seed = base_seed ^ (static_cast<uint64_t>(rb) * 0x9E3779B97F4A7C15ULL +
                                                    static_cast<uint64_t>(kb) * 0xBF58476D1CE4E5B9ULL);
            mxcode2b_quantize_qblock(tile, r_cnt, c_cnt, K,
                                     &dst_qblocks[static_cast<size_t>(rb) * static_cast<size_t>(n_kb) + static_cast<size_t>(kb)],
                                     lloyd_iters, tile_seed);
        }
    }
}

// Dequantize one row of a single QBlock using a pre-unpacked FP32 LUT.
inline void mxcode2b_dequantize_qblock_row_lut(
        const mxcode2b_qblock & qb,
        const float lut[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM],
        int32_t local_row,
        int32_t n_cols,
        float * dst_row) {
    const int32_t cols = std::max(0, std::min(n_cols, MXCODE2B_QBLOCK_COLS));
    const float super_f = mxcode2b_fp16_to_f32(qb.super_scales[local_row]);
    if (super_f == 0.0f) {
        std::memset(dst_row, 0, static_cast<size_t>(cols) * sizeof(float));
        return;
    }
    const uint8_t * row_codes = qb.codes + static_cast<size_t>(local_row) * static_cast<size_t>(MXCODE2B_ROW_CODEWORDS);
    const uint8_t * row_micros = qb.micro_scales + static_cast<size_t>(local_row) * static_cast<size_t>(MXCODE2B_ROW_MICROS);

    for (int32_t g = 0; g < MXCODE2B_ROW_MICROS; ++g) {
        const int32_t c0 = g * MXCODE2B_MICRO_SIZE;
        if (c0 >= cols) {
            break;
        }
        const int32_t c1 = std::min(c0 + MXCODE2B_MICRO_SIZE, cols);
        const float eff_scale = super_f * (static_cast<float>(row_micros[g]) * MXCODE2B_INV_255);
        if (eff_scale == 0.0f) {
            std::memset(dst_row + c0, 0, static_cast<size_t>(c1 - c0) * sizeof(float));
            continue;
        }

        int32_t c = c0;
        for (; c + 4 <= c1; c += 4) {
            const uint8_t code = row_codes[c >> 2];
            const float * cv = lut[code];
            dst_row[c + 0] = eff_scale * cv[0];
            dst_row[c + 1] = eff_scale * cv[1];
            dst_row[c + 2] = eff_scale * cv[2];
            dst_row[c + 3] = eff_scale * cv[3];
        }
        if (c < c1) {
            const uint8_t code = row_codes[c >> 2];
            const float * cv = lut[code];
            for (int32_t d = 0; c + d < c1; ++d) {
                dst_row[c + d] = eff_scale * cv[d];
            }
        }
    }
}

// Dequantize one full row `row` (length K) of an MXCode_2B matrix W [N, K].
inline void mxcode2b_dequantize_row(
        const mxcode2b_qblock * qblocks,
        int32_t N,
        int32_t K,
        int32_t row,
        float * dst_row) {
    if (row < 0 || row >= N || K <= 0) {
        return;
    }
    const int32_t rb = row / MXCODE2B_QBLOCK_ROWS;
    const int32_t local_row = row - rb * MXCODE2B_QBLOCK_ROWS;
    const int32_t n_kb = mxcode2b_num_col_blocks(K);

    alignas(32) float lut[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM];
    for (int32_t kb = 0; kb < n_kb; ++kb) {
        const mxcode2b_qblock & qb = qblocks[static_cast<size_t>(rb) * static_cast<size_t>(n_kb) + static_cast<size_t>(kb)];
        const int32_t c0 = kb * MXCODE2B_QBLOCK_COLS;
        const int32_t n_cols = std::min(MXCODE2B_QBLOCK_COLS, K - c0);
        mxcode2b_unpack_lut_f32(qb, lut);
        mxcode2b_dequantize_qblock_row_lut(qb, lut, local_row, n_cols, dst_row + c0);
    }
}

// Dot product of one QBlock row against x[0..n_cols) using a pre-unpacked FP32 LUT.
// Uses AVX2 + FMA when compiled with AVX2 enabled, and clean scalar fallback otherwise.
inline float mxcode2b_vec_dot_qblock_row_lut(
        const mxcode2b_qblock & qb,
        const float lut[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM],
        int32_t local_row,
        int32_t n_cols,
        const float * x) {
    const int32_t cols = std::max(0, std::min(n_cols, MXCODE2B_QBLOCK_COLS));
    const float super_f = mxcode2b_fp16_to_f32(qb.super_scales[local_row]);
    if (super_f == 0.0f) {
        return 0.0f;
    }
    const uint8_t * row_codes = qb.codes + static_cast<size_t>(local_row) * static_cast<size_t>(MXCODE2B_ROW_CODEWORDS);
    const uint8_t * row_micros = qb.micro_scales + static_cast<size_t>(local_row) * static_cast<size_t>(MXCODE2B_ROW_MICROS);

    float total = 0.0f;
    for (int32_t g = 0; g < MXCODE2B_ROW_MICROS; ++g) {
        const int32_t c0 = g * MXCODE2B_MICRO_SIZE;
        if (c0 >= cols) {
            break;
        }
        const int32_t c1 = std::min(c0 + MXCODE2B_MICRO_SIZE, cols);
        const float eff_scale = super_f * (static_cast<float>(row_micros[g]) * MXCODE2B_INV_255);
        if (eff_scale == 0.0f) {
            continue;
        }

        float grp_sum = 0.0f;
        int32_t c = c0;

#if defined(__AVX2__)
        __m256 acc256 = _mm256_setzero_ps();
        for (; c + 8 <= c1; c += 8) {
            const uint8_t code0 = row_codes[c >> 2];
            const uint8_t code1 = row_codes[(c >> 2) + 1];
            const __m128 lo = _mm_loadu_ps(lut[code0]);
            const __m128 hi = _mm_loadu_ps(lut[code1]);
            const __m256 wv = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
            const __m256 xv = _mm256_loadu_ps(x + c);
#  if defined(__FMA__) || defined(_MSC_VER)
            acc256 = _mm256_fmadd_ps(wv, xv, acc256);
#  else
            acc256 = _mm256_add_ps(acc256, _mm256_mul_ps(wv, xv));
#  endif
        }
        const __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(acc256), _mm256_extractf128_ps(acc256, 1));
        const __m128 shuf = _mm_movehdup_ps(sum128);
        const __m128 sums = _mm_add_ps(sum128, shuf);
        const __m128 shuf2 = _mm_movehl_ps(sums, sums);
        grp_sum += _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
#endif

        for (; c + 4 <= c1; c += 4) {
            const uint8_t code = row_codes[c >> 2];
            const float * cv = lut[code];
            const float * xp = x + c;
            grp_sum += cv[0] * xp[0] + cv[1] * xp[1] + cv[2] * xp[2] + cv[3] * xp[3];
        }
        if (c < c1) {
            const uint8_t code = row_codes[c >> 2];
            const float * cv = lut[code];
            for (int32_t d = 0; c + d < c1; ++d) {
                grp_sum += cv[d] * x[c + d];
            }
        }
        total += eff_scale * grp_sum;
    }
    return total;
}

// Compute dot(W[row, 0..K), x[0..K)) directly on compressed MXCode_2B QBlocks.
inline float mxcode2b_vec_dot_f32(
        const mxcode2b_qblock * qblocks,
        int32_t N,
        int32_t K,
        int32_t row,
        const float * x) {
    if (row < 0 || row >= N || K <= 0) {
        return 0.0f;
    }
    const int32_t rb = row / MXCODE2B_QBLOCK_ROWS;
    const int32_t local_row = row - rb * MXCODE2B_QBLOCK_ROWS;
    const int32_t n_kb = mxcode2b_num_col_blocks(K);

    alignas(32) float lut[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM];
    float total = 0.0f;
    for (int32_t kb = 0; kb < n_kb; ++kb) {
        const mxcode2b_qblock & qb = qblocks[static_cast<size_t>(rb) * static_cast<size_t>(n_kb) + static_cast<size_t>(kb)];
        const int32_t c0 = kb * MXCODE2B_QBLOCK_COLS;
        const int32_t n_cols = std::min(MXCODE2B_QBLOCK_COLS, K - c0);
        mxcode2b_unpack_lut_f32(qb, lut);
        total += mxcode2b_vec_dot_qblock_row_lut(qb, lut, local_row, n_cols, x + c0);
    }
    return total;
}

// CPU reference GEMV: y [N, T] = W [N, K] * x [K, T] (T >= 1).
// Unpacks each QBlock's 1 KB codebook into an L1-hot FP32 LUT once and reuses it
// across all rows in that QBlock and all T tokens.
inline void mxcode2b_gemv_f32(
        const mxcode2b_qblock * qblocks,
        int32_t N,
        int32_t K,
        int32_t T,
        const float * x,
        float * y) {
    if (N <= 0 || K <= 0 || T <= 0) {
        return;
    }
    std::memset(y, 0, static_cast<size_t>(N) * static_cast<size_t>(T) * sizeof(float));

    const int32_t n_rb = mxcode2b_num_row_blocks(N);
    const int32_t n_kb = mxcode2b_num_col_blocks(K);

    alignas(32) float lut[MXCODE2B_CODEBOOK_SIZE][MXCODE2B_DIM];
    for (int32_t rb = 0; rb < n_rb; ++rb) {
        const int32_t r0 = rb * MXCODE2B_QBLOCK_ROWS;
        const int32_t r_cnt = std::min(MXCODE2B_QBLOCK_ROWS, N - r0);
        for (int32_t kb = 0; kb < n_kb; ++kb) {
            const mxcode2b_qblock & qb =
                qblocks[static_cast<size_t>(rb) * static_cast<size_t>(n_kb) + static_cast<size_t>(kb)];
            const int32_t c0 = kb * MXCODE2B_QBLOCK_COLS;
            const int32_t n_cols = std::min(MXCODE2B_QBLOCK_COLS, K - c0);
            mxcode2b_unpack_lut_f32(qb, lut);

            for (int32_t lr = 0; lr < r_cnt; ++lr) {
                const int32_t row = r0 + lr;
                for (int32_t t = 0; t < T; ++t) {
                    const float * xt = x + static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(c0);
                    y[static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(row)] +=
                        mxcode2b_vec_dot_qblock_row_lut(qb, lut, lr, n_cols, xt);
                }
            }
        }
    }
}

#endif // !__CUDACC__

} // namespace chonk
