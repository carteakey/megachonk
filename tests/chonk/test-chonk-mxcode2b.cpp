// Lane 4 (v30-aeons): MXCode_2B (d=4, K=256, 2.0625 BPE) standalone C++17 CPU verification tests.
// Self-contained: depends only on src/chonk/mxcode-2b.h and standard C++17 headers.

#include "chonk/mxcode-2b.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace chonk;

namespace {

int g_checks = 0;
int g_failed = 0;

void check_fail(const char * expr, const char * file, int line) {
    std::fprintf(stderr, "FAIL: %s (%s:%d)\n", expr, file, line);
    ++g_failed;
}

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        check_fail(#cond, __FILE__, __LINE__); \
    } \
} while (0)

uint64_t next_u64(uint64_t & s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}

float rand_uniform(uint64_t & s) {
    const uint64_t r = next_u64(s) >> 40;
    return static_cast<float>(r) * (1.0f / 16777216.0f);
}

float rand_normal(uint64_t & s, float sigma) {
    // Box-Muller deterministic Gaussian
    const float u1 = std::max(1e-7f, rand_uniform(s));
    const float u2 = rand_uniform(s);
    const float mag = std::sqrt(-2.0f * std::log(u1));
    return sigma * mag * std::cos(6.2831853071795864769f * u2);
}

double dot_f64(const float * a, const float * b, int32_t n) {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return s;
}

void test_layout_alignment_and_bpe() {
    CHECK(sizeof(mxcode2b_qblock) == 135168);
    CHECK(alignof(mxcode2b_qblock) == 4096);
    CHECK(sizeof(mxcode2b_qblock) % 4096 == 0);
    CHECK(sizeof(mxcode2b_qblock) % 128 == 0);
    CHECK(sizeof(mxcode2b_qblock) % 64 == 0);
    CHECK(offsetof(mxcode2b_qblock, codebook) == 0);
    CHECK(offsetof(mxcode2b_qblock, super_scales) == 1024);
    CHECK(offsetof(mxcode2b_qblock, micro_scales) == 2048);
    CHECK(offsetof(mxcode2b_qblock, codes) == 4096);

    const double bpe = mxcode2b_bpe();
    CHECK(std::fabs(bpe - 2.0625) < 1e-12);
    CHECK(bpe <= 2.15);
    CHECK(bpe >= 2.06 && bpe <= 2.12);

    // Verify heap allocation via std::vector honors 4 KB alignment (C++17 over-aligned new)
    std::vector<mxcode2b_qblock> qbs(2);
    CHECK((reinterpret_cast<uintptr_t>(&qbs[0]) % 4096u) == 0u);
    CHECK((reinterpret_cast<uintptr_t>(&qbs[1]) % 4096u) == 0u);
    CHECK((reinterpret_cast<uintptr_t>(&qbs[0].codes[0]) % 4096u) == 0u);
    CHECK(mxcode2b_num_qblocks(512, 1024) == 1u);
    CHECK(mxcode2b_num_qblocks(513, 1025) == 4u);
    CHECK(mxcode2b_num_qblocks(0, 1024) == 0u);
}

void test_fp16_conversion() {
    CHECK(mxcode2b_f32_to_fp16(0.0f) == 0x0000u);
    CHECK(mxcode2b_f32_to_fp16(-0.0f) == 0x8000u);
    CHECK(mxcode2b_f32_to_fp16(1.0f) == 0x3C00u);
    CHECK(mxcode2b_f32_to_fp16(-2.0f) == 0xC000u);
    CHECK(mxcode2b_f32_to_fp16(65504.0f) == 0x7BFFu);
    CHECK(mxcode2b_fp16_to_f32(0x3C00u) == 1.0f);
    CHECK(mxcode2b_fp16_to_f32(0xC000u) == -2.0f);
    CHECK(mxcode2b_fp16_to_f32(0x7BFFu) == 65504.0f);

    // Subnormal round-trip: smallest positive FP16 subnormal is 2^-24
    const float tiny = std::ldexp(1.0f, -24);
    const uint16_t tiny_h = mxcode2b_f32_to_fp16(tiny);
    CHECK(tiny_h == 0x0001u);
    CHECK(mxcode2b_fp16_to_f32(tiny_h) == tiny);

    // Every int8 codebook level in [-127, 127] converts cleanly and idempotently
    for (int32_t q = -127; q <= 127; ++q) {
        const float decoded = mxcode2b_decode_cb_coord(static_cast<int8_t>(q));
        const uint16_t h1 = mxcode2b_f32_to_fp16(decoded);
        const float decoded2 = mxcode2b_fp16_to_f32(h1);
        CHECK(decoded == decoded2);
        CHECK(std::fabs(decoded - static_cast<float>(q) / 127.0f) < 6e-4f);
    }
    CHECK(mxcode2b_decode_cb_coord(0) == 0.0f);
    CHECK(mxcode2b_decode_cb_coord(127) == 1.0f);
    CHECK(mxcode2b_decode_cb_coord(-127) == -1.0f);
}

void test_pack_unpack_bit_exactness() {
    // Build a deterministic 256-entry codebook where every entry is a unique well-separated 4D grid point.
    // 4 values per axis {-127, -42, 42, 127} -> 4^4 = 256 unique vectors!
    constexpr int8_t levels[4] = { -127, -42, 42, 127 };
    std::vector<mxcode2b_qblock> orig_vec(1);
    mxcode2b_qblock & orig = orig_vec[0];
    std::memset(&orig, 0, sizeof(orig));

    for (int32_t k = 0; k < MXCODE2B_CODEBOOK_SIZE; ++k) {
        orig.codebook[k][0] = levels[(k >> 0) & 3];
        orig.codebook[k][1] = levels[(k >> 2) & 3];
        orig.codebook[k][2] = levels[(k >> 4) & 3];
        orig.codebook[k][3] = levels[(k >> 6) & 3];
    }

    // Populate 64 active rows (exercising partial-QBlock tail rows 64..511 as zeros)
    // and all 1024 cols. Ensure each row has at least one +-127 peak per active micro-block so
    // the exact scale recovers bit-for-bit!
    constexpr int32_t N = 64;
    constexpr int32_t K = 1024;
    uint64_t rng = 0xCAFEBABE12345678ULL;

    for (int32_t r = 0; r < N; ++r) {
        if (r == 7) {
            // Leave row 7 all-zero to test zero-row exactness
            orig.super_scales[r] = 0;
            continue;
        }
        // Choose exact power-of-two FP16 super-scale
        const float super_f = std::ldexp(1.0f, (r % 5) - 2);
        orig.super_scales[r] = mxcode2b_f32_to_fp16(super_f);
        for (int32_t g = 0; g < MXCODE2B_ROW_MICROS; ++g) {
            // Make group 0 hit max scale 255 so row_max == super_f exactly
            const uint8_t ms = (g == 0) ? 255u : static_cast<uint8_t>(64u + ((r * 17 + g * 53) % 192));
            orig.micro_scales[r * MXCODE2B_ROW_MICROS + g] = ms;
            for (int32_t cw = 0; cw < 64; ++cw) {
                // Force first codeword of each micro-block to entry 255 = (+127,+127,+127,+127)
                // so grp_max == eff_scale exactly and super_scale/micro_scale recover bit-identically!
                const uint8_t code = (cw == 0) ? 255u : static_cast<uint8_t>(next_u64(rng) & 0xFFu);
                orig.codes[r * MXCODE2B_ROW_CODEWORDS + g * 64 + cw] = code;
            }
        }
    }

    // Dequantize all N rows
    std::vector<float> W_deq(static_cast<size_t>(N) * static_cast<size_t>(K), 0.0f);
    for (int32_t r = 0; r < N; ++r) {
        mxcode2b_dequantize_row(orig_vec.data(), N, K, r, W_deq.data() + static_cast<size_t>(r) * K);
    }

    // Verify zero row stays exact zero
    for (int32_t c = 0; c < K; ++c) {
        CHECK(W_deq[static_cast<size_t>(7) * K + c] == 0.0f);
    }

    // Re-pack using the exact same codebook and verify 100% bit-exact recovery
    std::vector<mxcode2b_qblock> repacked_vec(1);
    mxcode2b_pack_qblock_with_codebook(W_deq.data(), N, K, K, orig.codebook, &repacked_vec[0]);
    const mxcode2b_qblock & repacked = repacked_vec[0];

    CHECK(std::memcmp(orig.codebook, repacked.codebook, sizeof(orig.codebook)) == 0);
    CHECK(std::memcmp(orig.super_scales, repacked.super_scales, sizeof(orig.super_scales)) == 0);
    CHECK(std::memcmp(orig.micro_scales, repacked.micro_scales, sizeof(orig.micro_scales)) == 0);
    CHECK(std::memcmp(orig.codes, repacked.codes, sizeof(orig.codes)) == 0);

    // Re-dequantize and verify bit-identical floats
    std::vector<float> W_deq2(static_cast<size_t>(N) * static_cast<size_t>(K), 0.0f);
    for (int32_t r = 0; r < N; ++r) {
        mxcode2b_dequantize_row(repacked_vec.data(), N, K, r, W_deq2.data() + static_cast<size_t>(r) * K);
    }
    CHECK(std::memcmp(W_deq.data(), W_deq2.data(), W_deq.size() * sizeof(float)) == 0);
}

void test_quantize_and_dequant_vs_vecdot_parity(int32_t N, int32_t K, uint64_t seed) {
    uint64_t rng = seed;
    std::vector<float> W_orig(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (size_t i = 0; i < W_orig.size(); ++i) {
        W_orig[i] = rand_normal(rng, 0.05f);
    }
    // Inject one zero row if N > 5 to test sparsity edge case
    if (N > 5) {
        std::memset(W_orig.data() + static_cast<size_t>(5) * K, 0, static_cast<size_t>(K) * sizeof(float));
    }

    const size_t n_qb = mxcode2b_num_qblocks(N, K);
    std::vector<mxcode2b_qblock> qblocks(n_qb);
    mxcode2b_quantize_matrix(W_orig.data(), N, K, qblocks.data(), /*lloyd_iters=*/8, seed ^ 0x1234ULL);

    // Measure quantization quality (cosine similarity and relative RMSE)
    std::vector<float> W_deq(static_cast<size_t>(N) * static_cast<size_t>(K), 0.0f);
    for (int32_t r = 0; r < N; ++r) {
        mxcode2b_dequantize_row(qblocks.data(), N, K, r, W_deq.data() + static_cast<size_t>(r) * K);
    }

    double dot_ow = 0.0;
    double norm_o2 = 0.0;
    double norm_d2 = 0.0;
    double err2 = 0.0;
    for (size_t i = 0; i < W_orig.size(); ++i) {
        const double o = static_cast<double>(W_orig[i]);
        const double d = static_cast<double>(W_deq[i]);
        dot_ow += o * d;
        norm_o2 += o * o;
        norm_d2 += d * d;
        const double diff = o - d;
        err2 += diff * diff;
    }
    const double cos_sim = dot_ow / std::sqrt(norm_o2 * norm_d2);
    const double rel_rmse = std::sqrt(err2 / norm_o2);
    CHECK(cos_sim > 0.94);
    CHECK(rel_rmse < 0.35);

    // Parity test: mxcode2b_dequantize_row + FP64 dot vs mxcode2b_vec_dot_f32
    std::vector<float> x(static_cast<size_t>(K));
    for (int32_t k = 0; k < K; ++k) {
        x[k] = rand_normal(rng, 1.0f);
    }

    double max_abs_err = 0.0;
    for (int32_t r = 0; r < N; ++r) {
        const double ref = dot_f64(W_deq.data() + static_cast<size_t>(r) * K, x.data(), K);
        const float got = mxcode2b_vec_dot_f32(qblocks.data(), N, K, r, x.data());
        const double err = std::fabs(static_cast<double>(got) - ref);
        if (err > max_abs_err) {
            max_abs_err = err;
        }
    }
    std::printf("  [%dx%d] qblocks=%zu cos=%.5f rel_rmse=%.5f vec_dot_max_abs_err=%.3e\n",
                N, K, n_qb, cos_sim, rel_rmse, max_abs_err);
    CHECK(max_abs_err < 1e-4);
}

void test_multitoken_gemv(int32_t N, int32_t K, uint64_t seed) {
    uint64_t rng = seed;
    std::vector<float> W_orig(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (size_t i = 0; i < W_orig.size(); ++i) {
        W_orig[i] = rand_normal(rng, 0.04f);
    }

    const size_t n_qb = mxcode2b_num_qblocks(N, K);
    std::vector<mxcode2b_qblock> qblocks(n_qb);
    mxcode2b_quantize_matrix(W_orig.data(), N, K, qblocks.data(), /*lloyd_iters=*/6, seed ^ 0x55AAULL);

    std::vector<float> W_deq(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (int32_t r = 0; r < N; ++r) {
        mxcode2b_dequantize_row(qblocks.data(), N, K, r, W_deq.data() + static_cast<size_t>(r) * K);
    }

    constexpr int32_t kTokens[3] = { 1, 4, 16 };
    for (int32_t T : kTokens) {
        std::vector<float> X(static_cast<size_t>(T) * static_cast<size_t>(K));
        for (size_t i = 0; i < X.size(); ++i) {
            X[i] = rand_normal(rng, 1.0f);
        }

        std::vector<float> Y_got(static_cast<size_t>(T) * static_cast<size_t>(N), 0.0f);
        mxcode2b_gemv_f32(qblocks.data(), N, K, T, X.data(), Y_got.data());

        double max_abs_err = 0.0;
        double dot_orig = 0.0;
        double norm_orig2 = 0.0;
        double norm_got2 = 0.0;

        for (int32_t t = 0; t < T; ++t) {
            const float * xt = X.data() + static_cast<size_t>(t) * K;
            for (int32_t r = 0; r < N; ++r) {
                const double ref_deq = dot_f64(W_deq.data() + static_cast<size_t>(r) * K, xt, K);
                const double ref_orig = dot_f64(W_orig.data() + static_cast<size_t>(r) * K, xt, K);
                const double got = static_cast<double>(Y_got[static_cast<size_t>(t) * N + r]);
                const double err = std::fabs(got - ref_deq);
                if (err > max_abs_err) {
                    max_abs_err = err;
                }
                dot_orig += got * ref_orig;
                norm_orig2 += ref_orig * ref_orig;
                norm_got2 += got * got;
            }
        }
        const double gemv_cos = dot_orig / std::sqrt(norm_orig2 * norm_got2);
        std::printf("  GEMV [%dx%d] T=%2d: max_abs_err=%.3e vs_fp32_cos=%.5f\n",
                    N, K, T, max_abs_err, gemv_cos);
        CHECK(max_abs_err < 1e-4);
        CHECK(gemv_cos > 0.94);
    }
}

void run_cpu_throughput_microbench() {
    constexpr int32_t N = 1024;
    constexpr int32_t K = 2048;
    const size_t n_qb = mxcode2b_num_qblocks(N, K); // 4 QBlocks = 540,672 B = 2,097,152 weights
    std::vector<mxcode2b_qblock> qblocks(n_qb);

    uint64_t rng = 0xDEADBEEFCAFE0001ULL;
    std::vector<float> W(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (size_t i = 0; i < W.size(); ++i) {
        W[i] = rand_normal(rng, 0.05f);
    }
    mxcode2b_quantize_matrix(W.data(), N, K, qblocks.data(), /*lloyd_iters=*/4, rng);

    const double weight_bytes = static_cast<double>(n_qb * sizeof(mxcode2b_qblock));
    constexpr int32_t kTokens[3] = { 1, 4, 16 };

    std::printf("  CPU Microbenchmark (W=[%d,%d], %zu QBlocks, %.1f KB, %.4f BPE):\n",
                N, K, n_qb, weight_bytes / 1024.0, mxcode2b_bpe());

    for (int32_t T : kTokens) {
        std::vector<float> X(static_cast<size_t>(T) * static_cast<size_t>(K), 0.125f);
        std::vector<float> Y(static_cast<size_t>(T) * static_cast<size_t>(N), 0.0f);

        // Warmup
        mxcode2b_gemv_f32(qblocks.data(), N, K, T, X.data(), Y.data());

        const int32_t iters = (T == 1) ? 40 : (T == 4 ? 20 : 8);
        const auto t0 = std::chrono::steady_clock::now();
        for (int32_t it = 0; it < iters; ++it) {
            mxcode2b_gemv_f32(qblocks.data(), N, K, T, X.data(), Y.data());
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        const double ms_per_call = (elapsed_s * 1000.0) / static_cast<double>(iters);
        const double eff_gbs = (weight_bytes * static_cast<double>(iters)) / (elapsed_s * 1e9);
        const double ops = 2.0 * static_cast<double>(N) * static_cast<double>(K) * static_cast<double>(T);
        const double gops = (ops * static_cast<double>(iters)) / (elapsed_s * 1e9);

        // Prevent dead-code elimination
        double checksum = 0.0;
        for (float v : Y) {
            checksum += static_cast<double>(v);
        }
        CHECK(std::isfinite(checksum));
        std::printf("    T=%2d: %.3f ms/call | weight_bw=%.2f GB/s | %.2f GOPS\n",
                    T, ms_per_call, eff_gbs, gops);
    }
}

} // namespace

int main() {
    std::printf("test-chonk-mxcode2b: starting MXCode_2B verification (exact BPE=%.4f)\n", mxcode2b_bpe());
    test_layout_alignment_and_bpe();
    test_fp16_conversion();
    test_pack_unpack_bit_exactness();
    test_quantize_and_dequant_vs_vecdot_parity(512, 1024, 0x1111222233334444ULL);
    test_quantize_and_dequant_vs_vecdot_parity(73, 516, 0x5555666677778888ULL);
    test_quantize_and_dequant_vs_vecdot_parity(600, 1536, 0x9999AAAABBBBCCCCULL);
    test_multitoken_gemv(512, 2048, 0x2026122400000001ULL);
    test_multitoken_gemv(600, 1536, 0x2026122400000002ULL);
    run_cpu_throughput_microbench();

    if (g_failed != 0) {
        std::fprintf(stderr, "test-chonk-mxcode2b: FAILED (%d/%d checks failed)\n", g_failed, g_checks);
        return 1;
    }
    std::printf("test-chonk-mxcode2b: ALL %d CHECKS PASSED\n", g_checks);
    return 0;
}
