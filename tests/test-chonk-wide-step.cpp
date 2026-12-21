// Standalone C++17 proof: fused WideResidual write + 2x RMSNorm is 0-ULP vs separate ops.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void hc_write_separate(
        const float * mix, int64_t sm1,
        const float * streams_in, const float * w, const float * update,
        float * streams_out, int64_t N) {
    for (int64_t d = 0; d < N; ++d) {
        const float s0 = streams_in[3 * d + 0];
        const float s1 = streams_in[3 * d + 1];
        const float s2 = streams_in[3 * d + 2];
        const float u  = update[d];
        streams_out[3 * d + 0] = mix[0 * sm1 + 0] * s0 + mix[0 * sm1 + 1] * s1 + mix[0 * sm1 + 2] * s2 + w[0] * u;
        streams_out[3 * d + 1] = mix[1 * sm1 + 0] * s0 + mix[1 * sm1 + 1] * s1 + mix[1 * sm1 + 2] * s2 + w[1] * u;
        streams_out[3 * d + 2] = mix[2 * sm1 + 0] * s0 + mix[2 * sm1 + 1] * s1 + mix[2 * sm1 + 2] * s2 + w[2] * u;
    }
}

static void hc_read_rms_separate(
        const float * weights, const float * streams, const float * norm_w,
        float * dst, int ncols, int n_tokens, float eps) {
    for (int row = 0; row < n_tokens; ++row) {
        const float * s_row = streams + (int64_t) row * ncols * 3;
        float * d_row = dst + (int64_t) row * ncols;
        float tmp = 0.0f;
        std::vector<float> vals((size_t) ncols);
        for (int c = 0; c < ncols; ++c) {
            const float v = weights[0] * s_row[3 * c + 0] + weights[1] * s_row[3 * c + 1] + weights[2] * s_row[3 * c + 2];
            vals[(size_t) c] = v;
            tmp += v * v;
        }
        const float scale = 1.0f / std::sqrt(tmp / (float) ncols + eps);
        for (int c = 0; c < ncols; ++c) {
            d_row[c] = (scale * vals[(size_t) c]) * norm_w[c];
        }
    }
}

static void hc_wide_step_fused(
        const float * mix, int64_t sm1,
        const float * streams_in, const float * w, const float * update,
        float * streams_out,
        const float * rw0, const float * nw0, float * out0, float eps0,
        const float * rw1, const float * nw1, float * out1, float eps1,
        int ncols, int n_tokens) {
    for (int row = 0; row < n_tokens; ++row) {
        float tmp0 = 0.0f, tmp1 = 0.0f;
        std::vector<float> vals0((size_t) ncols), vals1((size_t) ncols);
        for (int c = 0; c < ncols; ++c) {
            const int64_t d = (int64_t) row * ncols + c;
            const float s0 = streams_in[3 * d + 0];
            const float s1 = streams_in[3 * d + 1];
            const float s2 = streams_in[3 * d + 2];
            const float u  = update[d];
            const float o0 = mix[0 * sm1 + 0] * s0 + mix[0 * sm1 + 1] * s1 + mix[0 * sm1 + 2] * s2 + w[0] * u;
            const float o1 = mix[1 * sm1 + 0] * s0 + mix[1 * sm1 + 1] * s1 + mix[1 * sm1 + 2] * s2 + w[1] * u;
            const float o2 = mix[2 * sm1 + 0] * s0 + mix[2 * sm1 + 1] * s1 + mix[2 * sm1 + 2] * s2 + w[2] * u;
            streams_out[3 * d + 0] = o0;
            streams_out[3 * d + 1] = o1;
            streams_out[3 * d + 2] = o2;
            const float v0 = rw0[0] * o0 + rw0[1] * o1 + rw0[2] * o2;
            const float v1 = rw1[0] * o0 + rw1[1] * o1 + rw1[2] * o2;
            vals0[(size_t) c] = v0;
            vals1[(size_t) c] = v1;
            tmp0 += v0 * v0;
            tmp1 += v1 * v1;
        }
        const float scale0 = 1.0f / std::sqrt(tmp0 / (float) ncols + eps0);
        const float scale1 = 1.0f / std::sqrt(tmp1 / (float) ncols + eps1);
        for (int c = 0; c < ncols; ++c) {
            out0[(int64_t) row * ncols + c] = (scale0 * vals0[(size_t) c]) * nw0[c];
            out1[(int64_t) row * ncols + c] = (scale1 * vals1[(size_t) c]) * nw1[c];
        }
    }
}

static uint32_t fbits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static int check_eq(const char * tag, const float * a, const float * b, int64_t n) {
    int mismatches = 0;
    int first = -1;
    for (int64_t i = 0; i < n; ++i) {
        if (fbits(a[i]) != fbits(b[i])) {
            if (first < 0) {
                first = (int) i;
            }
            ++mismatches;
        }
    }
    if (mismatches) {
        std::printf("FAIL %s mismatches=%d first=%d a=%.9g b=%.9g bits %08x vs %08x\n",
                    tag, mismatches, first, a[first], b[first], fbits(a[first]), fbits(b[first]));
        return 1;
    }
    std::printf("PASS %s n=%lld 0-ULP\n", tag, (long long) n);
    return 0;
}

int main() {
    const int ncols = 3072;
    const float eps = 1e-6f;
    const int tokens_list[] = { 1, 2, 3, 4, 5, 6, 7, 8, 32 };
    int fails = 0;

    float mix[9];
    float w[3] = { 0.25f, -0.5f, 0.75f };
    float rw0[3] = { 0.2f, 0.3f, 0.5f };
    float rw1[3] = { 0.6f, -0.1f, 0.5f };
    for (int i = 0; i < 9; ++i) {
        mix[i] = 0.05f * (float) (i + 1) - 0.2f;
    }
    const int64_t sm1 = 3;

    std::vector<float> nw0((size_t) ncols), nw1((size_t) ncols);
    for (int c = 0; c < ncols; ++c) {
        nw0[(size_t) c] = 0.5f + 0.001f * (float) (c % 17);
        nw1[(size_t) c] = 0.7f - 0.001f * (float) (c % 13);
    }

    for (int T : tokens_list) {
        const int64_t N = (int64_t) ncols * T;
        std::vector<float> streams_in((size_t) (3 * N));
        std::vector<float> update((size_t) N);
        for (int64_t i = 0; i < 3 * N; ++i) {
            streams_in[(size_t) i] = std::sin(0.013f * (float) i) * 0.8f;
        }
        for (int64_t i = 0; i < N; ++i) {
            update[(size_t) i] = std::cos(0.017f * (float) i) * 0.6f;
        }

        std::vector<float> st_sep((size_t) (3 * N)), st_fus((size_t) (3 * N));
        std::vector<float> o0_sep((size_t) N), o1_sep((size_t) N);
        std::vector<float> o0_fus((size_t) N), o1_fus((size_t) N);

        hc_write_separate(mix, sm1, streams_in.data(), w, update.data(), st_sep.data(), N);
        hc_read_rms_separate(rw0, st_sep.data(), nw0.data(), o0_sep.data(), ncols, T, eps);
        hc_read_rms_separate(rw1, st_sep.data(), nw1.data(), o1_sep.data(), ncols, T, eps);

        hc_wide_step_fused(mix, sm1, streams_in.data(), w, update.data(), st_fus.data(),
                           rw0, nw0.data(), o0_fus.data(), eps,
                           rw1, nw1.data(), o1_fus.data(), eps,
                           ncols, T);

        char tag[64];
        std::snprintf(tag, sizeof(tag), "T=%d streams", T);
        fails += check_eq(tag, st_sep.data(), st_fus.data(), 3 * N);
        std::snprintf(tag, sizeof(tag), "T=%d read0", T);
        fails += check_eq(tag, o0_sep.data(), o0_fus.data(), N);
        std::snprintf(tag, sizeof(tag), "T=%d read1", T);
        fails += check_eq(tag, o1_sep.data(), o1_fus.data(), N);

        // Row invariance: each token row of a T-batch must match an independent T=1 run.
        for (int row = 0; row < T; ++row) {
            std::vector<float> st1_in(streams_in.begin() + row * ncols * 3, streams_in.begin() + (row + 1) * ncols * 3);
            std::vector<float> u1(update.begin() + row * ncols, update.begin() + (row + 1) * ncols);
            std::vector<float> st1((size_t) (3 * ncols)), r0((size_t) ncols), r1((size_t) ncols);
            hc_wide_step_fused(mix, sm1, st1_in.data(), w, u1.data(), st1.data(),
                               rw0, nw0.data(), r0.data(), eps,
                               rw1, nw1.data(), r1.data(), eps,
                               ncols, 1);
            std::snprintf(tag, sizeof(tag), "T=%d row=%d streams", T, row);
            fails += check_eq(tag, st_fus.data() + row * ncols * 3, st1.data(), 3 * ncols);
            std::snprintf(tag, sizeof(tag), "T=%d row=%d read0", T, row);
            fails += check_eq(tag, o0_fus.data() + row * ncols, r0.data(), ncols);
            std::snprintf(tag, sizeof(tag), "T=%d row=%d read1", T, row);
            fails += check_eq(tag, o1_fus.data() + row * ncols, r1.data(), ncols);
        }
    }

    if (fails) {
        std::printf("UNIT TEST FAILED (%d checks)\n", fails);
        return 1;
    }
    std::printf("UNIT TEST PASSED: fused WideResidual + 2x RMSNorm is 0-ULP vs separate ops for T=1..8 and T=32\n");
    return 0;
}
