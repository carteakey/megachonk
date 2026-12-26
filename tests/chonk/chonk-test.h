#pragma once

// Shared by test-chonk-core, test-chonk-prefill and test-chonk-cuda: the suite runner and the GDP oracle.

#include "ggml.h"
#include "ggml-chonk.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace chonk_test {

// ---- Suite runner ----

constexpr int skipped = 77; // the CTest SKIP_RETURN_CODE

struct suite {
    const char * name;
    int (*run)(int argc, char ** argv); // argv[0] is not an argument, as in main
};

// No arguments: every suite in one process. --only <suite> [args]: one suite with its own arguments, for the
// modes that need a fresh process because the code under test caches its environment.
template<size_t N>
int run_suites(const char * title, const suite (&suites)[N], int argc, char ** argv) {
    const char * only = nullptr;
    if (argc > 1) {
        if (argc > 2 && !std::strcmp(argv[1], "--only")) { only = argv[2]; }
        const bool known = only && std::any_of(suites, suites + N, [&](const suite & s) { return !std::strcmp(s.name, only); });
        if (!known) {
            std::fprintf(stderr, "usage: %s [--only <suite> [args]]\nsuites:", title);
            for (const auto & s : suites) { std::fprintf(stderr, " %s", s.name); }
            std::fprintf(stderr, "\n");
            return 2;
        }
    }
    int passed = 0, failed = 0, skips = 0;
    for (const auto & s : suites) {
        if (only && std::strcmp(s.name, only)) { continue; }
        // A failed assertion can end the process, so name the suite first.
        std::printf("[RUN ] %s\n", s.name);
        std::fflush(stdout);
        const auto start = std::chrono::steady_clock::now();
        const int rc = only ? s.run(argc - 2, argv + 2) : s.run(1, argv);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        ++(rc == 0 ? passed : rc == skipped ? skips : failed);
        std::printf("[%s] %s (%.0f ms", rc == 0 ? "PASS" : rc == skipped ? "SKIP" : "FAIL", s.name, ms);
        if (rc != 0 && rc != skipped) { std::printf(", code %d", rc); }
        std::printf(")\n");
        std::fflush(stdout);
    }
    std::printf("%s: %d passed, %d failed, %d skipped\n", title, passed, failed, skips);
    return failed ? 1 : passed ? 0 : skipped;
}

} // namespace chonk_test

// ---- Gated delta product against a scalar oracle ----

namespace chonk_test_gdp {

constexpr int D = 128, H = 24, V = 64, R = 3;
using data = std::vector<float>;

struct fixture {
    ggml_context * ctx = ggml_init({ 2*1024*1024, nullptr, true });
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_backend_buffer_t buffer = nullptr;
    std::mt19937 rng{42};

    ~fixture() {
        if (buffer) { ggml_backend_buffer_free(buffer); }
        ggml_free(ctx);
    }

    ggml_tensor * tensor(int x, int y = 1, int z = 1, int w = 1) {
        return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, x, y, z, w);
    }

    data random(ggml_tensor * x, float lo, float hi) {
        std::uniform_real_distribution<float> uniform(lo, hi);
        data result(ggml_nelements(x));
        for (float & f : result) { f = uniform(rng); }
        return result;
    }

    static void upload(ggml_tensor * t, const data & x) {
        GGML_ASSERT(x.size()*sizeof(float) == ggml_nbytes(t));
        ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t));
    }

    static data read(ggml_tensor * t) {
        data x(ggml_nelements(t));
        ggml_backend_tensor_get(t, x.data(), 0, ggml_nbytes(t));
        return x;
    }
};

inline bool compare(const char * label, const float * actual, const data & expected, float limit,
                    double * relative = nullptr) {
    double err = 0, norm = 0;
    float peak = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float diff = actual[i] - expected[i];
        if (!std::isfinite(diff)) { return false; }
        peak = std::max(peak, std::abs(diff));
        err += double(diff)*diff;
        norm += double(expected[i])*expected[i];
    }
    const double rel = std::sqrt(err/norm);
    std::printf("%s relative L2 %.8g max abs %.8g\n", label, rel, peak);
    if (relative) { *relative = rel; }
    return rel <= limit && peak <= limit;
}

// Reuse identical inputs and the same CPU result across backend variants.
template <class Check>
inline bool recurrence_case(ggml_backend_t backend, int tokens, Check check) {
    fixture f;
    auto * q = f.tensor(D, H, tokens);
    auto * k = f.tensor(D, H, R*tokens);
    auto * v = f.tensor(V, H, R, tokens);
    auto * g = f.tensor(1, H, tokens);
    auto * beta = f.tensor(1, H, R*tokens);
    auto * state = f.tensor(D, V, H);
    auto * result = ggml_gated_delta_product(f.ctx, q, k, v, g, beta, state);
    ggml_build_forward_expand(f.graph, result);
    f.buffer = ggml_backend_alloc_ctx_tensors(f.ctx, backend);
    if (!f.buffer || !ggml_backend_supports_op(backend, result)) { return false; }

    auto unit = [&](ggml_tensor * t) {
        data x = f.random(t, -1.f, 1.f);
        for (size_t i = 0; i < x.size(); i += D) {
            float sum = 0;
            for (int j = 0; j < D; ++j) { sum += x[i+j]*x[i+j]; }
            for (int j = 0; j < D; ++j) { x[i+j] /= std::sqrt(sum); }
        }
        return x;
    };
    const data query = unit(q), key = unit(k);
    const data val = f.random(v, -1, 1), rate = f.random(beta, 0, 1);
    data gate = f.random(g, -0.1f, 0.f), s = f.random(state, -0.05f, 0.05f);
    gate[H*7] = -120.f;
    f.upload(q, query);
    f.upload(k, key);
    f.upload(v, val);
    f.upload(g, gate);
    f.upload(beta, rate);
    f.upload(state, s);
    data out(tokens*H*V);
    auto dot = [](const float * a, const float * b) {
        float sum = 0;
        for (int i = 0; i < D; ++i) { sum += a[i]*b[i]; }
        return sum;
    };
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < H; ++h) {
            const float decay = std::exp(gate[t*H+h]);
            for (int c = 0; c < V; ++c) {
                float * col = s.data() + (h*V+c)*D;
                for (int i = 0; i < D; ++i) { col[i] *= decay; }
                for (int r = 0; r < R; ++r) {
                    const int j = (t*R+r)*H+h;
                    const float * row = key.data()+j*D;
                    const float e = rate[j]*(val[j*V+c] - dot(row, col));
                    for (int i = 0; i < D; ++i) { col[i] += row[i]*e; }
                }
                out[(t*H+h)*V+c] = dot(query.data()+(t*H+h)*D, col)/std::sqrt(float(D));
            }
        }
    }
    std::printf("%d tokens\n", tokens);
    return check(f, result, out, s);
}

// launches counts the MMA kernel launches of the CUDA backend. A run that adds none fell back and proves nothing.
inline bool recurrence(ggml_backend_t backend, int tokens, float limit, size_t (*launches)() = nullptr) {
    return recurrence_case(backend, tokens, [&](fixture & f, ggml_tensor * result, const data & out, const data & s) {
        const size_t before = launches ? launches() : 0;
        if (ggml_backend_graph_compute(backend, f.graph) != GGML_STATUS_SUCCESS) { return false; }
        if (launches && launches() <= before) {
            std::fprintf(stderr, "No MMA launch, refusing fallback parity\n");
            return false;
        }
        const data actual = f.read(result);
        const bool outputs = compare("output", actual.data(), out, limit);
        return compare("state", actual.data()+out.size(), s, limit) && outputs;
    });
}

} // namespace chonk_test_gdp
