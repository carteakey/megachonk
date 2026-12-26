// CUDA parity tests of the chonk kernels. Exit code 77 means that no suite fits the device.
// Usage: test-chonk-cuda [--only indexer | --only gdp3 [exact|tf32|bf16] [--bench] | --only mxfp8 | --only lmhead2bit [--bench]]
// mxfp8 needs CUDA 12.8+ and 120a-real at build time, and compute capability 12.0 at run time.

#if defined(GGML_USE_CUDA) && defined(CHONK_TEST_MXFP8)
#define CHONK_MXFP8_TEST
#include "ggml.h"
#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { const auto rc = (x); if (rc != 0) { \
    fprintf(stderr, "%s failed at line %d, status %d\n", #x, __LINE__, int(rc)); std::exit(1); } } while (0)
#define CUDA_CHECK CHECK
#define CHONK_M131_GROUPED_ONLY
#include "chonk/chonk-moe-cuda.cuh"
#include "chonk/chonk-prefill.cuh"
#endif

#include "chonk-test.h"
#include "ggml-cuda.h"
#include "ggml-chonk-sweep.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

static void set_flag(const char * name, const char * value) {
#ifdef _WIN32
    GGML_ASSERT(_putenv_s(name, value) == 0);
#else
    GGML_ASSERT(setenv(name, value, 1) == 0);
#endif
}

// ---- indexer ----

// Tensor-core lightning indexer against the scalar kernel. Needs Ampere or later.
namespace suite_indexer {

static bool check(ggml_backend_t backend, ggml_type type, int batch, int kv, int streams) {
    auto * ctx = ggml_init({8u << 20, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, batch, streams);
    auto * k = ggml_new_tensor_4d(ctx, type, 128, 1, kv, streams);
    auto * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, batch, 1, streams);
    auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv, batch);
    auto * scores = ggml_lightning_indexer(ctx, q, k, w, m);
    ggml_build_forward_expand(graph, scores);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer && ggml_backend_supports_op(backend, scores));

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> sample(-1, 1);
    for (auto * tensor : {q, w, k}) {
        std::vector<float> data(ggml_nelements(tensor));
        for (float & x : data) {
            x = sample(rng);
            if (tensor == w) {
                x = 1.0f + 0.5f*x;
            }
            // Exercise keys above the FP16 range on the Q8 tail case.
            if (tensor == k && streams > 1 && type == GGML_TYPE_Q8_0) {
                x *= 100000.0f;
            }
        }
        if (tensor == k) {
            std::vector<uint8_t> packed(ggml_nbytes(k));
            GGML_ASSERT(ggml_quantize_chunk(type, data.data(), packed.data(), 0, kv*streams, 128, nullptr)
                        == packed.size());
            ggml_backend_tensor_set(k, packed.data(), 0, packed.size());
        } else {
            ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
        }
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<ggml_fp16_t> mask(ggml_nelements(m), ggml_fp32_to_fp16(0));
    for (int t = 0; t < batch; ++t) {
        std::fill(mask.begin() + t*kv + kv - batch + t + 1, mask.begin() + (t + 1)*kv, ggml_fp32_to_fp16(neg_inf));
    }
    ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));

    auto run = [&](const char * flag) {
        set_flag("CHONK_INDEXER_TC", flag);
        ggml_backend_tensor_memset(scores, 0xff, 0, ggml_nbytes(scores));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        constexpr int reps = 20;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count()/reps;
        std::printf("%s batch=%d kv=%d streams=%d TC=%s %.4f ms %.2f TFLOPS\n",
                ggml_type_name(type), batch, kv, streams, flag, ms, 2.0*128*4*batch*kv*streams/(ms*1e9));
        std::vector<float> out(ggml_nelements(scores));
        ggml_backend_tensor_get(scores, out.data(), 0, ggml_nbytes(scores));
        return out;
    };
    const auto ref = run("0");
    const auto tc = run("1");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);

    constexpr int picks = 2048;
    int hits = 0;
    float max_rel = 0, peak = 0, max_abs = 0;
    std::vector<int> ids(kv);
    std::vector<bool> selected(kv);
    for (int row = 0; row < batch*streams; ++row) {
        const float * a = ref.data() + row*kv;
        const float * b = tc.data() + row*kv;
        for (int i = 0; i < kv; ++i) {
            if (i > kv - batch + row%batch) {
                GGML_ASSERT(a[i] == neg_inf && b[i] == neg_inf);
                continue;
            }
            GGML_ASSERT(std::isfinite(a[i]) && std::isfinite(b[i]));
            const float err = std::abs(a[i] - b[i]);
            peak = std::max(peak, std::abs(a[i]));
            max_abs = std::max(max_abs, err);
            max_rel = std::max(max_rel, err/std::max(1e-6f, std::abs(a[i])));
        }
        auto top = [&](const float * x) {
            std::iota(ids.begin(), ids.end(), 0);
            std::nth_element(ids.begin(), ids.begin() + picks, ids.end(), [&](int i, int j) {
                return x[i] == x[j] ? i < j : x[i] > x[j];
            });
        };
        top(a);
        std::fill(selected.begin(), selected.end(), false);
        for (int i = 0; i < picks; ++i) {
            selected[ids[i]] = true;
        }
        top(b);
        for (int i = 0; i < picks; ++i) {
            hits += selected[ids[i]];
        }
    }
    const int total = picks*batch*streams;
    const double recall = double(hits)/total;
    std::printf("max_rel_err=%g max_abs/peak=%g top-2048 overlap=%d/%d recall=%.6f\n",
                max_rel, max_abs/peak, hits, total, recall);
    // ReLU can give a zero reference. Gate on peak-normalized error and recall.
    // Identical random outputs also fail, catching accidental scalar fallback.
    return max_abs > 0 && max_abs <= 0.02f*peak && recall >= 0.98;
}

static int run(int, char **) {
    set_flag("GGML_CUDA_DISABLE_GRAPHS", "1");
    cudaDeviceProp prop = {};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major < 8) {
        return 77;
    }
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    bool ok = true;
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_F16}) {
        ok &= check(backend, type, 19, 4103, 2);
        ok &= check(backend, type, 2048, 32768, 1);
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}

} // namespace suite_indexer

// ---- gdp3 ----

// Gated delta product and its fusions.
namespace suite_gdp3 {

using namespace chonk_test_gdp;

static bool fusions(ggml_backend_t backend) {
    constexpr int nq = D*H, nk = R*nq, nv = V*H*R, nc = nq+nk+nv, n = 47, tail = 7;
    constexpr float eps = 1e-6f, post_eps = 1e-5f;
    fixture f;
    auto * q = f.tensor(nq, n);
    auto * k = f.tensor(nk, n);
    auto * v = f.tensor(nv, n);
    auto * hist = f.tensor(3*nc);
    auto * weights = f.tensor(4, nc);
    auto * window = f.tensor(n+3, nc);
    ggml_tensor * args[] = { q, k, v, hist, weights };
    auto * conv = ggml_custom_4d(f.ctx, GGML_TYPE_F32, nc, n+tail, 1, 1, args, 5,
            nullptr, 1, const_cast<char *>("chonk_gdp_conv"));
    std::memcpy(&conv->op_params[GGML_INTERNAL_OP_PARAMS], &eps, sizeof(float));
    auto * raw = ggml_silu(f.ctx, ggml_ssm_conv(f.ctx, window, weights));
    auto norm = [&](int offset, int steps) {
        auto * rows = ggml_view_4d(f.ctx, raw, D, H, steps, n, D*4, nq*4, nc*4, offset*4);
        return ggml_scale(f.ctx, ggml_rms_norm(f.ctx, rows, eps/D), 1.f/std::sqrt(float(D)));
    };
    auto * qr = norm(0, 1);
    auto * kr = norm(nq, R);
    auto * vr = ggml_cont(f.ctx, ggml_view_2d(f.ctx, raw, nv, n, nc*4, (nq+nk)*4));
    auto * x = f.tensor(V*H, n);
    auto * gate = f.tensor(V*H, n);
    auto * w = f.tensor(V*H);
    ggml_tensor * post_args[] = { x, gate, w };
    auto * post = ggml_custom_4d(f.ctx, GGML_TYPE_F32, V*H, n, 1, 1, post_args, 3,
            nullptr, 1, const_cast<char *>("chonk_gdp_post_norm"));
    std::memcpy(&post->op_params[GGML_INTERNAL_OP_PARAMS], &post_eps, sizeof(float));
    auto * gated = ggml_mul(f.ctx, x, ggml_silu(f.ctx, gate));
    auto * rms = ggml_rms_norm(f.ctx, ggml_reshape_3d(f.ctx, gated, V, H, n), post_eps);
    auto * ref = ggml_mul(f.ctx, ggml_reshape_2d(f.ctx, rms, V*H, n), w);
    for (auto * t : { conv, qr, kr, vr, post, ref }) { ggml_build_forward_expand(f.graph, t); }
    f.buffer = ggml_backend_alloc_ctx_tensors(f.ctx, backend);
    if (!f.buffer || !ggml_backend_supports_op(backend, conv) || !ggml_backend_supports_op(backend, post)) {
        return false;
    }
    const data a = f.random(q, -1, 1), b = f.random(k, -1, 1), c = f.random(v, -1, 1);
    const data history = f.random(hist, -1, 1);
    data full((n+3)*nc), suffix(nc*tail);
    for (int j = 0; j < nc; ++j) {
        float * row = full.data()+j*(n+3);
        std::copy_n(history.data()+3*j, 3, row);
        for (int i = 0; i < n; ++i) {
            row[3+i] = j < nq ? a[i*nq+j] : j < nq+nk ? b[i*nk+j-nq] : c[i*nv+j-nq-nk];
        }
        std::copy_n(row+n+3-tail, tail, suffix.data()+j*tail);
    }
    f.upload(q, a);
    f.upload(k, b);
    f.upload(v, c);
    f.upload(hist, history);
    f.upload(window, full);
    for (auto * t : { weights, x, gate, w }) { f.upload(t, f.random(t, -1, 1)); }
    if (ggml_backend_graph_compute(backend, f.graph) != GGML_STATUS_SUCCESS) { return false; }
    const data packed = f.read(conv);
    auto same = [](const char * name, const float * got, const data & expected) {
        const bool ok = !std::memcmp(got, expected.data(), expected.size()*sizeof(float));
        std::printf("%s byte parity %s\n", name, ok ? "OK" : "FAIL");
        return ok;
    };
    return same("Q", packed.data(), f.read(qr)) && same("K", packed.data()+nq*n, f.read(kr)) &&
           same("V", packed.data()+(nq+nk)*n, f.read(vr)) && same("history", packed.data()+nc*n, suffix) &&
           same("post", f.read(post).data(), f.read(ref));
}

static bool gates(ggml_backend_t backend, float minimum) {
    constexpr int n = 79;
    fixture f;
    auto * alpha = f.tensor(H, n);
    auto * beta = f.tensor(H*R, n);
    auto * bias = f.tensor(H);
    auto * a = f.tensor(H);
    ggml_tensor * args[] = { alpha, beta, bias, a };
    auto * packed = ggml_custom_4d(f.ctx, GGML_TYPE_F32, H*(R+1), n, 1, 1, args, 4,
            nullptr, 1, const_cast<char *>("chonk_gdp_gates"));
    std::memcpy(&packed->op_params[GGML_INTERNAL_OP_PARAMS], &minimum, sizeof(float));
    auto * g = ggml_mul(f.ctx, ggml_softplus(f.ctx, ggml_add(f.ctx, alpha, bias)), a);
    if (minimum < 0.f) { g = ggml_clamp(f.ctx, g, minimum, 0.f); }
    auto * b = ggml_sigmoid(f.ctx, beta);
    for (auto * t : { packed, g, b }) { ggml_build_forward_expand(f.graph, t); }
    f.buffer = ggml_backend_alloc_ctx_tensors(f.ctx, backend);
    if (!f.buffer || !ggml_backend_supports_op(backend, packed)) { return false; }
    f.upload(alpha, f.random(alpha, -25, 25));
    f.upload(beta, f.random(beta, -12, 12));
    f.upload(bias, f.random(bias, -1, 1));
    f.upload(a, f.random(a, -1, 0));
    if (ggml_backend_graph_compute(backend, f.graph) != GGML_STATUS_SUCCESS) { return false; }
    const data actual = f.read(packed);
    return compare("alpha", actual.data(), f.read(g), 1e-5f) &&
           compare("beta", actual.data()+H*n, f.read(b), 1e-5f);
}

// Exercise the real two-batch path, including ready/done and in-place
// recurrence. Restore consumed slabs outside each synchronized wall sample.
static bool sweep_case(ggml_backend_t backend, ggml_tensor * result, int tokens, const char * mode,
                       const data & reference, bool bench) {
    auto ptr = [&](int i) { return static_cast<float *>(result->src[i]->data); };
    const ggml_sweep_gdp_tile tile = { ptr(0), ptr(1), ptr(2), ptr(3), ptr(4),
                                      static_cast<float *>(result->data), ptr(5), tokens };
    const auto q = fixture::read(result->src[0]), v = fixture::read(result->src[2]);
    const auto initial = fixture::read(result->src[5]);
    double ms[2] = {};
    const int reps = bench ? 30 : 0;
    for (int i = 0; i < 2; ++i) {
        set_flag("CHONK_GDP3_V3", i ? "0" : "1");
        set_flag("CHONK_GDP3_V4", i ? "1" : "0");
        auto * stream = ggml_cuda_sweep_gdp_new(backend);
        if (!stream) { return false; }
        bool ok = true;
        auto launches = i ? ggml_cuda_gdp_v4_launch_count : ggml_cuda_gdp_v3_launch_count;
        for (int j = 0; j <= reps && ok; ++j) {
            fixture::upload(result->src[0], q);
            fixture::upload(result->src[2], v);
            fixture::upload(result->src[5], initial);
            ggml_backend_tensor_memset(result, 0xff, 0, ggml_nbytes(result));
            ggml_backend_synchronize(backend);
            const size_t before = launches();
            const auto start = std::chrono::steady_clock::now();
            ok = ggml_cuda_sweep_gdp_ready(stream, j%2) && ggml_cuda_sweep_gdp_launch(stream, j%2, &tile) &&
                 ggml_cuda_sweep_gdp_wait(stream, j%2) && launches() == before+1;
            ggml_backend_synchronize(backend);
            if (j) {
                ms[i] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count()/reps;
            } else if (ok) {
                data actual = fixture::read(result);
                auto state = fixture::read(result->src[5]);
                std::copy(state.begin(), state.end(), actual.end()-state.size());
                std::printf("%d tokens %s sweep v%d vs graph v3 ", tokens, mode, 3+i);
                ok = compare("output+state", actual.data(), reference, !std::strcmp(mode, "exact") ? 1e-5f : 5e-4f);
            }
        }
        ok &= ggml_cuda_sweep_gdp_free(stream);
        set_flag("CHONK_GDP3_V4", "0");
        if (!ok) { return false; }
    }
    if (bench) {
        std::printf("%d tokens %s sweep v3 %.6f ms v4 %.6f ms speedup %.6fx\n",
                    tokens, mode, ms[0], ms[1], ms[0]/ms[1]);
    }
    return true;
}

static bool run_case(ggml_backend_t backend, int tokens, const char * mode, bool bench) {
    const bool tf32 = !std::strcmp(mode, "tf32");
    const float legacy = tf32 ? 3e-3f : !std::strcmp(mode, "exact") ? 2e-4f : 2e-2f;
    set_flag("CHONK_GDP3_MMA_MODE", mode);
    return recurrence_case(backend, tokens, [&](fixture & f, ggml_tensor * result, const data & out, const data & state) {
        double ms[3] = {};
        bool ok = true;
        data reference;
        const bool mma = tokens >= 64;
        for (int version = 2; version <= (tf32 ? 2 : mma ? 4 : 3); ++version) {
            const bool v3 = version == 3, v4 = version == 4;
            set_flag("CHONK_GDP3_V3", v3 ? "1" : "0");
            set_flag("CHONK_GDP3_V4", v4 ? "1" : "0");
            // Poison both output and state so a missing tail store cannot reuse v2 data.
            ggml_backend_tensor_memset(result, 0xff, 0, ggml_nbytes(result));
            const size_t before = ggml_cuda_gdp_mma_launch_count();
            const size_t wy = ggml_cuda_gdp_v3_launch_count();
            const size_t compact = ggml_cuda_gdp_v4_launch_count();
            if (ggml_backend_graph_compute(backend, f.graph) != GGML_STATUS_SUCCESS) { return false; }
            if (ggml_cuda_gdp_mma_launch_count()-before != size_t(mma) ||
                ggml_cuda_gdp_v3_launch_count()-wy != size_t(mma && v3) ||
                ggml_cuda_gdp_v4_launch_count()-compact != size_t(mma && v4)) {
                std::fprintf(stderr, "Unexpected GDP3 dispatch for v%d at %d tokens\n", version, tokens);
                return false;
            }
            const data actual = f.read(result);
            std::printf("gdp3_v%d %s%s\n", version, mode, mma ? "" : " (scalar fallback)");
            auto check = [&](const char * name, const float * got, const data & ref) {
                // Keep the v2 absolute and relative regression limits. Its
                // single-product BF16 path has a larger rounding error.
                double relative = std::numeric_limits<double>::infinity();
                const bool baseline = compare(name, got, ref, legacy, &relative);
                const bool strict = relative <= 1e-5;
                const bool reduced = version == 2 && mma && std::strcmp(mode, "exact");
                std::printf("%s relative L2 <= 1e-5: %s%s\n", name, strict ? "yes" : "no",
                            reduced ? " (v2 reduced precision reference)" : "");
                return baseline && (strict || reduced);
            };
            ok = check("output", actual.data(), out) && ok;
            ok = check("state", actual.data()+out.size(), state) && ok;
            if (v3) { reference = actual; }
            if (v4) {
                ok = compare("graph vs v3", actual.data(), reference, !std::strcmp(mode, "exact") ? 1e-5f : 5e-4f) && ok;
            }
            if (bench && mma) {
                // One warm launch above. Time only repeated graph submissions
                // and completion, excluding uploads, readback and the oracle.
                constexpr int reps = 30;
                ggml_backend_synchronize(backend);
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) {
                    if (ggml_backend_graph_compute_async(backend, f.graph) != GGML_STATUS_SUCCESS) { return false; }
                }
                ggml_backend_synchronize(backend);
                ms[version-2] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count()/reps;
            }
        }
        set_flag("CHONK_GDP3_V4", "0");
        if (!tf32 && mma) {
            ok = sweep_case(backend, result, tokens, mode, reference, bench) && ok;
        }
        if (ms[1] > 0) {
            std::printf("%d tokens %s gdp3_v2 %.6f ms gdp3_v3 %.6f ms speedup %.6fx\n",
                        tokens, mode, ms[0], ms[1], ms[0]/ms[1]);
            std::printf("%d tokens %s graph v4 %.6f ms v3/v4 %.6fx\n", tokens, mode, ms[2], ms[1]/ms[2]);
        }
        return ok;
    });
}

static int run(int argc, char ** argv) {
    const char * mode = nullptr;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench")) { bench = true; }
        else if (!mode && (!std::strcmp(argv[i], "exact") || !std::strcmp(argv[i], "tf32") ||
                           !std::strcmp(argv[i], "bf16"))) { mode = argv[i]; }
        else { return 2; }
    }
    if (bench && mode && !std::strcmp(mode, "tf32")) { return 2; }
    set_flag("GGML_CUDA_DISABLE_GRAPHS", "1");
    set_flag("CHONK_GDP3_V2", "1");
    set_flag("CHONK_GDP3_MMA", "0");
    if (!ggml_backend_cuda_get_device_count()) { return 77; }
    auto backend = ggml_backend_cuda_init(0);
    if (!backend) { return 1; }
    bool ok = true;
    for (const char * m : { "exact", "bf16", "tf32" }) {
        if (mode ? std::strcmp(mode, m) != 0 : !std::strcmp(m, "tf32")) { continue; }
        for (int n : { 31, 79, 2044, 2048 }) { ok = run_case(backend, n, m, bench) && ok; }
    }
    if (!mode || !std::strcmp(mode, "exact")) {
        ok = fusions(backend) && ok;
        ok = gates(backend, 0.f) && ok;
        ok = gates(backend, -0.5f) && ok;
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}

} // namespace suite_gdp3

// ---- mxfp8 ----

namespace suite_mxfp8 {

#if defined(GGML_USE_CUDA) && defined(CHONK_TEST_MXFP8)
template<class T> struct buffer {
    T * p;
    explicit buffer(size_t n) { CHECK(cudaMalloc(&p,n*sizeof(T))); }
    ~buffer() { CHECK(cudaFree(p)); }
};

static __device__ unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Dyadic values are E4M3-exact. Vary the scale on both axes to expose layout errors.
static __global__ void init(float * x, block_q8_0 * q, block_mxfp4 * w, float * ref, int nk) {
    int b = blockIdx.x*blockDim.x + threadIdx.x;
    int e = int(mix(b)%4)-9;
    q[b].d = __float2half(ldexpf(b%2 ? -1.f : 1.f,e));
    w[b].e = 127 + e;
    for (int i = 0; i < 32; ++i) {
        int j = b*32+i;
        unsigned r = mix(j+151);
        if (j < nk) x[j] = ldexpf(float(int(mix(j+31)%16)-8),int(mix(b+17)%4)-3);
        q[b].qs[i] = int(r%16)-8;
        ref[j] = float(q[b].qs[i])*__half2float(q[b].d);
        if (i < 16) w[b].qs[i] = uint8_t(r>>8);
    }
}

static __global__ void expand(const block_mxfp4 * w, float * ref) {
    const int lut[] = {0,1,2,3,4,6,8,12};
    int j = blockIdx.x*blockDim.x + threadIdx.x;
    const auto & b = w[j/32];
    int q = (b.qs[j%16] >> (4*((j/16)%2))) & 15;
    ref[j] = ldexpf(float(q&8 ? -lut[q&7] : lut[q&7]),int(b.e)-128);
}

// Independent RNE reference with ties going to the even E2M1 code.
static __device__ float round4(float x) {
    const float a = fabsf(x);
    float v = a <= 0.25f ? 0.f : a < 0.75f ? 0.5f : a <= 1.25f ? 1.f :
              a < 1.75f ? 1.5f : a <= 2.5f ? 2.f : a < 3.5f ? 3.f : a <= 5.f ? 4.f : 6.f;
    return copysignf(v,x);
}

static __device__ int ref_power(float x, bool fp4) {
    float peak = fabsf(x);
    for (int step = 16; step; step >>= 1) peak = fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,step));
    int exponent = 0;
    float frac = frexpf(peak,&exponent);
    return peak == 0 ? 0 : fp4 ? exponent - 3 + int(frac > 0.75f) : exponent - 9 + int(frac > 0.875f);
}

static __global__ void ref_activation(float * ref) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    float f = fmaxf(0.f,16.f*tanhf(ref[i]/16.f));
    ref[i] = f*f;
}

static __global__ void ref_input4(float * x) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    int p = ref_power(x[i],true);
    x[i] = ldexpf(round4(ldexpf(x[i],-p)),p);
}

template<class A>
static __global__ void unpack(const A * mid, float * dst, float * ref) {
    constexpr bool fp4 = std::is_same_v<A,m131::A4>;
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    const auto & b = mid[i/128];
    int j = i/32%4;
    if constexpr (fp4) {
        const int lut[] = {0,1,2,3,4,6,8,12};
        int q = (b.q[j][i/4%4] >> (8*(i%4)+4*(i/16%2))) & 15;
        dst[i] = ldexpf(float(q&8 ? -lut[q&7] : lut[q&7]),int(b.e[j])-128);
    } else {
        __nv_fp8_e4m3 v;
        v.__x = uint8_t(b.q[j][i/4%8] >> (8*(i%4)));
        dst[i] = ldexpf(float(v), int(b.e[j])-127);
    }
    float f = fmaxf(0.f,16.f*tanhf(ref[i]/16.f));
    int power = ref_power(f*f,fp4);
    float scaled = ldexpf(f*f,-power);
    ref[i] = ldexpf(fp4 ? round4(scaled) : float(__nv_fp8_e4m3(scaled)),power);
}

template<class Op>
static float time_op(Op op, int m, int n, int k) {
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    op();
    CHECK(cudaEventRecord(a));
    for (int i = 0; i < 10; ++i) op();
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    float ms;
    CHECK(cudaEventElapsedTime(&ms,a,b));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    return float(20.0*m*n*k/(ms*1e9));
}

static bool compare(const char * name, float * got, float * ref, int m, int n, int k,
                    float rate, bool reverse) {
    std::vector<float> a(m*n), b(m*n);
    CHECK(cudaMemcpy(a.data(),got,a.size()*4,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(b.data(),ref,b.size()*4,cudaMemcpyDeviceToHost));
    double dot = 0, aa = 0, bb = 0, err = 0;
    for (int i = 0; i < m*n; ++i) {
        double u = a[reverse ? (n-1-i/m)*m+i%m : i], v = b[i];
        dot += u*v;
        aa += u*u;
        bb += v*v;
        err = std::max(err,std::abs(u-v)/std::max(1e-6,std::abs(v)));
    }
    double cos_sim = dot/std::sqrt(aa*bb);
    printf("%s (%d,%d,%d) max_rel_err=%.8g cosine_sim=%.9f TFLOPS=%.3f\n",name,m,n,k,err,cos_sim,rate);
    return cos_sim > 0.999999 && err <= 1e-4;
}

template<class A, bool up>
static bool grouped_case(cublasHandle_t blas, int m, int n, int k, int experts,
                         const block_mxfp4 * w, const float * wf, float * x, float * dst, float * ref) {
    constexpr bool fp4 = std::is_same_v<A,m131::A4>;
    buffer<A> input(n*k/128), mid(n*m/128);
    buffer<ggml_cuda_mm_id_tile_spec> tiles(n/64);
    buffer<int> slots(n);
    std::vector<ggml_cuda_mm_id_tile_spec> specs(n/64);
    std::vector<int> map(n);
    for (int i = 0; i < n/64; ++i) specs[i] = {i*64/(n/experts),64*i,64*(i+1),0};
    for (int i = 0; i < n; ++i) map[i] = n-1-i;
    CHECK(cudaMemcpy(slots.p,map.data(),n*sizeof(int),cudaMemcpyHostToDevice));
    const float one = 1, zero = 0;
    auto sgemm = [&](float * result) {
        CHECK(cublasSgemmStridedBatched(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,n/experts,k,
              &one,wf,k,m*k,x,k,n/experts*k,&zero,result,m,n/experts*m,experts));
    };
    buffer<float> raw(experts > 1 ? m*n : 1);
    if (experts > 1) {
        sgemm(raw.p);
        if constexpr (up) ref_activation<<<m*n/256,256>>>(raw.p);
    }
    if constexpr (fp4) {
        m131::quant_a4<<<n*k/1024,128>>>(x,input.p,n*k/128);
        ref_input4<<<n*k/256,256>>>(x);
    } else {
        m131::quant_a8<<<n*k/512,128>>>(x,input.p,k/128,1,n*k/128,k,k);
    }
    const char * name = fp4 ? "grouped_mma_fp4" : "grouped_mma_v2";
    const char * direction = up ? "Up" : "Down";
    bool ok = true;
    float rates[2];
    for (int stages = 2; stages <= 3; ++stages) {
        auto kernel = stages == 2 ? m131::grouped_kernel<up,A,2>() : m131::grouped_kernel<up,A,3>();
        int smem = stages*sizeof(m131::GroupStage<A>), active = 0;
        CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,256,smem));
        auto op = [&] {
            kernel<<<dim3(m/128,n/64),256,smem>>>(tiles.p,w,input.p,up ? mid.p : nullptr,
                                                up ? nullptr : slots.p,up ? nullptr : dst,m,k/128);
        };
        CHECK(cudaMemcpy(tiles.p,specs.data(),specs.size()*sizeof(specs[0]),cudaMemcpyHostToDevice));
        float samples[5];
        for (float & sample : samples) sample = time_op(op,m,n,k);
        std::sort(samples,samples+5);
        rates[stages-2] = samples[2];
        sgemm(ref);
        if constexpr (up) {
            unpack<<<m*n/256,256>>>(mid.p,dst,ref);
        }
        printf("%s %s stages=%d smem=%d CTAs/SM=%d experts=%d ",name,direction,stages,smem,active,experts);
        ok &= compare("quantized-FP32-ref",dst,ref,m,n,k,samples[2],!up);
        // Quantization loss is diagnostic. Only the matched reference gates parity.
        if (experts > 1) {
            printf("%s %s stages=%d ",name,direction,stages);
            compare("raw-FP32-ref",dst,raw.p,m,n,k,samples[2],!up);
        }

        // 45 valid rows in the penultimate tile, then an empty tile.
        auto partial = specs;
        partial[partial.size()-2].col_high -= 19;
        partial.back().col_high = partial.back().col_low;
        CHECK(cudaMemcpy(tiles.p,partial.data(),partial.size()*sizeof(partial[0]),cudaMemcpyHostToDevice));
        size_t bytes = up ? m/128*sizeof(A) : m*sizeof(float);
        auto * start = up ? reinterpret_cast<unsigned char *>(mid.p)+(n-84)*bytes :
                             reinterpret_cast<unsigned char *>(dst);
        std::vector<unsigned char> valid(bytes);
        CHECK(cudaMemcpy(valid.data(),start+(up ? 0 : 83*bytes),bytes,cudaMemcpyDeviceToHost));
        CHECK(cudaMemset(start,0xff,84*bytes));
        op();
        CHECK(cudaGetLastError());
        std::vector<unsigned char> tail(84*bytes);
        CHECK(cudaMemcpy(tail.data(),start,tail.size(),cudaMemcpyDeviceToHost));
        for (int i = 0; i < 84; ++i) {
            const auto first = tail.begin()+i*bytes;
            const bool match = i == (up ? 0 : 83) ? std::equal(first,first+bytes,valid.begin()) :
                               std::all_of(first,first+bytes,[](unsigned char v) { return v == 0xff; });
            if (!match) {
                fprintf(stderr,"%s %s stages=%d tail mismatch row=%d\n",name,direction,stages,i);
                return false;
            }
        }
    }
    if (ok) printf("%s %s (%d,%d,%d) median winner stages=%d\n",name,direction,m,n,k,rates[0] >= rates[1] ? 2 : 3);
    return ok;
}

static bool run(cublasLtHandle_t lt, cublasHandle_t blas, int m, int n, int k) {
    using namespace chonk_q8;
    buffer<float> x(n*k), w(m*k), ref(m*n), dst(m*n);
    buffer<block_mxfp4> fp4(m*k/32);
    buffer<block_q8_0> q8(m*k/32);
    buffer<char> a(mx_bytes(m,k)), b(mx_bytes(n,k)), work(mx_workspace);
    init<<<m*k/8192,256>>>(x.p,q8.p,fp4.p,w.p,n*k);
    const float one = 1, zero = 0;
    auto reference = [&] {
        CHECK(cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,w.p,k,x.p,k,&zero,ref.p,m));
    };
    reference();
    mx_pack<true>({q8.p,size_t(k),size_t(m),size_t(k/32*34),size_t(k/32*34),0},a.p,nullptr);
    mx_pack<false>({x.p,size_t(k),size_t(n),size_t(k*4),size_t(k*4),0},b.p,nullptr);
    float rate = time_op([&] {
        CHECK(mx_matmul(lt,nullptr,m,n,k,a.p,b.p,dst.p,m,work.p));
    },m,n,k);
    bool ok = compare("MXFP8",dst.p,ref.p,m,n,k,rate,false);

    expand<<<m*k/256,256>>>(fp4.p,w.p);
    ok &= grouped_case<m131::A8,false>(blas,m,n,k,1,fp4.p,w.p,x.p,dst.p,ref.p);
    ok &= grouped_case<m131::A8,true>(blas,m,n,k,1,fp4.p,w.p,x.p,dst.p,ref.p);
    return ok;
}

static __global__ void init_x(float * x, size_t nk) {
    const size_t j = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (j < nk) {
        x[j] = ldexpf(float(int(mix(unsigned(j+31))%16)-8), int(mix(unsigned(j/32+17))%4)-3);
    }
}

template<bool up>
static bool production_shape(cublasHandle_t blas) {
    constexpr int m = up ? 4096 : 768, n = 64*128, k = up ? 768 : 4096;
    constexpr int experts = 16, weights = experts*m*k;
    buffer<float> x(n*k), w(weights), ref(m*n), dst(m*n);
    buffer<block_mxfp4> fp4(weights/32);
    buffer<block_q8_0> q8(weights/32);
    init<<<weights/8192,256>>>(x.p,q8.p,fp4.p,w.p,0);
    init_x<<<n*k/256,256>>>(x.p,n*k);
    expand<<<weights/256,256>>>(fp4.p,w.p);
    bool ok = grouped_case<m131::A8,up>(blas,m,n,k,experts,fp4.p,w.p,x.p,dst.p,ref.p);
    // Run last: the FP4 reference rounds x in place after the input pack.
    ok &= grouped_case<m131::A4,up>(blas,m,n,k,experts,fp4.p,w.p,x.p,dst.p,ref.p);
    return ok;
}

static bool run_mxfp8_only(cublasLtHandle_t lt, cublasHandle_t blas, int m, int n, int k) {
    using namespace chonk_q8;
    buffer<float> x(size_t(n)*k), w(size_t(m)*k), ref(size_t(m)*n), dst(size_t(m)*n);
    buffer<block_mxfp4> fp4(size_t(m)*k/32);
    buffer<block_q8_0> q8(size_t(m)*k/32);
    buffer<char> a(mx_bytes(m,k)), b(mx_bytes(n,k)), work(mx_workspace);
    const int blocks = int(size_t(m)*k/8192);
    init<<<blocks,256>>>(x.p,q8.p,fp4.p,w.p,0);
    init_x<<<int((size_t(n)*k+255)/256),256>>>(x.p,size_t(n)*k);
    const float one = 1, zero = 0;
    CHECK(cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,w.p,k,x.p,k,&zero,ref.p,m));
    mx_pack<true>({q8.p,size_t(k),size_t(m),size_t(k/32*34),size_t(k/32*34),0},a.p,nullptr);
    mx_pack<false>({x.p,size_t(k),size_t(n),size_t(k*4),size_t(k*4),0},b.p,nullptr);
    const auto st = mx_matmul(lt,nullptr,m,n,k,a.p,b.p,dst.p,m,work.p);
    if (st == CUBLAS_STATUS_NOT_SUPPORTED || st == CUBLAS_STATUS_ARCH_MISMATCH) {
        printf("MXFP8 (%d,%d,%d) DECLINED status=%d\n", m, n, k, int(st));
        return true;
    }
    CHECK(st);
    float rate = time_op([&] {
        CHECK(mx_matmul(lt,nullptr,m,n,k,a.p,b.p,dst.p,m,work.p));
    },m,n,k);
    return compare("MXFP8",dst.p,ref.p,m,n,k,rate,false);
}

static int run(int, char **) {
    cudaDeviceProp prop = {};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major*100 + prop.minor*10 != 1200) {
        std::puts("mxfp8 needs compute capability 12.0");
        return chonk_test::skipped;
    }
    cublasLtHandle_t lt;
    cublasHandle_t blas;
    CHECK(cublasLtCreate(&lt));
    CHECK(cublasCreate(&blas));
    CHECK(cublasSetMathMode(blas,CUBLAS_PEDANTIC_MATH));
    bool ok = production_shape<true>(blas);
    ok &= production_shape<false>(blas);
    ok &= run(lt,blas,9216,2048,3072);
    ok &= run(lt,blas,4096,2048,3072);
    ok &= run_mxfp8_only(lt,blas,3072,2048,12288);
    ok &= run_mxfp8_only(lt,blas,3072,2044,768);
    ok &= run_mxfp8_only(lt,blas,24,2048,3072);
    ok &= run_mxfp8_only(lt,blas,72,2048,3072);
    CHECK(cublasDestroy(blas));
    CHECK(cublasLtDestroy(lt));
    return ok ? 0 : 1;
}
#else
static int run(int, char **) {
    std::puts("mxfp8 is not in this build, it needs CUDA 12.8+ and 120a-real");
    return chonk_test::skipped;
}
#endif

} // namespace suite_mxfp8

#include "ggml-chonk-lmhead.h"

extern "C" GGML_BACKEND_API cudaStream_t chonk_test_mmvq(ggml_backend_t backend, ggml_tensor * dst);

extern "C" GGML_BACKEND_API bool chonk_test_lmhead(ggml_backend_t backend, ggml_tensor * dst, cudaEvent_t * events);

namespace suite_lmhead {
// Time eager kernels separately. The normal backend may replay a cached graph
// without calling the event instrumentation again.
static void profile(ggml_backend_t backend, ggml_tensor * y, int v, int k, bool fallback) {
    cudaEvent_t events[4];
    for (auto & e : events) GGML_ASSERT(cudaEventCreate(&e) == cudaSuccess);
    const auto stream = chonk_test_mmvq(backend, nullptr);
    float ms[4] = {};
    constexpr int reps = 25;
    for (int j = 0; j < reps; ++j) {
        GGML_ASSERT(chonk_test_lmhead(backend, y, events));
        GGML_ASSERT(cudaEventRecord(events[3], stream) == cudaSuccess);
        GGML_ASSERT(cudaEventSynchronize(events[3]) == cudaSuccess);
        for (int i = 0; i < 4; ++i) {
            float elapsed;
            GGML_ASSERT(cudaEventElapsedTime(&elapsed, events[i == 3 ? 0 : i], events[i == 3 ? 3 : i+1]) == cudaSuccess);
            ms[i] += elapsed/reps;
        }
    }
    for (auto e : events) GGML_ASSERT(cudaEventDestroy(e) == cudaSuccess);
    std::printf(" screen_ms=%.5f collect_ms=%.5f %s=%.5f total_ms=%.5f effective_GBs=%.2f",
                ms[0], ms[1], fallback ? "fallback_ms" : "rescore_ms", ms[2], ms[3],
                chonk_head::table_bytes(v, k)/(ms[0]*1e6));
}

static bool check(ggml_backend_t backend, ggml_type type, int v, int k, bool bench) {
    auto * ctx = ggml_init({8u << 20, nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, type, k, v);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // Each token has a different sign pattern. Plant 128 strongly correlated
    // rows per token, scattered throughout the random background.
    auto sign = [](int t, int i) { return ((i >> t) & 1) ? -1.0f : 1.0f; };
    std::mt19937 rng(518);
    std::uniform_real_distribution<float> noise(-0.002f, 0.002f);
    constexpr int batch = 512;
    std::vector<float> block(batch*k);
    std::vector<uint8_t> bytes(batch*w->nb[1]);
    for (int r = 0; r < v; r += batch) {
        for (int j = 0; j < batch; ++j) {
            const int id = ((r+j)*7919u) % v;
            const float strength = id < 512 ? 0.012f + (id/4)*0.00005f : 0;
            // Two caps of identical nonzero winners force actual count overflow.
            for (int i = 0; i < k; ++i) {
                const float a = noise(rng) + strength*sign(id%4, i);
                block[j*k+i] = id >= 512 && id < 512 + 2*chonk_head::cap ? 0.008f*sign(5, i) : a;
            }
        }
        GGML_ASSERT(ggml_quantize_chunk(type, block.data(), bytes.data(), 0, batch, k, nullptr) == bytes.size());
        ggml_backend_tensor_set(w, bytes.data(), r*w->nb[1], bytes.size());
    }

    bool ok = true;
    for (int m : {1, 2, 3, 4}) {
        if (m != 1 && m != 4 && (v != 65536 || type != GGML_TYPE_Q6_K)) continue;
        auto * work = ggml_init({8u << 20, nullptr, true});
        auto * graph = ggml_new_graph(work);
        auto * x = ggml_new_tensor_2d(work, GGML_TYPE_F32, k, m);
        auto * y = ggml_mul_mat(work, w, x);
        ggml_build_forward_expand(graph, y);
        auto tmp = ggml_backend_alloc_ctx_tensors(work, backend);
        GGML_ASSERT(tmp && ggml_backend_supports_op(backend, y));
        std::vector<float> input(k*m), ref(v*m), got(v*m), mmvq(v*m);
        const auto stream = chonk_test_mmvq(backend, nullptr);
        cudaGraphExec_t replay = nullptr;
        std::vector<float> replayed(v*m);
        // Replay a single executable across sparse, random, nonzero overflow,
        // zero ties, then sparse again. Only the contents of x change.
        for (int scenario = 0; scenario < 5; ++scenario) {
            for (int t = 0; t < m; ++t) {
                for (int i = 0; i < k; ++i) {
                    // 127/128 is exact after Q8_1 scale conversion.
                    input[t*k+i] = scenario == 0 || scenario == 4 ? (127.0f/128)*sign(t, i) :
                                   scenario == 1 ? noise(rng)*500 : scenario == 2 ? sign(5, i) : 0.0f;
                }
            }
            ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
            auto run = [&](int mode, std::vector<float> & out) {
                y->op_params[chonk_head::slot] = mode == 1 ? chonk_head::tag : 0;
                auto step = [&] {
                    if (mode == 2) chonk_test_mmvq(backend, y);
                    else GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
                };
                step();
                ggml_backend_synchronize(backend);
                const auto start = std::chrono::steady_clock::now();
                const int reps = bench && scenario < 2 ? 25 : 1;
                for (int j = 0; j < reps; ++j) step();
                ggml_backend_synchronize(backend);
                const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now()-start).count()/reps;
                ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
                return ms;
            };
            const double dense = run(0, ref);
            const double base = ggml_is_quantized(type) && scenario == 0 ? run(2, mmvq) : dense;
            const double screen = run(1, got);
            const int count = int(std::count_if(got.begin(), got.begin()+v, [](float a) { return std::isfinite(a); }));
            bool pass = scenario == 0 || scenario == 4 ? chonk_head::sparse(count) : scenario == 1 || count == v;
            if (!replay) {
                cudaGraph_t captured = nullptr;
                GGML_ASSERT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
                GGML_ASSERT(chonk_test_lmhead(backend, y, nullptr));
                GGML_ASSERT(cudaStreamEndCapture(stream, &captured) == cudaSuccess);
                GGML_ASSERT(cudaGraphInstantiate(&replay, captured, nullptr, nullptr, 0) == cudaSuccess);
                GGML_ASSERT(cudaGraphDestroy(captured) == cudaSuccess);
            }
            GGML_ASSERT(cudaMemsetAsync(y->data, 0xff, ggml_nbytes(y), stream) == cudaSuccess);
            GGML_ASSERT(cudaGraphLaunch(replay, stream) == cudaSuccess);
            ggml_backend_synchronize(backend);
            ggml_backend_tensor_get(y, replayed.data(), 0, ggml_nbytes(y));
            pass &= replayed == got;
            // The random case may legitimately take either path. A forced
            // dense fallback must match every row, including the all-zero tie.
            if (count == v || scenario == 2 || scenario == 3) pass &= got == ref;
            int hits = 0, replay_hits = 0;
            float err = 0, err_q = 0, replay_err = 0;
            for (int t = 0; t < m; ++t) {
                const int off = t*v;
                auto top = [&](const std::vector<float> & a) {
                    return int(std::max_element(a.begin()+off, a.begin()+off+v)-a.begin());
                };
                const int best = top(got), winner = top(ref);
                hits += best == winner;
                replay_hits += top(replayed) == winner;
                replay_err = std::max(replay_err, std::abs(replayed[winner]-ref[winner]));
                err = std::max(err, std::abs(got[winner]-ref[winner]));
                if (ggml_is_quantized(type) && scenario == 0) {
                    const int q = top(mmvq);
                    pass &= best == q;
                    err_q = std::max(err_q, std::abs(got[q]-mmvq[q]));
                }
                for (int i = off; i < off+v; ++i) {
                    if (!std::isfinite(ref[i]) || (got[i] != -INFINITY && got[i] != ref[i])) pass = false;
                }
            }
            pass &= hits == m && err == 0 && err_q <= 1e-4f && replay_hits == m && replay_err == 0;
            const char * names[] = {"planted", "random", "overflow", "ties", "planted_again"};
            std::printf("%s V=%d K=%d M=%d %s rows=%d top1=%d/%d top1_err=%g mmvq_err=%g "
                        "graph_top1=%d/%d graph_top1_err=%g %s",
                        ggml_type_name(type), v, k, m, names[scenario], count, hits, m, err, err_q,
                        replay_hits, m, replay_err, pass ? "PASS" : "FAIL");
            if (bench && scenario < 2) {
                std::printf(" dense_ms=%.5f screen2bit_ms=%.5f speedup=%.4fx", dense, screen, dense/screen);
                profile(backend, y, v, k, count == v);
                if (ggml_is_quantized(type) && scenario == 0) {
                    std::printf(" baseline_mmvq_ms=%.5f mmvq_speedup=%.4fx", base, base/screen);
                }
            }
            std::puts("");
            ok &= pass;
        }
        GGML_ASSERT(cudaGraphExecDestroy(replay) == cudaSuccess);
        ggml_backend_buffer_free(tmp);
        ggml_free(work);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

static int run(int argc, char ** argv) {
    if (std::strcmp(argv[0], "lmhead2bit")) return 77;
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    if (argc != 1 && !bench) return 2;
    if (!chonk_head::enabled()) {
        std::fprintf(stderr, "lmhead2bit requires CHONK_LM_HEAD_2BIT_SCREEN=1\n");
        return 77;
    }
    if (!ggml_backend_cuda_get_device_count()) return 77;
    auto backend = ggml_backend_cuda_init(0);
    if (!backend) return 77;
    const float sigma = chonk_head::margin_sigma();
    std::printf("lmhead2bit margin=%s sigma=%g\n", sigma > 0 ? "sigma" : "exact", sigma);
    bool ok = true;
    for (auto type : {GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16}) {
        ok &= check(backend, type, 65536, 2048, bench);
        ok &= check(backend, type, 262144, 3072, bench);
    }
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_BF16}) {
        ok &= check(backend, type, 65536, 2048, bench);
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
} // namespace suite_lmhead

int main(int argc, char ** argv) {
    if (argc == 1) {
        // All suites share one backend environment, so set it before the first backend starts.
        set_flag("GGML_CUDA_DISABLE_GRAPHS", "1");
        set_flag("CHONK_GDP3_V2", "1");
        set_flag("CHONK_GDP3_MMA", "0");
        set_flag("CHONK_GDP3_MMA_MODE", "exact");
    }
    const chonk_test::suite suites[] = {
        { "lmhead2bit", suite_lmhead::run },
        { "indexer", suite_indexer::run },
        { "gdp3", suite_gdp3::run },
        { "mxfp8", suite_mxfp8::run },
    };
    return chonk_test::run_suites("test-chonk-cuda", suites, argc, argv);
}
