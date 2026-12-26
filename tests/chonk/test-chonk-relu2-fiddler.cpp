// CPU parity test and microbenchmark of the exact-zero ReLU^2 ffn_down path (CHONK_CPU_SPARSE_DOWN=1) against the dense
// row-major A03 kernel, and test of the CHONK_RELU2_HIST counters. No GPU or network.
// Usage: test-chonk-relu2-fiddler [--bench] [--gguf <file with MXFP4 ffn_down_exps, for its real weights>]

#include "ggml.h"
#include "gguf.h"
#include "../../src/chonk/chonk-runtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

// Last, so that assert stays on in release builds.
#undef NDEBUG
#include <cassert>

static constexpr int32_t H = 4096; // n_ff
static constexpr int32_t F = 768;  // n_out
static constexpr size_t  NB1   = H / 32 * 17;
static constexpr size_t  BYTES = NB1 * F;

static const float SPARSITY[] = { 0.00f, 0.70f, 0.85f, 0.90f, 0.92f, 0.95f };

using bytes = std::vector<uint8_t>;
using floats = std::vector<float>;

// every nibble code, exponents in [e_min, e_max]
static bytes random_expert(uint32_t seed, int e_min = 112, int e_max = 128) {
    std::mt19937 rng(seed);
    bytes w(BYTES);
    for (size_t i = 0; i < BYTES; ++i) {
        w[i] = (uint8_t) (i % 17 == 0 ? e_min + (int) (rng() % (uint32_t) (e_max - e_min + 1)) : rng() & 255);
    }
    return w;
}

// what the up projection leaves: (16 tanh(max(0, u)/16))^2, zero with probability s
static floats random_act(uint32_t seed, float s) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::normal_distribution<float> norm(0.0f, 2.0f);
    floats h(H);
    for (float & v : h) {
        const float u = 16.0f * std::tanh((std::fabs(norm(rng)) + 1e-3f) / 16.0f);
        v = uni(rng) < s ? 0.0f : u * u;
    }
    return h;
}

static bytes build_view(const bytes & w) {
    bytes view(chonk_relu2_view_bytes(H, F));
    chonk_relu2_view_build(w.data(), NB1, H, F, view.data());
    return view;
}

static floats run_dense(const uint8_t * w, const float * h) {
    floats y(F);
    float * out = y.data();
    chonk_a03_cold_dn_chunk(w, NB1, 0, F, H, 1, &h, &out);
    return y;
}

static floats run_sparse(const uint8_t * view, const float * h, int32_t step) {
    floats y(F, NAN);
    uint16_t pairs[H / 2];
    const int32_t n = chonk_relu2_scan(h, H, pairs);
    for (int32_t r = 0; r < F; r += step) {
        chonk_relu2_dn_chunk(view, F, r, std::min(F, r + step), h, pairs, n, y.data());
    }
    return y;
}

// Same bits as the dense kernel (+0 and -0 are equal), and within rounding of an FP64 sum of ggml's own dequantized weights.
static double check_parity(const bytes & w, const floats & h, const char * what) {
    const bytes  view  = build_view(w);
    const floats dense = run_dense(w.data(), h.data());
    for (int32_t step : { 16, 48, 64, 128, F }) {
        const floats sparse = run_sparse(view.data(), h.data(), step);
        for (int32_t r = 0; r < F; ++r) {
            if (!std::isfinite(dense[r]) || sparse[r] != dense[r]) {
                fprintf(stderr, "%s: row %d step %d: dense %.9g sparse %.9g\n", what, r, step, dense[r], sparse[r]);
                std::abort();
            }
        }
    }
    const auto to_float = ggml_get_type_traits(GGML_TYPE_MXFP4)->to_float;
    floats row(H);
    double worst = 0.0;
    for (int32_t r = 0; r < F; ++r) {
        to_float(w.data() + (size_t) r * NB1, row.data(), H);
        double ref = 0.0, mag = 0.0;
        for (int32_t j = 0; j < H; ++j) {
            const double t = (double) row[j] * (double) h[j];
            ref += t;
            mag += std::fabs(t);
        }
        if (mag > 0.0) {
            worst = std::max(worst, std::fabs(ref - (double) dense[r]) / mag);
        } else {
            assert(dense[r] == 0.0f);
        }
    }
    if (worst > 1e-6) {
        fprintf(stderr, "%s: error against the FP64 reference %.3g\n", what, worst);
        std::abort();
    }
    return worst;
}

static void test_view_is_lossless() {
    const bytes w    = random_expert(1, 0, 255);
    const bytes view = build_view(w);
    assert(view.size() == w.size());
    for (size_t r = 0; r < F; ++r) {
        for (size_t g = 0; g < H / 32; ++g) {
            for (size_t b = 0; b < 17; ++b) { // b = 0 is the exponent
                assert(view[(g * 17 + b) * F + r] == w[r * NB1 + g * 17 + b]);
            }
        }
    }
}

static void test_scan() {
    uint16_t pairs[H / 2];
    floats h(H, 0.0f);
    h[5] = -0.0f;
    assert(chonk_relu2_scan(h.data(), H, pairs) == 0);
    for (int32_t j = 0; j < H; ++j) {
        h[j] = 1e-45f; // the smallest subnormal is not an exact zero
        assert(chonk_relu2_scan(h.data(), H, pairs) == 1 && pairs[0] == j / 32 * 16 + j % 16);
        h[j] = 0.0f;
    }
    h[4095] = NAN;
    assert(chonk_relu2_scan(h.data(), H, pairs) == 1 && pairs[0] == 2047);
    std::fill(h.begin(), h.end(), 1.0f);
    assert(chonk_relu2_scan(h.data(), H, pairs) == H / 2);
}

static void test_parity() {
    for (float s : SPARSITY) {
        double worst = 0.0;
        for (uint32_t seed = 0; seed < 8; ++seed) {
            worst = std::max(worst, check_parity(random_expert(100 + seed), random_act(200 + seed, s), "random"));
        }
        printf("parity s=%.2f: bit-identical to dense, error to FP64 %.2g of sum|w*x|\n", s, worst);
    }
}

static void test_edges() {
    const bytes w = random_expert(7);
    const floats none(H, 0.0f);
    check_parity(w, none, "all zero");
    for (int32_t j = 0; j < H; j += 37) { // coprime to 32, so every plane and nibble
        floats h(H, 0.0f);
        h[j] = 3.7f;
        check_parity(w, h, "single neuron");
    }
    floats neg = random_act(8, 0.85f); // not produced by ReLU^2, but the kernel must not depend on the sign
    for (size_t j = 0; j < neg.size(); j += 3) { neg[j] = -neg[j]; }
    check_parity(w, neg, "negative");

    // extreme E8M0 scales, 2^-128 to 2^126 times 0..3: larger codes overflow FP32 in the AVX2 dense kernel
    for (int e : { 0, 1, 2, 254 }) {
        bytes x = random_expert(9, e, e);
        floats h = random_act(10, 0.85f);
        if (e == 254) {
            for (size_t i = 0; i < x.size(); ++i) { if (i % 17) { x[i] &= 0xbb; } }
            for (float & v : h) { v *= 1e-6f; }
        } else {
            for (float & v : h) { v *= 1e6f; }
        }
        check_parity(x, h, "extreme exponent");
    }
    // both extremes in one row
    bytes mix = random_expert(11, 0, 0);
    for (size_t i = 0; i < mix.size(); i += 17) {
        if (i / 17 % 2) {
            mix[i] = 254;
            for (size_t b = 1; b < 17; ++b) { mix[i + b] &= 0xbb; }
        }
    }
    floats h = random_act(12, 0.85f);
    for (float & v : h) { v *= 1e-6f; }
    check_parity(mix, h, "mixed exponents");
}

// up projection -> clamp -> ReLU^2 -> both down paths, with real negative and saturated pre-activations
static void test_pipeline() {
    const size_t nb_up = F / 32 * 17;
    std::mt19937 rng(21);
    bytes up((size_t) H * nb_up);
    for (size_t i = 0; i < up.size(); ++i) { up[i] = (uint8_t) (i % 17 == 0 ? 124 + rng() % 6 : rng() & 255); }
    std::normal_distribution<float> norm(0.0f, 1.0f);
    floats x(F), h(H);
    for (float & v : x) { v = norm(rng); }
    const float * xp = x.data();
    float * hp = h.data();
    chonk_a03_cold_up_chunk(up.data(), nb_up, 0, H, F, 16.0f, 1, &xp, &hp);
    const auto n_zero = std::count(h.begin(), h.end(), 0.0f);
    assert(n_zero > H / 4 && n_zero < 3 * H / 4 && *std::max_element(h.begin(), h.end()) > 250.0f);
    check_parity(random_expert(22), h, "pipeline");
}

static void test_views() {
    std::vector<bytes> w;
    for (uint32_t i = 0; i < 4; ++i) { w.push_back(random_expert(30 + i)); }
    chonk_relu2_views views(H, F, NB1, 100, 2 * (BYTES + 64)); // room for two
    assert(views.capacity() == 2);
    const auto wait = [&](size_t n) {
        for (int i = 0; views.size() < n; ++i) {
            assert(i < 10000);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    };
    assert(!views.get(7, w[0].data()) && !views.get(99, w[1].data())); // the first miss queues nothing
    assert(!views.get(0, w[2].data()));
    views.get(99, w[1].data());
    views.get(7, w[0].data());
    wait(2);
    views.get(0, w[2].data()); // over the budget
    views.get(0, w[2].data());
    const uint8_t * v7 = views.get(7, w[0].data()), * v99 = views.get(99, w[1].data());
    assert(v7 && v99 && (uintptr_t) v7 % 64 == 0 && (uintptr_t) v99 % 64 == 0);
    assert(memcmp(v7, build_view(w[0]).data(), BYTES) == 0 && memcmp(v99, build_view(w[1]).data(), BYTES) == 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    assert(!views.get(0, w[2].data()) && views.size() == 2);

    // destroyed with work in the queue
    chonk_relu2_views busy(H, F, NB1, 4, 4 * (BYTES + 64));
    for (size_t i = 0; i < 8; ++i) { busy.get(i % 4, w[i % 4].data()); }
}

static void test_hist() {
    assert(std::fabs(chonk_relu2_hist::kept_bytes(0.0) - 1.0) < 1e-12 && chonk_relu2_hist::kept_bytes(1.0) == 0.0);
    // 6 rows of 64 neurons: expert 5 gets rows 0, 2, 4, expert 3 gets rows 1 and 5, row 3 is not valid
    const int32_t ids[] = { 5, 3, 5, -1, 5, 3 };
    floats h(6 * 64, 0.0f);
    h[0*64 + 0]  = 1.0f;
    h[2*64 + 16] = 1.0f; // the plane of row 0
    h[4*64 + 33] = 1.0f; // another group
    h[1*64 + 7]  = 1.0f;
    std::fill_n(h.begin() + 3*64, 64, 1.0f); // row 5 stays all zero
    chonk_relu2_hist hist;
    hist.add(2, false, h.data(), 64, ids, 6);
    assert(hist.layers[1].empty() && hist.layers[0].size() == 3);
    const auto & l = hist.layers[0][2];
    const auto is = [&](int m, uint64_t n, uint64_t zeros, uint64_t groups, uint64_t planes) {
        const auto & w = l.win[m];
        return w.n == n && w.zeros == zeros && w.groups == groups && w.planes == planes;
    };
    assert(is(0, 5, 5*64 - 4, 4, 4));
    assert(is(1, 2, 2*64 - 3, 2, 2)); // rows 1+5 and 0+2
    assert(is(2, 1, 64 - 3, 2, 2));   // rows 0+2+4
    assert(is(3, 0, 0, 0, 0) && is(4, 0, 0, 0, 0));
    assert(l.bins[98] == 4 && l.bins[100] == 1);
    assert(std::fabs(chonk_relu2_hist::zeros(l, 0) - 316.0 / 320.0) < 1e-12);
    assert(std::fabs(chonk_relu2_hist::kept(l, 0) - 8.0 / (5 * 34)) < 1e-12);

    // independent zeros follow the closed forms
    const float s = 0.9f;
    chonk_relu2_hist rnd;
    floats x;
    for (uint32_t i = 0; i < 64; ++i) { const floats r = random_act(i, s); x.insert(x.end(), r.begin(), r.end()); }
    const std::vector<int32_t> same(64, 0);
    rnd.add(0, true, x.data(), H, same.data(), 64);
    const auto & r = rnd.layers[1][0];
    for (int m = 0; m < chonk_relu2_hist::N_M; ++m) {
        const double sm = std::pow((double) s, chonk_relu2_hist::M[m]);
        assert(std::fabs(chonk_relu2_hist::zeros(r, m) - sm) < 0.01);
        assert(std::fabs(chonk_relu2_hist::kept(r, m) - chonk_relu2_hist::kept_bytes(sm)) < 0.02);
    }
    const std::string rep = rnd.report();
    assert(rep.find("no data") != std::string::npos && rep.find("M=8: 8 windows") != std::string::npos);
}

// Spinning workers that take row chunks from a counter, as the cold worker pool does.
struct team {
    std::vector<std::thread> threads;
    std::atomic<uint32_t> epoch{0}, done{0};
    std::atomic<bool> stop{false};
    std::function<void()> fn;
    explicit team(int n) {
        for (int i = 1; i < n; ++i) {
            threads.emplace_back([this] {
                for (uint32_t last = 0; ; ) {
                    while (epoch.load(std::memory_order_acquire) == last) { if (stop) { return; } }
                    ++last;
                    fn();
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }
    ~team() {
        stop = true;
        for (auto & t : threads) { t.join(); }
    }
    void run(std::function<void()> f) {
        fn = std::move(f);
        done = 0;
        epoch.fetch_add(1, std::memory_order_release);
        fn();
        while (done.load(std::memory_order_acquire) != threads.size()) {}
    }
};

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double median(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

static std::vector<bytes> load_experts(const std::string & path, size_t n) {
    std::vector<bytes> res;
    gguf_context * g = gguf_init_from_file(path.c_str(), { true, nullptr });
    assert(g);
    FILE * f = std::fopen(path.c_str(), "rb");
    assert(f);
    for (int64_t i = 0; i < gguf_get_n_tensors(g) && res.size() < n; ++i) {
        if (!strstr(gguf_get_tensor_name(g, i), "ffn_down_exps") || gguf_get_tensor_type(g, i) != GGML_TYPE_MXFP4) { continue; }
        const uint64_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i);
#ifdef _WIN32
        assert(_fseeki64(f, (long long) off, SEEK_SET) == 0);
#else
        assert(fseeko(f, (off_t) off, SEEK_SET) == 0);
#endif
        for (size_t left = gguf_get_tensor_size(g, i) / BYTES; left > 0 && res.size() < n; --left) {
            bytes w(BYTES);
            assert(fread(w.data(), 1, BYTES, f) == BYTES);
            res.push_back(std::move(w));
        }
        printf("weights: %s\n", gguf_get_tensor_name(g, i));
    }
    std::fclose(f);
    gguf_free(g);
    return res;
}

static uint8_t * align64(bytes & v) { return v.data() + (64 - (uintptr_t) v.data() % 64) % 64; }

// Both pools are larger than any L3, and every timed call takes the next expert, so the weights come from memory as
// on a cold miss. The two paths alternate, so that other load on the machine hits both.
static void bench(std::vector<bytes> experts) {
    const size_t n = experts.size();
    std::vector<bytes> views;
    std::vector<double> t_build;
    for (const auto & w : experts) {
        bytes v(chonk_relu2_view_bytes(H, F) + 64);
        const double t0 = now_us();
        chonk_relu2_view_build(w.data(), NB1, H, F, align64(v));
        t_build.push_back(now_us() - t0);
        views.push_back(std::move(v));
    }
    printf("%zu experts, %.0f MB per layout, view build %.0f us/expert on one thread\n", n, (double) (n * BYTES) / 1e6, median(t_build));
    printf("%7s %6s %7s %7s %10s %10s %8s\n", "threads", "s", "r(s)", "bytes", "dense us", "sparse us", "speedup");
    for (int nt : { 1, 16 }) {
        team pool(nt);
        for (float s : SPARSITY) {
            std::vector<double> td, ts;
            double kept = 0.0;
            std::vector<floats> acts;
            for (uint32_t i = 0; i < 16; ++i) { acts.push_back(random_act(1000 + i, s)); }
            for (size_t i = 0; i < 2 * n; ++i) {
                const float * h = acts[i % acts.size()].data();
                floats yd(F), ys(F);
                const uint8_t * w = experts[i % n].data();
                const uint8_t * v = align64(views[(i + n / 2) % n]);
                std::atomic<int32_t> next{0};
                double t0 = now_us();
                pool.run([&] {
                    float * out = yd.data();
                    for (int32_t r; (r = next.fetch_add(16)) < F; ) { chonk_a03_cold_dn_chunk(w, NB1, r, r + 16, H, 1, &h, &out); }
                });
                td.push_back(now_us() - t0);
                next = 0;
                t0 = now_us();
                pool.run([&] {
                    uint16_t pairs[H / 2];
                    int32_t np = -1;
                    for (int32_t r; (r = next.fetch_add(CHONK_RELU2_ROW_STEP)) < F; ) {
                        if (np < 0) { np = chonk_relu2_scan(h, H, pairs); }
                        chonk_relu2_dn_chunk(v, F, r, std::min(F, r + CHONK_RELU2_ROW_STEP), h, pairs, np, ys.data());
                    }
                });
                ts.push_back(now_us() - t0);
                uint16_t pairs[H / 2];
                const int32_t np = chonk_relu2_scan(h, H, pairs);
                int32_t ng = 0;
                for (int32_t k = 0; k < np; ++k) { ng += k == 0 || pairs[k] / 16 != pairs[k - 1] / 16; }
                kept += (double) (np + ng) / (double) NB1;
            }
            const double d = median(td), p = median(ts);
            printf("%7d %6.2f %7.4f %7.4f %10.2f %10.2f %7.2fx\n", nt, s, chonk_relu2_hist::kept_bytes(s), kept / (double) (2 * n), d, p, d / p);
        }
    }
}

int main(int argc, char ** argv) {
    bool do_bench = false;
    std::string gguf;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--bench")) { do_bench = true; }
        else if (!strcmp(argv[i], "--gguf") && i + 1 < argc) { gguf = argv[++i]; }
        else { fprintf(stderr, "usage: %s [--bench] [--gguf file]\n", argv[0]); return 2; }
    }
    if (!chonk_a03_avx512_available()) {
        printf("skipped: no AVX2\n");
        return 0;
    }
    test_view_is_lossless();
    test_scan();
    test_parity();
    test_edges();
    test_pipeline();
    test_views();
    test_hist();

    std::vector<bytes> experts;
    if (!gguf.empty()) {
        experts = load_experts(gguf, do_bench ? 256 : 16);
        assert(!experts.empty());
        for (size_t i = 0; i < std::min<size_t>(experts.size(), 16); ++i) {
            for (float s : SPARSITY) { check_parity(experts[i], random_act((uint32_t) i, s), "real weights"); }
        }
        printf("parity on real weights: bit-identical\n");
    }
    if (do_bench) {
        for (uint32_t i = (uint32_t) experts.size(); i < 256; ++i) { experts.push_back(random_expert(i)); }
        bench(std::move(experts));
    }
    printf("OK\n");
    return 0;
}
