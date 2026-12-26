// CPU tests of the chonk prefill code. No GPU, model or network.
// Usage: test-chonk-prefill [--only <suite> [args]]
// These modes also need the environment that tests/CMakeLists.txt sets:
//   --only q8-prefill int8|mx, --only pp32k-parity --prefill|--w4a4
// Optional 2 GiB fixture: --only proxy full

#ifdef CHONK_TEST_INTERNALS
#define CHONK_PP_PROXY
#include "ggml-quants.h"
#include "ggml-cpp.h"
#include "ggml-chonk-prefill-batch.h"
#endif

#ifdef CHONK_TEST_CPU
#include "ggml-cpu.h"
#endif

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-chonk-sweep.h"
#include "chonk-test.h"
#include "ggml-chonk-pp.h"
#include "../../ggml/src/ggml-cuda/chonk/chonk-prefill.cuh"
#include "../../src/chonk/chonk-prefill.h"
#include "../../src/chonk/chonk-runtime.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// Last, so that assert stays on in release builds.
#undef NDEBUG
#include <cassert>

// ---- gdp3-mma ----

// Standalone arithmetic oracle. Emulate the three BF16 products per k16
// fragment with FP32 FMAs. This does not model hardware MMA rounding.

namespace suite_gdp3_mma {

namespace {
constexpr int D = 128, V = 64, C = 16, R = 3;
constexpr int chunk = C/R;
using row = std::array<float, D>;
using values = std::array<float, V>;
using state = std::array<row, V>;

struct token {
    row q, k[R];
    values v[R];
    float g, beta[R];
};

float bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

struct split {
    float hi = 0, lo = 0;
    split() = default;
    explicit split(float x) : hi(bf16(x)), lo(bf16(x - hi)) {}
};

template <int K>
float product(const split * a, const split * b, float x = 0) {
    for (int k = 0; k < K; k += 16) {
        for (int j = k; j < k+16; ++j) { x = std::fma(a[j].lo, b[j].hi, x); }
        for (int j = k; j < k+16; ++j) { x = std::fma(a[j].hi, b[j].lo, x); }
        for (int j = k; j < k+16; ++j) { x = std::fma(a[j].hi, b[j].hi, x); }
    }
    return x;
}

float dot(const row & a, const row & b) {
    float lane[32] = {};
    for (int d = 0; d < D; ++d) {
        lane[d%32] = std::fma(a[d], b[d], lane[d%32]);
    }
    for (int s = 16; s; s /= 2) {
        for (int j = 0; j < s; ++j) { lane[j] += lane[j+s]; }
    }
    return lane[0];
}

void scalar(const token & in, state & s, values & out) {
    const float decay = std::exp(in.g);
    for (int c = 0; c < V; ++c) {
        for (float & x : s[c]) { x *= decay; }
        for (int r = 0; r < R; ++r) {
            const float e = in.beta[r]*(in.v[r][c] - dot(s[c], in.k[r]));
            for (int d = 0; d < D; ++d) {
                s[c][d] = std::fma(in.k[r][d], e, s[c][d]);
            }
        }
        out[c] = dot(s[c], in.q)*(1.f/std::sqrt(float(D)));
    }
}

void wy(const token * in, int n, state & s, values * out) {
    split k[C][D], kt[D][C], q[chunk][D], inverse[C][C], p[chunk][C];
    float lower[C][C] = {};
    auto decay = [&](int start, int end) {
        float f = 1.f;
        for (int i = start; i <= end; ++i) { f *= std::exp(in[i].g); }
        return f;
    };
    for (int i = 0; i < n*R; ++i) {
        const int t = i/R;
        for (int d = 0; d < D; ++d) {
            k[i][d] = kt[d][i] = split(in[t].k[i%R][d]);
            if (i%R == R-1) { q[t][d] = split(in[t].q[d]); }
        }
        float y[C] = {};
        y[i] = 1;
        for (int j = 0; j < i; ++j) {
            lower[i][j] = product<D>(k[i], k[j])*decay(j/R + 1, t)*in[t].beta[i%R];
            y[j] = -lower[i][j];
        }
        for (int pivot = i-1; pivot > 0; --pivot) {
            for (int j = 0; j < pivot; ++j) {
                y[j] = std::fma(-y[pivot], lower[pivot][j], y[j]);
            }
        }
        for (int j = 0; j <= i; ++j) {
            inverse[i][j] = split(y[j]);
            if (i%R == R-1) { p[t][j] = split(product<D>(q[t], k[j])*decay(j/R + 1, t)); }
        }
    }
    for (int c = 0; c < V; ++c) {
        split prev[D], delta[C], solved[C], tail[C];
        for (int d = 0; d < D; ++d) { prev[d] = split(s[c][d]); }
        for (int i = 0; i < n*R; ++i) {
            const int t = i/R;
            delta[i] = split(in[t].beta[i%R]*(in[t].v[i%R][c] - decay(0, t)*product<D>(k[i], prev)));
        }
        for (int i = 0; i < n*R; ++i) {
            solved[i] = split(product<C>(inverse[i], delta));
            tail[i] = split((solved[i].hi + solved[i].lo)*decay(i/R + 1, n-1));
        }
        for (int t = 0; t < n; ++t) {
            out[t][c] = (decay(0, t)*product<D>(q[t], prev) + product<C>(p[t], solved))*(1.f/std::sqrt(float(D)));
        }
        const float f = decay(0, n-1);
        for (int d = 0; d < D; ++d) { s[c][d] = product<C>(kt[d], tail, f*s[c][d]); }
    }
}

bool check(int n, bool bfloat, bool extreme) {
    std::mt19937 rng(31337 + n);
    auto randf = [&]() { return float(rng() >> 8)/8388608.f - 1.f; };
    auto round_input = [&](float x) { return bfloat ? bf16(x) : x; };
    auto normalize = [&](row & a) {
        float norm = 0;
        for (float & x : a) { x = randf(); norm += x*x; }
        for (float & x : a) { x = round_input(x/std::sqrt(norm)); }
    };
    state ref;
    for (auto & col : ref) { for (auto & x : col) { x = randf()*0.25f; } }
    state got = ref;
    std::vector<token> input(n);
    for (int t = 0; t < n; ++t) {
        auto & x = input[t];
        normalize(x.q);
        x.g = -0.02f*std::abs(randf());
        if (extreme) {
            const float gates[] = { -1.e30f, -0.5f, 0, -1.e-7f, -100.f, -4.f, -0.01f };
            x.g = gates[t%7];
        }
        for (int r = 0; r < R; ++r) {
            normalize(x.k[r]);
            if (extreme && r == 1) { x.k[r] = x.k[0]; }
            for (auto & v : x.v[r]) { v = round_input(randf()); }
            x.beta[r] = extreme && t%3 == 0 ? float(r != 2) : 0.5f*(randf() + 1);
        }
    }
    float max_out = 0, max_state = 0;
    auto compare = [](float & worst, float a, float b) {
        const float err = std::abs(a-b);
        worst = std::isfinite(err) ? std::max(worst, err) : INFINITY;
    };
    // Restart at an unaligned tile boundary with just the FP32 state.
    constexpr int tile = 2048;
    for (int start = 0; start < n; start += tile) {
        const int end = std::min(start + tile, n);
        for (int i = start; i < end; i += chunk) {
            const int valid = std::min(chunk, end-i);
            values out[chunk] = {};
            wy(input.data()+i, valid, got, out);
            for (int j = 0; j < valid; ++j) {
                values expected;
                scalar(input[i+j], ref, expected);
                for (int c = 0; c < V; ++c) { compare(max_out, expected[c], out[j][c]); }
            }
            for (int c = 0; c < V; ++c) {
                for (int d = 0; d < D; ++d) { compare(max_state, ref[c][d], got[c][d]); }
            }
        }
    }
    std::printf("n=%d %s extreme=%d max_output=%.9g max_state=%.9g\n",
                n, bfloat ? "BF16" : "F32", extreme, max_out, max_state);
    return max_out < 1.e-4f && max_state < 1.e-4f;
}
} // namespace

static int run(int, char **) {
    bool ok = true;
    for (int n : {1, 5, 16, 17, 32, 63, 64, 128, 2048, 2065}) {
        for (bool bf : {false, true}) {
            for (bool extreme : {false, true}) { ok &= check(n, bf, extreme); }
        }
    }
    return ok ? 0 : 1;
}

} // namespace suite_gdp3_mma

// ---- pp-fusion ----

namespace suite_pp_fusion {

using namespace chonk_pp;

static bool test_gate() {
    if (sparse_width(nullptr) != 1 || sparse_width("0") != 1 || sparse_width("4x") != 1 ||
        sparse_width("4") != 4 || sparse_width("8") != 8 || sparse_tile(32768, 0, 1) ||
        sparse_tile(4095, 2048, 1) || sparse_tile(4096, 2049, 1)) { return false; }
    for (int width : {1, 4, 8}) {
        for (int tiles : {8, 16}) {
            int hits = 0;
            for (int i = 0; i < tiles; ++i) {
                const int keys = (i+1)*2048;
                const int got = sparse_tile(keys, 2048, width);
                if (got != (i == 0 ? 0 : keys >= width*4096 ? width : 1)) { return false; }
                hits += got != 0;
            }
            if (hits != tiles-1) { return false; }
        }
    }
    return true;
}

static bool test_conv(int tokens, int slots) {
    const int tail = slots + 3;
    std::vector<float> q(nq*tokens), k(nk*tokens), v(nv*tokens), state(nc*3), weights(nc*4);
    std::vector<float> out(nc*(tokens+tail)), row(tokens+3);
    uint32_t seed = 1;
    for (auto * x : { &q, &k, &v, &state, &weights }) {
        for (float & y : *x) {
            seed = 1664525u*seed + 1013904223u;
            y = (int(seed >> 16)-32768)/16384.0f;
        }
    }
    for (int c = 0; c < nc; ++c) {
        for (int first = 0; first < tokens; first += chunk) {
            conv_chunk(q.data(), k.data(), v.data(), state.data(), weights.data(), out.data(), c, first, tokens, tail);
        }
        // Materialize one full history || QKV row as the unfused convolution sees it.
        std::memcpy(row.data(), &state[3*c], 3*sizeof(float));
        for (int i = 0; i < tokens; ++i) {
            row[3+i] = c < nq ? q[nq*i+c] : c < nq+nk ? k[nk*i+c-nq] : v[nv*i+c-nq-nk];
        }
        for (int i = 0; i < tokens; ++i) {
            float sum = 0;
            for (int j = 0; j < 4; ++j) { sum += row[i+j]*weights[c*4+j]; }
            sum += 0.0f;
            const float ref = sum/(1.0f + expf(-sum));
            if (std::memcmp(&ref, &out[i*nc+c], sizeof(float))) { return false; }
        }
        for (int slot = 0; slot < slots; ++slot) {
            if (std::memcmp(&row[tokens-slot], &out[nc*tokens+c*tail+slots-slot], 3*sizeof(float))) { return false; }
        }
    }
    return true;
}

static int run(int, char **) {
    if (!test_gate()) { return 1; }
    if (!test_conv(32, 1) || !test_conv(47, 4) || !test_conv(2044, 1) || !test_conv(2048, 4)) { return 2; }
    std::puts("PP16K 7/8, PP32K 15/16 at widths 1/4/8. CPU conv, SiLU and rollback bytes match.");
    return 0;
}

} // namespace suite_pp_fusion

// ---- q8-prefill ----

// CPU-only numerical model. No CUDA initialization or model files.

namespace suite_q8_prefill {

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d failed %s\n", __LINE__, #c); std::abort(); } } while (0)

using namespace chonk_q8;

static void policy() {
    CHECK(!enabled(nullptr) && !enabled("0") && !enabled("10") && enabled("1"));
    alignas(128) char buf[4096];
    key w{buf, 3072, 4096, 3264, 3264, 1};
    key x{buf+128, 3072, 2048, 12352, 12288, 2};
    key y{buf+256, 4096, 2048, 16448, 16384, 2};
    CHECK(eligible(w,x,y));
    key down{buf,12288,3072,13056,13056,1};
    key wide{buf+128,12288,2048,49152,49152,2};
    key out{buf+256,3072,2048,12288,12288,2};
    CHECK(eligible(down,wide,out) && mx_bytes(2048,12288) <= activation_bytes);
    CHECK(mx_bytes(2044,3072) == 2044*3072 + 2048*96);
    CHECK(mx_bytes(4,32) == 256 + 512);
    // Enumerate physical bytes in cuBLASLt tile order, including padded edges.
    for (size_t i = 0; i < 6*512; ++i) {
        size_t r = i/(3*512)*128 + i%16/4*32 + i%512/16;
        size_t b = i/512%3*4 + i%4;
        CHECK(scale_offset(r,b,320) == i);
    }
    for (size_t n : {1, 511, 512, 513, 2048, 2049}) {
        x.rows = y.rows = n;
        CHECK(eligible(w,x,y) == (n >= 512 && n <= 2048));
    }
    x.rows = y.rows = 2048;
    key bad = x; bad.stride = 12287; CHECK(!eligible(w,bad,y));
    bad = x; bad.data = buf+1; CHECK(!eligible(w,bad,y));
    bad = y; bad.stride++; CHECK(!eligible(w,x,bad));
    bad = w; bad.k--; CHECK(!eligible(bad,x,y));
    bad = w; bad.rows--; CHECK(!eligible(bad,x,y));
    CHECK(quant(-128,1) == -127 && quant(200,1) == 127 && quant(0,0) == 0);
    CHECK(quant(-1,2) == -1 && quant(1,2) == 1 && output(99,0,1) == 0);
    CHECK(int64_t(127)*127*131072 < INT32_MAX);
    cache state;
    std::unique_ptr<char[]> scratch(new char[activation_bytes+weight_bytes]);
    state.base = scratch.get();
    bool fresh;
    char * first = nullptr;
    for (int tile = 0; tile < 16; ++tile) {
        state.graph(true);
        char * a = state.weight(w, fresh);
        if (!tile) { first = a; }
        CHECK(a && a == first && fresh == (tile == 0));
        for (int proj = 0; proj < 6; ++proj) { CHECK(state.reuse(x,false,8192) == (proj != 0)); }
    }
    CHECK(state.hits == 80 && state.conversions == 1);
    state.written(buf,128); // touches synthetic weight, invalidates both
    CHECK(!state.count && !state.input.data);
    state.graph(true);
    CHECK(!state.reuse(x,false,8192));
    state.written(buf,128);
    CHECK(state.reuse(x,false,4096));
    state.written(buf+127,2);
    CHECK(!state.reuse(x,false,4096));
    x.stride += 4; CHECK(!state.reuse(x,false,4096));
    x.type++; CHECK(!state.reuse(x,false,4096));
    x.rows--; CHECK(!state.reuse(x,false,4096));
    CHECK(!state.reuse(x,false,8192));
    CHECK(!state.reuse(x,true,4096) && state.reuse(x,true,4096));
    state.graph(false); CHECK(!state.serial && !state.input.data);
    for (int i = 0; i < 8; ++i) {
        w.data = buf+i*128;
        CHECK(bool(state.weight(w,fresh)) == (i < 7));
    }
    state.layer();
    CHECK(state.weight(w,fresh) == first && fresh);
    state.layer();
    state.mx = true;
    scratch.reset(new char[activation_bytes+mx_weight_bytes+mx_workspace]);
    state.base = scratch.get();
    CHECK(state.weight(down,fresh) == state.base+activation_bytes && fresh);
    CHECK(state.weight(down,fresh) == state.base+activation_bytes && !fresh);
    CHECK(state.weight(w,fresh) == state.base+activation_bytes+mx_bytes(3072,12288) && fresh);
    CHECK(state.used == mx_bytes(3072,12288)+mx_bytes(4096,3072));
    down.data = buf+512;
    CHECK(state.weight(down,fresh) && fresh);
    down.data = buf+768;
    CHECK(state.weight(down,fresh) && fresh);
    down.data = buf+1024;
    CHECK(!state.weight(down,fresh) && !fresh);
}

struct d4 { float d[4]; int8_t q[128]; };
static_assert(sizeof(d4) == 144);
static double log_z(const std::vector<float> & z) {
    double sum = 0;
    for (auto v : z) { sum += std::exp(double(v)); }
    return std::log(sum);
}

static void accuracy(bool outliers) {
    // 32 token rows and 128 output rows. Padded input and output strides.
    constexpr int k = 3072, m = 128, n = 32, stride = k+16;
    std::mt19937 gen(71021);
    std::normal_distribution<float> normal;
    std::vector<float> x(n*stride), dw(m), dx(n), scales(m*k/32);
    std::vector<int8_t> q(m*k), a(m*k), b(n*k);
    std::vector<d4> packed(n*k/128);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < k; j += 32) {
            float raw[32], peak = 0;
            for (auto & v : raw) {
                v = normal(gen)/std::sqrt(float(k));
                if (outliers && gen()%1000 == 0) { v *= 20.f; }
                peak = std::max(peak, std::abs(v));
            }
            float d = ggml_fp16_to_fp32(ggml_fp32_to_fp16(peak/127));
            scales[(i*k+j)/32] = d;
            dw[i] = std::max(dw[i],std::abs(d));
            for (int l = 0; l < 32; ++l) { q[i*k+j+l] = quant(raw[l], d); }
        }
        for (int j = i*k; j < (i+1)*k; ++j) {
            a[j] = quant(q[j]*scales[j/32],dw[i]);
        }
    }
    for (int t = 0; t < n; ++t) {
        float * row = &x[t*stride];
        for (int j = 0; j < k; ++j) {
            row[j] = normal(gen);
            dx[t] = std::max(dx[t], std::abs(row[j]));
        }
        dx[t] /= 127;
        for (int j = 0; j < k; ++j) { b[t*k+j] = quant(row[j],dx[t]); }
        for (int j = 0; j < k; j += 32) {
            d4 & p = packed[j/128*n+t];
            float peak = 0;
            for (int l = 0; l < 32; ++l) { peak = std::max(peak,std::abs(row[j+l])); }
            float inv = 127.f/peak;
            p.d[j%128/32] = 1.f/inv;
            for (int l = 0; l < 32; ++l) { p.q[j%128+l] = int8_t(roundf(row[j+l]*inv)); }
        }
    }

    double err = 0, norm = 0, kl = 0;
    std::vector<float> dst(n*(m+4), -999.f), ref(m), approx(m);
    for (int t = 0; t < n; ++t) {
        for (int i = 0; i < m; ++i) {
            float exact = 0, staged = 0;
            double fp = 0;
            int32_t acc = 0;
            int64_t check = 0;
            for (int j = 0; j < k; j += 32) {
                const d4 & p = packed[j/128*n+t];
                int dot = 0;
                for (int l = 0; l < 32; ++l) {
                    int u = i*k+j+l, v = t*k+j+l;
                    dot += q[u]*p.q[j%128+l];
                    fp += double(q[u])*scales[u/32]*x[t*stride+j+l];
                    acc += int(a[u])*b[v];
                    int wa = std::clamp(int(std::lround(q[u]*scales[u/32]/dw[i])), -127, 127);
                    int xb = std::clamp(int(std::lround(x[t*stride+j+l]/dx[t])), -127, 127);
                    check += wa*xb;
                }
                exact += dot*scales[(i*k+j)/32]*p.d[j%128/32];
            }
            // Simulate both 16-byte copy groups, including their token stride.
            for (int j = 0; j < k; j += 256) {
                d4 bank[2];
                for (int h = 0; h < 2; ++h) {
                    std::memcpy(&bank[h], &packed[(j/128+h)*n+t], sizeof(d4));
                }
                for (int h = 0; h < 2; ++h) {
                    for (int r = 0; r < 4; ++r) {
                        int u = i*k+j+h*128+r*32, dot = 0;
                        for (int l = 0; l < 32; ++l) { dot += q[u+l]*bank[h].q[r*32+l]; }
                        staged += dot*scales[u/32]*bank[h].d[r];
                    }
                }
            }
            CHECK(!std::memcmp(&exact,&staged,sizeof(float)));
            CHECK(acc == check);
            dst[t*(m+4)+i] = output(acc,dw[i],dx[t]);
            CHECK(dst[t*(m+4)+i] == float(check)*dw[i]*dx[t]);
            ref[i] = float(fp);
            approx[i] = dst[t*(m+4)+i];
            err += (fp-approx[i])*(fp-approx[i]);
            norm += fp*fp;
        }
        CHECK(dst[t*(m+4)+m] == -999.f);
        double z0 = log_z(ref), z1 = log_z(approx);
        for (int i = 0; i < m; ++i) {
            kl += std::exp(ref[i]-z0)*((ref[i]-z0)-(approx[i]-z1));
        }
    }
    double rel = std::sqrt(err/norm);
    kl /= n;
    printf("%s exact=%d/%d row_scaled_rel_l2=%.9f mean_logit_kl=%.9f\n",
           outliers ? "outliers" : "gaussian", n*m,n*m,rel,kl);
    CHECK(rel > 0 && rel < (outliers ? 0.20 : 0.03) && kl >= 0 && kl < (outliers ? 0.05 : 0.001));
}

static int run(int argc, char ** argv) {
    const bool expect_int8 = argc == 2 && !std::strcmp(argv[1], "int8");
    CHECK(row_scaled() == expect_int8);
    const bool expect_mx = argc == 2 && !std::strcmp(argv[1], "mx");
    CHECK(mxfp8_requested() == expect_mx);
    CHECK(reserve() == (expect_int8 ? 128u << 20 : 0));
    // The mxfp8 arena: 32 MiB of activations, 144 MiB of weights and 8 MiB of cuBLASLt workspace.
    CHECK(reserve(true) == (expect_mx ? 184u << 20 : reserve()));
    policy();
    accuracy(false);
    accuracy(true);
    return 0;
}

} // namespace suite_q8_prefill

#undef CHECK

#ifdef CHONK_TEST_INTERNALS

// ---- dsa-radix ----

// Standalone C++17 simulation of one CTA. No CUDA runtime required.

namespace suite_dsa_radix {

using namespace chonk_dsa;

static void check(const std::vector<uint32_t> & bits, int k) {
    const int n = int(bits.size());
    std::vector<uint32_t> keys(n);
    std::transform(bits.begin(), bits.end(), keys.begin(), ordered);
    std::vector<int> ref(n);
    std::iota(ref.begin(), ref.end(), 0);
    // Independent stock float-bit ordering, including the sign and payload of NaNs.
    auto stock = [&](int i) { return bits[i] ^ ((bits[i] >> 31) ? UINT32_MAX : 0x80000000u); };
    std::stable_sort(ref.begin(), ref.end(), [&](int i, int j) { return stock(i) > stock(j); });
    ref.resize(k);
    const auto cutoff = stock(ref.back());
    const auto ties = std::find_if(ref.begin(), ref.end(), [&](int i) { return stock(i) == cutoff; });
    std::sort(ref.begin(), ties);

    boundary b{0, k};
    for (int pass = 0; pass < 3; ++pass) {
        const digit d(pass);
        std::array<int, 2048> hist{};
        for (auto key : keys) {
            if (d.matches(key, b.key)) {
                ++hist[d.bin(key)];
            }
        }
        int before = 0;
        for (int t = 0; t < 256; ++t) {
            const int count = d.count(hist.data(), t);
            if (before + count >= b.rank) {
                b = d.select(hist.data(), t, b, before);
                break;
            }
            before += count;
        }
    }
    assert(b.key == cutoff && b.rank == ref.end() - ties);
    std::vector<int> out(k, -1);
    int gt = 0, eq = k - b.rank;
    for (int warp = 0; warp < 8; ++warp) {
        const int span = warp_span(n);
        for (int i = warp*span; i < std::min(n, (warp + 1)*span); ++i) {
            if (keys[i] > b.key) {
                out.at(gt++) = i;
            } else if (keys[i] == b.key && eq < k) {
                out.at(eq++) = i;
            }
        }
    }
    assert(ref == out);
}

static int run(int, char **) {
    std::mt19937 rng(123);
    int cases = 0;
    for (int threshold : {1, 2}) {
        for (int64_t ncols : {int64_t(2047), int64_t(2048), int64_t(65535), int64_t(65536),
                              int64_t(65537), int64_t(66560), int64_t(81920), int64_t(131072),
                              int64_t(131073), int64_t(140000)}) {
            for (int64_t nrows : {int64_t(0), int64_t(1), int64_t(2), int64_t(3), int64_t(4), int64_t(16), int64_t(17)}) {
                for (int64_t k : {int64_t(0), int64_t(32), int64_t(33), int64_t(2048), int64_t(2049)}) {
                    const bool expect = ncols >= 2048 && ncols <= 65536 &&
                                        nrows > threshold && k > 0 && k <= 2048;
                    assert(radix_eligible(ncols, nrows, k, threshold) == expect);
                }
            }
        }
        assert(use_bitmaps(65536, true) && !use_bitmaps(65536, false));
        assert(!use_bitmaps(65537, true));
        assert(!radix_eligible(65536, int64_t(INT32_MAX) + 1, 1, threshold));
    }
    for (int n : {4096, 4097, 8192, 16384, 32767, 32768, 65536, 65537, 81920, 131071, 131072}) {
        std::vector<uint32_t> bits(n);
        bits.back() = 0x3f800000u; // the winning column can exceed UINT16_MAX
        check(bits, 1);
        ++cases;
        for (int mode = 0; mode < 6; ++mode) {
            constexpr uint32_t edge[] = {0, 0x80000000, 0xff800000, 0x7f800000, 0x7fc00001, 0xffc00001, 0x7f800001};
            for (auto & x : bits) {
                const auto r = rng();
                x = mode == 0 ? r : mode == 1 ? edge[r % 7] : mode == 2 ? 0xff800000 :
                    mode == 3 ? 0x40000000 + r % 1024 : mode == 4 ? (r % 8 ? 0 : r) : r % 4096;
            }
            for (int k : {1, 31, 512, 1023, 2047, 2048}) {
                check(bits, k);
                ++cases;
            }
        }
    }
    std::printf("%d radix cases passed\n", cases);
    return 0;
}

} // namespace suite_dsa_radix

// ---- gdp-overlap ----

// CPU checks of the GDP stream overlap: launch order, slot views, graph guards and memory budget. The CUDA kernel and
// the graphs of the real model are not covered here.

namespace suite_gdp_overlap {

using namespace chonk_pp;

// Two streams with vector clocks. An access races when the last conflicting one does not happen before it.
struct streams_sim {
    using clock = std::array<int, 2>;
    struct cell { int value = -1; int writer = -1, epoch = 0; clock reads = {}; };

    clock now[2] = {}, ready[2] = {}, done[2] = {};
    std::map<std::string, cell> mem;
    bool ok = true;

    static void join(clock & a, const clock & b) { for (int i = 0; i < 2; ++i) { a[i] = std::max(a[i], b[i]); } }
    void op(int s) { ++now[s][s]; }
    void expect(bool good) { if (!good) { ok = false; } } // read() also clears ok, so the argument comes first
    int read(int s, const std::string & name) {
        auto & c = mem[name];
        ok &= c.writer < 0 || now[s][c.writer] >= c.epoch;
        c.reads[s] = now[s][s];
        return c.value;
    }
    void write(int s, const std::string & name, int value) {
        auto & c = mem[name];
        ok &= c.writer < 0 || now[s][c.writer] >= c.epoch;
        ok &= now[s][1-s] >= c.reads[1-s];
        c = {value, s, now[s][s], {}};
    }
};

// Runs one layer and leaves out the call number `skip`. Returns whether every stage saw the right data without a race.
static bool simulate(uint32_t nt, int skip, std::vector<std::string> & calls, bool clear = true) {
    streams_sim sim;
    sim.mem["state"].value = clear ? 777 : -1; // a stale state when there is something to clear
    std::vector<int> posted;
    calls.clear();
    auto run = [&](const std::string & name) {
        calls.push_back(name);
        return int(calls.size()) - 1 != skip;
    };
    auto at = [](const char * name, int s) { return name + std::to_string(s); };
    gdp_overlap_ops ops;
    ops.begin = ops.end = [](uint32_t) { return true; };
    ops.pre = [&](uint32_t i, int s) {
        assert(s == int(i%2));
        if (!run("pre")) { return true; }
        sim.op(0);
        const int x = sim.read(0, at("tile", i));
        sim.expect(x == -1); // the old streams
        for (auto * name : {"in", "gate"}) { sim.write(0, at(name, s), i); }
        if (i == 0 && clear) { sim.write(0, "state", -1); }
        return true;
    };
    ops.ready = [&](int s) { if (run("ready")) { sim.ready[s] = sim.now[0]; } return true; };
    ops.gdp = [&](uint32_t i, int s) { // like ggml_cuda_sweep_gdp_launch
        if (!run("gdp")) { return true; }
        streams_sim::join(sim.now[1], sim.ready[s]);
        sim.op(1);
        sim.expect(sim.read(1, at("in", s)) == int(i) && sim.read(1, "state") == int(i)-1);
        sim.write(1, at("out", s), i);
        sim.write(1, "state", i);
        sim.done[s] = sim.now[1];
        return true;
    };
    ops.wait = [&](int s) { if (run("wait")) { streams_sim::join(sim.now[0], sim.done[s]); } return true; };
    ops.post = [&](uint32_t i, int s) {
        if (!run("post")) { return true; }
        sim.op(0);
        sim.expect(sim.read(0, at("out", s)) == int(i) && sim.read(0, at("gate", s)) == int(i));
        sim.write(0, at("tile", i), 1000 + i);
        posted.push_back(i);
        return true;
    };
    assert(gdp_overlap_run(nt, ops));
    // The next pass on stream 0 reads the final state and all tiles.
    sim.op(0);
    sim.expect(sim.read(0, "state") == int(nt)-1 && posted.size() == nt);
    for (uint32_t i = 0; i < nt; ++i) { sim.expect(i < posted.size() && posted[i] == int(i) && sim.read(0, at("tile", i)) == int(1000 + i)); }
    return sim.ok;
}

static void test_schedule() {
    std::vector<std::string> calls, dropped;
    for (uint32_t nt = 1; nt <= 16; ++nt) {
        assert(simulate(nt, -1, calls) && simulate(nt, -1, calls, false));
        const auto all = calls;
        size_t redundant = 0;
        for (size_t k = 0; k < all.size(); ++k) {
            // Only the repeated wait in front of a stage A may be missing without a race.
            const bool repeated = all[k] == "wait" && k+1 < all.size() && all[k+1] == "pre";
            redundant += repeated;
            assert(simulate(nt, int(k), dropped) == repeated);
        }
        assert(redundant == (nt > 2 ? nt-2 : 0));
        assert(size_t(std::count(all.begin(), all.end(), "gdp")) == nt);
        assert(size_t(std::count(all.begin(), all.end(), "wait")) == nt + redundant);
    }
    assert(simulate(4, -1, calls));
    const std::vector<std::string> expected = {
        "pre", "ready", "gdp",
        "pre", "ready", "gdp", "wait", "post",
        "wait", "pre", "ready", "gdp", "wait", "post",
        "wait", "pre", "ready", "gdp", "wait", "post", "wait", "post" };
    assert(calls == expected);

    // A failed call stops the launches at once.
    for (int fail = 0; fail < 22; ++fail) {
        int n = 0;
        auto step = [&]() { return n++ != fail; };
        gdp_overlap_ops ops;
        ops.begin = ops.end = [](uint32_t) { return true; };
        ops.pre = ops.gdp = ops.post = [&](uint32_t, int) { return step(); };
        ops.ready = ops.wait = [&](int) { return step(); };
        assert(!gdp_overlap_run(4, ops) && n == fail+1);
    }
}

static void test_budget() {
    // The formula has to match the tensors.
    for (int64_t rows : {1024, 2048}) {
        ggml_context_ptr ctx(ggml_init({16*ggml_tensor_overhead(), nullptr, true}));
        const auto slots = gdp_slots::make(ctx.get(), rows);
        uint64_t bytes = 0;
        for (auto * t : slots.all()) {
            assert(t->nb[2] % 128 == 0); // no padding between the tensors
            bytes += ggml_nbytes(t);
        }
        assert(bytes == gdp_overlap_bytes(rows));
    }
    static_assert(gdp_slot_bytes(2048) == 165421056 && gdp_overlap_bytes(2048) == 330842112, "slot size");
    printf("slots: %llu bytes for 2048 rows, %llu for 1024\n", (unsigned long long) gdp_overlap_bytes(2048), (unsigned long long) gdp_overlap_bytes(1024));

    const uint64_t need = gdp_overlap_bytes(2048) + gdp_overlap_slack;
    for (uint64_t cap : {21886*mib, 18432*mib, 30078*mib}) { // 24 GiB, 24 GiB with the Q8 cache, 32 GiB
        // The largest fixed use that still fits, and one byte more.
        const uint64_t extra = 1536*mib, limit = cap - extra - need - 1;
        assert(gdp_overlap_fits(extra, 2048, cap, limit) && !gdp_overlap_fits(extra, 2048, cap, limit + 1));
        assert(!gdp_overlap_fits(0, 2048, cap, cap) && !gdp_overlap_fits(0, 2048, cap, cap + 1));
        assert(!gdp_overlap_fits(cap, 2048, cap, 0) && !gdp_overlap_fits(UINT64_MAX, 2048, cap, 0));
        for (uint64_t fixed = 0; fixed < cap; fixed += 97*mib) {
            const auto plan = layer_plan::make(32768, 2048, cap, fixed, true, true);
            if (plan.width && gdp_overlap_fits(plan.extra_bytes(), plan.physical, cap, fixed)) {
                assert(fixed + plan.extra_bytes() + gdp_overlap_bytes(plan.physical) < cap);
                for (uint32_t w = 0; w < plan.rows; w += plan.width) {
                    for (uint32_t i = 0; i < plan.tiles(w); ++i) {
                        const auto n = plan.tile(i, w).count;
                        assert(n >= 32 && n <= plan.physical); // the range of the fused convolution
                    }
                }
            }
        }
    }

    const gdp_overlap_config good = { true, true, true, true, false, 128, 64, 24, 3, 4, 2048, 0, 0 };
    assert(!gdp_overlap_declined(good));
    auto declined = [&](auto change) { auto c = good; change(c); return gdp_overlap_declined(c) != nullptr; };
    using cfg = gdp_overlap_config;
    assert(declined([](cfg & c) { c.grouped = false; }) && declined([](cfg & c) { c.compact = false; }));
    assert(declined([](cfg & c) { c.fused = false; }) && declined([](cfg & c) { c.v2 = false; }) && declined([](cfg & c) { c.tree = true; }));
    assert(declined([](cfg & c) { c.d = 64; }) && declined([](cfg & c) { c.v = 128; }) && declined([](cfg & c) { c.h = 16; }));
    assert(declined([](cfg & c) { c.r = 1; }) && declined([](cfg & c) { c.d_conv = 3; }) && declined([](cfg & c) { c.n_ubatch = 4096; }));
    assert(declined([](cfg & c) { c.n_rs_seq = 3; }) && !declined([](cfg & c) { c.n_rs_seq = 3; c.stride = 1; }));
}

struct fixture {
    static constexpr int64_t rows = 32, tiles = 4, embd = 3072;
    ggml_context_ptr ctx{ggml_init({64*ggml_tensor_overhead(), nullptr, true})};
    ggml_tensor * streams, * r, * s, * x3, * hidden, * mix, * weights, * norm, * q, * k, * v, * filter, * small, * gate;
    gdp_slots slots;
    ggml_backend_buffer_ptr buf;

    fixture() {
        auto add = [&](int64_t a, int64_t b) { return ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, a, b); };
        streams = add(3, embd*rows*tiles);
        r = add(3*gdp_channels, 2);
        s = add(gdp_state, 2);
        x3 = add(3, 1);
        hidden = add(embd, rows);
        mix = add(3, 3);
        weights = add(3, 1);
        norm = add(embd, 1);
        q = add(gdp_qk, rows);
        k = add(3*gdp_qk, rows);
        v = add(3*gdp_out, rows);
        filter = add(4, gdp_channels);
        small = add(24, rows);
        gate = add(gdp_out, rows);
        slots = gdp_slots::make(ctx.get(), rows);
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        assert(buf);
    }
    ggml_tensor * tile(ggml_context * c, int64_t i) const {
        return ggml_view_2d(c, streams, 3, embd*rows, streams->nb[1], i*embd*rows*streams->nb[1]);
    }
};

struct graph {
    ggml_context_ptr ctx{ggml_init({256*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true})};
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    void add(ggml_tensor * t) { ggml_build_forward_expand(gf, t); }
};

enum fault { NONE, STATE_COPY, STREAM_WRITE, NO_GATE };

// The same external reads and writes as the first stage in nemochonk.cpp.
static graph stage_a(const fixture & f, int tile, int slot, bool clear, fault bad = NONE) {
    graph g;
    auto * c = g.ctx.get();
    auto * in = f.tile(c, tile);
    g.add(hc_read(c, in, f.x3, f.norm, 1e-6f));
    auto * history = ggml_view_2d(c, f.r, f.r->ne[0], 1, f.r->nb[1], f.r->nb[1]);
    ggml_tensor * args[] = { f.q, f.k, f.v, history, f.filter };
    auto * conv = ggml_custom_4d(c, GGML_TYPE_F32, gdp_channels, f.rows + gdp_suffix, 1, 1, args, 5, nullptr, 1,
            const_cast<char *>("chonk_gdp_conv"));
    gdp_write_to(conv, gdp_slots::view(c, f.slots.conv, conv->ne[1], slot));
    assert(conv->data == gdp_slots::data(f.slots.conv, slot)); // written in place, without a copy
    auto * tail = ggml_view_1d(c, conv, 3*gdp_channels, f.rows*conv->nb[1]);
    g.add(ggml_cpy(c, tail, ggml_view_1d(c, f.r, 3*gdp_channels, f.r->nb[1])));
    auto store = [&](ggml_tensor * x, ggml_tensor * dst) { g.add(ggml_cpy(c, x, gdp_slots::view(c, dst, f.rows, slot))); };
    store(ggml_sigmoid(c, f.small), f.slots.g);
    store(ggml_repeat_4d(c, f.small, 72, f.rows, 1, 1), f.slots.beta);
    if (bad != NO_GATE) { store(ggml_silu(c, f.gate), f.slots.gate); }
    if (clear) { g.add(ggml_fill_inplace(c, ggml_view_1d(c, f.s, gdp_state, f.s->nb[1]), 0.0f)); }
    if (bad == STATE_COPY) {
        g.add(ggml_cpy(c, ggml_view_1d(c, f.s, gdp_state, 0), ggml_view_1d(c, f.s, gdp_state, f.s->nb[1])));
    }
    if (bad == STREAM_WRITE) { g.add(hc_write(c, in, f.mix, f.weights, f.hidden, nullptr)); }
    return g;
}

// The second stage, with the dense FFN.
static graph stage_c(const fixture & f, int tile, int slot, bool stale_read = false) {
    graph g;
    auto * c = g.ctx.get();
    auto * old = f.tile(c, tile);
    ggml_tensor * args[] = { gdp_slots::view(c, f.slots.out, f.rows, slot), gdp_slots::view(c, f.slots.gate, f.rows, slot) };
    auto * post = ggml_custom_4d(c, GGML_TYPE_F32, gdp_out, f.rows, 1, 1, args, 2, nullptr, 1, const_cast<char *>("chonk_gdp_post_norm"));
    auto * mixed = hc_write(c, old, f.mix, f.weights, ggml_repeat_4d(c, post, fixture::embd, f.rows, 1, 1), nullptr);
    if (stale_read) { g.add(mixed); }
    auto * ffn = relu_sqr(c, hc_read(c, stale_read ? old : mixed, f.x3, f.norm, 1e-6f), 16.0f);
    g.add(hc_write(c, mixed, f.mix, f.weights, ffn, nullptr));
    return g;
}

static void same(const graph & a, const graph & b) {
    auto equal = [](const ggml_tensor * x, const ggml_tensor * y) {
        if (!x || !y) { assert(x == y); return; }
        assert(x->op == y->op && x->view_src == y->view_src && x->view_offs == y->view_offs && x->data == y->data);
        assert(!std::memcmp(x->op_params, y->op_params, sizeof(x->op_params)));
    };
    assert(ggml_graph_n_nodes(a.gf) == ggml_graph_n_nodes(b.gf));
    for (int i = 0; i < ggml_graph_n_nodes(a.gf); ++i) {
        auto * x = ggml_graph_node(a.gf, i), * y = ggml_graph_node(b.gf, i);
        equal(x, y);
        for (int j = 0; j < GGML_MAX_SRC; ++j) { equal(x->src[j], y->src[j]); }
    }
}

static void test_graphs() {
    const fixture f;
    auto ordered = [&](const graph & g, gdp_stage stage, int slot) {
        return hc_ordered(g.gf, f.streams) && gdp_stage_ordered(g.gf, stage, f.streams, f.s, f.slots, slot);
    };
    for (int slot = 0; slot < 2; ++slot) {
        for (bool clear : {false, true}) {
            const auto a = stage_a(f, slot, slot, clear);
            assert(ordered(a, GDP_STAGE_PRE, slot) && !ordered(a, GDP_STAGE_PRE, 1-slot) && !ordered(a, GDP_STAGE_POST, slot));
            // Row 1 is the cell in use. A clear of another row is not enough.
            assert(gdp_clears_state(a.gf, f.s, 1) == clear && !gdp_clears_state(a.gf, f.s, 0));
        }
        auto routed = stage_a(f, slot, slot, false);
        assert(!gdp_router_cut(routed.gf, f.slots, f.s));
        const int pre = ggml_graph_n_nodes(routed.gf);
        routed.add(ggml_silu(routed.ctx.get(), f.hidden));
        assert(gdp_router_cut(routed.gf, f.slots, f.s) == pre);
        routed.add(ggml_silu(routed.ctx.get(), gdp_slots::view(routed.ctx.get(), f.slots.gate, f.rows, slot)));
        assert(!gdp_router_cut(routed.gf, f.slots, f.s));
        const auto c = stage_c(f, slot, slot);
        assert(ordered(c, GDP_STAGE_POST, slot) && !ordered(c, GDP_STAGE_PRE, slot));
        assert(!ordered(stage_c(f, slot, slot, true), GDP_STAGE_POST, slot));
        for (auto bad : {STATE_COPY, STREAM_WRITE, NO_GATE}) { assert(!ordered(stage_a(f, slot, slot, false, bad), GDP_STAGE_PRE, slot)); }
    }

    // A held graph moved to another tile and slot is the graph that would have been built there.
    for (int from = 0; from < 2; ++from) {
        for (auto * build : {+[](const fixture & f, int t) { return stage_a(f, t, t%2, false); },
                             +[](const fixture & f, int t) { return stage_c(f, t, t%2); }}) {
            const auto held = build(f, from);
            sweep_views views;
            gdp_slot_views slots;
            assert(views.capture(held.gf, f.streams, nullptr, nullptr, nullptr, from*f.rows, f.rows));
            assert(slots.capture(held.gf, f.slots, from%2));
            assert(!gdp_slot_views().capture(held.gf, f.slots, 1 - from%2));
            for (int t : {from+1, from+2, from}) {
                assert(views.bind(t*f.rows));
                slots.bind(t%2);
                same(held, build(f, t));
            }
        }
    }

    // A direct gate projection has no copy node to rebind. It must move
    // with the slot, including the data pointer used by the backend.
    graph direct;
    auto * w = ggml_new_tensor_2d(direct.ctx.get(), GGML_TYPE_F32, f.small->ne[0], gdp_out);
    auto * product = ggml_mul_mat(direct.ctx.get(), w, f.small);
    auto * view = gdp_slots::view(direct.ctx.get(), f.slots.gate, f.rows, 0);
    assert(shared_store(direct.ctx.get(), product, view) == product);
    direct.add(product);
    gdp_slot_views bindings;
    assert(bindings.capture(direct.gf, f.slots, 0));
    bindings.bind(1);
    assert(product->data == gdp_slots::data(f.slots.gate, 1));

    // A graph with replaced sources or convert scratch belongs to the scheduler.
    const auto g = stage_c(f, 0, 0);
    gdp_graph_sources sources;
    sources.take(g.gf);
    assert(sources.unchanged(g.gf));
    auto * node = ggml_graph_node(g.gf, ggml_graph_n_nodes(g.gf)-1);
    node->extra = f.mix;
    assert(!sources.unchanged(g.gf));
    node->extra = nullptr;
    auto * src = node->src[1];
    node->src[1] = f.x3;
    assert(!sources.unchanged(g.gf));
    node->src[1] = src;
    assert(sources.unchanged(g.gf));
}

static int run(int, char **) {
    test_schedule();
    test_budget();
    test_graphs();
    printf("test-chonk-gdp-overlap: ok\n");
    return 0;
}

} // namespace suite_gdp_overlap

// ---- grouped ----

namespace suite_grouped {

using namespace chonk_grouped;

static void check_routes(int rows, bool skew) {
    std::vector<int> ids(rows*ranks), ref(ids.size());
    std::array<int, experts+1> hist{}, base{};
    std::mt19937 gen(42);
    for (int i = 0; i < (int) ids.size(); ++i) {
        ids[i] = skew ? i%ranks : gen()%experts;
        ++hist[ids[i]];
        ref[i] = i;
    }
    std::stable_sort(ref.begin(), ref.end(), [&](int a, int b) { return ids[a] < ids[b]; });
    for (int e = 0; e < experts; ++e) { base[e+1] = base[e] + tiles(hist[e])*J; }
    assert(base.back() <= (tiles(rows*ranks)+experts)*J);
    std::vector<int> map(base.back(), -1);
    const int stripes = (int(ids.size())+stripe-1)/stripe;
    std::vector<std::array<int,experts>> prefix(stripes);
    for (int i = 0; i < (int)ids.size(); ++i) { ++prefix[i/stripe][ids[i]]; }
    for (int e = 0; e < experts; ++e) {
        int offset = base[e];
        for (auto & p : prefix) {
            int count = p[e];
            p[e] = offset;
            offset += count;
        }
        assert(offset == base[e]+hist[e]);
    }
    // Process stripes backwards to catch a global atomic scatter that
    // silently depends on CUDA block execution order.
    for (int s = stripes-1; s >= 0; --s) {
        for (int i = s*stripe; i < std::min((s+1)*stripe,int(ids.size())); ++i) {
            map[prefix[s][ids[i]]++] = i;
        }
    }
    for (int sm : {82,170}) {
        const int chunk = chunk_tiles(sm);
        for (int e = 0; e < experts; ++e) {
            for (int j = 0; j < tiles(hist[e]); ++j) {
                int t = base[e]/J+j, lo = (t%chunk)*J;
                int hi = lo+std::min(J,hist[e]-j*J);
                assert(lo < hi && hi <= chunk*J);
                for (int i = lo; i < hi; ++i) {
                    int slot = map[t/chunk*chunk*J+i];
                    assert(slot >= 0 && ids[slot] == e);
                }
            }
        }
    }
    size_t n = 0;
    for (int slot : map) { if (slot >= 0) { assert(slot == ref[n++]); } }
    assert(n == ref.size());
}

static void check_activation() {
    std::mt19937 gen(23);
    for (int b = 0; b < 1000; ++b) {
        float ref[32], input[32], amax = 0;
        for (int i = 0; i < 32; ++i) {
            input[i] = b == 0 ? 0 : b == 1 ? -100 : (int(gen()%20001)-10000)*0.01f;
            float y = std::max(16.0f*std::tanh(input[i]/16.0f), 0.0f);
            ref[i] = y*y;
            amax = std::max(amax, ref[i]);
        }
        float inv = amax == 0 ? 0 : 127.0f/amax;
        float fused[32], peak = 0;
        for (int i = 0; i < 32; i += 4) {
            float lane = 0;
            for (int j = i; j < i+4; ++j) {
                float x = std::fmax(std::tanh(0.0625f*input[j])*16, 0.0f);
                fused[j] = x*x;
                lane = std::fmax(lane, std::fabs(fused[j]));
            }
            peak = std::fmax(peak, lane);
        }
        float scale = peak == 0 ? 0 : 127.0f/peak;
        assert((scale ? 1.0f/scale : 0) == (inv ? 1.0f/inv : 0));
        assert(ggml_fp32_to_fp16(peak/127.0f) == ggml_fp32_to_fp16(amax/127.0f));
        for (int i = 0; i < 32; ++i) { assert(std::round(fused[i]*scale) == std::round(ref[i]*inv)); }
    }
}

static void check_reuse() {
    auto * ctx = ggml_init({4u << 20, nullptr, false});
    auto * gf = ggml_new_graph(ctx);
    auto * streams = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,3,3072*6);
    auto * ids = ggml_new_tensor_2d(ctx,GGML_TYPE_I32,10,6);
    auto * src = ggml_new_tensor_2d(ctx,GGML_TYPE_I32,10,2);
    auto * tile = ggml_view_2d(ctx,streams,3,3072*2,streams->nb[1],3072*2*streams->nb[1]);
    auto * sub = ggml_view_1d(ctx,tile,3,12);
    auto * dst = ggml_view_2d(ctx,ids,10,2,ids->nb[1],2*ids->nb[1]);
    auto * copy = ggml_cpy(ctx,src,dst);
    ggml_build_forward_expand(gf,sub);
    ggml_build_forward_expand(gf,copy);
    chonk_pp::sweep_views views;
    void * fixed = src->data;
    assert(views.capture(gf,streams,nullptr,ids,nullptr,2,2));
    for (size_t row : {4u,0u,2u}) {
        assert(views.bind(row));
        assert(src->data == fixed && copy->data == dst->data);
        assert(copy->data == static_cast<int *>(ids->data)+row*10);
        assert(sub->data == static_cast<float *>(streams->data)+row*3072*3+3);
        size_t off = 0;
        std::memcpy(&off,tile->op_params,sizeof(off));
        assert(off == tile->view_offs && sub->view_offs == off+12);
    }
    assert(!views.bind(5));
    ggml_free(ctx);
}

static int run(int, char **) {
    check_reuse();
    using namespace chonk_pp;
    for (int sm : {82, 128, 132, 170}) { assert(chunk_tiles(sm) > 0); }
    for (int n : {1, 129, 4092, 16380, 32764}) { check_routes(n, false); check_routes(n, true); }
    check_activation();
    float x[20] = {1e20f,0, 1,0, -1e20f,0, 3}, w[10] = {1,1,1,2};
    assert(chonk_grouped::reduce(x,w,2) == 6);
    for (int i = 0; i < ranks; ++i) { x[2*i] = i+1.0f; w[i] = float(i+1); }
    assert(chonk_grouped::reduce(x,w,2) == 385);
    assert(!chunk_tiles(0));
    for (int sm : {82,128,132,170}) {
        int c = chunk_tiles(sm);
        for (int m : {dim,hidden}) {
            int blocks = c*(m/128);
            assert(100*blocks/(((blocks+sm-1)/sm)*sm) >= 90);
        }
    }
    for (auto cap : {21886ull, 30078ull}) {
        // 5090 is a modeled 18 GiB cache plus the same non-cache footprint.
        auto used = (18875 + (cap == 30078 ? 8192 : 0))*mib;
        auto p = layer_plan::make(32768,2048,cap*mib,used+sweep_headroom,true,true);
        assert(p.width == 32764 && used+sweep_headroom+p.extra_bytes() <= cap*mib);
        assert(layer_plan::make(32768,2048,cap*mib,cap*mib-p.extra_bytes()+1,true,true).width < p.width);
    }
    puts("grouped sweep CPU contracts passed");
    return 0;
}

} // namespace suite_grouped

// ---- hc ----

// Graph side of the fused hyper-connection ops (src/chonk/chonk-prefill.h). No GPU needed.

namespace suite_hc {

using namespace chonk_pp;

static constexpr int n_embd = 3072, rows = 2;

// Pass 0 of a grouped MoE layer: mixer and router read the same tile, only the mixer feeds the update.
struct pass0 {
    ggml_context * ctx = ggml_init({64u << 20, nullptr, false});
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * f32(int64_t a, int64_t b = 1) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); }
    ggml_tensor * streams = f32(3, n_embd*rows*3), * latent = f32(768, rows*3);
    ggml_tensor * mix = f32(3, 3), * w = f32(3), * norm = f32(n_embd), * down = f32(n_embd, 768);
    ggml_tensor * tile = ggml_view_2d(ctx, streams, 3, n_embd*rows, streams->nb[1], rows*n_embd*streams->nb[1]);
    ggml_tensor * update = ggml_silu(ctx, hc_read(ctx, tile, w, norm, 1e-6f));
    ggml_tensor * shortcut = hc_read(ctx, tile, w, norm, 1e-6f);
    ggml_tensor * exported = ggml_cpy(ctx, ggml_mul_mat(ctx, down, shortcut),
            ggml_view_2d(ctx, latent, 768, rows, latent->nb[1], rows*latent->nb[1]));
    ~pass0() { ggml_free(ctx); }
    int index(const ggml_tensor * t) const {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) { if (ggml_graph_node(gf, i) == t) { return i; } }
        return -1;
    }
};

// Catches a lost ordering edge. The write is expanded first on purpose, the worst order a builder can choose.
static void check_barrier(bool barrier) {
    pass0 g;
    auto * out = hc_write(g.ctx, g.tile, g.mix, g.w, g.update, barrier ? g.exported : nullptr);
    ggml_build_forward_expand(g.gf, out);
    ggml_build_forward_expand(g.gf, g.exported);
    assert(g.index(g.shortcut) >= 0 && g.index(out) >= 0);
    assert((g.index(g.shortcut) < g.index(out)) == barrier);
    assert((g.index(g.exported) < g.index(out)) == barrier);
    assert(hc_ordered(g.gf, g.streams) == barrier); // the runtime check has to see the hazard, too
}

// Catches a false alarm of the runtime check on read -> write -> read -> write and on the original copy.
static void check_chain() {
    pass0 g;
    auto * one = hc_write(g.ctx, g.tile, g.mix, g.w, g.update, nullptr);
    auto * two = hc_write(g.ctx, one, g.mix, g.w, relu_sqr(g.ctx, hc_read(g.ctx, one, g.w, g.norm, 1e-6f), 16.0f), nullptr);
    ggml_build_forward_expand(g.gf, ggml_cpy(g.ctx, ggml_scale(g.ctx, two, 2.0f), g.tile));
    assert(hc_ordered(g.gf, g.streams));
    ggml_build_forward_expand(g.gf, ggml_sum(g.ctx, g.tile));
    assert(!hc_ordered(g.gf, g.streams));
}

// Catches a write that leaves the tile, or stays on the first tile when the sweep reuses the graph.
static void check_reuse() {
    pass0 g;
    auto * out = hc_write(g.ctx, g.tile, g.mix, g.w, g.update, g.exported);
    ggml_build_forward_expand(g.gf, out);
    assert(out->view_src == g.streams && out->view_offs == g.tile->view_offs && out->data == g.tile->data);
    char params[sizeof(out->op_params)];
    std::memcpy(params, out->op_params, sizeof(params));
    sweep_views views;
    assert(views.capture(g.gf, g.streams, g.latent, nullptr, nullptr, rows, rows));
    for (size_t row : {4u, 0u, 2u}) {
        assert(views.bind(row));
        assert(out->data == g.tile->data && out->data == static_cast<float *>(g.streams->data) + row*n_embd*3);
    }
    assert(!std::memcmp(params, out->op_params, sizeof(params))); // bind must not overwrite the op id
}

// Catches a CPU fallback that would be scheduled instead of rebuilt from the original nodes.
static void check_unsupported() {
    pass0 g;
    auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) { return; }
    for (auto * op : { g.shortcut, relu_sqr(g.ctx, g.shortcut, 16.0f), hc_write(g.ctx, g.tile, g.mix, g.w, g.update, nullptr) }) {
        assert(!ggml_backend_dev_supports_op(dev, op));
    }
}

// Catches a lane whose fused mixer breaks the ordering of the in-place write: the shapes of a pass 0 graph with
// CHONK_SWEEP_FUSE_HC, CHONK_GDP3_FUSE_CONV_COPY and CHONK_PP_DIRECT_TOPK_FA on together. The mixers expand side
// effects (history store) before the write, and the attention reaches its picks only through src[8].
static void check_all_fusions(bool attention) {
    pass0 g;
    auto custom = [&](const char * id, int64_t a, int64_t b, std::vector<ggml_tensor *> args) {
        return ggml_custom_4d(g.ctx, GGML_TYPE_F32, a, b, 1, 1, args.data(), int(args.size()), nullptr, 1, const_cast<char *>(id));
    };
    auto * cur = hc_read(g.ctx, g.tile, g.w, g.norm, 1e-6f);
    ggml_build_forward_expand(g.gf, cur);
    ggml_tensor * mixed, * first, * last;
    if (attention) {
        constexpr int n_kv = 4096;
        auto * causal = ggml_cast(g.ctx, custom("chonk_sweep_causal", n_kv, rows, { g.w }), GGML_TYPE_F16);
        auto * scores = custom("scores", n_kv, rows, { cur, causal });
        first = ggml_top_k(g.ctx, scores, 2048);
        auto * q = ggml_permute(g.ctx, ggml_reshape_3d(g.ctx, cur, 128, 24, rows), 0, 2, 1, 3);
        last = ggml_flash_attn_ext(g.ctx, q, g.f32(128, n_kv), g.f32(128, n_kv), causal, 1.0f, 0.0f, 0.0f);
        last->src[8] = first;
        mixed = ggml_reshape_2d(g.ctx, last, n_embd, rows);
    } else {
        auto * history = g.f32(1536, 3);
        first = custom("chonk_gdp_conv", 1536, rows + 3, { cur, history });
        last = ggml_cpy(g.ctx, ggml_view_2d(g.ctx, first, 1536, 3, first->nb[1], rows*first->nb[1]), history);
        ggml_build_forward_expand(g.gf, last);
        mixed = custom("chonk_gdp_post_norm", n_embd, rows, { ggml_view_2d(g.ctx, first, 1536, rows, first->nb[1], 0), cur });
    }
    auto * out = hc_write(g.ctx, g.tile, g.mix, g.w, mixed, g.exported);
    ggml_build_forward_expand(g.gf, out);
    assert(g.index(first) >= 0 && g.index(first) < g.index(last) && g.index(last) < g.index(out));
    assert(g.index(g.shortcut) < g.index(g.exported) && g.index(g.exported) < g.index(out));
    assert(hc_ordered(g.gf, g.streams));
    sweep_views views;
    assert(views.capture(g.gf, g.streams, g.latent, nullptr, nullptr, rows, rows) && views.bind(0));
    assert(out->data == g.streams->data);
}

static void set(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static int run(int, char **) {
    set("CHONK_PP_SINGLE_SWEEP", "1");
    assert(fuse_hc());
    set("CHONK_SWEEP_FUSE_HC", "0");
    assert(!fuse_hc());
    set("CHONK_SWEEP_FUSE_HC", "1");
    assert(fuse_hc());
    check_barrier(true);
    check_barrier(false);
    check_chain();
    check_reuse();
    check_unsupported();
    check_all_fusions(false);
    check_all_fusions(true);
    printf("hyper-connection graph OK\n");
    return 0;
}

} // namespace suite_hc

// ---- pp32k-parity ----

// Additional modes: --w4a4 with the global override, --prefill with the threshold set to 64.

namespace suite_pp32k_parity {

static int run(int argc, char ** argv) {
    const bool w4a4 = argc == 2 && std::strcmp(argv[1], "--w4a4") == 0;
    const bool prefill = argc == 2 && std::strcmp(argv[1], "--prefill") == 0;
    int passed = 0;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL: %s\n", #expr); return 1; } ++passed; } while (0)
    using namespace chonk_pp;
    const auto width = reserve_width(2048, 32768, 36864, [](uint32_t) { return true; });
    CHECK(width == 8192);
    CHECK(prompt_width(2048, width, true, 0) == width);
    CHECK(prompt_width(2048, width, true, 1) == 2048);
    CHECK(prompt_width(2048, width, true, 32) == 2048);
    CHECK(prompt_width(2048, width, false, 1) == width);
    CHECK(prompt_width(2048, width, false, 2) == 2048);
    CHECK(prompt_width(2048, 0, true, 0) == 2048);

    // Simulate checkpoint breaks for a single 32K prompt.
    std::vector<int> breaks;
    for (int i = 1; i < 32768; ++i) {
        if (checkpoint_at(32768 - i, 32768, 2048, true)) {
            breaks.push_back(i);
        }
    }
    CHECK(breaks.size() == 1 && breaks[0] == 32764);
    CHECK(breaks[0] % int(width) == 8188);
    CHECK(breaks[0] % 16384 == 16380);
    CHECK(checkpoint_at(2052, 32768, 2048, false));
    CHECK(checkpoint_at(4, 32768, 2048, false));
    CHECK(checkpoint_at(2, 2, 2048, false));

    constexpr int64_t MiB = 1024*1024, GiB = 1024*MiB;
    CHECK(fit_margin(2560*MiB, 24*GiB, true) == 2560*MiB);
    CHECK(fit_margin(2560*MiB, 28*GiB-1, true) == 4096*MiB);
    CHECK(fit_margin(2560*MiB, 28*GiB, true) == 7680*MiB);
    CHECK(fit_margin(8192*MiB, 32*GiB, true) == 8192*MiB);
    CHECK(fit_margin(2560*MiB, 32*GiB, false) == 2560*MiB);

    CHECK(chonk_mmq_prec(GGML_TYPE_MXFP4, GGML_PREC_UNDEFINED, true) == (w4a4 ? GGML_PREC_Q4 : GGML_PREC_Q8));
    CHECK(chonk_mmq_prec(GGML_TYPE_MXFP4, GGML_PREC_Q8, true) == GGML_PREC_Q8);
    CHECK(chonk_mmq_prec(GGML_TYPE_MXFP4, GGML_PREC_Q4, true) == GGML_PREC_Q4);
    CHECK(chonk_mmq_prec(GGML_TYPE_MXFP4, GGML_PREC_Q4, false) == GGML_PREC_Q8);
    CHECK(chonk_mmq_prec(GGML_TYPE_NVFP4, GGML_PREC_UNDEFINED, true) == GGML_PREC_Q4);
    CHECK(chonk_mmq_prec(GGML_TYPE_NVFP4, GGML_PREC_Q8, true) == GGML_PREC_Q8);
    CHECK(chonk_mmq_prec(GGML_TYPE_Q4_K, GGML_PREC_UNDEFINED, true) == GGML_PREC_Q8);
    CHECK(chonk_prefill_min("32") == 0 && chonk_prefill_min("33") == 33);
    CHECK(chonk_prefill_min("64x") == 0 && chonk_prefill_min("-64") == 0);
    CHECK(chonk_prefill_min("99999999999999999999") == 0);
    for (int64_t n : {1, 32, 33, 63, 64, 65, 8192, 32768}) {
        const auto expected = w4a4 || (prefill && n >= 64) ? GGML_PREC_Q4 : GGML_PREC_Q8;
        for (auto tokens : {chonk_mmq_tokens(false, n, 1), chonk_mmq_tokens(true, 1, n), chonk_mmq_tokens(true, 10, n)}) {
            CHECK(tokens == n);
            CHECK(chonk_mmq_prec(GGML_TYPE_MXFP4, GGML_PREC_UNDEFINED, true, tokens) == expected);
            CHECK(chonk_mmq_prec(GGML_TYPE_MXFP4, GGML_PREC_Q8, true, tokens) == GGML_PREC_Q8);
            CHECK(chonk_mmq_prec(GGML_TYPE_MXFP4, GGML_PREC_UNDEFINED, false, tokens) == GGML_PREC_Q8);
        }
    }
    std::printf("PASS %d checks (W4A4=%d prefill=%d)\n", passed, int(w4a4), int(prefill));
    return 0;
}

} // namespace suite_pp32k_parity

#undef CHECK

// ---- prefill-batch ----

// CPU-only unit test for U4 batched prefill staging copy-plan builder
// (deduplication, alignment, byte bounds, zero overlap, coalescing, H2D/D2D partition,
//  fallback path parity, and >=50% cross-ubatch route overlap).

namespace suite_prefill_batch {

static void test_coalesce_and_dedup() {
    std::vector<uint8_t> src(64 * 1024, 0);
    std::vector<uint8_t> dst(64 * 1024, 0);

    chonk_prefill_copy_plan plan;
    // Forward contiguous H2D runs coalesce into one op.
    assert(plan.push(dst.data() + 0,    src.data() + 0,    1024, false, 16) == chonk_prefill_push_status::ok);
    assert(plan.push(dst.data() + 1024, src.data() + 1024, 1024, false, 16) == chonk_prefill_push_status::coalesced);
    assert(plan.count == 1);
    assert(plan.ops[0].bytes == 2048);
    assert(plan.total_bytes == 2048);
    assert(plan.coalesced_merges == 1);

    // Reverse contiguous H2D run coalesces with existing op.
    assert(plan.push(dst.data() + 4096, src.data() + 4096, 1024, false, 16) == chonk_prefill_push_status::ok);
    assert(plan.push(dst.data() + 3072, src.data() + 3072, 1024, false, 16) == chonk_prefill_push_status::coalesced);
    assert(plan.count == 2);
    assert(plan.ops[1].dst == dst.data() + 3072);
    assert(plan.ops[1].src == src.data() + 3072);
    assert(plan.ops[1].bytes == 2048);

    // Different transfer kind (D2D adjacent to H2D) must NOT coalesce.
    assert(plan.push(dst.data() + 2048, src.data() + 2048, 1024, true, 16) == chonk_prefill_push_status::ok);
    assert(plan.count == 3);

    // Exact duplicate is deduplicated without adding bytes or ops.
    const size_t bytes_before = plan.total_bytes;
    assert(plan.push(dst.data() + 2048, src.data() + 2048, 1024, true, 16) == chonk_prefill_push_status::deduplicated);
    assert(plan.count == 3);
    assert(plan.total_bytes == bytes_before);
    assert(plan.dedup_drops == 1);
}

static void test_alignment_and_bounds() {
    alignas(64) uint8_t src[8192] = {};
    alignas(64) uint8_t dst[8192] = {};
    const uintptr_t base = reinterpret_cast<uintptr_t>(dst);

    chonk_prefill_copy_plan plan;
    // Misaligned dst, src, or length rejected when align=16.
    assert(plan.push(dst + 1,  src + 0,  1024, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    assert(plan.push(dst + 0,  src + 4,  1024, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    assert(plan.push(dst + 0,  src + 0,  1020, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    // Zero bytes or null pointers rejected.
    assert(plan.push(nullptr,  src,      1024, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    assert(plan.push(dst,      nullptr,  1024, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    assert(plan.push(dst,      src,      0,    false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    // Out-of-bounds dst rejected.
    assert(plan.push(dst + 7680, src, 1024, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    // Exact upper bound succeeds.
    assert(plan.push(dst + 7168, src, 1024, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::ok);
    assert(plan.count == 1);
}

static void test_zero_overlap_and_memset_check() {
    std::vector<uint8_t> buf(32 * 1024, 0);
    chonk_prefill_copy_plan plan;

    assert(plan.push(buf.data() + 4096, buf.data() + 0, 2048, true) == chonk_prefill_push_status::ok);
    // Partial destination overlap rejected.
    assert(plan.push(buf.data() + 5120, buf.data() + 8192, 2048, false) == chonk_prefill_push_status::invalid_overlap);
    // D2D self-overlap rejected.
    assert(plan.push(buf.data() + 10000, buf.data() + 10512, 1024, true) == chonk_prefill_push_status::invalid_overlap);
    // Writing to another queued D2D op's source rejected (unordered batch safety).
    assert(plan.push(buf.data() + 1024, buf.data() + 16384, 512, false) == chonk_prefill_push_status::invalid_overlap);
    // D2D reading from another queued op's destination rejected.
    assert(plan.push(buf.data() + 20000, buf.data() + 4096, 512, true) == chonk_prefill_push_status::invalid_overlap);

    // Pad memset overlap detection.
    assert(plan.overlaps_dst(buf.data() + 5000, 512));
    assert(!plan.overlaps_dst(buf.data() + 6144, 512));
}

static void test_capacity_partition_and_fallback_parity() {
    constexpr size_t n_experts = 300;
    constexpr size_t exp_bytes = 512;
    std::vector<uint8_t> host_src(n_experts * exp_bytes);
    std::vector<uint8_t> dev_cache(n_experts * exp_bytes);
    for (size_t i = 0; i < host_src.size(); ++i) {
        host_src[i]  = static_cast<uint8_t>((i * 31 + 7) & 0xff);
        dev_cache[i] = static_cast<uint8_t>((i * 17 + 3) & 0xff);
    }

    std::vector<uint8_t> dst_batch(n_experts * exp_bytes, 0xaa);
    std::vector<uint8_t> dst_ref(n_experts * exp_bytes, 0xaa);

    chonk_prefill_copy_plan plan;
    size_t flushes = 0;
    auto flush_plan = [&](bool simulate_batch_api_error) {
        if (plan.count == 0) {
            return;
        }
        ++flushes;
        const size_t n_h2d = plan.partition_by_kind();
        for (size_t i = 0; i < n_h2d; ++i) {
            assert(!plan.ops[i].device);
        }
        for (size_t i = n_h2d; i < plan.count; ++i) {
            assert(plan.ops[i].device);
        }
        // Both batch API and CUDA <12.8 / error fallback execute the exact same byte transfers.
        (void) simulate_batch_api_error;
        for (size_t i = 0; i < plan.count; ++i) {
            std::memcpy(plan.ops[i].dst, plan.ops[i].src, plan.ops[i].bytes);
        }
        plan.clear();
    };

    // Enqueue 280 non-adjacent experts (> max_ops=256) with alternating H2D and D2D to test auto-flush & fallback.
    for (size_t e = 0; e < n_experts; ++e) {
        const bool is_d2d = (e % 3) == 0;
        // Skip every 15th expert to create non-adjacent runs and trigger >256 ops when stride=2
        if ((e % 15) == 14) {
            continue;
        }
        const uint8_t * src_ptr = (is_d2d ? dev_cache.data() : host_src.data()) + e * exp_bytes;
        uint8_t * dst_ptr = dst_batch.data() + e * exp_bytes;
        auto st = plan.push(dst_ptr, src_ptr, exp_bytes, is_d2d, 16,
            reinterpret_cast<uintptr_t>(dst_batch.data()), dst_batch.size());
        if (st == chonk_prefill_push_status::full) {
            flush_plan(/*simulate_batch_api_error=*/true);
            st = plan.push(dst_ptr, src_ptr, exp_bytes, is_d2d, 16,
                reinterpret_cast<uintptr_t>(dst_batch.data()), dst_batch.size());
        }
        assert(st == chonk_prefill_push_status::ok || st == chonk_prefill_push_status::coalesced);
        // Reference direct memcpy.
        std::memcpy(dst_ref.data() + e * exp_bytes, src_ptr, exp_bytes);
    }
    flush_plan(/*simulate_batch_api_error=*/false);
    assert(flushes >= 1);
    assert(std::memcmp(dst_batch.data(), dst_ref.data(), dst_batch.size()) == 0);

    // Explicit max_ops=256 boundary test with strictly non-adjacent ops.
    chonk_prefill_copy_plan cap_plan;
    std::vector<uint8_t> big_src(600 * 64, 1);
    std::vector<uint8_t> big_dst(600 * 64, 0);
    for (size_t i = 0; i < chonk_prefill_copy_plan::max_ops; ++i) {
        auto st = cap_plan.push(big_dst.data() + (i * 2) * 64, big_src.data() + (i * 2) * 64, 64, false);
        assert(st == chonk_prefill_push_status::ok);
    }
    assert(cap_plan.push(big_dst.data() + 550 * 64, big_src.data() + 550 * 64, 64, false) == chonk_prefill_push_status::full);
}

static void test_route_overlap_ratio() {
    uint8_t prev[8] = { 1, 1, 1, 1, 0, 0, 0, 0 };
    uint8_t cur_hi[8] = { 1, 1, 1, 0, 1, 0, 0, 0 }; // 3/4 = 0.75
    uint8_t cur_eq[8] = { 1, 1, 0, 0, 1, 1, 0, 0 }; // 2/4 = 0.50
    uint8_t cur_lo[8] = { 1, 0, 0, 0, 1, 1, 1, 0 }; // 1/4 = 0.25
    uint8_t empty[8]  = {};

    assert(chonk_prefill_copy_plan::route_overlap_ratio(prev, cur_hi, 8) >= 0.50);
    assert(chonk_prefill_copy_plan::route_overlap_ratio(prev, cur_eq, 8) >= 0.50);
    assert(chonk_prefill_copy_plan::route_overlap_ratio(prev, cur_lo, 8) <  0.50);
    assert(chonk_prefill_copy_plan::route_overlap_ratio(prev, empty,  8) == 0.0);
    assert(chonk_prefill_copy_plan::route_overlap_ratio(nullptr, cur_hi, 8) == 0.0);
}

static int run(int, char **) {
    test_coalesce_and_dedup();
    test_alignment_and_bounds();
    test_zero_overlap_and_memset_check();
    test_capacity_partition_and_fallback_parity();
    test_route_overlap_ratio();
    std::printf("test-chonk-prefill-batch: ALL PASS\n");
    return 0;
}

} // namespace suite_prefill_batch

// ---- proxy ----

// C++17, link ggml-base. Synthetic recall is conditional on the active vocabulary.

namespace suite_proxy {

using namespace chonk_proxy;

template<class Block>
static bool check_weights(void (*quant)(const float *, Block *, int64_t),
                          void (*dequant)(const Block *, float *, int64_t)) {
    constexpr int width = 3072;
    std::mt19937 gen(109);
    std::normal_distribution<float> rand;
    std::vector<Block> row(width/32);
    float w[width], ref[width], x[width];
    for (int r = 0; r < 64; ++r) {
        for (int i = 0; i < width; ++i) {
            w[i] = rand(gen);
            x[i] = rand(gen);
        }
        quant(w, row.data(), width);
        dequant(row.data(), ref, width);
        float a = 0, b = 0;
        for (int i = 0; i < width; ++i) {
            const float v = weight(row.data(), i);
            if (v != ref[i]) return false;
            a += x[i]*v;
            b += x[i]*ref[i];
        }
        if (a != b) return false;
    }
    return true;
}

// Mirror the device histogram passes and compare the cutoff to an independent partial sort.
static uint64_t cutoff(const std::vector<float> & scores) {
    unsigned rank = keep;
    uint64_t prefix = 0;
    for (int shift = 40; shift >= 0; shift -= 8) {
        unsigned bins[256] = {};
        for (int i = 0; i < active; ++i) {
            const auto k = key(scores[i], i);
            if ((k >> (shift+8)) == prefix) ++bins[(k >> shift) & 255];
        }
        prefix = (prefix << 8) | select_digit(bins, rank);
    }
    return prefix;
}

static bool edges() {
    int ring[recent];
    std::vector<int> prompt(recent+2);
    std::iota(prompt.begin(), prompt.end(), hot);
    prompt.insert(prompt.end(), {hot, 0, -1, hot});
    chonk_dmtp::seed_recent(ring, &prompt, hot);
    if (ring[0] != hot || ring[1] != hot+recent+1 || ring[recent-1] != hot+3) return false;
    chonk_dmtp::remember(ring, hot+3);
    chonk_dmtp::remember(ring, hot+recent+2);
    if (ring[0] != hot+recent+2 || ring[1] != hot+3 || ring[2] != hot || ring[recent-1] != hot+5) return false;
    chonk_dmtp::seed_recent(ring, nullptr, 1);
    if (std::count(ring, ring+recent, -1) != recent) return false;
    std::vector<float> scores(active, -1);
    if (cutoff(scores) != key(-1, keep-1)) return false;
    float exact[keep] = {}, out[2];
    int ids[keep];
    std::iota(ids, ids+keep, 1);
    std::reverse(ids, ids+keep);
    finish(exact, ids, out);
    if (out[0] != 1 || out[1] != 1.0f/keep) return false;
    exact[0] = 4;
    finish(exact, ids, out);
    return out[0] == keep && std::abs(out[1]-1/(1+(keep-1)*std::exp(-4.0))) < 2e-6;
}

template<int width>
static bool retrieval(float noise) {
    constexpr int vocab = 131072, trials = 100, groups = width/group;
    std::mt19937 gen(713);
    std::normal_distribution<float> rand;
    std::vector<float> rows(vocab*width);
    std::vector<block_q8_0> real(vocab*width/32);
    std::vector<uint32_t> codes(active*groups*words);
    std::vector<ggml_fp16_t> scales(active*groups);
    std::vector<int> ids(active);
    for (int r = 0; r < vocab; ++r) {
        float * w = rows.data() + r*width;
        for (int j = 0; j < width; ++j) w[j] = rand(gen);
        auto * q = real.data() + r*(width/32);
        quantize_row_q8_0_ref(w, q, width);
        dequantize_row_q8_0(q, w, width);
    }
    for (int i = 0; i < active; ++i) {
        ids[i] = i < hot ? i : hot + (i-hot)*181;
        for (int g = 0; g < groups; ++g) {
            pack(rows.data()+ids[i]*width+g*group, codes.data()+(i*groups+g)*words, scales[i*groups+g]);
        }
    }
    int hits = 0, agree = 0;
    std::vector<float> logits(vocab), scores(active);
    std::vector<std::pair<float,int>> candidates(active);
    for (int t = 0; t < trials; ++t) {
        // Noisy two-row retrieval, alternating frequent and recent anchors.
        const int a = ids[t%2 ? hot + gen()%recent : gen()%hot];
        const int b = ids[gen()%active];
        float x[width], dx[groups];
        int q[width];
        for (int g = 0; g < groups; ++g) {
            float peak = 0;
            for (int j = g*group; j < (g+1)*group; ++j) {
                x[j] = rows[a*width+j] + 0.75f*rows[b*width+j] + noise*rand(gen);
                peak = std::max(peak, std::abs(x[j]));
            }
            dx[g] = peak/127;
            for (int j = g*group; j < (g+1)*group; ++j) q[j] = int(std::nearbyint(x[j]*(127/peak)));
        }
        for (int r = 0; r < vocab; ++r) {
            float sum = 0;
            for (int j = 0; j < width; ++j) sum += x[j]*rows[r*width+j];
            logits[r] = sum;
        }
        const int best = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        for (int i = 0; i < active; ++i) {
            float score = 0;
            for (int g = 0; g < groups; ++g) {
                int sum = 0;
                for (int j = 0; j < group; ++j) {
                    const int c = (codes[(i*groups+g)*words+j/16] >> (8*(j%4)+2*((j/4)%4))) & 3;
                    sum += (2*c-3)*q[g*group+j];
                }
                score += sum*dx[g]*ggml_fp16_to_fp32(scales[i*groups+g]);
            }
            scores[i] = score;
            candidates[i] = { -score, i };
        }
        std::partial_sort(candidates.begin(), candidates.begin()+keep, candidates.end());
        const auto last = candidates[keep-1];
        if (cutoff(scores) != key(-last.first, last.second)) return false;
        float exact[keep], out[2];
        int top[keep];
        for (int k = 0; k < keep; ++k) {
            const int id = ids[candidates[k].second];
            hits += id == best;
            float dot = 0;
            for (int j = 0; j < width; ++j) dot += x[j]*weight(real.data()+id*(width/32), j);
            if (dot != logits[id]) return false;
            exact[k] = dot;
            top[k] = id;
        }
        finish(exact, top, out);
        agree += int(out[0]) == best;
    }
    std::printf("131072 x %d: recall@64 %d/%d, exact top-1 %d/%d, %d candidate dots identical\n",
                width, hits, trials, agree, trials, keep*trials);
    return hits >= 98 && agree >= 98;
}

static int run(int argc, char **) {
    if (!edges()) return 1;
    std::puts("Recent IDs, rollback, duplicates, tied cutoff, argmax tie and softmax passed");
    if (!check_weights(quantize_row_q8_0_ref, dequantize_row_q8_0) ||
        !check_weights(quantize_row_q6_K_ref, dequantize_row_q6_K) ||
        !check_weights(quantize_row_q3_K_ref, dequantize_row_q3_K)) return 2;
    std::puts("Q8_0/Q6_K/Q3_K: 192 x 3072 weights and row dots identical to ggml dequantization");
    if (!retrieval<256>(1.8f)) return 3;
    // Optional full-width fixture requires about 2 GiB.
    if (argc > 1 && !retrieval<3072>(5.5f)) return 4;
    return 0;
}

} // namespace suite_proxy

// ---- single-sweep ----

namespace suite_single_sweep {

using namespace chonk_pp;

static int run(int, char **) {
    for (uint64_t cap : {21886*mib, 30078*mib}) {
        for (unsigned t : {1024u, 2048u}) {
            for (unsigned n = 4096; n <= 32768; ++n) {
                auto p = layer_plan::make(n, t, cap, 0, true);
                assert(p.width && p.tail == 4 && p.rows == n - 4);
                assert(p.rank_bytes() == uint64_t(t)*10*768*4);
                uint32_t end = 0;
                for (unsigned i = 0; i < p.tiles(); ++i) {
                    auto r = p.tile(i);
                    assert(r.start == end && r.count && r.count <= t);
                    end += r.count;
                }
                assert(end == n - 4);
                // Pressure can leave 1..127 rows after a full window. The
                // verifier must never take over the last physical tile.
                if (n > 8196) {
                    const auto limit = layer_plan::make(8196, t, cap, 0, true).extra_bytes();
                    auto reduced = layer_plan::make(n, t, cap, cap-limit, true);
                    assert(reduced.width && reduced.width <= 8192);
                    unsigned next = 0;
                    for (unsigned w = 0; w < reduced.rows; w += reduced.width) {
                        for (unsigned k = 0; k < reduced.tiles(w); ++k) {
                            auto q = reduced.tile(k, w);
                            assert(q.start == next && q.count >= 128 && q.count <= t);
                            next += q.count;
                        }
                    }
                    assert(next == n-4);
                }
            }
            auto p = layer_plan::make(32764, t, cap, 0, false);
            assert(p.rows == 32764 && !p.tail && p.tiles() == 32768/t);
            assert(p.width == 32764);
            const auto exact = cap - p.extra_bytes();
            assert(layer_plan::make(32768, t, cap, exact, true).width == p.width);
            auto half = layer_plan::make(32768, t, cap, exact+1, true);
            assert(half.width == 16384);
            auto quarter = layer_plan::make(32768, t, cap, cap-half.extra_bytes()+1, true);
            assert(quarter.width == 8192);
            assert(!layer_plan::make(32768, t, cap, cap-quarter.extra_bytes()+1, true).width);
            for (auto size : {0, 4, 65, 66, 127, 128, 2044, 2048, 4095, 32769}) {
                assert(!layer_plan::make(size, t, cap, 0, false).width);
            }
            assert(!layer_plan::make(8192, 4096, cap, 0, false).width);
            assert(!layer_plan::make(8192, t, cap, UINT64_MAX, false).width);
            for (auto plan : {p, half, quarter}) {
                unsigned visited[40] = {};
                for (unsigned w = 0; w < plan.rows; w += plan.width) {
                    for (auto & cursor : visited) {
                        for (unsigned i = 0; i < plan.tiles(w); ++i) {
                            auto r = plan.tile(i, w);
                            assert(cursor == r.start);
                            cursor += r.count;
                        }
                    }
                }
                for (auto cursor : visited) { assert(cursor == plan.rows); }
            }
        }
    }
    for (int abort_at = 0; abort_at <= 28*16; ++abort_at) {
        sweep_bank b[2];
        assert(b[0].stage(16) && b[1].stage(16));
        for (int i = 0; i < abort_at; ++i) {
            auto & bank = b[(i/16)%2];
            const auto gen = uint64_t(1 + i/32);
            assert(!bank.stage(16) && !bank.consume(gen-1));
            if (i%16 == 0) {
                assert(!bank.consume(gen) && !bank.ready_down());
                assert(bank.ready_up() && bank.ready_down());
                assert(bank.wait(gen) && !bank.wait(gen));
            }
            assert(bank.consume(gen));
            if (i%16 == 15) {
                assert(!bank.stage(16) && bank.release(gen));
                if (i/16 < 26) { assert(bank.stage(16)); }
            } else {
                assert(!bank.release(gen));
            }
        }
        for (auto & bank : b) {
            auto gen = bank.generation;
            bank.drained();
            assert(bank.stage(1) && bank.generation > gen);
            assert(!bank.wait(gen));
        }
    }
    // Without MTP the switch changes nothing. With MTP the sweep needs the switch and a device row per token.
    for (bool on : {false, true}) { assert(sweep_nextn(false, false, on, 32768, 0)); }
    assert(!sweep_nextn(true, true, false, 32768, 32768));
    assert(sweep_nextn(true, true, true, 32768, 32768) && !sweep_nextn(true, true, true, 32768, 32767));
    assert(!sweep_nextn(true, false, true, 4096, 32768) && !sweep_nextn(false, true, true, 4096, 32768));
    // A cancelled prompt is never retried, a declined one takes the ordinary path.
    assert(sweep_source_ok(true, false) && !sweep_source_ok(true, true));
    assert(!sweep_source_ok(false, false) && !sweep_source_ok(false, true));
    assert(sweep_stopped(true, true) == 2 && sweep_stopped(true, false) == 2);
    assert(sweep_stopped(false, true) == -3 && sweep_stopped(false, false) == 0);
    puts("single sweep planner, byte budgets, chronological coverage and bank rollback passed");
    return 0;
}

} // namespace suite_single_sweep

// ---- sweep-unified ----

// CHONK_SWEEP_UNIFIED: a sweep in a context with many rollback snapshots (n_rs_seq = 31) and n_ubatch = 4096.

namespace suite_sweep_unified {

using namespace chonk_pp;

static void set(const char * value) {
#ifdef _WIN32
    assert(_putenv_s("CHONK_SWEEP_UNIFIED", value ? value : "") == 0);
#else
    assert((value ? setenv("CHONK_SWEEP_UNIFIED", value, 1) : unsetenv("CHONK_SWEEP_UNIFIED")) == 0);
#endif
}

static void test_switch() {
    for (const char * off : {(const char *) nullptr, "", "0", "2", "11", "true"}) { set(off); assert(!sweep_unified()); }
    set("1");
    assert(sweep_unified());
    set(nullptr);

    // Off: the limits as they were, and graphs with the parameters of the context.
    for (uint32_t k = 0; k <= 256; ++k) {
        assert(sweep_rs_seq_ok(k, false) == (k <= 3) && sweep_rs_seq(k, false) == k);
    }
    for (uint32_t t = 0; t <= 8192; ++t) { assert(sweep_tile(t, false) == t); }

    // On: contexts that could sweep before keep their graphs, the others write the live state only.
    for (uint32_t k = 0; k <= 256; ++k) {
        assert(sweep_rs_seq_ok(k, true) == (k <= 126));
        assert(sweep_rs_seq(k, true) == (k <= 3 ? k : 0));
    }
    for (uint32_t t = 0; t <= 8192; ++t) { assert(sweep_tile(t, true) == std::min(t, 2048u)); }
}

static bool same(const layer_plan & a, const layer_plan & b) {
    return a.rows == b.rows && a.width == b.width && a.physical == b.physical && a.tail == b.tail && a.grouped == b.grouped;
}

// Every prompt length: the tiles cover the prompt in order, fit the kernels and are too long to leave a rollback.
static void test_tiles() {
    const uint64_t cap = 30078*mib;
    size_t plans = 0, tiles = 0;
    uint32_t shortest = UINT32_MAX;
    for (uint64_t fixed : {uint64_t(0), cap - 6000*mib, cap - 3500*mib}) {
        for (int mode = 0; mode < 8; ++mode) {
            const bool output = mode & 1, full_tail = mode & 2, wide = mode & 4;
            for (uint32_t n = 4096; n <= (wide ? sweep_rows_64k : sweep_rows); ++n) {
                assert(!layer_plan::make(n, sweep_tile(4096, false), cap, fixed, output, true, full_tail, wide).width);
                const auto p = layer_plan::make(n, sweep_tile(4096, true), cap, fixed, output, true, full_tail, wide);
                assert(p.width && p.physical == 2048);
                assert(same(p, layer_plan::make(n, 2048, cap, fixed, output, true, full_tail, wide)));
                assert((p.tail == 0 || p.tail == 4) && p.rows + p.tail == n);
                uint32_t next = 0;
                for (uint32_t w = 0; w < p.rows; w += p.width) {
                    for (uint32_t i = 0; i < p.tiles(w); ++i) {
                        const auto r = p.tile(i, w);
                        assert(r.start == next && r.count >= sweep_min_tile && r.count <= 2048);
                        next += r.count;
                        shortest = std::min(shortest, r.count);
                        ++tiles;
                    }
                }
                assert(next == p.rows);
                ++plans;
            }
        }
    }
    assert(shortest == sweep_min_tile); // the bound of sweep_rs_seq_ok is exact
    printf("n_ubatch 4096: %zu plans, %zu tiles of %u to 2048 rows\n", plans, tiles, shortest);
}

static void test_overlap() {
    const auto why = [](uint32_t n_ubatch, uint32_t n_rs_seq, int stride, bool unified) {
        return gdp_overlap_declined({ true, true, true, true, false, 128, 64, 24, 3, 4,
            sweep_tile(n_ubatch, unified), sweep_rs_seq(n_rs_seq, unified), stride });
    };
    for (int stride : {0, 1, 4, 32}) {
        assert(!why(4096, 31, stride, true) && !why(2048, 31, stride, true) && !why(4096, 0, stride, true));
        assert(why(4096, 31, stride, false) && why(2048, 31, stride, false) && why(4096, 0, stride, false));
        assert((why(2048, 3, stride, true) != nullptr) == (stride == 0)); // as without the switch
        assert((why(2048, 3, stride, false) != nullptr) == (stride == 0));
    }
}

static int run(int, char **) {
    test_switch();
    test_tiles();
    test_overlap();
    puts("unified sweep: switch, tiles and GDP overlap passed");
    return 0;
}

} // namespace suite_sweep_unified

// ---- sweep-gate ----

// CHONK_MULTI_SLOT_SWEEP and CHONK_SWEEP_FULL_TAIL: which batches a sweep takes, and where their rows go.

namespace suite_sweep_gate {

using namespace chonk_pp;

struct prompt_batch {
    std::vector<int32_t> counts, pos, seq;
    std::vector<int32_t *> ids;
    prompt_batch(uint32_t n, int32_t id, int32_t pos0 = 0) : counts(n, 1), pos(n), seq(n, id), ids(n) {
        for (uint32_t i = 0; i < n; ++i) { pos[i] = pos0 + int32_t(i); ids[i] = &seq[i]; }
    }
    sweep_request request(uint32_t n_seq_max, uint32_t n_ctx, uint32_t n_ctx_seq, bool multi_slot) const {
        return {uint32_t(pos.size()), n_seq_max, n_ctx, n_ctx_seq, counts.data(), ids.data(), pos.data(), multi_slot};
    }
};

static void test_gate() {
    int asked = -1;
    const auto fresh = [&](int32_t seq) { asked = seq; return -1; };
    const prompt_batch one(8192, 0);

    // one sequence: as before, with and without the flag
    for (bool flag : {false, true}) {
        assert(!sweep_declined(one.request(1, 32768, 32768, flag), fresh));
        assert(sweep_declined(one.request(1, 40960, 40960, flag), fresh)); // sized for sweep_max_kv cells
        assert(sweep_declined(one.request(1, 8191, 8191, flag), fresh));
    }

    // several sequences: only with the flag, for any slot, and only the state of that slot matters
    for (int32_t slot : {0, 1, 3}) {
        const prompt_batch b(8192, slot);
        assert(sweep_declined(b.request(4, 131072, 32768, false), fresh));
        assert(!sweep_declined(b.request(4, 131072, 32768, true), fresh) && asked == slot);
        for (int32_t busy = 0; busy < 4; ++busy) {
            const auto dirty = [&](int32_t seq) { return seq == busy ? 0 : -1; };
            assert((sweep_declined(b.request(4, 131072, 32768, true), dirty) != nullptr) == (busy == slot));
        }
        assert(sweep_declined(b.request(4, 131072, 8191, true), fresh)); // longer than the context of a slot
    }
    assert(sweep_declined(prompt_batch(8192, 4).request(4, 131072, 32768, true), fresh));
    assert(sweep_declined(prompt_batch(8192, -1).request(4, 131072, 32768, true), fresh));
    assert(sweep_declined(prompt_batch(8192, 1, 1).request(4, 131072, 32768, true), fresh)); // continues a prompt
    assert(sweep_declined(prompt_batch(4095, 1).request(4, 131072, 32768, true), fresh));

    // rows of another sequence anywhere, shared rows, and gaps
    for (uint32_t row : {0u, 4000u, 8191u}) {
        prompt_batch b(8192, 1);
        b.seq[row] = 2;
        assert(sweep_declined(b.request(4, 131072, 32768, true), fresh));
        b.seq[row] = 1;
        b.counts[row] = 2;
        assert(sweep_declined(b.request(4, 131072, 32768, true), fresh));
        b.counts[row] = 1;
        assert(!sweep_declined(b.request(4, 131072, 32768, true), fresh));
        b.pos[row] += 1;
        assert(sweep_declined(b.request(4, 131072, 32768, true), fresh));
    }
}

// The cells of each slot, written with the routing of the sweep. No slot can touch the cells of another one.
static void test_cells() {
    const uint32_t size = 8192, rows = 5000, tile = 2048;
    std::vector<int> owner(4*size, -1);
    for (uint32_t slot : {2u, 0u, 3u, 1u}) { // one stream per slot
        sweep_cells c;
        for (uint32_t p = 0; p < rows; p += tile) {
            assert(c.add(slot, slot, true, p, p, std::min(tile, rows-p), size, true));
        }
        assert(c.stream == slot && c.first == 0 && c.rows == rows && c.fits(rows));
        for (uint32_t p = 0; p < rows; ++p) {
            assert(c.cell(p) >= int64_t(slot)*size && c.cell(p) < int64_t(slot+1)*size);
            assert(owner[c.cell(p)] == -1);
            owner[c.cell(p)] = int(slot);
        }
    }

    // unified: behind the cells of other slots
    sweep_cells u;
    assert(u.add(0, 0, true, 700, 0, 2048, 32768, true) && u.add(0, 0, true, 2748, 2048, 100, 32768, true));
    assert(u.first == 700 && u.cell(0) == 700 && u.cell(2147) == 2847 && u.fits(2848));

    // a tile elsewhere, in pieces, in another stream, out of order, or behind the last cell
    assert(!sweep_cells().add(1, 0, true, 0, 0, 2048, size, true));
    assert(!sweep_cells().add(0, 0, false, 0, 0, 2048, size, true));
    assert(!sweep_cells().add(0, 0, true, 0, 2048, 2048, size, true));
    assert(!sweep_cells().add(0, 0, true, size-2047, 0, 2048, size, true));
    for (uint32_t head : {2049u, 2047u, 0u}) {
        sweep_cells c;
        assert(c.add(0, 0, true, 0, 0, 2048, size, true) && !c.add(0, 0, true, head, 2048, 2048, size, true));
    }
    // without the flag only the start of the first stream
    assert(sweep_cells().add(0, 0, true, 0, 0, 2048, size, false));
    assert(!sweep_cells().add(0, 0, true, 256, 0, 2048, size, false) && !sweep_cells().add(1, 1, true, 0, 0, 2048, size, false));

    // the cells that attention sees, those of other slots behind the prompt included
    sweep_cells w;
    assert(w.add(0, 0, true, 0, 0, 2048, 131072, true));
    assert(w.fits(sweep_max_kv) && !w.fits(sweep_max_kv+1));
}

static void test_full_tail() {
    const uint64_t cap = 30078*mib;
    for (uint32_t n = 4096; n <= 32768; ++n) {
        for (bool output : {false, true}) {
            const auto p = layer_plan::make(n, 2048, cap, 0, output, true, true);
            assert(p.width && p.rows == n && p.tail == 0);
            uint32_t next = 0;
            for (uint32_t i = 0; i < p.tiles(); ++i) {
                const auto t = p.tile(i);
                assert(t.start == next && t.count && t.count <= 2048);
                next += t.count;
            }
            assert(next == n); // every row once, the last one included
            const auto off = layer_plan::make(n, 2048, cap, 0, output, true);
            assert(off.tail == (output || n > 32764 ? 4u : 0u) && off.rows == n - off.tail);
        }
    }

    // The server stops at 4 tokens before the end for a checkpoint, except for a prompt that is swept to the end.
    for (int left = 1; left <= 4096; ++left) {
        assert(checkpoint_at(left, 32768, 2048, true) == (left == 4));
        assert(!checkpoint_at(left, 32768, 2048, true, true));
        assert(checkpoint_at(left, 32768, 2048, false, true) == checkpoint_at(left, 32768, 2048, false));
    }
}

static int run(int, char **) {
    test_gate();
    test_cells();
    test_full_tail();
    printf("test-chonk-sweep-gate: ok\n");
    return 0;
}

} // namespace suite_sweep_gate

// ---- sweep-shared ----

// CHONK_SWEEP_SHARED_OVERLAP: the order of the graphs, the budget, and the result on the CPU against the serial graph.

namespace suite_sweep_shared {

using namespace chonk_pp;

enum mode { SERIAL, SIDE, JOIN, SIDE_READS_ROUTED, SIDE_WRITES_STREAMS, SIDE_WRONG_SLICE, JOIN_WRITES_SHARED, JOIN_NO_SHARED, SIDE_COPY };

struct fixture {
    static constexpr int64_t width = 3072, ff = 64, rows = 6, tile = 2;
    ggml_context_ptr ctx;
    ggml_tensor * streams, * latent, * ids, * weights, * shared, * up, * down;

    fixture() : ctx(ggml_init({64ull*1024*1024, nullptr, false})) {
        auto * c = ctx.get();
        streams = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows);
        latent  = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows);
        ids     = ggml_new_tensor_2d(c, GGML_TYPE_I32, 10, rows);
        weights = ggml_new_tensor_2d(c, GGML_TYPE_F32, 10, rows);
        shared  = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows);
        up      = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, ff);
        down    = ggml_new_tensor_2d(c, GGML_TYPE_F32, ff, width);
        uint32_t seed = 7;
        for (auto * t : {streams, latent, weights, shared, up, down}) {
            for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                seed = seed*1664525u + 1013904223u;
                ((float *) t->data)[i] = (float(seed >> 8)/16777216.0f - 0.5f)*0.1f;
            }
        }
        memset(ids->data, 0, ggml_nbytes(ids));
    }

    ggml_tensor * slice(ggml_tensor * t, int64_t first) const {
        return ggml_view_2d(ctx.get(), t, t->ne[0], tile, t->nb[1], first*t->nb[1]);
    }

    ggml_cgraph * graph(mode m, int64_t first) const {
        auto * c = ctx.get();
        auto * gf = ggml_new_graph(c);
        const bool side = m == SIDE || m == SIDE_READS_ROUTED || m == SIDE_WRITES_STREAMS || m == SIDE_WRONG_SLICE || m == SIDE_COPY;
        auto * x = slice(streams, first);
        ggml_tensor * ffn = nullptr;
        if (side || m == SERIAL) {
            ffn = ggml_mul_mat(c, down, ggml_sqr(c, ggml_relu(c, ggml_mul_mat(c, up, x))));
            if (m == SIDE_READS_ROUTED) { ffn = ggml_add(c, ffn, slice(latent, first)); }
            if (m == SIDE_COPY) { ffn = ggml_scale(c, ffn, 1.0f); }
        }
        if (side) {
            ggml_build_forward_expand(gf, shared_store(c, ffn, slice(shared, m == SIDE_WRONG_SLICE ? first+1 : first)));
            if (m == SIDE_WRITES_STREAMS) { ggml_build_forward_expand(gf, ggml_scale_inplace(c, x, 2.0f)); }
            return gf;
        }
        if (m == JOIN_WRITES_SHARED) { ggml_build_forward_expand(gf, ggml_scale_inplace(c, slice(shared, first), 2.0f)); }
        auto * other = m == SERIAL ? ffn : slice(shared, first);
        auto * sum = m == JOIN_NO_SHARED ? slice(latent, first) : ggml_add(c, slice(latent, first), other);
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_add(c, x, sum), x));
        return gf;
    }

    bool ordered(ggml_cgraph * gf, bool side, int64_t first) const {
        return shared_stage_ordered(gf, side, streams, latent, ids, weights, shared, first, tile);
    }
};

static void test_order() {
    const fixture f;
    for (int64_t first : {0, 2, 4}) {
        auto * side = f.graph(SIDE, first);
        auto * join = f.graph(JOIN, first);
        assert(f.ordered(side, true, first) && f.ordered(join, false, first));
        assert(f.ordered(f.graph(SIDE_COPY, first), true, first)); // a result that is not a plain product is copied
        assert(!f.ordered(side, false, first) && !f.ordered(join, true, first));
        for (int64_t other : {0, 2, 4}) { // the slice of another tile
            assert(other == first || (!f.ordered(side, true, other) && !f.ordered(join, false, other)));
        }
        for (mode bad : {SIDE_READS_ROUTED, SIDE_WRITES_STREAMS}) { assert(!f.ordered(f.graph(bad, first), true, first)); }
        for (mode bad : {JOIN_WRITES_SHARED, JOIN_NO_SHARED}) { assert(!f.ordered(f.graph(bad, first), false, first)); }
    }
    assert(!f.ordered(f.graph(SIDE_WRONG_SLICE, 0), true, 0));
}

#ifdef CHONK_TEST_CPU
// All side tiles run before any join, as on the two streams. The residual streams are the same as from the serial graph.
static void test_result() {
    const fixture serial, split;
    assert(!memcmp(serial.streams->data, split.streams->data, ggml_nbytes(serial.streams)));
    for (int64_t t = 0; t < fixture::rows; t += fixture::tile) {
        ggml_graph_compute_with_ctx(serial.ctx.get(), serial.graph(SERIAL, t), 1);
    }
    for (mode m : {SIDE, JOIN}) {
        for (int64_t t = 0; t < fixture::rows; t += fixture::tile) {
            ggml_graph_compute_with_ctx(split.ctx.get(), split.graph(m, t), 1);
        }
    }
    assert(!memcmp(serial.streams->data, split.streams->data, ggml_nbytes(serial.streams)));
    assert(memcmp(serial.shared->data, split.shared->data, ggml_nbytes(serial.shared))); // it really used the buffer
}
#endif

static void test_budget() {
    static_assert(shared_overlap_bytes(32768) == 32768ull*3072*4 + 96*mib, "one row of 3072 floats per token");
    const uint64_t need = shared_overlap_bytes(32768) + shared_slack;
    assert(!shared_overlap_fits(1000*mib, 32768, 1000*mib + need, 0));
    assert(shared_overlap_fits(1000*mib, 32768, 1000*mib + need + 1, 0));
    assert(!shared_overlap_fits(1000*mib, 32768, 1000*mib + need + 1, 1));
    assert(!shared_overlap_fits(10, 4096, 100, 100) && !shared_overlap_fits(10, 4096, 100, 200)); // no wrap around
}

static int run(int, char **) {
    test_order();
#ifdef CHONK_TEST_CPU
    test_result();
#endif
    test_budget();
    printf("test-chonk-sweep-shared: ok\n");
    return 0;
}

} // namespace suite_sweep_shared

// ---- superbatch ----

// Standalone C++17 tests of the split policy and scheduler route union.

namespace suite_superbatch {

struct mock_cache {
    int starts = 0, ends = 0;
    bool ok = true;
    bool begin_prefill(int sched, uint32_t tokens, bool eligible, int seq, int start, int end) {
        assert(sched == 7 && seq == 2 && start == 2048 && end == start + int(tokens));
        ++starts;
        return eligible && tokens >= 128;
    }
    bool end_prefill() { ++ends; return ok; }
};

static void test_lease() {
    for (uint32_t n : {2048u, 8192u, 8188u, 16384u}) {
        mock_cache cache;
        auto run = [&](bool eligible, bool abort) {
            chonk_pp::prefill_guard<mock_cache> lease;
            const bool active = lease.begin(&cache, 7, n, eligible, 2, 2048, 2048 + n);
            assert(active == eligible);
            if (!active || abort) {
                return;
            }
            assert(!lease.begin(&cache, 7, n, true, 2, 2048, 2048 + n));
            assert(lease.finish() == cache.ok);
            assert(lease.finish());
        };
        run(false, false);
        assert(cache.starts == 1 && cache.ends == 0);
        run(true, false);
        run(true, true);
        cache.ok = false;
        run(true, false);
        assert(cache.starts == 4 && cache.ends == 3);
    }
}

static int run(int, char **) {
    test_lease();
    using namespace chonk_pp;
    auto fits = [](uint32_t) { return true; };
    assert(max_width(nullptr) == 8192 && max_width("-1") == 8192 && max_width("8192x") == 8192);
    assert(reserve_width(4096, 32768, 32768, fits) == 8192);
    assert(reserve_width(2048, 32768, 32768, fits) == 8192);
    assert(reserve_width(4096, 32768, 32768, fits, 32768) == 32768);
    assert(reserve_width(2048, 32768, 32768, fits, max_width("16384")) == 16384);
    assert(reserve_width(2048, 32768, 32768, fits, 7000) == 6144);
    assert(reserve_width(2048, 32768, 32768, fits, 0) == 0);
    assert(reserve_width(4096, 8192, 32768, fits) == 8192);
    assert(reserve_width(4096, 8191, 32768, fits) == 0);
    assert(reserve_width(1024, 32768, 32768, fits) == 0);
    assert(reserve_width(4096, 32768, 65536, fits, 32768) == 16384);
    assert(reserve_width(4096, 32768, 32768, [](uint32_t n) { return n <= 16384; }, 32768) == 16384);
    assert(reserve_width(4096, 32768, 32768, [](uint32_t) { return false; }) == 0);

    std::vector<int32_t> seq(32768, 5), pos(32768), count(32768, 1);
    std::vector<int32_t *> ids;
    for (auto & s : seq) {
        ids.push_back(&s);
    }
    std::iota(pos.begin(), pos.end(), 256);
    auto valid = [&](int n) { return single_prompt(n, count.data(), ids.data(), pos.data()); };
    assert(valid(32768) && valid(8192) && !valid(8191));
    seq.back()++;
    assert(!valid(32768));
    seq.back()--;
    count[40]++;
    assert(!valid(32768));
    count[40]--;
    pos[11]--;
    assert(!valid(32768));

    // The second and third picks repeat. Padding and masked slots must not enter the union.
    std::vector<int32_t> routes;
    for (int i = 0; i < 32768; ++i) {
        routes.insert(routes.end(), {i % 256, 2, 2, -1, 511});
    }
    std::vector<bool> used;
    auto simulate = [&](int width, int stop) {
        int copies = 0;
        for (int i = 0; i < stop; i += width) {
            const int rows = std::min(width, stop - i);
            assert(collect(used, 512, routes.data() + 5*i, 4, rows, 1, 5));
            copies += int(std::count(used.begin(), used.end(), true));
        }
        return copies;
    };
    assert(simulate(4096, 32768) == 2048);
    assert(simulate(16384, 32768) == 512);
    assert(simulate(32768, 32768) == 256);
    assert(simulate(8192, 8200) == 264);
    assert(simulate(8192, 0) == 0);
    assert(simulate(8192, 1) == 2);
    assert(!collect(used, 256, routes.data(), 5, 1, 1, 5));
    assert(simulate(8192, 1) == 2);
    std::puts("superbatch checks passed");
    return 0;
}

} // namespace suite_superbatch

#endif // CHONK_TEST_INTERNALS

#ifdef CHONK_TEST_CPU

// ---- indexer ----

// Compare the actual ggml tile graph with the whole-row reference on CPU.

namespace suite_indexer {

static void check(ggml_type type, int rows, int width, int kv, int picks) {
    auto * ctx = ggml_init({64u << 20, nullptr, false});
    auto * graph = ggml_new_graph(ctx);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 4, rows);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 1, kv);
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, rows);
    auto * m = ggml_new_tensor_2d(ctx, type, kv, rows);
    std::mt19937 rng(1234);
    for (auto * t : {q, k, w}) {
        for (int i = 0; i < ggml_nelements(t); ++i) {
            ggml_set_f32_1d(t, i, float(int(rng() % 101) - 50)/64);
        }
    }
    for (int row = 0; row < rows; ++row) {
        for (int i = 0; i < kv; ++i) {
            ggml_set_f32_1d(m, row*kv + i, i <= row + std::max(0, kv - rows) ? 0 : -std::numeric_limits<float>::infinity());
        }
    }
    auto * scores = ggml_lightning_indexer(ctx, q, k, w, type == GGML_TYPE_F16 ? m : ggml_cast(ctx, m, GGML_TYPE_F16));
    auto * ref = ggml_top_k(ctx, scores, picks);
    auto * expected = ggml_top_k_mask(ctx, m, ref, nullptr, nullptr, nullptr);
    ggml_build_forward_expand(graph, expected);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS);
    ggml_graph_clear(graph);

    auto * tiled = chonk_tiled_indexer(ctx, graph, q, k, w, m, picks, width);
    auto * actual = ggml_top_k_mask(ctx, m, tiled, nullptr, nullptr, nullptr);
    ggml_build_forward_expand(graph, actual);
    int tiles = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_LIGHTNING_INDEXER) {
            GGML_ASSERT(node->ne[1] <= width);
            ++tiles;
        }
    }
    GGML_ASSERT(tiles == (rows + width - 1)/width);
    // Exercise the production placement guard with each scheduled op forced off-device.
    int checked = 0;
    GGML_ASSERT(chonk_attention_on_device(graph, [&](ggml_tensor *) { ++checked; return true; }));
    GGML_ASSERT(checked == 2*tiles + (tiles - 1) + 1);
    for (int host = 0; host < checked; ++host) {
        int index = 0;
        GGML_ASSERT(!chonk_attention_on_device(graph, [&](ggml_tensor *) { return index++ != host; }));
    }
    auto plan = ggml_graph_plan(graph, 2, nullptr);
    std::vector<uint8_t> scratch(plan.work_size);
    plan.work_data = scratch.data();
    int remaining = 3;
    plan.abort_callback = [](void * arg) { return --*static_cast<int *>(arg) == 0; };
    plan.abort_callback_data = &remaining;
    GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_ABORTED);
    ggml_graph_clear(graph);
    ggml_build_forward_expand(graph, actual);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_are_same_shape(tiled, ref) && std::memcmp(ref->data, tiled->data, ggml_nbytes(ref)) == 0);
    GGML_ASSERT(ggml_are_same_shape(actual, expected) && std::memcmp(expected->data, actual->data, ggml_nbytes(expected)) == 0);
    auto * cpu = ggml_backend_cpu_init();
    auto * sched = ggml_backend_sched_new(&cpu, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_backend_sched_split_graph(sched, graph);
    GGML_ASSERT(!chonk_attention_on_gpu(sched, graph));
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_free(ctx);
}

static int run(int, char **) {
    ggml_cpu_init();
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        check(type, 64, 8, 4096, 2048);
        check(type, 33, 8, 128, 32);
        check(type, 8193, 2048, 64, 16);
    }
    std::puts("6 tiled indexer graphs passed after abort and rebuild");
    return 0;
}

} // namespace suite_indexer

// ---- gdp3-cpu ----

// The scalar oracle of the CUDA suite against the ggml CPU op.
namespace suite_gdp3_cpu {

static int run(int, char **) {
    auto * backend = ggml_backend_cpu_init();
    if (!backend) { return 1; }
    const float limit = 1e-5f;
    const bool ok = chonk_test_gdp::recurrence(backend, 79, limit) && chonk_test_gdp::recurrence(backend, 2048, limit);
    // The two graph views must preserve dependencies across the router cut.
    {
        chonk_test_gdp::fixture f;
        auto * x = f.tensor(2);
        auto * y = ggml_sqr(f.ctx, x);
        auto * z = ggml_add(f.ctx, y, x);
        ggml_build_forward_expand(f.graph, z);
        f.buffer = ggml_backend_alloc_ctx_tensors(f.ctx, backend);
        assert(f.buffer && ggml_graph_n_nodes(f.graph) == 2);
        f.upload(x, {2.f, 3.f});
        assert(ggml_backend_sweep_range(backend, f.graph, 0, 1) == GGML_STATUS_SUCCESS);
        assert(ggml_backend_sweep_range(backend, f.graph, 1, 2) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        assert(f.read(z) == chonk_test_gdp::data({6.f, 12.f}));
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}

} // namespace suite_gdp3_cpu

#endif // CHONK_TEST_CPU

int main(int argc, char ** argv) {
    const chonk_test::suite suites[] = {
#ifdef CHONK_TEST_INTERNALS
        { "dsa-radix", suite_dsa_radix::run },
        { "gdp-overlap", suite_gdp_overlap::run },
        { "grouped", suite_grouped::run },
        { "hc", suite_hc::run },
        { "pp32k-parity", suite_pp32k_parity::run },
        { "prefill-batch", suite_prefill_batch::run },
        { "proxy", suite_proxy::run },
        { "single-sweep", suite_single_sweep::run },
        { "sweep-gate", suite_sweep_gate::run },
        { "sweep-shared", suite_sweep_shared::run },
        { "sweep-unified", suite_sweep_unified::run },
        { "superbatch", suite_superbatch::run },
#endif
        { "gdp3-mma", suite_gdp3_mma::run },
        { "pp-fusion", suite_pp_fusion::run },
        { "q8-prefill", suite_q8_prefill::run },
#ifdef CHONK_TEST_CPU
        { "indexer", suite_indexer::run },
        { "gdp3-cpu", suite_gdp3_cpu::run },
#endif
    };
    return chonk_test::run_suites("test-chonk-prefill", suites, argc, argv);
}
