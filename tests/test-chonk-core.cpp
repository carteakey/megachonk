// CPU tests of the chonk decode, cache, speculation and serving code. No GPU, model or network.
// Usage: test-chonk-core [--only <suite>]

#ifdef CHONK_TEST_INTERNALS
#include "llama-context.h"
#include "llama-batch.h"
#include "llama-memory.h"
#include "llama-model.h"
#include "llama-sampler.h"
#include "llama-cpp.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "gguf.h"
#include "chonk-spmoe-prefetch.h"
#endif

#include "arg.h"
#include "common.h"
#include "chonk-test.h"

#define GGML_COMMON_DECL_CPP
#include "../ggml/src/ggml-common.h"
#include "../ggml/include/chonk-cold-tail.h"
#include "../ggml/src/ggml-cuda/chonk-moe-cuda.cuh"
#include "../ggml/src/ggml-cuda/chonk-prefill.cuh"
#include "../ggml/src/ggml-cuda/internal-async-validate.h"
#include "../common/chonk_suffix_hybrid.h"
#include "../src/chonk-runtime.h"
#include "../tools/server/server-chonk.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <vector>

// Last, so that assert stays on in release builds.
#undef NDEBUG
#include <cassert>

// ---- ca2 ----

// Standalone C++17 host check. No CUDA runtime or device required.

namespace suite_ca2 {

static void check(bool ok) {
    if (!ok) std::abort();
}

static uint32_t bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    return u;
}

static int ref(unsigned nibble) {
    constexpr int table[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return table[nibble & 15];
}

static int byte_at(uint32_t q, int i) {
    return int(((q >> (8*i)) & 255) ^ 128) - 128;
}

static int dp4a(uint32_t a, uint32_t b, int acc) {
    for (int i = 0; i < 4; ++i) acc += byte_at(a, i)*byte_at(b, i);
    return acc;
}

static void check_blocks() {
    using namespace chonk_mx;
    uint32_t seed = 42;
    auto word = [&] { return seed = 1664525u*seed + 1013904223u; };
    for (int e = 0; e < 256; ++e) {
        const float scale = e == 255 ? std::numeric_limits<float>::quiet_NaN() : std::ldexp(0.5f, e-127);
        for (int trial = 0; trial < 256; ++trial) {
            int sum = 0, expected = 0;
            for (int lane = 0; lane < 4; ++lane) {
                const uint32_t w = word(), lo = word(), hi = word();
                const Pair v = unpack(w);
                sum = dp4a(v.y, hi, dp4a(v.x, lo, sum));
                for (int i = 0; i < 4; ++i) {
                    expected += ref(w >> (8*i))*byte_at(lo, i) + ref(w >> (8*i+4))*byte_at(hi, i);
                }
            }
            check(sum == expected);
            check(bits(from_biased(sum + bias)*scale) == bits(float(expected)*scale));
        }
    }
    std::puts("PASS full_blocks=65536 e8m0_codes=256");
}

// Put the same row in every D4 column. Model the integer MMA result by
// scalar products and the singleton/doubleton result by four DP4A lanes.
static void check_grouping() {
    using namespace chonk_mx;
    uint32_t seed = 752;
    auto word = [&] { return seed = 1664525u*seed + 1013904223u; };
    int checked = 0;
    for (int trial = 0; trial < 256; ++trial) {
        uint32_t w[8][4], q[8][8];
        float dx[8], dy[8], expected = 0;
        for (int s = 0; s < 8; ++s) {
            dx[s] = std::ldexp(0.5f, int(word()%25)-12);
            dy[s] = (word()%1024)/127.0f;
            for (auto & v : q[s]) v = word();
            for (auto & v : w[s]) v = word();
            int sum = 0;
            for (int k = 0; k < 32; ++k) {
                const int shift = 8*(k%4) + 4*(k/16);
                sum += ref(w[s][k%16/4] >> shift)*byte_at(q[s][k/4], k%4);
            }
            expected = std::fma(dy[s], dx[s]*float(sum), expected);
        }
        for (int m = 1; m <= 8; ++m) for (int c = 0; c < m; ++c) {
            uint32_t data[128][4] = {};
            float ds[16][4] = {};
            for (int s = 0; s < 8; ++s) {
                for (int k = 0; k < 8; ++k)
                    data[32*(s/2) + 4*c + k%4][2*(s%2) + k/4] = q[s][k];
                ds[4*(c/2) + s/2][2*(s%2) + c%2] = dy[s];
            }
            float actual = 0;
            for (int s = 0; s < 8; ++s) {
                int sum = 0;
                for (int t = 0; t < 4; ++t) {
                    const auto v = unpack(w[s][t]);
                    const auto * b = &data[(s/2)*32 + 4*c + t][2*(s%2)];
                    if (m <= 2) {
                        sum += dp4a(v.y, b[1], dp4a(v.x, b[0], 0));
                    } else {
                        for (int j = 0; j < 4; ++j)
                            sum += byte_at(v.x,j)*byte_at(b[0],j) + byte_at(v.y,j)*byte_at(b[1],j);
                    }
                }
                const float d = ds[4*(c/2) + s/2][2*(s%2) + c%2];
                actual = std::fma(d, dx[s]*from_biased(bias + sum), actual);
            }
            check(bits(actual) == bits(expected));
            ++checked;
        }
    }
    std::printf("PASS modeled_d4_row_placements=%d widths=1..8\n", checked);
}

static void check_routes(int tokens, int used, int experts, int pattern) {
    using namespace m131;
    const int rows = used*tokens;
    std::vector<int> counts(experts+1), starts(experts+1), ids(rows), rank(rows), seen(rows);
    for (int i = rows-1; i >= 0; --i) {
        const int id = pattern == 0 ? 0 : pattern == 1 ? i%(experts+2)-1 : i < experts ? i : experts;
        ids[i] = bucket(id, experts);
        check(ids[i] == (id < 0 || id >= experts ? experts : id));
        rank[i] = counts[ids[i]]++;
    }
    int next = 0;
    for (int e = experts; e >= 0; --e) {
        starts[e] = next;
        next += tile_count(counts[e]);
    }
    check(next <= capacity(rows, experts) && next < 65536);
    std::vector<Tile> tiles(capacity(rows, experts));
    for (int i = 0; i < rows; ++i) {
        const int e = ids[i];
        scatter(tiles.data(), starts[e], e, counts[e], rank[i], i);
    }
    for (const auto & tile : tiles) {
        check(tile.count >= 0 && tile.count <= 16);
        for (int j = 0; j < tile.count; ++j) {
            const int i = tile.slot[j];
            check(i >= 0 && i < rows && ids[i] == tile.expert && !seen[i]++);
            check(input_row(i, used, 1) == i/used && input_row(i, used, used) == i);
        }
    }
    for (int n : seen) check(n == 1);
}

static void check_pair_async() {
    ggml_tensor up{}, act{}, sqr{}, down{}, fill{}, bank{}, book{}, call{};
    up.op = down.op = GGML_OP_MUL_MAT_ID;
    act.op = GGML_OP_UNARY;
    sqr.op = GGML_OP_SQR;
    down.src[0] = &bank;
    down.src[1] = &sqr;
    down.src[2] = up.src[2] = &fill;
    ggml_tensor * nodes[] = {&up, &act, &sqr, &down};
    struct Fill { const ggml_tensor * op, * rows; };
    struct {
        std::vector<Fill> fills;
        std::vector<const ggml_tensor *> books, calls;
    } as;
    as.fills.push_back({&fill, &bank});
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        return a == b || (a->data && a->data == b->data);
    };
    auto reads = [&](const ggml_tensor * node, bool late) {
        const bool pending = !as.fills.empty() && node->src[0] == &bank;
        return ggml_cuda_async_blocks(as, node, late, pending, !as.calls.empty() && node->src[0] == &call, false, overlap);
    };
    auto ready = [&] { return ggml_cuda_mxfp4_pair_ready(nodes, 3, reads); };
    check(reads(&down, false) && ready());
    for (auto * node : {&up, &act, &sqr}) {
        node->src[0] = &bank;
        check(!ready());
        node->src[0] = nullptr;
    }
    for (auto * dst : {&bank, &fill}) {
        down.data = dst->data = dst;
        check(!ready());
        down.data = dst->data = nullptr;
    }
    book.src[2] = book.src[3] = book.src[4] = &bank;
    as.books.push_back(&book);
    check(!ready());
    as.books.clear();
    call.src[0] = &down;
    as.calls.push_back(&call);
    check(!ready());
    call.src[0] = nullptr;
    down.src[0] = &call;
    check(!ready());
    as.calls.clear();
    down.src[0] = &bank;
    as.fills.clear();
    check(!reads(&down, false) && ready());
    std::puts("PASS pair_async late_fill strict_join intermediate destination book host");
}

static void check_prefill() {
    ggml_tensor w{}, x{}, ids{}, dst{};
    w.type = GGML_TYPE_MXFP4;
    ids.type = GGML_TYPE_I32;
    x.type = dst.type = GGML_TYPE_F32;
    dst.src[0] = &w;
    dst.src[1] = &x;
    dst.src[2] = &ids;
    w.ne[0] = x.ne[0] = 768;
    w.ne[1] = dst.ne[0] = 1024;
    w.ne[2] = 512;
    dst.ne[1] = ids.ne[0] = 16;
    ids.nb[0] = x.nb[0] = 4;
    ids.nb[1] = 64;
    x.nb[1] = x.nb[2] = 768*4;
    ids.ne[2] = x.ne[1] = ids.ne[3] = w.ne[3] = x.ne[3] = dst.ne[3] = 1;
    check(m131::min_tokens(nullptr) == 32 && m131::min_tokens("32x") == 32);
    check(m131::min_tokens("1") == 32 && m131::min_tokens("99999999999") > 32768);
    for (int t : {1, 7, 8, 15, 16, 31, 32, 64, 65, 4095, 4096, 4097, 8192, 16384, 32768, 32769}) {
        dst.ne[2] = ids.ne[1] = x.ne[2] = t;
        check(m131::eligible(&dst, 1200, true, false) == (t >= 32 && t <= 32768));
        for (const char * v : {"8", "16", "32", "128"}) {
            check(m131::eligible(&dst, 1200, true, false, m131::min_tokens(v)) == (t >= std::atoi(v) && t <= 32768));
        }
        for (int cc : {860, 890, 900}) check(!m131::eligible(&dst, cc, true, false));
        check(!m131::eligible(&dst, 1200, false, false));
        check(!m131::eligible(&dst, 1200, true, true));
    }
    dst.ne[2] = ids.ne[1] = x.ne[2] = 32;
    for (int e : {513, 7473, 16384, 16385}) {
        w.ne[2] = e;
        check(m131::eligible(&dst, 1200, true, false) == (e <= 16384));
    }
    w.ne[2] = 512;
    x.nb[2] += 4;
    check(!m131::eligible(&dst, 1200, true, false));
    x.nb[2] -= 4;
    w.ne[0] = x.ne[0] = 96;
    check(!m131::eligible(&dst, 1200, true, false));
    w.ne[0] = x.ne[0] = 768;
    w.ne[1] = dst.ne[0] = 96;
    check(!m131::eligible(&dst, 1200, true, false));
    int cells[16][64] = {};
    for (int warp = 0; warp < 8; ++warp)
        for (int lane = 0; lane < 32; ++lane)
            for (int i = 0; i < 4; ++i)
                ++cells[m131::row(lane,i)][8*warp + m131::col(lane,i)];
    for (auto & row : cells) for (int n : row) check(n == 1);
    for (int t : {16, 64, 65, 257, 4095, 4096})
        for (int used : {1, 7, 16})
            for (int experts : {1, 127, 512, 7473, 16384})
                for (int pattern = 0; pattern < 3; ++pattern)
                    check_routes(t, used, experts, pattern);
    std::puts("PASS routing=270 max_routes=65536 epilogue_cells=1024 token_widths=16");
}

static float fp8(int q) {
    const int exp = (q >> 3) & 15, m = q & 7;
    const float v = exp ? std::ldexp(float(8+m), exp-10) : std::ldexp(float(m), -9);
    return q & 128 ? -v : v;
}

// Round to nearest even with finite saturation. Compare with an independent codebook search.
static unsigned encode(float x) {
    const unsigned sign = std::signbit(x) ? 128 : 0;
    x = std::min(448.f, std::fabs(x));
    if (x < 0x1p-6f) return sign | unsigned(std::nearbyint(512*x));
    const int e = std::ilogb(x);
    return sign | unsigned(8*(e+6) + std::nearbyint(std::ldexp(x, 3-e)));
}

static unsigned nearest(float x) {
    int best = 0;
    for (int q = 1; q <= 126; ++q) {
        const float d = std::fabs(fp8(q)-std::fabs(x)), prev = std::fabs(fp8(best)-std::fabs(x));
        if (d < prev || (d == prev && q%2 == 0)) best = q;
    }
    return best | (std::signbit(x) ? 128 : 0);
}

static int scale_ref(float m) {
    int e = 1;
    while (std::ldexp(448.0, e-127) < m) ++e;
    return e;
}

static void check_mma() {
    using namespace m131;
    for (int i = 0; i < 126; ++i) {
        const float tie = (fp8(i)+fp8(i+1))/2;
        for (float x : {fp8(i), tie, -tie, std::nextafter(tie, 0.f), std::nextafter(tie, 448.f)})
            check(encode(x) == nearest(x));
    }
    for (int i = 1; i <= 246; ++i) {
        const float x = std::ldexp(448.f, i-127);
        for (float m : {x, std::nextafter(x, 0.f), std::nextafter(x, INFINITY)})
            check(scale_code(bits(m)) == scale_ref(m));
    }
    uint32_t seed = 491;
    auto next = [&] { return seed = 1664525u*seed + 1013904223u; };
    double actual[16][64] = {}, expected[16][64] = {}, fp32[16][64] = {}, q8[16][64] = {};
    // Dyadic inputs keep the block products exact. Do not infer hardware reduction order.
    constexpr int groups = 6;
    block_mxfp4 w[64][groups][4];
    for (auto & col_w : w) for (auto & group : col_w) for (auto & b : group) {
        b.e = 124 + next()%5;
        for (auto & q : b.qs) q = uint8_t(next() >> 24);
    }
    for (int k = 0; k < groups; ++k) {
        A8 a[16] = {};
        float decoded[16][128], original[16][128], quant[16][128];
        for (int r = 0; r < 16; ++r) for (int j = 0; j < 4; ++j) {
            float x[32], m = 0;
            for (float & v : x) {
                v = r ? std::ldexp(float(int(next()%1025)-512), j-12) : 0.f;
                m = std::max(m, std::fabs(v));
            }
            const int e = scale_ref(m);
            a[r].e[j] = scale_code(bits(m));
            check(a[r].e[j] == unsigned(e));
            for (int i = 0; i < 32; ++i) {
                const float v = std::ldexp(x[i], 127-e);
                const unsigned q = nearest(v);
                check(encode(v) == q);
                a[r].q[j][i/4] |= encode(v) << (8*(i%4));
                decoded[r][32*j+i] = std::ldexp(fp8(q), e-127);
                original[r][32*j+i] = x[i];
                // Q8_1 uses a rounded FP16 scale. Nonzero scales in this fixture are normal.
                const float d = m/127.f;
                const float step = m ? std::ldexp(1.f, std::ilogb(d)-10) : 1.f;
                quant[r][32*j+i] = m ? std::round(x[i]/d)*std::nearbyint(d/step)*step : 0.f;
            }
        }
        for (int c = 0; c < 64; ++c) {
            U buf[20] = {};
            const int off = (c*groups+k)%4;
            const auto * src = reinterpret_cast<const uint8_t *>(&w) + 68*(c*groups+k) - off*4;
            std::memcpy(buf, src, 64);
            std::memcpy(buf+16, src+64, 4*(off+1));
            for (int j = 0; j < 4; ++j) {
                const auto & b = w[c][k][j];
                const int sb = int(weight_scale(buf+off,j));
                check(sb == b.e);
                for (int i = 0; i < 32; ++i) {
                    const U word = weight_word(buf+off,j,(i%16)/4);
                    const int q = ((i < 16 ? low(word) : high(word)) >> (8*(i%4)+2)) & 15;
                    const int raw = (b.qs[i%16] >> (4*(i/16))) & 15;
                    check(q == raw);
                    const int mag = q & 7;
                    const float f4 = (q & 8 ? -1.f : 1.f)*(mag < 2 ? mag*0.5f : std::ldexp(1.f+0.5f*(mag%2), mag/2-1));
                    for (int r = 0; r < 16; ++r) {
                        const int u = (a[r].q[j][i/4] >> (8*(i%4))) & 255;
                        actual[r][c] += std::ldexp(fp8(u)*f4, int(a[r].e[j])+sb-254);
                        const float weight = std::ldexp(float(ref(raw)), b.e-128);
                        expected[r][c] += decoded[r][32*j+i]*weight;
                        fp32[r][c] += original[r][32*j+i]*weight;
                        q8[r][c] += quant[r][32*j+i]*weight;
                    }
                }
            }
        }
    }
    double kl = 0, err_q8 = 0, err_e4m3 = 0;
    for (int r = 0; r < 16; ++r) {
        double z = 0, zref = 0;
        for (int c = 0; c < 64; ++c) {
            check(actual[r][c] == expected[r][c]);
            err_q8 += std::pow(q8[r][c] - fp32[r][c], 2);
            err_e4m3 += std::pow(actual[r][c] - fp32[r][c], 2);
            z += std::exp(actual[r][c]);
            zref += std::exp(expected[r][c]);
        }
        for (int c = 0; c < 64; ++c) {
            const double p = std::exp(expected[r][c])/zref;
            kl += p*std::log(p/(std::exp(actual[r][c])/z));
        }
    }
    check(kl == 0);
    check(err_q8 > 0 && err_q8 < err_e4m3 && std::isfinite(err_e4m3));
    std::printf("PASS synthetic_RMSE_vs_FP32 Q8_1=%.7f E4M3=%.7f\n", std::sqrt(err_q8/1024), std::sqrt(err_e4m3/1024));
    std::puts("PASS scale_edges=738 activation_codes=12288 packed_weights=49152 modeled_logits=1024 packed_vs_decoded_E4M3_synthetic_KLD=0");
}

static int run(int, char **) {
    check_pair_async();
    check_mma();
    check_prefill();
    check_blocks();
    check_grouping();
    using namespace chonk_mx;
    for (unsigned q = 0; q < 65536; ++q) {
        for (int i = 0; i < 4; ++i) check(byte_at(unpack4(q), i) == ref(q >> (4*i)));
    }
    // Every signed Q8 value in every lane, including -128. Exercise ggml's split halves.
    for (unsigned q = 0; q < 65536; ++q) {
        const unsigned w = q | ((q ^ 0xf3a5u) << 16);
        const auto v = unpack(w);
        for (int j = -128; j < 128; ++j) {
            int dot = 0, expected = 0;
            for (int i = 0; i < 4; ++i) {
                const int a = j ^ i, b = j ^ (127 - i);
                dot += byte_at(v.x, i)*a + byte_at(v.y, i)*b;
                expected += ref(w >> (8*i))*a + ref(w >> (8*i+4))*b;
            }
            check(dot == expected);
        }
    }
    // Covers every possible partial or full 32-element accumulator, regardless of K.
    constexpr int limit = 32*12*128;
    constexpr float y[] = {0.0f, -0.0f, 0x1p-24f, 0x1p-14f, 0.1f, 1.0f, 65504.0f};
    for (int s = -limit; s <= limit; ++s) {
        const float a = from_biased(bias + s);
        check(bits(a) == bits(float(s)));
        for (int e : {0, 1, 2, 126, 127, 128, 253, 254}) {
            const float x = std::ldexp(0.5f, e-127);
            for (float d : y) {
                check(bits((x*d)*a) == bits((x*d)*float(s)));
                check(bits(d*(a*x)) == bits(d*(float(s)*x)));
            }
        }
    }
    std::puts("PASS selectors=65536 packed_dots=16777216 sums=98305 scale_checks=11010160");
    return 0;
}

} // namespace suite_ca2

// ---- cold-tail ----

namespace suite_cold_tail {

namespace tail = chonk_tail;

static void check(int m, int hot, float tau, int floor, int expected, float bad = 0.01f) {
    constexpr int k = 10;
    const int n = m*k;
    std::vector<int> ids(n), keep(n), map(256, -1), req(256), copies(256);
    std::vector<float> w(n);
    for (int i = 0; i < n; ++i) {
        ids[i] = i % k;
        if (ids[i] >= k-hot) { map[ids[i]] = ids[i]; }
        w[i] = ids[i] == 0 ? 0.91f : (ids[i] == 9 ? bad : 0.01f);
    }
    const auto original = w;
    const auto original_ids = ids;
    for (int i = 0; i < n; i += k) {
        tail::select(k, ids.data()+i, map.data(), w.data()+i, keep.data()+i, tau, floor);
    }
    const int saved = chonk_cold::rescue(n, ids.data(), keep.data(), req.data());
    assert(saved == expected);
    std::vector<int> slot(256, -2), first(256), uniq(n), pos(n), mult(n);
    const int unique = tail::collect(n, ids.data(), keep.data(), map.data(), slot.data(),
        first.data(), uniq.data(), pos.data(), mult.data());
    for (int i = 0; i < unique; ++i) {
        const int e = uniq[i];
        assert(ids[pos[i]] == e && keep[pos[i]] && mult[i] == m);
        if (slot[e] < 0) { ++copies[e]; }
    }
    assert(std::accumulate(copies.begin(), copies.end(), 0) == k-hot-saved);
    for (int b = 0; b < n; b += k) {
        float sum = 0, retained = 0;
        int count = 0;
        for (int j = b; j < b+k; ++j) {
            sum += w[j];
            if (keep[j]) { retained += w[j]; ++count; }
            else { assert(map[ids[j]] < 0 && !copies[ids[j]]); }
        }
        assert(count >= floor && k-count == expected);
        if (count == k) { continue; }
        double after = 0;
        for (int j = b; j < b+k; ++j) {
            w[j] = keep[j] ? w[j] * (sum/retained) : 0.0f;
            after += w[j];
            if (!keep[j]) { assert(w[j] == 0); }
        }
        assert(std::fabs(after - sum) < 1e-6);
    }
    assert(ids == original_ids);
    if (!expected) { assert(!std::memcmp(w.data(), original.data(), n*sizeof(float))); }
}

static int run(int, char **) {
    for (int m = 1; m <= 32; ++m) {
        check(m, 0, 0, 6, 0);
        check(m, 0, .05f, 6, 4);
        check(m, 3, .05f, 6, 4);
        check(m, 8, .05f, 6, 1);
        check(m, 10, .05f, 6, 0);
        check(m, 0, .05f, 9, 1, 0);
        check(m, 0, .05f, 6, 0, -.01f);
        check(m, 0, .05f, 6, 0, std::numeric_limits<float>::quiet_NaN());
        check(m, 0, .05f, 6, 0, std::numeric_limits<float>::infinity());
    }
    int ids[] = {0,1,-1, 1,0,2}, map[] = {-1,-1,-1}, keep[6], req[3] = {};
    float w[] = {.94f,.01f,.05f, .5f,.49f,.01f};
    for (int b : {0,3}) { tail::select(3, ids+b, map, w+b, keep+b, .05f, 1); }
    assert(!keep[1] && keep[2] && !keep[5]);
    assert(chonk_cold::rescue(6, ids, keep, req) == 1 && keep[1] && !keep[5]);
    int slot[3] = {}, first[3] = {}, uniq[6], pos[6], mult[6];
    assert(tail::collect(6, ids, keep, map, slot, first, uniq, pos, mult) == 2);
    assert(mult[0] == 2 && mult[1] == 2 && !first[2]);
    // Non-unit mass and unsorted ranks distinguish fraction-of-sum from absolute and top-1 cutoffs.
    int unsorted[] = {0, 1, 2};
    float scaled[] = {.095f, .96f, .945f};
    tail::select(3, unsorted, map, scaled, keep, .05f, 1);
    assert(!keep[0] && keep[1] && keep[2]);
    float zero[3] = {};
    tail::select(3, ids, map, zero, keep, .05f, 1);
    assert(keep[0] && keep[1] && keep[2]);
    float boundary[] = {.9375f,.0625f,0};
    tail::select(3, ids, map, boundary, keep, .0625f, 1);
    assert(keep[1] && keep[2]);
    assert(!tail::parse(nullptr, nullptr, nullptr, nullptr).applies(1));
    auto cfg = tail::parse("0.05", nullptr, nullptr, nullptr);
    assert(cfg.min_k == 6 && cfg.applies(32) && !cfg.applies(33));
    assert(tail::parse(".08","5","0",nullptr).applies(512));
    assert(tail::parse(".1","5","8","1").applies(512));
    assert(!tail::parse("-0.05",nullptr,nullptr,nullptr).applies(1));
    assert(!tail::parse("0",nullptr,nullptr,"1").applies(1));
    assert(!tail::parse("nan",nullptr,nullptr,nullptr).applies(1));
    puts("PASS 288 batch cases + sparse, rescue, zero, threshold and configuration checks");
    return 0;
}

} // namespace suite_cold_tail

// ---- dmtp ----

namespace suite_dmtp {

static int run(int, char **) {
    int checks = 0;
    auto check = [&](bool ok) {
        ++checks;
        if (!ok) {
            std::fprintf(stderr, "failed check %d\\n", checks);
            std::abort();
        }
    };
    using namespace chonk_dmtp;
    using namespace chonk_suffix;
    for (int cap = 1; cap <= 6; ++cap) {
        check(best_k(1, cap, 0.99f, 0.99f, 1.99f) == cap);
        check(best_k(1, cap, 0.19f, 0.19f, 1.19f) == 1);
    }
    check(best_k(2, 6, 0.75f, 0.21f, 1.49f) == 2);
    check(best_k(1, 6, 0.9f, 0.9f, 1.9f, 2.0f) == 1);
    check(!keep(0, 2, 0.19f, 0.45f));
    check(keep(0, 2, 0.20f, 0.45f));
    check(!keep(2, 2, 0.44f, 0.45f));
    check(!keep(0, 2, std::numeric_limits<float>::quiet_NaN(), 0.45f));

    check(hot_count(nullptr, 512) == 0 && hot_count("0", 512) == 0);
    check(hot_count("auto", 512) == 64 && hot_count("64", 512) == 64);
    check(hot_count("512", 512) == 0);
    for (const char * v : {"-1", "65x", "513", "999999999999999999"}) {
        bool rejected = false;
        try { hot_count(v, 512); } catch (const std::invalid_argument &) { rejected = true; }
        check(rejected);
    }
    check((rank_hot({0, 4, 1, 4}, 2) == std::vector<size_t>{1, 3}));
    check(saved_bytes(512, 64, 1048576, 1048576) == 896ull*1024*1024);
    check(saved_bytes(512, 512, 1, 1) == 0);

    suffix_ring ring;
    tokens p, out;
    ring.reset(p);
    check(!ring.propose_after(p, 1, out, 7));
    p = {1, 2, 3, 4, 5, 6, 7, 8, 90, 91, 92, 93, 94, 95, 96, 6, 7, 8, 11};
    ring.reset(p);
    p.insert(p.end(), {1,2,3,4,5,6,7});
    ring.sync(p);
    check(!ring.propose_after(p, 8, out, 7, true, 8));
    check(ring.propose_after(p, 8, out, 99, true) == 8);
    check((out == tokens{90,91,92,93,94,95,96}));
    out.clear();
    check(!ring.propose_after(p, 9, out, 7) && out.empty());
    // Same hash slot as seed 8, different token ID. Exact comparison must reject it.
    check(!ring.propose_after(p, 4104, out, 7) && out.empty());
    out = {6, 7, 8};
    check(ring.propose_after(p, 42, out, 4) == 3 && out.back() == 11);
    check(!ring.propose_after(p, 42, out, 2));
    out = {6, 7, 8};
    check(!ring.propose_after(p, 42, out, 7, true) && out.size() == 3);
    p = {0, 262143, INT32_MAX, 111, 222, 0, 262143};
    ring.sync(p); // rollback
    out.clear();
    check(ring.propose_after(p, INT32_MAX, out, 2) == 3 && (out == tokens{111,222}));
    p.insert(p.end(), 40000, 51);
    p.insert(p.end(), {101,102,103,104,101,102});
    ring.sync(p);
    out.clear();
    check(ring.propose_after(p, 103, out, 1) == 3 && out.front() == 104);
    p.insert(p.end(), 17000, 52);
    p.insert(p.end(), {101,102});
    ring.sync(p);
    out.clear();
    check(!ring.propose_after(p, 103, out, 1));
    p = {1,2,3,-1,1,2};
    ring.reset(p);
    out.clear();
    check(!ring.propose_after(p, 3, out, 1));
    ring.reset({});
    out.clear();
    check(!ring.propose_after({}, 103, out, 1));
    std::printf("PASS %d checks: depth, hot budget, suffix\n", checks);
    return 0;
}

} // namespace suite_dmtp

// ---- dmtp5-suffix ----

// Standalone C++17 test for V2-DMTP5-SUFFIX-01:
//   - Confidence-gated adaptive chained MTP (CHONK_MTP_ADAPTIVE_N / CHONK_MTP_P_MIN)
//   - Suffix propose_after() tail extension up to 23 tokens (anchor + draft <= 24, mmq-few)
//   - Exact greedy verification bit-identical parity across synthetic sequences
//   - Multi-user (-np 8/16/32) draft width and RS snapshot caps

namespace suite_dmtp5_suffix {

static int g_checks = 0;
static int g_fails  = 0;

static void check(bool ok, const char * msg) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [%d]: %s\n", g_checks, msg);
        ++g_fails;
    }
}

struct mtp_sim_result {
    chonk_suffix::tokens draft;
    int forward_steps = 0;
};

// Mirrors common_speculative_impl_draft_mtp adaptive confidence gating loop.
static mtp_sim_result run_adaptive_mtp(
        const std::vector<int32_t> & cand_ids,
        const std::vector<float>   & cand_probs,
        int32_t seq_cap,
        float   p_min,
        float   keep_p = 0.45f) {
    mtp_sim_result res;
    if (seq_cap <= 0) {
        return res;
    }
    const float eff_keep = std::min(keep_p, p_min);
    float cum_p = 1.0f;
    const int steps = std::min<int>((int) cand_ids.size(), (int) cand_probs.size());
    for (int step = 0; step < steps; ++step) {
        res.forward_steps++;
        const float p = cand_probs[(size_t) step];
        if (!chonk_dmtp::keep((int) res.draft.size(), 2, p, eff_keep)) {
            break;
        }
        res.draft.push_back(cand_ids[(size_t) step]);
        cum_p *= p;
        const int depth = (int) res.draft.size();
        if (depth >= seq_cap) {
            break;
        }
        if (!chonk_dmtp::should_chain(depth, seq_cap, p, cum_p, p_min)) {
            break;
        }
    }
    return res;
}

static void test_env_parsers() {
    using namespace chonk_dmtp;
    check(adaptive_n_max(nullptr) == 0, "adaptive_n null -> 0");
    check(adaptive_n_max("") == 0, "adaptive_n empty -> 0");
    check(adaptive_n_max("0") == 0, "adaptive_n 0 -> 0");
    check(adaptive_n_max("1") == 5, "adaptive_n 1 -> 5");
    check(adaptive_n_max("2") == 2, "adaptive_n 2 -> 2");
    check(adaptive_n_max("4") == 4, "adaptive_n 4 -> 4");
    check(adaptive_n_max("5") == 5, "adaptive_n 5 -> 5");
    check(adaptive_n_max("9") == 5, "adaptive_n 9 clamped to 5");
    check(adaptive_n_max("-3") == 0, "adaptive_n negative rejected");
    check(adaptive_n_max("5x") == 0, "adaptive_n trailing junk rejected");

    check(std::fabs(adaptive_p_min(nullptr) - 0.55f) < 1e-6f, "p_min default 0.55");
    check(std::fabs(adaptive_p_min("0.60") - 0.60f) < 1e-6f, "p_min 0.60");
    check(std::fabs(adaptive_p_min("1.50") - 1.0f) < 1e-6f, "p_min clamped <= 1");
    check(std::fabs(adaptive_p_min("-0.10") - 0.0f) < 1e-6f, "p_min clamped >= 0");
    check(std::fabs(adaptive_p_min("bad") - 0.55f) < 1e-6f, "p_min invalid -> fallback");

    check(suffix_extend_cap(nullptr) == 0, "suffix_ext null -> 0");
    check(suffix_extend_cap("") == 0, "suffix_ext empty -> 0");
    check(suffix_extend_cap("0") == 0, "suffix_ext 0 -> 0");
    check(suffix_extend_cap("1") == 23, "suffix_ext 1 -> 23 (anchor+23=24)");
    check(suffix_extend_cap("12") == 12, "suffix_ext 12 -> 12");
    check(suffix_extend_cap("23") == 23, "suffix_ext 23 -> 23");
    check(suffix_extend_cap("64") == 23, "suffix_ext 64 clamped to 23");
    check(suffix_extend_cap("-5") == 0, "suffix_ext negative rejected");
    check(suffix_extend_cap("23x") == 0, "suffix_ext trailing junk rejected");
}

static void test_confidence_gating() {
    const std::vector<int32_t> ids = { 10, 20, 30, 40, 50, 60 };

    // Low-p on token 0 (< 0.55): halts immediately after 1 forward pass, zero wasted chain steps.
    {
        const auto r = run_adaptive_mtp(ids, { 0.42f, 0.95f, 0.95f, 0.95f, 0.95f }, 5, 0.55f);
        check(r.draft.size() == 1 && r.draft[0] == 10, "low-p token 0 keeps 1 token and halts");
        check(r.forward_steps == 1, "low-p token 0 pays zero extra draft forwards");
    }

    // Very low-p on token 0 (< 0.20): dropped before verify, 0 drafted tokens.
    {
        const auto r = run_adaptive_mtp(ids, { 0.12f, 0.99f, 0.99f, 0.99f, 0.99f }, 5, 0.55f);
        check(r.draft.empty(), "very low-p token 0 dropped");
        check(r.forward_steps == 1, "very low-p token 0 runs only 1 forward");
    }

    // High-p token 0, low-p token 1: halts immediately at depth 2.
    {
        const auto r = run_adaptive_mtp(ids, { 0.88f, 0.50f, 0.99f, 0.99f, 0.99f }, 5, 0.55f);
        check(r.draft.size() == 2 && r.draft[0] == 10 && r.draft[1] == 20, "halts at depth 2 when p1 < p_min");
        check(r.forward_steps == 2, "no wasted 3rd draft forward after p1 < p_min");
    }

    // High-p all the way: chains cleanly up to n=5.
    {
        const auto r = run_adaptive_mtp(ids, { 0.92f, 0.89f, 0.85f, 0.91f, 0.87f, 0.95f }, 5, 0.55f);
        check(r.draft.size() == 5, "high-p tokens chain cleanly to n=5");
        check(r.forward_steps == 5, "n=5 takes exactly 5 forward steps");
        check((r.draft == chonk_suffix::tokens{ 10, 20, 30, 40, 50 }), "chained token order preserved");
    }

    // Moderate p=0.58 decays cumulative confidence < 0.20 before depth 5 and stops early.
    {
        const auto r = run_adaptive_mtp(ids, { 0.58f, 0.58f, 0.58f, 0.58f, 0.58f }, 5, 0.55f);
        // 0.58^1=0.58, 0.58^2=0.336, 0.58^3=0.195 < 0.20 -> stops at depth 3.
        check(r.draft.size() == 3 && r.forward_steps == 3, "cum_p < 0.20 halts chaining at depth 3");
    }

    // NaN probability never chains.
    {
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        check(!chonk_dmtp::should_chain(1, 5, nan_f, 0.9f, 0.55f), "NaN p_top1 rejected");
        check(!chonk_dmtp::should_chain(1, 5, 0.9f, nan_f, 0.55f), "NaN cum_p rejected");
    }
}

static void test_suffix_tail_extension() {
    using namespace chonk_suffix;

    // Build a prompt containing a 28-token code block after a 3-token trigger {101, 102, 103}.
    tokens tape = { 1, 2, 3, 4, 5, 101, 102, 103 };
    for (int i = 0; i < 28; ++i) {
        tape.push_back(200 + i);
    }
    // Add unrelated trailing context so the current position is NOT at the block.
    for (int i = 0; i < 12; ++i) {
        tape.push_back(900 + i);
    }

    suffix_ring ring;
    ring.reset(tape);

    // MTP drafts 3 tokens {101, 102, 103} after seed 500 -> suffix_ring extends up to cap=23!
    tokens draft = { 101, 102, 103 };
    const size_t order = ring.propose_after(tape, 500, draft, 23, false, 1, 23);
    check(order == 3, "3-gram after MTP draft matched");
    check(draft.size() == 23, "extended wave cleanly capped to 23 (anchor+draft=24 <= mmq-few)");
    check(draft[0] == 101 && draft[1] == 102 && draft[2] == 103, "original MTP prefix preserved");
    check(draft[3] == 200 && draft[22] == 219, "suffix tokens appended seamlessly without duplicating 103");

    // Passing huge cap=99 and hard_cap=99 STILL strictly caps to 23 (M <= 24).
    tokens draft_big = { 101, 102, 103 };
    check(ring.propose_after(tape, 500, draft_big, 99, false, 1, 99) == 3, "oversized cap still matches");
    check(draft_big.size() == 23, "hard cap strictly enforces <= 23 tokens");

    // Legacy hard_cap=7 still caps at 7 for backwards compatibility.
    tokens draft_legacy = { 101, 102, 103 };
    check(ring.propose_after(tape, 500, draft_legacy, 23) == 3, "default hard_cap matches");
    check(draft_legacy.size() == 7, "default hard_cap preserves legacy cap 7");

    // 5-gram precedence over 3-gram when both exist in tape.
    tokens tape5 = { 10, 20, 30, 40, 50, 777, 778, 779, 99, 30, 40, 50, 888, 889, 890, 55, 56 };
    ring.reset(tape5);
    tokens d5 = { 30, 40, 50 };
    // tape5 ends {55, 56}, seed=20 -> Wait: seed=20 gives {56, 20, 30, 40, 50} (not 5-gram {10,20,30,40,50}).
    // Append 10 to tape5 so {10, 20, 30, 40, 50} is a true 5-gram across tape + seed + draft!
    tape5.push_back(10);
    ring.sync(tape5);
    const size_t ord5 = ring.propose_after(tape5, 20, d5, 6, false, 1, 23);
    check(ord5 == 5, "5-gram takes priority over shorter 3-gram");
    check(d5.size() == 6 && d5[3] == 777 && d5[4] == 778 && d5[5] == 779, "5-gram picks exact 5-gram continuation");

    // Cap smaller than existing draft leaves draft untouched.
    tokens d_full = { 101, 102, 103, 200, 201 };
    check(ring.propose_after(tape, 500, d_full, 5, false, 1, 23) == 0, "cap == draft.size() appends nothing");
    check(d_full.size() == 5, "draft unchanged when already at cap");
}

// Deterministic synthetic target oracle: depends ONLY on committed history + seed.
static int32_t target_oracle(const chonk_suffix::tokens & hist, int32_t seed, uint32_t mode) {
    // Mode 1 (code-edit/repetitive): if the last 4 tokens occurred earlier in hist, repeat continuation.
    if (mode == 1 && hist.size() >= 6) {
        for (size_t i = hist.size() - 1; i >= 4; --i) {
            if (hist[i - 1] == seed &&
                    hist[i - 2] == hist[hist.size() - 1] &&
                    hist[i - 3] == hist[hist.size() - 2] &&
                    hist[i - 4] == hist[hist.size() - 3]) {
                return hist[i];
            }
        }
    }
    // Mode 2 (warm): deterministic low-entropy pattern with periodic jumps.
    if (mode == 2) {
        if ((hist.size() % 17) < 12) {
            return 1000 + int32_t((seed + 1) % 32);
        }
    }
    // Cold/general deterministic hash over last 3 tokens + seed.
    uint32_t h = 2166136261u ^ (uint32_t) seed;
    const size_t n = std::min<size_t>(hist.size(), 3);
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ (uint32_t) hist[hist.size() - 1 - i]) * 16777619u;
    }
    return 100 + int32_t(h % 256u);
}

// Exact greedy verifier: given [seed, draft[0..D-1]], target computes exact argmax at every position.
static std::vector<int32_t> exact_greedy_verify(
        const chonk_suffix::tokens & committed,
        int32_t seed,
        const chonk_suffix::tokens & draft,
        uint32_t mode) {
    chonk_suffix::tokens running = committed;
    std::vector<int32_t> accepted;
    int32_t cur = seed;
    for (size_t i = 0; i < draft.size(); ++i) {
        const int32_t tgt = target_oracle(running, cur, mode);
        accepted.push_back(tgt);
        running.push_back(cur);
        if (tgt != draft[i]) {
            return accepted; // exact rejection: emit target correction and stop
        }
        cur = draft[i];
    }
    // All draft tokens accepted: emit bonus token from final position.
    accepted.push_back(target_oracle(running, cur, mode));
    return accepted;
}

static void test_exact_greedy_parity() {
    using namespace chonk_suffix;

    // 18 diverse synthetic sequences across cold (mode 0), code-edit (mode 1), and warm (mode 2).
    double sum_tau_mtp2   = 0.0;
    double sum_tau_dmtp5s = 0.0;
    int    code_warm_seqs = 0;

    for (uint32_t seq_idx = 0; seq_idx < 18; ++seq_idx) {
        const uint32_t mode = seq_idx % 3;
        tokens prompt;
        for (int i = 0; i < 48; ++i) {
            if (mode == 1) {
                // Code-like prompt with reusable 18-token blocks.
                prompt.push_back(300 + ((i + (int) seq_idx * 3) % 24));
            } else if (mode == 2) {
                prompt.push_back(1000 + ((i + (int) seq_idx) % 32));
            } else {
                prompt.push_back(100 + int32_t(((seq_idx + 1) * 37u + (uint32_t) i * 17u) % 256u));
            }
        }
        const int32_t initial_seed = 400 + (int32_t) seq_idx;
        constexpr int N_GEN = 128;

        // 1. M=1 exact baseline reference.
        tokens ref_out;
        {
            tokens hist = prompt;
            int32_t cur = initial_seed;
            while ((int) ref_out.size() < N_GEN) {
                const int32_t tok = target_oracle(hist, cur, mode);
                ref_out.push_back(tok);
                hist.push_back(cur);
                cur = tok;
            }
        }

        // 2. Test multiple draft configs: mtp2, adaptive5, adaptive5+suffix23, adversarial noisy drafts.
        struct cfg_t { int32_t mtp_n; int32_t tail_cap; float p_min; bool noisy; };
        const cfg_t configs[] = {
            { 2,  0, 0.55f, false },
            { 5,  0, 0.55f, false },
            { 5, 23, 0.55f, false },
            { 5, 23, 0.60f, true  },
            { 4, 16, 0.45f, true  },
        };

        for (size_t ci = 0; ci < sizeof(configs) / sizeof(configs[0]); ++ci) {
            const auto & cfg = configs[ci];
            tokens hist = prompt;
            tokens gen;
            int32_t cur = initial_seed;
            suffix_ring ring;
            ring.reset(hist);

            int waves = 0;
            int max_verify_m = 0;
            uint32_t rng = 0x9e3779b9u ^ (seq_idx * 2654435761u) ^ (uint32_t) (ci * 97u);
            auto next_rng = [&]() -> uint32_t {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                return rng;
            };

            while ((int) gen.size() < N_GEN) {
                const int32_t rem = N_GEN - (int32_t) gen.size() - 1;
                tokens draft;
                if (rem > 0) {
                    const int32_t tail_cap = cfg.tail_cap > 0
                        ? chonk_dmtp::resolve_tail_cap(1, cfg.tail_cap, rem, 23, 24)
                        : 0;
                    ring.sync(hist);

                    // Strong 8-gram check first when suffix extension is enabled.
                    bool used_strong = false;
                    if (tail_cap > 0) {
                        used_strong = ring.propose_after(hist, cur, draft, (size_t) tail_cap, true, 1, (size_t) cfg.tail_cap) > 0;
                    }

                    if (!used_strong) {
                        // Simulate MTP proposing up to cfg.mtp_n tokens with confidence gating.
                        std::vector<int32_t> cids;
                        std::vector<float>   cprobs;
                        tokens sim_h = hist;
                        int32_t sim_c = cur;
                        for (int k = 0; k < std::min(cfg.mtp_n, rem); ++k) {
                            const int32_t true_tok = target_oracle(sim_h, sim_c, mode);
                            const uint32_t r = next_rng() % 100u;
                            // Warm/code get high accuracy + high p; noisy mode injects mismatches to stress rollback!
                            const bool match = cfg.noisy ? (r < 60u) : (mode == 0 ? (r < 35u) : (r < 85u));
                            const int32_t proposed = match ? true_tok : (true_tok + 1 + (int32_t) (r % 7u));
                            const float prob = match ? (mode == 0 ? 0.50f : 0.88f) : 0.42f;
                            cids.push_back(proposed);
                            cprobs.push_back(prob);
                            sim_h.push_back(sim_c);
                            sim_c = proposed;
                        }
                        const auto mr = run_adaptive_mtp(cids, cprobs, std::min(cfg.mtp_n, rem), cfg.p_min);
                        draft = mr.draft;
                        if (tail_cap > 0 && !draft.empty()) {
                            ring.propose_after(hist, cur, draft, (size_t) tail_cap, false, 1, (size_t) cfg.tail_cap);
                        }
                    }
                }

                // Invariant: anchor + draft <= 24 (mmq-few max) ALWAYS!
                check((int32_t) draft.size() <= chonk_dmtp::MAX_SUFFIX_DRAFT, "draft.size() <= 23");
                max_verify_m = std::max(max_verify_m, 1 + (int) draft.size());

                const auto emitted = exact_greedy_verify(hist, cur, draft, mode);
                ++waves;
                for (int32_t tok : emitted) {
                    if ((int) gen.size() >= N_GEN) break;
                    gen.push_back(tok);
                    hist.push_back(cur);
                    cur = tok;
                }
            }

            check(max_verify_m <= 24, "verify width M = 1 + draft <= 24 (mmq-few)");
            check(gen == ref_out, "exact greedy verify is 100% bit-identical to M=1 baseline");

            if (mode != 0) {
                if (ci == 0) sum_tau_mtp2 += (double) N_GEN / (double) waves;
                if (ci == 2) sum_tau_dmtp5s += (double) N_GEN / (double) waves;
                if (ci == 2) ++code_warm_seqs;
            }
        }
    }

    const double mean_tau_mtp2   = sum_tau_mtp2 / (double) code_warm_seqs;
    const double mean_tau_dmtp5s = sum_tau_dmtp5s / (double) code_warm_seqs;
    check(mean_tau_dmtp5s > mean_tau_mtp2 * 1.4, "DMTP-5 + suffix significantly increases mean accepted wave tau");
}

static void test_multiuser_caps() {
    // Suffix tail extension MUST be disabled for any n_parallel > 1.
    for (int32_t np : { 2, 4, 8, 16, 32 }) {
        check(chonk_dmtp::resolve_tail_cap(np, 23, 23, 23, 32) == 0, "multi-user disables suffix tail extension");
    }

    // Single-user respects all bounds and never exceeds 23 (anchor+draft <= 24).
    check(chonk_dmtp::resolve_tail_cap(1, 23, 31, 31, 32) == 23, "np1 caps suffix tail at 23");
    check(chonk_dmtp::resolve_tail_cap(1, 64, 64, 64, 64) == 23, "np1 clamps >23 to 23");
    check(chonk_dmtp::resolve_tail_cap(1, 23, 12, 31, 32) == 12, "np1 respects dp.n_max");
    check(chonk_dmtp::resolve_tail_cap(1, 23, 31,  7, 32) ==  7, "np1 respects n_rs_seq");
    check(chonk_dmtp::resolve_tail_cap(1, 23, 31, 31, 16) == 15, "np1 respects graph_limit - 1");

    // Verify 24-col mmq-few dispatch for anchor + 23 = 24.
    check(chonk_mmid_dispatch(24, 860, false) == CHONK_MMID_MMQ_FEW, "M=24 stays inside mmq-few on sm_86");
    check(chonk_mmid_dispatch(24, 890, false) == CHONK_MMID_MMQ_FEW, "M=24 stays inside mmq-few on sm_89");
    check(chonk_mmid_dispatch(24, 1200, false) == CHONK_MMID_MMQ_FEW, "M=24 stays inside mmq-few on sm_120");

    // -np 8 / 16 / 32 multi-user draft caps & RS snapshot clamps from 4e8d99d remain strictly enforced.
    check(chonk_multiuser_draft_cap(8,  23) == 3, "np8 draft cap strictly <= 3");
    check(chonk_multiuser_draft_cap(16, 23) == 1, "np16 draft cap strictly <= 1");
    check(chonk_multiuser_draft_cap(32, 23) == 0, "np32 draft cap strictly == 0");
    check(chonk_multiuser_decode_width(8,  (uint32_t) chonk_multiuser_draft_cap(8,  23)) <= 32, "np8 width <= 32");
    check(chonk_multiuser_decode_width(16, (uint32_t) chonk_multiuser_draft_cap(16, 23)) <= 32, "np16 width <= 32");
    check(chonk_multiuser_decode_width(32, (uint32_t) chonk_multiuser_draft_cap(32, 23)) <= 32, "np32 width <= 32");

    check(chonk_clamp_n_rs_seq(8,  23, false) == 2, "np8 RS clamp stays 2");
    check(chonk_clamp_n_rs_seq(16, 23, false) == 1, "np16 RS clamp stays 1");
    check(chonk_clamp_n_rs_seq(32, 23, false) == 1, "np32 RS clamp stays 1");
}

static int run(int, char **) {
    test_env_parsers();
    test_confidence_gating();
    test_suffix_tail_extension();
    test_exact_greedy_parity();
    test_multiuser_caps();

    if (g_fails != 0) {
        std::fprintf(stderr, "test-chonk-dmtp5-suffix: %d/%d checks FAILED\n", g_fails, g_checks);
        return 1;
    }
    std::printf("test-chonk-dmtp5-suffix: PASS %d/%d checks\n", g_checks, g_checks);
    return 0;
}

} // namespace suite_dmtp5_suffix

// ---- multiuser ----

// Standalone C++17 proof for -np 8/16/32 RS sizing, expert union, and MMID dispatch.

namespace suite_multiuser {

static int g_fails = 0;

static void check(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

static void test_rs_slots() {
    for (uint32_t n = 0; n <= 4; ++n) {
        check(!chonk_strided_rollback_window(n), "short drafts stay dense");
    }
    check(chonk_strided_rollback_window(5) && chonk_strided_rollback_window(63), "wide drafts allow strided rollback");
    check(!chonk_strided_rollback_window(64), "preserve the recovery window limit");

    // -np 8 with the historical W=2 clamp: 16 snapshot slots.
    check(chonk_rs_snapshot_slots(8, 2) == 16, "np8 W=2 snapshot slots");
    check(chonk_rs_rows(8, 2, false) == 24, "np8 W=2 rows");

    // Unclamped W=2 at -np 16/32 would double/quadruple the snapshot table.
    check(chonk_rs_snapshot_slots(16, 2) == 32, "np16 W=2 snapshot slots");
    check(chonk_rs_snapshot_slots(32, 2) == 64, "np32 W=2 snapshot slots");

    check(chonk_clamp_n_rs_seq(8, 7, false) == 2, "np8 clamps W to 2");
    check(chonk_clamp_n_rs_seq(16, 7, false) == 1, "np16 clamps W to 1");
    check(chonk_clamp_n_rs_seq(32, 7, false) == 1, "np32 clamps W to 1");
    check(chonk_clamp_n_rs_seq(16, 0, true) == 0, "plain serving keeps W=0");
    check(chonk_clamp_n_rs_seq(8, 2, true) == 1, "plain np8 clamps leftover W to 1");

    check(chonk_rs_snapshot_slots(16, 1) == 16, "np16 W=1 half of W=2");
    check(chonk_rs_snapshot_slots(32, 1) == 32, "np32 W=1 half of W=2");
    check(chonk_rs_rows(16, 1, false) == 32, "np16 W=1 rows");
    check(chonk_rs_rows(32, 1, false) == 64, "np32 W=1 rows");

    for (uint32_t np : { 8u, 16u, 32u }) {
        const uint32_t w = chonk_clamp_n_rs_seq(np, 7, false);
        for (uint32_t seq = 0; seq < np; ++seq) {
            for (uint32_t idx = 0; idx <= w; ++idx) {
                check(chonk_rs_index_ok(seq, idx, np, w, np), "RS index in range");
            }
            check(!chonk_rs_index_ok(seq, w + 1, np, w, np), "RS rollback past W rejected");
        }
        check(!chonk_rs_index_ok(np, 0, np, w, np), "RS seq == n_seq_max rejected");
    }
}

static void test_split_and_width() {
    check(!chonk_multiuser_sequential_split(true, 8), "unified KV is never sequential");
    check(!chonk_multiuser_sequential_split(true, 16), "unified np16 coalesces non-consecutive slots");
    check(!chonk_multiuser_sequential_split(true, 32), "unified np32 coalesces non-consecutive slots");
    check(chonk_multiuser_sequential_split(false, 4), "non-unified np4 keeps contiguous stream invariant");
    check(chonk_multiuser_sequential_split(false, 8), "non-unified np8 keeps contiguous stream invariant");
    check(chonk_multiuser_sequential_split(false, 16), "non-unified np16 keeps contiguous stream invariant");
    check(chonk_multiuser_sequential_split(false, 32), "non-unified np32 keeps contiguous stream invariant");
    check(chonk_multiuser_sequential_split(false, 1), "single slot stays sequential");

    check(chonk_multiuser_draft_cap(8, 7) == 3, "np8 draft cap keeps M<=32");
    check(chonk_multiuser_draft_cap(16, 7) == 1, "np16 draft cap keeps M<=32");
    check(chonk_multiuser_draft_cap(32, 7) == 0, "np32 draft cap keeps M<=32");
    check(chonk_multiuser_decode_width(8, 3) == 32, "np8 verify width");
    check(chonk_multiuser_decode_width(16, 1) == 32, "np16 verify width");
    check(chonk_multiuser_decode_width(32, 0) == 32, "np32 decode width");

    check(chonk_moe_borrow_width(32, 8, 512, 32) == 32, "borrow np8");
    check(chonk_moe_borrow_width(32, 16, 512, 32) == 32, "borrow np16");
    check(chonk_moe_borrow_width(31, 32, 512, 32) == 32, "borrow np32 even if host limit is 31");
    check(chonk_moe_borrow_width(32, 8, 16, 32) == 0, "borrow unused when ubatch already small");
}

static void test_expert_union() {
    // 16 slots x 4 used experts, with heavy overlap: one H2D union, not 16 copies.
    const int32_t n_expert = 32;
    std::vector<int32_t> ids;
    for (int slot = 0; slot < 16; ++slot) {
        ids.push_back(slot % 5);
        ids.push_back((slot + 1) % 5);
        ids.push_back((slot + 2) % 5);
        ids.push_back(7);
    }
    int32_t out[32];
    const size_t n = chonk_expert_union(ids.data(), ids.size(), n_expert, out, 32);
    check(n == 6, "union collapses repeated experts across slots"); // 0,1,2,3,4,7
    check(ids.size() == 64, "raw selections stay 16*4");
    check(n < ids.size(), "union is strictly smaller than the per-slot sum");

    // 32 slots, disjoint pairs, still one unique list.
    ids.clear();
    for (int slot = 0; slot < 32; ++slot) {
        ids.push_back(slot % 8);
        ids.push_back(8 + (slot % 8));
    }
    const size_t n32 = chonk_expert_union(ids.data(), ids.size(), n_expert, out, 32);
    check(n32 == 16, "np32 union is the unique expert set");
}

static void test_dispatch() {
    check(chonk_mmid_dispatch(8, 860, false) == CHONK_MMID_MMQ_FEW, "M=8 mmq-few sm_86");
    check(chonk_mmid_dispatch(16, 890, false) == CHONK_MMID_MMQ_FEW, "M=16 mmq-few sm_89");
    check(chonk_mmid_dispatch(32, 900, false) == CHONK_MMID_MMQ, "M=32 mmq sm_90 (few max 24)");
    check(chonk_mmid_dispatch(8, 1200, true) == CHONK_MMID_MMQ_FEW, "M=8 stays mmq-few on sm_120a");
    check(chonk_mmid_dispatch(16, 1200, true) == CHONK_MMID_M131, "M=16 m131 sm_120a");
    check(chonk_mmid_dispatch(32, 1200, true) == CHONK_MMID_M131, "M=32 m131 sm_120a");
    check(chonk_moe_in_graph_ok(8, 32, 256, 8, 128), "M=8 in-graph");
    check(chonk_moe_in_graph_ok(16, 32, 256, 8, 128), "M=16 in-graph");
    check(chonk_moe_in_graph_ok(32, 32, 256, 8, 128), "M=32 in-graph");
    check(!chonk_moe_in_graph_ok(32, 8, 256, 8, 128), "cap 8 rejects M=32");
}

static void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value); // an empty value unsets the variable
#else
    setenv(name, value, 1);
#endif
}

static void test_env_flags() {
    check(!chonk_env_value_on(nullptr), "unset is off");
    check(!chonk_env_value_on(""), "empty is off");
    check(!chonk_env_value_on("0"), "0 is off");
    check(chonk_env_value_on("1"), "1 is on");
    check(chonk_env_value_on("00"), "only a single 0 is off");
    check(chonk_env_value_on("on"), "text is on");

    // the CUDA backend reads the variable with this function (graph.cuh)
    const char * graphs = "GGML_CUDA_DISABLE_GRAPHS";
    set_env(graphs, "");
    check(!chonk_env_flag_default_off(graphs), "empty GGML_CUDA_DISABLE_GRAPHS keeps the graphs");
    set_env(graphs, "0");
    check(!chonk_env_flag_default_off(graphs), "GGML_CUDA_DISABLE_GRAPHS=0 keeps the graphs");
    set_env(graphs, "1");
    check(chonk_env_flag_default_off(graphs), "GGML_CUDA_DISABLE_GRAPHS=1 disables the graphs");
    set_env(graphs, "");

    set_env("CHONK_TURBO", "1");
    for (const char * value : { "", "0", "01", "10", "true" }) {
        set_env("CHONK_SHORTCUT_OVERLAP", value);
        check(!chonk_shortcut_overlap_requested(), "turbo alone cannot enable overlap");
    }
    set_env("CHONK_SHORTCUT_OVERLAP", "1");
    check(chonk_shortcut_overlap_requested(), "explicit overlap opt-in");
    set_env("CHONK_SHORTCUT_OVERLAP", "");
    set_env("CHONK_TURBO", "");

    // the server passes both values of --chonk-multi-slot on
    const char * slots = "LLAMA_CHONK_MULTI_SLOT";
    set_env(slots, "0");
    check(!chonk_multiuser_coalesce_enabled(), "LLAMA_CHONK_MULTI_SLOT=0 disables coalescing");
    check(chonk_multiuser_draft_cap(32, 3) == 3, "no draft cap without coalescing");
    set_env(slots, "1");
    check(chonk_multiuser_coalesce_enabled(), "LLAMA_CHONK_MULTI_SLOT=1 enables coalescing");
    check(chonk_multiuser_draft_cap(16, 3) == 1, "np16 drafts one token");
    check(chonk_multiuser_draft_cap(17, 1) == 0, "np17 never drafts");
    const char * rows = "LLAMA_MOE_CACHE_MAX_IN_GRAPH";
    set_env(rows, "64");
    check(chonk_multiuser_draft_cap(32, 1, chonk_configured_graph_rows()) == 1, "np32 keeps its draft at 64 rows");
    set_env(rows, "128");
    check(chonk_configured_graph_rows() == 64, "configured rows respect the cache limit");
    set_env(rows, "64x");
    check(chonk_configured_graph_rows() == 32, "invalid row count defaults to 32");
    set_env(rows, "");
    check(chonk_multiuser_draft_cap(32, 1, chonk_configured_graph_rows()) == 0, "np32 skips the draft at default rows");
    set_env(slots, "");
}

static void test_rs_draft_cap() {
    check(chonk_multiuser_rs_draft_cap(1, 5, 2) == 5, "one slot keeps its draft");
    check(chonk_multiuser_rs_draft_cap(2, 5, 2) == 2, "np2 draft stays within the rollback depth");
    check(chonk_multiuser_rs_draft_cap(15, 1, 2) == 1, "a shorter draft is kept");
    check(chonk_multiuser_rs_draft_cap(4, 5, 0) == 5, "no bounded rollback, no cap");
}

static int run(int, char **) {
    test_rs_slots();
    test_split_and_width();
    test_expert_union();
    test_dispatch();
    test_env_flags();
    test_rs_draft_cap();
    if (g_fails) {
        std::fprintf(stderr, "%d checks failed\n", g_fails);
        return 1;
    }
    std::printf("test-chonk-multiuser: all checks passed\n");
    return 0;
}

} // namespace suite_multiuser

// ---- v21 ----

namespace suite_v21 {

static unsigned long long checks = 0;
#define CHECK(test) do { ++checks; if (!(test)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #test); std::exit(1); } } while (0)

template<class F> static bool rejects(F f) {
    try { f(); } catch (const std::exception &) { return true; }
    return false;
}

static void test_cold() {
    using namespace chonk_dmtp;
    CHECK(!cold_enabled(nullptr) && !cold_enabled("0") && !cold_enabled("10") && cold_enabled("1"));
    for (auto s : {"", "nan", "inf", "-1", ".12x", "2"}) CHECK(verify_slope(s) == .35f);
    CHECK(verify_slope(nullptr) == .35f && verify_slope(".12") == .12f);
    for (int k = 0; k <= 64; ++k) {
        int expected = 0;
        for (int width : {3, 4, 6, 8}) if (width <= k+1) expected = width-1;
        CHECK(cold_bucket(k) == expected);
    }
    cold_policy fast{.12f}, slow{.35f};
    CHECK(fast.limit() == 5 && slow.limit() == 3);
    CHECK(fast.cutoff() == .20f && slow.cutoff() == .35f);
    CHECK(fast.extend(2, 3, .75f, .5625f, 2.3125f));
    CHECK(!slow.extend(2, 3, .75f, .5625f, 2.3125f));
    CHECK(!fast.extend(3, 4, 1, 1, 4));
    CHECK(fast.extend(3, 5, 1, 1, 4));
    CHECK(!fast.extend(1, 5, std::numeric_limits<float>::quiet_NaN(), 1, 2));
    for (int i = 0; i < 40; ++i) {
        fast.pending = 3;
        fast.observe(0);
    }
    CHECK(!fast.extend(2, 3, .75f, .5625f, 2.3125f));
    const float before = fast.acceptance;
    fast.observe(7);
    CHECK(before == fast.acceptance);
    fast.pending = 2;
    fast.observe(7);
    CHECK(fast.acceptance == before + .125f*(1-before));

    using namespace chonk_suffix;
    suffix_ring ring;
    for (int order = 3; order <= 8; ++order) {
        tokens tape{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,99};
        for (int i = 9-order; i < 8; ++i) tape.push_back(i);
        ring.reset(tape);
        tokens out;
        CHECK(bool(ring.propose_after(tape, 8, out, 7, true)) == (order == 8));
        out.clear();
        CHECK(bool(ring.propose_after(tape, 8, out, 7, true, 1, 7, true)) == (order >= 4));
        if (order >= 4) CHECK(out == tokens({9,10,11,12,13,14,15}));
    }
    tokens tape{1,2,3,4,5,6,7,8,9,10,11,12,99,1,2};
    ring.reset(tape);
    for (int cap = 2; cap <= 7; ++cap) {
        tokens out{4,5};
        ring.propose_after(tape, 3, out, cap);
        out.resize(cold_bucket(int(out.size())));
        CHECK(int(out.size()) == cold_bucket(cap));
        for (size_t i = 0; i < out.size(); ++i) CHECK(out[i] == int(i)+4);
    }
}

using namespace chonk_exspec;
struct row { int seq_id; int pos[1]; };

static void test_budget() {
    table_tune t;
    CHECK(!enabled(nullptr, 4) && !enabled("0", 8) && !enabled("1", 3) && !enabled("1", 17) && !enabled("1", 32));
    CHECK(!enabled("", 8) && !enabled("10", 8));
    for (int n = 4; n <= 16; ++n) CHECK(enabled("1", n) && !enabled(nullptr, n) && !enabled("0", n));
    CHECK(requested("1") && !requested("0") && !requested(nullptr));
    CHECK(t.cap(4, 3, 24) == 3 && t.cap(8, 3, 24) == 2);
    CHECK(t.cap(17, 3, 64, 64) == 0 && t.cap(0, 3, 64) == 0);
    for (int n = 1; n <= 16; ++n) {
        for (int room = 0; room <= 70; ++room) {
            for (int rs = 0; rs <= 4; ++rs) {
                for (int budget = 0; budget <= 40; ++budget) {
                    const int k = t.cap(n, rs, room, budget);
                    CHECK(k >= 0 && k <= rs && k <= 3 && k*n <= budget);
                    CHECK(!k || n*(1+k) <= std::min(room, 64));
                    CHECK((k > 0) == (rs > 0 && budget >= n && room >= 2*n));
                }
            }
        }
    }
    for (int i = 0; i < 64; ++i) t.observe(4, 3, 0);
    CHECK(t.cap(4, 3, 24) == 1 && t.cap(8, 3, 24) == 2);
    for (int i = 0; i < 64; ++i) t.observe(4, 1, 1);
    CHECK(t.cap(4, 3, 24) == 3);
    t.sample(4, 3, 3600);
    CHECK(t.cap(4, 3, 24) == 1);
    t.sample(4, 1, 2000);
    CHECK(t.cap(4, 3, 24) == 2);
    t.sample(4, 2, 2100);
    CHECK(t.cap(4, 3, 24) == 2);
    for (int i = 0; i < 64; ++i) t.sample(4, 2, 10000);
    CHECK(t.cap(4, 3, 24) == 3);
    lengths d;
    d.fill(-1);
    std::fill_n(d.begin(), 8, 2);
    CHECK(rejects([&] { schedule(d, 2, 24, true, 15); }));
    CHECK(rejects([&] { schedule({3,3,3,3,3,3,3,3,3,3,3}, 3, 64, true); })); // 33 snapshots
    CHECK(rejects([&] { schedule(d, 1, 24, true); }));
    CHECK(rejects([&] { schedule(d, 2, 23, true); }));
    CHECK(rejects([&] { schedule({-2}, 2, 24, false); }));
    CHECK(rejects([&] { schedule({4}, 4, 24, false); }));
    auto p = schedule(d, 2, 24, true);
    CHECK(p.chunk(0, 8) == 6 && p.chunk(6, 24) == 18 && p.chunk(24, 8) == 8);
    CHECK(rejects([&] { p.chunk(0, 2); }) && rejects([&] { p.chunk(1, 8); }));
    CHECK(rejects([] { local_row(2, 3, 0, 4); }) && local_row(5, 3, 0, 5) == -1);
    std::array<row, 3> rows{{{2,{9}}, {2,{10}}, {2,{11}}}};
    CHECK(rejects([&] { rollback(rows, 0, 2, 9, 2, 3, 2); }));
    CHECK(rejects([&] { rollback(rows, 0, 2, 9, 2, 0, 1); }));
    rows[1].seq_id = 3;
    CHECK(rejects([&] { rollback(rows, 0, 2, 9, 2, 1, 2); }));
    rows[1] = {2,{11}};
    CHECK(rejects([&] { rollback(rows, 0, 2, 9, 2, 1, 2); }));
}

static void test_fixed_k() {
    for (int k = 0; k <= 3; ++k) CHECK(parse_fixed_k(std::to_string(k).c_str()) == k);
    CHECK(parse_fixed_k(nullptr) == -1);
    for (auto s : {"", "-1", "4", "1x", "x", "1.5", "99999999999999999999"}) CHECK(parse_fixed_k(s) == -1);

    table_tune t;
    CHECK(t.fixed_k == -1);
    for (int k = 0; k <= 3; ++k) {
        t.fixed_k = k;
        for (int n = 1; n <= 16; ++n) {
            for (int rs = 1; rs <= 3; ++rs) {
                for (int room : {32, 64}) {
                    const int expected = std::max(0, std::min({k, rs, 32/n, room/n - 1}));
                    CHECK(t.cap(n, rs, room) == expected);
                    // neither the measured times nor the acceptance move it
                    table_tune u = t;
                    for (int i = 0; i < 16; ++i) {
                        u.observe(n, 1 + i%3, 0);
                        u.sample(n, 1 + i%3, 1000*(1 + i%3)*(1 + i%3));
                        CHECK(u.cap(n, rs, room) == expected);
                    }
                }
            }
        }
    }
}

static void test_wide() {
    lengths d;
    table_tune t;
    // 16 slots: k=1 is 32 rows, k=2 is 48 rows and 32 snapshots
    CHECK(t.cap(16, 1, 32) == 1 && t.cap(16, 2, 32) == 1 && t.cap(16, 3, 31) == 0);
    CHECK(t.cap(16, 1, 64) == 1 && t.cap(16, 2, 64) >= 1 && t.cap(16, 3, 64) <= 2);
    t.fixed_k = 2;
    CHECK(t.cap(16, 2, 64) == 2 && t.cap(16, 2, 47) == 1 && t.cap(16, 1, 64) == 1);
    for (bool unified : {false, true}) {
        for (int k = 0; k <= 2; ++k) {
            d.fill(k);
            const int rows = 16*(1+k);
            const auto p = schedule(d, 2, 64, unified);
            CHECK(p.active == 16 && p.count == 1 && p.waves[0].end == rows && p.waves[0].width == 1+k);
            CHECK(p.chunk(0, 64) == rows && p.chunk(rows, 7) == 7); // prompt rows follow
            for (int id = 0; id < 16; ++id) CHECK(p.ids[id] == id);
            CHECK(rejects([&] { schedule(d, 2, rows-1, unified); }));
            for (int room = 1; room <= 64; ++room) {
                CHECK(p.fits(0, room) == (room > k) && p.fits(rows, room));
                CHECK(rejects([&] { p.chunk(0, room); }) == !p.fits(0, room));
            }
        }
        d.fill(3);
        CHECK(rejects([&] { schedule(d, 3, 64, unified); }));
    }
    // two waves: 8 seeds, then 8 slots with k=2
    std::fill_n(d.begin(), 8, 0);
    std::fill_n(d.begin() + 8, 8, 2);
    const auto p = schedule(d, 2, 32, true);
    CHECK(p.count == 2 && p.waves[0].end == 8 && p.waves[1].end == 32);
    CHECK(p.fits(0, 1) && !p.fits(8, 2) && p.fits(8, 3) && p.fits(11, 3) && p.fits(32, 1));
}

static void test_wave_cap() {
    // rows of the window, active slots, snapshots -> k
    const int table[][4] = {
        {32,  4, 1, 1}, {32,  4, 2, 2}, {32,  4, -1,  7},
        {32,  8, 1, 1}, {32,  8, 2, 2}, {32,  8, -1,  3},
        {32, 16, 1, 1}, {32, 16, 2, 1}, {32, 16, -1,  1},
        {32, 32, 1, 0}, {32, 32, 2, 0}, {32, 32, -1,  0},
        {64,  4, 1, 1}, {64,  4, 2, 2}, {64,  4, -1, 15},
        {64,  8, 1, 1}, {64,  8, 2, 2}, {64,  8, -1,  7},
        {64, 16, 1, 1}, {64, 16, 2, 2}, {64, 16, -1,  3},
        {64, 32, 1, 1}, {64, 32, 2, 1}, {64, 32, -1,  1},
    };
    for (const auto & r : table) {
        CHECK(chonk_multiuser_wave_cap(r[0], r[1], 0, r[2]) == r[3]);
    }
    CHECK(chonk_multiuser_wave_cap(64, 0, 0, 2) == 0);
    CHECK(chonk_multiuser_wave_cap(4, 8, 0, 2) == 0); // more slots than rows

    // the shipped snapshots for each -np never need a checkpoint, and k=1 is always possible at 64 rows
    for (int np : {4, 8, 16, 32}) {
        const int rs = int(chonk_clamp_n_rs_seq(np, 31, false));
        CHECK(rs == (np >= 16 ? 1 : 2));
        CHECK(chonk_multiuser_wave_cap(64, np, 0, rs) == rs);
        CHECK(chonk_multiuser_wave_cap(32, np, 0, rs) == (np == 32 ? 0 : rs));
    }

    for (int rows = 1; rows <= 64; ++rows) {
        for (int active = 1; active <= 32; ++active) {
            for (int replay : {0, 1, 4, 16}) {
                for (int64_t prompt : {int64_t(0), int64_t(1), int64_t(4), int64_t(16), int64_t(100000), int64_t(1) << 40}) {
                    const bool fits = active + replay + prompt <= rows;
                    const int shared = chonk_multiuser_shared_rows(rows, active, replay, prompt);
                    CHECK(shared == (fits ? replay + prompt : replay));
                    for (int rs : {-1, 0, 1, 2, 31}) {
                        const int k = chonk_multiuser_wave_cap(rows, active, shared, rs);
                        CHECK(k >= 0 && (rs < 0 || k <= rs));
                        CHECK(!k || active*(1+k) + shared <= rows);
                        // one more would leave the window or need a checkpoint
                        CHECK(k == rs || active*(2+k) + shared > rows);
                    }
                }
            }
        }
    }

    std::vector<int> draft{1,2,3,4}, q{5,6,7,8}, none;
    chonk_multiuser_truncate(draft, q, 5);
    CHECK(draft.size() == 4 && q.size() == 4);
    chonk_multiuser_truncate(draft, none, 3);
    CHECK(draft == std::vector<int>({1,2,3}) && none.empty());
    chonk_multiuser_truncate(draft, q, 1);
    CHECK(draft == std::vector<int>({1}) && q == std::vector<int>({5}));
    chonk_multiuser_truncate(draft, q, 0);
    CHECK(draft.empty() && q.empty());
}

static void test_decode_failure() {
    using server_chonk::decode_error;
    for (int n_batch : {1, 2, 64}) {
        CHECK((decode_error(1, n_batch) != nullptr) == (n_batch == 1));
        CHECK(decode_error(2, n_batch) && std::string(decode_error(2, n_batch)).find("not processed") != std::string::npos);
        CHECK(decode_error(-1, n_batch) && decode_error(-2, n_batch) && decode_error(-3, n_batch));
    }

    // two decoded rows, a slot with a draft of 2, a slot without, a slot with a draft of 1, two prompt rows
    std::vector<std::string> rows{"x", "y", "a", "a1", "a2", "b", "c", "c1", "p", "q"};
    const auto index = server_chonk::drop_drafts(rows, {{6, 2}, {2, 3}});
    CHECK(rows == std::vector<std::string>({"x", "y", "a", "b", "c", "p", "q"}));
    CHECK(index == std::vector<int32_t>({0, 1, 2, -1, -1, 3, 4, -1, 5, 6}));
    const auto same = server_chonk::drop_drafts(rows, {{2, 1}});
    CHECK(rows.size() == 7 && same == std::vector<int32_t>({0, 1, 2, 3, 4, 5, 6}));
}

static void set_env(const char * key, const char * value) {
#ifdef _WIN32
    CHECK(_putenv_s(key, value ? value : "") == 0); // an empty value removes it
#else
    CHECK((value ? setenv(key, value, 1) : unsetenv(key)) == 0);
#endif
}

static void test_env() {
    auto parse = [](std::vector<std::string> args) {
        args.insert(args.begin(), "test-chonk-v21");
        std::vector<char *> argv;
        for (auto & arg : args) argv.push_back(&arg[0]);
        common_params params;
        CHECK(common_params_parse(int(argv.size()), argv.data(), params, LLAMA_EXAMPLE_SERVER));
        return params;
    };
    auto from_env = [](const char * name) {
        common_params params;
        auto ctx = common_params_parser_init(params, LLAMA_EXAMPLE_SERVER);
        for (const auto & opt : ctx.options) {
            if (opt.env && std::string(opt.env) == name) return opt.has_value_from_env();
        }
        CHECK(!"option not found");
        return false;
    };
    const char * key = "LLAMA_CHONK_MULTI_SLOT";
    set_env(key, "0");
    CHECK(!parse({}).chonk_multi_slot && from_env(key) && !chonk_multiuser_coalesce_enabled());
    CHECK(parse({"--chonk-multi-slot"}).chonk_multi_slot);
    set_env(key, "1");
    CHECK(parse({}).chonk_multi_slot && from_env(key) && chonk_multiuser_coalesce_enabled());
    CHECK(!parse({"--no-chonk-multi-slot"}).chonk_multi_slot);
    set_env(key, nullptr);
    CHECK(parse({}).chonk_multi_slot && !from_env(key) && chonk_multiuser_coalesce_enabled());

    // the negated name of a LLAMA_ARG_ variable still works, for any value
    set_env("LLAMA_ARG_CONT_BATCHING", nullptr);
    CHECK(!from_env("LLAMA_ARG_CONT_BATCHING"));
    const bool cont_batching = parse({}).cont_batching;
    CHECK(cont_batching);
    set_env("LLAMA_ARG_NO_CONT_BATCHING", "1");
    CHECK(!parse({}).cont_batching && from_env("LLAMA_ARG_CONT_BATCHING"));
    set_env("LLAMA_ARG_NO_CONT_BATCHING", nullptr);
    set_env("LLAMA_ARG_CONT_BATCHING", "0");
    CHECK(!parse({}).cont_batching && from_env("LLAMA_ARG_CONT_BATCHING"));
    set_env("LLAMA_ARG_CONT_BATCHING", "1");
    CHECK(parse({}).cont_batching);
    set_env("LLAMA_ARG_CONT_BATCHING", nullptr);
}

// All 5^8 layouts: absent, seed only, or k=1..3. Compare each slot with independent scalar positions.
static void test_layouts() {
    for (int code = 0; code < 390625; ++code) {
        lengths d;
        d.fill(-1);
        int n = 0, used = 0, v = code;
        for (int i = 0; i < 8; ++i) {
            int & k = d[i];
            k = v%5 - 1;
            v /= 5;
            if (k >= 0) { ++n; used += k; }
        }
        for (bool unified : {false, true}) {
            if (used > 16) {
                CHECK(rejects([&] { schedule(d, 3, 24, unified, 16); }));
                continue;
            }
            const auto p = schedule(d, 3, 24, unified, 16);
            CHECK(p.active == n);
            int off = 0, slot = 0, seen = 0;
            for (int w = 0; w < p.count; ++w) {
                const int size = p.chunk(off, 24);
                const int width = p.waves[w].width;
                CHECK(width > 0 && size > 0 && size%width == 0 && off+size <= 24);
                if (w && unified) CHECK(width > p.waves[w-1].width);
                std::array<row, 24> rows{};
                for (int i = 0; i < size; i += width) {
                    const int id = p.ids[slot++];
                    CHECK(d[id]+1 == width && !(seen & (1 << id)));
                    seen |= 1 << id;
                    if (i && !unified) CHECK(id == p.ids[slot-2]+1);
                    const int pos = 1000*id + 17;
                    for (int j = 0; j < width; ++j) rows[i+j] = {id, {pos+j}};
                    CHECK(local_row(off+i, width, off, size) == i);
                    for (int keep = 0; keep < width; ++keep) {
                        const int undo = rollback(rows, i, id, pos, width-1, keep, 3);
                        CHECK(undo >= 0 && undo <= 3);
                        const row & restored = rows[i+width-1-undo];
                        CHECK(restored.seq_id == id && restored.pos[0]+1 == pos+keep+1);
                    }
                }
                off += size;
            }
            CHECK(slot == n && off == n+used);
        }
    }
}

static int run(int, char **) {
    test_cold();
    test_budget();
    test_fixed_k();
    test_wide();
    test_wave_cap();
    test_decode_failure();
    test_env();
    test_layouts();
    std::printf("PASS %llu checks across 390625 layouts, both KV modes\n", checks);
    return 0;
}

} // namespace suite_v21

#undef CHECK

// ---- wide-step ----

// Standalone C++17 proof: fused WideResidual write + 2x RMSNorm is 0-ULP vs separate ops.

namespace suite_wide_step {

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

static int run(int, char **) {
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

} // namespace suite_wide_step

#ifdef CHONK_TEST_INTERNALS

// ---- spmoe-prefetch ----

// CPU-only unit test for U3 SP-MoE layer l -> l+1 speculative expert prefetch:
// - Co-activation / transition predictor (top-K, deterministic tie-break, bounds)
// - Draft-step token-conditioned miss predictor (full key + >=32 sample backoff)
// - Strict event-sync staging state machine (FREE -> QUEUED -> ISSUED -> READY -> USED -> FREE + TOMBSTONED)
// - Half-transfer protection (ISSUED never published before event completion)
// - Partial acceptance / rollback invalidation deeper than kept_depth
// - Automatic throttling when PCIe misprediction waste > 5% and on 2 consecutive no-gain rounds
// - Kill-switch on stale key / ID mismatch and 7-tuple device-table lookup semantics

namespace suite_spmoe_prefetch {

static const char * simulate_staged_resolve(
        const chonk_spmoe_dev_table * tbl,
        const char * host, int64_t row_size,
        uint32_t generation, int32_t device, int32_t group,
        int32_t phys_il, int32_t bank, int32_t type, int32_t expert_id) {
    const char * resolved = host + (int64_t) expert_id * row_size;
    if (!tbl) {
        return resolved;
    }
    for (int j = 0; j < tbl->n_entries && j < CHONK_SPMOE_MAX_SLOTS * 2; ++j) {
        const chonk_spmoe_dev_entry & e = tbl->entries[j];
        if (e.ready == 1 && e.expert_id == expert_id && e.phys_il == phys_il &&
                e.bank == bank && e.group == group && e.device == device &&
                e.type == type && e.generation == generation && e.dev_ptr != nullptr) {
            return e.dev_ptr;
        }
    }
    return resolved;
}

static void test_transition_and_draft_predictor() {
    chonk_spmoe_predictor pred;
    pred.init(/*layers=*/28, /*experts=*/512);

    // Train l=3 -> l=4 co-activations: expert 10 co-activates strongly with 42, 7, 99, 13.
    const int32_t prev_exps[2] = { 10, 20 };
    const int32_t next_a[4]    = { 42, 7, 99, 13 };
    const int32_t next_b[2]    = { 42, 7 };
    for (int i = 0; i < 6; ++i) {
        pred.observe_transition(3, prev_exps, 2, next_a, 4);
    }
    for (int i = 0; i < 4; ++i) {
        pred.observe_transition(3, prev_exps, 1, next_b, 2);
    }

    int32_t out[4] = {};
    const int32_t n = pred.predict_next_layer(3, prev_exps, 1, out, 4);
    assert(n == 4);
    // 42 and 7 have count 10 (tie broken by ascending expert ID -> 7 before 42),
    // 99 and 13 have count 6 (13 before 99).
    assert(out[0] == 7);
    assert(out[1] == 42);
    assert(out[2] == 13);
    assert(out[3] == 99);

    // Out-of-bounds layer returns 0 cleanly.
    assert(pred.predict_next_layer(27, prev_exps, 1, out, 4) == 0);
    assert(pred.predict_next_layer(-1, prev_exps, 1, out, 4) == 0);

    // Draft-step predictor: full key (depth, prev_tok, prop_tok, layer) + backoff (>=32 examples).
    for (int i = 0; i < 5; ++i) {
        pred.observe_draft_miss(/*depth=*/1, /*prev=*/100, /*prop=*/200, /*il=*/5, /*eid=*/77, true);
        pred.observe_draft_miss(/*depth=*/1, /*prev=*/100, /*prop=*/200, /*il=*/6, /*eid=*/88, i < 4);
    }
    // Train backoff key for layer 9 with 32 examples under different prev_toks.
    for (int i = 0; i < 32; ++i) {
        pred.observe_draft_miss(/*depth=*/1, /*prev=*/500 + i, /*prop=*/200, /*il=*/9, /*eid=*/33, true);
    }
    std::pair<int32_t, int32_t> draft_out[4] = {};
    const int32_t nd = pred.predict_for_draft(1, 100, 200, 4, draft_out);
    assert(nd == 3);
    // Layer 9 backoff p = 33/34 = 0.9706 > Layer 5 p = 6/7 = 0.8571 > Layer 6 p = 5/7 = 0.7143.
    assert(draft_out[0].first == 9 && draft_out[0].second == 33);
    assert(draft_out[1].first == 5 && draft_out[1].second == 77);
    assert(draft_out[2].first == 6 && draft_out[2].second == 88);
}

static void test_event_sync_state_machine_and_table_match() {
    chonk_spmoe_staging_sm sm;
    const char * fake_up_buf[CHONK_SPMOE_MAX_SLOTS] = {};
    const char * fake_dn_buf[CHONK_SPMOE_MAX_SLOTS] = {};
    char backing_up[CHONK_SPMOE_MAX_SLOTS][16] = {};
    char backing_dn[CHONK_SPMOE_MAX_SLOTS][16] = {};
    char host_base[128 * 64] = {};
    for (int i = 0; i < CHONK_SPMOE_MAX_SLOTS; ++i) {
        fake_up_buf[i] = backing_up[i];
        fake_dn_buf[i] = backing_dn[i];
    }

    assert(sm.open_epoch(/*seq_id=*/0));
    auto make_key = [](int32_t il, int32_t bank, int32_t eid) {
        return chonk_spmoe_stage_key{ /*gen=*/1u, /*dev=*/0, /*grp=*/0, il, bank, /*type=*/39, eid };
    };

    // Enqueue 3 pairs at depth 1:
    // - slot0: ISSUED and event completed -> READY (MUST be published)
    // - slot1: ISSUED but event NOT completed -> TOMBSTONED at seal (MUST NOT be published!)
    // - slot2: QUEUED (never issued) -> discarded at seal with 0 waste
    const int s0 = sm.enqueue(0, 1, make_key(4, 0, 12), make_key(4, 1, 12), fake_up_buf[0], fake_dn_buf[0]);
    const int s1 = sm.enqueue(0, 1, make_key(5, 0, 34), make_key(5, 1, 34), fake_up_buf[1], fake_dn_buf[1]);
    const int s2 = sm.enqueue(0, 1, make_key(6, 0, 56), make_key(6, 1, 56), fake_up_buf[2], fake_dn_buf[2]);
    assert(s0 == 0 && s1 == 1 && s2 == 2);

    // Duplicate (phys_il=4, eid=12) coalesced at earliest depth.
    assert(sm.enqueue(0, 2, make_key(4, 0, 12), make_key(4, 1, 12), fake_up_buf[3], fake_dn_buf[3]) == -1);
    assert(sm.slots[s0].prefix_depth == 1);

    assert(sm.mark_issued(s0));
    assert(sm.mark_issued(s1));
    // Only s0 completes before seal.
    sm.poll_event(s0, true);
    sm.poll_event(s1, false);
    assert(sm.slots[s0].state == chonk_spmoe_slot_state::READY);
    assert(sm.slots[s1].state == chonk_spmoe_slot_state::ISSUED);
    assert(sm.slots[s2].state == chonk_spmoe_slot_state::QUEUED);

    chonk_spmoe_dev_table tbl = {};
    int ready_slots[CHONK_SPMOE_MAX_SLOTS] = {};
    const int n_ready = sm.seal_epoch(0, tbl, ready_slots);
    assert(n_ready == 1);
    assert(ready_slots[0] == s0);
    assert(tbl.n_entries == 2); // up + down for s0 ONLY
    assert(sm.slots[s1].state == chonk_spmoe_slot_state::TOMBSTONED);
    assert(sm.slots[s2].state == chonk_spmoe_slot_state::FREE);

    // Exact 7-tuple match returns staged VRAM pointer for both up (bank 0) and down (bank 1).
    assert(simulate_staged_resolve(&tbl, host_base, 64, 1u, 0, 0, 4, 0, 39, 12) == fake_up_buf[0]);
    assert(simulate_staged_resolve(&tbl, host_base, 64, 1u, 0, 0, 4, 1, 39, 12) == fake_dn_buf[0]);
    // Any single-field mismatch (stale generation, wrong layer, wrong expert, or tombstoned s1) falls back to host!
    assert(simulate_staged_resolve(&tbl, host_base, 64, 2u, 0, 0, 4, 0, 39, 12) == host_base + 12 * 64);
    assert(simulate_staged_resolve(&tbl, host_base, 64, 1u, 0, 0, 5, 0, 39, 34) == host_base + 34 * 64);
    assert(simulate_staged_resolve(&tbl, host_base, 64, 1u, 0, 0, 4, 0, 39, 99) == host_base + 99 * 64);

    // Claim s0 as useful and close epoch.
    assert(sm.claim_used(s0));
    sm.close_epoch(0, /*kept_depth=*/1, /*demand_miss_pairs=*/40, false);
    assert(sm.slots[s0].state == chonk_spmoe_slot_state::FREE);
    // Late copy s1 stays TOMBSTONED until its event completes, then recycles to FREE!
    assert(sm.slots[s1].state == chonk_spmoe_slot_state::TOMBSTONED);
    sm.poll_event(s1, true);
    assert(sm.slots[s1].state == chonk_spmoe_slot_state::FREE);
}

static void test_depth_cap_overflow_and_partial_accept() {
    chonk_spmoe_staging_sm sm;
    char up[16] = {}, dn[16] = {};
    assert(sm.open_epoch(0));
    auto make_key = [](int32_t il, int32_t bank, int32_t eid) {
        return chonk_spmoe_stage_key{ 1u, 0, 0, il, bank, 39, eid };
    };
    // Depth 1: max 4 pairs allowed; 5th dropped.
    for (int i = 0; i < 4; ++i) {
        const int s = sm.enqueue(0, 1, make_key(i, 0, i), make_key(i, 1, i), up, dn);
        assert(s >= 0 && sm.mark_issued(s));
        sm.poll_event(s, true);
    }
    assert(sm.enqueue(0, 1, make_key(10, 0, 10), make_key(10, 1, 10), up, dn) == -1);
    assert(sm.total_queue_drops == 1);

    // Depth 2: 4 more pairs fill all 8 slots; depth 3 overflows.
    for (int i = 0; i < 4; ++i) {
        const int s = sm.enqueue(0, 2, make_key(10 + i, 0, i), make_key(10 + i, 1, i), up, dn);
        assert(s >= 0 && sm.mark_issued(s));
        sm.poll_event(s, true);
    }
    assert(sm.enqueue(0, 3, make_key(20, 0, 1), make_key(20, 1, 1), up, dn) == -1);

    chonk_spmoe_dev_table tbl = {};
    assert(sm.seal_epoch(0, tbl) == 8);
    // Claim depth-1 slots (0..3); reject depth-2 descendants via kept_depth=1.
    for (int i = 0; i < 4; ++i) {
        assert(sm.claim_used(i));
    }
    sm.close_epoch(0, /*kept_depth=*/1, /*demand_miss_pairs=*/200, false);
    assert(sm.total_useful == 4);
    assert(sm.total_wasted == 4);
    // Waste ratio = 4 / (200 + 4) = 1.96% <= 5% -> NOT throttled!
    assert(!sm.is_throttled());
    for (int i = 0; i < CHONK_SPMOE_MAX_SLOTS; ++i) {
        assert(sm.slots[i].state == chonk_spmoe_slot_state::FREE);
    }
}

static void test_auto_throttle_5pct_and_kill_switch() {
    chonk_spmoe_staging_sm sm;
    char up[16] = {}, dn[16] = {};
    auto make_key = [](int32_t il, int32_t bank, int32_t eid) {
        return chonk_spmoe_stage_key{ 1u, 0, 0, il, bank, 39, eid };
    };

    // Run 2 epochs with 1 useful + 3 wasted each against 20 demand pairs -> 8 evaluated, waste = 6 / (40 + 6) = 13.0% > 5%.
    for (int ep = 0; ep < 2; ++ep) {
        assert(sm.open_epoch(0));
        for (int i = 0; i < 4; ++i) {
            const int s = sm.enqueue(0, 1, make_key(i, 0, i), make_key(i, 1, i), up, dn);
            assert(s >= 0 && sm.mark_issued(s));
            sm.poll_event(s, true);
        }
        chonk_spmoe_dev_table tbl = {};
        int ready_slots[CHONK_SPMOE_MAX_SLOTS] = {};
        assert(sm.seal_epoch(0, tbl, ready_slots) == 4);
        assert(sm.claim_used(ready_slots[0])); // 1 useful, 3 wasted
        sm.close_epoch(0, 1, /*demand=*/20, false);
        if (ep == 0) {
            assert(!sm.is_throttled()); // below min_throttle_samples (4 < 8)
        }
    }
    assert(sm.pcie_mispred_ratio() > CHONK_SPMOE_MISPRED_LIMIT);
    assert(sm.is_throttled());
    assert(sm.total_throttle_events == 1);
    // During probe_interval cooldown, open_epoch refuses speculative work.
    for (int cd = 0; cd < chonk_spmoe_staging_sm::probe_interval; ++cd) {
        assert(!sm.open_epoch(0));
    }
    // After cooldown expires, re-probing succeeds with a fresh window.
    assert(sm.open_epoch(0));
    assert(!sm.is_throttled());
    sm.close_epoch(0, 0, 0, false);

    // Two consecutive no-gain rounds (issued > 0, useful == 0) trigger throttle immediately.
    for (int r = 0; r < 2; ++r) {
        assert(sm.open_epoch(0));
        const int s = sm.enqueue(0, 1, make_key(0, 0, 1), make_key(0, 1, 1), up, dn);
        assert(s >= 0 && sm.mark_issued(s));
        sm.poll_event(s, true);
        chonk_spmoe_dev_table tbl = {};
        assert(sm.seal_epoch(0, tbl) == 1);
        sm.close_epoch(0, 0, /*demand=*/100, false);
    }
    assert(sm.is_throttled());

    // Stale key / ID mismatch trips permanent kill switch.
    sm.close_epoch(0, 0, 0, /*stale_or_mismatch=*/true);
    assert(sm.is_killed());
    assert(!sm.open_epoch(0));
}

static int run(int, char **) {
    test_transition_and_draft_predictor();
    test_event_sync_state_machine_and_table_match();
    test_depth_cap_overflow_and_partial_accept();
    test_auto_throttle_5pct_and_kill_switch();
    std::printf("test-chonk-spmoe-prefetch: ALL PASS\n");
    return 0;
}

} // namespace suite_spmoe_prefetch

// ---- gf-cache ----

#ifdef LLAMA_TEST_MOE_INPUTS
std::function<bool(llm_graph_result &, ggml_tensor *, ggml_tensor *)> llama_test_make_moe_inputs(ggml_backend_t backend);
int llama_test_moe_borrow(ggml_backend_t backend);
#endif

namespace suite_gf_cache {

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static void env(const char * key, const char * value) {
#ifdef _WIN32
    CHECK(_putenv_s(key, value) == 0);
#else
    CHECK(setenv(key, value, 1) == 0);
#endif
}

static void weights(ggml_tensor * tensor, void *) {
    std::vector<float> data(ggml_nelements(tensor));
    CHECK(data.size()*sizeof(float) == ggml_nbytes(tensor));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = (int((i*17 + i/11) % 37) - 18)*0.01f;
    }
    ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
}

static llama_model_ptr tiny_model() {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "llama");
    gguf_set_val_u32(meta.get(), "llama.vocab_size", 128);
    gguf_set_val_u32(meta.get(), "llama.context_length", 512);
    gguf_set_val_u32(meta.get(), "llama.embedding_length", 64);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length", 128);
    gguf_set_val_u32(meta.get(), "llama.block_count", 2);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count", 2);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv", 2);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr };
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    return llama_model_ptr(llama_model_init_from_user(meta.get(), weights, nullptr, mp));
}

// One GDP layer and one indexed-attention layer, both with routed experts.
static llama_model_ptr tiny_chonk() {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "nemochonk");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
    gguf_set_val_u32(meta.get(), "nemochonk.vocab_size", 128);
    gguf_set_val_u32(meta.get(), "nemochonk.context_length", 512);
    gguf_set_val_u32(meta.get(), "nemochonk.embedding_length", 64);
    gguf_set_val_u32(meta.get(), "nemochonk.feed_forward_length", 0);
    gguf_set_val_u32(meta.get(), "nemochonk.block_count", 2);
    gguf_set_val_u32(meta.get(), "nemochonk.attention.head_count", 2);
    const uint32_t heads[] = { 0, 1 };
    gguf_set_arr_data(meta.get(), "nemochonk.attention.head_count_kv", GGUF_TYPE_UINT32, heads, 2);
    gguf_set_val_f32(meta.get(), "nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(meta.get(), "nemochonk.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32(meta.get(), "nemochonk.attention.indexer.head_count", 2);
    gguf_set_val_u32(meta.get(), "nemochonk.attention.indexer.key_length", 32);
    gguf_set_val_u32(meta.get(), "nemochonk.attention.indexer.top_k", 16);
    gguf_set_val_u32(meta.get(), "nemochonk.ssm.conv_kernel", 4);
    gguf_set_val_u32(meta.get(), "nemochonk.ssm.inner_size", 64);
    gguf_set_val_u32(meta.get(), "nemochonk.ssm.state_size", 128);
    gguf_set_val_u32(meta.get(), "nemochonk.ssm.time_step_rank", 1);
    gguf_set_val_u32(meta.get(), "nemochonk.ssm.group_count", 1);
    gguf_set_val_u32(meta.get(), "nemochonk.hyper_connection.count", 3);
    gguf_set_val_u32(meta.get(), "nemochonk.moe_latent_size", 64);
    gguf_set_val_u32(meta.get(), "nemochonk.expert_count", 4);
    gguf_set_val_u32(meta.get(), "nemochonk.expert_used_count", 2);
    gguf_set_val_u32(meta.get(), "nemochonk.expert_shared_count", 1);
    gguf_set_val_u32(meta.get(), "nemochonk.expert_feed_forward_length", 64);
    gguf_set_val_f32(meta.get(), "nemochonk.expert_weights_scale", 1.0f);
    gguf_set_val_bool(meta.get(), "nemochonk.expert_weights_norm", true);
    gguf_set_val_u32(meta.get(), "nemochonk.expert_gating_func", 2);
    gguf_set_val_str(meta.get(), "nemochonk.router_bias_space", "score");
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr };
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    return llama_model_ptr(llama_model_init_from_user(meta.get(), weights, nullptr, mp));
}

static llama_context_ptr context(llama_model * model, bool enabled, uint32_t n_seq = 1, uint32_t n_outputs = 0) {
    env("CHONK_MULTI_SHAPE_GF_CACHE", enabled ? "1" : "0");
    auto p = llama_context_default_params();
    p.n_ctx = 512;
    p.n_batch = p.n_ubatch = 64;
    p.n_seq_max = n_seq;
    p.n_outputs_max = n_outputs;
    p.n_outputs_max_per_seq = 32;
    p.n_rs_seq = llama_model_is_hybrid(model) ? 32 : 0;
    p.n_threads = p.n_threads_batch = 1;
    p.offload_kqv = false;
    p.op_offload = false;
    return llama_context_ptr(llama_init_from_model(model, p));
}

static void decode(llama_context * ctx, int width) {
    std::vector<llama_token> tokens(width);
    for (int i = 0; i < width; ++i) {
        tokens[i] = 7 + i;
    }
    CHECK(llama_decode(ctx, llama_batch_get_one(tokens.data(), width)) == 0);
}

// Inspect the real backend split, since its uid is what CUDA sees.
static ggml_status (*compute)(ggml_backend_t, ggml_cgraph *);
static uint64_t split_uid;
static ggml_tensor * observed_copy;
static ggml_tensor * observed_idx;
static int previous_rollback;
static ggml_status observe(ggml_backend_t backend, ggml_cgraph * graph) {
    split_uid = graph->uid;
    // Scratch can be overwritten during compute. Inspect the live gather index.
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (node->op == GGML_OP_SET_ROWS && strcmp(node->src[1]->name, "logit_idxs") == 0) {
            observed_idx = node->src[1];
            CHECK(*(int32_t *) observed_idx->data == 73 && *(float *) node->src[0]->data == 10000.0f);
        }
        if (node->op != GGML_OP_GET_ROWS) {
            continue;
        }
        auto * copy = node->src[1];
        if (copy->view_src) {
            copy = copy->view_src;
        }
        if (strcmp(copy->name, "rs_s_copy") == 0) {
            CHECK(copy->ne[0] == 1 && *(int32_t *) copy->data == previous_rollback);
            observed_copy = copy;
        }
    }
    return compute(backend, graph);
}

static uint64_t epoch;
static size_t allocations;
static ggml_backend_buffer_t (*alloc_buffer)(ggml_backend_buffer_type_t, size_t);
static ggml_backend_buffer_t count_alloc(ggml_backend_buffer_type_t type, size_t size) {
    ++allocations;
    return alloc_buffer(type, size);
}

#ifdef LLAMA_TEST_MOE_INPUTS
// Streams behind the last layer of the trunk, the input of its head read.
struct trunk_streams {
    const ggml_tensor * weights;
    std::vector<float> data;
    static bool save(ggml_tensor * t, bool ask, void * user) {
        auto & self = *static_cast<trunk_streams *>(user);
        const bool head = t->op == GGML_OP_MUL_MAT && t->src[0] == self.weights;
        if (!ask && head) {
            CHECK(ggml_is_contiguous(t->src[1]));
            self.data.resize(ggml_nelements(t->src[1]));
            memcpy(self.data.data(), t->src[1]->data, ggml_nbytes(t->src[1]));
        }
        return !ask || head;
    }
};
#endif

} // namespace suite_gf_cache

using namespace suite_gf_cache;

// Global since llama_context names it as a friend.
struct chonk_gf_cache_test {
#ifdef LLAMA_TEST_MOE_INPUTS // these build graphs with internals that a shared library does not export
    // The head stage of a single sweep writes the rows that an ordinary decode gives the MTP drafter.
    static void sweep_head_rows(llama_model * model) {
        const int n = 10, n_embd = 64, n_stream = 3;
        trunk_streams trunk{ model->hc_head_read, {} };
        auto p = llama_context_default_params();
        p.n_ctx = 512;
        p.n_batch = p.n_ubatch = 64;
        p.n_threads = p.n_threads_batch = 1;
        p.offload_kqv = p.op_offload = false;
        p.cb_eval = trunk_streams::save;
        p.cb_eval_user_data = &trunk;
        llama_context_ptr ctx(llama_init_from_model(model, p));
        CHECK(ctx);
        llama_set_embeddings_nextn(ctx.get(), true, false);
        decode(ctx.get(), n);
        const float * expected = llama_get_embeddings_nextn(ctx.get());
        CHECK(expected && trunk.data.size() == size_t(n*n_embd*n_stream));
        const std::vector<float> ref(expected, expected + n*n_embd), saved = trunk.data;
        CHECK(std::isfinite(ref[0]) && memcmp(ref.data(), ref.data() + n_embd, n_embd*sizeof(float)) != 0);

        ggml_context_ptr mem(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
        auto * streams = ggml_new_tensor_2d(mem.get(), GGML_TYPE_F32, n_stream, n*n_embd);
        auto * rows    = ggml_new_tensor_2d(mem.get(), GGML_TYPE_F32, n_embd, n + 2);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(mem.get(), ctx->backend_cpu));
        CHECK(buf);
        auto full = ctx->memory->init_full();
        // window: first position in the streams. The second case has a window that does not start at position 0.
        for (int window : { 0, 6 }) {
            std::vector<float> got(ggml_nelements(rows), -7.0f);
            ggml_backend_tensor_set(rows, got.data(), 0, ggml_nbytes(rows));
            ggml_backend_tensor_set(streams, saved.data() + window*n_embd*n_stream, 0,
                    (n - window)*n_embd*n_stream*sizeof(float));
            const std::vector<std::pair<int, int>> tiles = window ? std::vector<std::pair<int, int>>{ { 6, 4 } }
                                                                  : std::vector<std::pair<int, int>>{ { 0, 6 }, { 6, 4 } };
            for (const auto & tile : tiles) {
                llama_batch_allocr balloc(1);
                auto ub = balloc.ubatch_reserve(tile.second, 1);
                for (int i = 0; i < tile.second; ++i) { ub.pos[i] = tile.first + i; }
                auto * res = ctx->gf_res_prev[0].get();
                ggml_backend_sched_reset(ctx->sched.get());
                res->reset();
                auto params = ctx->graph_params(res, ub, full.get(), LLM_GRAPH_TYPE_DEFAULT);
                params.n_outputs = 0;
                params.sweep_streams = streams;
                params.sweep_layer = model->hparams.n_layer();
                params.sweep_offset = tile.first - window;
                params.h_nextn_dev = rows;
                auto * gf = model->build_graph(params);
                CHECK(gf && !res->get_h_nextn() && ggml_backend_sched_alloc_graph(ctx->sched.get(), gf));
                CHECK(ggml_backend_sched_graph_compute(ctx->sched.get(), gf) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_tensor_get(rows, got.data(), 0, ggml_nbytes(rows));
            CHECK(memcmp(got.data() + window*n_embd, ref.data() + window*n_embd, (n - window)*n_embd*sizeof(float)) == 0);
            for (int i = 0; i < window*n_embd; ++i) { CHECK(got[i] == -7.0f); }
            for (int i = n*n_embd; i < (n + 2)*n_embd; ++i) { CHECK(got[i] == -7.0f); } // rows of the pending tokens
        }
        ggml_backend_sched_reset(ctx->sched.get());
        ctx->gf_res_prev[0]->reset();
        ctx->gf_res_prev_active = nullptr;
    }

    // A sweep drops every parked graph before it takes the scheduler. The next decodes match a fresh history.
    static void sweep_entry(llama_model * model) {
        auto off = context(model, false);
        auto on  = context(model, true);
        CHECK(off && on);
        auto run = [&](int width) {
            decode(off.get(), width);
            decode(on.get(), width);
            CHECK(memcmp(llama_get_logits(off.get()), llama_get_logits(on.get()), 128*sizeof(float)) == 0);
        };
        for (int width : { 1, 3, 4, 8 }) { run(width); }
        CHECK(!on->decode_slots.empty() && on->gf_res_prev_active);
        on->clear_decode_slots(llama_context::DECODE_CLEAR_LEASE);
        CHECK(on->decode_slots.empty() && !on->gf_res_prev_active);
        CHECK(on->decode_stats.clears[llama_context::DECODE_CLEAR_LEASE] == 1);
        ggml_backend_sched_reset(on->sched.get());
        for (auto & res : on->gf_res_prev) { res->reset(); }
        for (int width : { 8, 1, 4, 3, 8 }) { run(width); }
    }
#endif

    static void alternating(llama_model * model) {
        auto off = context(model, false);
        auto on  = context(model, true);
        CHECK(off && on);
        auto backend = on->backend_cpu;
        compute = backend->iface.graph_compute;
        backend->iface.graph_compute = observe;
        std::map<int, std::vector<uintptr_t>> saved;
        int hits = 0;
        const size_t reserved = ggml_backend_sched_get_buffer_size(on->sched.get(), backend);
        for (int width : { 1, 3, 4, 8, 25, 3, 1, 25, 8, 4 }) {
            decode(off.get(), width);
            auto type = ggml_backend_get_default_buffer_type(backend);
            alloc_buffer = type->iface.alloc_buffer;
            type->iface.alloc_buffer = count_alloc;
            decode(on.get(), width);
            type->iface.alloc_buffer = alloc_buffer;
            CHECK(allocations == 0);
            float * expected = llama_get_logits(off.get());
            float * actual = llama_get_logits(on.get());
            CHECK(expected && actual && std::isfinite(actual[0]));
            CHECK(memcmp(expected, actual, 128*sizeof(float)) == 0);
            CHECK(ggml_backend_sched_get_buffer_size(on->sched.get(), backend) == reserved);
            auto * res = on->gf_res_prev_active;
            CHECK(res && res->gf->uid && split_uid);
            std::vector<uintptr_t> identity = { uintptr_t(res), uintptr_t(on->sched.get()),
                    uintptr_t(res->gf->uid), uintptr_t(split_uid), uintptr_t(res->gf->nodes[0]) };
            for (int i = 0; i < res->gf->n_nodes; ++i) {
                identity.push_back(uintptr_t(res->gf->nodes[i]->data));
                identity.push_back(uintptr_t(res->gf->nodes[i]->buffer));
            }
            if (!saved.emplace(width, identity).second) {
                CHECK(saved.at(width) == identity);
                ++hits;
            }
        }
        CHECK(hits == 5 && llama_perf_context(on.get()).n_reused == hits);
        CHECK(llama_perf_context(off.get()).n_reused == 0);
        backend->iface.graph_compute = compute;
    }

    static void verify_rows(llama_model * model) {
        auto off = context(model, false);
        auto on  = context(model, true);
        CHECK(off && on);
        // Speculative verification requests logits for every row. Advance
        // through a KV padding boundary with the same four shapes.
        uint64_t first = 0;
        for (int round = 0; round < 8; ++round) {
            for (int width : { 3, 4, 8, 25 }) {
                std::vector<llama_token> tokens(width, 11 + round);
                std::vector<int8_t> logits(width, 1);
                auto batch = llama_batch_get_one(tokens.data(), width);
                batch.logits = logits.data();
                CHECK(llama_decode(off.get(), batch) == 0);
                CHECK(llama_decode(on.get(), batch) == 0);
                CHECK(memcmp(llama_get_logits(off.get()), llama_get_logits(on.get()),
                        width*128*sizeof(float)) == 0);
                if (width == 3) {
                    auto uid = on->gf_res_prev_active->gf->uid;
                    if (round == 0) {
                        first = uid;
                    }
                    CHECK((uid == first) == (round*40 + width <= 256));
                }
            }
        }
    }

    static void biased_verify(llama_model * model, bool replay = false) {
        llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        const llama_logit_bias bias = { 73, 10000.0f };
        llama_sampler_chain_add(chain.get(), llama_sampler_init_logit_bias(128, 1, &bias));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
        auto ctx = context(model, true);
        auto ref = context(model, false);
        CHECK(ctx && ref);
        // Seed the recurrent state so the zero-initialization graph is gone.
        decode(ctx.get(), 49);
        decode(ref.get(), 49);
        CHECK(llama_set_sampler(ctx.get(), 0, chain.get()));
        auto * state = static_cast<llama_sampler_chain *>(chain->ctx);
        CHECK(state->samplers.back().is_backend);
        state->draft_token_only = true;
        std::map<int, uint64_t> ids;
#ifdef LLAMA_TEST_MOE_INPUTS
        auto check_inputs = llama_test_make_moe_inputs(ctx->backend_cpu);
        ggml_context_ptr arena(ggml_init({ 1024*1024, nullptr, true }));
        ggml_backend_buffer_ptr storage(ggml_backend_alloc_buffer(ctx->backend_cpu, 4096));
#endif
        size_t capacity = 0;
        // Also replay the failing request's widths and rollbacks through
        // round 20. The final width is the reported round-21 repro.
        const std::vector<std::pair<int, int>> rounds = replay
                ? std::vector<std::pair<int, int>>{
                    {1,0}, {1,0}, {3,1}, {3,1}, {4,2}, {4,1}, {4,0}, {3,0}, {1,0},
                    {8,7}, {8,3}, {1,0}, {4,0}, {8,0}, {3,0}, {3,0}, {25,18},
                    {4,2}, {3,0}, {1,0}, {3,2}, {4,0} }
                : std::vector<std::pair<int, int>>{
                    {1,0}, {3,0}, {4,0}, {8,0}, {25,0}, {4,0}, {3,0}, {1,0}, {3,0}, {4,0} };
        int pos = 49;
        previous_rollback = 0;
        compute = ctx->backend_cpu->iface.graph_compute;
        ctx->backend_cpu->iface.graph_compute = observe;
        for (const auto & round : rounds) {
            const int width = round.first;
            std::vector<llama_token> tokens(width, 11);
            std::vector<int8_t> logits(width, 1);
            auto batch = llama_batch_get_one(tokens.data(), width);
            batch.logits = logits.data();
            CHECK(llama_decode(ref.get(), batch) == 0);
            observed_copy = observed_idx = nullptr;
            CHECK(llama_decode(ctx.get(), batch) == 0);
            llama_synchronize(ctx.get());
            auto * gf = ctx->gf_res_prev_active->gf;
            if (!capacity) {
                capacity = ggml_backend_buffer_get_size(ctx->buf_output.get());
            }
            CHECK(ggml_backend_buffer_get_size(ctx->buf_output.get()) == capacity);
            const auto inserted = ids.emplace(width, gf->uid);
            CHECK(inserted.first->second == gf->uid);
#ifdef LLAMA_TEST_MOE_INPUTS
            // Distinct graph metadata at the same borrowed addresses. Each hit
            // must rebind banks before the lookup input can upload its map.
            ggml_tensor * bank = nullptr;
            ggml_tensor * scale = nullptr;
            if (inserted.second) {
                bank = ggml_new_tensor_3d(arena.get(), GGML_TYPE_F32, 4, 2, 3);
                scale = ggml_new_tensor_1d(arena.get(), GGML_TYPE_F32, 3);
                auto * base = static_cast<char *>(ggml_backend_buffer_get_base(storage.get()));
                ggml_backend_tensor_alloc(storage.get(), bank, base);
                ggml_backend_tensor_alloc(storage.get(), scale, base + 256);
            }
            CHECK(check_inputs(*ctx->gf_res_prev_active, bank, scale));
#endif
            if (llama_model_is_hybrid(model)) {
                CHECK(observed_copy && observed_copy == ggml_graph_get_tensor(gf, "rs_s_copy"));
            }
            previous_rollback = round.second;
            auto * raw = ctx->gf_res_prev_active->get_logits();
            CHECK(raw && raw->ne[1] == width);
            CHECK(memcmp(raw->data, llama_get_logits(ref.get()), width*128*sizeof(float)) == 0);
            auto * idx = ggml_graph_get_tensor(gf, "logit_idxs");
            auto * val = ggml_graph_get_tensor(gf, "logit_bias");
            CHECK(idx && idx == observed_idx && val);
            for (int row = 0; row < width; ++row) {
                CHECK(llama_get_sampled_token_ith(ctx.get(), row) == bias.token);
            }
            // Other shapes may overwrite shared scratch. Use an in-range sentinel.
            *(int32_t *) idx->data = 7;
            *(float *) val->data = 0;
            pos += width - round.second;
            if (round.second) {
                CHECK(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos, -1));
                CHECK(llama_memory_seq_rm(llama_get_memory(ref.get()), 0, pos, -1));
            }
        }
        ctx->backend_cpu->iface.graph_compute = compute;
    }

    // Merged waves of several sequences: the output buffer covers every width from the start.
    static void merged_waves(llama_model * model) {
        const int n_seq = 4;
        for (uint32_t n_outputs : { 0, 40 }) { // 0: n_batch
            auto off = context(model, false, n_seq, n_outputs);
            auto on  = context(model, true,  n_seq, n_outputs);
            CHECK(off && on);
            const size_t row  = 128*sizeof(float);
            const size_t rows = n_outputs ? n_outputs : 64;
            const size_t base = ggml_backend_buffer_get_size(off->buf_output.get());
            CHECK(base < 8*row); // one output per sequence, unchanged without the graph cache
            ggml_backend_buffer_t buffer = nullptr;
            llama_batch batch = llama_batch_init(64, 0, 1);
            int pos = 0;
            for (int width : { 1, 2, 3, 8, 10, 16, 2, 1, 16 }) {
                if (size_t(n_seq*width) > rows) {
                    continue;
                }
                batch.n_tokens = 0;
                for (int seq = 0; seq < n_seq; ++seq) {
                    for (int i = 0; i < width; ++i) {
                        const int j = batch.n_tokens++;
                        batch.token[j] = 7 + (5*seq + i) % 100;
                        batch.pos[j] = pos + i;
                        batch.n_seq_id[j] = 1;
                        batch.seq_id[j][0] = seq;
                        batch.logits[j] = 1;
                    }
                }
                pos += width;
                CHECK(llama_decode(off.get(), batch) == 0);
                CHECK(llama_decode(on.get(), batch) == 0);
                for (int j = 0; j < batch.n_tokens; ++j) {
                    CHECK(memcmp(llama_get_logits_ith(off.get(), j), llama_get_logits_ith(on.get(), j), row) == 0);
                }
                if (!buffer) {
                    buffer = on->buf_output.get();
                    CHECK(ggml_backend_buffer_get_size(buffer) >= rows*row);
                    CHECK(ggml_backend_buffer_get_size(buffer) <  (rows + 1)*row);
                }
                CHECK(on->buf_output.get() == buffer);
            }
            CHECK(ggml_backend_buffer_get_size(off->buf_output.get()) > base);
            llama_batch_free(batch);
        }
        // a single sequence without a backend sampler keeps its small buffer
        auto single = context(model, true);
        decode(single.get(), 1);
        CHECK(ggml_backend_buffer_get_size(single->buf_output.get()) < 2*128*sizeof(float));
    }

    // A parked graph without sampling inputs must not save those that the chain has from another graph.
    static void parked_without_sampling(llama_model * model) {
        llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        const llama_logit_bias bias = { 73, 10000.0f };
        llama_sampler_chain_add(chain.get(), llama_sampler_init_logit_bias(128, 1, &bias));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
        auto ctx = context(model, true);
        CHECK(ctx && llama_set_sampler(ctx.get(), 0, chain.get()));
        decode(ctx.get(), 1);
        decode(ctx.get(), 3);
        CHECK(ctx->decode_slots.size() == 1 && ctx->decode_slots.back().sampler_inputs.size() == 2);
        llama_synchronize(ctx.get());
        auto & inputs = ctx->gf_res_prev[1]->inputs;
        const size_t n = inputs.size();
        inputs.erase(std::remove_if(inputs.begin(), inputs.end(), [](const llm_graph_input_ptr & input) {
            return dynamic_cast<llm_graph_input_sampling *>(input.get()) != nullptr;
        }), inputs.end());
        CHECK(inputs.size() == n - 1);
        decode(ctx.get(), 4);
        CHECK(ctx->decode_slots.size() == 2 && ctx->decode_slots.back().sampler_inputs.empty());
        CHECK(ctx->decode_slots.front().sampler_inputs.size() == 2);
        decode(ctx.get(), 1);
        CHECK(llama_get_sampled_token_ith(ctx.get(), -1) == bias.token);
    }

    static ggml_status fail(ggml_backend_t, ggml_cgraph *) { return GGML_STATUS_FAILED; }
    static ggml_status stop(ggml_backend_t, ggml_cgraph *) { return GGML_STATUS_ABORTED; }

    static void counters(llama_model * model) {
        auto ctx = context(model, true);
        CHECK(ctx);
        const auto & stats = ctx->decode_stats;
        std::array<uint64_t, llama_context::DECODE_CLEAR_COUNT> clears = {};
        auto counted = [&](uint64_t hits, uint64_t misses, uint64_t evicts) {
            return stats.hits == hits && stats.misses == misses && stats.evicts == evicts && stats.clears == clears;
        };
        CHECK(counted(0, 0, 0));
        decode(ctx.get(), 1);
        CHECK(counted(0, 1, 0));
        decode(ctx.get(), 1); // active
        decode(ctx.get(), 3);
        decode(ctx.get(), 1); // parked
        CHECK(counted(2, 2, 0));
        for (int width : { 2, 4, 5, 6, 7, 8 }) {
            decode(ctx.get(), width);
        }
        CHECK(counted(2, 8, 0));
        decode(ctx.get(), 9);
        CHECK(counted(2, 9, 1));

        epoch = ctx->decode_generation + 1;
        ctx->decode_epoch = []() { return epoch; };
        decode(ctx.get(), 1);
        clears[llama_context::DECODE_CLEAR_EPOCH]++;
        CHECK(counted(2, 10, 1));

        ctx->check_decode_generation(true, epoch);
        clears[llama_context::DECODE_CLEAR_LEASE]++;
        CHECK(counted(2, 10, 1));
        ctx->check_decode_generation(true, epoch); // nothing left to clear
        CHECK(counted(2, 10, 1));

        decode(ctx.get(), 1);
        llama_synchronize(ctx.get());
        CHECK(llama_graph_reserve(ctx.get(), 32, 1, 1));
        clears[llama_context::DECODE_CLEAR_RESERVE]++;
        CHECK(counted(2, 11, 1));

        decode(ctx.get(), 1);
        llama_adapter_lora adapter(model);
        auto * ptr = &adapter;
        float scale = 1.0f;
        CHECK(llama_set_adapters_lora(ctx.get(), &ptr, 1, &scale) == 0);
        clears[llama_context::DECODE_CLEAR_LORA]++;
        CHECK(counted(2, 12, 1));
        CHECK(llama_set_adapters_lora(ctx.get(), nullptr, 0, nullptr) == 0);
        CHECK(counted(2, 12, 1));

        // no outputs, as in a prefill chunk
        decode(ctx.get(), 1);
        std::vector<llama_token> tokens = { 7, 8 };
        std::vector<int8_t> logits = { 0, 0 };
        auto batch = llama_batch_get_one(tokens.data(), 2);
        batch.logits = logits.data();
        CHECK(llama_decode(ctx.get(), batch) == 0);
        clears[llama_context::DECODE_CLEAR_INELIGIBLE]++;
        CHECK(counted(2, 13, 1));

        // a failed and an aborted compute, the next decode starts over
        auto * backend = ctx->backend_cpu;
        auto * real = backend->iface.graph_compute;
        uint64_t misses = 13;
        for (auto * broken : { fail, stop }) {
            decode(ctx.get(), 1);
            backend->iface.graph_compute = broken;
            const int ret = llama_decode(ctx.get(), llama_batch_get_one(tokens.data(), 1));
            backend->iface.graph_compute = real;
            CHECK(broken == stop ? ret == 2 : ret < -1);
            CHECK(!ctx->gf_res_prev_active && ctx->decode_slots.empty());
            clears[llama_context::DECODE_CLEAR_FAILED]++;
        }
        misses += 2;
        CHECK(counted(4, misses, 1)); // the broken decodes reused the graph
    }

    static void unsupported_sampler(llama_model * model) {
        llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(42));
        auto ctx = context(model, true);
        CHECK(ctx && llama_set_sampler(ctx.get(), 0, chain.get()));
        CHECK(static_cast<llama_sampler_chain *>(chain->ctx)->samplers.front().is_backend);
        for (int width : { 1, 3, 1 }) {
            decode(ctx.get(), width);
            CHECK(ctx->decode_slots.empty());
        }
        CHECK(ctx->decode_stats.clears[llama_context::DECODE_CLEAR_SAMPLER] == 2 && ctx->decode_stats.hits == 0);
    }

    static void invalidation(llama_model * model) {
        auto ctx = context(model, true);
        CHECK(ctx);
        auto run = [&](int width) {
            decode(ctx.get(), width); // deliberately no logits read or sync between calls
            CHECK(ctx->gf_res_prev_active);
            return ctx->gf_res_prev_active->gf->uid;
        };
        auto first = run(1);
        auto second = run(2);
        for (int width = 3; width <= 8; ++width) {
            run(width);
        }
        CHECK(ctx->decode_slots.size() == 7);
        CHECK(run(1) == first); // promote 1 so that 2, not 1, is evicted
        run(9);
        CHECK(ctx->decode_slots.size() == 7);
        CHECK(run(1) == first && run(2) != second);

        // Simulate the CUDA epoch reader, keeping the real CPU schedules.
        ctx->decode_epoch = []() { return epoch; };
        ++epoch;
        CHECK(run(1) != first && ctx->decode_slots.empty());
        first = run(1);
        run(3);
        // Exercise the same lease barrier as begin_prefill, without a GPU MoE model.
        ctx->check_decode_generation(true, epoch);
        CHECK(!ctx->gf_res_prev_active && ctx->decode_slots.empty());
        CHECK(run(1) != first);
        run(3);
        llama_synchronize(ctx.get());
        CHECK(llama_graph_reserve(ctx.get(), 32, 1, 1));
        CHECK(!ctx->gf_res_prev_active && ctx->decode_slots.empty());

        first = run(1);
        run(3);
        llama_synchronize(ctx.get());
        // Grow the shared pool through another allocator, like a draft context.
        ggml_backend_sched_ptr sibling(ggml_backend_sched_new_child(ctx->sched.get(),
                ctx->backend_ptrs.data(), ctx->backend_buft.data(), ctx->backend_ptrs.size(), 64, false, false));
        ggml_context_ptr arena(ggml_init({ 1024*1024, nullptr, true }));
        auto * graph = ggml_new_graph_custom(arena.get(), 64, false);
        auto * input = ggml_new_tensor_1d(arena.get(), GGML_TYPE_F32, 1024*1024);
        ggml_set_input(input);
        ggml_build_forward_expand(graph, ggml_sqr(arena.get(), input));
        CHECK(ggml_backend_sched_reserve(sibling.get(), graph));
        CHECK(!ggml_backend_sched_can_reuse(ctx->sched.get()));
        const auto reallocs = ctx->decode_stats.clears[llama_context::DECODE_CLEAR_REALLOC];
        CHECK(run(1) != first && ctx->decode_slots.empty());
        CHECK(ctx->decode_stats.clears[llama_context::DECODE_CLEAR_REALLOC] == reallocs + 1);

        run(3);
        llama_synchronize(ctx.get());
        llama_adapter_lora adapter(model);
        auto * ptr = &adapter;
        float scale = 1.0f;
        CHECK(llama_set_adapters_lora(ctx.get(), &ptr, 1, &scale) == 0);
        CHECK(!ctx->gf_res_prev_active && ctx->decode_slots.empty());
        run(1);
        run(3);
        CHECK(llama_set_adapters_lora(ctx.get(), nullptr, 0, nullptr) == 0);
        CHECK(!ctx->gf_res_prev_active && ctx->decode_slots.empty());

        env("LLAMA_GRAPH_REUSE_DISABLE", "1");
        auto disabled = context(model, true);
        CHECK(disabled && !disabled->multi_shape);
        for (int width : { 1, 3, 1, 1 }) {
            decode(disabled.get(), width);
        }
        CHECK(disabled->decode_slots.empty() && llama_perf_context(disabled.get()).n_reused == 0);
    }
};

namespace suite_gf_cache {

static int run(int, char **) {
    env("LLAMA_GRAPH_REUSE_DISABLE", "0");
    llama_backend_init();
    auto model = tiny_model();
    CHECK(model);
    chonk_gf_cache_test::alternating(model.get());
    chonk_gf_cache_test::verify_rows(model.get());
    chonk_gf_cache_test::merged_waves(model.get());
    chonk_gf_cache_test::parked_without_sampling(model.get());
    chonk_gf_cache_test::counters(model.get());
#ifdef LLAMA_TEST_MOE_INPUTS
    chonk_gf_cache_test::sweep_entry(model.get());
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    const int moe_line = llama_test_moe_borrow(cpu.get());
    if (moe_line) {
        fprintf(stderr, "failed at llama-moe-cache.cpp:%d\n", moe_line);
        return 1;
    }
#endif
    chonk_gf_cache_test::biased_verify(model.get());
    env("LLAMA_NEMOCHONK_GDP3", "compact");
    auto chonk = tiny_chonk();
    CHECK(chonk);
    chonk_gf_cache_test::biased_verify(chonk.get());
    chonk_gf_cache_test::biased_verify(chonk.get(), true);
#ifdef LLAMA_TEST_MOE_INPUTS
    chonk_gf_cache_test::sweep_head_rows(chonk.get());
#endif
    chonk.reset();
    chonk_gf_cache_test::unsupported_sampler(model.get());
    chonk_gf_cache_test::invalidation(model.get());
    model.reset();
    llama_backend_free();
    puts("test-chonk-gf-cache OK");
    return 0;
}

} // namespace suite_gf_cache

#undef CHECK

#endif // CHONK_TEST_INTERNALS

int main(int argc, char ** argv) {
    const chonk_test::suite suites[] = {
#ifdef CHONK_TEST_INTERNALS // gf-cache is first since other suites change the environment
        { "gf-cache", suite_gf_cache::run },
#endif
        { "ca2", suite_ca2::run },
        { "cold-tail", suite_cold_tail::run },
        { "dmtp", suite_dmtp::run },
        { "dmtp5-suffix", suite_dmtp5_suffix::run },
        { "multiuser", suite_multiuser::run },
#ifdef CHONK_TEST_INTERNALS
        { "spmoe-prefetch", suite_spmoe_prefetch::run },
#endif
        { "v21", suite_v21::run },
        { "wide-step", suite_wide_step::run },
    };
    return chonk_test::run_suites("test-chonk-core", suites, argc, argv);
}
