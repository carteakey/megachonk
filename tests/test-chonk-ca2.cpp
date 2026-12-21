// Standalone C++17 host check. No CUDA runtime or device required.
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <limits>
#include "../ggml/include/ggml.h"
#define GGML_COMMON_DECL_CPP
#include "../ggml/src/ggml-common.h"
#include "../ggml/src/ggml-cuda/chonk_sm120a_mxfp4_moe.cuh"
#include "../ggml/src/ggml-cuda/chonk-mxfp4-dot.cuh"
#include "../ggml/src/ggml-cuda/internal-async-validate.h"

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

int main() {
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
}
