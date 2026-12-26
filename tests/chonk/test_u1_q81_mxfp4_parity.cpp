// g++ -std=c++17 -O3 -mavx2 -mf16c -mfma -fno-fast-math -pthread tests/chonk/test_u1_q81_mxfp4_parity.cpp src/chonk/chonk-a03-avx512.cpp
#include "../../src/chonk/chonk-runtime.h"
#include "../../ggml/src/ggml-cuda/chonk/chonk-moe-cuda.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

struct q81 {
    _Float16 d, s;
    int8_t q[32];
};
static_assert(sizeof(q81) == 36);

static q81 quantize(const float * x) {
    float a = 0;
    for (int i = 0; i < 32; ++i) {
        a = std::max(a, std::fabs(x[i]));
    }
    const float d = a / 127.f;
    q81 b{};
    int sum = 0;
    for (int i = 0; i < 32; ++i) {
        b.q[i] = d == 0 ? 0 : (int8_t) std::clamp(std::lround(x[i] / d), -128L, 127L);
        sum += b.q[i];
    }
    b.d = (_Float16) d;
    b.s = (_Float16) (d * sum);
    return b;
}

// Scalar replay of the two dp4a groups per lane and shfl_xor reductions.
static float reference(const uint8_t * w, const q81 * b, int blocks) {
    constexpr int lut[] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    float sum[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
        for (int k = lane / 2; k < blocks; k += 16) {
            int dot = 0;
            for (int j = 0; j < 8; ++j) {
                const int i = 8*(lane % 2) + j;
                const int m = w[17*k + 1 + i];
                dot += lut[m & 15]*b[k].q[i] + lut[m >> 4]*b[k].q[16+i];
            }
            const float d = std::ldexp(1.f, int(w[17*k]) - 128) * float(b[k].d);
            sum[lane] = std::fma(d, float(dot), sum[lane]);
        }
    }
    for (int mask = 16; mask; mask /= 2) {
        float prev[32];
        std::memcpy(prev, sum, sizeof(sum));
        for (int i = 0; i < 32; ++i) {
            sum[i] += prev[i ^ mask];
        }
    }
    return sum[0];
}

static void arithmetic() {
    std::mt19937 rng(191);
    int blocks = 0;
    for (int trial = 0; trial < 4096; ++trial) {
        const int n = trial < 2048 ? 1 : trial % 2 ? 24 : 128;
        std::vector<float> x(32*n);
        std::vector<uint8_t> w(17*n);
        std::vector<q81> ref(n), got(n);
        for (auto & v : x) {
            v = (int(rng() % 2000001) - 1000000) / 65536.f;
        }
        for (auto & v : w) { v = uint8_t(rng()); }
        for (int k = 0; k < n; ++k) { w[17*k] = 115 + rng() % 24; }
        if (trial == 0) { std::fill(x.begin(), x.end(), 0.f); }
        if (trial == 1) { std::fill(x.begin(), x.end(), std::numeric_limits<float>::denorm_min()); }
        if (trial == 2) { std::fill(x.begin(), x.end(), 0x1p-127f); }
        if (trial == 3) { std::fill(x.begin(), x.end(), 0x1p-16f); }
        if (trial == 4) {
            x[0] = 127.f;
            for (int j = 1; j < 32; ++j) {
                float tie = j % 2 ? -0.5f : 2.5f;
                x[j] = j % 3 ? std::nextafter(tie, j % 3 == 1 ? 100.f : -100.f) : tie;
            }
        }
        if (trial == 5 || trial == 6) { w[0] = trial - 5; }
        for (int k = 0; k < n; ++k) { ref[k] = quantize(x.data() + 32*k); }
        chonk_q8_1_quantize_row(x.data(), got.data(), n*32);
        CHECK(!std::memcmp(ref.data(), got.data(), n*sizeof(q81)));
        const float a = reference(w.data(), ref.data(), n);
        const float b = chonk_mxfp4_q8_1_dot(w.data(), got.data(), n*32);
        CHECK(!std::memcmp(&a, &b, sizeof(a)));
        blocks += n;
    }
    std::printf("blocks=%d rows=4096 bit_mismatches=0\n", blocks);
}

static void promotions() {
    // Producers own disjoint route indices as in cache_assign. Join models the CTA barrier.
    int32_t map[] = {-1, 2, -1, -1};
    float crf[] = {1.f, 3.f, .99f, 1.25f};
    std::vector<int32_t> ids(65536, -9);
    chonk_cold_promotions queue{ids.data(), map, crf, 1.f};
    std::vector<std::thread> workers;
    for (int t = 0; t < 8; ++t) {
        workers.emplace_back([&,t] {
            for (int i = t; i < (int) ids.size(); i += 8) { queue.enqueue(i, i%5 - 1); }
        });
    }
    for (auto & t : workers) { t.join(); }
    for (int i = 0; i < (int) ids.size(); ++i) {
        const int e = i%5 - 1;
        CHECK(ids[i] == (e == 3 ? e : -1));
    }

    CHECK(!queue.admit(511, .1f, 1.2f) && !queue.admit(512, 1.3f, 1.2f) && queue.admit(512, .1f, 1.2f));
}

// Synthetic full LRU. Commit the queued fill before the next lookup.
static int replay(int capacity, int count, int phase, float decay, bool promote) {
    std::mt19937 rng(53);
    std::vector<double> weights(count);
    for (int i = 0; i < count; ++i) { weights[i] = 1.0 / (i+1); }
    std::discrete_distribution<int> zipf(weights.begin(), weights.end());
    std::vector<int32_t> slots(count, -1), resident(capacity), last(count);
    std::vector<float> freq(count);
    for (int i = 0; i < capacity; ++i) { slots[resident[i] = count-capacity+i] = i; }
    int hits = 0, pending = -1, v = 0;
    chonk_cold_promotions q{&pending, slots.data(), freq.data(), 1.f};
    for (int t = 1; t <= 100000; ++t) {
        if (pending >= 0) {
            slots[resident[v]] = -1;
            slots[resident[v] = pending] = v;
            pending = -1;
        }
        const int e = (zipf(rng) + (phase ? t/phase*73 : 0)) % count;
        freq[e] = std::fma(freq[e], std::pow(decay, float(t-last[e])), 1.f);
        last[e] = t;
        if (slots[e] >= 0) {
            ++hits;
            continue;
        }
        v = 0;
        for (int i = 1; i < capacity; ++i) {
            if (last[resident[i]] < last[resident[v]]) { v = i; }
        }
        const int victim = resident[v], age = t-last[victim];
        if (freq[e] > 1.25f) {
            pending = e;
        } else if (promote && q.admit(age, freq[victim]*std::pow(decay, float(age)), freq[e])) {
            q.enqueue(0, e);
        }
    }
    return hits;
}

int main() {
    CHECK(chonk_a03_avx512_available());
    arithmetic();
    promotions();
    const float decay = std::exp2(-1.f/128);
    const int base = replay(16, 128, 0, .90f, false), guarded = replay(16, 128, 0, .90f, true);
    const int steady = replay(128, 512, 0, decay, false), steady_on = replay(128, 512, 0, decay, true);
    const int moving = replay(128, 512, 512, decay, false), moving_on = replay(128, 512, 512, decay, true);
    std::printf("queue=65536/65536 hits/100000 small=%d->%d steady=%d->%d shifting=%d->%d\n",
                base, guarded, steady, steady_on, moving, moving_on);
    CHECK(guarded >= base && moving_on > moving);
}
