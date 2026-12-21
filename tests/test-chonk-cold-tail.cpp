#include "../ggml/include/chonk-cold-tail.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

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

int main() {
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
}
