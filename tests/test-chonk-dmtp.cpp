// Standalone: c++ -std=c++17 tests/test-chonk-dmtp.cpp && ./a.out
#include "../src/chonk-dmtp.h"
#include "../common/chonk_suffix_hybrid.h"
#include <cstdlib>
#include <cstdio>
#include <limits>

int main() {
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
}
