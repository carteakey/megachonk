// Standalone C++17 tests of the split policy and scheduler route union.
#include "../src/chonk-superbatch.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <numeric>

int main() {
    using namespace chonk_pp;
    auto fits = [](uint32_t) { return true; };
    assert(reserve_width(4096, 32768, 32768, fits) == 32768);
    assert(reserve_width(2048, 32768, 32768, fits) == 16384);
    assert(reserve_width(4096, 8192, 32768, fits) == 8192);
    assert(reserve_width(4096, 8191, 32768, fits) == 0);
    assert(reserve_width(1024, 32768, 32768, fits) == 0);
    assert(reserve_width(4096, 32768, 65536, fits) == 16384);
    assert(reserve_width(4096, 32768, 32768, [](uint32_t n) { return n <= 16384; }) == 16384);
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
}
