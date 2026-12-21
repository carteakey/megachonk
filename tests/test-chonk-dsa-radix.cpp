// Standalone C++17 simulation of one CTA. No CUDA runtime required.
#include "../ggml/src/ggml-cuda/chonk-dsa-radix.h"

#include <algorithm>
#include <array>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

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

int main() {
    std::mt19937 rng(123);
    int cases = 0;
    for (int n : {4096, 4097, 8192, 16384, 32767, 32768, 65536}) {
        std::vector<uint32_t> bits(n);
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
}
