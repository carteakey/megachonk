#pragma once

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define CRANS_HD __device__
#else
#include <vector>
#define CRANS_HD
#endif

namespace chonk_crans32 {
constexpr int format = 5;
constexpr int lanes = 32, rounds = 16, blocks = lanes*rounds, bytes = blocks*17;
constexpr uint32_t scale = 1024, lower = 65536;
constexpr int tables = 5, warps = 2, max_ctas = 32;

struct alignas(16) model {
    uint16_t cdf[tables][17];
    int16_t base;
    uint32_t reserved;
};
static_assert(sizeof(model) == 176, "CRANS32 model layout");

CRANS_HD inline int context(int e, int base) {
    return 1 + (e < base ? 0 : e > base+3 ? 3 : e-base);
}

// Expand one CDF interval into (frequency, symbol, start).
CRANS_HD inline void expand(const model & m, uint32_t * lut, int interval) {
    int c = interval/16, s = interval%16;
    uint32_t a = m.cdf[c][s], b = m.cdf[c][s+1];
    for (uint32_t i = a; i < b; ++i) {
        lut[c*scale+i] = ((b-a) << 14) | (uint32_t(s) << 10) | a;
    }
}

CRANS_HD inline int pop(uint32_t & x, const uint16_t *& p, const uint32_t * lut) {
    uint32_t code = x & (scale-1), v = lut[code];
    x = (x >> 10)*(v >> 14) + code - (v & (scale-1));
    if (x < lower) {
        x = (x << 16) | *p++;
    }
    return int((v >> 10) & 15);
}

// Each lane has its own word stream. The warp stages the entire tile before decoding.
template<class Output>
CRANS_HD inline uint32_t decode_lane(const uint16_t * tile, int lane, const uint32_t * lut, int base,
                                     Output output) {
    const uint16_t * p = tile + tile[lane];
    uint32_t x = p[0] | (uint32_t(p[1]) << 16);
    p += 2;
    for (int r = 0; r < rounds; ++r) {
        int s = pop(x, p, lut);
        int e = s == 15 ? int(*p++) : base+s;
        auto * b = output.row(r, lane);
        b[0] = uint8_t(e);
        const auto * tab = lut + context(e, base)*scale;
        for (int j = 1; j <= 16; ++j) {
            int lo = pop(x, p, tab);
            b[j] = uint8_t(lo | (pop(x, p, tab) << 4));
        }
        output.flush(r, lane);
    }
    return x;
}

#ifndef __CUDACC__
inline bool enabled(const char * value) {
    return value && std::strcmp(value, "1") == 0;
}

inline bool eligible(size_t row, int64_t count) {
    return row && row%bytes == 0 && count > 0 && uint64_t(count) <= (uint64_t(1)<<31)/row;
}

inline model train(const uint8_t * src, size_t n) {
    model m = {};
    uint64_t sum = 0, hist[tables][16] = {};
    for (size_t i = 0; i < n; i += 17) {
        sum += src[i];
    }
    m.base = int16_t(int(sum/(n/17)) - 1);
    for (size_t i = 0; i < n; i += 17) {
        int s = src[i] - m.base;
        ++hist[0][s >= 0 && s < 15 ? s : 15];
        auto & h = hist[context(src[i], m.base)];
        for (int j = 1; j <= 16; ++j) {
            ++h[src[i+j] & 15];
            ++h[src[i+j] >> 4];
        }
    }
    for (int c = 0; c < tables; ++c) {
        uint64_t total = 0, seen = 0;
        for (auto v : hist[c]) {
            total += v;
        }
        for (int s = 0; s < 16; ++s) {
            seen += hist[c][s];
            m.cdf[c][s+1] = total ? uint16_t(s+1+(scale-16)*seen/total) : uint16_t(64*(s+1));
        }
    }
    return m;
}

inline void push(uint32_t & x, uint16_t *& p, const uint16_t * cdf, int s) {
    uint32_t f = cdf[s+1]-cdf[s];
    // L = 2^16, M = 2^10. At most one 16-bit renormalization per symbol.
    if (x >= (f << 22)) {
        *--p = uint16_t(x);
        x >>= 16;
    }
    x = (x/f)*scale + x%f + cdf[s];
}

inline void pack_tile(const model & m, const uint8_t * src, std::vector<uint8_t> & out) {
    const size_t start = out.size();
    out.resize(start + lanes*2);
    for (int l = 0; l < lanes; ++l) {
        uint16_t offset = uint16_t((out.size()-start)/2);
        std::memcpy(out.data()+start+2*l, &offset, 2);
        uint16_t words[rounds*34+2];
        auto * p = words + rounds*34+2;
        uint32_t x = lower;
        for (int r = rounds-1; r >= 0; --r) {
            const auto * b = src + 17*(r*lanes+l);
            const auto * f = m.cdf[context(b[0], m.base)];
            for (int j = 16; j >= 1; --j) {
                push(x, p, f, b[j] >> 4);
                push(x, p, f, b[j] & 15);
            }
            int s = b[0]-m.base;
            if (s < 0 || s >= 15) {
                s = 15;
                *--p = b[0];
            }
            push(x, p, m.cdf[0], s);
        }
        *--p = uint16_t(x >> 16);
        *--p = uint16_t(x);
        auto * first = reinterpret_cast<const uint8_t *>(p);
        out.insert(out.end(), first, first + (sizeof(words) - 2*(p-words)));
    }
    out.resize((out.size()+15) & ~size_t(15));
    if (out.size()-start >= bytes) {
        out.resize(start);
        out.insert(out.end(), src, src+bytes);
    }
}

// Relative byte offsets, including a sentinel. A full-length tile is verbatim.
inline std::vector<uint8_t> encode(const uint8_t * src, size_t n) {
    if (!src || !eligible(n, 1)) {
        return {};
    }
    model m = train(src, n);
    size_t count = n/bytes;
    std::vector<uint8_t> out((sizeof(m)+4*(count+1)+15) & ~size_t(15));
    out.reserve(n+out.size()+65536);
    std::memcpy(out.data(), &m, sizeof(m));
    for (size_t i = 0; i <= count; ++i) {
        uint32_t off = uint32_t(out.size());
        std::memcpy(out.data()+sizeof(m)+4*i, &off, 4);
        if (i != count) {
            pack_tile(m, src+bytes*i, out);
        }
    }
    return out;
}
#endif
} // namespace chonk_crans32
#undef CRANS_HD
