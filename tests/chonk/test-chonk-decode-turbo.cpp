// CPU tests of the opt-in features CHONK_SWEEP_64K, CHONK_SUFFIX_PATTERNS and CHONK_ADAPTIVE_MTP_DP.
// No GPU, model or network.

#include "chonk/chonk-prefill.h"
#include "chonk-suffix-patterns.h"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace chonk_patterns;

static int n_checks = 0, n_failed = 0;

#define CHECK(x) do { ++n_checks; if (!(x)) { ++n_failed; fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

// Numbers become tokens of up to `group` digits, the first one with the space before it if `space` is set. Everything
// else is one token per character.
struct vocab {
    size_t group;
    bool   space;
    std::map<std::string, token> ids;
    std::vector<std::string>     texts;

    token id(const std::string & s) {
        const auto it = ids.find(s);
        if (it != ids.end()) { return it->second; }
        texts.push_back(s);
        return ids[s] = token(texts.size() - 1);
    }
    tokens encode(const std::string & s) {
        const auto digit = [&](size_t i) { return i < s.size() && s[i] >= '0' && s[i] <= '9'; };
        tokens out;
        for (size_t i = 0; i < s.size();) {
            const size_t from = i;
            if (space && s[i] == ' ' && digit(i + 1)) { ++i; }
            const size_t first = i;
            while (digit(i) && i - first < group) { ++i; }
            if (i == from) { ++i; }
            out.push_back(id(s.substr(from, i - from)));
        }
        return out;
    }
    std::string decode(const tokens & t) const {
        std::string s;
        for (token x : t) { s += texts.at(x); }
        return s;
    }
    proposer make() {
        return proposer([this](token t) { return texts.at(t); }, [this](const std::string & s) { return encode(s); });
    }
};

// The text that the numeric detector predicts after `text`.
static std::string numeric(vocab & v, const std::string & text, size_t cap = 31, bool cut = false) {
    const auto p = find_numeric(v.encode(text), cut, cap, [&](token t) -> const std::string & { return v.texts.at(t); },
            [&](const std::string & s) { return v.encode(s); });
    CHECK(p.ids.size() <= std::min(cap, MAX_DRAFT));
    CHECK((p.type == NUMERIC) == !p.ids.empty());
    return v.decode(p.ids);
}

static bool starts_with(const std::string & s, const std::string & with) { return s.compare(0, with.size(), with) == 0; }

static void test_sweep_plan() {
    using chonk_pp::layer_plan;
    using chonk_pp::mib;
    const uint64_t cap24 = 21886*mib, cap32 = 30078*mib; // budgets of the sweep on 24 GB and 32 GB cards

    // default: nothing above 32768 rows, and the flag does not change shorter prompts
    CHECK(!layer_plan::make(32769, 1024, cap32, 0, true, true).width);
    CHECK(!layer_plan::make(65536, 1024, cap32, 0, true, true).width);
    for (uint32_t n : {4095u, 4096u, 8196u, 16384u, 20000u, 32764u, 32767u, 32768u}) {
        for (uint64_t fixed : {uint64_t(0), cap24 - 5000*mib, cap24 - 2500*mib, cap24 - 1500*mib, cap24}) {
            for (int bits = 0; bits < 8; ++bits) {
                const auto a = layer_plan::make(n, 1024, cap24, fixed, bits & 1, bits & 2, bits & 4);
                const auto b = layer_plan::make(n, 1024, cap24, fixed, bits & 1, bits & 2, bits & 4, true);
                CHECK(a.rows == b.rows && a.width == b.width && a.tail == b.tail && a.extra_bytes() == b.extra_bytes());
                CHECK(!a.width || a.index_rows() == 32768);
            }
        }
    }

    // one window when the budget has room, on both cards
    for (uint64_t cap : {cap24, cap32}) {
        for (uint32_t t : {1024u, 2048u}) {
            for (uint32_t n : {49152u, 65536u}) {
                const auto full = layer_plan::make(n, t, cap, 0, true, true, true, true);
                CHECK(full.width == n && full.rows == n && !full.tail && full.index_rows() == n);
                const auto cut = layer_plan::make(n, t, cap, 0, true, true, false, true);
                CHECK(cut.width == n - 4 && cut.rows == n - 4 && cut.tail == 4);
            }
        }
    }
    CHECK(!layer_plan::make(65537, 1024, cap32, 0, true, true, true, true).width);

    // the budget is exact to the byte and falls back one candidate at a time
    for (uint64_t cap : {cap24, cap32}) {
        for (bool full : {true, false}) {
            const auto plan = [&](uint64_t fixed) { return layer_plan::make(65536, 1024, cap, fixed, true, true, full, true); };
            auto p = plan(0);
            for (uint32_t want : {full ? 49152u : 49148u, 32768u, 16384u, 8192u}) {
                const uint64_t fixed = cap - p.extra_bytes();
                CHECK(plan(fixed).width == p.width);
                p = plan(fixed + 1);
                CHECK(p.width == want);
                CHECK(p.width && fixed + 1 + p.extra_bytes() <= cap);
            }
            CHECK(!plan(cap - p.extra_bytes() + 1).width);
        }
    }

    // a 24 GB card with 18 GiB in use cannot hold the wide window that a 32 GB card holds
    CHECK(layer_plan::make(65536, 1024, cap32, 18432*mib, true, true, true, true).width == 65536);
    CHECK(layer_plan::make(65536, 1024, cap24, 18432*mib, true, true, true, true).width == 32768);

    // the last window never streams all experts for a few rows
    for (uint32_t n = 32769; n <= 65536; n += 61) {
        for (uint64_t room : {5000*mib, 3800*mib, 2700*mib, 1500*mib}) {
            const auto p = layer_plan::make(n, 1024, room, 0, true, true, false, true);
            CHECK(!p.width || (p.rows + p.tail == n && (p.rows % p.width == 0 || p.rows % p.width >= 128)));
        }
    }

    // bytes stay 64 bit: the first two are above INT32_MAX, the sum is above UINT32_MAX
    const auto p = layer_plan::make(65536, 1024, cap32, 0, true, true, true, true);
    CHECK(p.streams_bytes() == 2415919104ull);
    CHECK(p.scratch_bytes() >= 65536ull*10*768*4 + 256*mib && p.scratch_bytes() > INT32_MAX);
    CHECK(p.extra_bytes() == p.streams_bytes() + p.scratch_bytes() + 65536ull*788*4 + 65536ull*8 + 4096);
    CHECK(p.extra_bytes() > UINT32_MAX);
    // the reserve grows with the rows of ggml_cuda_sweep_grouped: 8 blocks of 144 bytes, 10 map entries, histogram, tiles
    const auto base = layer_plan::make(32768, 1024, cap32, 0, true, true, true, true);
    const uint64_t packing = p.scratch_bytes() - base.scratch_bytes() - 32768ull*10*768*4;
    CHECK(packing >= 32768ull*(8*144 + 10*4 + 10*512*4/256 + 4));

    // KV cells: the wide sweep reaches 65536, the default stays at its limit
    chonk_pp::sweep_cells cells;
    CHECK(cells.add(0, 0, true, 0, 0, 65536, 65536, false));
    CHECK(cells.fits(65536, true) && !cells.fits(65536));
    cells.size = 131072;
    CHECK(!cells.fits(65537, true));
    cells.rows = 32768;
    CHECK(cells.fits(32768) && !cells.fits(40000) && cells.fits(40000, true));
}

static void test_cycle() {
    const auto repeat = [](size_t period, size_t len) {
        tokens t{9001, 9002, 9003};
        for (size_t i = 0; i < len; ++i) { t.push_back(token(100 + i % period)); }
        return t;
    };
    for (size_t period : {1, 2, 7, 32, 64}) {
        for (size_t extra : {size_t(0), period/2}) {
            const size_t len = 2*period + extra;
            const auto p = find_cycle(repeat(period, len), 100);
            CHECK(p.type == CYCLE && p.period == period && p.match == len - period && p.ids.size() == MAX_DRAFT);
            bool right = true;
            for (size_t i = 0; i < p.ids.size(); ++i) { right &= p.ids[i] == token(100 + (len + i) % period); }
            CHECK(right);
        }
        // one token short of two repetitions
        CHECK(find_cycle(repeat(period, 2*period - 1), 31).ids.empty());
    }
    CHECK(find_cycle(repeat(65, 130), 31).ids.empty());
    CHECK(find_cycle(repeat(7, 21), 5).ids.size() == 5);
    CHECK(find_cycle(repeat(7, 21), 0).ids.empty());
    CHECK(find_cycle({}, 31).ids.empty() && find_cycle({1}, 31).ids.empty());
    // a doubled token at the end of a longer cycle
    CHECK(find_cycle({1, 5, 5, 1, 5, 5, 1, 5, 5}, 4).ids == (tokens{1, 5, 5, 1}));
}

static void test_numeric() {
    for (size_t group : {1, 3}) {
        for (bool space : {false, true}) {
            vocab v{group, space, {}, {}};
            CHECK(starts_with(numeric(v, " 1, 2, 3,"), " 4, 5, 6, 7,"));
            CHECK(starts_with(numeric(v, "x,1,2,3"), ",4,5,6"));
            CHECK(starts_with(numeric(v, " 10, 20, 30,"), " 40, 50, 60"));
            CHECK(starts_with(numeric(v, " 9, 8, 7,"), " 6, 5, 4"));
            CHECK(starts_with(numeric(v, " 8, 9, 10,"), " 11, 12, 13"));
            CHECK(starts_with(numeric(v, " 98, 99, 100,"), " 101, 102"));
            CHECK(starts_with(numeric(v, "998\n999\n1000\n"), "1001\n1002\n"));
            CHECK(starts_with(numeric(v, "007;008;009;"), "010;011;"));

            // text between the numbers, and a constant number next to the counter
            CHECK(starts_with(numeric(v, "{\"id\": 1}, {\"id\": 2}, {\"id\": 3}, "), "{\"id\": 4}, {\"id\": 5}"));
            CHECK(starts_with(numeric(v, "{\"id\": 100}, {\"id\": 101}, {\"id\": 102}, {\"id\":"), " 103}, {\"id\": 104}"));
            CHECK(starts_with(numeric(v, "a1 v2\na2 v2\na3 v2\n"), "a4 v2\na5 v2\n"));
            // two counters with different steps
            CHECK(starts_with(numeric(v, "1,10\n2,20\n3,30\n"), "4,40\n5,50\n"));
            CHECK(numeric(v, "1,2,3;2,3,4;3,4,5;").empty()); // three counters per frame

            // no constant step, two frames only, changed text, no change at all
            CHECK(numeric(v, " 1, 2, 4,").empty());
            CHECK(numeric(v, "x1, 2,").empty());
            CHECK(numeric(v, "a1 b2 c3 ").empty());
            CHECK(numeric(v, " 5, 5, 5,").empty());
            CHECK(numeric(v, "").empty() && numeric(v, "7").empty() && numeric(v, "abcdef").empty());

            // it stops before negative numbers
            CHECK(numeric(v, "2,1,0,").empty());
            CHECK(numeric(v, "4,3,2,") == "1,0,");
            // the length is capped, by the caller and by MAX_DRAFT
            CHECK(v.encode(numeric(v, " 1, 2, 3,", 5)).size() == 5);
            CHECK(v.encode(numeric(v, " 1, 2, 3,", 500)).size() == MAX_DRAFT);
            CHECK(numeric(v, " 1, 2, 3,", 0).empty());
        }
    }

    // An open number: with one digit per token "10" can still become "101".
    vocab one{1, false, {}, {}};
    CHECK(starts_with(numeric(one, "98,99,100,10"), "1,102,"));
    CHECK(numeric(one, "98,99,100,2").empty());
    // the first number can be cut by the window
    CHECK(numeric(one, "1,2,3,", 31, true).empty());
    CHECK(starts_with(numeric(one, "1,2,3,4,", 31, true), "5,6,"));

    // the tail was not written the way the tokenizer writes it: "12" as two tokens
    vocab v{3, false, {}, {}};
    tokens odd;
    for (const char * s : {"1", "0", ",", "1", "1", ",", "1", "2", ","}) { odd.push_back(v.id(s)); }
    const auto piece  = [&](token t) -> const std::string & { return v.texts.at(t); };
    CHECK(find_numeric(odd, false, 31, piece, [&](const std::string & s) { return v.encode(s); }).ids.empty());
    // a tokenizer that adds text fails the round trip
    CHECK(find_numeric(v.encode("1,2,3,"), false, 31, piece, [&](const std::string & s) { return v.encode(" " + s); }).ids.empty());
}

static void test_proposer() {
    vocab v{3, true, {}, {}};
    const auto run = [&](proposer & p, const std::string & text, size_t than = 0, size_t cap = 31) {
        auto t = v.encode(text);
        const token seed = t.back();
        t.pop_back();
        return p.propose(t, seed, cap, than);
    };
    const std::string list = "{\"n\": 1}\n{\"n\": 2}\n{\"n\": 3}\n";
    auto p = v.make();
    auto d = run(p, list);
    CHECK(d.type == NUMERIC && starts_with("{\"n\": 4}\n{\"n\": 5}\n{\"n\": 6}\n", v.decode(d.ids)));
    // an exact match of the same length wins, a longer pattern wins
    CHECK(run(p, list, d.ids.size()).ids.empty());
    CHECK(run(p, list, d.ids.size() - 1).ids == d.ids);
    // too little evidence for the gate
    CHECK(run(p, "xyxy").ids.empty());
    CHECK(run(p, "abcdefgabcdefg").type == CYCLE);

    // a miss pauses one round, results of other drafts do not count
    d = run(p, list);
    p.drafted(d);
    p.observe(0);
    CHECK(run(p, list).ids.empty());
    CHECK(!run(p, list).ids.empty());
    p.observe(0);
    CHECK(!run(p, list).ids.empty());
    // accepted drafts grow up to the cap
    for (int i = 0; i < 20; ++i) {
        d = run(p, list);
        p.drafted(d);
        p.observe(d.ids.size());
    }
    CHECK(run(p, list).ids.size() == MAX_DRAFT && run(p, list, 0, 7).ids.size() == 7);
    CHECK(p.n_drafts[NUMERIC] == 21 && p.n_drafts[CYCLE] == 0);
    p.reset();
    CHECK(run(p, list).ids.size() < MAX_DRAFT);

    // only the newest tokens are read
    std::string lines;
    for (int i = 1; i < 400; ++i) { lines += std::to_string(i) + ". x\n"; }
    CHECK(starts_with(v.decode(run(p, lines).ids), "400. x\n401. x\n"));
}

int main() {
    // off unless the value is exactly 1
    CHECK(!chonk_pp::sweep_64k() && !chonk_patterns::enabled() && !chonk_mtp::adaptive_depth_enabled());
    CHECK(chonk_mtp::depth_min() == 1);

    test_sweep_plan();
    test_cycle();
    test_numeric();
    test_proposer();
    printf("test-chonk-decode-turbo: %d checks, %d failed\n", n_checks, n_failed);
    return n_failed ? 1 : 0;
}
