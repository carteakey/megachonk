// chonk::DraftPolicy: the same request gives the same widths, whatever the time between the calls.

#include "chonk-draft-policy.h"
#include "chonk/chonk-runtime.h"
#include "chonk-suffix-patterns.h"

#include <chrono>
#include <cstdio>
#include <thread>

using namespace chonk;

static int n_checks = 0, n_failed = 0;

#define CHECK(x) do { ++n_checks; if (!(x)) { ++n_failed; fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

static DraftPolicy::Limits limits(int32_t d_min, int32_t d_max, int32_t rs_seq = 0) {
    return { d_max, 31, rs_seq, false, d_min };
}
static DraftOffer mtp(int32_t width) { return { DraftSource::mtp, width, 0, 1.0f }; }

// One request: each draft token is right with probability p, or p2 in the second half. Returns the mean width of the last quarter.
static double request(DraftPolicy & c, int32_t d_max, double p, double p2, int rounds = 200, int delay_us = 0) {
    uint32_t seed = 12345;
    double sum = 0;
    for (int i = 0; i < rounds; ++i) {
        const auto offer = mtp(d_max);
        const auto d = c.next(&offer, 1, 100);
        CHECK(d.width >= 0 && d.width <= d_max && d.rows == d.width + 1);
        // a stall in some rounds, as from a cold expert cache
        if (delay_us && i % 7 == delay_us % 7) { std::this_thread::sleep_for(std::chrono::microseconds(delay_us)); }
        int n = 0;
        while (n < d.width && ((seed = seed*1664525u + 1013904223u) >> 8)/16777216.0 < (i < rounds/2 ? p : p2)) { ++n; }
        c.observe(d, n);
        if (i >= rounds - rounds/4) { sum += d.width; }
    }
    return sum/(rounds/4);
}

// T1: no clock, and no state left from the request before
static void test_repeat() {
    for (int d_min : { 0, 1 }) {
        DraftPolicy c(limits(d_min, 4), {});
        c.begin_request();
        request(c, 4, 0.9, 0.05);
        const auto trace = c.width_trace();
        const auto hash  = c.trace_hash();
        CHECK(trace.size() == 200 && *std::max_element(trace.begin(), trace.end()) == 4);
        CHECK(*std::min_element(trace.begin(), trace.end()) == d_min);

        for (int delay_us : { 1, 1500, 4000 }) {
            request(c, 4, 0.05, 0.05); // the opposite text
            CHECK(c.width_trace().size() > 200 && c.trace_hash() != hash);
            c.begin_request();
            CHECK(c.width_trace().empty());
            request(c, 4, 0.9, 0.05, 200, delay_us);
            CHECK(c.width_trace() == trace && c.trace_hash() == hash);
        }
        // without the reset the second request starts from the acceptance of the first
        request(c, 4, 0.9, 0.05);
        CHECK(!std::equal(trace.begin(), trace.end(), c.width_trace().begin() + 200));
    }
}

// T2: limits, transitions, and who may bid
static void test_limits() {
    for (int d_min : { 0, 1 }) {
        for (int d_max = 1; d_max <= 4; ++d_max) {
            DraftPolicy bad(limits(d_min, d_max), {}), good(limits(d_min, d_max), {});
            const double low = request(bad, d_max, 0, 0);
            CHECK(d_min ? low == 1 : low > 0 && low < 0.1); // one token is tried again after 16 rounds
            CHECK(request(good, d_max, 1, 1) == d_max);
        }
    }

    // 2 -> 1 -> 0 on misses, one token again after 16 rounds, and back to 2 once tokens are accepted
    {
        DraftPolicy c(limits(0, 2), {});
        const auto offer = mtp(2);
        std::vector<uint8_t> expect = { 2, 2, 1, 1, 1 };
        expect.insert(expect.end(), 15, 0);
        expect.push_back(1);
        for (size_t i = 0; i < expect.size(); ++i) { c.observe(c.next(&offer, 1, 100), i + 1 == expect.size()); }
        CHECK(c.width_trace() == expect);
        int32_t last = 1;
        for (int i = 0; i < 40; ++i) {
            const auto d = c.next(&offer, 1, 100);
            CHECK(d.width >= last);
            c.observe(d, last = d.width);
        }
        CHECK(last == 2);
        const auto before = c.acceptance(DraftSource::mtp);
        c.observe({}, 0);
        c.observe({ DraftSource::mtp, 2, 3 }, -1);
        CHECK(c.acceptance(DraftSource::mtp) == before);
    }

    // The rollback limit, the tokens left, the cold verify buckets and the offer all bound the width
    for (int32_t cap = 1; cap <= 9; ++cap) {
        for (const bool adaptive : { false, true }) {
            const auto offer = mtp(8);
            auto l = limits(1, 8);
            l.adaptive = adaptive;
            DraftPolicy c(l, {});
            for (int i = 0; i < 100; ++i) { const auto d = c.next(&offer, 1, 100); c.observe(d, d.width); }
            CHECK(c.next(&offer, 1, cap).width == std::min(cap, 8));
            CHECK(c.next(&offer, 1, chonk_dmtp::cold_bucket(cap)).width == chonk_dmtp::cold_bucket(cap));
            CHECK(c.next(&offer, 1, 0).width == 0 && c.next(&offer, 0, 100).source == DraftSource::none);
            l.rs_seq = cap;
            DraftPolicy rs(l, {});
            for (int i = 0; i < 100; ++i) { const auto d = rs.next(&offer, 1, 100); rs.observe(d, d.width); }
            CHECK(rs.next(&offer, 1, 100).width == std::min(cap, 8));
        }
    }
    {
        auto l = limits(1, 4);
        l.n_min = 3;
        DraftPolicy c(l, {});
        CHECK(request(c, 4, 0, 0) == 3);
        const auto offer = mtp(4);
        CHECK(c.next(&offer, 1, 2).width == 2);
        l = limits(1, 1);
        l.shape_stable = true;
        const auto one = DraftPolicy(l, {}).next(&offer, 1, 100);
        CHECK(one.width == 1 && one.rows == 3);
    }

    const auto allowed = draft_source_allowed;
    CHECK(allowed(DraftSource::mtp, false, true) && allowed(DraftSource::suffix, true, true) && allowed(DraftSource::pattern, true, false));
    CHECK(!allowed(DraftSource::suffix, false, false) && !allowed(DraftSource::pattern, false, false) && !allowed(DraftSource::pattern, true, true));

    // Reported by the server, drafted, rows. A replay of k accepted tokens verifies k + 2 rows and reports k + 1.
    CHECK(draft_accepted(1, 2, 3) == 1 && draft_accepted(2, 2, 3) == 2);
    CHECK(draft_accepted(1, 2, 3 + 2) == 0 && draft_accepted(2, 2, 3 + 3) == 1 && draft_accepted(0, 2, 3 + 2) == 0);
}

// T3: more acceptance never means shorter drafts, and more cost never means longer ones
static void test_cost() {
    double last = 0;
    for (const double p : { 0.10, 0.25, 0.50, 0.80, 0.95 }) {
        DraftPolicy c(limits(1, 4), {});
        const double d = request(c, 4, p, p, 2000);
        CHECK(d >= last - 0.1);
        CHECK(p > 0.25 || d < 1.05);
        CHECK(p < 0.80 || d > (p < 0.95 ? 3.5 : 3.95));
        last = d;
    }
    last = 9;
    for (const float row : { 0.0f, 0.12f, 0.5f, 2.0f }) {
        DraftCostTable t;
        t.fill(row);
        DraftPolicy c(limits(1, 8), t);
        const double d = request(c, 8, 0.75, 0.75, 2000);
        CHECK(d <= last);
        last = d;
    }
    CHECK(last == 1);

    DraftCostTable t = DraftCostTable::from_env();
    CHECK(t.origin == "prior" && t.verify[1] == 1 && t.verify[2] == 1 + DraftCostTable::row_step && t.draft_step == 0.04f);
    t.verify = {};
    t.verify[2] = 1.5f; // measured entries stay
    t.fill(0.1f);
    CHECK(t.verify[2] == 1.5f && t.verify[3] == 1 + 0.1f*2);
}

// T4: cycles and numbers bid through the policy
static void test_patterns() {
    // one token per character
    chonk_patterns::proposer p([](int32_t t) { return std::string(1, char(t)); },
            [](const std::string & s) { return chonk_suffix::tokens(s.begin(), s.end()); });
    const auto propose = [&](const std::string & text) {
        p.reset();
        return p.propose({ text.begin(), text.end() - 1 }, text.back(), 31, chonk_suffix::wide_config::TIGHT_DRAFT);
    };
    const auto text = [](const chonk_patterns::proposal & x, int32_t n) { return std::string(x.ids.begin(), x.ids.begin() + n); };
    for (const bool adaptive : { false, true }) {
        auto l = limits(1, 2);
        l.adaptive = adaptive;
        DraftPolicy c(l, {});

        const auto cycle = propose("abcdabcdabcd");
        const auto count = propose("x=11;\nx=12;\nx=13;\n");
        const auto none  = propose("the quick brown fox");
        CHECK(cycle.type == chonk_patterns::CYCLE && count.type == chonk_patterns::NUMERIC && none.ids.empty());
        for (const auto * x : { &cycle, &count, &none }) {
            const DraftOffer offers[] = { mtp(2), { DraftSource::pattern, (int32_t) x->ids.size(), (int32_t) x->match, 1.0f } };
            const auto d = c.next(offers, 2, 100);
            if (x->ids.empty()) {
                CHECK(d.source == DraftSource::mtp && d.width == 2);
                continue;
            }
            CHECK(d.source == DraftSource::pattern && d.width == (int32_t) x->ids.size());
            CHECK(text(*x, 4) == (x == &cycle ? "abcd" : "x=14"));
            c.observe(d, d.width);
        }

        // the longest copy wins, and an exact match wins a tie
        const auto pick = [&](int32_t suffix, int32_t pattern) {
            c.begin_request();
            const DraftOffer offers[] = { { DraftSource::pattern, pattern, 9, 1.0f }, mtp(2), { DraftSource::suffix, suffix, 9, 1.0f } };
            return c.next(offers, 3, 100).source;
        };
        CHECK(pick(6, 5) == DraftSource::suffix && pick(5, 6) == DraftSource::pattern && pick(6, 6) == DraftSource::suffix);
        CHECK(pick(0, 0) == DraftSource::mtp);
    }

    // a truncated proposal that is accepted in full is not a miss, so the next one is not paused
    const std::string tape = "abcdabcdabcd";
    const chonk_suffix::tokens ids(tape.begin(), tape.end() - 1);
    for (const bool told : { false, true }) {
        p.reset();
        p.drafted(p.propose(ids, tape.back(), 31, 2));
        if (told) { p.truncated(1); }
        p.observe(1);
        CHECK(p.propose(ids, tape.back(), 31, 2).ids.empty() == !told);
    }
    CHECK(!chonk_patterns::enabled() && !chonk_mtp::adaptive_depth_enabled() && chonk_mtp::depth_min() == 1);
}

int main() {
    test_repeat();
    test_limits();
    test_cost();
    test_patterns();
    printf("test-chonk-seams-2c: %d checks, %d failed\n", n_checks, n_failed);
    return n_failed != 0;
}
