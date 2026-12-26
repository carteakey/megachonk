// Bounded resident substitution (--moe-cache-bias), see ggml-chonk-route-swap.h. No GPU, model or network by default.
// Usage: test-chonk-moespresso [--only <suite>]
// GPU:   test-chonk-moespresso --only cuda-parity run   (the kernel against the CPU op)

#include "arg.h"
#include "common.h"
#include "chonk-test.h"
#include "ggml-chonk-route-swap.h"
#include "ggml-cpp.h"

#include <array>
#include <numeric>
#include <set>
#include <string>

#undef NDEBUG
#include <cassert>

using namespace chonk_swap;

static void env(const char * key, const char * value) {
#ifdef _WIN32
    assert(_putenv_s(key, value) == 0);
#else
    assert((*value ? setenv(key, value, 1) : unsetenv(key)) == 0);
#endif
}

// One token: the exact top-k of the scores, then the rule.
struct row {
    std::vector<float>   prob;
    std::vector<int32_t> resident; // a slot or -1
    int   k           = 4;
    int   protect_top = 1;
    int   max_swaps   = 1;
    float beta        = 0.10f;
    float entropy_min = 0.0f;
    std::vector<float> score = {}; // prob if empty

    std::vector<int32_t> ids = {}, out = {};
    float lost = -1.0f;

    static std::vector<int32_t> top_k(const std::vector<float> & s, int k) {
        std::vector<int32_t> order(s.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] > s[b]; });
        order.resize(k);
        return order;
    }
    int run() {
        const auto & s = score.empty() ? prob : score;
        if (ids.empty()) { ids = top_k(s, k); }
        out.assign(k, -7);
        return route_row({ k, protect_top, max_swaps, beta, entropy_min }, (int) s.size(), ids.data(), s.data(), prob.data(),
                resident.data(), out.data(), &lost);
    }
};

// ---- 1. off is an exact pass-through ----

static int run_off(int, char **) {
    // a swap that every other setting would allow
    row r{ { 0.30f, 0.20f, 0.15f, 0.12f, 0.12f, 0.11f }, { 0, 1, 2, -1, 3, 4 } };
    for (float beta : { 0.0f, -0.0f, -1.0f, NAN }) {
        r.beta = beta;
        assert(r.run() == 0 && r.out == r.ids && r.lost == 0.0f);
    }
    r.beta = 0.10f;
    assert(r.run() == 1 && r.out != r.ids);

    // nothing given: off
    env("LLAMA_CHONK_ROUTE_BIAS", "");
    assert(resolve(-1.0f, nullptr).beta == 0.0f);
    for (const char * bad : { "0", "0.0", "nan", "inf", "-1", "x", "0.05x" }) {
        env("LLAMA_CHONK_ROUTE_BIAS", bad);
        assert(resolve(-1.0f, nullptr).beta == 0.0f);
    }
    env("LLAMA_CHONK_ROUTE_BIAS", "0.05");
    assert(resolve(-1.0f, nullptr).beta == 0.05f);
    assert(resolve(0.0f, nullptr).beta == 0.0f);  // the argument wins
    assert(resolve(0.02f, nullptr).beta == 0.02f);
    env("LLAMA_CHONK_ROUTE_BIAS", "");
    return 0;
}

// ---- 2. protected ranks ----

static int run_protect(int, char **) {
    config cfg;
    assert(cfg.protect(8) == 1 && cfg.protect(255) == 1 && cfg.protect(256) == 2 && cfg.protect(896) == 2);
    cfg.protect_top = 3;
    assert(cfg.protect(8) == 3 && cfg.protect(896) == 3);

    // ranks 0 and 1 are missing, the resident expert 4 is almost as good as both
    row r{ { 0.2502f, 0.2501f, 0.10f, 0.09f, 0.25f }, { -1, -1, 0, 1, 2 } };
    r.k = 2;
    r.max_swaps = 8;
    r.protect_top = 2;
    assert(r.run() == 0 && r.out == r.ids);
    r.protect_top = 1;
    assert(r.run() == 1 && (r.out == std::vector<int32_t>{ 0, 4 })); // rank 0 stays
    r.k = 1;
    r.ids.clear();
    assert(r.run() == 0 && r.out == r.ids);
    return 0;
}

// ---- 3. the ceiling ----

static int run_ceiling(int, char **) {
    assert(beta_eff(5.0f, 1.0f) == 0.10f && beta_eff(0.04f, 1.0f) == 0.04f && beta_eff(5.0f, 0.5f) == 0.05f);
    assert(beta_eff(5.0f, 7.0f) == 0.10f && beta_eff(5.0f, 0.0f) == 0.0f && beta_eff(NAN, 1.0f) == 0.0f && beta_eff(1.0f, NAN) == 0.0f);

    for (const float gap : { 0.05f, 0.099f, 0.101f, 0.5f }) {
        const float p = 0.2f;
        const std::vector<float>   prob     = { 0.4f, p, p*std::exp(-gap) };
        const std::vector<int32_t> resident = { 0, -1, 1 }, ids = { 0, 1 };
        int32_t state[n_state] = {}, dst[2 + n_extra] = {};
        route_rows({ 2, 1, 1, /*beta=*/5.0f, 0.0f }, 0.01f, 1.0f/32, 3, 1, ids.data(), prob.data(), prob.data(), resident.data(), state, dst);
        const bool swapped = gap <= 0.10f;
        assert(dst[0] == 0 && dst[1] == (swapped ? 2 : 1) && dst[3] == swapped && state[1] == swapped && state[2] == 1);
    }

    // A selection bias can rank experts closer than their router probabilities are. Both gaps count.
    row r{ { 0.4f, 0.2f, 0.1f }, { 0, -1, 1 } };
    r.k = 2;
    r.score = { 0.4f, 0.21f, 0.209f };
    assert(r.run() == 0 && r.out == r.ids);
    return 0;
}

// ---- 4. ties and the cap ----

static int run_ties(int, char **) {
    // experts 3, 5 and 6 tie: the lowest resident ID wins, in any order of the slots
    for (const std::vector<int32_t> & slots : { std::vector<int32_t>{ 0, 1, -1, -1, 2, 3, 4 }, { 4, 3, -1, -1, 2, 1, 0 } }) {
        row r{ { 0.30f, 0.20f, 0.105f, 0.10f, 0.05f, 0.10f, 0.10f }, slots };
        r.k = 3;
        assert(r.run() == 1 && (r.out == std::vector<int32_t>{ 0, 1, 5 }));
    }
    // three missing picks, three good candidates
    row r{ { 0.20f, 0.102f, 0.101f, 0.100f, 0.099f, 0.098f, 0.097f }, { 0, -1, -1, -1, 1, 2, 3 } };
    const std::vector<std::vector<int32_t>> expected = { { 0, 1, 2, 3 }, { 0, 1, 2, 4 }, { 0, 1, 5, 4 }, { 0, 6, 5, 4 }, { 0, 6, 5, 4 } };
    for (int cap = 0; cap < 5; ++cap) { // the lowest rank gets the best candidate
        r.max_swaps = cap;
        assert(r.run() == std::min(cap, 3) && r.out == expected[cap]);
    }
    // a resident pick is never replaced
    r.resident = { 0, 0, 0, 0, 1, 2, 3 };
    assert(r.run() == 0 && r.out == r.ids);
    return 0;
}

// ---- 5. unusable rows, unmodified scores ----

static int run_invalid(int, char **) {
    const row good{ { 0.30f, 0.20f, 0.15f, 0.12f, 0.119f, 0.05f }, { 0, 1, 2, -1, 3, 4 } };
    {
        row r = good;
        const auto prob = r.prob;
        assert(r.run() == 1 && r.out[3] == 4);
        assert(memcmp(prob.data(), r.prob.data(), prob.size()*sizeof(float)) == 0);
        assert(std::fabs(r.lost - 0.001f/0.77f) < 1e-6f);
    }
    for (const float bad : { 0.0f, -0.1f, NAN, INFINITY }) {
        for (int i : { 0, 1, 2, 3, 4 }) { // the picks and the best candidate
            row r = good;
            r.ids = { 0, 1, 2, 3 };
            r.prob[i] = bad;
            const int swaps = r.run();
            assert(r.out == r.ids && r.lost == 0.0f);
            assert(swaps == -1 || (i == 4 && bad == -0.1f) || (i == 4 && bad == 0.0f)); // these lose to expert 5, whose gap is too large
            assert(swaps <= 0);
        }
    }
    row r = good; // no other candidate: a zero score skips the row
    r.resident[5] = -1;
    r.prob[4] = 0.0f;
    assert(r.run() == -1 && r.out == r.ids);

    r = good; // picks out of range or not sorted
    r.ids = { 0, 1, 2, 6 };
    assert(r.run() == -1 && r.out == r.ids);
    r.ids = { 3, 0, 1, 2 };
    assert(r.run() == -1 && r.out == r.ids);

    // entropy guard: a confident router is left alone
    r = row{ { 0.997f, 0.001f, 0.00099f }, { 0, -1, 1 } };
    r.k = 2;
    assert(r.run() == 1);
    r.entropy_min = 0.10f;
    assert(r.run() == -1 && r.out == r.ids);
    return 0;
}

// ---- The op in a graph ----

struct op_case {
    int n_expert, k, n_tokens, n_layer, il;
    std::vector<float>   prob, score;
    std::vector<int32_t> ids, map, state;
    config cfg;
    float beta = 0.10f;
};

struct op_result {
    std::vector<int32_t> dst, state;
    std::vector<float>   weights;
    bool operator==(const op_result & o) const {
        return dst == o.dst && state == o.state && weights.size() == o.weights.size() &&
            memcmp(weights.data(), o.weights.data(), weights.size()*sizeof(float)) == 0;
    }
};

// later: the residency that a lookup in the same graph leaves behind, before the op runs.
// live: read the map itself, not the snapshot (what the op must not do).
static op_result compute(ggml_backend_t backend, const op_case & c, const std::vector<int32_t> * later = nullptr, bool live = false) {
    ggml_context_ptr ctx(ggml_init({ 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
    auto * prob  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, c.n_expert, c.n_tokens);
    auto * score = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, c.n_expert, c.n_tokens);
    auto * ids   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, c.k, c.n_tokens);
    auto * map   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, c.n_expert, c.n_layer);
    auto * next  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, c.n_expert, c.n_layer);
    auto * state = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_state, c.n_layer);
    auto * gf = ggml_new_graph(ctx.get());
    auto * snapshot = ggml_cont(ctx.get(), map);
    ggml_build_forward_expand(gf, snapshot);
    if (later) { ggml_build_forward_expand(gf, ggml_cpy(ctx.get(), next, map)); }
    auto * res = build(ctx.get(), c.cfg, c.beta, c.il, ids, score, prob, live ? map : snapshot, state);
    assert(op_valid(res) && ggml_backend_supports_op(backend, res));
    ggml_build_forward_expand(gf, res);
    // as build_moe_ffn: the weights come from the router output
    auto * picked = ids_view(ctx.get(), res);
    auto * weights = ggml_get_rows(ctx.get(), ggml_reshape_3d(ctx.get(), prob, 1, c.n_expert, c.n_tokens), picked);
    ggml_build_forward_expand(gf, weights);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    assert(buf);
    ggml_backend_tensor_set(prob,  c.prob.data(),  0, ggml_nbytes(prob));
    ggml_backend_tensor_set(score, c.score.data(), 0, ggml_nbytes(score));
    ggml_backend_tensor_set(ids,   c.ids.data(),   0, ggml_nbytes(ids));
    ggml_backend_tensor_set(map,   c.map.data(),   0, ggml_nbytes(map));
    ggml_backend_tensor_set(state, c.state.data(), 0, ggml_nbytes(state));
    if (later) { ggml_backend_tensor_set(next, later->data(), 0, ggml_nbytes(next)); }
    assert(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    op_result r;
    r.dst.resize(ggml_nelements(res));
    r.state.resize(ggml_nelements(state));
    r.weights.resize(ggml_nelements(weights));
    ggml_backend_tensor_get(res,     r.dst.data(),     0, ggml_nbytes(res));
    ggml_backend_tensor_get(state,   r.state.data(),   0, ggml_nbytes(state));
    ggml_backend_tensor_get(weights, r.weights.data(), 0, ggml_nbytes(weights));
    return r;
}

static op_case random_case(std::mt19937 & rng, int n_expert, int k, int n_tokens, bool with_bias) {
    op_case c{ n_expert, k, n_tokens, 3, int(rng()%3), {}, {}, {}, {}, {}, {} };
    c.beta = std::array<float, 4>{ 0.0f, 0.03f, 0.10f, 5.0f }[rng()%4];
    c.cfg.protect_top = rng()%3;
    c.cfg.max_swaps   = rng()%5;
    c.cfg.ewma_budget = 0.05f;
    for (int t = 0; t < n_tokens; ++t) {
        std::vector<float> p(n_expert), s;
        const int levels = 4 + rng()%60; // few levels: many ties
        for (float & x : p) { x = 0.01f + 0.002f*float(rng()%levels); }
        if (rng()%16 == 0) { p[rng()%n_expert] = std::array<float, 4>{ 0.0f, -1.0f, NAN, INFINITY }[rng()%4]; }
        s = p;
        if (with_bias) { for (float & x : s) { x += 0.001f*float(rng()%5); } }
        std::vector<float> order = s;
        for (float & x : order) { if (std::isnan(x)) { x = INFINITY; } }
        const auto ids = row::top_k(order, k);
        c.ids.insert(c.ids.end(), ids.begin(), ids.end());
        c.prob.insert(c.prob.end(), p.begin(), p.end());
        c.score.insert(c.score.end(), s.begin(), s.end());
    }
    for (int i = 0; i < n_expert*c.n_layer; ++i) { c.map.push_back(rng()%2 ? int(rng()%64) : -1); }
    c.state.assign(n_state*c.n_layer, 0);
    for (int il = 0; il < c.n_layer; ++il) {
        c.state[il*n_state] = to_bits(0.01f*float(rng()%7));
        for (int i = 1; i < n_state; ++i) { c.state[il*n_state + i] = rng()%1000; }
    }
    return c;
}

// The rule written a second time, straight from the spec: one swap at a time with a full search.
static void check_against_spec(const op_case & c, const op_result & r) {
    const float ewma  = to_float(c.state[c.il*n_state]);
    const float scale = std::max(0.0f, 1.0f - ewma/c.cfg.ewma_budget);
    const float beta  = std::min(c.beta, 0.10f)*scale;
    const int   protect_top = c.cfg.protect_top ? c.cfg.protect_top : c.n_expert >= 256 ? 2 : 1;
    int64_t swaps = 0;
    for (int t = 0; t < c.n_tokens; ++t) {
        const float   * p   = c.prob.data()  + t*c.n_expert;
        const float   * s   = c.score.data() + t*c.n_expert;
        const int32_t * ids = c.ids.data()   + t*c.k;
        const int32_t * got = r.dst.data()   + t*(c.k + n_extra);
        const int32_t * map = c.map.data()   + c.il*c.n_expert;
        std::vector<int32_t> want(ids, ids + c.k);
        const bool skipped = got[c.k + 1] == -1;
        if (!skipped && beta > 0.0f) {
            std::set<int32_t> used(ids, ids + c.k);
            int n = 0;
            for (int i = c.k - 1; i >= protect_top && n < c.cfg.max_swaps; --i) {
                if (map[ids[i]] >= 0) { continue; }
                int best = -1;
                for (int e = 0; e < c.n_expert; ++e) {
                    if (map[e] >= 0 && !used.count(e) && (best < 0 || s[e] > s[best])) { best = e; }
                }
                if (best < 0) { break; }
                if (std::log(s[ids[i]]) - std::log(s[best]) <= beta && std::log(p[ids[i]]) - std::log(p[best]) <= beta) {
                    want[i] = best;
                    used.insert(best);
                    ++n;
                }
            }
        }
        assert(std::equal(want.begin(), want.end(), got));
        assert(std::set<int32_t>(got, got + c.k).size() == (size_t) c.k); // no expert twice
        for (int i = 0; i < c.k; ++i) {
            assert(i >= protect_top || got[i] == ids[i]);
            assert(memcmp(&r.weights[t*c.k + i], &p[got[i]], sizeof(float)) == 0); // the unmodified probability
            assert(got[i] == ids[i] || map[got[i]] >= 0);
        }
        swaps += std::max(got[c.k + 1], 0);
    }
    for (int il = 0; il < c.n_layer; ++il) {
        const int32_t * a = c.state.data() + il*n_state, * b = r.state.data() + il*n_state;
        assert(il == c.il ? b[1] == a[1] + swaps && b[2] == a[2] + c.n_tokens : std::equal(a, a + n_state, b));
    }
}

static int run_op(int, char **) {
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    assert(cpu);
    std::mt19937 rng(5);
    int64_t swaps = 0, skips = 0;
    for (int i = 0; i < 600; ++i) {
        const int n_expert = std::array<int, 4>{ 8, 60, 256, 1024 }[i%4];
        const auto c = random_case(rng, n_expert, 1 + rng()%8, 1 + rng()%8, i%3 == 0);
        const auto r = compute(cpu.get(), c);
        check_against_spec(c, r);
        assert(r == compute(cpu.get(), c));
        swaps += r.state[c.il*n_state + 1] - c.state[c.il*n_state + 1];
        skips += r.state[c.il*n_state + 3] - c.state[c.il*n_state + 3];
    }
    std::printf("op: %lld swaps, %lld skipped rows\n", (long long) swaps, (long long) skips);
    assert(swaps > 200 && skips > 20); // the cases reach both
    return 0;
}

// ---- 6. residency at the token boundary, not at the end of a copy ----

static int run_snapshot(int, char **) {
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    assert(cpu);
    op_case c{ 6, 3, 1, 1, 0, {}, {}, {}, {}, {}, {} };
    c.prob  = { 0.30f, 0.20f, 0.120f, 0.119f, 0.118f, 0.117f };
    c.score = c.prob;
    c.ids   = { 0, 1, 2 };
    c.map   = { 0, 1, -1, 2, 3, 4 };
    c.state.assign(n_state, 0);
    const auto expected = compute(cpu.get(), c);
    assert(expected.dst[2] == 3);

    // The copies of experts 3, 4 and 5 end in any order while the graph runs. The slots were assigned before.
    std::vector<int> order = { 3, 4, 5 };
    std::set<int32_t> live;
    do {
        for (int done = 0; done <= 3; ++done) {
            auto ready = c.map;
            for (int i = done; i < 3; ++i) { ready[order[i]] = -1; }
            assert(compute(cpu.get(), c, &ready) == expected);
            live.insert(compute(cpu.get(), c, &ready, true).dst[2]);
        }
    } while (std::next_permutation(order.begin(), order.end()));
    assert((live == std::set<int32_t>{ 2, 3, 4, 5 })); // with completion flags, the pick depends on the timing
    return 0;
}

// ---- 7. watchdog ----

static int run_watchdog(int, char **) {
    // per layer: the scale falls to 0 with the mass lost, then the layer is exact
    assert(watchdog_scale(0.0f, 0.01f) == 1.0f && std::fabs(watchdog_scale(0.0025f, 0.01f) - 0.75f) < 1e-6f);
    assert(watchdog_scale(0.01f, 0.01f) == 0.0f && watchdog_scale(1.0f, 0.01f) == 0.0f);
    assert(watchdog_scale(NAN, 0.01f) == 0.0f && watchdog_scale(0.0f, 0.0f) == 0.0f && watchdog_scale(0.0f, NAN) == 0.0f);
    {
        const float   prob[]     = { 0.40f, 0.30f, 0.28f };
        const int32_t resident[] = { 0, -1, 1 }, ids[] = { 0, 1 };
        int32_t state[n_state] = {}, dst[2 + n_extra];
        float beta = 1.0f;
        int swaps = 0;
        for (int t = 0; t < 200; ++t) {
            const float next = beta_eff(5.0f, watchdog_scale(to_float(state[0]), 0.01f));
            route_rows({ 2, 1, 1, 5.0f, 0.0f }, 0.01f, 1.0f/32, 3, 1, ids, prob, prob, resident, state, dst);
            assert(dst[3] == (std::log(0.30f) - std::log(0.28f) <= next));
            if (dst[3]) { assert(next <= beta && dst[1] == 2); } else { assert(dst[1] == 1); }
            beta = dst[3] ? next : 1.0f;
            swaps += dst[3];
        }
        std::printf("watchdog: %d of 200 rows substituted under the EWMA budget\n", swaps);
        assert(swaps > 0 && swaps < 100 && state[1] == swaps && state[2] == 200 && to_float(state[0]) < 0.01f);
    }

    // per request: a check every 256 tokens
    auto after = [](std::initializer_list<double> klds) {
        watchdog w;
        for (double kld : klds) {
            for (int i = 0; i < 255; ++i) { assert(!w.due(1, 256)); w.advance(1); }
            assert(w.due(1, 256));
            w.advance(1);
            w.observe(kld);
            if (w.latched()) { break; }
            assert(!w.due(1, 256));
        }
        return w;
    };
    assert(!after({ 0.0, 0.005, 0.004 }).latched() && after({ 0.004 }).scale() == 1.0f);
    assert(after({ 0.11 }).latch == watchdog::LATCH_STEP && after({ NAN }).latch == watchdog::LATCH_STEP);
    assert(after({ INFINITY }).latch == watchdog::LATCH_STEP);
    assert(after({ 0.10 }).latch == watchdog::LATCH_MEAN); // not above the limit of one check, but above the mean
    assert(after({ 0.0, 0.0, 0.0, 0.021 }).latch == watchdog::LATCH_MEAN);
    assert(!after({ 0.0, 0.0, 0.0, 0.019 }).latched());
    { // the mean rolls: the good checks at the start do not hide a drift
        watchdog w;
        for (int i = 0; i < 1000; ++i) { w.observe(0.0); }
        int n = 0;
        while (!w.latched()) { w.observe(0.02); ++n; }
        assert(n == 3); // 3*0.02/8 > 0.005
    }
    watchdog w = after({ 0.2 });
    assert(w.scale() == 0.0f && w.tokens == 256 && w.checks == 1);
    w.observe(0.0); // no way back
    w.advance(10000);
    assert(w.latched() && w.scale() == 0.0f && !w.due(1, 1) && beta_eff(5.0f, w.scale()) == 0.0f);
    watchdog u;
    u.unverified();
    assert(u.scale() == 0.0f && !std::strcmp(u.reason(), "unverified"));
    watchdog wide; // several tokens per call do not step over a check
    wide.advance(250);
    assert(!wide.due(5, 256) && wide.due(6, 256) && wide.due(8, 256));

    // the divergence
    std::mt19937 rng(9);
    std::normal_distribution<float> normal(0.0f, 3.0f);
    std::vector<float> a(1000), b(1000);
    for (float & x : a) { x = normal(rng); }
    assert(topk_kld(a.data(), a.data(), 1000, 64) == 0.0);
    for (int i = 0; i < 1000; ++i) { b[i] = a[i] + 5.0f; } // a constant does not change the distribution
    assert(topk_kld(a.data(), b.data(), 1000, 64) < 1e-9);
    for (int i = 0; i < 1000; ++i) { b[i] = a[i] + 0.1f*normal(rng); }
    auto full = [&]() {
        double za = 0, zb = 0, kld = 0;
        for (int i = 0; i < 1000; ++i) { za += std::exp((double) a[i]); zb += std::exp((double) b[i]); }
        for (int i = 0; i < 1000; ++i) { kld += std::exp((double) a[i])/za*((a[i] - std::log(za)) - (b[i] - std::log(zb))); }
        return kld;
    }();
    assert(std::fabs(topk_kld(a.data(), b.data(), 1000, 1000) - full) < 1e-9);
    const double top = topk_kld(a.data(), b.data(), 1000, 64);
    assert(top > 0.0 && top <= full + 1e-9);
    b[7] = NAN;
    assert(std::isinf(topk_kld(a.data(), b.data(), 1000, 64)));
    return 0;
}

// ---- options ----

static int run_options(int, char **) {
    config cfg;
    auto layers = [&](const char * text) {
        std::vector<int> on;
        if (!parse_layers(text, cfg)) { return std::vector<int>{ -1 }; }
        for (int il = 0; il < 16; ++il) { if (cfg.layer(il)) { on.push_back(il); } }
        return on;
    };
    using v = std::vector<int>;
    assert(layers("12-") == (v{ 12, 13, 14, 15 }) && cfg.layer(max_layers - 1) && !cfg.layer(max_layers) && !cfg.layer(-1));
    assert(layers("4-6,12") == (v{ 4, 5, 6, 12 }) && layers("0") == v{ 0 } && layers("none").empty() && layers("all").size() == 16);
    for (const char * bad : { "", "-", "a", "3-1", "1,", ",1", "1 2", "1024", "99999999999999999999", "2-x" }) {
        assert(layers(bad) == v{ -1 } && !cfg.layer(2));
    }

    // defaults: layers 0 and 1 stay exact
    cfg = resolve(0.05f, nullptr);
    assert(!cfg.layer(0) && !cfg.layer(1) && cfg.layer(2) && cfg.layer(63) && cfg.max_swaps == 1 && cfg.protect_top == 0 && cfg.shadow_every == 256);
    env("LLAMA_MOE_CACHE_BIAS_LAYERS", "7");
    assert(!resolve(0.05f, nullptr).layer(2) && resolve(0.05f, nullptr).layer(7) && resolve(0.05f, "3").layer(3));
    bool ok = true;
    resolve(0.05f, "x", &ok);
    assert(!ok);
    env("LLAMA_MOE_CACHE_BIAS_LAYERS", "");
    env("LLAMA_MOE_CACHE_BIAS_PROTECT_TOP", "3");
    env("LLAMA_MOE_CACHE_BIAS_MAX_SWAPS", "2");
    env("LLAMA_MOE_CACHE_BIAS_SHADOW_EVERY", "1000"); // the check cannot be made rarer
    cfg = resolve(0.05f, nullptr);
    assert(cfg.protect(896) == 3 && cfg.max_swaps == 2 && cfg.shadow_every == 256);
    env("LLAMA_MOE_CACHE_BIAS_PROTECT_TOP", "0"); // rank 0 cannot be unlocked
    env("LLAMA_MOE_CACHE_BIAS_SHADOW_EVERY", "1");
    cfg = resolve(0.05f, nullptr);
    assert(cfg.protect(8) == 1 && cfg.shadow_every == 1);
    for (const char * key : { "LLAMA_MOE_CACHE_BIAS_PROTECT_TOP", "LLAMA_MOE_CACHE_BIAS_MAX_SWAPS", "LLAMA_MOE_CACHE_BIAS_SHADOW_EVERY" }) { env(key, ""); }

    // the command line
    auto parse = [](std::vector<std::string> args, common_params & params) {
        args.insert(args.begin(), { "test", "-m", "none.gguf" });
        std::vector<char *> argv;
        for (auto & a : args) { argv.push_back(a.data()); }
        return common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER);
    };
    common_params def, on;
    assert(parse({}, def) && def.moe_cache_bias < 0.0f && def.moe_cache_bias_layers.empty());
    assert(requested_beta(def.moe_cache_bias) == 0.0f);
    assert(parse({ "--moe-cache-bias", "0.05", "--moe-cache-bias-layers", "4-" }, on));
    const auto cparams = common_context_params_to_llama(on);
    assert(cparams.moe_cache_bias == 0.05f && !std::strcmp(cparams.moe_cache_bias_layers, "4-"));
    for (const char * bad : { "-0.1", "nan", "inf", "x" }) {
        common_params p;
        assert(!parse({ "--moe-cache-bias", bad }, p));
    }
    common_params p;
    assert(!parse({ "--moe-cache-bias-layers", "9-3" }, p));
    return 0;
}

// ---- GPU, only on request ----

static int run_cuda_parity(int argc, char ** argv) {
    if (argc < 2 || std::strcmp(argv[1], "run")) {
        return chonk_test::skipped;
    }
    ggml_backend_ptr gpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!gpu) {
        return chonk_test::skipped;
    }
    std::mt19937 rng(11);
    int64_t swaps = 0;
    for (int i = 0; i < 400; ++i) {
        const int n_expert = std::array<int, 5>{ 8, 60, 128, 896, 1024 }[i%5];
        const auto c = random_case(rng, n_expert, 1 + rng()%8, 1 + rng()%8, i%3 == 0);
        auto host = compute(cpu.get(), c), dev = compute(gpu.get(), c);
        if (!(dev == compute(gpu.get(), c))) {
            std::printf("case %d is not deterministic\n", i);
            return 1;
        }
        // The kernels use fast math: the mass lost and its EWMA can round differently. The picks and counts cannot.
        bool near = true;
        auto same = [&](int32_t & h, int32_t & d) {
            near = near && std::fabs(to_float(h) - to_float(d)) <= 1e-6f;
            h = d = 0;
        };
        for (int t = 0; t < c.n_tokens; ++t) { same(host.dst[t*(c.k + n_extra) + c.k], dev.dst[t*(c.k + n_extra) + c.k]); }
        const int64_t n_swaps = host.state[c.il*n_state + 1] - c.state[c.il*n_state + 1];
        for (int il = 0; il < c.n_layer; ++il) { same(host.state[il*n_state], dev.state[il*n_state]); }
        if (!near || !(host == dev)) {
            std::printf("case %d differs: n_expert=%d k=%d n_tokens=%d near=%d dst_eq=%d state_eq=%d\n",
                i, c.n_expert, c.k, c.n_tokens, (int) near, (int) (host.dst == dev.dst), (int) (host.state == dev.state));
            for (size_t j = 0; j < host.dst.size(); ++j) {
                if (host.dst[j] != dev.dst[j]) { std::printf("  dst[%zu]: host=%d dev=%d\n", j, host.dst[j], dev.dst[j]); }
            }
            for (size_t j = 0; j < host.state.size(); ++j) {
                if (host.state[j] != dev.state[j]) { std::printf("  state[%zu]: host=%d dev=%d\n", j, host.state[j], dev.state[j]); }
            }
            return 1;
        }
        swaps += n_swaps;
    }
    std::printf("cuda-parity: 400 cases, %lld swaps, equal\n", (long long) swaps);
    return swaps > 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    const chonk_test::suite suites[] = {
        { "off", run_off },
        { "protect", run_protect },
        { "ceiling", run_ceiling },
        { "ties", run_ties },
        { "invalid", run_invalid },
        { "op", run_op },
        { "snapshot", run_snapshot },
        { "watchdog", run_watchdog },
        { "options", run_options },
        { "cuda-parity", run_cuda_parity },
    };
    return chonk_test::run_suites("test-chonk-moespresso", suites, argc, argv);
}
