// Lane 2A of chonk v3.0 on a looped model: 5 layers of weights, 7 visits (0 1 | 2 3 | 2 3 | 4). No model file, no GPU.

#include "chonk/expert-key.h"
#include "chonk/expert-set.h"
#include "chonk/expert-store.h"
#include "chonk/shexp-hoist.h"
#include "chonk/visit-schedule.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>

#undef NDEBUG
#include <cassert>

using namespace chonk;

// a copy of the declaration in src/llama-moe-cache.cpp
struct llama_test_moe_rows {
    int32_t n_rows = 0;
    std::vector<ggml_tensor *> banks;
    std::function<int32_t(int32_t)> row_of, visit_weight;
    std::function<int32_t(int32_t, int32_t)> slot_of, edge;
    std::function<bool(const chonk::VisitSchedule &)> set_schedule;
    std::function<int32_t()> next_row;
    std::function<std::array<size_t, 3>()> stats; // hits, misses, bytes
    std::function<std::vector<int32_t>()> prefill;
    std::function<int32_t(const chonk::ExpertSet &)> warm_up;
    std::function<bool(int32_t, std::vector<int32_t>)> lookup;
};
llama_test_moe_rows llama_test_make_moe_rows(ggml_backend_t backend, const std::vector<std::vector<ggml_tensor *>> & experts, int32_t n_slots, int32_t policy);

static const int n_expert = 8;
static const std::vector<int32_t> looped   = { 0, 1, 2, 3, 2, 3, 4 }; // the weights of each visit
static const std::vector<int32_t> unlooped = { 0, 1, 2, 3, 4 };

static std::string row_name(int32_t phys) {
    return "blk." + std::to_string(phys) + ".ffn_up_exps.weight";
}

struct model {
    ggml_backend_ptr backend { ggml_backend_cpu_init() };
    ggml_context_ptr ctx { ggml_init({ 16*ggml_tensor_overhead(), nullptr, true }) };
    ggml_backend_buffer_ptr buf;
    std::vector<std::vector<ggml_tensor *>> weights; // [5][up, down]

    model() {
        for (int32_t il = 0; il < 5; ++il) {
            auto * up   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_MXFP4, 64, 2, n_expert);
            auto * down = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_MXFP4, 32, 4, n_expert);
            ggml_set_name(up, row_name(il).c_str());
            weights.push_back({ up, down });
        }
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        for (int32_t il = 0; il < 5; ++il) {
            for (int ip = 0; ip < 2; ++ip) {
                for (int e = 0; e < n_expert; ++e) {
                    memset((char *) weights[il][ip]->data + e*weights[il][ip]->nb[2], 1 + 2*(il*n_expert + e) + ip, weights[il][ip]->nb[2]);
                }
            }
        }
    }
    std::vector<std::vector<ggml_tensor *>> layers(const std::vector<int32_t> & visits) const {
        std::vector<std::vector<ggml_tensor *>> res;
        for (int32_t phys : visits) {
            res.push_back(weights[phys]);
        }
        return res;
    }
    size_t expert_bytes() const { return weights[0][0]->nb[2] + weights[0][1]->nb[2]; }

    llama_test_moe_rows cache(const std::vector<int32_t> & visits, int32_t n_slots, int32_t policy = 0) const {
        return llama_test_make_moe_rows(backend.get(), layers(visits), n_slots, policy);
    }
};

// look up the experts, then every selected expert must be in its slot of both banks
static void lookup(const model & m, const llama_test_moe_rows & c, const std::vector<int32_t> & visits, int32_t v, const std::vector<int32_t> & ids) {
    assert(c.lookup(v, ids));
    for (int32_t e : ids) {
        for (int ip = 0; ip < 2; ++ip) {
            const auto * w = m.weights[visits[v]][ip];
            assert(memcmp((const char *) c.banks[ip]->data + c.slot_of(v, e)*w->nb[2], (const char *) w->data + e*w->nb[2], w->nb[2]) == 0);
        }
    }
}

static std::array<size_t, 3> run_trace(const model & m, const llama_test_moe_rows & c, const std::vector<int32_t> & visits, int n) {
    std::mt19937 rng(7);
    for (int i = 0; i < n; ++i) {
        for (int32_t v = 0; v < (int32_t) visits.size(); ++v) {
            const int32_t a = std::min(rng() % n_expert, rng() % n_expert); // the low experts are used more
            const int32_t b = (a + 1 + rng() % (n_expert - 1)) % n_expert;
            lookup(m, c, visits, v, { a, b });
        }
    }
    return c.stats();
}

static void test_s1_rows(const model & m) {
    const auto c = m.cache(looped, 40);
    assert(c.n_rows == 5);
    for (int32_t v = 0; v < 7; ++v) {
        assert(c.row_of(v) == (v == 4 ? 2 : v == 5 ? 3 : v));
    }
    for (int32_t e = 0; e < n_expert; ++e) {
        assert((ExpertKey{ c.row_of(2), e } == ExpertKey{ c.row_of(4), e }));
        assert(!(ExpertKey{ c.row_of(2), e } == ExpertKey{ c.row_of(3), e }));
    }
    const size_t bytes = m.expert_bytes();
    lookup(m, c, looped, 2, { 1, 6 });
    assert((c.stats() == std::array<size_t, 3>{ 0, 2, 2*bytes }));
    const int32_t slot = c.slot_of(2, 6);
    lookup(m, c, looped, 3, { 1, 6 }); // other weights
    assert((c.stats() == std::array<size_t, 3>{ 0, 4, 4*bytes }));
    lookup(m, c, looped, 4, { 6, 1 }); // the weights of visit 2
    assert((c.stats() == std::array<size_t, 3>{ 2, 4, 4*bytes }));
    assert(c.slot_of(4, 6) == slot && c.slot_of(2, 6) == slot && c.slot_of(3, 6) != slot);

    // the same tensors on another device are another row
    RowRegistry reg;
    const WeightIdentity id{ 0, { m.weights[0][0], m.weights[0][1] }, {} };
    WeightIdentity other = id;
    other.device = 1;
    assert(reg.add(0, id) == 0 && reg.add(1, other) == 1 && reg.add(2, id) == 0 && reg.add(3, other) == 1 && reg.size() == 2);
}

// The counters of the cache before the expert key and store, measured with commit c3c3eed on the same trace.
static void test_s1_counters(const model & m) {
    const struct { int32_t n_slots, policy; size_t hits, misses, bytes; } base[] = {
        {  4, 0,   65, 3935, 535160 }, {  4, 1,   65, 3935, 535160 }, {  4, 2,    0, 4000, 544000 }, {  4, 3,    0, 4000, 544000 },
        { 12, 0, 1074, 2926, 397936 }, { 12, 1, 1074, 2926, 397936 }, { 12, 2, 1137, 2863, 389368 }, { 12, 3, 1075, 2925, 397800 },
        { 24, 0, 2401, 1599, 217464 }, { 24, 1, 2401, 1599, 217464 }, { 24, 2, 2494, 1506, 204816 }, { 24, 3, 2382, 1618, 220048 },
    };
    for (const auto & b : base) {
        const auto s = run_trace(m, m.cache(unlooped, b.n_slots, b.policy), unlooped, 400);
        assert((s == std::array<size_t, 3>{ b.hits, b.misses, b.bytes }));
        run_trace(m, m.cache(looped, b.n_slots, b.policy), looped, 400);
    }
}

static VisitSchedule loop_schedule() {
    // the KV slots of the second cycle come after those of the other layers, as in GLM-5.4
    VisitSchedule s;
    s.n_phys = 5;
    s.steps  = { { 0, 0, 0, -1, true }, { 1, 1, 0, -1, true }, { 2, 2, 0, -1, true }, { 3, 3, 0, -1, true },
                 { 2, 5, 1, -1, true }, { 3, 6, 1, -1, true }, { 4, 4, 0, -1, true } };
    return s;
}

static void test_s2_schedule(const model & m) {
    {
        // the row looked up after each visit. The row of layer 4 has the number of its first visit
        const std::vector<int32_t> next = { 1, 2, 3, 2, 3, 6, -1 };
        const auto c = m.cache(looped, 12);
        for (int i = 0; i < 2; ++i) {
            for (int32_t v = 0; v < 7; ++v) {
                // each visit selects its own experts, so the two cycles can be told apart
                lookup(m, c, looped, v, { v });
                assert(c.next_row() == next[v]);
            }
        }
        for (int32_t v = 0; v < 6; ++v) {
            assert(c.edge(v, v) == v + 1); // also from visit 3 to 4, across the loop boundary
        }
        assert(c.edge(2, 4) == -1 && c.edge(4, 2) == -1); // the visits of layer 2 do not share their history
        assert((c.prefill() == std::vector<int32_t>{ 0, 1, 2, 3, 4, 5, 6 }));
    }
    {
        const std::vector<int32_t> next  = { 1, 2, 3, 2, 3, 4, -1 };
        const std::vector<int32_t> slots = { 0, 1, 2, 3, 4, 2, 3 }; // the weights of each KV slot
        const auto c = m.cache(slots, 12);
        assert(c.set_schedule(loop_schedule()));
        assert((c.prefill() == std::vector<int32_t>{ 0, 1, 2, 3, 5, 6, 4 }));
        const auto s = loop_schedule();
        for (int32_t v = 0; v < 7; ++v) {
            lookup(m, c, slots, s[v].kv_slot, { v });
            assert(c.next_row() == next[v]);
        }
        auto bad = loop_schedule();
        bad.steps.pop_back(); // layer 4 is missing
        assert(!c.set_schedule(bad));
        bad.steps.push_back({ 4, 6, 0, -1, true }); // KV slot 6 twice
        assert(!c.set_schedule(bad));
        assert((c.prefill() == std::vector<int32_t>{ 0, 1, 2, 3, 5, 6, 4 }));
    }
    assert((m.cache(unlooped, 12).prefill() == unlooped));
}

struct test_io : ExpertIo {
    const model & m;
    const std::vector<int32_t> & visits; // a row has the number of its first visit
    std::vector<ggml_tensor *> banks;
    std::vector<const void *> pins;
    std::vector<std::array<size_t, 3>> copies; // source offset, slot offset, size
    std::vector<Range> hints;
    int n_submits = 0;

    test_io(const model & m, const std::vector<int32_t> & visits) : m(m), visits(visits), banks(2) {}
    std::vector<ExpertSource> sources(int32_t row) const override {
        std::vector<ExpertSource> res(2);
        for (int ip = 0; ip < 2; ++ip) {
            res[ip].weight = m.weights[visits[row]][ip];
            res[ip].bank   = banks[ip];
        }
        return res;
    }
    bool pinned(const ggml_tensor * w) const override { return std::count(pins.begin(), pins.end(), w->data) > 0; }
    void copy(ggml_backend_t, const ggml_tensor *, size_t w_offs, ggml_tensor *, size_t offs, size_t size, bool) override { copies.push_back({ w_offs, offs, size }); }
    void submit(ggml_backend_t) override { n_submits++; }
    void will_need(std::vector<Range> r) override { hints.insert(hints.end(), r.begin(), r.end()); }
    bool pin_candidate(const ggml_tensor * w) override { return !pinned(w); }
    bool pin(void * ptr, size_t) override { pins.push_back(ptr); return true; }
};

static void test_s2_prefetch(const model & m) {
    // the lookahead of a lane: at visit v, hint the experts predicted for the next visit
    test_io io(m, looped);
    ExpertStore store(io);
    const auto c = m.cache(looped, 12);
    for (int32_t v = 0; v < 7; ++v) {
        lookup(m, c, looped, v, { v });
        if (v < 3 || c.next_row() < 0) {
            continue;
        }
        const int32_t e = v + 1;
        io.hints.clear();
        store.prefetch(c.next_row(), &e, 1);
        const auto * w = m.weights[std::vector<int32_t>{ 2, 3, 4 }[v - 3]][0]; // visits 4, 5, 6
        assert(io.hints.size() == 2 && io.hints[0].first == (const char *) w->data + e*w->nb[2] && io.hints[0].second == w->nb[2]);
    }
    assert(io.copies.empty());
}

static void test_s3_store(const model & m) {
    const size_t row_bytes = n_expert*m.expert_bytes();
    auto pinned_rows = [&](const std::vector<int32_t> & visits, size_t budget) {
        const auto c = m.cache(visits, 12);
        test_io io(m, visits);
        ExpertStore store(io);
        std::vector<ExpertStore::PinItem> items;
        for (int32_t v = 0; v < (int32_t) visits.size(); ++v) {
            if (c.row_of(v) == v) {
                items.push_back({ v, (double) c.visit_weight(v) });
            }
        }
        std::reverse(items.begin(), items.end()); // the order of the items does not matter
        assert(store.pin(items, budget) <= budget);
        std::vector<int32_t> res;
        for (int32_t v = 0; v < (int32_t) visits.size(); ++v) {
            if (c.row_of(v) == v && io.pinned(m.weights[visits[v]][0]) && io.pinned(m.weights[visits[v]][1])) {
                res.push_back(visits[v]);
            }
        }
        return res;
    };
    const auto c = m.cache(looped, 12);
    for (int32_t v = 0; v < 7; ++v) {
        assert(c.visit_weight(v) == (looped[v] == 2 || looped[v] == 3 ? 2 : 1));
    }
    // room for two layers: the looped ones, and without a loop the first ones as in v2.3
    assert((pinned_rows(looped,   2*row_bytes) == std::vector<int32_t>{ 2, 3 }));
    assert((pinned_rows(looped,   3*row_bytes) == std::vector<int32_t>{ 0, 2, 3 }));
    assert((pinned_rows(unlooped, 2*row_bytes) == std::vector<int32_t>{ 0, 1 }));
    assert((pinned_rows(unlooped, 5*row_bytes) == unlooped));

    test_io io(m, looped);
    ExpertStore store(io);
    assert(store.expert_bytes(1) == m.expert_bytes());

    // experts 3 and 4 go to slots 0 and 1 in one copy per tensor
    ggml_backend_t backend = m.backend.get();
    store.acquire({ 1, 3 }, { backend, 0 }, false);
    store.acquire({ 1, 4 }, { backend, 1 }, false);
    store.acquire({ 1, 6 }, { backend, 2 }, false);
    assert(io.copies.empty() && io.n_submits == 0);
    store.flush(backend);
    const size_t n = m.weights[1][0]->nb[2];
    assert(io.copies.size() == 4);
    assert((io.copies[0] == std::array<size_t, 3>{ 3*n, 0, 2*n }) && (io.copies[1] == std::array<size_t, 3>{ 6*n, 2*n, n }));
    store.flush(backend); // nothing is queued
    assert(io.copies.size() == 4 && io.n_submits == 1);
}

static std::vector<int32_t> rotated(int32_t first) {
    std::vector<int32_t> res(n_expert);
    for (int32_t i = 0; i < n_expert; ++i) {
        res[i] = (first + i) % n_expert;
    }
    return res;
}

static gguf_context_ptr make_gguf(const std::vector<int32_t> & rows, std::vector<int32_t> order, uint32_t version = 1) {
    gguf_context_ptr ctx(gguf_init_empty());
    std::vector<std::string> names;
    std::vector<const char *> ptrs;
    for (int32_t row : rows) {
        names.push_back(row_name(row));
    }
    for (const auto & name : names) {
        ptrs.push_back(name.c_str());
    }
    gguf_set_val_u32 (ctx.get(), "chonk.expert_set.version",  version);
    gguf_set_val_u32 (ctx.get(), "chonk.expert_set.n_expert", n_expert);
    gguf_set_arr_str (ctx.get(), "chonk.expert_set.rows",     ptrs.data(), ptrs.size());
    gguf_set_arr_data(ctx.get(), "chonk.expert_set.order",    GGUF_TYPE_INT32, order.data(), order.size());
    return ctx;
}

static std::optional<ExpertSet> load_text(const std::string & text) {
    const std::string path = "test-chonk-seams-2a.tmp";
    std::ofstream(path, std::ios::binary) << text;
    auto res = ExpertSet::load(nullptr, path);
    std::remove(path.c_str());
    return res;
}

static void test_s4_load() {
    std::vector<int32_t> order = rotated(3);
    const auto second = rotated(5);
    order.insert(order.end(), second.begin(), second.end());

    const auto ctx = make_gguf({ 2, 4 }, order);
    const auto set = ExpertSet::load(ctx.get(), "");
    assert(set && set->n_expert == n_expert && set->order.size() == 2);
    assert(set->order_of(row_name(2)) == rotated(3) && set->order_of(row_name(4)) == rotated(5));
    assert(set->order_of(row_name(0)) == rotated(0)); // not in the set

    // the sidecar wins over the model
    const std::string path = "test-chonk-seams-2a.gguf";
    assert(gguf_write_to_file(make_gguf({ 1 }, rotated(6)).get(), path.c_str(), true));
    const auto side = ExpertSet::load(ctx.get(), path);
    std::remove(path.c_str());
    assert(side && side->order.size() == 1 && side->order_of(row_name(1)) == rotated(6));

    const auto text = load_text("# comment\nblk.2.ffn_up_exps.weight 3 4 5 6 7 0 1 2\nblk.4.ffn_up_exps.weight 5,6,7,0,1,2,3,4\n");
    assert(text && text->order == set->order && text->n_expert == n_expert);
    const auto json = load_text("{\n \"blk.2.ffn_up_exps.weight\": [3, 4, 5, 6,\n 7, 0, 1, 2],\n \"blk.4.ffn_up_exps.weight\": [5,6,7,0,1,2,3,4]\n}\n");
    assert(json && json->order == set->order);

    // none, and malformed ones
    assert(!ExpertSet::load(nullptr, "") && !ExpertSet::load(gguf_context_ptr(gguf_init_empty()).get(), ""));
    assert(!ExpertSet::load(nullptr, "no-such-file"));
    assert(!load_text("") && !load_text("0 1 2\n") && !load_text("a 0 1 1\n") && !load_text("a 0 1 3\n") && !load_text("a 0 -1 1\n"));
    assert(!load_text("a 0 1\nb 0 1 2\n") && !load_text("a 0 1\na 1 0\n") && !load_text("a\n") && load_text("a 1 0\n"));
    order[1] = order[0];
    assert(!ExpertSet::load(make_gguf({ 2, 4 }, order).get(), ""));
    assert(!ExpertSet::load(make_gguf({ 2, 4 }, rotated(0)).get(), ""));
    assert(!ExpertSet::load(make_gguf({ 2 }, rotated(0), 2).get(), ""));
}

static void test_s4_warm_up(const model & m) {
    ExpertSet set;
    set.n_expert = n_expert;
    for (int32_t row : { 0, 1, 2, 3 }) {
        set.order[row_name(row)] = rotated(row + 1);
    }
    // the best expert of each ranked row, the looped rows first
    std::vector<ExpertSet::Row> rows;
    for (int32_t row = 0; row < 5; ++row) {
        rows.push_back({ row, row_name(row), row == 2 || row == 3 ? 2 : 1 });
    }
    const auto keys = set.warm_order(rows, 6);
    assert((keys == std::vector<ExpertKey>{ { 2, 3 }, { 3, 4 }, { 0, 1 }, { 1, 2 }, { 2, 4 }, { 3, 5 } }));
    assert(set.warm_order(rows, 1000).size() == 4*n_expert);

    for (int32_t policy = 0; policy < 4; ++policy) {
        const auto c = m.cache(looped, 6, policy);
        assert(c.warm_up(set) == 6 && c.warm_up(set) == 6);
        assert((c.stats() == std::array<size_t, 3>{ 0, 0, 0 })); // not counted
        for (const auto & k : keys) {
            assert(c.slot_of(k.row, k.expert) < 6);
        }
        lookup(m, c, looped, 2, { 3, 4 });
        lookup(m, c, looped, 4, { 3, 4 });
        assert((c.stats() == std::array<size_t, 3>{ 4, 0, 0 }));
        if (policy < 2) {
            lookup(m, c, looped, 6, { 0 }); // replaces the warm expert of the lowest rank that was not used
            assert(c.slot_of(3, 5) == 6 && c.slot_of(1, 2) < 6);
        }
        run_trace(m, c, looped, 400); // the slots keep the right bytes
    }
    // rows that are not in the set stay out of the cache, and a set for another model is not used
    const auto c = m.cache(looped, 40);
    assert(c.warm_up(set) == 4*n_expert && c.slot_of(6, 0) == 40);
    set.n_expert = n_expert + 1;
    assert(m.cache(looped, 40).warm_up(set) == 0);
}

// The shared expert moves between the two passes of the MoE cache, unless it reads what the second pass computes
static void test_s6_hoist() {
    ggml_init_params params = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_tensor * inp    = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
    ggml_tensor * first  = ggml_neg(ctx.get(), inp);
    ggml_tensor * second = ggml_sqr(ctx.get(), first);
    ggml_tensor * merged = ggml_add(ctx.get(), first, second);
    ggml_tensor * up     = ggml_abs(ctx.get(), inp);
    ggml_tensor * shexp  = ggml_sqr(ctx.get(), up);
    auto order = [&](const std::vector<ggml_tensor *> & nodes) {
        return std::vector<ggml_tensor *>(ggml_graph_nodes(gf), ggml_graph_nodes(gf) + ggml_graph_n_nodes(gf)) == nodes;
    };
    ggml_build_forward_expand(gf, merged);
    ggml_build_forward_expand(gf, shexp);
    assert(order({ first, second, merged, up, shexp }));
    assert(graph_hoist(gf, 1, 3) && order({ first, up, shexp, second, merged }));

    ggml_tensor * reads = ggml_neg(ctx.get(), second);
    ggml_build_forward_expand(gf, reads);
    assert(!graph_hoist(gf, 3, 5) && order({ first, up, shexp, second, merged, reads }));
    assert(graph_hoist(gf, 4, 5) && order({ first, up, shexp, second, reads, merged }));

    ggml_tensor * view = ggml_view_1d(ctx.get(), merged, 4, 0);
    ggml_build_forward_expand(gf, view);
    assert(!graph_hoist(gf, 5, 6) && order({ first, up, shexp, second, reads, merged, view }));
    printf("S6 hoist: ok\n");
}

int main() {
    model m;
    test_s1_rows(m);
    test_s1_counters(m);
    test_s2_schedule(m);
    test_s2_prefetch(m);
    test_s3_store(m);
    test_s4_load();
    test_s4_warm_up(m);
    test_s6_hoist();
    printf("all lane 2A tests passed\n");
    return 0;
}
