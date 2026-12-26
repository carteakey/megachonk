// Lane 2B of chonk v3.0: the visit schedule of trivial and looped models, and the stages of the sweep that walk it.
// No model file, no GPU.

#include "chonk/expert-set.h"
#include "chonk/visit-schedule.h"
#include "chonk/chonk-prefill.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <functional>
#include <memory>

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

static std::vector<int32_t> field(const VisitSchedule & s, int32_t VisitStep::* f) {
    std::vector<int32_t> res;
    for (const auto & step : s.steps) {
        res.push_back(step.*f);
    }
    return res;
}

// a MoE cache for the KV slots of the schedule: slots of the same layer share their weights
struct slots_cache {
    ggml_backend_ptr backend { ggml_backend_cpu_init() };
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    llama_test_moe_rows rows;

    explicit slots_cache(const VisitSchedule & s) : ctx(ggml_init({ size_t(2*s.n_phys + 2)*ggml_tensor_overhead(), nullptr, true })) {
        std::vector<std::vector<ggml_tensor *>> phys, slots(s.size());
        for (int32_t il = 0; il < s.n_phys; ++il) {
            phys.push_back({ ggml_new_tensor_3d(ctx.get(), GGML_TYPE_MXFP4, 64, 2, 8), ggml_new_tensor_3d(ctx.get(), GGML_TYPE_MXFP4, 32, 4, 8) });
            ggml_format_name(phys.back()[0], "blk.%d.ffn_up_exps.weight", il);
        }
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        ggml_backend_buffer_clear(buf.get(), 0);
        for (const auto & step : s.steps) {
            slots[step.kv_slot] = phys[step.phys_layer];
        }
        rows = llama_test_make_moe_rows(backend.get(), slots, 16, 0);
    }
};

static void test_trivial() {
    const auto s = VisitSchedule::trivial(40);
    assert(s.validate().empty() && s.size() == 40 && s.n_phys == 40 && !s.is_looped() && s.trivial());
    for (int32_t v = 0; v < 40; ++v) {
        const auto & step = s.step(v);
        assert(step.phys_layer == v && step.kv_slot == v && step.cycle == 0 && step.topk_source == v && step.has_moe);
        assert(s.visit_weight(v) == 1 && s.next_moe(v) == (v < 39 ? v + 1 : -1));
    }
    assert(s.visit_weight(40) == 0);

    slots_cache c(s);
    const auto before = c.rows.prefill();
    assert(c.rows.set_schedule(s) && c.rows.prefill() == before && before == field(s, &VisitStep::kv_slot));

    // the sweep: embeddings, layers 0 to 39, output, as the loop over il did
    for (int il = -1; il <= 40; ++il) {
        const auto stage = chonk_pp::sweep_stage_at(s, il);
        assert(stage.il == il && stage.head == (il == 40) && stage.phys == (il < 40 ? il : -1));
    }
}

static void test_glm(int32_t start, int32_t end) {
    const auto s = VisitSchedule::from_loop(78, start, end, 2);
    assert(s.validate().empty() && s.size() == 106 && s.n_phys == 78 && s.is_looped() && !s.trivial());

    int32_t v = 0;
    const auto expect = [&](int32_t phys, int32_t slot, int32_t cycle, int32_t src) {
        const auto & step = s.step(v);
        assert(step.phys_layer == phys && step.kv_slot == slot && step.cycle == cycle && step.topk_source == src);
        const auto stage = chonk_pp::sweep_stage_at(s, v++);
        assert(stage.il == slot && stage.phys == phys && !stage.head);
    };
    for (int32_t p = 0;     p < end; ++p) { expect(p, p, 0, p); }
    for (int32_t p = start; p < end; ++p) { expect(p, 78 + p - start, 1, p); }
    for (int32_t p = end;   p < 78;  ++p) { expect(p, p, 0, v); }
    assert(v == 106);
    const auto head = chonk_pp::sweep_stage_at(s, 106);
    assert(head.head && head.il == 106 && head.phys == -1);

    // the boundaries: into the second cycle, and out of it
    assert(s[end - 1].phys_layer == end - 1 && s[end].phys_layer == start && s[end].kv_slot == 78);
    assert(s[end + 27].kv_slot == 105 && s[end + 28].phys_layer == end && s[end + 28].kv_slot == end);
    for (int32_t p = 0; p < 78; ++p) {
        assert(s.visit_weight(p) == (p >= start && p < end ? 2 : 1));
    }

    // the same from the list that the loader of GLM-5.4 makes
    std::vector<uint32_t> reuse;
    for (int32_t p = start; p < end; ++p) {
        reuse.push_back(p);
    }
    const auto r = VisitSchedule::from_reuse(78, reuse);
    assert(r.validate().empty() && r.loop_start == start && r.loop_end == end && r.loop_cycles == 2);
    assert(field(r, &VisitStep::kv_slot) == field(s, &VisitStep::kv_slot));

    // Layers 0 to 2 are dense, each 4th layer computes the top-k. The second cycle uses the top-k of the first one, and
    // so do the layers behind the loop until the next one that computes it.
    const auto sparse = VisitSchedule::from_loop(78, start, end, 2, [](int32_t p) { return p >= 3; }, [](int32_t p) { return p % 4 == 0; });
    assert(sparse.validate().empty());
    int32_t last = -1;
    for (v = 0; v < 106; ++v) {
        const auto & step = sparse[v];
        if (step.cycle == 0 && step.phys_layer % 4 == 0) {
            last = v;
        }
        assert(step.has_moe == (step.phys_layer >= 3));
        assert(step.topk_source == (step.cycle == 1 ? sparse[v - 28].topk_source : last));
    }
    assert(sparse.next_moe(-1) == 3);
    if (start < 3) { // [2, 30) has a dense layer, the visit after the boundary is not a MoE one
        assert(!sparse[30].has_moe && sparse.next_moe(29) == 31);
    }

    slots_cache c(s);
    assert(c.rows.n_rows == 78 && c.rows.set_schedule(s) && c.rows.prefill() == field(s, &VisitStep::kv_slot));
}

static void test_toy() {
    const auto s = VisitSchedule::from_loop(5, 2, 4, 2);
    assert(s.validate().empty());
    assert((field(s, &VisitStep::phys_layer)  == std::vector<int32_t>{ 0, 1, 2, 3, 2, 3, 4 }));
    assert((field(s, &VisitStep::kv_slot)     == std::vector<int32_t>{ 0, 1, 2, 3, 5, 6, 4 }));
    assert((field(s, &VisitStep::topk_source) == std::vector<int32_t>{ 0, 1, 2, 3, 2, 3, 6 }));
    slots_cache c(s);
    assert(c.rows.set_schedule(s));
    assert((c.rows.prefill() == std::vector<int32_t>{ 0, 1, 2, 3, 5, 6, 4 }));
    const std::vector<int32_t> next = { 1, 2, 3, 2, 3, 4, -1 };
    for (int32_t v = 0; v < 7; ++v) {
        assert(c.rows.lookup(s[v].kv_slot, { v }) && c.rows.next_row() == next[v]);
    }

    const auto three = VisitSchedule::from_loop(5, 2, 4, 3);
    assert(three.validate().empty() && three.visit_weight(3) == 3);
    assert((field(three, &VisitStep::phys_layer)  == std::vector<int32_t>{ 0, 1, 2, 3, 2, 3, 2, 3, 4 }));
    assert((field(three, &VisitStep::kv_slot)     == std::vector<int32_t>{ 0, 1, 2, 3, 5, 6, 7, 8, 4 }));
    assert((field(three, &VisitStep::topk_source) == std::vector<int32_t>{ 0, 1, 2, 3, 2, 3, 2, 3, 8 }));
    // the whole model is the loop
    assert((field(VisitSchedule::from_loop(2, 0, 2, 2), &VisitStep::kv_slot) == std::vector<int32_t>{ 0, 1, 2, 3 }));
    const auto one = VisitSchedule::from_loop(5, 2, 4, 1);
    assert(one.validate().empty() && one.trivial() && !one.is_looped());
}

static void test_invalid() {
    const auto error = [](int32_t n, int32_t start, int32_t end, int32_t cycles) {
        const auto s = VisitSchedule::from_loop(n, start, end, cycles);
        assert(s.steps.empty());
        return s.validate();
    };
    assert(error(78, 30, 30, 2).find("loop_start") == 0);
    assert(error(78, 31, 30, 2).find("loop_start") == 0);
    assert(error(78, -1, 30, 2).find("loop_start") == 0);
    assert(error(78, 54, 79, 2).find("loop_end")   == 0);
    assert(error(78, 2, 30, 0).find("loop_cycles") == 0);
    assert(error(78, 2, 30, -5).find("loop_cycles") == 0);
    assert(!error(0, 0, 1, 2).empty() && !error(78, 2, 30, 1 << 30).empty() && !error(LLAMA_MAX_LAYERS, 0, 1, 2).empty());
    assert(!VisitSchedule().validate().empty() && !VisitSchedule::trivial(0).validate().empty());
    for (const std::vector<uint32_t> & reuse : { std::vector<uint32_t>{ 2, 4 }, { 3, 2 }, { 2, 3, 2 }, { 4, 5 } }) {
        assert(!VisitSchedule::from_reuse(5, reuse).validate().empty());
    }

    const auto broken = [](const std::function<void(VisitSchedule &)> & f) {
        auto s = VisitSchedule::from_loop(5, 2, 4, 2);
        f(s);
        return !s.validate().empty();
    };
    assert(!broken([](VisitSchedule &) {}));
    assert(broken([](VisitSchedule & s) { s.steps.pop_back(); }));
    assert(broken([](VisitSchedule & s) { s.steps[4].kv_slot = 2; }));
    assert(broken([](VisitSchedule & s) { s.steps[4].kv_slot = 7; }));
    assert(broken([](VisitSchedule & s) { s.steps[6].phys_layer = 5; }));
    assert(broken([](VisitSchedule & s) { s.steps[6].phys_layer = 3; }));  // layer 4 is never visited
    assert(broken([](VisitSchedule & s) { s.steps[2].topk_source = 4; })); // a later visit
    assert(broken([](VisitSchedule & s) { s.steps[6].topk_source = 4; })); // does not compute it
    assert(broken([](VisitSchedule & s) { s.loop_end = 6; }));
}

static void test_for_model() {
    ggml_context_ptr ctx { ggml_init({ 512*ggml_tensor_overhead(), nullptr, true }) };
    const auto tensor = [&] { return ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1); };
    const auto make = [&](int32_t n_phys, const std::vector<uint32_t> & reuse, uint32_t n_nextn) {
        std::unique_ptr<llama_model> m(llama_model_create(LLM_ARCH_INKLING2_LOOP, llama_model_default_params()));
        m->layers.resize(n_phys);
        for (int32_t il = 0; il < n_phys; ++il) {
            auto & l = m->layers[il];
            l.attn_norm = tensor();
            (il < 1 ? l.ffn_down : il % 2 ? l.ffn_up_exps : l.ffn_gate_up_exps) = tensor(); // layer 0 is dense
        }
        for (uint32_t phys : reuse) {
            const auto l = m->layers[phys];
            m->layers.push_back(l);
        }
        m->hparams.n_layer_all   = m->layers.size();
        m->hparams.n_layer_nextn = n_nextn;
        m->hparams.is_indexer_full_impl.fill(0);
        return m;
    };
    const auto steps = [](const VisitSchedule & s) {
        assert(s.validate().empty());
        return field(s, &VisitStep::phys_layer);
    };

    auto m = make(5, {}, 0);
    auto s = VisitSchedule::for_model(*m);
    assert((steps(s) == std::vector<int32_t>{ 0, 1, 2, 3, 4 }) && !s.is_looped());
    for (int32_t v = 0; v < 5; ++v) {
        assert(s[v].topk_source == -1 && s[v].has_moe == (v > 0));
    }
    // no flags, each layer with an indexer computes the top-k (NemoChonk)
    m->hparams.indexer_top_k = 2048;
    m->layers[1].indexer_attn_k = tensor();
    m->layers[3].indexer_attn_k = tensor();
    assert((field(VisitSchedule::for_model(*m), &VisitStep::topk_source) == std::vector<int32_t>{ -1, 1, 1, 3, 3 }));
    // the flags come first (GLM)
    m->hparams.is_indexer_full_impl[0] = m->hparams.is_indexer_full_impl[3] = 1;
    assert((field(VisitSchedule::for_model(*m), &VisitStep::topk_source) == std::vector<int32_t>{ 0, 0, 0, 3, 3 }));

    // the nextn layers have no flags, and they are visits as in the default schedule of the cache
    m = make(5, {}, 1);
    s = VisitSchedule::for_model(*m);
    assert((steps(s) == std::vector<int32_t>{ 0, 1, 2, 3, 4 }) && !s.is_looped());

    m = make(5, { 2, 3 }, 0);
    s = VisitSchedule::for_model(*m);
    assert((steps(s) == std::vector<int32_t>{ 0, 1, 2, 3, 2, 3, 4 }) && s.is_looped() && s.loop_start == 2 && s.loop_end == 4);
    assert((field(s, &VisitStep::kv_slot) == std::vector<int32_t>{ 0, 1, 2, 3, 5, 6, 4 }));
    s = VisitSchedule::for_model(*make(5, { 2, 3, 2, 3 }, 0));
    assert(s.validate().empty() && s.loop_cycles == 3);
    // GLM-5.4: both ranges
    for (int32_t start : { 2, 26 }) {
        std::vector<uint32_t> reuse;
        for (int32_t p = start; p < start + 28; ++p) {
            reuse.push_back(p);
        }
        s = VisitSchedule::for_model(*make(78, reuse, 0));
        assert(steps(s) == field(VisitSchedule::from_loop(78, start, start + 28, 2), &VisitStep::phys_layer));
    }
    // not a loop: the order of the slots
    s = VisitSchedule::for_model(*make(5, { 3, 1 }, 0));
    assert(s.validate().empty() && s.size() == 7 && !s.is_looped());
}

int main() {
    test_trivial();
    test_glm(2, 30);
    test_glm(26, 54);
    test_toy();
    test_invalid();
    test_for_model();
    printf("all lane 2B tests passed\n");
    return 0;
}
