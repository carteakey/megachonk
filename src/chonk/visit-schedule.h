#pragma once

// S2 of chonk v3.0: the order in which the graph visits the layers. A looped model visits a layer more than once.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct llama_model;

namespace chonk {

struct VisitStep {
    int32_t phys_layer  = -1; // weights and hparams
    int32_t kv_slot     = -1; // the graph's il: KV cache, recurrent state, tensor names
    int32_t cycle       = 0;
    int32_t topk_source = -1; // visit whose DSA top-k this visit uses. Itself: computes it. -1: no DSA
    bool    has_moe     = false;
};

struct VisitSchedule {
    using LayerTest = std::function<bool(int32_t phys)>; // empty: true for each layer

    std::vector<VisitStep> steps; // in execution order
    int32_t n_phys = 0;

    // the layers [loop_start, loop_end) run loop_cycles times in a row. No loop: 0, 0, 1
    int32_t loop_start  = 0;
    int32_t loop_end    = 0;
    int32_t loop_cycles = 1;

    // full_topk: the layer computes its own DSA top-k, the others use the last one computed before them.

    // each layer once, in the order of their numbers
    static VisitSchedule trivial(int32_t n_layer, const LayerTest & has_moe = {}, const LayerTest & full_topk = {});

    // The layers before the loop, the cycles, the layers after it. The first cycle uses the KV slots of its layers, the
    // others have theirs after the n_phys layers. No steps if the bounds are invalid, validate() tells why.
    static VisitSchedule from_loop(int32_t n_phys, int32_t loop_start, int32_t loop_end, int32_t loop_cycles,
            const LayerTest & has_moe = {}, const LayerTest & full_topk = {});

    // The same from the layers whose weights the KV slots n_phys, n_phys + 1, ... repeat (layer_reuse of GLM-5.4).
    // No steps if they are not the cycles of one loop.
    static VisitSchedule from_reuse(int32_t n_phys, const std::vector<uint32_t> & reuse,
            const LayerTest & has_moe = {}, const LayerTest & full_topk = {});

    // The schedule of a loaded model. The loop is read from the slots that share their weights, so it needs no names of
    // architectures or metadata keys. The nextn layers are the last visits, their graphs run on their own. Behind the
    // slots of a loop they are not visits: their KV slots follow those of the loop.
    static VisitSchedule for_model(const llama_model & model);

    size_t size() const { return steps.size(); }
    const VisitStep & operator[](size_t v) const { return steps[v]; }
    const VisitStep & step(size_t v) const { return steps.at(v); }

    // first MoE visit after v, or -1
    int32_t next_moe(int32_t v) const {
        for (size_t i = size_t(v + 1); i < steps.size(); ++i) {
            if (steps[i].has_moe) {
                return int32_t(i);
            }
        }
        return -1;
    }

    // number of visits of a physical layer: 2 for a looped layer
    int32_t visit_weight(int32_t phys) const {
        return int32_t(std::count_if(steps.begin(), steps.end(),
            [=](const VisitStep & s) { return s.phys_layer == phys; }));
    }

    bool trivial() const { return int32_t(steps.size()) == n_phys; }
    bool is_looped() const { return int32_t(steps.size()) > n_phys; }

    std::string validate() const; // empty if valid, else the first broken rule
};

} // namespace chonk
