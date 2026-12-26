#include "chonk/visit-schedule.h"

#include "llama-model.h"

#include <array>

namespace chonk {

static bool test(const VisitSchedule::LayerTest & t, int32_t phys) {
    return !t || t(phys);
}

// empty if the bounds of a loop are valid, also for one cycle
static std::string check_bounds(int64_t n_phys, int64_t start, int64_t end, int64_t cycles) {
    if (n_phys < 1) {
        return "no layers";
    }
    if (cycles < 1) {
        return "loop_cycles < 1";
    }
    if (start < 0 || start >= end) {
        return "loop_start must be in [0, loop_end)";
    }
    if (end > n_phys) {
        return "loop_end > n_phys";
    }
    if (n_phys > LLAMA_MAX_LAYERS || cycles - 1 > (LLAMA_MAX_LAYERS - n_phys)/(end - start)) {
        return "more KV slots than LLAMA_MAX_LAYERS";
    }
    return "";
}

static void add(VisitSchedule & s, int32_t phys, int32_t cycle, const VisitSchedule::LayerTest & has_moe,
        const VisitSchedule::LayerTest & full_topk) {
    const int32_t v     = int32_t(s.steps.size());
    const int32_t width = s.loop_end - s.loop_start;
    int32_t src;
    if (cycle > 0) {
        src = s.steps[v - width].topk_source; // what the cycle before used, so always of the first cycle or earlier
    } else if (test(full_topk, phys)) {
        src = v;
    } else {
        src = v > 0 ? s.steps[v - 1].topk_source : -1;
    }
    const int32_t slot = cycle == 0 ? phys : s.n_phys + (cycle - 1)*width + phys - s.loop_start;
    s.steps.push_back({ phys, slot, cycle, src, test(has_moe, phys) });
}

VisitSchedule VisitSchedule::trivial(int32_t n_layer, const LayerTest & has_moe, const LayerTest & full_topk) {
    VisitSchedule s;
    s.n_phys = n_layer;
    for (int32_t il = 0; il < n_layer; ++il) {
        add(s, il, 0, has_moe, full_topk);
    }
    return s;
}

VisitSchedule VisitSchedule::from_loop(int32_t n_phys, int32_t loop_start, int32_t loop_end, int32_t loop_cycles,
        const LayerTest & has_moe, const LayerTest & full_topk) {
    VisitSchedule s;
    s.n_phys      = n_phys;
    s.loop_start  = loop_start;
    s.loop_end    = loop_end;
    s.loop_cycles = loop_cycles;
    if (!check_bounds(n_phys, loop_start, loop_end, loop_cycles).empty()) {
        return s;
    }
    for (int32_t p = 0; p < loop_start; ++p) {
        add(s, p, 0, has_moe, full_topk);
    }
    for (int32_t c = 0; c < loop_cycles; ++c) {
        for (int32_t p = loop_start; p < loop_end; ++p) {
            add(s, p, c, has_moe, full_topk);
        }
    }
    for (int32_t p = loop_end; p < n_phys; ++p) {
        add(s, p, 0, has_moe, full_topk);
    }
    return s;
}

VisitSchedule VisitSchedule::from_reuse(int32_t n_phys, const std::vector<uint32_t> & reuse,
        const LayerTest & has_moe, const LayerTest & full_topk) {
    if (reuse.empty()) {
        return trivial(n_phys, has_moe, full_topk);
    }
    const size_t width = std::find(reuse.begin() + 1, reuse.end(), reuse[0]) - reuse.begin();
    bool ok = reuse.size() % width == 0;
    for (size_t i = 0; i < reuse.size(); ++i) {
        ok = ok && reuse[i] == reuse[0] + i % width;
    }
    if (!ok) {
        VisitSchedule s;
        s.n_phys = n_phys;
        return s;
    }
    const int32_t start = int32_t(reuse[0]);
    return from_loop(n_phys, start, start + int32_t(width), int32_t(1 + reuse.size()/width), has_moe, full_topk);
}

VisitSchedule VisitSchedule::for_model(const llama_model & model) {
    const auto & hp     = model.hparams;
    const auto & layers = model.layers;
    const int32_t n     = int32_t(layers.size() - (model.layer_reuse.empty() ? 0 : hp.n_layer_nextn));

    // a slot that repeats a layer has a copy of all its tensors
    const auto owner = [&](int32_t il) {
        const auto key = [](const llama_layer & l) {
            return std::array<const ggml_tensor *, 4>{ l.attn_norm, l.ffn_norm, l.ffn_down, l.ffn_down_exps };
        };
        const auto k = key(layers[il]);
        for (int32_t j = 0; j < il && k != decltype(k){}; ++j) {
            if (key(layers[j]) == k) {
                return j;
            }
        }
        return il;
    };
    std::vector<uint32_t> reuse;
    int32_t n_phys = n;
    for (; n_phys > 0 && owner(n_phys - 1) != n_phys - 1; --n_phys) {
        reuse.insert(reuse.begin(), uint32_t(owner(n_phys - 1)));
    }

    // NemoChonk has an indexer on each attention layer and does not set the flags
    const int32_t n_main = std::min(n_phys, int32_t(hp.n_layer()));
    bool flags = false;
    for (int32_t il = 0; il < n_main; ++il) {
        flags = flags || hp.is_indexer_full(il);
    }
    const auto full_topk = [&](int32_t il) {
        return hp.indexer_top_k > 0 && il < n_main && (flags ? hp.is_indexer_full(il) : layers[il].indexer_attn_k != nullptr);
    };
    const auto has_moe = [&](int32_t il) { return layers[il].ffn_up_exps || layers[il].ffn_gate_up_exps; };

    auto s = from_reuse(n_phys, reuse, has_moe, full_topk);
    // layers that are shared in another way run in the order of their slots
    return s.validate().empty() ? s : trivial(n, has_moe, full_topk);
}

std::string VisitSchedule::validate() const {
    const bool loop = loop_start != 0 || loop_end != 0 || loop_cycles != 1;
    const auto err  = loop ? check_bounds(n_phys, loop_start, loop_end, loop_cycles) : check_bounds(n_phys, 0, 1, 1);
    if (!err.empty()) {
        return err;
    }
    const int32_t n = int32_t(steps.size());
    if (n != n_phys + (loop_cycles - 1)*(loop_end - loop_start)) {
        return "the number of visits is not n_phys + (loop_cycles - 1)*(loop_end - loop_start)";
    }
    std::vector<bool> slots(n), phys(n_phys);
    for (int32_t v = 0; v < n; ++v) {
        const auto & s  = steps[v];
        const auto at = "visit " + std::to_string(v) + ": ";
        if (s.kv_slot < 0 || s.kv_slot >= n || slots[s.kv_slot]) {
            return at + "KV slot out of range or used twice";
        }
        if (s.phys_layer < 0 || s.phys_layer >= n_phys) {
            return at + "physical layer out of range";
        }
        if (s.topk_source < -1 || s.topk_source > v || (s.topk_source >= 0 && steps[s.topk_source].topk_source != s.topk_source)) {
            return at + "the source of the top-k is not an earlier visit that computes it";
        }
        slots[s.kv_slot]   = true;
        phys[s.phys_layer] = true;
    }
    const auto missing = std::find(phys.begin(), phys.end(), false);
    if (missing != phys.end()) {
        return "layer " + std::to_string(missing - phys.begin()) + " is never visited";
    }
    return "";
}

} // namespace chonk
