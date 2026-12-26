#pragma once

// S4 of chonk v3.0: the importance order of the experts of each row, from the GGUF keys chonk.expert_set.*
// An order only decides which experts are copied to empty slots first. It never changes a result.

#include "expert-key.h"
#include "gguf.h"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace chonk {

// The rows are named by their first expert tensor, never by a layer number.
struct ExpertSet {
    int32_t n_expert = 0;
    std::unordered_map<std::string, std::vector<int32_t>> order; // a permutation, most important first
    std::unordered_map<std::string, std::vector<float>>   mass;  // optional normalized p(rank) >= 0 aligned with order

    // The sidecar is a GGUF file with the same keys, a CHONK_ROUTE_TRACE file, or text with a tensor name and its experts per row:
    //   blk.3.ffn_up_exps.weight 5 0 2 ...
    //   blk.3.ffn_up_exps.weight 5=120 0=45 2=10 ...
    // {}[],:" count as spaces, so a flat JSON object of arrays is read the same way. # starts a comment.
    // Sidecar first, then the model's own keys. nullopt: none. A malformed set logs the reason and is ignored.
    static std::optional<ExpertSet> load(const gguf_context * model, const std::string & sidecar);

    // MoE-CORE coding hot-set loader (CHONK_MOE_CORE_SET=<path>):
    // Accepts any full ExpertSet (GGUF, CHONK_ROUTE_TRACE, or full permutation text) OR a compact partial
    // top-K hot-set listing only the hottest experts per row (e.g. "blk.3.ffn_up_exps.weight 5 12 42" or
    // "blk.3.ffn_up_exps.weight 5=120 12=80"). Unlisted experts are appended in ascending order with 0 weight.
    static std::optional<ExpertSet> load_core_set(const std::string & path, int32_t n_expert_hint = 0);

    std::vector<int32_t> order_of(const std::string & tensor) const; // 0, 1, 2, ... if the set does not rank the row
    const std::vector<float> * mass_of(const std::string & tensor) const; // nullptr if the row has no mass data
    bool has_mass() const { return !mass.empty(); }

    struct Row {
        int32_t     row;
        std::string tensor;
        int32_t     visit_weight;
    };
    // The first n_slots experts to copy to an empty cache: the best expert of each ranked row, then the second best...
    // The rows that are visited more often come first within a rank.
    std::vector<ExpertKey> warm_order(std::vector<Row> rows, size_t n_slots) const;
};

} // namespace chonk
