#pragma once

// S1 of chonk v3.0: the identity of an expert. An expert belongs to a weight row, not to a layer of the graph,
// so two layers that share their weights also share the cached expert.

#include "../llama-moe-cache.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace chonk {

// One slot holds every tensor of an expert (up, gate, down), at the same slot index in each bank.
// So the runtime key has no tensor role. Roles only matter to ExpertStore reads.
struct ExpertKey {
    int32_t row    = -1; // canonical weight row: the il of the first layer that owns these weights
    int32_t expert = -1;

    bool valid() const { return row >= 0 && expert >= 0; }
    int32_t index(int32_t n_expert) const { return row*n_expert + expert; } // == moe_cache_lru::make_key
    static ExpertKey from_index(int32_t i, int32_t n_expert) { return { i / n_expert, i % n_expert }; }
    friend bool operator==(ExpertKey a, ExpertKey b) { return a.row == b.row && a.expert == b.expert; }
};

// Identity used while the rows are built. Pointers are valid within one process only.
struct WeightIdentity {
    int32_t device;
    std::vector<const ggml_tensor *> experts;
    std::vector<std::array<const ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    bool operator==(const WeightIdentity & o) const {
        return device == o.device && experts == o.experts && scales == o.scales;
    }
};

// Groups the layers of a graph by the weights they read.
class RowRegistry {
public:
    // The row of layer il: the first layer added with the same weights on the same device, else il itself.
    // So the layers that own weights keep their number, and the state indexed by layer keeps its shape.
    int32_t add(int32_t il, WeightIdentity id);
    size_t  size() const { return n_rows; } // distinct rows

private:
    std::unordered_map<const ggml_tensor *, std::vector<std::pair<int32_t, WeightIdentity>>> owners; // by first tensor
    size_t n_rows = 0;
};

} // namespace chonk
