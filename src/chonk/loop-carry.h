#pragma once

// Wave B1: LoopCarry configuration, cache keys, and OOM-safe auto-budget sizing.
// Runtime host-RAM caching is served by chonk::HostTier (src/chonk/host-tier.h).

#include "ggml-backend.h"
#include "visit-schedule.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace chonk {

struct LoopCarryConfig {
    // CHONK_LOOP_CARRY_MIB: 0 = off (default for clean A/B), >0 = explicit MiB, -1 = auto ("auto")
    int32_t budget_mib = 0;
    // CHONK_LOOP_CARRY_PINNED: 1 = prefer pinned host buffer (default), 0 = pageable RAM
    bool    pinned     = true;

    static LoopCarryConfig from_env();
};

// Keyed by exact host expert tensor slice: (weight pointer, expert index).
// Works with 3-tensor MoE (gate, up, down), 2-tensor MoE (gate_up, down),
// and partially pinned rows (e.g. GLM-5.4 row 35 where 2 of 3 tensors are pinned).
struct CarryKey {
    const ggml_tensor * weight = nullptr;
    int32_t             expert = -1;

    bool operator==(const CarryKey & o) const {
        return weight == o.weight && expert == o.expert;
    }
};

struct CarryKeyHash {
    size_t operator()(const CarryKey & k) const {
        const uint64_t h1 = std::hash<const void *>{}(k.weight);
        const uint64_t h2 = uint64_t(uint32_t(k.expert)) * 0x9e3779b185ebca87ULL;
        return size_t(h1 ^ (h2 + 0x9e3779b9ULL + (h1 << 6) + (h1 >> 2)));
    }
};

struct LoopCarry {
    struct RowDesc {
        int32_t phys_layer            = -1;
        size_t  unpinned_expert_bytes = 0; // sum of nb[2] across unpinned tensors of this row
        size_t  max_tensor_stride     = 0; // max nb[2] of any unpinned tensor in this row
        int32_t n_unpinned_tensors    = 0;
    };

    // Computes an OOM-safe auto budget from Cycle-1 unpinned demand and free host RAM
    // (preserves a 4 GiB OS margin; returns 0 if usable RAM < 512 MiB).
    static size_t compute_auto_budget(const std::vector<RowDesc> & unpinned_looped_rows,
            int32_t n_expert_used, size_t free_ram_bytes);
};

} // namespace chonk
