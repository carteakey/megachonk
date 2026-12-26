#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace chonk {

enum class RouteMutator { None, CacheBias, Psr, CoPrune };

inline RouteMutator route_mutator(bool bias, bool psr, bool coprune = false) {
    return bias    ? RouteMutator::CacheBias
         : coprune ? RouteMutator::CoPrune
         : psr     ? RouteMutator::Psr
                   : RouteMutator::None;
}

inline bool allow_ostinato(RouteMutator mutator) {
    return mutator == RouteMutator::None;
}


// One slot budget per MoE cache group. Recomputed after every pin, unpin,
// cycle-pin, cycle-unpin, fill, and eviction. Never cached across those events.
struct AeonsBudget {
    int32_t n_slots        = 0;
    int32_t n_filled       = 0;
    int32_t n_pinned       = 0; // Ostinato SLOT_PINNED
    int32_t n_cycle_pinned = 0; // C1 protect, still resident, not Ostinato
    int32_t dyn_floor      = 0; // Ostinato floor; hard minimum unprotected dyn slots
    int32_t pin_budget     = 0; // Ostinato ceiling

    // Host RAM, process-wide, bytes.
    size_t host_margin_bytes      = 4 * GiB;
    size_t host_pin_limit_bytes   = 0; // CHONK_PIN_BUDGET_GIB or ram_total/2 - margin
    size_t host_copy_bytes        = 0; // HostCopyPlan committed CUDA_Host copies
    size_t expert_store_pin_bytes = 0; // ExpertStore mmap pins
    size_t loop_carry_bytes       = 0; // LoopCarry pool (pinned or pageable)
    size_t host_ram_free_bytes    = 0; // sampled, Windows WDDM-corrected

    int32_t n_dyn() const {
        return std::max<int32_t>(0, n_slots - n_pinned);
    }

    // Unprotected dynamic slots. This is the only admit/victim capacity.
    int32_t n_dyn_free() const {
        return std::max<int32_t>(0, n_slots - n_pinned - n_cycle_pinned);
    }

    bool dyn_floor_ok() const {
        return n_dyn_free() >= dyn_floor;
    }

    bool can_ostinato_pin() const {
        return n_pinned < pin_budget && n_dyn_free() > dyn_floor;
    }

    bool can_cycle_pin() const {
        return n_dyn_free() > dyn_floor;
    }

    static size_t deferred_registration(size_t before, size_t after, size_t bytes) {
        return subtract(bytes, subtract(before, after));
    }

    size_t host_committed() const {
        return host_copy_bytes + expert_store_pin_bytes + loop_carry_bytes;
    }

    size_t host_remain() const {
        const size_t margin = (std::max)(4 * GiB, host_margin_bytes);
        return (std::min)(subtract(host_pin_limit_bytes, host_committed()), subtract(host_ram_free_bytes, margin));
    }

    static constexpr size_t GiB = size_t(1) << 30;
    static size_t subtract(size_t a, size_t b) {
        return a > b ? a - b : 0;
    }

    // Reserve before registration. Actual loop rows are known only after schedule setup.
    size_t carry_reservation(int32_t mib) const {
        if (mib < 0) {
            const size_t usable = subtract(host_ram_free_bytes, (std::max)(4 * GiB, host_margin_bytes));
            return usable < GiB / 2 ? 0 : loop_carry_request((std::min)(2 * GiB, usable / 2));
        }
        return loop_carry_request(size_t(mib) << 20);
    }

    size_t pin_remaining(int32_t mib) const {
        return host_remain() - carry_reservation(mib);
    }

    size_t loop_carry_request(size_t want_bytes) const {
        return (std::min)(want_bytes, host_remain());
    }

    // Wave C1: Unified HostTier reservation and ExpertStore::pin handoff.
    // Returns bytes reserved for dynamic HostTier (clamped strictly to host_remain(), preserving >= 4 GiB OS margin).
    // Sets skip_static_pin_out = true when ExpertStore::pin should yield the full host pin budget to dynamic HostTier:
    // - host_tier_mib < 0 ("auto"): if model spills to NVMe (total_unpinned_bytes > host_ram_free_bytes or force_direct_io),
    //   claim 100% of host_remain() for HostTier and skip static pinning (unless static_pin == 1); else return 0 so
    //   ExpertStore::pin pins in place.
    // - host_tier_mib > 0 (explicit MiB): reserve min(host_tier_mib MiB, host_remain()).
    //   If static_pin == 0, or (static_pin < 0 && reserve >= 4 GiB), skip static pinning; else let ExpertStore::pin use remainder.
    size_t host_tier_reservation(int32_t host_tier_mib, size_t total_unpinned_bytes,
            bool is_looped, int32_t static_pin, bool force_direct_io, bool & skip_static_pin_out) const {
        skip_static_pin_out = false;
        if (host_tier_mib == 0) {
            return 0;
        }
        const size_t avail = host_remain();
        if (avail == 0) {
            return 0;
        }
        if (host_tier_mib < 0) {
            const bool nvme_spill = force_direct_io || (total_unpinned_bytes > host_ram_free_bytes);
            if (nvme_spill) {
                skip_static_pin_out = (static_pin != 1);
                return avail;
            }
            if (is_looped) {
                return carry_reservation(-1);
            }
            return 0;
        }
        const size_t want    = size_t(host_tier_mib) << 20;
        const size_t reserve = (std::min)(want, avail);
        const bool large     = reserve >= 4 * GiB;
        if (static_pin == 0 || (static_pin < 0 && large)) {
            skip_static_pin_out = true;
        }
        return reserve;
    }
};

// One fill may span multiple weights and coalesced reads. Any direct slice wins.
enum class FillSource : uint8_t { Host, Carry, Nvme };

inline void mark_direct_slices(FillSource * sources, size_t stride, size_t offset, size_t bytes) {
    if (sources && bytes && stride) {
        for (size_t e = offset / stride; e <= (offset + bytes - 1) / stride; ++e) {
            sources[e] = FillSource::Nvme;
        }
    }
}

struct AeonsAccounting {
    uint64_t lookups              = 0;
    uint64_t vram_hits            = 0;
    uint64_t vram_miss_h2d_host   = 0; // fill from pinned/pageable host, not NVMe
    uint64_t vram_miss_h2d_carry  = 0; // fill from LoopCarry, NVMe skipped
    uint64_t vram_miss_nvme       = 0; // fill that issued direct I/O
    uint64_t cpu_misses           = 0;
    uint64_t h2d_bytes            = 0; // all VRAM fills, including carry hits
    uint64_t nvme_bytes           = 0; // bytes actually read from SSD
    uint64_t carry_saved_bytes    = 0; // NVMe bytes skipped by LoopCarry
    uint64_t psr_calls            = 0;
    uint64_t psr_replaced         = 0;
    uint64_t psr_bytes_saved_est  = 0;
    uint64_t coprune_calls           = 0;
    uint64_t coprune_pruned          = 0;
    uint64_t coprune_slots_zeroed    = 0;
    uint64_t coprune_nvme_pruned     = 0;
    uint64_t coprune_bytes_saved_est = 0;
    uint64_t ostinato_pin_hits    = 0;
    uint64_t cycle_pin_c2_hits    = 0;
    uint64_t cycle_pin_broken     = 0; // C1 protect evicted before C2
    uint64_t dyn_floor_rejects    = 0; // cycle-pin refused to keep dyn_floor
    uint64_t hybrid_cpu_routed    = 0; // CHONK_HYBRID_MULT_SPLIT: RAM misses routed to CPU DDR5 pool (m < min_gpu_mult)
    uint64_t hybrid_gpu_routed    = 0; // CHONK_HYBRID_MULT_SPLIT: RAM misses streamed to GPU PCIe (m >= min_gpu_mult or cap overflow)

    void fill(FillSource source) {
        if (source == FillSource::Nvme) {
            ++vram_miss_nvme;
        } else if (source == FillSource::Carry) {
            ++vram_miss_h2d_carry;
        } else {
            ++vram_miss_h2d_host;
        }
    }

    uint64_t gpu_fills() const {
        return vram_miss_h2d_host + vram_miss_h2d_carry + vram_miss_nvme;
    }

    uint64_t misses() const {
        return gpu_fills() + cpu_misses;
    }

    double vram_hit_rate() const {
        const uint64_t n = vram_hits + misses();
        return n ? double(vram_hits) / double(n) : 0.0;
    }

    // Fraction of GPU fills that still paid NVMe. DraftPolicy uses this,
    // not a reader-alive boolean.
    double nvme_fill_frac() const {
        const uint64_t f = gpu_fills();
        return f ? double(vram_miss_nvme) / double(f) : 0.0;
    }

    double carry_fill_frac() const {
        const uint64_t f = gpu_fills();
        return f ? double(vram_miss_h2d_carry) / double(f) : 0.0;
    }
};

struct AeonsDraftObservation {
    uint64_t delta_vram_hits           = 0;
    uint64_t delta_miss_h2d_host       = 0;
    uint64_t delta_miss_h2d_carry      = 0;
    uint64_t delta_miss_nvme           = 0;
    uint64_t delta_h2d_bytes           = 0;
    uint64_t delta_nvme_bytes          = 0;
    uint64_t delta_psr_replaced        = 0;
    int32_t  verified_rows             = 1;
    bool     valid                     = false;

    uint64_t gpu_fills_after_psr() const {
        return delta_miss_h2d_host + delta_miss_h2d_carry + delta_miss_nvme;
    }

    uint64_t gpu_fills_before_psr() const {
        return gpu_fills_after_psr() + delta_psr_replaced;
    }
};

} // namespace chonk
