#pragma once

// Wave C1: Unified dynamic per-expert HostTier NVMe-read cache (--moe-cache-host-mib / CHONK_HOST_TIER_MIB).
// Generalizes LoopCarry into a 2-size-class (up to 4 classes) chunked host-RAM slab cache with
// zero D2H PCIe traffic, S3-FIFO (default) / ClassLRU / LRU eviction, phase-aware scan resistance,
// epoch-guarded async H2D safety, and automatic chunked pinned -> pageable fallback.

#include "ggml-backend.h"
#include "hopt-belady.h"
#include "loop-carry.h"
#include "visit-schedule.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace chonk {

enum class HostTierPolicy : uint8_t {
    S3Fifo   = 0,
    ClassLru = 1,
    Lru      = 2,
};

inline const char * host_tier_policy_name(HostTierPolicy p) {
    switch (p) {
        case HostTierPolicy::S3Fifo:   return "s3fifo";
        case HostTierPolicy::ClassLru: return "class_lru";
        case HostTierPolicy::Lru:      return "lru";
    }
    return "s3fifo";
}

struct HostTierConfig {
    // CHONK_HOST_TIER_MIB: 0 = off (default), >0 = explicit MiB, -1 = "auto"
    int32_t        budget_mib = 0;
    // CHONK_HOST_TIER_POLICY: s3fifo (default) | class_lru | lru
    HostTierPolicy policy     = HostTierPolicy::S3Fifo;
    // CHONK_HOST_TIER_PINNED: 1 = prefer chunked pinned RAM with pageable fallback (default), 0 = pageable only
    bool           pinned     = true;
    // CHONK_HOST_TIER_STATIC_PIN: -1 = auto (0 when HostTier active & >= 4096 MiB or auto-spilling; 1 when small),
    //                             0 = skip ExpertStore::pin, 1 = let ExpertStore::pin use remainder after HostTier
    int32_t        static_pin       = -1;
    // CHONK_LOOP_SLOT_WEIGHT: 1.0 = off (default, bit-exact baseline); > 1.0 (e.g. 1.75) weights looped middle layers
    //                         (visit_weight >= 2) higher in S3-FIFO/ClassLRU/LRU retention so they retain 1.5-2x more slots.
    float          loop_slot_weight = 1.0f;
    // CHONK_MOE_CORE_SET: optional path to coding hot-set (MoE-CORE) for warm-seeding into HostTier / ExpertSet.
    std::string    core_set_path;

    static HostTierConfig from_env();
};

struct HostTierStats {
    size_t         budget_bytes      = 0;
    size_t         used_bytes        = 0;
    size_t         pinned_bytes      = 0;
    size_t         pageable_bytes    = 0;
    size_t         max_slot_stride   = 0;
    size_t         n_slots           = 0;
    size_t         n_valid           = 0;
    size_t         n_classes         = 0;
    size_t         n_chunks          = 0;
    size_t         n_pinned_chunks   = 0;
    size_t         n_pageable_chunks = 0;
    size_t         n_rows_admit      = 0;
    bool           is_pinned         = false;
    bool           looped_only       = false;
    HostTierPolicy policy            = HostTierPolicy::S3Fifo;
    uint64_t       lookups           = 0;
    uint64_t       hits              = 0;
    uint64_t       misses            = 0;
    uint64_t       c2_hits           = 0;
    uint64_t       stages            = 0;
    uint64_t       stage_aborts      = 0;
    uint64_t       stage_full        = 0;
    uint64_t       inserts           = 0;
    uint64_t       evictions         = 0;
    uint64_t       ghost_hits        = 0;
    uint64_t       invalidations     = 0;
    uint64_t       saved_bytes       = 0;
    uint64_t       c2_saved_bytes    = 0;
    uint64_t       warm_seeded       = 0;
    float          loop_slot_weight  = 1.0f;
};

struct HostTierOptions {
    static constexpr size_t kDefaultChunkBytes = 64ull * 1024ull * 1024ull; // 64 MiB chunks (WDDM-safe)
    static constexpr size_t kDefaultOsMargin   = 4ull * 1024ull * 1024ull * 1024ull; // 4 GiB OS margin

    HostTierPolicy          policy            = HostTierPolicy::S3Fifo;
    bool                    force_looped_only = false; // preserve legacy CHONK_LOOP_CARRY_MIB looped-only mode
    size_t                  chunk_bytes       = kDefaultChunkBytes;
    size_t                  os_margin_bytes   = kDefaultOsMargin;
    std::function<size_t()> free_ram_fn       = nullptr; // optional live OS free-RAM sampler before pinned chunks
    int32_t                 n_expert          = 0;       // optional expert dimension for O(1) flat residency counter
    float                   loop_slot_weight  = 1.0f;    // CHONK_LOOP_SLOT_WEIGHT (1.0 = off, e.g. 1.75 = 1.5-2x looped retention)
};

class HostTier {
public:
    static constexpr size_t kMaxClasses        = 4;
    static constexpr size_t kDefaultChunkBytes = HostTierOptions::kDefaultChunkBytes;
    static constexpr size_t kDefaultOsMargin   = HostTierOptions::kDefaultOsMargin;

    struct RowDesc {
        int32_t                          phys_layer            = -1;
        size_t                           unpinned_expert_bytes = 0; // sum of nb[2] across unpinned tensors of this row
        size_t                           max_tensor_stride     = 0; // max nb[2] of any unpinned tensor in this row
        int32_t                          n_unpinned_tensors    = 0;
        std::vector<size_t>              tensor_strides;            // optional exact per-tensor nb[2] for size-class partitioning
        std::vector<const ggml_tensor *> tensors;                   // optional unpinned host tensors for O(1) per-row residency
        std::vector<const ggml_tensor *> weights;                   // optional weight tensors belonging to this phys_layer
    };

    using Options = HostTierOptions;

    struct SeedItem {
        const ggml_tensor * weight     = nullptr;
        int32_t             phys_layer = -1;
        int32_t             expert     = -1;
        size_t              size       = 0;
    };

    // Estimated unpinned bytes missed per decode token across all provided rows (ceil(0.75 * n_used) per row).
    static size_t one_token_miss_bytes(const std::vector<RowDesc> & unpinned_rows, int32_t n_expert_used);

    HostTier(const VisitSchedule & schedule,
            const std::vector<RowDesc> & unpinned_rows,
            int32_t n_expert_used,
            size_t budget_bytes,
            ggml_backend_buffer_type_t pinned_buft = nullptr,
            Options opts = {});
    ~HostTier();

    HostTier(const HostTier &) = delete;
    HostTier & operator=(const HostTier &) = delete;

    // Update visit_weight / loop_slot_weight metadata in-place without reallocating slab chunks
    // when (n_phys, size_classes, admitted rows, looped_only mode, policy) match the active HostTier.
    // Returns true if updated in-place; false if caller must destroy and rebuild HostTier.
    bool     try_update_schedule(
            const VisitSchedule & schedule,
            const std::vector<RowDesc> & unpinned_rows,
            int32_t n_expert_used,
            size_t budget_bytes,
            const Options & opts);

    bool     active() const { return st.n_slots > 0; }
    bool     admits_row(int32_t phys_layer) const;
    bool     is_looped_row(int32_t phys_layer) const;
    void     register_weight(const ggml_tensor * weight, int32_t phys_layer);
    size_t   num_classes() const { return classes.size(); }
    size_t   class_stride_bytes(size_t c) const { return c < classes.size() ? classes[c].slot_stride : 0; }
    size_t   class_slots(size_t c) const { return c < classes.size() ? classes[c].slots.size() : 0; }
    uint64_t current_epoch() const { return cur_epoch; }
    size_t   count_valid_looped() const;
    size_t   count_valid_nonlooped() const;

    // Advance epoch once per copy() call after ggml_backend_synchronize guarantees prior H2D DMAs finished.
    // No slot touched or staged in the current epoch may be evicted.
    void     begin_layer(uint64_t epoch);
    uint64_t advance_epoch() { return ++cur_epoch; }

    // O(1) lookup before queueing an NVMe read. On hit, updates eviction state, stamps cur_epoch, returns host ptr.
    // Returns nullptr on miss or while a slot is still staging.
    const uint8_t * lookup(const ggml_tensor * weight, int32_t expert,
            int32_t cycle = 0, size_t * size_out = nullptr);

    // Zero-side-effect read-only residency checks (never mutate eviction state or lookup stats).
    bool contains(const ggml_tensor * weight, int32_t expert) const;
    bool has_full_expert(int32_t phys_layer, int32_t expert) const {
        if (!active() || phys_layer < 0 || size_t(phys_layer) >= row_needed_tensors.size()) {
            return false;
        }
        const uint8_t need = row_needed_tensors[size_t(phys_layer)];
        if (need == 0 || expert < 0 || expert >= n_expert_dim) {
            return false;
        }
        return row_expert_hits[size_t(phys_layer) * size_t(n_expert_dim) + size_t(expert)] >= need;
    }

    // Optional H-OPT Belady next-use eviction tie-breaker (CHONK_HOPT_BELADY=1, default off).
    void set_hopt_hints(int32_t phys_layer, const HoptBeladyHints * hints);
    void set_hopt_hints_all(const HoptBeladyHints * hints);

    // Reserve a destination buffer in the tightest fitting size class for an incoming NVMe slice of `size` bytes.
    // Returns encoded handle >= 0 and writable dst_out, or -1 if invalid or all slots are epoch-guarded/staging.
    int32_t stage(const ggml_tensor * weight, int32_t expert, size_t size, uint8_t *& dst_out, int32_t phys_layer = -1);

    // Commit after all NVMe slices of (weight, expert) copied into dst_out (bytes_filled == size).
    // Pass ok = false on I/O failure to abort and discard the slot so corrupt bytes are never cached.
    void complete(int32_t slot_handle, bool ok);

    // MoE-CORE warm-seeding: pre-populate up to max_items hot experts into HostTier before decode starts.
    // Advances cur_epoch after seeding so seeded entries are safe to read and normally evictable later.
    size_t warm_seed(const std::vector<SeedItem> & items,
            const std::function<bool(const SeedItem &, uint8_t *, size_t)> & read_fn,
            size_t max_items = SIZE_MAX);

    // Invalidate cached entries while preserving cur_epoch guard for in-flight async H2D DMAs.
    bool   invalidate(const ggml_tensor * weight, int32_t expert);
    size_t invalidate_tensor(const ggml_tensor * weight);
    void   invalidate_all();

    HostTierStats stats() const { return st; }

private:
    static constexpr uint32_t kSlotBits    = 26;
    static constexpr uint32_t kSlotMask    = (1u << kSlotBits) - 1u;
    static constexpr int      kMaxQueues   = 9; // 0..7 = ClassLRU classes (or 0=SMALL, 1=MAIN; or 0=LRU), 8 = FREE
    static constexpr uint8_t  kQueueSmall  = 0;
    static constexpr uint8_t  kQueueMain   = 1;
    static constexpr uint8_t  kQueueLru    = 0;
    static constexpr uint8_t  kQueueFree   = 8;
    static constexpr int      kNumClasses  = 8; // ClassLRU frequency classes 0..7

    static int32_t encode_handle(size_t c, int32_t local) {
        return int32_t((uint32_t(c) << kSlotBits) | (uint32_t(local) & kSlotMask));
    }
    static size_t decode_class(int32_t handle) {
        return size_t(uint32_t(handle) >> kSlotBits);
    }
    static int32_t decode_local(int32_t handle) {
        return int32_t(uint32_t(handle) & kSlotMask);
    }

    struct Slot {
        uint8_t * data       = nullptr;
        CarryKey  key        = {};
        int32_t   phys_layer = -1; // cached once on stage() so eviction does zero hash lookups
        size_t    size       = 0;
        uint64_t  epoch      = 0;
        uint64_t  last_clock = 0; // logical touch clock for ClassLRU age/2^class
        int32_t   prev       = -1;
        int32_t   next       = -1;
        uint8_t   queue_id   = kQueueFree;
        uint8_t   freq       = 0; // S3-FIFO counter ([0..3] baseline, up to 7 when loop_slot_weight > 1.0)
        bool      valid      = false;
        bool      staging    = false;
        bool      is_pinned  = false;
        bool      is_looped  = false; // true when slot belongs to a looped layer (visit_weight >= 2)
    };

    struct GhostEntry {
        CarryKey key = {};
        uint64_t seq = 0; // 0 = empty
    };

    struct CrfEntry {
        float    crf        = 0.0f;
        uint64_t last_clock = 0;
    };

    struct SizeClassPool {
        size_t                                 slot_stride = 0;
        size_t                                 small_cap   = 1;
        std::vector<ggml_backend_buffer_t>     pinned_chunks;
        std::vector<std::vector<uint8_t>>      pageable_chunks;
        std::vector<Slot>                      slots;
        std::array<int32_t, kMaxQueues>        head = {};
        std::array<int32_t, kMaxQueues>        tail = {};
        std::array<size_t,  kMaxQueues>        qcount = {};
        std::vector<GhostEntry>                ghost_table;
        uint64_t                               ghost_clock = 0;
        std::unordered_map<CarryKey, CrfEntry, CarryKeyHash> crf_hist;

        SizeClassPool() {
            head.fill(-1);
            tail.fill(-1);
            qcount.fill(0);
        }

        void    q_unlink(int32_t s);
        void    q_push_head(uint8_t q, int32_t s);
        void    q_push_tail(uint8_t q, int32_t s);
        void    q_move_tail(uint8_t q, int32_t s);
        void    ghost_insert(const CarryKey & k);
        bool    ghost_contains(const CarryKey & k) const;
        uint8_t update_crf(const CarryKey & k, uint64_t clock, float half_life, float inc = 1.0f);
        int32_t find_free(uint64_t cur_epoch) const;
        int32_t evict_s3fifo(uint64_t cur_epoch, float loop_weight);
        int32_t evict_class_lru(uint64_t cur_epoch, uint64_t clock, float loop_weight) const;
        int32_t evict_lru(uint64_t cur_epoch, float loop_weight);
        int32_t evict_hopt_belady(
                HostTierPolicy pol,
                uint64_t cur_epoch,
                uint64_t clock,
                float loop_weight,
                const std::vector<const HoptBeladyHints *> & row_hints);
    };

    HostTierPolicy                                      policy           = HostTierPolicy::S3Fifo;
    uint64_t                                            cur_epoch        = 1;
    uint64_t                                            use_clock        = 1;
    float                                               crf_hl           = 128.0f;
    float                                               loop_slot_weight = 1.0f;
    std::vector<bool>                                   admitted_rows;
    std::vector<bool>                                   looped_rows;
    std::unordered_map<const ggml_tensor *, int32_t>    weight_layer;
    std::vector<SizeClassPool>                          classes;
    std::unordered_map<CarryKey, int32_t, CarryKeyHash> index; // CarryKey -> encoded handle
    // O(1) flat per-(phys_layer, expert) residency counter for Wave D2 CoPrune 3-tier cost map.
    std::unordered_map<const ggml_tensor *, int32_t>    tensor_to_phys;
    std::vector<uint8_t>                                row_needed_tensors;
    std::vector<uint8_t>                                row_expert_hits;
    int32_t                                             n_expert_dim = 0;
    // Optional H-OPT Belady next-use hint pointers per physical layer.
    std::vector<const HoptBeladyHints *>                row_hopt_hints;
    bool                                                hopt_active = false;
    HostTierStats                                       st;

    int32_t find_class_for_size(size_t size) const;
    void    adjust_row_expert_hit(const ggml_tensor * weight, int32_t expert, int delta);
    bool    weight_is_looped(const ggml_tensor * weight, int32_t phys_layer) const;
};

} // namespace chonk
