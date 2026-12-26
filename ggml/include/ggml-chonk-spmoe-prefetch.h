#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

// U3: SP-MoE Layer l -> l+1 Speculative Expert Prefetch (V21-01 Track 1).
// Pure C++17 header shared between ggml-cuda/internal-ops.cu, llama-moe-cache.cpp,
// and CPU-only unit tests. Disabled unless LLAMA_CHONK_SPMOE_PREFETCH=1.

static constexpr int32_t CHONK_SPMOE_MAX_SLOTS     = 8;    // 8 up/down pairs outside LRU (~26.7 MiB MXFP4)
static constexpr int32_t CHONK_SPMOE_MAX_PER_DEPTH = 4;    // max predicted pairs per MTP append / layer lookahead
static constexpr double  CHONK_SPMOE_MISPRED_LIMIT = 0.05; // auto-throttle if PCIe misprediction waste > 5%

struct chonk_spmoe_stage_key {
    uint32_t generation = 0;
    int32_t  device     = -1;
    int32_t  group      = -1;
    int32_t  phys_il    = -1;
    int32_t  bank       = -1; // 0 = up, 1 = down
    int32_t  type       = -1; // ggml_type
    int32_t  expert_id  = -1;

    bool valid() const {
        return generation != 0 && device >= 0 && group >= 0 && phys_il >= 0 &&
               (bank == 0 || bank == 1) && type >= 0 && expert_id >= 0;
    }

    bool operator==(const chonk_spmoe_stage_key & o) const {
        return generation == o.generation && device == o.device && group == o.group &&
               phys_il == o.phys_il && bank == o.bank && type == o.type && expert_id == o.expert_id;
    }
};

// POD device-visible staging entry populated at epoch seal and bound via a stable
// device pointer (no draft ticket is ever baked into a cached compute graph).
struct chonk_spmoe_dev_entry {
    uint32_t     generation;
    int32_t      device;
    int32_t      group;
    int32_t      phys_il;
    int32_t      bank;
    int32_t      type;
    int32_t      expert_id;
    int32_t      ready;   // 1 iff copy event completed and sealed for current epoch
    const char * dev_ptr; // preallocated staging VRAM pointer for (slot, bank)
};

struct chonk_spmoe_dev_table {
    uint64_t epoch_id;
    int32_t  n_entries;
    int32_t  reserved;
    chonk_spmoe_dev_entry entries[CHONK_SPMOE_MAX_SLOTS * 2];
};

enum class chonk_spmoe_slot_state : int32_t {
    FREE = 0,
    QUEUED,
    ISSUED,
    READY,
    USED,
    TOMBSTONED,
};

struct chonk_spmoe_slot {
    chonk_spmoe_slot_state state = chonk_spmoe_slot_state::FREE;
    chonk_spmoe_stage_key  key_up   = {};
    chonk_spmoe_stage_key  key_down = {};
    int32_t  seq_id          = -1;
    uint64_t epoch_id        = 0;
    int32_t  prefix_depth    = 0;
    uint64_t slot_gen        = 0;
    bool     event_recorded  = false;
    bool     event_completed = false;
    bool     consumer_joined = false;
    const char * dev_ptr_up   = nullptr;
    const char * dev_ptr_down = nullptr;
};

// Strict event-sync staging state machine:
//   FREE -> QUEUED -> ISSUED (cudaEventRecord) -> READY (event completed) -> USED -> FREE
//   Cancelled/late ISSUED entries become TOMBSTONED until their copy event finishes.
//   NEVER publishes an entry whose event has not completed, so compute never reads a half-transferred expert.
struct chonk_spmoe_staging_sm {
    static constexpr size_t  min_throttle_samples = 8;
    static constexpr int32_t probe_interval       = 32;
    static constexpr int32_t max_no_gain_rounds   = 2;

    std::array<chonk_spmoe_slot, CHONK_SPMOE_MAX_SLOTS> slots = {};
    uint64_t epoch_id        = 0;
    uint64_t next_ticket     = 0;
    uint64_t next_slot_gen   = 1;
    int32_t  active_seq      = -1;
    bool     epoch_open      = false;
    bool     epoch_sealed    = false;

    // Auto-throttle & kill-switch state.
    bool     throttled             = false;
    bool     killed                = false;
    int32_t  throttle_cooldown     = 0;
    int32_t  consecutive_no_gain   = 0;
    double   max_pcie_mispred      = CHONK_SPMOE_MISPRED_LIMIT;

    // Telemetry counters.
    uint64_t total_queued          = 0;
    uint64_t total_issued          = 0;
    uint64_t total_ready           = 0;
    uint64_t total_useful          = 0;
    uint64_t total_wasted          = 0;
    uint64_t total_queue_drops     = 0;
    uint64_t total_tombstoned      = 0;
    uint64_t total_throttle_events = 0;
    uint64_t window_demand_pairs   = 0;
    uint64_t window_useful_pairs   = 0;
    uint64_t window_waste_pairs    = 0;

    // Current epoch accounting.
    uint32_t epoch_issued_count    = 0;
    uint32_t epoch_useful_count    = 0;
    std::array<int32_t, 16> depth_counts = {};

    double pcie_mispred_ratio() const {
        const uint64_t denom = window_demand_pairs + window_waste_pairs;
        if (denom == 0) {
            return window_waste_pairs > 0 ? 1.0 : 0.0;
        }
        return static_cast<double>(window_waste_pairs) / static_cast<double>(denom);
    }

    bool is_throttled() const { return throttled; }
    bool is_killed() const    { return killed; }

    bool can_accept() const {
        return !killed && !throttled && epoch_open && !epoch_sealed;
    }

    // Non-blocking poll update from cudaEventQuery(ev_done[slot]).
    void poll_event(int slot_idx, bool completed) {
        if (slot_idx < 0 || slot_idx >= CHONK_SPMOE_MAX_SLOTS || !completed) {
            return;
        }
        auto & s = slots[slot_idx];
        if (!s.event_recorded) {
            return;
        }
        s.event_completed = true;
        if (s.state == chonk_spmoe_slot_state::ISSUED) {
            s.state = chonk_spmoe_slot_state::READY;
            ++total_ready;
        } else if (s.state == chonk_spmoe_slot_state::TOMBSTONED) {
            reset_slot(s);
        }
    }

    bool open_epoch(int32_t seq_id) {
        if (killed || seq_id < 0) {
            return false;
        }
        // Recycle any finished tombstones or used slots before opening.
        for (auto & s : slots) {
            if (s.state == chonk_spmoe_slot_state::USED ||
                    (s.state == chonk_spmoe_slot_state::TOMBSTONED && s.event_completed)) {
                reset_slot(s);
            } else if (s.state == chonk_spmoe_slot_state::QUEUED || s.state == chonk_spmoe_slot_state::READY) {
                reset_slot(s);
            }
        }
        if (throttled) {
            if (throttle_cooldown > 0) {
                --throttle_cooldown;
                return false;
            }
            // Re-probe after cooldown with a fresh window.
            throttled = false;
            consecutive_no_gain = 0;
            window_demand_pairs = 0;
            window_useful_pairs = 0;
            window_waste_pairs  = 0;
        }
        ++epoch_id;
        active_seq         = seq_id;
        epoch_open         = true;
        epoch_sealed       = false;
        epoch_issued_count = 0;
        epoch_useful_count = 0;
        depth_counts.fill(0);
        return true;
    }

    // Enqueue one (up, down) expert pair for speculative prefetch.
    // Returns slot index in [0, 7] or -1 if rejected / deduplicated / full.
    int enqueue(int32_t seq_id, int32_t depth,
            const chonk_spmoe_stage_key & key_up,
            const chonk_spmoe_stage_key & key_down,
            const char * dev_ptr_up,
            const char * dev_ptr_down) {
        if (!can_accept() || seq_id != active_seq || depth < 0) {
            return -1;
        }
        if (!key_up.valid() || !key_down.valid() ||
                key_up.phys_il != key_down.phys_il ||
                key_up.expert_id != key_down.expert_id ||
                key_up.bank != 0 || key_down.bank != 1) {
            return -1;
        }
        const int32_t d_idx = depth < (int32_t) depth_counts.size() ? depth : (int32_t) depth_counts.size() - 1;
        if (depth_counts[d_idx] >= CHONK_SPMOE_MAX_PER_DEPTH) {
            ++total_queue_drops;
            return -1;
        }
        // Coalesce duplicate (phys_il, expert_id) in current epoch at earliest valid depth.
        for (auto & s : slots) {
            if (s.state != chonk_spmoe_slot_state::FREE &&
                    s.state != chonk_spmoe_slot_state::TOMBSTONED &&
                    s.epoch_id == epoch_id &&
                    s.key_up.phys_il == key_up.phys_il &&
                    s.key_up.expert_id == key_up.expert_id) {
                if (depth < s.prefix_depth) {
                    s.prefix_depth = depth;
                }
                return -1;
            }
        }
        // Monotonic ticket modulo 8, never overwriting a non-FREE slot.
        int chosen = -1;
        for (int probe = 0; probe < CHONK_SPMOE_MAX_SLOTS; ++probe) {
            const int idx = static_cast<int>((next_ticket + probe) % CHONK_SPMOE_MAX_SLOTS);
            if (slots[idx].state == chonk_spmoe_slot_state::FREE) {
                chosen = idx;
                next_ticket = static_cast<uint64_t>(idx + 1);
                break;
            }
        }
        if (chosen < 0) {
            ++total_queue_drops;
            return -1;
        }
        auto & s = slots[chosen];
        s.state           = chonk_spmoe_slot_state::QUEUED;
        s.key_up          = key_up;
        s.key_down        = key_down;
        s.seq_id          = seq_id;
        s.epoch_id        = epoch_id;
        s.prefix_depth    = depth;
        s.slot_gen        = next_slot_gen++;
        s.event_recorded  = false;
        s.event_completed = false;
        s.consumer_joined = false;
        s.dev_ptr_up      = dev_ptr_up;
        s.dev_ptr_down    = dev_ptr_down;
        ++depth_counts[d_idx];
        ++total_queued;
        return chosen;
    }

    // Must be called immediately after async H2D copy + cudaEventRecord on copy stream.
    bool mark_issued(int slot_idx) {
        if (slot_idx < 0 || slot_idx >= CHONK_SPMOE_MAX_SLOTS) {
            return false;
        }
        auto & s = slots[slot_idx];
        if (s.state != chonk_spmoe_slot_state::QUEUED) {
            return false;
        }
        s.state           = chonk_spmoe_slot_state::ISSUED;
        s.event_recorded  = true;
        s.event_completed = false;
        ++total_issued;
        ++epoch_issued_count;
        return true;
    }

    // Seal epoch at verify submission:
    // - Discards QUEUED slots (0 bytes transferred)
    // - Tombstones still-ISSUED slots (never exposes half-transferred data!)
    // - Publishes ONLY READY + event_completed slots into immutable out_table
    int seal_epoch(int32_t seq_id, chonk_spmoe_dev_table & out_table, int * ready_slots_out = nullptr) {
        std::memset(&out_table, 0, sizeof(out_table));
        out_table.epoch_id = epoch_id;
        if (!epoch_open || seq_id != active_seq) {
            return 0;
        }
        epoch_sealed = true;
        int n_ready = 0;
        for (int i = 0; i < CHONK_SPMOE_MAX_SLOTS; ++i) {
            auto & s = slots[i];
            if (s.state == chonk_spmoe_slot_state::QUEUED) {
                reset_slot(s);
                continue;
            }
            if (s.state == chonk_spmoe_slot_state::ISSUED) {
                // Late copy: drain asynchronously without blocking demand or exposing partial bytes.
                s.state = chonk_spmoe_slot_state::TOMBSTONED;
                ++total_tombstoned;
                continue;
            }
            if (s.state == chonk_spmoe_slot_state::READY &&
                    s.event_recorded && s.event_completed &&
                    s.seq_id == active_seq && s.epoch_id == epoch_id &&
                    s.dev_ptr_up != nullptr && s.dev_ptr_down != nullptr) {
                if (ready_slots_out) {
                    ready_slots_out[n_ready] = i;
                }
                auto add_entry = [&](const chonk_spmoe_stage_key & k, const char * ptr) {
                    auto & e = out_table.entries[out_table.n_entries++];
                    e.generation = k.generation;
                    e.device     = k.device;
                    e.group      = k.group;
                    e.phys_il    = k.phys_il;
                    e.bank       = k.bank;
                    e.type       = k.type;
                    e.expert_id  = k.expert_id;
                    e.ready      = 1;
                    e.dev_ptr    = ptr;
                };
                add_entry(s.key_up,   s.dev_ptr_up);
                add_entry(s.key_down, s.dev_ptr_down);
                ++n_ready;
            }
        }
        return n_ready;
    }

    // Mark a READY slot as claimed/used by a verified target miss.
    bool claim_used(int slot_idx) {
        if (slot_idx < 0 || slot_idx >= CHONK_SPMOE_MAX_SLOTS) {
            return false;
        }
        auto & s = slots[slot_idx];
        if (s.state != chonk_spmoe_slot_state::READY || !s.event_completed) {
            return false;
        }
        s.state           = chonk_spmoe_slot_state::USED;
        s.consumer_joined = true;
        ++total_useful;
        ++epoch_useful_count;
        return true;
    }

    // Close epoch on accept, partial rollback, or error.
    // Invalidates descendants deeper than kept_depth, updates PCIe misprediction ratio,
    // triggers auto-throttle if waste > 5% or 2 consecutive no-gain rounds, and kills on mismatch.
    void close_epoch(int32_t seq_id, int32_t kept_depth,
            uint64_t demand_miss_pairs = 0, bool stale_or_mismatch = false) {
        if (stale_or_mismatch) {
            killed = true;
        }
        if (!epoch_open && !stale_or_mismatch) {
            return;
        }
        if (seq_id >= 0 && active_seq >= 0 && seq_id != active_seq && !stale_or_mismatch) {
            return;
        }

        uint64_t epoch_wasted = 0;
        for (auto & s : slots) {
            if (s.state == chonk_spmoe_slot_state::FREE) {
                continue;
            }
            if (s.state == chonk_spmoe_slot_state::QUEUED) {
                reset_slot(s);
            } else if (s.state == chonk_spmoe_slot_state::ISSUED) {
                s.state = chonk_spmoe_slot_state::TOMBSTONED;
                ++total_tombstoned;
                ++epoch_wasted;
            } else if (s.state == chonk_spmoe_slot_state::READY) {
                // Unused ready entry (including descendants deeper than kept_depth).
                if (s.prefix_depth > kept_depth || epoch_sealed) {
                    ++epoch_wasted;
                }
                reset_slot(s);
            } else if (s.state == chonk_spmoe_slot_state::USED) {
                reset_slot(s);
            } else if (s.state == chonk_spmoe_slot_state::TOMBSTONED) {
                if (s.epoch_id == epoch_id) {
                    ++epoch_wasted;
                }
                if (s.event_completed) {
                    reset_slot(s);
                }
            }
        }

        total_wasted        += epoch_wasted;
        window_demand_pairs += demand_miss_pairs;
        window_useful_pairs += epoch_useful_count;
        window_waste_pairs  += epoch_wasted;

        if (epoch_issued_count > 0) {
            if (epoch_useful_count == 0) {
                ++consecutive_no_gain;
            } else {
                consecutive_no_gain = 0;
            }
        }

        const uint64_t evaluated = window_useful_pairs + window_waste_pairs;
        if (!killed && ((evaluated >= min_throttle_samples && pcie_mispred_ratio() > max_pcie_mispred) ||
                        consecutive_no_gain >= max_no_gain_rounds)) {
            throttled = true;
            throttle_cooldown = probe_interval;
            ++total_throttle_events;
        }

        epoch_open   = false;
        epoch_sealed = false;
        active_seq   = -1;
    }

private:
    static void reset_slot(chonk_spmoe_slot & s) {
        s.state           = chonk_spmoe_slot_state::FREE;
        s.key_up          = {};
        s.key_down        = {};
        s.seq_id          = -1;
        s.epoch_id        = 0;
        s.prefix_depth    = 0;
        s.event_recorded  = false;
        s.event_completed = false;
        s.consumer_joined = false;
    }
};

// Lightweight next-layer (l -> l+1) expert co-activation / transition predictor
// plus bounded token-conditioned draft miss table for MTP draft hints.
struct chonk_spmoe_predictor {
    static constexpr int32_t top_edges   = 4;
    static constexpr size_t  draft_slots = 1024; // power of 2

    struct edge {
        int32_t  dst = -1;
        uint16_t cnt = 0;
    };

    struct draft_entry {
        uint64_t key_hash   = 0;
        int32_t  phys_il    = -1;
        int32_t  expert_id  = -1;
        uint32_t hits       = 0;
        uint32_t examples   = 0;
    };

    int32_t n_layer  = 0;
    int32_t n_expert = 0;
    std::vector<std::vector<std::array<edge, top_edges>>> trans; // [n_layer-1][n_expert][4]
    std::array<draft_entry, draft_slots> draft_tbl = {};
    int32_t last_il = -1;
    std::vector<int32_t> last_experts;

    void init(int32_t layers, int32_t experts) {
        n_layer  = layers;
        n_expert = experts;
        last_il  = -1;
        last_experts.clear();
        if (n_layer >= 2 && n_expert > 0) {
            trans.assign(static_cast<size_t>(n_layer - 1),
                std::vector<std::array<edge, top_edges>>(static_cast<size_t>(n_expert)));
        } else {
            trans.clear();
        }
        draft_tbl.fill({});
    }

    // Record co-activations from layer l to layer l+1 (bounded Misra-Gries heavy hitters).
    void observe_transition(int32_t il_prev, const int32_t * prev_exp, int n_prev,
                            const int32_t * cur_exp, int n_cur) {
        if (il_prev < 0 || il_prev >= n_layer - 1 || !prev_exp || !cur_exp || n_prev <= 0 || n_cur <= 0) {
            return;
        }
        auto & tbl = trans[static_cast<size_t>(il_prev)];
        const int lim_p = std::min(n_prev, 10);
        const int lim_c = std::min(n_cur,  10);
        for (int i = 0; i < lim_p; ++i) {
            const int32_t se = prev_exp[i];
            if (se < 0 || se >= n_expert) {
                continue;
            }
            auto & row = tbl[static_cast<size_t>(se)];
            for (int j = 0; j < lim_c; ++j) {
                const int32_t de = cur_exp[j];
                if (de < 0 || de >= n_expert) {
                    continue;
                }
                int slot = -1;
                int min_idx = 0;
                for (int k = 0; k < top_edges; ++k) {
                    if (row[k].dst == de || row[k].dst < 0) {
                        slot = k;
                        break;
                    }
                    if (row[k].cnt < row[min_idx].cnt) {
                        min_idx = k;
                    }
                }
                if (slot >= 0) {
                    row[slot].dst = de;
                    if (row[slot].cnt < UINT16_MAX) {
                        ++row[slot].cnt;
                    }
                } else if (row[min_idx].cnt > 0) {
                    --row[min_idx].cnt;
                    if (row[min_idx].cnt == 0) {
                        row[min_idx] = { de, 1 };
                    }
                }
            }
        }
    }

    // Predict top-K experts for layer (il + 1) given active experts at layer il.
    int32_t predict_next_layer(int32_t il, const int32_t * cur_exp, int n_cur,
                               int32_t * out_exp, int32_t max_k,
                               uint16_t min_count = 2) const {
        if (il < 0 || il >= n_layer - 1 || !cur_exp || !out_exp || n_cur <= 0 || max_k <= 0) {
            return 0;
        }
        std::array<std::pair<int32_t, int32_t>, 32> cands = {};
        int n_cand = 0;
        const auto & tbl = trans[static_cast<size_t>(il)];
        const int lim = std::min(n_cur, 10);
        for (int i = 0; i < lim; ++i) {
            const int32_t se = cur_exp[i];
            if (se < 0 || se >= n_expert) {
                continue;
            }
            for (const auto & ed : tbl[static_cast<size_t>(se)]) {
                if (ed.dst < 0 || ed.cnt < min_count) {
                    continue;
                }
                bool found = false;
                for (int c = 0; c < n_cand; ++c) {
                    if (cands[c].first == ed.dst) {
                        cands[c].second += ed.cnt;
                        found = true;
                        break;
                    }
                }
                if (!found && n_cand < (int) cands.size()) {
                    cands[n_cand++] = { ed.dst, ed.cnt };
                }
            }
        }
        // Simple insertion sort avoids GCC -Warray-bounds false positive on tiny fixed arrays.
        for (int i = 1; i < n_cand; ++i) {
            const auto key = cands[i];
            int j = i - 1;
            while (j >= 0 && (cands[j].second < key.second ||
                              (cands[j].second == key.second && cands[j].first > key.first))) {
                cands[j + 1] = cands[j];
                --j;
            }
            cands[j + 1] = key;
        }
        const int32_t n_out = std::min<int32_t>(n_cand, max_k);
        for (int32_t i = 0; i < n_out; ++i) {
            out_exp[i] = cands[i].first;
        }
        return n_out;
    }

    static uint64_t hash_draft_key(int32_t depth, int32_t prev_tok, int32_t prop_tok, int32_t il) {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(static_cast<uint64_t>(depth));
        mix(static_cast<uint64_t>(prev_tok));
        mix(static_cast<uint64_t>(prop_tok));
        mix(static_cast<uint64_t>(il));
        return h ? h : 1ULL;
    }

    // Observe whether (depth, prev_tok, prop_tok, phys_il) caused a miss for expert_id.
    void observe_draft_miss(int32_t depth, int32_t prev_tok, int32_t prop_tok,
                            int32_t phys_il, int32_t expert_id, bool was_miss) {
        if (phys_il < 0 || phys_il >= n_layer || expert_id < 0 || expert_id >= n_expert) {
            return;
        }
        auto update_key = [&](uint64_t kh) {
            auto & e = draft_tbl[kh & (draft_slots - 1)];
            if (e.key_hash != kh || e.phys_il != phys_il || e.expert_id != expert_id) {
                e.key_hash  = kh;
                e.phys_il   = phys_il;
                e.expert_id = expert_id;
                e.hits      = was_miss ? 1u : 0u;
                e.examples  = 1u;
            } else {
                if (was_miss) {
                    ++e.hits;
                }
                ++e.examples;
            }
        };
        update_key(hash_draft_key(depth, prev_tok, prop_tok, phys_il));
        update_key(hash_draft_key(depth, -1, prop_tok, phys_il)); // backoff key
    }

    // Predict up to max_pairs (phys_il, expert_id) pairs for an MTP draft append.
    int32_t predict_for_draft(int32_t depth, int32_t prev_tok, int32_t prop_tok,
                              int32_t max_pairs, std::pair<int32_t, int32_t> * out_pairs,
                              double min_prob = 0.30) const {
        if (!out_pairs || max_pairs <= 0 || n_layer <= 0 || n_expert <= 0) {
            return 0;
        }
        struct scored_pair {
            double  prob;
            int32_t il;
            int32_t expert;
        };
        std::array<scored_pair, 32> cands = {};
        int n_cand = 0;

        for (int32_t il = 0; il < n_layer && n_cand < (int) cands.size(); ++il) {
            const uint64_t kh_full = hash_draft_key(depth, prev_tok, prop_tok, il);
            const auto & e_full = draft_tbl[kh_full & (draft_slots - 1)];
            const draft_entry * pick = nullptr;
            if (e_full.key_hash == kh_full && e_full.phys_il == il && e_full.examples >= 2) {
                pick = &e_full;
            } else {
                const uint64_t kh_back = hash_draft_key(depth, -1, prop_tok, il);
                const auto & e_back = draft_tbl[kh_back & (draft_slots - 1)];
                if (e_back.key_hash == kh_back && e_back.phys_il == il && e_back.examples >= 32) {
                    pick = &e_back;
                }
            }
            if (pick != nullptr) {
                const double p = static_cast<double>(pick->hits + 1) / static_cast<double>(pick->examples + 2);
                if (p >= min_prob) {
                    cands[n_cand++] = { p, pick->phys_il, pick->expert_id };
                }
            }
        }

        // Insertion sort by descending prob, tie-break by layer then expert ID.
        for (int i = 1; i < n_cand; ++i) {
            const auto key = cands[i];
            int j = i - 1;
            while (j >= 0 && (cands[j].prob < key.prob ||
                              (cands[j].prob == key.prob &&
                               (cands[j].il > key.il || (cands[j].il == key.il && cands[j].expert > key.expert))))) {
                cands[j + 1] = cands[j];
                --j;
            }
            cands[j + 1] = key;
        }

        const int32_t n_out = std::min<int32_t>(n_cand, max_pairs);
        for (int32_t i = 0; i < n_out; ++i) {
            out_pairs[i] = { cands[i].il, cands[i].expert };
        }
        return n_out;
    }
};
