#pragma once

// Host-side ClassLRU / W-TinyLFU / S3-FIFO state for llama_moe_cache, shared with CPU unit tests.
// Supports Wave A1 Ostinato permanent hot-slot pinning (SLOT_PINNED = 0x40), unlinked from all eviction lists.

#include "aeons-budget.h"
#include "expert-key.h"
#include "hopt-belady.h"
#include "hybrid-mult-split.h"
#include "ggml.h"
#include "ggml-chonk-hetero.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace chonk {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru : AeonsBudget {
    static constexpr int    n_class       = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float  crf_half_life = 128.0f; // tokens
    static constexpr int    n_decay       = 8192; // the decay of a CRF is 0 for the device from this many tokens on
    static constexpr int8_t SLOT_PINNED   = 0x40; // bit 6 (positive in signed int8_t): unlinked from eviction lists

    // Eviction policy selector (matched identically with ggml-cuda/internal-ops.cu cache_assign/cache_book):
    //   0 = class_lru (exact baseline), 1 = class_lru_mult, 2 = wtinylfu, 3 = s3fifo
    int32_t evict_policy = 0;
    int32_t mult_cap     = 0; // 0/1 => +1 per distinct expert per batch; >1 => min(row_mult, mult_cap)
    bool    scan_batch_lru = false; // CHONK_SCAN_BATCH_LRU=1: protect hot decode experts during n_tokens >= 32 scans
    const HoptBeladyHints * hopt_hints = nullptr; // CHONK_HOPT_BELADY=1: lossless furthest-next-use victim selector
    uint64_t hopt_belady_evicts = 0;
    float   loop_slot_weight = 1.0f; // CHONK_LOOP_SLOT_WEIGHT: 1.0 = off, > 1.0 weights looped middle layers in VRAM retention
    std::vector<uint8_t> is_looped_layer; // [n_layer] 1 if visit_weight >= 2

    int32_t n_expert = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot (bit 6 = SLOT_PINNED)
    std::vector<uint8_t> cycle_pin; // [n_slots] Wave B1 CHONK_LOOP_VRAM_PROTECT=1: protect C1 fills until C2
    uint64_t cycle_pin_broken = 0;
    uint64_t dyn_floor_rejects = 0;
    uint64_t cycle_pin_c2_hits = 0;
    uint64_t ostinato_pin_hits = 0;

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> mult;  // [n_expert] times expert e is selected, valid if seen[e] == seen_gen
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    bool is_pinned(int32_t s) const {
        return (list_of[s] & SLOT_PINNED) != 0;
    }

    int32_t dyn_slots() const {
        return n_dyn_free();
    }

    bool has_cycle_pin() const {
        return n_cycle_pinned > 0;
    }

    void set_cycle_pin(int32_t s, bool on) {
        if (s < 0 || s >= n_slots || cycle_pin.empty()) {
            return;
        }
        const uint8_t want = on ? 1 : 0;
        if (cycle_pin[s] != want) {
            if (on && (is_pinned(s) || key_of[s] < 0)) {
                return;
            }
            if (on && !can_cycle_pin()) {
                ++dyn_floor_rejects;
                return;
            }
            cycle_pin[s] = want;
            n_cycle_pinned += on ? 1 : -1;
        }
    }

    void clear_cycle_pin(int32_t il) {
        if (n_cycle_pinned <= 0 || cycle_pin.empty()) {
            return;
        }
        for (int32_t s = 0; s < n_slots; ++s) {
            if (cycle_pin[s] != 0 && key_of[s] >= 0 && key_layer(key_of[s]) == il) {
                set_cycle_pin(s, false);
            }
        }
    }

    void clear_all_cycle_pins() {
        if (n_cycle_pinned > 0 && !cycle_pin.empty()) {
            std::fill(cycle_pin.begin(), cycle_pin.end(), uint8_t(0));
            n_cycle_pinned = 0;
        }
    }

    void init(int32_t n_layer, int32_t n_expert_in, int32_t n_slots_in, int32_t policy = 0, int32_t mcap = 0) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert     = n_expert_in;
        this->evict_policy = policy;
        this->mult_cap     = mcap;
        slot_map.assign(n_layer, nullptr);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, policy == 3 ? 0 : -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        mult.assign(n_expert, 0);
        is_looped_layer.assign(n_layer, 0);
        reset_slots(n_slots_in);
    }

    // empty all slots, keep the use statistics of the experts
    // the caller sets the slot maps to the new empty value
    void reset_slots(int32_t n_slots_in) {
        this->n_slots = n_slots_in;
        this->empty   = n_slots_in;
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = n_slots > 0 ? 0 : -1;
        tail[0] = n_slots > 0 ? n_slots - 1 : -1;
        if (evict_policy == 2 || evict_policy == 3) {
            head[3] = 0; // Window / Small filled count
            head[4] = 0; // Probation / Main filled count
            head[5] = 0; // Protected filled count
            head[6] = 0; // S3-FIFO ghost sequence clock
            head[7] = 0; // Ostinato pinned slot count (unused by policies 2 and 3)
        }
        if (evict_policy == 3) {
            std::fill(last_use.begin(), last_use.end(), 0);
        }
        list_of.assign(n_slots, 0);
        cycle_pin.assign(n_slots, 0);
        n_filled = 0;
        n_pinned = 0;
        n_cycle_pinned = 0;
    }

    // detach slot s from its current eviction list (caller guarantees s is not pinned)
    void unlink_slot(int32_t s) {
        const int from = list_of[s] & 0x7;
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
        prev[s] = -1;
        next[s] = -1;
    }

    // Detach overwritten slots from their old classes. Empty slots must precede
    // hot entries in class zero for both victim implementations.
    void invalidate_range(int32_t first, int32_t limit) {
        for (int32_t s = limit - 1; s >= first; --s) {
            const int32_t key = key_of[s];
            if (key < 0) {
                continue;
            }
            slot_map[key_layer(key)][key_expert(key)] = empty;
            key_of[s] = -1;
            cycle_pin_broken += cycle_pin[s] != 0;
            set_cycle_pin(s, false);
            --n_filled;
            if (is_pinned(s)) {
                --n_pinned;
                if (evict_policy == 2 || evict_policy == 3) {
                    head[7] = n_pinned;
                }
            } else {
                const int c = list_of[s] & 0x7;
                if (evict_policy == 2 || evict_policy == 3) {
                    head[3 + c]--;
                }
                if (prev[s] >= 0) { next[prev[s]] = next[s]; } else { head[c] = next[s]; }
                if (next[s] >= 0) { prev[next[s]] = prev[s]; } else { tail[c] = prev[s]; }
            }
            list_of[s] = 0;
            next[s] = head[0];
            prev[s] = -1;
            if (head[0] >= 0) { prev[head[0]] = s; } else { tail[0] = s; }
            head[0] = s;
        }
    }

    // move slot s to the most recently used end of list c (preserving upper freq bits for s3fifo)
    void move(int32_t s, int c) {
        const int from = list_of[s] & 0x7;
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = (int8_t) ((list_of[s] & ~0x7) | (c & 0x7));
    }

    // insert slot s at evict-first head of class 0 without burying leading empty slots
    void move_cold_head(int32_t s) {
        const int32_t h0 = head[0];
        if (n_filled < n_slots || (h0 >= 0 && key_of[h0] < 0) || (h0 == s && next[s] >= 0 && key_of[next[s]] < 0)) {
            move(s, 0);
            return;
        }
        const int from = list_of[s] & 0x7;
        if (from == 0 && s == head[0]) {
            return;
        }
        unlink_slot(s);
        prev[s] = -1;
        next[s] = head[0];
        if (head[0] >= 0) { prev[head[0]] = s; } else { tail[0] = s; }
        head[0] = s;
        list_of[s] = (int8_t) (list_of[s] & ~0x7);
    }

    void queue_move(int32_t s, int c) {
        const int from = list_of[s] & 0x7;
        if (key_of[s] >= 0 && from != c) {
            head[3 + from]--;
            head[3 + c]++;
        }
        move(s, c);
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return ExpertKey{ il, e }.index(n_expert); }
    int32_t key_layer (int32_t key) const { return ExpertKey::from_index(key, n_expert).row; }
    int32_t key_expert(int32_t key) const { return ExpertKey::from_index(key, n_expert).expert; }

    // put an expert that was not used yet in an empty slot, as the most recently used one of its list
    // its CRF stays 0, so the misses replace it before the experts that were used. -1 if there is no empty slot
    int32_t warm(int32_t il, int32_t e) {
        const int32_t s = head[0];
        if (s < 0 || key_of[s] >= 0 || slot_map[il][e] != empty) {
            return -1;
        }
        const int q = evict_policy == 2 || evict_policy == 3 ? 1 : 0;
        key_of[s]       = make_key(il, e);
        slot_map[il][e] = s;
        n_filled++;
        move(s, q);
        if (q > 0) {
            head[3 + q]++;
        }
        return s;
    }

    // Wave A1 Ostinato: permanently pin an expert in an empty slot, unlinked from all eviction lists.
    // Returns the assigned slot, or -1 if no empty slot is available or the expert is already cached.
    int32_t warm_pin(int32_t il, int32_t e, float prior_crf = 0.0f) {
        const int32_t s = head[0];
        if (s < 0 || key_of[s] >= 0 || slot_map[il][e] != empty) {
            return -1;
        }
        unlink_slot(s);
        const int32_t key = make_key(il, e);
        key_of[s]       = key;
        slot_map[il][e] = s;
        list_of[s]      = SLOT_PINNED;
        if (evict_policy != 3 && prior_crf > 0.0f) {
            crf[key]      = prior_crf;
            last_use[key] = clock[il];
        }
        n_filled++;
        n_pinned++;
        if (evict_policy == 2 || evict_policy == 3) {
            head[7] = n_pinned;
        }
        return s;
    }

    // Wave A1 Ostinato: zero-copy promote an already-resident dynamic slot s to pinned.
    bool pin_resident(int32_t s) {
        if (s < 0 || s >= n_slots || key_of[s] < 0 || is_pinned(s) || cycle_pin[s] || !can_cycle_pin()) {
            return false;
        }
        const int from = list_of[s] & 0x7;
        if (evict_policy == 2 || evict_policy == 3) {
            head[3 + from]--;
        }
        unlink_slot(s);
        set_cycle_pin(s, false);
        list_of[s] = SLOT_PINNED;
        n_pinned++;
        if (evict_policy == 2 || evict_policy == 3) {
            head[7] = n_pinned;
        }
        return true;
    }

    // Wave A1 Ostinato: zero-copy demote a pinned slot s back into the dynamic eviction pool.
    // The expert remains resident in VRAM until naturally evicted.
    bool unpin_resident(int32_t s) {
        if (s < 0 || s >= n_slots || key_of[s] < 0 || !is_pinned(s)) {
            return false;
        }
        const int32_t key = key_of[s];
        int target = 0;
        if (evict_policy == 2 || evict_policy == 3) {
            target = 1; // Probation (wtinylfu) or Main (s3fifo)
        } else {
            target = crf[key] >= 1.0f ? class_of(key) : 0;
        }
        list_of[s] = (int8_t) target;
        prev[s]    = tail[target];
        next[s]    = -1;
        if (tail[target] >= 0) {
            next[tail[target]] = s;
        } else {
            head[target] = s;
        }
        tail[target] = s;
        if (evict_policy == 2 || evict_policy == 3) {
            head[3 + target]++;
        }
        n_pinned--;
        if (evict_policy == 2 || evict_policy == 3) {
            head[7] = n_pinned;
        }
        return true;
    }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    // an unused key gets inc because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key, float inc = 1.0f) {
        const int64_t d = clock[il] - last_use[key];
        crf[key]      = std::fma(crf[key], d >= 0 && d < n_decay ? decay(d) : 0.0f, inc);
        last_use[key] = clock[il];
    }

    float eff_crf(int32_t key) const {
        const int32_t kil = key_layer(key);
        const int64_t d   = clock[kil] - last_use[key];
        return crf[key] * (d >= 0 && d < n_decay ? decay(d) : 0.0f);
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; std::memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    std::memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il, bool skip_cycle_pin = false) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (skip_cycle_pin && !cycle_pin.empty() && cycle_pin[s] != 0) {
                continue;
            }
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t candidate_prefer(int c, int32_t il) const {
        return candidate(c, il, true);
    }

    int32_t victim_wtinylfu(int32_t il) {
        if (head[0] >= 0 && key_of[head[0]] < 0) {
            return head[0];
        }
        const int32_t ds    = dyn_slots();
        const int32_t w_cap = std::max<int32_t>(1, (ds * 2 + 50) / 100);
        const int32_t ws    = candidate_prefer(0, il);
        const int32_t ps    = candidate_prefer(1, il);
        if (head[3] >= w_cap) {
            if (ws >= 0 && ps >= 0) {
                if (eff_crf(key_of[ws]) >= eff_crf(key_of[ps])) {
                    queue_move(ws, 1);
                    return ps;
                }
                return ws;
            }
            if (ps >= 0) { return ps; }
            if (ws >= 0) { return ws; }
        } else {
            if (ps >= 0) { return ps; }
            if (ws >= 0) { return ws; }
        }
        const int32_t qs = candidate_prefer(2, il);
        if (qs < 0) {
            GGML_ABORT("no MoE cache victim (wtinylfu)");
        }
        return qs;
    }

    int32_t victim_s3fifo(int32_t il) {
        if (head[0] >= 0 && key_of[head[0]] < 0) {
            return head[0];
        }
        const int32_t ds        = dyn_slots();
        const int32_t s_cap     = std::max<int32_t>(1, (ds * 10 + 50) / 100);
        const int32_t max_steps = 4 * ds + 8;
        for (int32_t step = 0; step < max_steps; ++step) {
            const int q = head[3] > s_cap ? 0 : 1;
            int32_t   s = candidate_prefer(q, il);
            if (s < 0) {
                s = candidate_prefer(q ^ 1, il);
                if (s < 0) {
                    GGML_ABORT("no MoE cache victim (s3fifo)");
                }
            }
            const int sq   = list_of[s] & 0x7;
            const int freq = (list_of[s] >> 4) & 3;
            if (sq == 0) {
                if (freq > 0) {
                    list_of[s] = (int8_t) sq;
                    queue_move(s, 1);
                    continue;
                }
                const int32_t gseq = head[6] >= (1 << 30) ? 1 : (head[6] + 1);
                head[6] = gseq;
                if (gseq == 1) {
                    std::fill(last_use.begin(), last_use.end(), 0);
                }
                last_use[key_of[s]] = gseq;
                return s;
            }
            if (freq > 0) {
                list_of[s] = (int8_t) (sq | ((freq - 1) << 4));
                move(s, 1);
                continue;
            }
            return s;
        }
        const int32_t s = candidate_prefer(0, il);
        if (s >= 0) { return s; }
        const int32_t m = candidate_prefer(1, il);
        if (m < 0) {
            GGML_ABORT("no MoE cache victim (s3fifo fallback)");
        }
        return m;
    }

    // Wave D2 Part B: H-OPT lossless Belady next-use victim selector.
    // Strictly respects SLOT_PINNED (unlinked from lists), cycle_pin, is_selected, and n_dyn_free().
    // Prioritizes strictly furthest next_use distance (kHoptDistInf=255 > 254 > ... > 1), breaking ties
    // with ClassLRU age/2^c (policies 0/1) or oldest head-most slot in lowest queue (policies 2/3).
    int32_t victim_hopt_belady(int32_t il) {
        if (head[0] >= 0 && key_of[head[0]] < 0) {
            return head[0];
        }
        int32_t best_s    = -1;
        uint8_t best_dist = 0;
        double  best_tie  = -1.0;
        const bool weighted = loop_slot_weight > 1.0f && !is_looped_layer.empty();

        if (evict_policy == 2 || evict_policy == 3) {
            const int n_q = evict_policy == 2 ? 3 : 2;
            for (int q = 0; q < n_q; ++q) {
                int32_t pos = 0;
                for (int32_t s = head[q]; s >= 0; s = next[s], ++pos) {
                    if (!cycle_pin.empty() && cycle_pin[s] != 0) {
                        continue;
                    }
                    const int32_t key = key_of[s];
                    if (key < 0) {
                        return s;
                    }
                    if (is_selected(il, key)) {
                        continue;
                    }
                    const uint8_t d    = hopt_hints->distance(key);
                    const int32_t kil  = key_layer(key);
                    const bool    loop = weighted && kil >= 0 && (size_t) kil < is_looped_layer.size() && is_looped_layer[kil] != 0;
                    const int     freq = evict_policy == 3 ? ((list_of[s] >> 4) & 3) : 0;
                    double        score = (double) (n_q - q) + 1.0 / (double) (pos + 2);
                    if (freq > 0) {
                        score /= (double) (1 << freq);
                    }
                    if (loop) {
                        score /= (double) loop_slot_weight;
                    }
                    if (best_s < 0 || d > best_dist || (d == best_dist && score > best_tie)) {
                        best_s    = s;
                        best_dist = d;
                        best_tie  = score;
                    }
                }
            }
            if (best_s >= 0 && evict_policy == 3) {
                // Age skipped freq > 0 slots preceding best_s in its queue so looped/once-hit slots decay cleanly.
                const int bq = list_of[best_s] & 0x7;
                int aged = 0;
                for (int32_t s = head[bq]; s >= 0 && s != best_s && aged < 4; ) {
                    const int32_t nxt = next[s];
                    const int freq = (list_of[s] >> 4) & 3;
                    if (freq > 0 && (cycle_pin.empty() || cycle_pin[s] == 0) && !is_selected(il, key_of[s])) {
                        if (bq == 0) {
                            list_of[s] = (int8_t) ((list_of[s] & 0x7) | ((freq - 1) << 4));
                            queue_move(s, 1);
                        } else {
                            list_of[s] = (int8_t) (bq | ((freq - 1) << 4));
                            move(s, 1);
                        }
                        ++aged;
                    }
                    s = nxt;
                }
                if (bq == 0 && key_of[best_s] >= 0) {
                    const int32_t gseq = head[6] >= (1 << 30) ? 1 : (head[6] + 1);
                    head[6] = gseq;
                    if (gseq == 1) {
                        std::fill(last_use.begin(), last_use.end(), 0);
                    }
                    last_use[key_of[best_s]] = gseq;
                }
            }
        } else {
            for (int c = 0; c < n_class; ++c) {
                for (int32_t s = head[c]; s >= 0; s = next[s]) {
                    if (!cycle_pin.empty() && cycle_pin[s] != 0) {
                        continue;
                    }
                    const int32_t key = key_of[s];
                    if (key < 0) {
                        return s;
                    }
                    if (is_selected(il, key)) {
                        continue;
                    }
                    const uint8_t d     = hopt_hints->distance(key);
                    const int32_t kil   = key_layer(key);
                    const bool    loop  = weighted && kil >= 0 && (size_t) kil < is_looped_layer.size() && is_looped_layer[kil] != 0;
                    const int64_t age   = clock[kil] - last_use[key];
                    double        score = std::ldexp((double) age, -c);
                    if (loop) {
                        score /= (double) loop_slot_weight;
                    }
                    if (best_s < 0 || d > best_dist || (d == best_dist && score > best_tie)) {
                        best_s    = s;
                        best_dist = d;
                        best_tie  = score;
                    }
                }
            }
        }
        if (best_s >= 0) {
            ++hopt_belady_evicts;
            return best_s;
        }
        GGML_ABORT("no MoE cache victim (hopt_belady)");
    }

    int32_t victim(int32_t il) {
        if (hopt_hints != nullptr && hopt_hints->active) {
            return victim_hopt_belady(il);
        }
        if (evict_policy == 2) {
            return victim_wtinylfu(il);
        }
        if (evict_policy == 3) {
            return victim_s3fifo(il);
        }
        int32_t res = -1;
        double res_score = -1.0;
        const bool weighted = loop_slot_weight > 1.0f && !is_looped_layer.empty();
        for (int c = 0; c < n_class; ++c) {
            if (!weighted) {
                const int32_t s = candidate_prefer(c, il);
                if (s < 0) {
                    continue;
                }
                const int32_t key = key_of[s];
                if (key < 0) {
                    return s; // unused slot
                }
                const int64_t age   = clock[key_layer(key)] - last_use[key];
                const double  score = std::ldexp((double) age, -c); // age/2^class
                if (score > res_score) {
                    res       = s;
                    res_score = score;
                }
            } else {
                for (int32_t s = head[c]; s >= 0; s = next[s]) {
                    if (!cycle_pin.empty() && cycle_pin[s] != 0) {
                        continue;
                    }
                    const int32_t key = key_of[s];
                    if (key < 0) {
                        return s; // unused slot
                    }
                    if (is_selected(il, key)) {
                        continue;
                    }
                    const int32_t kil   = key_layer(key);
                    const bool    loop  = kil >= 0 && (size_t) kil < is_looped_layer.size() && is_looped_layer[kil] != 0;
                    const int64_t age   = clock[kil] - last_use[key];
                    double        score = std::ldexp((double) age, -c);
                    if (loop) {
                        score /= (double) loop_slot_weight;
                    }
                    if (score > res_score) {
                        res       = s;
                        res_score = score;
                    }
                    if (!loop) {
                        break; // head-most non-looped slot in class c has the oldest age among non-looped slots in c
                    }
                }
            }
        }
        if (res >= 0) {
            return res;
        }
        GGML_ABORT("no MoE cache victim");
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    struct cold_opts {
        bool    enabled       = false;
        int32_t max_rows      = 1;
        int32_t max_per_layer = 4;
        float   max_crf       = 1.25f;
        int32_t dual_frac_q      = 0;
        int32_t dual_min_cpu     = 0;
        int32_t dual_burst_min   = 0;
        int32_t dual_wide_tokens = 0;
        // CHONK_HETERO_MOE=1: cap is the live max_per_layer of the layer, n_single and n_multi get the counts
        bool     hetero   = false;
        int32_t  cap      = 0;
        size_t * n_single = nullptr; // single-row misses left to the CPU
        size_t * n_multi  = nullptr; // misses of more than max_rows rows, which are cached
        // CHONK_HYBRID_MULT_SPLIT=1: multiplicity-aware RAM-expert split (m >= min_gpu_mult GPU, m < min_gpu_mult CPU up to cap)
        bool            hybrid_mult         = false;
        int32_t         hybrid_min_gpu_mult = 3;
        int32_t         hybrid_cpu_cap      = 8;
        int32_t         hybrid_min_tokens   = 2;
        const uint8_t * ram_resident_mask   = nullptr; // optional [n_expert] 1=RAM-resident, 0=NVMe-only
        uint64_t *      hybrid_cpu_routed   = nullptr;
        uint64_t *      hybrid_gpu_routed   = nullptr;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // with cold.enabled (Fiddler mode), only misses with row_count <= max_rows and CRF <= max_crf (up to max_per_layer) go to CPU
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are available slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit,
            size_t * n_distinct_out = nullptr, size_t * n_evict_out = nullptr, const cold_opts & cold = {}) {
        fills.clear();
        cpu.clear();
        n_hit = 0;
        if (n_distinct_out) { *n_distinct_out = 0; }
        if (n_evict_out)    { *n_evict_out = 0; }

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            const int32_t e = ids[i];
            if (e < 0) {
                continue;
            }
            if (seen[e] != seen_gen) {
                seen[e] = seen_gen;
                uniq.push_back(e);
                mult[e] = 0;
            }
            mult[e]++;
        }
        int32_t * slots = slot_map[il];
        size_t n_pinned_hits = 0;
        if (n_pinned > 0 || has_cycle_pin()) {
            for (int32_t e : uniq) {
                if (slots[e] < n_slots && (is_pinned(slots[e]) || cycle_pin[slots[e]])) {
                    n_pinned_hits++;
                }
            }
        }
        if (uniq.size() > (size_t) n_slots || uniq.size() - n_pinned_hits > (size_t) n_dyn_free()) {
            return false;
        }
        if (n_distinct_out) { *n_distinct_out = uniq.size(); }

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        const bool    scan_mode = scan_batch_lru && n_tokens >= 32;
        const int32_t ds        = dyn_slots();
        const int32_t w_cap     = std::max<int32_t>(1, (ds * 2 + 50) / 100);
        const int32_t slru      = std::max<int32_t>(1, ds - w_cap);
        const int32_t prot_cap  = std::max<int32_t>(1, (slru * 80 + 50) / 100);
        const bool looped_weighted = loop_slot_weight > 1.0f && il >= 0 && (size_t) il < is_looped_layer.size() && is_looped_layer[il];
        misses.clear();
        for (size_t k = 0; k < uniq.size(); ++k) {
            const int32_t e   = uniq[k];
            const int32_t key = make_key(il, e);
            if (!scan_mode && evict_policy != 3) {
                float inc = mult_cap > 1 ? (float) std::min(mult[e], mult_cap) : 1.0f;
                if (looped_weighted) {
                    inc *= loop_slot_weight;
                }
                use(il, key, inc);
            }
            if (slots[e] < n_slots) {
                const int32_t s = slots[e];
                ostinato_pin_hits += is_pinned(s);
                cycle_pin_c2_hits += cycle_pin[s] != 0;
                if (!is_pinned(s) && !scan_mode) {
                    if (evict_policy == 2) {
                        const int q = list_of[s] & 0x7;
                        if (q == 0 || q == 2) {
                            move(s, q);
                        } else {
                            queue_move(s, 2);
                            while (head[5] > prot_cap && head[2] >= 0) {
                                queue_move(head[2], 1);
                            }
                        }
                    } else if (evict_policy == 3) {
                        const int sq   = list_of[s] & 0x7;
                        const int step = looped_weighted ? 2 : 1;
                        const int freq = std::min(((list_of[s] >> 4) & 3) + step, 3);
                        list_of[s] = (int8_t) (sq | (freq << 4));
                    } else {
                        move(s, class_of(key));
                    }
                }
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // Fiddler smart cold-miss routing, multiplicity-aware hybrid split, or stock fractional CPU share (require cache full)
        size_t n_c = 0;
        bool hybrid_engaged = false;
        std::vector<int32_t> row_cnt;
        if (cold.hybrid_mult && n_tokens >= cold.hybrid_min_tokens && n_filled == n_slots && !misses.empty() && cold.hybrid_cpu_cap > 0 && n_zero > 0) {
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            HybridMultConfig hcfg;
            hcfg.enabled      = true;
            hcfg.min_gpu_mult = cold.hybrid_min_gpu_mult;
            hcfg.cpu_cap      = cold.hybrid_cpu_cap;
            hcfg.min_tokens   = cold.hybrid_min_tokens;
            const auto ram_fn = cold.ram_resident_mask != nullptr
                ? std::function<bool(int32_t)>([&](int32_t e) { return cold.ram_resident_mask[e] != 0; })
                : std::function<bool(int32_t)>{};
            const auto crf_fn = [&](int32_t e) -> float { return crf[make_key(il, e)]; };
            const HybridMultResult hres = hybrid_mult_split(hcfg, ids, n_tokens, n_used, n_expert, misses, n_zero, ram_fn, crf_fn);
            if (hres.engaged) {
                hybrid_engaged = true;
                misses.clear();
                misses.insert(misses.end(), hres.cpu_experts.begin(), hres.cpu_experts.end());
                misses.insert(misses.end(), hres.gpu_experts.begin(), hres.gpu_experts.end());
                n_c = hres.cpu_experts.size();
            }
        } else if (cold.enabled && n_filled == n_slots && !misses.empty() && cold.max_per_layer > 0 && n_zero > 0) {
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            row_cnt.assign(n_expert, 0);
            for (int64_t it = 0; it < n_tokens; ++it) {
                for (int32_t j = 0; j < n_used; ++j) {
                    const int32_t e = ids[it*n_used + j];
                    if (e < 0) {
                        continue;
                    }
                    bool dup = false;
                    for (int32_t j2 = 0; j2 < j; ++j2) {
                        if (ids[it*n_used + j2] == e) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        row_cnt[e]++;
                    }
                }
            }
            size_t n_elig = 0;
            for (size_t i = 0; i < misses.size(); ++i) {
                const int32_t e = misses[i];
                const float   c = crf[make_key(il, e)];
                if (cold.hetero ? chonk_hetero::cold(row_cnt[e], c, mult_cap > 1 ? std::min(mult[e], mult_cap) : 1, cold.max_rows, cold.max_crf)
                                : row_cnt[e] <= cold.max_rows && c <= cold.max_crf) {
                    std::swap(misses[n_elig++], misses[i]);
                }
            }
            std::sort(misses.begin(), misses.begin() + n_elig, [&](int32_t a, int32_t b) {
                if (row_cnt[a] != row_cnt[b]) {
                    return row_cnt[a] < row_cnt[b];
                }
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            n_c = std::min(n_elig, (size_t) cold.max_per_layer);
            if (cold.hetero) {
                n_c = (size_t) chonk_hetero::keep((int) n_elig, cold.max_per_layer, cold.cap);
                if (cold.n_multi) {
                    *cold.n_multi += std::count_if(misses.begin(), misses.end(), [&](int32_t e) { return row_cnt[e] > cold.max_rows; });
                }
            }
            if (cold.dual_frac_q > 0 && n_elig > 0) {
                const int32_t engage_min = std::max(cold.dual_min_cpu, cold.dual_burst_min);
                const bool wide_bypass   = cold.dual_wide_tokens > 0 && n_tokens >= cold.dual_wide_tokens;
                if (!wide_bypass && (int32_t) n_elig > engage_min) {
                    const int32_t split = std::max(cold.dual_min_cpu, ((int32_t) n_elig * cold.dual_frac_q + 128) >> 8);
                    n_c = std::min(n_c, (size_t) split);
                }
            }
        } else {
            // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
            // all misses are used at the same clock, so their CRF compare without decay
            n_c = std::min(n_cpu(misses.size()), misses.size());
            if (n_c > 0) {
                std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                    const float crf_a = crf[make_key(il, a)];
                    const float crf_b = crf[make_key(il, b)];
                    return crf_a != crf_b ? crf_a < crf_b : a < b;
                });
            }
        }
        if (n_c > 0) {
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
            if (cold.hetero && cold.n_single) {
                *cold.n_single += std::count_if(cpu.begin(), cpu.end(), [&](const fill & f) { return row_cnt[f.expert] == 1; });
            }
        }
        if (hybrid_engaged) {
            if (cold.hybrid_cpu_routed) { *cold.hybrid_cpu_routed += uint64_t(cpu.size()); }
            if (cold.hybrid_gpu_routed) { *cold.hybrid_gpu_routed += uint64_t(misses.size()); }
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        size_t n_evict = 0;
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            cycle_pin_broken += cycle_pin[s] != 0;
            set_cycle_pin(s, false);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
                if (evict_policy == 2 || evict_policy == 3) {
                    head[3 + (list_of[s] & 0x7)]--;
                }
                n_evict++;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            if (scan_mode) {
                move_cold_head(s);
                if (evict_policy == 2 || evict_policy == 3) {
                    list_of[s] = 0; // Window / Small, freq=0
                    head[3]++;
                }
            } else if (evict_policy == 2) {
                const int32_t q = head[3] < w_cap ? 0 : 1;
                move(s, q);
                head[3 + q]++;
            } else if (evict_policy == 3) {
                const bool ghost_hit = last_use[key] > 0 && (head[6] - (int32_t) last_use[key]) < ds;
                last_use[key] = 0;
                const int q = ghost_hit ? 1 : 0;
                move(s, q);
                const int init_f = (looped_weighted && q == 0) ? 1 : 0;
                list_of[s] = (int8_t) (q | (init_f << 4));
                head[3 + q]++;
            } else {
                move(s, class_of(key));
            }
            fills.push_back({ e, s });
        }
        if (n_evict_out) { *n_evict_out = n_evict; }
        clock[il] += n_tokens;
        return true;
    }
};

} // namespace chonk
