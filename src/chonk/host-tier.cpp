#include "host-tier.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace chonk {

namespace {

constexpr size_t kAlignBytes = 64;

size_t align_up_64(size_t n) {
    if (n == 0 || n > SIZE_MAX - (kAlignBytes - 1)) {
        return 0;
    }
    return (n + (kAlignBytes - 1)) & ~(kAlignBytes - 1);
}

size_t next_pow2(size_t n) {
    size_t p = 16;
    while (p < n && p <= (SIZE_MAX >> 1)) {
        p <<= 1;
    }
    return p;
}

size_t miss_experts_per_row(int32_t n_expert_used) {
    if (n_expert_used <= 0) {
        return 0;
    }
    // ceil(0.75 * n_expert_used), at least 1 expert per row
    return std::max<size_t>(1, (size_t(n_expert_used) * 3u + 3u) / 4u);
}

bool eq_ascii_ci(const char * a, const char * b) {
    if (!a || !b) {
        return false;
    }
    while (*a && *b) {
        char ca = *a++;
        char cb = *b++;
        if (ca >= 'A' && ca <= 'Z') { ca = char(ca - 'A' + 'a'); }
        if (cb >= 'A' && cb <= 'Z') { cb = char(cb - 'A' + 'a'); }
        if (ca != cb) {
            return false;
        }
    }
    return *a == '\0' && *b == '\0';
}

bool parse_bool_env(const char * v, bool def) {
    if (!v || !*v) {
        return def;
    }
    if (std::strcmp(v, "0") == 0 || eq_ascii_ci(v, "false") || eq_ascii_ci(v, "off") || eq_ascii_ci(v, "no")) {
        return false;
    }
    if (std::strcmp(v, "1") == 0 || eq_ascii_ci(v, "true") || eq_ascii_ci(v, "on") || eq_ascii_ci(v, "yes")) {
        return true;
    }
    return def;
}

std::vector<size_t> row_strides(const HostTier::RowDesc & r) {
    std::vector<size_t> out;
    if (!r.tensor_strides.empty()) {
        out.reserve(r.tensor_strides.size());
        for (size_t s : r.tensor_strides) {
            const size_t a = align_up_64(s);
            if (a > 0) {
                out.push_back(a);
            }
        }
    } else if (r.n_unpinned_tensors > 0 && r.max_tensor_stride > 0) {
        const size_t a = align_up_64(r.max_tensor_stride);
        if (a > 0) {
            out.assign(size_t(r.n_unpinned_tensors), a);
        }
    }
    return out;
}

std::vector<HostTier::RowDesc> sanitize_rows(int32_t n_phys, const std::vector<HostTier::RowDesc> & unpinned_rows) {
    std::vector<HostTier::RowDesc> valid_rows;
    if (n_phys <= 0 || unpinned_rows.empty()) {
        return valid_rows;
    }
    valid_rows.reserve(unpinned_rows.size());
    std::vector<bool> seen(size_t(n_phys), false);
    for (const HostTier::RowDesc & r : unpinned_rows) {
        if (r.phys_layer < 0 || r.phys_layer >= n_phys) {
            continue;
        }
        if (seen[size_t(r.phys_layer)]) {
            continue;
        }
        const std::vector<size_t> strides = row_strides(r);
        if (strides.empty() || r.unpinned_expert_bytes == 0) {
            continue;
        }
        seen[size_t(r.phys_layer)] = true;
        valid_rows.push_back(r);
    }
    std::sort(valid_rows.begin(), valid_rows.end(), [](const HostTier::RowDesc & a, const HostTier::RowDesc & b) {
        return a.phys_layer < b.phys_layer;
    });
    return valid_rows;
}

std::vector<size_t> compute_size_classes(const std::vector<HostTier::RowDesc> & admitted) {
    std::vector<size_t> uniq_strides;
    for (const HostTier::RowDesc & r : admitted) {
        for (size_t s : row_strides(r)) {
            uniq_strides.push_back(s);
        }
    }
    std::sort(uniq_strides.begin(), uniq_strides.end());
    uniq_strides.erase(std::unique(uniq_strides.begin(), uniq_strides.end()), uniq_strides.end());
    while (uniq_strides.size() > HostTier::kMaxClasses) {
        size_t best_i = 0;
        double best_gap = 2.0;
        for (size_t i = 0; i + 1 < uniq_strides.size(); ++i) {
            const double gap = double(uniq_strides[i + 1] - uniq_strides[i]) / double(uniq_strides[i + 1]);
            if (gap < best_gap) {
                best_gap = gap;
                best_i   = i;
            }
        }
        uniq_strides.erase(uniq_strides.begin() + ptrdiff_t(best_i));
    }
    return uniq_strides;
}

} // namespace

HostTierConfig HostTierConfig::from_env() {
    HostTierConfig cfg;
    const char * mib_env = std::getenv("CHONK_HOST_TIER_MIB");
    if (mib_env != nullptr && *mib_env != '\0') {
        if (eq_ascii_ci(mib_env, "auto")) {
            cfg.budget_mib = -1;
        } else {
            char * end = nullptr;
            const long v = std::strtol(mib_env, &end, 10);
            if (end != mib_env && *end == '\0' && v > 0) {
                cfg.budget_mib = v > INT32_MAX ? INT32_MAX : int32_t(v);
            } else {
                cfg.budget_mib = 0;
            }
        }
    }

    const char * pol_env = std::getenv("CHONK_HOST_TIER_POLICY");
    if (pol_env != nullptr && *pol_env != '\0') {
        if (eq_ascii_ci(pol_env, "class_lru") || eq_ascii_ci(pol_env, "classlru")) {
            cfg.policy = HostTierPolicy::ClassLru;
        } else if (eq_ascii_ci(pol_env, "lru")) {
            cfg.policy = HostTierPolicy::Lru;
        } else {
            cfg.policy = HostTierPolicy::S3Fifo;
        }
    }

    cfg.pinned = parse_bool_env(std::getenv("CHONK_HOST_TIER_PINNED"), true);

    const char * sp_env = std::getenv("CHONK_HOST_TIER_STATIC_PIN");
    if (sp_env != nullptr && *sp_env != '\0') {
        cfg.static_pin = parse_bool_env(sp_env, false) ? 1 : 0;
    }

    const char * lw_env = std::getenv("CHONK_LOOP_SLOT_WEIGHT");
    if (lw_env != nullptr && *lw_env != '\0') {
        char * end = nullptr;
        const float v = std::strtof(lw_env, &end);
        if (end != lw_env && *end == '\0' && std::isfinite(v) && v >= 1.0f) {
            cfg.loop_slot_weight = std::min(v, 4.0f);
        }
    }

    const char * cs_env = std::getenv("CHONK_MOE_CORE_SET");
    if (cs_env != nullptr && *cs_env != '\0') {
        cfg.core_set_path = cs_env;
    }

    return cfg;
}

size_t HostTier::one_token_miss_bytes(const std::vector<RowDesc> & unpinned_rows, int32_t n_expert_used) {
    if (unpinned_rows.empty() || n_expert_used <= 0) {
        return 0;
    }
    const size_t exp_per_row = miss_experts_per_row(n_expert_used);
    size_t total = 0;
    for (const RowDesc & r : unpinned_rows) {
        if (r.unpinned_expert_bytes == 0 || r.n_unpinned_tensors <= 0) {
            continue;
        }
        const size_t add = r.unpinned_expert_bytes <= (SIZE_MAX / exp_per_row)
            ? exp_per_row * r.unpinned_expert_bytes
            : SIZE_MAX;
        if (add > SIZE_MAX - total) {
            return SIZE_MAX;
        }
        total += add;
    }
    return total;
}

// ---- SizeClassPool intrusive queue & eviction helpers ----

void HostTier::SizeClassPool::q_unlink(int32_t s) {
    Slot & node = slots[size_t(s)];
    const uint8_t q = node.queue_id;
    if (node.prev >= 0) {
        slots[size_t(node.prev)].next = node.next;
    } else {
        head[q] = node.next;
    }
    if (node.next >= 0) {
        slots[size_t(node.next)].prev = node.prev;
    } else {
        tail[q] = node.prev;
    }
    node.prev = -1;
    node.next = -1;
    if (qcount[q] > 0) {
        --qcount[q];
    }
}

void HostTier::SizeClassPool::q_push_head(uint8_t q, int32_t s) {
    Slot & node = slots[size_t(s)];
    node.queue_id = q;
    node.prev     = -1;
    node.next     = head[q];
    if (head[q] >= 0) {
        slots[size_t(head[q])].prev = s;
    } else {
        tail[q] = s;
    }
    head[q] = s;
    ++qcount[q];
}

void HostTier::SizeClassPool::q_push_tail(uint8_t q, int32_t s) {
    Slot & node = slots[size_t(s)];
    node.queue_id = q;
    node.prev     = tail[q];
    node.next     = -1;
    if (tail[q] >= 0) {
        slots[size_t(tail[q])].next = s;
    } else {
        head[q] = s;
    }
    tail[q] = s;
    ++qcount[q];
}

void HostTier::SizeClassPool::q_move_tail(uint8_t q, int32_t s) {
    if (slots[size_t(s)].queue_id == q && s == tail[q]) {
        return;
    }
    q_unlink(s);
    q_push_tail(q, s);
}

void HostTier::SizeClassPool::ghost_insert(const CarryKey & k) {
    if (ghost_table.empty()) {
        return;
    }
    ++ghost_clock;
    const size_t mask  = ghost_table.size() - 1;
    const size_t start = CarryKeyHash{}(k) & mask;
    const size_t span  = slots.size();
    size_t best_idx = start;
    uint64_t oldest = UINT64_MAX;

    for (size_t probe = 0; probe < 16; ++probe) {
        const size_t idx = (start + probe) & mask;
        GhostEntry & e = ghost_table[idx];
        if (e.seq == 0 || e.key == k || (ghost_clock - e.seq) > span) {
            e.key = k;
            e.seq = ghost_clock;
            return;
        }
        if (e.seq < oldest) {
            oldest   = e.seq;
            best_idx = idx;
        }
    }
    ghost_table[best_idx].key = k;
    ghost_table[best_idx].seq = ghost_clock;
}

bool HostTier::SizeClassPool::ghost_contains(const CarryKey & k) const {
    if (ghost_table.empty() || ghost_clock == 0) {
        return false;
    }
    const size_t mask  = ghost_table.size() - 1;
    const size_t start = CarryKeyHash{}(k) & mask;
    const size_t span  = slots.size();

    for (size_t probe = 0; probe < 16; ++probe) {
        const size_t idx = (start + probe) & mask;
        const GhostEntry & e = ghost_table[idx];
        if (e.seq == 0) {
            return false;
        }
        if (e.key == k && (ghost_clock - e.seq) <= span) {
            return true;
        }
    }
    return false;
}

uint8_t HostTier::SizeClassPool::update_crf(const CarryKey & k, uint64_t clock, float half_life, float inc) {
    CrfEntry & e = crf_hist[k];
    if (e.last_clock > 0 && clock > e.last_clock) {
        const float dt = float(clock - e.last_clock);
        e.crf = dt >= 32.0f * half_life ? 0.0f : e.crf * std::exp2(-dt / half_life);
    }
    e.crf += inc;
    e.last_clock = clock;
    const int cls = e.crf <= 1.0f ? 0 : std::min<int>(kNumClasses - 1, int(std::log2(e.crf)));
    return uint8_t(cls);
}

int32_t HostTier::SizeClassPool::find_free(uint64_t cur_epoch) const {
    for (int32_t s = head[kQueueFree]; s >= 0; s = slots[size_t(s)].next) {
        const Slot & node = slots[size_t(s)];
        if (!node.staging && node.epoch != cur_epoch) {
            return s;
        }
    }
    return -1;
}

int32_t HostTier::SizeClassPool::evict_s3fifo(uint64_t cur_epoch, float loop_weight) {
    if (const int32_t f = find_free(cur_epoch); f >= 0) {
        return f;
    }

    auto find_eligible = [&](uint8_t q) -> int32_t {
        for (int32_t s = head[q]; s >= 0; s = slots[size_t(s)].next) {
            const Slot & node = slots[size_t(s)];
            if (!node.staging && node.epoch != cur_epoch) {
                return s;
            }
        }
        return -1;
    };

    const bool    weighted    = loop_weight > 1.0f;
    const uint8_t promo_resid = weighted ? uint8_t(std::min<long>(3l, std::lround(double(loop_weight - 1.0f)))) : 0u;
    const size_t  max_steps   = std::max<size_t>(4, slots.size() * (weighted ? 9u : 4u));
    for (size_t step = 0; step < max_steps; ++step) {
        const bool prefer_small = (qcount[kQueueSmall] > small_cap) || (qcount[kQueueMain] == 0);
        uint8_t q = prefer_small ? kQueueSmall : kQueueMain;
        int32_t s = find_eligible(q);
        if (s < 0) {
            q = (q == kQueueSmall) ? kQueueMain : kQueueSmall;
            s = find_eligible(q);
            if (s < 0) {
                return -1;
            }
        }

        Slot & node = slots[size_t(s)];
        if (q == kQueueSmall) {
            if (node.freq > 0) {
                node.freq = (weighted && node.is_looped) ? promo_resid : 0u;
                q_move_tail(kQueueMain, s);
            } else {
                if (node.valid) {
                    ghost_insert(node.key);
                }
                return s;
            }
        } else {
            if (node.freq > 0) {
                --node.freq;
                q_move_tail(kQueueMain, s);
            } else {
                return s;
            }
        }
    }
    return -1;
}

int32_t HostTier::SizeClassPool::evict_class_lru(uint64_t cur_epoch, uint64_t clock, float loop_weight) const {
    if (const int32_t f = find_free(cur_epoch); f >= 0) {
        return f;
    }

    const bool weighted = loop_weight > 1.0f;
    int32_t best_slot  = -1;
    double  best_score = -1.0;
    for (int c = 0; c < kNumClasses; ++c) {
        for (int32_t s = head[c]; s >= 0; s = slots[size_t(s)].next) {
            const Slot & node = slots[size_t(s)];
            if (node.staging || node.epoch == cur_epoch) {
                continue;
            }
            const double age   = clock > node.last_clock ? double(clock - node.last_clock) : 1.0;
            const double denom = double(1u << c) * ((weighted && node.is_looped) ? double(loop_weight) : 1.0);
            const double score = age / denom;
            if (best_slot < 0 || score > best_score) {
                best_slot  = s;
                best_score = score;
            }
            if (!weighted) {
                break; // head-most eligible slot in class c has the oldest last_clock in class c
            }
            if (!node.is_looped) {
                break; // no older non-looped slot can exist behind this one in class c
            }
        }
    }
    return best_slot;
}

int32_t HostTier::SizeClassPool::evict_lru(uint64_t cur_epoch, float loop_weight) {
    if (const int32_t f = find_free(cur_epoch); f >= 0) {
        return f;
    }
    const bool weighted = loop_weight > 1.0f;
    const size_t max_steps = weighted ? std::max<size_t>(4, slots.size() * 4) : 1;
    for (size_t step = 0; step < max_steps; ++step) {
        for (int32_t s = head[kQueueLru]; s >= 0; s = slots[size_t(s)].next) {
            Slot & node = slots[size_t(s)];
            if (node.staging || node.epoch == cur_epoch) {
                continue;
            }
            if (weighted && node.is_looped && node.freq > 0) {
                --node.freq;
                q_move_tail(kQueueLru, s);
                break;
            }
            return s;
        }
        if (!weighted) {
            break;
        }
    }
    return -1;
}

int32_t HostTier::SizeClassPool::evict_hopt_belady(
        HostTierPolicy pol,
        uint64_t cur_epoch,
        uint64_t clock,
        float loop_weight,
        const std::vector<const HoptBeladyHints *> & row_hints) {
    if (const int32_t f = find_free(cur_epoch); f >= 0) {
        return f;
    }

    // O(1) bounded candidate window from policy eviction queue heads (zero hash lookups).
    constexpr size_t kHoptWindow    = 64;
    constexpr size_t kMaxAgePerScan = 8;

    int32_t scanned[kHoptWindow];
    size_t  n_scanned = 0;

    auto collect_queue = [&](uint8_t q, size_t lim) -> int32_t {
        size_t got = 0;
        for (int32_t s = head[q]; s >= 0 && got < lim && n_scanned < kHoptWindow; s = slots[size_t(s)].next) {
            const Slot & node = slots[size_t(s)];
            if (node.staging || node.epoch == cur_epoch) {
                continue;
            }
            if (!node.valid) {
                return s;
            }
            scanned[n_scanned++] = s;
            ++got;
        }
        return -1;
    };

    if (pol == HostTierPolicy::S3Fifo) {
        const bool prefer_small = (qcount[kQueueSmall] > small_cap) || (qcount[kQueueMain] == 0);
        const uint8_t q0 = prefer_small ? kQueueSmall : kQueueMain;
        const uint8_t q1 = prefer_small ? kQueueMain  : kQueueSmall;
        const size_t lim0 = qcount[q1] < (kHoptWindow / 2) ? (kHoptWindow - qcount[q1]) : (kHoptWindow / 2);
        if (const int32_t inv = collect_queue(q0, lim0); inv >= 0) {
            return inv;
        }
        if (n_scanned < kHoptWindow) {
            if (const int32_t inv = collect_queue(q1, kHoptWindow - n_scanned); inv >= 0) {
                return inv;
            }
        }
    } else if (pol == HostTierPolicy::ClassLru) {
        size_t rem_q = 0;
        for (int c = 0; c < kNumClasses; ++c) {
            if (head[c] >= 0) {
                ++rem_q;
            }
        }
        for (int c = 0; c < kNumClasses && n_scanned < kHoptWindow && rem_q > 0; ++c) {
            if (head[c] < 0) {
                continue;
            }
            const size_t lim_c = std::max<size_t>(1, (kHoptWindow - n_scanned) / rem_q);
            if (const int32_t inv = collect_queue(uint8_t(c), lim_c); inv >= 0) {
                return inv;
            }
            --rem_q;
        }
    } else {
        if (const int32_t inv = collect_queue(kQueueLru, kHoptWindow); inv >= 0) {
            return inv;
        }
    }

    if (n_scanned == 0) {
        return -1;
    }

    const bool weighted = loop_weight > 1.0f;
    int32_t best_slot  = -1;
    size_t  best_idx   = 0;
    uint8_t best_dist  = 0;
    double  best_score = -1.0;

    for (size_t i = 0; i < n_scanned; ++i) {
        const int32_t s = scanned[i];
        const Slot & node = slots[size_t(s)];

        uint8_t dist = kHoptDistInf;
        const int32_t pil = node.phys_layer;
        if (pil >= 0 && size_t(pil) < row_hints.size() && row_hints[size_t(pil)] != nullptr) {
            dist = row_hints[size_t(pil)]->distance(pil, node.key.expert);
        }

        const double age   = clock > node.last_clock ? double(clock - node.last_clock) : 1.0;
        const double denom = (pol == HostTierPolicy::ClassLru)
            ? double(1u << (node.queue_id & 0x7u))
            : double(1u << std::min<uint8_t>(node.freq, 7u));
        double score = age / denom;
        if (weighted && node.is_looped) {
            score /= double(loop_weight);
        }

        if (best_slot < 0 || dist > best_dist || (dist == best_dist && score > best_score)) {
            best_slot  = s;
            best_idx   = i;
            best_dist  = dist;
            best_score = score;
        }
    }

    // Age (decrement freq + CLOCK/S3-FIFO rotate) skipped non-victim slots preceding best_slot
    // so looped/once-hit slots decay cleanly instead of sticking permanently at freq >= 1.
    if (best_slot >= 0 && (pol == HostTierPolicy::S3Fifo || pol == HostTierPolicy::Lru)) {
        size_t aged = 0;
        for (size_t i = 0; i < best_idx && aged < kMaxAgePerScan; ++i) {
            const int32_t s = scanned[i];
            if (s == best_slot) {
                continue;
            }
            Slot & node = slots[size_t(s)];
            if (node.freq > 0) {
                --node.freq;
                if (pol == HostTierPolicy::S3Fifo) {
                    q_move_tail(kQueueMain, s);
                } else {
                    q_move_tail(kQueueLru, s);
                }
                ++aged;
            }
        }
        if (pol == HostTierPolicy::S3Fifo && slots[size_t(best_slot)].queue_id == kQueueSmall &&
                slots[size_t(best_slot)].valid) {
            ghost_insert(slots[size_t(best_slot)].key);
        }
    }

    return best_slot;
}

// ---- HostTier lifecycle ----

namespace {

// Phase-aware scan-resistance gate:
// If force_looped_only (legacy LoopCarry mode) OR (budget < 1.5 * one_tok_miss_bytes && schedule.is_looped()),
// admit looped rows (visit_weight >= 2) whose Cycle-1 working set fits.
// Otherwise admit all unpinned rows across all layers.
bool admit_host_tier_rows(const VisitSchedule & schedule,
        const std::vector<HostTier::RowDesc> & valid_rows,
        int32_t n_expert_used,
        size_t budget_bytes,
        bool force_looped_only,
        bool & looped_gate_out,
        std::vector<bool> & admitted_rows_out,
        std::vector<HostTier::RowDesc> & admitted_out) {
    const size_t one_tok_bytes = HostTier::one_token_miss_bytes(valid_rows, n_expert_used);
    const size_t gate_thresh   = one_tok_bytes <= (SIZE_MAX / 3u) ? (one_tok_bytes * 3u) / 2u : SIZE_MAX;
    looped_gate_out = force_looped_only || (schedule.is_looped() && budget_bytes < gate_thresh);

    admitted_rows_out.assign(size_t(schedule.n_phys), false);
    admitted_out.clear();
    admitted_out.reserve(valid_rows.size());

    if (looped_gate_out) {
        if (!schedule.is_looped()) {
            return false;
        }
        const size_t c1_exp = miss_experts_per_row(n_expert_used);
        size_t bytes_needed = 0;
        for (const HostTier::RowDesc & r : valid_rows) {
            if (schedule.visit_weight(r.phys_layer) < 2) {
                continue;
            }
            size_t row_bytes = 0;
            for (size_t s : row_strides(r)) {
                row_bytes += s;
            }
            const size_t c1_row_bytes = row_bytes <= (SIZE_MAX / c1_exp) ? row_bytes * c1_exp : SIZE_MAX;
            if (c1_row_bytes == 0 || c1_row_bytes > budget_bytes - bytes_needed) {
                continue;
            }
            admitted_rows_out[size_t(r.phys_layer)] = true;
            admitted_out.push_back(r);
            bytes_needed += c1_row_bytes;
        }
    } else {
        for (const HostTier::RowDesc & r : valid_rows) {
            admitted_rows_out[size_t(r.phys_layer)] = true;
            admitted_out.push_back(r);
        }
    }

    return !admitted_out.empty();
}

} // namespace

HostTier::HostTier(const VisitSchedule & schedule,
        const std::vector<RowDesc> & unpinned_rows,
        int32_t n_expert_used,
        size_t budget_bytes,
        ggml_backend_buffer_type_t pinned_buft,
        Options opts)
    : policy(opts.policy)
    , loop_slot_weight(std::isfinite(opts.loop_slot_weight) && opts.loop_slot_weight > 1.0f ? std::min(opts.loop_slot_weight, 4.0f) : 1.0f) {
    st.budget_bytes     = budget_bytes;
    st.policy           = opts.policy;
    st.loop_slot_weight = loop_slot_weight;

    if (schedule.n_phys <= 0 || budget_bytes == 0 || unpinned_rows.empty() || n_expert_used <= 0) {
        return;
    }

    looped_rows.assign(size_t(schedule.n_phys), false);
    for (int32_t pil = 0; pil < schedule.n_phys; ++pil) {
        looped_rows[size_t(pil)] = schedule.visit_weight(pil) >= 2;
    }

    // Sanitize and deduplicate valid unpinned rows by phys_layer.
    const std::vector<RowDesc> valid_rows = sanitize_rows(schedule.n_phys, unpinned_rows);
    if (valid_rows.empty()) {
        return;
    }

    bool looped_gate = false;
    std::vector<RowDesc> admitted;
    const bool has_admitted = admit_host_tier_rows(
        schedule, valid_rows, n_expert_used, budget_bytes, opts.force_looped_only,
        looped_gate, admitted_rows, admitted);
    st.looped_only = looped_gate;
    if (!has_admitted) {
        return;
    }

    for (const RowDesc & r : admitted) {
        for (const ggml_tensor * w : r.weights) {
            if (w != nullptr) {
                weight_layer[w] = r.phys_layer;
            }
        }
        for (const ggml_tensor * w : r.tensors) {
            if (w != nullptr) {
                weight_layer[w] = r.phys_layer;
            }
        }
    }

    // Partition distinct aligned tensor slice strides into up to kMaxClasses size classes.
    const std::vector<size_t> uniq_strides = compute_size_classes(admitted);
    if (uniq_strides.empty()) {
        return;
    }

    const size_t n_cls = uniq_strides.size();
    std::vector<double> class_demand(n_cls, 0.0);
    double total_demand = 0.0;
    for (const RowDesc & r : admitted) {
        const int32_t raw_vw = std::max<int32_t>(1, schedule.visit_weight(r.phys_layer));
        const double  vw     = double(raw_vw) * ((loop_slot_weight > 1.0f && raw_vw >= 2) ? double(loop_slot_weight) : 1.0);
        for (size_t s : row_strides(r)) {
            size_t ci = 0;
            while (ci + 1 < n_cls && uniq_strides[ci] < s) {
                ++ci;
            }
            const double w = vw * double(uniq_strides[ci]);
            class_demand[ci] += w;
            total_demand     += w;
        }
    }
    if (total_demand <= 0.0) {
        return;
    }

    // Compute per-class slot counts proportional to demand, guaranteeing exact budget_bytes ceiling.
    std::vector<size_t> class_slots_want(n_cls, 0);
    std::vector<double> frac_rem(n_cls, 0.0);
    size_t bytes_assigned = 0;
    for (size_t c = 0; c < n_cls; ++c) {
        const double ideal_bytes = double(budget_bytes) * (class_demand[c] / total_demand);
        const double ideal_slots = ideal_bytes / double(uniq_strides[c]);
        const size_t whole = size_t(std::floor(ideal_slots));
        const size_t clamped = std::min(whole, (budget_bytes - bytes_assigned) / uniq_strides[c]);
        class_slots_want[c] = clamped;
        frac_rem[c]         = ideal_slots - double(whole);
        bytes_assigned     += clamped * uniq_strides[c];
    }

    // Ensure every active class gets at least 1 slot if total budget allows.
    for (size_t c = 0; c < n_cls; ++c) {
        if (class_slots_want[c] == 0 && class_demand[c] > 0.0 && budget_bytes - bytes_assigned >= uniq_strides[c]) {
            class_slots_want[c] = 1;
            bytes_assigned     += uniq_strides[c];
        }
    }

    // Distribute remaining bytes by largest fractional remainder (then highest demand) while any slot fits.
    std::vector<size_t> order(n_cls);
    for (size_t c = 0; c < n_cls; ++c) {
        order[c] = c;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (frac_rem[a] != frac_rem[b]) {
            return frac_rem[a] > frac_rem[b];
        }
        return class_demand[a] > class_demand[b];
    });
    bool progress = true;
    while (progress) {
        progress = false;
        for (size_t c : order) {
            if (budget_bytes - bytes_assigned >= uniq_strides[c]) {
                ++class_slots_want[c];
                bytes_assigned += uniq_strides[c];
                progress = true;
            }
        }
    }

    // Drop any zero-slot class (can happen only when budget < sum of class strides).
    std::vector<size_t> active_strides;
    std::vector<size_t> active_slots;
    for (size_t c = 0; c < n_cls; ++c) {
        if (class_slots_want[c] > 0) {
            active_strides.push_back(uniq_strides[c]);
            active_slots.push_back(class_slots_want[c]);
        }
    }
    if (active_strides.empty()) {
        return;
    }

    const size_t chunk_target = opts.chunk_bytes > 0 ? opts.chunk_bytes : kDefaultChunkBytes;
    bool pinned_exhausted = (pinned_buft == nullptr);
    size_t total_slots = 0;

    classes.resize(active_strides.size());
    for (size_t c = 0; c < active_strides.size(); ++c) {
        SizeClassPool & pool = classes[c];
        pool.slot_stride = active_strides[c];
        const size_t n_slots = active_slots[c];
        pool.small_cap   = std::max<size_t>(1, n_slots / 10);
        pool.slots.resize(n_slots);

        const size_t slots_per_chunk = std::max<size_t>(1, chunk_target / pool.slot_stride);
        size_t slot_cursor = 0;
        while (slot_cursor < n_slots) {
            const size_t chunk_slots = std::min(n_slots - slot_cursor, slots_per_chunk);
            const size_t chunk_bytes = chunk_slots * pool.slot_stride;
            uint8_t * base = nullptr;
            bool is_pin = false;

            if (!pinned_exhausted && pinned_buft != nullptr) {
                bool ram_ok = true;
                if (opts.free_ram_fn) {
                    const size_t avail = opts.free_ram_fn();
                    if (avail <= opts.os_margin_bytes || (avail - opts.os_margin_bytes) < chunk_bytes) {
                        ram_ok = false;
                    }
                }
                if (ram_ok) {
                    ggml_backend_buffer_t pbuf = ggml_backend_buft_alloc_buffer(pinned_buft, chunk_bytes);
                    if (pbuf != nullptr) {
                        base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pbuf));
                        if (base != nullptr) {
                            pool.pinned_chunks.push_back(pbuf);
                            is_pin = true;
                            st.pinned_bytes += chunk_bytes;
                            ++st.n_pinned_chunks;
                        } else {
                            ggml_backend_buffer_free(pbuf);
                            pinned_exhausted = true;
                        }
                    } else {
                        pinned_exhausted = true;
                    }
                } else {
                    pinned_exhausted = true;
                }
            }

            if (base == nullptr) {
                pool.pageable_chunks.emplace_back(chunk_bytes + kAlignBytes);
                const uintptr_t raw     = reinterpret_cast<uintptr_t>(pool.pageable_chunks.back().data());
                const uintptr_t aligned = (raw + (kAlignBytes - 1)) & ~uintptr_t(kAlignBytes - 1);
                base = reinterpret_cast<uint8_t *>(aligned);
                st.pageable_bytes += chunk_bytes;
                ++st.n_pageable_chunks;
            }

            for (size_t i = 0; i < chunk_slots; ++i) {
                const int32_t s = int32_t(slot_cursor + i);
                pool.slots[size_t(s)].data      = base + i * pool.slot_stride;
                pool.slots[size_t(s)].epoch     = 0;
                pool.slots[size_t(s)].is_pinned = is_pin;
                pool.q_push_tail(kQueueFree, s);
            }

            ++st.n_chunks;
            st.used_bytes += chunk_bytes;
            slot_cursor   += chunk_slots;
        }

        if (policy == HostTierPolicy::S3Fifo) {
            pool.ghost_table.resize(next_pow2(std::max<size_t>(16, n_slots * 2)));
        } else if (policy == HostTierPolicy::ClassLru) {
            pool.crf_hist.reserve(n_slots * 2);
        }

        st.max_slot_stride = std::max(st.max_slot_stride, pool.slot_stride);
        total_slots       += n_slots;
    }

    index.reserve(total_slots * 2);
    st.n_slots      = total_slots;
    st.n_classes    = classes.size();
    st.n_rows_admit = admitted.size();
    st.is_pinned    = st.pinned_bytes > 0;
    // Scale ClassLRU half-life proportionally to admitted rows (128 decode-token half-life)
    crf_hl          = 128.0f * float(std::max<size_t>(1, st.n_rows_admit));

    // Wave D2: O(1) flat per-(phys_layer, expert) residency counter + optional H-OPT hint table.
    row_needed_tensors.assign(size_t(schedule.n_phys), 0);
    row_hopt_hints.assign(size_t(schedule.n_phys), nullptr);
    n_expert_dim = opts.n_expert > 0 ? opts.n_expert : 0;
    for (const RowDesc & r : admitted) {
        const auto & tlist = !r.tensors.empty() ? r.tensors : r.weights;
        if (r.phys_layer < 0 || r.phys_layer >= schedule.n_phys || tlist.empty()) {
            continue;
        }
        uint8_t n_valid_t = 0;
        for (const ggml_tensor * w : tlist) {
            if (w == nullptr) {
                continue;
            }
            tensor_to_phys[w] = r.phys_layer;
            if (n_expert_dim == 0 && w->ne[2] > 0) {
                n_expert_dim = int32_t(w->ne[2]);
            }
            if (n_valid_t < 255) {
                ++n_valid_t;
            }
        }
        row_needed_tensors[size_t(r.phys_layer)] = n_valid_t;
    }
    if (n_expert_dim > 0 && !tensor_to_phys.empty()) {
        row_expert_hits.assign(size_t(schedule.n_phys) * size_t(n_expert_dim), 0);
    }
}

HostTier::~HostTier() {
    for (SizeClassPool & pool : classes) {
        for (ggml_backend_buffer_t pbuf : pool.pinned_chunks) {
            if (pbuf != nullptr) {
                ggml_backend_buffer_free(pbuf);
            }
        }
        pool.pinned_chunks.clear();
    }
}

bool HostTier::try_update_schedule(
        const VisitSchedule & schedule,
        const std::vector<RowDesc> & unpinned_rows,
        int32_t n_expert_used,
        size_t budget_bytes,
        const Options & opts) {
    if (!active() || schedule.n_phys <= 0 || size_t(schedule.n_phys) != looped_rows.size() ||
            budget_bytes == 0 || n_expert_used <= 0 || opts.policy != policy) {
        return false;
    }

    const std::vector<RowDesc> valid_rows = sanitize_rows(schedule.n_phys, unpinned_rows);
    if (valid_rows.empty()) {
        return false;
    }

    bool looped_gate = false;
    std::vector<bool> new_admitted_rows;
    std::vector<RowDesc> admitted;
    if (!admit_host_tier_rows(
            schedule, valid_rows, n_expert_used, budget_bytes, opts.force_looped_only,
            looped_gate, new_admitted_rows, admitted)) {
        return false;
    }
    if (looped_gate != st.looped_only || new_admitted_rows != admitted_rows) {
        return false;
    }

    const std::vector<size_t> uniq_strides = compute_size_classes(admitted);
    if (uniq_strides.size() != classes.size()) {
        return false;
    }
    for (size_t c = 0; c < classes.size(); ++c) {
        if (uniq_strides[c] != classes[c].slot_stride) {
            return false;
        }
    }

    // Compatible (n_phys, size_classes, admitted rows, admission mode): update metadata in-place!
    for (int32_t pil = 0; pil < schedule.n_phys; ++pil) {
        looped_rows[size_t(pil)] = schedule.visit_weight(pil) >= 2;
    }
    loop_slot_weight = (std::isfinite(opts.loop_slot_weight) && opts.loop_slot_weight > 1.0f)
        ? std::min(opts.loop_slot_weight, 4.0f)
        : 1.0f;
    st.loop_slot_weight = loop_slot_weight;

    for (const RowDesc & r : admitted) {
        for (const ggml_tensor * w : r.weights) {
            if (w != nullptr) {
                weight_layer[w] = r.phys_layer;
            }
        }
        for (const ggml_tensor * w : r.tensors) {
            if (w != nullptr) {
                weight_layer[w] = r.phys_layer;
            }
        }
    }

    for (SizeClassPool & pool : classes) {
        for (Slot & s : pool.slots) {
            if (s.valid || s.staging) {
                if (s.phys_layer < 0 && s.key.weight != nullptr) {
                    const auto pit = tensor_to_phys.find(s.key.weight);
                    if (pit != tensor_to_phys.end()) {
                        s.phys_layer = pit->second;
                    } else {
                        const auto wit = weight_layer.find(s.key.weight);
                        if (wit != weight_layer.end()) {
                            s.phys_layer = wit->second;
                        }
                    }
                }
                s.is_looped = is_looped_row(s.phys_layer);
            }
        }
    }

    return true;
}

bool HostTier::admits_row(int32_t phys_layer) const {
    if (!active() || phys_layer < 0 || size_t(phys_layer) >= admitted_rows.size()) {
        return false;
    }
    return admitted_rows[size_t(phys_layer)];
}

bool HostTier::is_looped_row(int32_t phys_layer) const {
    if (phys_layer < 0 || size_t(phys_layer) >= looped_rows.size()) {
        return false;
    }
    return looped_rows[size_t(phys_layer)];
}

void HostTier::register_weight(const ggml_tensor * weight, int32_t phys_layer) {
    if (weight != nullptr && phys_layer >= 0 && size_t(phys_layer) < looped_rows.size()) {
        weight_layer[weight] = phys_layer;
    }
}

bool HostTier::weight_is_looped(const ggml_tensor * weight, int32_t phys_layer) const {
    if (phys_layer >= 0) {
        return is_looped_row(phys_layer);
    }
    if (weight != nullptr) {
        const auto it = weight_layer.find(weight);
        if (it != weight_layer.end()) {
            return is_looped_row(it->second);
        }
    }
    return false;
}

size_t HostTier::count_valid_looped() const {
    size_t n = 0;
    for (const SizeClassPool & pool : classes) {
        for (const Slot & s : pool.slots) {
            if (s.valid && s.is_looped) {
                ++n;
            }
        }
    }
    return n;
}

size_t HostTier::count_valid_nonlooped() const {
    size_t n = 0;
    for (const SizeClassPool & pool : classes) {
        for (const Slot & s : pool.slots) {
            if (s.valid && !s.is_looped) {
                ++n;
            }
        }
    }
    return n;
}

void HostTier::begin_layer(uint64_t epoch) {
    cur_epoch = epoch == 0 ? (cur_epoch + 1) : epoch;
    ++use_clock;
}

int32_t HostTier::find_class_for_size(size_t size) const {
    if (size == 0) {
        return -1;
    }
    for (size_t c = 0; c < classes.size(); ++c) {
        if (size <= classes[c].slot_stride) {
            return int32_t(c);
        }
    }
    return -1;
}

void HostTier::set_hopt_hints(int32_t phys_layer, const HoptBeladyHints * hints) {
    if (phys_layer < 0 || size_t(phys_layer) >= row_hopt_hints.size()) {
        return;
    }
    row_hopt_hints[size_t(phys_layer)] = hints;
    hopt_active = false;
    for (const HoptBeladyHints * h : row_hopt_hints) {
        if (h != nullptr && h->active) {
            hopt_active = true;
            break;
        }
    }
}

void HostTier::set_hopt_hints_all(const HoptBeladyHints * hints) {
    std::fill(row_hopt_hints.begin(), row_hopt_hints.end(), hints);
    hopt_active = (hints != nullptr && hints->active && !row_hopt_hints.empty());
}

void HostTier::adjust_row_expert_hit(const ggml_tensor * weight, int32_t expert, int delta) {
    if (weight == nullptr || expert < 0 || expert >= n_expert_dim || row_expert_hits.empty()) {
        return;
    }
    const auto it = tensor_to_phys.find(weight);
    if (it == tensor_to_phys.end()) {
        return;
    }
    const int32_t pil = it->second;
    if (pil < 0 || size_t(pil) >= row_needed_tensors.size()) {
        return;
    }
    uint8_t & cnt = row_expert_hits[size_t(pil) * size_t(n_expert_dim) + size_t(expert)];
    if (delta > 0) {
        if (cnt < 255) {
            ++cnt;
        }
    } else if (delta < 0) {
        if (cnt > 0) {
            --cnt;
        }
    }
}

bool HostTier::contains(const ggml_tensor * weight, int32_t expert) const {
    if (!active() || weight == nullptr || expert < 0) {
        return false;
    }
    const auto it = index.find(CarryKey{ weight, expert });
    if (it == index.end()) {
        return false;
    }
    const size_t  ci    = decode_class(it->second);
    const int32_t local = decode_local(it->second);
    const Slot & s = classes[ci].slots[size_t(local)];
    return s.valid && !s.staging;
}

const uint8_t * HostTier::lookup(const ggml_tensor * weight, int32_t expert,
        int32_t cycle, size_t * size_out) {
    ++st.lookups;
    if (!active() || weight == nullptr || expert < 0) {
        ++st.misses;
        return nullptr;
    }
    const CarryKey key{ weight, expert };
    const auto it = index.find(key);
    if (it == index.end()) {
        ++st.misses;
        return nullptr;
    }

    const size_t  ci    = decode_class(it->second);
    const int32_t local = decode_local(it->second);
    SizeClassPool & pool = classes[ci];
    Slot & s = pool.slots[size_t(local)];
    if (!s.valid || s.staging) {
        ++st.misses;
        return nullptr;
    }

    s.epoch      = cur_epoch;
    s.last_clock = use_clock;
    const bool weighted_loop = (loop_slot_weight > 1.0f) && s.is_looped;
    if (policy == HostTierPolicy::S3Fifo) {
        const uint8_t max_f = weighted_loop
            ? uint8_t(std::min<long>(7l, std::lround(3.0 * double(loop_slot_weight))))
            : 3u;
        const uint8_t inc_f = weighted_loop
            ? uint8_t(std::max<long>(1l, std::lround(double(loop_slot_weight))))
            : 1u;
        s.freq = uint8_t(std::min<uint32_t>(uint32_t(s.freq) + uint32_t(inc_f), uint32_t(max_f)));
    } else if (policy == HostTierPolicy::ClassLru) {
        const float inc = weighted_loop ? loop_slot_weight : 1.0f;
        const uint8_t cls = pool.update_crf(key, use_clock, crf_hl, inc);
        pool.q_move_tail(cls, local);
    } else {
        if (weighted_loop) {
            const uint8_t max_sc = uint8_t(std::min<long>(3l, std::lround(double(loop_slot_weight - 1.0f))));
            s.freq = std::max(s.freq, max_sc);
        }
        pool.q_move_tail(kQueueLru, local);
    }

    ++st.hits;
    st.saved_bytes += s.size;
    if (cycle > 0) {
        ++st.c2_hits;
        st.c2_saved_bytes += s.size;
    }
    if (size_out != nullptr) {
        *size_out = s.size;
    }
    return s.data;
}

int32_t HostTier::stage(const ggml_tensor * weight, int32_t expert, size_t size, uint8_t *& dst_out, int32_t phys_layer) {
    dst_out = nullptr;
    if (!active() || weight == nullptr || expert < 0) {
        return -1;
    }
    const int32_t ci_req = find_class_for_size(size);
    if (ci_req < 0) {
        return -1;
    }

    int32_t resolved_phys = phys_layer;
    if (resolved_phys < 0) {
        const auto pit = tensor_to_phys.find(weight);
        if (pit != tensor_to_phys.end()) {
            resolved_phys = pit->second;
        } else {
            const auto wit = weight_layer.find(weight);
            if (wit != weight_layer.end()) {
                resolved_phys = wit->second;
            }
        }
    }

    const bool is_looped     = weight_is_looped(weight, resolved_phys);
    const bool weighted_loop = (loop_slot_weight > 1.0f) && is_looped;

    const CarryKey key{ weight, expert };
    const auto it = index.find(key);
    if (it != index.end()) {
        const size_t  ci    = decode_class(it->second);
        const int32_t local = decode_local(it->second);
        SizeClassPool & pool = classes[ci];
        Slot & s = pool.slots[size_t(local)];
        if (s.staging || s.epoch == cur_epoch || size > pool.slot_stride) {
            return -1;
        }
        if (s.valid) {
            adjust_row_expert_hit(s.key.weight, s.key.expert, -1);
            s.valid = false;
            --st.n_valid;
        }
        s.phys_layer = resolved_phys;
        s.size       = size;
        s.epoch      = cur_epoch;
        s.last_clock = use_clock;
        s.is_looped  = is_looped;
        s.staging    = true;
        ++st.stages;
        dst_out = s.data;
        return it->second;
    }

    SizeClassPool & pool = classes[size_t(ci_req)];
    int32_t victim = -1;
    if (hopt_active) {
        victim = pool.evict_hopt_belady(policy, cur_epoch, use_clock, loop_slot_weight, row_hopt_hints);
    } else if (policy == HostTierPolicy::S3Fifo) {
        victim = pool.evict_s3fifo(cur_epoch, loop_slot_weight);
    } else if (policy == HostTierPolicy::ClassLru) {
        victim = pool.evict_class_lru(cur_epoch, use_clock, loop_slot_weight);
    } else {
        victim = pool.evict_lru(cur_epoch, loop_slot_weight);
    }

    if (victim < 0) {
        ++st.stage_full;
        return -1;
    }

    Slot & s = pool.slots[size_t(victim)];
    if (s.valid) {
        adjust_row_expert_hit(s.key.weight, s.key.expert, -1);
        index.erase(s.key);
        s.valid = false;
        --st.n_valid;
        ++st.evictions;
    }

    uint8_t target_q  = kQueueLru;
    uint8_t init_freq = 0u;
    if (policy == HostTierPolicy::S3Fifo) {
        const bool in_ghost = pool.ghost_contains(key);
        if (in_ghost) {
            ++st.ghost_hits;
            target_q = kQueueMain;
            if (weighted_loop) {
                init_freq = uint8_t(std::min<long>(3l, std::lround(double(loop_slot_weight - 1.0f))));
            }
        } else {
            target_q = kQueueSmall;
            if (weighted_loop) {
                // Survive SMALL admission and promote to MAIN with residual credit on first eviction scan.
                init_freq = 1u;
            }
        }
    } else if (policy == HostTierPolicy::ClassLru) {
        const float inc = weighted_loop ? loop_slot_weight : 1.0f;
        target_q = pool.update_crf(key, use_clock, crf_hl, inc);
    } else {
        target_q = kQueueLru;
        if (weighted_loop) {
            init_freq = uint8_t(std::min<long>(3l, std::lround(double(loop_slot_weight - 1.0f))));
        }
    }

    s.key        = key;
    s.phys_layer = resolved_phys;
    s.size       = size;
    s.epoch      = cur_epoch;
    s.last_clock = use_clock;
    s.freq       = init_freq;
    s.is_looped  = is_looped;
    s.valid      = false;
    s.staging    = true;
    pool.q_move_tail(target_q, victim);

    const int32_t handle = encode_handle(size_t(ci_req), victim);
    index.emplace(key, handle);
    ++st.stages;
    dst_out = s.data;
    return handle;
}

size_t HostTier::warm_seed(const std::vector<SeedItem> & items,
        const std::function<bool(const SeedItem &, uint8_t *, size_t)> & read_fn,
        size_t max_items) {
    if (!active() || !read_fn || items.empty() || max_items == 0) {
        return 0;
    }
    const size_t limit = std::min(max_items, st.n_slots);
    size_t seeded = 0;
    for (const SeedItem & item : items) {
        if (seeded >= limit) {
            break;
        }
        if (item.weight == nullptr || item.expert < 0 || item.size == 0) {
            continue;
        }
        if (item.phys_layer >= 0 && !admits_row(item.phys_layer)) {
            continue;
        }
        if (item.phys_layer >= 0) {
            register_weight(item.weight, item.phys_layer);
        }
        uint8_t * dst = nullptr;
        const int32_t handle = stage(item.weight, item.expert, item.size, dst, item.phys_layer);
        if (handle < 0 || dst == nullptr) {
            continue;
        }
        const bool ok = read_fn(item, dst, item.size);
        complete(handle, ok);
        if (ok) {
            // Place warm-seeded coding hot-set entries in MAIN (for S3-FIFO) so they survive cold traffic.
            if (policy == HostTierPolicy::S3Fifo) {
                const size_t  ci    = decode_class(handle);
                const int32_t local = decode_local(handle);
                SizeClassPool & pool = classes[ci];
                Slot & s = pool.slots[size_t(local)];
                if (s.queue_id != kQueueMain) {
                    pool.q_move_tail(kQueueMain, local);
                }
                if (s.freq == 0) {
                    s.freq = 1u;
                }
            }
            ++seeded;
            ++st.warm_seeded;
        }
    }
    if (seeded > 0) {
        // Advance epoch so warm-seeded slots are never stuck epoch-guarded on future evictions.
        advance_epoch();
    }
    return seeded;
}

void HostTier::complete(int32_t slot_handle, bool ok) {
    if (slot_handle < 0) {
        return;
    }
    const size_t  ci    = decode_class(slot_handle);
    const int32_t local = decode_local(slot_handle);
    if (ci >= classes.size() || local < 0 || size_t(local) >= classes[ci].slots.size()) {
        return;
    }
    SizeClassPool & pool = classes[ci];
    Slot & s = pool.slots[size_t(local)];
    if (!s.staging) {
        return;
    }
    s.staging = false;
    if (ok) {
        s.valid = true;
        s.epoch = cur_epoch;
        adjust_row_expert_hit(s.key.weight, s.key.expert, +1);
        ++st.n_valid;
        ++st.inserts;
    } else {
        index.erase(s.key);
        s.key        = {};
        s.phys_layer = -1;
        s.size       = 0;
        s.valid      = false;
        s.is_looped  = false;
        s.epoch      = 0;
        s.freq       = 0;
        pool.q_unlink(local);
        pool.q_push_head(kQueueFree, local);
        ++st.stage_aborts;
    }
}

bool HostTier::invalidate(const ggml_tensor * weight, int32_t expert) {
    if (!active() || weight == nullptr || expert < 0) {
        return false;
    }
    const auto it = index.find(CarryKey{ weight, expert });
    if (it == index.end()) {
        return false;
    }
    const size_t  ci    = decode_class(it->second);
    const int32_t local = decode_local(it->second);
    SizeClassPool & pool = classes[ci];
    Slot & s = pool.slots[size_t(local)];
    if (s.staging) {
        return false;
    }
    index.erase(it);
    if (s.valid) {
        adjust_row_expert_hit(s.key.weight, s.key.expert, -1);
        s.valid = false;
        --st.n_valid;
    }
    s.key        = {};
    s.phys_layer = -1;
    s.size       = 0;
    s.freq       = 0;
    s.is_looped  = false;
    // Preserve s.epoch so any async H2D DMA still reading s.data in cur_epoch stays safe.
    pool.q_unlink(local);
    pool.q_push_head(kQueueFree, local);
    ++st.invalidations;
    return true;
}

size_t HostTier::invalidate_tensor(const ggml_tensor * weight) {
    if (!active() || weight == nullptr) {
        return 0;
    }
    size_t count = 0;
    for (auto it = index.begin(); it != index.end();) {
        if (it->first.weight == weight) {
            const size_t  ci    = decode_class(it->second);
            const int32_t local = decode_local(it->second);
            SizeClassPool & pool = classes[ci];
            Slot & s = pool.slots[size_t(local)];
            if (s.staging) {
                ++it;
                continue;
            }
            it = index.erase(it);
            if (s.valid) {
                adjust_row_expert_hit(s.key.weight, s.key.expert, -1);
                s.valid = false;
                --st.n_valid;
            }
            s.key        = {};
            s.phys_layer = -1;
            s.size       = 0;
            s.freq       = 0;
            s.is_looped  = false;
            pool.q_unlink(local);
            pool.q_push_head(kQueueFree, local);
            ++st.invalidations;
            ++count;
        } else {
            ++it;
        }
    }
    return count;
}

void HostTier::invalidate_all() {
    if (!active()) {
        return;
    }
    for (auto it = index.begin(); it != index.end();) {
        const size_t  ci    = decode_class(it->second);
        const int32_t local = decode_local(it->second);
        SizeClassPool & pool = classes[ci];
        Slot & s = pool.slots[size_t(local)];
        if (s.staging) {
            ++it;
            continue;
        }
        it = index.erase(it);
        if (s.valid) {
            adjust_row_expert_hit(s.key.weight, s.key.expert, -1);
            s.valid = false;
            --st.n_valid;
        }
        s.key        = {};
        s.phys_layer = -1;
        s.size       = 0;
        s.freq       = 0;
        s.is_looped  = false;
        pool.q_unlink(local);
        pool.q_push_head(kQueueFree, local);
        ++st.invalidations;
    }
}

} // namespace chonk
