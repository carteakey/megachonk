#pragma once

// EOT-safe single-occurrence Suffix/PLD+ matcher and Self-Verifying Copy-Lock
// draft-skip engine for chonk.cpp (0.000 KLD lossless, 0 VRAM, zero-allocation
// O(N) tail scan).
//
// Default OFF (CHONK_SUFFIX_COPY_LOCK=0). When enabled (CHONK_SUFFIX_COPY_LOCK=1),
// wraps neural drafters (draft-dfly21, draft-dflash2, draft-mtp):
//   - Scans the committed token history window (default 8192 tokens) for the
//     longest unambiguous suffix L in [min_len..max_len] (default [4..16]).
//   - Never matches across or emits EOT/EOS/control tokens.
//   - On a high-confidence unique match (or after 1 verified copy hit), engages
//     Copy-Lock and skips the neural draft forward pass completely (0 draft GPU
//     time), feeding up to max_copy_draft tokens straight to target verification.
//   - Cleanly breaks Copy-Lock on any single mismatch and falls back to the
//     neural drafter on the next step.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace chonk {

// Namespace-scope structs for strict GCC 11 C++17 portability
// (avoid nested-struct default member-function arguments).

struct SuffixAnchorConfig {
    bool    enabled        = false; // CHONK_SUFFIX_COPY_LOCK=1 (default OFF)
    int32_t min_len        = 4;     // CHONK_SUFFIX_MIN_LEN (default 4, clamped [2..16])
    int32_t max_len        = 16;    // CHONK_SUFFIX_MAX_LEN (default 16, clamped [min_len..32])
    int32_t max_copy_draft = 16;    // CHONK_SUFFIX_MAX_DRAFT (8 for DFly2.1/DFlash-2, 16 pure copy-lock)
    int32_t probe_draft    = 4;     // conservative initial draft width for short unique matches
    int32_t strong_len     = 6;     // unique suffix length >= strong_len engages full copy-lock width
    size_t  max_window     = 8192;  // CHONK_SUFFIX_WINDOW (default 8192, clamped [64..65536])
};

struct SuffixMatchResult {
    bool    found          = false; // true iff an unambiguous match with >= 1 safe token was found
    bool    ambiguous      = false; // true iff longest suffix occurred multiple times with diverging continuations
    bool    stopped_at_eot = false; // true iff continuation stopped at an EOT/EOS/control token
    int32_t match_len      = 0;     // length L in [min_len..max_len] of the longest matched suffix
    size_t  match_pos      = 0;     // index of first continuation token in virtual [prompt..., id_last]
    int32_t occurrences    = 0;     // number of occurrences in scan window achieving match_len
    int32_t n_draft        = 0;     // number of safe continuation tokens produced
};

struct SuffixStopNone {
    bool operator()(int32_t tok) const noexcept {
        return tok < 0;
    }
};

struct SuffixStopTokens {
    int32_t eos           = -1;
    int32_t eot           = -1;
    int32_t special_floor = -1; // optional threshold (e.g. >= 200000), -1 disables

    bool operator()(int32_t tok) const noexcept {
        return tok < 0 ||
               (eos >= 0 && tok == eos) ||
               (eot >= 0 && tok == eot) ||
               (special_floor >= 0 && tok >= special_floor);
    }
};

inline bool suffix_copy_lock_enabled() noexcept {
    const char * v = std::getenv("CHONK_SUFFIX_COPY_LOCK");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline int32_t suffix_anchor_env_int(
        const char * name,
        int32_t      def_val,
        int32_t      lo,
        int32_t      hi) noexcept {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') {
        return std::clamp(def_val, lo, hi);
    }
    char * end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') {
        return std::clamp(def_val, lo, hi);
    }
    const long clamped = std::clamp<long>(parsed, (long) lo, (long) hi);
    return (int32_t) clamped;
}

inline SuffixAnchorConfig suffix_anchor_config_from_env(int32_t default_max_draft = 16) noexcept {
    SuffixAnchorConfig cfg;
    cfg.enabled        = suffix_copy_lock_enabled();
    cfg.min_len        = suffix_anchor_env_int("CHONK_SUFFIX_MIN_LEN", 4, 2, 16);
    cfg.max_len        = suffix_anchor_env_int("CHONK_SUFFIX_MAX_LEN", 16, cfg.min_len, 32);
    cfg.max_copy_draft = suffix_anchor_env_int("CHONK_SUFFIX_MAX_DRAFT", default_max_draft, 1, 31);
    cfg.probe_draft    = std::min<int32_t>(cfg.max_copy_draft, 4);
    cfg.strong_len     = std::min<int32_t>(cfg.max_len, std::max<int32_t>(cfg.min_len + 2, 6));
    cfg.max_window     = (size_t) suffix_anchor_env_int("CHONK_SUFFIX_WINDOW", 8192, 64, 65536);
    return cfg;
}

class SuffixAnchor {
public:
    static constexpr int32_t kMaxSuffixLen = 32;
    static constexpr int32_t kMaxDraft     = 31;

    // Telemetry counters (cumulative across requests until reset_all()).
    uint64_t copy_lock_drafts          = 0; // total rounds where SuffixAnchor emitted a draft
    uint64_t copy_lock_skips           = 0; // total neural draft forward passes skipped by Copy-Lock
    uint64_t copy_lock_tokens          = 0; // total draft tokens emitted (net of truncation)
    uint64_t copy_lock_accepted_tokens = 0; // total draft tokens accepted by target verifier
    uint64_t copy_lock_locks           = 0; // total transitions into locked Copy-Lock state
    uint64_t copy_lock_unlocks         = 0; // total Copy-Lock disengagements (mismatch or match end)
    uint64_t copy_lock_ambiguous       = 0; // ambiguous multi-occurrence suffixes rejected
    uint64_t copy_lock_eot_stops       = 0; // continuations stopped/truncated at EOT/EOS/control token

    SuffixAnchor() noexcept = default;

    explicit SuffixAnchor(const SuffixAnchorConfig & cfg) noexcept : cfg_(cfg) {}

    const SuffixAnchorConfig & config() const noexcept { return cfg_; }
    bool    is_enabled() const noexcept { return cfg_.enabled; }
    bool    is_locked() const noexcept { return locked_; }
    bool    in_cooldown() const noexcept { return cooldown_steps_ > 0; }
    int32_t pending_draft_len() const noexcept { return pending_draft_len_; }
    int32_t consecutive_hits() const noexcept { return consecutive_hits_; }

    void set_config(const SuffixAnchorConfig & cfg) noexcept {
        cfg_ = cfg;
        begin_request();
    }

    // Reset per-request Copy-Lock state while preserving cumulative telemetry counters.
    void begin_request() noexcept {
        locked_            = false;
        cooldown_steps_    = 0;
        pending_draft_len_ = 0;
        consecutive_hits_  = 0;
    }

    // Reset both per-request state and cumulative telemetry counters.
    void reset_all() noexcept {
        begin_request();
        copy_lock_drafts          = 0;
        copy_lock_skips           = 0;
        copy_lock_tokens          = 0;
        copy_lock_accepted_tokens = 0;
        copy_lock_locks           = 0;
        copy_lock_unlocks         = 0;
        copy_lock_ambiguous       = 0;
        copy_lock_eot_stops       = 0;
    }

    // Pure, zero-allocation O(N) EOT-safe longest-suffix matcher over the virtual
    // sequence H = [prompt[0..prompt_len-1], id_last].
    // Never mutates Copy-Lock state or counters.
    template <typename StopFn>
    SuffixMatchResult match_suffix(
            const int32_t * prompt,
            size_t          prompt_len,
            int32_t         id_last,
            int32_t         max_draft,
            int32_t       * out_buf,
            const StopFn  & is_stop) const noexcept {
        SuffixMatchResult res;

        const int32_t min_len = std::clamp<int32_t>(cfg_.min_len, 2, 16);
        const int32_t max_len = std::clamp<int32_t>(cfg_.max_len, min_len, kMaxSuffixLen);
        const int32_t cap     = std::min<int32_t>(max_draft, kMaxDraft);

        if (cap <= 0 || prompt == nullptr || prompt_len < (size_t) min_len) {
            return res;
        }
        if (is_stop(id_last)) {
            res.stopped_at_eot = true;
            return res;
        }

        // Gather reversed suffix tail on stack, stopping before any EOT/EOS/control token
        // so a suffix match can never span across a turn boundary.
        int32_t tail[kMaxSuffixLen];
        int32_t tail_len = 0;
        tail[tail_len++] = id_last;

        const int32_t max_tail = (int32_t) std::min<size_t>((size_t) max_len, prompt_len + 1);
        for (int32_t k = 1; k < max_tail; ++k) {
            const int32_t tok = prompt[prompt_len - (size_t) k];
            if (is_stop(tok)) {
                break;
            }
            tail[tail_len++] = tok;
        }
        if (tail_len < min_len) {
            return res;
        }

        const size_t window_len   = std::max<size_t>(cfg_.max_window, (size_t) max_len);
        const size_t window_start = (prompt_len > window_len) ? (prompt_len - window_len) : 0;
        const size_t lo           = window_start + (size_t) (min_len - 1);
        if (prompt_len <= lo) {
            return res;
        }

        const int32_t tail0 = tail[0];
        const int32_t tail1 = tail[1];

        int32_t best_len        = 0;
        size_t  best_cont       = 0;
        int32_t best_occ        = 0;
        int32_t common_cont_len = 0;
        bool    best_ambiguous  = false;

        auto hist_at = [prompt, prompt_len, id_last](size_t idx) noexcept -> int32_t {
            return idx < prompt_len ? prompt[idx] : id_last;
        };

        // Backwards O(N) tail scan over raw contiguous prompt[lo .. prompt_len-1].
        // Because Occ(L) is a subset of Occ(L') for L' < L, any candidate with
        // match length < best_len cannot improve best_len or make it unambiguous.
        for (size_t pos = prompt_len; pos-- > lo; ) {
            if (prompt[pos] != tail0) {
                continue;
            }
            if (prompt[pos - 1] != tail1) {
                continue;
            }
            const int32_t req = best_len > min_len ? best_len : min_len;
            if (pos < (size_t) (req - 1)) {
                break;
            }
            if (prompt[pos - (size_t) (req - 1)] != tail[req - 1]) {
                continue;
            }

            int32_t mlen = 2;
            const int32_t max_possible = (int32_t) std::min<size_t>((size_t) tail_len, pos + 1);
            while (mlen < max_possible && prompt[pos - (size_t) mlen] == tail[mlen]) {
                ++mlen;
            }
            if (mlen < req) {
                continue;
            }

            const size_t  cont      = pos + 1;
            const size_t  avail     = (prompt_len + 1) - cont;
            const int32_t cur_avail = (int32_t) std::min<size_t>(avail, (size_t) cap);

            if (mlen > best_len) {
                best_len        = mlen;
                best_cont       = cont;
                best_occ        = 1;
                best_ambiguous  = false;
                common_cont_len = cur_avail;
            } else {
                // Equal longest match length: intersect continuations across occurrences.
                ++best_occ;
                const int32_t cmp_len = std::min(common_cont_len, cur_avail);
                int32_t agree = 0;
                while (agree < cmp_len &&
                       hist_at(best_cont + (size_t) agree) == hist_at(cont + (size_t) agree)) {
                    ++agree;
                }
                if (agree == 0) {
                    best_ambiguous  = true;
                    common_cont_len = 0;
                } else {
                    common_cont_len = agree;
                }
            }
        }

        if (best_len < min_len) {
            return res;
        }

        res.match_len   = best_len;
        res.match_pos   = best_cont;
        res.occurrences = best_occ;
        res.ambiguous   = best_ambiguous;

        if (best_ambiguous || common_cont_len <= 0) {
            return res;
        }

        // Copy continuation tokens while stopping strictly before any EOT/EOS/control token.
        int32_t n_emit = 0;
        for (int32_t k = 0; k < common_cont_len; ++k) {
            const int32_t tok = hist_at(best_cont + (size_t) k);
            if (is_stop(tok)) {
                res.stopped_at_eot = true;
                break;
            }
            if (out_buf != nullptr) {
                out_buf[n_emit] = tok;
            }
            ++n_emit;
        }

        res.n_draft = n_emit;
        res.found   = (n_emit > 0);
        return res;
    }

    SuffixMatchResult match_suffix(
            const int32_t * prompt,
            size_t          prompt_len,
            int32_t         id_last,
            int32_t         max_draft,
            int32_t       * out_buf) const noexcept {
        return match_suffix(prompt, prompt_len, id_last, max_draft, out_buf, SuffixStopNone{});
    }

    // Contiguous history overload where history[history_len - 1] is the latest anchor token.
    template <typename StopFn>
    SuffixMatchResult match_suffix_history(
            const int32_t * history,
            size_t          history_len,
            int32_t         max_draft,
            int32_t       * out_buf,
            const StopFn  & is_stop) const noexcept {
        if (history == nullptr || history_len < 2) {
            return SuffixMatchResult{};
        }
        return match_suffix(history, history_len - 1, history[history_len - 1], max_draft, out_buf, is_stop);
    }

    SuffixMatchResult match_suffix_history(
            const int32_t * history,
            size_t          history_len,
            int32_t         max_draft,
            int32_t       * out_buf) const noexcept {
        return match_suffix_history(history, history_len, max_draft, out_buf, SuffixStopNone{});
    }

    // Zero-allocation hot-path Copy-Lock proposal.
    // Returns res.found == true (and writes res.n_draft tokens to out_buf) when the
    // caller should SKIP the neural draft forward pass and verify out_buf[0..res.n_draft-1].
    // Returns res.found == false (res.n_draft == 0) when the caller should run the neural drafter.
    template <typename StopFn>
    SuffixMatchResult propose(
            const int32_t * prompt,
            size_t          prompt_len,
            int32_t         id_last,
            int32_t         cap,
            int32_t       * out_buf,
            const StopFn  & is_stop) noexcept {
        SuffixMatchResult res;
        pending_draft_len_ = 0;

        if (!cfg_.enabled || cap <= 0) {
            return res;
        }

        // After a mismatch break, yield one round cleanly to the neural drafter.
        if (cooldown_steps_ > 0) {
            --cooldown_steps_;
            return res;
        }

        const int32_t max_draft = std::min<int32_t>(cap, std::clamp<int32_t>(cfg_.max_copy_draft, 1, kMaxDraft));
        if (max_draft <= 0) {
            return res;
        }

        res = match_suffix(prompt, prompt_len, id_last, max_draft, out_buf, is_stop);
        if (res.ambiguous) {
            ++copy_lock_ambiguous;
        }
        if (res.stopped_at_eot) {
            ++copy_lock_eot_stops;
        }
        if (!res.found || res.n_draft <= 0) {
            if (locked_) {
                locked_           = false;
                consecutive_hits_ = 0;
                ++copy_lock_unlocks;
            }
            return res;
        }

        const int32_t min_len    = std::clamp<int32_t>(cfg_.min_len, 2, 16);
        const int32_t strong_len = std::max<int32_t>(min_len, cfg_.strong_len);
        const int32_t probe_cap  = std::min<int32_t>(max_draft, std::max<int32_t>(1, cfg_.probe_draft));
        const int32_t limit      = (locked_ || res.match_len >= strong_len) ? max_draft : probe_cap;

        if (res.n_draft > limit) {
            res.n_draft = limit;
        }

        pending_draft_len_ = res.n_draft;
        ++copy_lock_drafts;
        ++copy_lock_skips;
        copy_lock_tokens += (uint64_t) res.n_draft;

        if (!locked_ && res.match_len >= strong_len) {
            locked_ = true;
            ++copy_lock_locks;
        }

        return res;
    }

    SuffixMatchResult propose(
            const int32_t * prompt,
            size_t          prompt_len,
            int32_t         id_last,
            int32_t         cap,
            int32_t       * out_buf) noexcept {
        return propose(prompt, prompt_len, id_last, cap, out_buf, SuffixStopNone{});
    }

    // Convenience wrapper writing into a caller-owned vector using a stack buffer.
    template <typename StopFn>
    SuffixMatchResult propose_vec(
            const int32_t        * prompt,
            size_t                 prompt_len,
            int32_t                id_last,
            int32_t                cap,
            std::vector<int32_t> & out,
            const StopFn         & is_stop) {
        out.clear();
        int32_t tmp[kMaxDraft];
        const SuffixMatchResult res = propose(prompt, prompt_len, id_last, cap, tmp, is_stop);
        if (res.found && res.n_draft > 0) {
            out.assign(tmp, tmp + res.n_draft);
        }
        return res;
    }

    // Notify Copy-Lock if outer cap/bucketing truncated the emitted draft before target verification.
    void on_draft_truncated(size_t n_final) noexcept {
        if (pending_draft_len_ <= 0) {
            return;
        }
        const int32_t next_len = (int32_t) std::min<size_t>(n_final, (size_t) pending_draft_len_);
        const uint64_t dropped = (uint64_t) (pending_draft_len_ - next_len);
        if (copy_lock_tokens >= dropped) {
            copy_lock_tokens -= dropped;
        } else {
            copy_lock_tokens = 0;
        }
        pending_draft_len_ = next_len;
    }

    // Target verification feedback for a Copy-Lock round.
    // - Full exact match (n_accepted == pending_draft_len): engage/keep Copy-Lock.
    // - Any single mismatch (n_accepted < pending_draft_len): break Copy-Lock cleanly
    //   and schedule 1-step cooldown for seamless neural drafter fallback.
    void observe_accept(uint16_t n_accepted) noexcept {
        if (pending_draft_len_ <= 0) {
            return;
        }

        const int32_t expected = pending_draft_len_;
        const int32_t acc      = std::min<int32_t>((int32_t) n_accepted, expected);
        pending_draft_len_     = 0;
        copy_lock_accepted_tokens += (uint64_t) acc;

        if (acc >= expected) {
            ++consecutive_hits_;
            if (!locked_) {
                locked_ = true;
                ++copy_lock_locks;
            }
            cooldown_steps_ = 0;
        } else {
            if (locked_) {
                ++copy_lock_unlocks;
            }
            locked_           = false;
            consecutive_hits_ = 0;
            cooldown_steps_   = 1;
        }
    }

private:
    SuffixAnchorConfig cfg_;
    bool               locked_            = false;
    int32_t            cooldown_steps_    = 0;
    int32_t            pending_draft_len_ = 0;
    int32_t            consecutive_hits_  = 0;
};

} // namespace chonk
