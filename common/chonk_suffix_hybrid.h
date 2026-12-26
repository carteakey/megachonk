#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace chonk_suffix {
using token = std::int32_t;
using tokens = std::vector<token>;
using std::size_t;

inline bool adaptive_w_enabled() {
    const char * v = std::getenv("CHONK_SUFFIX_ADAPTIVE_W");
    return v && !std::strcmp(v, "1");
}

// M169 per-sequence adaptive verify-width controller (0.000 KLD; changes only draft length/gating).
struct adaptive_gate {
    std::array<float, 4> rate{0.4f, 0.4f, 0.4f, 0.4f};
    bool     pending     = false;
    bool     gated       = false;
    uint32_t bucket      = 0;
    uint32_t width       = 0;
    size_t   gated_pos   = 0;
    token    gated_first = -1;

    void reset() noexcept {
        rate = {0.4f, 0.4f, 0.4f, 0.4f};
        pending = false;
        gated = false;
        bucket = 0;
        width = 0;
        gated_pos = 0;
        gated_first = -1;
    }

    size_t plan(size_t order, size_t avail, size_t cap, size_t cur_len, token first_tok) noexcept {
        pending = false;
        gated = false;
        if (!avail || !cap || order < 3) {
            return 0;
        }
        bucket = uint32_t((order >= 5) + (order >= 8) + (order >= 12));
        const float p = rate[bucket];
        const size_t min_order = p < 0.045f ? 5u : 3u;
        if (order < min_order) {
            pending     = true;
            gated       = true;
            width       = 0;
            gated_pos   = cur_len;
            gated_first = first_tok;
            return 0;
        }
        // Strong matches keep the entire safe span. Weak probes fit verify buckets.
        const size_t limit = order >= 5 ? 63u : (p < 0.65f ? 4u : 8u);
        const size_t w = std::min({limit, avail, cap});
        pending     = true;
        gated       = false;
        width       = (uint32_t) w;
        gated_pos   = cur_len;
        gated_first = first_tok;
        return w;
    }

    void observe_accept(uint32_t n_accepted) noexcept {
        if (!pending || gated || !width) {
            return;
        }
        const float sample = float(std::min(n_accepted, width)) / float(width);
        rate[bucket] += 0.125f * (sample - rate[bucket]);
        pending = false;
    }

    void observe_gated(const tokens & committed) noexcept {
        if (!pending || !gated || committed.size() <= gated_pos) {
            return;
        }
        const float sample = float(committed[gated_pos] == gated_first);
        rate[bucket] += 0.125f * (sample - rate[bucket]);
        pending = false;
        gated = false;
    }
};

// CHONK_ADAPTIVE_SUFFIX_W=1: verify many suffix tokens only while they are accepted.
struct wide_config {
    static constexpr size_t MAX_DRAFT   = 31; // 32 rows with the seed
    static constexpr size_t TIGHT_DRAFT = 2;  // 3 rows
    static constexpr size_t MAX_MATCH   = 64; // longer matches count as this

    bool   on        = false;
    size_t max_draft = MAX_DRAFT;
    size_t min_match = 6;

    static wide_config from_env() {
        auto number = [](const char * name, long def, long lo, long hi) {
            const char * v = std::getenv(name);
            char * end = nullptr;
            const long x = v && *v ? std::strtol(v, &end, 10) : def;
            return size_t(std::clamp(v && *v && *end ? def : x, lo, hi));
        };
        wide_config c;
        const char * v = std::getenv("CHONK_ADAPTIVE_SUFFIX_W");
        c.on        = v && !std::strcmp(v, "1");
        c.max_draft = std::min(MAX_DRAFT, number("CHONK_ADAPTIVE_SUFFIX_MAX", 31, 4, 32));
        c.min_match = number("CHONK_ADAPTIVE_SUFFIX_MIN_MATCH", 6, 3, MAX_MATCH);
        return c;
    }
};

// One per sequence. Tight until the last tokens match an earlier place exactly, back to tight on a miss.
class wide_gate {
    static constexpr float  open_rate = 0.85f;
    static constexpr size_t warm_match = 3; // with a high acceptance rate

    wide_config cfg;
    float  rate    = 0; // of the drafted tokens, 0 after a miss
    size_t last    = 0; // width of the last wide draft
    size_t pending = 0; // drafted tokens that wait for their result
    bool   missed  = false;

public:
    explicit wide_gate(const wide_config & cfg = {}) : cfg(cfg) {}

    const wide_config & config() const noexcept { return cfg; }
    float acceptance() const noexcept { return rate; }

    void reset() noexcept { *this = wide_gate(cfg); }

    // match: number of equal tokens before the continuation, avail: its length. Returns the tokens to draft, 0 to stay tight.
    size_t plan(size_t match, size_t avail) noexcept {
        pending = 0;
        if (missed) {
            missed = false;
            return 0;
        }
        const bool warm = rate >= open_rate && match >= warm_match;
        if (match < cfg.min_match && !warm) {
            return 0;
        }
        return std::min({std::max(match, warm ? 2*last : 0), cfg.max_draft, avail});
    }
    void drafted(size_t n) noexcept { pending = n; }

    void observe(size_t n_accepted) noexcept {
        if (!pending) {
            return;
        }
        if (n_accepted < std::min<size_t>(2, pending)) {
            // only a wide draft needs the pause, after a tight one the next is tight anyway unless there is a match
            missed = pending > wide_config::TIGHT_DRAFT;
            rate   = 0;
            last   = 0;
        } else {
            rate += 0.25f*(float(std::min(n_accepted, pending))/float(pending) - rate);
            last  = pending > wide_config::TIGHT_DRAFT ? pending : 0;
        }
        pending = 0;
    }
};

// adaptive_gate for a suffix tail that follows an MTP draft, which may be empty.
class tail_gate {
    adaptive_gate gate;
    tokens ahead; // seed and MTP draft before the tail

public:
    bool enabled = false;

    void reset() { gate.reset(); }
    void cancel() { gate.pending = false; }
    const adaptive_gate & state() const { return gate; }

    // draft[before..] is a tail found with a match of this order. Shortens or drops it.
    void trim(const tokens & tape, token seed, size_t order, size_t before, tokens & draft) {
        if (!enabled || draft.size() <= before) return;
        const size_t len = draft.size() - before;
        const size_t w = gate.plan(order, len, len, tape.size() + 1 + before, draft[before]);
        ahead.assign(1, seed);
        ahead.insert(ahead.end(), draft.begin(), draft.begin() + before);
        draft.resize(before + w);
    }

    // A dropped tail is scored once its first position is committed, but only if the tokens before it were right.
    void observe(const tokens & tape) {
        if (!gate.pending || !gate.gated || tape.size() <= gate.gated_pos) return;
        if (std::equal(ahead.begin(), ahead.end(), tape.begin() + (gate.gated_pos - ahead.size()))) {
            gate.observe_gated(tape);
        } else {
            cancel();
        }
    }

    // A rejected MTP token says nothing about the tail behind it.
    void accept(uint32_t n_accepted) {
        if (!gate.pending || gate.gated) return;
        const size_t before = ahead.size() - 1;
        if (n_accepted < before) cancel();
        else gate.observe_accept(uint32_t(n_accepted - before));
    }
};

// Rolling polynomial over token IDs mod 2^64. Every hit is checked against IDs.
class index {
    using word = std::uint64_t;
    static constexpr word base = 0x9e3779b185ebca87ULL;
    static constexpr std::array<size_t, 4> orders{16, 8, 5, 3};
    std::array<std::unordered_map<word, size_t>, 4> last;
    std::array<word, 17> powers{};
    std::vector<word> prefix{0};
    tokens ids;
    size_t minimum;
    adaptive_gate gate;
    wide_gate wide;

    // Optional single-user reuse. Compare the last four prompt tokens and
    // every committed output token so far, never a speculative continuation.
    tokens prior;
    size_t anchor = 0;
    bool remember = false;

    word hash(size_t end, size_t n) const {
        return prefix[end] - prefix[end - n] * powers[n];
    }

public:
    explicit index(size_t min_bypass_len = 4, const wide_config & cfg = wide_config::from_env()) : minimum(min_bypass_len), wide(cfg) {
        if (!minimum || minimum > 63) throw std::invalid_argument("suffix minimum outside 1..63");
        powers[0] = 1;
        for (size_t i = 1; i < powers.size(); ++i) powers[i] = powers[i-1] * base;
    }
    void append(token id) {
        ids.push_back(id);
        prefix.push_back(prefix.back() * base + static_cast<std::uint32_t>(id) + 1ULL);
        if (ids.size() < minimum) return;
        const size_t end = ids.size() - minimum; // newest eligible continuation
        for (size_t i = 0; i < orders.size(); ++i) {
            const auto n = orders[i];
            if (end >= n) last[i][hash(end, n)] = end;
        }
    }
    void reset(const tokens & prompt) {
        prior.clear();
        remember = false;
        anchor = 0;
        const size_t room = prompt.size() + 2048;
        for (auto & m : last) { m.clear(); m.reserve(room); }
        ids.reserve(room);
        prefix.reserve(room+1);
        prefix.resize(1);
        ids.clear();
        gate.reset();
        wide.reset();
        for (token id : prompt) append(id);
    }
    void release_request() {
        tokens saved;
        if (remember && ids.size() > anchor + 4) {
            saved.assign(ids.begin() + anchor, ids.end());
        }
        reset({});
        prior.swap(saved);
    }
    void begin_request(const tokens & prompt, bool reuse) {
        tokens saved;
        if (reuse && prompt.size() >= 4) saved.swap(prior);
        reset(prompt);
        if (reuse && prompt.size() >= 4) {
            anchor = prompt.size() - 4;
            remember = true;
            if (saved.size() > 4 && std::equal(prompt.end()-4, prompt.end(), saved.begin())) {
                prior.swap(saved);
            }
        }
    }
    // Append-only committed history between resets. Never index proposals.
    void sync(const tokens & prompt, token seed) {
        if (prompt.size() < ids.size()) reset(prompt);
        const size_t from = ids.size();
        while (ids.size() < prompt.size()) append(prompt[ids.size()]);
        append(seed);
        if (!prior.empty() && (ids.size() - anchor > prior.size() ||
                !std::equal(ids.begin()+from, ids.end(), prior.begin()+(from-anchor)))) {
            prior.clear();
        }
        gate.observe_gated(ids);
    }
    void observe_accept(uint32_t n_accepted) noexcept {
        gate.observe_accept(n_accepted);
        wide.observe(n_accepted);
    }
    // The caller drops the last proposal.
    void cancel() noexcept {
        gate.pending = false;
        wide.drafted(0);
    }
    size_t propose(tokens & out, size_t cap = 31, bool adaptive = adaptive_w_enabled()) {
        out.clear();
        cap = std::min<size_t>(63, cap);
        if (cap < minimum) return 0;
        if (wide.config().on) return propose_wide(out, cap);
        if (adaptive && !prior.empty()) {
            const size_t n = ids.size() - anchor;
            if (n >= 5 && prior.size() >= n + minimum) {
                const size_t len = gate.plan(n, prior.size()-n, cap, ids.size(), prior[n]);
                out.assign(prior.begin()+n, prior.begin()+n+len);
                return n;
            }
        }
        for (size_t i = 0; i < orders.size(); ++i) {
            const auto n = orders[i];
            if (ids.size() < n) continue;
            const auto it = last[i].find(hash(ids.size(), n));
            if (it == last[i].end()) continue;
            const size_t end = it->second;
            if (!std::equal(ids.end()-n, ids.end(), ids.begin()+(end-n))) continue;
            size_t len = std::min(cap, ids.size()-end);
            if (adaptive) {
                len = gate.plan(n, ids.size()-end, cap, ids.size(), ids[end]);
                if (len < minimum) {
                    return 0;
                }
            } else {
                if (len >= 31 && len < 63 && minimum <= 31) len = 31;
                else if (len >= 16 && len < 31 && minimum <= 16) len = 16;
            }
            out.assign(ids.begin()+end, ids.begin()+(end+len));
            return n;
        }
        return 0;
    }

private:
    size_t propose_wide(tokens & out, size_t cap) {
        size_t match = 0, end = 0;
        for (size_t i = 0; i < orders.size() && !match; ++i) {
            const auto n = orders[i];
            if (ids.size() < n) continue;
            const auto it = last[i].find(hash(ids.size(), n));
            if (it == last[i].end()) continue;
            end = it->second;
            while (match < std::min(end, wide_config::MAX_MATCH) && ids[end-1-match] == ids[ids.size()-1-match]) ++match;
            if (match < n) match = 0; // hash collision
        }
        const size_t len = wide.plan(match, match ? std::min(cap, ids.size()-end) : 0);
        if (len < minimum) return 0; // the next implementation drafts
        out.assign(ids.begin()+end, ids.begin()+(end+len));
        wide.drafted(len);
        return match;
    }
};

// Keep prompt anchors separate from a rolling generation index. Positions
// refer to the caller's committed tape. Never insert a tentative MTP token.
class suffix_ring {
    static constexpr size_t slots = 4096;
    static constexpr size_t window = 16384;
    static constexpr size_t max_hard_cap = 23; // anchor + 23 = 24 <= mmq-few 24-col max
    static constexpr std::array<size_t, 3> orders = {8, 5, 3};
    using table = std::array<uint32_t, slots>;
    std::array<table, 3> prompt{}, generated{};
    size_t indexed = 0;

    template<class Read>
    static size_t key(size_t end, size_t order, Read read) {
        uint32_t h = 2166136261u;
        for (size_t i = 1; i <= order; ++i) h = (h ^ uint32_t(read(end-i))) * 16777619u;
        return h % slots;
    }

    void update(const tokens & tape, std::array<table, 3> & bank) {
        for (; indexed < tape.size(); ++indexed) {
            for (size_t i = 0; i < orders.size(); ++i) {
                const size_t n = orders[i];
                if (indexed >= n) {
                    bank[i][key(indexed, n, [&](size_t pos) { return tape[pos]; })] = uint32_t(indexed);
                }
            }
        }
    }

public:
    void reset(const tokens & tape) {
        indexed = 0;
        prompt = {};
        generated = {};
        update(tape, prompt);
    }
    void sync(const tokens & tape) {
        if (tape.size() < indexed) reset(tape);
        else update(tape, generated);
    }
    struct found {
        size_t at    = 0; // of the continuation in the tape
        size_t match = 0; // equal tokens before it, up to wide_config::MAX_MATCH
        size_t avail = 0; // valid tokens after it
    };
    // The longest match of the committed tape and the seed.
    found find(const tokens & tape, token seed) const {
        found best;
        const size_t end = tape.size() + 1;
        auto read = [&](size_t pos) { return pos < tape.size() ? tape[pos] : seed; };
        for (size_t i = 0; i < orders.size() && !best.match; ++i) {
            const size_t n = orders[i];
            if (end < n) continue;
            const size_t slot = key(end, n, read);
            for (const auto * bank : {&generated, &prompt}) {
                const size_t at = (*bank)[i][slot];
                if (at < n || at >= tape.size() || (bank == &generated && tape.size()-at > window)) continue;
                size_t match = 0;
                while (match < std::min(at, wide_config::MAX_MATCH) && tape[at-1-match] == read(end-1-match)) ++match;
                if (match >= n && match > best.match) best = {at, match, 0};
            }
        }
        while (best.match && best.at + best.avail < tape.size() && tape[best.at+best.avail] >= 0) ++best.avail;
        return best;
    }
    size_t propose_after(const tokens & tape, token seed, tokens & draft, size_t cap, bool strong_only = false, size_t minimum = 1, size_t hard_cap = 7, bool warm_four = false) const {
        cap = std::min<size_t>(cap, std::min<size_t>(hard_cap, max_hard_cap));
        if (draft.size() >= cap) return 0;
        const size_t end = tape.size() + 1 + draft.size();
        auto read = [&](size_t pos) {
            if (pos < tape.size()) return tape[pos];
            return pos == tape.size() ? seed : draft[pos-tape.size()-1];
        };
        for (size_t i = 0; i < (strong_only && !warm_four ? 1u : orders.size()); ++i) {
            const size_t n = orders[i];
            if (end < n) continue;
            const size_t slot = key(end, n, read);
            for (const auto * bank : {&generated, &prompt}) {
                const size_t at = (*bank)[i][slot];
                if (at < n || at >= tape.size() || (bank == &generated && tape.size()-at > window)) continue;
                size_t j = 0;
                while (j < n && tape[at-n+j] == read(end-n+j)) ++j;
                if (j != n) continue;
                // Reuse the existing three-token index. Require the fourth ID too on a warm probe.
                if (warm_four && n == 3 && (at < 4 || end < 4 || tape[at-4] != read(end-4))) continue;
                const size_t len = std::min(cap-draft.size(), tape.size()-at);
                if (strong_only && len < std::max(minimum, std::min<size_t>(4, cap))) continue;
                if (std::any_of(tape.begin()+at, tape.begin()+at+len, [](token t) { return t < 0; })) continue;
                draft.insert(draft.end(), tape.begin()+at, tape.begin()+at+len);
                return warm_four && n == 3 ? 4 : n;
            }
        }
        return 0;
    }
};

// B=1 deferred draft KV. h contains initial carry and one target state per row.
struct journal {
    tokens ids;
    std::vector<float> h;
    size_t width = 0;
    token start = 0;

    float * push(token pos, token id, const std::vector<float> & carry) {
        if (ids.empty()) { start = pos; width = carry.size(); h = carry; }
        if (pos != start + static_cast<token>(ids.size())) throw std::logic_error("noncontiguous KV");
        ids.push_back(id);
        if (!width) return nullptr;
        h.resize((ids.size()+1)*width);
        return h.data()+ids.size()*width;
    }
    void trim(token next) {
        if (next < start || size_t(next-start) > ids.size()) throw std::logic_error("bad KV trim");
        ids.resize(size_t(next-start));
        h.resize((ids.size()+1)*width);
    }
};
} // namespace chonk_suffix
