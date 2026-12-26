#pragma once

// Drafts that need no model: exact cycles and numbers with a constant step (CHONK_SUFFIX_PATTERNS=1), and the flags of the
// adaptive MTP depth (CHONK_ADAPTIVE_MTP_DP=1), which chonk::DraftPolicy picks. Both are off by default. The target
// verifies every proposed token, so a wrong guess costs time.

#include "chonk_suffix_hybrid.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace chonk_patterns {

using chonk_suffix::token;
using chonk_suffix::tokens;

constexpr size_t MAX_DRAFT  = 31;  // 32 rows with the seed
constexpr size_t MAX_CYCLE  = 64;  // tokens
constexpr size_t MIN_FRAME  = 2;   // tokens of one repetition of a numeric template
constexpr size_t MAX_FRAME  = 48;
constexpr size_t MAX_MOVING = 2;   // numbers that change per frame
constexpr size_t MAX_DIGITS = 15;  // no overflow in int64_t
constexpr size_t WINDOW     = 256; // newest tokens that the detectors read

inline bool enabled() {
    const char * v = std::getenv("CHONK_SUFFIX_PATTERNS");
    return v && !std::strcmp(v, "1");
}

enum kind { NONE, CYCLE, NUMERIC };

struct proposal {
    kind   type   = NONE;
    size_t period = 0; // tokens of the newest repetition
    size_t match  = 0; // verified tokens after the first repetition, comparable to the length of a suffix match
    tokens ids;
};

// The tail repeats its last `period` tokens at least twice. Takes the longest repeated stretch, then the shortest period:
// a doubled token at the end of a longer cycle is not the cycle.
inline proposal find_cycle(const tokens & tail, size_t cap) {
    proposal out;
    const size_t n = tail.size();
    size_t longest = 0;
    for (size_t p = 1; p <= MAX_CYCLE && 2*p <= n; ++p) {
        size_t match = 0;
        while (match + p < n && tail[n-1-match] == tail[n-1-match-p]) { ++match; }
        if (match < p || match + p <= longest) { continue; }
        longest    = match + p;
        out.type   = CYCLE;
        out.period = p;
        out.match  = match;
    }
    cap = std::min(cap, MAX_DRAFT);
    if (out.type == NONE || !cap) { return {}; }
    for (size_t i = 0; i < cap; ++i) { out.ids.push_back(tail[n - out.period + i % out.period]); }
    return out;
}

// A run of digit tokens is one number, everything else is compared by token id.
struct symbol {
    bool        number = false;
    token       id     = -1;
    std::string prefix; // text before the digits in the first token, for example a space
    std::string digits;
    int64_t     value  = 0;
    size_t      at     = 0; // in the tail
    size_t      len    = 1; // tokens
};

// cut: tokens before the tail exist, so a number at its start can be incomplete.
template<class Piece>
std::vector<symbol> parse(const tokens & tail, bool cut, Piece && piece) {
    std::vector<symbol> out;
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    for (size_t i = 0; i < tail.size(); ++i) {
        const std::string & text = piece(tail[i]);
        size_t first = text.size();
        while (first && digit(text[first-1])) { --first; }
        const bool number = first < text.size() && std::none_of(text.begin(), text.begin() + first, digit);
        if (number && !first && !out.empty() && out.back().number) {
            out.back().digits += text;
            ++out.back().len;
            continue;
        }
        symbol s;
        s.at     = i;
        s.id     = tail[i];
        s.number = number;
        if (number) {
            s.prefix = text.substr(0, first);
            s.digits = text.substr(first);
        }
        out.push_back(std::move(s));
    }
    if (cut && !out.empty() && out[0].number) { out.erase(out.begin()); }
    for (auto & s : out) {
        s.value = s.number && s.digits.size() <= MAX_DIGITS ? std::strtoll(s.digits.c_str(), nullptr, 10) : -1;
    }
    return out;
}

inline bool padded(const symbol & s) { return s.digits.size() > 1 && s.digits[0] == '0'; }

// Three frames of one symbol of the template: equal text, or numbers with a constant step, which can be zero.
inline bool progression(const symbol & a, const symbol & b, const symbol & c) {
    if (a.number != b.number || b.number != c.number) { return false; }
    if (!a.number) { return a.id == b.id && b.id == c.id; }
    if (a.value < 0 || b.value < 0 || c.value < 0 || a.prefix != b.prefix || b.prefix != c.prefix) { return false; }
    if ((padded(a) || padded(b) || padded(c)) &&
            (a.digits.size() != b.digits.size() || b.digits.size() != c.digits.size())) { return false; }
    return b.value - a.value == c.value - b.value;
}

// piece(token) returns the text of a token, encode(text) its tokens. A number is only proposed when the tokenizer writes
// the numbers of the template the way they are in the tail, and when the tokens of the next number decode to its text.
template<class Piece, class Encode>
proposal find_numeric(const tokens & tail, bool cut, size_t cap, Piece && piece, Encode && encode) {
    cap = std::min(cap, MAX_DRAFT);
    const auto s = parse(tail, cut, piece);
    if (!cap || s.empty()) { return {}; }

    const auto number = [&](const std::string & text, tokens & ids) {
        ids = encode(text);
        std::string back;
        for (token id : ids) { back += piece(id); }
        return !ids.empty() && back == text;
    };

    // The number at the end can still miss digits: first take it as complete, then as the start of the next one.
    const auto attempt = [&](size_t period, size_t end, proposal & out) {
        if (3*period > end) { return false; }
        const auto ok = [&](size_t i) { return progression(s[i-2*period], s[i-period], s[i]); };
        size_t moving = 0;
        for (size_t i = end - period; i < end; ++i) {
            if (!ok(i)) { return false; }
            moving += s[i].number && s[i].value != s[i-period].value;
        }
        const size_t stop  = s[end-1].at + s[end-1].len;
        const size_t frame = stop - s[end-period].at;
        if (!moving || moving > MAX_MOVING || frame < MIN_FRAME || frame > MAX_FRAME) { return false; }

        tokens ids;
        for (size_t i = end - period; i < end; ++i) {
            if (!s[i].number || s[i].value == s[i-period].value) { continue; }
            if (!number(s[i].prefix + s[i].digits, ids) || ids.size() != s[i].len ||
                    !std::equal(ids.begin(), ids.end(), tail.begin() + s[i].at)) { return false; }
        }

        const size_t open = tail.size() - stop; // tokens of the incomplete number
        tokens next;
        for (size_t k = 0; next.size() < cap + open; ++k) {
            const size_t  i    = end - period + k % period;
            const auto &  c    = s[i];
            const int64_t step = c.number ? c.value - s[i-period].value : 0;
            if (!step) {
                next.insert(next.end(), tail.begin() + c.at, tail.begin() + c.at + c.len);
                continue;
            }
            const int64_t value = c.value + step*int64_t(1 + k/period);
            if (value < 0) { break; }
            std::string text = std::to_string(value);
            if (padded(c) || padded(s[i-period]) || padded(s[i-2*period])) {
                if (text.size() > c.digits.size()) { break; }
                text.insert(0, c.digits.size() - text.size(), '0');
            }
            if (text.size() > MAX_DIGITS || !number(c.prefix + text, ids)) { break; }
            next.insert(next.end(), ids.begin(), ids.end());
        }
        if (next.size() <= open || !std::equal(next.begin(), next.begin() + open, tail.begin() + stop)) { return false; }

        size_t first = end - period;
        while (first > 2*period && ok(first-1)) { --first; }
        out.type   = NUMERIC;
        out.period = frame;
        out.match  = tail.size() - s[first-period].at;
        out.ids.assign(next.begin() + open, next.begin() + std::min(next.size(), open + cap));
        return true;
    };

    const size_t n = s.size();
    proposal out;
    for (size_t period = 2; 3*period <= n && period <= MAX_FRAME; ++period) {
        if (attempt(period, n, out) || (s.back().number && attempt(period, n - 1, out))) { return out; }
    }
    return {};
}

// One per sequence. The gate of the wide suffix drafts sets the length: as many tokens as were verified, more while they
// are accepted, and a pause after a miss.
class proposer {
    std::function<std::string(token)>          decode;
    std::function<tokens(const std::string &)> encode;
    std::unordered_map<token, std::string>     pieces;
    chonk_suffix::wide_gate gate;
    tokens tail;

    const std::string & piece(token id) {
        const auto it = pieces.find(id);
        return it != pieces.end() ? it->second : pieces.emplace(id, decode(id)).first->second;
    }

public:
    size_t n_drafts[3] = {}, n_tokens[3] = {}; // by kind

    proposer() = default;
    proposer(std::function<std::string(token)> decode, std::function<tokens(const std::string &)> encode,
            const chonk_suffix::wide_config & cfg = {}) :
        decode(std::move(decode)), encode(std::move(encode)), gate(cfg) {}

    void reset() { gate.reset(); }

    // The committed tokens and the seed, never a draft.
    proposal find(const tokens & tape, token seed, size_t cap) {
        const size_t keep = std::min(tape.size(), WINDOW - 1);
        tail.assign(tape.end() - keep, tape.end());
        tail.push_back(seed);
        auto cycle   = find_cycle(tail, cap);
        auto numeric = find_numeric(tail, keep < tape.size(), cap, [&](token id) -> const std::string & { return piece(id); }, encode);
        return numeric.match > cycle.match ? numeric : cycle;
    }

    // Call once per round. Returns nothing unless the draft is longer than `than` tokens.
    proposal propose(const tokens & tape, token seed, size_t cap, size_t than) {
        auto p = find(tape, seed, cap);
        const size_t len = gate.plan(p.match, p.ids.size());
        if (len <= than) { return {}; }
        p.ids.resize(len);
        return p;
    }
    // The caller takes this proposal. n_accepted follows in observe().
    void drafted(const proposal & p) {
        gate.drafted(p.ids.size());
        ++n_drafts[p.type];
        n_tokens[p.type] += p.ids.size();
    }
    // Only the first n tokens of the proposal are verified.
    void truncated(size_t n) noexcept { gate.drafted(n); }
    void observe(size_t n_accepted) noexcept { gate.observe(n_accepted); }
};

} // namespace chonk_patterns

namespace chonk_mtp {

inline bool adaptive_depth_enabled() {
    const char * v = std::getenv("CHONK_ADAPTIVE_MTP_DP");
    return v && !std::strcmp(v, "1");
}

// CHONK_ADAPTIVE_MTP_DP_MIN=0 allows rounds without a draft.
inline int depth_min() {
    const char * v = std::getenv("CHONK_ADAPTIVE_MTP_DP_MIN");
    return v && !std::strcmp(v, "0") ? 0 : 1;
}

} // namespace chonk_mtp
