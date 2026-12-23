#include "ngram-mod.h"

#include <algorithm>

//
// common_ngram_mod
//

common_ngram_mod::common_ngram_mod(uint16_t n, size_t size) : n(n), used(0) {
    entries.resize(size);

    reset();
}

size_t common_ngram_mod::idx(const entry_t * tokens) const {
    size_t res = 0;

    for (size_t i = 0; i < n; ++i) {
        res = res*6364136223846793005ULL + tokens[i];
    }

    res = res % entries.size();

    return res;
}

void common_ngram_mod::add(const entry_t * tokens) {
    const size_t i = idx(tokens);

    if (entries[i] == EMPTY) {
        used++;
    }

    entries[i] = tokens[n];
}

common_ngram_mod::entry_t common_ngram_mod::get(const entry_t * tokens) const {
    const size_t i = idx(tokens);

    return entries[i];
}

void common_ngram_mod::reset() {
    std::fill(entries.begin(), entries.end(), EMPTY);
    used = 0;
}

size_t common_ngram_mod::get_n() const {
    return n;
}

size_t common_ngram_mod::get_used() const {
    return used;
}

size_t common_ngram_mod::size() const {
    return entries.size();
}

size_t common_ngram_mod::size_bytes() const {
    return entries.size() * sizeof(entries[0]);
}

//
// common_ngram_exact_index
//

static size_t next_pow2_min(size_t v, size_t min_v) {
    size_t p = min_v;
    while (p < v && p <= (SIZE_MAX >> 1)) {
        p <<= 1;
    }
    return p;
}

common_ngram_exact_index::common_ngram_exact_index(uint16_t n, size_t max_history, size_t n_buckets)
    : n(std::max<size_t>(1, n))
    , max_history(std::max<size_t>(this->n + 2, max_history))
{
    const size_t pow2_buckets = next_pow2_min(n_buckets, 1024);
    bucket_mask = pow2_buckets - 1;
    head.assign(pow2_buckets, 0);
    tokens.reserve(std::min<size_t>(this->max_history, 4096));
    prev.reserve(std::min<size_t>(this->max_history, 4096));
}

void common_ngram_exact_index::reset(size_t prompt_size) {
    tokens.clear();
    prev.clear();
    std::fill(head.begin(), head.end(), 0u);
    prompt_len   = prompt_size;
    seq_offset   = 0;
    last_seq_len = 0;
    indexed_to   = 0;
    base         = 0;
}

void common_ngram_exact_index::swap(common_ngram_exact_index & other) noexcept {
    std::swap(n, other.n);
    std::swap(max_history, other.max_history);
    std::swap(bucket_mask, other.bucket_mask);
    std::swap(prompt_len, other.prompt_len);
    std::swap(seq_offset, other.seq_offset);
    std::swap(last_seq_len, other.last_seq_len);
    std::swap(indexed_to, other.indexed_to);
    std::swap(base, other.base);
    tokens.swap(other.tokens);
    head.swap(other.head);
    prev.swap(other.prev);
}

size_t common_ngram_exact_index::hash_key(const entry_t * key) const {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) (uint32_t) key[i];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return (size_t) (h & bucket_mask);
}

void common_ngram_exact_index::insert_pos(uint32_t pos) {
    const size_t b = hash_key(tokens.data() + pos);
    prev[pos] = head[b];
    head[b]   = pos + 1;
}

void common_ngram_exact_index::rebuild_index() {
    std::fill(head.begin(), head.end(), 0u);
    prev.assign(tokens.size(), 0u);
    indexed_to = 0;
    while (indexed_to + n < tokens.size()) {
        insert_pos((uint32_t) indexed_to);
        ++indexed_to;
    }
}

void common_ngram_exact_index::sync(const entry_t * seq, size_t len, size_t prompt_size) {
    if (seq == nullptr || len == 0) {
        reset(prompt_size);
        return;
    }

    const bool length_rewound = len < last_seq_len;
    const bool tail_mismatch  = !length_rewound && last_seq_len > 0 && !tokens.empty() && seq[last_seq_len - 1] != tokens.back();
    if (length_rewound || tail_mismatch) {
        reset(prompt_size);
    }

    if (prompt_len == 0 && prompt_size > 0) {
        prompt_len = prompt_size;
    }

    if (len == last_seq_len) {
        return;
    }

    const size_t add_count = len - last_seq_len;
    if (tokens.size() - base + add_count > max_history) {
        // Slide the window. Rebuilding is only needed when the buffer is full (once per max_history tokens)
        // or when the caller changed history in place.
        const size_t start = len - max_history;
        if (tokens.size() + add_count > 2*max_history || start >= last_seq_len ||
                !std::equal(seq + start, seq + last_seq_len, tokens.begin() + (start - seq_offset))) {
            tokens.assign(seq + start, seq + len);
            seq_offset   = start;
            last_seq_len = len;
            base         = 0;
            rebuild_index();
            return;
        }
        base = start - seq_offset;
    }

    tokens.insert(tokens.end(), seq + last_seq_len, seq + len);
    prev.resize(tokens.size(), 0u);
    last_seq_len = len;

    // Immediate zero-lag indexing of every newly committed n-gram with a known next token
    while (indexed_to + n < tokens.size()) {
        insert_pos((uint32_t) indexed_to);
        ++indexed_to;
    }
}

common_ngram_exact_index::match_result common_ngram_exact_index::draft(
        const entry_t * suffix,
        size_t          suffix_len,
        entry_t         last_token,
        entry_t *       out,
        size_t          n_max,
        size_t          n_min,
        bool            allow_partial,
        size_t          min_partial,
        bool            unique_only,
        int             source_override,
        size_t          max_probe) const {
    match_result res;
    if (out == nullptr || n_max == 0 || tokens.size() - base <= n || suffix_len + 1 < n) {
        return res;
    }

    const size_t tail_len = n - 1;
    if (tail_len > 0 && suffix == nullptr) {
        return res;
    }
    std::vector<entry_t> key(n);
    for (size_t i = 0; i < tail_len; ++i) {
        key[i] = suffix[suffix_len - tail_len + i];
    }
    key[tail_len] = last_token;

    const size_t b = hash_key(key.data());
    uint32_t cur = head[b];

    size_t probes        = 0;
    size_t matches_found = 0;
    size_t best_ctx_len  = 0;
    size_t best_avail    = 0;
    size_t best_end      = 0;
    size_t best_pos      = 0;
    const size_t min_good_avail = std::min<size_t>(n_max, std::max<size_t>(n_min, 8));
    constexpr size_t max_back_ext = 64;

    // Hash bucket chains are linked newest-first (head -> most recent pos -> older pos).
    // The first position before the window therefore ends the chain.
    while (cur > base && probes < max_probe) {
        const uint32_t p = cur - 1;
        cur = prev[p];
        ++probes;

        if ((size_t) p + n >= tokens.size()) {
            continue;
        }

        // Exact full-span confirmation (rejects modulo hash collisions)
        bool exact = true;
        for (size_t j = 0; j < n; ++j) {
            if (tokens[p + j] != key[j]) {
                exact = false;
                break;
            }
        }
        if (!exact) {
            res.n_collisions++;
            continue;
        }

        ++matches_found;
        // Extend backward to compute true longest contiguous suffix match (eliminates short 4-gram collisions)
        size_t ctx_len = n;
        const size_t max_k = std::min<size_t>(std::min<size_t>((size_t) p - base, suffix_len - tail_len), max_back_ext);
        for (size_t k = 1; k <= max_k; ++k) {
            if (tokens[(size_t) p - k] != suffix[suffix_len - tail_len - k]) {
                break;
            }
            ++ctx_len;
        }

        const size_t end   = (size_t) p + n;
        const size_t avail = tokens.size() - end;
        const bool better =
            (best_avail == 0) ||
            (ctx_len > best_ctx_len) ||
            (ctx_len == best_ctx_len && best_avail < min_good_avail && avail > best_avail);
        // Note: on equal ctx_len with best_avail >= min_good_avail, keep the earlier-probed (MORE RECENT) match!
        if (better) {
            best_ctx_len = ctx_len;
            best_avail   = avail;
            best_end     = end;
            best_pos     = seq_offset + p;
        }
        if (unique_only && matches_found > 1) {
            return res;
        }
    }

    const bool probe_exhausted = (cur > base);
    if (matches_found == 0 || best_avail == 0 || (unique_only && probe_exhausted)) {
        return res;
    }

    const size_t eff_len    = std::min(best_avail, n_max);
    const bool   is_partial = best_avail < n_min;
    if (is_partial) {
        if (!allow_partial || eff_len < std::max<size_t>(1, min_partial)) {
            return res;
        }
    }

    for (size_t i = 0; i < eff_len; ++i) {
        out[i] = tokens[best_end + i];
    }

    res.len       = eff_len;
    res.match_len = best_ctx_len;
    res.src_pos   = best_pos;
    res.unique    = (matches_found == 1 && !probe_exhausted);
    res.partial   = is_partial;
    if (source_override != SOURCE_NONE) {
        res.source = source_override;
    } else {
        const size_t abs_end = seq_offset + best_end;
        res.source = abs_end < prompt_len ? SOURCE_PROMPT : SOURCE_OUTPUT;
    }
    return res;
}

size_t common_ngram_exact_index::size_bytes() const {
    return tokens.size() * sizeof(tokens[0]) +
           head.size()   * sizeof(head[0])   +
           prev.size()   * sizeof(prev[0]);
}
