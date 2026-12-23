#pragma once

#include <cstdint>
#include <vector>
#include <cstddef>

//
// common_ngram_mod
// ref: https://github.com/ggml-org/llama.cpp/pull/19164
//

// basic n-gram hasher
struct common_ngram_mod {
    using entry_t = int32_t;

    static constexpr entry_t EMPTY = -1;

    common_ngram_mod(uint16_t n, size_t size);

    size_t  idx(const entry_t * tokens) const;
    void    add(const entry_t * tokens);
    entry_t get(const entry_t * tokens) const; // return -1 if not found

    void reset();

    size_t get_n()    const;
    size_t get_used() const;

    size_t size()       const;
    size_t size_bytes() const;

private:
    size_t n; // ngram size to hash

    size_t used;

    std::vector<entry_t> entries;
};

// Session-isolated exact source-span index.
// Confirms all n suffix tokens against committed source history before proposing any continuation.
struct common_ngram_exact_index {
    using entry_t = common_ngram_mod::entry_t;

    enum source_kind : int {
        SOURCE_NONE          = 0,
        SOURCE_PROMPT        = 1,
        SOURCE_OUTPUT        = 2,
        SOURCE_PRIOR_SESSION = 3,
    };

    struct match_result {
        size_t len          = 0;
        size_t match_len    = 0; // total contiguous exact suffix tokens matched (>= n when len > 0)
        size_t src_pos      = 0;
        int    source       = SOURCE_NONE;
        bool   unique       = false;
        bool   partial      = false;
        size_t n_collisions = 0;
    };

    common_ngram_exact_index(uint16_t n, size_t max_history = 65536, size_t n_buckets = 262144);

    void reset(size_t prompt_size = 0);
    void swap(common_ngram_exact_index & other) noexcept;

    // Synchronize index against the full committed token sequence (prompt + accepted outputs).
    // Performs immediate zero-lag indexing and bounds memory to max_history tokens.
    void sync(const entry_t * seq, size_t len, size_t prompt_size);

    // Propose up to n_max exact-confirmed continuation tokens following [suffix tail, last_token].
    match_result draft(
            const entry_t * suffix,
            size_t          suffix_len,
            entry_t         last_token,
            entry_t *       out,
            size_t          n_max,
            size_t          n_min,
            bool            allow_partial,
            size_t          min_partial,
            bool            unique_only,
            int             source_override = SOURCE_NONE,
            size_t          max_probe = 32) const;

    size_t get_n()          const { return n; }
    size_t get_history()    const { return tokens.size() - base; }
    size_t get_prompt_len() const { return prompt_len; }
    size_t size_bytes()     const;
    bool   empty()          const { return tokens.empty(); }

private:
    size_t hash_key(const entry_t * key) const;
    void   insert_pos(uint32_t pos);
    void   rebuild_index();

    size_t n;
    size_t max_history;
    size_t bucket_mask; // head.size() - 1 (power of 2)

    size_t prompt_len   = 0;
    size_t seq_offset   = 0;
    size_t last_seq_len = 0;
    size_t indexed_to   = 0;
    size_t base         = 0; // local start of the live window; older positions are ignored until the next rebuild

    std::vector<entry_t>  tokens; // committed history [seq_offset, last_seq_len), up to 2*max_history long
    std::vector<uint32_t> head;   // hash bucket -> (local_pos + 1), 0 = empty
    std::vector<uint32_t> prev;   // local_pos -> previous (local_pos + 1) in bucket chain
};
