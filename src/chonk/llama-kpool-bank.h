#pragma once

#include "../llama-arch.h"

#include "ggml-cpp.h"

#include <cstdint>
#include <functional>
#include <map>
#include <vector>

class llama_io_write_i;
class llama_io_read_i;

// Type of the indexer key cache.
// Only qwen4exp separates it from the attention K cache: its pooled keys are the means of raw rows that went through
// the cache type first, and a type below 8 bits per weight picks other blocks. Every other model keeps type_k.
// requested: GGML_TYPE_COUNT = auto
ggml_type llama_kpool_type_k_idx(llm_arch arch, ggml_type type_k, ggml_type requested, bool compact);

struct llama_kpool_compact_params {
    llm_arch  arch;
    uint32_t  kpool;       // 0: no k-pool indexer
    uint32_t  n_seq_max;
    ggml_type requested;   // type_k_idx, GGML_TYPE_COUNT = auto
    bool      image_input; // M-RoPE input is possible
};

// nullptr when the compact layout can serve the context, else why it falls back to the legacy one
const char * llama_kpool_compact_reject(const llama_kpool_compact_params & params);

// Which raw keys of the single sequence are still in the ring.
// A token is known by its rank in the sequence. Its raw key is in ring row rank % n_ring.
struct llama_kpool_track {
    static constexpr uint32_t NONE = UINT32_MAX;

    uint32_t kpool  = 0;
    uint32_t n_ring = 0;

    uint32_t n      = 0;     // tokens in the sequence
    uint32_t lo     = 0;     // raw keys of the ranks [lo, n) are live
    uint32_t anchor = NONE;  // length that a restored checkpoint can be cut to, although its tail is below lo
    bool     broken = false; // the checkpoint tail replaced live rows: only a cut to the anchor (or to 0) is valid

    void append(uint32_t n_tokens);

    // cutting to n_keep tokens re-pools the group that n_keep splits, so its raw keys must be live
    bool can_cut(uint32_t n_keep) const;
    void cut    (uint32_t n_keep);

    void restore(uint32_t n_tokens, uint32_t n_raw);
};

// Compact QSA index: the pooled keys of one sequence, dense and in pool order, plus a ring with the last raw keys.
//
//   legacy : [raw key | pooled key] per cell, the pooled keys are gathered by cell at every step
//   compact: pooled [n_embd, n_slots], pool i is row i, so the scorer reads a plain view
//            raw    [n_embd, n_ring],  rank r is row r % n_ring
//
// The pools of a sequence are kpool consecutive tokens, so appending, or cutting the end inside the ring, touches only
// the last group. Every other edit moves tokens between groups whose raw keys are gone and is refused by the owner.
class llama_kpool_bank {
public:
    struct params {
        uint32_t n_embd;      // indexer head size
        uint32_t kpool;
        uint32_t n_ctx;       // cells of the attention cache
        uint32_t n_seq_max;
        uint32_t n_ubatch;
        uint32_t n_rollback;  // tokens that a cut can always remove, on top of a whole ubatch
    };

    struct layer_desc {
        int32_t                    il;
        ggml_backend_buffer_type_t buft;
    };

    // allocates the tensors of a context and keeps both alive as long as the bank
    using alloc_fn = std::function<void(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft)>;

    static constexpr ggml_type TYPE           = GGML_TYPE_F16;
    static constexpr uint32_t  MIN_ROLLBACK   = 512;
    static constexpr uint32_t  STATE_MAGIC    = 0x3142504bu; // "KPB1", never a valid stream count of the legacy section
    static constexpr uint32_t  STATE_VERSION  = 1;

    llama_kpool_bank(const params & p, const std::vector<layer_desc> & layers, const alloc_fn & alloc);

    // rows of the padded pool view that the graph scores, the last one is always unused
    static uint32_t pad(uint32_t n_pool);

    uint32_t get_n_embd  () const { return prm.n_embd; }
    uint32_t get_kpool   () const { return prm.kpool; }
    uint32_t get_n_slots () const { return n_slots; }
    uint32_t get_n_ring  () const { return track.n_ring; }
    uint32_t get_n_ubatch() const { return prm.n_ubatch; }

    uint32_t get_n     () const { return track.n; }
    uint32_t get_n_pool() const { return track.n/prm.kpool; }

    bool is_broken() const { return track.broken; }

    //
    // sequence edits
    //

    void append(uint32_t n_tokens) { track.append(n_tokens); }

    // remove the tokens with ranks [i0, i1). false when it is not a cut of the end, or reaches below the ring
    bool can_remove(uint32_t i0, uint32_t i1) const;
    void remove    (uint32_t i0, uint32_t i1);

    void clear() { track.cut(0); }

    //
    // graph
    //

    ggml_tensor * get_pooled(int32_t il) const;
    ggml_tensor * get_raw   (int32_t il) const;

    // write the raw keys of the ubatch, returns the ring after the write
    ggml_tensor * build_store_raw(ggml_context * ctx, int32_t il, ggml_tensor * k_raw, ggml_tensor * k_idxs) const;

    // write the new pooled keys, returns the first n_pool of them as [n_embd, 1, n_pool], contiguous and without a gather
    ggml_tensor * build_store_pooled(ggml_context * ctx, int32_t il, ggml_tensor * k_new, ggml_tensor * idxs, int64_t n_pool) const;

    //
    // graph inputs, for the last n_tokens tokens appended
    //

    // pools completed by the last n_tokens tokens: [first, get_n_pool())
    uint32_t new_pool_first(uint32_t n_tokens) const;

    void set_input_k_idxs(int64_t * data, uint32_t n_tokens) const;

    // members: [kpool, n_new] ring rows, slots: [n_new] pooled rows
    // the entries past the new pools write unused slots
    void set_input_new(int32_t * members, int64_t * slots, uint32_t n_new, uint32_t n_tokens) const;

    //
    // state, all readers throw on a mismatch and never convert rows
    //

    // the whole index
    void state_write(llama_io_write_i & io, bool empty) const;
    void state_read (llama_io_read_i  & io, uint32_t n_tokens); // n_tokens: what the attention cache restored

    // checkpoint: only the raw keys of the incomplete last group, the pooled keys before it are append only
    void state_write_tail(llama_io_write_i & io, int32_t pos_last) const;
    // pos_at: position of a rank in the attention cache, which a checkpoint does not restore
    void state_read_tail (llama_io_read_i  & io, uint32_t n_tokens, const std::function<int32_t(uint32_t)> & pos_at);

private:
    struct layer {
        ggml_tensor * pooled;
        ggml_tensor * raw;
    };

    struct header;

    header make_header(uint32_t kind) const;
    void   read_header(llama_io_read_i & io, uint32_t kind, header & h) const;

    // the ring rows of the ranks [r0, r1), split where the ring wraps
    void for_ring(uint32_t r0, uint32_t r1, const std::function<void(size_t offs, size_t size)> & fn) const;

    const params prm;

    uint32_t n_slots  = 0;
    uint32_t n_window = 0;

    std::map<int32_t, layer> layers;

    llama_kpool_track track;
};
