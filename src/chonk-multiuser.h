#pragma once

// Shared multi-user / multi-agent serving policy for -np 8/16/32.
// Header-only C++17 so unit tests can check RS sizing, split policy, expert
// union, and MMID dispatch without a GPU or a loaded model.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable : 4996) // getenv is the project-wide env switch path
#endif

inline bool chonk_env_flag_default_on(const char * name) {
    const char * env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return !(env[0] == '0' && env[1] == '\0');
}

inline bool chonk_multiuser_coalesce_enabled() {
    return chonk_env_flag_default_on("LLAMA_CHONK_MULTI_SLOT");
}

inline int32_t chonk_env_i32(const char * name, int32_t fallback) {
    const char * env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return fallback;
    }
    char * end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0') {
        return fallback;
    }
    return (int32_t) v;
}

// Extra recurrent snapshot rows, not counting the live state plane.
inline uint32_t chonk_rs_snapshot_slots(uint32_t n_seq_max, uint32_t n_rs_seq) {
    return n_seq_max * n_rs_seq;
}

inline uint32_t chonk_rs_rows(uint32_t mem_size, uint32_t n_rs_seq, bool rs_replay) {
    return mem_size * (rs_replay ? 1u : 1u + n_rs_seq);
}

// True when seq/idx land inside the dense RS table of `mem_size` cells.
inline bool chonk_rs_index_ok(uint32_t seq, uint32_t idx, uint32_t n_seq_max,
        uint32_t n_rs_seq, uint32_t mem_size) {
    if (n_seq_max == 0 || mem_size == 0 || seq >= n_seq_max || idx > n_rs_seq) {
        return false;
    }
    const uint32_t rows = chonk_rs_rows(mem_size, n_rs_seq, false);
    const uint32_t row  = idx * mem_size + std::min(seq, mem_size - 1);
    return row < rows;
}

// Clamp recurrent rollback snapshots for multi-sequence serving.
// n_seq_max > 1 already caps W at 2. At -np 16/32 that still doubles VRAM
// versus one snapshot, so cap W at 1. Plain serving keeps n_rs_seq == 0.
inline uint32_t chonk_clamp_n_rs_seq(uint32_t n_seq_max, uint32_t n_rs_seq, bool plain_serving) {
    if (n_rs_seq == 0) {
        return 0;
    }
    const int32_t env_max = chonk_env_i32("LLAMA_CHONK_RS_SEQ_MAX", -1);
    if (env_max >= 0) {
        return std::min(n_rs_seq, (uint32_t) env_max);
    }
    if (n_seq_max >= 16 || (plain_serving && n_seq_max > 1)) {
        return std::min(n_rs_seq, 1u);
    }
    if (n_seq_max > 1 && n_rs_seq > 2) {
        return 2;
    }
    return n_rs_seq;
}

// Non-unified KV caches slice contiguous stream ranges [s0..s1] and require
// ascending contiguous slot ids per ubatch (sequential = true). Unified KV
// (-kvu) merges arbitrary non-consecutive slots into one wave safely.
inline bool chonk_multiuser_sequential_split(bool unified, uint32_t n_seq_max) {
    (void) n_seq_max;
    return !unified;
}

// Keep a merged decode/verify ubatch inside the in-graph MoE cache window.
inline int32_t chonk_multiuser_draft_cap(int32_t n_parallel, int32_t n_draft, int32_t max_in_graph = 32) {
    if (n_draft < 0) {
        n_draft = 0;
    }
    if (!chonk_multiuser_coalesce_enabled() || n_parallel < 8 || max_in_graph <= 0) {
        return n_draft;
    }
    const int32_t per_slot = std::max(1, max_in_graph / n_parallel);
    return std::min(n_draft, std::max(0, per_slot - 1));
}

inline uint32_t chonk_multiuser_decode_width(uint32_t n_parallel, uint32_t n_draft) {
    return n_parallel * (1u + n_draft);
}

inline bool chonk_moe_in_graph_ok(int64_t n_tokens, int64_t max_in_graph,
        int64_t n_slots, int64_t n_expert_used, int64_t n_expert) {
    if (n_tokens < 1 || max_in_graph < 1 || n_tokens > max_in_graph) {
        return false;
    }
    if (n_expert_used <= 0) {
        return false;
    }
    const int64_t need = std::min(n_tokens * n_expert_used, n_expert > 0 ? n_expert : n_tokens * n_expert_used);
    return n_slots >= need;
}

// Borrow stays available at -np 8/16/32 when the cache can look up that width.
inline uint32_t chonk_moe_borrow_width(uint32_t limit, uint32_t seqs, uint32_t ubatch, uint32_t supported) {
    if (seqs == 0 || limit == 0) {
        return 0;
    }
    if (seqs > limit) {
        const bool wide_np = seqs == 8 || seqs == 16 || seqs == 32 || seqs == 64;
        if (!(wide_np && supported >= seqs && seqs <= 64)) {
            if (limit != 31 || (seqs != 32 && seqs != 64) || supported < seqs) {
                return 0;
            }
        }
        limit = seqs;
    }
    return ubatch > limit ? limit : 0;
}

// Unique experts across every slot of a merged ubatch. Misses upload once.
inline size_t chonk_expert_union(const int32_t * ids, size_t n_ids, int32_t n_expert,
        int32_t * out, size_t out_cap) {
    if (ids == nullptr || out == nullptr || n_expert <= 0) {
        return 0;
    }
    std::vector<uint8_t> seen((size_t) n_expert, 0);
    size_t n = 0;
    for (size_t i = 0; i < n_ids; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert || seen[(size_t) e]) {
            continue;
        }
        seen[(size_t) e] = 1;
        if (n < out_cap) {
            out[n] = e;
        }
        ++n;
    }
    return n;
}

enum chonk_mmid_kernel {
    CHONK_MMID_NONE = 0,
    CHONK_MMID_MMVQ,
    CHONK_MMID_MMQ_FEW,
    CHONK_MMID_MMQ,
    CHONK_MMID_M131,
};

// Host-side mirror of mm.cu MUL_MAT_ID dispatch at serving widths.
// mmq-few covers 2..24 columns. M=32 uses mmq, or m131 on sm_120a at M>=16.
inline chonk_mmid_kernel chonk_mmid_dispatch(int32_t ncols, int32_t cc, bool sm120a_tc) {
    if (ncols <= 0) {
        return CHONK_MMID_NONE;
    }
    if (sm120a_tc && cc == 1200 && ncols >= 16 && ncols <= 4096) {
        return CHONK_MMID_M131;
    }
    if (ncols <= 2) {
        return CHONK_MMID_MMVQ;
    }
    if (ncols <= 24) {
        return CHONK_MMID_MMQ_FEW;
    }
    return CHONK_MMID_MMQ;
}
