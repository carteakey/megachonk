#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// Pure-C++ batched prefill staging copy-plan builder (U4).
// Shared between ggml-cuda/internal-ops.cu, llama-moe-cache.cpp, and CPU unit tests.
// Enforces deduplication, alignment, byte bounds, zero destination/source overlap,
// contiguous coalescing, and H2D/D2D partitioning for cudaMemcpyBatchAsync.

struct chonk_prefill_copy_op {
    void       * dst    = nullptr;
    const void * src    = nullptr;
    size_t       bytes  = 0;
    bool         device = false; // true = D2D, false = pinned H2D
};

enum class chonk_prefill_push_status {
    ok = 0,
    coalesced,
    deduplicated,
    full,
    invalid_overlap,
    invalid_args,
};

struct chonk_prefill_copy_plan {
    static constexpr size_t max_ops = 256;

    std::array<chonk_prefill_copy_op, max_ops> ops = {};
    size_t count            = 0;
    size_t total_bytes      = 0;
    size_t coalesced_merges = 0;
    size_t dedup_drops      = 0;

    static bool range_valid(uintptr_t base, size_t len) {
        return len > 0 && base <= UINTPTR_MAX - len;
    }

    static bool ranges_overlap(uintptr_t a_beg, size_t a_len, uintptr_t b_beg, size_t b_len) {
        if (!range_valid(a_beg, a_len) || !range_valid(b_beg, b_len)) {
            return false;
        }
        const uintptr_t a_end = a_beg + a_len;
        const uintptr_t b_end = b_beg + b_len;
        return a_beg < b_end && b_beg < a_end;
    }

    bool overlaps_dst(const void * dst, size_t bytes) const {
        if (dst == nullptr || bytes == 0) {
            return false;
        }
        const uintptr_t d_beg = reinterpret_cast<uintptr_t>(dst);
        for (size_t i = 0; i < count; ++i) {
            const uintptr_t o_beg = reinterpret_cast<uintptr_t>(ops[i].dst);
            if (ranges_overlap(d_beg, bytes, o_beg, ops[i].bytes)) {
                return true;
            }
        }
        return false;
    }

    chonk_prefill_push_status push(
            void * dst, const void * src, size_t bytes, bool device,
            size_t align = 1, uintptr_t dst_base = 0, size_t dst_limit = 0) {
        if (dst == nullptr || src == nullptr || bytes == 0) {
            return chonk_prefill_push_status::invalid_args;
        }
        const uintptr_t d_beg = reinterpret_cast<uintptr_t>(dst);
        const uintptr_t s_beg = reinterpret_cast<uintptr_t>(src);
        if (!range_valid(d_beg, bytes) || !range_valid(s_beg, bytes)) {
            return chonk_prefill_push_status::invalid_args;
        }
        if (align > 1) {
            if ((d_beg % align) != 0 || (s_beg % align) != 0 || (bytes % align) != 0) {
                return chonk_prefill_push_status::invalid_args;
            }
        }
        if (dst_limit > 0) {
            if (!range_valid(dst_base, dst_limit) || d_beg < dst_base || (d_beg - dst_base) + bytes > dst_limit) {
                return chonk_prefill_push_status::invalid_args;
            }
        }
        // Self-overlap in a D2D copy is undefined in async batch memcpy.
        if (device && ranges_overlap(d_beg, bytes, s_beg, bytes)) {
            return chonk_prefill_push_status::invalid_overlap;
        }

        // Check exact duplicates and destination/source overlap against queued ops.
        for (size_t i = 0; i < count; ++i) {
            const auto & o = ops[i];
            const uintptr_t o_dst = reinterpret_cast<uintptr_t>(o.dst);
            const uintptr_t o_src = reinterpret_cast<uintptr_t>(o.src);
            if (o.dst == dst && o.src == src && o.bytes == bytes && o.device == device) {
                ++dedup_drops;
                return chonk_prefill_push_status::deduplicated;
            }
            if (ranges_overlap(d_beg, bytes, o_dst, o.bytes)) {
                return chonk_prefill_push_status::invalid_overlap;
            }
            // D2D copies within a cudaMemcpyBatchAsync may execute in any order:
            // disallow any dst overlapping another D2D op's src (and vice versa).
            if (o.device && ranges_overlap(d_beg, bytes, o_src, o.bytes)) {
                return chonk_prefill_push_status::invalid_overlap;
            }
            if (device && ranges_overlap(s_beg, bytes, o_dst, o.bytes)) {
                return chonk_prefill_push_status::invalid_overlap;
            }
        }

        // Coalesce with an adjacent contiguous copy of the same kind (check tail first).
        auto try_coalesce = [&](chonk_prefill_copy_op & prev) -> bool {
            if (prev.device != device) {
                return false;
            }
            const uintptr_t p_dst = reinterpret_cast<uintptr_t>(prev.dst);
            const uintptr_t p_src = reinterpret_cast<uintptr_t>(prev.src);
            if (p_dst + prev.bytes == d_beg && p_src + prev.bytes == s_beg) {
                prev.bytes += bytes;
                total_bytes += bytes;
                ++coalesced_merges;
                return true;
            }
            if (d_beg + bytes == p_dst && s_beg + bytes == p_src) {
                prev.dst = dst;
                prev.src = src;
                prev.bytes += bytes;
                total_bytes += bytes;
                ++coalesced_merges;
                return true;
            }
            return false;
        };

        if (count > 0 && try_coalesce(ops[count - 1])) {
            return chonk_prefill_push_status::coalesced;
        }
        for (size_t i = 0; i + 1 < count; ++i) {
            if (try_coalesce(ops[i])) {
                return chonk_prefill_push_status::coalesced;
            }
        }

        if (count >= max_ops) {
            return chonk_prefill_push_status::full;
        }
        ops[count++] = { dst, src, bytes, device };
        total_bytes += bytes;
        return chonk_prefill_push_status::ok;
    }

    // Partition ops into [0, n_h2d) H2D copies and [n_h2d, count) D2D copies.
    // Returns n_h2d so cudaMemcpyBatchAsync needs at most 2 attribute blocks.
    size_t partition_by_kind() {
        auto it = std::stable_partition(ops.begin(), ops.begin() + count,
            [](const chonk_prefill_copy_op & op) { return !op.device; });
        return static_cast<size_t>(it - ops.begin());
    }

    void clear() {
        count = 0;
        total_bytes = 0;
    }

    // Overlap ratio |prev intersect cur| / |cur| for cross-ubatch resident-bank delta reuse (>= 0.50).
    static double route_overlap_ratio(const uint8_t * prev_used, const uint8_t * cur_used, int n_expert) {
        if (!prev_used || !cur_used || n_expert <= 0) {
            return 0.0;
        }
        size_t n_cur = 0;
        size_t n_both = 0;
        for (int e = 0; e < n_expert; ++e) {
            if (cur_used[e]) {
                ++n_cur;
                if (prev_used[e]) {
                    ++n_both;
                }
            }
        }
        return n_cur > 0 ? static_cast<double>(n_both) / static_cast<double>(n_cur) : 0.0;
    }
};
