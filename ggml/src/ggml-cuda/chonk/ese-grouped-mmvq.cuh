#pragma once

// Zero-atomic shared-memory expert-grouped compaction for MMVQ (xero00000/ESE style).
// Groups up to CHONK_ESE_MAX_PAIRS (256) (token, slot) routing pairs in shared memory
// via an in-smem bitonic sort + parallel warp-scan run splitter with O(1) dependence
// on ne02 (supports arbitrary pooled VRAM slot banks such as 2,462 / 6,713 / INT32_MAX).
//
// Pure C++17 host/device header: includable both from CUDA/HIP translation units
// (mmvq.cu) and from host-only CPU unit tests (test-chonk-ese-compact.cpp).

#include <cstdint>
#include <cstdlib>

#ifdef __CUDACC__
#    define CHONK_ESE_HD __host__ __device__
#else
#    define CHONK_ESE_HD
#endif

// Compacted expert work entry consumed by mul_mat_vec_q_moe_coalesced.
// Kept in the exact POD layout shared by mm_ids_compact_sm86 and ESE compaction.
struct mm_ids_compact_entry {
    int32_t expert_id;
    int32_t n_tokens;
    uint8_t token_idx[8];
    uint8_t slot_idx[8];
};

namespace chonk_ese {

static constexpr int      CHONK_ESE_MAX_PAIRS   = 256;
static constexpr int      CHONK_ESE_MAX_TOKENS  = 16;
static constexpr int      CHONK_ESE_CHUNK_SIZE  = 8;
static constexpr uint32_t CHONK_ESE_NEG_SORT_ID = 0x80000000u;
static constexpr uint32_t CHONK_ESE_PAD_SORT_ID = 0xFFFFFFFFu;
static constexpr uint64_t CHONK_ESE_PAD_KEY     = ~uint64_t(0);

static inline bool ese_grouped_parse_env(const char * val) {
    return val != nullptr && val[0] != '\0' && std::atoi(val) != 0;
}

static inline bool ese_grouped_mmvq_enabled() {
    static const bool enabled = ese_grouped_parse_env(std::getenv("CHONK_ESE_GROUPED_MMVQ"));
    return enabled;
}

static constexpr CHONK_ESE_HD int ese_next_pow2(int n) {
    int p = 2;
    while (p < n && p < CHONK_ESE_MAX_PAIRS) {
        p <<= 1;
    }
    return p;
}

// Pack (expert_id, tok, slot) into a monotonically sortable uint64_t key:
// - expert_id >= 0 -> upper 32 bits in [0x00000000 .. 0x7FFFFFFF]
// - expert_id <  0 -> upper 32 bits == CHONK_ESE_NEG_SORT_ID (0x80000000),
//   strictly after every valid non-negative expert_id up to INT32_MAX
// - padding lanes  -> CHONK_ESE_PAD_KEY (0xFFFFFFFFFFFFFFFF), strictly last
// - lower 16 bits  -> (tok << 8) | slot preserves ascending (tok, slot) order
//   and avoids integer division during chunk emission.
static constexpr CHONK_ESE_HD uint64_t ese_pack_key(int32_t expert_id, uint8_t tok, uint8_t slot) {
    const uint32_t sid = (expert_id < 0) ? CHONK_ESE_NEG_SORT_ID : (uint32_t) expert_id;
    const uint64_t low = (uint64_t(tok) << 8) | uint64_t(slot);
    return (uint64_t(sid) << 16) | low;
}

static constexpr CHONK_ESE_HD uint32_t ese_key_sort_id(uint64_t key) {
    return (uint32_t) (key >> 16);
}

static constexpr CHONK_ESE_HD int32_t ese_unpack_expert_id(uint64_t key) {
    const uint32_t sid = ese_key_sort_id(key);
    return (sid == CHONK_ESE_NEG_SORT_ID) ? -1 : (int32_t) sid;
}

static constexpr CHONK_ESE_HD uint8_t ese_unpack_tok(uint64_t key) {
    return (uint8_t) ((key >> 8) & 0xFFu);
}

static constexpr CHONK_ESE_HD uint8_t ese_unpack_slot(uint64_t key) {
    return (uint8_t) (key & 0xFFu);
}

// Exact bitonic sort compare-swap schedule shared between host reference and GPU kernel.
static inline CHONK_ESE_HD void ese_bitonic_sort_seq(uint64_t * keys, int P) {
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int tid = 0; tid < P; ++tid) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const uint64_t a = keys[tid];
                    const uint64_t b = keys[ixj];
                    const bool ascending = ((tid & k) == 0);
                    if ((ascending && a > b) || (!ascending && a < b)) {
                        keys[tid] = b;
                        keys[ixj] = a;
                    }
                }
            }
        }
    }
}

// Host/device deterministic reference executing the exact same algorithm as
// ese_ids_compact_smem: pack -> bitonic sort -> run heads -> chunk split (<=8) -> sentinel fill.
// Returns total_entries emitted (always <= n_pairs).
static inline CHONK_ESE_HD int ese_compact_reference(
        const int32_t *        ids,
        mm_ids_compact_entry * entries,
        const int              ncols_dst,
        const int              nchannels_dst,
        const int              ids_stride) {
    const int n_pairs = ncols_dst * nchannels_dst;
    if (n_pairs <= 0 || n_pairs > CHONK_ESE_MAX_PAIRS) {
        return 0;
    }

    const int P = ese_next_pow2(n_pairs);
    uint64_t keys[CHONK_ESE_MAX_PAIRS];
    for (int i = 0; i < P; ++i) {
        if (i < n_pairs) {
            const int tok  = i / nchannels_dst;
            const int slot = i - tok * nchannels_dst;
            const int32_t id = ids[slot + tok * ids_stride];
            keys[i] = ese_pack_key(id, (uint8_t) tok, (uint8_t) slot);
        } else {
            keys[i] = CHONK_ESE_PAD_KEY;
        }
    }

    ese_bitonic_sort_seq(keys, P);

    uint16_t head_pos[CHONK_ESE_MAX_PAIRS + 1];
    int n_runs = 0;
    for (int i = 0; i < n_pairs; ++i) {
        if (i == 0 || ese_key_sort_id(keys[i]) != ese_key_sort_id(keys[i - 1])) {
            head_pos[n_runs++] = (uint16_t) i;
        }
    }
    head_pos[n_runs] = (uint16_t) n_pairs;

    int total_entries = 0;
    for (int r = 0; r < n_runs; ++r) {
        const int start = (int) head_pos[r];
        const int end   = (int) head_pos[r + 1];
        const int len   = end - start;
        const int n_chunks = (len + (CHONK_ESE_CHUNK_SIZE - 1)) / CHONK_ESE_CHUNK_SIZE;
        const int32_t expert_id = ese_unpack_expert_id(keys[start]);

        for (int c = 0; c < n_chunks; ++c) {
            const int chunk_start = start + c * CHONK_ESE_CHUNK_SIZE;
            const int nt = (chunk_start + CHONK_ESE_CHUNK_SIZE <= end)
                ? CHONK_ESE_CHUNK_SIZE
                : (end - chunk_start);
            mm_ids_compact_entry e;
            e.expert_id = expert_id;
            e.n_tokens  = nt;
            for (int k = 0; k < CHONK_ESE_CHUNK_SIZE; ++k) {
                if (k < nt) {
                    const uint64_t key = keys[chunk_start + k];
                    e.token_idx[k] = ese_unpack_tok(key);
                    e.slot_idx[k]  = ese_unpack_slot(key);
                } else {
                    e.token_idx[k] = 0;
                    e.slot_idx[k]  = 0;
                }
            }
            entries[total_entries++] = e;
        }
    }

    for (int i = total_entries; i < n_pairs; ++i) {
        entries[i].expert_id = -1;
        entries[i].n_tokens  = 0;
        for (int k = 0; k < CHONK_ESE_CHUNK_SIZE; ++k) {
            entries[i].token_idx[k] = 0;
            entries[i].slot_idx[k]  = 0;
        }
    }

    return total_entries;
}

#if defined(GGML_API) || defined(GGML_COMMON_DECL_C) || defined(__CUDACC__)

// Quant types supported by mul_mat_vec_q_switch_type -> mul_mat_vec_q_moe_coalesced.
// Covers all Hy4.1-flash (IQ2_M recipe: IQ2_S, IQ3_XXS, Q4_K, Q5_K, Q6_K, Q8_0)
// and NemoChonk-95B (MXFP4, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0) expert quant types.
static inline bool ese_grouped_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}

// Single source of truth for mixed (routed_type, shared_type) quant pairs instantiated
// by mul_mat_vec_q, mul_mat_vec_q_moe, and mul_mat_vec_q_moe_coalesced.
static constexpr bool ese_shared_mixed_quant_pair_supported(ggml_type type_x, ggml_type type_shared) {
    if (type_shared == GGML_TYPE_Q8_0) {
        switch (type_x) {
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return true;
            default:
                return false;
        }
    }
    if (type_shared == GGML_TYPE_Q5_K) {
        return type_x == GGML_TYPE_IQ2_S || type_x == GGML_TYPE_IQ3_XXS;
    }
    return false;
}

// Same-type or supported mixed shared-expert quant pairs for ESE / MMVQ kernels.
static constexpr bool ese_grouped_shared_type_supported(ggml_type type_x, ggml_type type_shared) {
    return type_shared == type_x || ese_shared_mixed_quant_pair_supported(type_x, type_shared);
}

// Dispatch gate for ESE grouped MMVQ compaction:
// - Independent of ne02 (requires only ne02 >= 1, lifting the ne02 <= 96 / 256 walls).
// - Supports ncols_dst in [2..16] and n_pairs = ncols_dst * nchannels_dst <= 256.
// - Cleanly falls back on unsupported quant types, mixed shared types, or warp_size != 32.
static inline bool ese_grouped_can_dispatch(
        bool      has_ids,
        ggml_type type_x,
        ggml_type type_dst,
        bool      has_shared_up,
        ggml_type type_shared,
        int64_t   ncols_dst,
        int64_t   nchannels_dst,
        int64_t   ne02,
        int64_t   ne03,
        int64_t   ne13,
        int       warp_size) {
    if (!has_ids) {
        return false;
    }
    if (warp_size != 32) {
        return false;
    }
    if (ne02 < 1 || ne03 != 1 || ne13 != 1) {
        return false;
    }
    if (ncols_dst < 2 || ncols_dst > CHONK_ESE_MAX_TOKENS) {
        return false;
    }
    if (nchannels_dst < 1 || nchannels_dst > CHONK_ESE_MAX_PAIRS) {
        return false;
    }
    if (ncols_dst * nchannels_dst > CHONK_ESE_MAX_PAIRS) {
        return false;
    }
    if (!ese_grouped_type_supported(type_x)) {
        return false;
    }
    if (type_dst != GGML_TYPE_F32 && type_dst != GGML_TYPE_BF16) {
        return false;
    }
    if (has_shared_up && type_shared != type_x) {
        if (type_dst != GGML_TYPE_F32 || !ese_grouped_shared_type_supported(type_x, type_shared)) {
            return false;
        }
    }
    return true;
}

// Convenience wrapper for MUL_MAT_ID graph nodes (used by mm.cu, fusion.cu, mmvq.cu).
static inline bool ese_grouped_can_dispatch_mmid(
        const ggml_tensor * dst,
        int                 warp_size,
        const ggml_tensor * shared_up = nullptr) {
    if (dst == nullptr || dst->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src0 == nullptr || src1 == nullptr || ids == nullptr) {
        return false;
    }
    if (src1->ne[2] != dst->ne[2]) {
        return false;
    }
    return ese_grouped_can_dispatch(
        true,
        src0->type,
        dst->type,
        shared_up != nullptr,
        shared_up != nullptr ? shared_up->type : src0->type,
        dst->ne[2], dst->ne[1], src0->ne[2], src0->ne[3], src1->ne[3],
        warp_size);
}

#endif // defined(GGML_API) || defined(GGML_COMMON_DECL_C) || defined(__CUDACC__)

#if defined(__CUDACC__) && defined(CHONK_ESE_GROUPED_MMVQ_KERNELS)

// Block-wide exclusive prefix sum for 256 threads (8 warps of 32), zero atomics.
static __device__ __forceinline__ int ese_block_excl_scan_256(
        int val, int32_t * s_warp, int * out_total) {
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int inc = val;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int other = ggml_cuda_shfl_up(inc, (unsigned) d, 32);
        if (lane >= d) {
            inc += other;
        }
    }
    if (lane == 31) {
        s_warp[warp] = inc;
    }
    __syncthreads();

    if (warp == 0) {
        int wt = (lane < 8) ? s_warp[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int other = ggml_cuda_shfl_up(wt, (unsigned) d, 32);
            if (lane >= d) {
                wt += other;
            }
        }
        if (lane < 8) {
            s_warp[lane] = wt;
        }
    }
    __syncthreads();

    const int warp_base = (warp > 0) ? s_warp[warp - 1] : 0;
    *out_total = s_warp[7];
    return warp_base + inc - val;
}

// Single-block (256 threads), zero-atomic shared-memory compaction for any ne02 up to INT32_MAX.
// Emits mm_ids_compact_entry records in the exact layout consumed by mul_mat_vec_q_moe_coalesced:
// - Positive expert runs sorted ascending, split into chunks of <= 8 pairs.
// - Negative masked IDs (id < 0, e.g. LLAMA_MOE_CACHE_IN_GRAPH=1 two-pass) grouped into
//   zero-fill chunks with expert_id = -1, n_tokens in [1..8].
// - Trailing unused slots [total_entries .. n_pairs - 1] marked with expert_id = -1, n_tokens = 0.
__launch_bounds__(256, 1)
static __global__ void ese_ids_compact_smem(
        const int32_t * __restrict__        ids,
        mm_ids_compact_entry * __restrict__ entries,
        const int                           ncols_dst,
        const int                           nchannels_dst,
        const int                           ids_stride) {
    __shared__ uint64_t s_key[CHONK_ESE_MAX_PAIRS];
    __shared__ uint16_t s_head_pos[CHONK_ESE_MAX_PAIRS + 1];
    __shared__ int32_t  s_warp[8];

    const int tid     = (int) threadIdx.x;
    const int n_pairs = ncols_dst * nchannels_dst;
    if (n_pairs <= 0 || n_pairs > CHONK_ESE_MAX_PAIRS) {
        return;
    }

    const int P = ese_next_pow2(n_pairs);

    if (tid < n_pairs) {
        const int tok    = tid / nchannels_dst;
        const int slot   = tid - tok * nchannels_dst;
        const int32_t id = ids[slot + tok * ids_stride];
        s_key[tid] = ese_pack_key(id, (uint8_t) tok, (uint8_t) slot);
    } else if (tid < P) {
        s_key[tid] = CHONK_ESE_PAD_KEY;
    }
    __syncthreads();

    // In-smem bitonic sort over [0, P), P <= 256, zero global atomics.
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < P) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const uint64_t a = s_key[tid];
                    const uint64_t b = s_key[ixj];
                    const bool ascending = ((tid & k) == 0);
                    if ((ascending && a > b) || (!ascending && a < b)) {
                        s_key[tid] = b;
                        s_key[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Identify run boundaries across [0, n_pairs).
    int is_head = 0;
    if (tid < n_pairs) {
        is_head = (tid == 0 || ese_key_sort_id(s_key[tid]) != ese_key_sort_id(s_key[tid - 1])) ? 1 : 0;
    }

    int n_runs = 0;
    const int run_idx = ese_block_excl_scan_256(is_head, s_warp, &n_runs);

    if (is_head) {
        s_head_pos[run_idx] = (uint16_t) tid;
    }
    if (tid == 0) {
        s_head_pos[n_runs] = (uint16_t) n_pairs;
    }
    __syncthreads();

    // Each thread tid < n_runs owns one contiguous run [start, end).
    int start    = 0;
    int end      = 0;
    int n_chunks = 0;
    if (tid < n_runs) {
        start    = (int) s_head_pos[tid];
        end      = (int) s_head_pos[tid + 1];
        n_chunks = (end - start + (CHONK_ESE_CHUNK_SIZE - 1)) >> 3;
    }

    int total_entries = 0;
    const int out_base = ese_block_excl_scan_256(n_chunks, s_warp, &total_entries);

    // Emit up to ceil(len / 8) entries per run in parallel across all active experts.
    if (tid < n_runs) {
        const int32_t expert_id = ese_unpack_expert_id(s_key[start]);
        for (int c = 0; c < n_chunks; ++c) {
            const int chunk_start = start + (c << 3);
            const int nt = (chunk_start + CHONK_ESE_CHUNK_SIZE <= end)
                ? CHONK_ESE_CHUNK_SIZE
                : (end - chunk_start);
            mm_ids_compact_entry e;
            e.expert_id = expert_id;
            e.n_tokens  = nt;
#pragma unroll
            for (int k = 0; k < CHONK_ESE_CHUNK_SIZE; ++k) {
                if (k < nt) {
                    const uint64_t key = s_key[chunk_start + k];
                    e.token_idx[k] = ese_unpack_tok(key);
                    e.slot_idx[k]  = ese_unpack_slot(key);
                } else {
                    e.token_idx[k] = 0;
                    e.slot_idx[k]  = 0;
                }
            }
            entries[out_base + c] = e;
        }
    }

    // Mark unused tail entries [total_entries .. n_pairs - 1] inactive (n_tokens = 0).
    if (tid >= total_entries && tid < n_pairs) {
        entries[tid].expert_id = -1;
        entries[tid].n_tokens  = 0;
    }
}

#endif // defined(__CUDACC__) && defined(CHONK_ESE_GROUPED_MMVQ_KERNELS)

} // namespace chonk_ese

static inline bool chonk_ese_flag_grouped_mmvq() {
    return chonk_ese::ese_grouped_mmvq_enabled();
}
