// CPU unit tests for ESE zero-atomic shared-memory expert-grouped MMVQ compaction.
// Verifies bitonic-sort grouping, >8 expert chunk splitting, negative-ID zero-fill
// chunks (LLAMA_MOE_CACHE_IN_GRAPH=1 two-pass), exact (slot, token) bijection,
// high-expert-count / pooled-slot-bank ne02 independence (Hy4.1-flash 6713,
// NemoChonk-95B 2462, 512E, INT32_MAX), and quant/dispatch gating.

#include "ggml.h"
#include "ggml-cuda/chonk/ese-grouped-mmvq.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

static int g_checks = 0;

static void fail_msg(const char * name, const std::string & msg) {
    std::fprintf(stderr, "FAIL [%s]: %s\n", name, msg.c_str());
    std::exit(1);
}

#define CHECK_TRUE(name, cond, msg) \
    do { \
        ++g_checks; \
        if (!(cond)) { \
            fail_msg((name), (msg)); \
        } \
    } while (0)

// Independent std::map oracle (does not use bitonic sort or bit-packing).
static std::vector<mm_ids_compact_entry> oracle_compact(
        const int32_t * ids,
        int             ncols_dst,
        int             nchannels_dst,
        int             ids_stride) {
    const int n_pairs = ncols_dst * nchannels_dst;
    std::map<int32_t, std::vector<std::pair<uint8_t, uint8_t>>> pos_groups;
    std::vector<std::pair<uint8_t, uint8_t>> neg_group;

    for (int tok = 0; tok < ncols_dst; ++tok) {
        for (int slot = 0; slot < nchannels_dst; ++slot) {
            const int32_t id = ids[slot + tok * ids_stride];
            if (id < 0) {
                neg_group.emplace_back((uint8_t) tok, (uint8_t) slot);
            } else {
                pos_groups[id].emplace_back((uint8_t) tok, (uint8_t) slot);
            }
        }
    }

    std::vector<mm_ids_compact_entry> out;
    auto emit_group = [&](int32_t eid, const std::vector<std::pair<uint8_t, uint8_t>> & vec) {
        for (size_t off = 0; off < vec.size(); off += 8) {
            const int nt = (int) std::min<size_t>(8, vec.size() - off);
            mm_ids_compact_entry e{};
            e.expert_id = eid;
            e.n_tokens  = nt;
            for (int k = 0; k < nt; ++k) {
                e.token_idx[k] = vec[off + k].first;
                e.slot_idx[k]  = vec[off + k].second;
            }
            out.push_back(e);
        }
    };

    for (const auto & kv : pos_groups) {
        emit_group(kv.first, kv.second);
    }
    if (!neg_group.empty()) {
        emit_group(-1, neg_group);
    }

    while ((int) out.size() < n_pairs) {
        mm_ids_compact_entry sentinel{};
        sentinel.expert_id = -1;
        sentinel.n_tokens  = 0;
        out.push_back(sentinel);
    }
    return out;
}

static void verify_case(
        const char *                 name,
        const std::vector<int32_t> & ids_buf,
        int                          ncols_dst,
        int                          nchannels_dst,
        int                          ids_stride) {
    const int n_pairs = ncols_dst * nchannels_dst;
    CHECK_TRUE(name, n_pairs > 0 && n_pairs <= chonk_ese::CHONK_ESE_MAX_PAIRS, "invalid n_pairs");
    CHECK_TRUE(name, ids_stride >= nchannels_dst, "ids_stride < nchannels_dst");
    CHECK_TRUE(name, (int) ids_buf.size() >= (ncols_dst - 1) * ids_stride + nchannels_dst, "ids_buf too small");

    std::vector<mm_ids_compact_entry> entries(n_pairs);
    // Poison buffer first to prove every byte of active and sentinel entries is written.
    for (int i = 0; i < n_pairs; ++i) {
        entries[i].expert_id = 0x12345678;
        entries[i].n_tokens  = 99;
        for (int k = 0; k < 8; ++k) {
            entries[i].token_idx[k] = 0xAA;
            entries[i].slot_idx[k]  = 0x55;
        }
    }

    const int total_entries = chonk_ese::ese_compact_reference(
        ids_buf.data(), entries.data(), ncols_dst, nchannels_dst, ids_stride);

    CHECK_TRUE(name, total_entries >= 1 && total_entries <= n_pairs,
        "total_entries out of [1, n_pairs]: " + std::to_string(total_entries));

    // 1. Exact bijection + chunk invariants across active entries.
    std::vector<int> seen(n_pairs, 0);
    bool in_neg_section = false;
    int32_t prev_pos_id = -1;

    for (int i = 0; i < total_entries; ++i) {
        const mm_ids_compact_entry & e = entries[i];
        CHECK_TRUE(name, e.n_tokens >= 1 && e.n_tokens <= 8,
            "entry n_tokens out of [1, 8] at idx " + std::to_string(i));

        if (e.expert_id < 0) {
            CHECK_TRUE(name, e.expert_id == -1, "negative entry must canonicalize expert_id to -1");
            in_neg_section = true;
        } else {
            CHECK_TRUE(name, !in_neg_section, "positive entry appeared after negative-ID section");
            CHECK_TRUE(name, e.expert_id >= prev_pos_id, "positive entries not sorted ascending");
            prev_pos_id = e.expert_id;
        }

        for (int k = 0; k < e.n_tokens; ++k) {
            const int tok  = (int) e.token_idx[k];
            const int slot = (int) e.slot_idx[k];
            CHECK_TRUE(name, tok >= 0 && tok < ncols_dst, "token_idx out of range");
            CHECK_TRUE(name, slot >= 0 && slot < nchannels_dst, "slot_idx out of range");

            const int pair_idx = tok * nchannels_dst + slot;
            seen[pair_idx] += 1;

            const int32_t orig_id = ids_buf[slot + tok * ids_stride];
            if (e.expert_id < 0) {
                CHECK_TRUE(name, orig_id < 0, "negative entry mapped a non-negative original expert_id");
            } else {
                CHECK_TRUE(name, orig_id == e.expert_id, "positive entry expert_id mismatch");
            }
        }
        for (int k = e.n_tokens; k < 8; ++k) {
            CHECK_TRUE(name, e.token_idx[k] == 0 && e.slot_idx[k] == 0, "unused chunk tail not zeroed");
        }
    }

    for (int p = 0; p < n_pairs; ++p) {
        CHECK_TRUE(name, seen[p] == 1,
            "bijection violated at pair " + std::to_string(p) + " seen=" + std::to_string(seen[p]));
    }

    // 2. Trailing sentinel entries must be inactive (expert_id = -1, n_tokens = 0).
    for (int i = total_entries; i < n_pairs; ++i) {
        CHECK_TRUE(name, entries[i].expert_id == -1 && entries[i].n_tokens == 0,
            "trailing sentinel not properly zeroed at idx " + std::to_string(i));
    }

    // 3. Exact entry-for-entry match against independent std::map oracle.
    const std::vector<mm_ids_compact_entry> expected =
        oracle_compact(ids_buf.data(), ncols_dst, nchannels_dst, ids_stride);
    CHECK_TRUE(name, expected.size() == entries.size(), "oracle size mismatch");
    for (int i = 0; i < n_pairs; ++i) {
        CHECK_TRUE(name, entries[i].expert_id == expected[i].expert_id, "oracle expert_id mismatch");
        CHECK_TRUE(name, entries[i].n_tokens == expected[i].n_tokens, "oracle n_tokens mismatch");
        for (int k = 0; k < 8; ++k) {
            CHECK_TRUE(name, entries[i].token_idx[k] == expected[i].token_idx[k], "oracle token_idx mismatch");
            CHECK_TRUE(name, entries[i].slot_idx[k] == expected[i].slot_idx[k], "oracle slot_idx mismatch");
        }
    }
}

static uint64_t xorshift64(uint64_t & state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

static void test_hy41_flash_vram_bank() {
    // Hy4.1-flash: 512E top-16, pooled VRAM bank ne02 = 6713 slots, W=8 DFly2.1 verify -> n_pairs = 128.
    const int ne02       = 6713;
    const int k          = 16;
    const int T          = 8;
    const int ids_stride = 24; // non-contiguous stride > k
    std::vector<int32_t> ids(T * ids_stride, -999);

    // Hot pool of 20 VRAM slots across [0..6712] plus masked -1 pass-1/pass-2 rows.
    const int32_t hot_slots[20] = {
        0, 17, 128, 511, 1024, 2048, 3333, 4095, 5120, 6001,
        6100, 6200, 6300, 6400, 6500, 6600, 6650, 6700, 6711, ne02 - 1
    };
    uint64_t rng = 0x487934315F666C61ull;
    for (int tok = 0; tok < T; ++tok) {
        for (int slot = 0; slot < k; ++slot) {
            const uint64_t r = xorshift64(rng);
            if ((r % 5) == 0) {
                ids[slot + tok * ids_stride] = -1; // masked pass-1/pass-2 miss
            } else if ((r % 3) != 0) {
                ids[slot + tok * ids_stride] = hot_slots[r % 20];
            } else {
                ids[slot + tok * ids_stride] = (int32_t) (r % (uint64_t) ne02);
            }
        }
    }
    verify_case("hy41_flash_ne02_6713_k16_T8", ids, T, k, ids_stride);

    // Also test W=16, k=16, n_pairs=256 on ne02=6713 with >8 hits per hot slot.
    const int T16 = 16;
    std::vector<int32_t> ids16(T16 * k, 0);
    for (int tok = 0; tok < T16; ++tok) {
        for (int slot = 0; slot < k; ++slot) {
            if (slot == 0) {
                ids16[slot + tok * k] = 6712; // 16 hits -> 8 + 8
            } else if (slot == 1 && tok < 11) {
                ids16[slot + tok * k] = 4200; // 11 hits -> 8 + 3
            } else if (slot == 2) {
                ids16[slot + tok * k] = -1;   // 16 negative hits -> 8 + 8
            } else {
                ids16[slot + tok * k] = (int32_t) (xorshift64(rng) % (uint64_t) ne02);
            }
        }
    }
    verify_case("hy41_flash_ne02_6713_k16_T16_gt8_split", ids16, T16, k, k);
}

static void test_nemochonk_95b_vram_bank() {
    // NemoChonk-95B: 512E top-8 / top-10, VRAM bank ne02 = 2462 slots, W=3..8.
    const int ne02 = 2462;
    uint64_t rng = 0x4E656D6F393542ull;
    const int ks[2] = { 8, 10 };
    for (int ki = 0; ki < 2; ++ki) {
        const int k = ks[ki];
        for (int T = 2; T <= 8; ++T) {
            const int stride = k + (T & 3);
            std::vector<int32_t> ids(T * stride, -777);
            for (int tok = 0; tok < T; ++tok) {
                for (int slot = 0; slot < k; ++slot) {
                    const uint64_t r = xorshift64(rng);
                    if ((r & 7u) == 0) {
                        ids[slot + tok * stride] = -1;
                    } else if ((r & 3u) != 0) {
                        ids[slot + tok * stride] = (int32_t) (2400 + (r % 62));
                    } else {
                        ids[slot + tok * stride] = (int32_t) (r % (uint64_t) ne02);
                    }
                }
            }
            verify_case("nemochonk_ne02_2462", ids, T, k, stride);
        }
    }
}

static void test_512e_t16_k16_chunk_splits() {
    // ne02 = 512, T = 16, k = 16, n_pairs = 256 with exact chunk boundary counts:
    // 1, 7, 8, 9, 15, 16, 17, 25 hits plus negative-ID run of 19 hits.
    const int T = 16;
    const int k = 16;
    std::vector<int32_t> ids(T * k, 0);

    int pos = 0;
    auto push_n = [&](int32_t id, int count) {
        for (int i = 0; i < count && pos < T * k; ++i) {
            ids[pos++] = id;
        }
    };
    push_n(511, 25); // 8 + 8 + 8 + 1
    push_n(0,   17); // 8 + 8 + 1
    push_n(42,  16); // 8 + 8
    push_n(7,   15); // 8 + 7
    push_n(128, 9);  // 8 + 1
    push_n(255, 8);  // 8
    push_n(300, 7);  // 7
    push_n(500, 1);  // 1
    push_n(-1,  19); // 8 + 8 + 3
    int32_t next_id = 100;
    while (pos < T * k) {
        ids[pos++] = next_id++ % 512;
    }

    // Shuffle deterministically so bitonic sort actually has to reorder everything.
    uint64_t rng = 0x512E1616ull;
    for (int i = T * k - 1; i > 0; --i) {
        const int j = (int) (xorshift64(rng) % (uint64_t) (i + 1));
        std::swap(ids[i], ids[j]);
    }
    verify_case("512e_T16_k16_chunk_splits", ids, T, k, k);
}

static void test_edge_cases() {
    // 1. All -1 rows across power-of-2 and non-power-of-2 n_pairs up to 256.
    const int neg_shapes[][2] = {
        { 2, 1 }, { 2, 4 }, { 3, 3 }, { 4, 4 }, { 7, 10 }, { 8, 16 }, { 15, 17 }, { 16, 16 }
    };
    for (const auto & sh : neg_shapes) {
        const int T = sh[0];
        const int k = sh[1];
        std::vector<int32_t> ids(T * k, -1);
        verify_case("all_neg_rows", ids, T, k, k);
    }

    // 2. All-unique positive IDs (worst case n_runs == n_pairs, including n_pairs == 256).
    const int uniq_shapes[][2] = {
        { 2, 1 }, { 3, 5 }, { 5, 6 }, { 8, 8 }, { 8, 16 }, { 12, 16 }, { 16, 16 }
    };
    for (const auto & sh : uniq_shapes) {
        const int T = sh[0];
        const int k = sh[1];
        const int n_pairs = T * k;
        std::vector<int32_t> ids(n_pairs);
        for (int i = 0; i < n_pairs; ++i) {
            ids[i] = 6712 - i * 17; // descending order to force full bitonic reversal
        }
        verify_case("all_unique_descending", ids, T, k, k);
    }

    // 3. All-same single expert across n_pairs = 256 (32 full chunks of 8).
    {
        std::vector<int32_t> ids(256, 6712);
        verify_case("all_same_256", ids, 16, 16, 16);
    }

    // 4. Extreme int32 boundaries: 0, INT32_MAX, -1, -42, INT32_MIN.
    {
        std::vector<int32_t> ids = {
            INT32_MAX, -1, 0, INT32_MIN, INT32_MAX, -42, 0, 1,
            -1, INT32_MAX, 2147483646, 0, -2, INT32_MIN, INT32_MAX, 6713,
            0, -1, INT32_MAX, 1, -100, 6713, INT32_MAX, 0
        };
        verify_case("extreme_int32_boundaries", ids, 3, 8, 8);
    }

    // 5. All-positive + single -1 and all-negative + single positive.
    {
        std::vector<int32_t> ids(128, 3000);
        ids[73] = -1;
        verify_case("single_neg_in_128", ids, 8, 16, 16);

        std::vector<int32_t> ids2(128, -1);
        ids2[0] = 6712;
        verify_case("single_pos_in_128", ids2, 8, 16, 16);
    }
}

static void test_randomized_fuzz() {
    uint64_t rng = 0xE5E0C0DECAFEBABEull;
    for (int iter = 0; iter < 500; ++iter) {
        const int T = 2 + (int) (xorshift64(rng) % 15); // [2..16]
        const int max_k = chonk_ese::CHONK_ESE_MAX_PAIRS / T;
        const int k = 1 + (int) (xorshift64(rng) % (uint64_t) max_k);
        const int stride = k + (int) (xorshift64(rng) % 5);
        const int mode = (int) (xorshift64(rng) % 4);
        const int domain = (mode == 0) ? 4 : (mode == 1) ? 32 : (mode == 2) ? 2462 : 6713;

        std::vector<int32_t> ids(T * stride, -555);
        for (int tok = 0; tok < T; ++tok) {
            for (int slot = 0; slot < k; ++slot) {
                const uint64_t r = xorshift64(rng);
                if ((r % 7) == 0) {
                    ids[slot + tok * stride] = -1;
                } else {
                    ids[slot + tok * stride] = (int32_t) (r % (uint64_t) domain);
                }
            }
        }
        verify_case("randomized_fuzz", ids, T, k, stride);
    }
}

static void test_quant_and_dispatch_gates() {
    // Quant types used by Hy4.1-flash (IQ2_M recipe) and NemoChonk-95B.
    const ggml_type supported[] = {
        GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
        GGML_TYPE_MXFP4, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_XS,
        GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ1_S,
        GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
        GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
        GGML_TYPE_Q1_0, GGML_TYPE_Q2_0, GGML_TYPE_NVFP4
    };
    for (ggml_type t : supported) {
        CHECK_TRUE("quant_supported", chonk_ese::ese_grouped_type_supported(t),
            std::string("expected supported quant type ") + std::to_string((int) t));
    }

    const ggml_type unsupported[] = {
        GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
        GGML_TYPE_F8_E4M3, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0, GGML_TYPE_PTQ1_0
    };
    for (ggml_type t : unsupported) {
        CHECK_TRUE("quant_unsupported", !chonk_ese::ese_grouped_type_supported(t),
            std::string("expected unsupported quant type ") + std::to_string((int) t));
    }

    // Dispatch gate accepts high ne02 (6713, 2462, 512) and T in [2..16], n_pairs <= 256.
    CHECK_TRUE("dispatch_hy41",
        chonk_ese::ese_grouped_can_dispatch(true, GGML_TYPE_IQ2_S, GGML_TYPE_F32, false, GGML_TYPE_IQ2_S, 8, 16, 6713, 1, 1, 32),
        "Hy4.1-flash W=8 k=16 ne02=6713 must be eligible");
    CHECK_TRUE("dispatch_hy41_w16",
        chonk_ese::ese_grouped_can_dispatch(true, GGML_TYPE_IQ3_XXS, GGML_TYPE_BF16, false, GGML_TYPE_IQ3_XXS, 16, 16, 6713, 1, 1, 32),
        "Hy4.1-flash W=16 k=16 ne02=6713 must be eligible");
    CHECK_TRUE("dispatch_nemochonk",
        chonk_ese::ese_grouped_can_dispatch(true, GGML_TYPE_MXFP4, GGML_TYPE_F32, false, GGML_TYPE_MXFP4, 8, 8, 2462, 1, 1, 32),
        "NemoChonk-95B W=8 k=8 ne02=2462 must be eligible");
    CHECK_TRUE("dispatch_mixed_shared_ok",
        chonk_ese::ese_grouped_can_dispatch(true, GGML_TYPE_IQ2_S, GGML_TYPE_F32, true, GGML_TYPE_Q8_0, 8, 16, 6713, 1, 1, 32),
        "IQ2_S with Q8_0 shared_up F32 dst must be eligible");

    // Clean fallbacks on ineligible inputs.
    CHECK_TRUE("reject_no_ids",
        !chonk_ese::ese_grouped_can_dispatch(false, GGML_TYPE_MXFP4, GGML_TYPE_F32, false, GGML_TYPE_MXFP4, 8, 8, 2462, 1, 1, 32),
        "ids == nullptr must be rejected");
    CHECK_TRUE("reject_t1",
        !chonk_ese::ese_grouped_can_dispatch(true, GGML_TYPE_MXFP4, GGML_TYPE_F32, false, GGML_TYPE_MXFP4, 1, 8, 2462, 1, 1, 32),
        "T=1 must be rejected");
    CHECK_TRUE("reject_t17",
        !chonk_ese::ese_grouped_can_dispatch(true, GGML_TYPE_MXFP4, GGML_TYPE_F32, false, GGML_TYPE_MXFP4, 17, 8, 2462, 1, 1, 32),
        "T=17 must be rejected");
    CHECK_TRUE("reject_pairs_gt_256",
        !chonk_ese::ese_grouped_can_dispatch(true, GGML_TYPE_MXFP4, GGML_TYPE_F32, false, GGML_TYPE_MXFP4, 16, 17, 2462, 1, 1, 32),
        "n_pairs=272 > 256 must be rejected");
    CHECK_TRUE("reject_warp64",
        !chonk_ese::ese_grouped_can_dispatch(true, GGML_TYPE_MXFP4, GGML_TYPE_F32, false, GGML_TYPE_MXFP4, 8, 8, 2462, 1, 1, 64),
        "warp_size=64 must be rejected");
    CHECK_TRUE("reject_unsupported_quant",
        !chonk_ese::ese_grouped_can_dispatch(true, GGML_TYPE_F16, GGML_TYPE_F32, false, GGML_TYPE_F16, 8, 8, 2462, 1, 1, 32),
        "F16 must be rejected");
    CHECK_TRUE("reject_unsupported_mixed_shared",
        !chonk_ese::ese_grouped_can_dispatch(true, GGML_TYPE_MXFP4, GGML_TYPE_F32, true, GGML_TYPE_Q8_0, 8, 8, 2462, 1, 1, 32),
        "MXFP4 + Q8_0 mixed shared_up must cleanly fall back");
    CHECK_TRUE("reject_mixed_shared_bf16",
        !chonk_ese::ese_grouped_can_dispatch(true, GGML_TYPE_IQ2_S, GGML_TYPE_BF16, true, GGML_TYPE_Q8_0, 8, 16, 6713, 1, 1, 32),
        "mixed shared_up with BF16 dst must cleanly fall back");

    // Env parser default-OFF semantics.
    CHECK_TRUE("env_null",  !chonk_ese::ese_grouped_parse_env(nullptr), "nullptr env must be OFF");
    CHECK_TRUE("env_empty", !chonk_ese::ese_grouped_parse_env(""),      "empty env must be OFF");
    CHECK_TRUE("env_zero",  !chonk_ese::ese_grouped_parse_env("0"),     "0 env must be OFF");
    CHECK_TRUE("env_one",    chonk_ese::ese_grouped_parse_env("1"),     "1 env must be ON");
    if (std::getenv("CHONK_ESE_GROUPED_MMVQ") == nullptr) {
        CHECK_TRUE("flag_default_off", !chonk_ese_flag_grouped_mmvq(), "chonk_ese_flag_grouped_mmvq default OFF");
    }

    // Unified constexpr mixed shared-expert quant-pair table.
    static_assert(chonk_ese::ese_shared_mixed_quant_pair_supported(GGML_TYPE_IQ2_S,   GGML_TYPE_Q8_0), "IQ2_S+Q8_0");
    static_assert(chonk_ese::ese_shared_mixed_quant_pair_supported(GGML_TYPE_IQ3_XXS, GGML_TYPE_Q5_K), "IQ3_XXS+Q5_K");
    static_assert(!chonk_ese::ese_shared_mixed_quant_pair_supported(GGML_TYPE_Q8_0,   GGML_TYPE_Q8_0), "same-type is not mixed");
    static_assert(!chonk_ese::ese_shared_mixed_quant_pair_supported(GGML_TYPE_MXFP4,  GGML_TYPE_Q8_0), "MXFP4+Q8_0 unsupported");
    static_assert(chonk_ese::ese_grouped_shared_type_supported(GGML_TYPE_MXFP4,       GGML_TYPE_MXFP4), "MXFP4+MXFP4 same-type");

    // Node-level MUL_MAT_ID helper covers T=9..16 dispatch gate cleanly.
    ggml_tensor t_src0{}, t_src1{}, t_ids{}, t_dst{}, t_shared{};
    t_src0.type = GGML_TYPE_IQ2_S;
    t_src0.ne[2] = 6713;
    t_src0.ne[3] = 1;
    t_src1.type = GGML_TYPE_F32;
    t_src1.ne[2] = 12;
    t_src1.ne[3] = 1;
    t_ids.type = GGML_TYPE_I32;
    t_dst.op = GGML_OP_MUL_MAT_ID;
    t_dst.type = GGML_TYPE_F32;
    t_dst.ne[1] = 16;
    t_dst.ne[2] = 12;
    t_dst.src[0] = &t_src0;
    t_dst.src[1] = &t_src1;
    t_dst.src[2] = &t_ids;
    t_shared.type = GGML_TYPE_Q8_0;
    CHECK_TRUE("mmid_t12_ok", chonk_ese::ese_grouped_can_dispatch_mmid(&t_dst, 32), "T=12 k=16 ne02=6713 eligible");
    CHECK_TRUE("mmid_t12_shared_ok", chonk_ese::ese_grouped_can_dispatch_mmid(&t_dst, 32, &t_shared), "T=12 mixed shared Q8_0 eligible");
    t_src1.ne[2] = 16;
    t_dst.ne[2]  = 16;
    CHECK_TRUE("mmid_t16_ok", chonk_ese::ese_grouped_can_dispatch_mmid(&t_dst, 32), "T=16 k=16 n_pairs=256 eligible");
    t_src1.ne[2] = 17;
    t_dst.ne[2]  = 17;
    CHECK_TRUE("mmid_t17_reject", !chonk_ese::ese_grouped_can_dispatch_mmid(&t_dst, 32), "T=17 rejected");
    t_src1.ne[2] = 12;
    t_dst.ne[2]  = 11;
    CHECK_TRUE("mmid_ne12_mismatch", !chonk_ese::ese_grouped_can_dispatch_mmid(&t_dst, 32), "ne12 != ne2 rejected");
    t_dst.op = GGML_OP_MUL_MAT;
    t_dst.ne[2] = 12;
    CHECK_TRUE("mmid_non_id_reject", !chonk_ese::ese_grouped_can_dispatch_mmid(&t_dst, 32), "non-MUL_MAT_ID rejected");
}

int main() {
    test_hy41_flash_vram_bank();
    test_nemochonk_95b_vram_bank();
    test_512e_t16_k16_chunk_splits();
    test_edge_cases();
    test_randomized_fuzz();
    test_quant_and_dispatch_gates();
    std::printf("PASS test-chonk-ese-compact (%d checks)\n", g_checks);
    return 0;
}
