// Standalone C++17 proof for -np 8/16/32 RS sizing, expert union, and MMID dispatch.
#include "../src/chonk-multiuser.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_fails = 0;

static void check(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

static void test_rs_slots() {
    // -np 8 with the historical W=2 clamp: 16 snapshot slots.
    check(chonk_rs_snapshot_slots(8, 2) == 16, "np8 W=2 snapshot slots");
    check(chonk_rs_rows(8, 2, false) == 24, "np8 W=2 rows");

    // Unclamped W=2 at -np 16/32 would double/quadruple the snapshot table.
    check(chonk_rs_snapshot_slots(16, 2) == 32, "np16 W=2 snapshot slots");
    check(chonk_rs_snapshot_slots(32, 2) == 64, "np32 W=2 snapshot slots");

    check(chonk_clamp_n_rs_seq(8, 7, false) == 2, "np8 clamps W to 2");
    check(chonk_clamp_n_rs_seq(16, 7, false) == 1, "np16 clamps W to 1");
    check(chonk_clamp_n_rs_seq(32, 7, false) == 1, "np32 clamps W to 1");
    check(chonk_clamp_n_rs_seq(16, 0, true) == 0, "plain serving keeps W=0");
    check(chonk_clamp_n_rs_seq(8, 2, true) == 1, "plain np8 clamps leftover W to 1");

    check(chonk_rs_snapshot_slots(16, 1) == 16, "np16 W=1 half of W=2");
    check(chonk_rs_snapshot_slots(32, 1) == 32, "np32 W=1 half of W=2");
    check(chonk_rs_rows(16, 1, false) == 32, "np16 W=1 rows");
    check(chonk_rs_rows(32, 1, false) == 64, "np32 W=1 rows");

    for (uint32_t np : { 8u, 16u, 32u }) {
        const uint32_t w = chonk_clamp_n_rs_seq(np, 7, false);
        for (uint32_t seq = 0; seq < np; ++seq) {
            for (uint32_t idx = 0; idx <= w; ++idx) {
                check(chonk_rs_index_ok(seq, idx, np, w, np), "RS index in range");
            }
            check(!chonk_rs_index_ok(seq, w + 1, np, w, np), "RS rollback past W rejected");
        }
        check(!chonk_rs_index_ok(np, 0, np, w, np), "RS seq == n_seq_max rejected");
    }
}

static void test_split_and_width() {
    check(!chonk_multiuser_sequential_split(true, 8), "unified KV is never sequential");
    check(!chonk_multiuser_sequential_split(true, 16), "unified np16 coalesces non-consecutive slots");
    check(!chonk_multiuser_sequential_split(true, 32), "unified np32 coalesces non-consecutive slots");
    check(chonk_multiuser_sequential_split(false, 4), "non-unified np4 keeps contiguous stream invariant");
    check(chonk_multiuser_sequential_split(false, 8), "non-unified np8 keeps contiguous stream invariant");
    check(chonk_multiuser_sequential_split(false, 16), "non-unified np16 keeps contiguous stream invariant");
    check(chonk_multiuser_sequential_split(false, 32), "non-unified np32 keeps contiguous stream invariant");
    check(chonk_multiuser_sequential_split(false, 1), "single slot stays sequential");

    check(chonk_multiuser_draft_cap(8, 7) == 3, "np8 draft cap keeps M<=32");
    check(chonk_multiuser_draft_cap(16, 7) == 1, "np16 draft cap keeps M<=32");
    check(chonk_multiuser_draft_cap(32, 7) == 0, "np32 draft cap keeps M<=32");
    check(chonk_multiuser_decode_width(8, 3) == 32, "np8 verify width");
    check(chonk_multiuser_decode_width(16, 1) == 32, "np16 verify width");
    check(chonk_multiuser_decode_width(32, 0) == 32, "np32 decode width");

    check(chonk_moe_borrow_width(32, 8, 512, 32) == 32, "borrow np8");
    check(chonk_moe_borrow_width(32, 16, 512, 32) == 32, "borrow np16");
    check(chonk_moe_borrow_width(31, 32, 512, 32) == 32, "borrow np32 even if host limit is 31");
    check(chonk_moe_borrow_width(32, 8, 16, 32) == 0, "borrow unused when ubatch already small");
}

static void test_expert_union() {
    // 16 slots x 4 used experts, with heavy overlap: one H2D union, not 16 copies.
    const int32_t n_expert = 32;
    std::vector<int32_t> ids;
    for (int slot = 0; slot < 16; ++slot) {
        ids.push_back(slot % 5);
        ids.push_back((slot + 1) % 5);
        ids.push_back((slot + 2) % 5);
        ids.push_back(7);
    }
    int32_t out[32];
    const size_t n = chonk_expert_union(ids.data(), ids.size(), n_expert, out, 32);
    check(n == 6, "union collapses repeated experts across slots"); // 0,1,2,3,4,7
    check(ids.size() == 64, "raw selections stay 16*4");
    check(n < ids.size(), "union is strictly smaller than the per-slot sum");

    // 32 slots, disjoint pairs, still one unique list.
    ids.clear();
    for (int slot = 0; slot < 32; ++slot) {
        ids.push_back(slot % 8);
        ids.push_back(8 + (slot % 8));
    }
    const size_t n32 = chonk_expert_union(ids.data(), ids.size(), n_expert, out, 32);
    check(n32 == 16, "np32 union is the unique expert set");
}

static void test_dispatch() {
    check(chonk_mmid_dispatch(8, 860, false) == CHONK_MMID_MMQ_FEW, "M=8 mmq-few sm_86");
    check(chonk_mmid_dispatch(16, 890, false) == CHONK_MMID_MMQ_FEW, "M=16 mmq-few sm_89");
    check(chonk_mmid_dispatch(32, 900, false) == CHONK_MMID_MMQ, "M=32 mmq sm_90 (few max 24)");
    check(chonk_mmid_dispatch(8, 1200, true) == CHONK_MMID_MMQ_FEW, "M=8 stays mmq-few on sm_120a");
    check(chonk_mmid_dispatch(16, 1200, true) == CHONK_MMID_M131, "M=16 m131 sm_120a");
    check(chonk_mmid_dispatch(32, 1200, true) == CHONK_MMID_M131, "M=32 m131 sm_120a");
    check(chonk_moe_in_graph_ok(8, 32, 256, 8, 128), "M=8 in-graph");
    check(chonk_moe_in_graph_ok(16, 32, 256, 8, 128), "M=16 in-graph");
    check(chonk_moe_in_graph_ok(32, 32, 256, 8, 128), "M=32 in-graph");
    check(!chonk_moe_in_graph_ok(32, 8, 256, 8, 128), "cap 8 rejects M=32");
}

int main() {
    test_rs_slots();
    test_split_and_width();
    test_expert_union();
    test_dispatch();
    if (g_fails) {
        std::fprintf(stderr, "%d checks failed\n", g_fails);
        return 1;
    }
    std::printf("test-chonk-multiuser: all checks passed\n");
    return 0;
}
