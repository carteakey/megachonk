// CPU-only unit test for U3 SP-MoE layer l -> l+1 speculative expert prefetch:
// - Co-activation / transition predictor (top-K, deterministic tie-break, bounds)
// - Draft-step token-conditioned miss predictor (full key + >=32 sample backoff)
// - Strict event-sync staging state machine (FREE -> QUEUED -> ISSUED -> READY -> USED -> FREE + TOMBSTONED)
// - Half-transfer protection (ISSUED never published before event completion)
// - Partial acceptance / rollback invalidation deeper than kept_depth
// - Automatic throttling when PCIe misprediction waste > 5% and on 2 consecutive no-gain rounds
// - Kill-switch on stale key / ID mismatch and 7-tuple device-table lookup semantics

#include "chonk-spmoe-prefetch.h"

#include <cassert>
#include <cstdio>
#include <cstring>

static const char * simulate_staged_resolve(
        const chonk_spmoe_dev_table * tbl,
        const char * host, int64_t row_size,
        uint32_t generation, int32_t device, int32_t group,
        int32_t phys_il, int32_t bank, int32_t type, int32_t expert_id) {
    const char * resolved = host + (int64_t) expert_id * row_size;
    if (!tbl) {
        return resolved;
    }
    for (int j = 0; j < tbl->n_entries && j < CHONK_SPMOE_MAX_SLOTS * 2; ++j) {
        const chonk_spmoe_dev_entry & e = tbl->entries[j];
        if (e.ready == 1 && e.expert_id == expert_id && e.phys_il == phys_il &&
                e.bank == bank && e.group == group && e.device == device &&
                e.type == type && e.generation == generation && e.dev_ptr != nullptr) {
            return e.dev_ptr;
        }
    }
    return resolved;
}

static void test_transition_and_draft_predictor() {
    chonk_spmoe_predictor pred;
    pred.init(/*layers=*/28, /*experts=*/512);

    // Train l=3 -> l=4 co-activations: expert 10 co-activates strongly with 42, 7, 99, 13.
    const int32_t prev_exps[2] = { 10, 20 };
    const int32_t next_a[4]    = { 42, 7, 99, 13 };
    const int32_t next_b[2]    = { 42, 7 };
    for (int i = 0; i < 6; ++i) {
        pred.observe_transition(3, prev_exps, 2, next_a, 4);
    }
    for (int i = 0; i < 4; ++i) {
        pred.observe_transition(3, prev_exps, 1, next_b, 2);
    }

    int32_t out[4] = {};
    const int32_t n = pred.predict_next_layer(3, prev_exps, 1, out, 4);
    assert(n == 4);
    // 42 and 7 have count 10 (tie broken by ascending expert ID -> 7 before 42),
    // 99 and 13 have count 6 (13 before 99).
    assert(out[0] == 7);
    assert(out[1] == 42);
    assert(out[2] == 13);
    assert(out[3] == 99);

    // Out-of-bounds layer returns 0 cleanly.
    assert(pred.predict_next_layer(27, prev_exps, 1, out, 4) == 0);
    assert(pred.predict_next_layer(-1, prev_exps, 1, out, 4) == 0);

    // Draft-step predictor: full key (depth, prev_tok, prop_tok, layer) + backoff (>=32 examples).
    for (int i = 0; i < 5; ++i) {
        pred.observe_draft_miss(/*depth=*/1, /*prev=*/100, /*prop=*/200, /*il=*/5, /*eid=*/77, true);
        pred.observe_draft_miss(/*depth=*/1, /*prev=*/100, /*prop=*/200, /*il=*/6, /*eid=*/88, i < 4);
    }
    // Train backoff key for layer 9 with 32 examples under different prev_toks.
    for (int i = 0; i < 32; ++i) {
        pred.observe_draft_miss(/*depth=*/1, /*prev=*/500 + i, /*prop=*/200, /*il=*/9, /*eid=*/33, true);
    }
    std::pair<int32_t, int32_t> draft_out[4] = {};
    const int32_t nd = pred.predict_for_draft(1, 100, 200, 4, draft_out);
    assert(nd == 3);
    // Layer 9 backoff p = 33/34 = 0.9706 > Layer 5 p = 6/7 = 0.8571 > Layer 6 p = 5/7 = 0.7143.
    assert(draft_out[0].first == 9 && draft_out[0].second == 33);
    assert(draft_out[1].first == 5 && draft_out[1].second == 77);
    assert(draft_out[2].first == 6 && draft_out[2].second == 88);
}

static void test_event_sync_state_machine_and_table_match() {
    chonk_spmoe_staging_sm sm;
    const char * fake_up_buf[CHONK_SPMOE_MAX_SLOTS] = {};
    const char * fake_dn_buf[CHONK_SPMOE_MAX_SLOTS] = {};
    char backing_up[CHONK_SPMOE_MAX_SLOTS][16] = {};
    char backing_dn[CHONK_SPMOE_MAX_SLOTS][16] = {};
    char host_base[128 * 64] = {};
    for (int i = 0; i < CHONK_SPMOE_MAX_SLOTS; ++i) {
        fake_up_buf[i] = backing_up[i];
        fake_dn_buf[i] = backing_dn[i];
    }

    assert(sm.open_epoch(/*seq_id=*/0));
    auto make_key = [](int32_t il, int32_t bank, int32_t eid) {
        return chonk_spmoe_stage_key{ /*gen=*/1u, /*dev=*/0, /*grp=*/0, il, bank, /*type=*/39, eid };
    };

    // Enqueue 3 pairs at depth 1:
    // - slot0: ISSUED and event completed -> READY (MUST be published)
    // - slot1: ISSUED but event NOT completed -> TOMBSTONED at seal (MUST NOT be published!)
    // - slot2: QUEUED (never issued) -> discarded at seal with 0 waste
    const int s0 = sm.enqueue(0, 1, make_key(4, 0, 12), make_key(4, 1, 12), fake_up_buf[0], fake_dn_buf[0]);
    const int s1 = sm.enqueue(0, 1, make_key(5, 0, 34), make_key(5, 1, 34), fake_up_buf[1], fake_dn_buf[1]);
    const int s2 = sm.enqueue(0, 1, make_key(6, 0, 56), make_key(6, 1, 56), fake_up_buf[2], fake_dn_buf[2]);
    assert(s0 == 0 && s1 == 1 && s2 == 2);

    // Duplicate (phys_il=4, eid=12) coalesced at earliest depth.
    assert(sm.enqueue(0, 2, make_key(4, 0, 12), make_key(4, 1, 12), fake_up_buf[3], fake_dn_buf[3]) == -1);
    assert(sm.slots[s0].prefix_depth == 1);

    assert(sm.mark_issued(s0));
    assert(sm.mark_issued(s1));
    // Only s0 completes before seal.
    sm.poll_event(s0, true);
    sm.poll_event(s1, false);
    assert(sm.slots[s0].state == chonk_spmoe_slot_state::READY);
    assert(sm.slots[s1].state == chonk_spmoe_slot_state::ISSUED);
    assert(sm.slots[s2].state == chonk_spmoe_slot_state::QUEUED);

    chonk_spmoe_dev_table tbl = {};
    int ready_slots[CHONK_SPMOE_MAX_SLOTS] = {};
    const int n_ready = sm.seal_epoch(0, tbl, ready_slots);
    assert(n_ready == 1);
    assert(ready_slots[0] == s0);
    assert(tbl.n_entries == 2); // up + down for s0 ONLY
    assert(sm.slots[s1].state == chonk_spmoe_slot_state::TOMBSTONED);
    assert(sm.slots[s2].state == chonk_spmoe_slot_state::FREE);

    // Exact 7-tuple match returns staged VRAM pointer for both up (bank 0) and down (bank 1).
    assert(simulate_staged_resolve(&tbl, host_base, 64, 1u, 0, 0, 4, 0, 39, 12) == fake_up_buf[0]);
    assert(simulate_staged_resolve(&tbl, host_base, 64, 1u, 0, 0, 4, 1, 39, 12) == fake_dn_buf[0]);
    // Any single-field mismatch (stale generation, wrong layer, wrong expert, or tombstoned s1) falls back to host!
    assert(simulate_staged_resolve(&tbl, host_base, 64, 2u, 0, 0, 4, 0, 39, 12) == host_base + 12 * 64);
    assert(simulate_staged_resolve(&tbl, host_base, 64, 1u, 0, 0, 5, 0, 39, 34) == host_base + 34 * 64);
    assert(simulate_staged_resolve(&tbl, host_base, 64, 1u, 0, 0, 4, 0, 39, 99) == host_base + 99 * 64);

    // Claim s0 as useful and close epoch.
    assert(sm.claim_used(s0));
    sm.close_epoch(0, /*kept_depth=*/1, /*demand_miss_pairs=*/40, false);
    assert(sm.slots[s0].state == chonk_spmoe_slot_state::FREE);
    // Late copy s1 stays TOMBSTONED until its event completes, then recycles to FREE!
    assert(sm.slots[s1].state == chonk_spmoe_slot_state::TOMBSTONED);
    sm.poll_event(s1, true);
    assert(sm.slots[s1].state == chonk_spmoe_slot_state::FREE);
}

static void test_depth_cap_overflow_and_partial_accept() {
    chonk_spmoe_staging_sm sm;
    char up[16] = {}, dn[16] = {};
    assert(sm.open_epoch(0));
    auto make_key = [](int32_t il, int32_t bank, int32_t eid) {
        return chonk_spmoe_stage_key{ 1u, 0, 0, il, bank, 39, eid };
    };
    // Depth 1: max 4 pairs allowed; 5th dropped.
    for (int i = 0; i < 4; ++i) {
        const int s = sm.enqueue(0, 1, make_key(i, 0, i), make_key(i, 1, i), up, dn);
        assert(s >= 0 && sm.mark_issued(s));
        sm.poll_event(s, true);
    }
    assert(sm.enqueue(0, 1, make_key(10, 0, 10), make_key(10, 1, 10), up, dn) == -1);
    assert(sm.total_queue_drops == 1);

    // Depth 2: 4 more pairs fill all 8 slots; depth 3 overflows.
    for (int i = 0; i < 4; ++i) {
        const int s = sm.enqueue(0, 2, make_key(10 + i, 0, i), make_key(10 + i, 1, i), up, dn);
        assert(s >= 0 && sm.mark_issued(s));
        sm.poll_event(s, true);
    }
    assert(sm.enqueue(0, 3, make_key(20, 0, 1), make_key(20, 1, 1), up, dn) == -1);

    chonk_spmoe_dev_table tbl = {};
    assert(sm.seal_epoch(0, tbl) == 8);
    // Claim depth-1 slots (0..3); reject depth-2 descendants via kept_depth=1.
    for (int i = 0; i < 4; ++i) {
        assert(sm.claim_used(i));
    }
    sm.close_epoch(0, /*kept_depth=*/1, /*demand_miss_pairs=*/200, false);
    assert(sm.total_useful == 4);
    assert(sm.total_wasted == 4);
    // Waste ratio = 4 / (200 + 4) = 1.96% <= 5% -> NOT throttled!
    assert(!sm.is_throttled());
    for (int i = 0; i < CHONK_SPMOE_MAX_SLOTS; ++i) {
        assert(sm.slots[i].state == chonk_spmoe_slot_state::FREE);
    }
}

static void test_auto_throttle_5pct_and_kill_switch() {
    chonk_spmoe_staging_sm sm;
    char up[16] = {}, dn[16] = {};
    auto make_key = [](int32_t il, int32_t bank, int32_t eid) {
        return chonk_spmoe_stage_key{ 1u, 0, 0, il, bank, 39, eid };
    };

    // Run 2 epochs with 1 useful + 3 wasted each against 20 demand pairs -> 8 evaluated, waste = 6 / (40 + 6) = 13.0% > 5%.
    for (int ep = 0; ep < 2; ++ep) {
        assert(sm.open_epoch(0));
        for (int i = 0; i < 4; ++i) {
            const int s = sm.enqueue(0, 1, make_key(i, 0, i), make_key(i, 1, i), up, dn);
            assert(s >= 0 && sm.mark_issued(s));
            sm.poll_event(s, true);
        }
        chonk_spmoe_dev_table tbl = {};
        int ready_slots[CHONK_SPMOE_MAX_SLOTS] = {};
        assert(sm.seal_epoch(0, tbl, ready_slots) == 4);
        assert(sm.claim_used(ready_slots[0])); // 1 useful, 3 wasted
        sm.close_epoch(0, 1, /*demand=*/20, false);
        if (ep == 0) {
            assert(!sm.is_throttled()); // below min_throttle_samples (4 < 8)
        }
    }
    assert(sm.pcie_mispred_ratio() > CHONK_SPMOE_MISPRED_LIMIT);
    assert(sm.is_throttled());
    assert(sm.total_throttle_events == 1);
    // During probe_interval cooldown, open_epoch refuses speculative work.
    for (int cd = 0; cd < chonk_spmoe_staging_sm::probe_interval; ++cd) {
        assert(!sm.open_epoch(0));
    }
    // After cooldown expires, re-probing succeeds with a fresh window.
    assert(sm.open_epoch(0));
    assert(!sm.is_throttled());
    sm.close_epoch(0, 0, 0, false);

    // Two consecutive no-gain rounds (issued > 0, useful == 0) trigger throttle immediately.
    for (int r = 0; r < 2; ++r) {
        assert(sm.open_epoch(0));
        const int s = sm.enqueue(0, 1, make_key(0, 0, 1), make_key(0, 1, 1), up, dn);
        assert(s >= 0 && sm.mark_issued(s));
        sm.poll_event(s, true);
        chonk_spmoe_dev_table tbl = {};
        assert(sm.seal_epoch(0, tbl) == 1);
        sm.close_epoch(0, 0, /*demand=*/100, false);
    }
    assert(sm.is_throttled());

    // Stale key / ID mismatch trips permanent kill switch.
    sm.close_epoch(0, 0, 0, /*stale_or_mismatch=*/true);
    assert(sm.is_killed());
    assert(!sm.open_epoch(0));
}

int main() {
    test_transition_and_draft_predictor();
    test_event_sync_state_machine_and_table_match();
    test_depth_cap_overflow_and_partial_accept();
    test_auto_throttle_5pct_and_kill_switch();
    std::printf("test-chonk-spmoe-prefetch: ALL PASS\n");
    return 0;
}
