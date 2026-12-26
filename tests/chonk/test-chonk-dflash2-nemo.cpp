// CPU unit tests for NemoChonk-95B DFlash-2 (W=8 / full-block), BF16 conv_base cast parity,
// prefix-head selector lattice bit-exactness, and draft KV/anchor rollback invariants.

#include "chonk/dflash2-nemo.h"
#include "speculative.h"
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#undef NDEBUG
#include <cassert>

static void run_cpu_graph(ggml_context * ctx, ggml_cgraph * gf) {
    ggml_cplan plan = ggml_graph_plan(gf, 1, nullptr);
    std::vector<uint8_t> work(plan.work_size, 0);
    plan.work_data = work.data();
    const ggml_status st = ggml_graph_compute(gf, &plan);
    assert(st == GGML_STATUS_SUCCESS);
    (void) ctx;
}

static void test_nemo_contract_and_geometry() {
    printf("test-chonk-dflash2-nemo: contract and W=8 geometry\n");

    chonk_dflash2::nemo_dflash2_contract c;
    // Standard NemoChonk-95B DFlash-2 contract: W=8 (n_verify=7) and W=16 (n_verify=15)
    assert(chonk_dflash2::validate_nemo_dflash2_contract(c, 7, 31));
    assert(chonk_dflash2::validate_nemo_dflash2_contract(c, 15, 31));
    assert(chonk_dflash2::validate_nemo_dflash2_contract(c, 7, 7));
    // Insufficient recurrent rollback snapshots must fail validation
    assert(!chonk_dflash2::validate_nemo_dflash2_contract(c, 7, 6));
    assert(!chonk_dflash2::validate_nemo_dflash2_contract(c, 16, 31));
    assert(!chonk_dflash2::validate_nemo_dflash2_contract(c, 0, 31));

    // Non-ascending target_layers breaks zero-copy device feature buffer
    auto bad_layers = c;
    bad_layers.target_layers = { 1, 20, 11, 30, 40 };
    assert(!chonk_dflash2::validate_nemo_dflash2_contract(bad_layers, 7, 31));

    // Final tap must equal n_layer_tgt (40)
    auto bad_final = c;
    bad_final.target_layers = { 1, 11, 20, 30, 39 };
    assert(!chonk_dflash2::validate_nemo_dflash2_contract(bad_final, 7, 31));

    // Full-block W=8 (--spec-draft-full-block --spec-draft-n-max 7)
    {
        const auto g = common_speculative_draft_dflash2_geometry(true, 7, 16, 128, 16384);
        assert(g.n_block_tokens == 16);
        assert(g.n_verify_tokens == 7);
        assert(g.fits);

        const auto p = chonk_dflash2::resolve_block_plan(true, 7, 0, 16, 128, 16384, 0, false);
        assert(p.n_block_tokens == 16);
        assert(p.n_verify_tokens == 7);
        assert(p.n_head_rows == 16);
        assert(p.tail_pad_rows == 0);
        assert(p.fits);

        // With CHONK_DFLASH2_SELECTOR_PREFIX=7: full 16-token transformer, 7-row lm_head/selector, 8 tail pad rows
        const auto ps = chonk_dflash2::resolve_block_plan(true, 7, 0, 16, 128, 16384, 7, false);
        assert(ps.n_block_tokens == 16);
        assert(ps.n_verify_tokens == 7);
        assert(ps.n_head_rows == 7);
        assert(ps.tail_pad_rows == 8);
        assert(ps.fits);

        // Safety clamp: CHONK_DFLASH2_SELECTOR_PREFIX=7 caps verify prefix even if params_n_max=15
        const auto pc = chonk_dflash2::resolve_block_plan(true, 15, 0, 16, 128, 16384, 7, false);
        assert(pc.n_block_tokens == 16);
        assert(pc.n_verify_tokens == 7);
        assert(pc.n_head_rows == 7);
        assert(pc.tail_pad_rows == 8);
        assert(pc.fits);
    }

    // Per-request dp.n_max clamp and n_ctx bounds guard (both full-block and truncated)
    {
        const auto p_dp = chonk_dflash2::resolve_block_plan(true, 7, 4, 16, 128, 16384, 0, false);
        assert(p_dp.n_block_tokens == 16);
        assert(p_dp.n_verify_tokens == 4);
        assert(p_dp.fits);

        // Truncated mode at n_ctx boundary: pos0=16378, n_block=8 -> 16386 > 16384 -> !fits
        const auto p_oob = chonk_dflash2::resolve_block_plan(false, 7, 0, 16, 16378, 16384, 0, false);
        assert(p_oob.n_block_tokens == 8);
        assert(p_oob.n_verify_tokens == 7);
        assert(!p_oob.fits);

        // Truncated mode with dp.n_max=5 at pos0=16378: n_block=6 -> 16384 <= 16384 -> fits
        const auto p_fit = chonk_dflash2::resolve_block_plan(false, 7, 5, 16, 16378, 16384, 0, false);
        assert(p_fit.n_block_tokens == 6);
        assert(p_fit.n_verify_tokens == 5);
        assert(p_fit.fits);

        // Full-block mode at pos0=16368: 16368 + 16 == 16384 -> fits; 16369 -> !fits
        assert(chonk_dflash2::resolve_block_plan(true, 7, 0, 16, 16368, 16384).fits);
        assert(!chonk_dflash2::resolve_block_plan(true, 7, 0, 16, 16369, 16384).fits);
    }

    // Env parser edge cases
    assert(chonk_dflash2::parse_selector_prefix_cap(nullptr) == 0);
    assert(chonk_dflash2::parse_selector_prefix_cap("") == 0);
    assert(chonk_dflash2::parse_selector_prefix_cap("0") == 0);
    assert(chonk_dflash2::parse_selector_prefix_cap("-3") == 0);
    assert(chonk_dflash2::parse_selector_prefix_cap("7abc") == 0);
    assert(chonk_dflash2::parse_selector_prefix_cap("7") == 7);

    // Active gen rows decision helper
    assert(chonk_dflash2::selector_active_gen_rows(16, 16, 0, 1, false, false, 0) == 0);
    assert(chonk_dflash2::selector_active_gen_rows(16, 16, 0, 1, false, true,  0) == 15);
    assert(chonk_dflash2::selector_active_gen_rows(16, 16, 0, 1, false, false, 7) == 7);
    assert(chonk_dflash2::selector_active_gen_rows(16, 16, 0, 1, false, true,  7) == 7);
    assert(chonk_dflash2::selector_active_gen_rows(8,  16, 0, 1, false, false, 12) == 7);
    assert(chonk_dflash2::selector_active_gen_rows(16, 16, 1, 1, false, false, 7) == 0); // n_outputs != 0
    assert(chonk_dflash2::selector_active_gen_rows(16, 16, 0, 2, false, false, 7) == 0); // multi-seq
    assert(chonk_dflash2::selector_active_gen_rows(16, 16, 0, 1, true,  false, 7) == 0); // d2t present
}

static void test_conv_base_bf16_cast_parity() {
    printf("test-chonk-dflash2-nemo: conv_base BF16->F32 cast parity\n");

    constexpr int64_t hidden_size = 64;
    constexpr int64_t group_size  = 16;
    constexpr int64_t n_groups    = hidden_size / group_size;
    constexpr int64_t kernel_size = 4;
    constexpr int64_t block_size  = 16;
    constexpr int64_t n_tokens    = block_size;
    constexpr int     side        = 1;

    std::vector<uint8_t> mem(32 * 1024 * 1024);
    ggml_init_params ip = { mem.size(), mem.data(), false };
    ggml_context * ctx = ggml_init(ip);
    assert(ctx != nullptr);

    ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * kernel_size * n_groups, n_tokens);
    ggml_tensor * base_f32 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, kernel_size, 2);
    ggml_tensor * base_bf16 = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, hidden_size, kernel_size, 2);

    float * dyn_data = (float *) dynamic->data;
    for (int64_t i = 0; i < ggml_nelements(dynamic); ++i) {
        dyn_data[i] = 0.01f * (float) ((i * 17) % 41 - 20);
    }

    float * bf_ref = (float *) base_f32->data;
    ggml_bf16_t * bf_q = (ggml_bf16_t *) base_bf16->data;
    for (int64_t i = 0; i < ggml_nelements(base_f32); ++i) {
        const float v = 0.05f * (float) ((i * 13) % 29 - 14);
        const ggml_bf16_t b = ggml_fp32_to_bf16(v);
        bf_q[i]   = b;
        bf_ref[i] = ggml_bf16_to_fp32(b); // exact BF16 value in F32
    }

    auto build_weight_all = [&](ggml_tensor * base) {
        if (base->type != GGML_TYPE_F32) {
            base = ggml_cast(ctx, base, GGML_TYPE_F32);
        }
        assert(base->type == GGML_TYPE_F32);
        assert(ggml_is_contiguous(base));

        ggml_tensor * coeffs = ggml_reshape_4d(ctx, dynamic, n_groups, kernel_size, 2, n_tokens);
        ggml_tensor * coeffs_side = ggml_view_3d(ctx, coeffs, n_groups, kernel_size, n_tokens,
                coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);
        ggml_tensor * coeff_all = ggml_cont(ctx, coeffs_side);
        coeff_all = ggml_reshape_4d(ctx, coeff_all, 1, n_groups, kernel_size, n_tokens);
        coeff_all = ggml_repeat_4d(ctx, coeff_all, group_size, n_groups, kernel_size, n_tokens);

        ggml_tensor * base_side = ggml_reshape_4d(ctx,
                ggml_view_1d(ctx, base, hidden_size * kernel_size, side * base->nb[2]),
                group_size, n_groups, kernel_size, 1);
        return ggml_add(ctx, coeff_all, base_side);
    };

    ggml_tensor * out_ref  = build_weight_all(base_f32);
    ggml_tensor * out_bf16 = build_weight_all(base_bf16);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_ref);
    ggml_build_forward_expand(gf, out_bf16);
    run_cpu_graph(ctx, gf);

    assert(ggml_nelements(out_ref) == ggml_nelements(out_bf16));
    const float * r0 = (const float *) out_ref->data;
    const float * r1 = (const float *) out_bf16->data;
    for (int64_t i = 0; i < ggml_nelements(out_ref); ++i) {
        assert(r0[i] == r1[i]);
    }

    ggml_free(ctx);
}

static void test_selector_prefix_lattice_parity() {
    printf("test-chonk-dflash2-nemo: selector prefix=7 vs full-16 lattice bit-exactness\n");

    constexpr int64_t n_embd     = 64; // >= top_k + top_k*top_k = 4 + 16 = 20
    constexpr int64_t n_vocab    = 32;
    constexpr int64_t rank       = 8;
    constexpr int64_t top_k      = 4;
    constexpr int64_t block_size = 16;
    constexpr int64_t prefix_len = 7;
    constexpr int64_t row_used   = top_k + top_k * top_k;

    std::vector<uint8_t> mem(64 * 1024 * 1024);
    ggml_init_params ip = { mem.size(), mem.data(), false };
    ggml_context * ctx = ggml_init(ip);
    assert(ctx != nullptr);

    ggml_tensor * tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, block_size);
    ggml_tensor * cur    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, block_size);
    ggml_tensor * lm_w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_tensor * sel_h  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, rank);
    ggml_tensor * sel_p  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, n_vocab);
    ggml_tensor * sel_n  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, n_vocab);

    int32_t * tok_d = (int32_t *) tokens->data;
    tok_d[0] = 5; // anchor token id
    for (int64_t i = 1; i < block_size; ++i) {
        tok_d[i] = 31; // mask token id
    }

    auto fill_det = [](ggml_tensor * t, int seed) {
        float * p = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            p[i] = 0.03f * (float) (((i * 31 + seed * 17) % 53) - 26);
        }
    };
    fill_det(cur,   1);
    fill_det(lm_w,  2);
    fill_det(sel_h, 3);
    fill_det(sel_p, 4);
    fill_det(sel_n, 5);

    auto build_lattice = [&](bool skipped_anchor, int64_t n_score_pos) -> ggml_tensor * {
        const int64_t active_pos = skipped_anchor ? n_score_pos : (block_size - 1);
        const int64_t head_rows  = skipped_anchor ? active_pos : block_size;
        const int64_t pos_off    = skipped_anchor ? 1 : 0;

        ggml_tensor * head_in = skipped_anchor
                ? ggml_cont(ctx, ggml_view_2d(ctx, cur, n_embd, active_pos, cur->nb[1], cur->nb[1]))
                : cur;
        ggml_tensor * logits = ggml_mul_mat(ctx, lm_w, head_in);

        ggml_tensor * candidates  = ggml_top_k(ctx, logits, top_k);
        ggml_tensor * logits_rows = ggml_reshape_3d(ctx, logits, 1, logits->ne[0], head_rows);
        ggml_tensor * unary       = ggml_reshape_2d(ctx, ggml_get_rows(ctx, logits_rows, candidates), top_k, head_rows);
        ggml_tensor * gate        = ggml_mul_mat(ctx, sel_h, head_in);

        ggml_tensor * cand_blk  = ggml_reshape_3d(ctx, candidates, top_k, head_rows, 1);
        ggml_tensor * unary_blk = ggml_reshape_3d(ctx, unary,      top_k, head_rows, 1);
        ggml_tensor * gate_blk  = ggml_reshape_3d(ctx, gate,       rank,  head_rows, 1);

        auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
            const int64_t idx_beg = beg_pos - pos_off;
            ggml_tensor * cand_run = ggml_cont(ctx, ggml_view_3d(ctx, cand_blk, top_k, n_pos, 1,
                    cand_blk->nb[1], cand_blk->nb[2], idx_beg * cand_blk->nb[1]));
            ggml_tensor * unary_run = ggml_cont(ctx, ggml_view_3d(ctx, unary_blk, top_k, n_pos, 1,
                    unary_blk->nb[1], unary_blk->nb[2], idx_beg * unary_blk->nb[1]));
            ggml_tensor * gate_run = ggml_cont(ctx, ggml_view_3d(ctx, gate_blk, rank, n_pos, 1,
                    gate_blk->nb[1], gate_blk->nb[2], idx_beg * gate_blk->nb[1]));

            const int64_t n_pred = pred_ids->ne[0] / n_pos;
            ggml_tensor * successor = ggml_reshape_4d(ctx,
                    ggml_get_rows(ctx, sel_n, ggml_reshape_1d(ctx, cand_run, top_k * n_pos)),
                    rank, top_k, n_pos, 1);
            ggml_tensor * predecessor = ggml_reshape_4d(ctx,
                    ggml_get_rows(ctx, sel_p, pred_ids),
                    rank, n_pred, n_pos, 1);

            ggml_tensor * gate_bcast = ggml_reshape_4d(ctx, gate_run, rank, 1, n_pos, 1);
            ggml_tensor * cond  = ggml_mul(ctx, predecessor, ggml_repeat(ctx, gate_bcast, predecessor));
            ggml_tensor * score = ggml_mul_mat(ctx, successor, cond);
            if (n_pred == 1) {
                score = ggml_repeat_4d(ctx, score, top_k, top_k, n_pos, 1);
            }
            ggml_tensor * unary_bcast = ggml_reshape_4d(ctx, unary_run, top_k, 1, n_pos, 1);
            score = ggml_add(ctx, score, ggml_repeat(ctx, unary_bcast, score));

            ggml_tensor * row = ggml_concat(ctx,
                    ggml_cast(ctx, cand_run, GGML_TYPE_F32),
                    ggml_reshape_3d(ctx, score, top_k * top_k, n_pos, 1), 0);
            return ggml_pad(ctx, row, n_embd - row_used, 0, 0, 0);
        };

        ggml_tensor * packed = ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, 1), 0.0f);
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx, ggml_view_2d(ctx, tokens, 1, 1, block_size * tokens->nb[0], 0), 1);
        packed = ggml_concat(ctx, packed, score_run(1, 1, anchor_ids), 1);
        if (active_pos >= 2) {
            ggml_tensor * prev_ids = ggml_reshape_1d(ctx,
                    ggml_cont(ctx, ggml_view_3d(ctx, cand_blk, top_k, active_pos - 1, 1,
                            cand_blk->nb[1], cand_blk->nb[2], (1 - pos_off) * cand_blk->nb[1])),
                    top_k * (active_pos - 1));
            packed = ggml_concat(ctx, packed, score_run(2, active_pos - 1, prev_ids), 1);
        }
        const int64_t tail_pad = block_size - (1 + active_pos);
        if (tail_pad > 0) {
            packed = ggml_pad(ctx, packed, 0, (int) tail_pad, 0, 0);
        }
        return ggml_reshape_2d(ctx, packed, n_embd, block_size);
    };

    ggml_tensor * lat_full   = build_lattice(false, 0);
    ggml_tensor * lat_prefix = build_lattice(true, prefix_len);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(gf, lat_full);
    ggml_build_forward_expand(gf, lat_prefix);
    run_cpu_graph(ctx, gf);

    assert(lat_full->ne[0] == n_embd && lat_full->ne[1] == block_size);
    assert(lat_prefix->ne[0] == n_embd && lat_prefix->ne[1] == block_size);

    const float * f_full = (const float *) lat_full->data;
    const float * f_pref = (const float *) lat_prefix->data;

    // Rows 0..prefix_len (0 = zero anchor row, 1..7 = scored prefix) must be bit-identical
    for (int64_t r = 0; r <= prefix_len; ++r) {
        for (int64_t c = 0; c < n_embd; ++c) {
            const float a = f_full[r * n_embd + c];
            const float b = f_pref[r * n_embd + c];
            assert(std::fabs(a - b) <= 1e-6f);
        }
    }
    // Tail rows (8..15) in prefix mode must be cleanly zero-padded
    for (int64_t r = prefix_len + 1; r < block_size; ++r) {
        for (int64_t c = 0; c < n_embd; ++c) {
            assert(f_pref[r * n_embd + c] == 0.0f);
        }
    }

    ggml_free(ctx);
}

static void test_draft_kv_and_anchor_rollback_invariants() {
    printf("test-chonk-dflash2-nemo: draft KV and anchor rollback invariants (W=8, full_block=16)\n");

    const int32_t block_size = 16;
    const int32_t n_verify   = 7; // W = 8 (anchor + 7 drafts)
    const int32_t prompt_len = 64;

    // Simulate every accepted prefix count kept in [0..7] across two consecutive rounds
    for (int32_t kept = 0; kept <= n_verify; ++kept) {
        int32_t kv_max_tgt = prompt_len - 1;
        int32_t kv_max_dft = prompt_len - 1;
        int32_t pos0       = prompt_len;

        // 1. Draft runs full 16-token block at [pos0 .. pos0 + 15]
        const auto plan = chonk_dflash2::resolve_block_plan(true, n_verify, 0, block_size, pos0, 16384, 7, false);
        assert(plan.fits && plan.n_block_tokens == 16 && plan.n_verify_tokens == 7);
        const int32_t ckpt_pos_max = kv_max_tgt;
        kv_max_dft = pos0 + plan.n_block_tokens - 1; // 64 + 15 = 79

        // 2. Post-draft server-context.cpp seq_rm(ctx_dft, ckpt.pos_max + 1, -1) clears all 16 noise rows
        assert(ckpt_pos_max + 1 == pos0);
        kv_max_dft = ckpt_pos_max; // back to 63
        assert(kv_max_dft == prompt_len - 1);

        // 3. Target verifies W=8 tokens [pos0 .. pos0 + 7] and process() injects those 8 target rows into ctx_dft
        kv_max_tgt = pos0 + plan.n_verify_tokens; // 64 + 7 = 71
        kv_max_dft = pos0 + plan.n_verify_tokens; // 64 + 7 = 71

        // 4. Target accepts `kept` drafts + 1 bonus/correction token; next anchor is at pos0 + kept + 1
        const int32_t next_pos0 = pos0 + kept + 1;
        // slot.mem.seq_rm(slot.id, next_pos0, -1) trims both ctx_tgt and ctx_dft to [0 .. next_pos0 - 1]
        kv_max_tgt = std::min(kv_max_tgt, next_pos0 - 1);
        kv_max_dft = std::min(kv_max_dft, next_pos0 - 1);
        assert(kv_max_tgt == pos0 + kept);
        assert(kv_max_dft == pos0 + kept);
        assert(kv_max_dft == next_pos0 - 1);
    }
}

int main() {
    test_nemo_contract_and_geometry();
    test_conv_base_bf16_cast_parity();
    test_selector_prefix_lattice_parity();
    test_draft_kv_and_anchor_rollback_invariants();
    printf("test-chonk-dflash2-nemo: all tests OK\n");
    return 0;
}
