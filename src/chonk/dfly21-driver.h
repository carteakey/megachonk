#pragma once

// Speculative driver for Hy4.1-flash DFly2.1 (0.85B block-parallel drafter).
// Included by common/speculative.cpp to keep upstream speculative diffs minimal.

#include "chonk-ext.h"
#include "dfly21-adaptive.h"
#include "../llama-cparams.h"

#include <algorithm>
#include <vector>

struct common_speculative_impl_draft_dfly21 final : public common_speculative_impl {
    common_params_speculative_draft params;
    int32_t                         max_block_draft = 7;
    float                           conf_thresh     = 0.0f;
    chonk::Dfly21AdaptiveConfig     adaptive_cfg;
    chonk::Dfly21VramHitTracker     vram_hit_tracker;
    chonk::Dfly21EwmaConfig         ewma_cfg;
    chonk::Dfly21EwmaState          ewma[LLAMA_MAX_SEQ];
    std::vector<llama_token>        tokens_buf;
    std::vector<float>              conf_buf;

    common_speculative_impl_draft_dfly21(const common_params_speculative & spec, uint32_t n_seq)
        : common_speculative_impl(
              COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21,
              n_seq,
              std::min(spec.draft.n_max, std::max(1, llama_chonk_dfly21_block_size(llama_get_model(spec.draft.ctx_dft)) - 1))),
          params(spec.draft) {
        const llama_model * model_dft = llama_get_model(params.ctx_dft);
        const int32_t bs = llama_chonk_dfly21_block_size(model_dft);
        max_block_draft = bs > 1 ? bs - 1 : 7;
        conf_thresh = llama_chonk_dfly21_conf_thresh_from_env();
        if (conf_thresh <= 0.0f && params.p_min > 0.0f) {
            conf_thresh = params.p_min;
        }
        adaptive_cfg = chonk::dfly21_adaptive_config_from_env();
        ewma_cfg = chonk::dfly21_ewma_config_from_env(params.n_min, n_max);
        if (ewma_cfg.enabled) {
            GGML_ASSERT(n_seq <= LLAMA_MAX_SEQ);
            adaptive_cfg.enabled = false; // replace the synchronous MoE counter policy
        }
        const size_t buf_len = (size_t) std::max(1, max_block_draft);
        tokens_buf.resize(buf_len);
        conf_buf.resize(buf_len);
        llama_chonk_set_dfly21_capture(params.ctx_tgt, model_dft);
    }

    ~common_speculative_impl_draft_dfly21() override {
        llama_chonk_set_dfly21_capture(params.ctx_tgt, nullptr);
    }

    void begin(llama_seq_id seq_id, const llama_tokens &) override {
        if (ewma_cfg.enabled && seq_id >= 0 && (uint32_t) seq_id < n_seq) {
            ewma[seq_id] = {};
        }
    }

    bool process(const common_batch &) override { return true; }

    void on_draft_truncated(llama_seq_id seq_id, size_t n_draft) override {
        common_speculative_impl::on_draft_truncated(seq_id, n_draft);
        if (ewma_cfg.enabled) {
            ewma[seq_id].pending = false;
        }
    }

    void accept(llama_seq_id seq_id, uint16_t, bool is_other) override {
        if (ewma_cfg.enabled && !is_other) {
            // common_speculative_accept excludes replay corrections from n_learn.
            ewma[seq_id].observe(ewma_cfg, n_learn);
        }
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        const size_t buf_len = (size_t) std::max(1, max_block_draft);
        if (tokens_buf.size() < buf_len) {
            tokens_buf.resize(buf_len);
        }
        if (conf_buf.size() < buf_len) {
            conf_buf.resize(buf_len);
        }

        const bool use_adaptive = adaptive_cfg.enabled || adaptive_cfg.cum_conf_min > 0.0f;
        const bool need_conf    = conf_thresh > 0.0f || use_adaptive;

        float recent_vram_hit_rate = 1.0f;
        if (adaptive_cfg.enabled) {
            const llama_chonk_moe_counters c = llama_chonk_get_moe_counters(params.ctx_tgt);
            recent_vram_hit_rate = vram_hit_tracker.update(c.hits, c.misses + c.cpu_misses, c.valid);
        }

        for (uint32_t s = 0; s < n_seq; ++s) {
            auto & dp = dparams[s];
            if (!dp.drafting) {
                continue;
            }
            const int32_t cap = std::min(max_block_draft, dp.n_max > 0 ? std::min(n_max, dp.n_max) : n_max);
            if (cap <= 0) {
                continue;
            }
            const int32_t n = llama_chonk_dfly21_draft(
                    params.ctx_dft,
                    (llama_seq_id) s,
                    dp.id_last,
                    dp.pos0,
                    nullptr,
                    cap,
                    tokens_buf.data(),
                    need_conf ? conf_buf.data() : nullptr);
            int32_t take = llama_chonk_dfly21_apply_conf_truncation(
                    n,
                    conf_thresh > 0.0f ? conf_buf.data() : nullptr,
                    conf_thresh,
                    use_adaptive ? 0 : params.n_min,
                    cap);
            if (use_adaptive && take > 0) {
                take = chonk::dfly21_choose_verify_len(conf_buf.data(), take, adaptive_cfg, recent_vram_hit_rate);
                const int32_t min_req = std::max(0, std::min(params.n_min, cap));
                if (take < min_req) {
                    take = 0;
                }
            }
            if (ewma_cfg.enabled) {
                take = ewma[s].limit(ewma_cfg, take);
            }
            if (take > 0) {
                dp.result->assign(tokens_buf.data(), tokens_buf.data() + take);
            }
        }
    }
};
