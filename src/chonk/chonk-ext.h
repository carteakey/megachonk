#pragma once

// The chonk part of the staging API in llama-ext.h.

#include "../llama-ext.h"

// Only single-sequence greedy MTP proposals can request the compact head.
struct llama_chonk_proposal {
    llama_token recent[512];
    float result[2]; // negative token means the normal sampler is required
};
LLAMA_API bool llama_chonk_has_proxy(const llama_context * ctx);
LLAMA_API int32_t llama_chonk_draft_step(llama_context * ctx, llama_batch_ext * batch, llama_chonk_proposal & proposal);

// Server-only compact NemoChonk probe (null batch) or one temporary [root,A,AA,B] decode.
// Caller must remove at least B in a single suffix cut, then replay B at root+1 if it won.
LLAMA_API int32_t llama_chonk_verify_w4(llama_context * ctx, llama_batch_ext * batch);

// Install an owned, token-only chain on a supported MTP context. Caller detaches and frees it.
LLAMA_API llama_sampler * llama_attach_draft_argmax(llama_context * ctx, llama_seq_id seq_id);
// v2_c3: the same token-only argmax chain for any GPU-output context, e.g. the target of a pure
// greedy request, optionally after a clone of logit_bias (e.g. ignore_eos masking). Only the sampled
// token is copied back, no logits row. Caller detaches and frees it.
LLAMA_API llama_sampler * llama_attach_target_argmax(llama_context * ctx, llama_seq_id seq_id, const llama_sampler * logit_bias);
LLAMA_API llama_token llama_draft_to_target(const llama_model * model, llama_token row);
LLAMA_API uint32_t    llama_chonk_superbatch_width(const llama_context * ctx);
LLAMA_API uint32_t    llama_moe_cache_graph_limit(const llama_context * ctx);

// What a context runs with after all fallbacks, for the startup lines of the server.
struct llama_chonk_runtime_status {
    bool has_gpu    = false; // the model uses at least one device with a pinned host buffer type
    bool flash_attn = false;

    // experts in CPU memory
    size_t  host_pinned_bytes    = 0;
    size_t  host_pageable_bytes  = 0;
    int32_t n_host_pinned_bufs   = 0;
    int32_t n_host_pageable_bufs = 0;

    // MoE cache
    bool        moe_cache         = false;
    size_t      moe_cache_bytes   = 0;
    size_t      borrow_bytes      = 0;
    int32_t     n_groups          = 0;
    int32_t     n_groups_in_graph = 0;
    uint32_t    graph_limit       = 0; // ubatches of up to this many tokens are looked up in the graph
    bool        prefetch          = false;
    std::string evict             = "none";
    bool        ostinato          = false;
    int32_t     ostinato_pinned_slots = 0;
    uint64_t    ostinato_rebalances   = 0;
    uint64_t    ostinato_swaps        = 0;

    // CUDA backend, all off without one
    bool    fill_opt    = false;
    bool    fill_prio   = false;
    int32_t fill_ctas   = 0;
    bool    graphs      = false;
    bool    graph_cache = false;
};
LLAMA_API llama_chonk_runtime_status llama_chonk_get_runtime_status(const llama_context * ctx);

// Counters of the MoE cache and of the single-sweep prefill since the context was created.
struct llama_chonk_moe_split {
    uint64_t vram_miss_h2d_host = 0;
    uint64_t vram_miss_h2d_carry = 0;
    uint64_t vram_miss_nvme = 0;
    uint64_t nvme_bytes = 0;
    uint64_t carry_saved_bytes = 0;
    uint64_t psr_calls = 0;
    uint64_t psr_replaced = 0;
    uint64_t psr_bytes_saved_est = 0;
    uint64_t coprune_calls = 0;
    uint64_t coprune_pruned = 0;
    uint64_t coprune_bytes_saved_est = 0;
    uint64_t ostinato_pin_hits = 0;
    uint64_t cycle_pin_c2_hits = 0;
    uint64_t cycle_pin_broken = 0;
    uint64_t dyn_floor_rejects = 0;
    uint64_t hybrid_cpu_routed = 0;
    uint64_t hybrid_gpu_routed = 0;
};

struct llama_chonk_live_stats : llama_chonk_moe_split {
    size_t n_dyn_free = 0;
    size_t n_cycle_pinned = 0;
    size_t dyn_floor = 0;
    size_t host_remain_bytes = 0;
    bool   moe_cache    = false;
    size_t cache_bytes  = 0;
    size_t borrow_bytes = 0;
    size_t slots        = 0;
    size_t layers       = 0;

    // expert lookups
    uint64_t hits       = 0;
    uint64_t misses     = 0;
    uint64_t cpu_misses = 0; // the part of the misses computed on the CPU
    uint64_t h2d_bytes  = 0; // experts copied to the device by the lookups

    // direct I/O from the model files, lookups and bulk prefill
    uint64_t nvme_direct_bytes = 0;
    uint64_t nvme_direct_reads = 0;
    uint64_t nvme_direct_us    = 0; // time of the uploads that read

    // bulk prefill, without the sweeps
    uint64_t prefill_batches   = 0;
    uint64_t prefill_layers    = 0;
    uint64_t prefill_h2d_bytes = 0;
    uint64_t prefill_d2d_bytes = 0;

    // single-sweep prefill
    uint64_t sweeps       = 0;
    uint64_t sweep_tokens = 0;
    uint64_t sweep_failed = 0;
    uint64_t sweep_h2d_bytes = 0;
    double   sweep_ms     = 0;

    // the object that LLAMA_MOE_CACHE_STATS=1 prints at exit as MOE_CACHE_STATS, empty without a MoE cache
    // "tokens" is only counted with LLAMA_MOE_CACHE_STATS=1 or LLAMA_CHONK_PROFILE=1
    bool        tokens_counted = false;
    std::string receipt;

    // Wave A1 Ostinato telemetry
    bool     ostinato              = false;
    int32_t  ostinato_pinned_slots = 0;
    uint64_t ostinato_rebalances   = 0;
    uint64_t ostinato_swaps        = 0;

    // Wave B1 LoopCarry + VRAM C1-protect telemetry
    bool     loop_vram_protect         = false;
    bool     loop_carry                = false;
    bool     loop_carry_pinned         = false;
    size_t   loop_carry_bytes          = 0;
    size_t   loop_carry_slots          = 0;
    size_t   loop_carry_rows_admit     = 0;
    uint64_t loop_carry_lookups        = 0;
    uint64_t loop_carry_hits           = 0;
    uint64_t loop_carry_c2_hits        = 0;
    uint64_t loop_carry_saved_bytes    = 0;
    uint64_t loop_carry_c2_saved_bytes = 0;
    uint64_t loop_carry_evictions      = 0;

    // Wave C1 Unified HostTier telemetry
    bool        host_tier                = false;
    bool        host_tier_pinned         = false;
    bool        host_tier_looped_only    = false;
    std::string host_tier_policy;
    size_t      host_tier_bytes          = 0;
    size_t      host_tier_pinned_bytes   = 0;
    size_t      host_tier_pageable_bytes = 0;
    size_t      host_tier_slots          = 0;
    size_t      host_tier_classes        = 0;
    size_t      host_tier_chunks         = 0;
    size_t      host_tier_rows_admit     = 0;
    uint64_t    host_tier_lookups        = 0;
    uint64_t    host_tier_hits           = 0;
    uint64_t    host_tier_misses         = 0;
    uint64_t    host_tier_c2_hits        = 0;
    uint64_t    host_tier_saved_bytes    = 0;
    uint64_t    host_tier_evictions      = 0;
    uint64_t    host_tier_ghost_hits     = 0;
};
// Waits for the device and reads its counters, the state of the cache does not change.
// Not thread-safe: not during a decode of the context.
LLAMA_API llama_chonk_live_stats llama_chonk_get_live_stats(const llama_context * ctx);

// Wave A2: lightweight, allocation-free cumulative MoE cache counters for per-round speculation control.
// Call after target decode synchronization (no JSON formatting, no state mutation).
struct llama_chonk_moe_counters : llama_chonk_moe_split {
    uint64_t cpu_misses = 0;
    uint64_t hits      = 0; // cumulative VRAM cache hits
    uint64_t misses    = 0; // cumulative GPU fills (PCIe H2D / NVMe->H2D)
    uint64_t h2d_bytes = 0; // cumulative bytes transferred to VRAM by lookups
    uint32_t n_layers  = 0; // cached MoE layers
    bool     nvme      = false; // at least one lookup used direct I/O
    bool     valid     = false; // true when a MoE cache is active
};
LLAMA_API llama_chonk_moe_counters llama_chonk_get_moe_counters(const llama_context * ctx);

// The second loop cycle of GLM-5.4 has a window cache with room for one ubatch more than the window. A batch of 1 + n_draft
// tokens that is longer than n_ubatch overwrites cells which a rejected draft needs again, and llama_memory_seq_rm does not
// report it. Logs a warning and returns true if that can happen.
LLAMA_API bool llama_chonk_warn_swa_rollback(const llama_context * ctx, int32_t n_draft);

// Bounded resident substitution (--moe-cache-bias), NON-EXACT, see ggml-chonk-route-swap.h.
struct llama_moe_route_stats {
    bool     enabled = false; // configured, and the MoE cache can substitute
    float    beta    = 0.0f;  // effective, before the per-layer watchdog scale
    uint64_t tokens  = 0;     // tokens of the request decoded with the substitution on
    uint64_t swaps   = 0;     // since the request began, of all sequences of the context
    float    ewma    = 0.0f;  // largest per-layer EWMA of the relative score mass lost

    // exact checks of the request, KLD of the worst row of each
    uint32_t     checks          = 0;
    double       shadow_kld_last = 0;
    double       shadow_kld_mean = 0;
    double       shadow_kld_max  = 0;
    bool         latched         = false; // exact for the rest of the request
    const char * latch_reason    = "none";
};
// Resets the watchdog of the sequence. Its decode calls stay exact until a call with generating = true.
// Without any call, a sequence is one long request, and a prompt of one token counts as generation.
LLAMA_API void                  llama_moe_route_begin(llama_context * ctx, llama_seq_id seq_id, bool generating);
LLAMA_API llama_moe_route_stats llama_moe_route_get_stats(const llama_context * ctx, llama_seq_id seq_id);

// U3 SP-MoE speculative expert prefetch epoch & hint hooks (disabled unless LLAMA_CHONK_SPMOE_PREFETCH=1)
LLAMA_API bool llama_chonk_spmoe_enabled(void);
LLAMA_API void llama_chonk_spmoe_epoch_open (struct llama_context * ctx, llama_seq_id seq_id);
LLAMA_API void llama_chonk_spmoe_draft_hint (struct llama_context * ctx, llama_seq_id seq_id,
        int32_t depth, llama_token prev_tok, llama_token proposed_tok);
LLAMA_API void llama_chonk_spmoe_epoch_seal (struct llama_context * ctx, llama_seq_id seq_id);
LLAMA_API void llama_chonk_spmoe_epoch_close(struct llama_context * ctx, llama_seq_id seq_id,
        int32_t kept_depth, bool mismatch);

//
// Opt-in critical-path profiler API (LLAMA_CHONK_PROFILE=1).
// All calls are no-ops returning false/0 when disabled.
//

static constexpr size_t LLAMA_CHONK_WIDTH_BINS = 33;

struct llama_chonk_fill_event {
    uint64_t seq;
    uint64_t t_fork;
    uint64_t t_fill_start;
    uint64_t t_fill_end;
    uint64_t t_consumer_ready;
    uint64_t t_join_done;
    uint64_t bytes;
    int32_t  il;
    int32_t  bank_idx;
    int32_t  n_copied;
    int32_t  n_max;
    int32_t  stream_idx;
    int32_t  join_kind;
};

struct llama_chonk_moe_layer_stats {
    int32_t  il = -1;
    int32_t  ig = -1;
    bool     borrowed = false;
    uint64_t selected = 0;
    uint64_t distinct = 0;
    uint64_t hits = 0;
    uint64_t gpu_misses = 0;
    uint64_t cpu_misses = 0;
    uint64_t copied_bytes = 0;
    uint64_t evicted = 0;
    uint64_t prefetched_issued = 0;
    uint64_t prefetched_warm = 0;
};

struct llama_chonk_moe_group_stats {
    int32_t  ig = -1;
    int32_t  n_slots = 0;
    bool     borrowed = false;
    uint64_t borrow_fills = 0;
    uint64_t expert_bytes = 0;
    uint64_t selected = 0;
    uint64_t distinct = 0;
    uint64_t hits = 0;
    uint64_t gpu_misses = 0;
    uint64_t cpu_misses = 0;
    uint64_t copied_bytes = 0;
    uint64_t evicted = 0;
    uint64_t prefetched_issued = 0;
    uint64_t prefetched_warm = 0;
};

struct llama_chonk_moe_snapshot {
    bool     enabled = false;
    uint64_t tokens = 0;
    uint64_t selected = 0;
    uint64_t distinct = 0;
    uint64_t hits = 0;
    uint64_t gpu_misses = 0;
    uint64_t cpu_misses = 0;
    uint64_t copied_bytes = 0;
    uint64_t evicted = 0;
    uint64_t prefetched_issued = 0;
    uint64_t prefetched_warm = 0;
    uint64_t borrow_fills = 0;
    uint64_t prefill_batches = 0;
    uint64_t prefill_layers_staged = 0;
    uint64_t prefill_h2d_bytes = 0;
    uint64_t prefill_d2d_bytes = 0;
    uint64_t prefill_selected_pairs = 0;
    uint64_t prefill_prestaged_pairs = 0;
    uint64_t prefill_prestage_hits = 0;
    double   prefill_ids_ms = 0.0;
    double   prefill_stage_ms = 0.0;
    double   prefill_drain_ms = 0.0;
    std::vector<llama_chonk_moe_group_stats> groups;
    std::vector<llama_chonk_moe_layer_stats> layers;
};

struct llama_chonk_cuda_snapshot {
    bool     enabled = false;
    uint64_t graph_replays = 0;
    uint64_t graph_captures = 0;
    uint64_t graph_updates = 0;
    uint64_t graph_update_fails = 0;
    uint64_t graph_eager = 0;
    uint64_t eager_disabled = 0;
    uint64_t eager_incompatible = 0;
    uint64_t eager_warmup = 0;
    uint64_t warmup_resets = 0;
    uint64_t evictions = 0;
    uint64_t invalidations = 0;
    uint64_t mmid_sync_incompat = 0;
    uint64_t mmid_mmvq[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mmid_mmq_few[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mmid_mmq[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mmid_mmvf[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mmid_mmf[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mmid_sync_fallback[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mmid_fused_mmvq[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mmid_fused_mmq[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mmid_mxfp4_mmvq[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mmid_mxfp4_mmq_few[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mmid_mxfp4_mmq[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mm_mmvq[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mm_mmq_few[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mm_mmq[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t mm_cublas[LLAMA_CHONK_WIDTH_BINS] = {};
    uint64_t ring_overflows = 0;
    uint64_t ring_head = 0;
    uint64_t ring_drained = 0;
};

LLAMA_API bool   llama_chonk_profile_enabled();
LLAMA_API bool   llama_chonk_profile_snapshot_moe(const struct llama_context * ctx, llama_chonk_moe_snapshot * out);
LLAMA_API bool   llama_chonk_profile_snapshot_cuda(const struct llama_context * ctx, llama_chonk_cuda_snapshot * out);
LLAMA_API size_t llama_chonk_profile_drain_fills(const struct llama_context * ctx, llama_chonk_fill_event * out, size_t max_events, uint64_t * overflows_out);

// Hy4.1-flash DFly2.1 speculative drafter (target KV + sparse indexer sharing, zero extra draft KV cache).
LLAMA_API bool    llama_chonk_model_is_dfly21(const struct llama_model * model);
LLAMA_API int32_t llama_chonk_dfly21_block_size(const struct llama_model * model);
LLAMA_API void    llama_chonk_set_dfly21_capture(struct llama_context * ctx_tgt, const struct llama_model * model_dft);
LLAMA_API int32_t llama_chonk_dfly21_draft(
        struct llama_context * ctx_dft,
        llama_seq_id           seq_id,
        llama_token            anchor_token,
        llama_pos              anchor_pos,
        const float          * h_prev,
        int32_t                n_draft_max,
        llama_token          * draft_out,
        float                * conf_out);
LLAMA_API float   llama_chonk_dfly21_conf_thresh_from_env(void);
LLAMA_API int32_t llama_chonk_dfly21_apply_conf_truncation(
        int32_t       n_draft,
        const float * conf,
        float         conf_thresh,
        int32_t       n_min,
        int32_t       n_max);

struct llama_chonk_dfly21_model_info {
    uint32_t n_layer             = 0;
    uint32_t n_embd              = 0;
    uint32_t n_ff                = 0;
    uint32_t n_head              = 0;
    uint32_t n_head_kv           = 0;
    uint32_t n_lora_q            = 0;
    uint32_t n_lora_kv           = 0;
    uint32_t block_size          = 0;
    int32_t  mask_token_id       = -1;
    uint32_t target_index_topk   = 0;
    uint32_t lc_rank             = 0;
    uint32_t lc_inter            = 0;
    uint32_t lc_num_slots        = 0;
    uint32_t n_tensors_loaded    = 0;
    uint32_t n_kv_b_splits       = 0;
    int64_t  wk_b_ne[3]          = { 0, 0, 0 };
    int64_t  wv_b_ne[3]          = { 0, 0, 0 };
    bool     sample_from_anchor  = false;
    bool     attn_causal         = false;
    bool     attn_post_proj_norm = false;
    bool     has_own_lm_head     = false;
    bool     enable_lc           = false;
    bool     enable_conf         = false;
    bool     conf_with_lc        = false;
    bool     tok_embd_present    = false;
    bool     output_present      = false;
    bool     splits_finite       = false;
    std::string          mtp_fusion;
    std::vector<int32_t> target_kv_layers;
    std::vector<int32_t> target_index_layers;
};

LLAMA_API bool llama_chonk_dfly21_inspect_model(const struct llama_model * model, llama_chonk_dfly21_model_info * out);
LLAMA_API bool llama_chonk_dfly21_selftest_kv_capture(void);
LLAMA_API bool llama_chonk_dfly21_selftest_dfly_rows_bounded(void);
LLAMA_API bool llama_chonk_dfly21_selftest_graph_reuse(void);
