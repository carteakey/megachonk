#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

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

    // CUDA backend, all off without one
    bool    fill_opt    = false;
    bool    fill_prio   = false;
    int32_t fill_ctas   = 0;
    bool    graphs      = false;
    bool    graph_cache = false;
};
LLAMA_API llama_chonk_runtime_status llama_chonk_get_runtime_status(const llama_context * ctx);

// U3 SP-MoE speculative expert prefetch epoch & hint hooks (disabled unless LLAMA_CHONK_SPMOE_PREFETCH=1)
LLAMA_API bool llama_chonk_spmoe_enabled(void);
LLAMA_API void llama_chonk_spmoe_epoch_open (struct llama_context * ctx, llama_seq_id seq_id);
LLAMA_API void llama_chonk_spmoe_draft_hint (struct llama_context * ctx, llama_seq_id seq_id,
        int32_t depth, llama_token prev_tok, llama_token proposed_tok);
LLAMA_API void llama_chonk_spmoe_epoch_seal (struct llama_context * ctx, llama_seq_id seq_id);
LLAMA_API void llama_chonk_spmoe_epoch_close(struct llama_context * ctx, llama_seq_id seq_id,
        int32_t kept_depth, bool mismatch);

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);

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
