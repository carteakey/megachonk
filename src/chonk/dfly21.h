#pragma once

#include "../llama-model.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct ggml_tensor;

namespace chonk {

// Parsed DFly2.1 hyperparameters (defined at namespace scope for GCC 11 C++17 portability).
struct Dfly21Hparams {
    uint32_t block_size                  = 8;
    int32_t  mask_token_id               = 120009;
    std::vector<int32_t> target_kv_layers;
    std::vector<int32_t> target_index_layers;
    uint32_t target_index_topk           = 2048;
    uint32_t context_local_window        = 0;
    std::string mtp_fusion               = "fuse012";
    bool     sample_from_anchor          = true;
    bool     attn_post_proj_norm         = true;
    bool     attn_causal                 = true;
    bool     gated_mla                   = true;
    bool     learnable_sink              = true;
    bool     has_own_lm_head             = false;
    bool     enable_lm_head_fp32         = false;
    bool     enable_hidden_correction    = false;
    bool     enable_logit_correction     = true;
    uint32_t lc_rank                     = 128;
    uint32_t lc_intermediate_size        = 3072;
    uint32_t lc_num_slots                = 7;
    bool     enable_confidence_head      = true;
    bool     confidence_head_with_lc     = true;
    std::string target_arch              = "hy_v4_flash";
    uint32_t target_num_hidden_layers    = 42;
    uint32_t target_hidden_size          = 3072;
};

// Per-call transient state for a stateless single-graph DFly2.1 draft pass.
struct Dfly21StepState {
    bool      need_probs    = false;
    bool      sparse        = false;
    int32_t   n_draft       = 7;
    int64_t   n_kv_pad      = 256;
    int64_t   n_hist_bucket = 0;
    const float * h_prev    = nullptr;               // [n_embd] target post-norm hidden state at anchor_pos - 1
    std::vector<ggml_tensor *>        k_tgt_storage; // [n_layer] target MLA KV storage tensors
    std::vector<std::vector<int32_t>> ctx_cells;     // [n_layer] physical KV cell indices to gather
};

// Bucket total KV length (history + query) to fixed multiples of 256 (FATTN_KQ_STRIDE)
// for CUDA tensor-core MMA_F16 selection and static-bucket graph reuse / CUDA Graph capture.
LLAMA_API int64_t dfly21_bucket_kv_pad(int64_t n_kv_total);

// Read optional confidence truncation threshold from CHONK_DFLY21_CONF_THRESH (or CHONK_DFLY2_CONF_THRESH).
// Default is 0.0f (disabled: emit all drafted tokens).
LLAMA_API float dfly21_conf_thresh_from_env();

// Apply confidence-based early truncation to a drafted token prefix.
// Returns the number of tokens to emit (0 if prefix length < min(n_min, n_max)).
LLAMA_API int32_t dfly21_apply_conf_truncation(
        int32_t       n_draft,
        const float * conf,
        float         conf_thresh,
        int32_t       n_min,
        int32_t       n_max);

// Fill a causal DFly2.1 block attention mask of shape [n_hist_pad + n_query, n_query] (row-major by query).
// Valid history columns [0, n_hist) are visible (0.0f); padded history columns [n_hist, n_hist_pad) are masked
// (-INFINITY); draft columns [n_hist_pad, n_hist_pad + n_query) are causal when causal=true or all visible
// when causal=false.
LLAMA_API void dfly21_fill_block_mask_padded_f32(
        float * dst,
        int32_t n_hist,
        int32_t n_hist_pad,
        int32_t n_query,
        bool    causal);

// Fill an unpadded DFly2.1 block attention mask of shape [n_hist + n_query, n_query] (row-major by query).
LLAMA_API void dfly21_fill_block_mask_f32(
        float * dst,
        int32_t n_hist,
        int32_t n_query,
        bool    causal);

// Reference CPU helpers for unit testing mathematical parity against ggml graphs.
LLAMA_API void dfly21_rmsnorm_ref(
        const float * x,
        const float * w,
        float       * out,
        int32_t       n,
        float         eps);

LLAMA_API void dfly21_fuse012_ref(
        const float * raw_emb,      // [K, d]
        const float * h_tgt,        // [d]
        const float * enorm,        // [d]
        const float * hnorm,        // [d]
        const float * eh_proj,      // [d, 2*d] row-major (out_row * 2*d + in_col)
        const float * gate0,        // [d]
        const float * gate1,        // [d] (nullable)
        const float * gate2,        // [d] (nullable)
        float       * out,          // [K, d]
        int32_t       K,
        int32_t       d,
        float         eps);

LLAMA_API void dfly21_logit_correction_step_ref(
        const float * h_s,          // [d]
        const float * e_prev,       // [d]
        const float * h_norm_w,     // [d]
        const float * e_norm_w,     // [d]
        const float * lc_gate,      // [inter, 2*d]
        const float * lc_up,        // [inter, 2*d]
        const float * lc_down,      // [rank, inter]
        const float * lc_out,       // [vocab, rank]
        float         slot_scale,
        const float * base_logits,  // [vocab]
        float       * lc_low_out,   // [rank]
        float       * logits_out,   // [vocab]
        int32_t       d,
        int32_t       inter,
        int32_t       rank,
        int32_t       vocab,
        float         eps);

LLAMA_API float dfly21_confidence_head_ref(
        const float * h_s,          // [d]
        const float * lc_low,       // [rank] (nullable when with_lc=false)
        const float * conf_w,       // [d + (with_lc ? rank : 0)]
        float         conf_b,
        int32_t       d,
        int32_t       rank,
        bool          with_lc);

} // namespace chonk

struct llama_model_hy_v4_flash_dfly : public llama_model_base {
    explicit llama_model_hy_v4_flash_dfly(const struct llama_model_params & params)
        : llama_model_base(params) {}

    chonk::Dfly21Hparams dfly;

    // MTP fusion tensors
    ggml_tensor * dfly_mtp_enorm   = nullptr;
    ggml_tensor * dfly_mtp_hnorm   = nullptr;
    ggml_tensor * dfly_mtp_eh_proj = nullptr;
    ggml_tensor * dfly_mtp_gate    = nullptr;
    ggml_tensor * dfly_mtp_gate1   = nullptr;
    ggml_tensor * dfly_mtp_gate2   = nullptr;

    // Low-rank SwiGLU logit correction tensors
    ggml_tensor * dfly_lc_hidden_norm = nullptr;
    ggml_tensor * dfly_lc_embed_norm  = nullptr;
    ggml_tensor * dfly_lc_gate        = nullptr;
    ggml_tensor * dfly_lc_up          = nullptr;
    ggml_tensor * dfly_lc_down        = nullptr;
    ggml_tensor * dfly_lc_out         = nullptr;
    ggml_tensor * dfly_lc_slot_scale  = nullptr;

    // Confidence head tensors
    ggml_tensor * dfly_conf_proj   = nullptr;
    ggml_tensor * dfly_conf_proj_b = nullptr;

    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    bool load_tensors(llama_model_loader & ml) override;
    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    uint32_t graph_nodes_per_tensor() const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;

    struct graph_dfly21 : public llm_graph_context {
        graph_dfly21(const llama_model_hy_v4_flash_dfly & model, const llm_graph_params & params);
    };
};
