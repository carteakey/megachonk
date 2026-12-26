#include "llama-context.h"
#include "chonk/chonk-prefill.h"
#include "ggml-chonk-pp.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "chonk/dfly21.h"
#include "llama-adapter.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "chonk/llama-qsa-trace.h"
#include "ggml-chonk-cold-tail.h"
#include "chonk/aeons-budget.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "chonk/sampler-chain.h"
#include "llama.h"
#include "chonk/chonk-runtime.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#include "ggml-chonk-cuda.h"
#endif
#include "ggml-chonk-sweep.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>

//
// llama_context
//

// CHONK_RELU2_HIST=1: exact-zero statistics of the ReLU^2 activations of the routed experts, from an eval callback.
// Like any eval callback it turns off the in-graph MoE cache lookup, so the run is slower.
struct llama_relu2_hist {
    static constexpr int64_t MAX_TOKENS = 64; // read per layer and graph

    const char * path = getenv("CHONK_RELU2_HIST_OUT"); // rewritten every 2 s, a killed server logs nothing
    int64_t t_write = 0;
    chonk_relu2_hist hist;
    std::vector<float>   h;
    std::vector<int32_t> ids;

    static bool eval(ggml_tensor * t, bool ask, void * data) {
        static constexpr char NAME[] = "ffn_moe_relu_sqr-";
        const bool match = strncmp(t->name, NAME, sizeof(NAME) - 1) == 0;
        if (match && !ask) {
            ((llama_relu2_hist *) data)->add(t, atoi(t->name + sizeof(NAME) - 1));
        }
        return ask ? match : true;
    }

    void add(const ggml_tensor * t, int32_t il) {
        const ggml_tensor * up = t; // the up projection has the expert of each row
        while (up != nullptr && up->op != GGML_OP_MUL_MAT_ID) {
            up = up->src[0];
        }
        if (up == nullptr || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return;
        }
        const ggml_tensor * sel = up->src[2];
        const int64_t n_tokens = std::min(t->ne[2], MAX_TOKENS);
        const int64_t n_rows   = t->ne[1]*n_tokens;
        h.resize(t->ne[0]*n_rows);
        ids.resize(n_rows);
        ggml_backend_tensor_get(t, h.data(), 0, h.size()*sizeof(float));
        for (int64_t i = 0; i < n_tokens; ++i) { // can be a view of all sorted experts
            ggml_backend_tensor_get(sel, &ids[i*t->ne[1]], i*sel->nb[1], t->ne[1]*sizeof(int32_t));
        }
        hist.add(il, t->ne[2] > 16, h.data(), (int32_t) t->ne[0], ids.data(), (int32_t) n_rows);
        if (path != nullptr && *path != '\0' && ggml_time_us() - t_write > 2000000) {
            write();
        }
    }

    void write() {
        if (FILE * f = ggml_fopen(path, "wb")) {
            fputs(hist.report().c_str(), f);
            fclose(f);
        } else {
            LLAMA_LOG_WARN("%s: cannot write %s\n", __func__, path);
        }
        t_write = ggml_time_us();
    }

    ~llama_relu2_hist() {
        if (hist.layers[0].empty() && hist.layers[1].empty()) {
            return;
        }
        LLAMA_LOG_INFO("%s: exact zeros of the routed experts' ReLU^2 activations\n%s", __func__, hist.report().c_str());
        if (path != nullptr && *path != '\0') {
            write();
        }
    }
};

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (moe_cache != nullptr) {
            for (const ggml_tensor * cached : moe_cache->get_experts_all(w)) {
                forward.emplace(cached, t);
            }
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_conv_2d_dw_probe = {
    /*.op               =*/ LLM_FUSED_OP_CONV_2D_DW,
    /*.name             =*/ "direct depthwise conv",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    // NemoChonk's padded oracle expands each token into R steps. Only compact GDP stores real-token snapshots.
    const bool padded_nemo = model.arch == LLM_ARCH_NEMOCHONK && !hparams.ssm_gdp_compact_state;
    if (cparams.n_rs_seq > 0 && (padded_nemo || !(model.arch == LLM_ARCH_NEMOCHONK || llm_arch_supports_rs_rollback(model.arch)) || !hparams.causal_attn)) {
        llama_log_internal(padded_nemo ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_DEBUG,
                           "%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                           __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // Sparse GDP rollback (LLAMA_CHONK_ROLLBACK_STRIDE) requires n_seq_max == 1.
    // With n_seq_max > 1 on NemoChonk, n_rs_seq > 2 allocates a dense F32 RS table
    // (~966 MiB/seq at W=31 = 7.73 GiB at -np 8), starving the GPU MoE cache.
    // At -np 16/32 even W=2 doubles snapshot rows (1.45 / 2.90 GiB). Cap W at 1
    // so the extra plane stays half of the -np 8 W=2 footprint. Plain serving
    // keeps n_rs_seq == 0. LLAMA_CHONK_RS_SEQ_MAX overrides the cap.
    if (model.arch == LLM_ARCH_NEMOCHONK && cparams.n_rs_seq > 0) {
        const uint32_t clamped = chonk_clamp_n_rs_seq(cparams.n_seq_max, cparams.n_rs_seq, false);
        if (clamped != cparams.n_rs_seq) {
            LLAMA_LOG_WARN("%s: clamping n_rs_seq=%u to %u for NemoChonk with n_seq_max=%u "
                           "(sparse GDP rollback requires n_seq_max=1; avoids dense RS VRAM blowup)\n",
                           __func__, cparams.n_rs_seq, clamped, cparams.n_seq_max);
            cparams.n_rs_seq = clamped;
        }
    }

    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev  = false;
    cparams.embeddings_layer_inp_attn = false;
    cparams.embeddings_nextn_dev      = false;
    cparams.ctx_state_src             = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    if (chonk_env_flag_default_off("CHONK_RELU2_HIST") && hparams.n_expert > 0 &&
            params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && params.ctx_other == nullptr) {
        if (cparams.cb_eval != nullptr) {
            LLAMA_LOG_WARN("%s: CHONK_RELU2_HIST=1 ignored, the context has an eval callback\n", __func__);
        } else {
            relu2_hist = std::make_unique<llama_relu2_hist>();
            cparams.cb_eval           = llama_relu2_hist::eval;
            cparams.cb_eval_user_data = relu2_hist.get();
        }
    }

    cparams.ctx_other = nullptr;

    // kept for every architecture, cparams.ctx_other only for the ones that read the parent's state
    ctx_parent = params.ctx_other;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_HY_V4_FLASH_DFLY) {
        if (params.ctx_other == nullptr) {
            throw std::runtime_error("hy_v4_flash_dfly requires ctx_other to be set (this warning is normal during memory fitting)");
        }
        cparams.ctx_other = params.ctx_other;

        const auto & dfly_model = static_cast<const llama_model_hy_v4_flash_dfly &>(model);
        const auto * target = llama_get_model(cparams.ctx_other);
        if (!target || target->arch != LLM_ARCH_HY_V4_FLASH ||
                target->hparams.n_embd != hparams.n_embd ||
                target->hparams.n_lora_kv != hparams.n_lora_kv ||
                target->hparams.n_rot() != hparams.n_rot() ||
                target->vocab.n_tokens() != model.vocab.n_tokens()) {
            throw std::runtime_error("hy_v4_flash_dfly requires a compatible hy_v4_flash target");
        }
        if (target->hparams.indexer_top_k > 0 && dfly_model.dfly.target_index_topk > 0 &&
                target->hparams.indexer_top_k != dfly_model.dfly.target_index_topk) {
            throw std::runtime_error(format(
                    "hy_v4_flash_dfly target_index_topk (%u) does not match target indexer_top_k (%u)",
                    dfly_model.dfly.target_index_topk, target->hparams.indexer_top_k));
        }
        for (int32_t layer : dfly_model.dfly.target_kv_layers) {
            if (layer < 0 || (uint32_t) layer >= target->hparams.n_layer() ||
                    target->hparams.is_swa((uint32_t) layer) || !target->hparams.is_indexer_full((uint32_t) layer)) {
                throw std::runtime_error("hy_v4_flash_dfly requires sparse indexed target KV layers");
            }
            const auto rp = target->get_rope_params(cparams.ctx_other->get_cparams(), layer);
            if (rp.n_rot != (int32_t) hparams.n_rot() ||
                    (rp.type != LLAMA_ROPE_TYPE_NORM && rp.type != LLAMA_ROPE_TYPE_IMROPE)) {
                throw std::runtime_error("hy_v4_flash_dfly requires compatible target RoPE dimensions and layout");
            }
        }
        for (int32_t layer : dfly_model.dfly.target_index_layers) {
            if (layer < 0 || (uint32_t) layer >= target->hparams.n_layer() ||
                    target->hparams.is_swa((uint32_t) layer) || !target->hparams.is_indexer_full((uint32_t) layer)) {
                throw std::runtime_error("hy_v4_flash_dfly requires sparse indexed target index layers");
            }
        }
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }

        // draft reads the concatenated target layer features
        if (params.ctx_other) {
            const auto & hparams_tgt = llama_get_model(params.ctx_other)->hparams;

            for (const auto id : model.target_layer_ids) {
                if (id < 0 || (uint32_t) id > hparams_tgt.n_layer()) {
                    throw std::runtime_error(format("%s target layer id %d is out of range [0, %u]",
                                                    model.arch_name().c_str(), id, hparams_tgt.n_layer()));
                }
            }

            const uint64_t n_embd_inp_enc = (uint64_t) model.target_layer_ids.size() * hparams_tgt.n_embd;
            if (n_embd_inp_enc != hparams.n_embd_inp_enc()) {
                throw std::runtime_error(model.arch_name() + " encoder width mismatch: draft " +
                                         std::to_string(hparams.n_embd_inp_enc()) + " != target " + std::to_string(n_embd_inp_enc));
            }
        }
    }

    // older DFlash GGUFs for M-RoPE targets have no rope sections
    // NeoX rope == degenerate M-RoPE [n_rot/2, 0, 0, 0], so switch the draft to M-RoPE to follow the target positions
    if (model.arch == LLM_ARCH_DFLASH && params.ctx_other != nullptr &&
            params.ctx_other->get_model().hparams.n_pos_per_embd() > 1 &&
            hparams.rope_type == LLAMA_ROPE_TYPE_NEOX && model.layers[0].rope_freqs == nullptr) {
        LLAMA_LOG_WARN("%s: DFlash draft has no rope sections but the target uses M-RoPE, using [%u, 0, 0, 0]\n", __func__, hparams.n_rot_full / 2);
        auto & hparams_mut = const_cast<llama_model &>(model).hparams;
        hparams_mut.rope_sections = { (int) hparams.n_rot_full / 2, 0, 0, 0 };
        hparams_mut.rope_type     = llama_model_rope_type(&model);
        GGML_ASSERT(hparams.rope_type == LLAMA_ROPE_TYPE_MROPE);
        balloc = std::make_unique<llama_batch_allocr>(hparams.n_pos_per_embd(), llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT);
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // only the PLE conv uses it, skip the probe for the other models
    cparams.fused_conv_2d_dw = true;
    cparams.auto_fcdw        = hparams.ple_conv_kernel > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);
    cparams.swa_full = params.swa_full;

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            // a unified cache attends to the cells of each sequence only
            // the k-pool (QSA) selection attends through row lists whenever the cache has a single stream
            cparams.auto_fkvr = (cparams.kv_unified && model.arch != LLM_ARCH_NEMOCHONK) ||
                                (hparams.indexer_kpool > 0 && cparams.n_seq_max == 1);
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        const char * multi = getenv("CHONK_MULTI_SHAPE_GF_CACHE");
        multi_shape = !graph_reuse_disable && multi && strcmp(multi, "1") == 0;
        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                if (multi_shape && !decode_epoch) {
                    decode_epoch = (decode_epoch_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_decode_epoch");
                }
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        chonk::memory_params params_mem = {{
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        }, params.type_k_idx, params.image_input };

        memory.reset(model.create_memory(params_mem, cparams));
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > llama_model_n_layer_offload(&model) &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            chonk_db::require(model.dual_projections.empty() || chonk_db::stream_enabled(), "disable MoE cache for resident banks (or set CHONK_DUALBANK_STREAM=1)");
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
            // before the first graph, a looped model has no prefill banks without it
            visit_schedule = chonk::VisitSchedule::for_model(model);
            const auto err = visit_schedule.validate();
            if (!err.empty() || !moe_cache->set_schedule(visit_schedule)) {
                LLAMA_LOG_WARN("%s: the MoE cache keeps its own order of the layers: %s\n", __func__,
                        err.empty() ? "it does not accept the schedule" : err.c_str());
                visit_schedule = {};
            }
        } else if (llama_moe_cache::required(model)) {
            throw std::runtime_error("the experts that are not in host memory need a MoE cache (moe_cache_size > 0)");
        }

        if (!model.no_alloc() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
            chonk::reap_trace_init_from_env();
        }

        {
            bool layers_ok = true;
            chonk_swap::config cfg = chonk_swap::resolve(params.moe_cache_bias, params.moe_cache_bias_layers, &layers_ok);
            if (cfg.beta > 0.0f && !layers_ok) {
                LLAMA_LOG_WARN("%s: invalid list of layers for the MoE cache bias, no layer uses it\n", __func__);
            }
            // The hot experts of dual banks are resident outside of the cache map, so its residency is not complete.
            const bool can = cfg.beta > 0.0f && layers_ok && moe_cache && !model.no_alloc() && model.dual_projections.empty() &&
                    cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training && !cparams.pipeline_parallel;
            // the presets of the cold routing lower the bias, or turn it off on a small cache
            const float beta = can ? moe_cache->route_swap_enable(cfg.beta) : 0.0f;
            if (beta > 0.0f) {
                cfg.beta = beta;
            }
            route_swap_configure(cfg, beta > 0.0f);
        }

        {
            chonk::CoPruneConfig coprune_cfg      = chonk::CoPruneConfig::from_env();
            chonk::PsrConfig     psr_cfg          = chonk::PsrConfig::from_env();
            const bool           coprune_psr_coop = chonk::CoPruneConfig::psr_coop_from_env();
            const auto           tail_cfg         = chonk_tail::from_env();
            if ((psr_cfg.enabled || coprune_cfg.enabled) && moe_cache &&
                    cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !model.no_alloc()) {
                const bool biased = std::any_of(model.layers.begin(), model.layers.end(), [](const llama_layer & layer) {
                    return layer.ffn_exp_probs_b != nullptr || layer.ffn_exp_probs_b_vl != nullptr;
                });
                // Some models specify the gate only at build_moe_ffn. Check it again there.
                const auto & hp = model.hparams;
                if ((biased || hp.n_expert_groups > 1 || hp.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) &&
                        !moe_cache->fast_router_allowed(model.arch, hp.expert_gating_func, biased, hp.n_expert_groups)) {
                    psr_cfg.enabled = coprune_cfg.enabled = false;
                }
            }
            if (coprune_cfg.enabled && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !model.no_alloc()) {
                if (chonk::route_mutator(route_swap_ready, psr_cfg.enabled, true) != chonk::RouteMutator::CoPrune) {
                    LLAMA_LOG_WARN("[chonk] coprune: disabled because --moe-cache-bias (route_swap) is active\n");
                    coprune_cfg.enabled = false;
                } else if (tail_cfg.threshold > 0) {
                    LLAMA_LOG_WARN("[chonk] coprune: disabled because CHONK_COLD_TAIL_THRESH is active\n");
                    coprune_cfg.enabled = false;
                }
            }
            const bool coprune_can = coprune_cfg.enabled && moe_cache && !model.no_alloc() && model.dual_projections.empty() &&
                    cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training && !cparams.pipeline_parallel;
            const bool coprune_ok = coprune_can && moe_cache->coprune_enable(coprune_cfg);
            cparams.coprune_on       = coprune_ok;
            cparams.coprune_psr_coop = coprune_ok && coprune_psr_coop;
            cparams.coprune_cfg      = coprune_cfg;
            if (coprune_ok) {
                LLAMA_LOG_INFO("[chonk] coprune: enabled=1 budget=%d lambda=%.4f(%s) k_min=%d cost_host=%.3f min_layer=%d tail_protect=%d\n",
                        coprune_cfg.effective_b_miss(),
                        coprune_cfg.lambda_set ? coprune_cfg.lambda : coprune_cfg.effective_lambda(true),
                        coprune_cfg.lambda_set ? "explicit" : (coprune_cfg.b_miss > 0 ? "budget-only" : "auto-tier"),
                        coprune_cfg.k_min, coprune_cfg.effective_cost_host(),
                        coprune_cfg.min_layer, coprune_cfg.tail_protect);
                if (psr_cfg.enabled) {
                    if (coprune_psr_coop) {
                        LLAMA_LOG_INFO("[chonk] coprune+psr: cooperation enabled (CHONK_COPRUNE_PSR_COOP=1)\n");
                    } else {
                        LLAMA_LOG_INFO("[chonk] coprune: disabling CHONK_FAST_PSR (mutually exclusive route mutators)\n");
                        psr_cfg.enabled = false;
                    }
                }
            } else if (coprune_cfg.enabled && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !model.no_alloc()) {
                LLAMA_LOG_WARN("[chonk] coprune: requested (CHONK_COPRUNE=1) but no eligible MoE cache group is available\n");
            }

            if (psr_cfg.enabled && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !model.no_alloc()) {
                const bool psr_blocked_by_mutator = coprune_psr_coop
                    ? route_swap_ready
                    : (chonk::route_mutator(route_swap_ready, true, coprune_ok) != chonk::RouteMutator::Psr);
                if (psr_blocked_by_mutator) {
                    LLAMA_LOG_WARN("[chonk] psr: disabled because --moe-cache-bias (route_swap) is active\n");
                    psr_cfg.enabled = false;
                } else if (tail_cfg.threshold > 0) {
                    LLAMA_LOG_WARN("[chonk] psr: disabled because CHONK_COLD_TAIL_THRESH is active\n");
                    psr_cfg.enabled = false;
                }
            }
            const bool psr_can = psr_cfg.enabled && moe_cache && !model.no_alloc() && model.dual_projections.empty() &&
                    cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training && !cparams.pipeline_parallel;
            const bool psr_ok = psr_can && moe_cache->psr_enable(psr_cfg);
            cparams.psr_on           = psr_ok;
            cparams.coprune_psr_coop = coprune_ok && psr_ok && coprune_psr_coop;
            cparams.psr_cfg          = psr_cfg;
            const char * psr_calib_env = std::getenv("CHONK_FAST_PSR_CALIB");
            cparams.psr_calib = psr_ok && psr_calib_env != nullptr && std::strcmp(psr_calib_env, "1") == 0;
            if (psr_ok) {
                LLAMA_LOG_INFO("[chonk] psr: enabled=1 tau=%.4f protect_top=%d max_replace=%d min_layer=%d\n",
                        psr_cfg.tau, psr_cfg.effective_protect_top(), psr_cfg.effective_max_replace(), psr_cfg.min_layer);
            } else if (psr_cfg.enabled && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !model.no_alloc()) {
                LLAMA_LOG_WARN("[chonk] psr: requested (CHONK_FAST_PSR=1) but no eligible MoE cache group is available\n");
            }

            if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !model.no_alloc()) {
                const char * ese_env = std::getenv("CHONK_ESE_GROUPED_MMVQ");
                const bool   ese_on  = ese_env != nullptr && ese_env[0] != '\0' && std::atoi(ese_env) != 0;
                if (coprune_ok || psr_ok || ese_on) {
                    const float eff_lam = coprune_cfg.lambda_set ? coprune_cfg.lambda : coprune_cfg.effective_lambda(true);
                    LLAMA_LOG_INFO("[chonk] policy: coprune=%d(lam=%.2f,budget=%d,k_min=%d) psr=%d(tau=%.2f,m=%d) coop=%d ese=%d\n",
                            coprune_ok ? 1 : 0, eff_lam, coprune_cfg.effective_b_miss(), coprune_cfg.k_min,
                            psr_ok ? 1 : 0, psr_cfg.tau, psr_cfg.effective_max_replace(),
                            cparams.coprune_psr_coop ? 1 : 0,
                            ese_on ? 1 : 0);
                }
            }
        }

        sched_reserve();

        // Explicit calibration: split logical batches (including 512-token KLD chunks) into
        // graph-sized ubatches. Include borrowed groups in the limit after scheduler reserve.
        if (moe_cache && cparams.causal_attn && !cparams.training) {
            const auto tail = chonk_tail::from_env();
            if (tail.threshold && !tail.max_m) {
                const uint32_t limit = moe_cache->max_in_graph_tokens();
                if (limit && cparams.n_ubatch > limit) {
                    cparams.n_ubatch = limit;
                    LLAMA_LOG_INFO("chonk: cold-tail calibration ubatch=%u\n", limit);
                }
            }
            if (cparams.psr_on && cparams.psr_calib) {
                uint32_t limit = moe_cache->psr_max_tokens();
                if (limit && cparams.n_ubatch > limit) {
                    uint32_t p2 = 1;
                    while ((p2 << 1) <= limit) {
                        p2 <<= 1;
                    }
                    cparams.n_ubatch = p2;
                    LLAMA_LOG_INFO("[chonk] psr: calibration ubatch=%u\n", p2);
                }
            }
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }

        if (moe_cache && !model.no_alloc() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training) {
            const bool can_lease = (model.arch == LLM_ARCH_NEMOCHONK || visit_schedule.is_looped());
            moe_cache->startup_seed(can_lease);
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // registered last, so that a constructor that throws leaves no dangling child in the parent
    if (sched_child) {
        ctx_parent->ctx_children.push_back(this);
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    log_decode_stats();

    // the MoE cache reads its counters from the devices
    moe_cache.reset();
    chonk::reap_trace_flush();

    // the children allocate their graphs in the compute buffers of this context, they must be freed first
    GGML_ASSERT(ctx_children.empty());

    if (sched_child) {
        auto & children = ctx_parent->ctx_children;
        children.erase(std::remove(children.begin(), children.end(), this), children.end());
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if ((sched_child || !ctx_children.empty()) && size_act > size_exp) {
                // shared compute buffers also fit the graphs of the parent or child contexts
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, shared with the parent or child contexts, expectation %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }

    if (cparams.auto_fcdw) {
        resolve(llm_fused_op_conv_2d_dw_probe, cparams.fused_conv_2d_dw);
        cparams.auto_fcdw = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    // a draft context becomes a child of its parent when its first scheduler is created
    llama_context * parent = sched == nullptr ? sched_shared_parent() : nullptr;

    // the children allocate their graphs in the compute buffers of this scheduler, and a child in the ones of its parent:
    // neither is replaced (only a pipeline parallelism fallback replaces a scheduler, and both run without it)
    GGML_ASSERT(!sched || (ctx_children.empty() && !sched_child));

    ggml_backend_sched_t sched_next = parent != nullptr
        ? ggml_backend_sched_new_child(parent->sched.get(),
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload)
        : ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload);

    clear_decode_slots(DECODE_CLEAR_RESERVE);
    sched_no_out.reset();
    sched.reset(sched_next);

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);
    sched_cur = sched.get();
    gf_res_prev_valid = { false, false };

    if (parent != nullptr) {
        sched_child = true;

        LLAMA_LOG_INFO("%s: sharing the compute buffers of the parent context\n", __func__);

        // the first reservation can grow the shared compute buffers
        sched_sync_family();
    }

    sched_params_cur = params;
}

// Only widen a single CUDA cache that can look up every layer at full decode width.
static uint32_t moe_borrow_width(uint32_t limit, uint32_t seqs, uint32_t ubatch, uint32_t supported) {
    return chonk_moe_borrow_width(limit, seqs, ubatch, supported);
}

static size_t moe_borrow_margin(size_t need, size_t divisor, bool wide) {
    return wide ? std::max({ need/divisor, need/4, size_t(64) << 20 }) : need/divisor;
}

static size_t moe_borrow_budget(size_t have, size_t need, size_t margin, bool wide, size_t avail, size_t total) {
    // Leave room outside the compute buffer for the new group's lookup state.
    if (wide && (avail <= (size_t(256) << 20) || avail > total || total == SIZE_MAX)) {
        return 0;
    }
    if (!need || have <= need || have - need <= margin) {
        return 0;
    }
    return have - need - margin;
}

std::vector<std::pair<ggml_backend_t, size_t>> llama_context::moe_cache_borrow_reserve(const llama_memory_context_i * mctx) {
    std::vector<std::pair<ggml_backend_t, size_t>> res;

    const std::vector<ggml_backend_t> backends = moe_cache->borrow_backends();
    if (backends.empty()) {
        return res;
    }

    const uint32_t limit = moe_cache->borrow_n_tokens();
    uint32_t supported = 0;
    if (cparams.n_seq_max > limit && model.arch == LLM_ARCH_NEMOCHONK && !cparams.cb_eval &&
            backends.size() == 1 && !cparams.pipeline_parallel) {
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backends.front()));
        if (reg && strcmp(ggml_backend_reg_name(reg), "CUDA") == 0) {
            supported = moe_cache->max_in_graph_tokens();
        }
    }
    const uint32_t n_tokens = moe_borrow_width(limit, cparams.n_seq_max,
            std::min(cparams.n_ctx, cparams.n_ubatch), supported);
    if (!n_tokens) {
        LLAMA_LOG_INFO("%s: no borrow for %u sequences (host limit %u, in-graph limit %u)\n",
                __func__, cparams.n_seq_max, limit, supported);
        return res;
    }

    // the buffers of the new scheduler are still empty, so this reserve gives the size that the small ubatches need
    // a ubatch of all the sequences works with a unified KV cache and with a stream per sequence, the size grows about linearly with its tokens
    const uint32_t n_seqs     = cparams.n_seq_max;
    const uint32_t n_measured = n_tokens/n_seqs*n_seqs;
    // Measure wide graphs without allocating a second compute buffer.
    const bool probe = model.no_alloc() || n_tokens > limit;
    std::vector<size_t> sizes(backend_ptrs.size(), 0);
    if (!graph_reserve(n_measured, n_seqs, std::min(n_measured, cparams.n_outputs_max), mctx, probe, probe ? sizes.data() : nullptr)) {
        LLAMA_LOG_WARN("%s: the MoE cache does not use the compute buffer: failed to reserve a small ubatch graph\n", __func__);
        return res;
    }
    for (ggml_backend_t backend : backends) {
        const size_t ib   = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        if (ib == backend_ptrs.size()) {
            return {};
        }
        const size_t size = probe ? sizes[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        if (size > SIZE_MAX/n_tokens) {
            return {};
        }
        res.emplace_back(backend, (size_t) ((uint64_t) size*n_tokens/n_measured));
    }
    return res;
}

// what sched_shared_parent needs of each of the two contexts
bool llama_context::sched_shareable() const {
    // also without allocations, where the MoE cache only tells what it would keep in the compute buffers
    if (moe_cache && moe_cache->borrow_size(nullptr) > 0) {
        return false;
    }

    {
        const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
        if (env && atoi(env) == 0) {
            return false;
        }
    }

    // pipeline parallelism keeps several copies of the split inputs in flight
    return !cparams.pipeline_parallel;
}

// a context with a parent (the target of a draft context: MTP, DFlash, Eagle3, a draft model) never computes at the same
// time as it, so it can allocate its graphs in the compute buffers of the parent
llama_context * llama_context::sched_shared_parent() const {
    llama_context * parent = ctx_parent;
    if (parent == nullptr) {
        return nullptr;
    }

    // a draft graph can overwrite the experts that the parent keeps between decode steps
    if (parent->moe_cache && parent->moe_cache->borrow_active()) {
        LLAMA_LOG_INFO("%s: the MoE cache uses the parent compute buffers, not sharing them\n", __func__);
        return nullptr;
    }

    if (!sched_shareable() || !parent->sched_shareable()) {
        return nullptr;
    }

    bool ok = parent->sched != nullptr && parent->backend_ptrs.size() == backend_ptrs.size();

    for (size_t i = 0; ok && i < backend_ptrs.size(); i++) {
        ok = ggml_backend_get_device(backend_ptrs[i]) == ggml_backend_get_device(parent->backend_ptrs[i]) &&
            backend_buft[i] == parent->backend_buft[i];
    }

    if (!ok) {
        LLAMA_LOG_INFO("%s: the parent context uses other backends, not sharing its compute buffers\n", __func__);
        return nullptr;
    }

    return parent;
}

void llama_context::sched_sync_family() {
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        ggml_backend_sched_synchronize(root->get_sched_cur());
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            ggml_backend_sched_synchronize(child->get_sched_cur());
        }
    }
}

void llama_context::sched_reserve() {
    // the contexts that share the compute buffers must be done with them, before this context uses or grows them
    sched_sync_family();

    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = model.arch == LLM_ARCH_HY_V4_FLASH_DFLY
            ? std::max<uint32_t>(1u, model.hparams.dflash_block_size)
            : std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    clear_decode_slots(DECODE_CLEAR_RESERVE);
    gf_res_prev_active = nullptr;
    gf_res_prev_valid = { false, false };

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    // with the MoE cache only the first reserve creates the scheduler (no pipeline parallelism), the later ones reuse it
    const bool sched_created = !sched;

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // Size the wide graph before any live scratch exists. A size-only probe
    // on an existing scheduler can free the banks borrowed by decode.
    if (sched_created && !sched_child && !model.no_alloc() && chonk_pp::enabled() &&
            model.arch == LLM_ARCH_NEMOCHONK && model.dual_projections.empty() &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && n_seqs == 1 && !cparams.training &&
            cparams.causal_attn && cparams.flash_attn && cparams.fused_top_k_mask && cparams.op_offload &&
            !cparams.cb_eval && !cparams.pipeline_parallel && !cparams.moe_random_routing &&
            moe_cache && moe_cache->supports_superbatch()) {
        pp_superbatch = chonk_pp::reserve_width(n_tokens, cparams.n_batch, cparams.n_ctx, [&](uint32_t width) {
            std::vector<size_t> sizes(backend_ptrs.size());
            auto * gf = graph_reserve(width, 1, 1, mctx.get(), true, sizes.data());
            if (!gf || !chonk_attention_on_gpu(sched.get(), gf)) {
                return false;
            }
            for (size_t i = 0; i < sizes.size(); ++i) {
                if (ggml_backend_buft_is_host(backend_buft[i])) {
                    continue;
                }
                size_t avail = 0, total = 0;
                ggml_backend_dev_memory(ggml_backend_get_device(backend_ptrs[i]), &avail, &total);
                // Leave headroom for temporary CUDA allocations outside the graph.
                if (sizes[i] > avail || avail - sizes[i] < (size_t(1) << 30)) {
                    return false;
                }
            }
            return true;
        });
    }

    // the MoE cache borrows the part of the compute buffer that only the large ubatches use
    // only the main decoder uses the borrowed layers
    // without allocations nothing is borrowed, the cache only tells what it would borrow (see llama_get_moe_cache_borrow_size)
    std::vector<std::pair<ggml_backend_t, size_t>> borrow_need;
    // LLAMA_MOE_CACHE_BORROW=1 asks for it, so tell why if nothing is borrowed
    bool        borrow_asked = false;
    std::string borrow_refusal;
    if (sched_created && !sched_child && moe_cache && memory && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training) {
        const char * borrow = getenv("LLAMA_MOE_CACHE_BORROW");
        if (borrow && strcmp(borrow, "0") == 0) {
            LLAMA_LOG_INFO("%s: LLAMA_MOE_CACHE_BORROW=0 (disabled)\n", __func__);
        } else {
            borrow_need    = moe_cache_borrow_reserve(mctx.get());
            borrow_asked   = borrow && strcmp(borrow, "1") == 0 && !model.no_alloc();
            borrow_refusal = borrow_need.empty() ?
                format("no device can lend its compute buffer for %u sequences", n_seqs) :
                std::string("no layers of the cache could move to the compute buffer (see the messages above, some need a higher verbosity)");
        }
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // the margin covers the small graphs that need more than the measured one, and the alignment and padding of the banks
    const size_t borrow_margin_div = [&]() -> size_t {
        if (const char * env = getenv("LLAMA_MOE_CACHE_BORROW_MARGIN_DIV"); env != nullptr && *env != '\0') {
            char * end = nullptr;
            const long v = std::strtol(env, &end, 10);
            if (end != env && *end == '\0' && v >= 2 && v <= 16) {
                return (size_t) v;
            }
        }
        return 4;
    }();
    for (const auto & [backend, need] : borrow_need) {
        const size_t ib     = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t have   = model.no_alloc() ? backend_buf_exp_size[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        const bool wide = n_seqs > moe_cache->borrow_n_tokens();
        const size_t margin = moe_borrow_margin(need, borrow_margin_div, wide);
        size_t avail = 0, total = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(backend), &avail, &total);
        LLAMA_LOG_INFO("%s: %s compute buffer = %.2f MiB, the small ubatches need %.2f MiB + %.2f MiB margin (div=%zu)\n", __func__,
                ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0, borrow_margin_div);
        const size_t budget = moe_borrow_budget(have, need, margin, wide, avail, total);
        if (budget) {
            moe_cache->borrow(backend, budget, model.no_alloc(), n_seqs);
        } else {
            LLAMA_LOG_INFO("%s: insufficient headroom for MoE cache borrowing\n", __func__);
            borrow_refusal = format("insufficient headroom on %s: compute buffer %.2f MiB, small ubatches %.2f MiB, margin %.2f MiB, free memory %.2f MiB",
                    ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0, avail/1024.0/1024.0);
        }
    }
    if (borrow_asked && !moe_cache->borrow_active()) {
        LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_BORROW=1 has no effect: %s\n", __func__, borrow_refusal.c_str());
    }

    // fill the MoE cache after borrowing, before the first graph; no_alloc probes skip it
    if (sched_created && !sched_child && moe_cache && memory &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training && !model.no_alloc()) {
        moe_cache->warmup();
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // Keep decode borrowing based on the ordinary graph. The wider graph
    // uses scheduler scratch only. Restore the ordinary reserve below even
    // if the allocation fails (the allocator can release its old buffer).
    if (sched_created && pp_superbatch && !graph_reserve(pp_superbatch, 1, 1, mctx.get())) {
        pp_superbatch = 0;
        if (!graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get())) {
            throw std::runtime_error("failed to restore decode buffers after superbatch allocation");
        }
    }

    if (sched_created && chonk_pp::enabled() && model.arch == LLM_ARCH_NEMOCHONK) {
        LLAMA_LOG_INFO("%s: NemoChonk superbatch reserved width=%u\n", __func__, pp_superbatch);
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        } else if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                ggml_backend_get_device(backend) == model.dev_output()) {
            // Account for runtime ggml_get_rows(h_nextn_src, h_rows) scratch + allocator overlap (observed +4.125 MiB on RTX 3090 draft ub=256).
            backend_buf_exp_size[i] += GGML_PAD((size_t) n_tokens * model.hparams.n_embd_out() * sizeof(float) * 3 / 2, 262144);
            if (supports_state_row()) {
                backend_buf_exp_size[i] += 128*1024;
            }
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(get_sched_cur());

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::superbatch_width() const {
    if (!pp_superbatch || cparams.embeddings_nextn || cparams.cb_eval || !loras->empty() ||
            std::any_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool x) { return x; })) {
        return 0;
    }
    return pp_superbatch;
}

uint32_t llama_context::moe_cache_graph_limit() const {
    return moe_cache ? moe_cache->max_in_graph_tokens() : 64u;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        clear_decode_slots(DECODE_CLEAR_MEMORY);
        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;
        gf_res_prev_valid = { false, false };
        if (sched_cur && sched_cur != sched.get()) {
            ggml_backend_sched_synchronize(sched_cur);
        }
        sched_cur = sched.get();

        // the memory update graphs use the compute buffer without the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        std::vector<size_t> sizes_prev;
        for (ggml_backend_t backend : backend_ptrs) {
            sizes_prev.push_back(ggml_backend_sched_get_buffer_size(sched.get(), backend));
        }

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }

        // the memory module can raise its worst case with an update
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const size_t size = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            if (size > sizes_prev[i]) {
                backend_buf_exp_size[i] = size;
                LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(backend_buft[i]), size / 1024.0 / 1024.0);
            }
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(get_sched_cur(), t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    if (sched_no_out && (!value || masked)) {
        if (sched_cur == sched_no_out.get()) {
            ggml_backend_sched_synchronize(sched_no_out.get());
        }
        sched_no_out.reset();
        sched_cur = sched.get();
        gf_res_prev_valid = { false, false };
        gf_res_prev_active = nullptr;
    }

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

bool llama_context::set_embeddings_layer_inp_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // only the hyper-connection graphs have an attention input that differs from the layer input
    // NemoChonk always extracts the normalized mixer input (see publish_tap), so it accepts the flag and ignores it
    if (value && model.arch != LLM_ARCH_QWEN4EXP && model.arch != LLM_ARCH_HY_V4_FLASH && model.arch != LLM_ARCH_NEMOCHONK) {
        return false;
    }

    if (cparams.embeddings_layer_inp_attn != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_attn = value;

    return true;
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    clear_decode_slots(DECODE_CLEAR_LORA);
    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

static constexpr const char * decode_clear_names[] = {
    "reserve", "memory", "lora", "training", "lease", "epoch", "realloc", "ineligible", "sampler", "failed",
};

void llama_context::count_decode_clear(decode_clear reason) {
    static_assert(std::size(decode_clear_names) == DECODE_CLEAR_COUNT, "one name per reason");
    if (decode_slots.empty() && !(decode_cacheable && gf_res_prev_active)) {
        return; // nothing is lost
    }
    decode_stats.clears[reason]++;
    if (llama_chonk_profile_enabled()) {
        LLAMA_LOG_INFO("%s: ctx=%p reason=%s parked=%zu\n", __func__, (void *) this, decode_clear_names[reason], decode_slots.size());
    }
}

void llama_context::log_decode_stats() const {
    std::string clears;
    for (int i = 0; i < DECODE_CLEAR_COUNT; ++i) {
        if (decode_stats.clears[i] > 0) {
            clears += std::string(" ") + decode_clear_names[i] + "=" + std::to_string(decode_stats.clears[i]);
        }
    }
    if (decode_stats.hits + decode_stats.misses == 0 && clears.empty()) {
        return;
    }
    LLAMA_LOG_INFO("%s: ctx=%p hits=%llu misses=%llu evicts=%llu clears:%s\n", __func__, (const void *) this,
            (unsigned long long) decode_stats.hits, (unsigned long long) decode_stats.misses,
            (unsigned long long) decode_stats.evicts, clears.empty() ? " none" : clears.c_str());
}

bool llama_context::select_decode_slot(llm_graph_params & params, bool leased) {
    // Keep the original single-entry path for unsupported graphs. In particular
    // never move a scheduler while a prefill lease owns its callbacks.
    const uint64_t epoch = decode_epoch ? decode_epoch() : 0;
    const bool eligible = !graph_reuse_disable && !leased && !cparams.pipeline_parallel &&
            !cparams.training && !cparams.cb_eval && !cparams.moe_random_routing &&
            params.res == gf_res_prev[1].get() && params.ubatch.n_tokens <= moe_cache_graph_limit() &&
            (params.gtype == LLM_GRAPH_TYPE_DEFAULT || params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) &&
            epoch != UINT64_MAX;
    if (epoch != decode_generation || (gf_res_prev_active && !ggml_backend_sched_can_reuse(sched.get()))) {
        LLAMA_LOG_DEBUG("%s: ctx=%p rows=%u epoch=%llu->%llu sched_valid=%d parked=%zu\n", __func__,
                (void *) this, params.ubatch.n_tokens, (unsigned long long) decode_generation,
                (unsigned long long) epoch, ggml_backend_sched_can_reuse(sched.get()), decode_slots.size());
    }
    check_decode_generation(leased, epoch);

    if (!graph_reuse_disable && gf_res_prev_active == params.res && params.res->can_reuse(params)) {
        decode_stats.hits++;
        return true;
    }
    decode_stats.misses += eligible; // until a parked graph matches

    // Both input uploads and graph construction can overwrite the preceding
    // graph's scratch. Also covers consecutive asynchronous llama_decode calls.
    ggml_backend_sched_synchronize(sched.get());
    if (!eligible || !decode_cacheable || gf_res_prev_active != params.res) {
        clear_decode_slots(DECODE_CLEAR_INELIGIBLE);
        decode_cacheable = eligible;
        return false;
    }

    // build_sampling resets the shared chain and binds it to the new graph.
    // Save the outgoing graph's bindings before another build can replace them.
    std::vector<llama_sampler_graph_input> sampler_inputs;
    for (const auto & entry : params.samplers) {
        if (!llama_sampler_save_graph_inputs(entry.second, sampler_inputs)) {
            clear_decode_slots(DECODE_CLEAR_SAMPLER);
            decode_cacheable = eligible;
            return false;
        }
    }
    // A graph built without sampling did not bind the chain, which still points
    // to the inputs of another parked graph.
    const auto & inputs = gf_res_prev[1]->inputs;
    if (std::none_of(inputs.begin(), inputs.end(), [](const llm_graph_input_ptr & input) {
                return dynamic_cast<const llm_graph_input_sampling *>(input.get()) != nullptr;
            })) {
        sampler_inputs.clear();
    }

    // Compare the entire reuse contract (including KV padding, recurrent
    // offsets and sampler outputs), never just the number of rows.
    auto it = std::find_if(decode_slots.begin(), decode_slots.end(), [&](const decode_slot & slot) {
        return ggml_backend_sched_can_reuse(slot.sched.get()) && slot.result->can_reuse(params);
    });
    const bool hit = it != decode_slots.end();
    LLAMA_LOG_DEBUG("%s: ctx=%p rows=%u outputs=%u %s parked=%zu\n", __func__, (void *) this,
            params.ubatch.n_tokens, params.n_outputs, hit ? "restore" : "build", decode_slots.size());
    decode_slot next;
    if (hit) {
        decode_stats.hits++;
        decode_stats.misses--;
        next = std::move(*it);
        decode_slots.erase(it);
    } else {
        // A fresh allocation plan cannot inherit a wider predecessor's offsets.
        // The child references the very same generation-counted buffer pool.
        next.sched.reset(ggml_backend_sched_new_child(sched.get(), backend_ptrs.data(), backend_buft.data(),
                backend_ptrs.size(), sched_params_cur.max_nodes, false, sched_params_cur.op_offload));
        ggml_backend_sched_set_copy_callback(next.sched.get(), sched_copy_experts, this);
        ggml_backend_sched_set_realloc_callback(next.sched.get(), sched_graph_realloc, this);
        if (decode_slots.size() == decode_capacity - 1) {
            decode_stats.evicts++;
            next.result = std::move(decode_slots.front().result);
            decode_slots.erase(decode_slots.begin());
        } else {
            next.result = std::make_unique<llm_graph_result>(params.res->get_max_nodes());
        }
    }
    decode_slots.push_back({std::move(gf_res_prev[1]), std::move(sched), std::move(sampler_inputs)});
    // can_reuse verified chain identity. Restore before set_inputs uploads
    // logit_idxs, which SET_ROWS consumes as destination row numbers.
    for (const auto & binding : next.sampler_inputs) {
        *binding.field = binding.tensor;
    }
    gf_res_prev[1] = std::move(next.result);
    sched = std::move(next.sched);
    sched_cur = sched.get();
    params.res = gf_res_prev[1].get();
    params.sched = sched.get();
    gf_res_prev_active = hit ? params.res : nullptr;
    gf_res_prev_valid[1] = hit;
    return hit;
}

// The output of a sweep over the whole prompt: one row that starts from the saved hidden row and needs no memory.
struct llama_sweep_output_context final : llama_memory_context_i {
    explicit llama_sweep_output_context(const llama_ubatch & last) {
        const uint32_t i = last.n_tokens - 1;
        auto data = std::make_shared<llama_ubatch::data_t>();
        data->token       = { last.token[i] };
        data->pos         = { last.pos[i] };
        data->n_seq_id    = { 1 };
        data->seq_id_data = { last.seq_id[i][0] };
        data->seq_id      = { data->seq_id_data.data() };
        data->seq_id_unq  = data->seq_id_data;
        data->seq_idx.assign(LLAMA_MAX_SEQ, -1);
        data->seq_idx[last.seq_id[i][0]] = 0;
        data->output      = { 1 };
        data->batch_idxs  = { last.data->batch_idxs[i] };
        ubatch.b_equal_seqs = last.b_equal_seqs;
        ubatch.n_tokens = ubatch.n_seq_tokens = ubatch.n_seqs = ubatch.n_seqs_unq = ubatch.n_pos = 1;
        ubatch.token      = data->token.data();
        ubatch.pos        = data->pos.data();
        ubatch.n_seq_id   = data->n_seq_id.data();
        ubatch.seq_id     = data->seq_id.data();
        ubatch.seq_id_unq = data->seq_id_unq.data();
        ubatch.seq_idx    = data->seq_idx.data();
        ubatch.output     = data->output.data();
        ubatch.data       = std::move(data);
    }
    bool next() override { return false; }
    bool apply() override { return true; }
    const llama_ubatch & get_ubatch() const override { return ubatch; }
    llama_memory_status get_status() const override { return LLAMA_MEMORY_STATUS_SUCCESS; }

    llama_ubatch ubatch = {};
};

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret, bool tree, const llama_chonk_proposal * proposal, bool superbatch, const chonk::Dfly21StepState * dfly_step) {
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    const bool is_embd_input      = ubatch.embd != nullptr || ubatch.embd_row != nullptr;
    const bool has_unmasked_nextn = cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;
    const int  res_idx            = (n_outputs > 0 || (has_unmasked_nextn && !is_embd_input)) ? 1 : 0;
    auto * res = gf_res_prev[res_idx].get();
    auto * gf  = res->get_gf();
    ggml_backend_sched_t prev_sched = sched_cur;
    bool sched_no_out_new = false;
    if (res_idx == 0 && !sched_no_out && has_unmasked_nextn && sched_shareable() &&
            model.split_mode() != LLAMA_SPLIT_MODE_TENSOR) {
        if (sched_child || !ctx_children.empty()) {
            sched_sync_family();
        }
        sched_no_out.reset(ggml_backend_sched_new_child(sched.get(),
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                sched_params_cur.max_nodes, sched_params_cur.parallel, sched_params_cur.op_offload));
        ggml_backend_sched_set_copy_callback(sched_no_out.get(), sched_copy_experts, this);
        ggml_backend_sched_set_realloc_callback(sched_no_out.get(), sched_graph_realloc, this);
        sched_no_out_new = true;
    }
    sched_cur = (res_idx == 0 && sched_no_out) ? sched_no_out.get() : sched.get();

    // wait for the previous scheduler before reusing, resetting, or writing inputs into the shared compute buffers
    if (prev_sched && prev_sched != sched_cur) {
        ggml_backend_sched_synchronize(prev_sched);
    }

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    auto gparams = graph_params(res, ubatch, mctx, gtype);
    gparams.cparams.chonk_tree = tree;
    gparams.mtp_proxy = proposal != nullptr;
    gparams.dfly_step = dfly_step;
    if (dfly_step != nullptr) {
        gparams.dfly_active        = true;
        gparams.dfly_need_probs    = dfly_step->need_probs;
        gparams.dfly_sparse        = dfly_step->sparse;
        gparams.dfly_n_draft       = dfly_step->n_draft;
        gparams.dfly_n_kv_pad      = dfly_step->n_kv_pad;
        gparams.dfly_n_hist_bucket = dfly_step->n_hist_bucket;
    }
    if (dynamic_cast<const llama_sweep_output_context *>(mctx)) { gparams.sweep_last = sweep_last; }
    // Zero-row logits still build padded sampler chains. Omit them only from this graph.
    if (superbatch && n_outputs == 0) {
        gparams.samplers.clear();
    }

    // One scheduler invocation owns both banks. Never reuse a graph across
    // lease generations, including on a failed allocation or aborted compute.
    chonk_pp::prefill_guard<llama_moe_cache> lease;
    const int32_t prefill_seq  = (ubatch.n_seqs_unq == 1 && ubatch.n_tokens > 0 && ubatch.seq_id && ubatch.seq_id[0])
        ? (int32_t) ubatch.seq_id[0][0] : -1;
    const int32_t prefill_pos0 = (prefill_seq >= 0 && ubatch.pos) ? (int32_t) ubatch.pos[0] : -1;
    const int32_t prefill_pos1 = (prefill_seq >= 0 && ubatch.pos) ? (int32_t) ubatch.pos[ubatch.n_tokens - 1] + 1 : -1;
    if (sched_cur == sched.get() && moe_cache && gtype == LLM_GRAPH_TYPE_DEFAULT &&
            (model.arch == LLM_ARCH_NEMOCHONK || visit_schedule.is_looped()) &&
            lease.begin(moe_cache.get(), sched.get(), ubatch.n_tokens,
                !cparams.training && !cparams.cb_eval && !cparams.pipeline_parallel && loras->empty() &&
                !cparams.moe_random_routing && ubatch.n_seqs_unq == 1 &&
                (n_outputs <= 1 || cparams.embeddings_nextn),
                prefill_seq, prefill_pos0, prefill_pos1)) {
        gf_res_prev_active = nullptr;
        gf_res_prev_valid = { false, false };
    }

    // the graph is no longer allocated if a context that shares the compute buffers reallocated them
    const bool use_multi_shape = multi_shape && sched_cur == sched.get();
    const bool valid_prev = sched_no_out ? gf_res_prev_valid[res_idx] : (gf_res_prev_active == res);
    const bool reuse = use_multi_shape ? select_decode_slot(gparams, lease.cache != nullptr || superbatch) :
            !graph_reuse_disable && valid_prev && res->can_reuse(gparams) && ggml_backend_sched_can_reuse(sched_cur);
    res = gparams.res;
    if (reuse) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
    } else {
        if (sched_no_out) {
            gf_res_prev_valid[res_idx] = false;
            if (res_idx == 1) {
                gf_res_prev_active = nullptr;
            }
        } else {
            gf_res_prev_valid = { false, false };
            gf_res_prev_active = nullptr;
        }
        res->reset();

        ggml_backend_sched_reset(sched_cur);
        ggml_backend_sched_set_eval_callback(sched_cur, cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        try {
            gf = model.build_graph(gparams);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: failed to build graph: %s\n", __func__, err.what());
            gf = nullptr;
        }

        if (lease.cache && (!gf || !lease.cache->prepare_prefill(gf) ||
                !ggml_backend_sched_alloc_graph(sched_cur, gf))) {
            // No compute has run yet. Rebuild from the same inputs with normal copies.
            lease.finish();
            res->reset();
            ggml_backend_sched_reset(sched_cur);
            try {
                gf = model.build_graph(gparams);
            } catch (const std::exception & err) {
                LLAMA_LOG_ERROR("%s: failed to build fallback graph: %s\n", __func__, err.what());
                gf = nullptr;
            }
        }

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (!lease.cache && !ggml_backend_sched_alloc_graph(sched_cur, gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            clear_decode_slots(DECODE_CLEAR_FAILED);
            // a failed allocation can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
            if (moe_cache) {
                moe_cache->borrow_invalidate();
            }
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        if (sched_no_out_new && backend_buf_exp_size.size() == backend_ptrs.size()) {
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i],
                        ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]));
            }
        }

        // Streamed graphs and partial windows can differ from the reservation probe.
        if (superbatch && ubatch.n_tokens > cparams.n_ubatch && !chonk_attention_on_gpu(sched_cur, gf)) {
            LLAMA_LOG_ERROR("%s: refusing CPU attention in a wide graph\n", __func__);
            clear_decode_slots(DECODE_CLEAR_FAILED); // the allocation can have replaced the shared compute buffers
            gf_res_prev_active = nullptr;
            gf_res_prev_valid = { false, false };
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
        if (use_multi_shape) {
            // A new plan can grow or reset the shared pool. All parked plans
            // belong to the same preceding generation.
            const uint64_t epoch = decode_epoch ? decode_epoch() : 0;
            if (epoch != decode_generation || (!decode_slots.empty() &&
                    !ggml_backend_sched_can_reuse(decode_slots.back().sched.get()))) {
                LLAMA_LOG_DEBUG("%s: ctx=%p rows=%u after alloc epoch=%llu->%llu parked=%zu sched_valid=%d\n",
                        __func__, (void *) this, ubatch.n_tokens, (unsigned long long) decode_generation,
                        (unsigned long long) epoch, decode_slots.size(),
                        !decode_slots.empty() && ggml_backend_sched_can_reuse(decode_slots.back().sched.get()));
                if (!decode_slots.empty()) {
                    count_decode_clear(epoch != decode_generation ? DECODE_CLEAR_EPOCH : DECODE_CLEAR_REALLOC);
                }
                decode_slots.clear();
                decode_generation = epoch;
            }
        }
        gf_res_prev_valid[res_idx] = !lease.cache;
        if (!sched_no_out || res_idx == 1) {
            gf_res_prev_active = lease.cache ? nullptr : res;
        }
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);
        if (res->t_proxy_ids) {
            GGML_ASSERT(proposal && ggml_nbytes(res->t_proxy_ids) == sizeof(proposal->recent));
            ggml_backend_tensor_set(res->t_proxy_ids, proposal->recent, 0, sizeof(proposal->recent));
        }

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    if (lease.cache && !lease.cache->stage_layer(0)) {
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }
    auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (!lease.finish() && status == GGML_STATUS_SUCCESS) {
        status = GGML_STATUS_FAILED;
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        clear_decode_slots(DECODE_CLEAR_FAILED);
        gf_res_prev_active = nullptr;
        gf_res_prev_valid = { false, false };
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (model.arch == LLM_ARCH_HY_V4_FLASH_DFLY) {
        LLAMA_LOG_ERROR("%s: hy_v4_flash_dfly requires a target context and a DFly2.1 draft call\n", __func__);
        return -1;
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(get_sched_cur(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(get_sched_cur(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(get_sched_cur(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if ((model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

void llama_context::drop_swept(llama_seq_id seq_id) {
    if (cparams.n_seq_max == 1) {
        memory->clear(true);
    } else {
        memory->seq_rm(seq_id, -1, -1);
    }
}

// 0 declines before ownership changes, 1 commits the prefix, negative aborts
// without retry. The caller runs any remaining checkpoint rows normally.
int llama_context::process_layer_prompt(llama_memory_context_ptr & tail) {
#ifndef GGML_USE_CUDA
    GGML_UNUSED(tail);
    return 0;
#else
    const auto & batch = balloc->get_batch();
    const auto n = balloc->get_n_tokens();
    const auto outputs = balloc->get_n_outputs();
    const auto & hp = model.hparams;
    const bool unified = chonk_pp::sweep_unified();
    if (!moe_cache || model.arch != LLM_ARCH_NEMOCHONK || hp.n_layer() != 40 ||
            !visit_schedule.trivial() || visit_schedule.size() != hp.n_layer() ||
            hp.n_embd != 3072 || hp.dsv4_hc_mult != 3 || hp.indexer_top_k != 2048 ||
            !model.dual_projections.empty() || model.mtp_hot || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT ||
            cparams.training || !cparams.causal_attn || !cparams.flash_attn || !cparams.offload_kqv ||
            !cparams.fused_top_k_mask || !cparams.op_offload ||
            cparams.pipeline_parallel || cparams.rs_replay || !chonk_pp::sweep_rs_seq_ok(cparams.n_rs_seq, unified) ||
            cparams.moe_random_routing || cparams.cb_eval ||
            !chonk_pp::sweep_nextn(cparams.embeddings_nextn, cparams.embeddings_nextn_dev,
                    chonk_pp::opt_in("CHONK_PP_SINGLE_SWEEP_MTP"), n, cparams.n_batch) || layer_inp_dev ||
            std::any_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool x) { return x; }) ||
            !loras->empty() || batch.embd || !batch.token || outputs > 1 || (outputs && !batch.logits[n-1])) {
        return 0;
    }
    const bool multi_slot = cparams.n_seq_max > 1 && chonk_pp::opt_in("CHONK_MULTI_SLOT_SWEEP");
    const bool wide = chonk_pp::sweep_64k();
    const chonk_pp::sweep_request request = {
        n, cparams.n_seq_max, cparams.n_ctx, cparams.n_ctx_seq, batch.n_seq_id, batch.seq_id, batch.pos, multi_slot, wide,
    };
    if (const char * why = chonk_pp::sweep_declined(request, [&](llama_seq_id s) { return memory->seq_pos_max(s); })) {
        if (multi_slot) { LLAMA_LOG_INFO("single_sweep CHONK_MULTI_SLOT_SWEEP: %s\n", why); }
        return 0;
    }
    const llama_seq_id seq = batch.seq_id[0][0];
    const bool grouped = chonk_pp::grouped_sweep();
    if (grouped && (hp.relu_clamp != 16.0f || cparams.ctx_other)) { return 0; }
    const bool breakdown = chonk_pp::opt_in("CHONK_SWEEP_OP_BREAKDOWN");
    int sample_gdp = -1, sample_mqa = -1;
    int n_mqa = 0;
    for (int il = 0; il < int(hp.n_layer()); ++il) {
        int & sample = hp.is_recr(il) ? sample_gdp : sample_mqa;
        if (il >= 2 && sample < 0) { sample = il; }
        n_mqa += !hp.is_recr(il);
        const auto & l = model.layers[il];
        if (grouped && l.ffn_up_exps) {
            if (!l.ffn_down_exps || !l.hc_moe_read || !l.ffn_norm || !l.ffn_gate_inp ||
                l.ffn_gate_inp->ne[1] != 512 || l.ffn_up_exps->ne[0] != 768 || l.ffn_up_exps->ne[1] != 4096 ||
                l.ffn_down_exps->ne[0] != 4096 || l.ffn_down_exps->ne[1] != 768) { return 0; }
            for (auto * t : {l.ffn_up_exps, l.ffn_down_exps}) {
                if (t->ne[2] != 512 || t->ne[3] != 1 || model.hdmd.rot.count(t) ||
                    model.w_scales.get(t) || model.w_scales.get_input(t)) { return 0; }
            }
        }
        if (cvec->tensor_for(il) || (model.layers[il].ffn_up_exps &&
                (hp.n_expert_used(il) != 10 || hp.n_ff_exp(il) != 4096 || hp.moe_latent_size != 768))) { return 0; }
    }
    if (n_mqa != 8) { return 0; }
    for (const char * key : {"CHONK_SM120_MXFP4_W4A4", "CHONK_SM120_MXFP4_W4A4_PREFILL_MIN"}) {
        const char * v = std::getenv(key);
        if (v && *v && std::strcmp(v, "0")) { return 0; }
    }
    const char * prec = std::getenv("GGML_CUDA_MMQ_PREC");
    if (prec && std::strcmp(prec, "q8")) { return 0; }
    auto * backend = moe_cache->sweep_backend();
    auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(memory.get());
    if (!backend || !mem || !mem->get_mem_idx() || mem->get_kpool()) { return 0; }

    const auto dev = ggml_backend_get_device(backend);
    const bool nextn = cparams.embeddings_nextn_dev;
    if (nextn && (!h_nextn_dev || !h_nextn_backend || h_nextn_dev_dev != dev || h_nextn_dev->ne[0] != hp.n_embd ||
            cparams.embeddings_nextn_masked || cparams.pooling_type != LLAMA_POOLING_TYPE_NONE)) { return 0; }
    size_t avail = 0, total = 0;
    ggml_backend_dev_memory(dev, &avail, &total);
    constexpr uint64_t mb = chonk_pp::mib;
    if (total < 22000*mb || avail > total) { return 0; }
    const bool request_tc = chonk_pp::opt_in("CHONK_SM120A_MXFP4_TC");
    const bool native = request_tc && grouped && ggml_cuda_sweep_sm120a_mxfp4_supported(backend);
    if (request_tc && !native) {
        static const bool reported = [] {
            LLAMA_LOG_INFO("single_sweep CHONK_SM120A_MXFP4_TC requires grouped sweep, fusion and sm_120a build/device, keeping GGML_PREC_Q8\n");
            return true;
        }();
        (void) reported;
    }
    const size_t q8_bytes = ggml_cuda_sweep_q8_bytes(backend);
    const bool mx = q8_bytes && chonk_pp::opt_in("CHONK_PREFILL_Q8_MXFP8_TC");
    const uint64_t cap = total >= 31000*mb ? 30078*mb : q8_bytes ? 18432*mb : 21886*mb;
    // Current use includes resident experts, weights, KV, scheduler and other
    // processes. Do not double charge the two banks carved from that pool.
    if (total-avail > cap) { return 0; }
    const bool wy_v4 = chonk_pp::opt_in("CHONK_GDP3_V4");
    const uint64_t wy_bytes = wy_v4 ? 48ull*1024*1024 : chonk_pp::opt_in("CHONK_GDP3_V3") ? 32ull*1024*1024 : 0;
    const uint64_t fixed = total-avail + chonk_pp::sweep_headroom + q8_bytes + wy_bytes;
    // The graph of a full sweep's output has no layers, so it cannot serve embeddings or layer inputs.
    const bool full_tail = chonk_pp::opt_in("CHONK_SWEEP_FULL_TAIL") && (!outputs || (!cparams.embeddings &&
            std::find(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), true) == cparams.embeddings_layer_inp.end()));
    const bool full_output = full_tail && outputs;
    // Both equal the context parameters without CHONK_SWEEP_UNIFIED=1.
    const uint32_t tile_rows = chonk_pp::sweep_tile(cparams.n_ubatch, unified);
    const uint32_t tile_rs_seq = chonk_pp::sweep_rs_seq(cparams.n_rs_seq, unified);
    const auto plan = chonk_pp::layer_plan::make(n, tile_rows, cap, fixed, outputs != 0, grouped, full_tail, wide);
    if (!plan.width) {
        LLAMA_LOG_WARN("single_sweep declined rows=%u tile=%u fixed=%" PRIu64 " cap=%" PRIu64 "\n",
            n, tile_rows, fixed, cap);
        return 0;
    }

    ggml_context_ptr ctx(ggml_init({8*ggml_tensor_overhead(), nullptr, true}));
    if (!ctx) { return 0; }
    auto * streams = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3, int64_t(plan.width)*3072);
    ggml_set_name(streams, "sweep_streams");
    const auto scratch_bytes = plan.scratch_bytes() + q8_bytes;
    auto * scratch = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, scratch_bytes);
    auto * cells = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, plan.index_rows());
    auto * state = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
    auto * error = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
    llm_sweep_routes routes;
    if (grouped) {
        routes.latent = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 768, plan.width);
        routes.ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 10, plan.width);
        routes.weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 10, plan.width);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(dev)));
    if (!buf || ggml_backend_buffer_get_size(buf.get()) > plan.extra_bytes() + q8_bytes) { return 0; }

    if (full_output && (!sweep_last || ggml_backend_buffer_get_type(buf_sweep_last.get()) != ggml_backend_dev_buffer_type(dev))) {
        clear_decode_slots(DECODE_CLEAR_LEASE); // a parked graph can read the old row
        gf_res_prev_active = nullptr;
        gf_res_prev_valid = { false, false };
        sched_cur = sched.get();
        sweep_last = nullptr;
        buf_sweep_last.reset();
        ctx_sweep_last.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        if (!ctx_sweep_last) { return 0; }
        auto * row = ggml_new_tensor_2d(ctx_sweep_last.get(), GGML_TYPE_F32, 3072, 1);
        ggml_set_name(row, "sweep_last");
        buf_sweep_last.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_sweep_last.get(), ggml_backend_dev_buffer_type(dev)));
        if (!buf_sweep_last) { return 0; }
        sweep_last = row;
    }

    // Recheck device-wide use after allocation, still before cache ownership.
    size_t free_after = 0, total_after = 0;
    ggml_backend_dev_memory(dev, &free_after, &total_after);
    if (total_after != total || free_after > total ||
            total-free_after > cap-chonk_pp::sweep_headroom) { return 0; }

    // The slots of the GDP overlap are optional: without them every layer takes the serial path.
    chonk_pp::gdp_slots gdp_slots;
    ggml_context_ptr gdp_ctx;
    ggml_backend_buffer_ptr gdp_buf;
    llm_graph_result_ptr gdp_res;
    const bool gdp_timing = chonk_pp::opt_in("CHONK_GDP_LAYER_TIMING");
    const bool overlap_v2 = chonk_pp::opt_in("CHONK_GDP_OVERLAP_V2");
    if (overlap_v2 || chonk_pp::opt_in("CHONK_GDP3_STREAM_OVERLAP")) {
        const chonk_pp::gdp_overlap_config config = {
            grouped, hp.ssm_gdp_compact_state,
            chonk_pp::opt_in("CHONK_GDP3_FUSE_CONV_COPY") || chonk_pp::opt_in("CHONK_GDP3_FUSE_NORM") ||
                    chonk_pp::opt_in("CHONK_GDP_CONV_FUSE_V2"),
            chonk_pp::opt_in("CHONK_GDP3_V2") || chonk_pp::opt_in("CHONK_GDP3_V3") || wy_v4, cparams.chonk_tree,
            hp.ssm_d_state, hp.ssm_n_group ? hp.ssm_d_inner/hp.ssm_n_group : 0, hp.ssm_n_group,
            hp.ssm_householder_count, hp.ssm_d_conv,
            tile_rows, tile_rs_seq, mem->get_mem_recr()->stride,
        };
        const char * declined = chonk_pp::gdp_overlap_declined(config);
        if (!declined && !ggml_cuda_sweep_gdp_overlap_supported(backend)) { declined = "needs the CUDA MMA kernel"; }
        if (!declined && !chonk_pp::gdp_overlap_fits(plan.extra_bytes(), plan.physical, cap, fixed)) {
            declined = "the slots do not fit";
        }
        if (!declined) {
            gdp_ctx.reset(ggml_init({5*ggml_tensor_overhead(), nullptr, true}));
            if (gdp_ctx) {
                gdp_slots = chonk_pp::gdp_slots::make(gdp_ctx.get(), plan.physical);
                gdp_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(gdp_ctx.get(), ggml_backend_dev_buffer_type(dev)));
            }
            ggml_backend_dev_memory(dev, &free_after, &total_after);
            if (!gdp_buf || total_after != total || free_after > total ||
                    total-free_after > cap-chonk_pp::sweep_headroom) {
                declined = "the slots could not be allocated";
                gdp_buf.reset();
                gdp_slots = {};
            } else {
                gdp_res.reset(new llm_graph_result(graph_max_nodes()));
            }
        }
        if (declined) { LLAMA_LOG_WARN("single_sweep CHONK_GDP3_STREAM_OVERLAP ignored: %s\n", declined); }
    }
    const size_t gdp_bytes = gdp_buf ? ggml_backend_buffer_get_size(gdp_buf.get()) : 0;

    // The output of the shared FFN and the scratch arena of its stream are optional in the same way.
    ggml_context_ptr shared_ctx;
    ggml_backend_buffer_ptr shared_buf;
    ggml_tensor * shared_out = nullptr, * shared_arena = nullptr;
    if (chonk_pp::opt_in("CHONK_SWEEP_SHARED_OVERLAP")) {
        const char * declined = grouped ? nullptr : "needs the grouped sweep";
        for (int i = 0; i < int(hp.n_layer()) && !declined; ++i) {
            const auto & l = model.layers[i];
            if (l.ffn_up_exps && (!l.hc_ffn_read || !l.ffn_up_shexp || !l.ffn_down_shexp ||
                    !ggml_is_quantized(l.ffn_up_shexp->type) || !ggml_is_quantized(l.ffn_down_shexp->type))) {
                declined = "needs quantized shared experts";
            }
        }
        if (!declined && !chonk_pp::shared_overlap_fits(plan.extra_bytes() + gdp_bytes, plan.width, cap, fixed)) {
            declined = "the buffer does not fit";
        }
        if (!declined) {
            shared_ctx.reset(ggml_init({2*ggml_tensor_overhead(), nullptr, true}));
            if (shared_ctx) {
                shared_out = ggml_new_tensor_2d(shared_ctx.get(), GGML_TYPE_F32, 3072, plan.width);
                shared_arena = ggml_new_tensor_1d(shared_ctx.get(), GGML_TYPE_I8, chonk_pp::shared_scratch);
                shared_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(shared_ctx.get(), ggml_backend_dev_buffer_type(dev)));
            }
            ggml_backend_dev_memory(dev, &free_after, &total_after);
            if (!shared_buf || total_after != total || free_after > total ||
                    total-free_after > cap-chonk_pp::sweep_headroom) {
                declined = "the buffer could not be allocated";
                shared_buf.reset();
            }
        }
        if (declined) { LLAMA_LOG_WARN("single_sweep CHONK_SWEEP_SHARED_OVERLAP ignored: %s\n", declined); }
    }
    const size_t shared_bytes = shared_buf ? ggml_backend_buffer_get_size(shared_buf.get()) : 0;

    // Prepare KV and indexer ownership once. Each tile keeps its own padded
    // prefix length and cell indices. The GDP head is stationary in one slot.
    balloc->split_reset();
    std::vector<llama_ubatch> batches;
    for (uint32_t w = 0; w < plan.rows; w += plan.width) {
        for (uint32_t i = 0; i < plan.tiles(w); ++i) {
            auto r = plan.tile(i, w);
            auto ub = balloc->split_equal(r.count, true, 0);
            if (ub.n_tokens != r.count || ub.n_seqs != 1 || ub.attn_scope || ub.pos[0] != int(r.start)) {
                return 0;
            }
            batches.emplace_back(std::move(ub));
        }
    }
    if (plan.tail) {
        auto ub = balloc->split_equal(plan.tail, true, 0);
        if (ub.n_tokens != plan.tail || ub.attn_scope) { return 0; }
        batches.emplace_back(std::move(ub));
    }
    auto slots = mem->get_mem_attn()->prepare(batches);
    if (slots.size() != batches.size()) { return 0; }
    std::vector<llama_memory_context_ptr> tiles;
    chonk_pp::sweep_cells place;
    for (size_t i = 0; i < slots.size(); ++i) {
        auto & s = slots[i];
        // One stream per sequence, or the single stream of a unified cache.
        if (s.strm.size() != 1 || !place.add(s.strm[0], cparams.kv_unified ? 0 : seq, s.is_contiguous(), s.idxs[0][0],
                batches[i].pos[0], batches[i].n_tokens, mem->get_mem_attn()->get_size(), multi_slot)) { return 0; }
        llama_kv_cache::slot_info_vec_t one{s};
        tiles.emplace_back(new llama_memory_hybrid_idx_context(mem, one, one, {batches[i]}));
    }
    if ((multi_slot || wide) && !place.fits(mem->get_mem_attn()->get_n_kv(slots[0]), wide)) {
        LLAMA_LOG_INFO("single_sweep %s: too many KV cells in use before or behind the prompt\n",
                wide ? "CHONK_SWEEP_64K" : "CHONK_MULTI_SLOT_SWEEP");
        return 0;
    }
    if (!mem->get_mem_recr()->prepare(batches)) { return 0; }

    // The sweep resets this scheduler and its graph arena, and takes the compute buffers that parked graphs share.
    clear_decode_slots(DECODE_CLEAR_LEASE);
    GGML_ASSERT(decode_slots.empty());

    auto * res = get_gf_res_prev();
    bool leased = false, applied = false, arena = false;
    std::vector<int64_t> indices(plan.index_rows());
    for (uint32_t i = 0; i < plan.rows; ++i) { indices[i] = place.cell(i); }
    int32_t state_id = 0, invalid = 0;
    size_t h2d = 0, d2d = 0, launches = 0;
    double ms[GGML_SWEEP_STAGES] = {}, alloc_ms = 0, build_ms = 0, restore_ms = 0;
    ggml_sweep_timer * timer = nullptr;
    uint32_t builds = 0, grouped_layers = 0;
    size_t peak = 0, dispatched = 0;
    ggml_sweep_copies copies{};
    size_t quant_hits = 0, tc_launches = 0, tc_weights = 0;
    bool sampling = false;
    ggml_sweep_gdp * gdp_stream = nullptr;
    ggml_sweep_side * side = nullptr;
    double side_ms = 0;
    size_t side_peak = 0;
    auto close = [&]() {
        if (sampling) { ggml_cuda_sweep_sample_end(-1, 0, ""); sampling = false; }
        bool joined = ggml_cuda_sweep_side_free(side, &side_ms, &side_peak);
        side = nullptr;
        joined &= ggml_cuda_sweep_gdp_free(gdp_stream);
        gdp_stream = nullptr;
        ggml_backend_sched_synchronize(sched.get());
        ggml_backend_sched_sweep_copies(sched.get(), nullptr);
        const bool timed = !timer || ggml_cuda_sweep_timer_end(timer, ms);
        timer = nullptr;
        const auto restore = ggml_time_us();
        const bool ok = !leased || moe_cache->end_single_sweep_prefill(h2d, d2d);
        restore_ms += (ggml_time_us()-restore)/1000.0;
        size_t bytes = 0, calls = 0;
        if (arena) { ggml_cuda_sweep_q8_stats(&quant_hits, &tc_launches, &tc_weights); }
        const bool empty = !arena || ggml_cuda_sweep_end(backend, &bytes, &calls);
        arena = false;
        peak = std::max(peak, bytes);
        dispatched += calls;
        leased = false;
        ggml_backend_sched_reset(sched.get());
        res->reset();
        if (gdp_res) { gdp_res->reset(); }
        gf_res_prev_active = nullptr;
        gf_res_prev_valid = { false, false };
        sched_cur = sched.get();
        return ok && empty && timed && joined;
    };
    auto fail = [&](int il, size_t tile, bool cancelled = false) {
        close();
        if (applied) {
            drop_swept(seq);
            LLAMA_LOG_ERROR("single_sweep %s layer=%d tile=%zu, invalidated fresh sequence\n",
                    cancelled ? "cancelled" : "aborted", il, tile);
        }
        return chonk_pp::sweep_stopped(cancelled, applied);
    };
    // After the visits of the layers, one more pass over the streams writes the rows of the MTP drafter and the row of the output.
    const int n_stage = int(visit_schedule.size()) + int(nextn || full_output);
    size_t first = 0;
    int il = -1, phys = -1; // of the stage: KV slot, and layer of the weights and hparams
    uint32_t count = 0, fa = 0, indexer = 0, mmq = 0, gdp = 0, hc_fused = 0, gdp_overlapped = 0, shared_launches = 0;

    // One GDP pass of the window at row w with the kernel on gdp_stream, see chonk-prefill.h. On false, `at` is
    // the failed tile.
    struct gdp_graph {
        llm_graph_result * res;
        chonk_pp::gdp_stage stage;
        ggml_cgraph * gf = nullptr;
        chonk_pp::sweep_views views;
        chonk_pp::gdp_slot_views slots;
        uint32_t rows = 0; // of the held graph, 0 without one
    };
    auto overlap_pass = [&](uint32_t w, uint32_t nt, bool split, bool sampled, size_t & at, bool & cancelled) {
        auto * states = static_cast<llama_memory_hybrid_idx_context *>(tiles[first].get())->get_recr()->get_s_l(il);
        const auto builds_before = builds;
        int router_cut = 0, held_cut = 0;
        unsigned cuts = 0;
        gdp_graph pre{res, chonk_pp::GDP_STAGE_PRE}, post{gdp_res.get(), chonk_pp::GDP_STAGE_POST};
        auto launch = [&](gdp_graph & g, uint32_t i, int slot) {
            at = first+i;
            auto * m = static_cast<llama_memory_hybrid_idx_context *>(tiles[at].get());
            const auto & ub = m->get_ubatch();
            const auto offset = plan.tile(i,w).start-w;
            const bool held = g.rows == ub.n_tokens;
            if (held) {
                if (!g.views.bind(offset)) { return false; }
                g.slots.bind(slot);
            } else {
                const auto before = ggml_time_us();
                const bool first_stage = g.stage == chonk_pp::GDP_STAGE_PRE;
                g.rows = 0;
                ggml_backend_sched_reset(sched.get());
                g.res->reset();
                auto params = graph_params(g.res, ub, m, LLM_GRAPH_TYPE_DEFAULT);
                params.samplers.clear();
                params.n_outputs = 0;
                params.cparams.fused_kv_rows = false;
                params.cparams.n_rs_seq = tile_rs_seq;
                params.sweep_streams = streams;
                params.sweep_layer = il;
                params.sweep_offset = offset;
                params.sweep_cells = cells;
                params.sweep_state = state;
                params.sweep_gdp = {gdp_slots, slot, g.stage};
                if (split && first_stage) { params.routes = routes; }
                auto * gf = g.gf = model.build_graph(params);
                build_ms += (ggml_time_us() - before)/1000.0;
                ++builds;
                if (!gf || m->get_recr()->get_head() != uint32_t(state_id)) { return false; }
                for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
                    auto * node = ggml_graph_node(gf, k);
                    if (node->op == GGML_OP_CUSTOM) {
                        if (!ggml_backend_supports_op(backend, node)) { return false; }
                        ggml_backend_sched_set_tensor_backend(sched.get(), node, backend);
                    }
                    if (node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_FLASH_ATTN_EXT ||
                        node->op == GGML_OP_GATED_DELTA_NET) { return false; }
                }
                // The first tile of the prompt has to clear the state before the kernel reads it.
                const bool clears = first_stage && ub.pos[0] == 0;
                chonk_pp::gdp_graph_sources sources;
                sources.take(gf);
                if (chonk_pp::gdp_clears_state(gf, states, state_id) != clears || !chonk_pp::hc_ordered(gf, streams) ||
                        !chonk_pp::gdp_stage_ordered(gf, g.stage, streams, states, gdp_slots, slot) ||
                        !ggml_backend_sched_alloc_graph(sched.get(), gf)) { return false; }
                for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
                    auto * node = ggml_graph_node(gf, k);
                    if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(node) || chonk_pp::gdp_view_op(node)) { continue; }
                    if (ggml_backend_sched_get_tensor_backend(sched.get(), node) != backend) {
                        LLAMA_LOG_ERROR("single_sweep unexpected placement: %s %s\n", node->name, ggml_op_name(node->op));
                        return false;
                    }
                }
                if (!clears && i+1 < nt && ggml_backend_sched_get_n_splits(sched.get()) == 1 && sources.unchanged(gf) &&
                        g.views.capture(gf, streams, routes.latent, routes.ids, routes.weights, offset, ub.n_tokens) &&
                        g.slots.capture(gf, gdp_slots, slot)) {
                    g.rows = ub.n_tokens;
                }
                alloc_ms += (ggml_time_us()-before)/1000.0;
            }
            cancelled = abort_callback && abort_callback(abort_callback_data);
            if (cancelled) { return false; }
            // Submit the router tail after ready and before any POST can reuse
            // this graph's scratch. Only held single-split graphs bypass the scheduler.
            if (g.stage == chonk_pp::GDP_STAGE_PRE) {
                if (!held) {
                    held_cut = g.rows && split && overlap_v2 ? chonk_pp::gdp_router_cut(g.gf, gdp_slots, states) : 0;
                }
                router_cut = held ? held_cut : 0;
            }
            const auto status = router_cut ? ggml_backend_sweep_range(backend, g.gf, 0, router_cut) :
                                held ? ggml_backend_graph_compute_async(backend, g.gf) : graph_compute(g.gf, true);
            cancelled = status == GGML_STATUS_ABORTED;
            if (status != GGML_STATUS_SUCCESS) { return false; }
            ++count;
            hc_fused += g.res->sweep_hc;
            return true;
        };
        chonk_pp::gdp_overlap_ops ops;
        ops.begin = [&](uint32_t i) {
            at = first+i;
            if (!sampled || (at != 0 && (w + plan.width < plan.rows || i+1 != nt))) { return true; }
            return sampling = ggml_cuda_sweep_sample_begin(backend);
        };
        ops.end = [&](uint32_t i) {
            if (!sampling) { return true; }
            sampling = false;
            // One step of the loop: this tile on the second stream, the output stage of the previous tile and, in the
            // last step, also of this one.
            return ggml_cuda_sweep_sample_end(il, first+i, "gdp_overlap");
        };
        ops.pre  = [&](uint32_t i, int slot) { return launch(pre, i, slot); };
        ops.post = [&](uint32_t i, int slot) { return launch(post, i, slot); };
        ops.ready = [&](int slot) { return ggml_cuda_sweep_gdp_ready(gdp_stream, slot); };
        ops.wait  = [&](int slot) { return ggml_cuda_sweep_gdp_wait(gdp_stream, slot); };
        ops.gdp = [&](uint32_t i, int slot) {
            const int64_t rows = plan.tile(i,w).count;
            auto * conv = chonk_pp::gdp_slots::data(gdp_slots.conv, slot);
            const ggml_sweep_gdp_tile tile = {
                conv, conv + chonk_pp::gdp_qk*rows, conv + chonk_pp::gdp_qk*(1 + 3)*rows,
                chonk_pp::gdp_slots::data(gdp_slots.g, slot), chonk_pp::gdp_slots::data(gdp_slots.beta, slot),
                chonk_pp::gdp_slots::data(gdp_slots.out, slot),
                reinterpret_cast<float *>(static_cast<char *>(states->data) + state_id*states->nb[1]), int(rows),
            };
            if (!ggml_cuda_sweep_gdp_launch(gdp_stream, slot, &tile)) { return false; }
            ++gdp;
            ++gdp_overlapped;
            if (router_cut) {
                const auto status = ggml_backend_sweep_range(backend, pre.gf, router_cut, ggml_graph_n_nodes(pre.gf));
                ++cuts;
                router_cut = 0;
                cancelled = status == GGML_STATUS_ABORTED;
                if (status != GGML_STATUS_SUCCESS) { return false; }
            }
            return true;
        };
        if (!chonk_pp::gdp_overlap_run(nt, ops)) { return false; }
        if (gdp_timing) { ggml_cuda_sweep_gdp_label(timer, il, split, nt, builds-builds_before, cuts); }
        return true;
    };
    // The shared FFN of the window at row w on the side stream, see chonk-prefill.h. The backend stream must not touch
    // the scheduler's compute buffer until it waited for the stage.
    auto shared_pass = [&](uint32_t w, uint32_t nt, size_t & at, bool & cancelled) {
        struct entered {
            ggml_sweep_side * p;
            explicit entered(ggml_sweep_side * s) : p(ggml_cuda_sweep_side_enter(s) ? s : nullptr) {}
            ~entered() { if (p) { ggml_cuda_sweep_side_leave(p); } }
        };
        if (!ggml_cuda_sweep_side_ready(side)) { return false; }
        ggml_cgraph * gf = nullptr;
        chonk_pp::sweep_views views;
        uint32_t held = 0;
        size_t compute_bytes = 0;
        for (uint32_t i = 0; i < nt; ++i) {
            at = first+i;
            auto * m = static_cast<llama_memory_hybrid_idx_context *>(tiles[at].get());
            const auto & ub = m->get_ubatch();
            const auto offset = plan.tile(i,w).start-w;
            if (gf && held == ub.n_tokens) {
                if (!views.bind(offset)) { return false; }
            } else {
                const auto before = ggml_time_us();
                ggml_backend_sched_reset(sched.get());
                res->reset();
                auto params = graph_params(res, ub, m, LLM_GRAPH_TYPE_DEFAULT);
                params.samplers.clear();
                params.n_outputs = 0;
                params.cparams.n_rs_seq = tile_rs_seq;
                params.sweep_streams = streams;
                params.sweep_layer = il;
                params.sweep_offset = offset;
                params.routes = routes;
                params.routes.shared = shared_out;
                params.routes.side = true;
                gf = model.build_graph(params);
                build_ms += (ggml_time_us() - before)/1000.0;
                ++builds;
                if (!gf) { return false; }
                for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
                    auto * node = ggml_graph_node(gf, k);
                    if (node->op == GGML_OP_CUSTOM) {
                        if (!ggml_backend_supports_op(backend, node)) { return false; }
                        ggml_backend_sched_set_tensor_backend(sched.get(), node, backend);
                    }
                }
                if (!chonk_pp::shared_stage_ordered(gf, true, streams, routes.latent, routes.ids, routes.weights,
                            shared_out, offset, ub.n_tokens) || !ggml_backend_sched_alloc_graph(sched.get(), gf) ||
                        ggml_backend_sched_get_n_splits(sched.get()) != 1) { return false; }
                for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
                    auto * node = ggml_graph_node(gf, k);
                    if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(node) || chonk_pp::gdp_view_op(node)) { continue; }
                    if (ggml_backend_sched_get_tensor_backend(sched.get(), node) != backend) {
                        LLAMA_LOG_ERROR("single_sweep unexpected placement: %s %s\n", node->name, ggml_op_name(node->op));
                        return false;
                    }
                }
                // The scheduler only drains the backend stream before it replaces its buffer. The first tile is the
                // widest one, so later tiles never need that while the side stream runs.
                const size_t bytes = ggml_backend_sched_get_buffer_size(sched.get(), backend);
                if (i && bytes != compute_bytes) { return false; }
                compute_bytes = bytes;
                held = i+1 < nt && views.capture(gf, streams, routes.latent, routes.ids, routes.weights, offset,
                        ub.n_tokens, shared_out) ? ub.n_tokens : 0;
                alloc_ms += (ggml_time_us()-before)/1000.0;
            }
            cancelled = abort_callback && abort_callback(abort_callback_data);
            if (cancelled) { return false; }
            ggml_status status = GGML_STATUS_FAILED;
            {
                entered on_side(side);
                if (on_side.p) { status = graph_compute(gf, true); }
            }
            cancelled = status == GGML_STATUS_ABORTED;
            if (status != GGML_STATUS_SUCCESS) { return false; }
            ++count;
            ++shared_launches;
            hc_fused += res->sweep_hc;
        }
        return ggml_cuda_sweep_side_done(side);
    };
    const size_t sparse_before = ggml_cuda_sparse_fa_launch_count();
    const size_t v4_before = wy_v4 ? ggml_cuda_gdp_v4_launch_count() : 0;
    const size_t mma_before = ggml_cuda_gdp_mma_launch_count();
    const int64_t start = ggml_time_us();
    try {
        for (uint32_t w = 0; w < plan.rows; w += plan.width) {
            const auto nt = plan.tiles(w);
            const auto width = std::min(plan.rows-w, plan.width);
            leased = moe_cache->begin_single_sweep_prefill(sched.get(), width, grouped ? 1 : nt);
            if (!leased) { return fail(-1, first); }
            arena = ggml_cuda_sweep_begin(backend, scratch->data, scratch_bytes);
            if (!arena) { return fail(-1, first); }
            // Check each scheduled graph against the existing compute allocation.
            ggml_backend_sched_sweep_copies(sched.get(), &copies);
            gf_res_prev_active = nullptr;
            gf_res_prev_valid = { false, false };
            sched_cur = sched.get();
            for (uint32_t i = 0; i < nt; ++i) {
                applied = true;
                if (!tiles[first+i]->apply()) { return fail(-1, first+i); }
            }
            auto * rc = static_cast<llama_memory_hybrid_idx_context *>(tiles[first].get())->get_recr();
            if (rc->get_n_rs() != 1 || rc->s_copy(0) != int(rc->get_head())) { return fail(-1, first); }
            state_id = rc->get_head();
            if (multi_slot) {
                // The sweep replaces this row, so no other sequence may share it.
                const auto & owners = mem->get_mem_recr()->cells;
                if (state_id < 0 || size_t(state_id) >= owners.size() || owners[state_id].seq_id.size() != 1 ||
                        !owners[state_id].has_seq_id(seq)) { return fail(-1, first); }
            }
            if (shared_buf) {
                side = ggml_cuda_sweep_side_new(backend, shared_arena->data, ggml_nbytes(shared_arena));
                if (!side) { LLAMA_LOG_WARN("single_sweep shared overlap: no side stream, keeping the serial path\n"); }
            }
            if (gdp_buf && nt >= 2) {
                gdp_stream = ggml_cuda_sweep_gdp_new(backend);
                if (!gdp_stream) { LLAMA_LOG_WARN("single_sweep GDP overlap: no second stream, keeping the serial path\n"); }
            }
            const auto overlaps = [&](bool split) {
                const auto & l = model.layers[phys];
                const auto * s = rc->get_s_l(il);
                return gdp_stream && (split || !l.hc_moe_read) &&
                       l.ssm_conv1d->type == GGML_TYPE_F32 && ggml_is_contiguous(l.ssm_conv1d) &&
                       s->type == GGML_TYPE_F32 && s->ne[0] == chonk_pp::gdp_state && s->buffer &&
                       ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(s->buffer));
            };
            timer = ggml_cuda_sweep_timer_new(backend);
            if (!timer || !moe_cache->prime_single_sweep()) { return fail(-1, first); }
            // These sources outlive the window drain. Every tile reads a device
            // view of the validated contiguous KV range or the stationary cell.
            ggml_backend_tensor_set_async(backend, cells, indices.data(), 0, plan.rows*sizeof(int64_t));
            ggml_backend_tensor_set_async(backend, state, &state_id, 0, sizeof(state_id));
            ggml_backend_tensor_set_async(backend, error, &invalid, 0, sizeof(invalid));
            for (int visit = -1; visit < n_stage; ++visit) {
                const auto at_visit = chonk_pp::sweep_stage_at(visit_schedule, visit);
                il   = at_visit.il;
                phys = at_visit.phys;
                if (q8_bytes) { ggml_cuda_sweep_q8_layer(); }
                const bool head = at_visit.head;
                if (head && w == 0 && ev_h_nextn_read_recorded) {
                    // do not overwrite rows the drafter has not consumed yet, decode() records the write
                    ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
                }
                const bool routed = phys >= 0 && model.layers[phys].ffn_up_exps;
                const bool split = grouped && routed;
                if (routed && !split && !moe_cache->wait_single_sweep(il)) { return fail(il, first); }
                const bool sampled = breakdown && il >= 0 && (il == sample_gdp || il == sample_mqa);
                for (int pass = 0; pass <= int(split); ++pass) {
                    const bool join = pass != 0;
                    const bool attn = phys >= 0 && !join && !hp.is_recr(phys);
                    if (join) {
                        const void * up = nullptr, * down = nullptr;
                        if (!ggml_cuda_sweep_stamp(timer, GGML_SWEEP_ROUTED)) { return fail(il, first); }
                        if (side) {
                            size_t at = first;
                            bool cancelled = false;
                            if (!shared_pass(w, nt, at, cancelled)) { return fail(il, at, cancelled); }
                        }
                        if (!moe_cache->wait_single_sweep(il) ||
                            !moe_cache->sweep_weights(il, up, down)) { return fail(il, first); }
                        const bool sample = sampled && (w == 0 || w + width == plan.rows);
                        if (sample && !(sampling = ggml_cuda_sweep_sample_begin(backend))) { return fail(il, first); }
                        if (!ggml_cuda_sweep_grouped(backend, up, down, static_cast<float *>(routes.latent->data),
                                static_cast<int *>(routes.ids->data), static_cast<float *>(routes.weights->data),
                                width, native, static_cast<int *>(error->data), &launches) ||
                            !moe_cache->consume_single_sweep(il) || !ggml_cuda_sweep_stamp(timer, GGML_SWEEP_ROUTED)) {
                            return fail(il, first);
                        }
                        if (sample) {
                            sampling = false;
                            if (!ggml_cuda_sweep_sample_end(il, first, "routed")) { return fail(il, first); }
                        }
                        ++grouped_layers;
                    }
                    const int stage = il < 0 ? GGML_SWEEP_EMBED : join || head ? GGML_SWEEP_SHARED :
                                      attn ? GGML_SWEEP_MQA : GGML_SWEEP_GDP;
                    if (!ggml_cuda_sweep_stamp(timer, stage)) { return fail(il, first); }
                    // Before the join is built: it reuses the compute buffer of the side stage.
                    const bool overlapped = join && side;
                    if (overlapped && !ggml_cuda_sweep_side_wait(side)) { return fail(il, first); }
                    if (stage == GGML_SWEEP_GDP && overlaps(split)) {
                        size_t at = first;
                        bool cancelled = false;
                        if (!overlap_pass(w, nt, split, sampled, at, cancelled)) { return fail(il, at, cancelled); }
                        // The last output stage waited for the last kernel, so this covers both streams.
                        if (!ggml_cuda_sweep_stamp(timer, stage)) { return fail(il, first); }
                        continue;
                    }
                    ggml_cgraph * gf = nullptr;
                    chonk_pp::sweep_views views;
                    uint32_t prev_rows = 0;
                    int pairs = 0, scores = 0, masks = 0, flash = 0, recurrent = 0, causal = 0, hc_ops = 0;
                    for (uint32_t i = 0; i < nt; ++i) {
                        const size_t it = first+i;
                        const bool last = full_output && it+1 == tiles.size();
                        if (head && !nextn && !last) { continue; }
                        auto * m = static_cast<llama_memory_hybrid_idx_context *>(tiles[it].get());
                        const auto & ub = m->get_ubatch();
                        // MQA prefix lengths change per tile. GDP tile zero also
                        // has a distinct history clear. Reuse only one CUDA split
                        // with no host inputs or changing state addresses.
                        const auto offset = plan.tile(i,w).start-w;
                        if (gf && prev_rows == ub.n_tokens) {
                            if (!views.bind(offset)) { return fail(il, it); }
                        } else {
                            const auto before = ggml_time_us();
                            ggml_backend_sched_reset(sched.get());
                            res->reset();
                            auto params = graph_params(res, ub, m, LLM_GRAPH_TYPE_DEFAULT);
                            params.samplers.clear();
                            params.n_outputs = 0;
                            params.cparams.fused_kv_rows = false;
                            params.cparams.n_rs_seq = tile_rs_seq;
                            params.sweep_streams = streams;
                            params.sweep_layer = il;
                            params.sweep_offset = offset;
                            params.sweep_cells = cells;
                            params.sweep_state = state;
                            params.sweep_first = place.first;
                            params.sweep_shift = place.stream*place.size;
                            if (head && last) { params.sweep_last = sweep_last; }
                            if (split) {
                                params.routes = routes;
                                params.routes.join = join;
                                if (overlapped) { params.routes.shared = shared_out; }
                            }
                            gf = model.build_graph(params);
                            // alloc_ms includes scheduler waits. Time host graph construction separately.
                            build_ms += (ggml_time_us() - before)/1000.0;
                            ++builds;
                            if (!gf) { return fail(il, it); }
                            pairs = scores = masks = flash = recurrent = causal = 0;
                            hc_ops = res->sweep_hc;
                            for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
                                auto * node = ggml_graph_node(gf, k);
                                if ((il < 0 && node->op == GGML_OP_REPEAT) || node->op == GGML_OP_CUSTOM) {
                                    if (!ggml_backend_supports_op(backend, node)) { return fail(il, it); }
                                    ggml_backend_sched_set_tensor_backend(sched.get(), node, backend);
                                }
                                if (node->op == GGML_OP_MUL_MAT_ID) {
                                    if (node->src[0]->type != GGML_TYPE_MXFP4 ||
                                            std::strncmp(node->src[0]->name, "prefill.", 8) ||
                                            !ggml_prec_set_src(node, GGML_PREC_Q8, 1)) { return fail(il, it); }
                                    ++pairs;
                                }
                                scores += node->op == GGML_OP_LIGHTNING_INDEXER;
                                masks += node->op == GGML_OP_TOP_K_MASK;
                                if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[8]) {
                                    if (!ggml_backend_supports_op(backend, node)) { return fail(il, it); }
                                    ggml_backend_sched_set_tensor_backend(sched.get(), node, backend);
                                    ++masks;
                                }
                                flash += node->op == GGML_OP_FLASH_ATTN_EXT;
                                recurrent += node->op == GGML_OP_GATED_DELTA_NET;
                                causal += node->op == GGML_OP_CUSTOM && !std::strcmp(node->name, "chonk_sweep_causal");
                            }
                            const bool sparse = attn && m->get_attn()->get_n_kv() > 2048;
                            if (pairs != 2*int(routed && !split) || scores != int(sparse) || masks != scores ||
                                    flash != int(attn) || causal != flash || recurrent != int(il >= 0 && !attn && !join && !head) ||
                                    !chonk_pp::hc_ordered(gf, streams) ||
                                    (overlapped && !chonk_pp::shared_stage_ordered(gf, false, streams, routes.latent, routes.ids,
                                            routes.weights, shared_out, offset, ub.n_tokens)) ||
                                    !ggml_backend_sched_alloc_graph(sched.get(), gf)) {
                                return fail(il, it);
                            }
                            // Check every scheduled tile, including partial tiles after replanning.
                            for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
                                auto * node = ggml_graph_node(gf, k);
                                if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_is_empty(node) ||
                                        node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                                        node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_PERMUTE ||
                                        (il < 0 && node->op == GGML_OP_GET_ROWS)) { continue; }
                                if (ggml_backend_sched_get_tensor_backend(sched.get(), node) != backend) {
                                    LLAMA_LOG_ERROR("single_sweep unexpected placement: %s %s\n", node->name, ggml_op_name(node->op));
                                    return fail(il, it);
                                }
                            }
                            prev_rows = 0;
                            if (!attn && !head && il >= 0 && (join || w || i) && i+1 < nt &&
                                ggml_backend_sched_get_n_splits(sched.get()) == 1 &&
                                views.capture(gf, streams, routes.latent, routes.ids, routes.weights, offset, ub.n_tokens, shared_out)) {
                                prev_rows = ub.n_tokens;
                            }
                            alloc_ms += (ggml_time_us()-before)/1000.0;
                        }
                        if (il < 0) { res->set_inputs(&ub); }
                        if (sampled && (it == 0 || (w + width == plan.rows && i+1 == nt))) {
                            sampling = ggml_cuda_sweep_sample_begin(backend);
                            if (!sampling) { return fail(il, it); }
                        }
                        if (abort_callback && abort_callback(abort_callback_data)) { return fail(il, it, true); }
                        const auto status = graph_compute(gf, true);
                        if (status == GGML_STATUS_ABORTED) { return fail(il, it, true); }
                        if (status != GGML_STATUS_SUCCESS ||
                            (routed && !split && !moe_cache->consume_single_sweep(il))) { return fail(il, it); }
                        if (sampling) {
                            sampling = false;
                            if (!ggml_cuda_sweep_sample_end(il, it, attn ? "mqa" : join ? "join" : "gdp")) { return fail(il, it); }
                        }
                        ++count;
                        fa += flash;
                        indexer += scores;
                        mmq += pairs;
                        gdp += recurrent;
                        hc_fused += hc_ops;
                    }
                    if (!ggml_cuda_sweep_stamp(timer, stage)) { return fail(il, first); }
                }
            }
            il = n_stage;
            first += nt;
            const bool drained = close();
            ggml_backend_dev_memory(dev, &free_after, &total_after);
            ggml_backend_tensor_get(error, &invalid, 0, sizeof(invalid));
            if (!drained || invalid || dispatched != mmq+launches || total_after != total ||
                    free_after > total || total-free_after > cap) { return fail(il, first); }
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("single_sweep exception: %s\n", e.what());
        return fail(il, first);
    }
    if (plan.tail) { tail = std::move(tiles.back()); }
    if (full_output) { tail.reset(new llama_sweep_output_context(tiles.back()->get_ubatch())); }
    LLAMA_LOG_WARN("single_sweep rows=%u width=%u tile=%u tail=%u graphs=%u cuda_fa=%u cuda_indexer=%u "
        "cuda_gdp=%u q8_routed_nodes=%u q8_dispatches=%zu mxfp4_tc_dispatches=%zu scratch_peak=%zu device_used_at_drain=%zu scheduler_weights=%zu ordinary_experts=%zu budget=%" PRIu64 " cap=%" PRIu64 " prefix_ms=%.3f "
        "grouped=%d grouped_layers=%u builds=%u embed_ms=%.3f mixer_ms=%.3f routed_ms=%.3f shared_ms=%.3f alloc_ms=%.3f "
        "restore_ms=%.3f h2d_bytes=%zu d2d_bytes=%zu gdp_ms=%.3f mqa_ms=%.3f host_build_ms=%.3f gdp_mma_launches=%zu sparse_fa_launches=%zu q8_quant_cache_hits=%zu int8_tc_launches=%zu int8_weight_conversions=%zu mxfp8_tc_launches=%zu mxfp8_weight_conversions=%zu nextn_rows=%u hc_fused=%u gdp_overlap=%d gdp_overlap_launches=%u gdp_overlap_bytes=%zu "
        "shared_overlap=%d shared_overlap_launches=%u shared_overlap_bytes=%zu shared_side_ms=%.3f shared_side_peak=%zu moe_window_ms=%.3f "
        "full_tail=%d seq=%d first_cell=%" PRId64 "\n",
        plan.rows, plan.width, plan.physical, plan.tail, count, fa, indexer, gdp, mmq, native ? dispatched-launches : dispatched, native ? launches : 0, peak, total-free_after, copies.host_weights, copies.expert_weights,
        fixed+plan.extra_bytes()+gdp_bytes+shared_bytes, cap, (ggml_time_us()-start)/1000.0,
        grouped, grouped_layers, builds, ms[GGML_SWEEP_EMBED], ms[GGML_SWEEP_GDP] + ms[GGML_SWEEP_MQA],
        ms[GGML_SWEEP_ROUTED], ms[GGML_SWEEP_SHARED], alloc_ms, restore_ms, h2d, d2d,
        ms[GGML_SWEEP_GDP], ms[GGML_SWEEP_MQA], build_ms, ggml_cuda_gdp_mma_launch_count() - mma_before,
        ggml_cuda_sparse_fa_launch_count() - sparse_before, quant_hits, mx ? 0 : tc_launches, mx ? 0 : tc_weights,
        mx ? tc_launches : 0, mx ? tc_weights : 0,
        nextn ? plan.rows : 0, hc_fused, int(gdp_overlapped > 0), gdp_overlapped, gdp_bytes,
        int(shared_launches > 0), shared_launches, shared_bytes, side_ms, side_peak, ms[GGML_SWEEP_ROUTED] + ms[GGML_SWEEP_SHARED],
        int(full_tail), int(seq), place.cell(0));
    if (wy_v4) {
        LLAMA_LOG_INFO("single_sweep GDP3 V4 launches=%zu expected=%u\n", ggml_cuda_gdp_v4_launch_count()-v4_before, gdp);
    }
    sweep_totals.count++;
    sweep_totals.tokens    += plan.rows;
    sweep_totals.h2d_bytes += h2d;
    sweep_totals.ms        += (ggml_time_us()-start)/1000.0;
    return 1;
#endif
}

void llama_context::route_swap_configure(const chonk_swap::config & cfg, bool ready) {
    cparams.route_swap    = cfg;
    cparams.route_swap_on = false;
    route_swap_ready      = ready && cfg.beta > 0.0f;
    route_watch.clear();
    route_prefill.clear();
    route_swaps_start.clear();
    if (cfg.beta > 0.0f && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !model.no_alloc()) {
        if (route_swap_ready) {
            LLAMA_LOG_WARN("%s: NON-EXACT ROUTING: beta=%.4f (ceiling %.2f) max_swaps=%d protect_top=%d ewma_budget=%.4f "
                    "shadow check every %u tokens. The output can differ from the exact model.\n", __func__,
                    std::min(cfg.beta, chonk_swap::beta_max), chonk_swap::beta_max, cfg.max_swaps,
                    cfg.protect(model.hparams.n_expert), cfg.ewma_budget, cfg.shadow_every);
        } else {
            LLAMA_LOG_WARN("%s: MoE cache bias %.4f ignored, the routing stays exact: it needs a MoE cache that looks up experts in the graph, "
                    "of 12 GiB or more with the balanced profile\n", __func__, cfg.beta);
        }
    }
}

void llama_context::route_swap_begin(llama_seq_id seq_id, bool generating) {
    if (!route_swap_ready) {
        return;
    }
    route_watch[seq_id] = {};
    route_prefill[seq_id] = !generating;
    route_swaps_start.erase(seq_id);
    route_swaps_start[seq_id] = route_swap_stats(seq_id).swaps;
}

llama_moe_route_stats llama_context::route_swap_stats(llama_seq_id seq_id) const {
    llama_moe_route_stats res;
    if (!route_swap_ready) {
        return res;
    }
    res.enabled = true;
    res.beta    = std::min(cparams.route_swap.beta, chonk_swap::beta_max);
    if (moe_cache) {
        uint64_t rows = 0, skipped = 0;
        moe_cache->route_swap_counts(res.swaps, rows, skipped, res.ewma);
        const auto start = route_swaps_start.find(seq_id);
        res.swaps -= start == route_swaps_start.end() ? 0 : std::min(start->second, res.swaps);
    }
    const auto it = route_watch.find(seq_id);
    if (it != route_watch.end()) {
        const auto & w = it->second;
        res.tokens          = w.tokens;
        res.checks          = w.checks;
        res.shadow_kld_last = w.last;
        res.shadow_kld_mean = w.mean();
        res.shadow_kld_max  = w.worst;
        res.latched         = w.latched();
        res.latch_reason    = w.reason();
    }
    return res;
}

// Only calls that the watchdog can check: small, every token an output with raw logits, one sequence per token.
bool llama_context::route_swap_can(const llama_batch_ext & batch) const {
    if (!memory || batch.tokens.empty() || batch.tokens.size() > moe_cache_graph_limit() || !sampling.samplers.empty() ||
            cparams.embeddings || !cparams.causal_attn || cparams.cb_eval || cparams.moe_random_routing) {
        return false;
    }
    return std::all_of(batch.tokens.begin(), batch.tokens.end(), [](const auto & tok) {
        return tok.output && tok.seq_ids.size() == 1 && tok.embd_row < 0 && tok.state_row < 0;
    });
}

int llama_context::decode(const llama_batch_ext & batch_inp, bool tree, llama_chonk_proposal * proposal) {
    if (!route_swap_ready || tree || proposal || !route_swap_can(batch_inp)) {
        return decode_impl(batch_inp, tree, proposal);
    }

    struct range { llama_pos p0; uint32_t n; };
    std::map<llama_seq_id, range> seqs;
    for (const auto & tok : batch_inp.tokens) {
        auto & r = seqs.insert({ *tok.seq_ids.begin(), { tok.pos[0], 0 } }).first->second;
        r.p0 = std::min(r.p0, tok.pos[0]);
        r.n++;
    }
    bool due = false;
    for (const auto & [seq_id, r] : seqs) {
        const auto & w = route_watch[seq_id];
        const auto prefill = route_prefill.find(seq_id);
        if (w.latched() || (prefill != route_prefill.end() && prefill->second)) {
            return decode_impl(batch_inp, false, nullptr);
        }
        due = due || w.due(r.n, cparams.route_swap.shadow_every);
    }

    // An attention cache drops the last tokens in place. A recurrent state has to be saved before it moves on.
    std::map<llama_seq_id, std::vector<uint8_t>> saved;
    const bool plain = dynamic_cast<llama_kv_cache *>(memory.get()) || dynamic_cast<llama_kv_cache_iswa *>(memory.get());
    if (due && !plain) {
        synchronize();
        for (const auto & [seq_id, r] : seqs) {
            auto & data = saved[seq_id];
            data.resize(state_seq_get_size(seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            if (data.empty() || state_seq_get_data(seq_id, data.data(), data.size(), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != data.size()) {
                LLAMA_LOG_WARN("%s: route_swap: the state cannot be saved for the exact check, the requests stay exact from here\n", __func__);
                for (const auto & entry : seqs) {
                    route_watch[entry.first].unverified();
                }
                return decode_impl(batch_inp, false, nullptr);
            }
        }
    }

    int ret;
    {
        struct guard {
            bool & on;
            explicit guard(bool & on) : on(on) { on = true; }
            ~guard() { on = false; }
        } active(cparams.route_swap_on);
        ret = decode_impl(batch_inp, false, nullptr);
    }
    if (ret != 0) {
        return ret;
    }
    for (const auto & [seq_id, r] : seqs) {
        route_watch[seq_id].advance(r.n);
    }
    if (!due) {
        return 0;
    }

    // The substituted pass runs first: the exact pass loads the missing experts, and nothing would be left to replace.
    synchronize();
    const int32_t n_vocab  = model.vocab.n_tokens();
    const size_t  n_tokens = batch_inp.tokens.size();
    std::vector<float> routed(n_tokens*n_vocab, NAN);
    for (size_t i = 0; i < n_tokens; ++i) {
        if (const float * row = get_logits_ith(i)) {
            std::copy(row, row + n_vocab, routed.begin() + i*n_vocab);
        }
    }

    for (const auto & [seq_id, r] : seqs) {
        const auto it = saved.find(seq_id);
        if ((it != saved.end() && state_seq_set_data(seq_id, it->second.data(), it->second.size(), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) ||
                !memory->seq_rm(seq_id, r.p0, -1)) {
            // the sequence has no usable state, as after a failed compute
            LLAMA_LOG_ERROR("%s: route_swap: failed to roll back sequence %d for the exact check\n", __func__, seq_id);
            for (const auto & entry : seqs) {
                route_watch[entry.first].unverified();
            }
            return -3;
        }
    }

    const auto n_eval_prev = n_eval, n_p_eval_prev = n_p_eval;
    ret = decode_impl(batch_inp, false, nullptr);
    if (ret != 0) {
        return ret;
    }
    synchronize();
    // the time of the check counts, its tokens do not
    n_eval   = n_eval_prev;
    n_p_eval = n_p_eval_prev;

    std::map<llama_seq_id, double> kld;
    for (size_t i = 0; i < n_tokens; ++i) {
        const float * exact = get_logits_ith(i);
        double & worst = kld[*batch_inp.tokens[i].seq_ids.begin()];
        worst = std::max(worst, exact ? chonk_swap::topk_kld(exact, routed.data() + i*n_vocab, n_vocab, chonk_swap::watchdog::top_k) :
                std::numeric_limits<double>::infinity());
    }
    for (const auto & [seq_id, value] : kld) {
        auto & w = route_watch[seq_id];
        w.observe(value);
        if (w.latched()) {
            LLAMA_LOG_WARN("%s: route_swap: seq=%d tokens=%" PRIu64 " shadow_kld=%.6f mean=%.6f latch=1 (%s), exact for the rest of the request\n",
                    __func__, seq_id, w.tokens, value, w.mean(), w.reason());
        } else {
            LLAMA_LOG_INFO("%s: route_swap: seq=%d tokens=%" PRIu64 " shadow_kld=%.6f mean=%.6f latch=0\n",
                    __func__, seq_id, w.tokens, value, w.mean());
        }
    }
    return 0;
}

int llama_context::decode_impl(const llama_batch_ext & batch_inp, bool tree, llama_chonk_proposal * proposal) {
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    uint32_t split_width = cparams.n_ubatch;
    if (cparams.psr_on && moe_cache && cparams.causal_attn && !cparams.training &&
            !tree && !proposal && !embd_all && !balloc->has_spans() && n_outputs_all > 1) {
        const uint32_t psr_limit = moe_cache->psr_max_tokens();
        if (psr_limit > 0 && split_width > psr_limit && n_tokens_all > psr_limit) {
            uint32_t w = psr_limit;
            if (n_outputs_all < n_tokens_all) {
                // Align split boundary to power-of-two prefix sizes (e.g. perplexity/KLD first=n_ctx/2=256).
                uint32_t p2 = 1;
                while ((p2 << 1) <= w) {
                    p2 <<= 1;
                }
                w = p2;
            }
            split_width = w;
        }
    }
    const auto & batch = balloc->get_batch();
    const char * trace_env = std::getenv("LLAMA_MOE_PREFILL_TRACE");
    const bool trace_pp = moe_cache && (chonk_pp::single_sweep() || (trace_env && !std::strcmp(trace_env, "1"))) &&
            (n_tokens_all >= 128 || n_tokens_all == 4);
    const auto pp_start = trace_pp ? ggml_time_us() : 0;
    const auto bulk0 = trace_pp ? moe_cache->prefill_counts() : llama_moe_cache::prefill_totals{};
    const auto full0 = trace_pp ? ggml_backend_sched_weight_bytes(sched.get()) : 0;
    const auto h0 = ordinary_h2d, d0 = ordinary_d2d;
    int swept = 0;
    if (chonk_pp::single_sweep() && !tree && !proposal && !embd_all && !has_state_row && !has_embd_row &&
            !balloc->has_spans() && n_tokens_all >= 4096 && n_outputs_all <= 1) {
        swept = process_layer_prompt(mctx);
        if (swept < 0) { sweep_totals.failed++; }
        if (swept < 0 || swept == 2) { return swept; } // failed or cancelled
        if (!swept) { LLAMA_LOG_INFO("single_sweep declined, using legacy decode\n"); }
    }
    const uint32_t width = chonk_pp::prompt_width(split_width, superbatch_width(), has_samplers, n_outputs_all);
    if (!swept && width > split_width && !embd_all && !tree && !proposal && !balloc->has_spans() &&
            !has_state_row && !has_embd_row && !batch.embd &&
            chonk_pp::single_prompt(n_tokens_all, batch.n_seq_id, batch.seq_id, batch.pos)) {
        split_width = width;
        LLAMA_LOG_INFO("%s: NemoChonk superbatch tokens=%u width=%u indexer_tile=%u\n",
                __func__, n_tokens_all, split_width, cparams.n_ubatch);
    }

    while (!swept) {
        mctx = memory->init_batch(*balloc, split_width, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    const auto pp_outputs = trace_pp ? ggml_time_us() : 0;
    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        if (swept) { drop_swept(batch.seq_id[0][0]); }
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    std::map<llama_seq_id, uint32_t> dfly_seq_tokens;
    std::map<llama_seq_id, uint32_t> dfly_seq_seen;
    if (dfly_cache) {
        for (const auto & token : batch_inp.tokens) {
            for (auto seq : token.seq_ids) {
                dfly_cache->discard_dfly_rows(seq, 0);
                ++dfly_seq_tokens[seq];
            }
        }
    }

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    int64_t extraction_us = 0;
    while (mctx) {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        if (tree && (ubatch.n_tokens != 4 || ubatch.n_seqs != 1 || n_outputs != 4)) return -1;
        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status, tree, proposal,
                split_width > cparams.n_ubatch);

        if (!res) {
            if (swept) { drop_swept(batch.seq_id[0][0]); }
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        if (!res->t_qsa_trace.empty()) {
            ggml_backend_sched_synchronize(get_sched_cur());
            llama_qsa_trace_write(ubatch, res->t_qsa_trace);
        }

        if (!res->t_reap_trace.empty()) {
            ggml_backend_sched_synchronize(get_sched_cur());
            chonk::reap_trace_record_ubatch(model.vocab, ubatch, res->t_reap_trace,
                [](const ggml_tensor * t, void * dst, size_t bytes) { ggml_backend_tensor_get(t, dst, 0, bytes); });
        }

        const auto extraction_start = trace_pp ? ggml_time_us() : 0;
        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(get_sched_cur(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(get_sched_cur(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(get_sched_cur(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (dfly_cache) {
            // Track per-sequence token progress across ubatches so multi-token prompt prefill chunks
            // skip D2H captures for non-final tokens (only the final prompt token can anchor drafting),
            // while speculative verification batches (<= dfly_block_size tokens/seq) keep all rows
            // for lossless partial-accept rollback.
            struct dfly_keep_row {
                uint32_t ubatch_i;
                size_t   out_idx;
                std::vector<llama_seq_id> seqs;
            };
            std::vector<dfly_keep_row> keep_rows;
            const uint32_t verify_cap = dfly_block_size > 0 ? dfly_block_size : 8u;
            size_t out_idx = 0;
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
                    ++dfly_seq_seen[ubatch.seq_id[i][j]];
                }
                if (!ubatch.output[i]) {
                    continue;
                }
                if (n_outputs > 0) {
                    dfly_keep_row kr;
                    kr.ubatch_i = i;
                    kr.out_idx  = out_idx;
                    for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
                        const llama_seq_id sid = ubatch.seq_id[i][j];
                        const auto it_tot = dfly_seq_tokens.find(sid);
                        const uint32_t n_seq_tok = (it_tot != dfly_seq_tokens.end()) ? it_tot->second : 1u;
                        const bool is_prefill_chunk = n_seq_tok > verify_cap;
                        if (!is_prefill_chunk || dfly_seq_seen[sid] >= n_seq_tok) {
                            kr.seqs.push_back(sid);
                        }
                    }
                    if (!kr.seqs.empty()) {
                        keep_rows.push_back(std::move(kr));
                    }
                }
                ++out_idx;
            }

            if (n_outputs > 0 && !keep_rows.empty()) {
                auto * embd_t = res->get_embd();
                GGML_ASSERT(embd_t && embd_t->type == GGML_TYPE_F32 && embd_t->ne[0] == hparams.n_embd);
                const size_t n_keep = keep_rows.size();
                const bool fetch_all = (n_keep == (size_t) n_outputs);

                std::vector<float> hidden(n_keep * (size_t) hparams.n_embd);
                std::map<int32_t, std::vector<int32_t>> picks;
                for (const auto & kv_sel : res->t_dfly_sel) {
                    GGML_ASSERT(ggml_is_contiguous(kv_sel.second) && kv_sel.second->ne[1] == n_outputs);
                    picks[kv_sel.first].resize(n_keep * (size_t) kv_sel.second->ne[0]);
                }

                ggml_backend_sched_t s_cur = get_sched_cur();
                auto fetch_rows = [&](ggml_tensor * t, void * dst, size_t row_bytes) {
                    GGML_ASSERT(ggml_is_contiguous(t) && t->ne[1] == n_outputs);
                    auto * backend = ggml_backend_sched_get_tensor_backend(s_cur, t);
                    if (fetch_all) {
                        ggml_backend_tensor_get_async(backend, t, dst, 0, ggml_nbytes(t));
                    } else {
                        uint8_t * dst_u8 = (uint8_t *) dst;
                        for (size_t k = 0; k < n_keep; ++k) {
                            ggml_backend_tensor_get_async(
                                    backend, t, dst_u8 + k * row_bytes, keep_rows[k].out_idx * row_bytes, row_bytes);
                        }
                    }
                };

                fetch_rows(embd_t, hidden.data(), (size_t) hparams.n_embd * sizeof(float));
                for (const auto & kv_sel : res->t_dfly_sel) {
                    fetch_rows(kv_sel.second, picks.at(kv_sel.first).data(), (size_t) kv_sel.second->ne[0] * sizeof(int32_t));
                }
                ggml_backend_sched_synchronize(s_cur);

                for (size_t k = 0; k < n_keep; ++k) {
                    const auto & kr = keep_rows[k];
                    llama_kv_cache_dsa_iswa::dfly_row row;
                    const auto h_it = hidden.begin() + (ptrdiff_t) (k * (size_t) hparams.n_embd);
                    row.hidden.assign(h_it, h_it + (ptrdiff_t) hparams.n_embd);
                    for (const auto & kv_p : picks) {
                        const size_t width = kv_p.second.size() / n_keep;
                        const auto first = kv_p.second.begin() + (ptrdiff_t) (k * width);
                        row.picks[kv_p.first].assign(first, first + (ptrdiff_t) width);
                    }
                    const llama_pos pos = ubatch.pos[kr.ubatch_i];
                    for (size_t j = 1; j < kr.seqs.size(); ++j) {
                        dfly_cache->put_dfly_row(kr.seqs[j], pos, row);
                    }
                    dfly_cache->put_dfly_row(kr.seqs[0], pos, std::move(row));
                }
            }
        }

        if (res->t_proxy_out) {
            GGML_ASSERT(proposal && n_outputs == 1 && !t_logits);
            auto backend = ggml_backend_sched_get_tensor_backend(get_sched_cur(), res->t_proxy_out);
            ggml_backend_tensor_get_async(backend, res->t_proxy_out, proposal->result, 0, sizeof(proposal->result));
            ggml_backend_synchronize(backend);
        } else if (has_samplers && n_outputs > 0) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            ggml_backend_sched_t s_cur = get_sched_cur();
            if (auto * ids = res->t_sampled_batch) {
                GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids));
                GGML_ASSERT(ggml_nelements(ids) == n_outputs && sampling.sampled.has_data());
                GGML_ASSERT((size_t) n_outputs_prev + n_outputs <= sampling.sampled.size);
                auto backend = ggml_backend_sched_get_tensor_backend(s_cur, ids);
                ggml_backend_tensor_get_async(backend, ids, sampling.sampled.data + n_outputs_prev, 0, ggml_nbytes(ids));
            } else {
                copy_tensor_async_rows(res->t_sampled, sampling.sampled, 1, n_outputs_prev, s_cur);
            }
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, s_cur, &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, s_cur, &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, s_cur, &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
        if (trace_pp) { extraction_us += ggml_time_us()-extraction_start; }
        if (!mctx->next()) { break; }
    }

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    if (trace_pp) {
        const auto bulk = moe_cache->prefill_counts();
        const auto now = ggml_time_us();
        LLAMA_LOG_INFO("PREFILL_DECODE rows=%u swept=%d staged=%zu bulk_h2d=%zu bulk_d2d=%zu "
            "ordinary_h2d=%zu ordinary_d2d=%zu scheduler_weights=%zu join_ms=%.3f ids_ms=%.3f "
            "host_ms=%.3f legacy_host_ms=%.3f output_enqueue_ms=%.3f\n",
            n_tokens_all, swept, bulk.layers-bulk0.layers, bulk.h2d-bulk0.h2d, bulk.d2d-bulk0.d2d,
            ordinary_h2d-h0, ordinary_d2d-d0, ggml_backend_sched_weight_bytes(sched.get())-full0,
            bulk.joins_ms-bulk0.joins_ms, bulk.ids_ms-bulk0.ids_ms, (now-pp_start)/1000.0, (now-pp_outputs-extraction_us)/1000.0, extraction_us/1000.0);
    }
    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    // Releasing a pinned host output buffer bumps the process-wide CUDA
    // capture epoch. Cover the decode widths on the first sampled allocation,
    // so a new verify width does not evict the smaller graphs and captures.
    // A merged wave has the outputs of all sequences, so use the total limit.
    const uint32_t verify_rows = multi_shape && (!sampling.samplers.empty() || n_seq_max() > 1)
            ? std::min(cparams.n_outputs_max, moe_cache_graph_limit()) : 0;
    const int64_t n_outputs_max = std::max<int64_t>({n_outputs, n_seq_max(), verify_rows});

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(get_sched_cur(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    if (model.arch == LLM_ARCH_NEMOCHONK && cparams.n_seq_max == 1 && cparams.n_rs_seq >= 3) {
        const char * tree = std::getenv("LLAMA_CHONK_TREE_MTP");
        if (tree && std::strcmp(tree, "1") == 0) res += 32u*model.hparams.n_layer_all;
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
        if (model.arch == LLM_ARCH_NEMOCHONK && chonk_pp::enabled()) {
            res += 64u*model.hparams.n_layer_all; // up to eight indexer tiles per attention layer
        }
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    clear_decode_slots(DECODE_CLEAR_RESERVE);
    sched_cur = sched.get();
    ggml_backend_sched_reset(sched.get());
    if (sched_no_out) {
        ggml_backend_sched_reset(sched_no_out.get());
    }

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;
    gf_res_prev_valid = { false, false };

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);
    if (supports_state_row() && ubatch.data) {
        ubatch.data->embd_state_row.assign(n_tokens, 0);
    }

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        // a failed reserve can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ get_sched_cur(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // Always invalidate borrowed compute-buffer banks before any realloc early return
    if (lctx != nullptr && lctx->moe_cache != nullptr) {
        lctx->moe_cache->borrow_invalidate();
    }

    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    ggml_backend_sched_t s_cur = get_sched_cur();
    auto status = ggml_backend_sched_graph_compute_async(s_cur, gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(s_cur) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // with n_copies > 1, the scheduler shares one device copy across splits, so later passes would miss experts
    if (ggml_backend_sched_get_n_copies(lctx->get_sched_cur()) > 1) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    static const bool trace_prefill = []() {
        const char * env = getenv("LLAMA_MOE_PREFILL_TRACE");
        return env && strcmp(env, "1") == 0;
    }();
    const int64_t t_copy_us = trace_prefill ? ggml_time_us() : 0;
    size_t tr_h2d = 0, tr_d2d = 0, tr_used = 0;

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        GGML_ASSERT(chonk_pp::collect(st.used, n_expert, st.ids_data.data(), ids->ne[0], ids->ne[1],
                    ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t)));
        st.ids = ids;
    }

    const bool bulk = 4*std::count(st.used.begin(), st.used.end(), true) > 3*n_expert;
    if (lctx->moe_cache) {
        lctx->moe_cache->will_need_experts(src, st.used, bulk);
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }
        tr_used += (size_t) (last + 1 - first);

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            tr_d2d += (size_t) n * expert_size;
            if (next < e && !lctx->moe_cache->upload_experts(src, dst, next*expert_size, (e - next)*expert_size, bulk)) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            tr_h2d += (size_t) (e - next) * expert_size;
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0 && !(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, offset, size, bulk))) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }
        tr_h2d += size;

        first = last + 1;
    }

    lctx->ordinary_h2d += tr_h2d;
    lctx->ordinary_d2d += tr_d2d;
    if (lctx->moe_cache) {
        lctx->moe_cache->flush_uploads(backend);
    }
    if (trace_prefill) {
        fprintf(stderr, "PREFILL_TRACE mode=control tensor=%s used=%zu/%lld h2d_mib=%.2f d2d_mib=%.2f ms=%.3f\n",
                src->name, tr_used, (long long) n_expert, tr_h2d/1048576.0, tr_d2d/1048576.0, (ggml_time_us() - t_copy_us)/1000.0);
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > llama_model_n_layer_offload(&model);
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(get_sched_cur(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_layout : public llama_io_write_i {
public:
    bool layout_only() const override { return true; }

    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
        size_written += size;
    }

    void write_tensor(ggml_tensor *, size_t, size_t) override {}

    size_t n_bytes() override { return size_written; }

    uint64_t hash = 14695981039346656037ULL; // FNV-1a
    size_t size_written = 0;
};

uint64_t llama_state_seq_compat_id(const llama_context * ctx) {
    const auto & model   = ctx->get_model();
    const auto & cparams = ctx->get_cparams();

    llama_io_write_layout io;
    const auto add = [&io](const auto & value) {
        io.write(&value, sizeof(value));
    };

    add((uint32_t) LLAMA_STATE_SEQ_VERSION);
    add(model.arch);
    add(cparams.ctx_type);
    add(cparams.n_rs_seq);
    add(cparams.causal_attn);
    add(cparams.rope_freq_base);
    add(cparams.rope_freq_scale);

    for (uint32_t il = 0; il < model.layers.size(); ++il) {
        if (!model.hparams.has_rope(il)) {
            continue;
        }
        const auto rp = model.get_rope_params(cparams, il);
        add(il);
        add(rp.n_rot);
        add(rp.n_offs);
        add(rp.type);
        add(rp.n_ctx_orig);
        add(rp.freq_base);
        add(rp.freq_scale);
        add(rp.ext_factor);
        add(rp.attn_factor);
        add(rp.beta_fast);
        add(rp.beta_slow);
        io.write_string(rp.factors ? ggml_get_name(rp.factors) : "");
    }

    if (const auto * memory = ctx->get_memory()) {
        memory->state_write(io, 0);
    }
    return io.hash;
}

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else if (!sched_child) {
        // the compute buffers shared with the parent context are counted by the parent
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

llama_test_moe_cache_borrow_info llama_context::moe_cache_borrow_info(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_info(dev) : llama_test_moe_cache_borrow_info{};
}

size_t llama_context::moe_cache_borrow_size(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_size(dev) : 0;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            sched_cur = sched.get();
            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            clear_decode_slots(DECODE_CLEAR_TRAINING);
            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            gf_res_prev_valid = { false, false };
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.type_k_idx                  =*/ GGML_TYPE_COUNT,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.moe_cache_bias              =*/ -1.0f,
        /*.moe_cache_bias_layers       =*/ nullptr,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.image_input                 =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (model->mtp_hot && params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED &&
            params.type_k == GGML_TYPE_F16 && params.type_v == GGML_TYPE_F16) {
        params.type_k = params.type_v = GGML_TYPE_Q8_0;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM_LOOP ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (model->arch == LLM_ARCH_QWEN4EXP && model->hparams.indexer_head_size > 0 && params.type_k_idx != GGML_TYPE_COUNT) {
        // the indexer rows are read and written by row, without the attention scaling helpers
        if (params.type_k_idx < 0 || params.type_k_idx > GGML_TYPE_COUNT || params.type_k_idx == GGML_TYPE_F8_E4M3 ||
                model->hparams.indexer_head_size % ggml_blck_size(params.type_k_idx) != 0) {
            LLAMA_LOG_ERROR("%s: unsupported QSA indexer key cache type %d for indexer_head_size=%u\n",
                __func__, (int) params.type_k_idx, model->hparams.indexer_head_size);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

uint32_t llama_chonk_superbatch_width(const llama_context * ctx) {
    return ctx->superbatch_width();
}

uint32_t llama_moe_cache_graph_limit(const llama_context * ctx) {
    return ctx ? ctx->moe_cache_graph_limit() : 32u;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

uint32_t llama_n_spans_max(const llama_context * ctx) {
    return llm_graph_n_spans_max(ctx->get_cparams());
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

bool llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value) {
    return ctx->set_embeddings_layer_inp_attn(value);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

bool llama_chonk_has_proxy(const llama_context * ctx) {
    return ctx->get_cparams().ctx_type == LLAMA_CONTEXT_TYPE_MTP && ctx->get_model().mtp_proxy != nullptr;
}

int32_t llama_chonk_draft_step(llama_context * ctx, llama_batch_ext * batch, llama_chonk_proposal & proposal) {
    proposal.result[0] = -1;
    if (!llama_chonk_has_proxy(ctx) || batch->tokens.size() != 1 || !batch->tokens[0].output) {
        return ctx->decode(*batch);
    }
    return ctx->decode(*batch, false, &proposal);
}

int32_t llama_chonk_verify_w4(llama_context * ctx, llama_batch_ext * batch) {
    if (!ctx) return -1;
    const auto & m = ctx->get_model();
    const auto & c = ctx->get_cparams();
    const char * env = std::getenv("LLAMA_CHONK_TREE_MTP");
    if (!env || std::strcmp(env, "1") || m.arch != LLM_ARCH_NEMOCHONK ||
            c.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || !m.hparams.ssm_gdp_compact_state ||
            m.hparams.ssm_d_conv != 4 || c.n_rs_seq < 3 || c.rs_replay || c.n_seq_max != 1 ||
            c.n_ubatch < 4 || c.n_batch < 4 || c.n_outputs_max_per_seq < 4 || !c.causal_attn ||
            llama_moe_cache_graph_limit(ctx) < 4 || c.fused_kv_rows || c.training || c.pipeline_parallel || c.cb_eval || c.moe_random_routing) return -1;
    if (!batch) return 0;
    if (batch->mem != llama_get_memory(ctx) || batch->tokens.size() != 4 || batch->tokens[0].pos[0] < 0 ||
            int64_t(batch->tokens[0].pos[0]) + 4 > c.n_ctx_seq) return -1;
    for (int i = 0; i < 4; ++i) {
        const auto & t = batch->tokens[i];
        if (t.seq_ids.size() != 1 || !t.seq_ids.count(0) || !t.output || t.id < 0 ||
                t.id >= batch->n_vocab || t.has_embd || t.has_state || t.embd_row >= 0 || t.state_row >= 0 ||
                t.pos[0] != int64_t(batch->tokens[0].pos[0])+i || t.attn_scope != 0) return -1;
    }
    return ctx->decode(*batch, true);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_info(dev);
}

size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_size(dev);
}

bool llama_get_compute_shareable(const struct llama_context * ctx) {
    return ctx->sched_shareable();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

void llama_context::chonk_runtime_status(llama_chonk_runtime_status & out) const {
    out = {};
    out.has_gpu = std::any_of(model.devices.begin(), model.devices.end(), [](const auto & d) {
        return ggml_backend_dev_host_buffer_type(d.dev) != nullptr;
    });
    out.flash_attn = cparams.flash_attn;

    const llama_moe_cache_host_experts host = moe_cache ? moe_cache->host_experts() : llama_moe_cache::host_experts(model);
    out.host_pinned_bytes    = host.pinned_bytes;
    out.host_pageable_bytes  = host.pageable_bytes;
    out.n_host_pinned_bufs   = host.n_pinned_bufs;
    out.n_host_pageable_bufs = host.n_pageable_bufs;

    if (moe_cache) {
        moe_cache->runtime_status(out);
    }
#ifdef GGML_USE_CUDA
    if (std::any_of(backend_ptrs.begin(), backend_ptrs.end(), [](ggml_backend_t b) { return ggml_backend_is_cuda(b); })) {
        ggml_cuda_chonk_config cfg = {};
        ggml_cuda_chonk_get_config(&cfg);
        out.fill_opt    = cfg.fill_opt;
        out.fill_prio   = cfg.fill_prio;
        out.fill_ctas   = cfg.fill_ctas;
        out.graphs      = cfg.graphs;
        out.graph_cache = cfg.graph_cache;
    }
#endif
}

llama_chonk_runtime_status llama_chonk_get_runtime_status(const llama_context * ctx) {
    llama_chonk_runtime_status res;
    if (ctx != nullptr) {
        ctx->chonk_runtime_status(res);
    }
    return res;
}

void llama_context::chonk_live_stats(llama_chonk_live_stats & out) const {
    out = {};
    if (moe_cache) {
        moe_cache->live_stats(out);
    }
    out.sweeps          = sweep_totals.count;
    out.sweep_tokens    = sweep_totals.tokens;
    out.sweep_failed    = sweep_totals.failed;
    out.sweep_h2d_bytes = sweep_totals.h2d_bytes;
    out.sweep_ms        = sweep_totals.ms;
}

llama_chonk_live_stats llama_chonk_get_live_stats(const llama_context * ctx) {
    llama_chonk_live_stats res;
    if (ctx != nullptr) {
        ctx->chonk_live_stats(res);
    }
    return res;
}

void llama_context::chonk_moe_counters(llama_chonk_moe_counters & out) const {
    out = {};
    if (moe_cache) {
        moe_cache->fast_counters(out, /*sync=*/ true);
    }
}

llama_chonk_moe_counters llama_chonk_get_moe_counters(const llama_context * ctx) {
    llama_chonk_moe_counters res;
    if (ctx != nullptr) {
        ctx->chonk_moe_counters(res);
    }
    return res;
}

bool llama_chonk_warn_swa_rollback(const llama_context * ctx, int32_t n_draft) {
    const auto & model   = ctx->get_model();
    const auto & cparams = static_cast<const chonk::cparams &>(ctx->get_cparams());
    if (model.layer_reuse.empty() || model.hparams.n_swa == 0 || cparams.swa_full || n_draft < 0 ||
            uint32_t(n_draft) < cparams.n_ubatch) {
        return false;
    }
    LLAMA_LOG_WARN("%s: the loop of this model has a sliding window cache, and a draft of up to %d tokens does not fit in one ubatch of %u. "
            "A rejected draft can lose tokens of the window and change the output. Use --swa-full, or a draft shorter than the ubatch\n",
            __func__, n_draft, cparams.n_ubatch);
    return true;
}

bool llama_context::chonk_profile_snapshot_moe(llama_chonk_moe_snapshot & out) const {
    return moe_cache ? moe_cache->profile_snapshot(out) : false;
}

bool llama_context::chonk_profile_snapshot_cuda(llama_chonk_cuda_snapshot & out) const {
    out = {};
#ifdef GGML_USE_CUDA
    if (!llama_chonk_profile_enabled()) {
        return false;
    }
    bool any = false;
    for (ggml_backend_t b : backend_ptrs) {
        if (!ggml_backend_is_cuda(b)) {
            continue;
        }
        ggml_cuda_chonk_profile_stats st = {};
        if (!ggml_cuda_chonk_profile_get(b, &st)) {
            continue;
        }
        any = true;
        out.enabled            = true;
        out.graph_replays      += st.graph_replays;
        out.graph_captures     += st.graph_captures;
        out.graph_updates      += st.graph_updates;
        out.graph_update_fails += st.graph_update_fails;
        out.graph_eager        += st.graph_eager;
        out.eager_disabled     += st.eager_disabled;
        out.eager_incompatible += st.eager_incompatible;
        out.eager_warmup       += st.eager_warmup;
        out.warmup_resets      += st.warmup_resets;
        out.evictions          += st.evictions;
        out.invalidations      += st.invalidations;
        out.mmid_sync_incompat += st.mmid_sync_incompat;
        for (size_t i = 0; i < LLAMA_CHONK_WIDTH_BINS; ++i) {
            out.mmid_mmvq[i]          += st.mmid_mmvq[i];
            out.mmid_mmq_few[i]       += st.mmid_mmq_few[i];
            out.mmid_mmq[i]           += st.mmid_mmq[i];
            out.mmid_mmvf[i]          += st.mmid_mmvf[i];
            out.mmid_mmf[i]           += st.mmid_mmf[i];
            out.mmid_sync_fallback[i] += st.mmid_sync_fallback[i];
            out.mmid_fused_mmvq[i]    += st.mmid_fused_mmvq[i];
            out.mmid_fused_mmq[i]     += st.mmid_fused_mmq[i];
            out.mmid_mxfp4_mmvq[i]    += st.mmid_mxfp4_mmvq[i];
            out.mmid_mxfp4_mmq_few[i] += st.mmid_mxfp4_mmq_few[i];
            out.mmid_mxfp4_mmq[i]     += st.mmid_mxfp4_mmq[i];
            out.mm_mmvq[i]            += st.mm_mmvq[i];
            out.mm_mmq_few[i]         += st.mm_mmq_few[i];
            out.mm_mmq[i]             += st.mm_mmq[i];
            out.mm_cublas[i]          += st.mm_cublas[i];
        }
        out.ring_overflows += st.ring_overflows;
        out.ring_head      += st.ring_head;
        out.ring_drained   += st.ring_drained;
    }
    return any;
#else
    return false;
#endif
}

size_t llama_context::chonk_profile_drain_fills(llama_chonk_fill_event * out, size_t max_events, uint64_t * overflows_out) const {
    if (overflows_out) {
        *overflows_out = 0;
    }
#ifdef GGML_USE_CUDA
    if (!llama_chonk_profile_enabled()) {
        return 0;
    }
    static_assert(sizeof(llama_chonk_fill_event) == sizeof(ggml_cuda_chonk_fill_event), "fill event layout mismatch");
    size_t total = 0;
    uint64_t ovf_total = 0;
    for (ggml_backend_t b : backend_ptrs) {
        if (!ggml_backend_is_cuda(b)) {
            continue;
        }
        uint64_t ovf = 0;
        if (out == nullptr || max_events == 0) {
            total += ggml_cuda_chonk_profile_drain_fills(b, nullptr, 0, &ovf);
        } else if (total < max_events) {
            total += ggml_cuda_chonk_profile_drain_fills(
                b,
                reinterpret_cast<ggml_cuda_chonk_fill_event *>(out + total),
                max_events - total,
                &ovf);
        }
        ovf_total += ovf;
    }
    if (overflows_out) {
        *overflows_out = ovf_total;
    }
    return total;
#else
    GGML_UNUSED_VARS(out, max_events);
    return 0;
#endif
}

bool llama_chonk_profile_enabled() {
    static const bool on = []() {
        const char * env = getenv("LLAMA_CHONK_PROFILE");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return on;
}

void llama_context::chonk_spmoe_epoch_open(llama_seq_id seq_id) {
    if (moe_cache && llama_chonk_spmoe_enabled()) {
        moe_cache->spmoe_epoch_open(seq_id);
    }
}

void llama_context::chonk_spmoe_draft_hint(llama_seq_id seq_id, int32_t depth, llama_token prev_tok, llama_token proposed_tok) {
    if (moe_cache && llama_chonk_spmoe_enabled()) {
        moe_cache->spmoe_draft_hint(seq_id, depth, prev_tok, proposed_tok);
    }
}

void llama_context::chonk_spmoe_epoch_seal(llama_seq_id seq_id) {
    if (moe_cache && llama_chonk_spmoe_enabled()) {
        moe_cache->spmoe_epoch_seal(seq_id);
    }
}

void llama_context::chonk_spmoe_epoch_close(llama_seq_id seq_id, int32_t kept_depth, bool mismatch) {
    if (moe_cache && llama_chonk_spmoe_enabled()) {
        moe_cache->spmoe_epoch_close(seq_id, kept_depth, mismatch);
    }
}

void llama_moe_route_begin(llama_context * ctx, llama_seq_id seq_id, bool generating) {
    if (ctx) {
        ctx->route_swap_begin(seq_id, generating);
    }
}

llama_moe_route_stats llama_moe_route_get_stats(const llama_context * ctx, llama_seq_id seq_id) {
    return ctx ? ctx->route_swap_stats(seq_id) : llama_moe_route_stats{};
}

bool llama_chonk_spmoe_enabled(void) {
    static const bool on = []() {
        const char * env = getenv("LLAMA_CHONK_SPMOE_PREFETCH");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return on;
}

void llama_chonk_spmoe_epoch_open(struct llama_context * ctx, llama_seq_id seq_id) {
    if (ctx && llama_chonk_spmoe_enabled()) {
        ctx->chonk_spmoe_epoch_open(seq_id);
    }
}

void llama_chonk_spmoe_draft_hint(struct llama_context * ctx, llama_seq_id seq_id,
        int32_t depth, llama_token prev_tok, llama_token proposed_tok) {
    if (ctx && llama_chonk_spmoe_enabled()) {
        ctx->chonk_spmoe_draft_hint(seq_id, depth, prev_tok, proposed_tok);
    }
}

void llama_chonk_spmoe_epoch_seal(struct llama_context * ctx, llama_seq_id seq_id) {
    if (ctx && llama_chonk_spmoe_enabled()) {
        ctx->chonk_spmoe_epoch_seal(seq_id);
    }
}

void llama_chonk_spmoe_epoch_close(struct llama_context * ctx, llama_seq_id seq_id,
        int32_t kept_depth, bool mismatch) {
    if (ctx && llama_chonk_spmoe_enabled()) {
        ctx->chonk_spmoe_epoch_close(seq_id, kept_depth, mismatch);
    }
}

bool llama_chonk_profile_snapshot_moe(const struct llama_context * ctx, llama_chonk_moe_snapshot * out) {
    return (ctx && out && llama_chonk_profile_enabled()) ? ctx->chonk_profile_snapshot_moe(*out) : false;
}

bool llama_chonk_profile_snapshot_cuda(const struct llama_context * ctx, llama_chonk_cuda_snapshot * out) {
    return (ctx && out && llama_chonk_profile_enabled()) ? ctx->chonk_profile_snapshot_cuda(*out) : false;
}

size_t llama_chonk_profile_drain_fills(const struct llama_context * ctx, llama_chonk_fill_event * out, size_t max_events, uint64_t * overflows_out) {
    if (overflows_out) {
        *overflows_out = 0;
    }
    return (ctx && llama_chonk_profile_enabled()) ? ctx->chonk_profile_drain_fills(out, max_events, overflows_out) : 0;
}

void llama_context::set_dfly21_capture(const llama_model * draft) {
    if (dfly_cache) {
        dfly_cache->dfly_rows.clear();
        dfly_cache = nullptr;
    }
    dfly_block_size = 0;
    cparams.dfly_layers.clear();
    if (model.arch == LLM_ARCH_HY_V4_FLASH && draft != nullptr && draft->arch == LLM_ARCH_HY_V4_FLASH_DFLY) {
        const auto & dfly_model = static_cast<const llama_model_hy_v4_flash_dfly &>(*draft);
        if (model.hparams.indexer_top_k > 0 && dfly_model.dfly.target_index_topk > 0 &&
                model.hparams.indexer_top_k != dfly_model.dfly.target_index_topk) {
            LLAMA_LOG_ERROR("%s: hy_v4_flash_dfly target_index_topk (%u) does not match target indexer_top_k (%u); disabling capture\n",
                    __func__, dfly_model.dfly.target_index_topk, model.hparams.indexer_top_k);
            sched_need_reserve = true;
            return;
        }
        dfly_cache = dynamic_cast<llama_kv_cache_dsa_iswa *>(memory.get());
        if (dfly_cache) {
            dfly_block_size = dfly_model.dfly.block_size;
            for (int32_t il : dfly_model.dfly.target_index_layers) {
                if (std::find(cparams.dfly_layers.begin(), cparams.dfly_layers.end(), il) == cparams.dfly_layers.end()) {
                    cparams.dfly_layers.push_back(il);
                }
            }
        }
    }
    sched_need_reserve = true;
}

int32_t llama_context::dfly21_draft(
        llama_seq_id    seq_id,
        llama_token     anchor_token,
        llama_pos       anchor_pos,
        const float   * h_prev,
        int32_t         n_draft_max,
        llama_token   * draft_out,
        float         * conf_out) {
    if (model.arch != LLM_ARCH_HY_V4_FLASH_DFLY || !draft_out || n_draft_max <= 0) {
        return 0;
    }
    const auto & dfly_model = static_cast<const llama_model_hy_v4_flash_dfly &>(model);
    const auto & dfly       = dfly_model.dfly;
    const auto & hp         = model.hparams;
    auto * ctx_tgt          = cparams.ctx_other;
    if (!ctx_tgt ||
            seq_id < 0 || (uint32_t) seq_id >= (ctx_tgt->cparams.kv_unified ? LLAMA_MAX_SEQ : ctx_tgt->cparams.n_seq_max) ||
            anchor_token < 0 || (uint32_t) anchor_token >= model.vocab.n_tokens() ||
            anchor_pos < 1 || anchor_pos > INT32_MAX - (int32_t) dfly.block_size) {
        return 0;
    }

    const auto * cache = dynamic_cast<const llama_kv_cache_dsa_iswa *>(ctx_tgt->get_memory());
    if (!cache) {
        return 0;
    }
    const auto * kv = cache->get_dsa()->get_mla();
    const auto & cells = kv->get_cells(seq_id);
    const auto & positions = cells.seq_pos_get(seq_id);
    const int64_t stream_offset = (int64_t) kv->get_stream(seq_id) * kv->get_size();
    if (positions.empty() || stream_offset + kv->get_size() > INT32_MAX) {
        return 0;
    }

    const auto end = positions.lower_bound({anchor_pos, 0});
    if (end == positions.begin() || std::prev(end)->first != anchor_pos - 1) {
        return 0;
    }
    const size_t n_context = positions.size() - (size_t) std::distance(end, positions.end());
    const bool sparse = n_context > dfly.target_index_topk;
    const auto & rows = cache->dfly_rows;
    const auto captured = rows.find({seq_id, anchor_pos - 1});
    if (captured == rows.end() && (!h_prev || sparse)) {
        return 0;
    }

    std::vector<int32_t> dense_rows;
    if (!sparse) {
        dense_rows.reserve(n_context);
        for (auto it = positions.begin(); it != end; ++it) {
            dense_rows.push_back((int32_t) (stream_offset + it->second));
        }
    }

    const int32_t max_slots = (int32_t) std::min<uint32_t>(
            dfly.block_size > 1 ? dfly.block_size - 1 : 1u,
            dfly.enable_logit_correction ? dfly.lc_num_slots : (dfly.block_size > 1 ? dfly.block_size - 1 : 1u));
    const int32_t n_draft = std::min(n_draft_max, max_slots);
    if (n_draft <= 0) {
        return 0;
    }

    chonk::Dfly21StepState st;
    st.n_draft    = n_draft;
    st.h_prev     = h_prev ? h_prev : captured->second.hidden.data();
    st.need_probs = conf_out != nullptr;

    for (size_t i = 0; i < dfly.target_kv_layers.size(); ++i) {
        const int32_t il_kv  = dfly.target_kv_layers[i];
        const int32_t il_idx = dfly.target_index_layers[i];
        st.k_tgt_storage.push_back(kv->get_k_storage(il_kv));
        st.ctx_cells.push_back(dense_rows);
        if (!sparse) {
            continue;
        }
        const auto row = captured->second.picks.find(il_idx);
        if (row == captured->second.picks.end()) {
            return 0;
        }
        auto & dst = st.ctx_cells.back();
        for (int32_t cell : row->second) {
            if (cell >= 0 && (uint32_t) cell < cells.size() && !cells.is_empty(cell) &&
                    cells.seq_has(cell, seq_id) && cells.pos_get(cell) < anchor_pos) {
                dst.push_back((int32_t) (stream_offset + cell));
            }
        }
        std::sort(dst.begin(), dst.end());
        dst.erase(std::unique(dst.begin(), dst.end()), dst.end());
        if (dst.empty()) {
            return 0;
        }
    }

    const int32_t query_width = dfly.sample_from_anchor ? n_draft : (n_draft + 1);
    int64_t max_hist_cells = 0;
    for (const auto & layer_cells : st.ctx_cells) {
        max_hist_cells = std::max<int64_t>(max_hist_cells, (int64_t) layer_cells.size());
    }
    const int64_t hist_for_bucket = sparse
            ? std::max<int64_t>(max_hist_cells, (int64_t) dfly.target_index_topk)
            : max_hist_cells;
    st.sparse        = sparse;
    st.n_kv_pad      = chonk::dfly21_bucket_kv_pad(hist_for_bucket + query_width);
    st.n_hist_bucket = st.n_kv_pad - query_width;

    if (sched_need_reserve) {
        sched_reserve();
        if (!sched_child || ctx_parent != ctx_tgt) {
            ctx_tgt->synchronize();
        }
    } else if (sched_child) {
        sched_sync_family();
        if (ctx_parent != ctx_tgt) {
            ctx_tgt->synchronize();
        }
    } else {
        ctx_tgt->synchronize();
    }

    const llama_token mask_tok = dfly.mask_token_id >= 0 ? (llama_token) dfly.mask_token_id : model.vocab.token_mask();
    auto ubatch = balloc->ubatch_reserve((uint32_t) query_width, 1);
    std::fill_n(ubatch.token, query_width, mask_tok);
    ubatch.token[0] = anchor_token;
    const uint32_t n_pos_per_embd = hp.n_pos_per_embd();
    for (uint32_t d = 0; d < n_pos_per_embd; ++d) {
        std::iota(ubatch.pos + (size_t) d * (size_t) query_width,
                  ubatch.pos + (size_t) (d + 1) * (size_t) query_width,
                  anchor_pos);
    }

    ggml_status status = GGML_STATUS_SUCCESS;
    const auto * res_df = process_ubatch(ubatch, LLM_GRAPH_TYPE_DECODER, nullptr, status, false, nullptr, false, &st);
    if (!res_df || status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: DFly2.1 graph failed (status=%d)\n", __func__, (int) status);
        return 0;
    }

    auto * tokens = res_df->t_dfly_tokens;
    auto * probs  = res_df->t_dfly_probs;
    if (!tokens || tokens->ne[0] != n_draft || (conf_out && (!probs || probs->ne[0] != n_draft))) {
        LLAMA_LOG_ERROR("%s: incomplete DFly2.1 graph output\n", __func__);
        return 0;
    }
    ggml_backend_sched_t s_cur = get_sched_cur();
    auto get_out_async = [&](ggml_tensor * t, void * dst, size_t n_bytes) {
        auto * be = ggml_backend_sched_get_tensor_backend(s_cur, t);
        ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        if (be != nullptr && buf != nullptr) {
            ggml_backend_dev_t dev = ggml_backend_get_device(be);
            if (dev != nullptr && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU ||
                    ggml_backend_buffer_get_type(buf) == ggml_backend_dev_buffer_type(dev))) {
                ggml_backend_tensor_get_async(be, t, dst, 0, n_bytes);
                return;
            }
        }
        ggml_backend_sched_synchronize(s_cur);
        ggml_backend_tensor_get(t, dst, 0, n_bytes);
    };
    get_out_async(tokens, draft_out, (size_t) n_draft * sizeof(llama_token));
    if (conf_out) {
        get_out_async(probs, conf_out, (size_t) n_draft * sizeof(float));
    }
    ggml_backend_sched_synchronize(s_cur);
    return n_draft;
}
