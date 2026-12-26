#define CHONK_PP_PROXY
#include "models.h"

#include "ggml-chonk.h"
#include "chonk/chonk-prefill.h"
#include "ggml-chonk-pp.h"
#include "llama-moe-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "chonk/chonk-runtime.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

// LLAMA_NEMOCHONK_GDP3: unset or 0 keeps the padded square delta-net graph (the correctness oracle), 1 runs the
// rectangular delta product (ggml_gated_delta_product) on the square state rows, compact also stores the
// [d_state, 64] state of a head (24 MiB instead of 48 MiB for 32 mixers with 24 heads, per sequence)
enum nemochonk_gdp_mode {
    NEMOCHONK_GDP_PADDED,
    NEMOCHONK_GDP_NATIVE,
    NEMOCHONK_GDP_COMPACT,
};

static nemochonk_gdp_mode nemochonk_gdp_mode_from_env() {
    chonk_turbo_apply();
    const char * env = getenv("LLAMA_NEMOCHONK_GDP3");
    if (env == nullptr || *env == '\0' || strcmp(env, "0") == 0) {
        return chonk_turbo_enabled() ? NEMOCHONK_GDP_COMPACT : NEMOCHONK_GDP_PADDED;
    }
    return strcmp(env, "compact") == 0 ? NEMOCHONK_GDP_COMPACT : NEMOCHONK_GDP_NATIVE;
}

static bool nemochonk_shortcut_overlap_from_env() {
    chonk_turbo_apply();
    return chonk_shortcut_overlap_requested();
}

static int32_t nemochonk_a05_lookahead_cap() {
    static const int32_t cap = []() -> int32_t {
        const char * env = getenv("CHONK_A05_LOOKAHEAD");
        if (env == nullptr || *env == '\0' || strcmp(env, "0") == 0) {
            return 0;
        }
        char * end = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (end == env || *end != '\0' || v <= 0) {
            return 0;
        }
        return v == 1 ? 3 : (int32_t) std::clamp<long>(v, 1, 16);
    }();
    return cap;
}

static bool nemochonk_spmoe_prefetch_enabled() {
    static const bool on = []() -> bool {
        const char * env = getenv("LLAMA_CHONK_SPMOE_PREFETCH");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return on;
}

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.ssm_gdp_compact_state = nemochonk_gdp_mode_from_env() == NEMOCHONK_GDP_COMPACT;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    const bool draft = n_layer_nextn > 0;
    if (draft && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    if (!draft) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = draft ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, 0);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, 0);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, 0);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, 0);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, 0);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, 0);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, 0);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, 0);

            const int index_flags = mtp_hot ? TENSOR_SKIP : 0;
            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, index_flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, index_flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, index_flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, index_flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, index_flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, index_flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, index_flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, 0);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, 0);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, 0);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, 0);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, 0);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, 0);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, 0);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, 0);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft != (hparams.n_layer_nextn > 0)) {
        throw std::runtime_error("NemoChonk requires a separate --mtp draft GGUF");
    }
    if (params.sweep_streams) {
        const int il = params.sweep_layer;
        const int64_t ns = hparams.dsv4_hc_mult;
        auto * tile = ggml_view_2d(ctx0, params.sweep_streams, ns, n_embd*n_tokens,
                ns*sizeof(float), params.sweep_offset*size_t(n_embd)*ns*sizeof(float));
        if (chonk_pp::fuse_hc() && ns == 3 && loras->empty()) {
            sweep_fuse_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(params.sweep_streams->buffer));
        }
        sweep_routes = params.routes;
        sweep_gdp = params.sweep_gdp;
        if (sweep_routes.latent) {
            auto slice = [&](ggml_tensor * t) {
                return ggml_view_2d(ctx0, t, t->ne[0], n_tokens, t->nb[1], params.sweep_offset*t->nb[1]);
            };
            sweep_routes.latent = slice(sweep_routes.latent);
            sweep_routes.ids = slice(sweep_routes.ids);
            sweep_routes.weights = slice(sweep_routes.weights);
            if (sweep_routes.shared) { sweep_routes.shared = slice(sweep_routes.shared); }
        }
        if (il == n_layer) {
            auto * hidden = build_trunk(nullptr, tile, il);
            // Hidden rows for the MTP drafter. A sweep starts at position 0, so the position is the batch row.
            if (auto * rows = params.h_nextn_dev) {
                GGML_ASSERT(rows->ne[0] == n_embd && ubatch.pos[0] + n_tokens <= rows->ne[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, hidden,
                        ggml_view_2d(ctx0, rows, n_embd, n_tokens, rows->nb[1], ubatch.pos[0]*rows->nb[1])));
            }
            if (params.sweep_last) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                        ggml_view_2d(ctx0, hidden, n_embd, 1, hidden->nb[1], (n_tokens-1)*hidden->nb[1]), params.sweep_last));
            }
            return;
        }
        if (sweep_routes.side) {
            const auto & l = model.layers[il];
            auto * w = l.hc_ffn_read;
            const bool fuse = sweep_fuse_dev && !get_weight_scale(w) && !get_input_scale(w);
            auto * x = fuse ? sweep_fused(chonk_pp::hc_read(ctx0, tile, w, l.ffn_norm, hparams.f_norm_rms_eps)) : nullptr;
            if (!x) {
                x = build_norm(ggml_reshape_2d(ctx0, build_lora_mm(w, tile), n_embd, n_tokens), l.ffn_norm, nullptr, LLM_NORM_RMS, il);
            }
            ggml_build_forward_expand(gf, chonk_pp::shared_store(ctx0, build_moe(x, nullptr, il), sweep_routes.shared));
            return;
        }
        ggml_tensor * result;
        if (il < 0) {
            auto * x = build_inp_embd(model.tok_embd);
            result = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), ns, n_embd*n_tokens, 1, 1);
        } else if (sweep_routes.join || sweep_gdp.stage == chonk_pp::GDP_STAGE_POST) {
            sweep_conv = !sweep_routes.join && chonk_pp::opt_in("CHONK_GDP3_FUSE_CONV_COPY");
            result = build_trunk(nullptr, tile, il);
        } else {
            auto * inp = build_inp_mem_hybrid();
            if (hparams.is_recr(il)) {
                auto * r = inp->get_recr();
                sweep_conv = chonk_pp::opt_in("CHONK_GDP3_FUSE_CONV_COPY");
                r->s_copy = params.sweep_state;
                r->s_copy_main = ggml_view_1d(ctx0, r->s_copy, 1, 0);
                r->s_copy_tail = ggml_view_1d(ctx0, r->s_copy, 0, sizeof(int32_t));
                r->s_copy_rows = ggml_view_1d(ctx0, r->s_copy, r->rs_in_place ? 0 : 1, 0);
                // One fresh sequence in a fixed cell. Only its first tile clears history.
                inp->get_recr()->rs_z = ubatch.pos[0] == 0 ? int(inp->get_recr()->head) : -1;
            } else {
                auto * a = inp->get_attn();
                if (!a->self_v_idxs || a->self_v_idxs->ne[0] != n_tokens) {
                    throw std::runtime_error("single sweep requires one V index per token");
                }
                a->self_k_idxs = ggml_view_1d(ctx0, params.sweep_cells, n_tokens, ubatch.pos[0]*sizeof(int64_t));
                a->self_v_idxs = a->self_k_idxs;
                auto & mask = a->self_attn_mask;
                ggml_tensor * args[] = { a->get_k_idxs() };
                mask.raw = ggml_custom_4d(ctx0, GGML_TYPE_F16, mask.n_kv, n_tokens, 1, 1,
                        args, 1, nullptr, 1, const_cast<char *>("chonk_sweep_causal"));
                ggml_set_name(mask.raw, "chonk_sweep_causal");
                chonk_pp::sweep_mask_set(mask.raw, params.sweep_first, params.sweep_shift);
            }
            result = build_trunk(inp, tile, il);
            if (!result) { return; } // the first stage of an overlapped layer only fills its slot
        }
        // A fused write already is the tile.
        const bool in_place = result->view_src == tile->view_src && result->view_offs == tile->view_offs;
        ggml_build_forward_expand(gf, in_place ? result : ggml_cpy(ctx0, result, tile));
        return;
    }
    if (params.sweep_last) {
        // The sweep ran every layer for every token and wrote the hidden rows of the drafter. Only the head is left.
        GGML_ASSERT(!draft && n_tokens == 1 && n_outputs == 1);
        auto * x = ggml_view_2d(ctx0, params.sweep_last, n_embd, 1, params.sweep_last->nb[1], 0);
        cb(x, "result_norm", -1);
        res->t_embd = x;
        res->t_logits = build_lora_mm(model.output, x);
        cb(res->t_logits, "result_output", -1);
        return;
    }
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x = draft ? build_mtp(inp) : build_trunk(inp);
    if (crop_before_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    ggml_tensor * lm_head = model.output;
    if (draft && params.mtp_proxy && model.mtp_proxy && n_tokens == 1 && n_outputs == 1 && loras->empty() &&
            !get_weight_scale(lm_head) && !get_input_scale(lm_head)) {
        auto * recent = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, chonk_proxy::recent);
        ggml_tensor * args[] = {lm_head, model.mtp_proxy, build_hadamard_input(lm_head, x), recent};
        auto * proposal = ggml_custom_4d(ctx0, GGML_TYPE_F32, chonk_proxy::output_size, 1, 1, 1,
                args, 4, nullptr, 1, const_cast<char *>("chonk_mtp_proxy"));
        auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(lm_head->buffer));
        if (ggml_backend_dev_supports_op(dev, proposal)) {
            ggml_set_input(recent);
            ggml_set_output(proposal);
            ggml_build_forward_expand(gf, proposal);
            res->t_proxy_ids = recent;
            res->t_proxy_out = proposal;
            return;
        }
    }
    if (draft && model.draft_output_vocab_map.empty()) {
        static const int64_t draft_head_rows = []() -> int64_t {
            const char * env = getenv("LLAMA_DRAFT_HEAD_ROWS");
            if (env == nullptr || *env == '\0') {
                return 0;
            }
            const int64_t v = std::atoll(env);
            return (v >= 1024 && v < 262144) ? v : 0;
        }();
        // NemoChonk Tekken vocab is BPE-frequency-ordered after special tokens 0..999:
        // prefix [0, 16384) = 20.625 MiB (16x cut), [0, 32768) = 41.250 MiB (8x cut) in Q3_K.
        if (draft_head_rows > 0 && draft_head_rows < lm_head->ne[1]) {
            lm_head = ggml_view_2d(ctx0, lm_head, lm_head->ne[0], draft_head_rows, lm_head->nb[1], 0);
        }
    }
    res->t_logits = build_lora_mm(lm_head, x);
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp,
        ggml_tensor * tile, int layer) {
    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = tile;
    if (!tile) {
        auto * x = build_inp_embd(model.tok_embd);
        streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    }
    auto publish_tap = [&](int slot, ggml_tensor * tap) {
        if (tile) {
            return;
        }
        if ((size_t) slot >= cparams.embeddings_layer_inp.size() ||
                !cparams.embeddings_layer_inp[slot]) {
            return;
        }
        res->t_layer_inp[slot] = tap;
        ggml_build_forward_expand(gf, tap);
    };
    auto fusible = [&](ggml_tensor * weights) {
        return sweep_fuse_dev && !get_weight_scale(weights) && !get_input_scale(weights);
    };
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        if (fusible(weights)) {
            if (auto * fused = sweep_fused(chonk_pp::hc_read(ctx0, streams, weights, norm, hparams.f_norm_rms_eps))) {
                return fused;
            }
        }
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    if (tile && layer == n_layer) {
        return read(model.hc_head_read, model.output_norm, -1);
    }
    // `after` orders the reads of the old streams that `update` does not depend on, see chonk_pp::hc_write.
    // A null `after` claims that there are none. Fused writes leave the result in the tile.
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update, ggml_tensor * after = nullptr,
                     bool in_place = true) {
        if (in_place && fusible(mix) && fusible(weights)) {
            if (auto * fused = sweep_fused(chonk_pp::hc_write(ctx0, streams, mix, weights, update, after))) {
                streams = fused;
                return;
            }
        }
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    const int32_t a05_cap = nemochonk_a05_lookahead_cap();
    const bool    spmoe_on = nemochonk_spmoe_prefetch_enabled();
    // the k experts that the router of layer next_il selects for the input x
    auto next_router_top_k = [&](int next_il, ggml_tensor * x, int64_t k) {
        const auto & ln = model.layers[next_il];
        auto * log_next = build_lora_mm(ln.ffn_gate_inp, x);
        ggml_tensor * sel_scores = nullptr;
        if (hparams.router_bias_on_logits && ln.ffn_exp_probs_b) {
            sel_scores = ggml_sigmoid(ctx0, ggml_add(ctx0, log_next, ln.ffn_exp_probs_b));
        } else {
            sel_scores = ggml_sigmoid(ctx0, log_next);
            if (ln.ffn_exp_probs_b) {
                sel_scores = ggml_add(ctx0, sel_scores, ln.ffn_exp_probs_b);
            }
        }
        return ggml_top_k(ctx0, sel_scores, k);
    };
    auto emit_next_router_prefetch = [&](int next_il, int32_t cap) {
        if (tile || cap <= 0 || next_il >= n_layer || moe_cache == nullptr) {
            return;
        }
        const auto & ln = model.layers[next_il];
        if (!ln.hc_moe_read || !ln.ffn_pre_exp_norm || !ln.ffn_gate_inp || !ln.ffn_up_exps || !ln.ffn_down_exps ||
                model.dual_projections.find(ln.ffn_up_exps) != model.dual_projections.end()) {
            return;
        }
        const bool can_run = a05_cap > 0 ? moe_cache->can_prefetch(*this, next_il) : moe_cache->spmoe_can_lookahead(*this, next_il);
        if (!can_run) {
            return;
        }
        auto * sc_next  = read(ln.hc_moe_read, ln.ffn_pre_exp_norm, next_il);
        auto * sel_next = next_router_top_k(next_il, sc_next, hparams.n_expert_used(next_il));
        moe_cache->build_lookahead_prefetch(*this, next_il, ln.ffn_up_exps, ln.ffn_down_exps, sel_next, cap);
    };
    // CHONK_FATE_PREFETCH=1: the router input x of a layer predicts the experts of the next routed layer, whose own router still
    // selects them. Called at the end of the layer: a copy waits for the nodes before it, and can replace experts that they read.
    // With the shortcut overlap these nodes may run on another stream.
    const bool fate_on = !tile && moe_cache != nullptr && a05_cap == 0 && !nemochonk_shortcut_overlap_from_env();
    auto emit_fate_prefetch = [&](int next_il, ggml_tensor * x) {
        while (next_il < n_layer && !(model.layers[next_il].hc_moe_read && model.layers[next_il].ffn_gate_inp)) {
            ++next_il;
        }
        if (next_il >= n_layer) {
            return;
        }
        const auto & ln = model.layers[next_il];
        const int64_t k = std::min<int64_t>(moe_cache->fate_prefetch(*this, next_il), ln.ffn_gate_inp->ne[1]);
        if (k <= 0 || !ln.ffn_up_exps || !ln.ffn_down_exps || ln.ffn_gate_inp->ne[0] != x->ne[0] ||
                model.dual_projections.find(ln.ffn_up_exps) != model.dual_projections.end()) {
            return;
        }
        ggml_build_forward_expand(gf, streams);
        moe_cache->build_lookahead_prefetch(*this, next_il, ln.ffn_up_exps, ln.ffn_down_exps, next_router_top_k(next_il, x, k), (int32_t) k);
    };
    for (int il = tile ? layer : 0; il < (tile ? layer+1 : n_layer); ++il) {
        const auto & l = model.layers[il];
        if (sweep_routes.join) {
            // `ffn` is the only reader of the old streams and the update is computed from it. With the overlap the side
            // stream already read them.
            auto * ffn = sweep_routes.shared ? nullptr : read(l.hc_ffn_read, l.ffn_norm, il);
            write(l.hc_ffn_mix, l.hc_ffn_write, build_moe(ffn, nullptr, il));
            return streams;
        }
        if (sweep_gdp.stage == chonk_pp::GDP_STAGE_POST) {
            // The first stage already read the old streams, for the mixer and for the router.
            auto slot = [&](ggml_tensor * t) { return chonk_pp::gdp_slots::view(ctx0, t, n_tokens, sweep_gdp.slot); };
            write(l.hc_attn_mix, l.hc_attn_write, build_gdp_out(slot(sweep_gdp.slots.out), slot(sweep_gdp.slots.gate), il));
            if (l.ffn_norm && !l.hc_moe_read) {
                auto * ffn = read(l.hc_ffn_read, l.ffn_norm, il);
                write(l.hc_ffn_mix, l.hc_ffn_write, build_ffn(ffn,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il));
            }
            return streams;
        }
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        publish_tap(il, cur);
        // Opt-in 0.000-KLD A05 / U3 SP-MoE cross-layer lookahead on mixer-only GDP blocks right before ATTN+MoE.
        if (!l.ffn_norm && il + 1 < n_layer) {
            const int32_t pre_cap = a05_cap > 0 ? a05_cap : (spmoe_on ? 4 : 0);
            emit_next_router_prefetch(il + 1, pre_cap);
        }
        if (sweep_gdp.stage == chonk_pp::GDP_STAGE_PRE) {
            build_gdp(inp->get_recr(), cur, il);
            if (sweep_routes.latent) { ggml_build_forward_expand(gf, build_moe(nullptr, shortcut, il)); }
            return nullptr;
        }
        auto mix = [&]() {
            return hparams.is_recr(il) ? build_gdp(inp->get_recr(), cur, il) : build_mqa(inp, cur, il);
        };
        if (sweep_routes.latent && l.ffn_norm && shortcut) {
            // Pass 0 of a grouped sweep: mixer and router only. The join pass reads the FFN input from the new
            // streams, so it is not built here.
            // Two nodes read the old streams. The mixer update is computed from `cur`. The router reads `shortcut`,
            // which `mixed` does not depend on, so the write has to name it:
            //   write -> route export -> ffn_latent_down -> shortcut -> old streams
            // ggml_build_forward_expand appends sources first, and the CUDA backend neither reorders nodes nor uses
            // a second stream during a sweep. The export is a view of an external buffer: unlike `shortcut` itself
            // it extends no compute allocation. ids and weights are exported by nodes expanded before it.
            auto * mixed    = mix();
            auto * exported = build_moe(nullptr, shortcut, il);
            write(l.hc_attn_mix, l.hc_attn_write, mixed, exported);
            return streams;
        }
        auto mixer = [&]() -> ggml_tensor * {
            // Without a route export the MoE router and latent read `shortcut` with no edge to this write. Keep the
            // old streams then. Without a shortcut `cur` is the only reader and the update is computed from it.
            write(l.hc_attn_mix, l.hc_attn_write, mix(), nullptr, !shortcut);
            auto * ffn = l.ffn_norm ? read(l.hc_ffn_read, l.ffn_norm, il) : nullptr;
            if (ffn && nemochonk_shortcut_overlap_from_env()) {
                cb(ffn, "chonk_sc_mix", il);
            }
            return ffn;
        };
        // Only the trunk has shortcut_moe_pos1. Both logits and latent use the original
        // shortcut. Only the shared FFN needs the updated streams.
        if (!tile && l.ffn_norm && shortcut && moe_cache && moe_cache->can_prefetch(*this, il)) {
            cur = build_moe(nullptr, shortcut, il, mixer);
        } else {
            cur = mixer();
            if (l.ffn_norm && shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else if (l.ffn_norm) {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
        }
        if (l.ffn_norm) {
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
            // U3 SP-MoE: after trunk MoE layer l finishes, issue layer l -> l+1 lookahead prefetch
            // if il+1 is also a trunk MoE layer (strictly < n_layer; never MTP n_layer).
            if (spmoe_on && shortcut && il + 1 < n_layer) {
                emit_next_router_prefetch(il + 1, 4);
            }
            if (fate_on && shortcut) {
                emit_fate_prefetch(il + 1, shortcut);
            }
        }
        cb(streams, "l_out", il);
    }
    if (tile) {
        return streams;
    }
    auto * out = read(model.hc_head_read, model.output_norm, -1);
    publish_tap(n_layer, out);
    return out;
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    auto * e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    auto * mask = model.mtp_hot ? nullptr : build_indexer_mask(inp, x, il);
    // The indexer mask selects at most indexer_top_k cells per query, so sparse FA always gets the cap (PR #14).
    // CHONK_PP_SPARSE_FA_ALL_TILES only changes the gather width that the CUDA backend picks for prefill tiles.
    return build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr,
            1.0f/sqrtf(n_embd_head_k), il, mask, mask ? hparams.indexer_top_k : 0);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il,
        const std::function<ggml_tensor *()> & mixer) {
    const auto & l = model.layers[il];
    auto * logits = routed ? build_lora_mm(l.ffn_gate_inp, routed) : nullptr;
    auto * latent = routed ? build_lora_mm(l.ffn_latent_down, routed) : sweep_routes.latent;
    auto build_shared = [&](ggml_tensor * input) {
        auto * out = build_ffn(input,
                l.ffn_up_shexp,   nullptr,
                nullptr,          nullptr,
                l.ffn_down_shexp, nullptr,
                nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
        if (nemochonk_shortcut_overlap_from_env()) {
            cb(out, "chonk_sc_shared", il);
        }
        return out;
    };
    if (sweep_routes.side) { return build_shared(x); }
    ggml_tensor * shared = sweep_routes.join ? sweep_routes.shared : nullptr;
    std::function<void()> after_lookup;
    if (mixer) {
        after_lookup = [&]() {
            x = mixer();
            ggml_build_forward_expand(gf, x);
            // Schedule the dense branch before the routed pass consumes filled slots.
            shared = build_shared(x);
            ggml_build_forward_expand(gf, shared);
        };
    }
    if (!sweep_routes.join) {
        latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            l.ffn_gate_inp->ne[1], hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits, nullptr, nullptr, nullptr, 1e-5f, after_lookup);
        if (sweep_routes.latent) { return latent; }
    }
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    if (!shared) {
        shared = build_shared(x);
    }
    auto * joined = ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
    if (nemochonk_shortcut_overlap_from_env()) {
        cb(joined, "chonk_sc_join", il);
    }
    return joined;
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    // The indexer writes through the attention cell indices, even on the dense path.
    GGML_ASSERT(cache && cache->get_n_kv() == inp->mctx->get_attn()->get_n_kv());
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    const int64_t n_kv = cache->get_n_kv();
    const int64_t n_top_k = std::min<int64_t>(n_kv, hparams.indexer_top_k);
    if (n_top_k == n_kv) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->self_attn_mask.raw;
    if (streams == 1 && tokens > cparams.n_ubatch && cparams.n_ubatch >= 2048 &&
            tokens <= 8*cparams.n_ubatch && moe_cache && chonk_pp::enabled()) {
        auto * indices = chonk_tiled_indexer(ctx0, gf, q, keys, weights, mask, int(n_top_k), cparams.n_ubatch);
        cb(indices, "indexer_top_k", il);
        return build_top_k_mask(mask, indices, il);
    }
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, n_top_k);
    cb(indices, "indexer_top_k", il);
    return build_top_k_mask(mask, indices, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    ggml_tensor * qkv = nullptr;
    ggml_tensor * conv = nullptr;
    ggml_tensor * mixed = nullptr;
    const bool fuse_norm = sweep_conv || chonk_pp::opt_in("CHONK_GDP3_FUSE_NORM") ||
                           chonk_pp::opt_in("CHONK_GDP_CONV_FUSE_V2");
    const auto supported = [&](ggml_tensor * op) {
        auto dev = model.dev_layer(il);
        return dev && ggml_backend_dev_supports_op(dev, op);
    };
    auto * raw_q = build_lora_mm(l.wq, x);
    auto * raw_k = build_lora_mm(l.wk, x);
    auto * raw_v = build_lora_mm(l.wv, x);
    constexpr float qk_eps = 1e-6f;
    if (fuse_norm && d == 128 && v == 64 && hparams.ssm_d_conv == 4 && s == 1 && h == 24 && r == 3 && t >= 32 && t <= 2048 &&
            !cparams.chonk_tree && !cparams.rs_replay && cparams.n_rs_seq <= 3 &&
            l.ssm_conv1d->type == GGML_TYPE_F32 && ggml_is_contiguous(l.ssm_conv1d)) {
        // Probe before build_rs adds any cache moves to the graph.
        auto * history = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_r(), s);
        ggml_tensor * args[] = { raw_q, raw_k, raw_v, history, l.ssm_conv1d };
        // A short raw suffix preserves the original store's overlapping rollback windows.
        const int64_t slots = inp->mctx->checkpoint_stride() ? 1 : 1 + cparams.n_rs_seq;
        auto * result = ggml_custom_4d(ctx0, GGML_TYPE_F32, channels, t + 3 + slots, 1, 1,
                args, 5, nullptr, 1, const_cast<char *>("chonk_gdp_conv"));
        memcpy(&result->op_params[GGML_INTERNAL_OP_PARAMS], &qk_eps, sizeof(float));
        if (supported(result)) {
            if (sweep_gdp.stage) {
                chonk_pp::gdp_write_to(result, chonk_pp::gdp_slots::view(ctx0, sweep_gdp.slots.conv, result->ne[1], sweep_gdp.slot));
            }
            auto * state = inp->mctx->get_r_l(il);
            result->src[3] = build_rs(inp, state, hparams.n_embd_r(), s);
            ggml_set_name(result, "chonk_gdp_conv");
            mixed = result;
            auto * suffix = ggml_view_2d(ctx0, result, 3 + slots, channels, (3 + slots)*sizeof(float), t*result->nb[1]);
            build_conv_state_store(inp, state, suffix, 3, 0);
        }
    }
    const bool packed = mixed != nullptr;
    if (sweep_gdp.stage && !packed) {
        throw std::runtime_error("the GDP overlap requires the fused convolution");
    }
    if (!packed) {
        qkv = ggml_concat(ctx0, raw_q, raw_k, 0);
        qkv = ggml_concat(ctx0, qkv, raw_v, 0);
        qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
        conv = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
        mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));
    }

    if (cparams.chonk_tree) {
        // Preserve the original conv store and journal. Replace only B's output.
        auto * history = ggml_view_2d(ctx0, conv, 3, channels, conv->nb[1], conv->nb[0]);
        auto * last = ggml_view_2d(ctx0, conv, 1, channels, conv->nb[1], 6*conv->nb[0]);
        auto * window = ggml_concat(ctx0, history, last, 0);
        auto * branch = ggml_silu(ctx0, ggml_ssm_conv(ctx0, window, l.ssm_conv1d));
        auto * prefix = ggml_view_2d(ctx0, mixed, channels, 3, mixed->nb[1], 0);
        mixed = ggml_concat(ctx0, prefix, branch, 1);
    }

    const int stride = inp->mctx->checkpoint_stride();
    const bool recording = stride && t > 1 && t <= (int64_t) cparams.n_rs_seq + 1;
    const bool pre = stride == (int) cparams.n_rs_seq + 1;
    if (recording) {
        GGML_ASSERT(s == 1 && conv->op == GGML_OP_CONCAT);
        // Keep the fused conv pattern intact. Both sources are outside its subgraph.
        ggml_build_forward_expand(gf, mixed);
        auto * history = inp->mctx->conv_history(il);
        auto * prev = ggml_view_1d(ctx0, history, 3*channels, 0);
        auto * cols = ggml_view_1d(ctx0, history, (t - 1)*channels, prev->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv->src[0], prev));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_view_1d(ctx0, qkv, cols->ne[0], 0), cols));
    }

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        if (packed) {
            // Each projection occupies a contiguous slab before the raw history suffix.
            return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens, width*sizeof(float),
                    width*h*sizeof(float), width*h*steps*sizeof(float), offset*n_tokens*sizeof(float));
        }
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q = part(0,   d, 1);
    auto * k = part(h*d, d, r);
    if (!packed) {
        q = build_gdn_l2_norm(ctx0, q, qk_eps);
        k = build_gdn_l2_norm(ctx0, k, qk_eps);
    }
    auto * value = part(h*d*(1 + r), v, r);
    auto * raw_beta = build_lora_mm(l.ssm_beta, x);
    auto * raw_alpha = build_lora_mm(l.ssm_alpha, x);
    ggml_tensor * beta = nullptr;
    ggml_tensor * g = nullptr;
    if (packed && chonk_pp::opt_in("CHONK_GDP_CONV_FUSE_V2")) {
        ggml_tensor * args[] = { raw_alpha, raw_beta, l.ssm_dt_b, l.ssm_a };
        auto * gates = ggml_custom_4d(ctx0, GGML_TYPE_F32, h*(1+r), t, 1, 1, args, 4,
                nullptr, 1, const_cast<char *>("chonk_gdp_gates"));
        memcpy(&gates->op_params[GGML_INTERNAL_OP_PARAMS], &hparams.ssm_decay_min, sizeof(float));
        if (supported(gates)) {
            ggml_set_name(gates, "chonk_gdp_gates");
            g = ggml_view_2d(ctx0, gates, h, t, h*sizeof(float), 0);
            beta = ggml_view_2d(ctx0, gates, r*h, t, r*h*sizeof(float), t*h*sizeof(float));
        }
    }
    if (!g) {
        beta = ggml_sigmoid(ctx0, raw_beta);
        g = ggml_softplus(ctx0, ggml_add(ctx0, raw_alpha, l.ssm_dt_b));
        g = ggml_mul(ctx0, g, l.ssm_a);
        if (hparams.ssm_decay_min < 0.0f) {
            g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
        }
    }

    auto * states = inp->mctx->get_s_l(il);
    if (sweep_gdp.stage) {
        // The kernel runs on the other stream and reads the state in place. The kernel of the previous tile may still
        // be writing it, so this graph must not touch it, except to clear it in front of the first tile.
        auto store = [&](ggml_tensor * x, ggml_tensor * dst) {
            auto * view = chonk_pp::gdp_slots::view(ctx0, dst, n_tokens, sweep_gdp.slot);
            const bool direct = dst == sweep_gdp.slots.gate && chonk_pp::opt_in("CHONK_GDP_OVERLAP_V2");
            ggml_build_forward_expand(gf, direct ? chonk_pp::shared_store(ctx0, x, view) : ggml_cpy(ctx0, x, view));
        };
        store(g,    sweep_gdp.slots.g);
        store(beta, sweep_gdp.slots.beta);
        store(build_lora_mm(l.wg, x), sweep_gdp.slots.gate);
        if (inp->rs_z >= 0) {
            auto * row = ggml_view_1d(ctx0, states, chonk_pp::gdp_state, inp->rs_z*states->nb[1]);
            ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, row, 0.0f));
        }
        return nullptr;
    }

    // Compact GDP uses F32 snapshot planes (like the conv history), never pending-input replay.
    GGML_ASSERT(!hparams.ssm_gdp_compact_state || states->type == GGML_TYPE_F32);
    const bool native = hparams.ssm_gdp_compact_state ||
        (nemochonk_gdp_mode_from_env() != NEMOCHONK_GDP_PADDED && states->type == GGML_TYPE_F32);

    ggml_tensor * out;
    if (native) {
        // the [d, v] part of each head of a square state row, or the whole compact row
        const int64_t cols = hparams.ssm_gdp_compact_state ? v : d;
        const size_t  esz  = ggml_element_size(states);
        auto * rows  = build_rs(inp, states, hparams.n_embd_s(), s);
        auto * state = ggml_view_4d(ctx0, rows, d, v, h, s, d*esz, d*cols*esz, rows->nb[1], 0);
        // Bound the output for long prompts and reserve enough space for shorter verification batches.
        const int64_t slots = !stride ? std::min(t, (int64_t) cparams.n_rs_seq + 1) :
                              recording && !pre ? 2 + (t - 2)/stride : 1;
        if (recording && pre) {
            auto * anchor = ggml_view_1d(ctx0, states, states->ne[0], states->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, rows, anchor));
        }
        auto * res = ggml_gated_delta_product_ext(ctx0,
                ggml_reshape_4d(ctx0, q,    d, h, t,   s),
                ggml_reshape_4d(ctx0, k,    d, h, r*t, s),
                value,
                ggml_reshape_4d(ctx0, g,    1, h, t,   s),
                ggml_reshape_4d(ctx0, beta, 1, h, r*t, s), state, (int32_t) slots);
        if (recording) {
            res->src[6] = inp->mctx->updates(il);
            res->op_params[2] = stride;
        }
        cb(res, "gdp_out", il);

        ggml_tensor * branch_out = nullptr;
        if (cparams.chonk_tree) {
            // Read [root,B] from the SAME input state before the primary GDP store.
            // The pre-seed sparse mode has no root snapshot. Never attach its log here.
            auto pair = [&](ggml_tensor * x, int64_t width) {
                auto * rows = ggml_view_2d(ctx0, x, width, 2, 3*width*x->nb[0], 0);
                return ggml_cont(ctx0, rows);
            };
            auto * vb = ggml_view_4d(ctx0, value, v, h, r, 2,
                    value->nb[1], value->nb[2], 3*value->nb[3], 0);
            auto * rb = ggml_gated_delta_product_ext(ctx0,
                    ggml_reshape_4d(ctx0, pair(q, d*h), d, h, 2, 1),
                    ggml_reshape_4d(ctx0, pair(k, d*h*r), d, h, 2*r, 1), vb,
                    ggml_reshape_4d(ctx0, pair(g, h), 1, h, 2, 1),
                    ggml_reshape_4d(ctx0, pair(beta, h*r), 1, h, 2*r, 1), state, 1);
            branch_out = ggml_view_2d(ctx0, rb, v*h, 1, rb->nb[1], rb->nb[1]);
            ggml_build_forward_expand(gf, branch_out);
        }

        const size_t fsz = sizeof(float);
        // [column data, head, active sequence, rollback distance]. The cache plane spans ALL cells.
        auto * new_state = ggml_view_4d(ctx0, res, d*v, h, s, slots,
                d*v*fsz, d*v*h*fsz, d*v*h*s*fsz, v*h*n_tokens*fsz);
        auto * state_dst = ggml_view_4d(ctx0, states, d*v, h, s, slots,
                d*cols*esz, states->nb[1], inp->mctx->get_size()*states->nb[1], inp->mctx->get_head()*states->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, state_dst));

        // The fourth linear state is scratch. All paths remove at least one cell.
        out = ggml_view_2d(ctx0, res, v*h, branch_out ? 3 : n_tokens, res->nb[1], 0);
        if (branch_out) out = ggml_concat(ctx0, out, branch_out, 1);
    } else {
        // decay on the first update, read on the last one
        q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
        g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

        // the delta-net kernel expects a square state
        value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
        auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
        out = build_recurrent_attn(inp, states,
                ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
                ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
                ggml_reshape_4d(ctx0, value, d, h, t*r, s),
                ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
                ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
        out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
        out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    }
    return build_gdp_out(out, build_lora_mm(l.wg, x), il);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp_out(ggml_tensor * out, ggml_tensor * gate, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t v = hparams.ssm_d_inner/h;
    const bool fuse_norm = sweep_conv || chonk_pp::opt_in("CHONK_GDP3_FUSE_NORM") ||
                           chonk_pp::opt_in("CHONK_GDP_CONV_FUSE_V2");
    if (fuse_norm && v == 64 && h == 24 && !cparams.chonk_tree && !cparams.rs_replay) {
        ggml_tensor * args[] = { out, gate, l.ssm_norm };
        auto * post = ggml_custom_4d(ctx0, GGML_TYPE_F32, v*h, n_tokens, 1, 1, args, 3,
                nullptr, 1, const_cast<char *>("chonk_gdp_post_norm"));
        memcpy(&post->op_params[GGML_INTERNAL_OP_PARAMS], &hparams.f_norm_rms_eps, sizeof(float));
        auto dev = model.dev_layer(il);
        if (dev && ggml_backend_dev_supports_op(dev, post)) {
            ggml_set_name(post, "chonk_gdp_post_norm");
            return build_lora_mm(l.wo, post);
        }
    }
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, gate));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
