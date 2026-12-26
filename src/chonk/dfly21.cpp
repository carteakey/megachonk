#include "dfly21.h"
#include "chonk-ext.h"

#include "../llama-arch.h"
#include "../llama-context.h"
#include "../llama-graph.h"
#include "../llama-impl.h"
#include "../llama-kv-cache-dsa-iswa.h"
#include "../llama-model-loader.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace chonk {

float dfly21_conf_thresh_from_env() {
    const char * env = std::getenv("CHONK_DFLY21_CONF_THRESH");
    if (!env || !env[0]) {
        env = std::getenv("CHONK_DFLY2_CONF_THRESH");
    }
    if (!env || !env[0]) {
        return 0.0f;
    }
    char * end = nullptr;
    const float v = std::strtof(env, &end);
    if (end == env || !std::isfinite(v) || v <= 0.0f) {
        return 0.0f;
    }
    return std::min(v, 1.0f);
}

int32_t dfly21_apply_conf_truncation(
        int32_t       n_draft,
        const float * conf,
        float         conf_thresh,
        int32_t       n_min,
        int32_t       n_max) {
    if (n_draft <= 0 || n_max <= 0) {
        return 0;
    }
    const int32_t cap = std::min(n_draft, n_max);
    int32_t take = 0;
    if (conf_thresh > 0.0f && conf != nullptr) {
        while (take < cap && conf[take] >= conf_thresh) {
            ++take;
        }
    } else {
        take = cap;
    }
    const int32_t min_req = std::max(0, std::min(n_min, n_max));
    return take >= min_req ? take : 0;
}

int64_t dfly21_bucket_kv_pad(int64_t n_kv_total) {
    if (n_kv_total <= 256) {
        return 256;
    }
    static constexpr int64_t k_buckets[] = { 256, 512, 1024, 2048, 2304 };
    for (int64_t b : k_buckets) {
        if (n_kv_total <= b) {
            return b;
        }
    }
    return GGML_PAD(n_kv_total, 256);
}

void dfly21_fill_block_mask_padded_f32(
        float * dst,
        int32_t n_hist,
        int32_t n_hist_pad,
        int32_t n_query,
        bool    causal) {
    const int32_t n_valid = std::max<int32_t>(0, std::min<int32_t>(n_hist, n_hist_pad));
    const int32_t n_total = n_hist_pad + n_query;
    for (int32_t q = 0; q < n_query; ++q) {
        float * row = dst + (size_t) q * (size_t) n_total;
        for (int32_t c = 0; c < n_valid; ++c) {
            row[c] = 0.0f;
        }
        for (int32_t c = n_valid; c < n_hist_pad; ++c) {
            row[c] = -INFINITY;
        }
        for (int32_t c = 0; c < n_query; ++c) {
            row[n_hist_pad + c] = (!causal || c <= q) ? 0.0f : -INFINITY;
        }
    }
}

void dfly21_fill_block_mask_f32(
        float * dst,
        int32_t n_hist,
        int32_t n_query,
        bool    causal) {
    dfly21_fill_block_mask_padded_f32(dst, n_hist, n_hist, n_query, causal);
}

void dfly21_rmsnorm_ref(
        const float * x,
        const float * w,
        float       * out,
        int32_t       n,
        float         eps) {
    double ss = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        ss += (double) x[i] * (double) x[i];
    }
    const double inv = 1.0 / std::sqrt(ss / (double) n + (double) eps);
    for (int32_t i = 0; i < n; ++i) {
        out[i] = (float) ((double) x[i] * inv * (double) w[i]);
    }
}

void dfly21_fuse012_ref(
        const float * raw_emb,
        const float * h_tgt,
        const float * enorm,
        const float * hnorm,
        const float * eh_proj,
        const float * gate0,
        const float * gate1,
        const float * gate2,
        float       * out,
        int32_t       K,
        int32_t       d,
        float         eps) {
    std::vector<float> en((size_t) d);
    std::vector<float> hn((size_t) d);
    dfly21_rmsnorm_ref(raw_emb, enorm, en.data(), d, eps);
    dfly21_rmsnorm_ref(h_tgt,   hnorm, hn.data(), d, eps);

    std::vector<float> cat((size_t) (2 * d));
    std::memcpy(cat.data(),     en.data(), (size_t) d * sizeof(float));
    std::memcpy(cat.data() + d, hn.data(), (size_t) d * sizeof(float));

    std::vector<float> fused((size_t) d, 0.0f);
    for (int32_t r = 0; r < d; ++r) {
        const float * row = eh_proj + (size_t) r * (size_t) (2 * d);
        double acc = 0.0;
        for (int32_t c = 0; c < 2 * d; ++c) {
            acc += (double) row[c] * (double) cat[c];
        }
        fused[r] = (float) acc;
    }

    std::memcpy(out, raw_emb, (size_t) K * (size_t) d * sizeof(float));
    if (K >= 1 && gate0) {
        for (int32_t i = 0; i < d; ++i) {
            out[i] += gate0[i] * fused[i];
        }
    }
    if (K >= 2 && gate1) {
        for (int32_t i = 0; i < d; ++i) {
            out[(size_t) d + i] += gate1[i] * fused[i];
        }
    }
    if (K >= 3 && gate2) {
        for (int32_t i = 0; i < d; ++i) {
            out[(size_t) (2 * d) + i] += gate2[i] * fused[i];
        }
    }
}

void dfly21_logit_correction_step_ref(
        const float * h_s,
        const float * e_prev,
        const float * h_norm_w,
        const float * e_norm_w,
        const float * lc_gate,
        const float * lc_up,
        const float * lc_down,
        const float * lc_out,
        float         slot_scale,
        const float * base_logits,
        float       * lc_low_out,
        float       * logits_out,
        int32_t       d,
        int32_t       inter,
        int32_t       rank,
        int32_t       vocab,
        float         eps) {
    std::vector<float> hn((size_t) d);
    std::vector<float> en((size_t) d);
    dfly21_rmsnorm_ref(h_s,    h_norm_w, hn.data(), d, eps);
    dfly21_rmsnorm_ref(e_prev, e_norm_w, en.data(), d, eps);

    std::vector<float> cat((size_t) (2 * d));
    std::memcpy(cat.data(),     hn.data(), (size_t) d * sizeof(float));
    std::memcpy(cat.data() + d, en.data(), (size_t) d * sizeof(float));

    std::vector<float> g_up((size_t) inter, 0.0f);
    for (int32_t r = 0; r < inter; ++r) {
        const float * rg = lc_gate + (size_t) r * (size_t) (2 * d);
        const float * ru = lc_up   + (size_t) r * (size_t) (2 * d);
        double ag = 0.0;
        double au = 0.0;
        for (int32_t c = 0; c < 2 * d; ++c) {
            ag += (double) rg[c] * (double) cat[c];
            au += (double) ru[c] * (double) cat[c];
        }
        const double silu = ag / (1.0 + std::exp(-ag));
        g_up[r] = (float) (silu * au);
    }

    for (int32_t r = 0; r < rank; ++r) {
        const float * rd = lc_down + (size_t) r * (size_t) inter;
        double acc = 0.0;
        for (int32_t c = 0; c < inter; ++c) {
            acc += (double) rd[c] * (double) g_up[c];
        }
        lc_low_out[r] = (float) (acc * (double) slot_scale);
    }

    for (int32_t v = 0; v < vocab; ++v) {
        const float * ro = lc_out + (size_t) v * (size_t) rank;
        double acc = 0.0;
        for (int32_t c = 0; c < rank; ++c) {
            acc += (double) ro[c] * (double) lc_low_out[c];
        }
        logits_out[v] = base_logits[v] + (float) acc;
    }
}

float dfly21_confidence_head_ref(
        const float * h_s,
        const float * lc_low,
        const float * conf_w,
        float         conf_b,
        int32_t       d,
        int32_t       rank,
        bool          with_lc) {
    double acc = (double) conf_b;
    for (int32_t i = 0; i < d; ++i) {
        acc += (double) conf_w[i] * (double) h_s[i];
    }
    if (with_lc && lc_low != nullptr) {
        for (int32_t i = 0; i < rank; ++i) {
            acc += (double) conf_w[d + i] * (double) lc_low[i];
        }
    }
    return (float) (1.0 / (1.0 + std::exp(-acc)));
}

} // namespace chonk

namespace {

// Reusable DFly2.1 step input carrier supporting static-bucket graph reuse and CUDA Graph replay.
struct dfly21_step_input : public llm_graph_input_i {
    ggml_backend_sched_t       sched      = nullptr;
    ggml_tensor *              inp_h_prev = nullptr;
    std::vector<ggml_tensor *> inp_indices;
    std::vector<ggml_tensor *> inp_kq_mask;
    std::vector<ggml_tensor *> k_tgt_storage;

    int64_t n_embd        = 0;
    int64_t n_tokens      = 0;
    int64_t n_kv_pad      = 0;
    int64_t n_hist_bucket = 0;
    int32_t n_draft       = 0;
    bool    need_probs    = false;
    bool    sparse        = false;
    bool    attn_causal   = true;
    bool    is_reserve    = false;

    const chonk::Dfly21StepState * step = nullptr;

    // Pinned host staging buffer for zero-sync ggml_backend_tensor_set_async on GPU backends.
    // Dedicated non-overlapping per-layer slices prevent async H2D DMA hazards across layers.
    bool                  staging_init = false;
    ggml_backend_dev_t    pinned_dev   = nullptr;
    ggml_backend_buffer_t pinned_buf   = nullptr;
    uint8_t *             pinned_base  = nullptr;
    size_t                pinned_h_off = 0;
    std::vector<size_t>   pinned_idx_off;
    std::vector<size_t>   pinned_mask_off;

    // Reusable host staging buffers (CPU fallback and F32->F16 mask conversion scratch).
    std::vector<float>       h_zero_buf;
    std::vector<int32_t>     idx_buf;
    std::vector<float>       mask_f32_buf;
    std::vector<ggml_fp16_t> mask_f16_buf;

    ~dfly21_step_input() override {
        if (pinned_buf != nullptr) {
            ggml_backend_buffer_free(pinned_buf);
            pinned_buf  = nullptr;
            pinned_base = nullptr;
        }
    }

    static size_t align64(size_t x) {
        return (x + 63u) & ~size_t(63u);
    }

    ggml_backend_t tensor_async_backend(ggml_tensor * t) const {
        if (!t || !sched) {
            return nullptr;
        }
        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched, t);
        if (!be) {
            return nullptr;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(be);
        if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            return nullptr;
        }
        ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        if (!buf || ggml_backend_buffer_is_host(buf)) {
            return nullptr;
        }
        if (ggml_backend_buffer_get_type(buf) != ggml_backend_dev_buffer_type(dev)) {
            return nullptr;
        }
        return be;
    }

    void ensure_pinned_staging() {
        if (staging_init) {
            return;
        }
        staging_init = true;

        if (is_reserve || !sched) {
            return;
        }

        // Find primary GPU device hosting any DFly2.1 step input tensor.
        ggml_backend_dev_t primary_dev = nullptr;
        auto probe_dev = [&](ggml_tensor * t) {
            if (primary_dev != nullptr) {
                return;
            }
            ggml_backend_t be = tensor_async_backend(t);
            if (be != nullptr) {
                primary_dev = ggml_backend_get_device(be);
            }
        };
        probe_dev(inp_h_prev);
        for (ggml_tensor * t : inp_indices) {
            probe_dev(t);
        }
        for (ggml_tensor * t : inp_kq_mask) {
            probe_dev(t);
        }
        if (primary_dev == nullptr) {
            return;
        }

        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(primary_dev);
        if (host_buft == nullptr) {
            return;
        }

        const size_t n_layers = inp_kq_mask.size();
        pinned_idx_off.assign(n_layers, 0);
        pinned_mask_off.assign(n_layers, 0);

        size_t total_bytes = 0;
        if (inp_h_prev != nullptr) {
            pinned_h_off = total_bytes;
            total_bytes  = align64(total_bytes + (size_t) n_embd * sizeof(float));
        }
        for (size_t il = 0; il < n_layers; ++il) {
            if (il < inp_indices.size() && inp_indices[il] != nullptr && n_hist_bucket > 0) {
                pinned_idx_off[il] = total_bytes;
                total_bytes        = align64(total_bytes + (size_t) n_hist_bucket * sizeof(int32_t));
            }
            if (inp_kq_mask[il] != nullptr) {
                const size_t mask_elems = (size_t) n_kv_pad * (size_t) n_tokens;
                const size_t elem_bytes = (inp_kq_mask[il]->type == GGML_TYPE_F16)
                        ? sizeof(ggml_fp16_t)
                        : sizeof(float);
                pinned_mask_off[il] = total_bytes;
                total_bytes         = align64(total_bytes + mask_elems * elem_bytes);
            }
        }
        if (total_bytes == 0) {
            return;
        }

        pinned_buf = ggml_backend_buft_alloc_buffer(host_buft, total_bytes);
        if (pinned_buf != nullptr) {
            pinned_dev  = primary_dev;
            pinned_base = (uint8_t *) ggml_backend_buffer_get_base(pinned_buf);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        if (is_reserve || params.dfly_step == nullptr || params.sched != sched) {
            return false;
        }
        const auto * s = params.dfly_step;
        if (s->n_draft        != n_draft       ||
            s->need_probs     != need_probs    ||
            s->sparse         != sparse        ||
            s->n_kv_pad       != n_kv_pad      ||
            s->n_hist_bucket  != n_hist_bucket ||
            params.ubatch.n_tokens != n_tokens ||
            s->k_tgt_storage  != k_tgt_storage ||
            s->ctx_cells.size() != inp_indices.size()) {
            return false;
        }
        step = s;
        return true;
    }

    void set_input(const llama_ubatch * /*ubatch*/) override {
        ensure_pinned_staging();

        auto async_be = [&](ggml_tensor * t) -> ggml_backend_t {
            if (!pinned_base || !pinned_dev) {
                return nullptr;
            }
            ggml_backend_t be = tensor_async_backend(t);
            return (be != nullptr && ggml_backend_get_device(be) == pinned_dev) ? be : nullptr;
        };

        if (inp_h_prev != nullptr) {
            const size_t n_bytes = (size_t) n_embd * sizeof(float);
            ggml_backend_t be = async_be(inp_h_prev);
            if (be != nullptr) {
                float * dst = (float *) (pinned_base + pinned_h_off);
                if (step != nullptr && step->h_prev != nullptr) {
                    std::memcpy(dst, step->h_prev, n_bytes);
                } else {
                    std::memset(dst, 0, n_bytes);
                }
                ggml_backend_tensor_set_async(be, inp_h_prev, dst, 0, n_bytes);
            } else if (step != nullptr && step->h_prev != nullptr) {
                ggml_backend_tensor_set(inp_h_prev, step->h_prev, 0, n_bytes);
            } else {
                h_zero_buf.assign((size_t) n_embd, 0.0f);
                ggml_backend_tensor_set(inp_h_prev, h_zero_buf.data(), 0, n_bytes);
            }
        }

        const size_t n_layers = inp_kq_mask.size();
        for (size_t il = 0; il < n_layers; ++il) {
            int32_t n_hist = (int32_t) n_hist_bucket;
            if (step != nullptr && il < step->ctx_cells.size()) {
                n_hist = (int32_t) step->ctx_cells[il].size();
            }

            if (inp_indices[il] != nullptr && n_hist_bucket > 0) {
                const size_t idx_bytes = (size_t) n_hist_bucket * sizeof(int32_t);
                ggml_backend_t be = async_be(inp_indices[il]);
                int32_t * dst = nullptr;
                if (be != nullptr) {
                    dst = (int32_t *) (pinned_base + pinned_idx_off[il]);
                } else {
                    idx_buf.resize((size_t) n_hist_bucket);
                    dst = idx_buf.data();
                }

                if (step != nullptr && il < step->ctx_cells.size()) {
                    const auto & cells = step->ctx_cells[il];
                    const int32_t copy_n = std::min<int32_t>((int32_t) cells.size(), (int32_t) n_hist_bucket);
                    if (copy_n > 0) {
                        std::memcpy(dst, cells.data(), (size_t) copy_n * sizeof(int32_t));
                    }
                    const int32_t pad_cell = copy_n > 0 ? cells[0] : 0;
                    for (int64_t k = copy_n; k < n_hist_bucket; ++k) {
                        dst[(size_t) k] = pad_cell;
                    }
                } else {
                    std::memset(dst, 0, idx_bytes);
                }

                if (be != nullptr) {
                    ggml_backend_tensor_set_async(be, inp_indices[il], dst, 0, idx_bytes);
                } else {
                    ggml_backend_tensor_set(inp_indices[il], dst, 0, idx_bytes);
                }
            }

            if (inp_kq_mask[il] != nullptr) {
                const size_t mask_elems = (size_t) n_kv_pad * (size_t) n_tokens;
                ggml_backend_t be = async_be(inp_kq_mask[il]);
                if (inp_kq_mask[il]->type == GGML_TYPE_F16) {
                    mask_f32_buf.resize(mask_elems);
                    chonk::dfly21_fill_block_mask_padded_f32(
                            mask_f32_buf.data(), n_hist, (int32_t) n_hist_bucket, (int32_t) n_tokens, attn_causal);
                    if (be != nullptr) {
                        ggml_fp16_t * dst = (ggml_fp16_t *) (pinned_base + pinned_mask_off[il]);
                        ggml_fp32_to_fp16_row(mask_f32_buf.data(), dst, (int64_t) mask_elems);
                        ggml_backend_tensor_set_async(be, inp_kq_mask[il], dst, 0, mask_elems * sizeof(ggml_fp16_t));
                    } else {
                        mask_f16_buf.resize(mask_elems);
                        ggml_fp32_to_fp16_row(mask_f32_buf.data(), mask_f16_buf.data(), (int64_t) mask_elems);
                        ggml_backend_tensor_set(inp_kq_mask[il], mask_f16_buf.data(), 0, mask_elems * sizeof(ggml_fp16_t));
                    }
                } else {
                    if (be != nullptr) {
                        float * dst = (float *) (pinned_base + pinned_mask_off[il]);
                        chonk::dfly21_fill_block_mask_padded_f32(
                                dst, n_hist, (int32_t) n_hist_bucket, (int32_t) n_tokens, attn_causal);
                        ggml_backend_tensor_set_async(be, inp_kq_mask[il], dst, 0, mask_elems * sizeof(float));
                    } else {
                        mask_f32_buf.resize(mask_elems);
                        chonk::dfly21_fill_block_mask_padded_f32(
                                mask_f32_buf.data(), n_hist, (int32_t) n_hist_bucket, (int32_t) n_tokens, attn_causal);
                        ggml_backend_tensor_set(inp_kq_mask[il], mask_f32_buf.data(), 0, mask_elems * sizeof(float));
                    }
                }
            }
        }

        step = nullptr;
    }
};

} // namespace

void llama_model_hy_v4_flash_dfly::load_arch_hparams(llama_model_loader & ml) {
    auto & hp = hparams;

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hp.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hp.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hp.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hp.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hp.n_embd_head_v_mla_impl);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hp.rope_sections, 4, false);

    // DFly2.1 metadata keys (dfly2.*)
    ml.get_key(LLM_KV_DFLY2_BLOCK_SIZE,                       dfly.block_size,                false);
    {
        uint32_t mask_u32 = (uint32_t) dfly.mask_token_id;
        if (ml.get_key(LLM_KV_DFLY2_MASK_TOKEN_ID, mask_u32, false)) {
            dfly.mask_token_id = (int32_t) mask_u32;
        }
    }
    ml.get_arr(LLM_KV_DFLY2_TARGET_KV_LAYERS,                 dfly.target_kv_layers,          true);
    if (!ml.get_arr(LLM_KV_DFLY2_TARGET_INDEX_LAYERS,         dfly.target_index_layers,       false)) {
        dfly.target_index_layers = dfly.target_kv_layers;
    }
    ml.get_key(LLM_KV_DFLY2_TARGET_INDEX_TOPK,                dfly.target_index_topk,         false);
    ml.get_key(LLM_KV_DFLY2_CONTEXT_LOCAL_WINDOW,             dfly.context_local_window,      false);
    ml.get_key(LLM_KV_DFLY2_MTP_FUSION,                       dfly.mtp_fusion,                false);
    ml.get_key(LLM_KV_DFLY2_SAMPLE_FROM_ANCHOR,               dfly.sample_from_anchor,        false);
    ml.get_key(LLM_KV_DFLY2_ATTN_POST_PROJ_NORM,              dfly.attn_post_proj_norm,       false);
    ml.get_key(LLM_KV_DFLY2_ATTN_CAUSAL,                      dfly.attn_causal,               false);
    ml.get_key(LLM_KV_DFLY2_GATED_MLA,                        dfly.gated_mla,                 false);
    ml.get_key(LLM_KV_DFLY2_LEARNABLE_SINK,                   dfly.learnable_sink,            false);
    ml.get_key(LLM_KV_DFLY2_HAS_OWN_LM_HEAD,                  dfly.has_own_lm_head,           false);
    ml.get_key(LLM_KV_DFLY2_ENABLE_LM_HEAD_FP32,              dfly.enable_lm_head_fp32,       false);
    ml.get_key(LLM_KV_DFLY2_ENABLE_HIDDEN_CORRECTION,         dfly.enable_hidden_correction,  false);
    ml.get_key(LLM_KV_DFLY2_ENABLE_LOGIT_CORRECTION,          dfly.enable_logit_correction,   false);
    ml.get_key(LLM_KV_DFLY2_LOGIT_CORRECTION_RANK,            dfly.lc_rank,                   false);
    dfly.lc_intermediate_size = hp.n_embd;
    ml.get_key(LLM_KV_DFLY2_LOGIT_CORRECTION_INTERMEDIATE_SIZE, dfly.lc_intermediate_size,    false);
    dfly.lc_num_slots = dfly.block_size > 1 ? dfly.block_size - 1 : 7u;
    ml.get_key(LLM_KV_DFLY2_LOGIT_CORRECTION_NUM_SLOTS,       dfly.lc_num_slots,              false);
    ml.get_key(LLM_KV_DFLY2_ENABLE_CONFIDENCE_HEAD,           dfly.enable_confidence_head,    false);
    ml.get_key(LLM_KV_DFLY2_CONFIDENCE_HEAD_WITH_LC,          dfly.confidence_head_with_lc,   false);
    ml.get_key(LLM_KV_DFLY2_TARGET_ARCH,                      dfly.target_arch,               false);
    ml.get_key(LLM_KV_DFLY2_TARGET_NUM_HIDDEN_LAYERS,         dfly.target_num_hidden_layers,  false);
    dfly.target_hidden_size = hp.n_embd;
    ml.get_key(LLM_KV_DFLY2_TARGET_HIDDEN_SIZE,               dfly.target_hidden_size,        false);

    // Mirror key dimensions into common hparams slots used by context/speculative sizing.
    hp.dflash_block_size = dfly.block_size;
    hp.indexer_top_k     = dfly.target_index_topk;
    hp.causal_attn       = dfly.attn_causal;
    target_layer_ids     = dfly.target_kv_layers;

    if (dfly.block_size < 2) {
        throw std::runtime_error("hy_v4_flash_dfly: dfly2.block_size must be >= 2");
    }
    if (dfly.target_kv_layers.size() != hp.n_layer() || dfly.target_index_layers.size() != hp.n_layer()) {
        throw std::runtime_error("hy_v4_flash_dfly: target_kv_layers / target_index_layers size must match block_count");
    }
    if (!hp.is_mla() || hp.n_lora_q == 0 || hp.n_embd_head_k_mla() <= hp.n_rot()) {
        throw std::runtime_error("hy_v4_flash_dfly: invalid MLA geometry");
    }
    if (dfly.enable_hidden_correction) {
        throw std::runtime_error("hy_v4_flash_dfly: hidden_correction is not supported (expected DFly2.1 logit_correction)");
    }
    if (dfly.mtp_fusion != "fuse012" && dfly.mtp_fusion != "slot0") {
        throw std::runtime_error("hy_v4_flash_dfly: unsupported dfly2.mtp_fusion '" + dfly.mtp_fusion + "'");
    }
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        if (hp.n_head_kv(il) != 1) {
            throw std::runtime_error(format("hy_v4_flash_dfly: layer %u has n_head_kv=%u, expected 1 for MLA",
                    il, hp.n_head_kv(il)));
        }
    }
}

void llama_model_hy_v4_flash_dfly::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t q_lora_rank       = hparams.n_lora_q;
    const int64_t kv_lora_rank      = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
    const int64_t qk_nope_head_dim  = n_embd_head_k_mla - n_rot;

    // token_embd and output are borrowed from target ctx_other when has_own_lm_head == false.
    if (dfly.has_own_lm_head) {
        tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
        output   = create_tensor(tn(LLM_TENSOR_OUTPUT,     "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    }

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);

    // MTP fusion tensors
    dfly_mtp_enorm   = create_tensor(tn(LLM_TENSOR_DFLY2_MTP_ENORM,   "weight"), { n_embd }, 0);
    dfly_mtp_hnorm   = create_tensor(tn(LLM_TENSOR_DFLY2_MTP_HNORM,   "weight"), { n_embd }, 0);
    dfly_mtp_eh_proj = create_tensor(tn(LLM_TENSOR_DFLY2_MTP_EH_PROJ, "weight"), { 2 * n_embd, n_embd }, 0);
    dfly_mtp_gate    = create_tensor(tn(LLM_TENSOR_DFLY2_MTP_GATE,    "weight"), { n_embd }, 0);

    const int gate12_flags = (dfly.mtp_fusion == "fuse012") ? 0 : TENSOR_NOT_REQUIRED;
    dfly_mtp_gate1 = create_tensor(tn(LLM_TENSOR_DFLY2_MTP_GATE1, "weight"), { n_embd }, gate12_flags);
    dfly_mtp_gate2 = create_tensor(tn(LLM_TENSOR_DFLY2_MTP_GATE2, "weight"), { n_embd }, gate12_flags);

    // Logit correction tensors
    if (dfly.enable_logit_correction) {
        const int64_t lc_inter = (int64_t) dfly.lc_intermediate_size;
        const int64_t lc_rank  = (int64_t) dfly.lc_rank;
        const int64_t lc_slots = (int64_t) dfly.lc_num_slots;

        dfly_lc_hidden_norm = create_tensor(tn(LLM_TENSOR_DFLY2_LC_HIDDEN_NORM, "weight"), { n_embd }, 0);
        dfly_lc_embed_norm  = create_tensor(tn(LLM_TENSOR_DFLY2_LC_EMBED_NORM,  "weight"), { n_embd }, 0);
        dfly_lc_gate        = create_tensor(tn(LLM_TENSOR_DFLY2_LC_GATE,        "weight"), { 2 * n_embd, lc_inter }, 0);
        dfly_lc_up          = create_tensor(tn(LLM_TENSOR_DFLY2_LC_UP,          "weight"), { 2 * n_embd, lc_inter }, 0);
        dfly_lc_down        = create_tensor(tn(LLM_TENSOR_DFLY2_LC_DOWN,        "weight"), { lc_inter, lc_rank }, 0);
        dfly_lc_out         = create_tensor(tn(LLM_TENSOR_DFLY2_LC_OUT,         "weight"), { lc_rank, n_vocab }, 0);
        dfly_lc_slot_scale  = create_tensor(tn(LLM_TENSOR_DFLY2_LC_SLOT_SCALE,  "weight"), { lc_slots }, 0);
    }

    // Confidence head tensors
    if (dfly.enable_confidence_head) {
        const int64_t conf_in = n_embd + (dfly.confidence_head_with_lc ? (int64_t) dfly.lc_rank : 0);
        dfly_conf_proj   = create_tensor(tn(LLM_TENSOR_DFLY2_CONF_PROJ, "weight"), { conf_in, 1 }, 0);
        dfly_conf_proj_b = create_tensor(tn(LLM_TENSOR_DFLY2_CONF_PROJ, "bias"),   { 1 }, TENSOR_NOT_REQUIRED);
    }

    // 5 repeating MLA + dense SwiGLU layers
    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const int64_t n_ff_i = hparams.n_ff(i);

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), { n_embd }, 0);
        layer.ffn_norm       = create_tensor(tn(LLM_TENSOR_FFN_NORM,       "weight", i), { n_embd }, 0);
        layer.wq_a           = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,       "weight", i), { n_embd, q_lora_rank }, 0);
        layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,  "weight", i), { q_lora_rank }, 0);
        layer.wq_b           = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,       "weight", i), { q_lora_rank, n_head * n_embd_head_k_mla }, 0);
        layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), { n_embd, kv_lora_rank + n_rot }, 0);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), { kv_lora_rank }, 0);
        layer.wkv_b          = create_tensor(tn(LLM_TENSOR_ATTN_KV_B,      "weight", i),
                { kv_lora_rank, n_head * (qk_nope_head_dim + n_embd_head_v_mla) }, 0);

        if (dfly.learnable_sink) {
            layer.attn_sinks = create_tensor(tn(LLM_TENSOR_ATTN_SINKS, "weight", i), { n_head }, 0);
            if (layer.attn_sinks->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("hy_v4_flash_dfly: %s must be F32", layer.attn_sinks->name));
            }
        }
        if (dfly.gated_mla) {
            layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), { n_embd, n_head * n_embd_head_v_mla }, 0);
        }
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_head * n_embd_head_v_mla, n_embd }, 0);
        if (dfly.attn_post_proj_norm) {
            layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), { n_embd }, 0);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff_i }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff_i }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff_i, n_embd }, 0);
    }
}

bool llama_model_hy_v4_flash_dfly::load_tensors(llama_model_loader & ml) {
    if (!llama_model_base::load_tensors(ml)) {
        return false;
    }
    for (auto & layer : layers) {
        if (layer.wkv_b) {
            split_mla_kv_b_f16(layer.wkv_b, layer.wk_b, layer.wv_b);
        }
    }
    return true;
}

llama_rope_params llama_model_hy_v4_flash_dfly::get_rope_params(const llama_cparams & cparams, int il) const {
    if (cparams.ctx_other != nullptr) {
        const auto & target = *cparams.ctx_other;
        auto rp = target.get_model().get_rope_params(target.get_cparams(), dfly.target_kv_layers[il]);
        // Text positions are identical across the target's IMRoPE axes, so NeoX on reordered pairs is exact.
        if (rp.type == LLAMA_ROPE_TYPE_IMROPE) {
            rp.type = LLAMA_ROPE_TYPE_NEOX;
        }
        return rp;
    }
    auto rp = llama_model::get_rope_params(cparams, il);
    if (rp.type == LLAMA_ROPE_TYPE_IMROPE) {
        rp.type = LLAMA_ROPE_TYPE_NEOX;
    }
    return rp;
}

uint32_t llama_model_hy_v4_flash_dfly::graph_nodes_per_tensor() const {
    return 64;
}

std::unique_ptr<llm_graph_context> llama_model_hy_v4_flash_dfly::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph_dfly21>(*this, params);
}

llama_model_hy_v4_flash_dfly::graph_dfly21::graph_dfly21(
        const llama_model_hy_v4_flash_dfly & model,
        const llm_graph_params & params) :
    llm_graph_context(params) {
    const auto & dfly = model.dfly;
    const auto * step = params.dfly_step;
    const bool is_reserve = (step == nullptr);

    const int64_t kv_lora_rank        = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla   = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_rot;
    const int64_t k_dim               = kv_lora_rank + n_rot;
    const float   kq_scale            = 1.0f / sqrtf((float) n_embd_head_k_mla);

    const llama_model * tgt_model = cparams.ctx_other ? &cparams.ctx_other->get_model() : nullptr;
    ggml_tensor * tok_embd = model.tok_embd ? model.tok_embd : (tgt_model ? tgt_model->tok_embd : nullptr);
    ggml_tensor * lm_head  = model.output   ? model.output   : (tgt_model ? (tgt_model->output ? tgt_model->output : tgt_model->tok_embd) : nullptr);
    GGML_ASSERT(tok_embd != nullptr && lm_head != nullptr);

    const bool tgt_mrope = tgt_model ? tgt_model->hparams.use_mrope() : hparams.use_mrope();
    const int64_t n_vocab = lm_head->ne[1];

    const int32_t max_slots = (int32_t) std::min<uint32_t>(
            dfly.block_size > 1 ? dfly.block_size - 1 : 1u,
            dfly.enable_logit_correction ? dfly.lc_num_slots : (dfly.block_size > 1 ? dfly.block_size - 1 : 1u));
    const int32_t n_draft = is_reserve
            ? std::min<int32_t>(max_slots, dfly.sample_from_anchor ? (int32_t) n_tokens : (int32_t) n_tokens - 1)
            : std::min<int32_t>(step->n_draft, max_slots);

    const int64_t reserve_max_hist = dfly.target_index_topk > 0
            ? (int64_t) dfly.target_index_topk
            : (int64_t) n_ctx;
    const int64_t n_kv_pad = is_reserve
            ? chonk::dfly21_bucket_kv_pad(reserve_max_hist + n_tokens)
            : step->n_kv_pad;
    const int64_t n_hist_bucket = is_reserve ? (n_kv_pad - n_tokens) : step->n_hist_bucket;
    GGML_ASSERT(n_kv_pad >= 256 && n_kv_pad % 256 == 0);
    GGML_ASSERT(n_hist_bucket >= 0 && n_hist_bucket + n_tokens == n_kv_pad);

    const bool need_probs = is_reserve || step->need_probs;

    auto step_inp = std::make_unique<dfly21_step_input>();
    step_inp->sched         = sched;
    step_inp->n_embd        = n_embd;
    step_inp->n_tokens      = n_tokens;
    step_inp->n_kv_pad      = n_kv_pad;
    step_inp->n_hist_bucket = n_hist_bucket;
    step_inp->n_draft       = n_draft;
    step_inp->need_probs    = need_probs;
    step_inp->sparse        = is_reserve ? false : step->sparse;
    step_inp->attn_causal   = dfly.attn_causal;
    step_inp->is_reserve    = is_reserve;
    step_inp->step          = step;
    step_inp->inp_indices.assign((size_t) n_layer, nullptr);
    step_inp->inp_kq_mask.assign((size_t) n_layer, nullptr);
    if (!is_reserve) {
        step_inp->k_tgt_storage = step->k_tgt_storage;
    }

    ggml_tensor * inp_tokens = build_inp_tokens();
    ggml_tensor * inp_pos    = ggml_view_1d(ctx0, build_inp_pos(), n_tokens, 0);

    auto rotate = [&](ggml_tensor * x, ggml_tensor * pos, int il) {
        x = tgt_mrope ? hy_v4_flash_rope_to_neox(ctx0, x) : ggml_cont(ctx0, x);
        return build_rope(x, pos, il);
    };

    // Embed input block tokens [n_embd, n_tokens] via target tok_embd.
    ggml_tensor * raw_emb    = ggml_get_rows(ctx0, tok_embd, inp_tokens);
    ggml_tensor * anchor_emb = ggml_view_2d(ctx0, raw_emb, n_embd, 1, raw_emb->nb[1], 0);
    ggml_tensor * inpL       = raw_emb;
    cb(inpL, "dfly21_inp_embd", -1);

    // MTP fusion ("fuse012" or "slot0")
    {
        ggml_tensor * inp_h_prev = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, 1);
        ggml_set_input(inp_h_prev);
        step_inp->inp_h_prev = inp_h_prev;

        ggml_tensor * en    = build_norm(anchor_emb, model.dfly_mtp_enorm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * hn    = build_norm(inp_h_prev, model.dfly_mtp_hnorm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * cat   = ggml_concat(ctx0, en, hn, 0); // [2*n_embd, 1]
        ggml_tensor * fused = build_lora_mm(model.dfly_mtp_eh_proj, cat); // [n_embd, 1]

        ggml_tensor * delta = ggml_mul(ctx0, fused, model.dfly_mtp_gate);
        if (dfly.mtp_fusion == "fuse012") {
            if (n_tokens >= 2 && model.dfly_mtp_gate1 != nullptr) {
                ggml_tensor * d1 = ggml_mul(ctx0, fused, model.dfly_mtp_gate1);
                delta = ggml_concat(ctx0, delta, d1, 1);
            }
            if (n_tokens >= 3 && model.dfly_mtp_gate2 != nullptr) {
                ggml_tensor * d2 = ggml_mul(ctx0, fused, model.dfly_mtp_gate2);
                delta = ggml_concat(ctx0, delta, d2, 1);
            }
        }
        if (delta->ne[1] < n_tokens) {
            delta = ggml_pad_ext(ctx0, delta, 0, 0, 0, n_tokens - delta->ne[1], 0, 0, 0, 0);
        }
        inpL = ggml_add(ctx0, inpL, delta);
        cb(inpL, "dfly21_mtp_fused", -1);
    }

    // 5 dense MLA + SwiGLU draft layers sharing target KV history (zero persistent draft KV cache).
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * u = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(u, "attn_norm", il);

        // Query projection (LoRA MLA)
        ggml_tensor * qr = build_lora_mm(layer.wq_a, u);
        qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * q  = build_lora_mm(layer.wq_b, qr);

        const size_t q_stride = ggml_row_size(q->type, n_embd_head_k_mla);
        ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, n_tokens,
                q_stride, q_stride * n_head, 0);
        ggml_tensor * q_pe   = ggml_view_3d(ctx0, q, n_rot, n_head, n_tokens,
                q_stride, q_stride * n_head, ggml_row_size(q->type, n_embd_head_qk_nope));

        q_pe = rotate(q_pe, inp_pos, il);

        q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
        ggml_tensor * q_nope_abs = build_lora_mm(layer.wk_b, q_nope);
        q_nope_abs = ggml_permute(ctx0, q_nope_abs, 0, 2, 1, 3);

        ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_abs, q_pe, 0); // [576, n_head, n_tokens]

        // Draft-side K/V projection for the query block tokens
        ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, u);
        ggml_tensor * draft_kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, k_dim), 0);
        ggml_tensor * draft_k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_rot, 1, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, k_dim),
                ggml_row_size(kv_cmpr_pe->type, k_dim),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

        draft_kv_cmpr = build_norm(draft_kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
        draft_k_pe    = rotate(draft_k_pe, inp_pos, il);

        ggml_tensor * draft_k = ggml_concat(ctx0, draft_kv_cmpr,
                ggml_reshape_2d(ctx0, draft_k_pe, n_rot, n_tokens), 0); // [576, n_tokens]

        // Gather target KV history into a fixed 256-aligned bucket (padded indices point to a valid cell
        // and are masked to -INFINITY so CUDA fattn selects BEST_FATTN_KERNEL_MMA_F16 with static shapes).
        ggml_tensor * hist_k = nullptr;
        if (n_hist_bucket > 0) {
            if (!is_reserve) {
                ggml_tensor * indices = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_hist_bucket);
                ggml_set_input(indices);
                step_inp->inp_indices[(size_t) il] = indices;
                ggml_tensor * storage = step->k_tgt_storage[(size_t) il];
                GGML_ASSERT(storage != nullptr && storage->ne[0] == k_dim);
                hist_k = ggml_get_rows(ctx0,
                        ggml_reshape_2d(ctx0, storage, k_dim, ggml_nrows(storage)), indices);
            } else {
                hist_k = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, k_dim, n_hist_bucket);
            }
        }

        ggml_tensor * keys_2d = hist_k ? ggml_concat(ctx0, hist_k, draft_k, 1) : draft_k;
        GGML_ASSERT(keys_2d->ne[1] == n_kv_pad);
        // Cast keys_2d to F16 once before reshaping K and viewing V so V_is_K_view == true in fattn.cu.
        if (cparams.flash_attn && keys_2d->type != GGML_TYPE_F16) {
            keys_2d = ggml_cast(ctx0, keys_2d, GGML_TYPE_F16);
        }
        ggml_tensor * keys   = ggml_reshape_3d(ctx0, keys_2d, k_dim, 1, n_kv_pad);
        ggml_tensor * values = ggml_view_3d(ctx0, keys, kv_lora_rank, 1, n_kv_pad, keys->nb[1], keys->nb[2], 0);

        const ggml_type mask_type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor * kq_mask = ggml_new_tensor_4d(ctx0, mask_type, n_kv_pad, n_tokens, 1, 1);
        ggml_set_input(kq_mask);
        step_inp->inp_kq_mask[(size_t) il] = kq_mask;

        ggml_tensor * kqv = build_attn_mha(
                Qcur, keys, values,
                kq_mask, nullptr, nullptr, nullptr,
                layer.attn_sinks, layer.wv_b,
                0, kq_scale, il);

        if (layer.wqkv_gate != nullptr) {
            ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, u));
            kqv = ggml_mul(ctx0, kqv, gate);
        }

        ggml_tensor * attn_out = build_lora_mm(layer.wo, kqv);
        if (layer.attn_post_norm != nullptr) {
            attn_out = build_norm(attn_out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
        }
        cb(attn_out, "attn_out", il);

        inpL = ggml_add(ctx0, inpL, attn_out);

        // Dense SwiGLU MLP (no post-FFN norm, no SwiGLU clamp)
        ggml_tensor * ffn_in  = build_norm(inpL, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * ffn_out = build_ffn(ffn_in,
                layer.ffn_up,   nullptr,
                layer.ffn_gate, nullptr,
                layer.ffn_down, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_out, "ffn_out", il);

        inpL = ggml_add(ctx0, inpL, ffn_out);
        cb(inpL, "l_out", il);
    }

    // Final backbone RMSNorm -> [n_embd, n_tokens]
    ggml_tensor * out_h = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(out_h, "dfly21_out_h", -1);

    if (n_draft <= 0) {
        res->t_embd = out_h;
        ggml_build_forward_expand(gf, out_h);
        res->add_input(std::move(step_inp));
        return;
    }

    // One batched LM-head GEMM for all query slots: [n_vocab, n_tokens]
    ggml_tensor * base_logits = build_lora_mm(lm_head, out_h);
    cb(base_logits, "dfly21_base_logits", -1);

    const int32_t slot_offset = dfly.sample_from_anchor ? 0 : 1;

    ggml_tensor * h_lc_norm_all = dfly.enable_logit_correction
            ? build_norm(out_h, model.dfly_lc_hidden_norm, nullptr, LLM_NORM_RMS, -1)
            : nullptr;
    ggml_tensor * e_anchor_lc_norm = dfly.enable_logit_correction
            ? build_norm(anchor_emb, model.dfly_lc_embed_norm, nullptr, LLM_NORM_RMS, -1)
            : nullptr;

    ggml_tensor * prev_tok_t = nullptr;

    for (int32_t s = 0; s < n_draft; ++s) {
        const int32_t col = s + slot_offset;
        ggml_tensor * h_s = ggml_cont(ctx0,
                ggml_view_2d(ctx0, out_h, n_embd, 1, out_h->nb[1], (size_t) col * out_h->nb[1]));
        ggml_tensor * base_s = ggml_view_2d(ctx0, base_logits, n_vocab, 1, base_logits->nb[1],
                (size_t) col * base_logits->nb[1]);

        ggml_tensor * logits_s = base_s;
        ggml_tensor * lc_low   = nullptr;

        if (dfly.enable_logit_correction) {
            ggml_tensor * h_s_norm = ggml_cont(ctx0,
                    ggml_view_2d(ctx0, h_lc_norm_all, n_embd, 1, h_lc_norm_all->nb[1], (size_t) col * h_lc_norm_all->nb[1]));
            ggml_tensor * e_prev_norm = (s == 0)
                    ? e_anchor_lc_norm
                    : build_norm(ggml_get_rows(ctx0, tok_embd, prev_tok_t), model.dfly_lc_embed_norm, nullptr, LLM_NORM_RMS, -1);

            ggml_tensor * c_in = ggml_concat(ctx0, h_s_norm, e_prev_norm, 0); // [2*n_embd, 1]
            ggml_tensor * cg   = ggml_silu(ctx0, build_lora_mm(model.dfly_lc_gate, c_in));
            ggml_tensor * cu   = build_lora_mm(model.dfly_lc_up, c_in);
            lc_low             = build_lora_mm(model.dfly_lc_down, ggml_mul(ctx0, cg, cu)); // [lc_rank, 1]

            ggml_tensor * scale_s = ggml_view_1d(ctx0, model.dfly_lc_slot_scale, 1,
                    (size_t) s * model.dfly_lc_slot_scale->nb[0]);
            lc_low = ggml_mul(ctx0, lc_low, scale_s);

            ggml_tensor * delta_s = build_lora_mm(model.dfly_lc_out, lc_low); // [n_vocab, 1]
            logits_s = ggml_add(ctx0, base_s, delta_s);
        }

        // Greedy draft token pick
        ggml_tensor * tok_s = ggml_argmax(ctx0, logits_s); // I32 [1]
        prev_tok_t = tok_s;
        res->t_dfly_tokens = res->t_dfly_tokens ? ggml_concat(ctx0, res->t_dfly_tokens, tok_s, 0) : tok_s;

        if (need_probs) {
            ggml_tensor * prob_s = nullptr;
            if (dfly.enable_confidence_head && model.dfly_conf_proj != nullptr) {
                ggml_tensor * conf_in = (dfly.confidence_head_with_lc && lc_low != nullptr)
                        ? ggml_concat(ctx0, h_s, lc_low, 0)
                        : h_s;
                ggml_tensor * conf_logit = build_lora_mm(model.dfly_conf_proj, conf_in); // [1, 1]
                if (model.dfly_conf_proj_b != nullptr) {
                    conf_logit = ggml_add(ctx0, conf_logit, model.dfly_conf_proj_b);
                }
                prob_s = ggml_reshape_1d(ctx0, ggml_sigmoid(ctx0, conf_logit), 1);
            } else {
                ggml_tensor * sm = ggml_reshape_2d(ctx0, ggml_soft_max(ctx0, logits_s), 1, n_vocab);
                prob_s = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, sm, tok_s), 1);
            }
            res->t_dfly_probs = res->t_dfly_probs ? ggml_concat(ctx0, res->t_dfly_probs, prob_s, 0) : prob_s;
        }
    }

    cb(res->t_dfly_tokens, "dfly21_draft_toks", -1);
    ggml_set_output(res->t_dfly_tokens);
    ggml_build_forward_expand(gf, res->t_dfly_tokens);

    if (res->t_dfly_probs) {
        cb(res->t_dfly_probs, "dfly21_draft_conf", -1);
        ggml_set_output(res->t_dfly_probs);
        ggml_build_forward_expand(gf, res->t_dfly_probs);
    }

    res->add_input(std::move(step_inp));
}

bool llama_chonk_model_is_dfly21(const llama_model * model) {
    return model != nullptr && model->arch == LLM_ARCH_HY_V4_FLASH_DFLY;
}

int32_t llama_chonk_dfly21_block_size(const llama_model * model) {
    if (!llama_chonk_model_is_dfly21(model)) {
        return 0;
    }
    return (int32_t) static_cast<const llama_model_hy_v4_flash_dfly *>(model)->dfly.block_size;
}

void llama_chonk_set_dfly21_capture(llama_context * ctx_tgt, const llama_model * model_dft) {
    if (ctx_tgt) {
        ctx_tgt->set_dfly21_capture(model_dft);
    }
}

int32_t llama_chonk_dfly21_draft(
        llama_context * ctx_dft,
        llama_seq_id    seq_id,
        llama_token     anchor_token,
        llama_pos       anchor_pos,
        const float   * h_prev,
        int32_t         n_draft_max,
        llama_token   * draft_out,
        float         * conf_out) {
    return ctx_dft
            ? ctx_dft->dfly21_draft(seq_id, anchor_token, anchor_pos, h_prev, n_draft_max, draft_out, conf_out)
            : 0;
}

float llama_chonk_dfly21_conf_thresh_from_env(void) {
    return chonk::dfly21_conf_thresh_from_env();
}

int32_t llama_chonk_dfly21_apply_conf_truncation(
        int32_t       n_draft,
        const float * conf,
        float         conf_thresh,
        int32_t       n_min,
        int32_t       n_max) {
    return chonk::dfly21_apply_conf_truncation(n_draft, conf, conf_thresh, n_min, n_max);
}

bool llama_chonk_dfly21_inspect_model(const llama_model * model, llama_chonk_dfly21_model_info * out) {
    if (!llama_chonk_model_is_dfly21(model) || !out) {
        return false;
    }
    const auto & dm = static_cast<const llama_model_hy_v4_flash_dfly &>(*model);
    const auto & hp = dm.hparams;
    const auto & df = dm.dfly;

    out->n_layer             = hp.n_layer();
    out->n_embd              = hp.n_embd;
    out->n_ff                = hp.n_ff(0);
    out->n_head              = hp.n_head(0);
    out->n_head_kv           = hp.n_head_kv(0);
    out->n_lora_q            = hp.n_lora_q;
    out->n_lora_kv           = hp.n_lora_kv;
    out->block_size          = df.block_size;
    out->mask_token_id       = df.mask_token_id;
    out->target_index_topk   = df.target_index_topk;
    out->lc_rank             = df.lc_rank;
    out->lc_inter            = df.lc_intermediate_size;
    out->lc_num_slots        = df.lc_num_slots;
    out->n_tensors_loaded    = (uint32_t) dm.tensors_by_name.size();
    out->sample_from_anchor  = df.sample_from_anchor;
    out->attn_causal         = df.attn_causal;
    out->attn_post_proj_norm = df.attn_post_proj_norm;
    out->has_own_lm_head     = df.has_own_lm_head;
    out->enable_lc           = df.enable_logit_correction;
    out->enable_conf         = df.enable_confidence_head;
    out->conf_with_lc        = df.confidence_head_with_lc;
    out->tok_embd_present    = dm.tok_embd != nullptr;
    out->output_present      = dm.output != nullptr;
    out->mtp_fusion          = df.mtp_fusion;
    out->target_kv_layers    = df.target_kv_layers;
    out->target_index_layers = df.target_index_layers;

    out->n_kv_b_splits = 0;
    out->splits_finite = true;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        const auto & layer = dm.layers[il];
        if (!layer.wk_b || !layer.wv_b) {
            out->splits_finite = false;
            continue;
        }
        if (out->n_kv_b_splits == 0) {
            for (int d = 0; d < 3; ++d) {
                out->wk_b_ne[d] = layer.wk_b->ne[d];
                out->wv_b_ne[d] = layer.wv_b->ne[d];
            }
        }
        out->n_kv_b_splits++;
        // Sample first 64 FP16 values from each split tensor to verify finite non-zero conversion.
        const int64_t probe = std::min<int64_t>(64, ggml_nelements(layer.wk_b));
        std::vector<ggml_fp16_t> buf_k((size_t) probe);
        std::vector<ggml_fp16_t> buf_v((size_t) probe);
        ggml_backend_tensor_get(layer.wk_b, buf_k.data(), 0, (size_t) probe * sizeof(ggml_fp16_t));
        ggml_backend_tensor_get(layer.wv_b, buf_v.data(), 0, (size_t) probe * sizeof(ggml_fp16_t));
        std::vector<float> fk((size_t) probe);
        std::vector<float> fv((size_t) probe);
        ggml_fp16_to_fp32_row(buf_k.data(), fk.data(), probe);
        ggml_fp16_to_fp32_row(buf_v.data(), fv.data(), probe);
        for (int64_t j = 0; j < probe; ++j) {
            if (!std::isfinite(fk[(size_t) j]) || !std::isfinite(fv[(size_t) j])) {
                out->splits_finite = false;
            }
        }
    }
    return true;
}

bool llama_chonk_dfly21_selftest_kv_capture(void) {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_HY_V4_FLASH, llama_model_default_params()));
    if (!model) {
        return false;
    }
    auto & hp = model->hparams;
    hp = {};
    hp.n_layer_all = 2;
    hp.n_embd = 16;
    hp.n_ctx_train = 64;
    hp.n_head_arr.fill(2);
    hp.n_head_kv_arr.fill(1);
    std::iota(hp.kv_source_impl.begin(), hp.kv_source_impl.end(), 0);
    hp.n_embd_head_k_full = 8;
    hp.n_embd_head_v_full = 8;
    hp.n_embd_head_k_swa  = 8;
    hp.n_embd_head_v_swa  = 8;
    hp.n_lora_kv          = 4;
    hp.n_rot_full         = 4;
    hp.n_embd_head_k_mla_impl = 8;
    hp.n_embd_head_v_mla_impl = 8;
    hp.indexer_head_size  = 4;
    hp.indexer_n_head     = 2;
    hp.indexer_top_k      = 16;
    hp.swa_type           = LLAMA_SWA_TYPE_STANDARD;
    hp.n_swa              = 16;
    hp.is_swa_impl.fill(0);
    hp.is_swa_impl[1]     = 1;
    hp.is_indexer_full_impl.fill(0);
    hp.is_indexer_full_impl[0] = 1;
    model->layers.resize(2);

    llama_kv_cache_dsa_iswa cache(
            *model, /*no_alloc=*/ false, GGML_TYPE_F16, GGML_TYPE_F16,
            /*v_trans=*/ false, /*offload=*/ false, /*swa_full=*/ true, /*unified=*/ true,
            /*kv_size=*/ 32, /*n_seq_max=*/ 2, /*n_ubatch=*/ 8,
            nullptr, nullptr, nullptr);

    for (llama_seq_id seq : { 0, 1 }) {
        for (llama_pos pos : { 4, 5, 6 }) {
            auto & row = cache.dfly_rows[{ seq, pos }];
            row.hidden = { (float) seq, (float) pos };
            row.picks[0] = { 0, 1, 2, 3 };
        }
    }
    // Verify rollback of rejected draft suffix [5, +inf) on seq 0 keeps anchor_pos - 1 = 4.
    if (!cache.seq_rm(0, 5, -1)) {
        return false;
    }
    if (cache.dfly_rows.size() != 4 || !cache.dfly_rows.count({ 0, 4 }) || cache.dfly_rows.count({ 0, 5 })) {
        return false;
    }
    // Verify seq_cp discards dst rows.
    cache.seq_cp(0, 1, 0, -1);
    if (cache.dfly_rows.size() != 1 || cache.dfly_rows.count({ 1, 4 })) {
        return false;
    }
    // Verify seq_keep keeps only the target sequence.
    cache.dfly_rows[{ 1, 7 }].hidden = { 1.0f, 7.0f };
    cache.seq_keep(1);
    if (cache.dfly_rows.size() != 1 || !cache.dfly_rows.count({ 1, 7 })) {
        return false;
    }
    cache.clear(false);
    return cache.dfly_rows.empty();
}

bool llama_chonk_dfly21_selftest_dfly_rows_bounded(void) {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_HY_V4_FLASH, llama_model_default_params()));
    if (!model) {
        return false;
    }
    auto & hp = model->hparams;
    hp = {};
    hp.n_layer_all = 2;
    hp.n_embd = 16;
    hp.n_ctx_train = 64;
    hp.n_head_arr.fill(2);
    hp.n_head_kv_arr.fill(1);
    std::iota(hp.kv_source_impl.begin(), hp.kv_source_impl.end(), 0);
    hp.n_embd_head_k_full = 8;
    hp.n_embd_head_v_full = 8;
    hp.n_embd_head_k_swa  = 8;
    hp.n_embd_head_v_swa  = 8;
    hp.n_lora_kv          = 4;
    hp.n_rot_full         = 4;
    hp.n_embd_head_k_mla_impl = 8;
    hp.n_embd_head_v_mla_impl = 8;
    hp.indexer_head_size  = 4;
    hp.indexer_n_head     = 2;
    hp.indexer_top_k      = 16;
    hp.swa_type           = LLAMA_SWA_TYPE_STANDARD;
    hp.n_swa              = 16;
    hp.is_swa_impl.fill(0);
    hp.is_swa_impl[1]     = 1;
    hp.is_indexer_full_impl.fill(0);
    hp.is_indexer_full_impl[0] = 1;
    model->layers.resize(2);

    llama_kv_cache_dsa_iswa cache(
            *model, /*no_alloc=*/ false, GGML_TYPE_F16, GGML_TYPE_F16,
            /*v_trans=*/ false, /*offload=*/ false, /*swa_full=*/ true, /*unified=*/ true,
            /*kv_size=*/ 32, /*n_seq_max=*/ 2, /*n_ubatch=*/ 8,
            nullptr, nullptr, nullptr);

    // 1,000 sequential inserts on seq 0 must keep dfly_rows bounded to <= 32 entries.
    for (llama_pos pos = 0; pos < 1000; ++pos) {
        llama_kv_cache_dsa_iswa::dfly_row row;
        row.hidden = { (float) pos, (float) (pos + 1) };
        row.picks[0] = { pos };
        cache.put_dfly_row(0, pos, std::move(row));
        if (cache.dfly_rows.size() > (size_t) llama_kv_cache_dsa_iswa::DFLY_ROWS_MAX_PER_SEQ) {
            return false;
        }
    }
    if (cache.dfly_rows.size() != (size_t) llama_kv_cache_dsa_iswa::DFLY_ROWS_MAX_PER_SEQ) {
        return false;
    }
    if (cache.dfly_rows.count({ 0, 967 }) || !cache.dfly_rows.count({ 0, 968 }) || !cache.dfly_rows.count({ 0, 999 })) {
        return false;
    }

    // Independent sequence seq 1 is bounded independently to <= 32 entries without evicting seq 0.
    for (llama_pos pos = 0; pos < 50; ++pos) {
        llama_kv_cache_dsa_iswa::dfly_row row;
        row.hidden = { 1.0f, (float) pos };
        cache.put_dfly_row(1, pos, std::move(row));
    }
    if (cache.dfly_rows.size() != (size_t) (2 * llama_kv_cache_dsa_iswa::DFLY_ROWS_MAX_PER_SEQ)) {
        return false;
    }
    if (cache.dfly_rows.count({ 1, 17 }) || !cache.dfly_rows.count({ 1, 18 }) || !cache.dfly_rows.count({ 1, 49 })) {
        return false;
    }
    if (!cache.dfly_rows.count({ 0, 999 })) {
        return false;
    }

    // Shift invalidation: seq_add clears dfly_rows immediately.
    cache.seq_add(0, 0, -1, 1);
    if (!cache.dfly_rows.empty()) {
        return false;
    }
    return true;
}

bool llama_chonk_dfly21_selftest_graph_reuse(void) {
    llm_graph_params p1 {};
    p1.dfly_active        = true;
    p1.dfly_need_probs    = false;
    p1.dfly_sparse        = true;
    p1.dfly_n_draft       = 7;
    p1.dfly_n_kv_pad      = 2304;
    p1.dfly_n_hist_bucket = 2297;
    p1.ubatch.n_tokens    = 7;

    llm_graph_params p2 = p1;
    if (!p1.allow_reuse(p2)) {
        return false;
    }

    // Every DFly shape dimension must be checked by allow_reuse().
    p2.dfly_n_kv_pad = 2048;
    if (p1.allow_reuse(p2)) { return false; }
    p2 = p1;
    p2.dfly_n_hist_bucket = 2296;
    if (p1.allow_reuse(p2)) { return false; }
    p2 = p1;
    p2.dfly_n_draft = 6;
    if (p1.allow_reuse(p2)) { return false; }
    p2 = p1;
    p2.dfly_sparse = false;
    if (p1.allow_reuse(p2)) { return false; }
    p2 = p1;
    p2.dfly_need_probs = true;
    if (p1.allow_reuse(p2)) { return false; }
    p2 = p1;
    p2.dfly_active = false;
    if (p1.allow_reuse(p2)) { return false; }

    // Verify dfly21_step_input::can_reuse() rebinds transient step pointer on exact match
    // and rejects storage pointer or bucket mismatches.
    ggml_tensor dummy_k0 {};
    ggml_tensor dummy_k1 {};
    dfly21_step_input inp;
    inp.n_embd        = 3072;
    inp.n_tokens      = 7;
    inp.n_kv_pad      = 2304;
    inp.n_hist_bucket = 2297;
    inp.n_draft       = 7;
    inp.need_probs    = false;
    inp.sparse        = true;
    inp.is_reserve    = false;
    inp.inp_indices.assign(1, nullptr);
    inp.inp_kq_mask.assign(1, nullptr);
    inp.k_tgt_storage = { &dummy_k0 };

    chonk::Dfly21StepState st;
    st.need_probs    = false;
    st.sparse        = true;
    st.n_draft       = 7;
    st.n_kv_pad      = 2304;
    st.n_hist_bucket = 2297;
    st.k_tgt_storage = { &dummy_k0 };
    st.ctx_cells     = { { 0, 1, 2 } };

    llm_graph_params gp = p1;
    gp.dfly_step = &st;
    if (!inp.can_reuse(gp) || inp.step != &st) {
        return false;
    }

    st.k_tgt_storage = { &dummy_k1 };
    if (inp.can_reuse(gp)) {
        return false;
    }
    st.k_tgt_storage = { &dummy_k0 };
    st.n_kv_pad = 2048;
    if (inp.can_reuse(gp)) {
        return false;
    }
    gp.dfly_step = nullptr;
    if (inp.can_reuse(gp)) {
        return false;
    }
    return true;
}
