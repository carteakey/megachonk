// CPU unit tests for Hy4.1-flash DFly2.1 (0.85B) speculative decoding.
// Runs strictly on CPU (no GPU device required).

#include "chonk/chonk-ext.h"
#include "chonk/dfly21-adaptive.h"
#include "chonk/dfly21.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "llama.h"
#include "speculative.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

float deterministic_val(int idx, float scale) {
    // Simple deterministic pseudo-random float in [-scale, +scale]
    const uint32_t x = (uint32_t) idx * 2654435761u + 1013904223u;
    const float u = (float) (x & 0xFFFFu) / 32767.5f - 1.0f;
    return u * scale;
}

bool file_exists(const char * path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

// 1. Verify mtp_fusion = "fuse012" ggml graph parity vs FP64 reference across K = 1, 2, 3, 7.
void test_fuse012_math() {
    const int32_t d = 32;
    const float eps = 1e-5f;

    std::vector<float> h_tgt((size_t) d);
    std::vector<float> enorm((size_t) d);
    std::vector<float> hnorm((size_t) d);
    std::vector<float> eh_proj((size_t) d * (size_t) (2 * d));
    std::vector<float> gate0((size_t) d);
    std::vector<float> gate1((size_t) d);
    std::vector<float> gate2((size_t) d);

    for (int32_t i = 0; i < d; ++i) {
        h_tgt[(size_t) i] = deterministic_val(100 + i, 1.5f);
        enorm[(size_t) i] = 0.8f + deterministic_val(200 + i, 0.3f);
        hnorm[(size_t) i] = 0.9f + deterministic_val(300 + i, 0.3f);
        gate0[(size_t) i] = deterministic_val(400 + i, 0.25f);
        gate1[(size_t) i] = deterministic_val(500 + i, 0.05f);
        gate2[(size_t) i] = deterministic_val(600 + i, 0.05f);
    }
    for (size_t i = 0; i < eh_proj.size(); ++i) {
        eh_proj[i] = deterministic_val(1000 + (int) i, 0.2f);
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    for (int32_t K : { 1, 2, 3, 7 }) {
        std::vector<float> raw_emb((size_t) K * (size_t) d);
        for (size_t i = 0; i < raw_emb.size(); ++i) {
            raw_emb[i] = deterministic_val(7000 + K * 100 + (int) i, 1.0f);
        }

        std::vector<float> ref_out((size_t) K * (size_t) d);
        chonk::dfly21_fuse012_ref(
                raw_emb.data(), h_tgt.data(), enorm.data(), hnorm.data(), eh_proj.data(),
                gate0.data(), gate1.data(), gate2.data(), ref_out.data(), K, d, eps);

        // Build exact ggml graph matching graph_dfly21's fuse012 block
        std::vector<uint8_t> meta(1024 * 1024);
        ggml_init_params gp = { meta.size(), meta.data(), /*no_alloc=*/ true };
        ggml_context * ctx = ggml_init(gp);
        CHECK(ctx != nullptr);

        ggml_tensor * t_raw   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, K);
        ggml_tensor * t_h     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 1);
        ggml_tensor * t_enorm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
        ggml_tensor * t_hnorm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
        ggml_tensor * t_eh    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * d, d);
        ggml_tensor * t_g0    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
        ggml_tensor * t_g1    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
        ggml_tensor * t_g2    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);

        ggml_tensor * anchor = ggml_view_2d(ctx, t_raw, d, 1, t_raw->nb[1], 0);
        ggml_tensor * en     = ggml_mul(ctx, ggml_rms_norm(ctx, anchor, eps), t_enorm);
        ggml_tensor * hn     = ggml_mul(ctx, ggml_rms_norm(ctx, t_h,    eps), t_hnorm);
        ggml_tensor * fused  = ggml_mul_mat(ctx, t_eh, ggml_concat(ctx, en, hn, 0));

        ggml_tensor * delta = ggml_mul(ctx, fused, t_g0);
        if (K >= 2) {
            delta = ggml_concat(ctx, delta, ggml_mul(ctx, fused, t_g1), 1);
        }
        if (K >= 3) {
            delta = ggml_concat(ctx, delta, ggml_mul(ctx, fused, t_g2), 1);
        }
        if (delta->ne[1] < K) {
            delta = ggml_pad_ext(ctx, delta, 0, 0, 0, K - delta->ne[1], 0, 0, 0, 0);
        }
        ggml_tensor * out = ggml_add(ctx, t_raw, delta);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        CHECK(buf != nullptr);

        ggml_backend_tensor_set(t_raw,   raw_emb.data(), 0, raw_emb.size() * sizeof(float));
        ggml_backend_tensor_set(t_h,     h_tgt.data(),   0, h_tgt.size()   * sizeof(float));
        ggml_backend_tensor_set(t_enorm, enorm.data(),   0, enorm.size()   * sizeof(float));
        ggml_backend_tensor_set(t_hnorm, hnorm.data(),   0, hnorm.size()   * sizeof(float));
        ggml_backend_tensor_set(t_eh,    eh_proj.data(), 0, eh_proj.size() * sizeof(float));
        ggml_backend_tensor_set(t_g0,    gate0.data(),   0, gate0.size()   * sizeof(float));
        ggml_backend_tensor_set(t_g1,    gate1.data(),   0, gate1.size()   * sizeof(float));
        ggml_backend_tensor_set(t_g2,    gate2.data(),   0, gate2.size()   * sizeof(float));

        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> got((size_t) K * (size_t) d);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

        float max_err = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) {
            max_err = std::max(max_err, std::fabs(got[i] - ref_out[i]));
        }
        CHECK(max_err < 1e-5f);

        // Slots >= 3 must be untouched relative to raw_emb.
        for (int32_t slot = 3; slot < K; ++slot) {
            for (int32_t j = 0; j < d; ++j) {
                const size_t idx = (size_t) slot * (size_t) d + (size_t) j;
                CHECK(std::fabs(got[idx] - raw_emb[idx]) < 1e-6f);
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_backend_free(cpu);
    std::printf("[PASS] test_fuse012_math (K=1,2,3,7)\n");
    ++g_pass;
}

// 2. Verify autoregressive K-step logit_correction + slot_scale + confidence_head graph parity vs reference.
void test_logit_correction_and_confidence_head() {
    const int32_t K     = 7;
    const int32_t d     = 32;
    const int32_t inter = 32;
    const int32_t rank  = 16;
    const int32_t vocab = 64;
    const float   eps   = 1e-5f;

    std::vector<float> tok_embd((size_t) vocab * (size_t) d);
    std::vector<float> out_h((size_t) K * (size_t) d);
    std::vector<float> base_logits((size_t) K * (size_t) vocab);
    std::vector<float> lc_hnorm((size_t) d);
    std::vector<float> lc_enorm((size_t) d);
    std::vector<float> lc_gate((size_t) inter * (size_t) (2 * d));
    std::vector<float> lc_up((size_t) inter * (size_t) (2 * d));
    std::vector<float> lc_down((size_t) rank * (size_t) inter);
    std::vector<float> lc_out((size_t) vocab * (size_t) rank);
    std::vector<float> slot_scale = { 0.914f, 1.164f, 1.203f, 1.234f, 1.258f, 1.273f, 1.281f };
    std::vector<float> conf_w((size_t) (d + rank));
    const float conf_b = -0.05f;
    const int32_t anchor_tok = 5;

    for (size_t i = 0; i < tok_embd.size(); ++i)    tok_embd[i]    = deterministic_val(10 + (int) i, 0.8f);
    for (size_t i = 0; i < out_h.size(); ++i)       out_h[i]       = deterministic_val(2000 + (int) i, 0.9f);
    for (size_t i = 0; i < base_logits.size(); ++i) base_logits[i] = deterministic_val(4000 + (int) i, 1.2f);
    for (int32_t i = 0; i < d; ++i) {
        lc_hnorm[(size_t) i] = 0.85f + deterministic_val(6000 + i, 0.2f);
        lc_enorm[(size_t) i] = 0.95f + deterministic_val(6100 + i, 0.2f);
    }
    for (size_t i = 0; i < lc_gate.size(); ++i) lc_gate[i] = deterministic_val(7000 + (int) i, 0.25f);
    for (size_t i = 0; i < lc_up.size(); ++i)   lc_up[i]   = deterministic_val(9000 + (int) i, 0.25f);
    for (size_t i = 0; i < lc_down.size(); ++i) lc_down[i] = deterministic_val(11000 + (int) i, 0.3f);
    for (size_t i = 0; i < lc_out.size(); ++i)  lc_out[i]  = deterministic_val(13000 + (int) i, 0.4f);
    for (size_t i = 0; i < conf_w.size(); ++i)  conf_w[i]  = deterministic_val(15000 + (int) i, 0.35f);

    // Reference autoregressive K-step loop
    std::vector<int32_t> ref_tokens((size_t) K);
    std::vector<float>   ref_confs((size_t) K);
    int32_t prev_tok = anchor_tok;
    for (int32_t s = 0; s < K; ++s) {
        std::vector<float> lc_low((size_t) rank);
        std::vector<float> logits((size_t) vocab);
        chonk::dfly21_logit_correction_step_ref(
                out_h.data() + (size_t) s * (size_t) d,
                tok_embd.data() + (size_t) prev_tok * (size_t) d,
                lc_hnorm.data(), lc_enorm.data(),
                lc_gate.data(), lc_up.data(), lc_down.data(), lc_out.data(),
                slot_scale[(size_t) s],
                base_logits.data() + (size_t) s * (size_t) vocab,
                lc_low.data(), logits.data(),
                d, inter, rank, vocab, eps);
        int32_t best = 0;
        for (int32_t v = 1; v < vocab; ++v) {
            if (logits[(size_t) v] > logits[(size_t) best]) {
                best = v;
            }
        }
        ref_tokens[(size_t) s] = best;
        ref_confs[(size_t) s] = chonk::dfly21_confidence_head_ref(
                out_h.data() + (size_t) s * (size_t) d,
                lc_low.data(), conf_w.data(), conf_b, d, rank, true);
        prev_tok = best;
    }

    // Build exact ggml graph matching graph_dfly21's unrolled K-step logit_correction + confidence_head
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    std::vector<uint8_t> meta(2 * 1024 * 1024);
    ggml_init_params gp = { meta.size(), meta.data(), /*no_alloc=*/ true };
    ggml_context * ctx = ggml_init(gp);
    CHECK(ctx != nullptr);

    ggml_tensor * t_tok_embd    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, vocab);
    ggml_tensor * t_out_h       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, K);
    ggml_tensor * t_base_logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, vocab, K);
    ggml_tensor * t_anchor_id   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * t_hnorm       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
    ggml_tensor * t_enorm       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
    ggml_tensor * t_gate        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * d, inter);
    ggml_tensor * t_up          = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * d, inter);
    ggml_tensor * t_down        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, inter, rank);
    ggml_tensor * t_out         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, vocab);
    ggml_tensor * t_scale       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_tensor * t_conf_w      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d + rank, 1);
    ggml_tensor * t_conf_b      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_tensor * h_norm_all = ggml_mul(ctx, ggml_rms_norm(ctx, t_out_h, eps), t_hnorm);
    ggml_tensor * e_anc_norm = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_get_rows(ctx, t_tok_embd, t_anchor_id), eps), t_enorm);

    ggml_tensor * prev_tok_t = nullptr;
    ggml_tensor * out_tokens = nullptr;
    ggml_tensor * out_confs  = nullptr;

    for (int32_t s = 0; s < K; ++s) {
        ggml_tensor * h_s      = ggml_cont(ctx, ggml_view_2d(ctx, t_out_h,    d, 1, t_out_h->nb[1],    (size_t) s * t_out_h->nb[1]));
        ggml_tensor * h_s_norm = ggml_cont(ctx, ggml_view_2d(ctx, h_norm_all, d, 1, h_norm_all->nb[1], (size_t) s * h_norm_all->nb[1]));
        ggml_tensor * e_norm   = (s == 0)
                ? e_anc_norm
                : ggml_mul(ctx, ggml_rms_norm(ctx, ggml_get_rows(ctx, t_tok_embd, prev_tok_t), eps), t_enorm);
        ggml_tensor * c_in     = ggml_concat(ctx, h_s_norm, e_norm, 0);
        ggml_tensor * cg       = ggml_silu(ctx, ggml_mul_mat(ctx, t_gate, c_in));
        ggml_tensor * cu       = ggml_mul_mat(ctx, t_up, c_in);
        ggml_tensor * lc_low   = ggml_mul_mat(ctx, t_down, ggml_mul(ctx, cg, cu));
        ggml_tensor * sc_s     = ggml_view_1d(ctx, t_scale, 1, (size_t) s * t_scale->nb[0]);
        lc_low = ggml_mul(ctx, lc_low, sc_s);

        ggml_tensor * delta_s  = ggml_mul_mat(ctx, t_out, lc_low);
        ggml_tensor * base_s   = ggml_view_2d(ctx, t_base_logits, vocab, 1, t_base_logits->nb[1], (size_t) s * t_base_logits->nb[1]);
        ggml_tensor * logits_s = ggml_add(ctx, base_s, delta_s);
        ggml_tensor * tok_s    = ggml_argmax(ctx, logits_s);
        prev_tok_t = tok_s;
        out_tokens = out_tokens ? ggml_concat(ctx, out_tokens, tok_s, 0) : tok_s;

        ggml_tensor * conf_in = ggml_concat(ctx, h_s, lc_low, 0);
        ggml_tensor * conf_l  = ggml_add(ctx, ggml_mul_mat(ctx, t_conf_w, conf_in), t_conf_b);
        ggml_tensor * conf_s  = ggml_reshape_1d(ctx, ggml_sigmoid(ctx, conf_l), 1);
        out_confs = out_confs ? ggml_concat(ctx, out_confs, conf_s, 0) : conf_s;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_tokens);
    ggml_build_forward_expand(gf, out_confs);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    CHECK(buf != nullptr);

    ggml_backend_tensor_set(t_tok_embd,    tok_embd.data(),    0, tok_embd.size()    * sizeof(float));
    ggml_backend_tensor_set(t_out_h,       out_h.data(),       0, out_h.size()       * sizeof(float));
    ggml_backend_tensor_set(t_base_logits, base_logits.data(), 0, base_logits.size() * sizeof(float));
    ggml_backend_tensor_set(t_anchor_id,   &anchor_tok,        0, sizeof(anchor_tok));
    ggml_backend_tensor_set(t_hnorm,       lc_hnorm.data(),    0, lc_hnorm.size()    * sizeof(float));
    ggml_backend_tensor_set(t_enorm,       lc_enorm.data(),    0, lc_enorm.size()    * sizeof(float));
    ggml_backend_tensor_set(t_gate,        lc_gate.data(),     0, lc_gate.size()     * sizeof(float));
    ggml_backend_tensor_set(t_up,          lc_up.data(),       0, lc_up.size()       * sizeof(float));
    ggml_backend_tensor_set(t_down,        lc_down.data(),     0, lc_down.size()     * sizeof(float));
    ggml_backend_tensor_set(t_out,         lc_out.data(),      0, lc_out.size()      * sizeof(float));
    ggml_backend_tensor_set(t_scale,       slot_scale.data(),  0, slot_scale.size()  * sizeof(float));
    ggml_backend_tensor_set(t_conf_w,      conf_w.data(),      0, conf_w.size()      * sizeof(float));
    ggml_backend_tensor_set(t_conf_b,      &conf_b,            0, sizeof(conf_b));

    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

    std::vector<int32_t> got_tokens((size_t) K);
    std::vector<float>   got_confs((size_t) K);
    ggml_backend_tensor_get(out_tokens, got_tokens.data(), 0, got_tokens.size() * sizeof(int32_t));
    ggml_backend_tensor_get(out_confs,  got_confs.data(),  0, got_confs.size()  * sizeof(float));

    for (int32_t s = 0; s < K; ++s) {
        CHECK(got_tokens[(size_t) s] == ref_tokens[(size_t) s]);
        CHECK(std::fabs(got_confs[(size_t) s] - ref_confs[(size_t) s]) < 1e-5f);
        CHECK(got_confs[(size_t) s] > 0.0f && got_confs[(size_t) s] < 1.0f);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    std::printf("[PASS] test_logit_correction_and_confidence_head (K=%d, exact token + conf parity)\n", K);
    ++g_pass;
}

// 3. Verify confidence head truncation policy + causal mask builder + spec type registration.
void test_confidence_truncation_and_masks() {
    const float confs[7] = { 0.92f, 0.81f, 0.64f, 0.28f, 0.77f, 0.50f, 0.10f };

    // Disabled threshold (0.0) -> emit all K tokens
    CHECK(chonk::dfly21_apply_conf_truncation(7, confs, 0.0f, 0, 7) == 7);
    CHECK(chonk::dfly21_apply_conf_truncation(7, nullptr, 0.0f, 0, 5) == 5);

    // Threshold 0.30 -> stops at index 3 (0.28 < 0.30), emits 3 tokens
    CHECK(chonk::dfly21_apply_conf_truncation(7, confs, 0.30f, 0, 7) == 3);
    // Same threshold with n_min=4 -> below n_min, emits 0 tokens
    CHECK(chonk::dfly21_apply_conf_truncation(7, confs, 0.30f, 4, 7) == 0);
    // Threshold 0.95 -> stops at index 0, emits 0
    CHECK(chonk::dfly21_apply_conf_truncation(7, confs, 0.95f, 0, 7) == 0);

    // Bucket helper must return fixed 256-aligned buckets {256, 512, 1024, 2048, 2304} and PAD(..., 256) above.
    CHECK(chonk::dfly21_bucket_kv_pad(1)    == 256);
    CHECK(chonk::dfly21_bucket_kv_pad(8)    == 256);
    CHECK(chonk::dfly21_bucket_kv_pad(256)  == 256);
    CHECK(chonk::dfly21_bucket_kv_pad(257)  == 512);
    CHECK(chonk::dfly21_bucket_kv_pad(512)  == 512);
    CHECK(chonk::dfly21_bucket_kv_pad(513)  == 1024);
    CHECK(chonk::dfly21_bucket_kv_pad(1024) == 1024);
    CHECK(chonk::dfly21_bucket_kv_pad(1025) == 2048);
    CHECK(chonk::dfly21_bucket_kv_pad(2048) == 2048);
    CHECK(chonk::dfly21_bucket_kv_pad(2055) == 2304);
    CHECK(chonk::dfly21_bucket_kv_pad(2304) == 2304);
    CHECK(chonk::dfly21_bucket_kv_pad(2305) == 2560);
    CHECK(chonk::dfly21_bucket_kv_pad(4096) == 4096);

    // Causal block mask over H=4 history rows + K=3 query rows (unpadded)
    std::vector<float> mask((size_t) (4 + 3) * 3u);
    chonk::dfly21_fill_block_mask_f32(mask.data(), 4, 3, true);
    for (int q = 0; q < 3; ++q) {
        for (int c = 0; c < 4; ++c) {
            CHECK(mask[(size_t) q * 7u + (size_t) c] == 0.0f);
        }
        for (int c = 0; c < 3; ++c) {
            const float v = mask[(size_t) q * 7u + 4u + (size_t) c];
            if (c <= q) {
                CHECK(v == 0.0f);
            } else {
                CHECK(std::isinf(v) && v < 0.0f);
            }
        }
    }

    // Padded causal block mask: H=4 valid, H_pad=249, K=7 -> total 256 (multiple of FATTN_KQ_STRIDE)
    std::vector<float> pmask(256u * 7u);
    chonk::dfly21_fill_block_mask_padded_f32(pmask.data(), 4, 249, 7, true);
    for (int q = 0; q < 7; ++q) {
        for (int c = 0; c < 4; ++c) {
            CHECK(pmask[(size_t) q * 256u + (size_t) c] == 0.0f);
        }
        for (int c = 4; c < 249; ++c) {
            const float v = pmask[(size_t) q * 256u + (size_t) c];
            CHECK(std::isinf(v) && v < 0.0f);
        }
        for (int c = 0; c < 7; ++c) {
            const float v = pmask[(size_t) q * 256u + 249u + (size_t) c];
            if (c <= q) {
                CHECK(v == 0.0f);
            } else {
                CHECK(std::isinf(v) && v < 0.0f);
            }
        }
    }

    // Speculative type registration and alias checks
    CHECK(common_speculative_type_from_name("draft-dfly21") == COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21);
    CHECK(common_speculative_type_from_name("draft-dfly2")  == COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21);
    CHECK(common_speculative_type_to_str(COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21) == "draft-dfly21");

    std::printf("[PASS] test_confidence_truncation_and_masks\n");
    ++g_pass;
}

// 4. Verify padded n_kv_pad % 256 == 0 MLA attention parity (non-FA F32 + FA F16) and fattn.cu MMA_F16 invariants.
void test_padded_mla_attention_and_fattn_invariants() {
    const int64_t k_dim         = 576;
    const int64_t v_dim         = 512;
    const int64_t n_head        = 32;
    const int64_t n_hist        = 19;
    const int64_t n_query       = 7;
    const int64_t n_kv_unpad    = n_hist + n_query; // 26
    const int64_t n_kv_pad      = chonk::dfly21_bucket_kv_pad(n_kv_unpad); // 256
    const int64_t n_hist_bucket = n_kv_pad - n_query; // 249
    const int64_t n_storage     = 32;
    const float   kq_scale      = 1.0f / std::sqrt((float) (192 + 64));

    CHECK(n_kv_pad == 256);
    CHECK(n_kv_pad % 256 == 0);

    std::vector<float> q_data((size_t) (k_dim * n_head * n_query));
    std::vector<float> storage_data((size_t) (k_dim * n_storage));
    std::vector<float> draft_k_data((size_t) (k_dim * n_query));
    std::vector<int32_t> cells_unpad((size_t) n_hist);
    std::vector<int32_t> cells_pad((size_t) n_hist_bucket);

    for (size_t i = 0; i < q_data.size(); ++i)       q_data[i]       = deterministic_val(100 + (int) i, 0.25f);
    for (size_t i = 0; i < storage_data.size(); ++i) storage_data[i] = deterministic_val(50000 + (int) i, 0.25f);
    for (size_t i = 0; i < draft_k_data.size(); ++i) draft_k_data[i] = deterministic_val(90000 + (int) i, 0.25f);
    for (int64_t i = 0; i < n_hist; ++i) {
        cells_unpad[(size_t) i] = (int32_t) ((i * 5 + 3) % n_storage);
        cells_pad[(size_t) i]   = cells_unpad[(size_t) i];
    }
    for (int64_t i = n_hist; i < n_hist_bucket; ++i) {
        cells_pad[(size_t) i] = cells_unpad[0];
    }

    std::vector<float> mask_unpad((size_t) (n_kv_unpad * n_query));
    chonk::dfly21_fill_block_mask_f32(mask_unpad.data(), (int32_t) n_hist, (int32_t) n_query, true);

    std::vector<float> mask_pad_f32((size_t) (n_kv_pad * n_query));
    chonk::dfly21_fill_block_mask_padded_f32(mask_pad_f32.data(), (int32_t) n_hist, (int32_t) n_hist_bucket, (int32_t) n_query, true);
    std::vector<ggml_fp16_t> mask_pad_f16(mask_pad_f32.size());
    ggml_fp32_to_fp16_row(mask_pad_f32.data(), mask_pad_f16.data(), (int64_t) mask_pad_f32.size());

    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    auto run_attn = [&](bool padded, bool use_fa, std::vector<float> & out_vec) {
        std::vector<uint8_t> meta(2 * 1024 * 1024);
        ggml_init_params gp = { meta.size(), meta.data(), /*no_alloc=*/ true };
        ggml_context * ctx = ggml_init(gp);
        CHECK(ctx != nullptr);

        const int64_t h_len = padded ? n_hist_bucket : n_hist;
        const int64_t kv_len = padded ? n_kv_pad : n_kv_unpad;

        ggml_tensor * t_q       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k_dim, n_head, n_query);
        ggml_tensor * t_storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_dim, n_storage);
        ggml_tensor * t_idx     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, h_len);
        ggml_tensor * t_draft_k = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_dim, n_query);
        ggml_tensor * t_mask    = ggml_new_tensor_4d(ctx, use_fa ? GGML_TYPE_F16 : GGML_TYPE_F32, kv_len, n_query, 1, 1);

        ggml_tensor * hist_k  = ggml_get_rows(ctx, t_storage, t_idx);
        ggml_tensor * keys_2d = ggml_concat(ctx, hist_k, t_draft_k, 1);
        if (use_fa && keys_2d->type != GGML_TYPE_F16) {
            keys_2d = ggml_cast(ctx, keys_2d, GGML_TYPE_F16);
        }
        ggml_tensor * keys   = ggml_reshape_3d(ctx, keys_2d, k_dim, 1, kv_len);
        ggml_tensor * values = ggml_view_3d(ctx, keys, v_dim, 1, kv_len, keys->nb[1], keys->nb[2], 0);

        ggml_tensor * q_p = ggml_permute(ctx, t_q,    0, 2, 1, 3);
        ggml_tensor * k_p = ggml_permute(ctx, keys,   0, 2, 1, 3);
        ggml_tensor * v_p = ggml_permute(ctx, values, 0, 2, 1, 3);

        if (padded && use_fa) {
            // Exact invariants required by fattn.cu to select BEST_FATTN_KERNEL_MMA_F16 (zero CPU fallback).
            const bool v_is_k_view = v_p->view_src != nullptr &&
                    (v_p->view_src == k_p || (v_p->view_src == k_p->view_src && v_p->view_offs == k_p->view_offs));
            CHECK(v_is_k_view);
            CHECK(k_p->type == GGML_TYPE_F16 && v_p->type == GGML_TYPE_F16);
            CHECK(k_p->ne[0] == 576 && v_p->ne[0] == 512);
            CHECK(k_p->ne[1] == n_kv_pad && k_p->ne[1] % 256 == 0);
            CHECK(t_mask->type == GGML_TYPE_F16 && t_mask->ne[0] == n_kv_pad && t_mask->ne[2] == 1);
            for (const ggml_tensor * t : { q_p, k_p, v_p, t_mask }) {
                for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                    CHECK(t->nb[d] % 16 == 0);
                }
            }
        }

        ggml_tensor * out = nullptr;
        if (use_fa) {
            out = ggml_flash_attn_ext(ctx, q_p, k_p, v_p, t_mask, kq_scale, 0.0f, 0.0f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
        } else {
            ggml_tensor * kq = ggml_mul_mat(ctx, k_p, q_p);
            kq = ggml_soft_max_ext(ctx, kq, t_mask, kq_scale, 0.0f);
            ggml_tensor * v_t = ggml_cont(ctx, ggml_transpose(ctx, v_p));
            out = ggml_mul_mat(ctx, v_t, kq);
            out = ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        CHECK(buf != nullptr);

        ggml_backend_tensor_set(t_q,       q_data.data(),       0, q_data.size()       * sizeof(float));
        ggml_backend_tensor_set(t_storage, storage_data.data(), 0, storage_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_idx,     padded ? cells_pad.data() : cells_unpad.data(), 0, (size_t) h_len * sizeof(int32_t));
        ggml_backend_tensor_set(t_draft_k, draft_k_data.data(), 0, draft_k_data.size() * sizeof(float));
        if (use_fa) {
            ggml_backend_tensor_set(t_mask, mask_pad_f16.data(), 0, mask_pad_f16.size() * sizeof(ggml_fp16_t));
        } else {
            const auto & m = padded ? mask_pad_f32 : mask_unpad;
            ggml_backend_tensor_set(t_mask, m.data(), 0, m.size() * sizeof(float));
        }

        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

        out_vec.resize((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, out_vec.data(), 0, out_vec.size() * sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref_unpad;
    std::vector<float> got_pad_nonfa;
    std::vector<float> got_pad_fa;
    run_attn(/*padded=*/ false, /*use_fa=*/ false, ref_unpad);
    run_attn(/*padded=*/ true,  /*use_fa=*/ false, got_pad_nonfa);
    run_attn(/*padded=*/ true,  /*use_fa=*/ true,  got_pad_fa);

    CHECK(ref_unpad.size() == got_pad_nonfa.size());
    CHECK(ref_unpad.size() == got_pad_fa.size());

    float max_err_nonfa = 0.0f;
    float max_err_fa    = 0.0f;
    for (size_t i = 0; i < ref_unpad.size(); ++i) {
        CHECK(std::isfinite(got_pad_nonfa[i]));
        CHECK(std::isfinite(got_pad_fa[i]));
        max_err_nonfa = std::max(max_err_nonfa, std::fabs(got_pad_nonfa[i] - ref_unpad[i]));
        max_err_fa    = std::max(max_err_fa,    std::fabs(got_pad_fa[i]    - ref_unpad[i]));
    }
    CHECK(max_err_nonfa < 1e-5f);
    CHECK(max_err_fa    < 2e-3f);

    ggml_backend_free(cpu);
    std::printf("[PASS] test_padded_mla_attention_and_fattn_invariants (n_kv_pad=%lld, V_is_K_view=1, nonfa_err=%.2e, fa_f16_err=%.2e)\n",
            (long long) n_kv_pad, max_err_nonfa, max_err_fa);
    ++g_pass;
}

// 5. Verify target llama_kv_cache_dsa_iswa dfly_rows lifecycle, bounded eviction (<= 32 across 1000 inserts), and graph reuse.
void test_kv_capture_lifecycle() {
    CHECK(llama_chonk_dfly21_selftest_kv_capture());
    CHECK(llama_chonk_dfly21_selftest_dfly_rows_bounded());
    CHECK(llama_chonk_dfly21_selftest_graph_reuse());
    std::printf("[PASS] test_kv_capture_lifecycle (lifecycle + bounded<=32@1000 + graph_reuse)\n");
    ++g_pass;
}

// 5b. Verify adaptive confidence_head / AcceptMoE verify-length policy and VRAM hit-rate tracker.
void test_adaptive_verify_len() {
    // Default config must be OFF with exact defaults.
    chonk::Dfly21AdaptiveConfig cfg_default;
    CHECK(!cfg_default.enabled);
    CHECK(std::fabs(cfg_default.alpha_miss - 0.45f) < 1e-6f);
    CHECK(std::fabs(cfg_default.beta       - 0.72f) < 1e-6f);
    CHECK(cfg_default.k_min == 1);
    CHECK(std::fabs(cfg_default.cum_conf_min) < 1e-6f);

    // CHONK_DFLY21_ADAPTIVE=0 -> returns exact n_draft unchanged for any confidence pattern.
    const float conf_cliff[7] = { 0.95f, 0.92f, 0.88f, 0.25f, 0.10f, 0.05f, 0.05f };
    CHECK(chonk::dfly21_choose_verify_len(conf_cliff, 7, cfg_default, 0.50f) == 7);
    CHECK(chonk::dfly21_choose_verify_len(conf_cliff, 5, cfg_default, 0.10f) == 5);
    CHECK(chonk::dfly21_choose_verify_len(nullptr,    7, cfg_default, 0.50f) == 7);
    CHECK(chonk::dfly21_choose_verify_len(conf_cliff, 0, cfg_default, 0.50f) == 0);

    chonk::Dfly21AdaptiveConfig cfg_on;
    cfg_on.enabled = true;

    // High-confidence streak (0.95..0.95) -> keeps full k=7 even under low VRAM hit rate.
    const float conf_high[7] = { 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f };
    CHECK(chonk::dfly21_choose_verify_len(conf_high, 7, cfg_on, 0.50f) == 7);
    CHECK(chonk::dfly21_choose_verify_len(conf_high, 7, cfg_on, 0.95f) == 7);

    // Sharp cliff [0.95, 0.92, 0.88, 0.25, 0.10, 0.05, 0.05] -> cleanly truncates at k=3.
    const int k_cliff = chonk::dfly21_choose_verify_len(conf_cliff, 7, cfg_on, 0.50f);
    CHECK(k_cliff == 3);

    // Low VRAM hit rate (0.50) vs high VRAM hit rate (0.95) on decaying confidence:
    // shorter k when PCIe miss penalty is high, longer k on resident VRAM (RTX 5090).
    const float conf_decay[7] = { 0.90f, 0.85f, 0.80f, 0.65f, 0.55f, 0.45f, 0.40f };
    const int k_low_hit  = chonk::dfly21_choose_verify_len(conf_decay, 7, cfg_on, 0.50f);
    const int k_high_hit = chonk::dfly21_choose_verify_len(conf_decay, 7, cfg_on, 0.95f);
    CHECK(k_low_hit < k_high_hit);
    CHECK(k_low_hit <= 4);
    CHECK(k_high_hit >= 6);

    // Resident VRAM (hit_rate = 1.0) with zero tail confidence does not extend past zero-survival tail.
    const float conf_zero_tail[7] = { 0.90f, 0.80f, 0.00f, 0.90f, 0.90f, 0.90f, 0.90f };
    CHECK(chonk::dfly21_choose_verify_len(conf_zero_tail, 7, cfg_on, 1.00f) == 2);

    // Optional PASTree-style cumulative survival cutoff (standalone and combined).
    // S for conf_cliff: [0.95, 0.874, 0.76912, 0.19228, ...]
    chonk::Dfly21AdaptiveConfig cfg_surv_only;
    cfg_surv_only.enabled      = false;
    cfg_surv_only.cum_conf_min = 0.50f;
    CHECK(chonk::dfly21_choose_verify_len(conf_cliff, 7, cfg_surv_only, 0.95f) == 3);
    cfg_surv_only.cum_conf_min = 0.98f;
    CHECK(chonk::dfly21_choose_verify_len(conf_cliff, 7, cfg_surv_only, 0.95f) == 0);

    // Combined adaptive + cum_conf_min caps search range to survival prefix.
    chonk::Dfly21AdaptiveConfig cfg_both = cfg_on;
    cfg_both.cum_conf_min = 0.80f; // S[0]=0.95, S[1]=0.874, S[2]=0.76912 < 0.80 -> cap at 2
    CHECK(chonk::dfly21_choose_verify_len(conf_cliff, 7, cfg_both, 0.95f) == 2);

    // Non-finite / out-of-range confidence values are clamped safely to [0, 1].
    const float conf_edge[4] = { 1.5f, NAN, -0.5f, 0.9f };
    CHECK(chonk::dfly21_choose_verify_len(conf_edge, 4, cfg_on, 0.50f) == 1);

    // k_min = 0 allows skipping verification when even slot 0 is unprofitable.
    chonk::Dfly21AdaptiveConfig cfg_k0 = cfg_on;
    cfg_k0.k_min = 0;
    const float conf_bad[4] = { 0.05f, 0.05f, 0.05f, 0.05f };
    CHECK(chonk::dfly21_choose_verify_len(conf_bad, 4, cfg_k0, 0.20f) == 0);

    // VRAM hit-rate tracker: invalid cache -> 1.0, delta EWMA adapts from cold to warm.
    chonk::Dfly21VramHitTracker tracker;
    CHECK(std::fabs(tracker.update(0, 0, false) - 1.0f) < 1e-6f);
    const float h1 = tracker.update(50, 50, true); // 0.50
    CHECK(std::fabs(h1 - 0.50f) < 1e-5f);
    const float h2 = tracker.update(145, 55, true); // delta: 95 hits, 5 misses -> 0.95
    CHECK(h2 > h1 && h2 < 0.95f);

    std::printf("[PASS] test_adaptive_verify_len (k_cliff=%d, k_low_hit=%d < k_high_hit=%d, surv+tracker ok)\n",
            k_cliff, k_low_hit, k_high_hit);
    ++g_pass;
}

// Exercise closed-loop traces: a short draft can only report its own length.
void test_ewma_verify_len() {
    const char * flag = "CHONK_DFLY21_EWMA_ADAPT";
    const std::string saved = common_get_env(flag);
    common_set_env(flag, "");
    CHECK(!chonk::dfly21_ewma_config_from_env(0, 7).enabled);
    common_set_env(flag, "1");
    CHECK(chonk::dfly21_ewma_config_from_env(0, 7).enabled);
    common_set_env(flag, "0");
    auto cfg = chonk::dfly21_ewma_config_from_env(0, 7);
    common_set_env(flag, saved);
    CHECK(!cfg.enabled);
    chonk::Dfly21EwmaState slot, other;
    for (int cap = 0; cap <= 8; ++cap) {
        CHECK(slot.limit(cfg, cap) == cap);
        slot.observe(cfg, 0);
    }

    cfg.enabled = true;
    auto step = [&](int accepted) {
        const int k = slot.limit(cfg, 7);
        slot.observe(cfg, std::min(k, accepted));
        return slot.limit(cfg, 7);
    };
    for (int i = 0; i < 32; ++i) {
        CHECK(step(5 + i % 3) == 7);
    }
    CHECK(step(0) == 7);
    CHECK(step(7) == 7);

    int k = 7, changes = 0, last_change = -2;
    for (int i = 0; i < 40; ++i) {
        const int next = step(i % 2);
        if (next != k) {
            CHECK(next == k - 2);
            CHECK(i - last_change >= 2);
            last_change = i;
            ++changes;
        }
        k = next;
    }
    CHECK(changes == 3 && k == 1);
    CHECK(other.limit(cfg, 7) == 7);
    CHECK(step(7) == 1);
    for (int i = 1; i < 12 && k < 7; ++i) {
        const int next = step(5 + i % 3);
        CHECK(next == k || next == k + 2);
        k = next;
    }
    CHECK(k == 7);

    for (int i = 0; i < 24; ++i) {
        step(0);
    }
    CHECK(slot.limit(cfg, 7) == 1);
    slot = {};
    CHECK(slot.limit(cfg, 7) == 7);
    for (int i = 0; i < 16; ++i) {
        CHECK(slot.limit(cfg, 2) == 2);
        slot.observe(cfg, 0);
    }
    CHECK(slot.limit(cfg, 7) == 7); // a temporary caller cap is not a failed wide draft

    cfg.discrete = false;
    cfg.min_draft = 2;
    cfg.max_draft = 6;
    cfg.alpha = 1.0f;
    cfg.hysteresis = 3;
    slot = {};
    CHECK(step(0) == 6);
    CHECK(step(0) == 6);
    CHECK(step(0) == 5);
    for (int i = 0; i < 20; ++i) {
        CHECK(step(0) >= 2);
    }
    CHECK(slot.limit(cfg, 7) == 2);
    std::printf("[PASS] test_ewma_verify_len (off, high, low, recovery, reset, caps, tuning)\n");
    ++g_pass;
}

// 6. Real GGUF CPU load + 91-tensor + hparams + F16 kv_b split verification (Q8_0 + BF16).
void test_real_dfly21_gguf_load_one(const char * path) {
    if (!file_exists(path)) {
        std::printf("[SKIP] test_real_dfly21_gguf_load (model not present at %s)\n", path);
        return;
    }

    // Verify auto-detection from GGUF metadata
    const auto detected = common_speculative_types_from_gguf(path);
    CHECK(detected.size() == 1 && detected[0] == COMMON_SPECULATIVE_TYPE_DRAFT_DFLY21);

    // Load strictly on CPU (n_gpu_layers = 0)
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(path, mparams);
    CHECK(model != nullptr);
    if (!model) {
        return;
    }

    CHECK(llama_chonk_model_is_dfly21(model));
    CHECK(llama_chonk_dfly21_block_size(model) == 8);
    CHECK(!llama_model_has_encoder(model));
    CHECK(!llama_model_has_decoder(model));

    llama_chonk_dfly21_model_info info;
    CHECK(llama_chonk_dfly21_inspect_model(model, &info));

    CHECK(info.n_layer == 5);
    CHECK(info.n_embd == 3072);
    CHECK(info.n_ff == 9216);
    CHECK(info.n_head == 32);
    CHECK(info.n_head_kv == 1);
    CHECK(info.n_lora_q == 1024);
    CHECK(info.n_lora_kv == 512);
    CHECK(info.block_size == 8);
    CHECK(info.mask_token_id == 120009);
    CHECK(info.target_index_topk == 2048);
    CHECK(info.lc_rank == 128);
    CHECK(info.lc_inter == 3072);
    CHECK(info.lc_num_slots == 7);
    CHECK(info.n_tensors_loaded == 91);
    CHECK(info.sample_from_anchor);
    CHECK(info.attn_causal);
    CHECK(info.attn_post_proj_norm);
    CHECK(!info.has_own_lm_head);
    CHECK(info.enable_lc);
    CHECK(info.enable_conf);
    CHECK(info.conf_with_lc);
    CHECK(!info.tok_embd_present);
    CHECK(!info.output_present);
    CHECK(info.mtp_fusion == "fuse012");

    const std::vector<int32_t> expected_layers = { 25, 29, 33, 37, 41 };
    CHECK(info.target_kv_layers == expected_layers);
    CHECK(info.target_index_layers == expected_layers);

    // Verify F16 split of blk.{0..4}.attn_kv_b -> wk_b [192, 512, 32] + wv_b [512, 256, 32]
    CHECK(info.n_kv_b_splits == 5);
    CHECK(info.wk_b_ne[0] == 192 && info.wk_b_ne[1] == 512 && info.wk_b_ne[2] == 32);
    CHECK(info.wv_b_ne[0] == 512 && info.wv_b_ne[1] == 256 && info.wv_b_ne[2] == 32);
    CHECK(info.splits_finite);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    CHECK(vocab != nullptr);
    CHECK(llama_vocab_n_tokens(vocab) == 120832);
    CHECK(llama_vocab_mask(vocab) == 120009);

    std::printf("[PASS] test_real_dfly21_gguf_load (%s: %u tensors, %u kv_b F16 splits, vocab=%d, fusion=%s)\n",
            path, info.n_tensors_loaded, info.n_kv_b_splits, llama_vocab_n_tokens(vocab), info.mtp_fusion.c_str());
    llama_model_free(model);
    ++g_pass;
}

void test_real_dfly21_gguf_load() {
    const char * env_path = std::getenv("CHONK_DFLY21_TEST_GGUF");
    if (env_path && env_path[0]) {
        test_real_dfly21_gguf_load_one(env_path);
        return;
    }
    test_real_dfly21_gguf_load_one("E:/models/hy4.1-flash/dfly2.1/Hy4.1-flash-DFly2.1-Q8_0.gguf");
    test_real_dfly21_gguf_load_one("E:/models/hy4.1-flash/dfly2.1/Hy4.1-flash-DFly2.1-BF16.gguf");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    llama_backend_init();

    test_fuse012_math();
    test_logit_correction_and_confidence_head();
    test_confidence_truncation_and_masks();
    test_padded_mla_attention_and_fattn_invariants();
    test_kv_capture_lifecycle();
    test_adaptive_verify_len();
    test_ewma_verify_len();
    test_real_dfly21_gguf_load();

    llama_backend_free();

    if (g_fail > 0) {
        std::fprintf(stderr, "test-chonk-dfly21: FAILED (%d checks failed, %d suites passed)\n", g_fail, g_pass);
        return 1;
    }
    std::printf("test-chonk-dfly21: ALL %d SUITES PASSED\n", g_pass);
    return 0;
}
