// Hy4.1-flash (hy_v4_flash) fused CUDA op CPU reference math parity +
// short-context indexer bypass (CHONK_HY4_SHORT_INDEXER_SKIP) A/B parity tests.
// Strictly CPU-only (CUDA_VISIBLE_DEVICES=-1).

#include "llama-arch.h"
#include "llama-cpp.h"
#include "llama-ext.h"
#include "llama-hparams.h"

#include "../../ggml/src/ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

namespace {

static void set_env_var(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val);
#else
    setenv(key, val, 1);
#endif
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    assert(a.size() == b.size());
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) {
            mx = d;
        }
    }
    return mx;
}

static std::vector<float> eval_cpu_graph(ggml_context * ctx, ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    assert(cpu != nullptr);
    ggml_backend_cpu_set_n_threads(cpu, 2);

    const ggml_status st = ggml_backend_graph_compute(cpu, gf);
    assert(st == GGML_STATUS_SUCCESS);

    std::vector<float> res((size_t) ggml_nelements(out));
    std::memcpy(res.data(), out->data, res.size() * sizeof(float));

    ggml_backend_free(cpu);
    return res;
}

// -------------------------------------------------------------------------------------------------
// 1. P0/P1: HC activation (1-SCALE & 2-SCALE) + standalone HC post (DSV4_HC_POST)
// -------------------------------------------------------------------------------------------------

static void test_hc_act_and_post_parity() {
    printf("[1/7] Testing HC act (1-SCALE & 2-SCALE) and standalone HC post parity...\n");

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    constexpr int64_t hc     = 4;
    constexpr int64_t n_embd = 128;

    for (const int64_t nt : { (int64_t) 1, (int64_t) 8, (int64_t) 16 }) {
        for (const bool two_scales : { false, true }) {
            const float s1 = two_scales ? 2.0f : 1.0f;
            const float b1 = two_scales ? 0.0f : 1e-6f;
            const float s2 = 1.0f;
            const float b2 = 1e-6f;

            const size_t mem = 16 * 1024 * 1024;
            std::vector<uint8_t> buf(mem);
            ggml_init_params p = { mem, buf.data(), false };
            ggml_context * ctx = ggml_init(p);

            // Strided mixes [2*hc, nt] like hy-v4-flash.cpp:585
            ggml_tensor * mixes    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * hc, nt);
            ggml_tensor * scale_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
            ggml_tensor * base     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hc);
            ggml_tensor * cur      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
            ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);

            for (int64_t i = 0; i < ggml_nelements(mixes); ++i)    ((float *) mixes->data)[i] = dist(rng);
            ((float *) scale_in->data)[0] = 0.73f;
            for (int64_t i = 0; i < hc; ++i)                       ((float *) base->data)[i] = dist(rng);
            for (int64_t i = 0; i < ggml_nelements(cur); ++i)      ((float *) cur->data)[i] = dist(rng);
            for (int64_t i = 0; i < ggml_nelements(residual); ++i) ((float *) residual->data)[i] = dist(rng);

            const int64_t off_col = two_scales ? hc : 0;
            ggml_tensor * view = ggml_view_2d(ctx, mixes, hc, nt, mixes->nb[1], (size_t) off_col * sizeof(float));
            ggml_tensor * act  = ggml_mul(ctx, view, scale_in);
            act = ggml_add(ctx, act, base);
            act = ggml_sigmoid(ctx, act);
            act = ggml_scale_bias(ctx, act, s1, b1);
            if (two_scales) {
                act = ggml_scale_bias(ctx, act, s2, b2);
            }
            ggml_tensor * post_out = ggml_dsv4_hc_post(ctx, cur, residual, act, nullptr);

            const std::vector<float> got_post = eval_cpu_graph(ctx, post_out);
            std::vector<float> got_act((size_t) (hc * nt));
            std::memcpy(got_act.data(), act->data, got_act.size() * sizeof(float));

            // Scalar reference matching hy4-ops.cu exact rounding order
            std::vector<float> ref_act((size_t) (hc * nt));
            std::vector<float> ref_post((size_t) (n_embd * hc * nt));
            const float sc0 = ((const float *) scale_in->data)[0];
            for (int64_t it = 0; it < nt; ++it) {
                for (int64_t h = 0; h < hc; ++h) {
                    const float x = ((const float *) mixes->data)[it * (2 * hc) + off_col + h];
                    const float v = x * sc0 + ((const float *) base->data)[h];
                    float g = s1 / (1.0f + std::exp(-v)) + b1;
                    if (two_scales) {
                        g = s2 * g + b2;
                    }
                    ref_act[it * hc + h] = g;
                    for (int64_t c = 0; c < n_embd; ++c) {
                        const float xv = ((const float *) cur->data)[it * n_embd + c];
                        const float rv = ((const float *) residual->data)[(it * hc + h) * n_embd + c];
                        ref_post[(it * hc + h) * n_embd + c] = xv * g + rv;
                    }
                }
            }

            const float err_act  = max_abs_diff(got_act, ref_act);
            const float err_post = max_abs_diff(got_post, ref_post);
            assert(err_act < 1e-6f);
            assert(err_post < 1e-5f);
            ggml_free(ctx);
        }
    }
    printf("  OK: 1-SCALE & 2-SCALE HC act + HC post max abs diff < 1e-5\n");
}

// -------------------------------------------------------------------------------------------------
// 2. P0: Interleaved-to-NeoX IMROPE / MROPE / NEOX + Indexer Partial IMROPE
// -------------------------------------------------------------------------------------------------

static int ref_mrope_pos_idx(int p, int channel, int nchannels, const int sections[4], bool is_imrope) {
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w     = sections[1] + sections[0];
    const int sector    = p % sect_dims;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections[1]) return channel + nchannels * 1;
        if (sector % 3 == 2 && sector < 3 * sections[2]) return channel + nchannels * 2;
        if (sector % 3 == 0 && sector < 3 * sections[0]) return channel;
        return channel + nchannels * 3;
    }
    if (sector < sections[0])               return channel;
    if (sector < sec_w)                     return channel + nchannels * 1;
    if (sector < sec_w + sections[2])       return channel + nchannels * 2;
    return channel + nchannels * 3;
}

static void ref_yarn(float theta_extrap, float freq_scale, const float corr_dims[2],
        int i0, float ext_factor, float mscale, float & cos_theta, float & sin_theta) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float y = ((float) (i0 / 2) - corr_dims[0]) / std::max(0.001f, corr_dims[1] - corr_dims[0]);
        const float ramp_mix = (1.0f - std::min(1.0f, std::max(0.0f, y))) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
    }
    cos_theta = std::cos(theta) * mscale;
    sin_theta = std::sin(theta) * mscale;
}

static void test_interleaved_and_partial_imrope_parity() {
    printf("[2/7] Testing main interleaved IMROPE/MROPE/NEOX & indexer partial IMROPE parity...\n");

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    const int64_t D      = 64;
    const int64_t n_nope = 64;
    const int64_t H      = 4;
    const int sections[4] = { 12, 10, 10, 0 };

    const int modes[3] = { GGML_ROPE_TYPE_IMROPE, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_NEOX };

    for (const int mode : modes) {
        for (const int64_t T : { (int64_t) 1, (int64_t) 8 }) {
            for (const bool with_yarn : { false, true }) {
                const float freq_base   = 10000000.0f;
                const float freq_scale  = with_yarn ? 0.5f : 1.0f;
                const float ext_factor  = with_yarn ? 1.0f : 0.0f;
                const float attn_factor = 1.0f;
                const float beta_fast   = 32.0f;
                const float beta_slow   = 1.0f;
                const int   n_ctx_orig  = 4096;

                const size_t mem = 32 * 1024 * 1024;
                std::vector<uint8_t> buf(mem);
                ggml_init_params p = { mem, buf.data(), false };
                ggml_context * ctx = ggml_init(p);

                // Full tensor [n_nope + D, H, T] so both strided main RoPE and partial RoPE are exercised
                ggml_tensor * full_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_nope + D, H, T);
                const int64_t n_pos  = (mode == GGML_ROPE_TYPE_NEOX) ? T : 4 * T;
                ggml_tensor * pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pos);

                for (int64_t i = 0; i < ggml_nelements(full_x); ++i) ((float *) full_x->data)[i] = dist(rng);
                for (int64_t t = 0; t < T; ++t) {
                    // 4 distinct position planes for MROPE/IMROPE, 1 plane for NEOX
                    ((int32_t *) pos->data)[0 * T + t] = (int32_t) (10 + t);
                    if (mode != GGML_ROPE_TYPE_NEOX) {
                        ((int32_t *) pos->data)[1 * T + t] = (int32_t) (200 + 3 * t);
                        ((int32_t *) pos->data)[2 * T + t] = (int32_t) (500 + 7 * t);
                        ((int32_t *) pos->data)[3 * T + t] = (int32_t) (900 + 5 * t);
                    }
                }

                ggml_tensor * front = ggml_view_3d(ctx, full_x, n_nope, H, T, full_x->nb[1], full_x->nb[2], 0);
                ggml_tensor * back  = ggml_view_3d(ctx, full_x, D, H, T, full_x->nb[1], full_x->nb[2],
                        (size_t) n_nope * sizeof(float));

                // hy_v4_flash_rope_to_neox + ggml_rope_multi / ggml_rope_ext
                ggml_tensor * neox_in = ggml_reshape_4d(ctx, ggml_cont(ctx, back), 2, D / 2, H, T);
                neox_in = ggml_cont(ctx, ggml_permute(ctx, neox_in, 1, 0, 2, 3));
                neox_in = ggml_reshape_3d(ctx, neox_in, D, H, T);

                ggml_tensor * rotated = nullptr;
                if (mode == GGML_ROPE_TYPE_NEOX) {
                    rotated = ggml_rope_ext(ctx, neox_in, pos, nullptr, (int) D, mode, n_ctx_orig,
                            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                } else {
                    int sec_copy[4] = { sections[0], sections[1], sections[2], sections[3] };
                    rotated = ggml_rope_multi(ctx, neox_in, pos, nullptr, (int) D, sec_copy, mode, n_ctx_orig,
                            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                }
                ggml_tensor * partial_out = ggml_concat(ctx, ggml_cont(ctx, front), rotated, 0);

                const std::vector<float> got_partial = eval_cpu_graph(ctx, partial_out);
                std::vector<float> got_rot((size_t) (D * H * T));
                std::memcpy(got_rot.data(), rotated->data, got_rot.size() * sizeof(float));

                // Reference fused interleaved IMROPE + partial passthrough
                float corr_dims[2];
                ggml_rope_yarn_corr_dims((int) D, n_ctx_orig, freq_base, beta_fast, beta_slow,
                        ggml_rope_get_truncate(rotated), corr_dims);
                const float theta_scale = std::pow(freq_base, -2.0f / (float) D);

                std::vector<float> ref_rot((size_t) (D * H * T));
                std::vector<float> ref_partial((size_t) ((n_nope + D) * H * T));
                const float   * x_ptr   = (const float *) full_x->data;
                const int32_t * pos_ptr = (const int32_t *) pos->data;

                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t h = 0; h < H; ++h) {
                        const float * x_row = x_ptr + (t * H + h) * (n_nope + D);
                        float * p_row = ref_partial.data() + (t * H + h) * (n_nope + D);
                        float * r_row = ref_rot.data() + (t * H + h) * D;
                        for (int64_t c = 0; c < n_nope; ++c) {
                            p_row[c] = x_row[c];
                        }
                        const float * x_rot = x_row + n_nope;
                        for (int p_idx = 0; p_idx < (int) (D / 2); ++p_idx) {
                            const float x0   = x_rot[2 * p_idx + 0];
                            const float x1   = x_rot[2 * p_idx + 1];
                            const float freq = std::pow(theta_scale, (float) p_idx);
                            float theta_base = 0.0f;
                            if (mode == GGML_ROPE_TYPE_IMROPE) {
                                theta_base = (float) pos_ptr[ref_mrope_pos_idx(p_idx, (int) t, (int) T, sections, true)] * freq;
                            } else if (mode == GGML_ROPE_TYPE_MROPE) {
                                theta_base = (float) pos_ptr[ref_mrope_pos_idx(p_idx, (int) t, (int) T, sections, false)] * freq;
                            } else {
                                theta_base = (float) pos_ptr[t] * freq;
                            }
                            float ct = 0.0f, st = 0.0f;
                            ref_yarn(theta_base, freq_scale, corr_dims, 2 * p_idx, ext_factor, attn_factor, ct, st);
                            const float y0 = x0 * ct - x1 * st;
                            const float y1 = x0 * st + x1 * ct;
                            r_row[p_idx]          = y0;
                            r_row[p_idx + D / 2]  = y1;
                            p_row[n_nope + p_idx]         = y0;
                            p_row[n_nope + p_idx + D / 2] = y1;
                        }
                    }
                }

                // ggml-cpu uses iterative theta *= theta_scale while rope.cu / hy4-ops.cu use powf(theta_scale, p);
                // at pos=900 a 1-ULP theta difference scales by ~900*eps (~5e-5).
                const float err_rot  = max_abs_diff(got_rot, ref_rot);
                const float err_part = max_abs_diff(got_partial, ref_partial);
                assert(err_rot < 1e-4f);
                assert(err_part < 1e-4f);
                ggml_free(ctx);
            }
        }
    }
    printf("  OK: IMROPE/MROPE/NEOX + partial IMROPE (YaRN off/on, 4 planes) max abs diff < 1e-4\n");
}

// -------------------------------------------------------------------------------------------------
// 3. P1: Pooled lightning-indexer key pooling + RMSNorm (F32 / F16 / Q8_0, kpool = 2, 4, 8, 16)
// -------------------------------------------------------------------------------------------------

static void test_kpool_rms_norm_parity() {
    printf("[3/7] Testing kpool + RMSNorm parity (F32/F16/Q8_0, kpool=1/2/4/8)...\n");

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    const int64_t D      = 64;
    const int64_t n_kv   = 48;
    const int64_t n_pool = 10;
    const float   eps    = 1e-5f;

    for (const ggml_type k_type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (const int64_t kpool : { (int64_t) 1, (int64_t) 2, (int64_t) 4, (int64_t) 8 }) {
            const size_t mem = 32 * 1024 * 1024;
            std::vector<uint8_t> buf(mem);
            ggml_init_params p = { mem, buf.data(), false };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * k_lid     = ggml_new_tensor_2d(ctx, k_type, 2 * D, n_kv);
            ggml_tensor * pool_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kpool * n_pool);
            ggml_tensor * ape       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, kpool);
            ggml_tensor * comp_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);

            std::vector<float> k_f32((size_t) (2 * D * n_kv));
            for (float & v : k_f32) v = dist(rng);
            ggml_quantize_chunk(k_type, k_f32.data(), k_lid->data, 0, n_kv, 2 * D, nullptr);

            // Dequantize k_lid back to f32 for exact reference parity on quantized cache
            std::vector<float> k_deq((size_t) (2 * D * n_kv));
            if (k_type == GGML_TYPE_F32) {
                k_deq = k_f32;
            } else {
                const auto * traits = ggml_get_type_traits(k_type);
                traits->to_float(k_lid->data, k_deq.data(), 2 * D * n_kv);
            }

            for (int64_t i = 0; i < kpool * n_pool; ++i) {
                ((int32_t *) pool_idxs->data)[i] = (int32_t) ((i * 7 + 3) % n_kv);
            }
            for (int64_t i = 0; i < D * kpool; ++i) ((float *) ape->data)[i] = dist(rng);
            for (int64_t i = 0; i < D; ++i)         ((float *) comp_norm->data)[i] = 1.0f + 0.1f * dist(rng);

            // Exact 17-node graph from src/models/hy-v4-flash.cpp:765-787
            ggml_tensor * rows   = ggml_get_rows(ctx, k_lid, pool_idxs);
            rows                 = ggml_reshape_3d(ctx, rows, 2 * D, kpool, n_pool);
            ggml_tensor * pv     = ggml_view_3d(ctx, rows, D, kpool, n_pool, rows->nb[1], rows->nb[2], 0);
            ggml_tensor * pg     = ggml_view_3d(ctx, rows, D, kpool, n_pool, rows->nb[1], rows->nb[2],
                    ggml_row_size(rows->type, D));
            ggml_tensor * logits = ggml_add(ctx, pg, ape);
            logits               = ggml_cont(ctx, ggml_permute(ctx, logits, 1, 0, 2, 3));
            ggml_tensor * probs  = ggml_soft_max(ctx, ggml_reshape_2d(ctx, logits, kpool, D * n_pool));
            probs                = ggml_reshape_3d(ctx, probs, kpool, D, n_pool);
            pv                   = ggml_cont(ctx, ggml_permute(ctx, pv, 1, 0, 2, 3));
            ggml_tensor * pooled = ggml_sum_rows(ctx, ggml_mul(ctx, probs, pv));
            pooled               = ggml_reshape_2d(ctx, pooled, D, n_pool);
            pooled               = ggml_mul(ctx, ggml_rms_norm(ctx, pooled, eps), comp_norm);

            const std::vector<float> got = eval_cpu_graph(ctx, pooled);

            // Scalar reference matching hy4_kpool_rms_norm_f32_kernel exact order
            std::vector<float> ref((size_t) (D * n_pool));
            const int32_t * pidx = (const int32_t *) pool_idxs->data;
            const float   * ape_d = (const float *) ape->data;
            const float   * cn_d  = (const float *) comp_norm->data;
            for (int64_t pi = 0; pi < n_pool; ++pi) {
                std::vector<float> z((size_t) D, 0.0f);
                float total_ss = 0.0f;
                for (int64_t d = 0; d < D; ++d) {
                    float g_max = -INFINITY;
                    std::vector<float> vv((size_t) kpool), gv((size_t) kpool);
                    for (int64_t j = 0; j < kpool; ++j) {
                        const int32_t r = pidx[pi * kpool + j];
                        vv[j] = k_deq[(size_t) r * (2 * D) + d];
                        gv[j] = k_deq[(size_t) r * (2 * D) + D + d] + ape_d[j * D + d];
                        g_max = std::max(g_max, gv[j]);
                    }
                    float denom = 0.0f;
                    std::vector<float> w((size_t) kpool);
                    for (int64_t j = 0; j < kpool; ++j) {
                        w[j] = std::exp(gv[j] - g_max);
                        denom += w[j];
                    }
                    const float inv_sum = 1.0f / denom;
                    float acc = 0.0f;
                    for (int64_t j = 0; j < kpool; ++j) {
                        const float prob = w[j] * inv_sum;
                        acc += prob * vv[j];
                    }
                    z[d] = acc;
                    total_ss += acc * acc;
                }
                const float inv_rms = 1.0f / std::sqrt(total_ss / (float) D + eps);
                for (int64_t d = 0; d < D; ++d) {
                    ref[pi * D + d] = (z[d] * inv_rms) * cn_d[d];
                }
            }

            assert(max_abs_diff(got, ref) < 1e-5f);
            ggml_free(ctx);
        }
    }
    printf("  OK: kpool + RMSNorm across F32/F16/Q8_0 and kpool=1/2/4/8 max abs diff < 1e-5\n");
}

// -------------------------------------------------------------------------------------------------
// 4. P1: Engram PLE pre-projection norm + lookup_norm + valid mask
// -------------------------------------------------------------------------------------------------

static void test_engram_pre_parity() {
    printf("[4/7] Testing Engram PLE pre-projection parity...\n");

    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    const int64_t D   = 64;
    const int64_t H   = 8;
    const int64_t nt  = 4;
    const float   eps = 1.1920929e-07f;

    const size_t mem = 16 * 1024 * 1024;
    std::vector<uint8_t> buf(mem);
    ggml_init_params p = { mem, buf.data(), false };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * rows        = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, nt);
    ggml_tensor * lookup_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, H);
    ggml_tensor * valid       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H * nt);

    for (int64_t i = 0; i < ggml_nelements(rows); ++i)        ((float *) rows->data)[i] = dist(rng);
    for (int64_t i = 0; i < ggml_nelements(lookup_norm); ++i) ((float *) lookup_norm->data)[i] = 1.0f + 0.2f * dist(rng);
    for (int64_t i = 0; i < H * nt; ++i)                      ((float *) valid->data)[i] = (i % 3 == 0) ? 0.0f : 1.0f;

    ggml_tensor * r = ggml_rms_norm(ctx, rows, eps);
    r = ggml_mul(ctx, r, lookup_norm);
    r = ggml_mul(ctx, r, ggml_reshape_3d(ctx, valid, 1, H, nt));

    const std::vector<float> got = eval_cpu_graph(ctx, r);

    std::vector<float> ref((size_t) (D * H * nt));
    for (int64_t it = 0; it < nt; ++it) {
        for (int64_t h = 0; h < H; ++h) {
            const float vm = ((const float *) valid->data)[it * H + h];
            float ss = 0.0f;
            for (int64_t d = 0; d < D; ++d) {
                const float xv = ((const float *) rows->data)[((it * H + h) * D) + d];
                ss += xv * xv;
            }
            const float inv_rms = 1.0f / std::sqrt(ss / (float) D + eps);
            for (int64_t d = 0; d < D; ++d) {
                const float xv = ((const float *) rows->data)[((it * H + h) * D) + d];
                const float lw = ((const float *) lookup_norm->data)[h * D + d];
                ref[((it * H + h) * D) + d] = ((xv * inv_rms) * lw) * vm;
            }
        }
    }

    assert(max_abs_diff(got, ref) < 1e-5f);
    ggml_free(ctx);
    printf("  OK: Engram PLE pre-projection max abs diff < 1e-5\n");
}

// -------------------------------------------------------------------------------------------------
// 5. P1: Engram PLE post-projection gate + residual add (valid, invalid, negative dot, zero dot)
// -------------------------------------------------------------------------------------------------

static void test_engram_post_parity() {
    printf("[5/7] Testing Engram PLE post-projection parity (valid, dead, neg-dot, zero-dot)...\n");

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    const int64_t D      = 128;
    const int64_t hc     = 4;
    const int64_t n_cols = 8;
    const int64_t nt     = 4;
    const float   eps    = 1.1920929e-07f;

    const size_t mem = 32 * 1024 * 1024;
    std::vector<uint8_t> buf(mem);
    ggml_init_params p = { mem, buf.data(), false };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * kv_3d     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, hc + 1, nt);
    ggml_tensor * kv_b      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, hc + 1);
    ggml_tensor * x         = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, hc, nt);
    ggml_tensor * egate     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, hc);
    ggml_tensor * pre_gamma = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
    ggml_tensor * hc_scale  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, hc);
    ggml_tensor * valid     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_cols * nt);

    for (int64_t i = 0; i < ggml_nelements(kv_3d); ++i)     ((float *) kv_3d->data)[i] = dist(rng);
    for (int64_t i = 0; i < ggml_nelements(kv_b); ++i)      ((float *) kv_b->data)[i] = dist(rng) * 0.2f;
    for (int64_t i = 0; i < ggml_nelements(x); ++i)         ((float *) x->data)[i] = dist(rng);
    for (int64_t i = 0; i < ggml_nelements(egate); ++i)     ((float *) egate->data)[i] = dist(rng);
    for (int64_t i = 0; i < ggml_nelements(pre_gamma); ++i) ((float *) pre_gamma->data)[i] = 1.0f + 0.1f * dist(rng);
    for (int64_t i = 0; i < ggml_nelements(hc_scale); ++i)  ((float *) hc_scale->data)[i] = dist(rng) * 0.1f;

    // Token 0: valid, normal dot; Token 1: all invalid (valid==0);
    // Token 2: valid, force negative dot; Token 3: valid, force exact zero dot (x=0 -> dot=0, sign(0)=+1).
    for (int64_t c = 0; c < n_cols; ++c) {
        ((float *) valid->data)[0 * n_cols + c] = 1.0f;
        ((float *) valid->data)[1 * n_cols + c] = 0.0f;
        ((float *) valid->data)[2 * n_cols + c] = (c == 3) ? 1.0f : 0.0f;
        ((float *) valid->data)[3 * n_cols + c] = 1.0f;
    }
    for (int64_t h = 0; h < hc; ++h) {
        for (int64_t d = 0; d < D; ++d) {
            // Token 2: make key opposite sign to x * egate so dot < 0
            const float xv = ((float *) x->data)[(2 * hc + h) * D + d];
            const float eg = ((float *) egate->data)[h * D + d];
            const float kb = ((float *) kv_b->data)[h * D + d];
            ((float *) kv_3d->data)[(2 * (hc + 1) + h) * D + d] = -(xv * eg) - kb;
            // Token 3: zero x so dot == 0.0f (exercises clamp 1e-6 and sign(0) == +1)
            ((float *) x->data)[(3 * hc + h) * D + d] = 0.0f;
        }
    }

    // Exact unfused graph from src/models/hy-v4-flash.cpp:506-535
    ggml_tensor * kv    = ggml_add(ctx, kv_3d, kv_b);
    ggml_tensor * key   = ggml_cont(ctx, ggml_view_3d(ctx, kv, D, hc, nt, kv->nb[1], kv->nb[2], 0));
    ggml_tensor * value = ggml_cont(ctx, ggml_view_3d(ctx, kv, D, 1,  nt, kv->nb[1], kv->nb[2], hc * kv->nb[1]));

    ggml_tensor * dot = ggml_mul(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), ggml_rms_norm(ctx, key, eps)), egate);
    dot = ggml_scale(ctx, ggml_sum_rows(ctx, dot), 1.0f / std::sqrt((float) D));

    ggml_tensor * mag  = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, dot), 1e-6f, INFINITY));
    ggml_tensor * sign = ggml_scale_bias(ctx, ggml_step(ctx, ggml_neg(ctx, dot)), -2.0f, 1.0f);
    ggml_tensor * gate = ggml_sigmoid(ctx, ggml_mul(ctx, mag, sign));

    ggml_tensor * signal = ggml_mul(ctx, ggml_rms_norm(ctx, value, eps), pre_gamma);
    ggml_tensor * scale  = ggml_add(ctx, ggml_repeat_4d(ctx, gate, D, hc, nt, 1), hc_scale);
    ggml_tensor * delta  = ggml_mul(ctx, ggml_repeat_4d(ctx, signal, D, hc, nt, 1), scale);

    ggml_tensor * any = ggml_sum_rows(ctx, ggml_reshape_2d(ctx, valid, n_cols, nt));
    any = ggml_step(ctx, any);
    delta = ggml_mul(ctx, delta, ggml_reshape_3d(ctx, any, 1, 1, nt));
    ggml_tensor * out = ggml_add(ctx, x, delta);

    const std::vector<float> got = eval_cpu_graph(ctx, out);

    // 2-pass scalar reference matching hy4_engram_gate_add_f32_kernel
    std::vector<float> ref((size_t) (D * hc * nt));
    const float inv_sqrt_d = 1.0f / std::sqrt((float) D);
    for (int64_t it = 0; it < nt; ++it) {
        float vs = 0.0f;
        for (int64_t c = 0; c < n_cols; ++c) vs += ((const float *) valid->data)[it * n_cols + c];
        const float * x_tok = (const float *) x->data + it * hc * D;
        float       * d_tok = ref.data() + it * hc * D;
        if (!(vs > 0.0f)) {
            std::memcpy(d_tok, x_tok, (size_t) (hc * D) * sizeof(float));
            continue;
        }
        const float * kv_tok = (const float *) kv_3d->data + it * (hc + 1) * D;
        const float * kb     = (const float *) kv_b->data;
        const float * eg     = (const float *) egate->data;
        const float * pg     = (const float *) pre_gamma->data;
        const float * hs     = (const float *) hc_scale->data;

        float v_sq = 0.0f;
        float x_sq[4] = {}, k_sq[4] = {};
        for (int64_t d = 0; d < D; ++d) {
            const float val = kv_tok[4 * D + d] + kb[4 * D + d];
            v_sq += val * val;
            for (int64_t h = 0; h < hc; ++h) {
                const float xv = x_tok[h * D + d];
                const float kvv = kv_tok[h * D + d] + kb[h * D + d];
                x_sq[h] += xv * xv;
                k_sq[h] += kvv * kvv;
            }
        }
        const float inv_v = 1.0f / std::sqrt(v_sq / (float) D + eps);
        float inv_x[4], inv_k[4], g_val[4];
        for (int64_t h = 0; h < hc; ++h) {
            inv_x[h] = 1.0f / std::sqrt(x_sq[h] / (float) D + eps);
            inv_k[h] = 1.0f / std::sqrt(k_sq[h] / (float) D + eps);
            float acc = 0.0f;
            for (int64_t d = 0; d < D; ++d) {
                const float xn = x_tok[h * D + d] * inv_x[h];
                const float kn = (kv_tok[h * D + d] + kb[h * D + d]) * inv_k[h];
                acc += (xn * kn) * eg[h * D + d];
            }
            const float dv  = acc * inv_sqrt_d;
            const float mg  = std::sqrt(std::max(std::fabs(dv), 1e-6f));
            const float sgn = (-dv > 0.0f) ? -1.0f : 1.0f;
            g_val[h] = 1.0f / (1.0f + std::exp(-(mg * sgn)));
        }
        for (int64_t d = 0; d < D; ++d) {
            const float sig = ((kv_tok[4 * D + d] + kb[4 * D + d]) * inv_v) * pg[d];
            for (int64_t h = 0; h < hc; ++h) {
                d_tok[h * D + d] = x_tok[h * D + d] + sig * (g_val[h] + hs[h * D + d]);
            }
        }
    }

    assert(max_abs_diff(got, ref) < 1e-5f);
    // Token 1 (dead n-gram) must equal x bit-for-bit
    for (int64_t i = 0; i < hc * D; ++i) {
        assert(got[(size_t) (1 * hc * D + i)] == ((const float *) x->data)[1 * hc * D + i]);
    }
    ggml_free(ctx);
    printf("  OK: Engram PLE post-projection max abs diff < 1e-5 (dead token bit-exact)\n");
}

// -------------------------------------------------------------------------------------------------
// 6. P0: Short-Context Indexer Bypass (CHONK_HY4_SHORT_INDEXER_SKIP=0 vs 1) end-to-end parity
// -------------------------------------------------------------------------------------------------

static constexpr int32_t k_vocab   = 128;
static constexpr int32_t k_embd    = 128;
static constexpr int32_t k_n_layer = 4;

static gguf_context_ptr make_hy4_skip_gguf() {
    gguf_context_ptr ctx(gguf_init_empty());
    auto key = [](llm_kv k) { return llama_arch_kv_name(LLM_ARCH_HY_V4_FLASH, k); };
    auto u32 = [&](llm_kv k, uint32_t v)     { gguf_set_val_u32 (ctx.get(), key(k).c_str(), v); };
    auto f32 = [&](llm_kv k, float v)        { gguf_set_val_f32 (ctx.get(), key(k).c_str(), v); };
    auto str = [&](llm_kv k, const char * v) { gguf_set_val_str (ctx.get(), key(k).c_str(), v); };
    auto arr = [&](llm_kv k, gguf_type t, const auto & v) {
        gguf_set_arr_data(ctx.get(), key(k).c_str(), t, v.data(), v.size());
    };

    str(LLM_KV_GENERAL_ARCHITECTURE, llama_arch_name(LLM_ARCH_HY_V4_FLASH));
    str(LLM_KV_TOKENIZER_MODEL, "no_vocab");
    u32(LLM_KV_VOCAB_SIZE,                    k_vocab);
    u32(LLM_KV_CONTEXT_LENGTH,                512);
    u32(LLM_KV_EMBEDDING_LENGTH,              k_embd);
    u32(LLM_KV_BLOCK_COUNT,                   k_n_layer);
    u32(LLM_KV_LEADING_DENSE_BLOCK_COUNT,     1);
    u32(LLM_KV_FEED_FORWARD_LENGTH,           128);
    f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-5f);

    const std::vector<uint32_t> n_head_arr  = { 2, 4, 2, 4 };
    const std::vector<uint32_t> n_kv_arr    = { 1, 1, 1, 1 };
    const std::vector<uint32_t> is_swa_arr  = { 0, 1, 0, 1 };
    const std::vector<uint32_t> idx_types   = { 1, 0, 1, 0 };
    arr(LLM_KV_ATTENTION_HEAD_COUNT,             GGUF_TYPE_UINT32, n_head_arr);
    arr(LLM_KV_ATTENTION_HEAD_COUNT_KV,          GGUF_TYPE_UINT32, n_kv_arr);
    arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, GGUF_TYPE_UINT32, is_swa_arr);
    arr(LLM_KV_ATTENTION_INDEXER_TYPES,          GGUF_TYPE_UINT32, idx_types);

    u32(LLM_KV_ATTENTION_Q_LORA_RANK,         64);
    u32(LLM_KV_ATTENTION_KV_LORA_RANK,        64);
    u32(LLM_KV_ATTENTION_KEY_LENGTH,          128);
    u32(LLM_KV_ATTENTION_VALUE_LENGTH,        128);
    u32(LLM_KV_ATTENTION_KEY_LENGTH_MLA,      128);
    u32(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,    128);
    u32(LLM_KV_ROPE_DIMENSION_COUNT,          64);
    f32(LLM_KV_ROPE_FREQ_BASE,                10000000.0f);
    f32(LLM_KV_ROPE_FREQ_BASE_SWA,            10000.0f);
    u32(LLM_KV_ATTENTION_SLIDING_WINDOW,      16);

    const std::vector<uint32_t> mrope_sec = { 12, 10, 10, 0 };
    arr(LLM_KV_ROPE_DIMENSION_SECTIONS, GGUF_TYPE_UINT32, mrope_sec);

    // Pooled indexer with top_k = 256 (aligned with llama_kv_cache n_pad = 256), kpool = 4, tail = true
    u32(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,  2);
    u32(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,  96);
    u32(LLM_KV_ATTENTION_INDEXER_TOP_K,       256);
    u32(LLM_KV_ATTENTION_INDEXER_KPOOL,       4);
    gguf_set_val_bool(ctx.get(), key(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL).c_str(), true);

    u32(LLM_KV_HYPER_CONNECTION_COUNT,     4);
    f32(LLM_KV_HYPER_CONNECTION_EPSILON,   1e-6f);
    f32(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);

    u32(LLM_KV_EXPERT_COUNT,               8);
    u32(LLM_KV_EXPERT_USED_COUNT,          2);
    u32(LLM_KV_EXPERT_SHARED_COUNT,        1);
    u32(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, 64);
    u32(LLM_KV_EXPERT_LATENT_LENGTH,       64);
    u32(LLM_KV_EXPERT_GATING_FUNC,         LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID);
    f32(LLM_KV_EXPERT_WEIGHTS_SCALE,       2.0f);
    gguf_set_val_bool(ctx.get(), key(LLM_KV_EXPERT_WEIGHTS_NORM).c_str(), true);
    f32(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);

    return ctx;
}

static void init_det_weights(ggml_tensor * t, void *) {
    std::mt19937 rng((uint32_t) std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.05f);
    std::vector<float> data((size_t) ggml_nelements(t));
    for (float & v : data) v = dist(rng);
    if (std::strstr(t->name, "_norm") != nullptr) {
        for (float & v : data) v = 1.0f + 0.1f * v;
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, data.data(), raw.data(), 0, ggml_nelements(t) / t->ne[0], t->ne[0], nullptr);
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
}

struct skip_trace {
    std::vector<float> logits;
    int score_nodes_short = 0;
    int score_nodes_long  = 0;
};

static skip_trace run_hy4_skip_scenario(llama_model * model, bool enable_skip) {
    set_env_var("CHONK_HY4_SHORT_INDEXER_SKIP", enable_skip ? "1" : "0");

    struct cb_state {
        int score_count = 0;
    } st;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 512;
    cparams.n_batch         = 256;
    cparams.n_ubatch        = 64;
    cparams.n_seq_max       = 2;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    cparams.kv_unified      = true;
    cparams.cb_eval         = [](ggml_tensor * t, bool ask, void * ud) -> bool {
        if (ask && t->op == GGML_OP_LIGHTNING_INDEXER) {
            static_cast<cb_state *>(ud)->score_count++;
        }
        return false;
    };
    cparams.cb_eval_user_data = &st;

    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    assert(ctx);
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    assert(batch);

    skip_trace out;
    auto push_and_eval = [&](const std::vector<llama_token> & toks, llama_seq_id seq_id, llama_pos start_pos, bool all_logits) {
        llama_batch_ext_clear(batch.get());
        llama_pos pos = start_pos;
        for (size_t i = 0; i < toks.size(); ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), seq_id, toks[i]);
            assert(idx >= 0);
            llama_batch_ext_set_pos(batch.get(), idx, &pos);
            pos++;
            llama_batch_ext_set_output_logits(batch.get(), idx, all_logits || (i + 1 == toks.size()));
        }
        assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        const int32_t n_out = all_logits ? (int32_t) toks.size() : 1;
        for (int32_t i = 0; i < n_out; ++i) {
            const float * lg = llama_get_logits_ith(ctx.get(), all_logits ? i : -1);
            assert(lg != nullptr);
            out.logits.insert(out.logits.end(), lg, lg + k_vocab);
        }
    };

    // Phase A: short context within n_kv = 256 <= top_k = 256 (prefill + T=1 decode + T=4 verify + boundary 256)
    st.score_count = 0;
    std::vector<llama_token> p_short(250);
    for (size_t i = 0; i < p_short.size(); ++i) p_short[i] = (llama_token) ((i * 13 + 3) % k_vocab);
    push_and_eval(p_short, 0, 0, false);
    push_and_eval({ 41 }, 0, 250, true);
    push_and_eval({ 43, 47, 53, 59 }, 0, 251, true);
    push_and_eval({ 61 }, 0, 255, true); // hits used == 256, n_kv == 256 == top_k
    out.score_nodes_short = st.score_count;

    // Phase B: cross top_k boundary (n_kv -> 512 > 256) -> must rebuild graph and read populated LID cache!
    st.score_count = 0;
    push_and_eval({ 73 }, 0, 256, true);
    push_and_eval({ 79, 83, 89, 97 }, 0, 257, true);
    out.score_nodes_long = st.score_count;

    // Phase C: rollback below top_k (keep 0..63 -> n_kv = 256) then decode & multi-seq batch
    assert(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 64, -1));
    push_and_eval({ 5, 13 }, 0, 64, true);

    // Multi-sequence batch (seq 0 + seq 1 simultaneously) must safely disable skip
    llama_batch_ext_clear(batch.get());
    llama_pos p0 = 66, p1 = 0;
    int32_t i0 = llama_batch_ext_add_token(batch.get(), 0, 17);
    int32_t i1 = llama_batch_ext_add_token(batch.get(), 1, 21);
    llama_batch_ext_set_pos(batch.get(), i0, &p0);
    llama_batch_ext_set_pos(batch.get(), i1, &p1);
    llama_batch_ext_set_output_logits(batch.get(), i0, true);
    llama_batch_ext_set_output_logits(batch.get(), i1, true);
    assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    for (int32_t k = 0; k < 2; ++k) {
        const float * lg = llama_get_logits_ith(ctx.get(), k);
        assert(lg != nullptr);
        out.logits.insert(out.logits.end(), lg, lg + k_vocab);
    }

    return out;
}

static void test_short_indexer_skip_e2e_parity() {
    printf("[6/7] Testing CHONK_HY4_SHORT_INDEXER_SKIP=0 vs 1 end-to-end hy_v4_flash parity...\n");

    auto gguf = make_hy4_skip_gguf();
    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[] = { nullptr };
    mparams.devices = devs;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), init_det_weights, nullptr, mparams));
    assert(model);

    const skip_trace off = run_hy4_skip_scenario(model.get(), false);
    const skip_trace on  = run_hy4_skip_scenario(model.get(), true);

    set_env_var("CHONK_HY4_SHORT_INDEXER_SKIP", "0");

    // Verify indexer actually ran when OFF, was skipped during short context when ON, and resumed after crossing top_k
    assert(off.score_nodes_short > 0);
    assert(on.score_nodes_short == 0);
    assert(off.score_nodes_long > 0);
    assert(on.score_nodes_long == off.score_nodes_long);

    // Logits must be BIT-EXACT (0.0f max abs diff) across short, boundary, long, rollback, and multi-seq!
    const float diff = max_abs_diff(off.logits, on.logits);
    printf("  short_indexer_nodes: off=%d on=%d | long_indexer_nodes: off=%d on=%d | max_logit_diff=%.9g\n",
            off.score_nodes_short, on.score_nodes_short, off.score_nodes_long, on.score_nodes_long, diff);
    assert(diff == 0.0f);
    assert(std::memcmp(off.logits.data(), on.logits.data(), off.logits.size() * sizeof(float)) == 0);

    printf("  OK: CHONK_HY4_SHORT_INDEXER_SKIP=1 is 0-ULP bit-exact across short/boundary/long/rollback/multi-seq\n");
}

// -------------------------------------------------------------------------------------------------
// 7. P1-4: Equal-position 2D M-RoPE & duplicate-pos cells MUST reject short-indexer bypass
// -------------------------------------------------------------------------------------------------

struct mrope_guard_trace {
    std::vector<float> logits;
    int score_1d_prefix   = 0;
    int score_mrope_2d    = 0;
    int score_post_mrope  = 0;
    int score_dup_1d      = 0;
    int score_resumed_1d  = 0;
};

static mrope_guard_trace run_mrope_guard_scenario(llama_model * model, bool enable_skip) {
    set_env_var("CHONK_HY4_SHORT_INDEXER_SKIP", enable_skip ? "1" : "0");

    struct cb_state {
        int score_count = 0;
    } st;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 512;
    cparams.n_batch         = 256;
    cparams.n_ubatch        = 64;
    cparams.n_seq_max       = 2;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    cparams.kv_unified      = true;
    cparams.cb_eval         = [](ggml_tensor * t, bool ask, void * ud) -> bool {
        if (ask && t->op == GGML_OP_LIGHTNING_INDEXER) {
            static_cast<cb_state *>(ud)->score_count++;
        }
        return false;
    };
    cparams.cb_eval_user_data = &st;

    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    assert(ctx);
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    assert(batch);

    mrope_guard_trace out;
    auto eval_tokens_1d = [&](const std::vector<llama_token> & toks, const std::vector<llama_pos> & positions) {
        assert(toks.size() == positions.size());
        llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < toks.size(); ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, toks[i]);
            assert(idx >= 0);
            llama_pos p = positions[i];
            assert(llama_batch_ext_set_pos(batch.get(), idx, &p));
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        for (size_t i = 0; i < toks.size(); ++i) {
            const float * lg = llama_get_logits_ith(ctx.get(), (int32_t) i);
            assert(lg != nullptr);
            out.logits.insert(out.logits.end(), lg, lg + k_vocab);
        }
    };

    // Deterministic embeddings for 4 equal-position 2D M-RoPE image patches
    std::mt19937 rng(314159);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::vector<float> patch_embd((size_t) (4 * k_embd));
    for (float & v : patch_embd) v = dist(rng);

    // Phase 1: strictly monotonic 1D text prefix (pos 0, 1, 2, 3) -> bypass allowed when enabled
    st.score_count = 0;
    eval_tokens_1d({ 11, 22, 33, 44 }, { 0, 1, 2, 3 });
    out.score_1d_prefix = st.score_count;

    // Phase 2: 4 equal-position 2D M-RoPE patches sharing t=4 with spatially reversed (y, x):
    //   cell order: (1,1), (0,1), (1,0), (0,0) -> cell ID order disagrees with is_2d_gt spatial order!
    //   Bypass MUST be rejected so raw 2D mask and pooled indexer match bit-exact.
    st.score_count = 0;
    llama_batch_ext_clear(batch.get());
    const llama_pos mrope_pos[4][4] = {
        { 4, 1, 1, 4 },
        { 4, 0, 1, 4 },
        { 4, 1, 0, 4 },
        { 4, 0, 0, 4 },
    };
    for (int i = 0; i < 4; ++i) {
        llama_embd em = { patch_embd.data() + (size_t) i * k_embd, 1, (size_t) k_embd };
        const int32_t idx = llama_batch_ext_add_embd(batch.get(), 0, em);
        assert(idx >= 0);
        assert(llama_batch_ext_set_pos(batch.get(), idx, mrope_pos[i]));
        llama_batch_ext_set_output_logits(batch.get(), idx, true);
    }
    assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    for (int i = 0; i < 4; ++i) {
        const float * lg = llama_get_logits_ith(ctx.get(), i);
        assert(lg != nullptr);
        out.logits.insert(out.logits.end(), lg, lg + k_vocab);
    }
    out.score_mrope_2d = st.score_count;

    // Phase 3: subsequent 1D text token at pos=8 while equal-position 2D M-RoPE cells remain in KV cache
    //   Bypass MUST stay rejected because KV cache still holds equal-position / non-1D cells.
    st.score_count = 0;
    eval_tokens_1d({ 55 }, { 8 });
    out.score_post_mrope = st.score_count;

    // Phase 4: remove M-RoPE cells (pos >= 4), then submit 2 tokens sharing equal temporal pos=4
    //   with 1D coordinates (ext.x == ext.y == 4). Bypass MUST be rejected for duplicate temporal pos too.
    assert(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 4, -1));
    st.score_count = 0;
    eval_tokens_1d({ 66, 67 }, { 4, 4 });
    out.score_dup_1d = st.score_count;

    // Phase 5: remove pos >= 4, then decode strictly monotonic 1D token pos=4 -> bypass cleanly resumes
    assert(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 4, -1));
    st.score_count = 0;
    eval_tokens_1d({ 77 }, { 4 });
    out.score_resumed_1d = st.score_count;

    return out;
}

static void test_short_indexer_skip_mrope_guard() {
    printf("[7/7] Testing P1-4 equal-position 2D M-RoPE & duplicate-pos bypass rejection...\n");

    auto gguf = make_hy4_skip_gguf();
    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[] = { nullptr };
    mparams.devices = devs;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), init_det_weights, nullptr, mparams));
    assert(model);

    const mrope_guard_trace off = run_mrope_guard_scenario(model.get(), false);
    const mrope_guard_trace on  = run_mrope_guard_scenario(model.get(), true);

    set_env_var("CHONK_HY4_SHORT_INDEXER_SKIP", "0");

    assert(off.score_1d_prefix  > 0 && on.score_1d_prefix  == 0);
    assert(off.score_mrope_2d   > 0 && on.score_mrope_2d   == off.score_mrope_2d);
    assert(off.score_post_mrope > 0 && on.score_post_mrope == off.score_post_mrope);
    assert(off.score_dup_1d     > 0 && on.score_dup_1d     == off.score_dup_1d);
    assert(off.score_resumed_1d > 0 && on.score_resumed_1d == 0);

    const float diff = max_abs_diff(off.logits, on.logits);
    printf("  mrope_guard_nodes (off/on): 1d=%d/%d mrope2d=%d/%d post=%d/%d dup1d=%d/%d resumed=%d/%d | max_logit_diff=%.9g\n",
            off.score_1d_prefix, on.score_1d_prefix,
            off.score_mrope_2d, on.score_mrope_2d,
            off.score_post_mrope, on.score_post_mrope,
            off.score_dup_1d, on.score_dup_1d,
            off.score_resumed_1d, on.score_resumed_1d,
            diff);
    assert(diff == 0.0f);
    assert(std::memcmp(off.logits.data(), on.logits.data(), off.logits.size() * sizeof(float)) == 0);

    printf("  OK: P1-4 equal-position M-RoPE & duplicate-pos cells reject bypass with 0-ULP parity\n");
}

} // anonymous namespace

int main() {
    test_hc_act_and_post_parity();
    test_interleaved_and_partial_imrope_parity();
    test_kpool_rms_norm_parity();
    test_engram_pre_parity();
    test_engram_post_parity();
    test_short_indexer_skip_e2e_parity();
    test_short_indexer_skip_mrope_guard();
    printf("ALL test-chonk-hy4-ops CHECKS PASSED\n");
    return 0;
}
