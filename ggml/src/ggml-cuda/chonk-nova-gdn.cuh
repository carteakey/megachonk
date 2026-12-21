// Unified NOVA-8 SM86 CUDA Fused Gated DeltaNet (GDN) Ops (opt-in via CHONK_NOVA_FUSE_GDN=1 or CHONK_NOVA_ALL=1)
//
// Targets Qwen4-35B-A3B's 30 GDN layers by eliminating ~270 CUDA kernel launches/step and intermediate
// global memory traffic while preserving exact F32 math:
//   1. "nova_gdn_gate_beta"       : fuses sigmoid(beta) + softplus(alpha + ssm_dt) * ssm_a into
//                                   packed [num_v_heads, n_seq_tokens, n_seqs, 2] (4 -> 1 ops/layer)
//   2. "nova_gdn_conv_silu_l2norm": fuses ssm_conv + silu + Q/K build_gdn_l2_norm into 3 contiguous
//                                   Q|K|V planes (5 -> 1 ops/layer, eliminates 2 intermediate buffers)
//   3. "nova_gdn_rms_norm_gated"  : fuses rms_norm(out, eps) * ssm_norm * sigmoid(z) (3-4 -> 1 ops/layer)
//                                   NOTE: Qwen4 GDN uses sigmoid(z), NOT silu(z).
//
// Zero external dependencies; 100% CUDA Graph compatible (zero host syncs, deterministic launch grids).
#pragma once

#include "common-context.cuh"
#include "common-reduce.cuh"
#include "ggml.h"
#include "unary.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace nova_omega_gdn {

// ============================================================================
// 1. Fused GDN Gate + Beta ("nova_gdn_gate_beta")
// ============================================================================
template <bool MERGED_BA>
static __global__ void nova_gdn_gate_beta_kernel(
        const float * __restrict__ src0,
        const float * __restrict__ src1_alpha,
        const float * __restrict__ ssm_dt,
        const float * __restrict__ ssm_a,
        float       * __restrict__ dst,
        int64_t num_v_heads,
        int64_t total) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t h = idx % num_v_heads;

    float b_raw, a_raw;
    if constexpr (MERGED_BA) {
        const int64_t tok = idx / num_v_heads;
        const float * row = src0 + tok * (2 * num_v_heads);
        b_raw = row[h];
        a_raw = row[num_v_heads + h];
    } else {
        b_raw = src0[idx];
        a_raw = src1_alpha[idx];
    }

    const float b_val = 1.0f / (1.0f + expf(-b_raw));
    const float ab    = a_raw + ssm_dt[h];
    // Matches ggml-cuda unary.cu op_softplus exactly
    const float sp    = (ab > 20.0f) ? ab : log1pf(expf(ab));
    const float g_val = sp * ssm_a[h];

    dst[idx]         = b_val;
    dst[total + idx] = g_val;
}

static bool gate_beta_supported(const ggml_tensor * op) {
    if (!op || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    if (!op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    const bool separate = (op->src[3] != nullptr);
    const int n_src = separate ? 4 : 3;
    for (int i = 0; i < n_src; ++i) {
        if (op->src[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[i])) {
            return false;
        }
    }
    return op->ne[3] == 2;
}

static void gate_beta_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t num_v_heads = dst->ne[0];
    const int64_t total       = dst->ne[0] * dst->ne[1] * dst->ne[2];
    const int threads         = 128;
    const int blocks          = (int) ((total + threads - 1) / threads);
    const bool separate       = (dst->src[3] != nullptr);

    if (separate) {
        nova_gdn_gate_beta_kernel<false><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) dst->src[0]->data,
            (const float *) dst->src[1]->data,
            (const float *) dst->src[2]->data,
            (const float *) dst->src[3]->data,
            (float *) dst->data,
            num_v_heads,
            total);
    } else {
        nova_gdn_gate_beta_kernel<true><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) dst->src[0]->data,
            nullptr,
            (const float *) dst->src[1]->data,
            (const float *) dst->src[2]->data,
            (float *) dst->data,
            num_v_heads,
            total);
    }
}

// ============================================================================
// 2. Fused GDN Depthwise Conv1D + SiLU + Q/K L2 Norm ("nova_gdn_conv_silu_l2norm")
// ============================================================================
template <int D_CONV_STATIC>
static __global__ void nova_gdn_conv_silu_l2norm_h128_kernel(
        const float * __restrict__ conv_input,
        const float * __restrict__ conv_kernel,
        float       * __restrict__ dst,
        int64_t ci_nb1_f,
        int64_t ci_nb2_f,
        int64_t ck_nb1_f,
        int32_t d_conv_dyn,
        int32_t num_k_heads,
        int32_t num_v_heads,
        int32_t n_seq_tokens,
        int32_t n_seqs,
        float   eps) {
    const int lane = threadIdx.x; // 0..31
    const int64_t n_tok_all = (int64_t) n_seq_tokens * (int64_t) n_seqs;
    const int64_t q_blocks  = (int64_t) num_k_heads * n_tok_all;
    const int64_t k_end     = 2 * q_blocks;
    const int64_t blk       = (int64_t) blockIdx.x;

    int64_t c_head = 0;
    int64_t tok    = 0;
    bool do_l2norm = false;

    if (blk < q_blocks) {
        c_head    = blk % num_k_heads;
        tok       = blk / num_k_heads;
        do_l2norm = true;
    } else if (blk < k_end) {
        const int64_t b2 = blk - q_blocks;
        c_head    = num_k_heads + (b2 % num_k_heads);
        tok       = b2 / num_k_heads;
        do_l2norm = true;
    } else {
        const int64_t b3 = blk - k_end;
        c_head    = 2 * num_k_heads + (b3 % num_v_heads);
        tok       = b3 / num_v_heads;
        do_l2norm = false;
    }

    const int64_t t = tok % n_seq_tokens;
    const int64_t s = tok / n_seq_tokens;
    const int64_t ch0 = c_head * 128 + lane * 4;

    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int64_t ch = ch0 + k;
        const float * x_ptr = conv_input  + s * ci_nb2_f + ch * ci_nb1_f + t;
        const float * w_ptr = conv_kernel + ch * ck_nb1_f;
        float sumf = 0.0f;
        if constexpr (D_CONV_STATIC > 0) {
            #pragma unroll
            for (int j = 0; j < D_CONV_STATIC; ++j) {
                sumf += x_ptr[j] * w_ptr[j];
            }
        } else {
            for (int j = 0; j < d_conv_dyn; ++j) {
                sumf += x_ptr[j] * w_ptr[j];
            }
        }
        v[k] = ggml_cuda_op_silu_single(sumf);
    }

    float4 * out4 = reinterpret_cast<float4 *>(dst + blk * 128);
    if (!do_l2norm) {
        out4[lane] = make_float4(v[0], v[1], v[2], v[3]);
        return;
    }

    // Bit-exact match to norm.cu rms_norm_f32<float, 32, 1, true, do_scale=true>
    // for build_gdn_l2_norm: ggml_scale(ggml_rms_norm(x, eps/128), 1/sqrt(128))
    float tmp = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    tmp = warp_reduce_sum<32>(tmp);
    const float inv_rms   = rsqrtf(tmp / 128.0f + eps / 128.0f);
    const float scale_out = 1.0f / sqrtf(128.0f);
    float4 r = make_float4(inv_rms * v[0], inv_rms * v[1], inv_rms * v[2], inv_rms * v[3]);
    r.x *= scale_out;
    r.y *= scale_out;
    r.z *= scale_out;
    r.w *= scale_out;
    out4[lane] = r;
}

static bool conv_silu_l2norm_supported(const ggml_tensor * op) {
    if (!op || !op->src[0] || !op->src[1]) {
        return false;
    }
    return op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 &&
           op->src[1]->type == GGML_TYPE_F32 &&
           op->src[0]->nb[0] == sizeof(float) &&
           op->src[1]->nb[0] == sizeof(float) &&
           ggml_is_contiguous(op) &&
           op->ne[0] == 128;
}

static void conv_silu_l2norm_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ci = dst->src[0];
    const ggml_tensor * ck = dst->src[1];

    const int32_t num_k_heads  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t num_v_heads  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int32_t n_seq_tokens = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 2);
    const float   eps          = ggml_get_op_params_f32(dst, GGML_INTERNAL_OP_PARAMS + 3);
    const int32_t n_seqs       = (int32_t) ci->ne[2];
    const int32_t d_conv       = (int32_t) ck->ne[0];

    const int64_t ci_nb1_f = (int64_t) (ci->nb[1] / sizeof(float));
    const int64_t ci_nb2_f = (int64_t) (ci->nb[2] / sizeof(float));
    const int64_t ck_nb1_f = (int64_t) (ck->nb[1] / sizeof(float));

    const int64_t n_blocks = (int64_t) (2 * num_k_heads + num_v_heads) * (int64_t) n_seq_tokens * (int64_t) n_seqs;
    const int threads = 32;

    if (d_conv == 4) {
        nova_gdn_conv_silu_l2norm_h128_kernel<4><<<(int) n_blocks, threads, 0, ctx.stream()>>>(
            (const float *) ci->data, (const float *) ck->data, (float *) dst->data,
            ci_nb1_f, ci_nb2_f, ck_nb1_f, 4, num_k_heads, num_v_heads, n_seq_tokens, n_seqs, eps);
    } else {
        nova_gdn_conv_silu_l2norm_h128_kernel<0><<<(int) n_blocks, threads, 0, ctx.stream()>>>(
            (const float *) ci->data, (const float *) ck->data, (float *) dst->data,
            ci_nb1_f, ci_nb2_f, ck_nb1_f, d_conv, num_k_heads, num_v_heads, n_seq_tokens, n_seqs, eps);
    }
}

// ============================================================================
// 3. Fused GDN RMSNorm + Sigmoid Gate ("nova_gdn_rms_norm_gated")
// ============================================================================
static __global__ void nova_gdn_rms_norm_gated_h128_kernel(
        const char  * __restrict__ x_ptr,
        const float * __restrict__ w_ptr,
        const char  * __restrict__ z_ptr,
        float       * __restrict__ dst,
        int64_t x_nb1, int64_t x_nb2, int64_t x_nb3,
        int64_t z_nb1, int64_t z_nb2, int64_t z_nb3,
        int32_t num_v_heads,
        int32_t n_seq_tokens,
        float   eps) {
    const int lane = threadIdx.x; // 0..31
    const int64_t row_idx = (int64_t) blockIdx.x;
    const int64_t h       = row_idx % num_v_heads;
    const int64_t tok     = row_idx / num_v_heads;
    const int64_t t       = tok % n_seq_tokens;
    const int64_t s       = tok / n_seq_tokens;

    const float * x_row = reinterpret_cast<const float *>(x_ptr + h * x_nb1 + t * x_nb2 + s * x_nb3);
    const float * z_row = reinterpret_cast<const float *>(z_ptr + h * z_nb1 + t * z_nb2 + s * z_nb3);

    float4 xv, wv, zv;
    const float * xp = x_row + lane * 4;
    const float * wp = w_ptr + lane * 4;
    const float * zp = z_row + lane * 4;
    xv = make_float4(xp[0], xp[1], xp[2], xp[3]);
    wv = make_float4(wp[0], wp[1], wp[2], wp[3]);
    zv = make_float4(zp[0], zp[1], zp[2], zp[3]);

    float tmp = xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
    tmp = warp_reduce_sum<32>(tmp);
    const float scale = rsqrtf(tmp / 128.0f + eps);

    float4 r = make_float4(scale * xv.x, scale * xv.y, scale * xv.z, scale * xv.w);
    r.x = (r.x * wv.x) * (1.0f / (1.0f + expf(-zv.x)));
    r.y = (r.y * wv.y) * (1.0f / (1.0f + expf(-zv.y)));
    r.z = (r.z * wv.z) * (1.0f / (1.0f + expf(-zv.z)));
    r.w = (r.w * wv.w) * (1.0f / (1.0f + expf(-zv.w)));

    reinterpret_cast<float4 *>(dst + row_idx * 128)[lane] = r;
}

static bool rms_norm_gated_supported(const ggml_tensor * op) {
    if (!op || !op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    return op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 &&
           op->src[1]->type == GGML_TYPE_F32 &&
           op->src[2]->type == GGML_TYPE_F32 &&
           op->src[0]->nb[0] == sizeof(float) &&
           op->src[2]->nb[0] == sizeof(float) &&
           ggml_is_contiguous(op->src[1]) &&
           ggml_is_contiguous(op) &&
           op->ne[0] == 128;
}

static void rms_norm_gated_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const ggml_tensor * z = dst->src[2];

    const float   eps          = ggml_get_op_params_f32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t num_v_heads  = (int32_t) dst->ne[1];
    const int32_t n_seq_tokens = (int32_t) dst->ne[2];
    const int64_t n_blocks     = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const int threads          = 32;

    nova_gdn_rms_norm_gated_h128_kernel<<<(int) n_blocks, threads, 0, ctx.stream()>>>(
        (const char *) x->data,
        (const float *) w->data,
        (const char *) z->data,
        (float *) dst->data,
        (int64_t) x->nb[1], (int64_t) x->nb[2], (int64_t) x->nb[3],
        (int64_t) z->nb[1], (int64_t) z->nb[2], (int64_t) z->nb[3],
        num_v_heads,
        n_seq_tokens,
        eps);
}

} // namespace nova_omega_gdn
