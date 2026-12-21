#pragma once

#include "common.cuh"
#include "unary.cuh"
#include "ggml.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

// Opt-in 0-ULP F32 elementwise fusions for Qwen4-35B-A3B (controlled by CHONK_NOVA_FUSE_QWEN4_ELEM / CHONK_NOVA_ALL):
//   1. "chonk_shexp_gate_add"      : moe_out + ffn_shexp * sigmoid(shared_gate)          (-80 launches / 40 layers)
//   2. "chonk_hc_scale_silu"       : scale(lo_inject, 1/hc) + contiguous silu(lo)/inject (-80 launches / 80 mixes)
//   3. "chonk_ple_conv1d_silu_add" : 4-tap dilated PLE conv1d + silu + dual residual add (-7 launches / PLE layer)

namespace chonk_qwen4_elem {

// ============================================================================
// 1. chonk_shexp_gate_add: dst[t, c] = moe_out[t, c] + shexp[t, c] * sigmoid(gate[t])
// ============================================================================
static __global__ void shexp_gate_add_kernel(
        const float * __restrict__ moe_out,
        const float * __restrict__ shexp,
        const float * __restrict__ gate,
        float       * __restrict__ dst,
        int64_t n_embd,
        int64_t n_tokens) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n_embd * n_tokens;
    if (idx >= total) {
        return;
    }
    const int64_t t = idx / n_embd;
    const float g = 1.0f / (1.0f + expf(-gate[t]));
    dst[idx] = __fadd_rn(moe_out[idx], __fmul_rn(shexp[idx], g));
}

static bool shexp_gate_add_supported(const ggml_tensor * op) {
    return op->src[0] && op->src[1] && op->src[2] &&
           op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 &&
           op->src[1]->type == GGML_TYPE_F32 &&
           op->src[2]->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op->src[0]) &&
           ggml_is_contiguous(op->src[1]) &&
           ggml_is_contiguous(op->src[2]) &&
           ggml_is_contiguous(op) &&
           ggml_are_same_shape(op->src[0], op->src[1]) &&
           ggml_are_same_shape(op->src[0], op) &&
           op->src[2]->ne[0] == 1 &&
           ggml_nelements(op->src[2]) == op->ne[1] * op->ne[2] * op->ne[3];
}

static void shexp_gate_add_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * moe_out = dst->src[0];
    const ggml_tensor * shexp   = dst->src[1];
    const ggml_tensor * gate    = dst->src[2];
    const int64_t n_embd   = dst->ne[0];
    const int64_t n_tokens = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const int64_t total    = n_embd * n_tokens;
    const int threads = 256;
    const int blocks  = (int) ((total + threads - 1) / threads);
    shexp_gate_add_kernel<<<blocks, threads, 0, ctx.stream()>>>(
        (const float *) moe_out->data,
        (const float *) shexp->data,
        (const float *) gate->data,
        (float *) dst->data,
        n_embd, n_tokens);
}

// ============================================================================
// 2. chonk_hc_scale_silu:
//    src[0]: [n_lo + hc, nt] contiguous F32
//    dst:    packed flat [n_lo + hc, nt] where:
//              dst[0 .. n_lo*nt - 1]        = contiguous silu(src[t, 0..n_lo-1] * scale)
//              dst[n_lo*nt .. (n_lo+hc)*nt] = contiguous src[t, n_lo..n_lo+hc-1] * scale
// ============================================================================
static __global__ void hc_scale_silu_kernel(
        const float * __restrict__ src,
        float       * __restrict__ dst,
        int64_t n_lo,
        int64_t hc,
        int64_t nt,
        float   scale) {
    const int64_t n_tot = n_lo + hc;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n_tot * nt;
    if (idx >= total) {
        return;
    }
    const int64_t c = idx % n_tot;
    const int64_t t = idx / n_tot;
    const float   v = __fmul_rn(src[idx], scale);
    if (c < n_lo) {
        dst[t * n_lo + c] = ggml_cuda_op_silu_single(v);
    } else {
        dst[nt * n_lo + t * hc + (c - n_lo)] = v;
    }
}

static bool hc_scale_silu_supported(const ggml_tensor * op) {
    return op->src[0] &&
           op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op->src[0]) &&
           ggml_is_contiguous(op) &&
           ggml_are_same_shape(op->src[0], op);
}

static void hc_scale_silu_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    const int64_t n_lo  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t sbits = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    float scale = 0.0f;
    std::memcpy(&scale, &sbits, sizeof(scale));

    const int64_t n_tot = src->ne[0];
    const int64_t hc    = n_tot - n_lo;
    const int64_t nt    = src->ne[1] * src->ne[2] * src->ne[3];
    const int64_t total = n_tot * nt;
    const int threads = 256;
    const int blocks  = (int) ((total + threads - 1) / threads);
    hc_scale_silu_kernel<<<blocks, threads, 0, ctx.stream()>>>(
        (const float *) src->data, (float *) dst->data, n_lo, hc, nt, scale);
}

// ============================================================================
// 3. chonk_ple_conv1d_silu_add: 4-tap dilated PLE conv1d + SiLU + dual residual add
// ============================================================================
static __device__ __forceinline__ float ple_load_w(const float * p, int idx) {
    return p[idx];
}
static __device__ __forceinline__ float ple_load_w(const half * p, int idx) {
    return __half2float(p[idx]);
}
static __device__ __forceinline__ float ple_load_w(const nv_bfloat16 * p, int idx) {
    return __bfloat162float(p[idx]);
}

template <typename WT>
static __global__ void ple_conv1d_silu_add_kernel(
        const float * __restrict__ padded,
        const WT    * __restrict__ weight,
        const float * __restrict__ gated,
        const float * __restrict__ hidden,
        float       * __restrict__ dst,
        int64_t hc_dim,
        int64_t n_seq_tokens,
        int64_t n_seqs,
        int64_t p_s1,
        int64_t p_s2,
        int     kern,
        int     dil) {
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = hc_dim * n_seq_tokens * n_seqs;
    if (idx >= total) {
        return;
    }

    const int64_t c   = idx % hc_dim;
    const int64_t tok = idx / hc_dim;
    const int64_t t   = tok % n_seq_tokens;
    const int64_t s   = tok / n_seq_tokens;

    const float * p_row = padded + s * p_s2 + c * p_s1 + t;
    const WT    * w_row = weight + c * kern;

    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
        acc += p_row[k * dil] * ple_load_w(w_row, k);
    }
    const float silu = ggml_cuda_op_silu_single(acc);
    dst[idx] = __fadd_rn(hidden[idx], __fadd_rn(gated[idx], silu));
}

static bool ple_conv1d_silu_add_supported(const ggml_tensor * op) {
    return op->src[0] && op->src[1] && op->src[2] && op->src[3] &&
           op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 &&
           (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_BF16) &&
           op->src[2]->type == GGML_TYPE_F32 &&
           op->src[3]->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op->src[1]) &&
           ggml_is_contiguous(op->src[2]) &&
           ggml_is_contiguous(op->src[3]) &&
           ggml_is_contiguous(op);
}

static void ple_conv1d_silu_add_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * padded = dst->src[0];
    const ggml_tensor * weight = dst->src[1];
    const ggml_tensor * gated  = dst->src[2];
    const ggml_tensor * hidden = dst->src[3];

    const int     kern         = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     dil          = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_seq_tokens = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 2);
    const int64_t n_seqs       = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 3);
    const int64_t hc_dim       = padded->ne[1];
    const int64_t p_s1         = (int64_t) (padded->nb[1] / sizeof(float));
    const int64_t p_s2         = (int64_t) (padded->nb[2] / sizeof(float));

    const int64_t total   = hc_dim * n_seq_tokens * n_seqs;
    const int     threads = 256;
    const int     blocks  = (int) ((total + threads - 1) / threads);

    if (weight->type == GGML_TYPE_F16) {
        ple_conv1d_silu_add_kernel<half><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) padded->data, (const half *) weight->data,
            (const float *) gated->data, (const float *) hidden->data,
            (float *) dst->data, hc_dim, n_seq_tokens, n_seqs, p_s1, p_s2, kern, dil);
    } else if (weight->type == GGML_TYPE_BF16) {
        ple_conv1d_silu_add_kernel<nv_bfloat16><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) padded->data, (const nv_bfloat16 *) weight->data,
            (const float *) gated->data, (const float *) hidden->data,
            (float *) dst->data, hc_dim, n_seq_tokens, n_seqs, p_s1, p_s2, kern, dil);
    } else {
        ple_conv1d_silu_add_kernel<float><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) padded->data, (const float *) weight->data,
            (const float *) gated->data, (const float *) hidden->data,
            (float *) dst->data, hc_dim, n_seq_tokens, n_seqs, p_s1, p_s2, kern, dil);
    }
}

} // namespace chonk_qwen4_elem
