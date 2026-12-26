#include "hy4-ops.cuh"
#include "../common-launch.cuh"
#include "../common-reduce.cuh"
#include "../convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// NVIDIA warp-32 capture-safe fused CUDA kernels and subgraph matchers for Hy4.1-flash (hy_v4_flash).
// Targets sm_86 (Ampere), sm_89 (Ada), and sm_120a (Blackwell):
//   - Zero dynamic device allocations (no ggml_cuda_pool_alloc / cudaMalloc)
//   - Zero host synchronizations
//   - Zero Valinor inline Q8_1 quantization (preserves exact quantize.cu parity)
//   - Preserves unfused rounding and reduction order across all P0 + P1 fusions:
//       P0: HC activation (1 or 2 SCALEs), Main Q/K interleaved IMROPE, Indexer partial IMROPE
//       P1: Standalone HC post + DSV4_HC_POST (1 or 2 SCALEs), Pool + RMSNorm, Engram PLE pre/post

namespace {

static constexpr int HY4_KPOOL_MAX = 8; // matches CUDA_SOFT_MAX_SHORT_NCOLS & CUDA_REDUCE_ROWS_SHORT_NCOLS

static inline bool hy4_is_aligned_16(const ggml_tensor * t) {
    return t != nullptr && t->data != nullptr && (((uintptr_t) t->data) & 15u) == 0u;
}

// CTA-safe logical block reduction matching common-reduce.cuh::block_reduce<SUM, LOGICAL_BS>
// bit-for-bit even when the enclosing CTA has blockDim.x > LOGICAL_BS.
template <int LOGICAL_BS>
static __device__ __forceinline__ float hy4_block_reduce_sum(float val, float * s_vals) {
    static_assert(LOGICAL_BS >= 32 && LOGICAL_BS <= 1024 && (LOGICAL_BS % 32) == 0, "invalid LOGICAL_BS");
    val = warp_reduce_sum<32>(val);
    if constexpr (LOGICAL_BS > 32) {
        constexpr int NWARPS = LOGICAL_BS / 32;
        const int warp_id = threadIdx.x >> 5;
        const int lane_id = threadIdx.x & 31;
        if (lane_id == 0 && warp_id < NWARPS) {
            s_vals[warp_id] = val;
        }
        __syncthreads();
        float w = (lane_id < NWARPS) ? s_vals[lane_id] : 0.0f;
        w = warp_reduce_sum<32>(w);
        __syncthreads();
        return w;
    } else {
        return val;
    }
}

struct hy4_rope_corr_dims {
    float v[2];
};

struct hy4_mrope_sections {
    int v[4];
};

static inline int hy4_next_compute_node(const ggml_cgraph * cgraph, int k) {
    ++k;
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        ++k;
    }
    return k < cgraph->n_nodes ? k : -1;
}

static inline size_t hy4_tensor_span_bytes(const ggml_tensor * t) {
    size_t n = ggml_nbytes(t);
    if (t->buffer != nullptr && t->buffer->buft != nullptr) {
        const size_t alloc_n = ggml_backend_buft_get_alloc_size(t->buffer->buft, t);
        if (alloc_n > n) {
            n = alloc_n;
        }
    }
    return n;
}

static inline bool hy4_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + hy4_tensor_span_bytes(a);
    const char * b1 = b0 + hy4_tensor_span_bytes(b);
    return a0 < b1 && b0 < a1;
}

static inline ggml_tensor * hy4_root_tensor(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return const_cast<ggml_tensor *>(t);
}

static inline void hy4_add_dep(ggml_backend_graph_optimize_params * params, const ggml_tensor * dep, ggml_tensor * until) {
    if (params == nullptr || params->add_alloc_dep == nullptr || dep == nullptr || until == nullptr) {
        return;
    }
    ggml_tensor * root = hy4_root_tensor(dep);
    if (root != nullptr && root != until) {
        params->add_alloc_dep(params->user_data, root, until);
    }
}

// -------------------------------------------------------------------------------------------------
// Exact RoPE YaRN & M-RoPE / IMRoPE position helpers (matched verbatim to ggml-cuda/rope.cu)
// -------------------------------------------------------------------------------------------------

static __device__ __forceinline__ float hy4_rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / fmaxf(0.001f, high - low);
    return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

static __device__ __forceinline__ void hy4_rope_yarn_fwd(
        const float theta_extrap,
        const float freq_scale,
        const hy4_rope_corr_dims corr_dims,
        const int i0,
        const float ext_factor,
        float mscale,
        float & cos_theta,
        float & sin_theta) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float ramp_mix = hy4_rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
}

static __device__ __forceinline__ int hy4_rope_mrope_pos_idx(
        const int p,
        const int channel,
        const int nchannels,
        const hy4_mrope_sections sections,
        const bool is_imrope) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = p % sect_dims;

    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
            return channel + nchannels * 1;
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
            return channel + nchannels * 2;
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
            return channel;
        } else {
            return channel + nchannels * 3;
        }
    } else {
        if (sector < sections.v[0]) {
            return channel;
        } else if (sector < sec_w) {
            return channel + nchannels * 1;
        } else if (sector < sec_w + sections.v[2]) {
            return channel + nchannels * 2;
        } else {
            return channel + nchannels * 3;
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Kernel 1 (P0): Fused HC mix activation supporting BOTH 1-SCALE and 2-SCALE chains
//   MUL(x, scale_in) -> ADD(., base) -> SIGMOID -> SCALE1(s1, b1) [-> SCALE2(s2, b2)]
// -------------------------------------------------------------------------------------------------

template <bool HAS_SC2>
static __global__ void __launch_bounds__(256) hy4_hc_act_f32_kernel(
        const float * __restrict__ x,
        const float * __restrict__ scale_t,
        const float * __restrict__ base_t,
        float * __restrict__ dst,
        const int hc,
        const int64_t nt,
        const int64_t sx1,
        const int64_t sd1,
        const float s1,
        const float b1,
        const float s2,
        const float b2) {
    ggml_cuda_pdl_lc();
    const int64_t total = (int64_t) hc * nt;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (idx >= total) {
        return;
    }
    const int64_t it = idx / hc;
    const int ih     = (int) (idx - it * hc);
    // Match baseline dsv4-hc.cu::dsv4_hc_weights_f32 + scale.cu::scale_f32 FP32 arithmetic
    const float v    = __ldg(&x[it * sx1 + ih]) * __ldg(&scale_t[0]) + __ldg(&base_t[ih]);
    float p          = s1 / (1.0f + expf(-v)) + b1;
    if constexpr (HAS_SC2) {
        p = s2 * p + b2;
    }
    dst[it * sd1 + ih] = p;
}

static void launch_hy4_hc_act(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * scale_t,
        const ggml_tensor * base_t,
        ggml_tensor * dst,
        float s1,
        float b1,
        bool has_sc2,
        float s2,
        float b2) {
    const int hc        = (int) dst->ne[0];
    const int64_t nt    = dst->ne[1];
    const int64_t sx1   = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t sd1   = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t total = (int64_t) hc * nt;

    const int block_size = total <= 32 ? 32 : (total <= 128 ? 128 : 256);
    const dim3 block_dims((unsigned) block_size, 1, 1);
    const dim3 grid_dims((unsigned) ((total + block_size - 1) / block_size), 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());

    if (has_sc2) {
        ggml_cuda_kernel_launch(hy4_hc_act_f32_kernel<true>, lp,
                (const float *) x->data, (const float *) scale_t->data, (const float *) base_t->data,
                (float *) dst->data, hc, nt, sx1, sd1, s1, b1, s2, b2);
    } else {
        ggml_cuda_kernel_launch(hy4_hc_act_f32_kernel<false>, lp,
                (const float *) x->data, (const float *) scale_t->data, (const float *) base_t->data,
                (float *) dst->data, hc, nt, sx1, sd1, s1, b1, 1.0f, 0.0f);
    }
}

// -------------------------------------------------------------------------------------------------
// Kernel 2 (P1): Standalone HC post activation (1 or 2 SCALEs) + DSV4_HC_POST (hc == 4)
//   MUL -> ADD -> SIGMOID -> SCALE1 [-> SCALE2] -> DSV4_HC_POST(cur, residual, post, nullptr)
// -------------------------------------------------------------------------------------------------

template <bool HAS_SC2, bool VEC4>
static __global__ void __launch_bounds__(256) hy4_ihc_post_fused_f32_kernel(
        const float * __restrict__ cur,
        const float * __restrict__ residual,
        const float * __restrict__ prev_mixes,
        const float * __restrict__ prev_scale,
        const float * __restrict__ prev_base,
        float * __restrict__ dst,
        const int n_embd,
        const int nt,
        const int64_t spm1,
        const float s1,
        const float b1,
        const float s2,
        const float b2) {
    ggml_cuda_pdl_lc();
    __shared__ float s_p[4];
    ggml_cuda_pdl_sync();

    for (int it = blockIdx.y; it < nt; it += gridDim.y) {
        if (threadIdx.x < 4) {
            const int h   = threadIdx.x;
            // Match baseline dsv4-hc.cu::dsv4_hc_weights_f32 + scale.cu::scale_f32 FP32 arithmetic
            const float v = __ldg(&prev_mixes[(int64_t) it * spm1 + h]) * __ldg(&prev_scale[0]) +
                            __ldg(&prev_base[h]);
            float p = s1 / (1.0f + expf(-v)) + b1;
            if constexpr (HAS_SC2) {
                p = s2 * p + b2;
            }
            s_p[h] = p;
        }
        __syncthreads();

        if constexpr (VEC4) {
            const int n4 = n_embd >> 2;
            const int c4 = blockIdx.x * 256 + threadIdx.x;
            if (c4 < n4) {
                const float4 xv = __ldg(reinterpret_cast<const float4 *>(cur + (int64_t) it * n_embd) + c4);
                const int64_t base4 = (int64_t) it * 4 * n4 + c4;
                const float4 * res4 = reinterpret_cast<const float4 *>(residual);
                float4       * dst4 = reinterpret_cast<float4 *>(dst);
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float ph  = s_p[h];
                    const float4 rv = res4[base4 + (int64_t) h * n4];
                    float4 ov;
                    ov.x = xv.x * ph + rv.x;
                    ov.y = xv.y * ph + rv.y;
                    ov.z = xv.z * ph + rv.z;
                    ov.w = xv.w * ph + rv.w;
                    dst4[base4 + (int64_t) h * n4] = ov;
                }
            }
        } else {
            const int c = blockIdx.x * 256 + threadIdx.x;
            if (c < n_embd) {
                const float xv        = __ldg(&cur[(int64_t) it * n_embd + c]);
                const int64_t base_off = (int64_t) it * 4 * n_embd + c;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float rv = residual[base_off + (int64_t) h * n_embd];
                    dst[base_off + (int64_t) h * n_embd] = xv * s_p[h] + rv;
                }
            }
        }
        __syncthreads();
    }
}

static void launch_hy4_ihc_post_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * cur,
        const ggml_tensor * residual,
        const ggml_tensor * prev_mixes,
        const ggml_tensor * prev_scale,
        const ggml_tensor * prev_base,
        ggml_tensor * dst,
        float s1,
        float b1,
        bool has_sc2,
        float s2,
        float b2) {
    const int n_embd   = (int) cur->ne[0];
    const int nt       = (int) cur->ne[1];
    const int64_t spm1 = (int64_t) (prev_mixes->nb[1] / sizeof(float));

    const bool vec4_ok = (n_embd % 4) == 0 &&
                         (((uintptr_t) cur->data) & 15) == 0 &&
                         (((uintptr_t) residual->data) & 15) == 0 &&
                         (((uintptr_t) dst->data) & 15) == 0;

    const unsigned grid_y = (unsigned) std::min<int>(nt, 65535);
    const dim3 block_dims(256, 1, 1);

    if (vec4_ok) {
        const int n4 = n_embd >> 2;
        const dim3 grid_dims((unsigned) ((n4 + 255) / 256), grid_y, 1);
        const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());
        if (has_sc2) {
            ggml_cuda_kernel_launch((hy4_ihc_post_fused_f32_kernel<true, true>), lp,
                    (const float *) cur->data, (const float *) residual->data,
                    (const float *) prev_mixes->data, (const float *) prev_scale->data, (const float *) prev_base->data,
                    (float *) dst->data, n_embd, nt, spm1, s1, b1, s2, b2);
        } else {
            ggml_cuda_kernel_launch((hy4_ihc_post_fused_f32_kernel<false, true>), lp,
                    (const float *) cur->data, (const float *) residual->data,
                    (const float *) prev_mixes->data, (const float *) prev_scale->data, (const float *) prev_base->data,
                    (float *) dst->data, n_embd, nt, spm1, s1, b1, 1.0f, 0.0f);
        }
    } else {
        const dim3 grid_dims((unsigned) ((n_embd + 255) / 256), grid_y, 1);
        const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());
        if (has_sc2) {
            ggml_cuda_kernel_launch((hy4_ihc_post_fused_f32_kernel<true, false>), lp,
                    (const float *) cur->data, (const float *) residual->data,
                    (const float *) prev_mixes->data, (const float *) prev_scale->data, (const float *) prev_base->data,
                    (float *) dst->data, n_embd, nt, spm1, s1, b1, s2, b2);
        } else {
            ggml_cuda_kernel_launch((hy4_ihc_post_fused_f32_kernel<false, false>), lp,
                    (const float *) cur->data, (const float *) residual->data,
                    (const float *) prev_mixes->data, (const float *) prev_scale->data, (const float *) prev_base->data,
                    (float *) dst->data, n_embd, nt, spm1, s1, b1, 1.0f, 0.0f);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Kernel 3 & 4 (P0): Fused interleaved-to-NeoX reorder + IMROPE / MROPE / NEOX RoPE
//   HAS_NOPE == false: Main Q/K interleaved reorder + RoPE (3 compute ops -> 1 launch)
//   HAS_NOPE == true:  Indexer partial NoPE passthrough + interleaved IMROPE + concat (5 -> 1)
// -------------------------------------------------------------------------------------------------

template <int MODE_KIND, bool HAS_NOPE, bool ALIGNED_F2>
static __global__ void __launch_bounds__(256) hy4_interleaved_imrope_f32_kernel(
        const float * __restrict__ x,
        const int32_t * __restrict__ pos,
        float * __restrict__ dst,
        const int n_nope,
        const int D,
        const int H,
        const int T,
        const int64_t sx1,
        const int64_t sx2,
        const int64_t sd1,
        const int64_t sd2,
        const float freq_scale,
        const float ext_factor,
        const float attn_factor,
        const hy4_rope_corr_dims corr_dims,
        const float theta_scale,
        const hy4_mrope_sections sections) {
    ggml_cuda_pdl_lc();
    const int lane       = threadIdx.x; // 0..31 (warp-32)
    const int wave       = threadIdx.y; // 0..7
    const int64_t total  = (int64_t) H * (int64_t) T;
    const int D_half     = D >> 1;

    ggml_cuda_pdl_sync();

    for (int64_t row = (int64_t) blockIdx.x * 8 + wave; row < total; row += (int64_t) gridDim.x * 8) {
        const int i2 = (int) (row / H);
        const int i1 = (int) (row - (int64_t) i2 * H);

        const float * x_row = x   + (int64_t) i1 * sx1 + (int64_t) i2 * sx2;
        float       * d_row = dst + (int64_t) i1 * sd1 + (int64_t) i2 * sd2;

        if constexpr (HAS_NOPE) {
            for (int c = lane; c < n_nope; c += 32) {
                d_row[c] = __ldg(&x_row[c]);
            }
        }

        const float * x_rot = HAS_NOPE ? (x_row + n_nope) : x_row;
        float       * d_rot = HAS_NOPE ? (d_row + n_nope) : d_row;

        for (int p = lane; p < D_half; p += 32) {
            float x0, x1;
            if constexpr (ALIGNED_F2) {
                const float2 pair = __ldg(reinterpret_cast<const float2 *>(x_rot) + p);
                x0 = pair.x;
                x1 = pair.y;
            } else {
                x0 = __ldg(&x_rot[2 * p + 0]);
                x1 = __ldg(&x_rot[2 * p + 1]);
            }

            const float freq = powf(theta_scale, (float) p);
            float theta_base;
            if constexpr (MODE_KIND == 2) {
                theta_base = (float) __ldg(&pos[hy4_rope_mrope_pos_idx(p, i2, T, sections, true)]) * freq;
            } else if constexpr (MODE_KIND == 1) {
                theta_base = (float) __ldg(&pos[hy4_rope_mrope_pos_idx(p, i2, T, sections, false)]) * freq;
            } else {
                theta_base = (float) __ldg(&pos[i2]) * freq;
            }

            float cos_theta, sin_theta;
            hy4_rope_yarn_fwd(theta_base, freq_scale, corr_dims, 2 * p, ext_factor, attn_factor, cos_theta, sin_theta);

            d_rot[p]          = x0 * cos_theta - x1 * sin_theta;
            d_rot[p + D_half] = x0 * sin_theta + x1 * cos_theta;
        }
    }
}

template <int MODE_KIND, bool HAS_NOPE>
static void dispatch_hy4_imrope_align(
        const ggml_cuda_kernel_launch_params & lp,
        bool aligned_f2,
        const float * x,
        const int32_t * pos,
        float * dst,
        int n_nope,
        int D,
        int H,
        int T,
        int64_t sx1,
        int64_t sx2,
        int64_t sd1,
        int64_t sd2,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        hy4_rope_corr_dims corr_dims,
        float theta_scale,
        hy4_mrope_sections sections) {
    if (aligned_f2) {
        ggml_cuda_kernel_launch((hy4_interleaved_imrope_f32_kernel<MODE_KIND, HAS_NOPE, true>), lp,
                x, pos, dst, n_nope, D, H, T, sx1, sx2, sd1, sd2,
                freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
    } else {
        ggml_cuda_kernel_launch((hy4_interleaved_imrope_f32_kernel<MODE_KIND, HAS_NOPE, false>), lp,
                x, pos, dst, n_nope, D, H, T, sx1, sx2, sd1, sd2,
                freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
    }
}

static void launch_hy4_interleaved_imrope(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * pos,
        const ggml_tensor * rope_node,
        ggml_tensor * dst,
        int n_nope) {
    const int D       = (int) rope_node->ne[0];
    const int H       = (int) dst->ne[1];
    const int T       = (int) dst->ne[2];
    const int64_t sx1 = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t sx2 = (int64_t) (x->nb[2] / sizeof(float));
    const int64_t sd1 = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t sd2 = (int64_t) (dst->nb[2] / sizeof(float));

    const int n_dims     = ((const int32_t *) rope_node->op_params)[1];
    const int mode       = ((const int32_t *) rope_node->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope_node->op_params)[4];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    hy4_mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope_node->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope_node->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope_node->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope_node->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope_node->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope_node->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope_node->op_params + 11, sizeof(int) * 4);

    hy4_rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope_node), corr_dims.v);
    const float theta_scale = powf(freq_base, -2.0f / (float) n_dims);

    const bool aligned_f2 = (((uintptr_t) x->data) & 7) == 0 &&
                            ((n_nope & 1) == 0) &&
                            ((sx1 & 1) == 0) &&
                            ((sx2 & 1) == 0);

    const int64_t total_rows = (int64_t) H * (int64_t) T;
    const unsigned grid_x    = (unsigned) std::min<int64_t>((total_rows + 7) / 8, 65535);
    const dim3 block_dims(32, 8, 1);
    const dim3 grid_dims(grid_x, 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());

    const float   * x_d   = (const float *) x->data;
    const int32_t * pos_d = (const int32_t *) pos->data;
    float         * dst_d = (float *) dst->data;

    if (n_nope > 0) {
        if (mode == GGML_ROPE_TYPE_IMROPE) {
            dispatch_hy4_imrope_align<2, true>(lp, aligned_f2, x_d, pos_d, dst_d,
                    n_nope, D, H, T, sx1, sx2, sd1, sd2, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        } else if (mode & GGML_ROPE_TYPE_MROPE) {
            dispatch_hy4_imrope_align<1, true>(lp, aligned_f2, x_d, pos_d, dst_d,
                    n_nope, D, H, T, sx1, sx2, sd1, sd2, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        } else {
            dispatch_hy4_imrope_align<0, true>(lp, aligned_f2, x_d, pos_d, dst_d,
                    n_nope, D, H, T, sx1, sx2, sd1, sd2, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        }
    } else {
        if (mode == GGML_ROPE_TYPE_IMROPE) {
            dispatch_hy4_imrope_align<2, false>(lp, aligned_f2, x_d, pos_d, dst_d,
                    0, D, H, T, sx1, sx2, sd1, sd2, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        } else if (mode & GGML_ROPE_TYPE_MROPE) {
            dispatch_hy4_imrope_align<1, false>(lp, aligned_f2, x_d, pos_d, dst_d,
                    0, D, H, T, sx1, sx2, sd1, sd2, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        } else {
            dispatch_hy4_imrope_align<0, false>(lp, aligned_f2, x_d, pos_d, dst_d,
                    0, D, H, T, sx1, sx2, sd1, sd2, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Kernel 5 (P1): Fused pooled lightning-indexer key aggregation + RMSNorm (9 compute ops -> 1)
//   Specializes KPOOL_C in {2, 4, 8} for zero register spills, plus zero-array fallback (KPOOL_C=0)
//   for any kpool in 1..16. Preserves unfused materialized softmax -> mul -> sum_rows -> RMSNorm.
// -------------------------------------------------------------------------------------------------

template <ggml_type k_type>
static __device__ __forceinline__ float hy4_load_klid(const char * row_ptr, int col);

template <>
__device__ __forceinline__ float hy4_load_klid<GGML_TYPE_Q8_0>(const char * row_ptr, int col) {
    const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(row_ptr);
    const int ib = col >> 5;
    const int iq = col & 31;
    return __half2float(__ldg(&blk[ib].d)) * float(__ldg(&blk[ib].qs[iq]));
}

template <>
__device__ __forceinline__ float hy4_load_klid<GGML_TYPE_F16>(const char * row_ptr, int col) {
    return __half2float(__ldg(reinterpret_cast<const half *>(row_ptr) + col));
}

template <>
__device__ __forceinline__ float hy4_load_klid<GGML_TYPE_F32>(const char * row_ptr, int col) {
    return __ldg(reinterpret_cast<const float *>(row_ptr) + col);
}

template <ggml_type k_type, int KPOOL_C, int BS_NORM>
static __global__ void __launch_bounds__(256) hy4_kpool_rms_norm_f32_kernel(
        const char * __restrict__ k_lid,
        const int32_t * __restrict__ pool_idxs,
        const float * __restrict__ ape,
        const float * __restrict__ comp_norm,
        float * __restrict__ dst,
        const int64_t k_nb1,
        const int64_t n_kv,
        const int D,
        const int kpool,
        const int64_t n_pool,
        const float eps) {
    ggml_cuda_pdl_lc();
    const int d  = threadIdx.x; // blockDim.x == D, D % 32 == 0, D <= 256
    const int n4 = D >> 2;

    __shared__ int32_t s_idx[HY4_KPOOL_MAX];
    __shared__ float   s_t4[64]; // max D/4 = 64
    __shared__ float   s_ss[32];
    __shared__ float   s_inv_rms;

    ggml_cuda_pdl_sync();

    const float cn_w = __ldg(&comp_norm[d]);

    for (int64_t p = blockIdx.x; p < n_pool; p += gridDim.x) {
        if (d < kpool) {
            s_idx[d] = __ldg(&pool_idxs[p * kpool + d]);
        }
        __syncthreads();

        float pooled = 0.0f;

        if constexpr (KPOOL_C > 0) {
            float v_val[KPOOL_C];
            float g_val[KPOOL_C];
            float g_max = -INFINITY;
#pragma unroll
            for (int j = 0; j < KPOOL_C; ++j) {
                const int32_t row = s_idx[j];
                const float ape_v = __ldg(&ape[j * D + d]);
                if (row >= 0 && row < n_kv) {
                    const char * row_ptr = k_lid + (size_t) row * (size_t) k_nb1;
                    v_val[j] = hy4_load_klid<k_type>(row_ptr, d);
                    g_val[j] = __fadd_rn(hy4_load_klid<k_type>(row_ptr, D + d), ape_v);
                } else {
                    v_val[j] = 0.0f;
                    g_val[j] = ape_v;
                }
                g_max = fmaxf(g_max, g_val[j]);
            }

            float denom = 0.0f;
#pragma unroll
            for (int j = 0; j < KPOOL_C; ++j) {
                const float w = expf(g_val[j] - g_max);
                g_val[j] = w;
                denom = __fadd_rn(denom, w);
            }

            // Match baseline softmax.cu::soft_max_f32_short -> mul -> reduce_rows_f32_short
            const float inv_sum = 1.0f / denom;
#pragma unroll
            for (int j = 0; j < KPOOL_C; ++j) {
                const float prob = __fmul_rn(g_val[j], inv_sum);
                const float prod = __fmul_rn(prob, v_val[j]);
                pooled = __fadd_rn(pooled, prod);
            }
        } else {
            // Spill-free multi-pass fallback for any kpool in 1..8 (e.g. 1, 3, 5, 6, 7).
            float g_max = -INFINITY;
            for (int j = 0; j < kpool; ++j) {
                const int32_t row = s_idx[j];
                const float ape_v = __ldg(&ape[j * D + d]);
                float gv = ape_v;
                if (row >= 0 && row < n_kv) {
                    const char * row_ptr = k_lid + (size_t) row * (size_t) k_nb1;
                    gv = __fadd_rn(hy4_load_klid<k_type>(row_ptr, D + d), ape_v);
                }
                g_max = fmaxf(g_max, gv);
            }
            float denom = 0.0f;
            for (int j = 0; j < kpool; ++j) {
                const int32_t row = s_idx[j];
                const float ape_v = __ldg(&ape[j * D + d]);
                float gv = ape_v;
                if (row >= 0 && row < n_kv) {
                    const char * row_ptr = k_lid + (size_t) row * (size_t) k_nb1;
                    gv = __fadd_rn(hy4_load_klid<k_type>(row_ptr, D + d), ape_v);
                }
                denom = __fadd_rn(denom, expf(gv - g_max));
            }
            const float inv_sum = 1.0f / denom;
            for (int j = 0; j < kpool; ++j) {
                const int32_t row = s_idx[j];
                const float ape_v = __ldg(&ape[j * D + d]);
                float vv = 0.0f;
                float gv = ape_v;
                if (row >= 0 && row < n_kv) {
                    const char * row_ptr = k_lid + (size_t) row * (size_t) k_nb1;
                    vv = hy4_load_klid<k_type>(row_ptr, d);
                    gv = __fadd_rn(hy4_load_klid<k_type>(row_ptr, D + d), ape_v);
                }
                const float prob = __fmul_rn(expf(gv - g_max), inv_sum);
                const float prod = __fmul_rn(prob, vv);
                pooled = __fadd_rn(pooled, prod);
            }
        }

        // Match baseline norm.cu float4-grouped block_reduce<SUM, BS_NORM> tree
        const float p0 = pooled;
        const float p1 = __shfl_down_sync(0xffffffffu, pooled, 1);
        const float p2 = __shfl_down_sync(0xffffffffu, pooled, 2);
        const float p3 = __shfl_down_sync(0xffffffffu, pooled, 3);
        if ((d & 3) == 0) {
            s_t4[d >> 2] = p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3;
        }
        __syncthreads();

        const float t4       = (d < n4) ? s_t4[d] : 0.0f;
        const float total_ss = hy4_block_reduce_sum<BS_NORM>(t4, s_ss);
        if (d == 0) {
            s_inv_rms = rsqrtf(total_ss / (float) D + eps);
        }
        __syncthreads();

        dst[p * D + d] = (s_inv_rms * pooled) * cn_w;
        __syncthreads();
    }
}

template <ggml_type k_type, int BS_NORM>
static void dispatch_hy4_kpool_k(
        const ggml_cuda_kernel_launch_params & lp,
        const char * k_lid,
        const int32_t * pool_idxs,
        const float * ape,
        const float * comp_norm,
        float * dst,
        int64_t k_nb1,
        int64_t n_kv,
        int D,
        int kpool,
        int64_t n_pool,
        float eps) {
    switch (kpool) {
        case 2:
            ggml_cuda_kernel_launch((hy4_kpool_rms_norm_f32_kernel<k_type, 2, BS_NORM>), lp,
                    k_lid, pool_idxs, ape, comp_norm, dst, k_nb1, n_kv, D, kpool, n_pool, eps);
            break;
        case 4:
            ggml_cuda_kernel_launch((hy4_kpool_rms_norm_f32_kernel<k_type, 4, BS_NORM>), lp,
                    k_lid, pool_idxs, ape, comp_norm, dst, k_nb1, n_kv, D, kpool, n_pool, eps);
            break;
        case 8:
            ggml_cuda_kernel_launch((hy4_kpool_rms_norm_f32_kernel<k_type, 8, BS_NORM>), lp,
                    k_lid, pool_idxs, ape, comp_norm, dst, k_nb1, n_kv, D, kpool, n_pool, eps);
            break;
        default:
            ggml_cuda_kernel_launch((hy4_kpool_rms_norm_f32_kernel<k_type, 0, BS_NORM>), lp,
                    k_lid, pool_idxs, ape, comp_norm, dst, k_nb1, n_kv, D, kpool, n_pool, eps);
            break;
    }
}

template <ggml_type k_type>
static void dispatch_hy4_kpool_bs(
        const ggml_cuda_kernel_launch_params & lp,
        const char * k_lid,
        const int32_t * pool_idxs,
        const float * ape,
        const float * comp_norm,
        float * dst,
        int64_t k_nb1,
        int64_t n_kv,
        int D,
        int kpool,
        int64_t n_pool,
        float eps) {
    if (D <= 128) {
        dispatch_hy4_kpool_k<k_type, 32>(lp, k_lid, pool_idxs, ape, comp_norm, dst, k_nb1, n_kv, D, kpool, n_pool, eps);
    } else {
        dispatch_hy4_kpool_k<k_type, 128>(lp, k_lid, pool_idxs, ape, comp_norm, dst, k_nb1, n_kv, D, kpool, n_pool, eps);
    }
}

static void launch_hy4_kpool_rms_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * k_lid,
        const ggml_tensor * pool_idxs,
        const ggml_tensor * ape,
        const ggml_tensor * comp_norm,
        const ggml_tensor * rms_node,
        ggml_tensor * dst,
        int kpool) {
    const int D          = (int) dst->ne[0];
    const int64_t n_pool = dst->ne[1];
    const int64_t n_kv   = k_lid->ne[1];
    const int64_t k_nb1  = (int64_t) k_lid->nb[1];

    float eps = 1e-6f;
    memcpy(&eps, rms_node->op_params, sizeof(float));

    const dim3 block_dims((unsigned) D, 1, 1);
    const dim3 grid_dims((unsigned) std::min<int64_t>(n_pool, 65535), 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());

    switch (k_lid->type) {
        case GGML_TYPE_Q8_0:
            dispatch_hy4_kpool_bs<GGML_TYPE_Q8_0>(lp, (const char *) k_lid->data, (const int32_t *) pool_idxs->data,
                    (const float *) ape->data, (const float *) comp_norm->data, (float *) dst->data,
                    k_nb1, n_kv, D, kpool, n_pool, eps);
            break;
        case GGML_TYPE_F16:
            dispatch_hy4_kpool_bs<GGML_TYPE_F16>(lp, (const char *) k_lid->data, (const int32_t *) pool_idxs->data,
                    (const float *) ape->data, (const float *) comp_norm->data, (float *) dst->data,
                    k_nb1, n_kv, D, kpool, n_pool, eps);
            break;
        case GGML_TYPE_F32:
            dispatch_hy4_kpool_bs<GGML_TYPE_F32>(lp, (const char *) k_lid->data, (const int32_t *) pool_idxs->data,
                    (const float *) ape->data, (const float *) comp_norm->data, (float *) dst->data,
                    k_nb1, n_kv, D, kpool, n_pool, eps);
            break;
        default:
            GGML_ABORT("hy4_kpool_rms_norm: unsupported k_lid type");
    }
}

// -------------------------------------------------------------------------------------------------
// Kernel 6 (P1): Fused Engram PLE pre-projection (3 compute ops -> 1, no inline Q8_1)
//   rms_norm(rows, eps) * lookup_norm * valid
//   Matches baseline norm.cu float4-grouped block_reduce<SUM, BS_NORM> tree.
// -------------------------------------------------------------------------------------------------

template <int BS_NORM>
static __global__ void __launch_bounds__(256) hy4_engram_norm_mask_f32_kernel(
        const float * __restrict__ rows,
        const float * __restrict__ lookup_norm,
        const float * __restrict__ valid,
        float * __restrict__ dst,
        const int D,
        const int H,
        const int nt,
        const float eps) {
    ggml_cuda_pdl_lc();
    const int d  = threadIdx.x; // blockDim.x == D, D % 32 == 0, D <= 256
    const int n4 = D >> 2;
    const int h  = blockIdx.x;

    __shared__ float s_t4[64];
    __shared__ float s_ss[32];
    __shared__ float s_inv_rms;

    ggml_cuda_pdl_sync();

    const float ln_w = __ldg(&lookup_norm[(int64_t) h * D + d]);

    for (int it = blockIdx.y; it < nt; it += gridDim.y) {
        const int64_t row_off = ((int64_t) it * H + h) * D;
        const float xv        = __ldg(&rows[row_off + d]);
        const float vm        = __ldg(&valid[(int64_t) it * H + h]);

        const float x0 = xv;
        const float x1 = __shfl_down_sync(0xffffffffu, xv, 1);
        const float x2 = __shfl_down_sync(0xffffffffu, xv, 2);
        const float x3 = __shfl_down_sync(0xffffffffu, xv, 3);
        if ((d & 3) == 0) {
            s_t4[d >> 2] = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        }
        __syncthreads();

        const float t4     = (d < n4) ? s_t4[d] : 0.0f;
        const float tot_ss = hy4_block_reduce_sum<BS_NORM>(t4, s_ss);
        if (d == 0) {
            s_inv_rms = rsqrtf(tot_ss / (float) D + eps);
        }
        __syncthreads();

        dst[row_off + d] = ((s_inv_rms * xv) * ln_w) * vm;
        __syncthreads();
    }
}

static void launch_hy4_engram_norm_mask(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * rows,
        const ggml_tensor * lookup_norm,
        const ggml_tensor * valid,
        ggml_tensor * dst,
        float eps) {
    const int D  = (int) rows->ne[0];
    const int H  = (int) rows->ne[1];
    const int nt = (int) rows->ne[2];

    const dim3 block_dims((unsigned) D, 1, 1);
    const dim3 grid_dims((unsigned) H, (unsigned) std::min<int>(nt, 65535), 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());

    if (D <= 128) {
        ggml_cuda_kernel_launch(hy4_engram_norm_mask_f32_kernel<32>, lp,
                (const float *) rows->data, (const float *) lookup_norm->data, (const float *) valid->data,
                (float *) dst->data, D, H, nt, eps);
    } else {
        ggml_cuda_kernel_launch(hy4_engram_norm_mask_f32_kernel<128>, lp,
                (const float *) rows->data, (const float *) lookup_norm->data, (const float *) valid->data,
                (float *) dst->data, D, H, nt, eps);
    }
}

// -------------------------------------------------------------------------------------------------
// Kernel 7 (P1): Fused Engram PLE post-projection (25..27 compute ops -> 1, hc == 4)
//   Matches exact baseline norm.cu (float4 block_reduce<SUM, RMS_BS>) AND baseline
//   sumrows.cu / reduce_rows.cuh (DOT_BS in {512, 128, 32}, num_unroll = 8, rounded elementwise
//   products) while staying register-clean (0 B spills) across sm_86, sm_89, sm_120a.
// -------------------------------------------------------------------------------------------------

static __device__ __forceinline__ float hy4_eval_engram_xke(
        const float * __restrict__ xh,
        const float * __restrict__ kh,
        const float * __restrict__ bh,
        const float * __restrict__ eh,
        int c,
        int D,
        float ix,
        float ik) {
    if (c >= D) {
        return 0.0f;
    }
    const float xv  = __ldg(&xh[c]);
    const float kvv = __fadd_rn(__ldg(&kh[c]), __ldg(&bh[c]));
    const float xn  = __fmul_rn(xv, ix);
    const float kn  = __fmul_rn(kvv, ik);
    const float xk  = __fmul_rn(xn, kn);
    return __fmul_rn(xk, __ldg(&eh[c]));
}

template <int RMS_BS, int DOT_BS>
static __global__ void __launch_bounds__((RMS_BS > DOT_BS) ? RMS_BS : DOT_BS, 1) hy4_engram_gate_add_f32_kernel(
        const float * __restrict__ kv_raw,
        const float * __restrict__ kv_b,
        const float * __restrict__ x,
        const float * __restrict__ egate,
        const float * __restrict__ pre_gamma,
        const float * __restrict__ hc_scale,
        const float * __restrict__ valid,
        float * __restrict__ dst,
        const int D,
        const int n_cols,
        const int nt,
        const float eps,
        const float dot_scale) {
    ggml_cuda_pdl_lc();
    constexpr int CTA_BS = (RMS_BS > DOT_BS) ? RMS_BS : DOT_BS;
    const int tid = threadIdx.x;
    const int n4  = D >> 2;

    __shared__ int   s_any;
    __shared__ float s_red[32];
    __shared__ float s_inv[9];  // 0=inv_v, 1..4=inv_x, 5..8=inv_k
    __shared__ float s_gate[4];

    ggml_cuda_pdl_sync();

    for (int it = blockIdx.x; it < nt; it += gridDim.x) {
        if (tid == 0) {
            float s = 0.0f;
            const float * vr = valid + (int64_t) it * n_cols;
            for (int c = 0; c < n_cols; ++c) {
                s += vr[c];
            }
            s_any = (s > 0.0f) ? 1 : 0;
        }
        __syncthreads();

        if (!s_any) {
            if (dst != x) {
                const int64_t base_off = (int64_t) it * 4 * D;
                for (int c = tid; c < 4 * D; c += CTA_BS) {
                    dst[base_off + c] = x[base_off + c];
                }
            }
            __syncthreads();
            continue;
        }

        // Pass 1: RMS denominators matching norm.cu float4 block_reduce<SUM, RMS_BS>
        {
            const float4 * kv_b4   = reinterpret_cast<const float4 *>(kv_b);
            const float4 * kv_tok4 = reinterpret_cast<const float4 *>(kv_raw + (int64_t) it * 5 * D);
            const float4 * x_tok4  = reinterpret_cast<const float4 *>(x      + (int64_t) it * 4 * D);

            float sq_v = 0.0f;
            if (tid < n4) {
                const float4 r = __ldg(kv_tok4 + 4 * n4 + tid);
                const float4 b = __ldg(kv_b4   + 4 * n4 + tid);
                const float v0 = __fadd_rn(r.x, b.x);
                const float v1 = __fadd_rn(r.y, b.y);
                const float v2 = __fadd_rn(r.z, b.z);
                const float v3 = __fadd_rn(r.w, b.w);
                sq_v = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            }
            const float tot_v = hy4_block_reduce_sum<RMS_BS>(sq_v, s_red);
            if (tid == 0) {
                s_inv[0] = rsqrtf(tot_v / (float) D + eps);
            }

#pragma unroll 1
            for (int h = 0; h < 4; ++h) {
                float sq_x = 0.0f;
                if (tid < n4) {
                    const float4 xv = __ldg(x_tok4 + h * n4 + tid);
                    sq_x = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                }
                const float tot_x = hy4_block_reduce_sum<RMS_BS>(sq_x, s_red);
                if (tid == 0) {
                    s_inv[1 + h] = rsqrtf(tot_x / (float) D + eps);
                }

                float sq_k = 0.0f;
                if (tid < n4) {
                    const float4 r = __ldg(kv_tok4 + h * n4 + tid);
                    const float4 b = __ldg(kv_b4   + h * n4 + tid);
                    const float k0 = __fadd_rn(r.x, b.x);
                    const float k1 = __fadd_rn(r.y, b.y);
                    const float k2 = __fadd_rn(r.z, b.z);
                    const float k3 = __fadd_rn(r.w, b.w);
                    sq_k = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
                }
                const float tot_k = hy4_block_reduce_sum<RMS_BS>(sq_k, s_red);
                if (tid == 0) {
                    s_inv[5 + h] = rsqrtf(tot_k / (float) D + eps);
                }
            }
        }
        __syncthreads();

        // Pass 2: Dot product matching sumrows.cu / reduce_rows.cuh (DOT_BS, num_unroll = 8, rounded products)
#pragma unroll 1
        for (int h = 0; h < 4; ++h) {
            const float ix = s_inv[1 + h];
            const float ik = s_inv[5 + h];
            float sum = 0.0f;
            if (tid < DOT_BS) {
                const float * xh = x      + ((int64_t) it * 4 + h) * D;
                const float * kh = kv_raw + ((int64_t) it * 5 + h) * D;
                const float * bh = kv_b   + (int64_t) h * D;
                const float * eh = egate  + (int64_t) h * D;
#pragma unroll 1
                for (int j = 0; j < 8; ++j) {
                    float sj = 0.0f;
#pragma unroll 1
                    for (int col = tid + j * DOT_BS; col < D; col += 8 * DOT_BS) {
                        sj = __fadd_rn(sj, hy4_eval_engram_xke(xh, kh, bh, eh, col, D, ix, ik));
                    }
                    sum = __fadd_rn(sum, sj);
                }
            }
            const float tot = hy4_block_reduce_sum<DOT_BS>(sum, s_red);
            if (tid == 0) {
                const float dot = tot * dot_scale;
                const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
                const float sgn = (-dot > 0.0f) ? -1.0f : 1.0f;
                s_gate[h]       = 1.0f / (1.0f + expf(-(mag * sgn)));
            }
            __syncthreads();
        }

        // Pass 3: Signal + per-stream gate + hc_scale residual add (exact rounded products/sums)
        {
            const float inv_v = s_inv[0];
            const float * kv_v = kv_raw + ((int64_t) it * 5 + 4) * D;
            const float * kb_v = kv_b   + (int64_t) 4 * D;
#pragma unroll 1
            for (int col = tid; col < D; col += CTA_BS) {
                const float val = __fadd_rn(__ldg(&kv_v[col]), __ldg(&kb_v[col]));
                const float sig = __fmul_rn(__fmul_rn(val, inv_v), __ldg(&pre_gamma[col]));
#pragma unroll 1
                for (int h = 0; h < 4; ++h) {
                    const int64_t idx_h = ((int64_t) it * 4 + h) * D + col;
                    const float g = s_gate[h];
                    dst[idx_h] = __fadd_rn(__ldg(&x[idx_h]),
                            __fmul_rn(sig, __fadd_rn(g, __ldg(&hc_scale[(int64_t) h * D + col]))));
                }
            }
        }
        __syncthreads();
    }
}

template <int RMS_BS, int DOT_BS>
static void dispatch_hy4_engram_gate_add_inst(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * kv_raw,
        const ggml_tensor * kv_b,
        const ggml_tensor * x,
        const ggml_tensor * egate,
        const ggml_tensor * pre_gamma,
        const ggml_tensor * hc_scale,
        const ggml_tensor * valid,
        ggml_tensor * dst,
        int D,
        int n_cols,
        int nt,
        float eps,
        float dot_scale) {
    constexpr int CTA_BS = (RMS_BS > DOT_BS) ? RMS_BS : DOT_BS;
    const dim3 block_dims((unsigned) CTA_BS, 1, 1);
    const dim3 grid_dims((unsigned) std::min<int>(nt, 65535), 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch((hy4_engram_gate_add_f32_kernel<RMS_BS, DOT_BS>), lp,
            (const float *) kv_raw->data, (const float *) kv_b->data, (const float *) x->data,
            (const float *) egate->data, (const float *) pre_gamma->data, (const float *) hc_scale->data,
            (const float *) valid->data, (float *) dst->data, D, n_cols, nt, eps, dot_scale);
}

static void launch_hy4_engram_gate_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * kv_raw,
        const ggml_tensor * kv_b,
        const ggml_tensor * x,
        const ggml_tensor * egate,
        const ggml_tensor * pre_gamma,
        const ggml_tensor * hc_scale,
        const ggml_tensor * valid,
        ggml_tensor * dst,
        float eps,
        float dot_scale) {
    const int D      = (int) x->ne[0];
    const int nt     = (int) x->ne[2];
    const int n_cols = (int) (ggml_nelements(valid) / nt);
    const int n4     = D >> 2;

    const int nsm    = ggml_cuda_info().devices[ctx.device].nsm;
    const int nrows  = 4 * nt;
    const int dot_bs = ((nrows / nsm) < 2) ? 512 : (D < 1024 ? 32 : 128);

    if (n4 <= 32) {
        if (dot_bs == 512) {
            dispatch_hy4_engram_gate_add_inst<32, 512>(ctx, kv_raw, kv_b, x, egate, pre_gamma, hc_scale, valid, dst, D, n_cols, nt, eps, dot_scale);
        } else {
            dispatch_hy4_engram_gate_add_inst<32, 32>(ctx, kv_raw, kv_b, x, egate, pre_gamma, hc_scale, valid, dst, D, n_cols, nt, eps, dot_scale);
        }
    } else if (n4 <= 128) {
        if (dot_bs == 512) {
            dispatch_hy4_engram_gate_add_inst<128, 512>(ctx, kv_raw, kv_b, x, egate, pre_gamma, hc_scale, valid, dst, D, n_cols, nt, eps, dot_scale);
        } else {
            dispatch_hy4_engram_gate_add_inst<128, 32>(ctx, kv_raw, kv_b, x, egate, pre_gamma, hc_scale, valid, dst, D, n_cols, nt, eps, dot_scale);
        }
    } else if (n4 <= 256) {
        if (dot_bs == 512) {
            dispatch_hy4_engram_gate_add_inst<256, 512>(ctx, kv_raw, kv_b, x, egate, pre_gamma, hc_scale, valid, dst, D, n_cols, nt, eps, dot_scale);
        } else if (dot_bs == 128) {
            dispatch_hy4_engram_gate_add_inst<256, 128>(ctx, kv_raw, kv_b, x, egate, pre_gamma, hc_scale, valid, dst, D, n_cols, nt, eps, dot_scale);
        } else {
            dispatch_hy4_engram_gate_add_inst<256, 32>(ctx, kv_raw, kv_b, x, egate, pre_gamma, hc_scale, valid, dst, D, n_cols, nt, eps, dot_scale);
        }
    } else if (n4 <= 512) {
        if (dot_bs == 512) {
            dispatch_hy4_engram_gate_add_inst<512, 512>(ctx, kv_raw, kv_b, x, egate, pre_gamma, hc_scale, valid, dst, D, n_cols, nt, eps, dot_scale);
        } else {
            dispatch_hy4_engram_gate_add_inst<512, 128>(ctx, kv_raw, kv_b, x, egate, pre_gamma, hc_scale, valid, dst, D, n_cols, nt, eps, dot_scale);
        }
    } else {
        if (dot_bs == 512) {
            dispatch_hy4_engram_gate_add_inst<1024, 512>(ctx, kv_raw, kv_b, x, egate, pre_gamma, hc_scale, valid, dst, D, n_cols, nt, eps, dot_scale);
        } else {
            dispatch_hy4_engram_gate_add_inst<1024, 128>(ctx, kv_raw, kv_b, x, egate, pre_gamma, hc_scale, valid, dst, D, n_cols, nt, eps, dot_scale);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Subgraph Matchers (shared between chonk_hy4_try_fuse and chonk_hy4_add_alloc_deps)
// -------------------------------------------------------------------------------------------------

struct hy4_hc_act_match {
    int idx[5];
    int n_act; // 4 (1-SCALE) or 5 (2-SCALE)
    const ggml_tensor * x;
    const ggml_tensor * scale_t;
    const ggml_tensor * base_t;
    ggml_tensor * dst;
    float s1, b1;
    float s2, b2;
};

static bool hy4_match_hc_act_chain(const ggml_cgraph * cgraph, int i, hy4_hc_act_match & m) {
    const ggml_tensor * n_mul = cgraph->nodes[i];
    if (n_mul->op != GGML_OP_MUL) {
        return false;
    }
    const int i_add = hy4_next_compute_node(cgraph, i);
    if (i_add < 0) return false;
    const int i_sig = hy4_next_compute_node(cgraph, i_add);
    if (i_sig < 0) return false;
    const int i_sc1 = hy4_next_compute_node(cgraph, i_sig);
    if (i_sc1 < 0) return false;

    const ggml_tensor * n_add = cgraph->nodes[i_add];
    const ggml_tensor * n_sig = cgraph->nodes[i_sig];
    ggml_tensor       * n_sc1 = cgraph->nodes[i_sc1];

    if (n_add->op != GGML_OP_ADD ||
            n_sig->op != GGML_OP_UNARY || ggml_get_unary_op(n_sig) != GGML_UNARY_OP_SIGMOID ||
            n_sc1->op != GGML_OP_SCALE) {
        return false;
    }
    if (n_add->src[0] != n_mul || n_sig->src[0] != n_add || n_sc1->src[0] != n_sig) {
        return false;
    }

    const ggml_tensor * x       = n_mul->src[0];
    const ggml_tensor * scale_t = n_mul->src[1];
    const ggml_tensor * base_t  = n_add->src[1];
    if (!x || !scale_t || !base_t || base_t == n_mul) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || scale_t->type != GGML_TYPE_F32 ||
            base_t->type != GGML_TYPE_F32 || n_sc1->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[2] != 1 || x->ne[3] != 1 || n_sc1->ne[2] != 1 || n_sc1->ne[3] != 1 ||
            x->ne[0] != n_sc1->ne[0] || x->ne[1] != n_sc1->ne[1] ||
            x->ne[0] <= 0 || x->ne[0] > 16) {
        return false;
    }
    if (scale_t->ne[0] != 1 || scale_t->ne[1] != 1 || scale_t->ne[2] != 1 || scale_t->ne[3] != 1 ||
            base_t->ne[0] != x->ne[0] || base_t->ne[1] != 1 || base_t->ne[2] != 1 || base_t->ne[3] != 1) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || n_sc1->nb[0] != sizeof(float) ||
            !ggml_is_contiguous(base_t) || !ggml_is_contiguous(n_sc1)) {
        return false;
    }

    m.idx[0] = i;
    m.idx[1] = i_add;
    m.idx[2] = i_sig;
    m.idx[3] = i_sc1;
    m.n_act  = 4;
    m.x       = x;
    m.scale_t = scale_t;
    m.base_t  = base_t;
    m.dst     = n_sc1;
    memcpy(&m.s1, (const float *) n_sc1->op_params + 0, sizeof(float));
    memcpy(&m.b1, (const float *) n_sc1->op_params + 1, sizeof(float));
    m.s2 = 1.0f;
    m.b2 = 0.0f;

    // Match optional second SCALE (hy-v4-flash.cpp emits ggml_scale(magnitude) then ggml_scale_bias(1.0, eps) on HC post)
    const int i_sc2 = hy4_next_compute_node(cgraph, i_sc1);
    if (i_sc2 >= 0) {
        ggml_tensor * n_sc2 = cgraph->nodes[i_sc2];
        if (n_sc2->op == GGML_OP_SCALE && n_sc2->src[0] == n_sc1 &&
                n_sc2->type == GGML_TYPE_F32 && ggml_is_contiguous(n_sc2) &&
                ggml_are_same_shape(n_sc2, n_sc1)) {
            m.idx[4] = i_sc2;
            m.n_act  = 5;
            m.dst    = n_sc2;
            memcpy(&m.s2, (const float *) n_sc2->op_params + 0, sizeof(float));
            memcpy(&m.b2, (const float *) n_sc2->op_params + 1, sizeof(float));
        }
    }
    return true;
}

struct hy4_ihc_post_match {
    hy4_hc_act_match act;
    int i_post;
    const ggml_tensor * cur;
    const ggml_tensor * residual;
    ggml_tensor * n_post;
};

static bool hy4_match_ihc_post(const ggml_cgraph * cgraph, int i, hy4_ihc_post_match & pm, bool check_data) {
    if (!hy4_match_hc_act_chain(cgraph, i, pm.act)) {
        return false;
    }
    const int last_act = pm.act.idx[pm.act.n_act - 1];
    const int i_post   = hy4_next_compute_node(cgraph, last_act);
    if (i_post < 0) {
        return false;
    }
    ggml_tensor * n_post = cgraph->nodes[i_post];
    if (n_post->op != GGML_OP_DSV4_HC_POST || n_post->src[2] != cgraph->nodes[last_act] || n_post->src[3] != nullptr) {
        return false;
    }
    if (check_data && (n_post->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    const ggml_tensor * cur      = n_post->src[0];
    const ggml_tensor * residual = n_post->src[1];
    if (!cur || !residual ||
            cur->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || n_post->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(cur) || !ggml_is_contiguous(residual) || !ggml_is_contiguous(n_post) ||
            residual->ne[1] != 4 || n_post->ne[1] != 4 || pm.act.x->ne[0] != 4 ||
            cur->ne[0] != residual->ne[0] || cur->ne[1] != residual->ne[2] ||
            cur->ne[2] != 1 || cur->ne[3] != 1 || residual->ne[3] != 1 || n_post->ne[3] != 1 ||
            n_post->ne[0] != residual->ne[0] || n_post->ne[2] != residual->ne[2]) {
        return false;
    }

    int nodes[6];
    enum ggml_op ops[6];
    for (int k = 0; k < pm.act.n_act; ++k) {
        nodes[k] = pm.act.idx[k];
        ops[k]   = cgraph->nodes[pm.act.idx[k]]->op;
    }
    nodes[pm.act.n_act] = i_post;
    ops[pm.act.n_act]   = GGML_OP_DSV4_HC_POST;
    if (!ggml_can_fuse_subgraph_ext(cgraph, nodes, pm.act.n_act + 1, ops, &i_post, 1)) {
        return false;
    }

    if (check_data) {
        const bool in_place_res = (n_post->data == residual->data && ggml_nbytes(n_post) == ggml_nbytes(residual));
        if (hy4_tensors_overlap(n_post, pm.act.x) ||
                hy4_tensors_overlap(n_post, pm.act.scale_t) ||
                hy4_tensors_overlap(n_post, pm.act.base_t) ||
                hy4_tensors_overlap(n_post, cur) ||
                (!in_place_res && hy4_tensors_overlap(n_post, residual))) {
            return false;
        }
    }

    pm.i_post   = i_post;
    pm.cur      = cur;
    pm.residual = residual;
    pm.n_post   = n_post;
    return true;
}

static bool hy4_match_hc_act_standalone(const ggml_cgraph * cgraph, int i, hy4_hc_act_match & m, bool check_data) {
    if (!hy4_match_hc_act_chain(cgraph, i, m)) {
        return false;
    }
    const int last_act = m.idx[m.n_act - 1];
    // For 1-SCALE pre chain followed directly by DSV4_HC_PRE, let upstream ggml_cuda_try_fuse_hc_weights
    // fuse all 5 ops into ggml_cuda_op_dsv4_hc_pre (saves 1 extra launch over act-only).
    if (m.n_act == 4) {
        const int i_next = hy4_next_compute_node(cgraph, last_act);
        if (i_next >= 0 && cgraph->nodes[i_next]->op == GGML_OP_DSV4_HC_PRE &&
                cgraph->nodes[i_next]->src[1] == m.dst &&
                ggml_node_has_n_uses(cgraph, last_act, 1)) {
            return false;
        }
    }
    enum ggml_op ops[5];
    for (int k = 0; k < m.n_act; ++k) {
        ops[k] = cgraph->nodes[m.idx[k]]->op;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, m.idx, m.n_act, ops, &last_act, 1)) {
        return false;
    }
    if (check_data) {
        const bool x_in_place = (m.x->data == m.dst->data && m.x->nb[1] == m.dst->nb[1]);
        if ((!x_in_place && hy4_tensors_overlap(m.dst, m.x)) ||
                hy4_tensors_overlap(m.dst, m.scale_t) ||
                hy4_tensors_overlap(m.dst, m.base_t)) {
            return false;
        }
    }
    return true;
}

static bool hy4_rope_params_valid(const ggml_tensor * n_rope, int64_t D, int64_t T) {
    const int n_dims = ((const int32_t *) n_rope->op_params)[1];
    const int mode   = ((const int32_t *) n_rope->op_params)[2];
    const int n_offs = ((const int32_t *) n_rope->op_params)[15];
    if (n_dims != D || n_offs != 0 || mode == GGML_ROPE_TYPE_VISION) {
        return false;
    }
    if (mode != GGML_ROPE_TYPE_IMROPE && mode != GGML_ROPE_TYPE_NEOX && !(mode & GGML_ROPE_TYPE_MROPE)) {
        return false;
    }
    const ggml_tensor * pos = n_rope->src[1];
    if (mode == GGML_ROPE_TYPE_IMROPE || (mode & GGML_ROPE_TYPE_MROPE)) {
        int sections[4];
        memcpy(sections, (const int32_t *) n_rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if (sect_dims <= 0 || (sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0)) {
            return false;
        }
        if (pos->ne[0] < 4 * T) {
            return false;
        }
    } else {
        if (pos->ne[0] < T) {
            return false;
        }
    }
    return true;
}

struct hy4_partial_imrope_match {
    const ggml_tensor * v_front;
    const ggml_tensor * pos;
    const ggml_tensor * n_rope;
    ggml_tensor * n_concat;
    int n_nope;
    int skip;
};

static bool hy4_match_partial_imrope(const ggml_cgraph * cgraph, int i, hy4_partial_imrope_match & m, bool check_data) {
    if (i + 8 >= cgraph->n_nodes) {
        return false;
    }
    if (cgraph->nodes[i + 0]->op != GGML_OP_CONT ||
            cgraph->nodes[i + 1]->op != GGML_OP_VIEW ||
            cgraph->nodes[i + 2]->op != GGML_OP_CONT ||
            cgraph->nodes[i + 3]->op != GGML_OP_RESHAPE ||
            cgraph->nodes[i + 4]->op != GGML_OP_PERMUTE ||
            cgraph->nodes[i + 5]->op != GGML_OP_CONT ||
            cgraph->nodes[i + 6]->op != GGML_OP_RESHAPE ||
            cgraph->nodes[i + 7]->op != GGML_OP_ROPE ||
            cgraph->nodes[i + 8]->op != GGML_OP_CONCAT) {
        return false;
    }
    const ggml_tensor * n_fcont  = cgraph->nodes[i + 0];
    const ggml_tensor * v_back   = cgraph->nodes[i + 1];
    const ggml_tensor * n_bcont  = cgraph->nodes[i + 2];
    const ggml_tensor * n_r0     = cgraph->nodes[i + 3];
    const ggml_tensor * n_p0     = cgraph->nodes[i + 4];
    const ggml_tensor * n_pcont  = cgraph->nodes[i + 5];
    const ggml_tensor * n_r1     = cgraph->nodes[i + 6];
    const ggml_tensor * n_rope   = cgraph->nodes[i + 7];
    ggml_tensor       * n_concat = cgraph->nodes[i + 8];

    const ggml_tensor * v_front = n_fcont->src[0];
    if (!v_front || v_front->op != GGML_OP_VIEW || !v_front->view_src || v_front->view_src != v_back->view_src) {
        return false;
    }
    if (n_bcont->src[0] != v_back || n_r0->src[0] != n_bcont || n_p0->src[0] != n_r0 ||
            n_pcont->src[0] != n_p0 || n_r1->src[0] != n_pcont || n_rope->src[0] != n_r1 ||
            n_rope->src[2] != nullptr || n_concat->src[0] != n_fcont || n_concat->src[1] != n_rope ||
            ggml_get_op_params_i32(n_concat, 0) != 0) {
        return false;
    }
    const ggml_tensor * pos = n_rope->src[1];
    if (!pos || v_front->type != GGML_TYPE_F32 || v_back->type != GGML_TYPE_F32 ||
            n_concat->type != GGML_TYPE_F32 || pos->type != GGML_TYPE_I32) {
        return false;
    }
    if (v_front->nb[0] != sizeof(float) || v_back->nb[0] != sizeof(float) ||
            v_front->nb[1] != v_back->nb[1] || v_front->nb[2] != v_back->nb[2] ||
            !ggml_is_contiguous(n_concat) || !ggml_is_contiguous(pos) ||
            v_front->ne[3] != 1 || v_back->ne[3] != 1 || n_concat->ne[3] != 1) {
        return false;
    }
    const int64_t n_nope = v_front->ne[0];
    const int64_t D      = n_rope->ne[0];
    const int64_t H      = n_concat->ne[1];
    const int64_t T      = n_concat->ne[2];
    if (n_nope <= 0 || D <= 0 || (D & 1) != 0 || D > 256 ||
            v_front->ne[1] != H || v_front->ne[2] != T ||
            v_back->ne[0] != D || v_back->ne[1] != H || v_back->ne[2] != T ||
            n_concat->ne[0] != n_nope + D ||
            v_back->view_offs != v_front->view_offs + (size_t) n_nope * sizeof(float)) {
        return false;
    }
    if (n_r0->ne[0] != 2 || n_r0->ne[1] != D / 2 || n_r0->ne[2] != H || n_r0->ne[3] != T ||
            n_p0->ne[0] != D / 2 || n_p0->ne[1] != 2 || n_p0->ne[2] != H || n_p0->ne[3] != T ||
            n_p0->nb[0] != 2 * sizeof(float) || n_p0->nb[1] != sizeof(float)) {
        return false;
    }
    if (!hy4_rope_params_valid(n_rope, D, T)) {
        return false;
    }
    const int nodes[9] = { i + 0, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7, i + 8 };
    const enum ggml_op ops[9] = {
        GGML_OP_CONT, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_PERMUTE,
        GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_ROPE, GGML_OP_CONCAT
    };
    const int out = i + 8;
    if (!ggml_can_fuse_subgraph_ext(cgraph, nodes, 9, ops, &out, 1)) {
        return false;
    }
    if (check_data) {
        if ((n_concat->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                (const char *) v_back->data != (const char *) v_front->data + (size_t) n_nope * sizeof(float) ||
                hy4_tensors_overlap(n_concat, v_front->view_src) ||
                hy4_tensors_overlap(n_concat, pos)) {
            return false;
        }
    }
    m.v_front  = v_front;
    m.pos      = pos;
    m.n_rope   = n_rope;
    m.n_concat = n_concat;
    m.n_nope   = (int) n_nope;
    m.skip     = 8;
    return true;
}

struct hy4_imrope_match {
    const ggml_tensor * x;
    const ggml_tensor * pos;
    ggml_tensor * n_rope;
    int skip;
};

static bool hy4_match_interleaved_imrope(const ggml_cgraph * cgraph, int i, hy4_imrope_match & m, bool check_data) {
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * x      = nullptr;
    const ggml_tensor * n_r0   = nullptr;
    const ggml_tensor * n_p0   = nullptr;
    ggml_tensor       * n_rope = nullptr;
    int                 skip   = 0;

    if (i + 5 < cgraph->n_nodes &&
            cgraph->nodes[i + 0]->op == GGML_OP_CONT &&
            cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
            cgraph->nodes[i + 2]->op == GGML_OP_PERMUTE &&
            cgraph->nodes[i + 3]->op == GGML_OP_CONT &&
            cgraph->nodes[i + 4]->op == GGML_OP_RESHAPE &&
            cgraph->nodes[i + 5]->op == GGML_OP_ROPE) {
        const ggml_tensor * n_c0 = cgraph->nodes[i + 0];
        n_r0                     = cgraph->nodes[i + 1];
        n_p0                     = cgraph->nodes[i + 2];
        const ggml_tensor * n_c1 = cgraph->nodes[i + 3];
        const ggml_tensor * n_r1 = cgraph->nodes[i + 4];
        n_rope                   = cgraph->nodes[i + 5];
        if (n_r0->src[0] != n_c0 || n_p0->src[0] != n_r0 || n_c1->src[0] != n_p0 ||
                n_r1->src[0] != n_c1 || n_rope->src[0] != n_r1 || n_rope->src[2] != nullptr) {
            return false;
        }
        x    = n_c0->src[0];
        skip = 5;
    } else if (cgraph->nodes[i + 0]->op == GGML_OP_CONT &&
               cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
               cgraph->nodes[i + 2]->op == GGML_OP_ROPE) {
        const ggml_tensor * n_c1 = cgraph->nodes[i + 0];
        const ggml_tensor * n_r1 = cgraph->nodes[i + 1];
        n_rope                   = cgraph->nodes[i + 2];
        n_p0                     = n_c1->src[0];
        if (!n_p0 || n_p0->op != GGML_OP_PERMUTE || !n_p0->src[0] || n_p0->src[0]->op != GGML_OP_RESHAPE ||
                n_r1->src[0] != n_c1 || n_rope->src[0] != n_r1 || n_rope->src[2] != nullptr) {
            return false;
        }
        n_r0 = n_p0->src[0];
        x    = n_r0->src[0];
        if (!x || !ggml_is_contiguous(x)) {
            return false;
        }
        skip = 2;
    } else {
        return false;
    }

    const ggml_tensor * pos = n_rope->src[1];
    if (!x || !pos || x->type != GGML_TYPE_F32 || n_rope->type != GGML_TYPE_F32 || pos->type != GGML_TYPE_I32) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || !ggml_is_contiguous(n_rope) || !ggml_is_contiguous(pos) ||
            x->ne[3] != 1 || n_rope->ne[3] != 1) {
        return false;
    }
    const int64_t D = n_rope->ne[0];
    const int64_t H = n_rope->ne[1];
    const int64_t T = n_rope->ne[2];
    if (D <= 0 || (D & 1) != 0 || D > 256 || x->ne[0] != D || x->ne[1] != H || x->ne[2] != T) {
        return false;
    }
    if (n_r0->ne[0] != 2 || n_r0->ne[1] != D / 2 || n_r0->ne[2] != H || n_r0->ne[3] != T ||
            n_p0->ne[0] != D / 2 || n_p0->ne[1] != 2 || n_p0->ne[2] != H || n_p0->ne[3] != T ||
            n_p0->nb[0] != 2 * sizeof(float) || n_p0->nb[1] != sizeof(float)) {
        return false;
    }
    if (!hy4_rope_params_valid(n_rope, D, T)) {
        return false;
    }
    if (skip == 5) {
        const int nodes[6] = { i, i + 1, i + 2, i + 3, i + 4, i + 5 };
        const enum ggml_op ops[6] = {
            GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_ROPE
        };
        const int out = i + 5;
        if (!ggml_can_fuse_subgraph_ext(cgraph, nodes, 6, ops, &out, 1)) {
            return false;
        }
    } else {
        const int nodes[3] = { i, i + 1, i + 2 };
        const enum ggml_op ops[3] = { GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_ROPE };
        const int out = i + 2;
        if (!ggml_can_fuse_subgraph_ext(cgraph, nodes, 3, ops, &out, 1)) {
            return false;
        }
    }
    if (check_data) {
        if ((n_rope->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                hy4_tensors_overlap(n_rope, x) ||
                hy4_tensors_overlap(n_rope, pos)) {
            return false;
        }
    }
    m.x      = x;
    m.pos    = pos;
    m.n_rope = n_rope;
    m.skip   = skip;
    return true;
}

struct hy4_kpool_match {
    const ggml_tensor * k_lid;
    const ggml_tensor * pool_idxs;
    const ggml_tensor * ape;
    const ggml_tensor * comp_norm;
    const ggml_tensor * rms_node;
    ggml_tensor * n_out;
    int kpool;
};

static bool hy4_match_kpool_rms_norm(const ggml_cgraph * cgraph, int i, hy4_kpool_match & m, bool check_data) {
    if (i + 16 >= cgraph->n_nodes) {
        return false;
    }
    static const enum ggml_op ops[17] = {
        GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_ADD,
        GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_SOFT_MAX,
        GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_PERMUTE, GGML_OP_CONT,
        GGML_OP_MUL, GGML_OP_SUM_ROWS, GGML_OP_RESHAPE, GGML_OP_RMS_NORM,
        GGML_OP_MUL
    };
    int nodes[17];
    for (int k = 0; k < 17; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return false;
        }
        nodes[k] = i + k;
    }
    const ggml_tensor * n_gr  = cgraph->nodes[i + 0];
    const ggml_tensor * n_r3d = cgraph->nodes[i + 1];
    const ggml_tensor * n_pg  = cgraph->nodes[i + 2];
    const ggml_tensor * n_add = cgraph->nodes[i + 3];
    const ggml_tensor * n_lp  = cgraph->nodes[i + 4];
    const ggml_tensor * n_lc  = cgraph->nodes[i + 5];
    const ggml_tensor * n_l2d = cgraph->nodes[i + 6];
    const ggml_tensor * n_sm  = cgraph->nodes[i + 7];
    const ggml_tensor * n_pr  = cgraph->nodes[i + 8];
    const ggml_tensor * n_pv  = cgraph->nodes[i + 9];
    const ggml_tensor * n_vp  = cgraph->nodes[i + 10];
    const ggml_tensor * n_vc  = cgraph->nodes[i + 11];
    const ggml_tensor * n_mul = cgraph->nodes[i + 12];
    const ggml_tensor * n_sum = cgraph->nodes[i + 13];
    const ggml_tensor * n_p2d = cgraph->nodes[i + 14];
    const ggml_tensor * n_rms = cgraph->nodes[i + 15];
    ggml_tensor       * n_out = cgraph->nodes[i + 16];

    if (n_r3d->src[0] != n_gr || n_pg->src[0] != n_r3d || n_add->src[0] != n_pg ||
            n_lp->src[0] != n_add || n_lc->src[0] != n_lp || n_l2d->src[0] != n_lc ||
            n_sm->src[0] != n_l2d || n_sm->src[1] != nullptr || n_sm->src[2] != nullptr ||
            n_pr->src[0] != n_sm || n_pv->src[0] != n_r3d || n_vp->src[0] != n_pv ||
            n_vc->src[0] != n_vp ||
            !((n_mul->src[0] == n_pr && n_mul->src[1] == n_vc) || (n_mul->src[0] == n_vc && n_mul->src[1] == n_pr)) ||
            n_sum->src[0] != n_mul || n_p2d->src[0] != n_sum || n_rms->src[0] != n_p2d ||
            (n_out->src[0] != n_rms && n_out->src[1] != n_rms)) {
        return false;
    }

    const ggml_tensor * k_lid     = n_gr->src[0];
    const ggml_tensor * pool_idxs = n_gr->src[1];
    const ggml_tensor * ape       = n_add->src[1];
    const ggml_tensor * comp_norm = n_out->src[0] == n_rms ? n_out->src[1] : n_out->src[0];

    if (!k_lid || !pool_idxs || !ape || !comp_norm) {
        return false;
    }
    if (n_gr->type != GGML_TYPE_F32) {
        return false;
    }
    if (k_lid->type != GGML_TYPE_Q8_0 && k_lid->type != GGML_TYPE_F16 && k_lid->type != GGML_TYPE_F32) {
        return false;
    }
    if (pool_idxs->type != GGML_TYPE_I32 || ape->type != GGML_TYPE_F32 ||
            comp_norm->type != GGML_TYPE_F32 || n_out->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t D      = n_out->ne[0];
    const int64_t n_pool = n_out->ne[1];
    const int64_t kpool  = n_r3d->ne[1];
    if (D <= 0 || D > 256 || (D % QK8_0) != 0 || kpool <= 0 || kpool > HY4_KPOOL_MAX || n_pool <= 0) {
        return false;
    }
    if (n_r3d->ne[0] != 2 * D || n_r3d->ne[2] != n_pool || n_r3d->ne[3] != 1 ||
            k_lid->ne[0] != 2 * D || k_lid->ne[2] != 1 || k_lid->ne[3] != 1 ||
            n_pg->ne[0] != D || n_pg->ne[1] != kpool || n_pg->ne[2] != n_pool || n_pg->view_offs != (size_t) D * sizeof(float) ||
            n_pv->ne[0] != D || n_pv->ne[1] != kpool || n_pv->ne[2] != n_pool || n_pv->view_offs != 0 ||
            n_l2d->ne[0] != kpool || n_l2d->ne[1] != D * n_pool ||
            ape->ne[0] != D || ape->ne[1] != kpool || ape->ne[2] != 1 || ape->ne[3] != 1 ||
            comp_norm->ne[0] != D || comp_norm->ne[1] != 1 || comp_norm->ne[2] != 1 || comp_norm->ne[3] != 1 ||
            pool_idxs->ne[0] != kpool * n_pool || pool_idxs->ne[1] != 1 ||
            n_out->ne[2] != 1 || n_out->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(pool_idxs) || !ggml_is_contiguous(ape) ||
            !ggml_is_contiguous(comp_norm) || !ggml_is_contiguous(n_out)) {
        return false;
    }
    float sm_scale = 1.0f, sm_max_bias = 0.0f;
    memcpy(&sm_scale,    (const float *) n_sm->op_params + 0, sizeof(float));
    memcpy(&sm_max_bias, (const float *) n_sm->op_params + 1, sizeof(float));
    if (sm_scale != 1.0f || sm_max_bias != 0.0f) {
        return false;
    }
    const int out = i + 16;
    if (!ggml_can_fuse_subgraph_ext(cgraph, nodes, 17, ops, &out, 1)) {
        return false;
    }
    if (check_data) {
        if ((n_out->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                !hy4_is_aligned_16(n_out) ||
                !hy4_is_aligned_16(comp_norm) ||
                hy4_tensors_overlap(n_out, k_lid) ||
                hy4_tensors_overlap(n_out, pool_idxs) ||
                hy4_tensors_overlap(n_out, ape) ||
                hy4_tensors_overlap(n_out, comp_norm)) {
            return false;
        }
    }
    m.k_lid     = k_lid;
    m.pool_idxs = pool_idxs;
    m.ape       = ape;
    m.comp_norm = comp_norm;
    m.rms_node  = n_rms;
    m.n_out     = n_out;
    m.kpool     = (int) kpool;
    return true;
}

struct hy4_engram_pre_match {
    const ggml_tensor * rows;
    const ggml_tensor * lookup_norm;
    const ggml_tensor * valid_3d;
    ggml_tensor * n_mul2;
    float eps;
    int skip;
};

static bool hy4_match_engram_norm_mask(const ggml_cgraph * cgraph, int i, hy4_engram_pre_match & m, bool check_data) {
    const ggml_tensor * n_rms = cgraph->nodes[i];
    if (n_rms->op != GGML_OP_RMS_NORM || n_rms->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * rows = n_rms->src[0];
    if (!rows || rows->type != GGML_TYPE_F32 || !ggml_is_contiguous(rows) || rows->ne[3] != 1) {
        return false;
    }
    const int64_t D  = rows->ne[0];
    const int64_t H  = rows->ne[1];
    const int64_t nt = rows->ne[2];
    if (D <= 0 || D > 256 || (D % 32) != 0 || H <= 1 || nt <= 0) {
        return false;
    }
    const int i_mul1 = hy4_next_compute_node(cgraph, i);
    if (i_mul1 < 0) return false;
    const ggml_tensor * n_mul1 = cgraph->nodes[i_mul1];
    if (n_mul1->op != GGML_OP_MUL || (n_mul1->src[0] != n_rms && n_mul1->src[1] != n_rms)) {
        return false;
    }
    const ggml_tensor * lookup_norm = (n_mul1->src[0] == n_rms) ? n_mul1->src[1] : n_mul1->src[0];
    if (!lookup_norm || lookup_norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(lookup_norm) ||
            lookup_norm->ne[0] != D || lookup_norm->ne[1] != H || lookup_norm->ne[2] != 1 || lookup_norm->ne[3] != 1) {
        return false;
    }
    const int i_mul2 = hy4_next_compute_node(cgraph, i_mul1);
    if (i_mul2 < 0) return false;
    ggml_tensor * n_mul2 = cgraph->nodes[i_mul2];
    if (n_mul2->op != GGML_OP_MUL || (n_mul2->src[0] != n_mul1 && n_mul2->src[1] != n_mul1)) {
        return false;
    }
    const ggml_tensor * valid_3d = (n_mul2->src[0] == n_mul1) ? n_mul2->src[1] : n_mul2->src[0];
    if (!valid_3d || valid_3d->type != GGML_TYPE_F32 || !ggml_is_contiguous(valid_3d) ||
            valid_3d->ne[0] != 1 || valid_3d->ne[1] != H || valid_3d->ne[2] != nt || valid_3d->ne[3] != 1) {
        return false;
    }
    if (n_mul2->type != GGML_TYPE_F32 || !ggml_is_contiguous(n_mul2) ||
            n_mul2->ne[0] != D || n_mul2->ne[1] != H || n_mul2->ne[2] != nt) {
        return false;
    }
    const int cnodes[3] = { i, i_mul1, i_mul2 };
    const enum ggml_op cops[3] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL };
    if (!ggml_can_fuse_subgraph_ext(cgraph, cnodes, 3, cops, &i_mul2, 1)) {
        return false;
    }
    if (check_data) {
        const bool in_place_rows = (n_mul2->data == rows->data && ggml_nbytes(n_mul2) == ggml_nbytes(rows));
        if ((n_mul2->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                !hy4_is_aligned_16(rows) ||
                !hy4_is_aligned_16(lookup_norm) ||
                !hy4_is_aligned_16(n_mul2) ||
                hy4_tensors_overlap(n_mul2, lookup_norm) ||
                hy4_tensors_overlap(n_mul2, valid_3d) ||
                (!in_place_rows && hy4_tensors_overlap(n_mul2, rows))) {
            return false;
        }
    }
    float eps = 1.1920929e-07f;
    memcpy(&eps, n_rms->op_params, sizeof(float));
    m.rows        = rows;
    m.lookup_norm = lookup_norm;
    m.valid_3d    = valid_3d;
    m.n_mul2      = n_mul2;
    m.eps         = eps;
    m.skip        = i_mul2 - i;
    return true;
}

struct hy4_engram_post_match {
    const ggml_tensor * kv_3d;
    const ggml_tensor * kv_b;
    const ggml_tensor * x;
    const ggml_tensor * egate;
    const ggml_tensor * pre_gamma;
    const ggml_tensor * hc_scale;
    const ggml_tensor * valid_2d;
    ggml_tensor * n_out;
    float eps;
    float dot_scale;
    int skip;
};

static bool hy4_match_engram_gate_add(const ggml_cgraph * cgraph, int i, hy4_engram_post_match & m, bool check_data) {
    const ggml_tensor * n_add_kv = cgraph->nodes[i];
    if (n_add_kv->op != GGML_OP_ADD || n_add_kv->type != GGML_TYPE_F32 ||
            n_add_kv->ne[1] != 5 || n_add_kv->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * kv_3d = n_add_kv->src[0];
    const ggml_tensor * kv_b  = n_add_kv->src[1];
    if (!kv_3d || !kv_b || kv_3d->type != GGML_TYPE_F32 || kv_b->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(kv_3d) || !ggml_is_contiguous(kv_b) ||
            kv_b->ne[0] != n_add_kv->ne[0] || kv_b->ne[1] != 5 || kv_b->ne[2] != 1) {
        return false;
    }

    int cur_k = i;
    auto take_op = [&](enum ggml_op want) -> const ggml_tensor * {
        cur_k = hy4_next_compute_node(cgraph, cur_k);
        if (cur_k < 0 || cgraph->nodes[cur_k]->op != want) {
            return nullptr;
        }
        return cgraph->nodes[cur_k];
    };
    auto take_opt_cont_then_rms = [&](const ggml_tensor * & out_cont) -> const ggml_tensor * {
        out_cont = nullptr;
        cur_k = hy4_next_compute_node(cgraph, cur_k);
        if (cur_k < 0) return nullptr;
        if (cgraph->nodes[cur_k]->op == GGML_OP_CONT) {
            out_cont = cgraph->nodes[cur_k];
            cur_k = hy4_next_compute_node(cgraph, cur_k);
            if (cur_k < 0) return nullptr;
        }
        if (cgraph->nodes[cur_k]->op != GGML_OP_RMS_NORM) {
            return nullptr;
        }
        return cgraph->nodes[cur_k];
    };

    const ggml_tensor * n_val  = nullptr;
    const ggml_tensor * n_vrms = take_opt_cont_then_rms(n_val);
    const ggml_tensor * n_sig  = n_vrms ? take_op(GGML_OP_MUL)      : nullptr;
    const ggml_tensor * n_srep = n_sig  ? take_op(GGML_OP_REPEAT)   : nullptr;
    const ggml_tensor * n_xrms = n_srep ? take_op(GGML_OP_RMS_NORM) : nullptr;
    const ggml_tensor * n_key  = nullptr;
    const ggml_tensor * n_krms = n_xrms ? take_opt_cont_then_rms(n_key) : nullptr;
    const ggml_tensor * n_xk   = n_krms ? take_op(GGML_OP_MUL)      : nullptr;
    const ggml_tensor * n_xke  = n_xk   ? take_op(GGML_OP_MUL)      : nullptr;
    const ggml_tensor * n_sum  = n_xke  ? take_op(GGML_OP_SUM_ROWS) : nullptr;
    const ggml_tensor * n_dot  = n_sum  ? take_op(GGML_OP_SCALE)    : nullptr;
    const ggml_tensor * n_abs  = n_dot  ? take_op(GGML_OP_UNARY)    : nullptr;
    const ggml_tensor * n_clp  = n_abs  ? take_op(GGML_OP_CLAMP)    : nullptr;
    const ggml_tensor * n_sqt  = n_clp  ? take_op(GGML_OP_SQRT)     : nullptr;
    const ggml_tensor * n_neg  = n_sqt  ? take_op(GGML_OP_UNARY)    : nullptr;
    const ggml_tensor * n_stp1 = n_neg  ? take_op(GGML_OP_UNARY)    : nullptr;
    const ggml_tensor * n_sgn  = n_stp1 ? take_op(GGML_OP_SCALE)    : nullptr;
    const ggml_tensor * n_ms   = n_sgn  ? take_op(GGML_OP_MUL)      : nullptr;
    const ggml_tensor * n_gate = n_ms   ? take_op(GGML_OP_UNARY)    : nullptr;
    const ggml_tensor * n_grep = n_gate ? take_op(GGML_OP_REPEAT)   : nullptr;
    const ggml_tensor * n_sc   = n_grep ? take_op(GGML_OP_ADD)      : nullptr;
    const ggml_tensor * n_d0   = n_sc   ? take_op(GGML_OP_MUL)      : nullptr;
    const ggml_tensor * n_vsum = n_d0   ? take_op(GGML_OP_SUM_ROWS) : nullptr;
    const ggml_tensor * n_stp2 = n_vsum ? take_op(GGML_OP_UNARY)    : nullptr;
    const ggml_tensor * n_d1   = n_stp2 ? take_op(GGML_OP_MUL)      : nullptr;
    ggml_tensor       * n_out  = n_d1   ? const_cast<ggml_tensor *>(take_op(GGML_OP_ADD)) : nullptr;
    if (!n_out) {
        return false;
    }
    const int out_idx = cur_k;

    if (ggml_get_unary_op(n_abs) != GGML_UNARY_OP_ABS ||
            ggml_get_unary_op(n_neg) != GGML_UNARY_OP_NEG ||
            ggml_get_unary_op(n_stp1) != GGML_UNARY_OP_STEP ||
            ggml_get_unary_op(n_gate) != GGML_UNARY_OP_SIGMOID ||
            ggml_get_unary_op(n_stp2) != GGML_UNARY_OP_STEP) {
        return false;
    }

    const int64_t D  = n_add_kv->ne[0];
    const int64_t nt = n_add_kv->ne[2];
    if (D <= 8 || D > 4096 || (D % 4) != 0 || nt <= 0) {
        return false;
    }

    // Verify exact op params across all 3 RMSNorms, dot scale, clamp, and sign scale_bias
    float eps_v = 0.0f, eps_x = 0.0f, eps_k = 0.0f;
    memcpy(&eps_v, n_vrms->op_params, sizeof(float));
    memcpy(&eps_x, n_xrms->op_params, sizeof(float));
    memcpy(&eps_k, n_krms->op_params, sizeof(float));
    if (eps_v != eps_x || eps_k != eps_x) {
        return false;
    }

    float dot_s = 0.0f, dot_b = 0.0f;
    memcpy(&dot_s, (const float *) n_dot->op_params + 0, sizeof(float));
    memcpy(&dot_b, (const float *) n_dot->op_params + 1, sizeof(float));
    if (dot_b != 0.0f || fabsf(dot_s - 1.0f / sqrtf((float) D)) > 1e-6f) {
        return false;
    }

    float clp_min = 0.0f, clp_max = 0.0f;
    memcpy(&clp_min, (const float *) n_clp->op_params + 0, sizeof(float));
    memcpy(&clp_max, (const float *) n_clp->op_params + 1, sizeof(float));
    if (clp_min != 1e-6f || !std::isinf(clp_max) || clp_max < 0.0f) {
        return false;
    }

    float sgn_s = 0.0f, sgn_b = 0.0f;
    memcpy(&sgn_s, (const float *) n_sgn->op_params + 0, sizeof(float));
    memcpy(&sgn_b, (const float *) n_sgn->op_params + 1, sizeof(float));
    if (sgn_s != -2.0f || sgn_b != 1.0f) {
        return false;
    }

    const ggml_tensor * x         = n_xrms->src[0];
    const ggml_tensor * pre_gamma = n_sig->src[0] == n_vrms ? n_sig->src[1] : n_sig->src[0];
    const ggml_tensor * egate     = n_xke->src[0] == n_xk   ? n_xke->src[1] : n_xke->src[0];
    const ggml_tensor * hc_scale  = n_sc->src[0]  == n_grep ? n_sc->src[1]  : n_sc->src[0];
    const ggml_tensor * valid_2d  = n_vsum->src[0];
    if (!x || !pre_gamma || !egate || !hc_scale || !valid_2d) {
        return false;
    }

    const ggml_tensor * val_view = n_val ? n_val->src[0] : n_vrms->src[0];
    const ggml_tensor * key_view = n_key ? n_key->src[0] : n_krms->src[0];
    const ggml_tensor * any_3d   = n_d1->src[1];
    if (!val_view || !key_view || !any_3d ||
            val_view->view_src != n_add_kv || val_view->view_offs != (size_t) (4 * D * sizeof(float)) ||
            key_view->view_src != n_add_kv || key_view->view_offs != 0 ||
            (n_val && n_vrms->src[0] != n_val) || (n_key && n_krms->src[0] != n_key) ||
            n_srep->src[0] != n_sig ||
            !((n_xk->src[0] == n_xrms && n_xk->src[1] == n_krms) || (n_xk->src[0] == n_krms && n_xk->src[1] == n_xrms)) ||
            n_sum->src[0] != n_xke || n_dot->src[0] != n_sum ||
            n_abs->src[0] != n_dot || n_clp->src[0] != n_abs || n_sqt->src[0] != n_clp ||
            n_neg->src[0] != n_dot || n_stp1->src[0] != n_neg || n_sgn->src[0] != n_stp1 ||
            !((n_ms->src[0] == n_sqt && n_ms->src[1] == n_sgn) || (n_ms->src[0] == n_sgn && n_ms->src[1] == n_sqt)) ||
            n_gate->src[0] != n_ms || n_grep->src[0] != n_gate ||
            !((n_d0->src[0] == n_srep && n_d0->src[1] == n_sc) || (n_d0->src[0] == n_sc && n_d0->src[1] == n_srep)) ||
            n_stp2->src[0] != n_vsum ||
            !(n_d1->src[0] == n_d0 && any_3d->view_src == n_stp2) ||
            !((n_out->src[0] == x && n_out->src[1] == n_d1) || (n_out->src[0] == n_d1 && n_out->src[1] == x))) {
        return false;
    }

    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != D || x->ne[1] != 4 || x->ne[2] != nt || x->ne[3] != 1 ||
            egate->type != GGML_TYPE_F32 || !ggml_is_contiguous(egate) || egate->ne[0] != D || egate->ne[1] != 4 ||
            pre_gamma->type != GGML_TYPE_F32 || !ggml_is_contiguous(pre_gamma) || pre_gamma->ne[0] != D ||
            hc_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(hc_scale) || hc_scale->ne[0] != D || hc_scale->ne[1] != 4 ||
            valid_2d->type != GGML_TYPE_F32 || !ggml_is_contiguous(valid_2d) || valid_2d->ne[1] != nt ||
            n_out->type != GGML_TYPE_F32 || !ggml_is_contiguous(n_out) || n_out->ne[0] != D || n_out->ne[1] != 4 || n_out->ne[2] != nt) {
        return false;
    }

    int cidx[36];
    enum ggml_op cops[36];
    int n_c = 0;
    for (int k = i; k <= out_idx; ++k) {
        const ggml_tensor * nd = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(nd)) {
            if (nd == val_view || nd == key_view || nd == any_3d) {
                if (n_c >= 36) return false;
                cidx[n_c] = k;
                cops[n_c] = nd->op;
                ++n_c;
            }
        } else {
            if (n_c >= 36) return false;
            cidx[n_c] = k;
            cops[n_c] = nd->op;
            ++n_c;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, cidx, n_c, cops, &out_idx, 1)) {
        return false;
    }
    if (check_data) {
        const bool in_place_x = (n_out->data == x->data && ggml_nbytes(n_out) == ggml_nbytes(x));
        if ((n_out->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                !hy4_is_aligned_16(kv_3d) ||
                !hy4_is_aligned_16(kv_b) ||
                !hy4_is_aligned_16(x) ||
                !hy4_is_aligned_16(egate) ||
                !hy4_is_aligned_16(pre_gamma) ||
                !hy4_is_aligned_16(hc_scale) ||
                !hy4_is_aligned_16(n_out) ||
                hy4_tensors_overlap(n_out, kv_3d) ||
                hy4_tensors_overlap(n_out, kv_b) ||
                hy4_tensors_overlap(n_out, egate) ||
                hy4_tensors_overlap(n_out, pre_gamma) ||
                hy4_tensors_overlap(n_out, hc_scale) ||
                hy4_tensors_overlap(n_out, valid_2d) ||
                (!in_place_x && hy4_tensors_overlap(n_out, x))) {
            return false;
        }
    }

    m.kv_3d     = kv_3d;
    m.kv_b      = kv_b;
    m.x         = x;
    m.egate     = egate;
    m.pre_gamma = pre_gamma;
    m.hc_scale  = hc_scale;
    m.valid_2d  = valid_2d;
    m.n_out     = n_out;
    m.eps       = eps_x;
    m.dot_scale = dot_s;
    m.skip      = out_idx - i;
    return true;
}

} // anonymous namespace

// -------------------------------------------------------------------------------------------------
// Public Entry Points
// -------------------------------------------------------------------------------------------------

int chonk_hy4_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cuda_ctx == nullptr || cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (node == nullptr) {
        return 0;
    }

    switch (node->op) {
        case GGML_OP_MUL: {
            // P1: Standalone HC post (1 or 2 SCALEs) + DSV4_HC_POST (6 compute ops -> 1)
            hy4_ihc_post_match pm;
            if (hy4_match_ihc_post(cgraph, i, pm, /*check_data=*/ true)) {
                launch_hy4_ihc_post_fused(*cuda_ctx, pm.cur, pm.residual,
                        pm.act.x, pm.act.scale_t, pm.act.base_t, pm.n_post,
                        pm.act.s1, pm.act.b1, pm.act.n_act == 5, pm.act.s2, pm.act.b2);
                return pm.i_post - i;
            }
            // P0: HC activation only (4 or 5 compute ops -> 1; 1-SCALE + HC_PRE falls through to upstream dsv4_hc_pre)
            hy4_hc_act_match am;
            if (hy4_match_hc_act_standalone(cgraph, i, am, /*check_data=*/ true)) {
                launch_hy4_hc_act(*cuda_ctx, am.x, am.scale_t, am.base_t, am.dst,
                        am.s1, am.b1, am.n_act == 5, am.s2, am.b2);
                return am.idx[am.n_act - 1] - i;
            }
            return 0;
        }
        case GGML_OP_CONT: {
            // P0: Indexer Q / pooled K partial NoPE + interleaved IMROPE + concat (5 -> 1)
            hy4_partial_imrope_match pm;
            if (hy4_match_partial_imrope(cgraph, i, pm, /*check_data=*/ true)) {
                launch_hy4_interleaved_imrope(*cuda_ctx, pm.v_front, pm.pos, pm.n_rope, pm.n_concat, pm.n_nope);
                return pm.skip;
            }
            // P0: Main Q/K interleaved reorder + IMROPE / MROPE / NEOX RoPE (3 -> 1)
            hy4_imrope_match rm;
            if (hy4_match_interleaved_imrope(cgraph, i, rm, /*check_data=*/ true)) {
                launch_hy4_interleaved_imrope(*cuda_ctx, rm.x, rm.pos, rm.n_rope, rm.n_rope, 0);
                return rm.skip;
            }
            return 0;
        }
        case GGML_OP_GET_ROWS: {
            // P1: Pooled lightning-indexer key aggregation + RMSNorm (9 -> 1)
            hy4_kpool_match km;
            if (hy4_match_kpool_rms_norm(cgraph, i, km, /*check_data=*/ true)) {
                launch_hy4_kpool_rms_norm(*cuda_ctx, km.k_lid, km.pool_idxs, km.ape, km.comp_norm,
                        km.rms_node, km.n_out, km.kpool);
                return 16;
            }
            return 0;
        }
        case GGML_OP_RMS_NORM: {
            // P1: Engram PLE pre-projection norm + lookup_norm + valid mask (3 -> 1, no Q8_1)
            hy4_engram_pre_match em;
            if (hy4_match_engram_norm_mask(cgraph, i, em, /*check_data=*/ true)) {
                launch_hy4_engram_norm_mask(*cuda_ctx, em.rows, em.lookup_norm, em.valid_3d, em.n_mul2, em.eps);
                return em.skip;
            }
            return 0;
        }
        case GGML_OP_ADD: {
            // P1: Engram PLE post-projection gate + residual add (25..27 -> 1)
            hy4_engram_post_match em;
            if (hy4_match_engram_gate_add(cgraph, i, em, /*check_data=*/ true)) {
                launch_hy4_engram_gate_add(*cuda_ctx, em.kv_3d, em.kv_b, em.x, em.egate,
                        em.pre_gamma, em.hc_scale, em.valid_2d, em.n_out, em.eps, em.dot_scale);
                return em.skip;
            }
            return 0;
        }
        default:
            return 0;
    }
}

void chonk_hy4_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (cgraph == nullptr || params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr || ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        switch (node->op) {
            case GGML_OP_MUL: {
                hy4_ihc_post_match pm;
                if (hy4_match_ihc_post(cgraph, i, pm, /*check_data=*/ false)) {
                    hy4_add_dep(params, pm.act.x,       pm.n_post);
                    hy4_add_dep(params, pm.act.scale_t, pm.n_post);
                    hy4_add_dep(params, pm.act.base_t,  pm.n_post);
                    hy4_add_dep(params, pm.cur,         pm.n_post);
                    i = pm.i_post;
                    break;
                }
                hy4_hc_act_match am;
                if (hy4_match_hc_act_standalone(cgraph, i, am, /*check_data=*/ false)) {
                    hy4_add_dep(params, am.x,       am.dst);
                    hy4_add_dep(params, am.scale_t, am.dst);
                    hy4_add_dep(params, am.base_t,  am.dst);
                    i = am.idx[am.n_act - 1];
                }
                break;
            }
            case GGML_OP_CONT: {
                hy4_partial_imrope_match pm;
                if (hy4_match_partial_imrope(cgraph, i, pm, /*check_data=*/ false)) {
                    hy4_add_dep(params, pm.v_front, pm.n_concat);
                    hy4_add_dep(params, pm.pos,     pm.n_concat);
                    i += pm.skip;
                    break;
                }
                hy4_imrope_match rm;
                if (hy4_match_interleaved_imrope(cgraph, i, rm, /*check_data=*/ false)) {
                    hy4_add_dep(params, rm.x,   rm.n_rope);
                    hy4_add_dep(params, rm.pos, rm.n_rope);
                    i += rm.skip;
                }
                break;
            }
            case GGML_OP_GET_ROWS: {
                hy4_kpool_match km;
                if (hy4_match_kpool_rms_norm(cgraph, i, km, /*check_data=*/ false)) {
                    hy4_add_dep(params, km.k_lid,     km.n_out);
                    hy4_add_dep(params, km.pool_idxs, km.n_out);
                    hy4_add_dep(params, km.ape,       km.n_out);
                    hy4_add_dep(params, km.comp_norm, km.n_out);
                    i += 16;
                }
                break;
            }
            case GGML_OP_RMS_NORM: {
                hy4_engram_pre_match em;
                if (hy4_match_engram_norm_mask(cgraph, i, em, /*check_data=*/ false)) {
                    hy4_add_dep(params, em.lookup_norm, em.n_mul2);
                    hy4_add_dep(params, em.valid_3d,    em.n_mul2);
                    i += em.skip;
                }
                break;
            }
            case GGML_OP_ADD: {
                hy4_engram_post_match em;
                if (hy4_match_engram_gate_add(cgraph, i, em, /*check_data=*/ false)) {
                    hy4_add_dep(params, em.kv_3d,     em.n_out);
                    hy4_add_dep(params, em.kv_b,      em.n_out);
                    hy4_add_dep(params, em.egate,     em.n_out);
                    hy4_add_dep(params, em.pre_gamma, em.n_out);
                    hy4_add_dep(params, em.hc_scale,  em.n_out);
                    hy4_add_dep(params, em.valid_2d,  em.n_out);
                    i += em.skip;
                }
                break;
            }
            default:
                break;
        }
    }
}
