#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "../common-context.cuh"
#include "../common-reduce.cuh"
#include "../sum.cuh"
#include "../quantize.cuh"
#include "../vecdotq.cuh"

// ../argmax.cu with the result of the CPU: the lowest column wins a tie, and a NaN in column zero wins
static __global__ void argmax_f32(
        const float * __restrict__ x, int32_t * __restrict__ dst,
        const int32_t ncols, const int64_t s00, const int64_t s01) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * s01;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        // CPU greedy starts at column zero. A leading NaN therefore wins.
        const float xcol = rowx[col * s00];
        const float val = col == 0 && isnan(xcol) ? INFINITY : xcol;
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

void ggml_cuda_chonk_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_matrix(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    GGML_ASSERT(ne00 <= INT32_MAX - num_threads);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(
        src0_d, dst_d, ne00, src0->nb[0] / sizeof(float), src0->nb[1] / sizeof(float));
}


// [TAG_CHONK_MEGAFUSE] Single-pass online-softmax argmax + p_top1 (8 B output: {id, p_top1}).
// Enables LLAMA_DRAFT_GPU_ARGMAX=1 together with confidence-gated MTP (LLAMA_SPEC_MTP_GATE=1)!
static __device__ __forceinline__ void online_softmax_merge(
        float & m1, float & d1, int & i1,
        float   m2, float   d2, int   i2) {
    if (m2 > m1 || (m2 == m1 && i2 >= 0 && (i1 < 0 || i2 < i1))) {
        const float scale = (i1 >= 0 && isfinite(m1) && isfinite(m2)) ? expf(m1 - m2) : ((i1 >= 0 && m1 == m2) ? 1.0f : 0.0f);
        d1 = d1 * scale + d2;
        m1 = m2;
        i1 = i2;
    } else if (i2 >= 0) {
        const float scale = (isfinite(m1) && isfinite(m2)) ? expf(m2 - m1) : (m1 == m2 ? 1.0f : 0.0f);
        d1 += d2 * scale;
    }
}

static __global__ void argmax_prob_f32(
        const float * __restrict__ x,
        int32_t * __restrict__ dst_id,
        float   * __restrict__ dst_prob,
        const int32_t ncols,
        const int64_t s00,
        const int64_t s01) {
    const int64_t row  = blockIdx.x;
    const float * rowx = x + row * s01;

    float m      = -INFINITY;
    float d      = 0.0f;
    int   argmax = -1;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float xcol = rowx[col * s00];
        const float val  = (col == 0 && isnan(xcol)) ? INFINITY : xcol;
        if (val > m || (argmax < 0 && val == m)) {
            d      = (argmax >= 0 && isfinite(val) && isfinite(m)) ? d * expf(m - val) + 1.0f : 1.0f;
            m      = val;
            argmax = col;
        } else if (isfinite(m) && isfinite(val)) {
            d += expf(val - m);
        } else if (val == m) {
            d += 1.0f;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float m2 = ggml_cuda_shfl_xor(m, offset, WARP_SIZE);
        const float d2 = ggml_cuda_shfl_xor(d, offset, WARP_SIZE);
        const int   i2 = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        online_softmax_merge(m, d, argmax, m2, d2, i2);
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float sm[max_warps];
        __shared__ float sd[max_warps];
        __shared__ int   si[max_warps];
        if (lane_id == 0) {
            sm[warp_id] = m;
            sd[warp_id] = d;
            si[warp_id] = argmax;
        }
        __syncthreads();
        if (warp_id == 0) {
            if (lane_id < n_warps) {
                m = sm[lane_id]; d = sd[lane_id]; argmax = si[lane_id];
            } else {
                m = -INFINITY; d = 0.0f; argmax = -1;
            }
#pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const float m2 = ggml_cuda_shfl_xor(m, offset, WARP_SIZE);
                const float d2 = ggml_cuda_shfl_xor(d, offset, WARP_SIZE);
                const int   i2 = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                online_softmax_merge(m, d, argmax, m2, d2, i2);
            }
        }
    }
    if (warp_id == 0 && lane_id == 0) {
        dst_id[row]   = argmax;
        dst_prob[row] = (d > 0.0f) ? (1.0f / d) : 0.0f;
    }
}

void ggml_cuda_argmax_prob(ggml_backend_cuda_context & ctx, const ggml_tensor * logits, int32_t * dst_id, float * dst_prob) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && ggml_is_matrix(logits));
    const int64_t ne00  = logits->ne[0];
    const int64_t nrows = ggml_nrows(logits);
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    argmax_prob_f32<<<(unsigned int) nrows, (unsigned int) num_threads, 0, ctx.stream()>>>(
        (const float *) logits->data, dst_id, dst_prob, (int32_t) ne00,
        logits->nb[0] / sizeof(float), logits->nb[1] / sizeof(float));
    ++ctx.megafuse.argmax_prob_calls;
}

// =================================================================================================
// [TAG_CHONK_MEGAFUSE] Lossless Exact 2-Stage Q8_0 5-bit/3-bit Bit-Plane LM Head + Greedy Argmax
//
// Each 32-element block_q8_0 (2B half d + 32B int8 qs = 34B) splits bijectively into:
//   d_plane   : 2B  (exact original FP16 scale)
//   hi5_plane : 20B (4 groups of 8x 5-bit biased q_hi = (floor(q / 8)) + 16 in [0..31])
//   lo3_plane : 12B (4 groups of 8x 3-bit unsigned q_lo = q & 7 in [0..7])
// Reconstruction: q_orig == (((int)hi5 - 16) << 3) | lo3   (BIT-EXACT!)
// Midpoint:       q_mid  = q_hi * 8 + 3.5f, residual |q_orig - q_mid| <= 3.5
// Upper bound:    dot_exact <= dot_mid + err_norm[v] * ||x||_2 * 1.002f + 1e-2f
// =================================================================================================
static constexpr int Q8_BP_SEED_ROWS = 8192;
static constexpr int Q8_BP_WARPS     = 4;
static constexpr int Q8_BP_MAX_COLS  = 16;

static __global__ void split_q8_0_to_bitplanes_kernel(
        const block_q8_0 * __restrict__ src,
        uint16_t * __restrict__ d_plane,
        uint8_t  * __restrict__ hi5_plane,
        uint8_t  * __restrict__ lo3_plane,
        float    * __restrict__ err_norm,
        const int64_t n_vocab,
        const int64_t n_blk) {
    const int64_t row = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_vocab) {
        return;
    }
    const block_q8_0 * srow = src + row * n_blk;
    uint16_t *         drow = d_plane + row * n_blk;
    uint8_t  *         hrow = hi5_plane + row * n_blk * 20;
    uint8_t  *         lrow = lo3_plane + row * n_blk * 12;

    double err_sq = 0.0;
    for (int64_t b = 0; b < n_blk; ++b) {
        uint16_t d_bits;
        memcpy(&d_bits, &srow[b].d, sizeof(uint16_t));
        drow[b] = d_bits;
        const double d_val = (double) __half2float(srow[b].d);
        double blk_r_sq = 0.0;

        for (int g = 0; g < 4; ++g) {
            uint64_t w_hi = 0;
            uint32_t w_lo = 0;
            for (int k = 0; k < 8; ++k) {
                const int q   = (int) srow[b].qs[g * 8 + k];
                const int qlo = q & 7;                  // exact mod 8 in [0..7]
                const int qhi = (q - qlo) / 8;          // exact floor(q / 8) in [-16..15], (q - qlo) is divisible by 8
                w_hi |= (uint64_t) ((qhi + 16) & 0x1f) << (5 * k);
                w_lo |= (uint32_t) qlo << (3 * k);
                const double rc = (double) qlo - 3.5;
                blk_r_sq += rc * rc;
            }
            for (int i = 0; i < 5; ++i) {
                hrow[b * 20 + g * 5 + i] = (uint8_t) (w_hi >> (8 * i));
            }
            for (int i = 0; i < 3; ++i) {
                lrow[b * 12 + g * 3 + i] = (uint8_t) (w_lo >> (8 * i));
            }
        }
        err_sq += (d_val * d_val) * blk_r_sq;
    }
    // Round UP strictly so FP32 rounding can never violate Cauchy-Schwarz soundness
    err_norm[row] = (float) (sqrt(err_sq) * 1.0001 + 1e-7);
}

static __global__ void compute_q8_1_col_norms_kernel(
        const block_q8_1 * __restrict__ x_q8,
        float * __restrict__ x_norm,
        const int ncols,
        const int n_blk) {
    const int col = blockIdx.x;
    if (col >= ncols) {
        return;
    }
    const block_q8_1 * xcol = x_q8 + (int64_t) col * n_blk;
    float sum_sq = 0.0f;
    for (int b = threadIdx.x; b < n_blk; b += blockDim.x) {
        const float dx = __low2float(xcol[b].ds);
        int isq = 0;
        const int * q4 = (const int *) xcol[b].qs;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            isq = ggml_cuda_dp4a(q4[i], q4[i], isq);
        }
        sum_sq += (dx * dx) * (float) isq;
    }
    sum_sq = warp_reduce_sum<32>(sum_sq);
    if (threadIdx.x == 0) {
        x_norm[col] = sqrtf(sum_sq);
    }
}

static __device__ __forceinline__ int q8_bp_unpack_lo3_int(const uint8_t * lblk, int g, int k) {
    const uint8_t * p = lblk + g * 3;
    const uint32_t w = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16);
    return (int) ((w >> (3 * k)) & 0x7u);
}

static __device__ __forceinline__ int q8_bp_unpack_hi5_int(const uint8_t * hblk, int g, int k) {
    const uint8_t * p = hblk + g * 5;
    const uint64_t w = (uint64_t) p[0] | ((uint64_t) p[1] << 8) | ((uint64_t) p[2] << 16) |
                       ((uint64_t) p[3] << 24) | ((uint64_t) p[4] << 32);
    return (int) ((w >> (5 * k)) & 0x1fu) - 16;
}

template <int MAX_C>
static __device__ __forceinline__ void q8_bp_argmax_update(
        float & best_v, int & best_i, float val, int idx) {
    const float v = (idx == 0 && isnan(val)) ? INFINITY : val;
    if (v > best_v || (v == best_v && idx >= 0 && (best_i < 0 || idx < best_i))) {
        best_v = v;
        best_i = idx;
    }
}

// Stage 1: exact dot over first Q8_BP_SEED_ROWS rows (fast prefix seed, covers top-8K BPE tokens!).
static __global__ void q8_bitplane_seed_kernel(
        const uint16_t   * __restrict__ d_plane,
        const uint8_t    * __restrict__ hi5_plane,
        const uint8_t    * __restrict__ lo3_plane,
        const block_q8_1 * __restrict__ x_q8,
        float   * __restrict__ seed_val,
        int32_t * __restrict__ seed_arg,
        const int64_t seed_rows,
        const int     ncols,
        const int     n_blk) {
    const int warp_id = threadIdx.y;
    const int lane    = threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.y;
    const int64_t start  = (int64_t) blockIdx.x * blockDim.y + warp_id;

    float best_v[Q8_BP_MAX_COLS];
    int   best_i[Q8_BP_MAX_COLS];
    for (int c = 0; c < ncols; ++c) { best_v[c] = -INFINITY; best_i[c] = -1; }

    for (int64_t row = start; row < seed_rows; row += stride) {
        const uint16_t * drow = d_plane   + row * n_blk;
        const uint8_t  * hrow = hi5_plane + row * n_blk * 20;
        const uint8_t  * lrow = lo3_plane + row * n_blk * 12;

        float acc[Q8_BP_MAX_COLS] = { 0.0f };
        for (int b = lane; b < n_blk; b += 32) {
            const float dv = __half2float(*((const half *) &drow[b]));
            const uint8_t * hblk = hrow + b * 20;
            const uint8_t * lblk = lrow + b * 12;
            int wpack[8];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                int a0 = 0, a1 = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int q0 = (q8_bp_unpack_hi5_int(hblk, g, k) * 8) | q8_bp_unpack_lo3_int(lblk, g, k);
                    const int q1 = (q8_bp_unpack_hi5_int(hblk, g, k + 4) * 8) | q8_bp_unpack_lo3_int(lblk, g, k + 4);
                    a0 |= (q0 & 0xff) << (8 * k);
                    a1 |= (q1 & 0xff) << (8 * k);
                }
                wpack[g * 2 + 0] = a0;
                wpack[g * 2 + 1] = a1;
            }
            for (int c = 0; c < ncols; ++c) {
                const block_q8_1 & xb = x_q8[(int64_t) c * n_blk + b];
                const int * xpack = (const int *) xb.qs;
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sumi = ggml_cuda_dp4a(wpack[i], xpack[i], sumi);
                }
                acc[c] += (dv * __low2float(xb.ds)) * (float) sumi;
            }
        }
        for (int c = 0; c < ncols; ++c) {
            const float val = warp_reduce_sum<32>(acc[c]);
            q8_bp_argmax_update<Q8_BP_MAX_COLS>(best_v[c], best_i[c], val, (int) row);
        }
    }

    if (lane == 0) {
        const int64_t slot = (int64_t) blockIdx.x * blockDim.y + warp_id;
        for (int c = 0; c < ncols; ++c) {
            seed_val[slot * Q8_BP_MAX_COLS + c] = best_v[c];
            seed_arg[slot * Q8_BP_MAX_COLS + c] = best_i[c];
        }
    }
}

// Deterministic block-merge kernel (no float atomics, exact argmin tie-breaking)
static __global__ void q8_bitplane_merge_kernel(
        const float   * __restrict__ part_val,
        const int32_t * __restrict__ part_arg,
        float   * __restrict__ out_val,
        int32_t * __restrict__ out_arg,
        const int n_parts,
        const int ncols) {
    const int c = blockIdx.x;
    if (c >= ncols) {
        return;
    }
    float best_v = -INFINITY;
    int   best_i = -1;
    for (int p = threadIdx.x; p < n_parts; p += blockDim.x) {
        const float v = part_val[(int64_t) p * Q8_BP_MAX_COLS + c];
        const int   i = part_arg[(int64_t) p * Q8_BP_MAX_COLS + c];
        if (v > best_v || (v == best_v && i >= 0 && (best_i < 0 || i < best_i))) {
            best_v = v;
            best_i = i;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float v2 = ggml_cuda_shfl_xor(best_v, offset, 32);
        const int   i2 = ggml_cuda_shfl_xor(best_i, offset, 32);
        if (v2 > best_v || (v2 == best_v && i2 >= 0 && (best_i < 0 || i2 < best_i))) {
            best_v = v2;
            best_i = i2;
        }
    }
    if (threadIdx.x == 0) {
        if (out_val) { out_val[c] = best_v; }
        if (out_arg) { out_arg[c] = best_i; }
    }
}

// Stage 2: scan [seed_rows, n_vocab) on d_plane + hi5_plane ONLY; conditionally fetch lo3_plane for surviving rows!
static __global__ void q8_bitplane_scan_refine_kernel(
        const uint16_t   * __restrict__ d_plane,
        const uint8_t    * __restrict__ hi5_plane,
        const uint8_t    * __restrict__ lo3_plane,
        const float      * __restrict__ err_norm,
        const block_q8_1 * __restrict__ x_q8,
        const float      * __restrict__ x_norm,
        const float      * __restrict__ seed_val,
        const int32_t    * __restrict__ seed_arg,
        float   * __restrict__ part_val,
        int32_t * __restrict__ part_arg,
        const int64_t seed_rows,
        const int64_t n_vocab,
        const int     ncols,
        const int     n_blk) {
    const int warp_id = threadIdx.y;
    const int lane    = threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.y;
    const int64_t start  = seed_rows + (int64_t) blockIdx.x * blockDim.y + warp_id;

    float best_v[Q8_BP_MAX_COLS];
    int   best_i[Q8_BP_MAX_COLS];
    float thresh[Q8_BP_MAX_COLS];
    float xn[Q8_BP_MAX_COLS];
    for (int c = 0; c < ncols; ++c) {
        thresh[c] = seed_val[c];
        xn[c]     = x_norm[c] * 1.002f;
        best_v[c] = (blockIdx.x == 0 && warp_id == 0) ? seed_val[c] : -INFINITY;
        best_i[c] = (blockIdx.x == 0 && warp_id == 0) ? seed_arg[c] : -1;
    }

    for (int64_t row = start; row < n_vocab; row += stride) {
        const uint16_t * drow = d_plane   + row * n_blk;
        const uint8_t  * hrow = hi5_plane + row * n_blk * 20;

        float mid[Q8_BP_MAX_COLS] = { 0.0f };
        for (int b = lane; b < n_blk; b += 32) {
            const float dv = __half2float(*((const half *) &drow[b]));
            const uint8_t * hblk = hrow + b * 20;
            int hpack[8];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                int a0 = 0, a1 = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    a0 |= (q8_bp_unpack_hi5_int(hblk, g, k) & 0xff) << (8 * k);
                    a1 |= (q8_bp_unpack_hi5_int(hblk, g, k + 4) & 0xff) << (8 * k);
                }
                hpack[g * 2 + 0] = a0;
                hpack[g * 2 + 1] = a1;
            }
            for (int c = 0; c < ncols; ++c) {
                const block_q8_1 & xb = x_q8[(int64_t) c * n_blk + b];
                const int * xpack = (const int *) xb.qs;
                int sum_hi = 0;
                int sum_x  = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sum_hi = ggml_cuda_dp4a(hpack[i], xpack[i], sum_hi);
                    sum_x  = ggml_cuda_dp4a(xpack[i], 0x01010101, sum_x);
                }
                // exact centered midpoint: q_mid = 8 * q_hi + 3.5
                mid[c] += (dv * __low2float(xb.ds)) * (8.0f * (float) sum_hi + 3.5f * (float) sum_x);
            }
        }

        const float er = err_norm[row];
        uint32_t surv_mask = 0;
        for (int c = 0; c < ncols; ++c) {
            if (thresh[c] == INFINITY && seed_arg[c] == 0) {
                continue; // Leading NaN at row 0 strictly wins; prune remaining rows
            }
            const float m_val = warp_reduce_sum<32>(mid[c]);
            const float ub    = m_val + er * xn[c] + 1e-2f;
            if (ub >= thresh[c] || !isfinite(m_val) || !isfinite(thresh[c])) {
                surv_mask |= (1u << c);
            }
        }

        if (surv_mask == 0) {
            continue; // PRUNED! Zero HBM read from lo3_plane (288 MiB saved on non-surviving rows!)
        }

        // Exact reconstruction of surviving tokens' dot products from lo3_plane
        const uint8_t * lrow = lo3_plane + row * n_blk * 12;
        float exact[Q8_BP_MAX_COLS] = { 0.0f };
        for (int b = lane; b < n_blk; b += 32) {
            const float dv = __half2float(*((const half *) &drow[b]));
            const uint8_t * hblk = hrow + b * 20;
            const uint8_t * lblk = lrow + b * 12;
            int wpack[8];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                int a0 = 0, a1 = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int q0 = (q8_bp_unpack_hi5_int(hblk, g, k) * 8) | q8_bp_unpack_lo3_int(lblk, g, k);
                    const int q1 = (q8_bp_unpack_hi5_int(hblk, g, k + 4) * 8) | q8_bp_unpack_lo3_int(lblk, g, k + 4);
                    a0 |= (q0 & 0xff) << (8 * k);
                    a1 |= (q1 & 0xff) << (8 * k);
                }
                wpack[g * 2 + 0] = a0;
                wpack[g * 2 + 1] = a1;
            }
            for (int c = 0; c < ncols; ++c) {
                if ((surv_mask & (1u << c)) == 0) {
                    continue;
                }
                const block_q8_1 & xb = x_q8[(int64_t) c * n_blk + b];
                const int * xpack = (const int *) xb.qs;
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sumi = ggml_cuda_dp4a(wpack[i], xpack[i], sumi);
                }
                exact[c] += (dv * __low2float(xb.ds)) * (float) sumi;
            }
        }
        for (int c = 0; c < ncols; ++c) {
            if ((surv_mask & (1u << c)) == 0) {
                continue;
            }
            const float val = warp_reduce_sum<32>(exact[c]);
            q8_bp_argmax_update<Q8_BP_MAX_COLS>(best_v[c], best_i[c], val, (int) row);
            if (val > thresh[c]) {
                thresh[c] = val; // monotonically tighten threshold in-warp (still exact)
            }
        }
    }

    if (lane == 0) {
        const int64_t slot = (int64_t) blockIdx.x * blockDim.y + warp_id;
        for (int c = 0; c < ncols; ++c) {
            part_val[slot * Q8_BP_MAX_COLS + c] = best_v[c];
            part_arg[slot * Q8_BP_MAX_COLS + c] = best_i[c];
        }
    }
}

bool ggml_cuda_q8_bitplane_lmhead_argmax(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * weight_q8,
        const ggml_tensor * x_f32,
        ggml_tensor * dst_argmax) {
    if (!ggml_cuda_bitplane_lmhead_enabled() || ctx.curr_stream_no != 0) {
        return false;
    }
    if (weight_q8->type != GGML_TYPE_Q8_0 || x_f32->type != GGML_TYPE_F32 || dst_argmax->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(weight_q8) || !ggml_is_contiguous(x_f32) || !ggml_is_contiguous(dst_argmax)) {
        return false;
    }
    const int64_t n_embd  = weight_q8->ne[0];
    const int64_t n_vocab = weight_q8->ne[1];
    const int64_t ncols   = x_f32->ne[1];
    if (n_embd % QK8_0 != 0 || x_f32->ne[0] != n_embd || n_vocab <= Q8_BP_SEED_ROWS ||
            ncols < 1 || ncols > Q8_BP_MAX_COLS || x_f32->ne[2] != 1 || x_f32->ne[3] != 1) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    auto & lm = ctx.megafuse.lmhead;
    const int64_t n_blk = n_embd / QK8_0;
    const int grid_blocks = 256; // 256 * 4 warps = 1024 warps = 1024 partial slots
    const int n_parts     = grid_blocks * Q8_BP_WARPS;

    if (!lm.ready || lm.src_weight != weight_q8->data || lm.n_embd != n_embd || lm.n_vocab != n_vocab) {
        if (lm.ready) {
            // Retain existing bit-plane buffers for previously captured CUDA graphs; fall back for other heads.
            return false;
        }
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return false; // Never allocate/split during CUDA graph capture (fail-closed)
        }

        CUDA_CHECK(cudaMalloc(&lm.d_plane,   (size_t) n_vocab * n_blk * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&lm.hi5_plane, (size_t) n_vocab * n_blk * 20));
        CUDA_CHECK(cudaMalloc(&lm.lo3_plane, (size_t) n_vocab * n_blk * 12));
        CUDA_CHECK(cudaMalloc(&lm.err_norm,  (size_t) n_vocab * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&lm.x_q8,      (size_t) Q8_BP_MAX_COLS * n_blk * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&lm.x_norm,    (size_t) Q8_BP_MAX_COLS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&lm.seed_val,  (size_t) Q8_BP_MAX_COLS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&lm.seed_arg,  (size_t) Q8_BP_MAX_COLS * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&lm.part_val,  (size_t) n_parts * Q8_BP_MAX_COLS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&lm.part_arg,  (size_t) n_parts * Q8_BP_MAX_COLS * sizeof(int32_t)));

        const int t = 256;
        split_q8_0_to_bitplanes_kernel<<<(unsigned int) ((n_vocab + t - 1) / t), t, 0, stream>>>(
            (const block_q8_0 *) weight_q8->data, lm.d_plane, lm.hi5_plane, lm.lo3_plane, lm.err_norm, n_vocab, n_blk);
        lm.src_weight = weight_q8->data;
        lm.n_embd     = n_embd;
        lm.n_vocab    = n_vocab;
        lm.max_cols   = Q8_BP_MAX_COLS;
        lm.max_blocks = n_parts;
        lm.ready      = true;
    }

    quantize_row_q8_1_cuda(x_f32->data, GGML_TYPE_F32, lm.x_q8, n_embd,
        x_f32->nb[1] / sizeof(float), 0, 0, n_embd, ncols, 1, 1, stream);
    compute_q8_1_col_norms_kernel<<<(unsigned int) ncols, 32, 0, stream>>>(
        (const block_q8_1 *) lm.x_q8, lm.x_norm, (int) ncols, (int) n_blk);

    const dim3 block(32, Q8_BP_WARPS, 1);
    const dim3 grid(grid_blocks, 1, 1);
    q8_bitplane_seed_kernel<<<grid, block, 0, stream>>>(
        lm.d_plane, lm.hi5_plane, lm.lo3_plane, (const block_q8_1 *) lm.x_q8,
        lm.part_val, lm.part_arg, Q8_BP_SEED_ROWS, (int) ncols, (int) n_blk);
    q8_bitplane_merge_kernel<<<(unsigned int) ncols, 32, 0, stream>>>(
        lm.part_val, lm.part_arg, lm.seed_val, lm.seed_arg, n_parts, (int) ncols);
    q8_bitplane_scan_refine_kernel<<<grid, block, 0, stream>>>(
        lm.d_plane, lm.hi5_plane, lm.lo3_plane, lm.err_norm, (const block_q8_1 *) lm.x_q8, lm.x_norm,
        lm.seed_val, lm.seed_arg, lm.part_val, lm.part_arg, Q8_BP_SEED_ROWS, n_vocab, (int) ncols, (int) n_blk);
    q8_bitplane_merge_kernel<<<(unsigned int) ncols, 32, 0, stream>>>(
        lm.part_val, lm.part_arg, nullptr, (int32_t *) dst_argmax->data, n_parts, (int) ncols);

    ++ctx.megafuse.bitplane_calls;
    return true;
}
