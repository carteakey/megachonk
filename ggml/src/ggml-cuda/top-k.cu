#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"
#include "chonk-prefill.cuh"
#include "../chonk-pp.h"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

static inline bool chonk_nova_flag_qsa_topk_fast() {
    static const bool cached = chonk_nova_env_flag_impl("CHONK_NOVA_QSA_TOPK_FAST", true);
    return cached;
}

static inline bool chonk_nova_flag_topk_smallk() {
    static const bool cached = chonk_nova_env_flag_impl("CHONK_NOVA_TOPK_SMALLK", true);
    return cached;
}

// 2-stage single-pass exact top-k for wide vocab (65K < ncols <= 262144) & small k (<= 32), e.g. DFlash-2 248K top-16.
// Replaces 10 multi-block radix launches (5x global reads) with 2 launches (1x global read), 0-ULP exact lowest-col tie breaking.
template <int BLOCK_SIZE = 512, int N_CHUNKS = 32, int MAX_R = 16>
__launch_bounds__(BLOCK_SIZE, 1)
static __global__ void top_k_smallk_stage1_kernel(
        const float * __restrict__ src,
        uint32_t    * __restrict__ cand_keys,
        int32_t     * __restrict__ cand_cols,
        const int ncols,
        const int k) {
    constexpr int NBINS     = 256;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;

    const int chunk = blockIdx.x;
    const int row   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid / warp_size;
    const int lane  = tid % warp_size;

    const int chunk_size = (ncols + N_CHUNKS - 1) / N_CHUNKS;
    const int c_beg      = chunk * chunk_size;
    const int c_end      = min(c_beg + chunk_size, ncols);

    const float * row_src = src + (size_t) row * ncols;
    uint32_t    * out_k   = cand_keys + ((size_t) row * N_CHUNKS + chunk) * k;
    int32_t     * out_c   = cand_cols + ((size_t) row * N_CHUNKS + chunk) * k;

    uint32_t r_keys[MAX_R];
    int r_cnt = 0;
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        const int col = c_beg + r * BLOCK_SIZE + tid;
        if (col < c_end) {
            r_keys[r] = top_k_float_to_ordered(row_src[col]);
            r_cnt = r + 1;
        }
    }

    __shared__ int32_t  s_hist[NBINS];
    __shared__ int32_t  s_warp_ties[nwarps];
    __shared__ int32_t  s_greater_count;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int32_t  s_rank;

    if (tid == 0) {
        s_prefix = 0;
        s_prefix_mask = 0;
        s_rank = k;
        s_greater_count = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < NBINS) {
            s_hist[tid] = 0;
        }
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t pmask  = s_prefix_mask;
        for (int r = 0; r < r_cnt; ++r) {
            const uint32_t key = r_keys[r];
            if ((key & pmask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 255], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int bin = NBINS - 1;
            int r   = s_rank;
            while (bin > 0 && s_hist[bin] < r) {
                r -= s_hist[bin--];
            }
            s_rank = r;
            s_prefix |= (uint32_t) bin << shift;
            s_prefix_mask |= 255u << shift;
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const int      rank      = s_rank;

    for (int r = 0; r < r_cnt; ++r) {
        if (r_keys[r] > threshold) {
            const int pos = atomicAdd(&s_greater_count, 1);
            out_k[pos] = r_keys[r];
            out_c[pos] = c_beg + r * BLOCK_SIZE + tid;
        }
    }

    // Exact lowest-col tie selection across ascending r slices
    int ties_written = 0;
    for (int r = 0; r < MAX_R && ties_written < rank; ++r) {
        const int  col    = c_beg + r * BLOCK_SIZE + tid;
        const bool is_tie = (r < r_cnt) && (r_keys[r] == threshold);
        const ggml_cuda_thread_mask_t mask = ggml_cuda_ballot(is_tie);
        const int w_cnt = ggml_cuda_popc(mask);
        if (lane == 0) {
            s_warp_ties[warp] = w_cnt;
        }
        __syncthreads();

        int w_base = 0;
        for (int w = 0; w < warp; ++w) {
            w_base += s_warp_ties[w];
        }
        int total_r = w_base;
        for (int w = warp; w < nwarps; ++w) {
            total_r += s_warp_ties[w];
        }
        if (is_tie) {
            const int local = ggml_cuda_popc(mask & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
            const int tpos  = ties_written + w_base + local;
            if (tpos < rank) {
                out_k[k - rank + tpos] = threshold;
                out_c[k - rank + tpos] = col;
            }
        }
        ties_written += total_r;
        __syncthreads();
    }
}

template <int BLOCK_SIZE = 512, int N_CHUNKS = 32>
__launch_bounds__(BLOCK_SIZE, 1)
static __global__ void top_k_smallk_stage2_kernel(
        const uint32_t * __restrict__ cand_keys,
        const int32_t  * __restrict__ cand_cols,
        int32_t        * __restrict__ dst,
        const int k) {
    constexpr int NBINS = 256;
    const int row    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int n_cand = N_CHUNKS * k; // <= 1024

    const uint32_t * in_k    = cand_keys + (size_t) row * n_cand;
    const int32_t  * in_c    = cand_cols + (size_t) row * n_cand;
    int32_t        * row_dst = dst       + (size_t) row * k;

    uint32_t r_k[2];
    int32_t  r_c[2];
    int r_cnt = 0;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int idx = r * BLOCK_SIZE + tid;
        if (idx < n_cand) {
            r_k[r] = in_k[idx];
            r_c[r] = in_c[idx];
            r_cnt = r + 1;
        }
    }

    __shared__ int32_t  s_hist[NBINS];
    __shared__ int32_t  s_tie_cols[1024];
    __shared__ int32_t  s_greater_count;
    __shared__ int32_t  s_tie_count;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int32_t  s_rank;

    if (tid == 0) {
        s_prefix = 0;
        s_prefix_mask = 0;
        s_rank = k;
        s_greater_count = 0;
        s_tie_count = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < NBINS) {
            s_hist[tid] = 0;
        }
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t pmask  = s_prefix_mask;
        for (int r = 0; r < r_cnt; ++r) {
            if ((r_k[r] & pmask) == prefix) {
                atomicAdd(&s_hist[(r_k[r] >> shift) & 255], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int bin = NBINS - 1;
            int r   = s_rank;
            while (bin > 0 && s_hist[bin] < r) {
                r -= s_hist[bin--];
            }
            s_rank = r;
            s_prefix |= (uint32_t) bin << shift;
            s_prefix_mask |= 255u << shift;
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const int      rank      = s_rank;

    for (int r = 0; r < r_cnt; ++r) {
        if (r_k[r] > threshold) {
            const int pos = atomicAdd(&s_greater_count, 1);
            row_dst[pos] = r_c[r];
        } else if (r_k[r] == threshold) {
            const int tpos = atomicAdd(&s_tie_count, 1);
            s_tie_cols[tpos] = r_c[r];
        }
    }
    __syncthreads();

    const int n_ties = s_tie_count;
    if (n_ties == rank) {
        for (int i = tid; i < n_ties; i += BLOCK_SIZE) {
            row_dst[k - rank + i] = s_tie_cols[i];
        }
    } else if (n_ties > 0) {
        for (int i = tid; i < n_ties; i += BLOCK_SIZE) {
            const int my_c = s_tie_cols[i];
            int smaller = 0;
            for (int j = 0; j < n_ties; ++j) {
                if (s_tie_cols[j] < my_c) {
                    ++smaller;
                }
            }
            if (smaller < rank) {
                row_dst[k - rank + smaller] = my_c;
            }
        }
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// One CTA per lightning-indexer row. Keep the stock radix partition, but
// assign offsets in column order instead of racing on greater_count.
template<bool two_pass>
static __global__ void __launch_bounds__(256, two_pass ? 1 : 4) top_k_dsa_radix(
        const float * __restrict__ src, int * __restrict__ dst, int ncols, int k) {
    using namespace chonk_dsa;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    src += size_t(blockIdx.x)*ncols;
    dst += size_t(blockIdx.x)*k;

    __shared__ int hist[2048];
    __shared__ int totals[8];
    __shared__ int equal[8];
    __shared__ boundary selected;
    boundary b{0, k};

    // Cache the threshold bin only. Oversized bins continue the original radix path.
    constexpr int capacity = 3072;
    __shared__ uint2 candidates[two_pass ? capacity : 1];
    __shared__ unsigned greater_bits[two_pass ? 65536/32 : 1];
    __shared__ int cursor;
    int cached = 0;

#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const digit d(pass);
        for (int i = tid; i < d.bins; i += 256) {
            hist[i] = 0;
        }
        __syncthreads();
        for (int col = tid; col < (cached ? cached : ncols); col += 256) {
            const uint32_t key = cached ? candidates[col].x : ordered(__float_as_uint(src[col]));
            if (d.matches(key, b.key)) {
                atomicAdd(&hist[d.bin(key)], 1);
            }
        }
        __syncthreads();

        const int count = d.count(hist, tid);
        int sum = count;
#pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            const int left = __shfl_up_sync(0xffffffffu, sum, step);
            if (lane >= step) {
                sum += left;
            }
        }
        if (lane == 31) {
            totals[warp] = sum;
        }
        __syncthreads();
        int before = sum - count;
        for (int w = 0; w < warp; ++w) {
            before += totals[w];
        }
        if (before < b.rank && before + count >= b.rank) {
            selected = d.select(hist, tid, b, before);
        }
        __syncthreads();
        b = selected;
        if (two_pass && pass == 0) {
            const int size = hist[d.bin(b.key)];
            if (size <= capacity) {
                cached = size;
                if (tid == 0) { cursor = 0; }
                __syncthreads();
                // Second and last score read. Record higher bins with one ballot per word.
                for (int tile = warp*32; tile < ncols; tile += 256) {
                    const int col = tile + lane;
                    const uint32_t key = col < ncols ? ordered(__float_as_uint(src[col])) : 0;
                    const unsigned gt = __ballot_sync(0xffffffffu, col < ncols && d.bin(key) > d.bin(b.key));
                    if (lane == 0) { greater_bits[tile/32] = gt; }
                    if (col < ncols && d.bin(key) == d.bin(b.key)) {
                        candidates[atomicAdd(&cursor, 1)] = make_uint2(key, col);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (cached) {
        // The final histogram is dead. Reuse it as an exact-tie bitmap.
        unsigned * ties = reinterpret_cast<unsigned *>(hist);
        const int words = (ncols + 31)/32;
        for (int i = tid; i < words; i += 256) { ties[i] = 0; }
        __syncthreads();
        for (int i = tid; i < cached; i += 256) {
            const uint2 c = candidates[i];
            if (c.x >= b.key) {
                atomicOr((c.x == b.key ? ties : greater_bits) + c.y/32, 1u << (c.y % 32));
            }
        }
        __syncthreads();
        compact(greater_bits, words, dst, k - b.rank, totals);
        compact(ties, words, dst + k - b.rank, b.rank, totals);
        return;
    }

    const int span = warp_span(ncols);
    const int begin = warp*span;
    const int end = min(begin + span, ncols);
    int gt = 0, eq = 0;
    for (int col = begin + lane; col < end; col += 32) {
        const uint32_t key = ordered(__float_as_uint(src[col]));
        gt += key > b.key;
        eq += key == b.key;
    }
    gt = warp_reduce_sum<32>(gt);
    eq = warp_reduce_sum<32>(eq);
    if (lane == 0) {
        totals[warp] = gt;
        equal[warp] = eq;
    }
    __syncthreads();
    gt = 0;
    eq = k - b.rank;
    for (int w = 0; w < warp; ++w) {
        gt += totals[w];
        eq += equal[w];
    }
    const unsigned lower = (1u << lane) - 1;
    for (int tile = begin; tile < end; tile += 32) {
        const int col = tile + lane;
        const uint32_t key = col < end ? ordered(__float_as_uint(src[col])) : 0;
        const unsigned greater = __ballot_sync(0xffffffffu, col < end && key > b.key);
        const unsigned ties    = __ballot_sync(0xffffffffu, col < end && key == b.key);
        const int pos = eq + __popc(ties & lower);
        if (col < end && key > b.key) {
            dst[gt + __popc(greater & lower)] = col;
        } else if (col < end && key == b.key && pos < k) {
            dst[pos] = col;
        }
        gt += __popc(greater);
        eq += __popc(ties);
    }
}
#endif

// NOVA-8 single-launch in-block 4-pass radix top-k (eliminates 9 of 10 kernel launches per QSA layer: 100 -> 10/step)
// Preserves exact top-k index-set equality including lowest-col tie breaking.
template <int BLOCK_SIZE = 512, int RADIX_BITS = 8>
__launch_bounds__(BLOCK_SIZE, 1)
static __global__ void top_k_fused_inblock_kernel(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int ncols,
        const int k) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;

    const float * row_src = src + (size_t) row * ncols;
    int         * row_dst = dst + (size_t) row * k;

    __shared__ int32_t  s_hist[NBINS];
    __shared__ int32_t  s_warp_ties[nwarps];
    __shared__ int32_t  s_greater_count;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int32_t  s_rank;

    if (tid == 0) {
        s_prefix = 0;
        s_prefix_mask = 0;
        s_rank = k;
        s_greater_count = 0;
    }
    __syncthreads();

    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        if (tid < NBINS) {
            s_hist[tid] = 0;
        }
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t pmask  = s_prefix_mask;
        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if ((key & pmask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int bin = NBINS - 1;
            int r   = s_rank;
            while (bin > 0 && s_hist[bin] < r) {
                r -= s_hist[bin--];
            }
            s_rank = r;
            s_prefix |= (uint32_t) bin << shift;
            s_prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const int      rank      = s_rank;

    const int warp_cols  = ((ncols + nwarps - 1) / nwarps + warp_size - 1) & ~(warp_size - 1);
    const int warp_begin = warp * warp_cols;
    const int warp_end   = min(warp_begin + warp_cols, ncols);

    int nties = 0;
    for (int col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&s_greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        s_warp_ties[warp] = nties;
    }
    __syncthreads();

    int pos = 0;
    for (int w = 0; w < warp; ++w) {
        pos += s_warp_ties[w];
    }
    if (pos < rank && nties > 0) {
        const int pos_end = min(pos + nties, rank);
        for (int tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
            const int  col    = tile + lane;
            const bool is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;
            const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
            const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
            if (is_tie && tie_pos < pos_end) {
                row_dst[k - rank + tie_pos] = col;
            }
            pos += ggml_cuda_popc(ties);
        }
    }
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();
    chonk_timing::scope timer(chonk_timing::topk, stream);

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool dsa_radix = [] {
        const char * flag = std::getenv("CHONK_DSA_RADIX_TOPK");
        return !flag || std::strcmp(flag, "0") != 0;
    }();
    if (dsa_radix && src0->op == GGML_OP_LIGHTNING_INDEXER && nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
            nrows <= INT32_MAX && ncols >= 2048 && ncols <= 65536 && k > 0 && k <= 2048) {
        static const bool two_pass = chonk_pp::opt_in("CHONK_DSA_RADIX_TOPK_2PASS");
        const auto kernel = two_pass ? top_k_dsa_radix<true> : top_k_dsa_radix<false>;
        kernel<<<(unsigned) nrows, 256, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif

    if (chonk_nova_flag_qsa_topk_fast() &&
            k > 0 && k <= 512 && ncols >= 2048 && ncols <= 65536 && nrows > 0) {
        top_k_fused_inblock_kernel<512, 8><<<(unsigned) nrows, 512, 0, stream>>>(
            src0_d, dst_d, (int) ncols, (int) k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (chonk_nova_flag_topk_smallk() &&
            k > 0 && k <= 32 && ncols > 65536 && ncols <= 262144 && nrows >= 1 && nrows <= 16) {
        constexpr int N_CHUNKS = 32;
        const size_t n_cand_total = (size_t) nrows * N_CHUNKS * (size_t) k;
        ggml_cuda_pool_alloc<uint32_t> cand_keys(pool, n_cand_total);
        ggml_cuda_pool_alloc<int32_t>  cand_cols(pool, n_cand_total);
        top_k_smallk_stage1_kernel<512, N_CHUNKS, 16><<<dim3(N_CHUNKS, (unsigned) nrows), 512, 0, stream>>>(
            src0_d, cand_keys.get(), cand_cols.get(), (int) ncols, (int) k);
        top_k_smallk_stage2_kernel<512, N_CHUNKS><<<(unsigned) nrows, 512, 0, stream>>>(
            cand_keys.get(), cand_cols.get(), dst_d, (int) k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
