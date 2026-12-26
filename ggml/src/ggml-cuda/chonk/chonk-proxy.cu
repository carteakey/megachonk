#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define CHONK_PP_PROXY
#endif
#include "../common-context.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-chonk-pp.h"

namespace chonk_proxy {
constexpr int threads = 256, warps = threads/32, tile = 128, max_width = 4096;

__device__ __forceinline__ float sum32(float v) {
    for (int d = 16; d; d /= 2) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}

__device__ __forceinline__ int dot4(int a, int b, int acc) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, acc);
#else
    for (int i = 0; i < 4; ++i) acc += int8_t(a >> (8*i))*int8_t(b >> (8*i));
    return acc;
#endif
}

// Recent rows change with the request. Pack them in registers, without mutating model state.
template<class Block>
__device__ float recent_dot(const Block * row, int lane, const int * qx, const float * dx, int groups) {
    float score = 0;
    for (int g = 0; g < groups; ++g) {
        float w[8], energy = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            w[i] = weight(row, g*group+lane*8+i);
            energy += w[i]*w[i];
        }
        energy = sum32(energy);
        const float threshold = sqrtf(energy/group);
        int dp = 0, norm = 0;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            unsigned word = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = w[4*k+j];
                const int q = (v < 0 ? -1 : 1)*(fabsf(v) > threshold ? 3 : 1);
                norm += q*q;
                word |= unsigned(uint8_t(q)) << (8*j);
            }
            dp = dot4(word, qx[g*64+lane*2+k], dp);
        }
        score += dp*dx[g]*__half2float(__float2half(sqrtf(energy/sum32(float(norm)))));
    }
    return sum32(score);
}

// The last block selects the true global top 64. No per-tile truncation or grid spin barrier.
__device__ void select64(const volatile float * scores, int * winners) {
    __shared__ unsigned bins[256], rank, count;
    __shared__ uint64_t prefix;
    const int t = threadIdx.x;
    if (t == 0) {
        rank = keep;
        prefix = 0;
        count = 0;
    }
    for (int shift = 40; shift >= 0; shift -= 8) {
        bins[t] = 0;
        __syncthreads();
        const uint64_t p = prefix;
        for (int i = t; i < active; i += threads) {
            const uint64_t k = key(scores[i], i);
            if ((k >> (shift+8)) == p) atomicAdd(&bins[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (t == 0) {
            prefix = (p << 8) | select_digit(bins, rank);
        }
        __syncthreads();
    }
    for (int i = t; i < active; i += threads) {
        if (key(scores[i], i) >= prefix) winners[atomicAdd(&count, 1u)] = i;
    }
    __syncthreads();
}

template<class Block>
__global__ void __launch_bounds__(threads) head(const char * rows, size_t stride, const unsigned * packed,
        const float * x, const int * ids, int width, int vocab, float * out) {
    __shared__ int qx[max_width/4], correction[max_width/16], winners[keep];
    __shared__ float dx[max_width/group], exact[keep];
    __shared__ bool last;
    const int t = threadIdx.x, warp = t/32, lane = t%32, groups = width/group;
    const int block = blockIdx.x;
    volatile float * scores = out+3;

    for (int g = warp; g < groups; g += warps) {
        float peak = 0;
#pragma unroll
        for (int j = lane; j < group; j += 32) peak = fmaxf(peak, fabsf(x[g*group+j]));
        for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        if (!lane) dx[g] = peak/127;
        const float inv = peak > 0 ? 127/peak : 0;
        for (int j = lane; j < 64; j += 32) {
            unsigned v = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) v |= unsigned(uint8_t(__float2int_rn(x[g*group+4*j+i]*inv))) << (8*i);
            qx[g*64+j] = v;
        }
    }
    __syncthreads();
    if (block < hot/tile) {
        if (t < width/16) {
            int sum = 0;
            for (int j = 0; j < 4; ++j) sum = dot4(0x01010101, qx[4*t+j], sum);
            correction[t] = 3*sum;
        }
        __syncthreads();
        const half * scales = reinterpret_cast<const half *>(packed+hot*groups*words);
        for (int r = block*tile+warp; r < (block+1)*tile; r += warps) {
            float score = 0;
            for (int i = lane; i < width/16; i += 32) {
                const unsigned bits = packed[r*(width/16)+i];
                int dp = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) dp = dot4((bits >> (2*j)) & 0x03030303, qx[4*i+j], dp);
                score += (2*dp-correction[i])*dx[i/words]*__half2float(scales[r*groups+i/words]);
            }
            score = sum32(score);
            if (!lane) scores[r] = isfinite(score) ? score : -FLT_MAX;
        }
    } else {
        const int i = (block-hot/tile)*warps+warp, id = ids[i];
        float score = -INFINITY;
        if (id >= hot && id < vocab) {
            score = recent_dot(reinterpret_cast<const Block *>(rows+stride*id), lane, qx, dx, groups);
            if (!isfinite(score)) score = -FLT_MAX;
        }
        if (!lane) scores[hot+i] = score;
    }
    if (!lane) __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(reinterpret_cast<unsigned *>(out+2), 1u) == gridDim.x-1;
    __syncthreads();
    if (!last) return;

    select64(scores, winners);
    for (int k = warp; k < keep; k += warps) {
        const int slot = winners[k], id = slot < hot ? slot : ids[slot-hot];
        const Block * row = reinterpret_cast<const Block *>(rows+stride*id);
        float sum = 0;
        for (int j = lane; j < width; j += 32) sum += weight(row, j)*x[j];
        sum = sum32(sum);
        if (!lane) {
            exact[k] = sum;
            winners[k] = id;
        }
    }
    __syncthreads();
    if (t == 0) finish(exact, winners, out);
}

bool supported(const ggml_tensor * op) {
    const auto * w = op->src[0], * p = op->src[1], * x = op->src[2], * ids = op->src[3];
    return w && p && x && ids && supported_type(w->type) && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
        w->ne[0] > 0 && w->ne[0] <= max_width && w->ne[0]%group == 0 && w->ne[1] >= active &&
        p->type == GGML_TYPE_I8 && ggml_is_contiguous(p) && ggml_nelements(p) == hot*(w->ne[0]/group)*66 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_nelements(x) == w->ne[0] &&
        ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && ggml_nelements(ids) == recent &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && ggml_nelements(op) == output_size;
}

void forward(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const auto * w = op->src[0];
    auto * out = static_cast<float *>(op->data);
    CUDA_CHECK(cudaMemsetAsync(out+2, 0, sizeof(unsigned), ctx.stream()));
    auto launch = [&](auto block) {
        head<decltype(block)><<<hot/tile+recent/warps, threads, 0, ctx.stream()>>>(
                static_cast<const char *>(w->data), w->nb[1], static_cast<const unsigned *>(op->src[1]->data),
                static_cast<const float *>(op->src[2]->data), static_cast<const int *>(op->src[3]->data),
                int(w->ne[0]), int(w->ne[1]), out);
    };
    switch (w->type) {
        case GGML_TYPE_Q8_0: launch(block_q8_0{}); break;
        case GGML_TYPE_Q6_K: launch(block_q6_K{}); break;
        case GGML_TYPE_Q3_K: launch(block_q3_K{}); break;
        default: GGML_ABORT("unsupported proxy head");
    }
}
} // namespace chonk_proxy
#endif
