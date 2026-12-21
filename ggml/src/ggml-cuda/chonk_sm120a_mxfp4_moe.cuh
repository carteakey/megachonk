#pragma once
#ifdef __CUDACC__
#define M131_HD __host__ __device__ __forceinline__
#else
#define M131_HD inline
#endif

#include <cstdlib>
#include <cstring>

namespace m131 {
using U = uint32_t;
struct alignas(16) A8 { U q[4][8], e[4]; };
struct Tile { int expert, count, slot[16]; };
static_assert(sizeof(block_mxfp4) == 17 && QK_MXFP4 == 32 && sizeof(A8) == 144);

static inline int min_tokens(const char * v) {
    if (!v || !*v) return 32;
    int n = 0;
    for (; *v; ++v) {
        if (*v < '0' || *v > '9') return 32;
        n = n*10 + (*v - '0');
        if (n > 32768) return 32769;
    }
    return n < 8 ? 32 : n;
}

// Four consecutive 17-byte blocks occupy 17 words, with 0..3 leading words for alignment.
M131_HD U weight_word(const U * w, int j, int t) {
    const int shift = 8*((j+1)%4);
    const U * q = w + (17*j+1)/4 + t;
    return shift ? (q[0] >> shift) | (q[1] << (32-shift)) : q[0];
}
M131_HD U weight_scale(const U * w, int j) {
    return (w[4*j] >> (8*j)) & 255;
}
M131_HD U low(U q)  { return (q & 0x0f0f0f0fu) << 2; }
M131_HD U high(U q) { return (q & 0xf0f0f0f0u) >> 2; }
M131_HD int input_row(int slot, int used, int channels) {
    return slot/used*channels + slot%used%channels;
}
M131_HD int capacity(int rows, int experts) {
    // At most one partial tile per expert plus a bucket for skipped routes.
    const int bound = experts + 1 + (rows-1)/16;
    return rows < bound ? rows : bound;
}
M131_HD int scale_code(U bits) {
    // Smallest normal power of two with amax / scale <= 448 (1.75 * 2^8).
    const int e = int(bits >> 23) - 8 + int((bits & 0x7fffffu) > 0x600000u);
    return e < 1 ? 1 : e;
}
M131_HD int row(int lane, int i) { return lane/4 + 8*(i/2); }
M131_HD int col(int lane, int i) { return lane%4*2 + i%2; }

M131_HD int bucket(int id, int experts) {
    return id >= 0 && id < experts ? id : experts;
}
M131_HD int tile_count(int count) { return (count + 15)/16; }
M131_HD void scatter(Tile * tiles, int start, int e, int count, int rank, int slot) {
    Tile & tile = tiles[start + rank/16];
    if (rank%16 == 0) {
        tile.expert = e;
        tile.count = count - rank < 16 ? count - rank : 16;
    }
    tile.slot[rank%16] = slot;
}

static inline bool eligible(const ggml_tensor * dst, int cc, bool enabled, bool fused, int min_m = 32) {
    const auto * w = dst->src[0], * x = dst->src[1], * ids = dst->src[2];
    if (!enabled || cc != 1200 || w->type != GGML_TYPE_MXFP4 || x->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || fused ||
        dst->src[3] || dst->src[4] ||
        ids->nb[0] != 4 || ids->nb[1]%4 ||
        x->nb[0] != 4 || x->nb[1]%16 || x->nb[2]%16 || uintptr_t(x->data)%16 || uintptr_t(w->data)%16) return false;
    const int64_t k = w->ne[0], n = w->ne[1], experts = w->ne[2];
    const int64_t used = ids->ne[0], tokens = ids->ne[1], channels = x->ne[1];
    if (tokens < min_m || tokens > 32768 || used < 1 || used > 16 || experts < 1 || experts > 16384 ||
        channels < 1 || used%channels || k < 128 || k%128 || k > 16384 || n < 64 || n%64 || n > 65536 ||
        x->ne[0] != k || x->ne[2] != tokens || dst->ne[0] != n || dst->ne[1] != used ||
        dst->ne[2] != tokens || w->ne[3] != 1 || x->ne[3] != 1 || dst->ne[3] != 1 ||
        ids->ne[2] != 1 || ids->ne[3] != 1) return false;

    return true;
}

#ifdef __CUDACC__
// Each route receives a unique rank in its bucket. Bucket order has no effect
// on the dot reduction or output address, including duplicate and skipped IDs.
static __global__ void histogram(const int * ids, size_t stride, int rows, int used, int experts,
                                 int * counts, int2 * routes) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const int e = bucket(ids[(i/used)*stride + i%used], experts);
    routes[i] = make_int2(e, atomicAdd(counts + e, 1));
}

static __global__ void reserve_tiles(const int * counts, int * starts, int experts, Tile * tiles, int cap) {
    __shared__ int cursor;
    if (!threadIdx.x) cursor = 0;
    for (int i = threadIdx.x; i < cap; i += blockDim.x) tiles[i].count = 0;
    __syncthreads();
    // Cache-backed graphs can have thousands of slots and only a few hundred routes.
    for (int e = threadIdx.x; e <= experts; e += blockDim.x) {
        const int count = counts[e];
        if (count) starts[e] = atomicAdd(&cursor, tile_count(count));
    }
}

static __global__ void scatter_rows(const int2 * routes, int rows, const int * counts,
                                    const int * starts, Tile * tiles) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const int2 route = routes[i];
    scatter(tiles, starts[route.x], route.x, counts[route.x], route.y, i);
}

// Eight lanes share one UE8M0 scale. Keep the 32 values in ggml K order.
static __device__ __forceinline__ void store_a8(A8 & dst, int j, float4 v) {
    const int t = threadIdx.x%8;
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int i = 4; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu << (threadIdx.x & 24), m, i, 8));
    const int e = scale_code(__float_as_uint(m));
    const float inv = __uint_as_float(U(254-e)<<23);
    if (!t) dst.e[j] = e;
    const U a = __nv_cvt_float2_to_fp8x2(make_float2(v.x*inv, v.y*inv), __NV_SATFINITE, __NV_E4M3);
    const U b = __nv_cvt_float2_to_fp8x2(make_float2(v.z*inv, v.w*inv), __NV_SATFINITE, __NV_E4M3);
    dst.q[j][t] = a | (b << 16);
}

static __global__ void quant_a8(const float * x, A8 * a, int groups, int channels, int count, size_t s1, size_t s2) {
    const int b = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    if (b >= count) return;
    const int r = b/groups;
    const float * src = x + r/channels*s2 + r%channels*s1 + b%groups*128;
    store_a8(a[b], lane/8, reinterpret_cast<const float4 *>(src)[lane]);
}

struct Stage {
    A8 a[16];
    U w[64][20];
};

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
static __device__ __forceinline__ void copy16(void * dst, const void * src, int bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(U(__cvta_generic_to_shared(dst))), "l"(src), "r"(bytes) : "memory");
}

static __device__ __forceinline__ void stage(Stage & s, const A8 * x, const U * w, int k) {
    const int tid = threadIdx.x;
    // Align down within this expert. Zero-fill the final vector past the 68-byte group.
    const int offset = int(uintptr_t(w + 17*k)%16)/4;
    const U * src = w + 17*k - offset;
    U * dst = s.w[tid/4];
    copy16(dst + 4*(tid%4), src + 4*(tid%4));
    if (!(tid%4)) copy16(dst + 16, src + 16, 4*(offset+1));
    if (tid%16 < 9) {
        const int b = 16*(tid%16);
        copy16(reinterpret_cast<char *>(&s.a[tid/16]) + b, reinterpret_cast<const char *>(x+k) + b);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#endif

template<bool fuse>
static __global__ void routed_mma(const Tile * tiles, const block_mxfp4 * w, const A8 * a, float * out,
                                 int n, int groups, int experts, int used, int channels,
                                 A8 * mid, bool softcap, float scale_in, float scale_out) {
    const Tile & tile = tiles[blockIdx.y];
    if (!tile.count) return;
    const int tid = threadIdx.x, lane = tid%32, warp = tid/32;
    const int base = blockIdx.x*64;
    union Scratch {
        Stage buf[2];
        float values[16][64];
    };
    [[maybe_unused]] __shared__ Scratch sm;
    float d[4] = {};
    if (tile.expert < experts) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
        const int g = lane/4, t = lane%4;
        const int slot = tile.slot[tid/16 < tile.count ? tid/16 : 0];
        const A8 * x = a + input_row(slot, used, channels)*groups;
        const U * weights = reinterpret_cast<const U *>(w) + (size_t(tile.expert)*n + base)*groups*17;
        const U * src = weights + (tid/4)*groups*17;
        stage(sm.buf[0], x, src, 0);
        #pragma unroll 1
        for (int k = 0; k < groups; ++k) {
            if (k+1 < groups) {
                // All warps must finish reading k-1 before its buffer receives k+1.
                if (k) __syncthreads();
                stage(sm.buf[(k+1)%2], x, src, k+1);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();
            const Stage & s = sm.buf[k%2];
            const int r = 8*warp + g;
            const U * b = s.w[r] + (r*groups + k)%4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const U * lo = s.a[g].q[j], * hi = s.a[g+8].q[j];
                const U q = weight_word(b, j, t);
                const U sa = s.a[g+8*(t%2)].e[j];
                asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                             "m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                             "%10, {0,0}, %11, {0,0};"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(lo[t]), "r"(hi[t]), "r"(lo[t+4]), "r"(hi[t+4]),
                               "r"(low(q)), "r"(high(q)), "r"(sa), "r"(weight_scale(b, j)));
            }
        }
#else
        // Diagnostic only. Non-120 devices stay on the normal dispatcher.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = row(lane,i);
            if (r >= tile.count) continue;
            const A8 * x = a + input_row(tile.slot[r], used, channels)*groups;
            const auto * y = w + (size_t(tile.expert)*n + base + 8*warp + col(lane,i))*groups*4;
            #pragma unroll 1
            for (int k = 0; k < groups*4; ++k) {
                const A8 & v = x[k/4];
                #pragma unroll 1
                for (int j = 0; j < 32; ++j) {
                    __nv_fp8_e4m3 f;
                    f.__x = uint8_t(v.q[k%4][j/4] >> (8*(j%4)));
                    const int q = (y[k].qs[j%16] >> (4*(j/16))) & 15;
                    d[i] = __fmaf_rn(ldexpf(float(f), int(v.e[k%4])-127),
                                     ldexpf(float(kvalues_mxfp4[q]), int(y[k].e)-128), d[i]);
                }
            }
        }
#endif
    }
    if constexpr (fuse) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = d[i];
            if (softcap) v = tanhf(scale_in*v)*scale_out;
            v = fmaxf(v, 0.0f);
            sm.values[row(lane,i)][8*warp + col(lane,i)] = v*v;
        }
        __syncthreads();
        const int y = tid/16, j = base/32 + (tid/8)%2;
        if (y < tile.count) {
            store_a8(mid[size_t(tile.slot[y])*(n/128) + j/4], j%4,
                     reinterpret_cast<const float4 *>(sm.values[y])[tid%16]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = row(lane,i);
            if (r < tile.count) out[size_t(tile.slot[r])*n + base + 8*warp + col(lane,i)] = d[i];
        }
    }
}

static bool dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int cc,
                     ggml_tensor * down = nullptr, bool softcap = false, float scale_in = 1, float scale_out = 1) {
    static const bool enabled = [] {
        const char * v = std::getenv("CHONK_SM120A_MXFP4_TC");
        return v && std::strcmp(v, "1") == 0;
    }();
    const auto * w = dst->src[0], * x = dst->src[1], * ids = dst->src[2];
    static const int min_m = min_tokens(std::getenv("CHONK_SM120A_MXFP4_TC_MIN_M"));
    if (!eligible(dst, cc, enabled, ctx.wide_mxfp4.act_dst_node != nullptr, min_m) ||
        ggml_prec_get_src(dst,1) != GGML_PREC_UNDEFINED || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(dst)) return false;
    const int64_t k = w->ne[0], n = w->ne[1], experts = w->ne[2];
    const int64_t used = ids->ne[0], tokens = ids->ne[1], channels = x->ne[1];
    if (down && (!eligible(down, cc, enabled, false, min_m) || down->src[2] != ids ||
                 down->src[0]->ne[2] != experts || down->src[0]->ne[0] != n || down->src[1]->ne[1] != used ||
                 ggml_prec_get_src(down, 1) != GGML_PREC_UNDEFINED ||
                 !ggml_is_contiguous(down->src[0]) || !ggml_is_contiguous(down))) return false;
    // Bound temporary storage when a layer-major graph spans multiple ordinary ubatches.
    const int chunk = tokens < 4096 ? int(tokens) : 4096;
    // An earlier chunk's output must not clobber inputs still needed by later chunks.
    if (down && tokens > chunk && (ggml_cuda_tensors_overlap(down, x) || ggml_cuda_tensors_overlap(down, w) ||
                                  ggml_cuda_tensors_overlap(down, ids))) return false;
    const int groups = int(k/128);
    ggml_cuda_pool_alloc<Tile> tiles(ctx.pool(), capacity(int(chunk*used), int(experts)));
    ggml_cuda_pool_alloc<A8> a(ctx.pool(), chunk*channels*groups);
    ggml_cuda_pool_alloc<int2> routes(ctx.pool(), chunk*used);
    ggml_cuda_pool_alloc<int> bins(ctx.pool(), 2*(experts+1));
    ggml_cuda_pool_alloc<A8> mid(ctx.pool());
    if (down) mid.alloc(chunk*used*(n/128));
    int * counts = bins.get(), * starts = counts + experts + 1;
    cudaStream_t stream = ctx.stream();
    auto * result = down ? down : dst;
    const auto * weights = result->src[0];
    const int width = int(weights->ne[1]);
    for (int pos = 0; pos < tokens; pos += chunk) {
        const int nt = tokens-pos < chunk ? int(tokens-pos) : chunk;
        const int rows = int(nt*used), cap = capacity(rows, int(experts));
        const int count = int(nt*channels)*groups;
        CUDA_CHECK(cudaMemsetAsync(counts, 0, (experts+1)*sizeof(int), stream));
        histogram<<<(rows+255)/256, 256, 0, stream>>>((const int *)ids->data + pos*(ids->nb[1]/4),
            ids->nb[1]/4, rows, int(used), int(experts), counts, routes.get());
        CUDA_CHECK(cudaGetLastError());
        reserve_tiles<<<1, 256, 0, stream>>>(counts, starts, int(experts), tiles.get(), cap);
        CUDA_CHECK(cudaGetLastError());
        scatter_rows<<<(rows+255)/256, 256, 0, stream>>>(routes.get(), rows, counts, starts, tiles.get());
        CUDA_CHECK(cudaGetLastError());
        quant_a8<<<(count+3)/4, 128, 0, stream>>>((const float *)x->data + pos*(x->nb[2]/4), a.get(),
            groups, int(channels), count, x->nb[1]/4, x->nb[2]/4);
        CUDA_CHECK(cudaGetLastError());
        if (down) {
            routed_mma<true><<<dim3(unsigned(n/64), cap), 256, 0, stream>>>(tiles.get(),
                (const block_mxfp4 *)w->data, a.get(), nullptr, int(n), groups, int(experts), int(used),
                int(channels), mid.get(), softcap, scale_in, scale_out);
            CUDA_CHECK(cudaGetLastError());
            // All chunks share the same down bank and stream.
            if (pos == 0) ggml_cuda_internal_async_join(ctx, down);
        }
        routed_mma<false><<<dim3(width/64, cap), 256, 0, stream>>>(tiles.get(),
            (const block_mxfp4 *)weights->data, down ? mid.get() : a.get(),
            (float *)result->data + pos*used*width, width, int(weights->ne[0]/128),
            int(experts), int(used), int(result->src[1]->ne[1]), nullptr, false, 1, 1);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}
#endif
} // namespace m131
#undef M131_HD
