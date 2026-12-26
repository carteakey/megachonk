#pragma once

// ---- Cold promotion ----

#include <stdint.h>

// One producer per route index. Publish the sparse queue at the block barrier.
// cache_assign then deduplicates and reserves slots before either bank is filled.
struct chonk_cold_promotions {
    int32_t * ids;
    const int32_t * map;
    const float * crf;
    float threshold;

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__)
    __host__ __device__
#endif
    void enqueue(int i, int32_t e) const {
        ids[i] = e >= 0 && map[e] < 0 && crf[e] > 1.f && crf[e] >= threshold ? e : -1;
    }

    // Give demand fills four CRF half-lives before speculative replacement.
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__)
    __host__ __device__
#endif
    static bool admit(int64_t age, float victim, float incoming) {
        return age >= 512 && victim < incoming;
    }
};

#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <cmath>

#if defined(GGML_CUDA_INTERNAL_CACHE_OPS) || defined(CHONK_IQ_DEQUANT_IMPL)

// ---- Fast IQ dequantization ----

#ifdef __CUDACC__
#include "../common-context.cuh"
#include "../vecdotq.cuh"
#include "../quantize.cuh"
#define IQ_FN static __device__ __forceinline__
#else
#include <cstdint>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#define IQ_FN static inline
#endif

namespace chonk_iq {
static_assert(sizeof(block_iq3_xxs)==98 && sizeof(block_iq2_s)==82 && sizeof(block_mxfp4)==17);
struct octet { uint32_t lo, hi; float scale; };

// One register per lane holds four of the 128 parity-completed sign bytes.
IQ_FN uint32_t sign_word(unsigned lane) {
    const auto * s = ksigns_iq2xs + lane*4;
    return s[0] | (s[1]<<8) | (s[2]<<16) | (uint32_t(s[3])<<24);
}
IQ_FN uint32_t signed4(uint32_t x, unsigned s) {
#ifdef __CUDACC__
    const unsigned m = __vcmpne4((s*0x01010101u) & 0x08040201u, 0);
    return __vsub4(x ^ m, m);
#else
    uint32_t out = 0;
    for (unsigned j=0; j<4; ++j) {
        unsigned v = (x>>(8*j)) & 255u;
        out |= (((s>>j)&1 ? 0u-v : v)&255u)<<(8*j);
    }
    return out;
#endif
}
IQ_FN float fp(ggml_half h) {
#ifdef __CUDACC__
    return __half2float(h);
#else
    return GGML_FP16_TO_FP32(h);
#endif
}
IQ_FN octet decode(const block_iq3_xxs & b, unsigned i, unsigned cache) {
    const auto * a = b.qs + 64 + (i/4)*4;
    unsigned u = a[0] | (a[1]<<8) | (a[2]<<16) | (unsigned(a[3])<<24);
    unsigned code = (u>>(7*(i%4))) & 127;
#ifdef __CUDACC__
    unsigned w = __shfl_sync(0xffffffffu, cache, code>>2);
#else
    (void)cache;
    unsigned w = sign_word(code>>2);
#endif
    unsigned s = (w>>(8*(code&3))) & 255;
    return {signed4(iq3xxs_grid[b.qs[2*i]], s), signed4(iq3xxs_grid[b.qs[2*i+1]], s>>4),
            fp(b.d)*float(2*(u>>28)+1)*0.25f};
}
IQ_FN octet decode(const block_iq2_s & b, unsigned i, unsigned) {
    unsigned idx = b.qs[i] | (((b.qh[i/4]>>(2*(i%4)))&3)<<8);
    unsigned s = b.qs[32+i], l = (b.scales[i/4]>>(4*((i/2)&1)))&15;
    uint64_t pair = iq2s_grid[idx];
    return {signed4(uint32_t(pair), s), signed4(uint32_t(pair>>32), s>>4),
            fp(b.d)*float(2*l+1)*0.125f};
}
IQ_FN float value(octet v, unsigned j) {
    unsigned b = ((j<4 ? v.lo : v.hi)>>(8*(j&3)))&255;
    return v.scale * float(int(b^128u)-128);
}
// Nonnegative map entries name MX slots, negative entries are ~IQ_slot.
// A missing map is the single-bank identity case. -1 in ids always skips.
IQ_FN int route(int id, const int * map, int n, int nh, int nc) {
    if (id<0 || id>=n) return INT32_MIN;
    int slot = map ? map[id] : ~id;
    return (slot>=0 ? slot<nh : ~slot<nc) ? slot : INT32_MIN;
}
#ifdef __CUDACC__
template<class B>
__global__ void expand(const B * src, float * dst, int blocks) {
    int i = blockIdx.x*4 + threadIdx.y;
    if (i>=blocks) return;
    unsigned lane = threadIdx.x;
    octet v = decode(src[i], lane, sign_word(lane));
#pragma unroll
    for (int j=0;j<8;++j) dst[size_t(i)*256+lane*8+j] = value(v,j);
}

template<class B>
__global__ void routed(const B * cold, const block_mxfp4 * hot, const int * map, const int * ids,
                       const block_q8_1 * y, float * out, int n, int nh, int nc, int rows,
                       int groups, int channels, int pitch) {
    const int r = blockIdx.x*4+threadIdx.y, lane = threadIdx.x;
    if (r>=rows) return;
    size_t p = size_t(blockIdx.z)*gridDim.y + blockIdx.y;
    int slot = route(ids[p],map,n,nh,nc);
    y += (size_t(blockIdx.z)*channels + blockIdx.y%channels)*pitch;
    float sum = 0;
    if (slot>=0) {
        hot += (size_t(slot)*rows+r)*groups*8;
        for (int i=lane;i<groups*16;i+=32)
            sum += vec_dot_mxfp4_q8_1(hot, y+i/2, i/2, (i&1)*2);
    } else if (slot!=INT32_MIN) {
        cold += (size_t(~slot)*rows+r)*groups;
        const unsigned cache = sign_word(lane);
        for (int g=0;g<groups;++g) {
            octet v = decode(cold[g], lane, cache);
            const auto & q = y[g*8+lane/4];
            int j = (lane&3)*2;
            int acc = ggml_cuda_dp4a(int(v.lo), get_int_b4(q.qs,j), 0);
            acc = ggml_cuda_dp4a(int(v.hi), get_int_b4(q.qs,j+1), acc);
            sum += (v.scale*__low2float(q.ds))*acc;
        }
    }
#pragma unroll
    for (int d=16; d; d>>=1) sum += __shfl_down_sync(0xffffffffu,sum,d);
    if (!lane) out[p*rows+r] = sum;
}

static bool supported(const ggml_tensor * dst) {
    const auto c=dst->src[0], x=dst->src[1], ids=dst->src[2], h=dst->src[3], m=dst->src[4];
    const ggml_tensor * tensors[] = {c,x,ids,h,m,dst};
    for (auto t : tensors) {
        if (!t || !ggml_is_contiguous(t) || t->ne[3]!=1) return false;
        for (int i=0;i<3;++i) if (t->ne[i]<1 || t->ne[i]>INT32_MAX/32) return false;
    }
    return (c->type==GGML_TYPE_IQ3_XXS || c->type==GGML_TYPE_IQ2_S) && c->ne[0]%256==0 &&
        h->type==GGML_TYPE_MXFP4 && h->ne[0]==c->ne[0] && h->ne[1]==c->ne[1] &&
        m->type==GGML_TYPE_I32 && ggml_is_vector(m) && ids->type==GGML_TYPE_I32 && ggml_is_matrix(ids) &&
        ids->ne[0]<=65535 && ids->ne[1]<=64 && x->type==GGML_TYPE_F32 && x->ne[0]==c->ne[0] &&
        x->ne[2]==ids->ne[1] && ids->ne[0]%x->ne[1]==0 && dst->type==GGML_TYPE_F32 &&
        dst->ne[0]==c->ne[1] && dst->ne[1]==ids->ne[0] && dst->ne[2]==ids->ne[1];
}
template<class B>
static void launch(const ggml_tensor * c, const ggml_tensor * x, const ggml_tensor * ids,
                   const ggml_tensor * h, const ggml_tensor * m, const void * q, ggml_tensor * dst,
                   int pitch, cudaStream_t stream) {
    dim3 grid(unsigned((c->ne[1]+3)/4),unsigned(ids->ne[0]),unsigned(ids->ne[1]));
    routed<<<grid,dim3(32,4),0,stream>>>((const B *)c->data, h ? (const block_mxfp4 *)h->data : nullptr,
        m ? (const int *)m->data : nullptr,(const int *)ids->data,(const block_q8_1 *)q,(float *)dst->data,
        int(m ? m->ne[0] : c->ne[2]),int(h ? h->ne[2] : 0),int(c->ne[2]),int(c->ne[1]),
        int(c->ne[0]/256),int(x->ne[1]),pitch);
    CUDA_CHECK(cudaGetLastError());
}
static void mixed(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(supported(dst));
    auto c=dst->src[0], x=dst->src[1], ids=dst->src[2], h=dst->src[3], m=dst->src[4];
    const int64_t k=x->ne[0], a=x->ne[1], t=x->ne[2];
    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(),k/32*a*t);
    quantize_row_q8_1_cuda(x->data,x->type,q.get(),k,k,k*a,k*a*t,k,a,t,1,ctx.stream());
    auto fn = c->type==GGML_TYPE_IQ3_XXS ? launch<block_iq3_xxs> : launch<block_iq2_s>;
    fn(c,x,ids,h,m,q.get(),dst,int(k/32),ctx.stream());
}
#endif
} // namespace chonk_iq
#undef IQ_FN

#endif

#if !defined(__CUDACC__) || defined(CHONK_M131_GROUPED_ONLY) || defined(CHONK_MXFP4_MOE_IMPL)

// ---- SM120a MXFP4 MoE ----

#ifdef __CUDACC__
#include "../mmid.cuh"
#define M131_HD __host__ __device__ __forceinline__
#else
#define M131_HD inline
#endif

#include <cstdlib>
#include <cstring>
#include <type_traits>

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
#ifndef CHONK_M131_GROUPED_ONLY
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

#endif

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

template<int rows> struct BlockStage {
    A8 a[rows];
    U w[64][20];
};

using Stage = BlockStage<16>;

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
static __device__ __forceinline__ void copy16(void * dst, const void * src, int bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(U(__cvta_generic_to_shared(dst))), "l"(src), "r"(bytes) : "memory");
}

template<int rows>
static __device__ __forceinline__ void stage(BlockStage<rows> & s, const A8 * x, const U * w, int k) {
    const int tid = threadIdx.x;
    // Align down within this expert. Zero-fill the final vector past the 68-byte group.
    const int offset = int(uintptr_t(w + 17*k)%16)/4;
    const U * src = w + 17*k - offset;
    U * dst = s.w[tid/4];
    copy16(dst + 4*(tid%4), src + 4*(tid%4));
    if (!(tid%4)) copy16(dst + 16, src + 16, 4*(offset+1));
    constexpr int lanes = 256/rows;
    #pragma unroll
    for (int i = tid%lanes; i < 9; i += lanes) {
        copy16(reinterpret_cast<char *>(&s.a[tid/lanes]) + 16*i, reinterpret_cast<const char *>(x+k) + 16*i);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#endif

// A4 uses ggml's split halves: byte i holds K[i] and K[i+16].
// The same permutation on both operands preserves each 32-element dot.
struct alignas(16) A4 { U q[4][4], e[4]; };

template<class A> struct GroupStage {
    A a[64];
    // A five-vector stride gives each row in an 8-row load distinct banks.
    alignas(16) U w[128][20];
};

template<class A, int stages> constexpr int group_smem = stages*sizeof(GroupStage<A>);
static_assert(group_smem<A8,3> == 58368 && group_smem<A4,3> == 46080);

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
static __device__ __forceinline__ int scale4(U bits) {
    // Round amax / 6 up to a power of two.
    return max(1, int(bits >> 23) - 2 + int((bits & 0x7fffffu) > 0x400000u));
}

static __device__ __forceinline__ U pair4(float lo, float hi) {
    U q;
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; mov.b32 %0, {b,0,0,0}; }"
        : "=r"(q) : "f"(lo), "f"(hi));
    return q;
}

static __device__ __forceinline__ float peak4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}
#endif

static __global__ void quant_a4(const float * x, A4 * a, int count) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const int b = blockIdx.x*8 + threadIdx.x/16;
    if (b >= count) return;
    const int t = threadIdx.x%4, j = threadIdx.x/4%4;
    const float4 * src = reinterpret_cast<const float4 *>(x) + b*32 + j*8 + t;
    float4 lo = src[0], hi = src[4];
    float peak = fmaxf(peak4(lo), peak4(hi));
    const U mask = 15u << (threadIdx.x & 28);
    peak = fmaxf(peak, __shfl_xor_sync(mask,peak,2));
    peak = fmaxf(peak, __shfl_xor_sync(mask,peak,1));
    const int e = scale4(__float_as_uint(peak));
    const float inv = __uint_as_float(U(254-e)<<23);
    if (!t) a[b].e[j] = e;
    a[b].q[j][t] = pair4(lo.x*inv,hi.x*inv) | (pair4(lo.y*inv,hi.y*inv)<<8) |
                  (pair4(lo.z*inv,hi.z*inv)<<16) | (pair4(lo.w*inv,hi.w*inv)<<24);
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
template<class A>
static __device__ __forceinline__ void prefetch(GroupStage<A> & s, const A * x, const U * w, int groups, int k) {
    const int tid = threadIdx.x;
    // The source stride is 68 bytes. Copy aligned words into padded rows
    // without reading either neighboring group, even at the end of an expert.
    #pragma unroll
    for (int i = 0; i < 128; i += 16) {
        int r = i + tid/16;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
            :: "r"(U(__cvta_generic_to_shared(&s.w[r][tid%16]))),
               "l"(w + (r*groups+k)*17 + tid%16) : "memory");
    }
    if (tid < 128) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
            :: "r"(U(__cvta_generic_to_shared(&s.w[tid][16]))),
               "l"(w + (tid*groups+k)*17 + 16) : "memory");
    }
    #pragma unroll
    for (int i = tid%4; i < int(sizeof(A)/16); i += 4) {
        copy16(reinterpret_cast<int4 *>(&s.a[tid/4])+i, reinterpret_cast<const int4 *>(x+k)+i);
    }
}

static __device__ __forceinline__ uint4 matrix4(const U * addr) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(U(__cvta_generic_to_shared(addr))) : "memory");
    return v;
}

template<class A>
static __device__ __forceinline__ void compute(const GroupStage<A> & s, int y, int z, float (&d)[2][4][4]) {
    constexpr bool fp4 = std::is_same_v<A,A4>;
    const int lane = threadIdx.x%32, g = lane/4, t = lane%4;
    // Each x4 load covers four 8x16-byte planes. Align all four blocks
    // once per B fragment, then reuse them for both halves of the warp.
    U q[4][4], sb[4][4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const auto & w = s.w[z + h*8 + g];
        const uint4 b = matrix4(s.w[z+h*8+lane%8] + (lane/8)*4);
        q[h][0] = __byte_perm(b.x, w[t+1], 0x4321);
        q[h][1] = __byte_perm(b.y, w[t+5], 0x5432);
        q[h][2] = __byte_perm(b.z, w[t+9], 0x6543);
        q[h][3] = w[t+13];
        // Thread 0 of each quad supplies B scales. Its b registers
        // already contain the scale bytes in positions 0, 1, 2, 3.
        sb[h][0] = b.x;
        sb[h][1] = b.y >> 8;
        sb[h][2] = b.z >> 16;
        sb[h][3] = b.w >> 24;
    }
    #pragma unroll
    for (int j = 0; j < 4; j += (fp4 ? 2 : 1)) {
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const auto & a = s.a[y + 16*m + lane%16];
            const uint4 av = matrix4(&a.q[j + (fp4 ? lane/16 : 0)][fp4 ? 0 : 4*(lane/16)]);
            const auto & e = s.a[y + 16*m + g + 8*(t%2)].e;
            U sa = e[j];
            if constexpr (fp4) sa |= e[j+1]<<8;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float * c = d[m][h];
                if constexpr (fp4) {
                    const U scale = __byte_perm(sb[h][j],sb[h][j+1],0x0040);
                    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X."
                                 "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                                 "%10, {0,0}, %11, {0,0};"
                                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                 : "r"(av.x), "r"(av.y), "r"(av.z), "r"(av.w),
                                   "r"(q[h][j]), "r"(q[h][j+1]), "r"(sa), "r"(scale));
                } else {
                    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                                 "m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                                 "%10, {0,0}, %11, {0,0};"
                                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                 : "r"(av.x), "r"(av.y), "r"(av.z), "r"(av.w),
                                   "r"(low(q[h][j])), "r"(high(q[h][j])), "r"(sa), "r"(sb[h][j]));
                }
            }
        }
    }
}

template<bool up, class A, int stages>
static __device__ __forceinline__ void grouped_body(const ggml_cuda_mm_id_tile_spec * specs,
        const block_mxfp4 * w, const A * a, A * mid, const int * slots, float * out, int n, int groups) {
    const auto tile = specs[blockIdx.y];
    const int count = tile.col_high - tile.col_low;
    if (count <= 0) return;
    const int tid = threadIdx.x, warp = tid/32, lane = tid%32, t = lane%4;
    const int base = blockIdx.x*128, y = (warp/4)*32, z = (warp%4)*32;
    const A * x = a + (tile.col_low + (tid/4 < count ? tid/4 : 0))*groups;
    const U * src = reinterpret_cast<const U *>(w) + (size_t(tile.expert)*n + base)*groups*17;
    extern __shared__ int4 storage[];
    auto * buf = reinterpret_cast<GroupStage<A> *>(storage);
    float d[2][4][4] = {};
    static_assert(stages == 2 || stages == 3);
    #pragma unroll
    for (int i = 0; i < stages-1; ++i) {
        if (i < groups) prefetch(buf[i],x,src,groups,i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    #pragma unroll 1
    for (int k = 0; k < groups; ++k) {
        // Empty commits drain the pipeline. The same barrier publishes k
        // and retires all readers of k-1 before its slot receives next.
        asm volatile("cp.async.wait_group %0;" :: "n"(stages-2) : "memory");
        __syncthreads();
        const int next = k+stages-1;
        if (next < groups) prefetch(buf[next%stages],x,src,groups,next);
        asm volatile("cp.async.commit_group;" ::: "memory");
        compute(buf[k%stages],y,z,d);
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const int r = y + 16*m + row(lane,i), c = tile.col_low + r;
            if constexpr (up) {
                constexpr bool fp4 = std::is_same_v<A,A4>;
                float peak = 0;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    #pragma unroll
                    for (int v = 0; v < 2; ++v) {
                        float f = fmaxf(0.f, 16.f*tanhf(d[m][h][i+v]*(1.f/16)));
                        d[m][h][i+v] = f*f;
                        peak = fmaxf(peak, f*f);
                    }
                }
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffff,peak,2));
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffff,peak,1));
                const int e = fp4 ? scale4(__float_as_uint(peak)) : scale_code(__float_as_uint(peak));
                const float inv = __uint_as_float(U(254-e)<<23);
                const int j = z/32;
                A * dst = mid + (r < count ? c : tile.col_low)*(n/128) + base/128;
                if (r < count && !t) dst->e[j] = e;
                #pragma unroll
                for (int h = 0; h < (fp4 ? 2 : 4); ++h) {
                    U q;
                    if constexpr (fp4) {
                        q = pair4(d[m][h][i]*inv,d[m][h+2][i]*inv) |
                           (pair4(d[m][h][i+1]*inv,d[m][h+2][i+1]*inv)<<8);
                    } else {
                        q = __nv_cvt_float2_to_fp8x2(make_float2(d[m][h][i]*inv,d[m][h][i+1]*inv),
                                                     __NV_SATFINITE, __NV_E4M3);
                    }
                    const U next = __shfl_xor_sync(0xffffffff,q,1);
                    if (r < count && !(t%2)) dst->q[j][h*2+t/2] = q | (next<<16);
                }
            } else if (r < count) {
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float * dst = out + size_t(slots[c])*n + base + z + 8*h + 2*t;
                    dst[0] = d[m][h][i];
                    dst[1] = d[m][h][i+1];
                }
            }
        }
    }
}
#endif

template<bool up, int stages>
static __global__ void grouped_mma_v2(const ggml_cuda_mm_id_tile_spec * specs, const block_mxfp4 * w,
        const A8 * a, A8 * mid, const int * slots, float * out, int n, int groups) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    grouped_body<up,A8,stages>(specs,w,a,mid,slots,out,n,groups);
#endif
}

template<bool up, int stages>
static __global__ void grouped_mma_fp4(const ggml_cuda_mm_id_tile_spec * specs, const block_mxfp4 * w,
        const A4 * a, A4 * mid, const int * slots, float * out, int n, int groups) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    grouped_body<up,A4,stages>(specs,w,a,mid,slots,out,n,groups);
#endif
}

template<bool up, class A, int stages>
static constexpr auto grouped_kernel() {
    if constexpr (std::is_same_v<A,A4>) return grouped_mma_fp4<up,stages>;
    else return grouped_mma_v2<up,stages>;
}

#ifndef CHONK_M131_GROUPED_ONLY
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
#endif // CHONK_M131_GROUPED_ONLY
#endif
} // namespace m131
#undef M131_HD

#endif
