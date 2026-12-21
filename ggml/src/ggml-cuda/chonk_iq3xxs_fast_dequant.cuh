#pragma once
#ifdef __CUDACC__
#include "common-context.cuh"
#include "vecdotq.cuh"
#include "quantize.cuh"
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
