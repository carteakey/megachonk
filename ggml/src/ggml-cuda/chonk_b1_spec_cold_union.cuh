#pragma once
#include <cstdint>
#include <cstddef>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define B1_HD __host__ __device__ inline
#else
#define B1_HD inline
#endif

namespace b1 {
constexpr int experts=512, top=10, capacity=16*top;
enum Lane : unsigned char { native_h2d, cpu_mx, native_iq2_s };
// Set only after native-format, exactness, CRF and zero-slot eligibility checks.
// cpu_m contains bit (M-1) for each certified A03 width. Never requantize.
struct Permit { uint8_t cpu_m, iq2_source; };
struct Group { uint16_t cold_expert_id, token_mask; uint8_t multiplicity; Lane lane; };
struct Plan {
    int groups, hosts; // -1 groups means discard entire plan
    Group group[capacity];
    uint8_t offset[capacity+1], slot[capacity]; // original flat router index
    uint8_t cpu[capacity], dma[capacity]; // group indices
};
static_assert(capacity<256, "packed prefix overflow");
B1_HD bool eligible(Permit p,int m) {
    return !p.iq2_source && m>0 && m<=8 && (p.cpu_m & (1u<<(m-1)));
}
// Inclusive scan totals pack three independent byte counters.
B1_HD unsigned delta(Permit p,int m) {
    return unsigned(m!=0)+(unsigned(m)<<8)+(unsigned(eligible(p,m))<<16);
}
B1_HD void finish(Plan& out,unsigned total,int cap) {
    out.groups=int(total&255);
    out.offset[out.groups]=uint8_t(total>>8);
    out.hosts=int(total>>16)<cap ? int(total>>16) : cap;
}
B1_HD void emit(Plan& out,int e,unsigned bits,int m,Permit p,unsigned pre,int cap) {
    int g=int(pre&255), hosts=int(pre>>16);
    bool host=eligible(p,m) && hosts<cap;
    out.group[g]={uint16_t(e),uint16_t(bits),uint8_t(m),
                  host ? cpu_mx : (p.iq2_source ? native_iq2_s : native_h2d)};
    out.offset[g]=uint8_t(pre>>8);
    if (host) out.cpu[hosts]=uint8_t(g);
    else out.dma[g-(hosts<cap ? hosts : cap)]=uint8_t(g);
}
#ifdef __CUDACC__
__device__ inline unsigned scan(unsigned x) {
    for (int d=1;d<32;d*=2) {
        unsigned y=__shfl_up_sync(0xffffffffu,x,d);
        if ((threadIdx.x&31u)>=unsigned(d)) x+=y;
    }
    return x;
}
// One CTA, 512 threads. ids[rows][10] is -1 for resident, else a cold ID.
// Fixed input and output addresses. No initialization or allocation per replay.
static __global__ void cold_union(const int* ids,int rows,const Permit* allow,int cap,Plan* out) {
    __shared__ unsigned mask[experts], sums[16], base[experts];
    int e=int(threadIdx.x), warp=e>>5, lane=e&31;
    if (rows<2 || rows>16 || cap<0 || cap>capacity) {
        if (!e) out->groups=-1;
        return;
    }
    mask[e]=0;
    __syncthreads();
    int id=e<rows*top ? ids[e] : -1;
    bool bad=id< -1 || id>=experts;
    unsigned bit=id>=0 && !bad ? 1u<<(e/top) : 0;
    if (bit && (atomicOr(mask+id,bit)&bit)) bad=true; // duplicate slot in token
    if (__syncthreads_or(bad)) {
        if (!e) out->groups=-1;
        return;
    }
    unsigned bits=mask[e];
    int m=__popc(bits);
    Permit p=m ? allow[e] : Permit{};
    unsigned add=delta(p,m), sum=scan(add);
    if (lane==31) sums[warp]=sum;
    __syncthreads();
    if (!warp) {
        unsigned v=scan(lane<16 ? sums[lane] : 0u);
        if (lane<16) sums[lane]=v;
    }
    __syncthreads();
    unsigned pre=sum-add+(warp ? sums[warp-1] : 0u);
    if (!e) finish(*out,sums[15],cap);
    if (bits) {
        emit(*out,e,bits,m,p,pre,cap);
        base[e]=(pre>>8)&255;
    }
    __syncthreads();
    if (bit) out->slot[base[id]+__popc(mask[id]&(bit-1))]=uint8_t(e);
}
inline void enqueue_union(const int* ids,int rows,const Permit* p,int cap,Plan* out,cudaStream_t s) {
    cold_union<<<1,experts,0,s>>>(ids,rows,p,cap,out);
}
#else
inline bool mirror(const int* ids,int rows,const Permit* allow,int cap,Plan& out) {
    out.groups=-1;
    if (rows<2 || rows>16 || cap<0 || cap>capacity) return false;
    unsigned mask[experts]={}, count[experts]={}, cursor[experts]={}, total=0;
    for (int i=0;i<rows*top;++i) {
        int e=ids[i];
        if (e==-1) continue;
        unsigned bit=1u<<(i/top);
        if (e<0 || e>=experts || (mask[e]&bit)) return false;
        mask[e]|=bit;
        ++count[e];
    }
    for (int e=0;e<experts;++e) if (mask[e]) {
        cursor[e]=(total>>8)&255;
        emit(out,e,mask[e],int(count[e]),allow[e],total,cap);
        total+=delta(allow[e],int(count[e]));
    }
    finish(out,total,cap);
    for (int i=0;i<rows*top;++i) if (ids[i]>=0) out.slot[cursor[ids[i]]++]=uint8_t(i);
    return true;
}
#endif

// Send one transfer descriptor per DMA group and one worker task per CPU group.
// Enqueue callbacks must retain plan storage through the join before slot reduction.
template<class Copy,class Worker>
bool submit(const Plan& p,Copy copy,Worker worker) {
    if (p.groups<0) return false;
    for (int i=0;i<p.groups-p.hosts;++i) {
        int g=p.dma[i];
        if (!copy(p.group[g],p.slot+p.offset[g])) return false;
    }
    for (int i=0;i<p.hosts;++i) {
        int g=p.cpu[i];
        if (!worker(p.group[g],p.slot+p.offset[g])) return false;
    }
    return true;
}
} // namespace b1
#undef B1_HD

#ifdef B1_A03
#include "chonk-a03-avx512.h"
namespace b1 {
void ordered_mx(const uint8_t*,const uint8_t*,size_t,size_t,int,int,float,int,
                const float* const*,float* const*,float* const*);
// Reference worker for one prevalidated contiguous MXFP4 expert. Scratch [8][ff].
// Production worker pool can partition rows as in llama-moe-cache.cpp.
inline bool evaluate(const Group& g,const uint8_t* slot,const uint8_t* up,const uint8_t* dn,
                     size_t su,size_t sd,int d,int ff,float clamp,const float* x,float* h,float* y) {
    const int m=g.multiplicity;
    if (g.lane!=cpu_mx || m<1 || m>8 || d<=0 || ff<=0 || d%32 || ff%32 ||
        !chonk_a03_avx512_available()) return false;
    const float *in[8], *mid[8];
    float *act[8], *out[8];
    for (int i=0;i<m;++i) {
        in[i]=x+(slot[i]/top)*d;
        mid[i]=act[i]=h+i*ff;
        out[i]=y+slot[i]*d;
    }
    if (m==1) {
        chonk_a03_cold_up_chunk(up,su,0,ff,d,clamp,m,in,act);
        chonk_a03_cold_dn_chunk(dn,sd,0,d,ff,m,mid,out);
    } else ordered_mx(up,dn,su,sd,d,ff,clamp,m,in,act,out);
    return true;
}
}
#endif

#ifdef B1_N10
#include "chonk_parallel_dflash_verify.cuh"
namespace b1 {
#ifdef __CUDACC__
// n10_verify rejects K other than 8/16. Use its identical decision primitive.
static __global__ void short_verify(const int* draft,const int* ids,int k,n10::Cut* cut) {
    int i=int(threadIdx.x);
    unsigned diff=__ballot_sync(0xffffffffu,i<k && draft[i]!=ids[i]);
    if (!i) *cut=n10::decide(diff,k,ids);
}
struct Head {
    const unsigned *q;
    const unsigned short *d;
    const int *x;
    const float *scale;
    float *logits;
    n10::Best *partial;
    int *ids;
    n10::Cut *cut;
    const n10::Layer *layers;
};
// Actual state producer consumes K+1 rows. Pad only projection inputs to 16.
inline bool enqueue_head(Head h,const int* draft,int k,cudaStream_t s) {
    if (k!=2 && k!=4 && k!=6 && k!=8) return false;
    n10::n10_head16_imma_soa_tiled<<<n10::V/32,128,0,s>>>(h.q,h.d,h.x,h.scale,h.logits);
    n10::n10_argmax_stage1<<<dim3(n10::argmax_tiles,k+1),256,0,s>>>(h.logits,h.partial);
    n10::n10_argmax_stage2<<<k+1,256,0,s>>>(h.partial,h.ids);
    if (k==8) n10::n10_verify<<<1,32,0,s>>>(draft,h.ids,k,h.cut);
    else short_verify<<<1,32,0,s>>>(draft,h.ids,k,h.cut);
    n10::n10_restore<<<dim3(768,32),256,0,s>>>(h.layers,h.cut);
    return true; // caller checks CUDA launch, capture and completion errors
}
#endif
}
#endif
