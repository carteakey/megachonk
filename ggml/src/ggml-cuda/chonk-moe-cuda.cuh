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

// Standalone routing kernels are independent of the cache and MXFP4 dispatchers.
#if !defined(__CUDACC__) || defined(CHONK_COLD_ROUTING_IMPL) || defined(B1_N10) || defined(B1_A03)

// ---- Speculative cold union ----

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
#include "chonk-runtime.h"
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
#include "chonk-models-cuda.cuh"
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

// ---- Bevy cold coalescing ----

#include <stdint.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace chonk_bevy_cold {
constexpr int experts = 512, topk = 10, routes = 64 * topk, warps = routes/32;

// Allocate one per in-flight group. Only the count-delimited prefixes are live.
struct plan {
    int n_unique, n_cold;
    int cold_unique_ids[experts], cold_offsets[experts+1];
    int cold_token_idx[routes], cold_route_idx[routes];
    float cold_weights[routes];
};

#ifdef __CUDACC__
#define CHONK_HD __host__ __device__
#else
#define CHONK_HD
#endif
CHONK_HD inline bool cold(int id, const uint64_t *resident) {
    return unsigned(id)<experts && !(resident[id/64] & (uint64_t(1)<<(id%64)));
}
// Pack both prefix sums. Neither component can reach 1024.
CHONK_HD inline unsigned pack(unsigned count) { return (count<<10) + (count!=0); }
CHONK_HD inline int groups(unsigned p) { return int(p & 1023); }
CHONK_HD inline int rows(unsigned p) { return int(p>>10); }

struct histogram {
    uint16_t count[warps][experts];
    int base[experts];
    CHONK_HD unsigned prefix(int e) {
        unsigned total = 0;
        for (int w=0; w<warps; ++w) {
            unsigned n = count[w][e];
            count[w][e] = uint16_t(total);
            total += n;
        }
        return pack(total);
    }
    CHONK_HD void emit(int e, unsigned before, plan *out) {
        base[e] = rows(before);
        out->cold_unique_ids[groups(before)] = e;
        out->cold_offsets[groups(before)] = rows(before);
    }
    CHONK_HD int position(int e, int warp, int rank) const {
        return base[e]+count[warp][e]+rank;
    }
};
CHONK_HD inline void finish(plan *out, unsigned end) {
    out->n_unique = groups(end);
    out->n_cold = rows(end);
    out->cold_offsets[groups(end)] = rows(end);
}
CHONK_HD inline void gather(plan *out, int dest, int src, const float *weights) {
    out->cold_route_idx[dest] = src;
    out->cold_token_idx[dest] = src/topk;
    out->cold_weights[dest] = weights[src];
}
#undef CHONK_HD

#ifdef __CUDACC__
static __device__ __forceinline__ unsigned scan(unsigned x, int lane) {
    #pragma unroll
    for (int i=1; i<32; i*=2) {
        unsigned v = __shfl_up_sync(0xffffffffu, x, i);
        if (lane>=i) x+=v;
    }
    return x;
}

// ids, weights: contiguous [tokens,10] in original route order. -1 is masked.
// Launch exactly <<<1,640>>>. Sorted expert order and stable route order.
static __global__ void compact(const int *ids, const float *weights, const uint64_t *resident,
                               int tokens, plan *out) {
    __shared__ histogram h;
    __shared__ unsigned sums[16];
    __shared__ int source[routes];
    const int i=threadIdx.x, lane=i%32, warp=i/32;
    const int e=i<tokens*topk ? ids[i] : -1;
    const unsigned live=__ballot_sync(0xffffffffu,cold(e,resident));
    const unsigned bit=1u<<lane;
    const bool active=(live&bit)!=0;
    for (int j=lane; j<experts; j+=32) h.count[warp][j]=0;
    __syncwarp();
    int rank=0;
    if (active) {
        unsigned peers=__match_any_sync(live,e);
        rank=__popc(peers&(bit-1));
        if (!rank) h.count[warp][e]=uint16_t(__popc(peers));
    }
    __syncthreads();
    unsigned n=0, end=0;
    if (i<experts) {
        n=h.prefix(i);
        end=scan(n,lane);
        if (lane==31) sums[warp]=end;
    }
    __syncthreads();
    if (!warp) {
        unsigned total=scan(lane<16 ? sums[lane] : 0u,lane);
        __syncwarp();
        if (lane<16) sums[lane]=total;
        if (lane==15) finish(out,total);
    }
    __syncthreads();
    if (n) h.emit(i,(warp ? sums[warp-1] : 0u)+end-n,out);
    __syncthreads();
    if (active) source[h.position(e,warp,rank)]=i;
    __syncthreads();
    if (i<rows(sums[15])) gather(out,i,source[i],weights);
}

inline cudaError_t enqueue(const int *ids, const float *weights, const uint64_t *resident,
                           int tokens, plan *out, cudaStream_t stream) {
    if (!ids || !weights || !resident || !out || tokens<1 || tokens>64) return cudaErrorInvalidValue;
    compact<<<1,routes,0,stream>>>(ids,weights,resident,tokens,out);
    return cudaGetLastError();
}

// Optional fixed-grid consumer. Each 16-byte vector of a selected expert is
// read once from mapped host memory. contiguous [512, vectors] -> [capacity, vectors].
// Launch <<<dim3(512,stripes),256>>>. Reserve capacity=min(tokens*10,512).
static __global__ void stage(const plan *p, const uint4 *mapped, uint4 *bank, size_t vectors) {
    int g=blockIdx.x;
    if (g>=p->n_unique) return;
    int e=p->cold_unique_ids[g];
    for (size_t v=blockIdx.y*blockDim.x+threadIdx.x; v<vectors; v+=gridDim.y*blockDim.x)
        bank[g*vectors+v]=mapped[e*vectors+v];
}

// GGML block_mxfp4, contiguous rows, width a multiple of 32. Offsets in bytes.
// Include all layer projections in one padded, staged expert if desired.
struct mxfp4 {
    const uint8_t *bank;
    size_t expert_stride, matrix_offset, row_stride;
    __device__ float operator()(int g,int c,int k) const {
        const uint8_t *b=bank+g*expert_stride+matrix_offset+c*row_stride+17*(k/32);
        unsigned code=(b[1+(k%16)] >> ((k&16) ? 4 : 0)) & 15;
        // E2M1 magnitudes doubled, packed from low to high nibble.
        int v=(0xc8643210u >> (4*(code&7))) & 15;
        float scale=__uint_as_float(b[0] ? (unsigned(b[0])<<23) : 0x00400000u);
        return (code&8 ? -v : v)*(0.5f*scale);
    }
};

// One grouped projection launch per matrix. A warp reuses each decoded weight
// across four token rows. Reader(g, output_channel, input_channel) reads ONLY
// staged bank g. Use a format-specific reader for packed tensors. For a down
// projection pass route_input=true. Scatter to original slots for ordered
// weighting/reduction by the caller. Launch <<<dim3(512,ceil(cols/8)),256>>>.
template<class Reader>
__global__ void project(const plan *p, Reader read, const float *input, int width, int cols,
                        float *route_output, bool route_input) {
    int g=blockIdx.x, c=blockIdx.y*8+threadIdx.x/32, lane=threadIdx.x%32;
    if (g>=p->n_unique || c>=cols) return;
    int stop=p->cold_offsets[g+1];
    for (int a=p->cold_offsets[g]; a<stop; a+=4) {
        int src[4];
        float dot[4]={};
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int r=min(a+j,stop-1);
            src[j]=route_input ? p->cold_route_idx[r] : p->cold_token_idx[r];
        }
        for (int k=lane; k<width; k+=32) {
            float v=read(g,c,k);
            #pragma unroll
            for (int j=0; j<4; ++j)
                if (a+j<stop) dot[j]+=v*input[size_t(src[j])*width+k];
        }
        #pragma unroll
        for (int j=0; j<4; ++j) {
            for (int shift=16; shift; shift/=2)
                dot[j]+=__shfl_down_sync(0xffffffffu,dot[j],shift);
            if (!lane && a+j<stop)
                route_output[size_t(p->cold_route_idx[a+j])*cols+c]=dot[j];
        }
    }
}
#endif
} // namespace chonk_bevy_cold

#if defined(__CUDACC__) || defined(CHONK_LA_CPU_TEST)

// ---- Lookahead prefetch ----

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <math_constants.h>
#define CHONK_HD __host__ __device__
#else
#define CHONK_HD
#endif

namespace chonk_la {
constexpr int E=512, D=3072, Cap=64, MaxK=14;
struct List { int count, id[Cap]; };
struct Probe {
    const float *x, *weight, *gamma, *bias; // FP32 contiguous target tensors
    const unsigned *resident_bitmask;        // 16 words, logical IDs
    int batch, k;
};
struct Scratch {
    unsigned tiles[Cap], rows;
    float scores[Cap][E];
    int picks[MaxK*Cap], index[E];
};
enum Source : int { demand, resident, staged };
struct Route { Source source; int slot; };
CHONK_HD inline Route choose(int cache, int index, int ready) {
    if (cache >= 0) return {resident,cache};
    if (index >= 0 && index < ready) return {staged,index};
    return {demand,-1};
}
#undef CHONK_HD

#ifdef __CUDACC__
__device__ inline float sum32(float x) {
    #pragma unroll
    for (int i=16;i;i>>=1) x += __shfl_down_sync(0xffffffff,x,i);
    return x;
}
struct Pair { float v; int e; };
__device__ inline Pair best(Pair a, Pair b) {
    return (b.v>a.v || (b.v==a.v && b.e<a.e)) ? b : a;
}
__device__ inline Pair winner(Pair a) {
    #pragma unroll
    for (int i=16;i;i>>=1)
        a=best(a,{__shfl_down_sync(0xffffffff,a.v,i),__shfl_down_sync(0xffffffff,a.e,i)});
    return a;
}
// Publication by the last arriving CTA. No inter-block spin or cooperative launch.
__device__ inline bool last(unsigned *counter, unsigned n, int *flag) {
    __syncthreads();
    if (!threadIdx.x) {
        *flag = __nv_atomic_fetch_add(counter,1u,__NV_ATOMIC_ACQ_REL,__NV_THREAD_SCOPE_DEVICE)==n-1;
        if (*flag) __nv_atomic_store_n(counter,0u,__NV_ATOMIC_RELAXED,__NV_THREAD_SCOPE_DEVICE);
    }
    __syncthreads();
    return *flag != 0;
}

static __global__ void chonk_lookahead_probe_kernel(Probe p, Scratch *s, List *out) {
    const int t=threadIdx.x, warp=t/32, lane=t%32, row=blockIdx.y, e=blockIdx.x*8+warp;
    __shared__ float u[D], partial[8], scale;
    __shared__ Pair top[8];
    __shared__ int flag, first[E];
    float ss=0;
    #pragma unroll
    for (int j=t;j<D;j+=256) {
        float v=p.x[row*D+j];
        ss=fmaf(v,v,ss);
        u[j]=v*p.gamma[j];
    }
    ss=sum32(ss);
    if (!lane) partial[warp]=ss;
    __syncthreads();
    if (!warp) {
        float norm=sum32(lane<8 ? partial[lane] : 0.f);
        if (!lane) scale=rsqrtf(norm/D+1.e-5f);
    }
    float dot=0;
    #pragma unroll 8
    for (int j=lane;j<D;j+=32) dot=fmaf(p.weight[e*D+j],u[j],dot);
    dot=sum32(dot);
    __syncthreads();
    if (!lane) s->scores[row][e]=1.f/(1.f+__expf(-dot*scale))+p.bias[e];
    if (!last(&s->tiles[row],64,&flag)) return;

    Pair a{s->scores[row][t],t}, b{s->scores[row][t+256],t+256};
    for (int rank=0;rank<p.k;++rank) {
        Pair win=winner(best(a,b));
        if (!lane) top[warp]=win;
        __syncthreads();
        if (!warp) {
            win=winner(top[lane%8]);
            if (!lane) {
                flag=win.e;
                bool hot=(p.resident_bitmask[win.e/32]>>(win.e%32))&1u;
                s->picks[rank*p.batch+row]=hot ? -1 : win.e;
            }
        }
        __syncthreads();
        int selected=flag;
        if (a.e==selected) a.v=-CUDART_INF_F;
        if (b.e==selected) b.v=-CUDART_INF_F;
    }
    if (!last(&s->rows,p.batch,&flag)) return;
    first[t]=first[t+256]=MaxK*Cap;
    s->index[t]=s->index[t+256]=-1;
    __syncthreads();
    const int n=p.batch*p.k;
    for (int i=t;i<n;i+=256) {
        int id=s->picks[i];
        if (id>=0) atomicMin(first+id,i);
    }
    __syncthreads();
    if (!warp) {
        int count=0;
        for (int base=0;base<n && count<Cap;base+=32) {
            int i=base+lane, id=i<n?s->picks[i]:-1;
            unsigned mask=__ballot_sync(0xffffffff,id>=0 && first[id]==i);
            int pos=count+__popc(mask&((1u<<lane)-1));
            if ((mask>>lane&1u) && pos<Cap) {
                s->index[id]=pos;
                out->id[pos]=id;
            }
            count+=__popc(mask);
        }
        if (!lane) out->count=min(count,Cap);
    }
}

static __global__ void chonk_prefetch_resolve_kernel(const int *truth, int n,
        const int *cache, const Scratch *s, int ready, Route *result) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        int e=truth[i]; // original compact logical IDs [0,512), before bank split
        result[i]=choose(cache[e],ready?s->index[e]:-1,ready);
    }
}
#endif

// Each row describes the exact two byte ranges for one logical expert.
// Rows with no source (pinned hot bank) must be masked resident at probe.
struct Row { const char *up, *down; };
struct Bank { const Row *rows; size_t up, down; };
struct Ticket { uint64_t serial; int target; };
enum Phase { idle, probing, copying, reading, draining, failed };
struct Slot {
    Phase phase=idle;
    Ticket key{};
    int issued=0, batch=0;
    size_t stride=0;
    List *host=nullptr, *mapped=nullptr;
    char *data=nullptr;
    Scratch *scratch=nullptr;
    cudaEvent_t probe{}, done[Cap]{}, release{};
    cudaStream_t reader{};
    Bank bank{};
};

class Ring {
    Slot slots[2]{};
    cudaStream_t stream_h2d{};
    uint64_t serial=0;
    size_t capacity;
    static void check(cudaError_t e) {
        if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    }
    static bool complete(cudaEvent_t e) {
        auto result=cudaEventQuery(e);
        if (result==cudaErrorNotReady) return false;
        check(result);
        return true;
    }
    Slot &get(Ticket key) {
        if (key.target<1) throw std::logic_error("invalid ticket");
        Slot &s=slots[(key.target-1)&1];
        if (!key.serial || s.key.serial!=key.serial || s.key.target!=key.target)
            throw std::logic_error("stale prefetch generation");
        return s;
    }
    void cleanup() noexcept {
        if (stream_h2d) cudaStreamSynchronize(stream_h2d);
        for (Slot &s:slots) {
            if (s.probe) cudaEventDestroy(s.probe);
            if (s.release) cudaEventDestroy(s.release);
            for (auto event:s.done) if (event) cudaEventDestroy(event);
            if (s.scratch) cudaFree(s.scratch);
            if (s.data) cudaFree(s.data);
            if (s.host) cudaFreeHost(s.host);
        }
        if (stream_h2d) cudaStreamDestroy(stream_h2d);
    }
public:
    Ring(const Ring&)=delete;
    Ring& operator=(const Ring&)=delete;
    explicit Ring(size_t max_stride): capacity(max_stride) {
        if (!capacity || capacity>SIZE_MAX/Cap) throw std::invalid_argument("stride");
        try {
            check(cudaStreamCreateWithFlags(&stream_h2d,cudaStreamNonBlocking));
            for (Slot &s:slots) {
                check(cudaMalloc(&s.data,capacity*Cap));
                check(cudaMalloc(&s.scratch,sizeof(Scratch)));
                check(cudaMemsetAsync(s.scratch,0,sizeof(Scratch),stream_h2d));
                check(cudaHostAlloc(&s.host,sizeof(List),cudaHostAllocMapped));
                check(cudaHostGetDevicePointer(&s.mapped,s.host,0));
                check(cudaEventCreateWithFlags(&s.probe,cudaEventDisableTiming));
                check(cudaEventCreateWithFlags(&s.release,cudaEventDisableTiming));
                for (auto &event:s.done) check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
            }
            check(cudaStreamSynchronize(stream_h2d)); // initialization only
        } catch (...) { cleanup(); throw; }
    }
    // Single submitting thread, one CUDA device. Drain all user streams before destruction.
    ~Ring() { cleanup(); }

    // target is L+1. Slot parity uses the producer L. Zero serial means bypass.
    Ticket start(int target, Probe p, Bank bank, cudaStream_t stream) {
        if (target<1 || p.batch<1 || p.batch>Cap || p.k<10 || p.k>MaxK ||
            !bank.rows || !bank.up || !bank.down || bank.up>capacity || bank.down>capacity-bank.up ||
            !p.x || !p.gamma || !p.weight || !p.bias || !p.resident_bitmask)
            throw std::invalid_argument("probe inputs");
        Slot &s=slots[(target-1)&1];
        if (s.phase==draining) collected(s.key);
        if (s.phase!=idle) return {};
        s.phase=failed;
        s.key={++serial,target};
        s.batch=p.batch;
        s.bank=bank;
        s.stride=bank.up+bank.down;
        s.issued=0;
#ifdef __CUDACC__
        chonk_lookahead_probe_kernel<<<dim3(64,p.batch),256,0,stream>>>(p,s.scratch,s.mapped);
        check(cudaGetLastError());
#else
        mirror_probe(p,s,stream);
#endif
        check(cudaEventRecord(s.probe,stream));
        s.phase=probing;
        return s.key;
    }
    // Poll from the host between compute submissions. Never call CUDA in a stream callback.
    bool collected(Ticket key) {
        Slot &s=get(key);
        if (s.phase==draining && complete(s.release) &&
            complete(s.issued?s.done[s.issued-1]:s.probe)) s.phase=idle;
        return s.phase==idle;
    }
    bool pump(Ticket key, int budget=Cap) {
        if (budget<0 || budget>Cap) throw std::invalid_argument("budget");
        Slot &s=get(key);
        if (s.phase!=probing || !complete(s.probe)) return false;
        s.phase=failed;
        int n=s.host->count;
        if (n<0 || n>Cap) throw std::logic_error("bad list");
        for (int i=0;i<n && i<budget;++i) {
            int id=s.host->id[i];
            if (id<0 || id>=E) throw std::logic_error("bad ID");
            Row src=s.bank.rows[id];
            if (!src.up || !src.down) break; // stop at first unavailable pair
            char *dst=s.data+i*s.stride;
            check(cudaMemcpyAsync(dst,src.up,s.bank.up,cudaMemcpyHostToDevice,stream_h2d));
            check(cudaMemcpyAsync(dst+s.bank.up,src.down,s.bank.down,cudaMemcpyHostToDevice,stream_h2d));
            check(cudaEventRecord(s.done[i],stream_h2d));
            ++s.issued;
        }
        s.phase=copying;
        return true;
    }
    struct View { const char *base; size_t stride; int ready, issued; };
    View resolve(Ticket key, int target, const int *truth, int batch, const int *cache,
                 Route *result, cudaStream_t stream) {
        Slot &s=get(key);
        if ((s.phase!=probing && s.phase!=copying) || target!=key.target ||
            batch!=s.batch || !truth || !cache || !result) throw std::logic_error("bad resolve");
        s.phase=failed;
        int lo=0, hi=s.issued;
        while (lo<hi) {
            int mid=(lo+hi+1)/2;
            if (complete(s.done[mid-1])) lo=mid;
            else hi=mid-1;
        }
        if (lo) check(cudaStreamWaitEvent(stream,s.done[lo-1],0));
        s.reader=stream;
        int n=batch*10;
#ifdef __CUDACC__
        chonk_prefetch_resolve_kernel<<<(n+127)/128,128,0,stream>>>(truth,n,cache,s.scratch,lo,result);
        check(cudaGetLastError());
#else
        mirror_resolve(truth,n,cache,s.scratch,lo,result);
#endif
        s.phase=reading;
        return {s.data,s.stride,lo,s.issued};
    }
    // Submit after the final reader (join auxiliary streams onto reader first).
    void retire(Ticket key) {
        Slot &s=get(key);
        if (s.phase!=reading) throw std::logic_error("bad retirement");
        s.phase=failed;
        check(cudaEventRecord(s.release,s.reader));
        s.phase=draining;
    }
};
} // namespace chonk_la

#endif

#ifdef __CUDACC__

// ---- Dual-pipe execution ----

#include <cuda_runtime.h>
#include <cstddef>

namespace chonk_pipe {
// One writer per output. mapped is the device alias of CPU-written pinned memory.
__global__ void chonk_add_cpu_partial_kernel(float *__restrict__ out,
        const float *__restrict__ mapped, size_t n) {
    for (size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(blockDim.x)*gridDim.x)
        out[i]+=mapped[i];
}

struct Transfer {
    const void *pinned;
    void *slot;
    size_t bytes;
};
// The caller supplies stable, non-overlapping slots and already-pinned packed weights.
// submit queues weighted GPU contributions on stream, ordered after all copies.
// cpu writes the host alias synchronously. Retain all buffers through stream completion.
template<class Schedule,class Lookup,class Submit,class Cpu>
cudaError_t dual_pipe(const Schedule& plan,Lookup lookup,Submit submit,Cpu cpu,
        float *out,const float *mapped,size_t n,cudaStream_t stream) {
    if (!n) return cudaSuccess;
    if (!out || (!plan.cpu.empty() && !mapped)) return cudaErrorInvalidValue;
    for (int id:plan.gpu) {
        for (Transfer t:lookup(id)) {
            cudaError_t err=cudaMemcpyAsync(t.slot,t.pinned,t.bytes,cudaMemcpyHostToDevice,stream);
            if (err!=cudaSuccess) return err;
        }
    }
    if (!plan.gpu.empty()) {
        cudaError_t err=submit(plan.gpu,out,stream);
        if (err!=cudaSuccess) return err;
    }
    if (!plan.cpu.empty()) {
        cpu(plan.cpu);
        const unsigned blocks=n>65535u*256u ? 65535u : unsigned((n+255)/256);
        chonk_add_cpu_partial_kernel<<<blocks,256,0,stream>>>(out,mapped,n);
        return cudaGetLastError();
    }
    return cudaSuccess;
}
} // namespace chonk_pipe
#endif

#endif

#if defined(GGML_CUDA_INTERNAL_CACHE_OPS) || defined(CHONK_IQ_DEQUANT_IMPL)

// ---- Fast IQ dequantization ----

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

#endif

#if !defined(__CUDACC__) || defined(CHONK_M131_GROUPED_ONLY) || defined(CHONK_MXFP4_MOE_IMPL)

// ---- SM120a MXFP4 MoE ----

#ifdef __CUDACC__
#include "mmid.cuh"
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

// Each warp computes 16 x 32. Its four-lane groups own complete MXFP8
// blocks, so the Up epilogue needs neither a shared transpose nor an FP32 buffer.
template<bool up>
static __global__ void grouped_mma(const ggml_cuda_mm_id_tile_spec * specs, const block_mxfp4 * w,
        const A8 * a, A8 * mid, const int * slots, float * out, int n, int groups) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const auto tile = specs[blockIdx.y];
    const int count = tile.col_high - tile.col_low;
    if (!count) return;
    const int tid = threadIdx.x, warp = tid/32, lane = tid%32, g = lane/4, t = lane%4;
    const int base = blockIdx.x*64;
    const int y = (warp/2)*16, z = (warp%2)*32;
    const int input = tile.col_low + (tid/4 < count ? tid/4 : 0);
    const A8 * x = a + input*groups;
    const U * src = reinterpret_cast<const U *>(w) + (size_t(tile.expert)*n + base + tid/4)*groups*17;
    __shared__ BlockStage<64> buf[2];
    float d[4][4] = {};
    stage(buf[0], x, src, 0);
    #pragma unroll 1
    for (int k = 0; k < groups; ++k) {
        if (k+1 < groups) {
            if (k) __syncthreads();
            stage(buf[(k+1)%2], x, src, k+1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const auto & s = buf[k%2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const U * lo = s.a[y+g].q[j], * hi = s.a[y+g+8].q[j];
            const U sa = s.a[y+g+8*(t%2)].e[j];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int r = z + h*8 + g;
                const U * b = s.w[r] + (r*groups+k)%4;
                const U q = weight_word(b,j,t);
                asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                             "m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                             "%10, {0,0}, %11, {0,0};"
                             : "+f"(d[h][0]), "+f"(d[h][1]), "+f"(d[h][2]), "+f"(d[h][3])
                             : "r"(lo[t]), "r"(hi[t]), "r"(lo[t+4]), "r"(hi[t+4]),
                               "r"(low(q)), "r"(high(q)), "r"(sa), "r"(weight_scale(b,j)));
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; i += 2) {
        const int r = y + row(lane,i), c = tile.col_low + r;
        if constexpr (up) {
            float peak = 0;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                #pragma unroll
                for (int v = 0; v < 2; ++v) {
                    float f = fmaxf(0.f, 16.f*tanhf(d[h][i+v]*(1.f/16)));
                    d[h][i+v] = f*f;
                    peak = fmaxf(peak, f*f);
                }
            }
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff,peak,2));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff,peak,1));
            const int e = scale_code(__float_as_uint(peak));
            const float inv = __uint_as_float(U(254-e)<<23);
            const int j = (base+z)/32;
            A8 & dst = mid[c*(n/128)+j/4];
            if (r < count && !t) dst.e[j%4] = e;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const U q = __nv_cvt_float2_to_fp8x2(make_float2(d[h][i]*inv, d[h][i+1]*inv),
                                                      __NV_SATFINITE, __NV_E4M3);
                const U next = __shfl_xor_sync(0xffffffff,q,1);
                if (r < count && !(t%2)) dst.q[j%4][h*2+t/2] = q | (next<<16);
            }
        } else if (r < count) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float * dst = out + size_t(slots[c])*n + base + z + 8*h + 2*t;
                dst[0] = d[h][i];
                dst[1] = d[h][i+1];
            }
        }
    }
#endif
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
