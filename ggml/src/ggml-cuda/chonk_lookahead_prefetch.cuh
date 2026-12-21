#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <math_constants.h>
#define CHONK_HD __host__ __device__
#else
#ifndef CHONK_LA_CPU_TEST
#error Compile this header with nvcc
#endif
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
