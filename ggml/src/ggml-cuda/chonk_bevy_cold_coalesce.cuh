#pragma once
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
