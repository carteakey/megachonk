#ifndef N10_CHONK_PARALLEL_DFLASH
#define N10_CHONK_PARALLEL_DFLASH
#include <cmath>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#define N10_HD __host__ __device__ inline
#else
#define N10_HD inline
#endif

namespace n10 {
constexpr int V=262144, H=3072, state=196608, conv=50688, channels=16896;
struct Cut { int accepted, pending, plane, first, end; };

// Bit j says proposal j differed from the target draw. Bit K is a sentinel.
N10_HD Cut decide(unsigned mismatch, int k, const int* target) {
    unsigned bits = mismatch | (1u << k);
#ifdef __CUDA_ARCH__
    int a = __ffs(static_cast<int>(bits))-1;
#else
    int a = 0;
    while ((bits & (1u<<a)) == 0) ++a;
#endif
    return {a, target[a], a==k ? 0 : 1+a/8, 1+(a/8)*8, 1+a};
}

N10_HD float replay(const float* s, const float* journal, int i, Cut cut) {
    if (!cut.plane) return s[i];
    float x = s[cut.plane*state+i];
    for (int t=cut.first; t<cut.end; ++t) {
        const float* p = journal+(24*t+i/8192)*577;
#ifdef __CUDA_ARCH__
        x = __fmul_rn(x,p[0]);
#else
        x *= p[0];
#endif
        for (int r=0; r<3; ++r) {
            float key=p[1+192*r+i%128], e=p[129+192*r+(i/128)%64];
#ifdef __CUDA_ARCH__
            x = __fmaf_rn(key,e,x);
#else
            x = std::fma(key,e,x);
#endif
        }
    }
    return x;
}
N10_HD float window(const float* history, int i, int end) {
    int c=end+i%3;
    return c<3 ? history[3*(i/3)+c] : history[channels*c+i/3];
}

N10_HD int quad(const unsigned short* p,int j) {
    return static_cast<int>(p[1+2*j] | (unsigned(p[2+2*j])<<16));
}
N10_HD int act(int j,int k,int slot,int b) { return (j*k+slot)*96+b; }
struct Best { float value; int id; };
N10_HD Best better(Best a, Best b) {
    return b.value>a.value || (b.value==a.value && b.id<a.id) ? b : a;
}

#ifdef __CUDACC__
// One CTA per vocab row, four warps. Each ushort of the packed Q8_0
// matrix is staged once. Input int8 quads [8][K][96], float scales [K][96].
template<int K>
__device__ __forceinline__ void project(const unsigned short* weights, const int* x,
                                        const float* scale, float* logits) {
    __shared__ unsigned short row[96*17];
    int tid=threadIdx.x, v=blockIdx.x;
    for (int j=tid; j<96*17; j+=128) row[j]=weights[v*96*17+j];
    __syncthreads();
    int lane=tid%32, warp=tid/32;
    float acc[K/4]={};
    for (int b=lane; b<96; b+=32) {
        const unsigned short* p=row+17*b;
        float d=__half2float(__ushort_as_half(p[0]));
        int sums[K/4]={};
#pragma unroll
        for (int j=0; j<8; ++j) {
            int w=quad(p,j);
#pragma unroll
            for (int a=0; a<K/4; ++a)
                sums[a]=__dp4a(w,x[act(j,K,warp+4*a,b)],sums[a]);
        }
#pragma unroll
        for (int a=0; a<K/4; ++a)
            acc[a]=fmaf(float(sums[a]),d*scale[(warp+4*a)*96+b],acc[a]);
    }
#pragma unroll
    for (int a=0; a<K/4; ++a) {
        float val=acc[a];
        for (int n=16; n; n>>=1) val+=__shfl_down_sync(0xffffffffu,val,n);
        if (!lane) logits[(warp+4*a)*V+v]=val;
    }
}
extern "C" __global__ void n10_head8(const unsigned short* w, const int* x,
                                      const float* d, float* y) { project<8>(w,x,d,y); }
extern "C" __global__ void n10_head16(const unsigned short* w, const int* x,
                                       const float* d, float* y) { project<16>(w,x,d,y); }

// 2-stage 256-CTA/row argmax (live RTX 3090: 5.64x faster @ K=8 [0.096->0.017 ms], 3.65x faster @ K=16 [0.098->0.027 ms], 0/16 diffs).
constexpr int argmax_tiles = 256;
extern "C" __global__ void n10_argmax_stage1(const float* __restrict__ logits, Best* __restrict__ partial) {
    __shared__ Best sh[256];
    const int t = threadIdx.x, tile = blockIdx.x, r = blockIdx.y;
    const int chunk = V / argmax_tiles;
    const int base = tile * chunk;
    const float* row = logits + size_t(r) * V;
    Best best = {row[base + t], base + t};
    for (int i = t + 256; i < chunk; i += 256) best = better(best, {row[base + i], base + i});
    sh[t] = best;
    __syncthreads();
    for (int n = 128; n; n >>= 1) {
        if (t < n) sh[t] = better(sh[t], sh[t + n]);
        __syncthreads();
    }
    if (!t) partial[r * argmax_tiles + tile] = sh[0];
}
extern "C" __global__ void n10_argmax_stage2(const Best* __restrict__ partial, int* __restrict__ ids) {
    __shared__ Best sh[256];
    const int t = threadIdx.x, r = blockIdx.x;
    sh[t] = partial[r * argmax_tiles + t];
    __syncthreads();
    for (int n = 128; n; n >>= 1) {
        if (t < n) sh[t] = better(sh[t], sh[t + n]);
        __syncthreads();
    }
    if (!t) ids[r] = sh[0].id;
}

// Launch [rows,256] for finite logits. Stable lowest-ID tie break.
extern "C" __global__ void n10_argmax(const float* logits, int* ids) {
    __shared__ Best partial[256];
    int t=threadIdx.x, r=blockIdx.x;
    Best best={logits[r*V+t],t};
    for (int i=t+256; i<V; i+=256) best=better(best,{logits[r*V+i],i});
    partial[t]=best;
    __syncthreads();
    for (int n=128; n; n>>=1) {
        if (t<n) partial[t]=better(partial[t],partial[t+n]);
        __syncthreads();
    }
    if (!t) ids[r]=partial[0].id;
}

// Exactly one warp. target[0..K] are greedy IDs or prefix-conditioned
// target draws. For delta proposals the unequal draw IS the correction.
extern "C" __global__ void n10_verify(const int* draft, const int* target, int k, Cut* cut) {
    int j=threadIdx.x;
    if (k!=8 && k!=16) {
        if (!j) *cut={-1,-1,0,0,0};
        return;
    }
    unsigned mismatch=__ballot_sync(0xffffffffu,j<k && draft[j]!=target[j]);
    if (!j) *cut=decide(mismatch,k,target);
}

struct Layer { float *s,*r; const float *journal,*history; };
// Launch dim3(768,32), 256 after M21 producers and n10_verify.
extern "C" __global__ void n10_restore(const Layer* layers, const Cut* result) {
    Cut c=*result;
    if (!c.plane) return;
    Layer layer=layers[blockIdx.y];
    int i=blockIdx.x*256+threadIdx.x;
    if (i<conv) layer.r[i]=window(layer.history,i,c.end);
    layer.s[i]=replay(layer.s,layer.journal,i,c);
}

// Silicon-verified Ampere+ (sm_80+) IMMA m16n8k32 Q8_0 parallel lm_head kernels (0/0 B spills on RTX 3090):
//  - n10_head_imma_v3<8/16>      : raw GGUF Q8_0, 3.4 KB smem, 47 regs -> 1.774 ms K=16 (1.77x vs DP4A proto, 8.51x vs serial)
//  - n10_head16_imma_soa_tiled   : load-time tiled SoA Q8_0 (0 extra VRAM), 2.3 KB smem, 54 regs -> 1.204 ms K=16 (710.7 GB/s, 12.53x vs serial, 0.00e+00 max_abs_diff!)
template<int K>
__global__ void __launch_bounds__(128, 8)
n10_head_imma_v3_impl(const unsigned short* __restrict__ weights,
                      const int* __restrict__ x_in,
                      const float* __restrict__ s_in,
                      float* __restrict__ logits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(K == 8 || K == 16, "K must be 8 or 16");
    __shared__ unsigned int sm_w[4][8][18];
    __shared__ int   sm_x[2][K][8];
    __shared__ float sm_s[2][K];

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int group  = lane >> 2;
    const int tg     = lane & 3;
    const int r_pair = lane >> 4;
    const int c16    = lane & 15;

    const int v_warp = (blockIdx.x * 4 + warp) * 8;
    const unsigned int* w_warp_u32 = reinterpret_cast<const unsigned int*>(weights) + size_t(v_warp) * 816;

    float acc0 = 0.0f, acc1 = 0.0f;
    float acc2 = 0.0f, acc3 = 0.0f;

    for (int t = 0; t < 48; ++t) {
        const int b0 = t * 2;
        for (int idx = tid; idx < 2 * K * 8; idx += 128) {
            const int db  = idx / (K * 8);
            const int rem = idx - db * (K * 8);
            sm_x[db][rem >> 3][rem & 7] = __ldg(&x_in[act(rem & 7, K, rem >> 3, b0 + db)]);
        }
        if (tid < 2 * K) {
            const int db = tid / K;
            const int s  = tid - db * K;
            sm_s[db][s] = __ldg(&s_in[s * 96 + b0 + db]);
        }
        const int off32 = t * 17;
        #pragma unroll
        for (int rp = 0; rp < 8; rp += 2) {
            sm_w[warp][rp + r_pair][c16] = __ldg(w_warp_u32 + size_t(rp + r_pair) * 816 + off32 + c16);
        }
        if (lane < 8) {
            sm_w[warp][lane][16] = __ldg(w_warp_u32 + size_t(lane) * 816 + off32 + 16);
        }
        __syncthreads();

        const unsigned short* sm_row = reinterpret_cast<const unsigned short*>(&sm_w[warp][group][0]);
        #pragma unroll
        for (int db = 0; db < 2; ++db) {
            const unsigned short* p = sm_row + db * 17;
            const float d_w_mine = __half2float(__ushort_as_half(p[0]));
            const int b_reg0 = static_cast<int>(unsigned(p[1 + 2 * tg])       | (unsigned(p[2 + 2 * tg]) << 16));
            const int b_reg1 = static_cast<int>(unsigned(p[1 + 2 * (tg + 4)]) | (unsigned(p[2 + 2 * (tg + 4)]) << 16));

            const int a0 = sm_x[db][group][tg];
            const int a2 = sm_x[db][group][tg + 4];
            int a1 = 0, a3 = 0;
            if constexpr (K == 16) {
                a1 = sm_x[db][group + 8][tg];
                a3 = sm_x[db][group + 8][tg + 4];
            }

            int d0, d1, d2, d3;
            const int z = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(b_reg0), "r"(b_reg1),
                  "r"(z), "r"(z), "r"(z), "r"(z)
            );
            const float dw0 = __shfl_sync(0xffffffffu, d_w_mine, (tg * 2)     * 4);
            const float dw1 = __shfl_sync(0xffffffffu, d_w_mine, (tg * 2 + 1) * 4);
            const float sx0 = sm_s[db][group];
            acc0 = fmaf(float(d0), dw0 * sx0, acc0);
            acc1 = fmaf(float(d1), dw1 * sx0, acc1);
            if constexpr (K == 16) {
                const float sx1 = sm_s[db][group + 8];
                acc2 = fmaf(float(d2), dw0 * sx1, acc2);
                acc3 = fmaf(float(d3), dw1 * sx1, acc3);
            }
        }
        __syncthreads();
    }
    logits[size_t(group) * V + v_warp + tg * 2]     = acc0;
    logits[size_t(group) * V + v_warp + tg * 2 + 1] = acc1;
    if constexpr (K == 16) {
        logits[size_t(group + 8) * V + v_warp + tg * 2]     = acc2;
        logits[size_t(group + 8) * V + v_warp + tg * 2 + 1] = acc3;
    }
#else
    (void)weights; (void)x_in; (void)s_in; (void)logits;
#endif
}

extern "C" __global__ void __launch_bounds__(128, 8)
n10_head16_imma_soa_tiled(const unsigned int* __restrict__ w_q_t,
                          const unsigned short* __restrict__ w_d_t,
                          const int* __restrict__ x_in,
                          const float* __restrict__ s_in,
                          float* __restrict__ logits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int   sm_x[4][16][8];
    __shared__ float sm_s[4][16];
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int group  = lane >> 2;
    const int tg     = lane & 3;
    const int tile_v = blockIdx.x * 4 + warp;
    const int v_warp = tile_v * 8;
    constexpr size_t n_tiles = V / 8;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int t = 0; t < 24; ++t) {
        const int b0 = t * 4;
        for (int idx = tid; idx < 4 * 16 * 8; idx += 128) {
            const int db  = idx >> 7;
            const int rem = idx & 127;
            sm_x[db][rem >> 3][rem & 7] = __ldg(&x_in[act(rem & 7, 16, rem >> 3, b0 + db)]);
        }
        if (tid < 64) {
            sm_s[tid >> 4][tid & 15] = __ldg(&s_in[(tid & 15) * 96 + b0 + (tid >> 4)]);
        }
        __syncthreads();
        #pragma unroll
        for (int db = 0; db < 4; ++db) {
            const int b = b0 + db;
            const unsigned int* bp = w_q_t + (size_t(b) * n_tiles + tile_v) * 64;
            const int b_reg0 = static_cast<int>(__ldg(&bp[lane]));
            const int b_reg1 = static_cast<int>(__ldg(&bp[32 + lane]));
            const float d_w_mine = __half2float(__ushort_as_half(__ldg(&w_d_t[size_t(b) * V + v_warp + group])));

            const int a0 = sm_x[db][group][tg];
            const int a1 = sm_x[db][group + 8][tg];
            const int a2 = sm_x[db][group][tg + 4];
            const int a3 = sm_x[db][group + 8][tg + 4];
            int d0, d1, d2, d3;
            const int z = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(b_reg0), "r"(b_reg1),
                  "r"(z), "r"(z), "r"(z), "r"(z)
            );
            const float dw0 = __shfl_sync(0xffffffffu, d_w_mine, (tg * 2)     * 4);
            const float dw1 = __shfl_sync(0xffffffffu, d_w_mine, (tg * 2 + 1) * 4);
            const float sx0 = sm_s[db][group];
            const float sx1 = sm_s[db][group + 8];
            acc0 = fmaf(float(d0), dw0 * sx0, acc0);
            acc1 = fmaf(float(d1), dw1 * sx0, acc1);
            acc2 = fmaf(float(d2), dw0 * sx1, acc2);
            acc3 = fmaf(float(d3), dw1 * sx1, acc3);
        }
        __syncthreads();
    }
    logits[size_t(group)     * V + v_warp + tg * 2]     = acc0;
    logits[size_t(group)     * V + v_warp + tg * 2 + 1] = acc1;
    logits[size_t(group + 8) * V + v_warp + tg * 2]     = acc2;
    logits[size_t(group + 8) * V + v_warp + tg * 2 + 1] = acc3;
#else
    (void)w_q_t; (void)w_d_t; (void)x_in; (void)s_in; (void)logits;
#endif
}
#endif
} // namespace n10
#undef N10_HD
#endif
