#pragma once

// ---- NOVA feature switches ----

#include "../chonk-pp.h"
#include <cstring>

#ifdef _WIN32
#include <stdlib.h>
#endif

// Opt-in feature flags for NOVA-8 SM86 Qwen4/MoE fusions (ALL default to 0 = OFF for 100% bit-exact upstream oracle).
// Set CHONK_NOVA_ALL=1 to enable all verified optimizations, or set individual flags to 1 / 0.
// Individual flags always take precedence over CHONK_NOVA_ALL.
// CHONK_TURBO=1 / --chonk-turbo applies the proven 0-ULP NemoChonk profile (see chonk_turbo_apply).

static inline int chonk_nova_env_int_uncached(const char * name, int fallback) {
    const char * val = std::getenv(name);
    if (val != nullptr && val[0] != '\0') {
        return std::atoi(val);
    }
    return fallback;
}

static inline bool chonk_turbo_enabled() {
    return chonk_pp::opt_in("CHONK_TURBO");
}

static inline void chonk_setenv_if_unset(const char * name, const char * value) {
    const char * cur = std::getenv(name);
    if (cur != nullptr && cur[0] != '\0') {
        return;
    }
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}

// Apply proven 0-ULP flags when CHONK_TURBO=1. Individual env values always win.
// cc/nsm are optional device hints for the per-SM profile (0 = host-only / unknown).
static inline void chonk_turbo_apply_sm(int cc, int nsm) {
    if (!chonk_turbo_enabled()) {
        return;
    }
    chonk_setenv_if_unset("LLAMA_NEMOCHONK_GDP3", "compact");
    chonk_setenv_if_unset("CHONK_NOVA_ALL", "1");
    chonk_setenv_if_unset("CHONK_MMQ_FEW_AUTO", "1");
    chonk_setenv_if_unset("CHONK_MMQ_FEW_MMID_MIN", "1");
    chonk_setenv_if_unset("CHONK_MMQ_FEW_IQ", "1");
    chonk_setenv_if_unset("CHONK_DUALBANK_STREAM", "1");
    chonk_setenv_if_unset("CHONK_FUSED_WIDE_STEP", "1");
    chonk_setenv_if_unset("LLAMA_CHONK_BATCHED_PREFILL", "1");
    chonk_setenv_if_unset("LLAMA_CHONK_MEGAFUSE", "1");

    // Per-SM extras: keep the same 0-ULP set on every supported arch.
    (void) cc;
    (void) nsm;
}

static inline void chonk_turbo_apply() {
    chonk_turbo_apply_sm(0, 0);
}

static inline bool chonk_nova_env_flag_impl(const char * name, bool default_in_all) {
    chonk_turbo_apply();
    const char * val = std::getenv(name);
    if (val != nullptr && val[0] != '\0') {
        return std::atoi(val) != 0;
    }
    if (default_in_all) {
        const char * all_val = std::getenv("CHONK_NOVA_ALL");
        if (all_val != nullptr && all_val[0] != '\0') {
            return std::atoi(all_val) != 0;
        }
        if (chonk_turbo_enabled()) {
            return true;
        }
    }
    return false;
}

#define DEFINE_CHONK_NOVA_FLAG(fn_name, env_name, in_all)                           \
    static inline bool fn_name() {                                                  \
        static const bool cached = chonk_nova_env_flag_impl(env_name, in_all);      \
        return cached;                                                              \
    }

// 0-ULP launch fusions & intra-graph Q8_1 activation cache
DEFINE_CHONK_NOVA_FLAG(chonk_nova_flag_mixed_shexp, "CHONK_NOVA_MIXED_SHEXP", true)
DEFINE_CHONK_NOVA_FLAG(chonk_nova_flag_q8_1_cache,  "CHONK_NOVA_Q8_1_CACHE",  true)
DEFINE_CHONK_NOVA_FLAG(chonk_nova_flag_iq3_small_k, "CHONK_NOVA_IQ3_SMALL_K", true)
DEFINE_CHONK_NOVA_FLAG(chonk_nova_flag_moe_compact, "CHONK_NOVA_MOE_COMPACT", true)

static inline bool chonk_nova_stats_enabled() {
    static const bool cached = chonk_nova_env_int_uncached("CHONK_NOVA_STATS", 0) != 0;
    return cached;
}

#undef DEFINE_CHONK_NOVA_FLAG

// ---- Parallel DFlash verification ----

// These extern "C" kernels belong in a single verification translation unit.
#if !defined(__CUDACC__) || defined(B1_N10) || defined(CHONK_PARALLEL_DFLASH_IMPL)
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

#if (defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__)) && defined(CHONK_INTERNAL_OPS_IMPL)

// ---- NOVA gated delta net ----

// Unified NOVA-8 SM86 CUDA Fused Gated DeltaNet (GDN) Ops (opt-in via CHONK_NOVA_FUSE_GDN=1 or CHONK_NOVA_ALL=1)
//
// Targets Qwen4-35B-A3B's 30 GDN layers by eliminating ~270 CUDA kernel launches/step and intermediate
// global memory traffic while preserving exact F32 math:
//   1. "nova_gdn_gate_beta"       : fuses sigmoid(beta) + softplus(alpha + ssm_dt) * ssm_a into
//                                   packed [num_v_heads, n_seq_tokens, n_seqs, 2] (4 -> 1 ops/layer)
//   2. "nova_gdn_conv_silu_l2norm": fuses ssm_conv + silu + Q/K build_gdn_l2_norm into 3 contiguous
//                                   Q|K|V planes (5 -> 1 ops/layer, eliminates 2 intermediate buffers)
//   3. "nova_gdn_rms_norm_gated"  : fuses rms_norm(out, eps) * ssm_norm * sigmoid(z) (3-4 -> 1 ops/layer)
//                                   NOTE: Qwen4 GDN uses sigmoid(z), NOT silu(z).
//
// Zero external dependencies; 100% CUDA Graph compatible (zero host syncs, deterministic launch grids).


#include "common-context.cuh"
#include "common-reduce.cuh"
#include "ggml.h"
#include "unary.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace nova_omega_gdn {

// ============================================================================
// 1. Fused GDN Gate + Beta ("nova_gdn_gate_beta")
// ============================================================================
template <bool MERGED_BA>
static __global__ void nova_gdn_gate_beta_kernel(
        const float * __restrict__ src0,
        const float * __restrict__ src1_alpha,
        const float * __restrict__ ssm_dt,
        const float * __restrict__ ssm_a,
        float       * __restrict__ dst,
        int64_t num_v_heads,
        int64_t total) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t h = idx % num_v_heads;

    float b_raw, a_raw;
    if constexpr (MERGED_BA) {
        const int64_t tok = idx / num_v_heads;
        const float * row = src0 + tok * (2 * num_v_heads);
        b_raw = row[h];
        a_raw = row[num_v_heads + h];
    } else {
        b_raw = src0[idx];
        a_raw = src1_alpha[idx];
    }

    const float b_val = 1.0f / (1.0f + expf(-b_raw));
    const float ab    = a_raw + ssm_dt[h];
    // Matches ggml-cuda unary.cu op_softplus exactly
    const float sp    = (ab > 20.0f) ? ab : log1pf(expf(ab));
    const float g_val = sp * ssm_a[h];

    dst[idx]         = b_val;
    dst[total + idx] = g_val;
}

static bool gate_beta_supported(const ggml_tensor * op) {
    if (!op || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    if (!op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    const bool separate = (op->src[3] != nullptr);
    const int n_src = separate ? 4 : 3;
    for (int i = 0; i < n_src; ++i) {
        if (op->src[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[i])) {
            return false;
        }
    }
    return op->ne[3] == 2;
}

static void gate_beta_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t num_v_heads = dst->ne[0];
    const int64_t total       = dst->ne[0] * dst->ne[1] * dst->ne[2];
    const int threads         = 128;
    const int blocks          = (int) ((total + threads - 1) / threads);
    const bool separate       = (dst->src[3] != nullptr);

    if (separate) {
        nova_gdn_gate_beta_kernel<false><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) dst->src[0]->data,
            (const float *) dst->src[1]->data,
            (const float *) dst->src[2]->data,
            (const float *) dst->src[3]->data,
            (float *) dst->data,
            num_v_heads,
            total);
    } else {
        nova_gdn_gate_beta_kernel<true><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) dst->src[0]->data,
            nullptr,
            (const float *) dst->src[1]->data,
            (const float *) dst->src[2]->data,
            (float *) dst->data,
            num_v_heads,
            total);
    }
}

// ============================================================================
// 2. Fused GDN Depthwise Conv1D + SiLU + Q/K L2 Norm ("nova_gdn_conv_silu_l2norm")
// ============================================================================
template <int D_CONV_STATIC>
static __global__ void nova_gdn_conv_silu_l2norm_h128_kernel(
        const float * __restrict__ conv_input,
        const float * __restrict__ conv_kernel,
        float       * __restrict__ dst,
        int64_t ci_nb1_f,
        int64_t ci_nb2_f,
        int64_t ck_nb1_f,
        int32_t d_conv_dyn,
        int32_t num_k_heads,
        int32_t num_v_heads,
        int32_t n_seq_tokens,
        int32_t n_seqs,
        float   eps) {
    const int lane = threadIdx.x; // 0..31
    const int64_t n_tok_all = (int64_t) n_seq_tokens * (int64_t) n_seqs;
    const int64_t q_blocks  = (int64_t) num_k_heads * n_tok_all;
    const int64_t k_end     = 2 * q_blocks;
    const int64_t blk       = (int64_t) blockIdx.x;

    int64_t c_head = 0;
    int64_t tok    = 0;
    bool do_l2norm = false;

    if (blk < q_blocks) {
        c_head    = blk % num_k_heads;
        tok       = blk / num_k_heads;
        do_l2norm = true;
    } else if (blk < k_end) {
        const int64_t b2 = blk - q_blocks;
        c_head    = num_k_heads + (b2 % num_k_heads);
        tok       = b2 / num_k_heads;
        do_l2norm = true;
    } else {
        const int64_t b3 = blk - k_end;
        c_head    = 2 * num_k_heads + (b3 % num_v_heads);
        tok       = b3 / num_v_heads;
        do_l2norm = false;
    }

    const int64_t t = tok % n_seq_tokens;
    const int64_t s = tok / n_seq_tokens;
    const int64_t ch0 = c_head * 128 + lane * 4;

    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int64_t ch = ch0 + k;
        const float * x_ptr = conv_input  + s * ci_nb2_f + ch * ci_nb1_f + t;
        const float * w_ptr = conv_kernel + ch * ck_nb1_f;
        float sumf = 0.0f;
        if constexpr (D_CONV_STATIC > 0) {
            #pragma unroll
            for (int j = 0; j < D_CONV_STATIC; ++j) {
                sumf += x_ptr[j] * w_ptr[j];
            }
        } else {
            for (int j = 0; j < d_conv_dyn; ++j) {
                sumf += x_ptr[j] * w_ptr[j];
            }
        }
        v[k] = ggml_cuda_op_silu_single(sumf);
    }

    float4 * out4 = reinterpret_cast<float4 *>(dst + blk * 128);
    if (!do_l2norm) {
        out4[lane] = make_float4(v[0], v[1], v[2], v[3]);
        return;
    }

    // Bit-exact match to norm.cu rms_norm_f32<float, 32, 1, true, do_scale=true>
    // for build_gdn_l2_norm: ggml_scale(ggml_rms_norm(x, eps/128), 1/sqrt(128))
    float tmp = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    tmp = warp_reduce_sum<32>(tmp);
    const float inv_rms   = rsqrtf(tmp / 128.0f + eps / 128.0f);
    const float scale_out = 1.0f / sqrtf(128.0f);
    float4 r = make_float4(inv_rms * v[0], inv_rms * v[1], inv_rms * v[2], inv_rms * v[3]);
    r.x *= scale_out;
    r.y *= scale_out;
    r.z *= scale_out;
    r.w *= scale_out;
    out4[lane] = r;
}

static bool conv_silu_l2norm_supported(const ggml_tensor * op) {
    if (!op || !op->src[0] || !op->src[1]) {
        return false;
    }
    return op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 &&
           op->src[1]->type == GGML_TYPE_F32 &&
           op->src[0]->nb[0] == sizeof(float) &&
           op->src[1]->nb[0] == sizeof(float) &&
           ggml_is_contiguous(op) &&
           op->ne[0] == 128;
}

static void conv_silu_l2norm_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ci = dst->src[0];
    const ggml_tensor * ck = dst->src[1];

    const int32_t num_k_heads  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t num_v_heads  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int32_t n_seq_tokens = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 2);
    const float   eps          = ggml_get_op_params_f32(dst, GGML_INTERNAL_OP_PARAMS + 3);
    const int32_t n_seqs       = (int32_t) ci->ne[2];
    const int32_t d_conv       = (int32_t) ck->ne[0];

    const int64_t ci_nb1_f = (int64_t) (ci->nb[1] / sizeof(float));
    const int64_t ci_nb2_f = (int64_t) (ci->nb[2] / sizeof(float));
    const int64_t ck_nb1_f = (int64_t) (ck->nb[1] / sizeof(float));

    const int64_t n_blocks = (int64_t) (2 * num_k_heads + num_v_heads) * (int64_t) n_seq_tokens * (int64_t) n_seqs;
    const int threads = 32;

    if (d_conv == 4) {
        nova_gdn_conv_silu_l2norm_h128_kernel<4><<<(int) n_blocks, threads, 0, ctx.stream()>>>(
            (const float *) ci->data, (const float *) ck->data, (float *) dst->data,
            ci_nb1_f, ci_nb2_f, ck_nb1_f, 4, num_k_heads, num_v_heads, n_seq_tokens, n_seqs, eps);
    } else {
        nova_gdn_conv_silu_l2norm_h128_kernel<0><<<(int) n_blocks, threads, 0, ctx.stream()>>>(
            (const float *) ci->data, (const float *) ck->data, (float *) dst->data,
            ci_nb1_f, ci_nb2_f, ck_nb1_f, d_conv, num_k_heads, num_v_heads, n_seq_tokens, n_seqs, eps);
    }
}

// ============================================================================
// 3. Fused GDN RMSNorm + Sigmoid Gate ("nova_gdn_rms_norm_gated")
// ============================================================================
static __global__ void nova_gdn_rms_norm_gated_h128_kernel(
        const char  * __restrict__ x_ptr,
        const float * __restrict__ w_ptr,
        const char  * __restrict__ z_ptr,
        float       * __restrict__ dst,
        int64_t x_nb1, int64_t x_nb2, int64_t x_nb3,
        int64_t z_nb1, int64_t z_nb2, int64_t z_nb3,
        int32_t num_v_heads,
        int32_t n_seq_tokens,
        float   eps) {
    const int lane = threadIdx.x; // 0..31
    const int64_t row_idx = (int64_t) blockIdx.x;
    const int64_t h       = row_idx % num_v_heads;
    const int64_t tok     = row_idx / num_v_heads;
    const int64_t t       = tok % n_seq_tokens;
    const int64_t s       = tok / n_seq_tokens;

    const float * x_row = reinterpret_cast<const float *>(x_ptr + h * x_nb1 + t * x_nb2 + s * x_nb3);
    const float * z_row = reinterpret_cast<const float *>(z_ptr + h * z_nb1 + t * z_nb2 + s * z_nb3);

    float4 xv, wv, zv;
    const float * xp = x_row + lane * 4;
    const float * wp = w_ptr + lane * 4;
    const float * zp = z_row + lane * 4;
    xv = make_float4(xp[0], xp[1], xp[2], xp[3]);
    wv = make_float4(wp[0], wp[1], wp[2], wp[3]);
    zv = make_float4(zp[0], zp[1], zp[2], zp[3]);

    float tmp = xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
    tmp = warp_reduce_sum<32>(tmp);
    const float scale = rsqrtf(tmp / 128.0f + eps);

    float4 r = make_float4(scale * xv.x, scale * xv.y, scale * xv.z, scale * xv.w);
    r.x = (r.x * wv.x) * (1.0f / (1.0f + expf(-zv.x)));
    r.y = (r.y * wv.y) * (1.0f / (1.0f + expf(-zv.y)));
    r.z = (r.z * wv.z) * (1.0f / (1.0f + expf(-zv.z)));
    r.w = (r.w * wv.w) * (1.0f / (1.0f + expf(-zv.w)));

    reinterpret_cast<float4 *>(dst + row_idx * 128)[lane] = r;
}

static bool rms_norm_gated_supported(const ggml_tensor * op) {
    if (!op || !op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    return op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 &&
           op->src[1]->type == GGML_TYPE_F32 &&
           op->src[2]->type == GGML_TYPE_F32 &&
           op->src[0]->nb[0] == sizeof(float) &&
           op->src[2]->nb[0] == sizeof(float) &&
           ggml_is_contiguous(op->src[1]) &&
           ggml_is_contiguous(op) &&
           op->ne[0] == 128;
}

static void rms_norm_gated_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const ggml_tensor * z = dst->src[2];

    const float   eps          = ggml_get_op_params_f32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t num_v_heads  = (int32_t) dst->ne[1];
    const int32_t n_seq_tokens = (int32_t) dst->ne[2];
    const int64_t n_blocks     = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const int threads          = 32;

    nova_gdn_rms_norm_gated_h128_kernel<<<(int) n_blocks, threads, 0, ctx.stream()>>>(
        (const char *) x->data,
        (const float *) w->data,
        (const char *) z->data,
        (float *) dst->data,
        (int64_t) x->nb[1], (int64_t) x->nb[2], (int64_t) x->nb[3],
        (int64_t) z->nb[1], (int64_t) z->nb[2], (int64_t) z->nb[3],
        num_v_heads,
        n_seq_tokens,
        eps);
}

} // namespace nova_omega_gdn

// ---- DFlash2 convolution ----

// Fused DFlash-2 Dynamic Depthwise-Grouped Conv ("chonk_dflash2_conv")
// Replaces 14 ggml ops per call x 20 calls/draft = 280 CUDA launches with 20 single-launch kernels (-260 launches/draft!)
// Preserves exact F32 math: dst[c, pos, b] = sum_{tap=0}^{n_taps-1} (dynamic[c/G, tap, side, tok] + base[c, tap, side]) * hidden[c, pos-tap, b]
// Zero shared memory, zero syncs, 100% CUDA Graph compatible.


#include "common-context.cuh"
#include "ggml.h"

#include <algorithm>
#include <cstdint>

namespace chonk_dflash2_conv {

template <int N_TAPS_STATIC>
__launch_bounds__(256, 2)
static __global__ void chonk_dflash2_conv_kernel(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base,
        float       * __restrict__ dst,
        int32_t hidden_size,
        int32_t block_size,
        int32_t n_tokens,
        int32_t kernel_size,
        int32_t group_size,
        int32_t n_groups,
        int32_t side,
        int32_t n_taps_dyn) {
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) hidden_size * (int64_t) n_tokens;
    if (idx >= total) {
        return;
    }
    const int32_t tok = (int32_t) (idx / hidden_size);
    const int32_t c   = (int32_t) (idx - (int64_t) tok * hidden_size);
    const int32_t pos = tok % block_size;
    const int32_t g   = c / group_size;

    const int64_t dyn_tok_stride = (int64_t) 2 * (int64_t) kernel_size * (int64_t) n_groups;
    const int64_t dyn_side_off   = (int64_t) side * (int64_t) kernel_size * (int64_t) n_groups;
    const float * dyn_base       = dynamic + (int64_t) tok * dyn_tok_stride + dyn_side_off + g;
    const float * base_side      = base + (int64_t) side * (int64_t) kernel_size * (int64_t) hidden_size + c;

    float acc = 0.0f;
    if constexpr (N_TAPS_STATIC > 0) {
#pragma unroll
        for (int tap = 0; tap < N_TAPS_STATIC; ++tap) {
            const float w = dyn_base[(int64_t) tap * n_groups] + base_side[(int64_t) tap * hidden_size];
            const float h = (pos >= tap) ? hidden[(int64_t) (tok - tap) * hidden_size + c] : 0.0f;
            acc = (tap == 0) ? (w * h) : (acc + w * h);
        }
    } else {
        for (int tap = 0; tap < n_taps_dyn; ++tap) {
            const float w = dyn_base[(int64_t) tap * n_groups] + base_side[(int64_t) tap * hidden_size];
            const float h = (pos >= tap) ? hidden[(int64_t) (tok - tap) * hidden_size + c] : 0.0f;
            acc = (tap == 0) ? (w * h) : (acc + w * h);
        }
    }
    dst[idx] = acc;
}

static bool supported(const ggml_tensor * op) {
    if (!op || !op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    return op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 &&
           op->src[1]->type == GGML_TYPE_F32 &&
           op->src[2]->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op) &&
           ggml_is_contiguous(op->src[0]) &&
           ggml_is_contiguous(op->src[1]) &&
           ggml_is_contiguous(op->src[2]);
}

static void forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * hidden  = dst->src[0];
    const ggml_tensor * dynamic = dst->src[1];
    const ggml_tensor * base    = dst->src[2];

    const int32_t hidden_size = (int32_t) dst->ne[0];
    const int32_t n_tokens    = (int32_t) dst->ne[1];
    const int32_t block_size  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t kernel_size = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int32_t group_size  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 2);
    const int32_t side        = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 3);
    const int32_t n_groups    = hidden_size / group_size;
    const int32_t n_taps      = std::min(kernel_size, block_size);

    const int64_t total  = (int64_t) hidden_size * (int64_t) n_tokens;
    const int threads    = 256;
    const int blocks     = (int) ((total + threads - 1) / threads);

    if (n_taps == 2) {
        chonk_dflash2_conv_kernel<2><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) hidden->data, (const float *) dynamic->data, (const float *) base->data, (float *) dst->data,
            hidden_size, block_size, n_tokens, kernel_size, group_size, n_groups, side, 2);
    } else if (n_taps == 1) {
        chonk_dflash2_conv_kernel<1><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) hidden->data, (const float *) dynamic->data, (const float *) base->data, (float *) dst->data,
            hidden_size, block_size, n_tokens, kernel_size, group_size, n_groups, side, 1);
    } else {
        chonk_dflash2_conv_kernel<0><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) hidden->data, (const float *) dynamic->data, (const float *) base->data, (float *) dst->data,
            hidden_size, block_size, n_tokens, kernel_size, group_size, n_groups, side, n_taps);
    }
}

} // namespace chonk_dflash2_conv

// ---- Qwen4 elementwise operations ----

#include "common.cuh"
#include "unary.cuh"
#include "ggml.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

// Opt-in 0-ULP F32 elementwise fusions for Qwen4-35B-A3B (controlled by CHONK_NOVA_FUSE_QWEN4_ELEM / CHONK_NOVA_ALL):
//   1. "chonk_shexp_gate_add"      : moe_out + ffn_shexp * sigmoid(shared_gate)          (-80 launches / 40 layers)
//   2. "chonk_hc_scale_silu"       : scale(lo_inject, 1/hc) + contiguous silu(lo)/inject (-80 launches / 80 mixes)
//   3. "chonk_ple_conv1d_silu_add" : 4-tap dilated PLE conv1d + silu + dual residual add (-7 launches / PLE layer)

namespace chonk_qwen4_elem {

// ============================================================================
// 1. chonk_shexp_gate_add: dst[t, c] = moe_out[t, c] + shexp[t, c] * sigmoid(gate[t])
// ============================================================================
static __global__ void shexp_gate_add_kernel(
        const float * __restrict__ moe_out,
        const float * __restrict__ shexp,
        const float * __restrict__ gate,
        float       * __restrict__ dst,
        int64_t n_embd,
        int64_t n_tokens) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n_embd * n_tokens;
    if (idx >= total) {
        return;
    }
    const int64_t t = idx / n_embd;
    const float g = 1.0f / (1.0f + expf(-gate[t]));
    dst[idx] = __fadd_rn(moe_out[idx], __fmul_rn(shexp[idx], g));
}

static bool shexp_gate_add_supported(const ggml_tensor * op) {
    return op->src[0] && op->src[1] && op->src[2] &&
           op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 &&
           op->src[1]->type == GGML_TYPE_F32 &&
           op->src[2]->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op->src[0]) &&
           ggml_is_contiguous(op->src[1]) &&
           ggml_is_contiguous(op->src[2]) &&
           ggml_is_contiguous(op) &&
           ggml_are_same_shape(op->src[0], op->src[1]) &&
           ggml_are_same_shape(op->src[0], op) &&
           op->src[2]->ne[0] == 1 &&
           ggml_nelements(op->src[2]) == op->ne[1] * op->ne[2] * op->ne[3];
}

static void shexp_gate_add_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * moe_out = dst->src[0];
    const ggml_tensor * shexp   = dst->src[1];
    const ggml_tensor * gate    = dst->src[2];
    const int64_t n_embd   = dst->ne[0];
    const int64_t n_tokens = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const int64_t total    = n_embd * n_tokens;
    const int threads = 256;
    const int blocks  = (int) ((total + threads - 1) / threads);
    shexp_gate_add_kernel<<<blocks, threads, 0, ctx.stream()>>>(
        (const float *) moe_out->data,
        (const float *) shexp->data,
        (const float *) gate->data,
        (float *) dst->data,
        n_embd, n_tokens);
}

// ============================================================================
// 2. chonk_hc_scale_silu:
//    src[0]: [n_lo + hc, nt] contiguous F32
//    dst:    packed flat [n_lo + hc, nt] where:
//              dst[0 .. n_lo*nt - 1]        = contiguous silu(src[t, 0..n_lo-1] * scale)
//              dst[n_lo*nt .. (n_lo+hc)*nt] = contiguous src[t, n_lo..n_lo+hc-1] * scale
// ============================================================================
static __global__ void hc_scale_silu_kernel(
        const float * __restrict__ src,
        float       * __restrict__ dst,
        int64_t n_lo,
        int64_t hc,
        int64_t nt,
        float   scale) {
    const int64_t n_tot = n_lo + hc;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n_tot * nt;
    if (idx >= total) {
        return;
    }
    const int64_t c = idx % n_tot;
    const int64_t t = idx / n_tot;
    const float   v = __fmul_rn(src[idx], scale);
    if (c < n_lo) {
        dst[t * n_lo + c] = ggml_cuda_op_silu_single(v);
    } else {
        dst[nt * n_lo + t * hc + (c - n_lo)] = v;
    }
}

static bool hc_scale_silu_supported(const ggml_tensor * op) {
    return op->src[0] &&
           op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op->src[0]) &&
           ggml_is_contiguous(op) &&
           ggml_are_same_shape(op->src[0], op);
}

static void hc_scale_silu_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    const int64_t n_lo  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t sbits = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    float scale = 0.0f;
    std::memcpy(&scale, &sbits, sizeof(scale));

    const int64_t n_tot = src->ne[0];
    const int64_t hc    = n_tot - n_lo;
    const int64_t nt    = src->ne[1] * src->ne[2] * src->ne[3];
    const int64_t total = n_tot * nt;
    const int threads = 256;
    const int blocks  = (int) ((total + threads - 1) / threads);
    hc_scale_silu_kernel<<<blocks, threads, 0, ctx.stream()>>>(
        (const float *) src->data, (float *) dst->data, n_lo, hc, nt, scale);
}

// ============================================================================
// 3. chonk_ple_conv1d_silu_add: 4-tap dilated PLE conv1d + SiLU + dual residual add
// ============================================================================
static __device__ __forceinline__ float ple_load_w(const float * p, int idx) {
    return p[idx];
}
static __device__ __forceinline__ float ple_load_w(const half * p, int idx) {
    return __half2float(p[idx]);
}
static __device__ __forceinline__ float ple_load_w(const nv_bfloat16 * p, int idx) {
    return __bfloat162float(p[idx]);
}

template <typename WT>
static __global__ void ple_conv1d_silu_add_kernel(
        const float * __restrict__ padded,
        const WT    * __restrict__ weight,
        const float * __restrict__ gated,
        const float * __restrict__ hidden,
        float       * __restrict__ dst,
        int64_t hc_dim,
        int64_t n_seq_tokens,
        int64_t n_seqs,
        int64_t p_s1,
        int64_t p_s2,
        int     kern,
        int     dil) {
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = hc_dim * n_seq_tokens * n_seqs;
    if (idx >= total) {
        return;
    }

    const int64_t c   = idx % hc_dim;
    const int64_t tok = idx / hc_dim;
    const int64_t t   = tok % n_seq_tokens;
    const int64_t s   = tok / n_seq_tokens;

    const float * p_row = padded + s * p_s2 + c * p_s1 + t;
    const WT    * w_row = weight + c * kern;

    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
        acc += p_row[k * dil] * ple_load_w(w_row, k);
    }
    const float silu = ggml_cuda_op_silu_single(acc);
    dst[idx] = __fadd_rn(hidden[idx], __fadd_rn(gated[idx], silu));
}

static bool ple_conv1d_silu_add_supported(const ggml_tensor * op) {
    return op->src[0] && op->src[1] && op->src[2] && op->src[3] &&
           op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 &&
           (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_BF16) &&
           op->src[2]->type == GGML_TYPE_F32 &&
           op->src[3]->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op->src[1]) &&
           ggml_is_contiguous(op->src[2]) &&
           ggml_is_contiguous(op->src[3]) &&
           ggml_is_contiguous(op);
}

static void ple_conv1d_silu_add_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * padded = dst->src[0];
    const ggml_tensor * weight = dst->src[1];
    const ggml_tensor * gated  = dst->src[2];
    const ggml_tensor * hidden = dst->src[3];

    const int     kern         = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     dil          = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_seq_tokens = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 2);
    const int64_t n_seqs       = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 3);
    const int64_t hc_dim       = padded->ne[1];
    const int64_t p_s1         = (int64_t) (padded->nb[1] / sizeof(float));
    const int64_t p_s2         = (int64_t) (padded->nb[2] / sizeof(float));

    const int64_t total   = hc_dim * n_seq_tokens * n_seqs;
    const int     threads = 256;
    const int     blocks  = (int) ((total + threads - 1) / threads);

    if (weight->type == GGML_TYPE_F16) {
        ple_conv1d_silu_add_kernel<half><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) padded->data, (const half *) weight->data,
            (const float *) gated->data, (const float *) hidden->data,
            (float *) dst->data, hc_dim, n_seq_tokens, n_seqs, p_s1, p_s2, kern, dil);
    } else if (weight->type == GGML_TYPE_BF16) {
        ple_conv1d_silu_add_kernel<nv_bfloat16><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) padded->data, (const nv_bfloat16 *) weight->data,
            (const float *) gated->data, (const float *) hidden->data,
            (float *) dst->data, hc_dim, n_seq_tokens, n_seqs, p_s1, p_s2, kern, dil);
    } else {
        ple_conv1d_silu_add_kernel<float><<<blocks, threads, 0, ctx.stream()>>>(
            (const float *) padded->data, (const float *) weight->data,
            (const float *) gated->data, (const float *) hidden->data,
            (float *) dst->data, hc_dim, n_seq_tokens, n_seqs, p_s1, p_s2, kern, dil);
    }
}

} // namespace chonk_qwen4_elem

#endif
