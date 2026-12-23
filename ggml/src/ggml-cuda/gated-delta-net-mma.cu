#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "gated-delta-net-mma.cuh"
#include "convert.cuh"
#include "gated_delta_net.cuh"
#include "ggml-cuda-sweep.h"
#include "mma.cuh"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 4;
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            t.x[i] = *reinterpret_cast<const nv_bfloat162 *>(data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            const bf16 x = data[m.index(c, r)];
            const bf16 y = data[m.index(c + 1, r)];
            t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
        }
    }
#else
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int unroll_k = K/16, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll unroll_k
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
// T: type of q, k and v
template <typename T, int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args<T> a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    const int slice = blockIdx.x % (D / V);
    const int h = (blockIdx.x / (D / V)) % a.H;
    const int seq = blockIdx.x / ((D / V) * a.H);
    const int v0 = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * warps, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if constexpr (std::is_same_v<T, float>) {
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    q = *reinterpret_cast<const float4 *>(a.q + off);
                    k = *reinterpret_cast<const float4 *>(a.k + off);
                    return;
                }
            }
            q = make_float4(ggml_cuda_cast<float>(a.q[off]),     ggml_cuda_cast<float>(a.q[off + 1]),
                            ggml_cuda_cast<float>(a.q[off + 2]), ggml_cuda_cast<float>(a.q[off + 3]));
            k = make_float4(ggml_cuda_cast<float>(a.k[off]),     ggml_cuda_cast<float>(a.k[off + 1]),
                            ggml_cuda_cast<float>(a.k[off + 2]), ggml_cuda_cast<float>(a.k[off + 3]));
        }
    };
    // Bound live MMA operands on register-limited CUDA schedules.
#if defined(AMPERE_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
    constexpr int unroll_k = V == 128 ? 2 : D/16;
#else
    constexpr int unroll_k = BLOCKS == 2 ? 2 : D/16;
#endif
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr int  QK_ROWS  = warps * input_rows;
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4 next_q;
    float4 next_k;
    if constexpr (PREFETCH) {
        read_qk(warp * input_rows + sub, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q;
            float4 k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C + warp * input_rows + sub, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + warps - 1) / warps];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : warps)) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc qs;
                acc ks;
                product<D, false, true, unroll_k>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true, unroll_k>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? ggml_cuda_cast<float>(a.v[voff + (t0 + t) * a.sv2 + v]) : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / warps].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D, false, false, unroll_k>(x, s.k, s.k, r, c);
            } else {
                product<D, false, false, unroll_k>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / warps].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
#if defined(AMPERE_MMA_AVAILABLE) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
            // Limit the number of state tiles with live shared loads.
            if constexpr (V == 128) {
                if (j%4 == 3) { __syncwarp(); }
            }
#endif
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}

template <typename T, int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<T, C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}


// Five tokens occupy rows 0..14 of a 16-row WY tile. Only rows 2,5,8,11,14
// carry queries. The last row and the partial chunk tail are identities.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <typename T>
static __global__ __launch_bounds__(256, 1) void gdp3_single(
        const T * q, const T * k, const T * v, const float * g, const float * beta,
        const float * state_in, float * dst, ggml_cuda_gdp_layout a) {
#ifdef AMPERE_MMA_AVAILABLE
    constexpr int C = 16, V = 16, tokens = 5;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s = *reinterpret_cast<shared<C, V> *>(bytes);
    __shared__ float decay[tokens][tokens + 1];
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int h = blockIdx.x, b = blockIdx.y, v0 = blockIdx.z * V;
    const int64_t seq = (int64_t) b * a.n_tokens;
    q += b*a.sq3 + h*a.sq1;
    k += b*a.sk3 + h*a.sk1;
    v += seq*a.sv3 + h*a.sv1 + v0;
    g += b*a.sg3 + h*a.sg1;
    beta += b*a.sb3 + h*a.sb1;
    state_in += b*a.ss3 + h*a.ss2 + v0*a.ss1;
    float * out = dst + (seq*a.H + h)*64 + v0;
    float * state_out = dst + (int64_t) gridDim.y*a.n_tokens*a.H*64 + (((int64_t) b*a.H + h)*64 + v0)*D;

    const int col = (warp % 2)*8;
    acc state[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int row = warp/2*16 + j*64;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = state_in[(col + acc::get_j(i))*a.ss1 + row + acc::get_i(i)];
        }
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += tokens) {
        const int n = min(tokens, int(a.n_tokens - t0));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            store(s.scratch.state, state[j], warp/2*16 + j*64, col);
            const int r = warp + 8*j;
            const int d = lane*4;
            const int64_t ki = (3*t0 + r)*a.sk2 + d;
            const int64_t qi = (t0 + r/3)*a.sq2 + d;
#pragma unroll
            for (int z = 0; z < 4; z += 2) {
                float2 key = {}, query = {};
                if (r < 3*n) {
                    key = make_float2(ggml_cuda_cast<float>(k[ki+z]), ggml_cuda_cast<float>(k[ki+z+1]));
                    if (r%3 == 2) {
                        query = make_float2(ggml_cuda_cast<float>(q[qi+z]), ggml_cuda_cast<float>(q[qi+z+1]));
                    }
                }
                s.k.store2(r, d+z, key);
                s.q.store2(r, d+z, query);
            }
        }
        if (warp == 0) {
            // decay[end][start] includes tokens start..end. Avoid subtracting
            // log prefixes across a large negative gate or dividing by zero.
            const float factor = lane < n ? expf(g[(t0 + lane)*a.sg2]) : 1.f;
            const int end = lane/6, start = lane%6;
            float f = 1.f;
#pragma unroll
            for (int j = 0; j < tokens; ++j) {
                const float x = __shfl_sync(0xffffffff, factor, j);
                if (start <= j && j <= end) {
                    f *= x;
                }
            }
            if (end < tokens) {
                decay[end][start] = f;
            }
            if (lane < C) {
                s.beta[lane] = lane < 3*n ? beta[(3*t0 + lane)*a.sb2] : 0.f;
            }
        }
        __syncthreads();

        // Two warps each for KK', QK', KS and QS.
        acc x;
        if (warp < 2) {
            product<D>(x, s.k, s.k, 0, col);
        } else if (warp < 4) {
            product<D>(x, s.q, s.k, 0, col);
        } else if (warp < 6) {
            product<D, false, true>(x, s.k, s.scratch.state, 0, col);
        } else {
            product<D, false, true>(x, s.q, s.scratch.state, 0, col);
        }
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            const int r = acc::get_i(i), c = col + acc::get_j(i);
            const int t = r/3;
            if (warp < 4) {
                const float p = r < 3*n && c <= r ? x.x[i]*decay[t][c/3 + 1] : 0.f;
                if (warp < 2) {
                    s.lower[r*C + c] = c < r ? p*s.beta[r] : 0.f;
                } else {
                    s.p.store(r, c, p);
                }
            } else if (warp < 6) {
                const float delta = r < 3*n ? s.beta[r]*(ggml_cuda_cast<float>(v[(t0+t)*a.sv3 + (r%3)*a.sv2 + c])
                                                       - decay[t][0]*x.x[i]) : 0.f;
                s.delta.store(r, c, delta);
            } else {
                x.x[i] = r < 3*n ? decay[t][0]*x.x[i] : 0.f;
            }
        }
        __syncthreads();

        // Each half warp inverts one row of the unit lower triangular matrix.
        const int row = tid/16, c = lane%16;
        float y = row == c ? 1.f : -s.lower[row*C + c];
#pragma unroll
        for (int p = C - 2; p > 0; --p) {
            const float pivot = __shfl_sync(0xffffffff, y, p, 16);
            if (p < row && c < p) {
                y -= pivot*s.lower[p*C + c];
            }
        }
        s.inverse.store(row, c, y);
        __syncthreads();
        if (warp < 2) {
            acc solved;
            product<C, false, true>(solved, s.inverse, s.delta, 0, col);
            store(s.scratch.solved, solved, 0, col);
        }
        __syncthreads();
        if (warp >= 6) {
            acc correction;
            product<C, false, true>(correction, s.p, s.scratch.solved, 0, col);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int r = acc::get_i(i);
                if (r < 3*n && r%3 == 2) {
                    out[(t0 + r/3)*a.H*64 + col + acc::get_j(i)] = (x.x[i] + correction.x[i])*a.scale;
                }
            }
        }
        const int idx = s.scratch.solved.index(row, c);
        const float e = __bfloat162float(s.scratch.solved.hi[idx]) + __bfloat162float(s.scratch.solved.lo[idx]);
        s.delta.store(row, c, row < 3*n ? e*decay[n-1][row/3 + 1] : 0.f);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay[n-1][0];
            }
            product<C, true, true>(state[j], s.k, s.delta, warp/2*16 + j*64, col);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state_out[(col + acc::get_j(i))*D + warp/2*16 + j*64 + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(q, k, v, g, beta, state_in, dst, a);
    NO_DEVICE_CODE;
#endif
}

enum class gdp_mode { exact, tf32, bf16 };

#ifdef AMPERE_MMA_AVAILABLE
// A and B are addressed in logical (row, k) and (column, k) order.
// TF32 uses two k8 instructions for the same K extent as one BF16 k16.
template <gdp_mode mode, int K, int AR, int AK, int BC, int BK>
static __device__ __forceinline__ void gdp_product(acc & dst, const float * a, const float * b) {
    constexpr int step = mode == gdp_mode::tf32 ? 8 : 16;
    const int group = threadIdx.x/4, lane = threadIdx.x%4;
#pragma unroll 2
    for (int k = 0; k < K; k += step) {
        if constexpr (mode == gdp_mode::tf32) {
            tile<16, 8, float> ax;
            tile<8, 8, float> bx;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float f = a[(group + 8*(i%2))*AR + (k + lane + 4*(i/2))*AK];
                asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(reinterpret_cast<unsigned &>(ax.x[i])) : "f"(f));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float f = b[group*BC + (k + lane + 4*i)*BK];
                asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(reinterpret_cast<unsigned &>(bx.x[i])) : "f"(f));
            }
            mma(dst, ax, bx);
        } else {
            a_tile ah, al;
            b_tile bh, bl;
            auto pack = [](float x, float y, nv_bfloat162 & hi, nv_bfloat162 & lo) {
                hi = __float22bfloat162_rn(make_float2(x, y));
                if constexpr (mode == gdp_mode::exact) {
                    const float2 h = __bfloat1622float2(hi);
                    lo = __float22bfloat162_rn(make_float2(x-h.x, y-h.y));
                }
            };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j = (group + 8*(i%2))*AR + (k + 2*lane + 8*(i/2))*AK;
                pack(a[j], a[j+AK], ah.x[i], al.x[i]);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int j = group*BC + (k + 2*lane + 8*i)*BK;
                pack(b[j], b[j+BK], bh.x[i], bl.x[i]);
            }
            if constexpr (mode == gdp_mode::exact) {
                mma(dst, al, bh);
                mma(dst, ah, bl);
            }
            mma(dst, ah, bh);
        }
    }
}

// Eight warps split the narrow 48x8 and 16x8 products by row. Four
// lanes reduce each dot in FP32, without padding either operand.
template <int rows>
static __device__ __forceinline__ void gdp_narrow(float * dst, const float * lhs, const float * rhs,
                                                  const float * add, int stride, int valid, float scale) {
    const int col = threadIdx.x/4, lane = threadIdx.x%4;
#pragma unroll
    for (int j = 0; j < rows/8; ++j) {
        const int r = threadIdx.y + 8*j;
        float sum = 0.f;
#pragma unroll 3
        for (int i = 0; i < 48; i += 4) {
            sum = fmaf(lhs[48*r+i+lane], rhs[8*(i+lane)+col], sum);
        }
        sum = warp_reduce_sum<4>(sum);
        if (!lane && r < valid) {
            dst[r*stride+col] = add ? (sum + add[8*r+col])*scale : sum;
        }
    }
}
#endif

template <typename T, gdp_mode mode>
static __global__ __launch_bounds__(256, 2) void gdp3_v2(
        const T * q, const T * k, const T * v, const float * g, const float * beta,
        const float * state_in, float * dst, ggml_cuda_gdp_layout a) {
#ifdef AMPERE_MMA_AVAILABLE
    constexpr int C = 48, V = 8, tokens = C/3, pitch = D + 4;
    struct workspace {
        // [K; Q; state^T]. After the projections the last 24 rows
        // hold the inverse and three 16x16 intermediate products.
        float data[(C+tokens+V)*pitch];
        float p[tokens*C], delta[C*V], solved[C*V], qs[tokens*V];
        float decay[tokens][tokens+1], beta[C];
    };
    static_assert(sizeof(workspace) <= 48*1024 && (tokens+V)*pitch >= C*C+3*256);
    __shared__ workspace s;
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp*32 + lane;
    const int h = blockIdx.x, b = blockIdx.y, v0 = blockIdx.z*V;
    const int64_t seq = (int64_t) b*a.n_tokens;
    q += b*a.sq3 + h*a.sq1;
    k += b*a.sk3 + h*a.sk1;
    v += seq*a.sv3 + h*a.sv1 + v0;
    g += b*a.sg3 + h*a.sg1;
    beta += b*a.sb3 + h*a.sb1;
    state_in += b*a.ss3 + h*a.ss2 + v0*a.ss1;
    float * out = dst + (seq*a.H+h)*64 + v0;
    float * state_out = dst + (int64_t) gridDim.y*a.n_tokens*a.H*64 + (((int64_t) b*a.H+h)*64+v0)*D;

    acc state;
#pragma unroll
    for (int i = 0; i < acc::ne; ++i) {
        state.x[i] = state_in[acc::get_j(i)*a.ss1 + warp*16 + acc::get_i(i)];
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += tokens) {
        const int n = min(tokens, int(a.n_tokens-t0));
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            s.data[(C+tokens+acc::get_j(i))*pitch + warp*16 + acc::get_i(i)] = state.x[i];
        }
#pragma unroll
        for (int r = warp; r < C+tokens; r += 8) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = 4*lane+j;
                float x = 0.f;
                if (r < 3*n) {
                    x = ggml_cuda_cast<float>(k[(3*t0+r)*a.sk2+d]);
                } else if (r >= C && r-C < n) {
                    x = ggml_cuda_cast<float>(q[(t0+r-C)*a.sq2+d]);
                }
                s.data[r*pitch+d] = x;
            }
        }
        if (tid < C) {
            s.beta[tid] = tid < 3*n ? beta[(3*t0+tid)*a.sb2] : 0.f;
        }
        // Each half-warp builds one end row. Direct products tolerate
        // gates which underflow to zero, including inside a partial tile.
        const int end = tid/16, start = lane%16;
        const float factor = start < n ? expf(g[(t0+start)*a.sg2]) : 1.f;
        float decay = 1.f;
#pragma unroll
        for (int j = 0; j < tokens; ++j) {
            const float f = __shfl_sync(0xffffffff, factor, j, 16);
            if (start <= j && j <= end) { decay *= f; }
        }
        s.decay[end][start] = decay;
        if (start == 0) { s.decay[end][tokens] = 1.f; }
        __syncthreads();

        // Six warps cover the diagonal and strict lower blocks of KK'
        // and QK'. The other two project K and Q onto the incoming state.
        const int col = warp < 6 ? 8*warp : C+tokens;
        const int r0 = warp < 6 ? (warp/2)*16 : (warp-6)*16;
        const int r1 = warp < 2 ? 16 : warp < 6 ? 32 : r0+32;
        const int c1 = warp < 6 ? (warp < 4 ? warp%2*8 : 16+warp%2*8) : col;
        acc x, y, z;
        gdp_product<mode, D, pitch, 1, pitch, 1>(x, s.data+r0*pitch, s.data+col*pitch);
        gdp_product<mode, D, pitch, 1, pitch, 1>(y, s.data+r1*pitch, s.data+c1*pitch);
        if (warp < 6) {
            gdp_product<mode, D, pitch, 1, pitch, 1>(z, s.data+C*pitch, s.data+col*pitch);
        }
        __syncthreads();
        float * inv = s.data+C*pitch;
        float * tmp = inv+C*C;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            const int u = acc::get_i(i), w = acc::get_j(i);
            if (warp < 6) {
                const int c = col+w, d = c1+w;
                const int r = r0+u, m = r1+u;
                inv[r*C+c] = c < r ? x.x[i]*s.decay[r/3][c/3+1]*s.beta[r] : 0.f;
                inv[m*C+d] = y.x[i]*s.decay[m/3][d/3+1]*s.beta[m];
                s.p[u*C+c] = c/3 <= u ? z.x[i]*s.decay[u][c/3+1] : 0.f;
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int r = r0+u+j*32;
                    if (r < C) {
                        const float val = r < 3*n ? ggml_cuda_cast<float>(v[(t0+r/3)*a.sv3+(r%3)*a.sv2+w]) : 0.f;
                        s.delta[r*V+w] = s.beta[r]*(val - s.decay[r/3][0]*(j ? y.x[i] : x.x[i]));
                    } else {
                        s.qs[u*V+w] = y.x[i]*s.decay[u][0];
                    }
                }
            }
        }
        __syncthreads();

        // Invert the three diagonal blocks concurrently. Preserve L
        // until the last pivot has been consumed by every half-warp.
        float diag[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            diag[i] = start == end ? 1.f : -inv[(16*i+end)*C+16*i+start];
        }
#pragma unroll
        for (int p = 14; p > 0; --p) {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const float pivot = __shfl_sync(0xffffffff, diag[i], p, 16);
                if (p < end && start < p) { diag[i] -= pivot*inv[(16*i+p)*C+16*i+start]; }
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            inv[(16*i+end)*C+16*i+start] = diag[i];
        }
        __syncthreads();

        // Blocks (2,1), (3,1), (3,2). T_ij = -I_ii L_ij.
        const int br = warp < 2 ? 16 : 32, bc = warp < 4 ? 0 : 16, half_col = warp%2*8;
        float * t = tmp + (warp/2)*256;
        if (warp < 6) {
            acc left;
            gdp_product<mode, 16, C, 1, 1, C>(left, inv+br*C+br, inv+br*C+bc+half_col);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                t[acc::get_i(i)*16+half_col+acc::get_j(i)] = -left.x[i];
            }
        }
        __syncthreads();
        acc right;
        if (warp < 6) {
            gdp_product<mode, 16, 16, 1, 1, C>(right, t, inv+bc*C+bc+half_col);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                inv[(br+acc::get_i(i))*C+bc+half_col+acc::get_j(i)] = right.x[i];
            }
        }
        __syncthreads();
        // I_31 also contains T_32 I_21. Zero the unused upper triangle.
        if (warp == 2 || warp == 3) {
            gdp_product<mode, 16, 16, 1, 1, C>(right, tmp+512, inv+16*C+half_col);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                inv[(32+acc::get_i(i))*C+half_col+acc::get_j(i)] = right.x[i];
            }
        }
        inv[end*C+16+start] = inv[end*C+32+start] = inv[(16+end)*C+32+start] = 0.f;
        __syncthreads();
        gdp_narrow<C>(s.solved, inv, s.delta, nullptr, V, C, 1.f);
        __syncthreads();
        gdp_narrow<tokens>(out+t0*a.H*64, s.p, s.solved, s.qs, a.H*64, n, a.scale);
        for (int i = tid; i < C*V; i += 256) {
            s.delta[i] = s.solved[i]*s.decay[n-1][i/(V*3)+1];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state.x[i] *= s.decay[n-1][0];
        }
        gdp_product<mode, C, 1, pitch, 1, V>(state, s.data+warp*16, s.delta);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < acc::ne; ++i) {
        state_out[acc::get_j(i)*D + warp*16 + acc::get_i(i)] = state.x[i];
    }
#else
    GGML_UNUSED_VARS(q, k, v, g, beta, state_in, dst, a);
    NO_DEVICE_CODE;
#endif
}

static bool gdp_v2_enabled() {
    static const bool enabled = [] {
        const char * env = std::getenv("CHONK_GDP3_V2");
        return env && !std::strcmp(env, "1");
    }();
    return enabled;
}

static gdp_mode gdp_v2_mode() {
    static const gdp_mode mode = [] {
        const char * env = std::getenv("CHONK_GDP3_MMA_MODE");
        if (env && !std::strcmp(env, "tf32")) { return gdp_mode::tf32; }
        if (env && !std::strcmp(env, "bf16")) { return gdp_mode::bf16; }
        return gdp_mode::exact;
    }();
    return mode;
}
#endif

enum class gdn_path {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    slice64,
    whole_head
};

template <typename T>
static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < 64 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (a.n_tokens < 2048) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        const int64_t blocks            = a.H * a.n_seqs * 2;
        const int64_t blocks_nwaves     = (blocks + info.nsm - 1) / info.nsm;
        const int64_t blocks_efficiency = 100 * blocks / (info.nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<T, 16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<T, 16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    return init<T, 16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

template <typename T>
bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

template <typename T>
bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args<T> & a, cudaStream_t stream) {
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    gdn_single<T, 16, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 64>), stream>>>(a);
#else
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<T, 16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<T, 16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        gdn_single<T, 16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template bool ggml_cuda_gdn_mma_supported<float>(int, const ggml_cuda_gdn_mma_args<float> &);
template bool ggml_cuda_gdn_mma_supported<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &);
template bool ggml_cuda_gdn_mma_launch<float>(int, const ggml_cuda_gdn_mma_args<float> &, cudaStream_t);
template bool ggml_cuda_gdn_mma_launch<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &, cudaStream_t);

static thread_local size_t gdp_mma_launches = 0;

size_t ggml_cuda_gdp_mma_launch_count(void) {
    return gdp_mma_launches;
}

bool ggml_cuda_gdp_mma_supported(int device, const ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool enabled = [] {
        const char * env = std::getenv("CHONK_GDP3_MMA");
        return env && env[0] == '1' && env[1] == '\0';
    }();
    // Match select_gdn_mma_path (n_tokens >= 64) so 1..32 token speculative verify
    // batches stay on the scalar compact kernel without C=48 chunk-padding overhead.
    return (enabled || gdp_v2_enabled()) && dst->src[0]->ne[1] == 24 && dst->src[0]->ne[2] >= 64 && dst->src[2]->ne[0] == 64 &&
           dst->op_params[1] == 1 && !dst->src[6] && dst->type == GGML_TYPE_F32 &&
           ggml_cuda_gated_delta_product_supported(dst) && ampere_mma_available(ggml_cuda_info().devices[device].cc);
#else
    GGML_UNUSED_VARS(device, dst);
    return false;
#endif
}

bool ggml_cuda_gdp_mma_launch(int device, ggml_tensor * dst, const ggml_cuda_gdp_layout & a, cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_gdp_mma_supported(device, dst)) {
        return false;
    }
    const dim3 grid(a.H, dst->src[0]->ne[3], gdp_v2_enabled() ? 8 : 4);
    auto launch = [&](auto * q) {
        using T = std::remove_pointer_t<decltype(q)>;
        if (gdp_v2_enabled()) {
            auto run = [&](auto mode) {
                gdp3_v2<T, decltype(mode)::value><<<grid, dim3(32, 8), 0, stream>>>(
                    q, (T *) dst->src[1]->data, (T *) dst->src[2]->data, (float *) dst->src[3]->data,
                    (float *) dst->src[4]->data, (float *) dst->src[5]->data, (float *) dst->data, a);
            };
            switch (gdp_v2_mode()) {
                case gdp_mode::exact: return run(std::integral_constant<gdp_mode, gdp_mode::exact>{});
                case gdp_mode::tf32:  return run(std::integral_constant<gdp_mode, gdp_mode::tf32>{});
                case gdp_mode::bf16:  return run(std::integral_constant<gdp_mode, gdp_mode::bf16>{});
            }
        }
        gdp3_single<T><<<grid, dim3(32, 8), sizeof(shared<16, 16>), stream>>>(
            q, (T *) dst->src[1]->data, (T *) dst->src[2]->data, (float *) dst->src[3]->data,
            (float *) dst->src[4]->data, (float *) dst->src[5]->data, (float *) dst->data, a);
    };
    if (dst->src[0]->type == GGML_TYPE_F32) {
        launch((float *) dst->src[0]->data);
    } else {
        launch((nv_bfloat16 *) dst->src[0]->data);
    }
    CUDA_CHECK(cudaGetLastError());
    ++gdp_mma_launches;
    return true;
#else
    GGML_UNUSED_VARS(device, dst, a, stream);
    return false;
#endif
}
