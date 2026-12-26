#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "../graph.cuh"
#include "../common-math.cuh"
#include "../mmq-few.cuh"
#include "../mmvf.cuh"
#include "../mmvq.cuh"
#include "../mmf.cuh"
#include "../common-reduce.cuh"
#include "../quantize.cuh"
#include "../vecdotq.cuh"
#include "ggml-chonk-lmhead.h"

void ggml_cuda_head_few(const ggml_tensor *, const ggml_tensor *, ggml_tensor *, int4 *, ggml_cuda_head_rows, cudaStream_t);

namespace chonk_head {
constexpr int batch = 512;

struct selection {
    int count;
    unsigned lower[4], coarse[4];
    float norms[4], dx[4];
    int ids[cap];
};

__device__ float warp_sum(float a) {
    for (int d = 16; d; d >>= 1) a += __shfl_down_sync(0xffffffff, a, d);
    return a;
}

constexpr int words = 18; // 16 packed ints, scale, scaled sum
// Stage one batch of dequantized rows in the future upper-bound buffer.
// Each lane packs a group. Use double for residuals as in pack_row().
__global__ void pack(const float * w, const char * raw, int stride, int block_bytes, int k,
                     uint4 * codes, half2 * scales, stats * rows) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const int groups = (k+63)/64;
    const float * row = w + r*k;
    double err = 0, norm = 0;
    float peak = 0;
    for (int g = tid; g < groups; g += 128) {
        const int n = min(64, k-g*64);
        const float * a = row + g*64;
        float lo = INFINITY, hi = -INFINITY;
        for (int j = 0; j < n; ++j) {
            lo = fminf(lo, a[j]);
            hi = fmaxf(hi, a[j]);
        }
        const half2 dz = __floats2half2_rn((hi-lo)/3, lo);
        const float2 scale = __half22float2(dz);
        uint4 q = {};
        for (int j = 0; j < n; ++j) {
            const unsigned b = scale.x > 0 ? unsigned(fminf(3, fmaxf(0, (a[j]-scale.y)/scale.x+0.5f))) : 0;
            const unsigned bits = b << (2*(j%16));
            if (j < 16) q.x |= bits;
            else if (j < 32) q.y |= bits;
            else if (j < 48) q.z |= bits;
            else q.w |= bits;
            const double e = double(a[j]) - (double(scale.x)*b + scale.y);
            err += e*e;
            norm += double(a[j])*a[j];
        }
        codes[g*gridDim.x+r] = q;
        scales[g*gridDim.x+r] = dz;
        if (block_bytes && g%4 == 0) {
            const half * dm = (const half *)(raw + r*stride + (g/4)*block_bytes);
            peak = fmaxf(peak, fabsf(__half2float(dm[1])));
        }
    }
    __shared__ double errors[128], norms[128];
    __shared__ float peaks[128];
    errors[tid] = err;
    norms[tid] = norm;
    peaks[tid] = peak;
    __syncthreads();
    for (int d = 64; d; d >>= 1) {
        if (tid < d) {
            errors[tid] += errors[tid+d];
            norms[tid] += norms[tid+d];
            peaks[tid] = fmaxf(peaks[tid], peaks[tid+d]);
        }
        __syncthreads();
    }
    if (!tid) {
        // Affine K dots accumulate scale and offset separately.
        const float bound = float(sqrt(norms[0])) + 126*peaks[0]*sqrtf(float(k));
        rows[r] = {float(sqrt(errors[0]/k)), bound < 60000 ? bound : INFINITY};
    }
}

struct counters {
    unsigned long long calls, graph_calls, dense, admitted;
};

__global__ void record(const selection * s, counters * totals, bool captured) {
    ++totals->calls;
    totals->graph_calls += captured;
    totals->dense += !sparse(s->count);
    totals->admitted += sparse(s->count) ? s->count : 0;
}

// The backend stream owns all scratch. Its address is stable across graphs
// with different M, and table construction is ordered before the first screen.
struct cache {
    const void * key;
    ggml_backend_buffer_t buffer;
    int device, v, k;
    ggml_type type;
    uint4 * codes = nullptr;
    half2 * scales = nullptr;
    stats * rows = nullptr;
    selection * state = nullptr;
    int * packed = nullptr;
    float * upper = nullptr;
    int4 * q = nullptr;
    counters * totals = nullptr;
    counters * mapped = nullptr;
    bool logged = false;

    ~cache() {
        if (!codes) return;
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(codes));
        if (totals) {
            GGML_LOG_INFO("lmhead2bit: calls=%llu graph_calls=%llu dense=%llu sparse_rows=%llu\n",
                          totals->calls, totals->graph_calls, totals->dense, totals->admitted);
            CUDA_CHECK(cudaFreeHost(totals));
        }
    }

    bool build(const ggml_tensor & w, cudaStream_t stream) {
        const auto convert = ggml_get_to_fp32_cuda(type);
        if (!convert) return false;
        const size_t groups = (k+63)/64;
        const size_t table = GGML_PAD(table_bytes(v, k), 16);
        const size_t workspace = GGML_PAD(sizeof(selection), 16) + 4*groups*words*sizeof(int) +
            std::max(4*v, batch*k)*sizeof(float) + ((k+255)/256)*MMQ_FEW_Q8_1_INT4*sizeof(int4);
        size_t free_bytes, total;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total));
        if (free_bytes < table + workspace + (192ull << 20)) return false;
        const auto rc = cudaMalloc(&codes, table + workspace);
        if (rc == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return false;
        }
        CUDA_CHECK(rc);
        scales = (half2 *)(codes + v*groups);
        rows = (stats *)(scales + v*groups);
        state = (selection *)((char *)codes + table);
        packed = (int *)((char *)state + GGML_PAD(sizeof(selection), 16));
        upper = (float *)(packed + 4*groups*words);
        q = (int4 *)(upper + std::max(4*v, batch*k));
        if (ggml_cuda_env_flag("CHONK_LM_HEAD_2BIT_STATS", false)) {
            // Optional, stream-ordered diagnostic writes. Read only at teardown.
            CUDA_CHECK(cudaHostAlloc(&totals, sizeof(counters), cudaHostAllocMapped));
            *totals = {};
            CUDA_CHECK(cudaHostGetDevicePointer(&mapped, totals, 0));
        }
        const int affine = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? int(w.nb[0]) : 0;
        for (int r = 0; r < v; r += batch) {
            const int n = std::min(batch, v-r);
            const char * raw = (const char *)key + r*w.nb[1];
            convert(raw, upper, n*k, stream);
            pack<<<n, 128, 0, stream>>>(upper, raw, w.nb[1], affine, k,
                                        codes+r*groups, scales+r*groups, rows+r);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
};

// Sixteen threads pack one activation group for DP4A.
__global__ void init(selection * s, const float * x, int * packed, int k) {
    const int t = blockIdx.x, tid = threadIdx.x, i = tid%16;
    const int groups = (k+63)/64;
    float norm = 0, dx = 0;
    for (int g = tid/16; g < groups; g += 16) {
        float a[4], peak = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = g*64 + activation_index(i, j);
            a[j] = col < k ? x[t*k+col] : 0;
            peak = fmaxf(peak, fabsf(a[j]));
            norm += a[j]*a[j];
        }
        const unsigned mask = 0xffffu << (tid & 16);
        for (int d = 8; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, d, 16));
        const float scale = peak/127.0f;
        int sum = 0;
        unsigned q = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = scale > 0 ? __float2int_rn(a[j]/scale) : 0;
            q |= (unsigned(b) & 255) << (8*j);
            sum += b;
            const float e = a[j] - scale*b;
            dx += e*e;
        }
        for (int d = 8; d; d >>= 1) sum += __shfl_xor_sync(mask, sum, d, 16);
        int * p = packed + (g*gridDim.x+t)*words;
        p[i] = int(q);
        if (!i) {
            p[16] = __float_as_int(scale);
            p[17] = __float_as_int(scale*sum);
        }
    }
    __shared__ float2 partial[8];
    norm = warp_sum(norm);
    dx = warp_sum(dx);
    if (!(tid%32)) partial[tid/32] = make_float2(norm, dx);
    __syncthreads();
    if (tid < 32) {
        norm = sqrtf(warp_sum(tid < 8 ? partial[tid].x : 0));
        dx = sqrtf(warp_sum(tid < 8 ? partial[tid].y : 0));
        if (!tid) {
            s->norms[t] = norm;
            s->dx[t] = 1.002f*dx + 1e-6f*norm;
            if (!(norm > 0 && norm < 2048 && isfinite(dx))) atomicExch(&s->count, cap+1);
        }
    }
}

__device__ unsigned key(float a) {
    const unsigned b = __float_as_uint(a);
    return b ^ (b >> 31 ? 0xffffffffu : 0x80000000u);
}

__device__ float value(unsigned b) {
    return __uint_as_float(b ^ (b >> 31 ? 0x80000000u : 0xffffffffu));
}

__device__ unsigned warp_max(unsigned x) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffff, x);
#else
    for (int d = 16; d; d >>= 1) x = max(x, __shfl_down_sync(0xffffffff, x, d));
    return x;
#endif
}

// One lane per row. A warp reads four aligned 128-byte code segments
// plus one scale segment per group. Broadcast the packed activation from
// shared memory, reusing each weight load and unpack across all M columns.
template<int M>
__global__ void screen(const uint4 * __restrict__ codes, const half2 * __restrict__ scales,
        const stats * rows, const int * packed, float * upper, selection * s,
        int v, int k, float rel, float absolute, float sigma) {
    constexpr int tile = 48; // K=3072 in one shared tile
    __shared__ int x[tile*M*words];
    __shared__ unsigned maxima[2*M][4];
    const int tid = threadIdx.x, r = blockIdx.x*128 + tid;
    const int groups = (k+63)/64, base = r/batch*batch, pitch = min(batch, v-base);
    float sums[M] = {};
    for (int start = 0; start < groups; start += tile) {
        const int n = min(tile, groups-start);
        if (start) __syncthreads();
        for (int i = tid; i < n*M*words; i += 128) x[i] = packed[start*M*words+i];
        __syncthreads();
        if (r >= v) continue;
        for (int g = 0; g < n; ++g) {
            const size_t b = size_t(base)*groups + (start+g)*pitch + (r-base);
            const uint4 q = codes[b];
            const float2 dz = __half22float2(scales[b]);
            int dots[M] = {};
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const unsigned word = j < 4 ? q.x : j < 8 ? q.y : j < 12 ? q.z : q.w;
                const int fields = code_bytes(word, j);
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    dots[t] = ggml_cuda_dp4a(fields, x[(g*M+t)*words+j], dots[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const int * a = x+(g*M+t)*words;
                sums[t] += dz.x*__int_as_float(a[16])*dots[t] + dz.y*__int_as_float(a[17]);
            }
        }
    }
    const stats row = r < v ? rows[r] : stats{};
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float a = sums[t];
        const float e = radius(row, k, s->norms[t], rel, absolute, s->dx[t], sigma);
        if (r < v) {
            if (!isfinite(a) || !isfinite(e) || (absolute > 0.0001f && row.norm*s->norms[t] > 48000)) {
                atomicExch(&s->count, cap+1);
            }
            upper[t*v+r] = a+e;
        }
        const unsigned lo = warp_max(r < v ? key(a-e) : 0);
        const unsigned hi = warp_max(r < v ? key(a) : 0);
        if (!(tid%32)) {
            maxima[2*t][tid/32] = lo;
            maxima[2*t+1][tid/32] = hi;
        }
    }
    __syncthreads();
    if (tid < 2*M) {
        const unsigned * p = maxima[tid];
        atomicMax((tid%2 ? s->coarse : s->lower) + tid/2, max(max(p[0], p[1]), max(p[2], p[3])));
    }
}

__global__ void collect(selection * s, const float * upper, float * dst, int v, int m, float softcap) {
    const int tid = threadIdx.x, r = blockIdx.x*256 + tid, warp = tid/32;
    bool admit = false;
    if (r < v) {
        for (int t = 0; t < m; ++t) {
            admit |= upper[t*v+r] >= threshold(value(s->lower[t]), softcap);
            dst[t*v+r] = -INFINITY;
        }
    }
    __shared__ int offsets[8];
    const unsigned mask = __ballot_sync(0xffffffff, admit);
    if (!(tid%32)) offsets[warp] = __popc(mask);
    __syncthreads();
    if (!tid) {
        int total = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) total += offsets[i];
        int pos = total ? atomicAdd(&s->count, total) : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int n = offsets[i];
            offsets[i] = pos;
            pos += n;
        }
    }
    __syncthreads();
    if (admit) {
        const int i = offsets[warp] + __popc(mask & ((1u << (tid%32))-1));
        if (i < cap) s->ids[i] = r;
    }
}

// A fixed grid covers the shortlist in one trip. Overflow walks all rows
// with the same grid and reduction, without launching V idle blocks.
template<ggml_type T, int M>
__global__ void rescore_q(ggml_cuda_head_rows rows, const void * w, const block_q8_1 * x,
                          float * dst, int v, int k, int pitch) {
    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    constexpr int vdr = T == GGML_TYPE_Q6_K ? VDR_Q6_K_Q8_1_MMVQ :
                        T == GGML_TYPE_Q5_K ? VDR_Q5_K_Q8_1_MMVQ :
                        T == GGML_TYPE_Q4_K ? VDR_Q4_K_Q8_1_MMVQ : VDR_Q8_0_Q8_1_MMVQ;
    constexpr int lanes = ggml_cuda_type_traits<T>::qi/vdr;
    constexpr auto dot = T == GGML_TYPE_Q6_K ? vec_dot_q6_K_q8_1 :
                         T == GGML_TYPE_Q5_K ? vec_dot_q5_K_q8_1 :
                         T == GGML_TYPE_Q4_K ? vec_dot_q4_K_q8_1 : vec_dot_q8_0_q8_1;
    __shared__ float partial[3][M][32];
    const int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const int limit = rows.limit(v);
    for (int i = blockIdx.x; i < limit; i += gridDim.x) {
        const int r = rows(i);
        float sum[M] = {};
        for (int b = tid/lanes; b < k/qk; b += 128/lanes) {
#pragma unroll
            for (int t = 0; t < M; ++t) {
                sum[t] += dot(w, x+t*pitch+b*(qk/QK8_1), r*(k/qk)+b, vdr*(tid%lanes));
            }
        }
        // MMVQ adds the other three warps in order before its XOR reduction.
        if (warp) {
#pragma unroll
            for (int t = 0; t < M; ++t) partial[warp-1][t][lane] = sum[t];
        }
        __syncthreads();
        if (!warp) {
#pragma unroll
            for (int t = 0; t < M; ++t) {
#pragma unroll
                for (int j = 0; j < 3; ++j) sum[t] += partial[j][t][lane];
                const float a = warp_reduce_sum<32, true>(sum[t]);
                if (!lane) dst[t*v+r] = a;
            }
        }
        __syncthreads();
    }
}

template<class T, int M, bool half_acc>
__global__ void rescore_f(ggml_cuda_head_rows rows, const T * w, const float2 * x, float * dst, int v, int k2) {
    __shared__ float partial[M][8];
    const int tid = threadIdx.x;
    const int limit = rows.limit(v);
    for (int i = blockIdx.x; i < limit; i += gridDim.x) {
        const int r = rows(i);
        float sum[M] = {};
        half2 h[M];
#pragma unroll
        for (int t = 0; t < M; ++t) h[t] = __float2half2_rn(0);
        for (int j = tid; j < k2; j += blockDim.x) {
            const T a = w[size_t(r)*k2+j];
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const float2 b = x[t*k2+j];
                if constexpr (half_acc) {
                    h[t] += a * make_half2(b.x, b.y);
                } else {
                    float2 f;
                    if constexpr (std::is_same_v<T, half2>) f = __half22float2(a);
                    else f = ggml_cuda_cast<float2>(a);
                    ggml_cuda_mad(sum[t], f.x, b.x);
                    ggml_cuda_mad(sum[t], f.y, b.y);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < M; ++t) {
            if constexpr (half_acc) sum[t] = __low2float(h[t]) + __high2float(h[t]);
            const float a = warp_reduce_sum<32, true>(sum[t]);
            if (!(tid%32)) partial[t][tid/32] = a;
        }
        __syncthreads();
        if (tid < 32) {
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const float a = warp_reduce_sum<32, true>(tid < blockDim.x/32 ? partial[t][tid] : 0);
                if (!tid) dst[t*v+r] = a;
            }
        }
        __syncthreads();
    }
}

// Match the block-size search in MMVF (K scalars) and MMF (K/2 pairs).
static int warps(int n) {
    const int trips = (n+511)/512;
    return (n+64*trips-1)/(64*trips);
}

template<class T, int M>
static void launch_mmf(ggml_cuda_head_rows rows, const T * w, const float * x, float * dst,
                       int v, int k, cudaStream_t stream) {
    const int nw = warps(k/2);
    const int smem = nw*16*(32+4)*sizeof(float);
#define HEAD_MMF(N) case N: mul_mat_f<T, 32, M, N, ggml_cuda_head_rows> \
    <<<v/32, dim3(32, N), smem, stream>>>(w, x, dst, k/2, k/2, k/2, v, 1, 0, 0, 0, 1, 0, 0, 0, rows); break
    switch (nw) {
        HEAD_MMF(1); HEAD_MMF(2); HEAD_MMF(3); HEAD_MMF(4);
        HEAD_MMF(5); HEAD_MMF(6); HEAD_MMF(7); HEAD_MMF(8);
    }
#undef HEAD_MMF
}

template<int M>
static void rescore(cache & c, ggml_tensor * dst, bool few, bool mmf, cudaStream_t stream) {
    const int k = c.k, v = c.v;
    const auto * x = static_cast<const float *>(dst->src[1]->data);
    auto * out = static_cast<float *>(dst->data);
    const ggml_cuda_head_rows rows{&c.state->count, c.state->ids, cap};
    if (few) {
        ggml_cuda_head_few(dst->src[0], dst->src[1], dst, c.q, rows, stream);
    } else if (ggml_is_quantized(c.type)) {
        const int padded = GGML_PAD(k, MATRIX_ROW_PADDING);
        quantize_row_q8_1_cuda(x, GGML_TYPE_F32, c.q, k, k, k*M, k*M, padded, M, 1, 1, stream);
#define HEAD_Q(T) case T: rescore_q<T, M><<<cap, 128, 0, stream>>>(rows, c.key, \
        (const block_q8_1 *)c.q, out, v, k, padded/QK8_1); break
        switch (c.type) {
            HEAD_Q(GGML_TYPE_Q6_K);
            HEAD_Q(GGML_TYPE_Q5_K);
            HEAD_Q(GGML_TYPE_Q4_K);
            HEAD_Q(GGML_TYPE_Q8_0);
            default: GGML_ABORT("invalid head type");
        }
#undef HEAD_Q
    } else {
        const auto launch = [&](const auto * a) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(a)>>;
            if (mmf) {
                launch_mmf<T, M>(rows, a, x, out, v, k, stream);
                return;
            }
            const int threads = 32*warps(k);
            if constexpr (std::is_same_v<T, half2>) {
                if (ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED) {
                    rescore_f<T, M, true><<<cap, threads, 0, stream>>>(rows, a, (const float2 *)x, out, v, k/2);
                    return;
                }
            }
            rescore_f<T, M, false><<<cap, threads, 0, stream>>>(rows, a, (const float2 *)x, out, v, k/2);
        };
        if (c.type == GGML_TYPE_F16) launch((const half2 *)c.key);
        else launch((const nv_bfloat162 *)c.key);
    }
}

bool forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst, cudaEvent_t * events) {
    if (!enabled() || !eligible(dst)) return false;
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    if (!w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    const int v = int(w->ne[1]), k = int(w->ne[0]), m = int(x->ne[1]);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const auto stream = ctx.stream();
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (cc < GGML_CUDA_CC_AMPERE || ctx.curr_stream_no != 0) return false;
    const bool capturing = capture != cudaStreamCaptureStatusNone;

    // Choose using the ORIGINAL shape, in the same order as ggml_cuda_mul_mat.
    const bool few = ggml_cuda_should_use_mmq_few(w, x, nullptr, dst, cc);
    const bool mvf = !few && ggml_cuda_should_use_mmvf(w, x->type, dst->type, cc, 32, m, false);
    const bool mmf = !few && !mvf && ggml_cuda_should_use_mmf(w->type, cc, 32, w->ne, w->nb, m, false);
    // GB10 can dispatch an eight-warp MMVQ reduction.
    if (!mvf && !mmf && !few && (cc == GGML_CUDA_CC_GB10 || !ggml_cuda_should_use_mmvq(w->type, cc, m))) return false;

    auto & c = ctx.stream_context().lm_head;
    if (!c || c->key != w->data || c->buffer != w->buffer || c->device != ctx.device || c->v != v || c->k != k || c->type != w->type) {
        if (capturing) return false;
        c.reset(new cache{w->data, w->buffer, ctx.device, v, k, w->type});
        if (!c->build(*w, stream)) {
            GGML_LOG_WARN("lmhead2bit: insufficient headroom or unsupported weights, retaining dense head\n");
        } else {
            GGML_LOG_INFO("lmhead2bit: cached %zu bytes for %d x %d\n", table_bytes(v, k), v, k);
        }
    }
    if (!c->codes) return false;
    if (capturing) ctx.stream_context().lm_head_captured = true;
    auto * s = c->state;
    auto * upper = c->upper;
    auto * out = static_cast<float *>(dst->data);
    const auto * input = static_cast<const float *>(x->data);
    const float sigma = margin_sigma();
    if (events) CUDA_CHECK(cudaEventRecord(events[0], stream));
    CUDA_CHECK(cudaMemsetAsync(s, 0, offsetof(selection, ids), stream));
    init<<<m, 256, 0, stream>>>(s, input, c->packed, k);

    // Q8_1 rounding per group <= sqrt(32)/254 in relative L2, plus
    // half-scale storage. MMVF half accumulators sum at most ceil(k/64)
    // products per lane. Include absolute slack for half subnormals.
    const bool fp16 = w->type == GGML_TYPE_F16;
    const float rel = fp16 ? 0.008f + k*0.000010f : w->type == GGML_TYPE_BF16 ? 0.012f : 0.04f;
    const float absolute = fp16 ? 0.0002f + k*1e-7f : ggml_is_quantized(w->type) ? 0.0006f : 1e-8f;
#define LAUNCH(M) case M: screen<M><<<(v+127)/128, 128, 0, stream>>>(c->codes, c->scales, c->rows, \
        c->packed, upper, s, v, k, rel, absolute, sigma); break
    switch (m) {
        LAUNCH(1);
        LAUNCH(2);
        LAUNCH(3);
        LAUNCH(4);
    }
#undef LAUNCH
    if (events) CUDA_CHECK(cudaEventRecord(events[1], stream));
    float softcap;
    std::memcpy(&softcap, dst->op_params + slot-1, sizeof(softcap));
    collect<<<(v+255)/256, 256, 0, stream>>>(s, upper, out, v, m, softcap);
    if (events) CUDA_CHECK(cudaEventRecord(events[2], stream));
    if (c->mapped) {
        record<<<1, 1, 0, stream>>>(s, c->mapped, capturing);
        if (capturing && !c->logged) {
            GGML_LOG_INFO("lmhead2bit: capturing %s M=%d margin=%s sigma=%g\n",
                          ggml_type_name(c->type), m, sigma > 0 ? "sigma" : "exact", sigma);
            c->logged = true;
        }
    }
    switch (m) {
        case 1: rescore<1>(*c, dst, few, mmf, stream); break;
        case 2: rescore<2>(*c, dst, few, mmf, stream); break;
        case 3: rescore<3>(*c, dst, few, mmf, stream); break;
        case 4: rescore<4>(*c, dst, few, mmf, stream); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
} // namespace chonk_head
#endif
