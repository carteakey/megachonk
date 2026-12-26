#pragma once

#include "ggml.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// ---- DSA radix selection ----

#ifdef __CUDACC__
#define CHONK_DSA_HD __host__ __device__
#else
#define CHONK_DSA_HD
#endif

namespace chonk_dsa {

// The two-pass bitmaps each hold 2048 words. Wider rows fall back to upstream top_k_radix_cuda.
constexpr int bitmap_cols = 2048 * 32;

inline bool radix_eligible(int64_t ncols, int64_t nrows, int64_t k, int row_threshold) {
    if (ncols < 2048 || ncols > bitmap_cols || nrows <= 0 || nrows > INT32_MAX || k <= 0 || k > 2048) {
        return false;
    }
    return ncols <= bitmap_cols && nrows > row_threshold;
}

inline bool use_bitmaps(int64_t ncols, bool two_pass) {
    return two_pass && ncols <= bitmap_cols;
}

CHONK_DSA_HD inline uint32_t ordered(uint32_t bits) {
    return bits ^ ((0u - (bits >> 31)) | 0x80000000u);
}

struct boundary {
    uint32_t key;
    int rank;
};

// Each thread owns a descending group of eight (last pass four) bins.
struct digit {
    int shift, bins;
    uint32_t mask;

    CHONK_DSA_HD explicit digit(int pass) :
        shift(pass == 0 ? 21 : pass == 1 ? 10 : 0),
        bins(pass == 2 ? 1024 : 2048),
        mask(~((uint32_t(bins - 1) << shift) | ((1u << shift) - 1))) {}

    CHONK_DSA_HD bool matches(uint32_t key, uint32_t prefix) const {
        return (key & mask) == prefix;
    }

    CHONK_DSA_HD int bin(uint32_t key) const {
        return (key >> shift) & (bins - 1);
    }

    CHONK_DSA_HD int count(const int * hist, int tid) const {
        int total = 0;
        for (int i = 0; i < bins/256; ++i) {
            total += hist[bins - 1 - tid*(bins/256) - i];
        }
        return total;
    }

    CHONK_DSA_HD boundary select(const int * hist, int tid, boundary b, int before) const {
        int i = bins - 1 - tid*(bins/256);
        b.rank -= before;
        while (hist[i] < b.rank) {
            b.rank -= hist[i--];
        }
        b.key |= uint32_t(i) << shift;
        return b;
    }
};

CHONK_DSA_HD inline int warp_span(int n) {
    return ((n + 255)/256)*32;
}

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Eight warps compact a bitmap in column order. Each lane owns one contiguous range.
static __device__ __forceinline__ int compact(const unsigned * bits, int words, int * dst, int limit, int * totals) {
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int begin = tid*words / 256;
    const int end = (tid + 1)*words / 256;
    int count = 0;
    for (int i = begin; i < end; ++i) {
        count += __popc(bits[i]);
    }
    int prefix = count;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        const int left = __shfl_up_sync(0xffffffffu, prefix, step);
        if (lane >= step) { prefix += left; }
    }
    if (lane == 31) { totals[warp] = prefix; }
    __syncthreads();
    int pos = prefix - count;
    int total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) { pos += totals[w]; }
        total += totals[w];
    }
    for (int i = begin; i < end; ++i) {
        for (unsigned word = bits[i]; word && pos < limit; word &= word - 1) {
            dst[pos++] = 32*i + __ffs(word) - 1;
        }
    }
    __syncthreads();
    return total;
}
#endif

} // namespace chonk_dsa

#undef CHONK_DSA_HD

// ---- Grouped sweep ----

#ifdef __CUDACC__
#define CHONK_HD __host__ __device__
#else
#define CHONK_HD
#endif

namespace chonk_grouped {
constexpr int experts = 512, ranks = 10, dim = 768, hidden = 4096, J = 64;
constexpr int max_tiles = 128, stripe = 256;
CHONK_HD inline int tiles(int n) { return (n + J - 1)/J; }

// Require whole K reductions. Mirror the NVIDIA MMQ launcher wave threshold
// so the chunk boundary never introduces a split-K fixup on either matrix.
inline int chunk_tiles(int sm) {
    if (sm <= 0) { return 0; }
    for (int t = max_tiles; t > 0; --t) {
        const int u = t*(hidden/128), d = t*(dim/128);
        if (10*u >= 9*((u+sm-1)/sm)*sm && 10*d >= 9*((d+sm-1)/sm)*sm) { return t; }
    }
    return 0;
}

// Walk the original token-major rank slots even though experts ran out of order.
// With CUDA fusion disabled the graph materializes products before adding.
CHONK_HD inline float reduce(const float * x, const float * w, int stride) {
#ifdef __CUDA_ARCH__
    float sum = __fmul_rn(x[0], w[0]);
    for (int r = 1; r < ranks; ++r) {
        sum = __fadd_rn(sum, __fmul_rn(x[r*stride], w[r]));
    }
#else
    volatile float sum = x[0]*w[0];
    for (int r = 1; r < ranks; ++r) {
        volatile float product = x[r*stride]*w[r];
        sum = sum + product;
    }
#endif
    return sum;
}
}
#undef CHONK_HD

// ---- MMQ precision ----

// Only positive decimal widths above the decode range enable the prefill policy.
inline int64_t chonk_prefill_min(const char * s) {
    if (!s || !*s || std::strspn(s, "0123456789") != std::strlen(s)) {
        return 0;
    }
    const auto n = std::strtoll(s, nullptr, 10);
    return n > 32 && n <= INT32_MAX ? n : 0;
}

inline int64_t chonk_mmq_tokens(bool routed, int64_t ne11, int64_t ne12) {
    return routed ? ne12 : ne11;
}

// Explicit precision requests and the existing global override keep their precedence.
inline ggml_prec chonk_mmq_prec(ggml_type type, ggml_prec prec, bool blackwell, int64_t tokens = 0) {
    if (!blackwell || prec == GGML_PREC_Q8) {
        return GGML_PREC_Q8;
    }
    if (type == GGML_TYPE_MXFP4) {
        static const bool w4a4 = [] {
            const char * flag = std::getenv("CHONK_SM120_MXFP4_W4A4");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        static const int64_t min_tokens = chonk_prefill_min(std::getenv("CHONK_SM120_MXFP4_W4A4_PREFILL_MIN"));
        const bool prefill = min_tokens && tokens >= min_tokens;
        return prec == GGML_PREC_Q4 || w4a4 || prefill ? GGML_PREC_Q4 : GGML_PREC_Q8;
    }
    return type == GGML_TYPE_NVFP4 ? GGML_PREC_Q4 : GGML_PREC_Q8;
}

// ---- Q8 cache and policy ----

namespace chonk_q8 {

inline bool enabled(const char * value) { return value && !std::strcmp(value, "1"); }
inline bool row_scaled() {
    static const bool on = enabled(std::getenv("CHONK_PREFILL_Q8_INT8_TC"));
    return on;
}

inline bool mxfp8_requested() {
    static const bool on = enabled(std::getenv("CHONK_PREFILL_Q8_MXFP8_TC"));
    return on;
}

constexpr size_t activation_bytes = 32u << 20;
constexpr size_t weight_bytes = 96u << 20;
constexpr size_t mx_weight_bytes = 144u << 20;
constexpr size_t mx_workspace = 8u << 20;
inline size_t reserve(bool supported = false) {
    if (mxfp8_requested()) {
        return supported ? activation_bytes + mx_weight_bytes + mx_workspace : 0;
    }
    return row_scaled() ? activation_bytes + weight_bytes : 0;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr size_t scale_offset(size_t row, size_t kb, size_t k) {
    const size_t tile = (row/128)*((k+127)/128) + kb/4;
    return tile*512 + row%32*16 + row%128/32*4 + kb%4;
}

constexpr size_t mx_data(size_t rows, size_t k) {
    return (rows*k + 255) & ~size_t(255);
}
constexpr size_t mx_bytes(size_t rows, size_t k) {
    return mx_data(rows,k) + ((rows+127)/128)*((k+127)/128)*512;
}

// Only 2D tensors with packed elements and positive, possibly padded rows.
struct key {
    const void * data;
    size_t k, rows, stride, row_bytes;
    int type;
    bool operator==(const key & other) const {
        return data == other.data && k == other.k && rows == other.rows && stride == other.stride &&
               row_bytes == other.row_bytes && type == other.type;
    }
    bool overlaps(const void * p, size_t bytes) const {
        if (!data || !p || !bytes) { return false; }
        const auto a = uintptr_t(data), b = uintptr_t(p);
        return a <= b ? b-a < (rows-1)*stride + row_bytes : a-b < bytes;
    }
};

inline bool eligible(const key & w, const key & x, const key & y) {
    return w.data && x.data && y.data && w.k && w.k <= 131072 && w.k%32 == 0 &&
           w.rows && w.rows <= 65536 && w.rows%4 == 0 && x.rows >= 512 && x.rows <= 2048 &&
           x.k == w.k && y.k == w.rows && y.rows == x.rows &&
           w.row_bytes == w.k/32*34 && x.row_bytes == x.k*4 && y.row_bytes == y.k*4 &&
           w.stride >= w.row_bytes && x.stride >= x.row_bytes && y.stride >= y.row_bytes &&
           !(w.stride%2 || x.stride%4 || y.stride%4 || uintptr_t(w.data)%2 ||
             uintptr_t(x.data)%4 || uintptr_t(y.data)%4) && x.k*x.rows + x.rows*4 <= activation_bytes;
}

struct cache {
    char * base = nullptr;
    key input{};
    bool scaled = false, mx = false;
    size_t capacity = 0;
    struct entry { key w; size_t offset; };
    entry weights[32]{};
    size_t count = 0, used = 0;
    size_t hits = 0, launches = 0, conversions = 0;
    bool serial = false;

    void graph(bool single_stream) { input = {}; serial = single_stream; }
    void layer() { graph(false); used = count = 0; }
    void written(const void * p, size_t bytes) {
        if (input.overlaps(p, bytes)) { input = {}; }
        for (size_t i = 0; i < count; ++i) {
            if (weights[i].w.overlaps(p, bytes)) { layer(); return; }
        }
    }
    bool reuse(key x, bool row, size_t bytes) {
        if (input == x && scaled == row && capacity >= bytes) { ++hits; return true; }
        input = x;
        scaled = row;
        capacity = bytes;
        return false;
    }
    // WEIGHTS buffers only. Never evict within a layer or convert per tile.
    char * weight(key w, bool & fresh) {
        fresh = false;
        for (size_t i = 0; i < count; ++i) {
            if (weights[i].w == w) { return base + weights[i].offset; }
        }
        const size_t bytes = mx ? mx_bytes(w.rows,w.k) : (w.rows*(w.k + sizeof(float)) + 255) & ~size_t(255);
        if (count == 32 || bytes > (mx ? mx_weight_bytes : weight_bytes)-used) { return nullptr; }
        size_t offset = activation_bytes + used;
        weights[count++] = {w, offset};
        used += bytes;
        fresh = true;
        ++conversions;
        return base + offset;
    }
};

#ifdef __CUDACC__
#define CHONK_Q8_HD __host__ __device__
#else
#define CHONK_Q8_HD
#endif
CHONK_Q8_HD inline int8_t quant(float v, float d) {
    if (d == 0) { return 0; }
    float q = roundf(v/d);
    return int8_t(q < -127 ? -127 : q > 127 ? 127 : q);
}
CHONK_Q8_HD inline float output(int32_t sum, float dw, float dx) {
    return float(sum)*dw*dx;
}
#undef CHONK_Q8_HD

} // namespace chonk_q8

// ---- MXFP4 dot products ----

namespace chonk_mx {
#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define CHONK_MX_INLINE __device__ __forceinline__
using Pair = int2;
#else
#define CHONK_MX_INLINE inline
struct Pair { int x, y; };
#endif

// Unlike __byte_perm, PTX prmt replicates the selected sign bit for selectors 8..15.
CHONK_MX_INLINE uint32_t select4(uint32_t lo, uint32_t hi, uint32_t codes) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    uint32_t result;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(lo), "r"(hi), "r"(codes));
    return result;
#else
    uint32_t result = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned c = (codes >> (4*i)) & 15;
        const unsigned b = ((c & 4 ? hi : lo) >> (8*(c & 3))) & 255;
        result |= (c & 8 ? (b & 128 ? 255u : 0u) : b) << (8*i);
    }
    return result;
#endif
}

CHONK_MX_INLINE uint32_t unpack4(uint32_t codes) {
    // Both tables have clear sign bits. The inactive lookup gives zero.
    // Encode -m as 128-m, then extend bit 6. Both signed zero codes give zero.
    const uint32_t pos = select4(0x03020100, 0x0c080604, codes);
    const uint32_t neg = select4(0x7d7e7f00, 0x74787a7c, codes ^ 0x8888);
    const uint32_t v = pos | neg;
    return v | ((v << 1) & 0x80808080u);
}

CHONK_MX_INLINE Pair unpack(uint32_t q) {
    const uint32_t a = unpack4(q), b = unpack4(q >> 16);
    // ggml stores K[j] and K[j+16] in the same byte.
    return {int(select4(a, b, 0x6420)), int(select4(a, b, 0x7531))};
}

// Each accumulation resets at a scale boundary. Even a full QK=32 block
// has |dot| <= 32*12*128 = 49152 < 2^22. ULP(bias + dot) is exactly one.
constexpr int bias = 0x4b400000;
CHONK_MX_INLINE float from_biased(int u) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __fsub_rn(__int_as_float(u), 12582912.0f);
#else
    float x;
    std::memcpy(&x, &u, sizeof x);
    return x - 12582912.0f;
#endif
}
#undef CHONK_MX_INLINE
} // namespace chonk_mx

#if (defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__)) && !defined(CHONK_MXFP8_TEST)

#include "../common-context.cuh"

// ---- Operation timing ----

namespace chonk_timing {

// Scopes must not nest: the buckets are summed and compared with the time of the whole sample.
enum op { mmq, quant, conv, gdp, fa, indexer, q8_tc, hc, topk, routed, count };

struct interval {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    op kind;
    bool side = false; // on another stream than the sample, overlaps the other buckets
};

struct sample {
    static constexpr int capacity = 256;
    interval spans[capacity];
    interval total;
    cudaStream_t stream = nullptr;
    int used = 0;
    int dropped = 0; // spans past the capacity, their time is reported as other_ms
    bool ok = true;
};

extern thread_local sample * current;

struct scope {
    interval * span = nullptr;
    cudaStream_t stream;

    scope(op kind, cudaStream_t s, bool enabled = true) : stream(s) {
        if (!enabled || !current) { return; }
        if (current->used == sample::capacity) { ++current->dropped; return; }
        span = &current->spans[current->used++];
        span->kind = kind;
        span->side = stream != current->stream;
        current->ok &= cudaEventRecord(span->start, stream) == cudaSuccess;
    }
    ~scope() {
        if (span) { current->ok &= cudaEventRecord(span->stop, stream) == cudaSuccess; }
    }
};

} // namespace chonk_timing

// ---- Shortcut overlap ----

// Dual-stream ShortcutMoE overlap: GDP/DSA mixer + shared expert on aux_stream
// beside routed MoE + PCIe copies. Guarded by CHONK_SHORTCUT_OVERLAP=1.
// Uses cudaEventRecord / cudaStreamWaitEvent via the
// existing concurrent-event fork/join path. Zero cross-stream races.

bool ggml_cuda_shortcut_overlap_enabled();

void ggml_cuda_setup_shortcut_overlap(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph);

// ---- Wide step ----

// [TAG_CHONK_WIDE_STEP] Fused NemoChonk WideResidual step:
//   HC_WRITE (mix @ streams + w * update) + 1 or 2 HC_READ RMSNorms
// in one launch. Guarded by CHONK_FUSED_WIDE_STEP=1 (or CHONK_TURBO=1).
// Row-invariant across T=1..8 and -np 8/-np 32 (one independent block per token).

bool ggml_cuda_fused_wide_step_enabled();

void ggml_cuda_op_wide_step_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mix,
        const ggml_tensor * streams_in,
        const ggml_tensor * w,
        const ggml_tensor * update,
        ggml_tensor *       streams_out,
        const ggml_tensor * read_w0,
        const ggml_tensor * norm_w0,
        ggml_tensor *       read_out0,
        float               eps0,
        const ggml_tensor * read_w1,
        const ggml_tensor * norm_w1,
        ggml_tensor *       read_out1,
        float               eps1);

#if defined(CHONK_INTERNAL_OPS_IMPL)

// ---- Hyper-connections ----

#include "norm-fuse.cuh"

// Graph-level hyper-connection ops of the single sweep. Read and write launch the megafuse kernels in
// chonk/norm-fuse.cu, so CHONK_SWEEP_FUSE_HC runs the same float operations with or without the backend fusion.
namespace chonk_hc {

static bool plain(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static bool streams(const ggml_tensor * t) {
    return plain(t) && ggml_is_matrix(t) && t->ne[0] == 3 && t->ne[1] > 0 && t->ne[1] % 3072 == 0;
}

static float param(const ggml_tensor * op) {
    return ggml_get_op_params_f32(op, GGML_INTERNAL_OP_PARAMS);
}

static bool read_supported(const ggml_tensor * op) {
    return plain(op) && ggml_is_matrix(op) && op->ne[0] == 3072 && streams(op->src[0]) &&
        op->src[0]->ne[1] == ggml_nelements(op) &&
        plain(op->src[1]) && op->src[1]->ne[0] == 3 && ggml_nelements(op->src[1]) == 3 &&
        plain(op->src[2]) && ggml_nelements(op->src[2]) == 3072;
}

static void read_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_hc_read_rms_norm_fused(ctx, dst->src[1], dst->src[0], dst->src[2], dst, param(dst));
}

// src[4], if any, only orders the graph. It is never read.
static bool write_supported(const ggml_tensor * op) {
    return streams(op) && op->view_src && streams(op->src[0]) && ggml_are_same_shape(op, op->src[0]) &&
        plain(op->src[1]) && op->src[1]->ne[0] == 3 && ggml_nelements(op->src[1]) == 9 &&
        plain(op->src[2]) && ggml_nelements(op->src[2]) == 3 &&
        plain(op->src[3]) && ggml_nelements(op->src[3]) == op->ne[1];
}

static void write_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->data == dst->src[0]->data);
    ggml_cuda_op_hc_write_f32(ctx, dst->src[1], dst->src[0], dst->src[2], dst->src[3], dst);
}

// Same steps as softcap_f32 (softcap.cu) followed by op_relu_sqr (unary.cu), without the round trip.
static __global__ void relu_sqr(const float * __restrict__ x, float * __restrict__ dst,
                                const float scale, const float limit, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) { return; }
    const float v = limit > 0.0f ? tanhf(scale * x[i]) * limit : x[i];
    const float r = fmaxf(v, 0.0f);
    dst[i] = r * r;
}

static bool relu_sqr_supported(const ggml_tensor * op) {
    return plain(op) && plain(op->src[0]) && ggml_are_same_shape(op, op->src[0]);
}

static void relu_sqr_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    chonk_timing::scope timer(chonk_timing::hc, ctx.stream());
    const float limit = param(dst);
    const int64_t n = ggml_nelements(dst);
    relu_sqr<<<(unsigned) ((n + 255)/256), 256, 0, ctx.stream()>>>((const float *) dst->src[0]->data,
            (float *) dst->data, limit > 0.0f ? 1.0f/limit : 1.0f, limit, n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace chonk_hc

#endif

#endif

#if defined(__CUDACC__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && \
        (defined(CHONK_Q8_IMPL) || defined(CHONK_MXFP8_TEST)) && CUDART_VERSION >= 12080

// ---- MXFP8 tensor cores ----

#include <cuda_fp8.h>
#include <cublasLt.h>

namespace chonk_q8 {

// One warp per block. Eight vector lanes read and write four elements each.
template<bool weight>
static __global__ void mx_pack_blocks(const char * src, size_t stride, int k, int rows,
                                      uint32_t * data, uint8_t * scales) {
    const int id = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x%32;
    if (id >= rows*(k/32) || lane >= 8) { return; }
    const int row = id/(k/32), kb = id%(k/32);
    const char * p = src + row*stride;
    float4 v;
    if constexpr (weight) {
        const auto & b = reinterpret_cast<const block_q8_0 *>(p)[kb];
        const float d = __half2float(b.d);
        const int8_t * q = b.qs + 4*lane;
        v = make_float4(d*q[0],d*q[1],d*q[2],d*q[3]);
    } else {
        v = reinterpret_cast<const float4 *>(p)[kb*8 + lane];
    }
    float peak = fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
#if __CUDA_ARCH__ >= 800
    const unsigned bits = __reduce_max_sync(0xff, __float_as_uint(peak));
#else
    #pragma unroll
    for (int i = 4; i; i >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xff,peak,i,8));
    const unsigned bits = __float_as_uint(peak);
#endif
    // Round amax/448 up to a power of two, as in m131::scale_code.
    const int e = max(1, int(bits>>23)-8 + int((bits & 0x7fffffu) > 0x600000u));
    if (!lane) scales[scale_offset(row,kb,k)] = uint8_t(e);
    const float inv = __uint_as_float(unsigned(254-e)<<23);
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x*inv,v.y*inv),__NV_SATFINITE,__NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z*inv,v.w*inv),__NV_SATFINITE,__NV_E4M3);
    data[id*8+lane] = lo | (hi<<16);
}

template<bool weight>
static void mx_pack(key src, char * dst, cudaStream_t stream) {
    auto * scales = reinterpret_cast<uint8_t *>(dst + mx_data(src.rows,src.k));
    if (src.rows%128 || src.k%128) {
        CUDA_CHECK(cudaMemsetAsync(scales,0,mx_bytes(src.rows,src.k)-mx_data(src.rows,src.k),stream));
    }
    mx_pack_blocks<weight><<<(src.rows*(src.k/32)+7)/8,256,0,stream>>>(
            static_cast<const char *>(src.data),src.stride,int(src.k),int(src.rows),
            reinterpret_cast<uint32_t *>(dst),scales);
    CUDA_CHECK(cudaGetLastError());
}

// Stack descriptors borrow the sweep arena. No packed pointer survives a call.
static cublasStatus_t mx_matmul(cublasLtHandle_t lt, cudaStream_t stream, int m, int n, int k,
        const char * a, const char * b, float * dst, int ld, void * workspace) {
    cublasLtMatmulDescOpaque_t op;
    cublasLtMatrixLayoutOpaque_t wa, xb, y;
    cublasLtMatmulPreferenceOpaque_t pref;
    const auto trans = CUBLAS_OP_T;
    const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const char * sa = a + mx_data(m,k), * sb = b + mx_data(n,k);
    // The sweep arena may be only 128-byte aligned. Lt wants 256 for workspace.
    const size_t skip = (256 - uintptr_t(workspace)%256)%256;
    workspace = static_cast<char *>(workspace) + skip;
    const uint64_t bytes = mx_workspace - skip;
    const uint32_t packed_align = 128, dst_align = 16;
    if (cublasLtMatmulDescInit(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F) ||
        cublasLtMatmulDescSetAttribute(&op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)) ||
        cublasLtMatmulDescSetAttribute(&op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)) ||
        cublasLtMatmulDescSetAttribute(&op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)) ||
        cublasLtMatmulDescSetAttribute(&op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sa,sizeof(sa)) ||
        cublasLtMatmulDescSetAttribute(&op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sb,sizeof(sb)) ||
        cublasLtMatrixLayoutInit(&wa,CUDA_R_8F_E4M3,k,m,k) ||
        cublasLtMatrixLayoutInit(&xb,CUDA_R_8F_E4M3,k,n,k) ||
        cublasLtMatrixLayoutInit(&y,CUDA_R_32F,m,n,ld) ||
        cublasLtMatmulPreferenceInit(&pref) ||
        cublasLtMatmulPreferenceSetAttribute(&pref,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,&packed_align,sizeof(packed_align)) ||
        cublasLtMatmulPreferenceSetAttribute(&pref,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,&packed_align,sizeof(packed_align)) ||
        cublasLtMatmulPreferenceSetAttribute(&pref,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,&dst_align,sizeof(dst_align)) ||
        cublasLtMatmulPreferenceSetAttribute(&pref,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,&dst_align,sizeof(dst_align)) ||
        cublasLtMatmulPreferenceSetAttribute(&pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes))) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    cublasLtMatmulHeuristicResult_t result{};
    int count = 0;
    const auto status = cublasLtMatmulAlgoGetHeuristic(lt,&op,&wa,&xb,&y,&y,&pref,1,&result,&count);
    if (status != CUBLAS_STATUS_SUCCESS || !count || result.state != CUBLAS_STATUS_SUCCESS ||
        result.workspaceSize > bytes) { return CUBLAS_STATUS_NOT_SUPPORTED; }
    const float one = 1, zero = 0;
    return cublasLtMatmul(lt,&op,&one,a,&wa,b,&xb,&zero,dst,&y,dst,&y,&result.algo,
                          workspace,bytes,stream);
}
} // namespace chonk_q8

#endif

#if (defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__)) && defined(CHONK_Q8_IMPL)

// ---- Q8 tensor cores ----

chonk_q8::cache * chonk_sweep_q8(const ggml_backend_cuda_context & ctx);

namespace chonk_q8 {

static key matrix(const ggml_tensor * t) {
    return {t->data, size_t(t->ne[0]), size_t(t->ne[1]), t->nb[1],
            ggml_row_size(t->type, t->ne[0]), int(t->type)};
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// One CTA per row. Broadcast the scale through shared memory.
static __device__ float row_max(float value) {
    __shared__ float maxima[8];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
    for (int i = 16; i; i >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, i));
    }
    if (!lane) { maxima[warp] = value; }
    __syncthreads();
    value = maxima[lane%8];
#pragma unroll
    for (int i = 4; i; i >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, i));
    }
    return value;
}

template<bool weight>
static __global__ void pack(const char * src, size_t stride, int k, int8_t * dst, float * scales) {
    const char * row = src + blockIdx.x*stride;
    const auto * w = reinterpret_cast<const block_q8_0 *>(row);
    const auto * x = reinterpret_cast<const float *>(row);
    float peak = 0;
    if constexpr (!weight) {
        if (!(uintptr_t(x)%16)) {
            const float4 * x4 = reinterpret_cast<const float4 *>(x);
            for (int i = threadIdx.x; i < k/4; i += blockDim.x) {
                const float4 v = x4[i];
                peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            const float scale = row_max(peak)/127.f;
            if (!threadIdx.x) { scales[blockIdx.x] = scale; }
            for (int i = threadIdx.x; i < k/4; i += blockDim.x) {
                const float4 v = x4[i];
                reinterpret_cast<char4 *>(dst)[blockIdx.x*(k/4)+i] =
                        make_char4(quant(v.x,scale),quant(v.y,scale),quant(v.z,scale),quant(v.w,scale));
            }
            return;
        }
    }
    for (int i = threadIdx.x; i < (weight ? k/32 : k); i += blockDim.x) {
        peak = fmaxf(peak, fabsf(weight ? __half2float(w[i].d) : x[i]));
    }
    float scale = row_max(peak);
    if (!weight) { scale /= 127.f; }
    if (!threadIdx.x) { scales[blockIdx.x] = scale; }
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const float v = weight ? float(w[i/32].qs[i%32])*__half2float(w[i/32].d) : x[i];
        dst[blockIdx.x*k+i] = quant(v, scale);
    }
}

static __global__ void epilogue(const int32_t * acc, int m, const float * dw, const float * dx,
                                float * dst, size_t stride) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i < m) { dst[t*stride+i] = output(acc[t*m+i], dw[i], dx[t]); }
}

static bool gemm(ggml_backend_cuda_context & ctx, cache & state, key w, key x, ggml_tensor * dst) {
    const key y = matrix(dst);
    if (!eligible(w, x, y)) { return false; }
    const int m = int(w.rows), n = int(x.rows), k = int(w.k);
#if CUDART_VERSION >= 12080
    if (state.mx) {
        if ((uintptr_t(x.data) | x.stride | uintptr_t(y.data) | y.stride) % 16 ||
                mx_bytes(n,k) > activation_bytes || y.stride/4 > INT32_MAX) { return false; }
        bool fresh;
        char * a = state.weight(w,fresh);
        if (!a) { return false; }
        auto stream = ctx.stream();
        // Weight and activation packing and the cublasLt GEMM
        chonk_timing::scope timer(chonk_timing::q8_tc, stream);
        if (fresh) { mx_pack<true>(w,a,stream); }
        if (!state.reuse(x,false,mx_bytes(n,k))) { mx_pack<false>(x,state.base,stream); }
        const auto status = mx_matmul(ctx.cublaslt_handle(),stream,m,n,k,a,state.base,
                static_cast<float *>(dst->data),int(y.stride/4),state.base + activation_bytes + mx_weight_bytes);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                GGML_LOG_WARN("chonk_q8: cublasLt MXFP8 declined shape m=%d n=%d k=%d status=%d, falling back to MMQ\n",
                        m, n, k, int(status));
            }
            return false;
        }
        CUBLAS_CHECK(status);
        ++state.launches;
        return true;
    }
#endif
    bool fresh;
    auto * a = reinterpret_cast<int8_t *>(state.weight(w, fresh));
    if (!a) { return false; }
    auto * b = reinterpret_cast<int8_t *>(state.base);
    auto * dw = reinterpret_cast<float *>(a + w.rows*w.k);
    auto * dx = reinterpret_cast<float *>(b + x.rows*x.k);
    cudaStream_t stream = ctx.stream();
    // Weight and activation packing, the cuBLAS GEMM and the scaling epilogue
    chonk_timing::scope timer(chonk_timing::q8_tc, stream);
    if (fresh) {
        pack<true><<<m, 256, 0, stream>>>(static_cast<const char *>(w.data), w.stride, k, a, dw);
        CUDA_CHECK(cudaGetLastError());
    }
    if (!state.reuse(x, true, x.rows*(x.k + sizeof(float)))) {
        pack<false><<<n, 256, 0, stream>>>(static_cast<const char *>(x.data), x.stride, k, b, dx);
        CUDA_CHECK(cudaGetLastError());
    }
    // Column-major C[m,n] = transpose(A[k,m]) * B[k,n]. Packed strides
    // are multiples of four. 131072*127^2 fits in a signed accumulator.
    ggml_cuda_pool_alloc<int32_t> acc(ctx.pool(), size_t(m)*n);
    const int32_t one = 1, zero = 0;
    const auto status = cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
            &one, a, CUDA_R_8I, k, b, CUDA_R_8I, k, &zero, acc.get(), CUDA_R_32I, m,
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (status == CUBLAS_STATUS_NOT_SUPPORTED) { return false; }
    CUBLAS_CHECK(status);
    epilogue<<<dim3((m+255)/256, n), 256, 0, stream>>>(acc.get(), m, dw, dx,
            static_cast<float *>(dst->data), y.stride/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    ++state.launches;
    return true;
}
#endif

} // namespace chonk_q8

#endif
