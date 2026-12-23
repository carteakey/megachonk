#include "common-context.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda-sweep.h"
#include "mmid.cuh"
#include "moe-weighted-reduction.cuh"
#include "mmq-config.cuh"
#include "quantize.cuh"
#include "chonk-prefill.cuh"
#include "gated-delta-net-mma.cuh"
#include "gated_delta_net.cuh"
#include <new>

#if defined(CHONK_SM120A_MXFP4_TC) && CHONK_SM120A_MXFP4_TC
#include <cuda_fp8.h>
#define CHONK_M131_GROUPED_ONLY
#include "chonk-moe-cuda.cuh"
#undef CHONK_M131_GROUPED_ONLY
extern void chonk_sweep_record_native_pair(ggml_backend_cuda_context &);
#endif

extern bool chonk_sweep_active(const ggml_backend_cuda_context &);
extern void chonk_sweep_record_mmq(ggml_backend_cuda_context &, bool, ggml_prec);

namespace chonk_grouped {
using spec = ggml_cuda_mm_id_tile_spec;

// One warp owns a contiguous stripe. Its eight rounds are ordered, and
// peers in each round take consecutive positions in increasing lane order.
template<bool scatter>
static __global__ void routes(const int * ids, int n, int * hist, const int * base, int * map, int * error) {
    __shared__ int count[experts];
    const int lane = threadIdx.x;
    int * local = hist + blockIdx.x*experts;
    for (int e = lane; e < experts; e += 32) { count[e] = scatter ? local[e]+base[e] : 0; }
    __syncwarp();
    for (int i = 0; i < stripe; i += 32) {
        const int slot = blockIdx.x*stripe + i + lane;
        int e = slot < n ? ids[slot] : -1;
        if (slot < n && unsigned(e) >= experts) { atomicExch(error, 1); e = 0; }
        if constexpr (scatter) {
#if __CUDA_ARCH__ >= 700
            const unsigned mask = __match_any_sync(0xffffffff, e);
#else
            unsigned mask = 0;
            for (int j = 0; j < 32; ++j) {
                if (__shfl_sync(0xffffffff, e, j) == e) { mask |= 1u << j; }
            }
#endif
            int off = e >= 0 ? count[e] : 0;
            __syncwarp();
            if (e >= 0) {
                map[off + __popc(mask & ((1u << lane)-1))] = slot;
                if (__ffs(mask) == lane+1) { count[e] = off + __popc(mask); }
            }
            __syncwarp();
        } else if (e >= 0) {
            atomicAdd(count+e, 1);
        }
    }
    __syncwarp();
    if constexpr (!scatter) {
        for (int e = lane; e < experts; e += 32) { local[e] = count[e]; }
    }
}

// Per-stripe exclusive offsets, then a 513-entry expert boundary table.
// Round each expert independently so no MMQ tile straddles two experts.
static __global__ void scan(int * hist, int stripes, int * base, spec * specs, int chunk) {
    __shared__ int sums[experts];
    int e = threadIdx.x, n = 0;
    for (int i = e; i < stripes*experts; i += experts) {
        int v = hist[i];
        hist[i] = n;
        n += v;
    }
    sums[e] = tiles(n);
    __syncthreads();
    for (int s = 1; s < experts; s *= 2) {
        int add = e >= s ? sums[e-s] : 0;
        __syncthreads();
        sums[e] += add;
        __syncthreads();
    }
    int first = sums[e]-tiles(n);
    base[e] = first*J;
    if (e == experts-1) { base[experts] = sums[e]*J; }
    for (int j = 0; j < tiles(n); ++j) {
        const int lo = ((first+j)%chunk)*J;
        specs[first+j] = {e, lo, lo+min(J, n-j*J), 0};
    }
}

// The input is already quantized. Permute complete D4 blocks, including
// scales and K padding, without re-quantizing the same token ten times.
static __global__ void gather(const int4 * src, int4 * dst, const int * map, int rows, int cols) {
    constexpr int vectors = sizeof(block_q8_1_mmq)/sizeof(int4);
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    int col = (i/vectors)%cols, k = i/(cols*vectors);
    int token = map[col]/ranks;
    dst[i] = src[(k*rows+token)*vectors+i%vectors];
}

#if defined(CHONK_SM120A_MXFP4_TC) && CHONK_SM120A_MXFP4_TC
static __global__ void gather_a8(const int4 * src, int4 * dst, const int * slots) {
    constexpr int width = dim/128*sizeof(m131::A8)/sizeof(int4);
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    dst[i] = src[(slots[i/width]/ranks)*width + i%width];
}
#endif

static __global__ void identity_map(int * seq) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    seq[i] = i;
}

static __global__ void join(const float * x, const float * weights, float * dst) {
    int token = blockIdx.x, k = blockIdx.y*blockDim.x + threadIdx.x;
    dst[token*dim+k] = reduce(x + token*ranks*dim+k, weights + token*ranks, dim);
}
}

bool ggml_cuda_sweep_sm120a_mxfp4_supported(ggml_backend_t backend) {
#if defined(CHONK_SM120A_MXFP4_TC) && CHONK_SM120A_MXFP4_TC
    // The architecture-specific 120a binary is only compatible with 12.0.
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    const char * disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
    return ggml_cuda_info().devices[ctx->device].cc == 1200 && !(disabled && std::atoi(disabled));
#else
    (void) backend;
    return false;
#endif
}

bool ggml_cuda_sweep_grouped(ggml_backend_t backend, const void * up, const void * down,
        float * latent, const int32_t * ids, const float * weights, int rows, bool native, int * error, size_t * calls) {
    using namespace chonk_grouped;
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    if (!chonk_sweep_active(ctx) || ctx.curr_stream_no || rows < 1 || rows > 32764) { return false; }
    ggml_cuda_set_device(ctx.device);
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const auto cfg = ggml_cuda_mmq_get_config(GGML_TYPE_MXFP4, J, false, dev.cc, GGML_PREC_Q8);
    if (native && !ggml_cuda_sweep_sm120a_mxfp4_supported(backend)) { return false; }
    const int chunk = native ? max_tiles : chunk_tiles(dev.nsm);
    if (!native && (!chunk || cfg.I != 128 || cfg.J != J || mmq_get_nbytes_shared(cfg,dev.cc) > dev.smpbo)) { return false; }
    auto stream = ctx.stream();
    auto & pool = ctx.pool();
    const int n = rows*ranks, stripes = (n+stripe-1)/stripe;
    const int cols = chunk*J, batches = (tiles(n)+experts+chunk-1)/chunk;
    constexpr int pad = GGML_PAD(dim, MATRIX_ROW_PADDING);
    constexpr int blocks = pad/QK8_1_MMQ;
    static_assert(pad == 1024 && sizeof(block_q8_1_mmq) == 144, "unexpected D4 layout");
    ggml_cuda_pool_alloc<int> hist(pool, stripes*experts), base(pool, experts+1), map(pool, batches*cols);
    ggml_cuda_pool_alloc<spec> specs(pool, batches*chunk);
    ggml_cuda_pool_alloc<float> output(pool, n*dim);
    if (cudaMemsetAsync(map.ptr, 0, batches*cols*sizeof(int), stream) != cudaSuccess ||
        cudaMemsetAsync(specs.ptr, 0, batches*chunk*sizeof(spec), stream) != cudaSuccess) { return false; }
    // Covers the native sm_120a and the Q8 path, up to and including the weighted reduction.
    chonk_timing::scope timer(chonk_timing::routed, stream);
    routes<false><<<stripes,32,0,stream>>>(ids,n,hist.ptr,base.ptr,map.ptr,error);
    scan<<<1,experts,0,stream>>>(hist.ptr,stripes,base.ptr,specs.ptr,chunk);
    routes<true><<<stripes,32,0,stream>>>(ids,n,hist.ptr,base.ptr,map.ptr,error);
#if defined(CHONK_SM120A_MXFP4_TC) && CHONK_SM120A_MXFP4_TC
    if (native) {
        constexpr int in = dim/128, out = hidden/128;
        static_assert(J == 64 && (max_tiles*J*in*9)%128 == 0);
        ggml_cuda_pool_alloc<m131::A8> tokens(pool, rows*in), input(pool, cols*in), mid(pool, cols*out);
        m131::quant_a8<<<(rows*in+3)/4,128,0,stream>>>(latent,tokens.ptr,in,1,rows*in,dim,dim);
        if (cudaGetLastError() != cudaSuccess) { return false; }
        for (int b = 0; b < batches; ++b) {
            const int * slots = map.ptr + b*cols;
            gather_a8<<<cols*in*9/128,128,0,stream>>>((const int4 *)tokens.ptr,(int4 *)input.ptr,slots);
            if (cudaGetLastError() != cudaSuccess) { return false; }
            m131::grouped_mma<true><<<dim3(hidden/64,chunk),256,0,stream>>>(specs.ptr+b*chunk,
                    (const block_mxfp4 *)up,input.ptr,mid.ptr,nullptr,nullptr,hidden,in);
            if (cudaGetLastError() != cudaSuccess) { return false; }
            m131::grouped_mma<false><<<dim3(dim/64,chunk),256,0,stream>>>(specs.ptr+b*chunk,
                    (const block_mxfp4 *)down,mid.ptr,nullptr,slots,output.ptr,dim,out);
            if (cudaGetLastError() != cudaSuccess) { return false; }
            chonk_sweep_record_native_pair(ctx);
            *calls += 2;
        }
    } else
#endif
    {
        ggml_cuda_pool_alloc<int> seq(pool,cols);
        ggml_cuda_pool_alloc<block_q8_1_mmq> tokens(pool, rows*blocks), input(pool, cols*blocks), act(pool, cols*hidden/QK8_1_MMQ);
        ggml_cuda_pool_alloc<float> values(pool, cols*hidden);
        if (cudaMemsetAsync(values.ptr, 0, cols*hidden*sizeof(float), stream) != cudaSuccess) { return false; }
        identity_map<<<cols/J,J,0,stream>>>(seq.ptr);
        quantize_mmq_q8_1_cuda(latent,GGML_TYPE_F32,nullptr,tokens.ptr,GGML_TYPE_MXFP4,
                dim,dim,dim*rows,dim*rows,pad,rows,1,1,stream);
        for (int b = 0; b < batches; ++b) {
            const int * slots = map.ptr + b*cols;
            auto mmq = [&](const void * x, const void * y, const int * dest, float * out, int k, int m) {
                const int row = k/32, plane = row*m;
                const int sy = cols*GGML_PAD(k,MATRIX_ROW_PADDING)/32*9;
                const mmq_args args = {
                    (const char *)x, GGML_TYPE_MXFP4, (const int *)y, dest, specs.ptr+b*chunk, out, GGML_TYPE_F32, nullptr,
                    k,m,cols,row,cols,m, experts,1,plane,sy,m, 1,1,plane*experts,sy,m*cols, chunk,J,{}};
                mul_mat_q_case<GGML_TYPE_MXFP4,GGML_PREC_Q8>(ctx,args,stream);
                chonk_sweep_record_mmq(ctx,true,GGML_PREC_Q8);
                ++*calls;
            };
            gather<<<cols*blocks*9/128,128,0,stream>>>((const int4 *)tokens.ptr,(int4 *)input.ptr,slots,rows,cols);
            mmq(up,input.ptr,seq.ptr,values.ptr,dim,hidden);
            // Identity route indices and one valid dummy expert per column:
            // the canonical fused CUDA epilogue reads the packed Up rows in place.
            quantize_fused_act_mmq_id_q8_1_cuda(values.ptr,seq.ptr,seq.ptr,act.ptr,true,1.0f/16,16,
                    hidden,hidden,hidden,hidden,cols,1,cols,1,stream);
            mmq(down,act.ptr,slots,output.ptr,hidden,dim);
        }
    }
    const char * disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
    if (disabled && std::atoi(disabled)) {
        join<<<dim3(rows,dim/256),256,0,stream>>>(output.ptr,weights,latent);
    } else {
        // Mirror the graph's weighted-reduction fusion, including the compiler's
        // multiply/add contraction. These descriptors only borrow device data.
        auto view = [rows](float * data, int width, int used) {
            ggml_tensor t{};
            t.type = GGML_TYPE_F32;
            t.data = data;
            t.ne[0] = width;
            t.ne[1] = used;
            t.ne[2] = rows;
            t.ne[3] = 1;
            t.nb[0] = sizeof(float);
            for (int i = 1; i < 4; ++i) { t.nb[i] = t.ne[i-1]*t.nb[i-1]; }
            return t;
        };
        auto src = view(output.ptr, dim, ranks);
        auto router = view(const_cast<float *>(weights), 1, ranks);
        auto dst = view(latent, dim, 1);
        ggml_cuda_op_moe_weighted_reduction(ctx, &src, nullptr, &router, &dst);
    }
    return cudaGetLastError() == cudaSuccess;
}

// Pair stream timestamps around each phase. Collect only at the window drain.
struct ggml_sweep_timer {
    cudaStream_t stream;
    cudaEvent_t ev[2*(41+2*28)] = {};
    int stages[41+2*28] = {};
    int n = 0;
};
ggml_sweep_timer * ggml_cuda_sweep_timer_new(ggml_backend_t backend) {
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx.device);
    auto * t = new (std::nothrow) ggml_sweep_timer;
    if (t) { t->stream = ctx.stream(); }
    return t;
}
bool ggml_cuda_sweep_stamp(ggml_sweep_timer * t, int stage) {
    if (!t || stage < 0 || stage >= GGML_SWEEP_STAGES || t->n >= 2*(41+2*28)) { return false; }
    auto & event = t->ev[t->n];
    if (cudaEventCreate(&event) != cudaSuccess) { return false; }
    t->stages[t->n/2] = stage;
    ++t->n;
    return cudaEventRecord(event,t->stream) == cudaSuccess;
}
bool ggml_cuda_sweep_timer_end(ggml_sweep_timer * t, double ms[GGML_SWEEP_STAGES]) {
    if (!t) { return false; }
    bool ok = t->n%2 == 0;
    for (int i = 0; i < t->n; ++i) {
        if (i%2 == 0 && i+1 < t->n) {
            float elapsed = 0;
            ok &= cudaEventElapsedTime(&elapsed,t->ev[i],t->ev[i+1]) == cudaSuccess;
            ms[t->stages[i/2]] += elapsed;
        }
        ok &= cudaEventDestroy(t->ev[i]) == cudaSuccess;
    }
    delete t;
    return ok;
}

// The second stream of the GDP overlap. ready[s] orders the kernel after the inputs of slot s, done[s] orders the
// backend stream after the kernel. A wait takes the event as recorded at the time of the call, so two events per
// direction are enough for any number of tiles.
struct ggml_sweep_gdp {
    int device;
    cudaStream_t main;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready[2] = {};
    cudaEvent_t done[2] = {};
};

namespace {
// The node that the scheduler would build for one tile, without a graph.
struct gdp_node {
    ggml_tensor dst = {};
    ggml_tensor src[6] = {};
    ggml_cuda_gdp_layout layout;

    explicit gdp_node(const ggml_sweep_gdp_tile & tile) {
        const int64_t t = tile.rows;
        auto set = [](ggml_tensor & x, float * data, int64_t a, int64_t b, int64_t c, int64_t d) {
            x.type = GGML_TYPE_F32;
            x.data = data;
            const int64_t ne[] = { a, b, c, d };
            size_t nb = sizeof(float);
            for (int i = 0; i < 4; ++i) { x.ne[i] = ne[i]; x.nb[i] = nb; nb *= ne[i]; }
        };
        set(src[0], tile.q,     128, 24, t,   1);
        set(src[1], tile.k,     128, 24, 3*t, 1);
        set(src[2], tile.v,     64,  24, 3,   t);
        set(src[3], tile.g,     1,   24, t,   1);
        set(src[4], tile.beta,  1,   24, 3*t, 1);
        set(src[5], tile.state, 128, 64, 24,  1);
        set(dst,    tile.out,   64*24, t + 128, 1, 1);
        dst.op = GGML_OP_GATED_DELTA_PRODUCT;
        dst.op_params[0] = 3; // updates per token
        dst.op_params[1] = 1; // state slots
        for (int i = 0; i < 6; ++i) { dst.src[i] = &src[i]; }
        auto stride = [&](int i, int64_t & a, int64_t & b, int64_t & c) {
            a = src[i].nb[1]/sizeof(float); b = src[i].nb[2]/sizeof(float); c = src[i].nb[3]/sizeof(float);
        };
        auto & a = layout;
        stride(0, a.sq1, a.sq2, a.sq3);
        stride(1, a.sk1, a.sk2, a.sk3);
        stride(2, a.sv1, a.sv2, a.sv3);
        stride(3, a.sg1, a.sg2, a.sg3);
        stride(4, a.sb1, a.sb2, a.sb3);
        stride(5, a.ss1, a.ss2, a.ss3);
        a.H        = 24;
        a.S_v      = 64;
        a.n_tokens = tile.rows;
        a.n_slots  = 1;
        a.scale    = 1.0f/sqrtf(128.0f);
    }
};
} // namespace

bool ggml_cuda_sweep_gdp_overlap_supported(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) { return false; }
    ggml_sweep_gdp_tile tile = {};
    tile.rows = 2048;
    const gdp_node node(tile);
    return ggml_cuda_gdp_mma_supported(static_cast<ggml_backend_cuda_context *>(backend->context)->device, &node.dst);
}

ggml_sweep_gdp * ggml_cuda_sweep_gdp_new(ggml_backend_t backend) {
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx.device);
    auto * p = new (std::nothrow) ggml_sweep_gdp;
    if (!p) { return nullptr; }
    p->device = ctx.device;
    p->main = ctx.stream();
    bool ok = cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking) == cudaSuccess;
    for (int s = 0; s < 2; ++s) {
        ok = ok && cudaEventCreateWithFlags(&p->ready[s], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&p->done[s], cudaEventDisableTiming) == cudaSuccess;
    }
    if (!ok) {
        ggml_cuda_sweep_gdp_free(p);
        return nullptr;
    }
    return p;
}

bool ggml_cuda_sweep_gdp_ready(ggml_sweep_gdp * p, int slot) {
    return cudaEventRecord(p->ready[slot], p->main) == cudaSuccess;
}

bool ggml_cuda_sweep_gdp_launch(ggml_sweep_gdp * p, int slot, const ggml_sweep_gdp_tile * tile) {
    ggml_cuda_set_device(p->device);
    gdp_node node(*tile);
    if (cudaStreamWaitEvent(p->stream, p->ready[slot], 0) != cudaSuccess) { return false; }
    {
        chonk_timing::scope timer(chonk_timing::gdp, p->stream);
        if (!ggml_cuda_gdp_mma_launch(p->device, &node.dst, node.layout, p->stream)) { return false; }
    }
    // The kernel keeps the state in registers and shared memory and stores it behind the output rows.
    return cudaMemcpyAsync(tile->state, tile->out + int64_t(tile->rows)*64*24, ggml_nbytes(&node.src[5]),
                   cudaMemcpyDeviceToDevice, p->stream) == cudaSuccess &&
           cudaEventRecord(p->done[slot], p->stream) == cudaSuccess;
}

bool ggml_cuda_sweep_gdp_wait(ggml_sweep_gdp * p, int slot) {
    return cudaStreamWaitEvent(p->main, p->done[slot], 0) == cudaSuccess;
}

bool ggml_cuda_sweep_gdp_free(ggml_sweep_gdp * p) {
    if (!p) { return true; }
    ggml_cuda_set_device(p->device);
    bool ok = true;
    if (p->stream) {
        // Either stream may still wait for the other one.
        ok &= cudaStreamSynchronize(p->stream) == cudaSuccess;
        ok &= cudaStreamSynchronize(p->main) == cudaSuccess;
        ok &= cudaStreamDestroy(p->stream) == cudaSuccess;
    }
    for (int s = 0; s < 2; ++s) {
        for (auto event : { p->ready[s], p->done[s] }) {
            if (event) { ok &= cudaEventDestroy(event) == cudaSuccess; }
        }
    }
    delete p;
    return ok;
}
