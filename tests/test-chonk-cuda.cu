// CUDA parity tests of the chonk kernels. Exit code 77 means that no suite fits the device.
// Usage: test-chonk-cuda [--only indexer | --only gdp3 [exact|tf32|bf16] | --only mxfp8]
// The backend caches its environment, so the gdp3 modes tf32 and bf16 need their own process.
// mxfp8 needs CUDA 12.8+ and 120a-real at build time, and compute capability 12.0 at run time.

#if defined(GGML_USE_CUDA) && defined(CHONK_TEST_MXFP8)
#define CHONK_MXFP8_TEST
#include "ggml.h"
#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { const auto rc = (x); if (rc != 0) { \
    fprintf(stderr, "%s failed at line %d, status %d\n", #x, __LINE__, int(rc)); std::exit(1); } } while (0)
#define CUDA_CHECK CHECK
#define CHONK_M131_GROUPED_ONLY
#include "chonk-moe-cuda.cuh"
#include "chonk-prefill.cuh"
#endif

#include "chonk-test.h"
#include "ggml-cuda.h"
#include "ggml-cuda-sweep.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

static void set_flag(const char * name, const char * value) {
#ifdef _WIN32
    GGML_ASSERT(_putenv_s(name, value) == 0);
#else
    GGML_ASSERT(setenv(name, value, 1) == 0);
#endif
}

// ---- indexer ----

// Tensor-core lightning indexer against the scalar kernel. Needs Ampere or later.
namespace suite_indexer {

static bool check(ggml_backend_t backend, ggml_type type, int batch, int kv, int streams) {
    auto * ctx = ggml_init({8u << 20, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, batch, streams);
    auto * k = ggml_new_tensor_4d(ctx, type, 128, 1, kv, streams);
    auto * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, batch, 1, streams);
    auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv, batch);
    auto * scores = ggml_lightning_indexer(ctx, q, k, w, m);
    ggml_build_forward_expand(graph, scores);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer && ggml_backend_supports_op(backend, scores));

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> sample(-1, 1);
    for (auto * tensor : {q, w, k}) {
        std::vector<float> data(ggml_nelements(tensor));
        for (float & x : data) {
            x = sample(rng);
            if (tensor == w) {
                x = 1.0f + 0.5f*x;
            }
            // Exercise keys above the FP16 range on the Q8 tail case.
            if (tensor == k && streams > 1 && type == GGML_TYPE_Q8_0) {
                x *= 100000.0f;
            }
        }
        if (tensor == k) {
            std::vector<uint8_t> packed(ggml_nbytes(k));
            GGML_ASSERT(ggml_quantize_chunk(type, data.data(), packed.data(), 0, kv*streams, 128, nullptr)
                        == packed.size());
            ggml_backend_tensor_set(k, packed.data(), 0, packed.size());
        } else {
            ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
        }
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<ggml_fp16_t> mask(ggml_nelements(m), ggml_fp32_to_fp16(0));
    for (int t = 0; t < batch; ++t) {
        std::fill(mask.begin() + t*kv + kv - batch + t + 1, mask.begin() + (t + 1)*kv, ggml_fp32_to_fp16(neg_inf));
    }
    ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));

    auto run = [&](const char * flag) {
        set_flag("CHONK_INDEXER_TC", flag);
        ggml_backend_tensor_memset(scores, 0xff, 0, ggml_nbytes(scores));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        constexpr int reps = 20;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count()/reps;
        std::printf("%s batch=%d kv=%d streams=%d TC=%s %.4f ms %.2f TFLOPS\n",
                ggml_type_name(type), batch, kv, streams, flag, ms, 2.0*128*4*batch*kv*streams/(ms*1e9));
        std::vector<float> out(ggml_nelements(scores));
        ggml_backend_tensor_get(scores, out.data(), 0, ggml_nbytes(scores));
        return out;
    };
    const auto ref = run("0");
    const auto tc = run("1");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);

    constexpr int picks = 2048;
    int hits = 0;
    float max_rel = 0, peak = 0, max_abs = 0;
    std::vector<int> ids(kv);
    std::vector<bool> selected(kv);
    for (int row = 0; row < batch*streams; ++row) {
        const float * a = ref.data() + row*kv;
        const float * b = tc.data() + row*kv;
        for (int i = 0; i < kv; ++i) {
            if (i > kv - batch + row%batch) {
                GGML_ASSERT(a[i] == neg_inf && b[i] == neg_inf);
                continue;
            }
            GGML_ASSERT(std::isfinite(a[i]) && std::isfinite(b[i]));
            const float err = std::abs(a[i] - b[i]);
            peak = std::max(peak, std::abs(a[i]));
            max_abs = std::max(max_abs, err);
            max_rel = std::max(max_rel, err/std::max(1e-6f, std::abs(a[i])));
        }
        auto top = [&](const float * x) {
            std::iota(ids.begin(), ids.end(), 0);
            std::nth_element(ids.begin(), ids.begin() + picks, ids.end(), [&](int i, int j) {
                return x[i] == x[j] ? i < j : x[i] > x[j];
            });
        };
        top(a);
        std::fill(selected.begin(), selected.end(), false);
        for (int i = 0; i < picks; ++i) {
            selected[ids[i]] = true;
        }
        top(b);
        for (int i = 0; i < picks; ++i) {
            hits += selected[ids[i]];
        }
    }
    const int total = picks*batch*streams;
    const double recall = double(hits)/total;
    std::printf("max_rel_err=%g max_abs/peak=%g top-2048 overlap=%d/%d recall=%.6f\n",
                max_rel, max_abs/peak, hits, total, recall);
    // ReLU can give a zero reference. Gate on peak-normalized error and recall.
    // Identical random outputs also fail, catching accidental scalar fallback.
    return max_abs > 0 && max_abs <= 0.02f*peak && recall >= 0.98;
}

static int run(int, char **) {
    set_flag("GGML_CUDA_DISABLE_GRAPHS", "1");
    cudaDeviceProp prop = {};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major < 8) {
        return 77;
    }
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    bool ok = true;
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_F16}) {
        ok &= check(backend, type, 19, 4103, 2);
        ok &= check(backend, type, 2048, 32768, 1);
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}

} // namespace suite_indexer

// ---- gdp3 ----

// Gated delta product and its fusions, one precision per process.
namespace suite_gdp3 {

using namespace chonk_test_gdp;

static bool fusions(ggml_backend_t backend) {
    constexpr int nq = D*H, nk = R*nq, nv = V*H*R, nc = nq+nk+nv, n = 47, tail = 7;
    constexpr float eps = 1e-6f, post_eps = 1e-5f;
    fixture f;
    auto * q = f.tensor(nq, n);
    auto * k = f.tensor(nk, n);
    auto * v = f.tensor(nv, n);
    auto * hist = f.tensor(3*nc);
    auto * weights = f.tensor(4, nc);
    auto * window = f.tensor(n+3, nc);
    ggml_tensor * args[] = { q, k, v, hist, weights };
    auto * conv = ggml_custom_4d(f.ctx, GGML_TYPE_F32, nc, n+tail, 1, 1, args, 5,
            nullptr, 1, const_cast<char *>("chonk_gdp_conv"));
    std::memcpy(&conv->op_params[GGML_INTERNAL_OP_PARAMS], &eps, sizeof(float));
    auto * raw = ggml_silu(f.ctx, ggml_ssm_conv(f.ctx, window, weights));
    auto norm = [&](int offset, int steps) {
        auto * rows = ggml_view_4d(f.ctx, raw, D, H, steps, n, D*4, nq*4, nc*4, offset*4);
        return ggml_scale(f.ctx, ggml_rms_norm(f.ctx, rows, eps/D), 1.f/std::sqrt(float(D)));
    };
    auto * qr = norm(0, 1);
    auto * kr = norm(nq, R);
    auto * vr = ggml_cont(f.ctx, ggml_view_2d(f.ctx, raw, nv, n, nc*4, (nq+nk)*4));
    auto * x = f.tensor(V*H, n);
    auto * gate = f.tensor(V*H, n);
    auto * w = f.tensor(V*H);
    ggml_tensor * post_args[] = { x, gate, w };
    auto * post = ggml_custom_4d(f.ctx, GGML_TYPE_F32, V*H, n, 1, 1, post_args, 3,
            nullptr, 1, const_cast<char *>("chonk_gdp_post_norm"));
    std::memcpy(&post->op_params[GGML_INTERNAL_OP_PARAMS], &post_eps, sizeof(float));
    auto * gated = ggml_mul(f.ctx, x, ggml_silu(f.ctx, gate));
    auto * rms = ggml_rms_norm(f.ctx, ggml_reshape_3d(f.ctx, gated, V, H, n), post_eps);
    auto * ref = ggml_mul(f.ctx, ggml_reshape_2d(f.ctx, rms, V*H, n), w);
    for (auto * t : { conv, qr, kr, vr, post, ref }) { ggml_build_forward_expand(f.graph, t); }
    f.buffer = ggml_backend_alloc_ctx_tensors(f.ctx, backend);
    if (!f.buffer || !ggml_backend_supports_op(backend, conv) || !ggml_backend_supports_op(backend, post)) {
        return false;
    }
    const data a = f.random(q, -1, 1), b = f.random(k, -1, 1), c = f.random(v, -1, 1);
    const data history = f.random(hist, -1, 1);
    data full((n+3)*nc), suffix(nc*tail);
    for (int j = 0; j < nc; ++j) {
        float * row = full.data()+j*(n+3);
        std::copy_n(history.data()+3*j, 3, row);
        for (int i = 0; i < n; ++i) {
            row[3+i] = j < nq ? a[i*nq+j] : j < nq+nk ? b[i*nk+j-nq] : c[i*nv+j-nq-nk];
        }
        std::copy_n(row+n+3-tail, tail, suffix.data()+j*tail);
    }
    f.upload(q, a);
    f.upload(k, b);
    f.upload(v, c);
    f.upload(hist, history);
    f.upload(window, full);
    for (auto * t : { weights, x, gate, w }) { f.upload(t, f.random(t, -1, 1)); }
    if (ggml_backend_graph_compute(backend, f.graph) != GGML_STATUS_SUCCESS) { return false; }
    const data packed = f.read(conv);
    auto same = [](const char * name, const float * got, const data & expected) {
        const bool ok = !std::memcmp(got, expected.data(), expected.size()*sizeof(float));
        std::printf("%s byte parity %s\n", name, ok ? "OK" : "FAIL");
        return ok;
    };
    return same("Q", packed.data(), f.read(qr)) && same("K", packed.data()+nq*n, f.read(kr)) &&
           same("V", packed.data()+(nq+nk)*n, f.read(vr)) && same("history", packed.data()+nc*n, suffix) &&
           same("post", f.read(post).data(), f.read(ref));
}

static int run(int argc, char ** argv) {
    const char * mode = argc > 1 ? argv[1] : "exact";
    if (std::strcmp(mode, "exact") && std::strcmp(mode, "tf32") && std::strcmp(mode, "bf16")) { return 2; }
    set_flag("CHONK_GDP3_V2", "1");
    set_flag("CHONK_GDP3_MMA", "0");
    set_flag("CHONK_GDP3_MMA_MODE", mode);
    if (!ggml_backend_cuda_get_device_count()) { return 77; }
    auto backend = ggml_backend_cuda_init(0);
    const float limit = !std::strcmp(mode, "exact") ? 2e-4f : !std::strcmp(mode, "tf32") ? 3e-3f : 2e-2f;
    std::printf("CUDA GDP3 v2 %s\n", mode);
    if (!backend) { return 1; }
    const auto launches = [] { return ggml_cuda_gdp_mma_launch_count(); };
    bool ok = recurrence(backend, 79, limit, launches) && recurrence(backend, 2048, limit, launches);
    if (!std::strcmp(mode, "exact")) { ok = fusions(backend) && ok; }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}

} // namespace suite_gdp3

// ---- mxfp8 ----

namespace suite_mxfp8 {

#if defined(GGML_USE_CUDA) && defined(CHONK_TEST_MXFP8)
template<class T> struct buffer {
    T * p;
    explicit buffer(size_t n) { CHECK(cudaMalloc(&p,n*sizeof(T))); }
    ~buffer() { CHECK(cudaFree(p)); }
};

static __device__ unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Dyadic values are E4M3-exact. Vary the scale on both axes to expose layout errors.
static __global__ void init(float * x, block_q8_0 * q, block_mxfp4 * w, float * ref, int nk) {
    int b = blockIdx.x*blockDim.x + threadIdx.x;
    int e = int(mix(b)%4)-9;
    q[b].d = __float2half(ldexpf(b%2 ? -1.f : 1.f,e));
    w[b].e = 127 + e;
    for (int i = 0; i < 32; ++i) {
        int j = b*32+i;
        unsigned r = mix(j+151);
        if (j < nk) x[j] = ldexpf(float(int(mix(j+31)%16)-8),int(mix(b+17)%4)-3);
        q[b].qs[i] = int(r%16)-8;
        ref[j] = float(q[b].qs[i])*__half2float(q[b].d);
        if (i < 16) w[b].qs[i] = uint8_t(r>>8);
    }
}

static __global__ void expand(const block_mxfp4 * w, float * ref) {
    const int lut[] = {0,1,2,3,4,6,8,12};
    int j = blockIdx.x*blockDim.x + threadIdx.x;
    const auto & b = w[j/32];
    int q = (b.qs[j%16] >> (4*((j/16)%2))) & 15;
    ref[j] = ldexpf(float(q&8 ? -lut[q&7] : lut[q&7]),int(b.e)-128);
}

static __global__ void unpack(const m131::A8 * mid, float * dst, float * ref) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    const auto & b = mid[i/128];
    int j = i/32%4;
    __nv_fp8_e4m3 v;
    v.__x = uint8_t(b.q[j][i/4%8] >> (8*(i%4)));
    dst[i] = ldexpf(float(v), int(b.e[j])-127);
    float f = fmaxf(0.f,16.f*tanhf(ref[i]/16.f));
    // Independent FP32 block reference. Quantize only after the activation.
    float peak = f*f;
    for (int step = 16; step; step >>= 1) {
        peak = fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,step));
    }
    int exponent = 0;
    float frac = frexpf(peak,&exponent);
    int power = peak == 0 ? 0 : exponent - 9 + int(frac > 0.875f);
    ref[i] = ldexpf(float(__nv_fp8_e4m3(ldexpf(f*f,-power))),power);
}

template<class Op>
static float time_op(Op op, int m, int n, int k) {
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    op();
    CHECK(cudaEventRecord(a));
    for (int i = 0; i < 10; ++i) op();
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    float ms;
    CHECK(cudaEventElapsedTime(&ms,a,b));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    return float(20.0*m*n*k/(ms*1e9));
}

static bool compare(const char * name, float * got, float * ref, int m, int n, int k,
                    float rate, bool reverse) {
    std::vector<float> a(m*n), b(m*n);
    CHECK(cudaMemcpy(a.data(),got,a.size()*4,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(b.data(),ref,b.size()*4,cudaMemcpyDeviceToHost));
    double dot = 0, aa = 0, bb = 0, err = 0;
    for (int i = 0; i < m*n; ++i) {
        double u = a[reverse ? (n-1-i/m)*m+i%m : i], v = b[i];
        dot += u*v;
        aa += u*u;
        bb += v*v;
        err = std::max(err,std::abs(u-v)/std::max(1e-6,std::abs(v)));
    }
    double cos_sim = dot/std::sqrt(aa*bb);
    printf("%s (%d,%d,%d) max_rel_err=%.8g cosine_sim=%.9f TFLOPS=%.3f\n",name,m,n,k,err,cos_sim,rate);
    return cos_sim > 0.999999 && err <= 1e-4;
}

static bool run(cublasLtHandle_t lt, cublasHandle_t blas, int m, int n, int k) {
    using namespace chonk_q8;
    buffer<float> x(n*k), w(m*k), ref(m*n), dst(m*n);
    buffer<block_mxfp4> fp4(m*k/32);
    buffer<block_q8_0> q8(m*k/32);
    buffer<char> a(mx_bytes(m,k)), b(mx_bytes(n,k)), work(mx_workspace);
    init<<<m*k/8192,256>>>(x.p,q8.p,fp4.p,w.p,n*k);
    const float one = 1, zero = 0;
    auto reference = [&] {
        CHECK(cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,w.p,k,x.p,k,&zero,ref.p,m));
    };
    reference();
    mx_pack<true>({q8.p,size_t(k),size_t(m),size_t(k/32*34),size_t(k/32*34),0},a.p,nullptr);
    mx_pack<false>({x.p,size_t(k),size_t(n),size_t(k*4),size_t(k*4),0},b.p,nullptr);
    float rate = time_op([&] {
        CHECK(mx_matmul(lt,nullptr,m,n,k,a.p,b.p,dst.p,m,work.p));
    },m,n,k);
    bool ok = compare("MXFP8",dst.p,ref.p,m,n,k,rate,false);

    expand<<<m*k/256,256>>>(fp4.p,w.p);
    reference();
    buffer<m131::A8> input(n*k/128), mid(n*m/128);
    buffer<ggml_cuda_mm_id_tile_spec> tiles(n/64);
    buffer<int> slots(n);
    std::vector<ggml_cuda_mm_id_tile_spec> specs(n/64);
    std::vector<int> map(n);
    for (int i = 0; i < n/64; ++i) specs[i] = {0,64*i,64*(i+1),0};
    for (int i = 0; i < n; ++i) map[i] = n-1-i;
    CHECK(cudaMemcpy(tiles.p,specs.data(),specs.size()*sizeof(specs[0]),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(slots.p,map.data(),n*sizeof(int),cudaMemcpyHostToDevice));
    m131::quant_a8<<<n*k/512,128>>>(x.p,input.p,k/128,1,n*k/128,k,k);
    dim3 grid(m/64,n/64);
    rate = time_op([&] {
        m131::grouped_mma<false><<<grid,256>>>(tiles.p,fp4.p,input.p,nullptr,slots.p,dst.p,m,k/128);
    },m,n,k);
    ok &= compare("MXFP4 Down",dst.p,ref.p,m,n,k,rate,true);
    rate = time_op([&] {
        m131::grouped_mma<true><<<grid,256>>>(tiles.p,fp4.p,input.p,mid.p,nullptr,nullptr,m,k/128);
    },m,n,k);
    unpack<<<m*n/256,256>>>(mid.p,dst.p,ref.p);
    ok &= compare("MXFP4 fused Up",dst.p,ref.p,m,n,k,rate,false);
    // The last partial tile and empty tile must not overwrite padded ranks.
    specs[n/64-2].col_high -= 19;
    specs.back() = {};
    CHECK(cudaMemcpy(tiles.p,specs.data(),specs.size()*sizeof(specs[0]),cudaMemcpyHostToDevice));
    CHECK(cudaMemset(dst.p,0xff,size_t(n)*m*sizeof(float)));
    m131::grouped_mma<false><<<grid,256>>>(tiles.p,fp4.p,input.p,nullptr,slots.p,dst.p,m,k/128);
    std::vector<float> tail(84*m);
    CHECK(cudaMemcpy(tail.data(),dst.p,tail.size()*sizeof(float),cudaMemcpyDeviceToHost));
    for (int i = 0; i < 84*m; ++i) {
        if (std::isnan(tail[i]) != (i < 83*m)) { fprintf(stderr,"scatter tail mismatch\n"); return false; }
    }
    return ok;
}

static __global__ void init_x(float * x, size_t nk) {
    const size_t j = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (j < nk) {
        x[j] = ldexpf(float(int(mix(unsigned(j+31))%16)-8), int(mix(unsigned(j/32+17))%4)-3);
    }
}

static bool run_mxfp8_only(cublasLtHandle_t lt, cublasHandle_t blas, int m, int n, int k) {
    using namespace chonk_q8;
    buffer<float> x(size_t(n)*k), w(size_t(m)*k), ref(size_t(m)*n), dst(size_t(m)*n);
    buffer<block_mxfp4> fp4(size_t(m)*k/32);
    buffer<block_q8_0> q8(size_t(m)*k/32);
    buffer<char> a(mx_bytes(m,k)), b(mx_bytes(n,k)), work(mx_workspace);
    const int blocks = int(size_t(m)*k/8192);
    init<<<blocks,256>>>(x.p,q8.p,fp4.p,w.p,0);
    init_x<<<int((size_t(n)*k+255)/256),256>>>(x.p,size_t(n)*k);
    const float one = 1, zero = 0;
    CHECK(cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,w.p,k,x.p,k,&zero,ref.p,m));
    mx_pack<true>({q8.p,size_t(k),size_t(m),size_t(k/32*34),size_t(k/32*34),0},a.p,nullptr);
    mx_pack<false>({x.p,size_t(k),size_t(n),size_t(k*4),size_t(k*4),0},b.p,nullptr);
    const auto st = mx_matmul(lt,nullptr,m,n,k,a.p,b.p,dst.p,m,work.p);
    if (st == CUBLAS_STATUS_NOT_SUPPORTED || st == CUBLAS_STATUS_ARCH_MISMATCH) {
        printf("MXFP8 (%d,%d,%d) DECLINED status=%d\n", m, n, k, int(st));
        return true;
    }
    CHECK(st);
    float rate = time_op([&] {
        CHECK(mx_matmul(lt,nullptr,m,n,k,a.p,b.p,dst.p,m,work.p));
    },m,n,k);
    return compare("MXFP8",dst.p,ref.p,m,n,k,rate,false);
}

static int run(int, char **) {
    cudaDeviceProp prop = {};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major*100 + prop.minor*10 < 1200) {
        std::puts("mxfp8 needs compute capability 12.0");
        return chonk_test::skipped;
    }
    cublasLtHandle_t lt;
    cublasHandle_t blas;
    CHECK(cublasLtCreate(&lt));
    CHECK(cublasCreate(&blas));
    CHECK(cublasSetMathMode(blas,CUBLAS_PEDANTIC_MATH));
    bool ok = run(lt,blas,9216,2048,3072);
    ok &= run(lt,blas,4096,2048,3072);
    ok &= run_mxfp8_only(lt,blas,3072,2048,12288);
    ok &= run_mxfp8_only(lt,blas,3072,2044,768);
    ok &= run_mxfp8_only(lt,blas,24,2048,3072);
    ok &= run_mxfp8_only(lt,blas,72,2048,3072);
    CHECK(cublasDestroy(blas));
    CHECK(cublasLtDestroy(lt));
    return ok ? 0 : 1;
}
#else
static int run(int, char **) {
    std::puts("mxfp8 is not in this build, it needs CUDA 12.8+ and 120a-real");
    return chonk_test::skipped;
}
#endif

} // namespace suite_mxfp8

int main(int argc, char ** argv) {
    if (argc == 1) {
        // All suites share one backend environment, so set it before the first backend starts.
        set_flag("GGML_CUDA_DISABLE_GRAPHS", "1");
        set_flag("CHONK_GDP3_V2", "1");
        set_flag("CHONK_GDP3_MMA", "0");
        set_flag("CHONK_GDP3_MMA_MODE", "exact");
    }
    const chonk_test::suite suites[] = {
        { "indexer", suite_indexer::run },
        { "gdp3", suite_gdp3::run },
        { "mxfp8", suite_mxfp8::run },
    };
    return chonk_test::run_suites("test-chonk-cuda", suites, argc, argv);
}
