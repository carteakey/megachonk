#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include "ggml-chonk-sparse-down.h"
#include "chonk/sparse-down.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

extern "C" {
GGML_BACKEND_API cudaStream_t chonk_test_mmvq(ggml_backend_t backend, ggml_tensor * dst);
}

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr,"line %d: %s\n",__LINE__,#x); exit(1); } } while (0)
#define CUDA(x) do { auto err = (x); if (err != cudaSuccess) { \
    fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(err)); exit(1); } } while (0)

template<class T> struct device {
    T * p;
    explicit device(size_t n) { CUDA(cudaMalloc(&p,n*sizeof(T))); }
    ~device() { cudaFree(p); }
    void set(const std::vector<T> & v) { CUDA(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    void get(std::vector<T> & v) { CUDA(cudaMemcpy(v.data(),p,v.size()*sizeof(T),cudaMemcpyDeviceToHost)); }
};

using bytes = std::vector<unsigned char>;
static std::mt19937 rng(42);

static void layout(int h, int f, int n) {
    const int groups = h/32, size = groups*f*17;
    bytes raw(size*n), ref(size*n), got(size*n);
    for (auto & v : raw) v = rng();
    device<unsigned char> a(raw.size()), b(raw.size());
    a.set(raw);
    sparse_down_pack(a.p,b.p,h,f,n,nullptr,false,nullptr);
    sparse_down_pack(b.p,a.p,h,f,n,nullptr,true,nullptr);
    a.get(got);
    REQUIRE(got == raw);
    unsigned char * pinned;
    CUDA(cudaHostAlloc(&pinned,raw.size(),cudaHostAllocMapped));
    memcpy(pinned,raw.data(),raw.size());
    std::vector<int> list(2*n);
    for (int i = 0; i < n; ++i) {
        list[i] = n-1-i;
        list[n+i] = i == 0 ? -1 : i;
        if (!i) continue;
        for (int j = 0; j < f; ++j) for (int g = 0; g < groups; ++g) {
            const auto src = raw.data()+i*size+(j*groups+g)*17;
            auto dst = ref.data()+list[i]*size;
            dst[g*f+j] = src[0];
            for (int p = 0; p < 16; ++p) dst[(groups+g*16+p)*f+j] = src[p+1];
        }
    }
    device<int> fills(2*n);
    fills.set(list);
    CUDA(cudaMemset(b.p,0,raw.size()));
    sparse_down_pack(pinned,b.p,h,f,n,fills.p,false,nullptr);
    b.get(got);
    REQUIRE(got == ref);
    CUDA(cudaFreeHost(pinned));
}

template<class Fn> static double median(cudaStream_t stream, Fn fn) {
    cudaEvent_t start, end;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&end));
    for (int i = 0; i < 10; ++i) fn();
    std::vector<float> samples(50);
    for (float & ms : samples) {
        CUDA(cudaEventRecord(start,stream));
        fn();
        CUDA(cudaEventRecord(end,stream));
        CUDA(cudaEventSynchronize(end));
        CUDA(cudaEventElapsedTime(&ms,start,end));
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(end));
    std::sort(samples.begin(),samples.end());
    return (samples[24]+samples[25])*500.;
}

static void run(ggml_backend_t backend, int m, bool bench, int edge_width) {
    const bool edge = edge_width != 0;
    const int h = edge ? 160 : 4096, f = edge ? edge_width : 768, n = 16, k = 10;
    const int size = h/32*f*17;
    auto ctx = ggml_init({1024*1024,nullptr,true});
    auto w = ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,h,f,n);
    auto x = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,h,k,m);
    auto ids = ggml_new_tensor_2d(ctx,GGML_TYPE_I32,k,m);
    auto y = ggml_mul_mat_id(ctx,w,x,ids);
    auto storage = ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,h,f,n+1);
    auto view = ggml_view_3d(ctx,storage,h,f,n,storage->nb[1],storage->nb[2],0);
    auto projected = ggml_mul_mat_id(ctx,view,x,ids);
    projected->op_params[15] = CHONK_SPARSE_DOWN_TAG;
    auto graph = ggml_new_graph_custom(ctx,32,false);
    ggml_build_forward_expand(graph,projected);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx,backend);
    REQUIRE(buffer);
    auto stream = chonk_test_mmvq(backend,nullptr);
    bytes raw(size*n);
    for (auto & v : raw) v = rng();
    const int exps[] = {0,1,2,127,254};
    for (int i = 0; i < size*n; i += 17) {
        raw[i] = edge ? exps[(i/17)%5] : 122+rng()%6;
        // Bound extreme weights to finite values, including on inactive pairs.
        if (raw[i] == 254) std::fill_n(raw.data()+i+1,16,0x91);
    }
    ggml_backend_tensor_set(w,raw.data(),0,raw.size());
    ggml_backend_tensor_set(storage,raw.data(),0,raw.size());
    ggml_cuda_sparse_down_flip(backend,storage,false);
    std::vector<int> route(k*m);
    for (int r = 0; r < m; ++r) for (int j = 0; j < k; ++j) route[r*k+j] = (j+2*r)%(bench ? k : n);
    if (edge) { route[0] = -1; route[1] = n; route[2] = route[3]; }
    ggml_backend_tensor_set(ids,route.data(),0,route.size()*sizeof(int));
    sparse_down_args a{static_cast<unsigned char *>(storage->data),x->data,static_cast<int *>(ids->data),y->data,h,f,n,k,m,k,h,h*k,f,f*k,false,false};
    std::vector<float> input(k*m*h), got(k*m*f), dense(h*f*n);
    if (!bench) ggml_get_type_traits(GGML_TYPE_MXFP4)->to_float(raw.data(),dense.data(),dense.size());
    std::vector<double> levels = bench ? std::vector<double>{0,.78,.86,.92} : std::vector<double>{0,.70,.86,.92,1};
    if (!bench && !edge) levels.push_back(-1); // exactly representable Q8_1 control
    for (size_t level = 0; level < levels.size(); ++level) {
        const double s = levels[level];
        std::uniform_real_distribution<float> unit(0,1);
        std::vector<float> shared(h);
        for (auto & u : shared) u = unit(rng);
        for (int i = 0; i < k*m*h; ++i) {
            const float u = unit(rng) < .75f ? shared[i%h] : unit(rng);
            input[i] = u < s ? 0 : unit(rng)*2-1;
            if (s < 0) input[i] = i%h == 17 ? 127.f : 0;
            if (edge) input[i] = i%h == 32*int(level)+16 ? -.5f : 0;
        }
        ggml_backend_tensor_set(x,input.data(),0,input.size()*sizeof(float));
        auto sparse = [&] { sparse_down_launch(a,stream); };
        if (bench) {
            const double count = std::set<int>(route.begin(),route.end()).size();
            REQUIRE(count == k);
            const double us = median(stream,sparse)/count;
            const double base = median(stream,[&] { chonk_test_mmvq(backend,y); })/count;
            printf("M=%d k=%d s=%.2f sparse %.3f us/expert %.1f GB/s mmvq %.3f us/expert %.1f GB/s (logical bytes) speedup vs mmvq %.2fx\n",
                   m,k,s,us,size/us/1000,base,size/base/1000,base/us);
            continue;
        }
        CUDA(cudaMemsetAsync(y->data,255,got.size()*sizeof(float),stream));
        sparse();
        CUDA(cudaStreamSynchronize(stream));
        ggml_backend_tensor_get(y,got.data(),0,got.size()*sizeof(float));
        REQUIRE(ggml_backend_graph_compute(backend,graph) == GGML_STATUS_SUCCESS);
        std::vector<float> hooked(got.size());
        ggml_backend_tensor_get(projected,hooked.data(),0,hooked.size()*sizeof(float));
        REQUIRE(hooked == got);
        if (s < 0) {
            chonk_test_mmvq(backend,y);
            CUDA(cudaStreamSynchronize(stream));
            std::vector<float> control(got.size());
            ggml_backend_tensor_get(y,control.data(),0,control.size()*sizeof(float));
            REQUIRE(control == got);
        }
        if (edge) {
            std::vector<ggml_bf16_t> bx(input.size()), by(got.size());
            ggml_fp32_to_bf16_row_ref(input.data(),bx.data(),bx.size());
            device<ggml_bf16_t> dx(bx.size()), dy(by.size());
            dx.set(bx);
            auto bf = a;
            bf.bx = bf.by = true;
            bf.x = dx.p;
            bf.y = dy.p;
            sparse_down_launch(bf,stream);
            CUDA(cudaStreamSynchronize(stream));
            dy.get(by);
            for (size_t i = 0; i < by.size(); ++i) {
                REQUIRE(by[i].bits == ggml_fp32_to_bf16(got[i]).bits);
            }
        }
        for (int i = 0; i < k*m*f; ++i) {
            const int slot = route[i/f];
            double sum = 0, norm = 0;
            if (slot >= 0 && slot < n) for (int j = 0; j < h; ++j) {
                const double term = double(dense[(slot*f+i%f)*h+j])*input[(i/f)*h+j];
                sum += term;
                norm += fabs(term);
            }
            if (edge) REQUIRE(got[i] == sum); // One exact power-of-two input per route.
            if (!(fabs(got[i]-sum) <= 1e-5*norm)) {
                fprintf(stderr,"M=%d s=%.2f index=%d got=%g ref=%g norm=%g\n",m,s,i,got[i],sum,norm);
                exit(1);
            }
        }
    }
    ggml_cuda_sparse_down_flip(backend,storage,true);
    CUDA(cudaStreamSynchronize(stream));
    bytes restored(raw.size());
    ggml_backend_tensor_get(storage,restored.data(),0,raw.size());
    REQUIRE(restored == raw);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    auto backend = ggml_backend_cuda_init(0);
    REQUIRE(backend);
    layout(4096,768,16);
    layout(160,68,3);
    layout(1056,37,5);
    for (int m = 1; m <= 4; ++m) {
        run(backend,m,false,0);
        run(backend,m,false,68);
        run(backend,m,false,67);
    }
    puts("Layout, mapped fill and FP32 reference parity passed");
    if (argc == 2 && !strcmp(argv[1],"--bench")) {
        for (int m = 1; m <= 3; ++m) run(backend,m,true,0);
    }
    ggml_backend_free(backend);
}
