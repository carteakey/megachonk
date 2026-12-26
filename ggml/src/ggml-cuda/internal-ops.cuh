#include "common-context.cuh"
#include "ggml-cuda.h"
#include "ggml-chonk-cuda.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

// internal ops (custom ops without a function, see ggml_custom_4d)

bool ggml_cuda_internal_op_supported(const ggml_tensor * op);

// false if the node is not an internal op of this backend
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the resolved environment switches of the cache fills
void ggml_cuda_internal_fill_config(bool & fill_opt, bool & fill_prio, int & fill_ctas);

// internal ops that run on side streams next to the nodes after them, per backend context
struct ggml_cuda_internal_async {
    cudaStream_t streams[5] = {};
    cudaEvent_t  event      = nullptr;
    cudaEvent_t  event_call = nullptr; // the arguments of the last host call are in host memory

    struct open_fill {
        const ggml_tensor * op        = nullptr; // ggml_internal_cache_fill op tensor (dst)
        const ggml_tensor * rows      = nullptr; // dst->src[1], destination cache bank tensor
        int                 stream    = 0;       // side stream index in [0, CUDA_CACHE_FILL_STREAMS)
        int32_t             prof_site = -1;      // device ring site slot when LLAMA_CHONK_PROFILE=1, else -1
    };

    struct prof_ring_state {
        static constexpr uint32_t cap       = 32768; // power of 2 (~2.5 MiB)
        static constexpr uint32_t max_sites = 256;   // power of 2

        bool                        enabled        = false;
        bool                        init_attempted = false;
        bool                        active         = false;
        ggml_cuda_chonk_fill_event * d_ring        = nullptr;
        unsigned long long *        d_head         = nullptr;
        unsigned long long *        d_last_read    = nullptr;
        unsigned long long *        d_overflows    = nullptr;
        uint64_t *                  d_pending_idx  = nullptr;
        uint64_t                    last_read      = 0;
        uint64_t                    last_head      = 0;
        uint64_t                    last_overflows = 0;
        uint64_t                    drained_total  = 0;
        uint32_t                    site_next      = 0;
    } prof;

    std::vector<open_fill>           fills; // copies that did not join yet, in turn on the first streams
    int                              fill_next = 0;
    std::vector<const ggml_tensor *> books; // book ops that did not join yet, on the stream after them
    std::vector<const ggml_tensor *> calls; // host calls that did not join yet, on the last stream

    // a host call waits on a thread of the CUDA runtime until a thread of the application has called its function:
    // the thread that queues the graph, or the one that waits for the backend (see ggml_cuda_internal_async_serve)
    struct host_request {
        ggml_cuda_internal_async * as;
        void (*fn)(void *);
        void * user;
        std::atomic<int64_t> n_served{0};
    };
    std::vector<std::unique_ptr<host_request>>      requests; // of all the host calls of the context, the captured graphs keep them
    std::atomic<host_request *>                     pending{nullptr};
    std::vector<std::pair<host_request *, int64_t>> waits;    // of calls: n_served of the request after the call, -1 if the call is captured

    struct dma_state;
    std::unique_ptr<dma_state> dma; // optional Copy-Engine DMA fill engine (LLAMA_CHONK_FILL_DMA=1)

    ggml_cuda_internal_async();
    ~ggml_cuda_internal_async();
};

// synchronize side streams before tearing down dma_state and CUDA handles
void ggml_cuda_internal_async_drain(ggml_cuda_internal_async & as, int dev);

// snapshot the device fill-ring counters without draining
void ggml_cuda_internal_async_prof_ring_info(const ggml_backend_cuda_context & ctx, uint64_t * head_out, uint64_t * overflows_out, uint64_t * drained_out);

// true while such an op did not join, a CUDA graph capture cannot end before
bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx);

// before a node is computed: its stream waits for the side ops that the node depends on, for all of them if node is NULL
void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// Defer only a MUL_MAT_ID fill read when the caller joins before the weight load.
bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node,
                                    bool defer_fill = false);

// before the backend waits for its stream: call the functions of the host calls of the stream, until it is idle
void ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx);
