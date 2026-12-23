#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_cuda_prefill;
GGML_BACKEND_API bool ggml_cuda_sweep_profile(struct ggml_cuda_prefill * p);

struct ggml_sweep_copies {
    size_t host_weights;
    size_t expert_weights;
};
GGML_API size_t ggml_backend_sched_weight_bytes(ggml_backend_sched_t sched);
GGML_API void ggml_backend_sched_sweep_copies(ggml_backend_sched_t sched, struct ggml_sweep_copies * counts);

enum ggml_sweep_stage {
    GGML_SWEEP_EMBED, GGML_SWEEP_GDP, GGML_SWEEP_ROUTED, GGML_SWEEP_SHARED, GGML_SWEEP_MQA, GGML_SWEEP_STAGES
};
// Host launches on this thread. Single sweep bypasses CUDA graph replay.
GGML_BACKEND_API size_t ggml_cuda_gdp_mma_launch_count(void);
GGML_BACKEND_API size_t ggml_cuda_sparse_fa_launch_count(void);
GGML_BACKEND_API size_t ggml_cuda_sweep_q8_bytes(ggml_backend_t backend);
GGML_BACKEND_API void ggml_cuda_sweep_q8_layer(void);
GGML_BACKEND_API void ggml_cuda_sweep_q8_stats(size_t * hits, size_t * launches, size_t * conversions);
GGML_BACKEND_API bool ggml_cuda_sweep_sample_begin(ggml_backend_t backend);
// Logs one single_sweep_ops line, or only discards the sample for layer < 0. other_ms is the device timeline outside
// all named buckets. It includes time in which the stream waited for the host.
GGML_BACKEND_API bool ggml_cuda_sweep_sample_end(int layer, size_t tile, const char * kind);
struct ggml_sweep_timer;
GGML_BACKEND_API struct ggml_sweep_timer * ggml_cuda_sweep_timer_new(ggml_backend_t backend);
GGML_BACKEND_API bool ggml_cuda_sweep_stamp(struct ggml_sweep_timer * timer, int stage);
GGML_BACKEND_API bool ggml_cuda_sweep_timer_end(struct ggml_sweep_timer * timer, double ms[GGML_SWEEP_STAGES]);
GGML_BACKEND_API bool ggml_cuda_sweep_sm120a_mxfp4_supported(ggml_backend_t backend);
GGML_BACKEND_API bool ggml_cuda_sweep_grouped(ggml_backend_t backend, const void * up, const void * down,
        float * latent, const int32_t * ids, const float * weights, int rows, bool native, int * error, size_t * calls);

// Second stream of the GDP overlap, see src/chonk-prefill.h. The kernel uses no scheduler and no pool memory.
// The data is packed: q, k and v are the slabs of the convolution output, out has 128 more rows for the new state.
struct ggml_sweep_gdp_tile {
    float * q;
    float * k;
    float * v;
    float * g;
    float * beta;
    float * out;
    float * state; // the recurrent row, read by the kernel and then replaced by the new state
    int rows;
};
struct ggml_sweep_gdp;
GGML_BACKEND_API bool ggml_cuda_sweep_gdp_overlap_supported(ggml_backend_t backend);
GGML_BACKEND_API struct ggml_sweep_gdp * ggml_cuda_sweep_gdp_new(ggml_backend_t backend);
// Backend stream: the inputs of `slot` are written.
GGML_BACKEND_API bool ggml_cuda_sweep_gdp_ready(struct ggml_sweep_gdp * p, int slot);
// Second stream: wait for the inputs, run the kernel, store the state and mark `slot` as done.
GGML_BACKEND_API bool ggml_cuda_sweep_gdp_launch(struct ggml_sweep_gdp * p, int slot, const struct ggml_sweep_gdp_tile * tile);
// Backend stream: wait for the last launch of `slot`.
GGML_BACKEND_API bool ggml_cuda_sweep_gdp_wait(struct ggml_sweep_gdp * p, int slot);
// Drains both streams first, so it is safe after a failed or cancelled sweep. Accepts null.
GGML_BACKEND_API bool ggml_cuda_sweep_gdp_free(struct ggml_sweep_gdp * p);

// Exclusive, synchronous host-side lease. Scratch is device memory supplied
// by the caller and must outlive all work on the backend stream.
GGML_BACKEND_API bool ggml_cuda_sweep_begin(ggml_backend_t backend, void * scratch, size_t bytes);
GGML_BACKEND_API bool ggml_cuda_sweep_end(ggml_backend_t backend, size_t * peak, size_t * routed_dispatches);

#ifdef __cplusplus
}
#endif
