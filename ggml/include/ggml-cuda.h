#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// Optional split fences for a leased CUDA expert arena. Tags encode ordinal
// and phase: positive starts a split (low 2 bits == 3 also ends it), negative
// ends a split.
typedef int  (*ggml_prefill_tag)(const struct ggml_tensor *, void *);
typedef bool (*ggml_prefill_fence)(ggml_backend_t, int, void *);
GGML_API void ggml_backend_sched_set_prefill(ggml_backend_sched_t sched,
        ggml_prefill_tag tag, ggml_prefill_fence fence, void * user);

struct ggml_cuda_prefill;
GGML_BACKEND_API struct ggml_cuda_prefill * ggml_cuda_prefill_new(ggml_backend_t backend, bool bounce);
GGML_BACKEND_API bool ggml_cuda_prefill_reset(struct ggml_cuda_prefill * p, bool bounce);
GGML_BACKEND_API bool ggml_cuda_prefill_set_device(struct ggml_cuda_prefill * p);
GGML_BACKEND_API bool ggml_cuda_prefill_begin(struct ggml_cuda_prefill * p, int bank);
GGML_BACKEND_API bool ggml_cuda_prefill_copy(struct ggml_cuda_prefill * p, void * dst, const void * src,
        size_t bytes, bool device, bool pinned);
GGML_BACKEND_API bool ggml_cuda_prefill_flush(struct ggml_cuda_prefill * p);
GGML_BACKEND_API bool ggml_cuda_prefill_ready_up(struct ggml_cuda_prefill * p, int bank);
GGML_BACKEND_API bool ggml_cuda_prefill_wait_up(struct ggml_cuda_prefill * p, int bank);
GGML_BACKEND_API bool ggml_cuda_prefill_ready(struct ggml_cuda_prefill * p, int bank);
GGML_BACKEND_API bool ggml_cuda_prefill_wait(struct ggml_cuda_prefill * p, int bank);
GGML_BACKEND_API bool ggml_cuda_prefill_release(struct ggml_cuda_prefill * p, int bank);
GGML_BACKEND_API bool ggml_cuda_prefill_read_ids(struct ggml_cuda_prefill * p, const void * src,
        size_t row_bytes, size_t src_pitch, size_t n_rows, int32_t * dst);
// Double-buffered non-blocking ids (LLAMA_MOE_PREFILL_STAGE_OVERLAP): the D2H is
// queued on the compute stream behind the router, and only the waiter blocks.
GGML_BACKEND_API bool ggml_cuda_prefill_ids_async(struct ggml_cuda_prefill * p, int slot, const void * src,
        size_t row_bytes, size_t src_pitch, size_t n_rows);
GGML_BACKEND_API bool ggml_cuda_prefill_ids_wait(struct ggml_cuda_prefill * p, int slot, int32_t * dst, size_t total);
GGML_BACKEND_API bool ggml_cuda_prefill_drain(struct ggml_cuda_prefill * p, int last_bank, bool full);
GGML_BACKEND_API bool ggml_cuda_prefill_free(struct ggml_cuda_prefill * p);

// U3 SP-MoE speculative expert staging outside LRU (LLAMA_CHONK_SPMOE_PREFETCH=1).
struct ggml_cuda_spmoe_stage;
struct chonk_spmoe_dev_table;
GGML_BACKEND_API struct ggml_cuda_spmoe_stage * ggml_cuda_spmoe_stage_new(
        ggml_backend_t backend, size_t up_bytes, size_t down_bytes);
GGML_BACKEND_API void ggml_cuda_spmoe_stage_free(struct ggml_cuda_spmoe_stage * s);
GGML_BACKEND_API bool ggml_cuda_spmoe_stage_copy_pair(
        struct ggml_cuda_spmoe_stage * s, int slot, const void * up_host, const void * down_host);
GGML_BACKEND_API bool ggml_cuda_spmoe_stage_query_slot(
        struct ggml_cuda_spmoe_stage * s, int slot, bool * completed_out);
GGML_BACKEND_API bool ggml_cuda_spmoe_stage_publish(
        struct ggml_cuda_spmoe_stage * s, const struct chonk_spmoe_dev_table * host_table,
        int n_ready_slots, const int * ready_slots);
GGML_BACKEND_API const void * ggml_cuda_spmoe_stage_dev_table(const struct ggml_cuda_spmoe_stage * s);
GGML_BACKEND_API const char * ggml_cuda_spmoe_stage_slot_ptr(const struct ggml_cuda_spmoe_stage * s, int slot, int bank);

// Opt-in critical-path profiler telemetry (LLAMA_CHONK_PROFILE=1).
// Zero overhead when disabled.
#define GGML_CUDA_CHONK_WIDTH_BINS 33

struct ggml_cuda_chonk_fill_event {
    uint64_t seq;
    uint64_t t_fork;
    uint64_t t_fill_start;
    uint64_t t_fill_end;
    uint64_t t_consumer_ready;
    uint64_t t_join_done;
    uint64_t bytes;
    int32_t  il;
    int32_t  bank_idx;
    int32_t  n_copied;
    int32_t  n_max;
    int32_t  stream_idx;
    int32_t  join_kind;
};

struct ggml_cuda_chonk_profile_stats {
    bool     enabled;
    uint64_t graph_replays;
    uint64_t graph_captures;
    uint64_t graph_updates;
    uint64_t graph_update_fails;
    uint64_t graph_eager;
    uint64_t eager_disabled;
    uint64_t eager_incompatible;
    uint64_t eager_warmup;
    uint64_t warmup_resets;
    uint64_t evictions;
    uint64_t invalidations;
    uint64_t mmid_sync_incompat;
    uint64_t mmid_mmvq[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mmid_mmq_few[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mmid_mmq[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mmid_mmvf[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mmid_mmf[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mmid_sync_fallback[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mmid_fused_mmvq[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mmid_fused_mmq[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mmid_mxfp4_mmvq[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mmid_mxfp4_mmq_few[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mmid_mxfp4_mmq[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mm_mmvq[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mm_mmq_few[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mm_mmq[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t mm_cublas[GGML_CUDA_CHONK_WIDTH_BINS];
    uint64_t ring_overflows;
    uint64_t ring_head;
    uint64_t ring_drained;
};

// Switches of the backend as resolved from the environment, the same for all devices of the process.
struct ggml_cuda_chonk_config {
    bool fill_opt;    // LLAMA_CHONK_FILL_OPT
    bool fill_prio;   // LLAMA_CHONK_FILL_PRIO
    int  fill_ctas;   // LLAMA_MOE_CACHE_FILL_CTAS
    bool graphs;      // built with CUDA graphs and not disabled (GGML_CUDA_DISABLE_GRAPHS)
    bool graph_cache; // LLAMA_CHONK_GRAPH_CACHE, needs graphs
};

GGML_BACKEND_API void   ggml_cuda_chonk_get_config(struct ggml_cuda_chonk_config * out);
GGML_BACKEND_API bool   ggml_cuda_chonk_profile_enabled(ggml_backend_t backend);
GGML_BACKEND_API bool   ggml_cuda_chonk_profile_get(ggml_backend_t backend, struct ggml_cuda_chonk_profile_stats * out);
GGML_BACKEND_API size_t ggml_cuda_chonk_profile_drain_fills(ggml_backend_t backend, struct ggml_cuda_chonk_fill_event * out, size_t max_events, uint64_t * overflows_out);

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
