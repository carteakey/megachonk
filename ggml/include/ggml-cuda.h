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
GGML_BACKEND_API bool ggml_cuda_prefill_drain(struct ggml_cuda_prefill * p, int last_bank, bool full);
GGML_BACKEND_API bool ggml_cuda_prefill_free(struct ggml_cuda_prefill * p);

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
