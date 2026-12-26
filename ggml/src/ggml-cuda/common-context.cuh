#pragma once

#include "common.cuh"
#include "chonk/chonk-models-cuda.cuh"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
    virtual void flush_deferred() {}
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// defined in mmid.cuh
struct ggml_cuda_mm_id_tile_spec;

// Opt-in SM 86 wide-verification MXFP4 kernel suite (Track 6).
static inline bool ggml_cuda_wide_mxfp4_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_CHONK_WIDE_MXFP4");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    return enabled;
}

static inline int ggml_cuda_wide_mxfp4_min_w() {
    static const int val = []() {
        const char * env = std::getenv("LLAMA_CHONK_WIDE_MXFP4_MIN_W");
        if (env == nullptr || env[0] == '\0') {
            return 8;
        }
        const int parsed = std::atoi(env);
        return parsed < 2 ? 2 : (parsed > 24 ? 24 : parsed);
    }();
    return val;
}

static inline bool ggml_cuda_wide_mxfp4_reuse_ids_enabled() {
    static const bool enabled = []() {
        if (!ggml_cuda_wide_mxfp4_enabled()) {
            return false;
        }
        const char * env = std::getenv("LLAMA_CHONK_WIDE_MXFP4_REUSE_IDS");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

static inline bool ggml_cuda_wide_mxfp4_fuse_act_enabled() {
    static const bool enabled = []() {
        if (!ggml_cuda_wide_mxfp4_enabled()) {
            return false;
        }
        const char * env = std::getenv("LLAMA_CHONK_WIDE_MXFP4_FUSE_ACT");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

static inline bool ggml_cuda_wide_mxfp4_ranges_overlap(const void * a, const size_t na, const void * b, const size_t nb) {
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return a0 < b0 + nb && b0 < a0 + na;
}

static constexpr int64_t GGML_CUDA_WIDE_MXFP4_MAX_ENTRIES    = 1024;
static constexpr size_t  GGML_CUDA_WIDE_MXFP4_PAIRS_INTS     = 1024 * 10; // MMQ_FEW_PAIR_INTS = 10
static constexpr size_t  GGML_CUDA_WIDE_MXFP4_IDS_DST_INTS   = 1024 + 128; // max J_best = 128
static constexpr size_t  GGML_CUDA_WIDE_MXFP4_TILE_SPEC_N    = 1024;
static constexpr size_t  GGML_CUDA_WIDE_MXFP4_ACT_Q8_1_BYTES = size_t(256) * 16 * 144 * 16; // 9.00 MiB (9,437,184 B)

// [TAG_CHONK_MEGAFUSE] opt-in GPU HBM & launch-overhead megafusion suite for NemoChonk
static inline bool ggml_cuda_env_flag(const char * name, bool default_val) {
    const char * env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return default_val;
    }
    return env[0] == '1' && env[1] == '\0';
}

static inline bool ggml_cuda_megafuse_enabled() {
    const char * turbo = std::getenv("CHONK_TURBO");
    const bool turbo_on = turbo != nullptr && turbo[0] == '1' && turbo[1] == '\0';
    static const bool val = ggml_cuda_env_flag("LLAMA_CHONK_MEGAFUSE", turbo_on);
    return val;
}

// Opt-in verify profile (auto-enabled under LLAMA_CHONK_MEGAFUSE=1 / CHONK_TURBO=1 unless CHONK_MMQ_FEW_AUTO=0).
static inline bool ggml_cuda_chonk_verify_profile() {
    static const bool enabled = ggml_cuda_env_flag("CHONK_MMQ_FEW_AUTO", ggml_cuda_megafuse_enabled());
    return enabled;
}

static inline bool ggml_cuda_zero_i2f_mxfp4() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool enabled = ggml_cuda_env_flag("CHONK_ZERO_I2F_MXFP4", ggml_cuda_chonk_verify_profile());
    return enabled;
#endif
}

static inline bool ggml_cuda_bitplane_lmhead_enabled() {
    static const bool val = ggml_cuda_env_flag("LLAMA_CHONK_BITPLANE_LMHEAD", ggml_cuda_megafuse_enabled());
    return val;
}

static inline bool ggml_cuda_gdp_prologue_enabled() {
    static const bool val = ggml_cuda_env_flag("LLAMA_CHONK_GDP_PROLOGUE", ggml_cuda_megafuse_enabled());
    return val;
}

static inline bool ggml_cuda_mmq_few_src1_cache_enabled() {
    static const bool val = ggml_cuda_env_flag("LLAMA_CHONK_MMQ_FEW_SRC1_CACHE", ggml_cuda_megafuse_enabled());
    return val;
}

static inline int ggml_cuda_q8_mmq_few_min_w() {
    static const int val = [] {
        const char * env = std::getenv("LLAMA_CHONK_Q8_MMQ_FEW_MIN_W");
        if (env == nullptr || env[0] == '\0') {
            return 5;
        }
        const int v = std::atoi(env);
        return v < 2 ? 2 : (v > 24 ? 24 : v);
    }();
    return val;
}

struct ggml_cuda_megafuse_state {
    // Lossless 5-bit/3-bit split of Q8_0 output.weight ([n_embd, n_vocab]) for exact greedy argmax
    struct bitplane_lmhead_cache {
        const void * src_weight = nullptr;
        int64_t      n_embd     = 0;
        int64_t      n_vocab    = 0;
        int64_t      max_cols   = 16;
        int64_t      max_blocks = 1024;
        uint16_t *   d_plane    = nullptr; // [n_vocab * n_blk] FP16 scales (48 MiB @ 262K x 3072)
        uint8_t  *   hi5_plane  = nullptr; // [n_vocab * n_blk * 20] biased 5-bit q_hi (480 MiB)
        uint8_t  *   lo3_plane  = nullptr; // [n_vocab * n_blk * 12] unsigned 3-bit q_lo (288 MiB)
        float    *   err_norm   = nullptr; // [n_vocab] rounded-up ||d * (q_lo - 3.5)||_2 (1 MiB)
        void     *   x_q8       = nullptr; // [max_cols * n_blk] block_q8_1 scratch
        float    *   x_norm     = nullptr; // [max_cols] ||dequant(x_q8)||_2
        float    *   seed_val   = nullptr; // [max_cols]
        int32_t  *   seed_arg   = nullptr; // [max_cols]
        float    *   part_val   = nullptr; // [max_blocks * max_cols]
        int32_t  *   part_arg   = nullptr; // [max_blocks * max_cols]
        bool         ready      = false;
    } lmhead;

    // Graph-call-scoped quantized src1 cache for repeated dense mmq-few calls (W=5..24)
    static constexpr int MAX_SRC1_CACHE = 4;
    struct src1_cache_entry {
        const void * src1_data   = nullptr;
        size_t       src1_bytes  = 0;
        int          src1_type   = 0;
        int          ncg         = 0;
        int          ds_layout   = 0;
        bool         nvfp4_order = false;
        int64_t      ne10        = 0;
        int64_t      ne11        = 0;
        int64_t      ne12        = 0;
        int64_t      ne13        = 0;
        int64_t      s11         = 0;
        int64_t      s12         = 0;
        int64_t      s13         = 0;
        void       * dev_ptr     = nullptr;
        size_t       cap_bytes   = 0;
        bool         valid       = false;
    } src1_cache[MAX_SRC1_CACHE];
    int src1_cache_rr = 0;

    // Opt-in telemetry (printed when LLAMA_CHONK_PROFILE=1)
    uint64_t gdp_cpy_fused       = 0;
    uint64_t gdp_prologue_fused  = 0;
    uint64_t silu_ssm_norm_fused = 0;
    uint64_t hc_read_norm_fused  = 0;
    uint64_t hc_write_fused      = 0;
    uint64_t hc_wide_step_fused  = 0;
    uint64_t conv_state_rs_fused = 0;
    uint64_t mmq_few_q8_hits     = 0;
    uint64_t mmq_few_q8_misses   = 0;
    uint64_t bitplane_calls      = 0;
    uint64_t argmax_prob_calls   = 0;
};

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // [TAG_CHONK_MEGAFUSE] persistent megafuse scratch, bit-plane LM head & src1 cache
    ggml_cuda_megafuse_state megafuse;

    void megafuse_src1_cache_clear() {
        for (int i = 0; i < ggml_cuda_megafuse_state::MAX_SRC1_CACHE; ++i) {
            megafuse.src1_cache[i].valid = false;
        }
    }

    void megafuse_src1_cache_invalidate_range(const void * ptr, size_t nbytes) {
        if (ptr == nullptr || nbytes == 0) {
            return;
        }
        const uintptr_t a0 = (uintptr_t) ptr;
        const uintptr_t a1 = a0 + nbytes;
        for (int i = 0; i < ggml_cuda_megafuse_state::MAX_SRC1_CACHE; ++i) {
            auto & e = megafuse.src1_cache[i];
            if (!e.valid) {
                continue;
            }
            const uintptr_t b0 = (uintptr_t) e.src1_data;
            const uintptr_t b1 = b0 + e.src1_bytes;
            if (a0 < b1 && b0 < a1) {
                e.valid = false;
            }
        }
    }

    void megafuse_free() {
        auto & lm = megafuse.lmhead;
        if (lm.d_plane)   { CUDA_CHECK(cudaFree(lm.d_plane));   lm.d_plane   = nullptr; }
        if (lm.hi5_plane) { CUDA_CHECK(cudaFree(lm.hi5_plane)); lm.hi5_plane = nullptr; }
        if (lm.lo3_plane) { CUDA_CHECK(cudaFree(lm.lo3_plane)); lm.lo3_plane = nullptr; }
        if (lm.err_norm)  { CUDA_CHECK(cudaFree(lm.err_norm));  lm.err_norm  = nullptr; }
        if (lm.x_q8)      { CUDA_CHECK(cudaFree(lm.x_q8));      lm.x_q8      = nullptr; }
        if (lm.x_norm)    { CUDA_CHECK(cudaFree(lm.x_norm));    lm.x_norm    = nullptr; }
        if (lm.seed_val)  { CUDA_CHECK(cudaFree(lm.seed_val));  lm.seed_val  = nullptr; }
        if (lm.seed_arg)  { CUDA_CHECK(cudaFree(lm.seed_arg));  lm.seed_arg  = nullptr; }
        if (lm.part_val)  { CUDA_CHECK(cudaFree(lm.part_val));  lm.part_val  = nullptr; }
        if (lm.part_arg)  { CUDA_CHECK(cudaFree(lm.part_arg));  lm.part_arg  = nullptr; }
        lm.ready = false;
        for (int i = 0; i < ggml_cuda_megafuse_state::MAX_SRC1_CACHE; ++i) {
            if (megafuse.src1_cache[i].dev_ptr) {
                CUDA_CHECK(cudaFree(megafuse.src1_cache[i].dev_ptr));
                megafuse.src1_cache[i].dev_ptr   = nullptr;
                megafuse.src1_cache[i].cap_bytes = 0;
                megafuse.src1_cache[i].valid     = false;
            }
        }
    }

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

    // Opt-in fixed scratch for SM 86 wide-verification MXFP4 (graph-stable addresses, allocated once outside capture).
    struct wide_mxfp4_scratch {
        enum ids_kind_t { WIDE_IDS_NONE = 0, WIDE_IDS_MMQ_FEW = 1, WIDE_IDS_MMQ = 2 };
        enum act_kind_t { WIDE_ACT_NONE = 0, WIDE_ACT_MMVQ = 1, WIDE_ACT_MMQ = 2, WIDE_ACT_MMQ_FEW = 3 };

        bool allocated = false;
        int * pairs = nullptr;
        int * entry_map = nullptr;
        int32_t * ids_dst = nullptr;
        ggml_cuda_mm_id_tile_spec * tile_spec = nullptr;
        void * act_q8_1 = nullptr;

        bool allow_reuse = false;

        ids_kind_t ids_kind = WIDE_IDS_NONE;
        const void * ids_data = nullptr;
        size_t ids_nbytes = 0;
        int64_t n_experts = 0;
        int64_t n_tokens = 0;
        int64_t n_expert_used = 0;
        int64_t si1 = 0;
        int npairs_max = 0;
        int J_best = 0;
        int ntj = 0;
        bool ids_use_hash = false;
        bool ids_ne01_aligned128 = false;

        act_kind_t act_kind = WIDE_ACT_NONE;
        const ggml_tensor * act_dst_node = nullptr;
        const void * act_src_data = nullptr;
        size_t act_src_nbytes = 0;
        const void * act_ids_data = nullptr;
        int64_t act_ne00 = 0;
        int64_t act_ne11 = 0;
        int64_t act_n_tokens = 0;
        int64_t act_n_expert_used = 0;
        int act_npairs_max = 0;
        int act_ds_layout = 0;
        bool act_zero_skipped_needed = false;
    } wide_mxfp4;

    bool wide_mxfp4_ensure_alloc(cudaStream_t stream) {
        if (wide_mxfp4.allocated) {
            return true;
        }
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return false;
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc(&wide_mxfp4.pairs,     GGML_CUDA_WIDE_MXFP4_PAIRS_INTS * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&wide_mxfp4.entry_map, GGML_CUDA_WIDE_MXFP4_MAX_ENTRIES * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&wide_mxfp4.ids_dst,   GGML_CUDA_WIDE_MXFP4_IDS_DST_INTS * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&wide_mxfp4.tile_spec, GGML_CUDA_WIDE_MXFP4_TILE_SPEC_N * 16)); // sizeof(ggml_cuda_mm_id_tile_spec) == 16
        CUDA_CHECK(cudaMalloc(&wide_mxfp4.act_q8_1,  GGML_CUDA_WIDE_MXFP4_ACT_Q8_1_BYTES));
        wide_mxfp4.allocated = true;
        return true;
    }

    void wide_mxfp4_free() {
        if (!wide_mxfp4.allocated) {
            return;
        }
        if (wide_mxfp4.pairs != nullptr)     { CUDA_CHECK(cudaFree(wide_mxfp4.pairs));     wide_mxfp4.pairs = nullptr; }
        if (wide_mxfp4.entry_map != nullptr) { CUDA_CHECK(cudaFree(wide_mxfp4.entry_map)); wide_mxfp4.entry_map = nullptr; }
        if (wide_mxfp4.ids_dst != nullptr)   { CUDA_CHECK(cudaFree(wide_mxfp4.ids_dst));   wide_mxfp4.ids_dst = nullptr; }
        if (wide_mxfp4.tile_spec != nullptr) { CUDA_CHECK(cudaFree(wide_mxfp4.tile_spec)); wide_mxfp4.tile_spec = nullptr; }
        if (wide_mxfp4.act_q8_1 != nullptr)  { CUDA_CHECK(cudaFree(wide_mxfp4.act_q8_1));  wide_mxfp4.act_q8_1 = nullptr; }
        wide_mxfp4.allocated = false;
    }

    void wide_mxfp4_clear() {
        wide_mxfp4.allow_reuse = false;
        wide_mxfp4.ids_kind = wide_mxfp4_scratch::WIDE_IDS_NONE;
        wide_mxfp4.ids_data = nullptr;
        wide_mxfp4.ids_nbytes = 0;
        wide_mxfp4.act_kind = wide_mxfp4_scratch::WIDE_ACT_NONE;
        wide_mxfp4.act_dst_node = nullptr;
        wide_mxfp4.act_src_data = nullptr;
        wide_mxfp4.act_src_nbytes = 0;
        wide_mxfp4.act_ids_data = nullptr;
        wide_mxfp4.act_zero_skipped_needed = false;
    }

    void wide_mxfp4_invalidate_ids_if_writes(const ggml_tensor * node) {
        if (wide_mxfp4.ids_kind == wide_mxfp4_scratch::WIDE_IDS_NONE || node == nullptr || node->data == nullptr) {
            return;
        }
        const size_t nbytes = ggml_nbytes(node);
        if (ggml_cuda_wide_mxfp4_ranges_overlap(node->data, nbytes, wide_mxfp4.ids_data, wide_mxfp4.ids_nbytes)) {
            wide_mxfp4.ids_kind = wide_mxfp4_scratch::WIDE_IDS_NONE;
            wide_mxfp4.ids_data = nullptr;
            wide_mxfp4.ids_nbytes = 0;
        }
    }

    void wide_mxfp4_invalidate_if_writes(const ggml_tensor * node) {
        if (node == nullptr || node->data == nullptr) {
            return;
        }
        wide_mxfp4_invalidate_ids_if_writes(node);
        if (wide_mxfp4.act_kind != wide_mxfp4_scratch::WIDE_ACT_NONE) {
            const size_t nbytes = ggml_nbytes(node);
            if (ggml_cuda_wide_mxfp4_ranges_overlap(node->data, nbytes, wide_mxfp4.act_src_data, wide_mxfp4.act_src_nbytes)) {
                wide_mxfp4.act_kind = wide_mxfp4_scratch::WIDE_ACT_NONE;
                wide_mxfp4.act_dst_node = nullptr;
                wide_mxfp4.act_src_data = nullptr;
                wide_mxfp4.act_src_nbytes = 0;
                wide_mxfp4.act_ids_data = nullptr;
                wide_mxfp4.act_zero_skipped_needed = false;
            }
        }
    }

    bool wide_mxfp4_ids_match_mmq_few(
            const void * ids_data, const int64_t n_experts, const int64_t n_tokens,
            const int64_t n_expert_used, const int64_t si1, const int npairs_max) const {
        return wide_mxfp4.allow_reuse && wide_mxfp4.allocated &&
            wide_mxfp4.ids_kind == wide_mxfp4_scratch::WIDE_IDS_MMQ_FEW &&
            wide_mxfp4.ids_data == ids_data &&
            wide_mxfp4.n_experts == n_experts &&
            wide_mxfp4.n_tokens == n_tokens &&
            wide_mxfp4.n_expert_used == n_expert_used &&
            wide_mxfp4.si1 == si1 &&
            wide_mxfp4.npairs_max == npairs_max;
    }

    bool wide_mxfp4_ids_match_mmq(
            const void * ids_data, const int64_t n_experts, const int64_t n_tokens,
            const int64_t n_expert_used, const int64_t si1, const int J_best, const int ntj) const {
        return wide_mxfp4.allow_reuse && wide_mxfp4.allocated &&
            wide_mxfp4.ids_kind == wide_mxfp4_scratch::WIDE_IDS_MMQ &&
            wide_mxfp4.ids_data == ids_data &&
            wide_mxfp4.n_experts == n_experts &&
            wide_mxfp4.n_tokens == n_tokens &&
            wide_mxfp4.n_expert_used == n_expert_used &&
            wide_mxfp4.si1 == si1 &&
            wide_mxfp4.J_best == J_best &&
            wide_mxfp4.ntj == ntj;
    }

    const void * wide_mxfp4_consume_act_mmvq(
            const ggml_tensor * dst, const ggml_type type_src0, const void * ids_data,
            const int64_t ne00, const int64_t ne11, const int64_t n_tokens, const int64_t ne13) {
        if (!wide_mxfp4.allow_reuse || !wide_mxfp4.allocated ||
            wide_mxfp4.act_kind != wide_mxfp4_scratch::WIDE_ACT_MMVQ ||
            wide_mxfp4.act_dst_node != dst ||
            type_src0 != GGML_TYPE_MXFP4 ||
            wide_mxfp4.act_ids_data != ids_data ||
            wide_mxfp4.act_ne00 != ne00 ||
            wide_mxfp4.act_ne11 != ne11 ||
            wide_mxfp4.act_n_tokens != n_tokens ||
            ne13 != 1) {
            return nullptr;
        }
        wide_mxfp4.act_kind = wide_mxfp4_scratch::WIDE_ACT_NONE;
        wide_mxfp4.act_dst_node = nullptr;
        wide_mxfp4.act_src_data = nullptr;
        wide_mxfp4.act_src_nbytes = 0;
        wide_mxfp4.act_ids_data = nullptr;
        wide_mxfp4.act_zero_skipped_needed = false;
        return wide_mxfp4.act_q8_1;
    }

    const void * wide_mxfp4_consume_act_mmq_few(
            const ggml_tensor * dst, const ggml_type type_src0, const void * ids_data,
            const int64_t ne00, const int64_t ne11, const int64_t n_tokens, const int64_t n_expert_used,
            const int npairs_max, const int ds_layout, bool & zero_skipped_needed) {
        zero_skipped_needed = false;
        if (!wide_mxfp4.allow_reuse || !wide_mxfp4.allocated ||
            wide_mxfp4.act_kind != wide_mxfp4_scratch::WIDE_ACT_MMQ_FEW ||
            wide_mxfp4.act_dst_node != dst ||
            type_src0 != GGML_TYPE_MXFP4 ||
            wide_mxfp4.act_ids_data != ids_data ||
            wide_mxfp4.act_ne00 != ne00 ||
            wide_mxfp4.act_ne11 != ne11 ||
            wide_mxfp4.act_n_tokens != n_tokens ||
            wide_mxfp4.act_n_expert_used != n_expert_used ||
            wide_mxfp4.act_npairs_max != npairs_max ||
            wide_mxfp4.act_ds_layout != ds_layout) {
            return nullptr;
        }
        zero_skipped_needed = wide_mxfp4.act_zero_skipped_needed;
        wide_mxfp4.act_kind = wide_mxfp4_scratch::WIDE_ACT_NONE;
        wide_mxfp4.act_dst_node = nullptr;
        wide_mxfp4.act_src_data = nullptr;
        wide_mxfp4.act_src_nbytes = 0;
        wide_mxfp4.act_ids_data = nullptr;
        wide_mxfp4.act_zero_skipped_needed = false;
        return wide_mxfp4.act_q8_1;
    }

    const void * wide_mxfp4_consume_act_mmq(
            const ggml_tensor * dst, const ggml_type type_src0, const void * ids_data,
            const int64_t ne00, const int64_t ne11, const int64_t n_tokens, const int64_t n_expert_used,
            const int ds_layout, bool & zero_skipped_needed) {
        zero_skipped_needed = false;
        if (!wide_mxfp4.allow_reuse || !wide_mxfp4.allocated ||
            wide_mxfp4.act_kind != wide_mxfp4_scratch::WIDE_ACT_MMQ ||
            wide_mxfp4.act_dst_node != dst ||
            type_src0 != GGML_TYPE_MXFP4 ||
            wide_mxfp4.act_ids_data != ids_data ||
            wide_mxfp4.act_ne00 != ne00 ||
            wide_mxfp4.act_ne11 != ne11 ||
            wide_mxfp4.act_n_tokens != n_tokens ||
            wide_mxfp4.act_n_expert_used != n_expert_used ||
            wide_mxfp4.act_ds_layout != ds_layout) {
            return nullptr;
        }
        zero_skipped_needed = wide_mxfp4.act_zero_skipped_needed;
        wide_mxfp4.act_kind = wide_mxfp4_scratch::WIDE_ACT_NONE;
        wide_mxfp4.act_dst_node = nullptr;
        wide_mxfp4.act_src_data = nullptr;
        wide_mxfp4.act_src_nbytes = 0;
        wide_mxfp4.act_ids_data = nullptr;
        wide_mxfp4.act_zero_skipped_needed = false;
        return wide_mxfp4.act_q8_1;
    }

#ifdef USE_CUDA_GRAPH
    // Map from first_node_ptr to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe)
    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;
    bool cuda_graph_capturing = false;
    bool cuda_graph_pool_invalidated = false;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const void * first_node_ptr, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // NOVA-8 intra-graph Q8_1 activation quantization cache (0-ULP bit-exact, strictly invalidated on writes)
    struct nova_q8_1_cache {
        static constexpr int    MAX_SLOTS  = 16;
        static constexpr size_t SLOT_BYTES = 256 * 1024; // 256 KiB per slot = 4 MiB total

        struct slot_entry {
            bool      valid      = false;
            uintptr_t src_lo     = 0;
            uintptr_t src_hi     = 0;
            int       src_type   = 0;
            int64_t   ne10       = 0;
            int64_t   total_rows = 0;
            uint64_t  lru_tick   = 0;
        };

        char *     slab      = nullptr;
        bool       active    = false;
        uint64_t   tick      = 0;
        uint64_t   hits      = 0;
        uint64_t   misses    = 0;
        slot_entry slots[MAX_SLOTS] = {};

        void ensure_allocated(int dev) {
            if (slab == nullptr) {
                ggml_cuda_set_device(dev);
                CUDA_CHECK(cudaMalloc(&slab, (size_t) MAX_SLOTS * SLOT_BYTES));
            }
        }

        void release() {
            if (slab != nullptr) {
                CUDA_CHECK(cudaFree(slab));
                slab = nullptr;
            }
            clear();
        }

        void clear() {
            for (int i = 0; i < MAX_SLOTS; ++i) {
                slots[i].valid = false;
            }
            tick = 0;
        }

        void invalidate_range(uintptr_t lo, uintptr_t hi) {
            if (lo >= hi) {
                return;
            }
            for (int i = 0; i < MAX_SLOTS; ++i) {
                if (slots[i].valid && slots[i].src_lo < hi && lo < slots[i].src_hi) {
                    slots[i].valid = false;
                }
            }
        }

        void invalidate_tensor(const ggml_tensor * t) {
            for (const ggml_tensor * cur = t; cur != nullptr; cur = cur->view_src) {
                if (cur->data == nullptr) {
                    continue;
                }
                const uintptr_t lo = (uintptr_t) cur->data;
                size_t nb = ggml_nbytes(cur);
                if (!ggml_is_contiguous(cur) && cur->ne[0] > 0 && cur->ne[1] > 0 && cur->ne[2] > 0 && cur->ne[3] > 0) {
                    const int64_t blck = ggml_blck_size(cur->type);
                    const int64_t nb0_blocks = (cur->ne[0] + blck - 1) / blck;
                    const size_t span = ggml_type_size(cur->type)
                        + (size_t) (nb0_blocks > 0 ? nb0_blocks - 1 : 0) * cur->nb[0]
                        + (size_t) (cur->ne[1] - 1) * cur->nb[1]
                        + (size_t) (cur->ne[2] - 1) * cur->nb[2]
                        + (size_t) (cur->ne[3] - 1) * cur->nb[3];
                    if (span > nb) {
                        nb = span;
                    }
                }
                invalidate_range(lo, lo + nb);
            }
        }

        char * lookup(const void * src_data, int src_type, int64_t ne10, int64_t total_rows) {
            if (!active || slab == nullptr) {
                return nullptr;
            }
            const uintptr_t lo = (uintptr_t) src_data;
            for (int i = 0; i < MAX_SLOTS; ++i) {
                if (slots[i].valid &&
                    slots[i].src_lo == lo &&
                    slots[i].src_type == src_type &&
                    slots[i].ne10 == ne10 &&
                    slots[i].total_rows == total_rows) {
                    slots[i].lru_tick = ++tick;
                    ++hits;
                    return slab + (size_t) i * SLOT_BYTES;
                }
            }
            return nullptr;
        }

        char * allocate_slot(const void * src_data, size_t src_bytes, int src_type, int64_t ne10, int64_t total_rows) {
            if (!active || slab == nullptr) {
                return nullptr;
            }
            int victim = -1;
            uint64_t min_tick = UINT64_MAX;
            for (int i = 0; i < MAX_SLOTS; ++i) {
                if (!slots[i].valid) {
                    victim = i;
                    break;
                }
                if (slots[i].lru_tick < min_tick) {
                    min_tick = slots[i].lru_tick;
                    victim = i;
                }
            }
            const uintptr_t lo = (uintptr_t) src_data;
            slots[victim].valid      = true;
            slots[victim].src_lo     = lo;
            slots[victim].src_hi     = lo + src_bytes;
            slots[victim].src_type   = src_type;
            slots[victim].ne10       = ne10;
            slots[victim].total_rows = total_rows;
            slots[victim].lru_tick   = ++tick;
            ++misses;
            return slab + (size_t) victim * SLOT_BYTES;
        }
    } q8_1_cache;

    uint64_t nova_shexp_fused_count = 0;
    uint64_t nova_moe_compact_count = 0;

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};
