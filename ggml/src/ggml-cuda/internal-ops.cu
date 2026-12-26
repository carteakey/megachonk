#include "ggml-chonk-sparse-down.h"
#include "chonk/sparse-down.cuh"
#define CHONK_INTERNAL_OPS_IMPL
#include "chonk/chonk-models-cuda.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "internal-ops.cuh"
#include "chonk/internal-async-validate.h"
#include "chonk/moe-cache-validate.h"
#include "top-k-mask.cuh"
#include "ggml-chonk-crans32.h"
#include "ggml-chonk-prefill-batch.h"
#include "ggml-chonk-route-swap.h"
#include "ggml-chonk-psr.h"
#include "ggml-chonk-coprune.h"
#include "ggml-chonk-spmoe-prefetch.h"
#include "ggml-chonk-pp.h"
#include "chonk/chonk-prefill.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-cuda.h"
#include "ggml-chonk-cuda.h"
#include "ggml-chonk-sweep.h"
#include "ggml-backend-impl.h"

// The compute stream owns a bank from wait through release. A single producer
// submits transfers, including the two optional pinned host bounce buffers.
struct ggml_cuda_prefill {
    int device;
    cudaStream_t compute;
    cudaStream_t transfer = nullptr;
    cudaEvent_t ready_up[2] = {};
    cudaEvent_t ready[2] = {};
    cudaEvent_t free_bank[2] = {};
    cudaEvent_t copied[2] = {};
    // One event interval per route on each stream, read only after drain.
    cudaEvent_t origin = nullptr;
    cudaEvent_t timing[28][4] = {};
    int staged = 0, waited = 0;
    bool timing_active = false;
    cudaEvent_t ids_ev = nullptr;
    void * host[2] = {};
    void * ids_host = nullptr;
    size_t ids_cap = 0;
    int next = 0;
    // Overlap mode: one pinned ids buffer and event per bank parity. Slot s is
    // rewritten only after the reader of the previous use of s was joined.
    cudaEvent_t ids_evs[2] = {};
    void * ids_hosts[2] = {};
    size_t ids_caps[2] = {};
    size_t ids_len[2] = {};
    // U4 batched prefill staging (LLAMA_CHONK_BATCHED_PREFILL=1):
    // Coalesce pinned H2D / D2D runs and submit via cudaMemcpyBatchAsync on CUDA >= 12.8.
    chonk_prefill_copy_plan batch = {};
    bool batched_enabled  = false;
    bool batch_api_failed = false;
};

static constexpr size_t prefill_chunk = 8*1024*1024;

static bool ggml_cuda_prefill_flush_batch(ggml_cuda_prefill * p) {
    if (!p || p->batch.count == 0) {
        return p != nullptr;
    }
    auto fallback_loop = [&]() -> bool {
        for (size_t i = 0; i < p->batch.count; ++i) {
            const auto & op = p->batch.ops[i];
            if (cudaMemcpyAsync(op.dst, op.src, op.bytes,
                    op.device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,
                    p->transfer) != cudaSuccess) {
                p->batch.clear();
                return false;
            }
        }
        p->batch.clear();
        return true;
    };
#if CUDART_VERSION >= 12080
    if (p->batch.count >= 2 && !p->batch_api_failed && p->transfer != nullptr) {
        const size_t n     = p->batch.count;
        const size_t n_h2d = p->batch.partition_by_kind();
        void * dsts[chonk_prefill_copy_plan::max_ops];
        void * srcs[chonk_prefill_copy_plan::max_ops];
        size_t sizes[chonk_prefill_copy_plan::max_ops];
        for (size_t i = 0; i < n; ++i) {
            dsts[i]  = p->batch.ops[i].dst;
            srcs[i]  = const_cast<void *>(p->batch.ops[i].src);
            sizes[i] = p->batch.ops[i].bytes;
        }
        cudaMemcpyAttributes attrs[2] = {};
        size_t attrs_idxs[2] = {};
        size_t n_attrs = 0;
        if (n_h2d > 0) {
            attrs[n_attrs].srcAccessOrder = cudaMemcpySrcAccessOrderStream;
            attrs[n_attrs].srcLocHint     = { cudaMemLocationTypeHost, 0 };
            attrs[n_attrs].dstLocHint     = { cudaMemLocationTypeDevice, p->device };
            attrs[n_attrs].flags          = cudaMemcpyFlagPreferOverlapWithCompute;
            attrs_idxs[n_attrs]           = 0;
            ++n_attrs;
        }
        if (n_h2d < n) {
            attrs[n_attrs].srcAccessOrder = cudaMemcpySrcAccessOrderStream;
            attrs[n_attrs].srcLocHint     = { cudaMemLocationTypeDevice, p->device };
            attrs[n_attrs].dstLocHint     = { cudaMemLocationTypeDevice, p->device };
            attrs[n_attrs].flags          = cudaMemcpyFlagPreferOverlapWithCompute;
            attrs_idxs[n_attrs]           = n_h2d;
            ++n_attrs;
        }
#if CUDART_VERSION >= 13000
        const cudaError_t err = cudaMemcpyBatchAsync(dsts, srcs, sizes, n, attrs, attrs_idxs, n_attrs, p->transfer);
#else
        size_t fail_idx = 0;
        const cudaError_t err = cudaMemcpyBatchAsync(dsts, srcs, sizes, n, attrs, attrs_idxs, n_attrs, &fail_idx, p->transfer);
#endif
        if (err == cudaSuccess) {
            p->batch.clear();
            return true;
        }
        (void) cudaGetLastError();
        p->batch_api_failed = true;
    }
#endif
    return fallback_loop();
}

bool ggml_cuda_prefill_free(ggml_cuda_prefill * p) {
    if (!p) {
        return true;
    }
    CUDA_CHECK(cudaSetDevice(p->device));
    // Never hand memory back to decode while a producer or reader can still run.
    if (p->transfer) {
        CUDA_CHECK(cudaStreamSynchronize(p->transfer));
        CUDA_CHECK(cudaStreamDestroy(p->transfer));
    }
    CUDA_CHECK(cudaStreamSynchronize(p->compute));
    for (int i = 0; i < 2; ++i) {
        if (p->ready_up[i])  { CUDA_CHECK(cudaEventDestroy(p->ready_up[i])); }
        if (p->ready[i])     { CUDA_CHECK(cudaEventDestroy(p->ready[i])); }
        if (p->free_bank[i]) { CUDA_CHECK(cudaEventDestroy(p->free_bank[i])); }
        if (p->copied[i])    { CUDA_CHECK(cudaEventDestroy(p->copied[i])); }
        if (p->host[i])      { CUDA_CHECK(cudaFreeHost(p->host[i])); }
    }
    if (p->origin) { CUDA_CHECK(cudaEventDestroy(p->origin)); }
    for (auto & row : p->timing) {
        for (auto ev : row) {
            if (ev) { CUDA_CHECK(cudaEventDestroy(ev)); }
        }
    }
    if (p->ids_ev)   { CUDA_CHECK(cudaEventDestroy(p->ids_ev)); }
    if (p->ids_host) { CUDA_CHECK(cudaFreeHost(p->ids_host)); }
    for (int i = 0; i < 2; ++i) {
        if (p->ids_evs[i])   { CUDA_CHECK(cudaEventDestroy(p->ids_evs[i])); }
        if (p->ids_hosts[i]) { CUDA_CHECK(cudaFreeHost(p->ids_hosts[i])); }
    }
    delete p;
    return true;
}

bool ggml_cuda_sweep_profile(ggml_cuda_prefill * p) {
    for (auto & row : p->timing) {
        for (auto & ev : row) {
            if (!ev && cudaEventCreate(&ev) != cudaSuccess) { return false; }
        }
    }
    if ((!p->origin && cudaEventCreate(&p->origin) != cudaSuccess) ||
            cudaEventRecord(p->origin, p->compute) != cudaSuccess ||
            cudaStreamWaitEvent(p->transfer, p->origin, 0) != cudaSuccess) { return false; }
    p->batched_enabled = true;
    p->staged = p->waited = 0;
    p->timing_active = true;
    return true;
}

bool ggml_cuda_prefill_reset(ggml_cuda_prefill * p, bool bounce) {
    if (!p || cudaSetDevice(p->device) != cudaSuccess) {
        return false;
    }
    p->batch.clear();
    p->timing_active = false;
    const char * batched_env = getenv("LLAMA_CHONK_BATCHED_PREFILL");
    const char * stream_env  = getenv("LLAMA_MOE_PREFILL_STREAM");
    p->batched_enabled = (batched_env != nullptr && batched_env[0] != '\0')
        ? strcmp(batched_env, "1") == 0
        : (stream_env != nullptr && strcmp(stream_env, "1") == 0);
    for (int i = 0; i < 2; ++i) {
        p->ids_len[i] = 0;
        if (cudaEventRecord(p->free_bank[i], p->compute) != cudaSuccess) {
            return false;
        }
        if (bounce && !p->host[i]) {
            if (cudaMallocHost(&p->host[i], prefill_chunk) != cudaSuccess ||
                    cudaEventCreateWithFlags(&p->copied[i], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventRecord(p->copied[i], p->transfer) != cudaSuccess) {
                return false;
            }
        }
    }
    p->next = 0;
    return true;
}

ggml_cuda_prefill * ggml_cuda_prefill_new(ggml_backend_t backend, bool bounce) {
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx.device);
    auto * p = new ggml_cuda_prefill{ctx.device, ctx.stream()};
    bool ok = cudaStreamCreateWithFlags(&p->transfer, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&p->ids_ev, cudaEventDisableTiming) == cudaSuccess;
    for (int i = 0; ok && i < 2; ++i) {
        ok = cudaEventCreateWithFlags(&p->ready_up[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&p->ready[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&p->free_bank[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&p->ids_evs[i], cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && ggml_cuda_prefill_reset(p, bounce);
    if (!ok) {
        (void) cudaGetLastError();
        ggml_cuda_prefill_free(p);
        return nullptr;
    }
    return p;
}

bool ggml_cuda_prefill_set_device(ggml_cuda_prefill * p) {
    return p && cudaSetDevice(p->device) == cudaSuccess;
}

bool ggml_cuda_prefill_begin(ggml_cuda_prefill * p, int bank) {
    return ggml_cuda_prefill_set_device(p) &&
           ggml_cuda_prefill_flush_batch(p) &&
           cudaStreamWaitEvent(p->transfer, p->free_bank[bank], 0) == cudaSuccess &&
           (!p->timing_active || (p->staged < 28 && cudaEventRecord(p->timing[p->staged][0], p->transfer) == cudaSuccess));
}

bool ggml_cuda_prefill_copy(ggml_cuda_prefill * p, void * dst, const void * src,
        size_t bytes, bool device, bool pinned) {
    if (bytes == 0) {
        return true;
    }
    if (!src) {
        if (p->batch.overlaps_dst(dst, bytes) && !ggml_cuda_prefill_flush_batch(p)) {
            return false;
        }
        return cudaMemsetAsync(dst, 0, bytes, p->transfer) == cudaSuccess;
    }
    if (device || pinned) {
        if (p->batched_enabled) {
            auto st = p->batch.push(dst, src, bytes, device);
            if (st == chonk_prefill_push_status::full || st == chonk_prefill_push_status::invalid_overlap) {
                if (!ggml_cuda_prefill_flush_batch(p)) {
                    return false;
                }
                st = p->batch.push(dst, src, bytes, device);
            }
            return st == chonk_prefill_push_status::ok ||
                   st == chonk_prefill_push_status::coalesced ||
                   st == chonk_prefill_push_status::deduplicated;
        }
        return cudaMemcpyAsync(dst, src, bytes, device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,
                p->transfer) == cudaSuccess;
    }
    if (!ggml_cuda_prefill_flush_batch(p)) {
        return false;
    }
    // Pageable mappings are copied by a host worker, never a CUDA callback.
    for (size_t off = 0; off < bytes; off += prefill_chunk) {
        const int i = p->next;
        const size_t n = std::min(prefill_chunk, bytes - off);
        if (!p->host[i] || cudaEventSynchronize(p->copied[i]) != cudaSuccess) {
            return false;
        }
        memcpy(p->host[i], (const char *) src + off, n);
        if (cudaMemcpyAsync((char *) dst + off, p->host[i], n, cudaMemcpyHostToDevice, p->transfer) != cudaSuccess ||
                cudaEventRecord(p->copied[i], p->transfer) != cudaSuccess) {
            return false;
        }
        p->next ^= 1;
    }
    return true;
}

bool ggml_cuda_prefill_flush(ggml_cuda_prefill * p) {
    if (!ggml_cuda_prefill_set_device(p) || !p->transfer || !ggml_cuda_prefill_flush_batch(p)) {
        return false;
    }
    const cudaError_t err = cudaStreamQuery(p->transfer);
    return err == cudaSuccess || err == cudaErrorNotReady;
}

bool ggml_cuda_prefill_ready_up(ggml_cuda_prefill * p, int bank) {
    return ggml_cuda_prefill_flush_batch(p) &&
           cudaEventRecord(p->ready_up[bank], p->transfer) == cudaSuccess;
}

bool ggml_cuda_prefill_wait_up(ggml_cuda_prefill * p, int bank) {
    return cudaSetDevice(p->device) == cudaSuccess &&
           (!p->timing_active || (p->waited < p->staged && cudaEventRecord(p->timing[p->waited][2], p->compute) == cudaSuccess)) &&
           cudaStreamWaitEvent(p->compute, p->ready_up[bank], 0) == cudaSuccess;
}

bool ggml_cuda_prefill_ready(ggml_cuda_prefill * p, int bank) {
    return ggml_cuda_prefill_flush_batch(p) &&
           cudaEventRecord(p->ready[bank], p->transfer) == cudaSuccess &&
           (!p->timing_active || cudaEventRecord(p->timing[p->staged++][1], p->transfer) == cudaSuccess);
}

bool ggml_cuda_prefill_wait(ggml_cuda_prefill * p, int bank) {
    return cudaSetDevice(p->device) == cudaSuccess &&
           cudaStreamWaitEvent(p->compute, p->ready[bank], 0) == cudaSuccess &&
           (!p->timing_active || cudaEventRecord(p->timing[p->waited++][3], p->compute) == cudaSuccess);
}

bool ggml_cuda_prefill_release(ggml_cuda_prefill * p, int bank) {
    return cudaSetDevice(p->device) == cudaSuccess &&
           cudaEventRecord(p->free_bank[bank], p->compute) == cudaSuccess;
}

bool ggml_cuda_prefill_read_ids(ggml_cuda_prefill * p, const void * src,
        size_t row_bytes, size_t src_pitch, size_t n_rows, int32_t * dst) {
    const size_t total = row_bytes * n_rows;
    if (!p || !src || !dst || total == 0 || cudaSetDevice(p->device) != cudaSuccess) {
        return false;
    }
    if (total > p->ids_cap) {
        if (p->ids_host) {
            CUDA_CHECK(cudaFreeHost(p->ids_host));
            p->ids_host = nullptr;
            p->ids_cap = 0;
        }
        if (cudaMallocHost(&p->ids_host, total) != cudaSuccess) {
            return false;
        }
        p->ids_cap = total;
    }
    const cudaError_t err = src_pitch == row_bytes
        ? cudaMemcpyAsync(p->ids_host, src, total, cudaMemcpyDeviceToHost, p->compute)
        : cudaMemcpy2DAsync(p->ids_host, row_bytes, src, src_pitch, row_bytes, n_rows, cudaMemcpyDeviceToHost, p->compute);
    if (err != cudaSuccess ||
            cudaEventRecord(p->ids_ev, p->compute) != cudaSuccess ||
            cudaEventSynchronize(p->ids_ev) != cudaSuccess) {
        return false;
    }
    memcpy(dst, p->ids_host, total);
    return true;
}

// Queue the D2H of one route's ids behind its router and return without
// blocking. Called only by the scheduler thread, after the previous reader of
// this slot was joined, so the pinned buffer can be grown here.
bool ggml_cuda_prefill_ids_async(ggml_cuda_prefill * p, int slot, const void * src,
        size_t row_bytes, size_t src_pitch, size_t n_rows) {
    if (!p || !src || slot < 0 || slot > 1 || !p->ids_evs[slot] ||
            row_bytes == 0 || n_rows == 0 || src_pitch < row_bytes ||
            row_bytes > size_t(-1) / n_rows ||
            cudaSetDevice(p->device) != cudaSuccess) {
        return false;
    }
    const size_t total = row_bytes * n_rows;
    p->ids_len[slot] = 0;
    if (total > p->ids_caps[slot]) {
        if (p->ids_hosts[slot]) {
            CUDA_CHECK(cudaFreeHost(p->ids_hosts[slot]));
            p->ids_hosts[slot] = nullptr;
            p->ids_caps[slot] = 0;
        }
        if (cudaMallocHost(&p->ids_hosts[slot], total) != cudaSuccess) {
            return false;
        }
        p->ids_caps[slot] = total;
    }
    const cudaError_t err = src_pitch == row_bytes
        ? cudaMemcpyAsync(p->ids_hosts[slot], src, total, cudaMemcpyDeviceToHost, p->compute)
        : cudaMemcpy2DAsync(p->ids_hosts[slot], row_bytes, src, src_pitch, row_bytes, n_rows, cudaMemcpyDeviceToHost, p->compute);
    if (err != cudaSuccess || cudaEventRecord(p->ids_evs[slot], p->compute) != cudaSuccess) {
        return false;
    }
    p->ids_len[slot] = total;
    (void) cudaStreamQuery(p->compute);
    return true;
}

// Block only the calling (producer) thread until the slot's ids have landed.
bool ggml_cuda_prefill_ids_wait(ggml_cuda_prefill * p, int slot, int32_t * dst, size_t total) {
    if (!p || !dst || slot < 0 || slot > 1 || !p->ids_hosts[slot] || !p->ids_evs[slot] ||
            total == 0 || total != p->ids_len[slot] ||
            cudaSetDevice(p->device) != cudaSuccess ||
            cudaEventSynchronize(p->ids_evs[slot]) != cudaSuccess) {
        return false;
    }
    memcpy(dst, p->ids_hosts[slot], total);
    p->ids_len[slot] = 0;
    return true;
}

bool ggml_cuda_prefill_drain(ggml_cuda_prefill * p, int last_bank, bool full) {
    if (!p || cudaSetDevice(p->device) != cudaSuccess) {
        return false;
    }
    const bool flushed = ggml_cuda_prefill_flush_batch(p);
    if (flushed && !full && last_bank >= 0 && last_bank < 2) {
        return cudaEventSynchronize(p->free_bank[last_bank]) == cudaSuccess;
    }
    // Even a failed flush or transfer must not skip the compute drain.
    const bool copied = !p->transfer || cudaStreamSynchronize(p->transfer) == cudaSuccess;
    const bool computed = cudaStreamSynchronize(p->compute) == cudaSuccess;
    if (p->timing_active && flushed && copied && computed && p->staged == 28 && p->waited == 28) {
        // All intervals are disjoint within a stream. Anchor both streams
        // to one event and subtract every cross-stream intersection once.
        float ms[28][4] = {};
        float transfer = 0, wait = 0, overlap = 0;
        for (int i = 0; i < 28; ++i) {
            for (int j = 0; j < 4; ++j) {
                if (cudaEventElapsedTime(&ms[i][j], p->origin, p->timing[i][j]) != cudaSuccess) { return false; }
            }
            transfer += ms[i][1]-ms[i][0];
            wait += ms[i][3]-ms[i][2];
        }
        for (auto & copy : ms) {
            for (auto & blocked : ms) {
                overlap += std::max(0.0f, std::min(copy[1], blocked[3])-std::max(copy[0], blocked[2]));
            }
        }
        GGML_LOG_INFO("single_sweep transfer_ms=%.3f wait_ms=%.3f union_ms=%.3f\n",
                transfer, wait, transfer+wait-overlap);
    }
    return flushed && copied && computed;
}

// U3 SP-MoE speculative expert staging outside LRU (8 up/down pairs, dedicated low-priority copy stream).
struct ggml_cuda_spmoe_stage {
    int                   device      = 0;
    cudaStream_t          compute     = nullptr;
    cudaStream_t          copy_stream = nullptr;
    size_t                up_bytes    = 0;
    size_t                down_bytes  = 0;
    char                * buf_up[CHONK_SPMOE_MAX_SLOTS]   = {};
    char                * buf_down[CHONK_SPMOE_MAX_SLOTS] = {};
    cudaEvent_t           ev_done[CHONK_SPMOE_MAX_SLOTS]  = {};
    chonk_spmoe_dev_table * d_table   = nullptr;
    chonk_spmoe_dev_table * h_table   = nullptr;
};

void ggml_cuda_spmoe_stage_free(ggml_cuda_spmoe_stage * s) {
    if (!s) {
        return;
    }
    if (cudaSetDevice(s->device) == cudaSuccess) {
        if (s->copy_stream) {
            (void) cudaStreamSynchronize(s->copy_stream);
            (void) cudaStreamDestroy(s->copy_stream);
        }
        if (s->compute) {
            (void) cudaStreamSynchronize(s->compute);
        }
        for (int i = 0; i < CHONK_SPMOE_MAX_SLOTS; ++i) {
            if (s->ev_done[i])  { (void) cudaEventDestroy(s->ev_done[i]); }
            if (s->buf_up[i])   { (void) cudaFree(s->buf_up[i]); }
            if (s->buf_down[i]) { (void) cudaFree(s->buf_down[i]); }
        }
        if (s->d_table) { (void) cudaFree(s->d_table); }
        if (s->h_table) { (void) cudaFreeHost(s->h_table); }
    }
    delete s;
}

ggml_cuda_spmoe_stage * ggml_cuda_spmoe_stage_new(ggml_backend_t backend, size_t up_bytes, size_t down_bytes) {
    if (!backend || up_bytes == 0 || down_bytes == 0) {
        return nullptr;
    }
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    if (cudaSetDevice(ctx.device) != cudaSuccess) {
        return nullptr;
    }
    auto * s = new ggml_cuda_spmoe_stage{};
    s->device     = ctx.device;
    s->compute    = ctx.stream();
    s->up_bytes   = up_bytes;
    s->down_bytes = down_bytes;

    int low_prio = 0, high_prio = 0;
    bool ok = cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio) == cudaSuccess &&
              cudaStreamCreateWithPriority(&s->copy_stream, cudaStreamNonBlocking, low_prio) == cudaSuccess &&
              cudaMalloc(&s->d_table, sizeof(chonk_spmoe_dev_table)) == cudaSuccess &&
              cudaMallocHost(&s->h_table, sizeof(chonk_spmoe_dev_table)) == cudaSuccess;
    if (ok) {
        std::memset(s->h_table, 0, sizeof(chonk_spmoe_dev_table));
        ok = cudaMemsetAsync(s->d_table, 0, sizeof(chonk_spmoe_dev_table), s->compute) == cudaSuccess;
    }
    for (int i = 0; ok && i < CHONK_SPMOE_MAX_SLOTS; ++i) {
        ok = cudaMalloc(&s->buf_up[i], up_bytes) == cudaSuccess &&
             cudaMalloc(&s->buf_down[i], down_bytes) == cudaSuccess &&
             cudaEventCreateWithFlags(&s->ev_done[i], cudaEventDisableTiming) == cudaSuccess;
    }
    if (!ok) {
        (void) cudaGetLastError();
        ggml_cuda_spmoe_stage_free(s);
        return nullptr;
    }
    return s;
}

bool ggml_cuda_spmoe_stage_copy_pair(ggml_cuda_spmoe_stage * s, int slot,
        const void * up_host, const void * down_host) {
    if (!s || slot < 0 || slot >= CHONK_SPMOE_MAX_SLOTS || !up_host || !down_host ||
            cudaSetDevice(s->device) != cudaSuccess) {
        return false;
    }
    const bool ok =
        cudaMemcpyAsync(s->buf_up[slot],   up_host,   s->up_bytes,   cudaMemcpyHostToDevice, s->copy_stream) == cudaSuccess &&
        cudaMemcpyAsync(s->buf_down[slot], down_host, s->down_bytes, cudaMemcpyHostToDevice, s->copy_stream) == cudaSuccess &&
        cudaEventRecord(s->ev_done[slot], s->copy_stream) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
    }
    return ok;
}

bool ggml_cuda_spmoe_stage_query_slot(ggml_cuda_spmoe_stage * s, int slot, bool * completed_out) {
    if (!s || !completed_out || slot < 0 || slot >= CHONK_SPMOE_MAX_SLOTS ||
            cudaSetDevice(s->device) != cudaSuccess) {
        return false;
    }
    const cudaError_t err = cudaEventQuery(s->ev_done[slot]);
    if (err == cudaSuccess) {
        *completed_out = true;
        return true;
    }
    if (err == cudaErrorNotReady) {
        *completed_out = false;
        return true;
    }
    (void) cudaGetLastError();
    *completed_out = false;
    return false;
}

bool ggml_cuda_spmoe_stage_publish(ggml_cuda_spmoe_stage * s, const chonk_spmoe_dev_table * host_table,
        int n_ready_slots, const int * ready_slots) {
    if (!s || !host_table || cudaSetDevice(s->device) != cudaSuccess) {
        return false;
    }
    // Strict stream-event ordering: compute stream (and any side fill stream forked from it)
    // waits on every published slot's completion event before the staged pointers can be read.
    for (int i = 0; i < n_ready_slots; ++i) {
        const int slot = ready_slots ? ready_slots[i] : -1;
        if (slot < 0 || slot >= CHONK_SPMOE_MAX_SLOTS) {
            return false;
        }
        if (cudaStreamWaitEvent(s->compute, s->ev_done[slot], 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    std::memcpy(s->h_table, host_table, sizeof(chonk_spmoe_dev_table));
    if (cudaMemcpyAsync(s->d_table, s->h_table, sizeof(chonk_spmoe_dev_table),
            cudaMemcpyHostToDevice, s->compute) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

const void * ggml_cuda_spmoe_stage_dev_table(const ggml_cuda_spmoe_stage * s) {
    return s ? static_cast<const void *>(s->d_table) : nullptr;
}

const char * ggml_cuda_spmoe_stage_slot_ptr(const ggml_cuda_spmoe_stage * s, int slot, int bank) {
    if (!s || slot < 0 || slot >= CHONK_SPMOE_MAX_SLOTS) {
        return nullptr;
    }
    return bank == 0 ? s->buf_up[slot] : (bank == 1 ? s->buf_down[slot] : nullptr);
}
#endif

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// the MoE expert cache: the experts of a group of layers share its slots, with one LRU list per frequency class
// its state is in tensors that the ops update in place:
//   map      I32 [n_expert, n_layer]: slot of each expert, -1 if not cached
//   lru      I32 [4*n_slots + 2*n_class + 4 + 2*n_log]: key (layer*n_expert + expert, -1 if empty), prev, next and class of each slot,
//            head and tail of each class list, the slots in use, then the log of the last assign:
//            hits, misses, tokens, then (expert, slot) of each hit and of each miss
//   crf      F32 [n_expert, n_layer]: decayed number of uses of each expert
//   last_use I64 [n_expert, n_layer]: clock of the layer at the last use of each expert, -1 if not used
//   clock    I64 [n_layer + 2]: tokens seen by each layer, then the hits and the misses of all layers
//            optional three more I64: CPU misses, early copies, warm hits at early lookup
//   decay    F32 [n_decay + n_class]: decay of the CRF after d tokens, then the least CRF of each class
//   carry    I32 [n_layer]: fraction of a miss that each layer carries to its next assign with a share, in 1/65536
// the kernels read host memory at its host address and use warps of 32 lanes
// tests/test-moe-cache-ops.cpp has a reference of the ops on the host
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-chonk-cold-tail.h"
#include "ggml-chonk-hetero.h"
#define GGML_CUDA_INTERNAL_CACHE_OPS
#include "chonk/chonk-moe-cuda.cuh"

namespace chonk_iq {
template __global__ void expand<block_iq3_xxs>(const block_iq3_xxs *, float *, int);
template __global__ void expand<block_iq2_s>(const block_iq2_s *, float *, int);
}

bool chonk_iq_mmvq(const ggml_tensor * c, const ggml_tensor * x, const ggml_tensor * ids,
                   const void * q, ggml_tensor * dst, int pitch, cudaStream_t stream) {
    static const bool opt = [] {
        const char * s = getenv("LLAMA_CHONK_IQ_MMVQ");
        return s && strcmp(s, "1")==0;
    }();
    if (!opt || dst->type!=GGML_TYPE_F32 || ids->type!=GGML_TYPE_I32 ||
        !ggml_is_contiguous(c) || !ggml_is_contiguous(ids) || !ggml_is_contiguous(dst) ||
        c->ne[3]!=1 || x->ne[3]!=1 || dst->ne[3]!=1 || !ggml_is_matrix(ids) ||
        ids->ne[0]>65535 || ids->ne[1]>8 || c->ne[0]%256 || c->ne[0]>INT32_MAX/2 ||
        c->ne[1]>INT32_MAX/2 || c->ne[2]>INT32_MAX || x->ne[1]>ids->ne[0] ||
        dst->ne[0]!=c->ne[1] || dst->ne[1]!=ids->ne[0] || dst->ne[2]!=ids->ne[1]) return false;
    auto fn = c->type==GGML_TYPE_IQ3_XXS ? chonk_iq::launch<block_iq3_xxs> : chonk_iq::launch<block_iq2_s>;
    fn(c,x,ids,nullptr,nullptr,q,dst,pitch,stream);
    return true;
}

#define CUDA_CACHE_BLOCK_SIZE 256
#define CUDA_CACHE_FILL_BLOCKS 2
#define CUDA_CACHE_FILL_STREAMS 3 // side streams of the copies, the one after them is for the book ops, the last one for the host calls
#define CUDA_CACHE_MAX_SMEM (32*1024)
#define CUDA_CACHE_SHARE_MAX_TOKENS 64 // tokens of an assign with a share or Fiddler cold-miss routing
#define CUDA_CACHE_SCAN_BATCH_BIT (1u << 7) // packed in cache_assign/cache_book op_params[+5] bit 7
#define CUDA_CACHE_COLD_MODE_BIT (1u << 30) // packed in cache_assign op_params[+5] bit 30
#define CUDA_CACHE_FILL_LIST_CHUNK 128
#define CUDA_CACHE_DMA_MAX_ENTRIES 256
#define CUDA_CACHE_DMA_SLOTS 128
#define CUDA_CACHE_DMA_RING_CAP 256
#define CUDA_CACHE_DMA_MAX_DESCS 1024

static_assert(CUDA_CACHE_FILL_STREAMS + 2 == sizeof(ggml_cuda_internal_async::streams)/sizeof(cudaStream_t), "wrong number of side streams");

static inline bool cache_fill_env_bool(const char * name, const bool def) {
    const char * env = std::getenv(name);
    if (env == nullptr || *env == '\0') {
        return def;
    }
    return strcmp(env, "0") != 0;
}

static bool cache_fill_opt_enabled() {
    static const bool enabled = cache_fill_env_bool("LLAMA_CHONK_FILL_OPT", false);
    return enabled;
}

static bool cache_fill_store_cs_enabled() {
    static const bool enabled = cache_fill_env_bool("LLAMA_CHONK_FILL_STORE_CS", false);
    return enabled;
}

static bool cache_fill_prio_enabled() {
    static const bool enabled = cache_fill_env_bool("LLAMA_CHONK_FILL_PRIO", false);
    return enabled;
}

static bool cache_fill_dma_enabled() {
    static const bool enabled = cache_fill_env_bool("LLAMA_CHONK_FILL_DMA", false);
    return enabled;
}

static inline void cache_dma_flag_store_release(int32_t * flag_host, const int32_t val) {
#if defined(_MSC_VER)
    _WriteBarrier();
    *(volatile int32_t *) flag_host = val;
#if defined(_M_X64) || defined(_M_IX86)
    __faststorefence();
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
#else
    __atomic_store_n(flag_host, val, __ATOMIC_RELEASE);
#endif
}

struct ggml_cuda_internal_async::dma_state {
    struct dma_desc {
        dma_state  * owner    = nullptr;
        const char * host     = nullptr;
        char       * dst      = nullptr;
        int          n        = 0;
        int64_t      row_size = 0;
        int          slot_idx = 0;
    };

    int          device      = -1;
    bool         initialized = false;
    bool         init_failed = false;
    cudaStream_t arm_stream  = nullptr; // serialized producer stream: cache_dma_arm -> dma_wake_cb
    cudaStream_t dma_stream  = nullptr; // dedicated Copy-Engine H2D stream (up_exps before down_exps)
    cudaEvent_t  ev_arm      = nullptr;
    cudaEvent_t  ev_dma_done = nullptr;

    int32_t * fills_host     = nullptr; // [DMA_SLOTS][2 * DMA_MAX_ENTRIES] pinned mapped
    int32_t * fills_host_dev = nullptr;
    int32_t * flags_host     = nullptr; // [DMA_SLOTS][16] cache-line padded pinned mapped
    int32_t * flags_dev      = nullptr;

    // Single-producer (serialized arm_stream callback) / single-consumer (worker) ring.
    dma_desc *            ring[CUDA_CACHE_DMA_RING_CAP] = {};
    std::atomic<uint64_t> q_head{0};
    std::atomic<uint64_t> q_tail{0};
    std::atomic<bool>     stop{false};
    std::atomic<bool>     failed{false};
    std::atomic<int32_t>  error_code{0};
    std::thread           worker;

    // Immutable descriptors kept alive for captured CUDA graph replays (mirrors host_request lifetime).
    std::vector<std::unique_ptr<dma_desc>> descs;
    int cur_slot = 0;

    static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
        __asm__ __volatile__("yield" ::: "memory");
#elif defined(_M_ARM64)
        __yield();
#endif
    }

    bool ensure_init(const int dev) {
        if (initialized) {
            return true;
        }
        if (init_failed) {
            return false;
        }
        int can_map = 0;
        if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev) != cudaSuccess || !can_map) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("ggml_cuda: LLAMA_CHONK_FILL_DMA=1 disabled (device cannot map host memory)\n");
            init_failed = true;
            return false;
        }
        device = dev;
        int least = 0, greatest = 0;
        const bool use_prio = cache_fill_prio_enabled() &&
            cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess;
        if (!use_prio) {
            (void) cudaGetLastError();
        }
        const size_t fills_bytes = (size_t) CUDA_CACHE_DMA_SLOTS * 2 * CUDA_CACHE_DMA_MAX_ENTRIES * sizeof(int32_t);
        const size_t flags_bytes = (size_t) CUDA_CACHE_DMA_SLOTS * 16 * sizeof(int32_t);
        cudaError_t err = cudaHostAlloc((void **) &fills_host, fills_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        if (err == cudaSuccess) {
            err = cudaHostAlloc((void **) &flags_host, flags_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        }
        if (err == cudaSuccess) {
            memset(flags_host, 0, flags_bytes);
            err = cudaHostGetDevicePointer((void **) &fills_host_dev, fills_host, 0);
        }
        if (err == cudaSuccess) {
            err = cudaHostGetDevicePointer((void **) &flags_dev, flags_host, 0);
        }
        if (err == cudaSuccess) {
            err = use_prio
                ? cudaStreamCreateWithPriority(&arm_stream, cudaStreamNonBlocking, greatest)
                : cudaStreamCreateWithFlags(&arm_stream, cudaStreamNonBlocking);
        }
        if (err == cudaSuccess) {
            err = use_prio
                ? cudaStreamCreateWithPriority(&dma_stream, cudaStreamNonBlocking, greatest)
                : cudaStreamCreateWithFlags(&dma_stream, cudaStreamNonBlocking);
        }
        if (err == cudaSuccess) {
            err = cudaEventCreateWithFlags(&ev_arm, cudaEventDisableTiming);
        }
        if (err == cudaSuccess) {
            err = cudaEventCreateWithFlags(&ev_dma_done, cudaEventDisableTiming);
        }
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("ggml_cuda: LLAMA_CHONK_FILL_DMA=1 init failed (%s), falling back to cache_fill kernel\n",
                          cudaGetErrorString(err));
            cleanup_handles();
            init_failed = true;
            return false;
        }
        stop.store(false, std::memory_order_relaxed);
        worker = std::thread([this] { worker_loop(); });
        initialized = true;
        GGML_LOG_INFO("ggml_cuda: LLAMA_CHONK_FILL_DMA=1 enabled (Copy-Engine H2D, %d slots, max %d entries/fill)\n",
                      CUDA_CACHE_DMA_SLOTS, CUDA_CACHE_DMA_MAX_ENTRIES);
        return true;
    }

    dma_desc * get_or_create_desc(const char * host, char * dst, const int n, const int64_t row_size, const int slot_idx) {
        for (const auto & up : descs) {
            if (up->slot_idx == slot_idx && up->host == host && up->dst == dst && up->n == n && up->row_size == row_size) {
                return up.get();
            }
        }
        if (descs.size() >= CUDA_CACHE_DMA_MAX_DESCS) {
            return nullptr;
        }
        auto d = std::make_unique<dma_desc>();
        d->owner    = this;
        d->host     = host;
        d->dst      = dst;
        d->n        = n;
        d->row_size = row_size;
        d->slot_idx = slot_idx;
        dma_desc * raw = d.get();
        descs.push_back(std::move(d));
        return raw;
    }

    void worker_loop() {
        const cudaError_t dev_err = cudaSetDevice(device);
        if (dev_err != cudaSuccess) {
            (void) cudaGetLastError();
            int32_t expected = 0;
            error_code.compare_exchange_strong(expected, (int32_t) dev_err, std::memory_order_relaxed);
            failed.store(true, std::memory_order_release);
            GGML_LOG_ERROR("ggml_cuda: LLAMA_CHONK_FILL_DMA cudaSetDevice failed (%s)\n", cudaGetErrorString(dev_err));
        }
        uint64_t idle_spins = 0;
        for (;;) {
            const uint64_t head = q_head.load(std::memory_order_relaxed);
            const uint64_t tail = q_tail.load(std::memory_order_acquire);
            if (head == tail) {
                if (stop.load(std::memory_order_acquire)) {
                    return;
                }
                if (++idle_spins < 200000) {
                    cpu_relax();
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                continue;
            }
            idle_spins = 0;
            dma_desc * d = ring[head & (CUDA_CACHE_DMA_RING_CAP - 1)];
            q_head.store(head + 1, std::memory_order_release);

            cudaError_t err = cudaSuccess;
            if (failed.load(std::memory_order_acquire)) {
                const int32_t prev_err = error_code.load(std::memory_order_relaxed);
                err = prev_err != 0 ? (cudaError_t) prev_err : cudaErrorUnknown;
            } else {
                const int32_t * list = fills_host + (size_t) d->slot_idx * 2 * CUDA_CACHE_DMA_MAX_ENTRIES;
                const int n = d->n;
                const int64_t row_size = d->row_size;
                bool any_copy = false;
                for (int k = 0; k < n && err == cudaSuccess; ) {
                    const int32_t src_row = list[n + k];
                    if (src_row < 0) {
                        ++k;
                        continue;
                    }
                    const int32_t dst_row = list[k];
                    int run = 1;
                    while (k + run < n &&
                           list[n + k + run] == src_row + run &&
                           list[k + run]     == dst_row + run) {
                        ++run;
                    }
                    const char * src = d->host + (int64_t) src_row * row_size;
                    char       * dst = d->dst  + (int64_t) dst_row * row_size;
                    err = cudaMemcpyAsync(dst, src, (size_t) run * (size_t) row_size, cudaMemcpyHostToDevice, dma_stream);
                    any_copy = true;
                    k += run;
                }
                if (err == cudaSuccess && any_copy) {
                    err = cudaEventRecord(ev_dma_done, dma_stream);
                    if (err == cudaSuccess) {
                        err = cudaEventSynchronize(ev_dma_done);
                    }
                }
            }
            if (err != cudaSuccess) {
                (void) cudaGetLastError();
                int32_t expected = 0;
                error_code.compare_exchange_strong(expected, (int32_t) err, std::memory_order_relaxed);
                if (!failed.exchange(true, std::memory_order_release)) {
                    GGML_LOG_ERROR("ggml_cuda: LLAMA_CHONK_FILL_DMA copy failed (%s)\n", cudaGetErrorString(err));
                }
                // Fail closed: never publish success (1) after any CUDA error; publish -1 so cache_dma_wait traps.
                cache_dma_flag_store_release(flags_host + (size_t) d->slot_idx * 16, -1);
                continue;
            }
            // Release flag only as the very last access to this slot so the next graph launch cannot race.
            cache_dma_flag_store_release(flags_host + (size_t) d->slot_idx * 16, 1);
        }
    }

    void cleanup_handles() {
        if (ev_dma_done) { (void) cudaEventDestroy(ev_dma_done); ev_dma_done = nullptr; }
        if (ev_arm)      { (void) cudaEventDestroy(ev_arm);      ev_arm      = nullptr; }
        if (dma_stream)  { (void) cudaStreamDestroy(dma_stream); dma_stream  = nullptr; }
        if (arm_stream)  { (void) cudaStreamDestroy(arm_stream); arm_stream  = nullptr; }
        if (flags_host)  { (void) cudaFreeHost(flags_host);      flags_host  = nullptr; flags_dev = nullptr; }
        if (fills_host)  { (void) cudaFreeHost(fills_host);      fills_host  = nullptr; fills_host_dev = nullptr; }
    }

    ~dma_state() {
        if (!initialized) {
            return;
        }
        (void) cudaSetDevice(device);
        // Drain arm_stream first so every pending dma_wake_cb has published into the ring.
        if (arm_stream) {
            (void) cudaStreamSynchronize(arm_stream);
        }
        stop.store(true, std::memory_order_release);
        if (worker.joinable()) {
            worker.join();
        }
        if (dma_stream) {
            (void) cudaStreamSynchronize(dma_stream);
        }
        cleanup_handles();
    }
};

struct cache_state {
    int32_t     * map;      // [n_expert, n_layer], NULL for book
    int32_t     * key_of;   // [n_slots]
    int32_t     * prev;     // [n_slots]
    int32_t     * next;     // [n_slots]
    int32_t     * list_of;  // [n_slots]
    int32_t     * head;     // [n_class]
    int32_t     * tail;     // [n_class]
    int32_t     * n_filled;
    int32_t     * log;      // hits, misses, tokens, then (expert, slot) of each
    float       * crf;      // [n_expert, n_layer]
    int64_t     * last_use; // [n_expert, n_layer]
    int64_t     * clock;    // [n_layer + 2]
    const float * decay;    // [n_decay + n_class]
    int32_t       n_expert;
    int32_t       n_layer;
    int32_t       n_slots;
    int32_t       n_class;
    int32_t       n_decay;
    int32_t       n_log;
    int32_t     * n_no_slot; // misses that found no slot to replace, NULL if the lru tensor does not count them
};

// op: params layer, n_slots, n_class; map is NULL for book
static cache_state cache_state_init(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    cache_state st;
    st.n_expert = crf->ne[0];
    st.n_layer  = crf->ne[1];
    st.n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    st.n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    st.n_decay  = decay->ne[0] - st.n_class;
    const int64_t n_fixed = 4*(int64_t) st.n_slots + 2*st.n_class + 4;
    st.n_log    = (ggml_nelements(lru) - n_fixed)/2;
    st.map      = map ? (int32_t *) map->data : nullptr;
    st.key_of   = (int32_t *) lru->data;
    st.prev     = st.key_of   + st.n_slots;
    st.next     = st.prev     + st.n_slots;
    st.list_of  = st.next     + st.n_slots;
    st.head     = st.list_of  + st.n_slots;
    st.tail     = st.head     + st.n_class;
    st.n_filled = st.tail     + st.n_class;
    st.log      = st.n_filled + 1;
    const int64_t i_no_slot = ggml_moe_cache_no_slot_index(ggml_nelements(lru), n_fixed);
    st.n_no_slot = i_no_slot >= 0 ? (int32_t *) lru->data + i_no_slot : nullptr;
    st.crf      = (float *)   crf->data;
    st.last_use = (int64_t *) last_use->data;
    st.clock    = (int64_t *) clock->data;
    st.decay    = (const float *) decay->data;
    return st;
}

static bool cache_state_supported(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
        if (t == nullptr || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
        ggml_are_same_shape(crf, last_use) && ggml_nelements(crf) <= INT32_MAX &&
        (clock->ne[0] == crf->ne[1] + 2 || clock->ne[0] == crf->ne[1] + 5 || clock->ne[0] == crf->ne[1] + 5 + crf->ne[1]*8 ||
         clock->ne[0] == crf->ne[1] + 7 || clock->ne[0] == crf->ne[1] + 7 + crf->ne[1]*8) &&
        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= WARP_SIZE && decay->ne[0] >= n_class &&
        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
}

static __device__ void cache_move(const cache_state & st, const int32_t s, const int c) {
    const int from = st.list_of[s] & 0x7;
    if (from == c && s == st.tail[from]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = st.tail[c];
    st.next[s] = -1;
    if (st.tail[c] >= 0) {
        st.next[st.tail[c]] = s;
    } else {
        st.head[c] = s;
    }
    st.tail[c]    = s;
    st.list_of[s] = (st.list_of[s] & ~0x7) | (c & 0x7);
}

static __device__ void cache_move_cold_head(const cache_state & st, const int32_t s) {
    const int32_t h0 = st.head[0];
    if ((h0 >= 0 && st.key_of[h0] < 0) || (h0 == s && st.next[s] >= 0 && st.key_of[st.next[s]] < 0)) {
        cache_move(st, s, 0);
        return;
    }
    const int from = st.list_of[s] & 0x7;
    if (from == 0 && s == st.head[0]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = -1;
    st.next[s] = st.head[0];
    if (st.head[0] >= 0) {
        st.prev[st.head[0]] = s;
    } else {
        st.tail[0] = s;
    }
    st.head[0]    = s;
    st.list_of[s] = st.list_of[s] & ~0x7;
}

static __device__ void cache_queue_move(const cache_state & st, const int32_t s, const int c) {
    const int from = st.list_of[s] & 0x7;
    if (st.key_of[s] >= 0 && from != c) {
        st.head[3 + from]--;
        st.head[3 + c]++;
    }
    cache_move(st, s, c);
}

static __device__ void cache_use_mult(const cache_state & st, const int il, const int32_t key, const float inc) {
    const int64_t d = st.clock[il] - st.last_use[key];
    st.crf[key]      = fmaf(st.crf[key], d >= 0 && d < st.n_decay ? st.decay[d] : 0.0f, inc);
    st.last_use[key] = st.clock[il];
}

static __device__ float cache_eff_crf(const cache_state & st, const int32_t key) {
    const int kil   = key / st.n_expert;
    const int64_t d = st.clock[kil] - st.last_use[key];
    return st.crf[key] * (d >= 0 && d < st.n_decay ? st.decay[d] : 0.0f);
}

static __device__ int32_t cache_find_unpinned(const cache_state & st, const int list, const int il, const int32_t * s_slot) {
    for (int32_t s = st.head[list]; s >= 0; s = st.next[s]) {
        const int32_t key = st.key_of[s];
        if (key < 0 || key / st.n_expert != il || s_slot[key % st.n_expert] == -2) {
            return s;
        }
    }
    return -1;
}

// W-TinyLFU (policy=2): list 0 = Window (2%), list 1 = Probation (18%), list 2 = Protected (80%).
// Filled counts live in head[3..5]. Exact decayed CRF admission duel decides Window -> Probation vs evict.
static __device__ int32_t cache_victim_wtinylfu(const cache_state & st, const int il, const int32_t * s_slot) {
    if (st.head[0] >= 0 && st.key_of[st.head[0]] < 0) {
        return st.head[0];
    }
    const int32_t dyn_slots = max(1, st.n_slots - max(0, st.head[7]));
    const int32_t w_cap     = max(1, (dyn_slots * 2 + 50) / 100);
    const int32_t ws        = cache_find_unpinned(st, 0, il, s_slot);
    const int32_t ps    = cache_find_unpinned(st, 1, il, s_slot);
    if (st.head[3] >= w_cap) {
        if (ws >= 0 && ps >= 0) {
            if (cache_eff_crf(st, st.key_of[ws]) >= cache_eff_crf(st, st.key_of[ps])) {
                cache_queue_move(st, ws, 1);
                return ps;
            }
            return ws;
        }
        if (ps >= 0) { return ps; }
        if (ws >= 0) { return ws; }
    } else {
        if (ps >= 0) { return ps; }
        if (ws >= 0) { return ws; }
    }
    return cache_find_unpinned(st, 2, il, s_slot);
}

// S3-FIFO (policy=3): list 0 = Small (10%), list 1 = Main (90%), 2-bit freq in list_of[s] bits [4..5].
// Filled counts live in head[3..4]; O(1) FIFO ghost timestamp lives in unused last_use[key] with clock head[6].
static __device__ int32_t cache_victim_s3fifo(const cache_state & st, const int il, const int32_t * s_slot) {
    if (st.head[0] >= 0 && st.key_of[st.head[0]] < 0) {
        return st.head[0];
    }
    const int32_t dyn_slots = max(1, st.n_slots - max(0, st.head[7]));
    const int32_t s_cap     = max(1, (dyn_slots * 10 + 50) / 100);
    const int32_t max_steps = 4 * dyn_slots + 8;
    for (int step = 0; step < max_steps; ++step) {
        const bool try_small = st.head[3] > s_cap;
        const int  q         = try_small ? 0 : 1;
        int32_t    s         = cache_find_unpinned(st, q, il, s_slot);
        if (s < 0) {
            s = cache_find_unpinned(st, q ^ 1, il, s_slot);
            if (s < 0) {
                return -1;
            }
        }
        const int sq   = st.list_of[s] & 0x7;
        const int freq = (st.list_of[s] >> 4) & 3;
        if (sq == 0) {
            if (freq > 0) {
                st.list_of[s] = sq; // reset freq on promotion to Main
                cache_queue_move(st, s, 1);
                continue;
            }
            const int32_t gseq = st.head[6] >= (1 << 30) ? 1 : (st.head[6] + 1);
            st.head[6] = gseq;
            if (gseq == 1) {
                for (int32_t k = 0; k < st.n_layer * st.n_expert; ++k) {
                    st.last_use[k] = 0;
                }
            }
            st.last_use[st.key_of[s]] = gseq;
            return s;
        }
        if (freq > 0) {
            st.list_of[s] = sq | ((freq - 1) << 4);
            cache_move(st, s, 1);
            continue;
        }
        return s;
    }
    const int32_t s = cache_find_unpinned(st, 0, il, s_slot);
    return s >= 0 ? s : cache_find_unpinned(st, 1, il, s_slot);
}

static __device__ int cache_class_of(const cache_state & st, const int32_t key) {
    const float crf = st.crf[key];
    int c = 0;
    for (int i = 1; i < st.n_class; ++i) {
        c += crf >= st.decay[st.n_decay + i];
    }
    return c;
}

// an empty slot, else the least recently used slot of each list not selected by this layer with the max age/2^class
// called by a warp, lane c searches list c
static __device__ int32_t cache_victim(const cache_state & st, const int il, const int32_t * s_slot, const int lane) {
    int32_t s     = -1;
    int64_t score = -1; // no candidate
    bool    empty = false;
    if (lane < st.n_class) {
        for (s = st.head[lane]; s >= 0; s = st.next[s]) {
            const int32_t key = st.key_of[s];
            if (key < 0 || key / st.n_expert != il || s_slot[key % st.n_expert] == -2) {
                break;
            }
        }
        if (s >= 0) {
            const int32_t key = st.key_of[s];
            empty = key < 0;
            if (!empty) {
                // age/2^class, times 2^(n_class - 1)
                score = (st.clock[key / st.n_expert] - st.last_use[key]) << (st.n_class - 1 - lane);
            }
        }
    }
    const unsigned int m = __ballot_sync(0xffffffff, empty);
    if (m != 0) {
        return __shfl_sync(0xffffffff, s, __ffs(m) - 1, WARP_SIZE);
    }
    // the max score, the lower class on ties
    int src = lane;
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const int64_t score_o = __shfl_xor_sync(0xffffffff, score, offset, WARP_SIZE);
        const int     src_o   = __shfl_xor_sync(0xffffffff, src,   offset, WARP_SIZE);
        if (score_o > score || (score_o == score && src_o < src)) {
            score = score_o;
            src   = src_o;
        }
    }
    s = __shfl_sync(0xffffffff, s, src, WARP_SIZE);
    return score < 0 ? -1 : s;
}

// one block, the list updates are serial
// op_params[+5]: bit 0 = early, bits [4..6] = evict_policy (0=class_lru, 1=class_lru_mult, 2=wtinylfu, 3=s3fifo),
//                bit 7 = scan_batch_lru (CHONK_SCAN_BATCH_LRU=1),
//                bits [8..15] = mult_cap (0/1 => +1 per batch),
//                bits [16..22] = cold_max_rows (W2 #3), bits [23..29] = cold_max_per_layer (W2 #3),
//                bit 30 = cold_mode (W2 #3: 0=stock cpu_share, 1=Fiddler cold-miss routing)
// cold_mode 2 is CHONK_HETERO_MOE=1, which has a carry of [2*n_layer]: the live CPU caps of the layers, which the host
// updates between graphs, then the counts of the misses with more than cold_max_rows rows
// op_params[+6]: float cold_max_crf, or minimum promotion CRF for a no-carry prefetch
// op_params[+7]: bits [0..23] = soft_tau_q (W2 #4 Q24 fixed-point in [0, 2^23]), bits [24..31] = soft_min_k (W2 #4)
// With p5 bit 3 set, p7 stores tau (ppm, bits 0..15), Hmax (percent, 16..23), Kmin (24..31).
// p5 bit 2 enables tracing. Bit 1 selects the cold miss budget.
template <bool CHONK_PROF, bool PRUNE, bool TRACE, bool TAIL>
static __global__ void cache_assign(
        const int32_t * ids_ptr, int32_t * dst_ptr, int32_t * carry, const cache_state st,
        const int il, const int n_ids, const int n_tokens, const uint32_t share_q, const int n_zero,
        const int stats_mode, const int evict_policy, const bool scan_batch_lru, const int mult_cap,
        const int cold_mode, const int cold_max_rows, const int cold_max_per_layer, const float cold_max_crf,
        const float * weights_ptr, const float soft_tau, const int soft_min_k, const float hmax, const bool budget) {
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    int32_t       * GGML_CUDA_RESTRICT dst = dst_ptr;
    const bool soft_active = (soft_tau > 0.0f && weights_ptr != nullptr);
    const bool promote = !carry && share_q > 0 && cold_max_crf > 0.f;
    const bool scan_mode = !promote && scan_batch_lru && n_tokens >= 32;

    ggml_cuda_pdl_lc();

    extern __shared__ int32_t smem[];
    int32_t * s_slot  = smem;                  // [n_expert] slot of each expert, -2 if not selected, -1 if a miss without a slot yet
    int32_t * s_first = s_slot  + st.n_expert; // [n_expert] 1 + index of the expert in s_uniq, 0 if not selected
    int32_t * s_uniq  = s_first + st.n_expert; // [n_ids] selected experts in the order of their first use
    int32_t * s_pos   = s_uniq  + n_ids;       // [n_ids] index in ids of the first use
    int32_t * s_miss  = s_pos   + n_ids;       // [n_ids] misses, as indices in s_uniq
    int32_t * s_ids   = s_miss  + n_ids;       // [n_ids]
    int32_t * s_mult  = s_ids   + n_ids;       // [n_ids] row multiplicity of each distinct expert in this batch
    int32_t * smem_cur = s_mult + n_ids;
    // AdapMoE Soft Top-K scratch (W2 #4, allocated only when soft_active)
    int32_t * s_req   = nullptr;               // [n_expert] 1 if at least one token requires this cold miss
    int32_t * s_keep  = nullptr;               // [n_ids] 1 if pair i is active, 0 if pruned cold tail miss
    float   * s_w     = nullptr;               // [n_ids] router weights
    if (soft_active) {
        s_req    = smem_cur;
        s_keep   = s_req  + st.n_expert;
        s_w      = (float *) (s_keep + n_ids);
        smem_cur = s_keep + 2 * n_ids;
    }
    // Fiddler cold-miss / cpu_share scratch (W2 #3, allocated only when carry != nullptr)
    int32_t  * s_rcnt       = nullptr;         // [n_ids] distinct token count per unique expert
    uint64_t * s_token_zero = nullptr;         // [n_tokens] 8-byte aligned zero-slot bitmasks
    if (carry != nullptr) {
        s_rcnt = smem_cur;
        int32_t * s_tz_i = s_rcnt + n_ids;
        s_token_zero = (uint64_t *) (s_tz_i + (((uintptr_t) s_tz_i & 4u) != 0 ? 1 : 0));
    }
    __shared__ int n_uniq;
    __shared__ int n_hit_s;
    __shared__ int n_miss;
    __shared__ int n_host; // the misses left to the host are the first ones of s_miss

    int32_t * map = st.map + (int64_t) il*st.n_expert;

    for (int e = threadIdx.x; e < st.n_expert; e += blockDim.x) {
        s_slot[e]  = -2;
        s_first[e] = 0;
        if (soft_active) {
            s_req[e] = 0;
        }
    }
    __syncthreads();

    // the kernel reads the ids and the state from here on
    ggml_cuda_pdl_sync();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        if constexpr (TAIL) {
            // Avoid concurrent slot writes for duplicate IDs. The unique-list owner loads map[e].
            s_ids[i] = ids[i] >= 0 && ids[i] < st.n_expert ? ids[i] : -1;
            s_w[i] = weights_ptr[i];
            dst[n_ids + i] = -1;
            continue;
        }
        if (promote) {
            const chonk_cold_promotions queue{ s_ids, map, st.crf + (int64_t) il*st.n_expert, cold_max_crf };
            queue.enqueue(i, ids[i]);
        } else {
            s_ids[i] = ids[i];
        }
        int32_t e = s_ids[i];
        if (e < 0 || e >= st.n_expert) {
            s_ids[i] = -1;
        } else {
            s_slot[e] = map[e];
        }
        dst[n_ids + i] = -1;
        if (soft_active) {
            s_keep[i] = 0;
            s_w[i]    = weights_ptr[i];
        }
    }
    __syncthreads();

    if constexpr (TAIL) {
        const int k = n_ids / n_tokens;
        for (int t = threadIdx.x; t < n_tokens; t += blockDim.x) {
            const int b = t*k;
            chonk_tail::select(k, s_ids + b, map, s_w + b, s_keep + b, soft_tau, soft_min_k);
        }
        __syncthreads();
    } else if constexpr (PRUNE) {
        const int k = n_ids / n_tokens;
        const int rank = threadIdx.x % 32;
        for (int t = threadIdx.x / 32; t < n_tokens; t += blockDim.x / 32) {
            const int i = t*k + rank;
            const float w = rank < k ? s_w[i] : 0.0f;
            const bool hot = rank < k && (s_ids[i] < 0 || map[s_ids[i]] >= 0);
            const bool keep = chonk_cold::retain(w, hot, k, soft_min_k, soft_tau, hmax, budget);
            if (rank < k) { s_keep[i] = int(keep); }
        }
        __syncthreads();
    }

    [[maybe_unused]] int eliminated = 0;
    if (threadIdx.x == 0) {
        if constexpr (TAIL) {
            eliminated = chonk_cold::rescue(n_ids, s_ids, s_keep, s_req);
        } else if constexpr (PRUNE) {
            const int saved = chonk_cold::rescue(n_ids, s_ids, s_keep, s_req);
            if constexpr (TRACE) {
                const int k = n_ids / n_tokens;
                int rows = 0;
                int drops = 0;
                float peak = 1.0f;
                for (int base = 0; base < n_ids; base += k) {
                    float mass = 0, kept = 0;
                    const int before = drops;
                    for (int j = base; j < base + k; ++j) {
                        mass += s_w[j];
                        if (s_keep[j]) { kept += s_w[j]; } else { ++drops; }
                    }
                    if (before != drops) {
                        ++rows;
                        peak = fmaxf(peak, mass / kept);
                    }
                }
                printf("chonk_cold il=%d tokens=%d saved_unique=%d dropped=%d renorm_rows=%d max_scale=%f\n",
                    il, n_tokens, saved, drops, rows, peak);
            }
        } else if (soft_active) {
            // AdapMoE Cache-Aware Soft Top-K:
            //   1) NEVER drop a resident VRAM hit (s_slot[e] >= 0).
            //   2) Keep cold misses with normalized weight >= soft_tau.
            //   3) Guarantee at least min(soft_min_k, n_used) active experts per token.
            //   4) Rescue any pruned miss that another token in the verify batch already requires (0 extra PCIe).
            const int n_used = n_ids / n_tokens;
            const int min_k  = min(soft_min_k, n_used);
            for (int t = 0; t < n_tokens; ++t) {
                const int base = t * n_used;
                float w_sum = 0.0f;
                for (int j = 0; j < n_used; ++j) {
                    w_sum += s_w[base + j];
                }
                if (!(w_sum > 0.0f)) {
                    for (int j = 0; j < n_used; ++j) {
                        const int32_t e = s_ids[base + j];
                        s_keep[base + j] = 1;
                        if (e >= 0 && s_slot[e] < 0) {
                            s_req[e] = 1;
                        }
                    }
                    continue;
                }
                const float thr = soft_tau * w_sum;
                int cnt = 0;
                // Pass A: keep ALL resident VRAM hits unconditionally (including pinned dual-bank hot slots where e < 0)
                for (int j = 0; j < n_used; ++j) {
                    const int32_t e = s_ids[base + j];
                    if (e < 0 || s_slot[e] >= 0) {
                        s_keep[base + j] = 1;
                        cnt++;
                    }
                }
                // Pass B: keep cold misses whose router weight meets soft_tau
                for (int j = 0; j < n_used; ++j) {
                    const int32_t e = s_ids[base + j];
                    if (!s_keep[base + j] && s_w[base + j] >= thr) {
                        s_keep[base + j] = 1;
                        if (e >= 0) {
                            s_req[e] = 1;
                        }
                        cnt++;
                    }
                }
                // Pass C: enforce min_k using highest-weight remaining cold misses
                while (cnt < min_k) {
                    int   best_j = -1;
                    float best_w = -INFINITY;
                    for (int j = 0; j < n_used; ++j) {
                        if (!s_keep[base + j] && s_w[base + j] > best_w) {
                            best_w = s_w[base + j];
                            best_j = j;
                        }
                    }
                    if (best_j < 0) {
                        break;
                    }
                    s_keep[base + best_j] = 1;
                    if (s_ids[base + best_j] >= 0) {
                        s_req[s_ids[base + best_j]] = 1;
                    }
                    cnt++;
                }
            }
            // Pass D: intra-batch free rescue (expert already fetched by another token in this batch)
            for (int i = 0; i < n_ids; ++i) {
                if (!s_keep[i] && s_ids[i] >= 0 && s_req[s_ids[i]] != 0) {
                    s_keep[i] = 1;
                }
            }
        }

        if constexpr (TAIL) {
            n_uniq = chonk_tail::collect(n_ids, s_ids, s_keep, map, s_slot, s_first, s_uniq, s_pos, s_mult);
        } else {
            int n = 0;
            for (int i = 0; i < n_ids; ++i) {
                if (soft_active && s_keep[i] == 0) {
                    continue;
                }
                const int32_t e = s_ids[i];
                if (e < 0) {
                    continue;
                }
                if (s_first[e] == 0) {
                    s_uniq[n] = e;
                    s_pos[n]  = i;
                    s_mult[n] = 1;
                    s_first[e] = ++n;
                } else {
                    s_mult[s_first[e] - 1]++;
                }
            }
            n_uniq = n;
        }
    }
    __syncthreads();

    // the CRF of the misses, the hits are left to the book kernel (s3fifo repurposes last_use for O(1) ghost)
    if (!promote && !scan_mode && evict_policy != 3) {
        for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
            if (s_slot[s_uniq[k]] < 0) {
                const int inc = mult_cap > 1 ? min(s_mult[k], mult_cap) : 1;
                cache_use_mult(st, il, il*st.n_expert + s_uniq[k], (float) inc);
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n     = 0;
        int n_hit = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t s = s_slot[s_uniq[k]];
            if (s < 0) {
                s_miss[n++] = k;
            } else {
                const int inc = mult_cap > 1 ? min(min(s_mult[k], mult_cap), 255) : 1;
                st.log[3 + 2*n_hit + 0] = s_uniq[k] | (inc << 24);
                st.log[3 + 2*n_hit + 1] = s;
                n_hit++;
            }
        }

        // With carry != nullptr, either:
        //   - cold_mode == 1 (Fiddler): route miss ONLY if row_count <= cold_max_rows AND crf <= cold_max_crf
        //     AND total CPU-routed misses in this layer <= cold_max_per_layer (0 PCIe weight copy, 0 eviction!)
        //   - cold_mode == 0 (stock cpu_share): blind fractional share_q with carry accumulator
        int n_keep = 0;
        if (carry != nullptr && cold_mode != 0 && *st.n_filled == st.n_slots && n > 0 && cold_max_per_layer > 0) {
            const float * crf = st.crf + (int64_t) il*st.n_expert;
            const int n_used = n_ids / n_tokens;
            for (int k = 0; k < n_uniq; ++k) {
                s_rcnt[k] = 0;
            }
            for (int t = 0; t < n_tokens; ++t) {
                for (int j = 0; j < n_used; ++j) {
                    const int idx = t*n_used + j;
                    if (soft_active && s_keep[idx] == 0) {
                        continue;
                    }
                    const int32_t e = s_ids[idx];
                    if (e < 0) {
                        continue;
                    }
                    bool dup = false;
                    for (int j2 = 0; j2 < j; ++j2) {
                        const int idx2 = t*n_used + j2;
                        if (soft_active && s_keep[idx2] == 0) {
                            continue;
                        }
                        if (s_ids[idx2] == e) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        s_rcnt[s_first[e] - 1]++;
                    }
                }
            }
            // Partition eligible cold misses to s_miss[0..n_elig)
            int n_elig = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t k = s_miss[i];
                const int32_t e = s_uniq[k];
                const bool cold = cold_mode == 2
                    ? chonk_hetero::cold(s_rcnt[k], crf[e], mult_cap > 1 ? min(s_mult[k], mult_cap) : 1, cold_max_rows, cold_max_crf)
                    : s_rcnt[k] <= cold_max_rows && crf[e] <= cold_max_crf;
                if (cold) {
                    const int32_t tmp = s_miss[n_elig];
                    s_miss[n_elig++] = k;
                    s_miss[i]        = tmp;
                }
            }
            // Sort eligible candidates by (row_count asc, crf asc, expert_id asc)
            for (int i = 1; i < n_elig; ++i) {
                const int32_t k = s_miss[i];
                const int32_t e = s_uniq[k];
                const int32_t r = s_rcnt[k];
                int j = i;
                for (; j > 0; --j) {
                    const int32_t k_j = s_miss[j - 1];
                    const int32_t e_j = s_uniq[k_j];
                    const int32_t r_j = s_rcnt[k_j];
                    const bool greater = r_j > r || (r_j == r && (crf[e_j] > crf[e] || (crf[e_j] == crf[e] && e_j > e)));
                    if (!greater) {
                        break;
                    }
                    s_miss[j] = k_j;
                }
                s_miss[j] = k;
            }
            n_keep = min(n_elig, cold_max_per_layer);
            if (cold_mode == 2) {
                n_keep = chonk_hetero::keep(n_elig, cold_max_per_layer, carry[il]);
                int n_multi = 0;
                for (int i = 0; i < n; ++i) {
                    n_multi += s_rcnt[s_miss[i]] > cold_max_rows;
                }
                carry[st.n_layer + il] += n_multi;
            }
            if (share_q > 0 && n_elig > 0) {
                const int frac_q      =  share_q        & 0xff;
                const int min_cpu     = (share_q >>  8) & 0xff;
                const int burst_min   = (share_q >> 16) & 0xff;
                const int wide_tokens = (share_q >> 24) & 0x7f;
                const int engage_min  = max(min_cpu, burst_min);
                const bool wide_bypass = wide_tokens > 0 && n_tokens >= wide_tokens;
                if (frac_q > 0 && !wide_bypass && n_elig > engage_min) {
                    const int split = max(min_cpu, (n_elig * frac_q + 128) >> 8);
                    n_keep = min(n_keep, split);
                }
            }
        } else if (carry != nullptr && cold_mode == 0) {
            const uint64_t acc = (uint64_t) n*(*st.n_filled == st.n_slots ? share_q : 0) + (uint32_t) carry[il];
            carry[il] = (int32_t) (acc & 0xffff);
            n_keep    = (int) min(acc >> 16, (uint64_t) n);
            if (n_keep > 0) {
                // the misses with the lowest CRF, all the misses are used at the same clock
                const float * crf = st.crf + (int64_t) il*st.n_expert;
                for (int i = 1; i < n; ++i) {
                    const int32_t k = s_miss[i];
                    const int32_t e = s_uniq[k];
                    int j = i;
                    for (; j > 0; --j) {
                        const int32_t e_j = s_uniq[s_miss[j - 1]];
                        if (!(crf[e_j] > crf[e] || (crf[e_j] == crf[e] && e_j > e))) {
                            break;
                        }
                        s_miss[j] = s_miss[j - 1];
                    }
                    s_miss[j] = k;
                }
            }
        }
        if (n_keep > 0) {
            // each gets one of the n_zero slots after the cached ones that its tokens do not use yet, a miss that gets none is copied
            const int n_used = n_ids/n_tokens;
            for (int t = 0; t < n_tokens; ++t) {
                s_token_zero[t] = 0;
            }
            for (int i = 0; i < n_keep; ) {
                const int32_t e = s_uniq[s_miss[i]];
                uint64_t used = 0;
                for (int k = 0; k < n_ids; ++k) {
                    if ((!soft_active || s_keep[k] != 0) && s_ids[k] == e) {
                        used |= s_token_zero[k/n_used];
                    }
                }
                const int z = used == ~0ull ? 64 : __ffsll((long long) ~used) - 1;
                if (z >= n_zero) {
                    n_keep--;
                    const int32_t t = s_miss[i];
                    s_miss[i]      = s_miss[n_keep];
                    s_miss[n_keep] = t;
                    continue;
                }
                for (int k = 0; k < n_ids; ++k) {
                    if ((!soft_active || s_keep[k] != 0) && s_ids[k] == e) {
                        s_token_zero[k/n_used] |= 1ull << z;
                    }
                }
                s_slot[e] = st.n_slots + z;
                i++;
            }
        }

        // Opt-in lookahead prefetch cap: when carry == nullptr && share_q > 0, skip speculative
        // lookahead while the cache is still cold-filling, then cap fills to top share_q misses.
        if (carry == nullptr && share_q > 0u) {
            if (*st.n_filled < st.n_slots) {
                n = 0;
            } else if (n > (int) share_q) {
                n = (int) share_q;
            }
        }
        // the copied misses in expert order, so that consecutive experts often get consecutive slots
        for (int i = n_keep + 1; i < n; ++i) {
            const int32_t k = s_miss[i];
            int j = i;
            for (; j > n_keep && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
                s_miss[j] = s_miss[j - 1];
            }
            s_miss[j] = k;
        }
        n_hit_s = n_hit;
        if constexpr (TAIL) {
            // One CTA per assign, serialized with the group's cache state. Count unique misses before CPU sharing.
            int64_t * counts = st.clock + st.n_layer + 5 + (CHONK_PROF ? st.n_layer*8 : 0);
            counts[0] += eliminated;
            counts[1] += eliminated + n;
        }
        n_miss  = n;
        n_host  = n_keep;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane = threadIdx.x;
        [[maybe_unused]] int32_t n_evict = 0;
        for (int i = n_host; i < n_miss; ++i) {
            const int32_t k = s_miss[i];
            const int32_t e = s_uniq[k];
            int32_t v = -1;
            if (evict_policy == 2) {
                if (lane == 0) {
                    v = cache_victim_wtinylfu(st, il, s_slot);
                }
            } else if (evict_policy == 3) {
                if (lane == 0) {
                    v = cache_victim_s3fifo(st, il, s_slot);
                }
            } else {
                v = cache_victim(st, il, s_slot, lane);
            }
            if (lane == 0 && promote && v >= 0 && st.key_of[v] >= 0) {
                const int key = st.key_of[v];
                const int64_t age = st.clock[key / st.n_expert] - st.last_use[key];
                if (!chonk_cold_promotions::admit(age, cache_eff_crf(st, key), st.crf[il*st.n_expert + e])) {
                    v = -1;
                }
            }
            if (lane == 0 && v >= 0) {
                const int32_t key = il*st.n_expert + e;
                if (st.key_of[v] >= 0) {
                    st.map[st.key_of[v]] = -1;
                    if (evict_policy == 2 || evict_policy == 3) {
                        st.head[3 + (st.list_of[v] & 0x7)]--;
                    }
                    if constexpr (CHONK_PROF) {
                        ++n_evict;
                    }
                } else {
                    (*st.n_filled)++;
                }
                st.key_of[v] = key;
                map[e]       = v;
                s_slot[e]    = v;
                if (scan_mode) {
                    cache_move_cold_head(st, v);
                    if (evict_policy == 2 || evict_policy == 3) {
                        st.list_of[v] = 0; // Window / Small, freq = 0
                        st.head[3]++;
                    }
                } else if (evict_policy == 2) {
                    const int32_t dyn_slots = max(1, st.n_slots - max(0, st.head[7]));
                    const int32_t w_cap = max(1, (dyn_slots * 2 + 50) / 100);
                    const int q = st.head[3] < w_cap ? 0 : 1;
                    cache_move(st, v, q);
                    st.head[3 + q]++;
                } else if (evict_policy == 3) {
                    const int32_t dyn_slots = max(1, st.n_slots - max(0, st.head[7]));
                    const bool ghost_hit = st.last_use[key] > 0 && (st.head[6] - (int32_t) st.last_use[key]) < dyn_slots;
                    st.last_use[key] = 0;
                    const int q = ghost_hit ? 1 : 0;
                    cache_move(st, v, q);
                    st.list_of[v] = q; // freq = 0
                    st.head[3 + q]++;
                } else {
                    cache_move(st, v, cache_class_of(st, key));
                }
                dst[n_ids + s_pos[k]] = e;
                ggml_moe_cache_log_set(st.log, n_hit_s + i - n_host, e, v);
            } else if (lane == 0 && !promote) {
                // no slot to replace: the expert is not copied and its rows get slot -1, the book op must not see an older entry
                ggml_moe_cache_log_set(st.log, n_hit_s + i - n_host, e, -1);
                if (st.n_no_slot != nullptr) {
                    (*st.n_no_slot)++;
                }
            }
            __syncwarp();
        }
        if constexpr (CHONK_PROF) {
            if (lane == 0) {
                int64_t * pl = st.clock + st.n_layer + 5 + (int64_t) il*8;
                pl[5] += n_evict;
            }
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = s_ids[i];
        if (e < 0 || (soft_active && s_keep[i] == 0)) {
            dst[i]           = -1;
            dst[2*n_ids + i] = -1;
            dst[3*n_ids + i] = -1;
            if (carry != nullptr) {
                dst[4*n_ids + i] = -1;
            }
            continue;
        }
        const int32_t s      = s_slot[e];
        const bool    host   = s >= st.n_slots;
        const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
        dst[i]           = s;
        dst[2*n_ids + i] = copied || host ? -1 : s;
        dst[3*n_ids + i] = copied ? s : -1;
        if (carry != nullptr) {
            dst[4*n_ids + i] = host ? e : -1;
        }
    }

    if (threadIdx.x == 0) {
        // The demand lookup already accounted for these routes and advanced the clock.
        // All promotions are misses, so cache_move above completed their LRU updates.
        if (promote) {
            st.log[0] = st.log[1] = st.log[2] = 0;
            return;
        }
        st.log[0] = n_hit_s;
        st.log[1] = n_miss - n_host;
        st.log[2] = n_tokens;
        // Count unique decisions here, including CPU rows served without a host callback.
        // The next assign waits for book, which owns the first two counters.
        if (stats_mode) {
            st.clock[st.n_layer + 2] += n_host;
            if (stats_mode == 2) {
                st.clock[st.n_layer + 3] += n_miss - n_host;
                st.clock[st.n_layer + 4] += n_hit_s;
            }
        }
        if constexpr (CHONK_PROF) {
            int64_t * pl = st.clock + st.n_layer + 5 + (int64_t) il*8;
            pl[0] += n_ids;
            pl[1] += n_uniq;
            pl[2] += n_hit_s;
            pl[3] += n_miss - n_host;
            pl[4] += n_host;
            if (stats_mode == 2) {
                pl[6] += n_miss - n_host;
                pl[7] += n_hit_s;
            }
        }
    }
}

static __global__ void cache_book(const cache_state st, const int il, const int evict_policy, const bool scan_batch_lru) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int  n_hit     = st.log[0];
    const int  n_miss    = st.log[1];
    const bool scan_mode = scan_batch_lru && st.log[2] >= 32;

    if (!scan_mode && evict_policy != 3) {
        for (int k = threadIdx.x; k < n_hit; k += blockDim.x) {
            const uint32_t raw  = (uint32_t) st.log[3 + 2*k];
            const int32_t  e    = (int32_t) (raw & 0x00ffffffu);
            const int32_t  mult = (raw >> 24) ? (int32_t) (raw >> 24) : 1;
            cache_use_mult(st, il, il*st.n_expert + e, (float) mult);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (!scan_mode) {
            if (evict_policy == 2) {
                // W-TinyLFU: promote hits only, then replay misses so list order matches CPU (hits before misses).
                const int32_t dyn_slots = max(1, st.n_slots - max(0, st.head[7]));
                const int32_t w_cap     = max(1, (dyn_slots * 2 + 50) / 100);
                const int32_t slru      = max(1, dyn_slots - w_cap);
                const int32_t prot_cap  = max(1, (slru * 80 + 50) / 100);
                for (int k = 0; k < n_hit; ++k) {
                    const int32_t s = st.log[3 + 2*k + 1];
                    if (s < 0 || (st.list_of[s] & 0x40)) {
                        continue;
                    }
                    const int q     = st.list_of[s] & 0x7;
                    if (q == 0 || q == 2) {
                        cache_move(st, s, q);
                    } else {
                        cache_queue_move(st, s, 2);
                        while (st.head[5] > prot_cap && st.head[2] >= 0) {
                            cache_queue_move(st, st.head[2], 1);
                        }
                    }
                }
                for (int k = 0; k < n_miss; ++k) {
                    const int32_t s = ggml_moe_cache_log_slot(st.log, n_hit + k);
                    if (s < 0 || (st.list_of[s] & 0x40)) {
                        continue;
                    }
                    cache_move(st, s, st.list_of[s] & 0x7);
                }
            } else if (evict_policy == 3) {
                // S3-FIFO: increment saturated 2-bit hit frequency in place (bits [4..5]).
                for (int k = 0; k < n_hit; ++k) {
                    const int32_t s = st.log[3 + 2*k + 1];
                    if (s < 0 || (st.list_of[s] & 0x40)) {
                        continue;
                    }
                    const int sq    = st.list_of[s] & 0x7;
                    const int freq  = min(((st.list_of[s] >> 4) & 3) + 1, 3);
                    st.list_of[s]   = sq | (freq << 4);
                }
            } else {
                for (int k = 0; k < n_hit + n_miss; ++k) {
                    const int32_t e = (int32_t) ((uint32_t) st.log[3 + 2*k] & 0x00ffffffu);
                    const int32_t s = ggml_moe_cache_log_slot(st.log, k);
                    if (s < 0 || (st.list_of[s] & 0x40)) {
                        continue;
                    }
                    cache_move(st, s, cache_class_of(st, il*st.n_expert + e));
                }
            }
        }
        st.clock[il]             += st.log[2];
        st.clock[st.n_layer + 0] += n_hit;
        st.clock[st.n_layer + 1] += n_miss;
        st.log[0] = 0;
        st.log[1] = 0;
        st.log[2] = 0;
    }
}

// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer
// args: ids I32 [n_used, n_tokens]: the selected experts, in [0, n_expert), then map, lru, crf, last_use, clock, decay, and carry for a share
// params: layer, n_slots, n_class, and for a share: the share of the misses in 1/65536, n_zero
// dst:  I32 [n_used*n_tokens, 4]: the slot of each selected expert, the expert to copy to that slot (-1 if none),
//       the slot if the expert was cached (else -1), the slot if the expert is copied (else -1)
// a miss takes an empty slot, else the least recently used slot of each class with the max age/2^class
// with a share, dst is [n_used*n_tokens, 5]: once all the slots are in use, the share of the misses with the lowest CRF is left to the host.
// such an expert is not cached: its slot is one of the n_zero slots after the cached ones, which no other expert of its tokens has (a miss
// that gets none is copied), it is -1 in the two planes after it, and the last plane has the expert, -1 for the others
// the CRF and the list position of the hits, the clock and the counters are left to ggml_internal_cache_book,
// which must run before the next assign on the same state
// Packed optional sources: src[7] = carry (I32) or weights (F32); src[8] = weights (F32) when both carry and weights are present.
static void cache_assign_unpack_opt_srcs(
        const ggml_tensor * op, const ggml_tensor * & carry, const ggml_tensor * & weights) {
    carry   = nullptr;
    weights = nullptr;
    if (op->src[7] != nullptr) {
        if (op->src[7]->type == GGML_TYPE_I32) {
            carry = op->src[7];
            if (op->src[8] != nullptr && op->src[8]->type == GGML_TYPE_F32) {
                weights = op->src[8];
            }
        } else if (op->src[7]->type == GGML_TYPE_F32) {
            weights = op->src[7];
        }
    }
}

static uint32_t cache_assign_soft_tau_q(const ggml_tensor * op) {
    return (uint32_t) op->op_params[GGML_INTERNAL_OP_PARAMS + 7] & 0x00ffffffu;
}

static int32_t cache_assign_soft_min_k(const ggml_tensor * op) {
    return (int32_t) (((uint32_t) op->op_params[GGML_INTERNAL_OP_PARAMS + 7] >> 24) & 0xffu);
}

static float cache_assign_soft_tau(const ggml_tensor * op) {
    return (float) cache_assign_soft_tau_q(op) * (1.0f / 16777216.0f);
}

static size_t ggml_cuda_internal_cache_assign_smem(const ggml_tensor * op) {
    const int64_t n_expert = op->src[3]->ne[0];
    const int64_t n_ids    = ggml_nelements(op->src[0]);
    const int64_t n_tokens = ggml_nrows(op->src[0]);
    const ggml_tensor * carry   = nullptr;
    const ggml_tensor * weights = nullptr;
    cache_assign_unpack_opt_srcs(op, carry, weights);
    const bool soft_alloc = weights != nullptr && cache_assign_soft_tau_q(op) > 0u;
    const int64_t extra_soft = soft_alloc ? (n_expert + 2 * n_ids) : 0;
    const int64_t extra_cold = carry != nullptr ? (n_ids + 1 + 2 * n_tokens) : 0;
    return (2*n_expert + 5*n_ids + extra_soft + extra_cold)*sizeof(int32_t);
}

static bool ggml_cuda_internal_cache_assign_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    if (ids == nullptr || op->src[1] == nullptr || !cache_state_supported(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const cache_state st    = cache_state_init(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6]);
    const int64_t     n_ids = ggml_nelements(ids);

    const ggml_tensor * carry   = nullptr;
    const ggml_tensor * weights = nullptr;
    if (op->src[7] != nullptr) {
        if (op->src[7]->type == GGML_TYPE_I32) {
            carry = op->src[7];
            if (op->src[8] != nullptr) {
                if (op->src[8]->type != GGML_TYPE_F32 || op->src[9] != nullptr) {
                    return false;
                }
                weights = op->src[8];
            } else if (op->src[9] != nullptr) {
                return false;
            }
        } else if (op->src[7]->type == GGML_TYPE_F32) {
            if (op->src[8] != nullptr || op->src[9] != nullptr) {
                return false;
            }
            weights = op->src[7];
        } else {
            return false;
        }
    } else if (op->src[8] != nullptr || op->src[9] != nullptr) {
        return false;
    }

    const uint32_t p5 = (uint32_t) op->op_params[GGML_INTERNAL_OP_PARAMS + 5];
    if (carry != nullptr) {
        const int64_t share_q   = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
        const int64_t n_zero    = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
        const bool    cold_mode = (p5 & CUDA_CACHE_COLD_MODE_BIT) != 0u;
        const bool    hetero    = cold_mode && ggml_nelements(carry) == 2*(int64_t) st.n_layer;
        if (!ggml_is_contiguous(carry) || (ggml_nelements(carry) != st.n_layer && !hetero) ||
                share_q < 0 || (!cold_mode && share_q > 65536) || n_zero < 0 || n_zero > 64 || ggml_nrows(ids) > CUDA_CACHE_SHARE_MAX_TOKENS) {
            return false;
        }
        if (cold_mode) {
            const int      cold_max_rows      = (int) ((p5 >> 16) & 0x7fu);
            const int      cold_max_per_layer = (int) ((p5 >> 23) & 0x7fu);
            const uint32_t crf_bits           = (uint32_t) op->op_params[GGML_INTERNAL_OP_PARAMS + 6];
            float cold_max_crf = 0.0f;
            memcpy(&cold_max_crf, &crf_bits, sizeof(cold_max_crf));
            if (cold_max_rows < (hetero ? 0 : 1) || cold_max_rows > CUDA_CACHE_SHARE_MAX_TOKENS ||
                    cold_max_per_layer < 0 || cold_max_per_layer > 64 ||
                    (crf_bits & 0x7f800000u) == 0x7f800000u ||
                    !std::isfinite(cold_max_crf) || cold_max_crf < 0.0f) {
                return false;
            }
        }
    }

    const uint32_t soft_tau_q = cache_assign_soft_tau_q(op);
    const bool tail = (p5 & chonk_tail::flag) != 0;
    if (tail) {
        const int64_t size = op->src[5]->ne[0];
        if (!(p5 & chonk_cold::active) || !weights || !soft_tau_q || soft_tau_q > chonk_tail::scale ||
                (size != st.n_layer + 7 && size != st.n_layer + 7 + st.n_layer*8)) { return false; }
    } else if (p5 & chonk_cold::active) {
        const int64_t rows = ggml_nrows(ids);
        const int64_t k = rows > 0 ? n_ids / rows : 0;
        const unsigned ppm = soft_tau_q & 65535u;
        const unsigned h = soft_tau_q >> 16;
        if (!weights || rows > 64 || k < 6 || k > 10 || cache_assign_soft_min_k(op) < 4 ||
                ppm == 0 || ppm > 50000 || h == 0 || h > 100) { return false; }
    }
    if (!tail && soft_tau_q > (1u << 23)) { // max tau = 0.5 in Q24
        return false;
    }
    if (weights != nullptr) {
        const int32_t soft_min_k = cache_assign_soft_min_k(op);
        const int64_t n_tokens   = ggml_nrows(ids);
        if (!ggml_is_contiguous(weights) || ggml_nelements(weights) != n_ids ||
                n_tokens <= 0 || n_ids % n_tokens != 0 ||
                soft_min_k < 1 || soft_min_k > (int32_t) (n_ids / n_tokens)) {
            return false;
        }
    }

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && op->ne[1] == (carry != nullptr ? 5 : 4) && n_ids > 0 &&
        std::min<int64_t>(n_ids, st.n_expert) <= std::min(st.n_slots, st.n_log) &&
        ggml_cuda_internal_cache_assign_smem(op) <= CUDA_CACHE_MAX_SMEM;
}

template <bool PRUNE, bool TRACE = false, bool TAIL = false>
static void launch_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids     = dst->src[0];
    const ggml_tensor * carry   = nullptr;
    const ggml_tensor * weights = nullptr;
    cache_assign_unpack_opt_srcs(dst, carry, weights);
    const int32_t       il      = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), ggml_cuda_internal_cache_assign_smem(dst), ctx.stream());
    const uint32_t p5                 = (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 5];
    const bool     stats              = dst->src[5]->ne[0] >= st.n_layer + 5;
    const bool     chonk_prof         = dst->src[5]->ne[0] >= st.n_layer + 5 + st.n_layer*8;
    const int      stats_mode         = stats ? ((p5 & 1u) ? 2 : 1) : 0;
    const int      evict_policy       = (int) ((p5 >> 4) & 0x7u);
    const bool     scan_batch_lru     = (p5 & CUDA_CACHE_SCAN_BATCH_BIT) != 0u;
    const int      mult_cap           = (int) ((p5 >> 8) & 0xffu);
    const int      cold_mode          = (carry != nullptr && (p5 & CUDA_CACHE_COLD_MODE_BIT) != 0u) ?
                                            (ggml_nelements(carry) == 2*(int64_t) st.n_layer ? 2 : 1) : 0;
    const int      cold_max_rows      = cold_mode ? (int) ((p5 >> 16) & 0x7fu) : 0;
    const int      cold_max_per_layer = cold_mode ? (int) ((p5 >> 23) & 0x7fu) : 0;
    float cold_max_crf = 0.0f;
    if (cold_mode || (!carry && dst->op_params[GGML_INTERNAL_OP_PARAMS + 3] > 0)) {
        memcpy(&cold_max_crf, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 6], sizeof(cold_max_crf));
    }
    const bool budget = PRUNE && (p5 & chonk_cold::cold_budget);
    const unsigned packed = cache_assign_soft_tau_q(dst);
    const float hmax = PRUNE ? (packed >> 16) / 100.0f : 0.0f;

    const float soft_tau = TAIL ? float(packed) / chonk_tail::scale :
                           PRUNE ? (packed & 65535u) / 1000000.0f : (weights ? cache_assign_soft_tau(dst) : 0.0f);
    const int32_t soft_min_k = weights ? cache_assign_soft_min_k(dst) : 0;

    if (chonk_prof) {
        ggml_cuda_kernel_launch((cache_assign<true, PRUNE, TRACE, TAIL>), launch_params,
            (const int32_t *) ids->data, (int32_t *) dst->data, carry ? (int32_t *) carry->data : nullptr, st, il,
            (int) ggml_nelements(ids), (int) ggml_nrows(ids),
            (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], (int) dst->op_params[GGML_INTERNAL_OP_PARAMS + 4],
            stats_mode, evict_policy, scan_batch_lru, mult_cap,
            cold_mode, cold_max_rows, cold_max_per_layer, cold_max_crf,
            weights ? (const float *) weights->data : nullptr, soft_tau, soft_min_k, hmax, budget);
    } else {
        ggml_cuda_kernel_launch((cache_assign<false, PRUNE, TRACE, TAIL>), launch_params,
            (const int32_t *) ids->data, (int32_t *) dst->data, carry ? (int32_t *) carry->data : nullptr, st, il,
            (int) ggml_nelements(ids), (int) ggml_nrows(ids),
            (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], (int) dst->op_params[GGML_INTERNAL_OP_PARAMS + 4],
            stats_mode, evict_policy, scan_batch_lru, mult_cap,
            cold_mode, cold_max_rows, cold_max_per_layer, cold_max_crf,
            weights ? (const float *) weights->data : nullptr, soft_tau, soft_min_k, hmax, budget);
    }
}

static void ggml_cuda_internal_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->op_params[GGML_INTERNAL_OP_PARAMS + 5] & chonk_cold::active) {
        if (dst->op_params[GGML_INTERNAL_OP_PARAMS + 5] & chonk_tail::flag) {
            launch_cache_assign<false, false, true>(ctx, dst);
        } else if (dst->op_params[GGML_INTERNAL_OP_PARAMS + 5] & chonk_cold::trace) {
            launch_cache_assign<true, true>(ctx, dst);
        } else {
            launch_cache_assign<true>(ctx, dst);
        }
    } else {
        launch_cache_assign<false>(ctx, dst);
    }
}

// One block per token. The threads search the best resident unpicked experts, then thread 0 applies the bounded rule
// of ggml-chonk-route-swap.h. All rows read the EWMA from before the op, moe_route_swap_fold updates it afterwards.
// A single row has no order to keep, so its block folds it and no second kernel is launched.
static __global__ void moe_route_swap(
        const int32_t * __restrict__ ids, const float * __restrict__ score, const float * __restrict__ prob,
        const int32_t * __restrict__ resident, int32_t * __restrict__ state, int32_t * __restrict__ dst,
        const int n_expert, const int n_tokens, chonk_swap::rule rule, const float budget, const float alpha) {
    constexpr int n_warps = 256/32;
    __shared__ uint32_t taken[chonk_swap::max_experts/32];
    __shared__ int32_t  cand[chonk_swap::max_swaps_cap];
    __shared__ int32_t  warp_best[n_warps];
    __shared__ int      phase; // 0: exact row, 1: search, 2: the candidates are complete, -1: skipped row
    __shared__ int      n_cand;

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    ids   += (int64_t) t*rule.k;
    score += (int64_t) t*n_expert;
    prob  += (int64_t) t*n_expert;
    dst   += (int64_t) t*(rule.k + chonk_swap::n_extra);

    rule.beta = chonk_swap::beta_eff(rule.beta, chonk_swap::watchdog_scale(chonk_swap::to_float(state[0]), budget));

    if (tid < chonk_swap::max_experts/32) {
        taken[tid] = 0;
    }
    __syncthreads();
    if (tid == 0) {
        n_cand = 0;
        phase  = 0;
        if (rule.beta > 0.0f) {
            if (!chonk_swap::row_usable(rule, n_expert, ids, score, prob)) {
                phase = -1;
            } else if (chonk_swap::row_needs(rule, ids, resident)) {
                phase = 1;
                for (int i = 0; i < rule.k; ++i) {
                    taken[ids[i]/32] |= 1u << (ids[i]%32);
                }
            }
        }
    }
    __syncthreads();

    for (int m = 0; m < rule.max_swaps; ++m) {
        const int searching = phase;
        __syncthreads(); // every thread has read phase before one of them changes it
        if (searching != 1) {
            break;
        }
        int   best = -1;
        float best_score = 0.0f;
        bool  bad = false;
        for (int e = tid; e < n_expert; e += 256) {
            if (resident[e] < 0 || (taken[e/32] >> (e%32) & 1u)) {
                continue;
            }
            bad = bad || chonk_swap::is_nan(score[e]) || chonk_swap::is_nan(prob[e]);
            if (chonk_swap::better(score[e], e, best_score, best)) {
                best = e;
                best_score = score[e];
            }
        }
        for (int d = 16; d > 0; d >>= 1) {
            const int   other = __shfl_xor_sync(0xffffffffu, best, d);
            const float other_score = __shfl_xor_sync(0xffffffffu, best_score, d);
            if (other >= 0 && chonk_swap::better(other_score, other, best_score, best)) {
                best = other;
                best_score = other_score;
            }
        }
        const bool any_bad = __any_sync(0xffffffffu, bad);
        if (tid%32 == 0) {
            warp_best[tid/32] = any_bad ? -2 : best;
        }
        __syncthreads();
        if (tid == 0) {
            best = -1;
            for (int w = 0; w < n_warps; ++w) {
                const int e = warp_best[w];
                if (e == -2) {
                    phase = -1;
                } else if (e >= 0 && chonk_swap::better(score[e], e, best < 0 ? 0.0f : score[best], best)) {
                    best = e;
                }
            }
            if (phase == 1) {
                if (best < 0) {
                    phase = 2;
                } else {
                    cand[n_cand++] = best;
                    taken[best/32] |= 1u << (best%32);
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float lost = 0.0f;
        int swaps = phase < 0 ? -1 : 0;
        if (n_cand > 0 && phase > 0) {
            swaps = chonk_swap::apply(rule, ids, score, prob, resident, cand, n_cand, dst, &lost);
        } else {
            for (int i = 0; i < rule.k; ++i) {
                dst[i] = ids[i];
            }
        }
        dst[rule.k]     = chonk_swap::to_bits(lost);
        dst[rule.k + 1] = swaps;
        // same as moe_route_swap_fold, every thread has read the state before the first barrier
        if (n_tokens == 1) {
            state[0] = chonk_swap::to_bits(chonk_swap::ewma_next(chonk_swap::to_float(state[0]), lost, alpha));
            state[1] += swaps > 0 ? swaps : 0;
            state[2] += 1;
            state[3] += swaps < 0;
        }
    }
}

// Single thread: the rows are folded in token order, so the state does not depend on the block schedule.
static __global__ void moe_route_swap_fold(const int32_t * __restrict__ rows, int32_t * __restrict__ state,
        const int k, const int n_tokens, const float alpha) {
    float ewma = chonk_swap::to_float(state[0]);
    for (int t = 0; t < n_tokens; ++t) {
        const int32_t * row = rows + (int64_t) t*(k + chonk_swap::n_extra);
        const int swaps = row[k + 1];
        ewma = chonk_swap::ewma_next(ewma, chonk_swap::to_float(row[k]), alpha);
        state[1] += swaps > 0 ? swaps : 0;
        state[2] += 1;
        state[3] += swaps < 0;
    }
    state[0] = chonk_swap::to_bits(ewma);
}

static bool ggml_cuda_internal_moe_route_swap_supported(const ggml_tensor * op) {
    return chonk_swap::op_valid(op);
}

static void ggml_cuda_internal_moe_route_swap(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const chonk_swap::op_args args = chonk_swap::get_args(dst);
    const int n_expert = (int) dst->src[1]->ne[0];
    const int n_tokens = (int) dst->ne[1];
    int32_t * state = (int32_t *) dst->src[4]->data + (int64_t) args.il*chonk_swap::n_state;
    ggml_cuda_kernel_launch(moe_route_swap,
        ggml_cuda_kernel_launch_params(dim3(n_tokens), dim3(256), 0, ctx.stream()),
        (const int32_t *) dst->src[0]->data, (const float *) dst->src[1]->data, (const float *) dst->src[2]->data,
        (const int32_t *) dst->src[3]->data + (int64_t) args.il*n_expert, state,
        (int32_t *) dst->data, n_expert, n_tokens, args.r, args.budget, args.alpha);
    if (n_tokens > 1) {
        ggml_cuda_kernel_launch(moe_route_swap_fold,
            ggml_cuda_kernel_launch_params(dim3(1), dim3(1), 0, ctx.stream()),
            (const int32_t *) dst->data, state, args.r.k, n_tokens, args.alpha);
    }
}

#include "chonk/psr-route.cuh"
#include "chonk/coprune-route.cuh"

// One warp per token: renormalize kept expert weights after AdapMoE Soft Top-K marks dropped cold misses as -1.
// Preserves total weight mass (orig_sum, including any expert_weights_scale) and stays bit-exact when no slot is dropped.
static __global__ void cache_soft_renorm(
        const float * weights_ptr, const int32_t * assign_ptr, const int32_t * ids_ptr, float * dst_ptr, const int n_used) {
    const int t    = blockIdx.x;
    const int lane = threadIdx.x;
    const int base = t * n_used;

    float orig_sum = 0.0f;
    float kept_sum = 0.0f;
    int   dropped  = 0;
    for (int j = lane; j < n_used; j += WARP_SIZE) {
        const float w = weights_ptr[base + j];
        const bool keep = (ids_ptr != nullptr && ids_ptr[base + j] < 0) || assign_ptr[base + j] >= 0;
        orig_sum += w;
        kept_sum += keep ? w : 0.0f;
        dropped  += keep ? 0 : 1;
    }
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        orig_sum += __shfl_xor_sync(0xffffffffu, orig_sum, offset, WARP_SIZE);
        kept_sum += __shfl_xor_sync(0xffffffffu, kept_sum, offset, WARP_SIZE);
        dropped  += __shfl_xor_sync(0xffffffffu, dropped,  offset, WARP_SIZE);
    }

    const float scale = (dropped == 0) ? 1.0f : (kept_sum > 0.0f ? orig_sum / kept_sum : 0.0f);
    for (int j = lane; j < n_used; j += WARP_SIZE) {
        const bool keep = (ids_ptr != nullptr && ids_ptr[base + j] < 0) || assign_ptr[base + j] >= 0;
        if (dropped == 0) {
            dst_ptr[base + j] = weights_ptr[base + j];
        } else {
            dst_ptr[base + j] = keep ? weights_ptr[base + j] * scale : 0.0f;
        }
    }
}

static bool ggml_cuda_internal_cache_soft_renorm_supported(const ggml_tensor * op) {
    const ggml_tensor * weights = op->src[0];
    const ggml_tensor * assign  = op->src[1];
    const ggml_tensor * ids     = op->src[2];
    const int32_t n_used   = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t n_tokens = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const bool ids_ok = ids == nullptr || (ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) &&
        ggml_nelements(ids) == ggml_nelements(weights));
    return weights != nullptr && assign != nullptr && ids_ok &&
        weights->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && assign->type == GGML_TYPE_I32 &&
        ggml_is_contiguous(weights) && ggml_is_contiguous(assign) && ggml_is_contiguous(op) &&
        ggml_are_same_shape(weights, op) &&
        n_used > 0 && n_tokens > 0 &&
        (int64_t) n_used * (int64_t) n_tokens == ggml_nelements(weights) &&
        assign->ne[0] == ggml_nelements(weights) && assign->ne[1] >= 4;
}

static void ggml_cuda_internal_cache_soft_renorm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * weights = dst->src[0];
    const ggml_tensor * assign  = dst->src[1];
    const ggml_tensor * ids     = dst->src[2];
    const int32_t n_used   = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t n_tokens = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const ggml_cuda_kernel_launch_params launch_params(dim3(n_tokens), dim3(WARP_SIZE), 0, ctx.stream());
    ggml_cuda_kernel_launch(cache_soft_renorm, launch_params,
        (const float *) weights->data, (const int32_t *) assign->data,
        ids != nullptr ? (const int32_t *) ids->data : (const int32_t *) nullptr,
        (float *) dst->data, n_used);
}

// Split logical expert IDs through a chonk.dualbank.v1 bank map into disjoint hot [plane 0] and cold [plane 1] IDs.
static __global__ void dualbank_split_kernel(
        const int32_t * __restrict__ ids,
        const int32_t * __restrict__ map,
        int32_t       * __restrict__ dst,
        const int64_t n_ids,
        const int64_t n_expert,
        const int32_t hot,
        const int32_t cold) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ids) {
        return;
    }
    const int32_t e = ids[i];
    if (e < 0 || e >= n_expert) {
        dst[i]         = -1;
        dst[n_ids + i] = -1;
        return;
    }
    const int32_t code = map[e];
    if (code >= 0) {
        dst[i]         = code < hot ? code : -1;
        dst[n_ids + i] = -1;
    } else {
        const int32_t c = ~code;
        dst[i]         = -1;
        dst[n_ids + i] = (c >= 0 && c < cold) ? c : -1;
    }
}

static bool ggml_cuda_internal_dualbank_split_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    const ggml_tensor * map = op->src[1];
    const int32_t hot  = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t cold = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    return ids != nullptr && map != nullptr &&
        ids->type == GGML_TYPE_I32 && map->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32 &&
        ggml_is_contiguous(ids) && ggml_is_contiguous(map) && ggml_is_contiguous(op) &&
        hot > 0 && cold > 0 && map->ne[0] == (int64_t) hot + cold &&
        op->ne[0] == ids->ne[0] && op->ne[1] == ids->ne[1] && op->ne[2] == 2 && op->ne[3] == 1;
}

static void ggml_cuda_internal_dualbank_split(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids = dst->src[0];
    const ggml_tensor * map = dst->src[1];
    const int64_t n_ids = ggml_nelements(ids);
    const int32_t hot   = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t cold  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    if (n_ids <= 0) {
        return;
    }
    const dim3 grid((unsigned) ((n_ids + 127) / 128));
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(128), 0, ctx.stream());
    ggml_cuda_kernel_launch(dualbank_split_kernel, launch_params,
        (const int32_t *) ids->data, (const int32_t *) map->data, (int32_t *) dst->data,
        n_ids, map->ne[0], hot, cold);
}

struct crans32_output {
    uint4 * staging;
    uint4 * dst;

    __device__ uint8_t * row(int, int lane) {
        return reinterpret_cast<uint8_t *>(staging) + 17*lane;
    }

    __device__ void flush(int r, int lane) {
        __syncwarp();
        for (int i = lane; i < 34; i += 32) {
            dst[34*r+i] = staging[i];
        }
        __syncwarp();
    }
};

static __global__ void cache_fill_crans32(const int32_t * fills, const char * blob, char * dst, int n, int64_t row_size) {
    using namespace chonk_crans32;
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x%lanes, warp = threadIdx.x/lanes;
    const int per_row = int(row_size/bytes);
    __shared__ uint32_t lut[tables*scale];
    __shared__ uint4 input[warps][bytes/16];
    __shared__ uint4 output[warps][34];
    __shared__ model m;
    const auto * offsets = reinterpret_cast<const uint32_t *>(blob+sizeof(model));

    // Avoid touching mapped memory at all on a hit-only layer.
    int first = 0;
    while (first < n && fills[n+first] < 0) {
        ++first;
    }
    if (first == n) {
        return;
    }
    if (threadIdx.x < sizeof(model)/16) {
        reinterpret_cast<uint4 *>(&m)[threadIdx.x] = reinterpret_cast<const uint4 *>(blob)[threadIdx.x];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < tables*16; i += blockDim.x) {
        expand(m, lut, i);
    }
    __syncthreads();
    for (int k = first; k < n; ++k) {
        const int src = fills[n+k];
        if (src < 0) {
            continue;
        }
        for (int t = blockIdx.x*warps + warp; t < per_row; t += gridDim.x*warps) {
            const int idx = src*per_row+t;
            const uint32_t start = offsets[idx], len = offsets[idx+1]-start;
            const auto * in = reinterpret_cast<const uint4 *>(blob+start);
            auto * out = reinterpret_cast<uint4 *>(dst+int64_t(fills[k])*row_size+t*bytes);
            if (len == bytes) {
                for (int i = lane; i < bytes/16; i += lanes) {
                    out[i] = in[i];
                }
                continue;
            }
            for (uint32_t i = lane; i < len/16; i += lanes) {
                input[warp][i] = in[i];
            }
            __syncwarp();
            decode_lane(reinterpret_cast<const uint16_t *>(input[warp]), lane, lut, m.base,
                        crans32_output{output[warp], out});
            __syncwarp();
        }
    }
}

// few blocks: the source is read over the bus, more loads in flight do not make it faster
static __global__ void cache_fill(
        const int32_t * fills_ptr, const char * host_ptr, char * dst_ptr, const int n, const int64_t row_size) {
    const int32_t * GGML_CUDA_RESTRICT fills = fills_ptr;
    const char    * GGML_CUDA_RESTRICT host  = host_ptr;
    char          * GGML_CUDA_RESTRICT dst   = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    // The copy list is sparse. Vote on up to a warp of entries at once, after
    // the producer dependency. A negative first entry alone is not a hit-only layer.
    const int lane = threadIdx.x % WARP_SIZE;
    int first = 0;
    while (true) {
        const int k = first + lane;
        const unsigned mask = __ballot_sync(0xffffffffu, k < n && fills[n + k] >= 0);
        if (mask) {
            first += __ffs(mask) - 1;
            break;
        }
        first += WARP_SIZE;
        if (first >= n) {
            return;
        }
    }

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = first; k < n; ++k) {
        const int32_t src_row = fills[n + k];
        if (src_row < 0) {
            continue;
        }
        const char * s = host + (int64_t) src_row*row_size;
        char       * d = dst  + (int64_t) fills[k]*row_size;

        int64_t n_vec = 0;
        if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
            const uint4 * s4 = (const uint4 *) s;
            uint4       * d4 = (uint4 *) d;
            n_vec = row_size/16;
            int64_t i = i0;
            // several loads in flight
            for (; i + 3*di < n_vec; i += 4*di) {
                const uint4 a0 = __ldcs(&s4[i + 0*di]);
                const uint4 a1 = __ldcs(&s4[i + 1*di]);
                const uint4 a2 = __ldcs(&s4[i + 2*di]);
                const uint4 a3 = __ldcs(&s4[i + 3*di]);
                d4[i + 0*di] = a0;
                d4[i + 1*di] = a1;
                d4[i + 2*di] = a2;
                d4[i + 3*di] = a3;
            }
            for (; i < n_vec; i += di) {
                d4[i] = __ldcs(&s4[i]);
            }
        }
        for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
            d[i] = s[i];
        }
    }
}

template <bool STORE_CS>
static __device__ __forceinline__ void cache_store_u4(uint4 * dst, const uint4 val) {
    if (STORE_CS) {
        __stcs(dst, val);
    } else {
        *dst = val;
    }
}

// Warp-contiguous, 128 B-aligned chunked fill with 2-stage software pipelining (keeps 4x512 B/warp
// continuously in flight over PCIe without burst-and-drain stalls or multi-page strides).
template <bool STORE_CS>
static __global__ void cache_fill_opt(
        const int32_t * fills_ptr, const char * host_ptr, char * dst_ptr, const int n, const int64_t row_size) {
    const int32_t * GGML_CUDA_RESTRICT fills = fills_ptr;
    const char    * GGML_CUDA_RESTRICT host  = host_ptr;
    char          * GGML_CUDA_RESTRICT dst   = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int n_warps = ((int) gridDim.x * (int) blockDim.x) >> 5;
    const int warp_id = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) >> 5;
    const int lane    = threadIdx.x & (WARP_SIZE - 1);
    const int64_t i0  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t di  = (int64_t) gridDim.x  * blockDim.x;

    __shared__ int32_t s_src[CUDA_CACHE_FILL_LIST_CHUNK];
    __shared__ int32_t s_dst[CUDA_CACHE_FILL_LIST_CHUNK];
    __shared__ int     s_n_miss;

    for (int base = 0; base < n; base += CUDA_CACHE_FILL_LIST_CHUNK) {
        const int chunk_end = base + CUDA_CACHE_FILL_LIST_CHUNK < n ? base + CUDA_CACHE_FILL_LIST_CHUNK : n;
        if (threadIdx.x < WARP_SIZE) {
            int count = 0;
            for (int k_base = base; k_base < chunk_end; k_base += WARP_SIZE) {
                const int k = k_base + lane;
                const bool valid = k < chunk_end && fills[n + k] >= 0;
                const unsigned mask = __ballot_sync(0xffffffffu, valid);
                if (mask) {
                    if (valid) {
                        const int pos = count + __popc(mask & ((1u << lane) - 1u));
                        s_src[pos] = fills[n + k];
                        s_dst[pos] = fills[k];
                    }
                    count += __popc(mask);
                }
            }
            if (lane == 0) {
                s_n_miss = count;
            }
        }
        __syncthreads();

        const int n_miss = s_n_miss;
        for (int m = 0; m < n_miss; ++m) {
            const char * s = host + (int64_t) s_src[m] * row_size;
            char       * d = dst  + (int64_t) s_dst[m] * row_size;

            int64_t n_vec = 0;
            if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
                const uint4 * s4 = (const uint4 *) s;
                uint4       * d4 = (uint4 *) d;
                n_vec = row_size >> 4;
                const int64_t n_cl = (n_vec + 7) >> 3;
                const int64_t cl_per_warp = (n_cl + n_warps - 1) / n_warps;
                const int64_t raw_beg = (int64_t) warp_id * cl_per_warp * 8;
                const int64_t raw_end = raw_beg + cl_per_warp * 8;
                const int64_t vec_beg = raw_beg < n_vec ? raw_beg : n_vec;
                const int64_t vec_end = raw_end < n_vec ? raw_end : n_vec;

                constexpr int64_t step = 4 * WARP_SIZE; // 128 uint4 = 2 KiB per wave
                int64_t pos_base = vec_beg;
                if (pos_base + step <= vec_end) {
                    uint4 p0 = __ldcs(&s4[pos_base + lane + 0 * WARP_SIZE]);
                    uint4 p1 = __ldcs(&s4[pos_base + lane + 1 * WARP_SIZE]);
                    uint4 p2 = __ldcs(&s4[pos_base + lane + 2 * WARP_SIZE]);
                    uint4 p3 = __ldcs(&s4[pos_base + lane + 3 * WARP_SIZE]);
                    pos_base += step;
                    for (; pos_base + step <= vec_end; pos_base += step) {
                        const uint4 q0 = __ldcs(&s4[pos_base + lane + 0 * WARP_SIZE]);
                        const uint4 q1 = __ldcs(&s4[pos_base + lane + 1 * WARP_SIZE]);
                        const uint4 q2 = __ldcs(&s4[pos_base + lane + 2 * WARP_SIZE]);
                        const uint4 q3 = __ldcs(&s4[pos_base + lane + 3 * WARP_SIZE]);
                        cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 0 * WARP_SIZE], p0);
                        cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 1 * WARP_SIZE], p1);
                        cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 2 * WARP_SIZE], p2);
                        cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 3 * WARP_SIZE], p3);
                        p0 = q0;
                        p1 = q1;
                        p2 = q2;
                        p3 = q3;
                    }
                    cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 0 * WARP_SIZE], p0);
                    cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 1 * WARP_SIZE], p1);
                    cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 2 * WARP_SIZE], p2);
                    cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 3 * WARP_SIZE], p3);
                }
                for (int64_t pos = pos_base + lane; pos < vec_end; pos += WARP_SIZE) {
                    cache_store_u4<STORE_CS>(&d4[pos], __ldcs(&s4[pos]));
                }
            }
            for (int64_t i = (n_vec << 4) + i0; i < row_size; i += di) {
                d[i] = s[i];
            }
        }
        if (chunk_end < n) {
            __syncthreads();
        }
    }
}

// U3 SP-MoE variant of cache_fill_opt: resolves plane 1 non-negative source IDs against the
// sealed 8-pair staging table during warp 0 compaction, substituting READY VRAM pointers
// and falling back to host on miss or stale key (0 extra registers in inner copy loop -> 0 B spills).
template <bool STORE_CS>
static __global__ void cache_fill_opt_staged(
        const int32_t * fills_ptr, const char * host_ptr, char * dst_ptr,
        const int n, const int64_t row_size,
        const chonk_spmoe_dev_table * staged_tbl,
        const uint32_t generation, const int32_t device, const int32_t group,
        const int32_t phys_il, const int32_t bank, const int32_t type) {
    const int32_t * GGML_CUDA_RESTRICT fills = fills_ptr;
    const char    * GGML_CUDA_RESTRICT host  = host_ptr;
    char          * GGML_CUDA_RESTRICT dst   = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int n_warps = ((int) gridDim.x * (int) blockDim.x) >> 5;
    const int warp_id = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) >> 5;
    const int lane    = threadIdx.x & (WARP_SIZE - 1);
    const int64_t i0  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t di  = (int64_t) gridDim.x  * blockDim.x;

    __shared__ const char * s_src_ptr[CUDA_CACHE_FILL_LIST_CHUNK];
    __shared__ int32_t      s_dst[CUDA_CACHE_FILL_LIST_CHUNK];
    __shared__ int          s_n_miss;

    const int n_staged = staged_tbl ? staged_tbl->n_entries : 0;

    for (int base = 0; base < n; base += CUDA_CACHE_FILL_LIST_CHUNK) {
        const int chunk_end = base + CUDA_CACHE_FILL_LIST_CHUNK < n ? base + CUDA_CACHE_FILL_LIST_CHUNK : n;
        if (threadIdx.x < WARP_SIZE) {
            int count = 0;
            for (int k_base = base; k_base < chunk_end; k_base += WARP_SIZE) {
                const int k = k_base + lane;
                const int32_t src_id = k < chunk_end ? fills[n + k] : -1;
                const bool valid = k < chunk_end && src_id >= 0;
                const unsigned mask = __ballot_sync(0xffffffffu, valid);
                if (mask) {
                    if (valid) {
                        const int pos = count + __popc(mask & ((1u << lane) - 1u));
                        const char * resolved = host + (int64_t) src_id * row_size;
                        for (int j = 0; j < n_staged && j < CHONK_SPMOE_MAX_SLOTS * 2; ++j) {
                            const chonk_spmoe_dev_entry & e = staged_tbl->entries[j];
                            if (e.ready == 1 && e.expert_id == src_id && e.phys_il == phys_il &&
                                    e.bank == bank && e.group == group && e.device == device &&
                                    e.type == type && e.generation == generation && e.dev_ptr != nullptr) {
                                resolved = e.dev_ptr;
                                break;
                            }
                        }
                        s_src_ptr[pos] = resolved;
                        s_dst[pos]     = fills[k];
                    }
                    count += __popc(mask);
                }
            }
            if (lane == 0) {
                s_n_miss = count;
            }
        }
        __syncthreads();

        const int n_miss = s_n_miss;
        for (int m = 0; m < n_miss; ++m) {
            const char * s = s_src_ptr[m];
            char       * d = dst + (int64_t) s_dst[m] * row_size;

            int64_t n_vec = 0;
            if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
                const uint4 * s4 = (const uint4 *) s;
                uint4       * d4 = (uint4 *) d;
                n_vec = row_size >> 4;
                const int64_t n_cl = (n_vec + 7) >> 3;
                const int64_t cl_per_warp = (n_cl + n_warps - 1) / n_warps;
                const int64_t raw_beg = (int64_t) warp_id * cl_per_warp * 8;
                const int64_t raw_end = raw_beg + cl_per_warp * 8;
                const int64_t vec_beg = raw_beg < n_vec ? raw_beg : n_vec;
                const int64_t vec_end = raw_end < n_vec ? raw_end : n_vec;

                constexpr int64_t step = 4 * WARP_SIZE;
                int64_t pos_base = vec_beg;
                if (pos_base + step <= vec_end) {
                    uint4 p0 = __ldcs(&s4[pos_base + lane + 0 * WARP_SIZE]);
                    uint4 p1 = __ldcs(&s4[pos_base + lane + 1 * WARP_SIZE]);
                    uint4 p2 = __ldcs(&s4[pos_base + lane + 2 * WARP_SIZE]);
                    uint4 p3 = __ldcs(&s4[pos_base + lane + 3 * WARP_SIZE]);
                    pos_base += step;
                    for (; pos_base + step <= vec_end; pos_base += step) {
                        const uint4 q0 = __ldcs(&s4[pos_base + lane + 0 * WARP_SIZE]);
                        const uint4 q1 = __ldcs(&s4[pos_base + lane + 1 * WARP_SIZE]);
                        const uint4 q2 = __ldcs(&s4[pos_base + lane + 2 * WARP_SIZE]);
                        const uint4 q3 = __ldcs(&s4[pos_base + lane + 3 * WARP_SIZE]);
                        cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 0 * WARP_SIZE], p0);
                        cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 1 * WARP_SIZE], p1);
                        cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 2 * WARP_SIZE], p2);
                        cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 3 * WARP_SIZE], p3);
                        p0 = q0;
                        p1 = q1;
                        p2 = q2;
                        p3 = q3;
                    }
                    cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 0 * WARP_SIZE], p0);
                    cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 1 * WARP_SIZE], p1);
                    cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 2 * WARP_SIZE], p2);
                    cache_store_u4<STORE_CS>(&d4[pos_base - step + lane + 3 * WARP_SIZE], p3);
                }
                for (int64_t pos = pos_base + lane; pos < vec_end; pos += WARP_SIZE) {
                    cache_store_u4<STORE_CS>(&d4[pos], __ldcs(&s4[pos]));
                }
            }
            for (int64_t i = (n_vec << 4) + i0; i < row_size; i += di) {
                d[i] = s[i];
            }
        }
        if (chunk_end < n) {
            __syncthreads();
        }
    }
}

static __global__ void cache_dma_arm(
        const int32_t * GGML_CUDA_RESTRICT fills_ptr,
        int32_t       * GGML_CUDA_RESTRICT fills_host_dev,
        int32_t       * flag_dev,
        const int n) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        fills_host_dev[i]     = fills_ptr[i];
        fills_host_dev[n + i] = fills_ptr[n + i];
    }
    __syncwarp();
    if (threadIdx.x == 0) {
        *((volatile int32_t *) flag_dev) = 0;
    }
    __threadfence_system();
}

static void CUDART_CB cache_dma_wake_cb(void * data) {
    auto * d  = static_cast<ggml_cuda_internal_async::dma_state::dma_desc *>(data);
    auto * ds = d->owner;
    uint64_t tail = ds->q_tail.load(std::memory_order_relaxed);
    while (tail - ds->q_head.load(std::memory_order_acquire) >= CUDA_CACHE_DMA_RING_CAP) {
        ggml_cuda_internal_async::dma_state::cpu_relax();
    }
    ds->ring[tail & (CUDA_CACHE_DMA_RING_CAP - 1)] = d;
    ds->q_tail.store(tail + 1, std::memory_order_release);
}

static __global__ void cache_dma_wait(const int32_t * flag_dev) {
    if (threadIdx.x == 0) {
        while (true) {
            int32_t v;
#if __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(flag_dev) : "memory");
            if (v != 0) {
                if (v < 0) {
                    __trap(); // DMA worker reported a CUDA error; fail closed instead of reading stale rows
                }
                break;
            }
            __nanosleep(250);
#else
            v = *((const volatile int32_t *) flag_dev);
            if (v != 0) {
                if (v < 0) {
                    __trap(); // DMA worker reported a CUDA error; fail closed instead of reading stale rows
                }
                break;
            }
#endif
        }
    }
}

// ggml_internal_cache_fill: copy rows from host memory to rows of a tensor
// args: fills I32 [n, 2 or more]: the row of the tensor, then the row of the host memory to copy there, -1 for none
//       rows  any type, the rows are the slices of dimension dim
// params: address of the host memory (int64), dim
// the result is fills, in place: a node that reads the copied rows takes their rows from the result, so that it follows the copy
static const char * ggml_cuda_internal_cache_fill_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (const char *) (intptr_t) addr;
}

// true if the device reads and writes the host memory at its host address
static bool ggml_cuda_internal_host_mapped(const void * ptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.devicePointer == ptr;
}

// Accept decimal digits only. Saturate as we parse so even an arbitrarily long value cannot overflow.
static int cache_parse_fill_ctas(const char * value) {
    int count = 0;
    for (; *value; ++value) {
        if (*value < '0' || *value > '9') {
            return CUDA_CACHE_FILL_BLOCKS;
        }
        count = std::min(64, count*10 + (*value - '0'));
    }
    return std::max(2, count);
}

static int cache_fill_ctas() {
    static const int count = []() {
        const char * env = std::getenv("LLAMA_MOE_CACHE_FILL_CTAS");
        if (!env) {
            return CUDA_CACHE_FILL_BLOCKS;
        }
        const int blocks = cache_parse_fill_ctas(env);
        GGML_LOG_INFO("ggml_cuda: LLAMA_MOE_CACHE_FILL_CTAS=%d (effective)\n", blocks);
        return blocks;
    }();
    return count;
}

void ggml_cuda_internal_fill_config(bool & fill_opt, bool & fill_prio, int & fill_ctas) {
    fill_opt  = cache_fill_opt_enabled();
    fill_prio = cache_fill_prio_enabled();
    fill_ctas = cache_fill_ctas();
}

// ============================================================================
// Hobbit Asymmetric Hot-MXFP4 / Cold-Compact Unpack-on-Fill Kernels (Wave-2 #4)
// Exact palette tables emitted by sim_soft_topk_and_mxfp3.py (656 B total __constant__).
// Zero floating-point math, zero rescaling: writes valid block_mxfp4 (17 B / 32)
// directly into existing VRAM cache bank slots.
// ============================================================================
static __constant__ uint8_t k_hobbit_r7p32[32][7] = {
    { 15, 13, 11,  0,  3,  5,  7 }, { 14, 11,  9,  0,  1,  3,  6 },
    { 14, 13, 11,  0,  3,  5,  6 }, { 15, 14, 11,  0,  3,  6,  7 },
    { 15, 12,  9,  0,  1,  4,  7 }, { 13, 12,  9,  0,  1,  4,  5 },
    { 14, 10,  9,  0,  1,  2,  6 }, { 15, 10,  9,  0,  1,  2,  7 },
    { 13, 11, 10,  0,  2,  3,  5 }, { 14, 12,  9,  0,  1,  4,  6 },
    { 15, 13, 10,  0,  2,  5,  7 }, { 13, 11,  9,  0,  1,  3,  5 },
    { 15, 11,  9,  0,  1,  3,  7 }, { 14, 12, 10,  0,  2,  4,  6 },
    { 15, 12, 10,  0,  2,  4,  7 }, { 13, 10,  9,  0,  1,  2,  5 },
    { 15, 14, 10,  0,  2,  6,  7 }, { 13, 12, 10,  0,  2,  4,  5 },
    { 15, 13,  9,  0,  1,  5,  7 }, { 14, 11, 10,  0,  2,  3,  6 },
    { 15, 13, 12,  0,  4,  5,  7 }, { 15, 14, 13,  0,  5,  6,  7 },
    { 15, 11, 10,  0,  2,  3,  7 }, { 14, 13, 10,  0,  2,  5,  6 },
    { 15, 14, 12,  0,  4,  6,  7 }, { 13, 12, 11,  0,  3,  4,  5 },
    { 14, 13,  9,  0,  1,  5,  6 }, { 14, 12, 11,  0,  3,  4,  6 },
    { 14, 13, 12,  0,  4,  5,  6 }, { 15, 14,  9,  0,  1,  6,  7 },
    { 15, 12, 11,  0,  3,  4,  7 }, { 11, 10,  9,  0,  1,  2,  3 },
};

static __constant__ uint8_t k_hobbit_r6p16[16][6] = {
    { 14, 11,  0,  3,  6,  7 }, { 15, 13, 11,  0,  3,  5 },
    { 15, 13, 10,  2,  5,  7 }, { 13, 11,  0,  3,  5,  7 },
    { 14, 11,  9,  1,  3,  6 }, { 13, 11,  0,  3,  5,  6 },
    { 15, 14, 11,  0,  3,  6 }, { 15, 12,  9,  1,  4,  7 },
    { 14, 12,  9,  0,  1,  4 }, { 12,  9,  0,  1,  4,  6 },
    { 14, 13, 11,  0,  3,  5 }, { 12,  9,  0,  1,  4,  7 },
    { 15, 12,  9,  0,  1,  4 }, { 15, 14, 10,  2,  6,  7 },
    { 15, 13,  9,  1,  5,  7 }, { 13, 12,  9,  1,  4,  5 },
};

static __constant__ uint8_t k_hobbit_r5p16[16][5] = {
    { 14, 11,  0,  3,  6 }, { 15, 11,  0,  3,  7 },
    { 15, 13,  0,  5,  7 }, { 13, 11,  0,  3,  5 },
    { 15, 12,  0,  4,  7 }, { 14,  9,  0,  1,  6 },
    { 14, 10,  0,  2,  6 }, { 15,  9,  0,  1,  7 },
    { 13,  9,  0,  1,  5 }, { 13, 10,  0,  2,  5 },
    { 15, 10,  0,  2,  7 }, { 15, 14,  0,  6,  7 },
    { 14, 12,  0,  4,  6 }, { 12,  9,  0,  1,  4 },
    { 13, 12,  0,  4,  5 }, { 14, 13,  0,  5,  6 },
};

static __constant__ uint8_t k_hobbit_4p64[64][4] = {
    { 14, 10,  2,  6 }, { 11,  0,  3,  6 }, { 14, 11,  0,  3 }, { 12,  0,  3,  7 },
    { 15, 11,  0,  4 }, { 13,  9,  1,  5 }, { 15, 11,  3,  7 }, { 15, 12,  0,  5 },
    { 13,  0,  4,  7 }, { 15, 11,  0,  3 }, { 11,  0,  3,  7 }, { 14,  0,  5,  7 },
    { 13, 10,  2,  5 }, { 12,  0,  5,  7 }, { 15, 13,  0,  4 }, { 15, 13,  0,  6 },
    { 15, 10,  2,  7 }, { 12,  0,  4,  6 }, { 14, 11,  3,  6 }, { 15, 11,  0,  5 },
    { 14, 12,  0,  4 }, { 13,  0,  5,  7 }, {  9,  0,  1,  6 }, { 12,  0,  4,  7 },
    { 13,  0,  3,  7 }, { 11,  0,  3,  5 }, { 15, 13,  0,  5 }, { 15, 12,  0,  4 },
    { 14,  9,  0,  1 }, { 14,  0,  4,  7 }, { 13, 11,  0,  3 }, { 15,  9,  0,  1 },
    {  9,  0,  1,  7 }, { 15, 12,  0,  6 }, { 14,  9,  1,  6 }, { 11,  0,  5,  7 },
    { 14, 10,  0,  2 }, { 15, 12,  0,  3 }, { 10,  0,  2,  6 }, { 15, 13,  0,  3 },
    { 11,  0,  2,  7 }, { 13, 12,  0,  4 }, { 11,  0,  4,  7 }, { 15, 11,  0,  2 },
    { 15, 11,  0,  6 }, { 15, 12,  4,  7 }, { 14,  0,  3,  7 }, { 13, 11,  3,  5 },
    { 10,  0,  3,  7 }, { 15, 10,  0,  3 }, { 15, 12,  0,  7 }, { 12,  0,  4,  5 },
    { 11,  0,  1,  7 }, { 12,  9,  1,  4 }, { 15,  0,  5,  7 }, { 15, 13,  0,  7 },
    {  9,  0,  3,  7 }, { 15,  9,  0,  3 }, { 15,  9,  1,  7 }, { 15, 11,  0,  1 },
    {  9,  0,  1,  5 }, { 15, 13,  5,  7 }, { 14,  0,  6,  7 }, { 12,  0,  2,  7 },
};

static __device__ __forceinline__ uint32_t hobbit_load_u32_le(const uint8_t * s) {
    return (uint32_t) s[0] | ((uint32_t) s[1] << 8) | ((uint32_t) s[2] << 16) | ((uint32_t) s[3] << 24);
}

static __device__ __forceinline__ uint64_t hobbit_load_u64_le(const uint8_t * s) {
    return (uint64_t) hobbit_load_u32_le(s) | ((uint64_t) hobbit_load_u32_le(s + 4) << 32);
}

template <int FMT>
static __device__ __forceinline__ void hobbit_unpack_block(const uint8_t * s, uint8_t * out) {
    out[0] = s[0]; // exact E8M0 scale byte
    uint8_t nib[32];
    if constexpr (FMT == 1) {
        // R7P32: 13 B / 32 (radix-7: 11 + 11 + 10 digits + 5-bit palette index)
        const uint32_t w0 = hobbit_load_u32_le(s + 1);
        const uint32_t w1 = hobbit_load_u32_le(s + 5);
        const uint32_t w2 = hobbit_load_u32_le(s + 9);
        const uint32_t p  = ((w0 >> 31) & 1u) | (((w1 >> 31) & 1u) << 1) | (((w2 >> 29) & 7u) << 2);
        const uint8_t * pal = k_hobbit_r7p32[p];
        uint32_t u0 = w0 & 0x7fffffffu;
        uint32_t u1 = w1 & 0x7fffffffu;
        uint32_t u2 = w2 & 0x1fffffffu;
#pragma unroll
        for (int j = 0; j < 11; ++j) { nib[j]      = pal[u0 % 7u]; u0 /= 7u; }
#pragma unroll
        for (int j = 0; j < 11; ++j) { nib[11 + j] = pal[u1 % 7u]; u1 /= 7u; }
#pragma unroll
        for (int j = 0; j < 10; ++j) { nib[22 + j] = pal[u2 % 7u]; u2 /= 7u; }
    } else if constexpr (FMT == 2) {
        // R6P16: 12 B / 32 (radix-6: 11 + 11 + 10 digits in 84 bits + 4-bit palette index)
        const uint64_t lo = hobbit_load_u64_le(s + 1);
        const uint32_t hi = (uint32_t) s[9] | ((uint32_t) s[10] << 8) | ((uint32_t) s[11] << 16);
        const uint32_t p  = (hi >> 20) & 0x0fu;
        const uint8_t * pal = k_hobbit_r6p16[p];
        uint32_t u0 = (uint32_t) (lo & 0x1fffffffull);
        uint32_t u1 = (uint32_t) ((lo >> 29) & 0x1fffffffull);
        uint32_t u2 = (uint32_t) ((lo >> 58) | ((uint64_t) (hi & 0x000fffffu) << 6));
#pragma unroll
        for (int j = 0; j < 11; ++j) { nib[j]      = pal[u0 % 6u]; u0 /= 6u; }
#pragma unroll
        for (int j = 0; j < 11; ++j) { nib[11 + j] = pal[u1 % 6u]; u1 /= 6u; }
#pragma unroll
        for (int j = 0; j < 10; ++j) { nib[22 + j] = pal[u2 % 6u]; u2 /= 6u; }
    } else if constexpr (FMT == 3) {
        // R5P16: 11 B / 32 (radix-5: 13 + 13 + 6 digits in 76 bits + 4-bit palette index)
        const uint64_t lo = hobbit_load_u64_le(s + 1);
        const uint32_t hi = (uint32_t) s[9] | ((uint32_t) s[10] << 8);
        const uint32_t p  = (hi >> 12) & 0x0fu;
        const uint8_t * pal = k_hobbit_r5p16[p];
        uint32_t u0 = (uint32_t) (lo & 0x7fffffffull);
        uint32_t u1 = (uint32_t) ((lo >> 31) & 0x7fffffffull);
        uint32_t u2 = (uint32_t) ((lo >> 62) | ((uint64_t) (hi & 0x0fffu) << 2));
#pragma unroll
        for (int j = 0; j < 13; ++j) { nib[j]      = pal[u0 % 5u]; u0 /= 5u; }
#pragma unroll
        for (int j = 0; j < 13; ++j) { nib[13 + j] = pal[u1 % 5u]; u1 /= 5u; }
#pragma unroll
        for (int j = 0; j < 6;  ++j) { nib[26 + j] = pal[u2 % 5u]; u2 /= 5u; }
    } else if constexpr (FMT == 4) {
        // 2BP64: 10 B / 32 (1 B E8M0 + 1 B palette id + 8 B of 32 x 2-bit codes)
        const uint8_t * pal = k_hobbit_4p64[s[1] & 0x3fu];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t q = s[2 + j];
            nib[4 * j + 0] = pal[(q >> 0) & 3u];
            nib[4 * j + 1] = pal[(q >> 2) & 3u];
            nib[4 * j + 2] = pal[(q >> 4) & 3u];
            nib[4 * j + 3] = pal[(q >> 6) & 3u];
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        out[1 + j] = (uint8_t) (nib[j] | (nib[j + 16] << 4));
    }
}

// Warp-cooperative PCIe __ldcs compact read -> shared-memory integer unpack -> aligned uint4 GDDR6X store.
// Hot experts (cold_idx[src_row] < 0) copy lossless MXFP4 via the exact uint4 __ldcs path.
template <int FMT, int BLOCK_BYTES>
static __global__ void cache_fill_dequant_cold(
        const int32_t * fills_ptr, const char * hot_ptr, const char * cold_ptr, const int32_t * cold_idx_ptr,
        char * dst_ptr, const int n, const int64_t row_size, const int64_t n_blocks) {
    const int32_t * GGML_CUDA_RESTRICT fills    = fills_ptr;
    const char    * GGML_CUDA_RESTRICT hot      = hot_ptr;
    const char    * GGML_CUDA_RESTRICT cold     = cold_ptr;
    const int32_t * GGML_CUDA_RESTRICT cold_idx = cold_idx_ptr;
    char          * GGML_CUDA_RESTRICT dst      = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    constexpr int WARPS_PER_CTA = CUDA_CACHE_BLOCK_SIZE / WARP_SIZE;
    constexpr int TILE_BLOCKS   = WARP_SIZE;
    constexpr int BATCH_TILES   = 4;
    constexpr int BATCH_BLOCKS  = TILE_BLOCKS * BATCH_TILES;
    constexpr int TILE_IN_BYTES = TILE_BLOCKS * BLOCK_BYTES;
    constexpr int BATCH_IN_BYTES = BATCH_BLOCKS * BLOCK_BYTES;
    constexpr int OUT_BYTES     = TILE_BLOCKS * 17;
    constexpr int BATCH_IN_U4   = BATCH_IN_BYTES / 16;
    constexpr int OUT_U4        = OUT_BYTES / 16;
    static_assert(TILE_IN_BYTES % 32 == 0 && BATCH_IN_BYTES % 128 == 0 && OUT_BYTES % 32 == 0,
        "tile bytes must stay aligned for vectorized PCIe bursts");

    // 4-tile staged PCIe burst per warp (1.28-1.66 KiB/warp -> 40-53 KiB in flight at 4 CTAs)
    __shared__ __align__(16) uint8_t s_in[WARPS_PER_CTA][BATCH_IN_BYTES];
    __shared__ __align__(16) uint8_t s_out[WARPS_PER_CTA][OUT_BYTES];

    const int lane = threadIdx.x % WARP_SIZE;
    int first = 0;
    while (true) {
        const int k = first + lane;
        const unsigned mask = __ballot_sync(0xffffffffu, k < n && fills[n + k] >= 0);
        if (mask) {
            first += __ffs(mask) - 1;
            break;
        }
        first += WARP_SIZE;
        if (first >= n) {
            return;
        }
    }

    const int64_t i0       = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di       = (int64_t) gridDim.x*blockDim.x;
    const int     warp_loc = threadIdx.x / WARP_SIZE;
    const int64_t warp_id  = (int64_t) blockIdx.x * WARPS_PER_CTA + warp_loc;
    const int64_t n_warps  = (int64_t) gridDim.x * WARPS_PER_CTA;
    const int64_t cold_row_size = n_blocks * BLOCK_BYTES;
    const int64_t n_blocks_aligned = n_blocks & ~(int64_t) (BATCH_BLOCKS - 1);

    for (int k = first; k < n; ++k) {
        const int32_t src_row = fills[n + k];
        if (src_row < 0) {
            continue;
        }
        char * d = dst + (int64_t) fills[k] * row_size;
        const int32_t c_row = (cold_idx != nullptr) ? cold_idx[src_row] : src_row;
        if (c_row < 0) {
            // Hot lossless MXFP4 expert: exact original __ldcs uint4 copy
            const char * s = hot + (int64_t) src_row * row_size;
            int64_t n_vec = 0;
            if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
                const uint4 * s4 = (const uint4 *) s;
                uint4       * d4 = (uint4 *) d;
                n_vec = row_size / 16;
                int64_t i = i0;
                for (; i + 3*di < n_vec; i += 4*di) {
                    const uint4 a0 = __ldcs(&s4[i + 0*di]);
                    const uint4 a1 = __ldcs(&s4[i + 1*di]);
                    const uint4 a2 = __ldcs(&s4[i + 2*di]);
                    const uint4 a3 = __ldcs(&s4[i + 3*di]);
                    d4[i + 0*di] = a0;
                    d4[i + 1*di] = a1;
                    d4[i + 2*di] = a2;
                    d4[i + 3*di] = a3;
                }
                for (; i < n_vec; i += di) {
                    d4[i] = __ldcs(&s4[i]);
                }
            }
            for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
                d[i] = s[i];
            }
            continue;
        }

        // Cold compact expert: 4-tile pipelined uint4 PCIe burst -> register unpack -> aligned uint4 HBM write
        const uint8_t * c_src = (const uint8_t *) (cold + (int64_t) c_row * cold_row_size);
        const bool fast_aligned = ((((uintptr_t) c_src | (uintptr_t) d) & 15) == 0) && ((cold_row_size & 15) == 0);
        if (fast_aligned) {
            uint4 * sin_u4 = (uint4 *) s_in[warp_loc];
            const uint4 * sout_u4 = (const uint4 *) s_out[warp_loc];
            for (int64_t b0 = warp_id * BATCH_BLOCKS; b0 < n_blocks_aligned; b0 += n_warps * BATCH_BLOCKS) {
                const uint4 * src_u4 = (const uint4 *) (c_src + b0 * BLOCK_BYTES);
                // Issue all 3-4 uint4 PCIe loads per lane into registers before draining to shared memory
                constexpr int MAX_REGS = (BATCH_IN_U4 + WARP_SIZE - 1) / WARP_SIZE;
                uint4 regs[MAX_REGS];
#pragma unroll
                for (int r = 0; r < MAX_REGS; ++r) {
                    const int t = lane + r * WARP_SIZE;
                    if (t < BATCH_IN_U4) {
                        regs[r] = __ldcs(&src_u4[t]);
                    }
                }
#pragma unroll
                for (int r = 0; r < MAX_REGS; ++r) {
                    const int t = lane + r * WARP_SIZE;
                    if (t < BATCH_IN_U4) {
                        sin_u4[t] = regs[r];
                    }
                }
                __syncwarp();
#pragma unroll
                for (int tb = 0; tb < BATCH_TILES; ++tb) {
                    const int64_t bt = b0 + tb * TILE_BLOCKS;
                    hobbit_unpack_block<FMT>(
                        s_in[warp_loc] + tb * TILE_IN_BYTES + lane * BLOCK_BYTES,
                        s_out[warp_loc] + lane * 17);
                    __syncwarp();
                    uint4 * dst_u4 = (uint4 *) (d + bt * 17);
                    for (int t = lane; t < OUT_U4; t += WARP_SIZE) {
                        dst_u4[t] = sout_u4[t];
                    }
                    __syncwarp();
                }
            }
            for (int64_t b = n_blocks_aligned + i0; b < n_blocks; b += di) {
                uint8_t tmp[17];
                hobbit_unpack_block<FMT>(c_src + b * BLOCK_BYTES, tmp);
                for (int j = 0; j < 17; ++j) {
                    d[b * 17 + j] = (char) tmp[j];
                }
            }
        } else {
            for (int64_t b = i0; b < n_blocks; b += di) {
                uint8_t tmp[17];
                hobbit_unpack_block<FMT>(c_src + b * BLOCK_BYTES, tmp);
                for (int j = 0; j < 17; ++j) {
                    d[b * 17 + j] = (char) tmp[j];
                }
            }
        }
    }
}

static const char * ggml_cuda_internal_cache_fill_cold_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 3], sizeof(addr));
    return (const char *) (intptr_t) addr;
}

static bool ggml_cuda_internal_cache_fill_supported(const ggml_tensor * op) {
    (void) cache_fill_ctas(); // initialize once during cache setup, before graph capture
    (void) cache_fill_opt_enabled();
    (void) cache_fill_store_cs_enabled();
    (void) cache_fill_prio_enabled();
    (void) cache_fill_dma_enabled();
    const ggml_tensor * fills    = op->src[0];
    const ggml_tensor * rows     = op->src[1];
    const ggml_tensor * cold_idx = op->src[2];
    const int32_t       dim      = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int32_t       cold_fmt = op->op_params[GGML_INTERNAL_OP_PARAMS + 5];

    if (fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < 2 ||
            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
        return false;
    }

    // the device must be able to read the host memory at its host address, a graph that is only measured has none
    const char * host = ggml_cuda_internal_cache_fill_host(op);
    // the host weight has the rows of all the experts, not only of the cached ones: check that its end is visible as well
    const size_t host_size = (size_t) ggml_moe_cache_fill_n_expert(op)*rows->nb[dim];
    if (host != nullptr && !ggml_moe_cache_host_range_mapped(host, host_size, ggml_cuda_internal_host_mapped)) {
        GGML_LOG_WARN("supports_in_graph: cache_fill reason=host_mapped (expert host address not device-visible)\n");
        return false;
    }

    if (cold_fmt != 0) {
        const char *  cold_host = ggml_cuda_internal_cache_fill_cold_host(op);
        const int32_t n_blocks  = op->op_params[GGML_INTERNAL_OP_PARAMS + 6];
        if (cold_fmt == chonk_crans32::format && (dim != 2 || cold_idx != nullptr ||
                n_blocks % chonk_crans32::blocks || (uintptr_t(cold_host) & 15) || (uintptr_t(rows->data) & 15))) {
            return false;
        }
        if (cold_fmt < 1 || cold_fmt > chonk_crans32::format || rows->type != GGML_TYPE_MXFP4 ||
                n_blocks <= 0 || (int64_t) rows->nb[dim] != (int64_t) n_blocks * 17) {
            return false;
        }
        if (cold_host == nullptr || !ggml_cuda_internal_host_mapped(cold_host)) {
            GGML_LOG_WARN("supports_in_graph: cache_fill reason=host_mapped (cold weight address not device-visible)\n");
            return false;
        }
        if (cold_idx != nullptr && (cold_idx->type != GGML_TYPE_I32 || !ggml_is_contiguous(cold_idx) || cold_idx->ne[0] <= 0)) {
            return false;
        }
    }
    return true;
}

static bool cache_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a->buffer == b->buffer && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// stream dst waits for the work that stream src got so far
static void cache_stream_wait(ggml_cuda_internal_async & as, cudaStream_t dst, cudaStream_t src) {
    if (as.event == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event, src));
    CUDA_CHECK(cudaStreamWaitEvent(dst, as.event, 0));
}

static cudaStream_t cache_side_stream(ggml_cuda_internal_async & as, const int i) {
    if (as.streams[i] == nullptr) {
        if (i < CUDA_CACHE_FILL_STREAMS && cache_fill_prio_enabled()) {
            int least = 0, greatest = 0;
            if (cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess) {
                CUDA_CHECK(cudaStreamCreateWithPriority(&as.streams[i], cudaStreamNonBlocking, greatest));
                return as.streams[i];
            }
            (void) cudaGetLastError();
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&as.streams[i], cudaStreamNonBlocking));
    }
    return as.streams[i];
}

static bool cache_split_join_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_MOE_CACHE_SPLIT_JOIN");
        return env == nullptr || *env == '\0' || strcmp(env, "0") != 0;
    }();
    return enabled;
}

// --- Opt-in graph-safe %globaltimer ring for LLAMA_CHONK_PROFILE=1 ---
// All kernels are skipped unless ctx.internal_async->prof.active is true.
static __device__ __forceinline__ uint64_t chonk_globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

struct chonk_site_batch {
    int32_t ids[4];
    int32_t n;
    int32_t join_kind;
};

static __global__ void chonk_prof_fill_fork(
        ggml_cuda_chonk_fill_event * ring,
        unsigned long long * head,
        const unsigned long long * last_read,
        unsigned long long * overflows,
        uint64_t * pending_idx,
        const uint32_t cap,
        const int32_t site_id,
        const int32_t il,
        const int32_t bank_idx,
        const int32_t n_max,
        const int32_t stream_idx) {
    const uint64_t lr = (uint64_t) *((const volatile unsigned long long *) last_read);
    unsigned long long cur = *head;
    uint64_t idx = 0;
    for (;;) {
        if ((uint64_t) cur - lr >= (uint64_t) cap) {
            atomicAdd(overflows, 1ULL);
            pending_idx[site_id] = UINT64_MAX;
            return;
        }
        const unsigned long long prev = atomicCAS(head, cur, cur + 1ULL);
        if (prev == cur) {
            idx = (uint64_t) cur;
            break;
        }
        cur = prev;
    }
    pending_idx[site_id] = idx;
    ggml_cuda_chonk_fill_event & e = ring[idx & ((uint64_t) cap - 1ULL)];
    e.seq              = idx;
    e.t_fork           = chonk_globaltimer();
    e.t_fill_start     = 0;
    e.t_fill_end       = 0;
    e.t_consumer_ready = 0;
    e.t_join_done      = 0;
    e.bytes            = 0;
    e.il               = il;
    e.bank_idx         = bank_idx;
    e.n_copied         = 0;
    e.n_max            = n_max;
    e.stream_idx       = stream_idx;
    e.join_kind        = 0;
}

static __global__ void chonk_prof_fill_begin(
        ggml_cuda_chonk_fill_event * ring,
        const uint64_t * pending_idx,
        const uint32_t cap,
        const int32_t site_id) {
    const uint64_t idx = pending_idx[site_id];
    if (idx == UINT64_MAX) {
        return;
    }
    ring[idx & ((uint64_t) cap - 1ULL)].t_fill_start = chonk_globaltimer();
}

static __global__ void chonk_prof_fill_end(
        ggml_cuda_chonk_fill_event * ring,
        const uint64_t * pending_idx,
        const uint32_t cap,
        const int32_t site_id,
        const int32_t * fills,
        const int32_t n,
        const uint64_t row_size) {
    const uint64_t t_end = threadIdx.x == 0 ? chonk_globaltimer() : 0;
    const uint64_t idx   = pending_idx[site_id];
    if (idx == UINT64_MAX) {
        return;
    }
    int32_t n_copied = 0;
    for (int32_t base = 0; base < n; base += WARP_SIZE) {
        const int32_t k = base + (int32_t) threadIdx.x;
        const unsigned mask = __ballot_sync(0xffffffffu, k < n && fills[n + k] >= 0);
        n_copied += __popc(mask);
    }
    if (threadIdx.x == 0) {
        ggml_cuda_chonk_fill_event & e = ring[idx & ((uint64_t) cap - 1ULL)];
        e.t_fill_end = t_end;
        e.n_copied   = n_copied;
        e.bytes      = (uint64_t) n_copied * row_size;
    }
}

static __global__ void chonk_prof_join_ready(
        ggml_cuda_chonk_fill_event * ring,
        const uint64_t * pending_idx,
        const uint32_t cap,
        const chonk_site_batch batch) {
    const uint64_t t = chonk_globaltimer();
    for (int32_t i = 0; i < batch.n; ++i) {
        const int32_t site = batch.ids[i];
        const uint64_t idx = pending_idx[site];
        if (idx == UINT64_MAX) {
            continue;
        }
        ggml_cuda_chonk_fill_event & e = ring[idx & ((uint64_t) cap - 1ULL)];
        e.t_consumer_ready = t;
        e.join_kind        = batch.join_kind;
    }
}

static __global__ void chonk_prof_join_done(
        ggml_cuda_chonk_fill_event * ring,
        const uint64_t * pending_idx,
        const uint32_t cap,
        const chonk_site_batch batch) {
    const uint64_t t = chonk_globaltimer();
    for (int32_t i = 0; i < batch.n; ++i) {
        const int32_t site = batch.ids[i];
        const uint64_t idx = pending_idx[site];
        if (idx == UINT64_MAX) {
            continue;
        }
        ring[idx & ((uint64_t) cap - 1ULL)].t_join_done = t;
    }
}

static bool chonk_prof_ring_ensure(ggml_cuda_internal_async::prof_ring_state & prof, cudaStream_t stream) {
    if (!prof.enabled) {
        return false;
    }
    if (prof.active) {
        return true;
    }
    if (prof.init_attempted) {
        return false;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }
    prof.init_attempted = true;
    const size_t ring_bytes    = (size_t) prof.cap * sizeof(ggml_cuda_chonk_fill_event);
    const size_t pending_bytes = (size_t) prof.max_sites * sizeof(uint64_t);
    bool ok = cudaMalloc(&prof.d_ring, ring_bytes) == cudaSuccess &&
              cudaMalloc(&prof.d_head, sizeof(unsigned long long)) == cudaSuccess &&
              cudaMalloc(&prof.d_last_read, sizeof(unsigned long long)) == cudaSuccess &&
              cudaMalloc(&prof.d_overflows, sizeof(unsigned long long)) == cudaSuccess &&
              cudaMalloc(&prof.d_pending_idx, pending_bytes) == cudaSuccess;
    if (ok) {
        ok = cudaMemsetAsync(prof.d_ring, 0, ring_bytes, stream) == cudaSuccess &&
             cudaMemsetAsync(prof.d_head, 0, sizeof(unsigned long long), stream) == cudaSuccess &&
             cudaMemsetAsync(prof.d_last_read, 0, sizeof(unsigned long long), stream) == cudaSuccess &&
             cudaMemsetAsync(prof.d_overflows, 0, sizeof(unsigned long long), stream) == cudaSuccess &&
             cudaMemsetAsync(prof.d_pending_idx, 0xff, pending_bytes, stream) == cudaSuccess;
    }
    if (!ok) {
        (void) cudaGetLastError();
        if (prof.d_ring)        { (void) cudaFree(prof.d_ring);        prof.d_ring = nullptr; }
        if (prof.d_head)        { (void) cudaFree(prof.d_head);        prof.d_head = nullptr; }
        if (prof.d_last_read)   { (void) cudaFree(prof.d_last_read);   prof.d_last_read = nullptr; }
        if (prof.d_overflows)   { (void) cudaFree(prof.d_overflows);   prof.d_overflows = nullptr; }
        if (prof.d_pending_idx) { (void) cudaFree(prof.d_pending_idx); prof.d_pending_idx = nullptr; }
        return false;
    }
    prof.active = true;
    return true;
}

static void chonk_prof_record_join_batch(cudaStream_t stream, ggml_cuda_internal_async::prof_ring_state & prof,
        const int32_t * sites, int32_t count, int32_t join_kind, bool is_done) {
    for (int32_t off = 0; off < count; off += 4) {
        chonk_site_batch b = {};
        b.n = std::min<int32_t>(4, count - off);
        b.join_kind = join_kind;
        for (int32_t i = 0; i < b.n; ++i) {
            b.ids[i] = sites[off + i];
        }
        const ggml_cuda_kernel_launch_params lp(dim3(1), dim3(1), 0, stream);
        if (is_done) {
            ggml_cuda_kernel_launch(chonk_prof_join_done, lp, prof.d_ring, prof.d_pending_idx, prof.cap, b);
        } else {
            ggml_cuda_kernel_launch(chonk_prof_join_ready, lp, prof.d_ring, prof.d_pending_idx, prof.cap, b);
        }
    }
}

static bool cache_is_fill(const ggml_tensor * node) {
    const char * id = ggml_internal_op_id(node);
    return id != nullptr && strcmp(id, "ggml_internal_cache_fill") == 0;
}

static const ggml_tensor * cache_fill_unwrap(const ggml_tensor * src) {
    if (ggml_cuda_is_view_or_noop(src) || cache_is_fill(src)) {
        return src->src[0];
    }
    return nullptr;
}

static bool cache_node_depends_on_fill(const ggml_tensor * node, const ggml_tensor * fill_op) {
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = cache_fill_unwrap(src)) {
            if (src == fill_op) {
                return true;
            }
        }
    }
    return false;
}

static bool cache_node_reads_rows(const ggml_tensor * node, const ggml_tensor * rows) {
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (cache_overlap(src, rows)) {
                return true;
            }
        }
    }
    return false;
}

static int cache_pick_fill_stream(ggml_cuda_internal_async & as) {
    for (int s = 0; s < CUDA_CACHE_FILL_STREAMS; ++s) {
        bool busy = false;
        for (const auto & f : as.fills) {
            if (f.stream == s) {
                busy = true;
                break;
            }
        }
        if (!busy) {
            return s;
        }
    }
    const int s = as.fill_next % CUDA_CACHE_FILL_STREAMS;
    as.fill_next = (as.fill_next + 1) % CUDA_CACHE_FILL_STREAMS;
    return s;
}

static void cache_join_fill_at(ggml_backend_cuda_context & ctx, size_t idx, int32_t join_kind) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const int stream_idx    = as.fills[idx].stream;
    const int32_t prof_site = as.fills[idx].prof_site;
    if (as.prof.active && prof_site >= 0) {
        chonk_prof_record_join_batch(ctx.stream(), as.prof, &prof_site, 1, join_kind, false);
    }
    cache_stream_wait(as, ctx.stream(), as.streams[stream_idx]);
    if (as.prof.active && prof_site >= 0) {
        chonk_prof_record_join_batch(ctx.stream(), as.prof, &prof_site, 1, join_kind, true);
    }
    as.fills.erase(as.fills.begin() + idx);
}

// Per-tensor split-join: wait only on open fills whose destination rows are read by node
// (e.g. join up_exps before mul_mat_id(up) while down_exps continues streaming on its side stream).
static bool cache_join_fill_for(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    bool joined = false;
    for (size_t i = 0; i < as.fills.size(); ) {
        if (cache_node_depends_on_fill(node, as.fills[i].op) &&
                cache_node_reads_rows(node, as.fills[i].rows)) {
            cache_join_fill_at(ctx, i, 1);
            joined = true;
        } else {
            ++i;
        }
    }
    return joined;
}

static void cache_join_fills(ggml_backend_cuda_context & ctx, int32_t join_kind) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    int32_t sites[16];
    int32_t n_sites = 0;
    if (as.prof.active) {
        for (const auto & f : as.fills) {
            if (f.prof_site >= 0 && n_sites < 16) {
                sites[n_sites++] = f.prof_site;
            }
        }
        if (n_sites > 0) {
            chonk_prof_record_join_batch(ctx.stream(), as.prof, sites, n_sites, join_kind, false);
        }
    }
    bool waited[CUDA_CACHE_FILL_STREAMS] = {};
    for (const auto & f : as.fills) {
        if (f.stream >= 0 && f.stream < CUDA_CACHE_FILL_STREAMS && !waited[f.stream]) {
            cache_stream_wait(as, ctx.stream(), as.streams[f.stream]);
            waited[f.stream] = true;
        }
    }
    if (n_sites > 0) {
        chonk_prof_record_join_batch(ctx.stream(), as.prof, sites, n_sites, join_kind, true);
    }
    as.fills.clear();
}

// the copies run on side streams next to the nodes after them, until a node takes the result of one of them:
// the cached rows are read while the missing ones are copied, and the copies of a layer run next to each other
static void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const char        * host = ggml_cuda_internal_cache_fill_host(dst);
    GGML_ASSERT(host != nullptr);

    // a copy to the rows of an open copy runs after it
    for (size_t i = 0; i < as.fills.size(); ) {
        if (cache_overlap(as.fills[i].rows, rows)) {
            if (cache_split_join_enabled()) {
                cache_join_fill_at(ctx, i, 2);
            } else {
                cache_join_fills(ctx, 2);
                break;
            }
        } else {
            ++i;
        }
    }

    const int stream_idx = cache_pick_fill_stream(as);
    cudaStream_t side = cache_side_stream(as, stream_idx);
    int32_t prof_site = -1;
    if (as.prof.enabled && chonk_prof_ring_ensure(as.prof, ctx.stream())) {
        int32_t il = -1;
        int32_t bank_idx = 0;
        for (const ggml_tensor * src = dst->src[0]; src != nullptr; src = cache_fill_unwrap(src)) {
            if (cache_is_fill(src)) {
                ++bank_idx;
            } else {
                const char * sid = ggml_internal_op_id(src);
                if (sid != nullptr && strcmp(sid, "ggml_internal_cache_assign") == 0) {
                    il = src->op_params[GGML_INTERNAL_OP_PARAMS + 0];
                    break;
                }
            }
        }
        prof_site = (int32_t) ((as.prof.site_next++) & (as.prof.max_sites - 1));
        const ggml_cuda_kernel_launch_params lp_fork(dim3(1), dim3(1), 0, ctx.stream());
        ggml_cuda_kernel_launch(chonk_prof_fill_fork, lp_fork,
            as.prof.d_ring, as.prof.d_head, as.prof.d_last_read, as.prof.d_overflows, as.prof.d_pending_idx,
            as.prof.cap, prof_site, il, bank_idx, (int32_t) dst->ne[0], (int32_t) stream_idx);
    }
    cache_stream_wait(as, side, ctx.stream());
    as.fills.push_back({ dst, rows, stream_idx, prof_site });

    const int     n        = (int) dst->ne[0];
    const int64_t row_size = (int64_t) rows->nb[dim];

    auto emit_prof_begin = [&](cudaStream_t target_stream) {
        if (prof_site >= 0) {
            const ggml_cuda_kernel_launch_params lp_beg(dim3(1), dim3(1), 0, target_stream);
            ggml_cuda_kernel_launch(chonk_prof_fill_begin, lp_beg,
                as.prof.d_ring, as.prof.d_pending_idx, as.prof.cap, prof_site);
        }
    };
    auto emit_prof_end = [&]() {
        if (prof_site >= 0) {
            const ggml_cuda_kernel_launch_params lp_end(dim3(1), dim3(WARP_SIZE), 0, side);
            ggml_cuda_kernel_launch(chonk_prof_fill_end, lp_end,
                as.prof.d_ring, as.prof.d_pending_idx, as.prof.cap, prof_site,
                (const int32_t *) dst->data, (int32_t) n, (uint64_t) row_size);
        }
    };

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (dst->op_params[15] == CHONK_SPARSE_DOWN_TAG && !ggml_cuda_internal_cache_fill_cold_host(dst)) {
        emit_prof_begin(side);
        sparse_down_pack(host, rows->data, rows->ne[0], rows->ne[1], n,
                         static_cast<const int *>(dst->data), false, side);
        CUDA_CHECK(cudaGetLastError());
        emit_prof_end();
        return;
    }

#endif
    // Hobbit asymmetric cold-tier unpack-on-fill bypasses CE DMA (which cannot unpack palettes) and stays profiler-wrapped.
    const int32_t cold_fmt = dst->op_params[GGML_INTERNAL_OP_PARAMS + 5];
    if (cold_fmt != 0) {
        emit_prof_begin(side);
        const ggml_cuda_kernel_launch_params launch_params(dim3(cache_fill_ctas()), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
        const char *        cold_host = ggml_cuda_internal_cache_fill_cold_host(dst);
        const ggml_tensor * cold_idx  = dst->src[2];
        const int32_t *     ci_ptr    = cold_idx ? (const int32_t *) cold_idx->data : nullptr;
        const int64_t       n_blocks  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 6];
        const int32_t *     fills_d   = (const int32_t *) dst->data;
        switch (cold_fmt) {
            case chonk_crans32::format: {
                using namespace chonk_crans32;
                const int ctas = std::min(max_ctas, (int(row_size/bytes)+warps-1)/warps);
                const ggml_cuda_kernel_launch_params lp(dim3(ctas), dim3(warps*lanes), 0, side);
                ggml_cuda_kernel_launch(cache_fill_crans32, lp, fills_d, cold_host, (char *) rows->data, n, row_size);
                break;
            }
            case 1:
                ggml_cuda_kernel_launch(cache_fill_dequant_cold<1, 13>, launch_params,
                    fills_d, host, cold_host, ci_ptr, (char *) rows->data, n, row_size, n_blocks);
                break;
            case 2:
                ggml_cuda_kernel_launch(cache_fill_dequant_cold<2, 12>, launch_params,
                    fills_d, host, cold_host, ci_ptr, (char *) rows->data, n, row_size, n_blocks);
                break;
            case 3:
                ggml_cuda_kernel_launch(cache_fill_dequant_cold<3, 11>, launch_params,
                    fills_d, host, cold_host, ci_ptr, (char *) rows->data, n, row_size, n_blocks);
                break;
            case 4:
                ggml_cuda_kernel_launch(cache_fill_dequant_cold<4, 10>, launch_params,
                    fills_d, host, cold_host, ci_ptr, (char *) rows->data, n, row_size, n_blocks);
                break;
            default:
                GGML_ABORT("invalid Hobbit cold format");
        }
        emit_prof_end();
        return;
    }

    // U3 SP-MoE staged source substitution: force ordinary cache_fill_opt_staged, skip Hobbit and CE DMA.
    const chonk_spmoe_dev_table * spmoe_tbl =
        (cold_fmt == 0) ? reinterpret_cast<const chonk_spmoe_dev_table *>(ggml_cuda_internal_cache_fill_cold_host(dst)) : nullptr;
    if (spmoe_tbl != nullptr) {
        const uint32_t packed  = (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 6];
        const int32_t  phys_il = (int32_t) (packed & 0xffffu);
        const int32_t  grp_id  = (int32_t) ((packed >> 16) & 0xffu);
        const int32_t  bank_id = (int32_t) ((packed >> 24) & 0xfu);
        const uint32_t gen     = (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 7];
        emit_prof_begin(side);
        const ggml_cuda_kernel_launch_params launch_params(dim3(cache_fill_ctas()), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
        if (cache_fill_store_cs_enabled()) {
            ggml_cuda_kernel_launch(cache_fill_opt_staged<true>, launch_params,
                (const int32_t *) dst->data, host, (char *) rows->data, n, row_size,
                spmoe_tbl, gen, ctx.device, grp_id, phys_il, bank_id, (int32_t) rows->type);
        } else {
            ggml_cuda_kernel_launch(cache_fill_opt_staged<false>, launch_params,
                (const int32_t *) dst->data, host, (char *) rows->data, n, row_size,
                spmoe_tbl, gen, ctx.device, grp_id, phys_il, bank_id, (int32_t) rows->type);
        }
        emit_prof_end();
        return;
    }

    if (cache_fill_dma_enabled() && n > 0 && n <= CUDA_CACHE_DMA_MAX_ENTRIES) {
        if (!as.dma) {
            as.dma = std::make_unique<ggml_cuda_internal_async::dma_state>();
        }
        auto & ds = *as.dma;
        if (!ds.initialized && !ds.init_failed) {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
            if (capture == cudaStreamCaptureStatusNone) {
                (void) ds.ensure_init(ctx.device);
            }
        }
        if (!ds.failed.load(std::memory_order_acquire) && ds.initialized && ds.cur_slot < CUDA_CACHE_DMA_SLOTS) {
            const int slot_idx = ds.cur_slot;
            auto * desc = ds.get_or_create_desc(host, (char *) rows->data, n, row_size, slot_idx);
            if (desc != nullptr) {
                ds.cur_slot++;
                // Serialize arm + wake on one stream so up_exps always queues ahead of down_exps on CE DMA.
                cache_stream_wait(as, ds.arm_stream, ctx.stream());
                emit_prof_begin(ds.arm_stream);
                int32_t * fills_slot_dev = ds.fills_host_dev + (size_t) slot_idx * 2 * CUDA_CACHE_DMA_MAX_ENTRIES;
                int32_t * flag_slot_dev  = ds.flags_dev      + (size_t) slot_idx * 16;
                const ggml_cuda_kernel_launch_params arm_params(dim3(1), dim3(WARP_SIZE), 0, ds.arm_stream);
                ggml_cuda_kernel_launch(cache_dma_arm, arm_params,
                    (const int32_t *) dst->data, fills_slot_dev, flag_slot_dev, n);
                CUDA_CHECK(cudaLaunchHostFunc(ds.arm_stream, cache_dma_wake_cb, desc));
                CUDA_CHECK(cudaEventRecord(ds.ev_arm, ds.arm_stream));
                CUDA_CHECK(cudaStreamWaitEvent(side, ds.ev_arm, 0));
                cache_dma_wait<<<1, 1, 0, side>>>(flag_slot_dev);
                CUDA_CHECK(cudaGetLastError());
                emit_prof_end();
                return;
            }
        }
    }

    // the result is the list, in place
    emit_prof_begin(side);
    const ggml_cuda_kernel_launch_params launch_params(dim3(cache_fill_ctas()), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    if (cache_fill_opt_enabled()) {
        if (cache_fill_store_cs_enabled()) {
            ggml_cuda_kernel_launch(cache_fill_opt<true>, launch_params,
                (const int32_t *) dst->data, host, (char *) rows->data, n, row_size);
        } else {
            ggml_cuda_kernel_launch(cache_fill_opt<false>, launch_params,
                (const int32_t *) dst->data, host, (char *) rows->data, n, row_size);
        }
    } else {
        ggml_cuda_kernel_launch(cache_fill, launch_params,
            (const int32_t *) dst->data, host, (char *) rows->data, n, row_size);
    }
    emit_prof_end();
}

// ggml_internal_cache_book: the part of ggml_internal_cache_assign that its result does not need, in place on lru:
// the CRF and the promotion of the hits, then the misses again so that the lists end as if the hits were promoted first, the clock, the counters
// args: lru, the result of the assign (not read), crf, last_use, clock, decay
// params: layer, n_slots, n_class
static bool ggml_cuda_internal_cache_book_supported(const ggml_tensor * op) {
    return cache_state_supported(op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op);
}

// on a side stream until a node takes a tensor of the state that it updates
static void ggml_cuda_internal_cache_book(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const int32_t il = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.books.push_back(dst);

    const uint32_t p5             = (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 5];
    const int      evict_policy   = (int) ((p5 >> 4) & 0x7u);
    const bool     scan_batch_lru = (p5 & CUDA_CACHE_SCAN_BATCH_BIT) != 0u;
    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_book, launch_params, st, il, evict_policy, scan_batch_lru);
}

// true if the node takes the result of an open copy, also through views
// a copy that takes it only passes the list on
static bool cache_reads_fill(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    if (cache_is_fill(node)) {
        return false;
    }
    const bool split = cache_split_join_enabled() && node->op == GGML_OP_MUL_MAT_ID;
    for (const auto & f : as.fills) {
        if (!cache_node_depends_on_fill(node, f.op)) {
            continue;
        }
        if (!split || cache_node_reads_rows(node, f.rows)) {
            return true;
        }
    }
    return false;
}

// a function of the host called from within the graph, e.g. to compute part of a layer on the CPU while the device computes the rest
//
// ggml_internal_host_call: copy tensors to host memory and call a function of the host
// args: cond I32, then up to 3 more tensors of any type
// params: address of the host memory (int64), of the function void (*)(void *) (int64) and of its argument (int64)
// the host memory gets the number of elements >= 0 of cond (int32) and, if it is not 0, the args from byte 64 on, one after the other,
// each padded to 64 bytes. Then the function is called, in any case
// result: I32 [1], that number
// the copy and the call run on a side stream next to the nodes after the op, until a node takes the result
// the function is called by the thread that queues the graph or waits for the backend, which has the threads of the application to compute:
// the stream waits for it on a thread of the CUDA runtime. If no thread comes in time, e.g. because it waits for the device
// in some other way, that thread calls the function
// the thread of the runtime spins while it waits: an application is slowed down by it when its own threads or other programs
// use all the CPUs
#define CUDA_HOST_CALL_MAX_ARGS 4
#define CUDA_HOST_CALL_ARGS 64
#define CUDA_HOST_CALL_TIMEOUT_MS 100

struct host_call_args {
    const char * data[CUDA_HOST_CALL_MAX_ARGS];
    int64_t      size[CUDA_HOST_CALL_MAX_ARGS];
    int          n;
};

// one block, the arguments are small
static __global__ void host_call_store(const host_call_args args, char * host_ptr, int32_t * dst_ptr) {
    char    * GGML_CUDA_RESTRICT host = host_ptr;
    int32_t * GGML_CUDA_RESTRICT dst  = dst_ptr;

    __shared__ int count;
    if (threadIdx.x == 0) {
        count = 0;
    }
    __syncthreads();

    const int32_t * cond = (const int32_t *) args.data[0];
    int n = 0;
    for (int64_t i = threadIdx.x; i < args.size[0]/4; i += blockDim.x) {
        n += cond[i] >= 0;
    }
    if (n > 0) {
        atomicAdd(&count, n);
    }
    __syncthreads();

    if (count > 0) {
        int64_t offset = CUDA_HOST_CALL_ARGS;
        for (int a = 0; a < args.n; ++a) {
            const char * s = args.data[a];
            char       * d = host + offset;
            if ((((uintptr_t) s | (uintptr_t) d | (uintptr_t) args.size[a]) & 15) == 0) {
                for (int64_t i = threadIdx.x; i < args.size[a]/16; i += blockDim.x) {
                    ((int4 *) d)[i] = ((const int4 *) s)[i];
                }
            } else if ((((uintptr_t) s | (uintptr_t) args.size[a]) & 3) == 0) {
                for (int64_t i = threadIdx.x; i < args.size[a]/4; i += blockDim.x) {
                    ((int32_t *) d)[i] = ((const int32_t *) s)[i];
                }
            } else {
                for (int64_t i = threadIdx.x; i < args.size[a]; i += blockDim.x) {
                    d[i] = s[i];
                }
            }
            offset += (args.size[a] + 63) & ~(int64_t) 63;
        }
    }

    if (threadIdx.x == 0) {
        dst[0]            = count;
        *(int32_t *) host = count;
    }

    // the host reads the memory after the kernel
    __threadfence_system();
}

static void host_call_run(ggml_cuda_internal_async::host_request * req) {
    req->fn(req->user);
    req->n_served.fetch_add(1);
}

// call the function of the host call that waits for it, if any
static void host_call_serve(ggml_cuda_internal_async & as) {
    ggml_cuda_internal_async::host_request * req = as.pending.exchange(nullptr);
    if (req != nullptr) {
        host_call_run(req);
    }
}

// one step of a wait without a system call
static inline void host_call_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(_M_ARM64)
    __yield();
#endif
}

// on a thread of the CUDA runtime, one call at a time: they are on one stream
static void CUDART_CB host_call_gate(void * data) {
    ggml_cuda_internal_async::host_request * req = (ggml_cuda_internal_async::host_request *) data;

    const int64_t n = req->n_served.load();
    req->as->pending.store(req);

    // the wait yields only now and then: a loop of yields is a loop of system calls, and those slow down the thread that computes
    // on the other logical CPU of the core
    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t i = 1; req->n_served.load() == n; ++i) {
        if (i % 1024 != 0) {
            host_call_relax();
            continue;
        }
        std::this_thread::yield();
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(CUDA_HOST_CALL_TIMEOUT_MS)) {
            ggml_cuda_internal_async::host_request * expected = req;
            if (req->as->pending.compare_exchange_strong(expected, nullptr)) {
                host_call_run(req);
            }
        }
    }
}

static void * ggml_cuda_internal_address(const ggml_tensor * op, const int i) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2*i], sizeof(addr));
    return (void *) (intptr_t) addr;
}

static bool ggml_cuda_internal_host_call_supported(const ggml_tensor * op) {
    int n_args = 0;
    while (n_args < GGML_MAX_SRC && op->src[n_args] != nullptr) {
        if (!ggml_is_contiguous(op->src[n_args])) {
            return false;
        }
        n_args++;
    }
    if (n_args == 0 || n_args > CUDA_HOST_CALL_MAX_ARGS || op->src[0]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 || ggml_nelements(op) != 1) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % 64 == 0 && ggml_cuda_internal_host_mapped(host) && ggml_cuda_internal_address(op, 1) != nullptr);
}

static void ggml_cuda_internal_host_call(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;

    host_call_args args = {};
    while (args.n < CUDA_HOST_CALL_MAX_ARGS && dst->src[args.n] != nullptr) {
        args.data[args.n] = (const char *) dst->src[args.n]->data;
        args.size[args.n] = ggml_nbytes(dst->src[args.n]);
        args.n++;
    }
    char * host = (char *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    // the request of the call, also for the graphs that capture it
    void (*fn)(void *) = (void (*)(void *)) ggml_cuda_internal_address(dst, 1);
    void * user        = ggml_cuda_internal_address(dst, 2);
    ggml_cuda_internal_async::host_request * req = nullptr;
    for (const auto & r : as.requests) {
        if (r->fn == fn && r->user == user) {
            req = r.get();
        }
    }
    if (req == nullptr) {
        as.requests.push_back(std::make_unique<ggml_cuda_internal_async::host_request>());
        req = as.requests.back().get();
        req->as   = &as;
        req->fn   = fn;
        req->user = user;
    }

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS + 1);
    cache_stream_wait(as, side, ctx.stream());

    // without a capture, the function is called before the call joins
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    int64_t n_served = -1;
    if (capture == cudaStreamCaptureStatusNone) {
        n_served = req->n_served.load() + 1;
        for (const auto & w : as.waits) {
            n_served += w.first == req && w.second >= 0;
        }
    }
    as.calls.push_back(dst);
    as.waits.emplace_back(req, n_served);

    // a plain launch: the kernel must not start before the function of the call before it has returned
    host_call_store<<<1, CUDA_CACHE_BLOCK_SIZE, 0, side>>>(args, host, (int32_t *) dst->data);
    CUDA_CHECK(cudaGetLastError());

    // a node that writes to the arguments waits for the copy, not for the function
    if (as.event_call == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event_call, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event_call, side));

#if CUDART_VERSION >= 13040
    // the runtime spins while it waits for the copy, the function starts a few us earlier than with cudaLaunchHostFunc
    CUDA_CHECK(cudaLaunchHostFunc_v2(side, host_call_gate, req, cudaHostTaskSpinWait));
#else
    CUDA_CHECK(cudaLaunchHostFunc(side, host_call_gate, req));
#endif // CUDART_VERSION >= 13040
}

// grid: [rows, chunks of a row]
template <bool vec4>
static __global__ void host_add(const int32_t * ticket, const int32_t * rows, const float * host_ptr, float * dst_ptr, const int64_t ne0) {
    const float * GGML_CUDA_RESTRICT host = host_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t k = blockIdx.x;
    const int64_t i = (int64_t) blockIdx.y*blockDim.x + threadIdx.x;

    if (ticket[0] == 0 || (rows != nullptr && rows[k] < 0)) {
        return;
    }

    // 4 elements per load: the reads of the host memory are bound by their latency
    if (vec4) {
        if (i < ne0/4) {
            const int64_t j = k*(ne0/4) + i;
            const float4  a = ((const float4 *) dst)[j];
            const float4  b = ((const float4 *) host)[j];
            ((float4 *) dst)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    } else if (i < ne0) {
        dst[k*ne0 + i] += host[k*ne0 + i];
    }
}

// ggml_internal_host_add: add rows that the function of a ggml_internal_host_call left in host memory, in place
// args: x F32, the result of the call, optional rows I32 with one element per row of x: the host memory has the rows with an element >= 0
//       more args are not read: with the arguments of the call here, the graph keeps them until the function has returned
// params: address of the host memory (int64), which has the layout of x
// the rows are added after the function returned, and only if the result of the call is not 0
static bool ggml_cuda_internal_host_add_supported(const ggml_tensor * op) {
    const ggml_tensor * x      = op->src[0];
    const ggml_tensor * ticket = op->src[1];
    const ggml_tensor * rows   = op->src[2];

    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || op->type != GGML_TYPE_F32 || !ggml_are_same_shape(op, x) ||
            ticket == nullptr || ticket->type != GGML_TYPE_I32 || ggml_nelements(ticket) != 1 ||
            (rows != nullptr && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || ggml_nelements(rows) != ggml_nrows(x)))) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % sizeof(float) == 0 && ggml_cuda_internal_host_mapped(host));
}

static void ggml_cuda_internal_host_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ticket = dst->src[1];
    const ggml_tensor * rows   = dst->src[2];
    const float       * host   = (const float *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    const bool    vec4 = dst->ne[0] % 4 == 0 && (((uintptr_t) dst->data | (uintptr_t) host) & 15) == 0;
    const int64_t n    = vec4 ? dst->ne[0]/4 : dst->ne[0];

    const dim3 grid(ggml_nrows(dst), (n + CUDA_CACHE_BLOCK_SIZE - 1)/CUDA_CACHE_BLOCK_SIZE);
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream());
    if (vec4) {
        ggml_cuda_kernel_launch(host_add<true>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0]);
    } else {
        ggml_cuda_kernel_launch(host_add<false>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0]);
    }
}

// true if the node takes the result of an open host call, also through views
static bool host_reads_call(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.calls.begin(), as.calls.end(), src) != as.calls.end()) {
                return true;
            }
        }
    }
    return false;
}
#else
struct ggml_cuda_internal_async::dma_state {};
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

ggml_cuda_internal_async::ggml_cuda_internal_async() = default;

ggml_cuda_internal_async::~ggml_cuda_internal_async() {
    if (prof.d_ring != nullptr) {
        (void) cudaFree(prof.d_ring);
    }
    if (prof.d_head != nullptr) {
        (void) cudaFree(prof.d_head);
    }
    if (prof.d_last_read != nullptr) {
        (void) cudaFree(prof.d_last_read);
    }
    if (prof.d_overflows != nullptr) {
        (void) cudaFree(prof.d_overflows);
    }
    if (prof.d_pending_idx != nullptr) {
        (void) cudaFree(prof.d_pending_idx);
    }
    if (event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    if (event_call != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event_call));
    }
    for (cudaStream_t stream : streams) {
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    }
}

void ggml_cuda_internal_async_drain(ggml_cuda_internal_async & as, int dev) {
    (void) cudaSetDevice(dev);
    for (cudaStream_t stream : as.streams) {
        if (stream != nullptr) {
            (void) cudaStreamSynchronize(stream);
        }
    }
}

void ggml_cuda_internal_async_prof_ring_info(const ggml_backend_cuda_context & ctx, uint64_t * head_out, uint64_t * overflows_out, uint64_t * drained_out) {
    const auto & prof = ctx.internal_async->prof;
    if (head_out)      { *head_out = prof.last_head; }
    if (overflows_out) { *overflows_out = prof.last_overflows; }
    if (drained_out)   { *drained_out = prof.drained_total; }
}

size_t ggml_cuda_chonk_profile_drain_fills(ggml_backend_t backend, struct ggml_cuda_chonk_fill_event * out, size_t max_events, uint64_t * overflows_out) {
    if (overflows_out) {
        *overflows_out = 0;
    }
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return 0;
    }
    auto & ctx  = *static_cast<ggml_backend_cuda_context *>(backend->context);
    auto & prof = ctx.internal_async->prof;
    if (!prof.active) {
        return 0;
    }
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    for (int s = 0; s < CUDA_CACHE_FILL_STREAMS; ++s) {
        if (ctx.internal_async->streams[s] != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.internal_async->streams[s]));
        }
    }
    unsigned long long head_val = 0, ovf_val = 0;
    CUDA_CHECK(cudaMemcpy(&head_val, prof.d_head, sizeof(head_val), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&ovf_val, prof.d_overflows, sizeof(ovf_val), cudaMemcpyDeviceToHost));
    prof.last_head      = (uint64_t) head_val;
    prof.last_overflows = (uint64_t) ovf_val;
    if (overflows_out) {
        *overflows_out = (uint64_t) ovf_val;
    }
    const uint64_t head = (uint64_t) head_val;
    if (head <= prof.last_read) {
        return 0;
    }
    uint64_t start = prof.last_read;
    if (head - start > (uint64_t) prof.cap) {
        start = head - (uint64_t) prof.cap;
    }
    const uint64_t avail = head - start;
    if (out == nullptr || max_events == 0) {
        // discard unread events (e.g. warmup/request-start reset)
        prof.last_read = head;
        const unsigned long long lr = (unsigned long long) head;
        CUDA_CHECK(cudaMemcpy(prof.d_last_read, &lr, sizeof(lr), cudaMemcpyHostToDevice));
        return (size_t) avail;
    }
    const size_t n_copy = (size_t) std::min<uint64_t>(avail, (uint64_t) max_events);
    const uint64_t mask = (uint64_t) prof.cap - 1ULL;
    const size_t first_idx = (size_t) (start & mask);
    const size_t chunk1 = std::min<size_t>(n_copy, (size_t) prof.cap - first_idx);
    CUDA_CHECK(cudaMemcpy(out, prof.d_ring + first_idx, chunk1 * sizeof(ggml_cuda_chonk_fill_event), cudaMemcpyDeviceToHost));
    if (n_copy > chunk1) {
        CUDA_CHECK(cudaMemcpy(out + chunk1, prof.d_ring, (n_copy - chunk1) * sizeof(ggml_cuda_chonk_fill_event), cudaMemcpyDeviceToHost));
    }
    prof.last_read = start + n_copy;
    prof.drained_total += n_copy;
    const unsigned long long lr = (unsigned long long) prof.last_read;
    CUDA_CHECK(cudaMemcpy(prof.d_last_read, &lr, sizeof(lr), cudaMemcpyHostToDevice));
    return n_copy;
#else
    GGML_UNUSED_VARS(backend, out, max_events);
    return 0;
#endif
}

bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx) {
    return !ctx.internal_async->fills.empty() || !ctx.internal_async->books.empty() || !ctx.internal_async->calls.empty();
}

void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;

    // the thread that queues the graph calls the functions of its host calls
    host_call_serve(as);

    // a node that takes or updates a tensor of the state of an open book kernel
    bool join = node == nullptr;
    for (size_t i = 0; i < as.books.size() && !join; ++i) {
        const ggml_tensor * book = as.books[i];
        const ggml_tensor * states[] = { book, book->src[2], book->src[3], book->src[4] };
        for (const ggml_tensor * state : states) {
            join = join || cache_overlap(node, state);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                join = join || (node->src[j] != nullptr && cache_overlap(node->src[j], state));
            }
        }
    }
    if (join && !as.books.empty()) {
        cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS]);
        as.books.clear();
    }

    // a node that takes the result of an open copy, or writes to the list or rows of an open copy
    if (!as.fills.empty()) {
        if (node == nullptr) {
            cache_join_fills(ctx, 5);
        } else if (!cache_is_fill(node)) {
            for (size_t i = 0; i < as.fills.size(); ) {
                if (cache_overlap(node, as.fills[i].op) || cache_overlap(node, as.fills[i].rows)) {
                    if (cache_split_join_enabled()) {
                        cache_join_fill_at(ctx, i, 3);
                    } else {
                        cache_join_fills(ctx, 3);
                        break;
                    }
                } else {
                    ++i;
                }
            }
            if (!as.fills.empty()) {
                if (cache_split_join_enabled() && node->op == GGML_OP_MUL_MAT_ID) {
                    (void) cache_join_fill_for(ctx, node);
                } else if (cache_reads_fill(as, node)) {
                    cache_join_fills(ctx, 4);
                }
            }
        }
    }
    if (node == nullptr && as.dma) {
        as.dma->cur_slot = 0;
    }

    // a node that takes the result of an open host call waits for its function
    // a node that writes to the arguments of an open call waits for their copy to the host
    if (!as.calls.empty()) {
        if (node == nullptr || host_reads_call(as, node)) {
            cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS + 1]);

            // the functions are called before the nodes after this one: such a node may wait for the stream (e.g. a MUL_MAT_ID that reads
            // its ids on the host), and the function of a call that the stream waits for would not be called then
            for (const auto & w : as.waits) {
                while (w.first->n_served.load() < w.second) {
                    host_call_serve(as);
                }
            }
            as.calls.clear();
            as.waits.clear();
        } else {
            bool wait = false;
            for (const ggml_tensor * call : as.calls) {
                for (int j = 0; j < GGML_MAX_SRC && call->src[j] != nullptr; ++j) {
                    wait = wait || cache_overlap(node, call->src[j]);
                }
            }
            if (wait) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), as.event_call, 0));
            }
        }
    }
#else
    GGML_UNUSED_VARS(ctx, node);
#endif
}

void ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (as.requests.empty()) {
        return;
    }
    while (cudaStreamQuery(ctx.stream()) == cudaErrorNotReady) {
        host_call_serve(as);
    }
    (void) cudaGetLastError(); // not ready is no error
#else
    GGML_UNUSED(ctx);
#endif
}

bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node,
                                    bool defer_fill) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    const ggml_cuda_internal_async & as = *ctx.internal_async;
    return node && ggml_cuda_async_blocks(as, node, defer_fill, cache_reads_fill(as, node),
                                          host_reads_call(as, node), cache_is_fill(node), cache_overlap);
#else
    GGML_UNUSED_VARS(ctx, node, defer_fill);
    return false;
#endif
}

// see ggml_compute_forward_top_k_rows: top_k, score, blocks, extra -> cell lists (I32) or their masks (F16, F32)
static bool ggml_cuda_internal_top_k_rows_supported(const ggml_tensor * op) {
    return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
        (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

// Zero-callback doorbell transport for Fiddler cold-miss CPU compute (LLAMA_CHONK_CPU_COLD_MISS=1).
// Two 64-byte cache lines separate GPU->CPU request fields from CPU->GPU completion fields (no false sharing).
struct cold_ctrl {
    uint32_t count;      // number of cold slots >= 0 in host_ids
    uint32_t il;         // layer index
    uint32_t n_tokens;   // verify batch width W
    uint32_t n_used;     // experts selected per token
    uint32_t req_seq;    // GPU release.sys store after payload + __threadfence_system()
    // CHONK_HETERO_MOE=1: times of the request time_seq, which the host reads with the next request
    uint32_t lane_ns;    // from the request until the device needs the result
    uint32_t wait_ns;    // from then until it has it
    uint32_t time_seq;
    uint32_t pad0[8];

    uint32_t done_seq;   // CPU release store after all result rows are written
    uint32_t abort;      // CPU sets to 1 on teardown/error
    uint32_t pad1[14];
};
static_assert(sizeof(cold_ctrl) == 128, "cold_ctrl must span two 64-byte cache lines");

static __device__ __forceinline__ void cold_st_release_sys(uint32_t * ptr, uint32_t val) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    *(volatile uint32_t *) ptr = val;
    __threadfence_system();
#endif
}

static __device__ __forceinline__ uint32_t cold_ld_acquire_sys(const uint32_t * ptr) {
    uint32_t val;
#if __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#else
    val = *(const volatile uint32_t *) ptr;
    __threadfence_system();
#endif
    return val;
}

static __device__ __forceinline__ uint64_t cold_time_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// bit of op_params[+7] of cold_call next to max_tok: store the time of the request in dev_seq[2..3] for cold_add
static constexpr int32_t COLD_CALL_TIMED = 1 << 16;

static __global__ void cold_call_store(
        const int32_t * GGML_CUDA_RESTRICT host_ids,
        const int32_t * GGML_CUDA_RESTRICT selected,
        const char    * GGML_CUDA_RESTRICT input,
        char          * GGML_CUDA_RESTRICT base,
        uint32_t      * GGML_CUDA_RESTRICT dev_seq,
        int32_t       * GGML_CUDA_RESTRICT ticket,
        const int il, const int n_used, const int n_tokens, const int max_tok,
        const int64_t size_inp, const bool timed) {
    __shared__ int count;
    __shared__ unsigned long long active_tok_mask; // supports n_tokens <= 64
    if (threadIdx.x == 0) {
        count = 0;
        active_tok_mask = 0ULL;
    }
    __syncthreads();

    const int n_ids = n_used * n_tokens;
    int local_n = 0;
    unsigned long long local_mask = 0ULL;
    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        if (host_ids[i] >= 0) {
            local_n++;
            local_mask |= (1ULL << (i / n_used));
        }
    }
    if (local_n > 0) {
        atomicAdd(&count, local_n);
        atomicOr(&active_tok_mask, local_mask);
    }
    __syncthreads();

    if (count == 0) {
        if (threadIdx.x == 0) {
            ticket[0] = 0;
            ticket[1] = 0;
        }
        return;
    }

    const int64_t size_ids_max = (int64_t) n_used * (int64_t) max_tok * (int64_t) sizeof(int32_t);
    const int64_t off_hids = (int64_t) sizeof(cold_ctrl);
    const int64_t off_sel  = off_hids + ((size_ids_max + 63) & ~(int64_t) 63);
    const int64_t off_inp  = off_sel  + ((size_ids_max + 63) & ~(int64_t) 63);
    char * d_hids = base + off_hids;
    char * d_sel  = base + off_sel;
    char * d_inp  = base + off_inp;

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        ((int32_t *) d_hids)[i] = host_ids[i];
        ((int32_t *) d_sel)[i]  = selected[i];
    }

    // Copy ONLY activation rows for tokens that actually have at least one cold miss (saves up to 70%+ PCIe on W=9..13).
    const int64_t row_bytes = size_inp / n_tokens;
    const bool vec16 = (((uintptr_t) input | (uintptr_t) d_inp | (uintptr_t) row_bytes) & 15) == 0;
    for (int t = 0; t < n_tokens; ++t) {
        if ((active_tok_mask & (1ULL << t)) == 0ULL) {
            continue;
        }
        const char * s = input + (int64_t) t * row_bytes;
        char       * d = d_inp + (int64_t) t * row_bytes;
        if (vec16) {
            for (int64_t i = threadIdx.x; i < row_bytes / 16; i += blockDim.x) {
                ((int4 *) d)[i] = ((const int4 *) s)[i];
            }
        } else {
            for (int64_t i = threadIdx.x; i < row_bytes / 4; i += blockDim.x) {
                ((int32_t *) d)[i] = ((const int32_t *) s)[i];
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t seq = (*dev_seq) + 1u;
        if (seq == 0u) {
            seq = 1u;
        }
        *dev_seq = seq;

        cold_ctrl * ctrl = (cold_ctrl *) base;
        ctrl->count    = (uint32_t) count;
        ctrl->il       = (uint32_t) il;
        ctrl->n_tokens = (uint32_t) n_tokens;
        ctrl->n_used   = (uint32_t) n_used;
        if (timed) {
            *(uint64_t *) (dev_seq + 2) = cold_time_ns();
        }
        __threadfence_system();
        cold_st_release_sys(&ctrl->req_seq, seq);

        ticket[0] = count;
        ticket[1] = (int32_t) seq;
    }
}

static bool ggml_cuda_internal_cold_call_supported(const ggml_tensor * op) {
    if (op->src[0] == nullptr || op->src[1] == nullptr || op->src[2] == nullptr || op->src[3] != nullptr) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (!ggml_is_contiguous(op->src[i])) {
            return false;
        }
    }
    if (op->src[0]->type != GGML_TYPE_I32 || op->src[1]->type != GGML_TYPE_I32 || op->src[2]->type != GGML_TYPE_F32 ||
            op->type != GGML_TYPE_I32 || ggml_nelements(op) != 2) {
        return false;
    }
    const int32_t n_used   = op->op_params[GGML_INTERNAL_OP_PARAMS + 5];
    const int32_t n_tokens = op->op_params[GGML_INTERNAL_OP_PARAMS + 6];
    const int32_t max_tok  = op->op_params[GGML_INTERNAL_OP_PARAMS + 7] & ~COLD_CALL_TIMED;
    if (n_used < 1 || n_tokens < 1 || n_tokens > CUDA_CACHE_SHARE_MAX_TOKENS ||
            max_tok < n_tokens || max_tok > CUDA_CACHE_SHARE_MAX_TOKENS) {
        return false;
    }
    if ((int64_t) n_used * (int64_t) n_tokens != ggml_nelements(op->src[0]) ||
            ggml_nelements(op->src[0]) != ggml_nelements(op->src[1]) ||
            ggml_nbytes(op->src[2]) % (size_t) n_tokens != 0 ||
            (ggml_nbytes(op->src[2]) / (size_t) n_tokens) % sizeof(float) != 0) {
        return false;
    }
    const void * ctrl    = ggml_cuda_internal_address(op, 0);
    const void * dev_seq = ggml_cuda_internal_address(op, 1);
    return ctrl == nullptr || ((uintptr_t) ctrl % 64 == 0 && ggml_cuda_internal_host_mapped(ctrl) && dev_seq != nullptr);
}

static void ggml_cuda_internal_cold_call(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    char     * base    = (char *) ggml_cuda_internal_address(dst, 0);
    uint32_t * dev_seq = (uint32_t *) ggml_cuda_internal_address(dst, 1);
    GGML_ASSERT(base != nullptr && dev_seq != nullptr);
    const int il       = dst->op_params[GGML_INTERNAL_OP_PARAMS + 4];
    const int n_used   = dst->op_params[GGML_INTERNAL_OP_PARAMS + 5];
    const int n_tokens = dst->op_params[GGML_INTERNAL_OP_PARAMS + 6];
    const int max_tok  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 7] & ~COLD_CALL_TIMED;
    const bool timed   = (dst->op_params[GGML_INTERNAL_OP_PARAMS + 7] & COLD_CALL_TIMED) != 0;

    // Runs inline on ctx.stream(): zero side-stream fork/join, zero cudaLaunchHostFunc, full CUDA graph chunking!
    cold_call_store<<<1, CUDA_CACHE_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const int32_t *) dst->src[0]->data,
        (const int32_t *) dst->src[1]->data,
        (const char *)    dst->src[2]->data,
        base, dev_seq, (int32_t *) dst->data,
        il, n_used, n_tokens, max_tok,
        ggml_nbytes(dst->src[2]), timed);
    CUDA_CHECK(cudaGetLastError());
}

template <bool vec4>
static __device__ __forceinline__ void cold_add_impl(
        const int32_t * GGML_CUDA_RESTRICT ticket,
        const int32_t * GGML_CUDA_RESTRICT rows,
        const void    * GGML_CUDA_RESTRICT ctrl_raw,
        const float   * GGML_CUDA_RESTRICT host,
        float         * GGML_CUDA_RESTRICT dst,
        const int64_t ne0,
        const uint64_t timeout_cycles,
        const uint64_t * GGML_CUDA_RESTRICT t_call) {
    const cold_ctrl * ctrl = (const cold_ctrl *) ctrl_raw;
    const int64_t k = blockIdx.x;
    const int64_t i = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;

    if (ticket[0] == 0 || (rows != nullptr && rows[k] < 0)) {
        return;
    }

    __shared__ int s_ready;
    if (threadIdx.x == 0) {
        const uint32_t expected = (uint32_t) ticket[1];
        const int64_t t0 = clock64();
        // the first row with a result reports the times
        bool timer = t_call != nullptr && blockIdx.y == 0;
        for (int64_t j = 0; timer && j < k; ++j) {
            timer = rows != nullptr && rows[j] < 0;
        }
        const uint64_t t_need = timer ? cold_time_ns() : 0;
        int ok = 0;
        for (;;) {
            const uint32_t done = cold_ld_acquire_sys(&ctrl->done_seq);
            if ((int32_t) (done - expected) >= 0) {
                ok = 1;
                break;
            }
            if (cold_ld_acquire_sys(&ctrl->abort) != 0u) {
                break;
            }
            if (timeout_cycles > 0 && (uint64_t) (clock64() - t0) > timeout_cycles) {
                // Fail closed so the GPU never proceeds and overwrites live CPU worker buffers.
                __trap();
            }
#if __CUDA_ARCH__ >= 700
            __nanosleep(50);
#endif
        }
        if (timer && ok) {
            cold_ctrl * out = (cold_ctrl *) ctrl_raw;
            out->lane_ns = (uint32_t) min((unsigned long long) (t_need - *t_call), 0xffffffffull);
            out->wait_ns = (uint32_t) min((unsigned long long) (cold_time_ns() - t_need), 0xffffffffull);
            __threadfence_system();
            out->time_seq = expected;
        }
        s_ready = ok;
    }
    __syncthreads();
    if (!s_ready) {
        return;
    }

    if (vec4) {
        if (i < ne0 / 4) {
            const int64_t j = k * (ne0 / 4) + i;
            const float4 a = ((const float4 *) dst)[j];
            const float4 b = __ldcv(&((const float4 *) host)[j]);
            ((float4 *) dst)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    } else if (i < ne0) {
        dst[k * ne0 + i] += __ldcv(&host[k * ne0 + i]);
    }
}

static __global__ void cold_add_kernel_vec4(
        const int32_t * GGML_CUDA_RESTRICT ticket,
        const int32_t * GGML_CUDA_RESTRICT rows,
        const void    * GGML_CUDA_RESTRICT ctrl_raw,
        const float   * GGML_CUDA_RESTRICT host,
        float         * GGML_CUDA_RESTRICT dst,
        const int64_t ne0,
        const uint64_t timeout_cycles,
        const uint64_t * GGML_CUDA_RESTRICT t_call) {
    cold_add_impl<true>(ticket, rows, ctrl_raw, host, dst, ne0, timeout_cycles, t_call);
}

static __global__ void cold_add_kernel_scalar(
        const int32_t * GGML_CUDA_RESTRICT ticket,
        const int32_t * GGML_CUDA_RESTRICT rows,
        const void    * GGML_CUDA_RESTRICT ctrl_raw,
        const float   * GGML_CUDA_RESTRICT host,
        float         * GGML_CUDA_RESTRICT dst,
        const int64_t ne0,
        const uint64_t timeout_cycles,
        const uint64_t * GGML_CUDA_RESTRICT t_call) {
    cold_add_impl<false>(ticket, rows, ctrl_raw, host, dst, ne0, timeout_cycles, t_call);
}

static bool ggml_cuda_internal_cold_add_supported(const ggml_tensor * op) {
    const ggml_tensor * x      = op->src[0];
    const ggml_tensor * ticket = op->src[1];
    const ggml_tensor * rows   = op->src[2];

    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || op->type != GGML_TYPE_F32 || !ggml_are_same_shape(op, x) ||
            ticket == nullptr || ticket->type != GGML_TYPE_I32 || ggml_nelements(ticket) != 2 ||
            rows == nullptr || rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || ggml_nelements(rows) != ggml_nrows(x)) {
        return false;
    }

    const void * ctrl = ggml_cuda_internal_address(op, 0);
    const void * host = ggml_cuda_internal_address(op, 1);
    return ctrl == nullptr || ((uintptr_t) ctrl % 64 == 0 && (uintptr_t) host % sizeof(float) == 0 &&
            ggml_cuda_internal_host_mapped(ctrl) && ggml_cuda_internal_host_mapped(host));
}

static void ggml_cuda_internal_cold_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ticket = dst->src[1];
    const ggml_tensor * rows   = dst->src[2];
    const void        * ctrl   = ggml_cuda_internal_address(dst, 0);
    const float       * host   = (const float *) ggml_cuda_internal_address(dst, 1);
    const uint64_t    * t_call = (const uint64_t *) ggml_cuda_internal_address(dst, 3); // nullptr: no times
    GGML_ASSERT(ctrl != nullptr && host != nullptr);

    const int32_t timeout_ms = dst->op_params[GGML_INTERNAL_OP_PARAMS + 4] > 0 ? dst->op_params[GGML_INTERNAL_OP_PARAMS + 4] : 300;
    const uint64_t timeout_cycles = (uint64_t) timeout_ms * 1700000ULL;

    const bool    vec4 = dst->ne[0] % 4 == 0 && (((uintptr_t) dst->data | (uintptr_t) host) & 15) == 0;
    const int64_t n    = vec4 ? dst->ne[0] / 4 : dst->ne[0];

    const dim3 grid(ggml_nrows(dst), (n + CUDA_CACHE_BLOCK_SIZE - 1) / CUDA_CACHE_BLOCK_SIZE);
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream());
    if (vec4) {
        ggml_cuda_kernel_launch(cold_add_kernel_vec4, launch_params,
            (const int32_t *) ticket->data, (const int32_t *) rows->data, ctrl, host, (float *) dst->data, (int64_t) dst->ne[0], timeout_cycles, t_call);
    } else {
        ggml_cuda_kernel_launch(cold_add_kernel_scalar, launch_params,
            (const int32_t *) ticket->data, (const int32_t *) rows->data, ctrl, host, (float *) dst->data, (int64_t) dst->ne[0], timeout_cycles, t_call);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace chonk_proxy {
    bool supported(const ggml_tensor *);
    void forward(ggml_backend_cuda_context &, ggml_tensor *);
}
#endif

// A sweep validates that its sequence owns the contiguous cells from `first` on. `shift` is the first cell of its stream.
static __global__ void chonk_sweep_mask(const int64_t * cells, half * mask, int cols, int first, int shift) {
    const int row = blockIdx.y;
    const int col = blockIdx.x*blockDim.x + threadIdx.x;
    if (col < cols) {
        mask[row*cols+col] = __float2half(col >= first && col <= cells[row] - shift ? 0.0f : -INFINITY);
    }
}

static bool chonk_sweep_mask_supported(const ggml_tensor * op) {
    return op->type == GGML_TYPE_F16 && ggml_is_contiguous(op) && ggml_is_matrix(op) &&
        op->ne[0] <= 65536 && op->ne[1] <= 2048 && op->src[0] &&
        op->src[0]->type == GGML_TYPE_I64 && ggml_is_contiguous(op->src[0]) &&
        ggml_nelements(op->src[0]) == op->ne[1];
}

static void chonk_sweep_mask_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const dim3 grid((dst->ne[0]+255)/256, dst->ne[1]);
    chonk_sweep_mask<<<grid, 256, 0, ctx.stream()>>>(
        (const int64_t *) dst->src[0]->data, (half *) dst->data, int(dst->ne[0]),
        dst->op_params[GGML_INTERNAL_OP_PARAMS], dst->op_params[GGML_INTERNAL_OP_PARAMS + 1]);
}

thread_local chonk_timing::sample * chonk_timing::current = nullptr;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Pre-create events so host allocation is outside all measured intervals.
bool ggml_cuda_sweep_sample_begin(ggml_backend_t backend) {
    using namespace chonk_timing;
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx.device);
    static thread_local sample storage;
    if (current) { return false; }
    storage = {};
    storage.stream = ctx.stream();
    auto create = [](interval & span) {
        return cudaEventCreate(&span.start) == cudaSuccess && cudaEventCreate(&span.stop) == cudaSuccess;
    };
    bool ok = create(storage.total);
    for (auto & span : storage.spans) { ok = ok && create(span); }
    if (!ok || cudaEventRecord(storage.total.start, storage.stream) != cudaSuccess) {
        auto destroy = [](interval & span) {
            if (span.start) { cudaEventDestroy(span.start); }
            if (span.stop) { cudaEventDestroy(span.stop); }
        };
        destroy(storage.total);
        for (auto & span : storage.spans) { destroy(span); }
        return false;
    }
    current = &storage;
    return true;
}

bool ggml_cuda_sweep_sample_end(int layer, size_t tile, const char * kind) {
    using namespace chonk_timing;
    auto * data = current;
    current = nullptr;
    if (!data) { return false; }
    bool ok = data->ok && data->used > 0;
    ok &= cudaEventRecord(data->total.stop, data->stream) == cudaSuccess;
    auto elapsed = [&](const interval & span) {
        float ms = 0;
        ok = ok && cudaEventSynchronize(span.stop) == cudaSuccess &&
             cudaEventElapsedTime(&ms, span.start, span.stop) == cudaSuccess;
        return ms;
    };
    float ms[chonk_timing::count] = {}, named = 0;
    const float total = elapsed(data->total);
    for (int i = 0; i < data->used && ok; ++i) {
        const float span = elapsed(data->spans[i]);
        ms[data->spans[i].kind] += span;
        if (!data->spans[i].side) { named += span; }
    }
    auto destroy = [&](interval & span) {
        ok &= cudaEventDestroy(span.start) == cudaSuccess;
        ok &= cudaEventDestroy(span.stop) == cudaSuccess;
    };
    destroy(data->total);
    for (auto & span : data->spans) { destroy(span); }
    if (ok && layer >= 0) {
        GGML_LOG_INFO("single_sweep_ops layer=%d tile=%zu kind=%s mmq_q8_ms=%.4f quant_q8_1_ms=%.4f "
                      "conv_silu_ms=%.4f gdp3_mma_ms=%.4f fa_ms=%.4f indexer_ms=%.4f q8_tc_ms=%.4f hc_ms=%.4f "
                      "topk_ms=%.4f routed_ms=%.4f other_ms=%.4f total_ms=%.4f spans=%d dropped=%d\n",
                      layer, tile, kind, ms[mmq], ms[quant], ms[conv], ms[gdp], ms[fa], ms[indexer], ms[q8_tc], ms[hc],
                      ms[topk], ms[routed], total - named, total, data->used, data->dropped);
    }
    return ok;
}
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Match norm.cu's vectorized RMS path: one float4 per lane, then a warp sum.
static __device__ __forceinline__ float chonk_gdp_rms(float4 x, float width, float eps) {
    const float sum = x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    return rsqrtf(warp_reduce_sum(sum)/width + eps);
}

static __global__ void chonk_gdp_conv(const float * q, const float * k, const float * v, const float * history,
                                      const float * weights, float * out, int tokens, int tail, float eps, float scale) {
    using namespace chonk_pp;
    const int c = blockIdx.x*128 + threadIdx.x*4;
    const int first = blockIdx.y*chunk;
    const int base = c < nq ? 0 : c < nq + nk ? nq : nq + nk;
    const int stride = c < nq ? nq : c < nq + nk ? nk : chonk_pp::nv;
    const float * x = (c < nq ? q : c < nq + nk ? k : v) + (c - base);
    float a[4], b[4], d[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[j] = first ? x[(first-3)*stride+j] : history[3*(c+j)];
        b[j] = first ? x[(first-2)*stride+j] : history[3*(c+j)+1];
        d[j] = first ? x[(first-1)*stride+j] : history[3*(c+j)+2];
    }
    for (int i = first; i < first + chunk && i < tokens; ++i) {
        float z[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float * w = weights + 4*(c+j);
            const float e = x[i*stride+j];
            float y = 0.0f;
            y += a[j]*w[0];
            y += b[j]*w[1];
            y += d[j]*w[2];
            y += e*w[3];
            z[j] = ggml_cuda_op_silu_single(y + 0.0f);
            a[j] = b[j];
            b[j] = d[j];
            d[j] = e;
        }
        if (c < nq + nk) {
            const float rms = chonk_gdp_rms(make_float4(z[0], z[1], z[2], z[3]), 128.f, eps/128.f);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                z[j] = (rms*z[j])*scale;
            }
        }
        *reinterpret_cast<float4 *>(out + base*tokens + i*stride + (c - base)) = make_float4(z[0], z[1], z[2], z[3]);
    }
    if (!first) {
        for (int i = 0; i < tail; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[tokens*nc + (c+j)*tail + i] = x[(tokens-tail+i)*stride+j];
            }
        }
    }
}

static __global__ void chonk_gdp_post_norm(const float * x, const float * gate, const float * weight,
                                           float * dst, float eps) {
    const int col = 4*threadIdx.x;
    const int idx = blockIdx.x*64 + col;
    float z[4] = {};
    if (col < 64) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            z[j] = x[idx+j]*ggml_cuda_op_silu_single(gate[idx+j]);
        }
    }
    const float rms = chonk_gdp_rms(make_float4(z[0], z[1], z[2], z[3]), 64.f, eps);
    if (col < 64) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[idx+j] = (rms*z[j])*weight[(blockIdx.x%24)*64+col+j];
        }
    }
}

static bool chonk_gdp_post_norm_supported(const ggml_tensor * op) {
    auto matrix = [](const ggml_tensor * t) {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_is_matrix(t);
    };
    return matrix(op) && op->ne[0] == 64*24 && op->ne[1] > 0 && op->ne[1] <= INT_MAX/(64*24) &&
           matrix(op->src[0]) && ggml_are_same_shape(op, op->src[0]) &&
           matrix(op->src[1]) && ggml_are_same_shape(op, op->src[1]) &&
           matrix(op->src[2]) && op->src[2]->ne[0] == 64*24 && op->src[2]->ne[1] == 1;
}

static float chonk_gdp_eps(const ggml_tensor * op) {
    float eps;
    memcpy(&eps, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(eps));
    return eps;
}

static void chonk_gdp_post_norm_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    chonk_timing::scope timer(chonk_timing::conv, ctx.stream());
    auto src = [&](int i) { return static_cast<const float *>(dst->src[i]->data); };
    chonk_gdp_post_norm<<<ggml_nelements(dst)/64, 32, 0, ctx.stream()>>>(
            src(0), src(1), src(2), static_cast<float *>(dst->data), chonk_gdp_eps(dst));
}

static bool chonk_gdp_conv_supported(const ggml_tensor * op) {
    using namespace chonk_pp;
    auto matrix = [](const ggml_tensor * t) {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_is_matrix(t);
    };
    if (!matrix(op) || op->ne[0] != nc) { return false; }
    for (int i = 0; i < 5; ++i) {
        if (!matrix(op->src[i])) { return false; }
    }
    const auto tokens = op->src[0]->ne[1];
    return tokens >= 32 && tokens <= 2048 && op->ne[1] >= tokens+4 && op->ne[1] <= tokens+7 &&
           op->src[0]->ne[0] == nq && op->src[1]->ne[0] == nk && op->src[2]->ne[0] == chonk_pp::nv &&
           op->src[1]->ne[1] == tokens && op->src[2]->ne[1] == tokens &&
           ggml_nelements(op->src[3]) == 3*nc && op->src[4]->ne[0] == 4 && op->src[4]->ne[1] == nc;
}

// Two contiguous slabs match the layout consumed by the recurrence and sweep.
static __global__ void chonk_gdp_gates(const float * alpha, const float * beta, const float * bias,
                                      const float * a, float * dst, int n, float minimum) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = alpha[i]+bias[i%24];
        const float g = (x > 20.f ? x : log1pf(expf(x)))*a[i%24];
        dst[i] = minimum < 0.f ? fminf(fmaxf(g, minimum), 0.f) : g;
    } else if (i < 4*n) {
        dst[i] = 1.f/(1.f+expf(-beta[i-n]));
    }
}

static bool chonk_gdp_gates_supported(const ggml_tensor * op) {
    auto check = [](const ggml_tensor * t, int width, int rows) {
        return t && t->type == GGML_TYPE_F32 && ggml_is_matrix(t) && ggml_is_contiguous(t) &&
               t->ne[0] == width && t->ne[1] == rows;
    };
    const auto n = op->ne[1];
    return n >= 32 && n <= 2048 && check(op, 96, n) && check(op->src[0], 24, n) &&
           check(op->src[1], 72, n) && check(op->src[2], 24, 1) && check(op->src[3], 24, 1);
}

static void chonk_gdp_gates_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n = 24*int(dst->ne[1]);
    auto src = [&](int i) { return static_cast<const float *>(dst->src[i]->data); };
    float minimum;
    memcpy(&minimum, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(minimum));
    chonk_gdp_gates<<<(4*n+255)/256, 256, 0, ctx.stream()>>>(src(0), src(1), src(2), src(3),
            static_cast<float *>(dst->data), n, minimum);
}

static void chonk_gdp_conv_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace chonk_pp;
    const int tokens = int(dst->src[0]->ne[1]);
    static_assert(nc % 128 == 0, "partial block");
    const dim3 grid(nc/128, (tokens+chunk-1)/chunk);
    auto src = [&](int i) { return static_cast<const float *>(dst->src[i]->data); };
    chonk_timing::scope timer(chonk_timing::conv, ctx.stream());
    chonk_gdp_conv<<<grid, 32, 0, ctx.stream()>>>(src(0), src(1), src(2), src(3), src(4),
            static_cast<float *>(dst->data), tokens, int(dst->ne[1])-tokens, chonk_gdp_eps(dst), 1.f/sqrtf(128.f));
}

#endif

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    { "chonk_gdp_post_norm",             chonk_gdp_post_norm_supported,                  chonk_gdp_post_norm_forward },
    { "chonk_gdp_gates",                 chonk_gdp_gates_supported,                      chonk_gdp_gates_forward },
    { "chonk_gdp_conv",                  chonk_gdp_conv_supported,                       chonk_gdp_conv_forward },
#endif
    { "chonk_hc_read_rms",               chonk_hc::read_supported,                       chonk_hc::read_forward },
    { "chonk_hc_write",                  chonk_hc::write_supported,                      chonk_hc::write_forward },
    { "chonk_relu_sqr",                  chonk_hc::relu_sqr_supported,                   chonk_hc::relu_sqr_forward },
    { "chonk_sweep_causal",              chonk_sweep_mask_supported,                      chonk_sweep_mask_forward },
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    { "chonk_mtp_proxy",                chonk_proxy::supported,                          chonk_proxy::forward },
#endif
    { "ggml_internal_saxpy",             ggml_cuda_internal_saxpy_supported,             ggml_cuda_internal_saxpy             },
    { "ggml_internal_top_k_rows",        ggml_cuda_internal_top_k_rows_supported,        ggml_cuda_op_top_k_rows              },
    { "nova_gdn_gate_beta",              nova_omega_gdn::gate_beta_supported,            nova_omega_gdn::gate_beta_forward    },
    { "nova_gdn_conv_silu_l2norm",       nova_omega_gdn::conv_silu_l2norm_supported,     nova_omega_gdn::conv_silu_l2norm_forward },
    { "nova_gdn_rms_norm_gated",         nova_omega_gdn::rms_norm_gated_supported,       nova_omega_gdn::rms_norm_gated_forward },
    { "chonk_dflash2_conv",              chonk_dflash2_conv::supported,                  chonk_dflash2_conv::forward            },
    { "chonk_shexp_gate_add",            chonk_qwen4_elem::shexp_gate_add_supported,     chonk_qwen4_elem::shexp_gate_add_forward },
    { "chonk_hc_scale_silu",             chonk_qwen4_elem::hc_scale_silu_supported,      chonk_qwen4_elem::hc_scale_silu_forward },
    { "chonk_ple_conv1d_silu_add",       chonk_qwen4_elem::ple_conv1d_silu_add_supported, chonk_qwen4_elem::ple_conv1d_silu_add_forward },
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    { "ggml_internal_iq_mixed",         chonk_iq::supported,                            chonk_iq::mixed },
    { "ggml_internal_dualbank_split",   ggml_cuda_internal_dualbank_split_supported,    ggml_cuda_internal_dualbank_split },
    { "ggml_internal_cache_assign",      ggml_cuda_internal_cache_assign_supported,      ggml_cuda_internal_cache_assign      },
    { chonk_swap::op_id,                 ggml_cuda_internal_moe_route_swap_supported,    ggml_cuda_internal_moe_route_swap    },
    { chonk_psr::op_id,                  ggml_cuda_internal_moe_psr_supported,           ggml_cuda_internal_moe_psr           },
    { chonk_psr::scale_op_id,            ggml_cuda_internal_moe_psr_scale_supported,     ggml_cuda_internal_moe_psr_scale     },
    { chonk_coprune::op_id,              ggml_cuda_internal_moe_coprune_supported,       ggml_cuda_internal_moe_coprune       },
    { chonk_coprune::scale_op_id,        ggml_cuda_internal_moe_coprune_scale_supported, ggml_cuda_internal_moe_coprune_scale },
    { "ggml_internal_cache_soft_renorm", ggml_cuda_internal_cache_soft_renorm_supported, ggml_cuda_internal_cache_soft_renorm },
    { "ggml_internal_cache_book",        ggml_cuda_internal_cache_book_supported,        ggml_cuda_internal_cache_book        },
    { "ggml_internal_cache_fill",        ggml_cuda_internal_cache_fill_supported,        ggml_cuda_internal_cache_fill        },
    { "ggml_internal_host_call",         ggml_cuda_internal_host_call_supported,         ggml_cuda_internal_host_call         },
    { "ggml_internal_host_add",          ggml_cuda_internal_host_add_supported,          ggml_cuda_internal_host_add          },
    { "ggml_internal_cold_call",         ggml_cuda_internal_cold_call_supported,         ggml_cuda_internal_cold_call         },
    { "ggml_internal_cold_add",          ggml_cuda_internal_cold_add_supported,          ggml_cuda_internal_cold_add          },
#endif
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#include "chonk/hip-musa.cuh"
#endif
