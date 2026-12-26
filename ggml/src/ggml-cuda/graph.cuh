#pragma once

// CUDA graph capture and concurrent stream state, only needed by ggml-cuda.cu and fusion.cu

#include "common-context.cuh"
#include "ggml-cuda.h"
#include "ggml-chonk-cuda.h"
#include "ggml-chonk-pp.h"
#include "chonk/graph-cache-validate.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef USE_CUDA_GRAPH
// cudaGraphExecUpdate keeps stale kernel cluster dims (cuBLAS sm90), re-instantiate when they change
// TODO: add a test, fails on H100 (driver 590.48.01, CUDA runtime 12.9.79, cuBLAS 12.9.1.4) for F16 MUL_MAT with
//       ne01 1200 <-> 1040 (k=768, n=1024) between graph updates, see https://github.com/ggml-org/llama.cpp/pull/31284
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
#define USE_CUDA_GRAPH_CLUSTER_CHECK
#endif

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
// cluster dims of a clustered kernel node
struct ggml_cuda_graph_cluster {
    size_t   node;
    uint32_t x, y, z;

    bool operator==(const ggml_cuda_graph_cluster & other) const {
        return node == other.node && x == other.x && y == other.y && z == other.z;
    }
};
#endif

struct ggml_cuda_graph_instance {
    cudaGraphExec_t handle = nullptr;
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters;
#endif

    operator cudaGraphExec_t() const { return handle; }
};
#endif // USE_CUDA_GRAPH

namespace chonk_head { struct cache; }

struct ggml_cuda_graph {
    std::shared_ptr<chonk_head::cache> lm_head; // Keep captured addresses alive across cache replacement.
#ifdef USE_CUDA_GRAPH
    ~ggml_cuda_graph() {
        for (cudaGraphExec_t instance : instances) {
            CUDA_CHECK(cudaGraphExecDestroy(instance));
        }
    }
    // the ggml graph is captured as a series of CUDA graphs, so the GPU can run one chunk while the next is enqueued
    std::vector<ggml_cuda_graph_instance> instances;
    size_t num_nodes = 0;
    std::vector<cudaGraphNode_t> nodes;
    bool disable_due_to_gpu_arch = false;
    bool warmup_complete = false;
    uint64_t uid = 0;
    uint64_t buffer_epoch = 0;
    int64_t last_used_time = 0;
    using watch_entry = ggml_cuda_graph_watch_entry;
    std::vector<watch_entry> watches;
    using node_properties = ggml_cuda_graph_node_properties;
    std::vector<node_properties> node_props;

    static bool disabled_by_env() {
        // unset, empty and "0" keep the graphs on
        static const bool disabled = [] {
            const bool res = chonk_env_flag_default_off("GGML_CUDA_DISABLE_GRAPHS");
            if (res) {
                GGML_LOG_WARN("ggml_cuda: CUDA graphs are disabled by GGML_CUDA_DISABLE_GRAPHS=%s\n", getenv("GGML_CUDA_DISABLE_GRAPHS"));
            }
            return res;
        }();
        return disabled;
    }

    bool is_enabled() const {
        const bool disable_cuda_graphs_due_to_env = disabled_by_env();
        return !(disable_due_to_gpu_arch || disable_cuda_graphs_due_to_env || ggml_cuda_pool_debug_enabled());
    }
#endif
};

struct ggml_cuda_concurrent_event {
    std::vector<cudaEvent_t> join_events;
    cudaEvent_t              fork_event = nullptr;

    int                                          n_streams = 0;
    std::unordered_map<const ggml_tensor *, int> stream_mapping;

    // Original order of nodes in this concurrent region (before interleaving)
    // Used to restore grouping for fusion within streams
    std::vector<const ggml_tensor *> original_order;

    const ggml_tensor * join_node;

    ggml_cuda_concurrent_event() = default;

    ggml_cuda_concurrent_event(const ggml_cuda_concurrent_event &) = delete;
    ggml_cuda_concurrent_event & operator=(const ggml_cuda_concurrent_event &) = delete;

    explicit ggml_cuda_concurrent_event(int n_streams) : n_streams(n_streams) {
        join_events.resize(n_streams);

        for (size_t i = 0; i < join_events.size(); ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&join_events[i], cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    }

    ggml_cuda_concurrent_event(ggml_cuda_concurrent_event && other) noexcept
    : join_events(std::move(other.join_events))
    , fork_event(other.fork_event)
    , n_streams(other.n_streams)
    , stream_mapping(std::move(other.stream_mapping))
    , original_order(std::move(other.original_order))
    , join_node(other.join_node) {
        other.fork_event = nullptr;
    }

    // 1. check if any branches write to overlapping memory ranges (except the join node)
    // 2. check whether all srcs are either within the branch or outside the nodes covered by ggml_cuda_concurrent_event
    // we assume all nodes have the same buffer
    bool is_valid() const {
        std::vector<std::vector<std::pair<int64_t, int64_t>>> write_ranges;
        write_ranges.resize(n_streams);

        // get join_node's memory range to exclude from overlap checking.
        // multiple nodes can use join_node's buffer; we synchronize on the join node.
        const ggml_tensor * join_t     = join_node->view_src ? join_node->view_src : join_node;
        const int64_t       join_start = (int64_t) join_t->data;
        const int64_t       join_end   = join_start + ggml_nbytes(join_t);

        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer.
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // concurrent streams begin from 1
            write_ranges[stream - 1].emplace_back(t_start, t_end);
        }

        for (int i = 0; i < n_streams; ++i) {
            // sorts first by start then by end of write range
            std::sort(write_ranges[i].begin(), write_ranges[i].end());
        }

        bool writes_overlap = false;
        bool dependent_srcs = false;
        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // check if this buffer's write data overlaps with another stream's
            std::pair<int64_t, int64_t> data_range = std::make_pair(t_start, t_end);
            for (int i = 0; i < n_streams; ++i) {
                if (i == stream - 1) {
                    continue;
                }
                auto it = std::lower_bound(write_ranges[i].begin(), write_ranges[i].end(), data_range);

                if (it != write_ranges[i].end()) {
                    const std::pair<int64_t, int64_t> & other = *it;

                    // std::lower_bound returns the first element where other >= data_range (lexicographically).
                    // This guarantees other.first >= data_range.first.
                    // Therefore, overlap occurs iff other.first < data_range.second
                    // (i.e., the other range starts before this range ends).
                    if (other.first < data_range.second) {
                        GGML_LOG_DEBUG("Writes overlap for %s", tensor->name);
                        writes_overlap = true;
                        break;
                    }
                }
            }

            //check if all srcs are either in branch or don't have a branch
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (!tensor->src[i]) {
                    continue;
                }

                auto it = stream_mapping.find(tensor->src[i]);

                if (it == stream_mapping.end()) {
                    continue;
                }

                if (it->second != stream) {
                    dependent_srcs = true;
                    break;
                }
            }

            if (dependent_srcs || writes_overlap) {
                break;
            }
        }

        return !writes_overlap && !dependent_srcs;
    }

    ~ggml_cuda_concurrent_event() {
        if (fork_event != nullptr) {
            CUDA_CHECK(cudaEventDestroy(fork_event));
        }
        for (cudaEvent_t e : join_events) {
            if (e != nullptr) {
                CUDA_CHECK(cudaEventDestroy(e));
            }
        }
    }
};

struct ggml_cuda_graph_profile {
    static constexpr size_t width_bins = GGML_CUDA_CHONK_WIDTH_BINS;

    bool enabled = false;
    uint64_t graph_replays = 0, graph_captures = 0, graph_updates = 0, graph_update_fails = 0;
    uint64_t graph_eager = 0, eager_disabled = 0, eager_incompatible = 0, eager_warmup = 0;
    uint64_t warmup_resets = 0, evictions = 0, invalidations = 0, mmid_sync_incompat = 0;

    // Dispatch counters below record eager and CUDA-graph capture-time dispatches only, not cudaGraphLaunch replays.
    uint64_t mmid_mmvq[width_bins]          = {};
    uint64_t mmid_mmq_few[width_bins]       = {};
    uint64_t mmid_mmq[width_bins]           = {};
    uint64_t mmid_mmvf[width_bins]          = {};
    uint64_t mmid_mmf[width_bins]           = {};
    uint64_t mmid_sync_fallback[width_bins] = {};
    uint64_t mmid_fused_mmvq[width_bins]    = {};
    uint64_t mmid_fused_mmq[width_bins]     = {};
    uint64_t mmid_mxfp4_mmvq[width_bins]    = {};
    uint64_t mmid_mxfp4_mmq_few[width_bins] = {};
    uint64_t mmid_mxfp4_mmq[width_bins]     = {};
    uint64_t mm_mmvq[width_bins]            = {};
    uint64_t mm_mmq_few[width_bins]         = {};
    uint64_t mm_mmq[width_bins]             = {};
    uint64_t mm_cublas[width_bins]          = {};

    static inline size_t width_bin(int64_t w) {
        if (w <= 0) {
            return 0;
        }
        return w >= (int64_t) (width_bins - 1) ? width_bins - 1 : (size_t) w;
    }
};

#ifdef USE_CUDA_GRAPH
// Slot addresses are stable keys in cuda_graphs. A shape hit still requires full node validation.
struct ggml_cuda_graph_shapes {
    struct slot {
        const void * first = nullptr;
        int n_nodes = 0;
        uint64_t shape = 14695981039346656037ULL;
        uint64_t used = 0, uid = 0, epoch = 0;
    };
    static constexpr size_t max_slots = 128;

    static size_t active_slots() {
        static const size_t limit = []() -> size_t {
            const char * env = std::getenv("LLAMA_CUDA_GRAPH_SLOTS");
            if (env == nullptr || *env == '\0') {
                return max_slots;
            }
            char * end = nullptr;
            const long val = std::strtol(env, &end, 10);
            if (end != env && *end == '\0' && val > 0) {
                return std::clamp<size_t>(size_t(val), 1, max_slots);
            }
            return max_slots;
        }();
        return limit;
    }

    // 128 slots hold multi-split prompt subgraphs plus steady decode/verify/draft/ngram shapes without eviction.
    std::array<slot, max_slots> slots = {};
    uint64_t clock = 0;
    uint64_t buffer_epoch = 0;

    void reset() {
        for (auto & entry : slots) {
            entry = slot{};
        }
        clock = 0;
    }

    const void * select(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, ggml_cuda_graph_profile & profile) {
        const size_t n_slots = active_slots();
        if (graph->uid != 0) {
            for (size_t i = 0; i < n_slots; ++i) {
                auto & e = slots[i];
                if (e.uid == graph->uid && e.epoch == buffer_epoch && e.first == graph->nodes[0] &&
                    e.n_nodes == graph->n_nodes && ctx.cuda_graphs.count(&e) != 0) {
                    e.used = ++clock;
                    return &e;
                }
            }
        }
        slot key;
        key.first = graph->nodes[0];
        key.n_nodes = graph->n_nodes;
        // Include interior widths (e.g. verification) even when both ends have fixed shapes.
        for (int i = 0; i < graph->n_nodes; ++i) {
            const ggml_tensor * node = graph->nodes[i];
            key.shape = (key.shape ^ node->op) * 1099511628211ULL;
            for (int64_t dim : node->ne) {
                key.shape = (key.shape ^ uint64_t(dim)) * 1099511628211ULL;
            }
        }
        key.used = ++clock;
        slot * victim = nullptr;
        for (size_t i = 0; i < n_slots; ++i) {
            auto & entry = slots[i];
            if (ctx.cuda_graphs.count(&entry) == 0) {
                entry.used = entry.uid = entry.epoch = 0;
            } else if (entry.first == key.first && entry.n_nodes == key.n_nodes && entry.shape == key.shape) {
                entry.used = key.used;
                return &entry;
            }
            if (!victim || entry.used < victim->used) {
                victim = &entry;
            }
        }
        if (ctx.cuda_graphs.erase(victim) && profile.enabled) {
            ++profile.evictions;
        }
        *victim = key;
        return victim;
    }
};
#endif

struct ggml_cuda_stream_context {
    std::shared_ptr<chonk_head::cache> lm_head;
    bool lm_head_captured = false;
    ggml_cuda_graph_profile profile;
#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph_shapes shapes;
#endif
    std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> concurrent_events;

    void reset() {
        concurrent_events.clear();
    }
};
