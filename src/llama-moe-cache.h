#pragma once

#include "ggml-backend.h"
#include "llama-arch.h"

#include <functional>
#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;
struct llama_test_moe_cache_borrow_info;
struct llama_chonk_moe_snapshot;
struct llama_chonk_runtime_status;
struct llama_chonk_live_stats;
struct llama_chonk_moe_counters;

namespace chonk { struct VisitSchedule; struct PsrConfig; struct CoPruneConfig; }

// the experts in CPU memory: a pageable buffer is uploaded slower and cannot be read by the lookup in the graph
struct llama_moe_cache_host_experts {
    size_t  pinned_bytes    = 0;
    size_t  pageable_bytes  = 0;
    int32_t n_pinned_bufs   = 0;
    int32_t n_pageable_bufs = 0;
};

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    bool          biases;            // the gate or up projection of the experts has a bias
    bool          early = false;       // independent mixer follows the lookup
    bool          defer_early = false; // true when after_lookup is deferred to between_passes
    bool          sparse_ids = false;  // true when selected_experts may contain -1 slots (e.g. dual-bank streaming cold IDs)
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr

    // two passes: slots has -1 for the experts that are copied to the cache within the graph, slots_miss has their slots and -1 for the others
    // the first pass reads the cache while the experts are copied, the second pass follows the copies
    ggml_tensor * slots_miss = nullptr;

    // [n_expert_used, n_tokens] misses of a lookup within the graph that the cache computes from the host experts while the graph runs,
    // -1 for the other experts, or nullptr
    ggml_tensor * host_ids = nullptr;

    // true when a deferred after_lookup callback is expected to run in build_experts(between_passes)
    bool early_deferred = false;

    // Early hoisted cold-miss doorbell call (LLAMA_CHONK_CPU_COLD_MISS=1): issued before mixer/shared FFN
    // so host DDR5 GEMV overlaps the full mixer + shared FFN + GPU fill + GPU hot-expert window.
    ggml_tensor * cold_ticket = nullptr;
    ggml_tensor * cold_input  = nullptr;
    ggml_tensor * cold_sel    = nullptr;

    // [1, n_expert_used, n_tokens] renormalized router weights when AdapMoE Soft Top-K is active, else nullptr
    ggml_tensor * weights = nullptr;
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of MoE layers in CPU memory (host or other CPU buffers) in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
// for small ubatches the device does both within the graph, if it implements the ops and can read the host experts
// with a CPU share it then also calls the host from within the graph for the misses it leaves to the CPU, which are computed while the device computes the others
class llama_moe_cache {
public:
    // CUDA-only projection with two resident typed banks. Verify backend support before graph use.
    // map[e] = MX slot or bitwise complement of the IQ slot. ids contains logical IDs.
    static ggml_tensor * mixed_projection(ggml_context * ctx, ggml_tensor * iq, ggml_tensor * mx,
            ggml_tensor * map, ggml_tensor * ids, ggml_tensor * x) {
        ggml_tensor * args[] = { iq, x, ids, mx, map };
        return ggml_custom_4d(ctx, GGML_TYPE_F32, iq->ne[1], ids->ne[0], ids->ne[1], 1,
                args, 5, nullptr, 1, const_cast<char *>("ggml_internal_iq_mixed"));
    }

    // CUDA-only zero-copy splitter for CHONK_DUALBANK_STREAM=1:
    // Output [n_used, n_tokens, 2] I32: plane 0 = hot_ids (>=0 or -1), plane 1 = cold_ids (>=0 or -1).
    static ggml_tensor * dualbank_split(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * map,
            int32_t hot, int32_t cold) {
        ggml_tensor * args[] = { ids, map };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ids->ne[0], ids->ne[1], 2, 1,
                args, 2, nullptr, 1, const_cast<char *>("ggml_internal_dualbank_split"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = hot;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = cold;
        return res;
    }

    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // The order in which the graphs visit the layers, if it is not the order of their numbers (a looped model).
    // Call it before the first graph. false, and the order is unchanged, if s does not visit each cached layer once.
    bool set_schedule(const chonk::VisitSchedule & schedule);

    // Physical weight layer and loop cycle for KV slot / graph layer il (for REAP trace accumulation across looped passes).
    int32_t phys_layer_of(int32_t il) const;
    int32_t cycle_of(int32_t il) const;

    // true if some experts are in a CPU buffer that is not host memory: they can only be read from the cache
    static bool required(const llama_model & model);

    // the experts of a model in CPU memory, also without a cache
    static llama_moe_cache_host_experts host_experts(const llama_model & model);

    // the experts that this cache reads, mmap'd weights that it page-locked in place count as pinned
    llama_moe_cache_host_experts host_experts() const;

    // fills in the fields of the cache
    void runtime_status(llama_chonk_runtime_status & out) const;
    void live_stats(llama_chonk_live_stats & out) const;
    void fast_counters(llama_chonk_moe_counters & out, bool sync = false) const;

    // the experts of w in the cache of the device of layer il, nullptr if w is not cached there
    // for borrowed layers, the banks of the graph being built, nullptr if it has none
    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il) const;

    // the experts of w in the caches of all devices
    std::vector<ggml_tensor *> get_experts_all(const ggml_tensor * w) const;

    // a matmul that reads the cached experts of w runs on the device of the cache
    // unlike weights, the banks in a compute buffer do not keep the matmul on their device
    void set_matmul_backend(const llm_graph_context & g, ggml_tensor * mm, const ggml_tensor * w, int32_t il) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // True only for a device lookup with side-stream fills.
    bool can_prefetch(const llm_graph_context & g, int32_t il) const;
    // CHONK_FATE_PREFETCH=1: the number of experts of layer il to predict in this graph and to pass to build_lookahead_prefetch, 0 for none
    int32_t fate_prefetch(const llm_graph_context & g, int32_t il) const;

    // Optional 0.000-KLD cross-layer lookahead prefetch (A05): asynchronously stage up to max_prefetch
    // predicted cold misses for layer il on the side copy stream (in-graph, CUDA-Graph safe, no CPU doorbell).
    void build_lookahead_prefetch(const llm_graph_context & g, int32_t il,
            ggml_tensor * up_exps, ggml_tensor * down_exps,
            ggml_tensor * selected_experts, int32_t max_prefetch, float promote_crf = 0.f) const;

    // U3 SP-MoE layer l -> l+1 speculative prefetch eligibility and epoch lifecycle (LLAMA_CHONK_SPMOE_PREFETCH=1).
    bool spmoe_can_lookahead(const llm_graph_context & g, int32_t il) const;
    void spmoe_epoch_open (int32_t seq_id);
    void spmoe_draft_hint (int32_t seq_id, int32_t depth, int32_t prev_tok, int32_t proposed_tok);
    void spmoe_epoch_seal (int32_t seq_id);
    void spmoe_epoch_close(int32_t seq_id, int32_t kept_depth, bool mismatch);

    // Bounded resident substitution after the exact top-k (--moe-cache-bias, see ggml-chonk-route-swap.h).
    // Without route_swap_enable and llama_cparams::route_swap_on, the graph is not changed.
    float route_swap_enable(float beta); // allocates the state. Returns the bias in effect, 0 if no group can substitute
    void route_swap_counts(uint64_t & swaps, uint64_t & rows, uint64_t & skipped, float & ewma) const; // synchronizes
    void route_swap_begin(const llm_graph_context & g) const; // before the first lookup of a graph: snapshot the residency
    ggml_tensor * build_route_swap(const llm_graph_context & g, int32_t il, ggml_tensor * selected_experts,
            ggml_tensor * score, ggml_tensor * probs) const;

    // Wave A4a PSR (--chonk-fast / CHONK_FAST_PSR=1, see ggml-chonk-psr.h). Mutually exclusive with route_swap.
    bool fast_router_allowed(llm_arch arch, uint32_t gating, bool biased, uint32_t groups) const;
    bool psr_enable(const chonk::PsrConfig & cfg);
    uint32_t psr_max_tokens() const;
    ggml_tensor * build_psr(const llm_graph_context & g, int32_t il, ggml_tensor * selected_experts,
            ggml_tensor * score, ggml_tensor * probs, ggml_tensor ** psr_op_out = nullptr) const;
    ggml_tensor * build_psr_scale(const llm_graph_context & g, int32_t il, ggml_tensor * weights,
            ggml_tensor * psr_op) const;

    // Wave D2 LuckySpec CoPrune-Cost (CHONK_COPRUNE=1, see ggml-chonk-coprune.h). Mutually exclusive with route_swap and PSR.
    bool coprune_enable(const chonk::CoPruneConfig & cfg);
    ggml_tensor * build_coprune(const llm_graph_context & g, int32_t il, ggml_tensor * selected_experts,
            ggml_tensor * score, ggml_tensor * probs, ggml_tensor ** coprune_op_out = nullptr) const;
    ggml_tensor * build_coprune_scale(const llm_graph_context & g, int32_t il, ggml_tensor * weights,
            ggml_tensor * coprune_op, bool apply_scale) const;

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    //    optional router_weights enables cache-aware Soft Top-K cold-tail pruning when LLAMA_CHONK_SOFT_TOPK_TAU > 0
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts,
            ggml_tensor * router_weights = nullptr) const;

    // Optional early host launch (before independent mixer + shared FFN) for direct cold-miss CPU compute.
    bool can_cold_call_early(const llama_moe_cache_lookup & lookup) const;
    void build_host_call_early(const llm_graph_context & g, llama_moe_cache_lookup & lookup, ggml_tensor * cur, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    // when two passes are built, optional between_passes runs after the cached-hit pass and before the miss pass
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data,
            const std::function<void()> & between_passes = {}) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // for large batches: queue an upload of size bytes at offset of the host experts w to the copy dst of w with direct I/O
    // bulk: the batch uses most experts of the layer
    // returns false if direct I/O is not used for w
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size, bool bulk);

    // for large batches: hint that the used experts of the pageable host experts w are uploaded soon through the page cache
    void will_need_experts(const ggml_tensor * w, const std::vector<bool> & used, bool bulk) const;

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(ggml_backend_t backend);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // fill the empty slots of every group with whole layers, front to back, until each group is full, once, after borrowing
    // LLAMA_MOE_CACHE_WARMUP=0 disables it
    void warmup();

    // borrowing: each device caches its last layers in the part of its compute buffer that only the large ubatches use
    // the graphs of small ubatches have the banks as their first tensors, the large ubatches overwrite them

    // Large MUL_MAT_ID graphs copy host experts through scheduler scratch.
    struct prefill_totals {
        size_t layers, h2d, d2d;
        double joins_ms, ids_ms;
    };
    prefill_totals prefill_counts() const;
    bool supports_superbatch() const;

    // One-shot, exclusive bulk graph. The scheduler owns no staged weights.
    ggml_backend_t sweep_backend() const;
    bool begin_single_sweep_prefill(ggml_backend_sched_t sched, uint32_t rows, uint32_t tiles);
    bool prime_single_sweep();
    bool wait_single_sweep(int il);
    bool consume_single_sweep(int il);
    bool sweep_weights(int il, const void * & up, const void * & down) const;
    bool end_single_sweep_prefill(size_t & h2d, size_t & d2d);
    bool begin_prefill(ggml_backend_sched_t sched, uint32_t tokens, bool eligible,
            int32_t seq_id = -1, int32_t pos_begin = -1, int32_t pos_end = -1, uint32_t sweep_tiles = 0);
    ggml_tensor * prefill_weight(const llm_graph_context & g, ggml_tensor * w, int32_t il) const;
    bool prepare_prefill(ggml_cgraph * graph);
    bool prestage_layer(size_t ordinal);
    bool stage_layer(size_t ordinal);
    bool end_prefill();

    // the largest ubatch that copies no host experts to a device, 0 if none
    uint32_t borrow_n_tokens() const;

    // effective min in-graph token limit across all cached groups (clamped by borrow_n_tokens and slot capacity), 0 if unavailable
    uint32_t max_in_graph_tokens() const;

    // the same for one device of a model, before a cache exists: 0 also if the device cannot lend its compute buffer (see borrow_backends)
    static uint32_t borrow_n_tokens(const llama_model & model, ggml_backend_dev_t dev);

    // the devices that can lend their compute buffer
    std::vector<ggml_backend_t> borrow_backends() const;

    // borrow up to size bytes of the compute buffer of the device, once per context
    // plan_only: nothing moves to the compute buffer, borrow_size gives what would (for a model that is loaded without allocations)
    void borrow(ggml_backend_t backend, size_t size, bool plan_only = false, uint32_t width = 0);
    bool borrow_active() const;

    // size of the experts that the compute buffer of a device holds, nullptr for all the devices
    size_t borrow_size(ggml_backend_dev_t dev) const;

    // the banks must be filled again, e.g. a graph without them used the compute buffer
    void borrow_invalidate();

    // add the banks to the graph of a small ubatch (decoder: not an encoder graph)
    void build_borrow(const llm_graph_context & g, bool decoder) const;

    llama_test_moe_cache_borrow_info borrow_info(ggml_backend_dev_t dev) const;

    // Opt-in snapshot of cumulative per-group and per-layer stats for LLAMA_CHONK_PROFILE=1 (read-only, no state reset).
    bool profile_snapshot(llama_chonk_moe_snapshot & out) const;

    // Opt-in lossless startup expert-pool seeding (CHONK_STARTUP_SEED=1, default OFF).
    // Pre-populates VRAM cache slots from pinned host RAM before token 1 (zero NVMe reads).
    size_t startup_seed(bool can_lease = false);

private:
    friend struct llama_test_moe_inputs;
    struct impl;
    std::unique_ptr<impl> pimpl;

    explicit llama_moe_cache(std::unique_ptr<impl> pimpl); // for llama_test_moe_inputs
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
