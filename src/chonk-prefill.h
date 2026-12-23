#pragma once

// Host-side prefill policy and graph helpers. No CUDA, so the CPU unit tests use the same code.

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

// ---- Superbatch and single sweep ----

namespace chonk_pp {

constexpr uint64_t mib = 1ull << 20;

inline bool single_sweep() {
    static const bool enabled = [] {
        const char * s = std::getenv("CHONK_PP_SINGLE_SWEEP");
        return s && std::strcmp(s, "1") == 0;
    }();
    return enabled;
}

constexpr uint64_t sweep_headroom = 512*mib;

inline bool grouped_sweep() {
    const char * v = std::getenv("CHONK_PP_SINGLE_SWEEP_GROUPED");
    return single_sweep() && (!v || !std::strcmp(v,"1"));
}

// The MTP drafter reads one hidden row per prompt token. The sweep writes them only to the
// device buffer, a host copy would move about 400 MB per prompt.
inline bool sweep_nextn(bool host_rows, bool device_rows, bool opted_in, uint32_t n, uint32_t n_batch) {
    return (!host_rows && !device_rows) || (opted_in && host_rows && device_rows && n <= n_batch);
}

// The sweep streams every expert with asynchronous copies from pinned memory. With LLAMA_MOE_CACHE_WILLNEED=1 the experts
// are meant to stay pageable and are read through the page cache, so the legacy decode serves them.
inline bool sweep_source_ok(bool all_pinned, bool will_need) {
    return all_pinned && !will_need;
}

// llama_decode result of a sweep that stopped early: 2 cancelled, -3 failed with state applied, 0 declined.
inline int sweep_stopped(bool cancelled, bool applied) {
    return cancelled ? 2 : applied ? -3 : 0;
}

struct layer_plan {
    struct range { uint32_t start, count; };
    uint32_t rows = 0, width = 0, physical = 0, tail = 0;
    bool grouped = false;

    uint32_t tiles(uint32_t start = 0) const {
        return start >= rows ? 0 : (std::min(rows-start, width) + physical-1)/physical;
    }
    range tile(uint32_t index, uint32_t start = 0) const {
        if (index >= tiles(start)) { return {rows, 0}; }
        const uint32_t size = std::min(width, rows-start);
        // Avoid a verifier-sized last tile within a window.
        const auto boundary = [&](uint32_t i) {
            const uint32_t off = std::min(i*physical, size);
            return off && off < size && size-off < 128 ? size-128 : off;
        };
        return {start + boundary(index), boundary(index+1) - boundary(index)};
    }
    uint64_t rank_bytes() const { return uint64_t(physical)*10*768*4; }
    uint64_t streams_bytes() const { return uint64_t(width)*3*3072*4; }
    // Reuse the same arena between mixer, routed and shared graphs. Grouped
    // Down needs one FP32 plane per rank, plus <=256 MiB for packing and Up.
    uint64_t scratch_bytes() const {
        return grouped ? std::max<uint64_t>(768*mib, uint64_t(width)*10*768*4 + 256*mib) : 1216*mib;
    }
    uint64_t extra_bytes() const {
        const uint64_t routes = grouped ? uint64_t(width)*(768+10+10)*4 : 0;
        // Reserve one fixed full-context index slab, two control words and
        // alignment for eight tensors. Keep row costs exact at window edges.
        return streams_bytes()+scratch_bytes()+routes+32768*8+4096;
    }
    static layer_plan make(uint32_t n, uint32_t t, uint64_t cap, uint64_t fixed, bool output, bool grouped = false) {
        if (n < 4096 || n > 32768 || (t != 1024 && t != 2048) || fixed > cap) {
            return {};
        }
        const uint32_t tail = output || n > 32764 ? 4 : 0;
        for (uint32_t w : {32764u, 16384u, 8192u}) {
            layer_plan p{n-tail, std::min(w, n-tail), t, tail, grouped};
            if (p.extra_bytes() <= cap-fixed) {
                // Keep the last logical window out of the verifier range too.
                const auto last = p.rows % p.width;
                if (last && last < 128) { p.width -= 128; }
                return p;
            }
        }
        return {};
    }
};

// Advance only after the matching CUDA enqueue succeeds. An abort must drain
// both streams before discarding a partial generation.
struct sweep_bank {
    enum phase { free, filling, up, down, reading } state = free;
    uint64_t generation = 0;
    uint32_t remaining = 0;

    bool stage(uint32_t tiles) {
        if (state != free || !tiles || generation == UINT64_MAX) { return false; }
        ++generation;
        remaining = tiles;
        state = filling;
        return true;
    }
    bool ready_up() {
        if (state != filling) { return false; }
        state = up;
        return true;
    }
    bool ready_down() {
        if (state != up) { return false; }
        state = down;
        return true;
    }
    bool wait(uint64_t gen) {
        if (state != down || gen != generation) { return false; }
        state = reading;
        return true;
    }
    bool consume(uint64_t gen) {
        if (state != reading || gen != generation || !remaining) { return false; }
        --remaining;
        return true;
    }
    bool release(uint64_t gen) {
        if (state != reading || gen != generation || remaining) { return false; }
        drained();
        return true;
    }
    void drained() { state = free; remaining = 0; }
};

inline bool enabled() {
    static const bool active = [] {
        const char * flag = std::getenv("CHONK_PP_LAYER_MAJOR");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return active;
}

inline int64_t fit_margin(int64_t requested, int64_t total, bool active) {
    constexpr int64_t MiB = 1024*1024;
    if (!active || total < 28000*MiB) {
        return requested;
    }
    return std::max(requested, (total >= 28*1024*MiB ? 7680 : 4096)*MiB);
}

inline uint32_t prompt_width(uint32_t chunk, uint32_t reserved, bool samplers, uint32_t outputs) {
    return reserved && outputs <= 1 && (!samplers || outputs == 0) ? reserved : chunk;
}

inline bool checkpoint_at(int remaining, int batch, int chunk, bool wide_prompt) {
    return remaining == std::min(batch, 4) || (!wide_prompt && remaining == std::min(batch, 4 + chunk));
}

inline uint32_t max_width(const char * value) {
    if (!value || !*value || std::strspn(value, "0123456789") != std::strlen(value)) {
        return 8192;
    }
    const auto n = std::strtoull(value, nullptr, 10);
    return n <= UINT32_MAX ? uint32_t(n) : 8192;
}

// One lease per scheduler invocation, including partial windows and aborted graphs.
template<class Cache>
struct prefill_guard {
    Cache * cache = nullptr;
    prefill_guard() = default;
    prefill_guard(const prefill_guard &) = delete;
    prefill_guard & operator=(const prefill_guard &) = delete;

    template<class Scheduler>
    bool begin(Cache * candidate, Scheduler sched, uint32_t tokens, bool eligible,
               int32_t seq, int32_t start, int32_t end) {
        if (!candidate || cache || !candidate->begin_prefill(sched, tokens, eligible, seq, start, end)) {
            return false;
        }
        cache = candidate;
        return true;
    }

    bool finish() {
        auto * active = cache;
        cache = nullptr;
        return !active || active->end_prefill();
    }
    ~prefill_guard() { finish(); }
};

// Bound each window to eight physical chunks and keep dense masks within 2^30 cells.
template<class Fits>
uint32_t reserve_width(uint32_t chunk, uint32_t batch, uint32_t ctx, Fits fits,
                       uint32_t cap = max_width(std::getenv("CHONK_PP_SUPERBATCH_MAX"))) {
    if (chunk < 2048 || chunk > 4096 || batch < 8192 || ctx == 0) {
        return 0;
    }
    const auto limit = std::min({cap, batch, ctx, (1u << 30)/ctx});
    for (uint32_t n = std::min(8u, limit/chunk); n >= 2; --n) {
        if (fits(n*chunk)) {
            return n*chunk;
        }
    }
    return 0;
}

inline bool single_prompt(uint32_t n, const int32_t * counts, const int32_t * const * ids, const int32_t * pos, uint32_t minimum = 8192) {
    if (n < minimum || !counts || !ids || !pos) {
        return false;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (counts[i] != 1 || !ids[i] || ids[i][0] != ids[0][0] || pos[i] != int64_t(pos[0]) + i) {
            return false;
        }
    }
    return true;
}

// Union all rows of a MUL_MAT_ID input. Strides count int32 elements.
inline bool collect(std::vector<bool> & used, size_t experts, const int32_t * data,
                    int64_t picks, int64_t rows, size_t pick_stride, size_t row_stride) {
    used.assign(experts, false);
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t pick = 0; pick < picks; ++pick) {
            const int32_t id = data[row*row_stride + pick*pick_stride];
            if (id >= 0) {
                if (size_t(id) >= experts) {
                    return false;
                }
                used[id] = true;
            }
        }
    }
    return true;
}

} // namespace chonk_pp

// ---- Sweep views ----

namespace chonk_pp {

// The single-stream CUDA evaluator launches immediately and keeps no captured
// graph. Only rebind views of the external window, never scheduler allocations,
// weight banks, attention indices or recurrent state. ggml flattens nested
// view_src pointers, so remember the within-tile offset of each alias.
struct sweep_views {
    struct binding {
        ggml_tensor * t;
        size_t stride, inner;
    };
    std::vector<binding> refs;

    bool capture(ggml_cgraph * gf, ggml_tensor * streams, ggml_tensor * latent,
                 ggml_tensor * ids, ggml_tensor * weights, size_t start, size_t rows) {
        refs.clear();
        auto add = [&](ggml_tensor * t) {
            if (!t || !t->view_src) { return true; }
            auto * base = t->view_src;
            if (base != streams && base != latent && base != ids && base != weights) { return true; }
            for (auto & ref : refs) { if (ref.t == t) { return true; } }
            const size_t stride = base == streams ? 3072*base->nb[1] : base->nb[1];
            if (t->view_offs < start*stride || t->view_offs+ggml_nbytes(t) > (start+rows)*stride ||
                t->data != static_cast<char *>(base->data)+t->view_offs) { return false; }
            refs.push_back({t, stride, t->view_offs-start*stride});
            return true;
        };
        for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
            auto * node = ggml_graph_node(gf, k);
            if (!add(node)) { return false; }
            for (auto * src : node->src) { if (!add(src)) { return false; } }
        }
        return !refs.empty();
    }

    bool bind(size_t start) const {
        for (auto & ref : refs) {
            auto * t = ref.t;
            auto * base = t->view_src;
            const size_t off = start*ref.stride+ref.inner;
            if (off+ggml_nbytes(t) > ggml_nbytes(base)) { return false; }
            t->view_offs = off;
            t->data = static_cast<char *>(base->data)+off;
            if (t->op == GGML_OP_VIEW && t->src[0] == base) {
                std::memcpy(t->op_params, &off, sizeof(off));
            }
        }
        return true;
    }
};

} // namespace chonk_pp

// ---- Hyper-connections ----

namespace chonk_pp {

// On by default inside the single sweep. CHONK_SWEEP_FUSE_HC=0 restores the original graph.
inline bool fuse_hc() {
    const char * v = std::getenv("CHONK_SWEEP_FUSE_HC");
    return single_sweep() && (!v || std::strcmp(v, "0") != 0);
}

inline ggml_tensor * hc_param(ggml_tensor * op, float value) {
    static_assert(sizeof(value) == sizeof(op->op_params[0]), "op_params are 32-bit");
    std::memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS], &value, sizeof(value));
    return op;
}

// rms_norm(weights @ streams)*norm. streams [3, n_embd*n_tokens] -> [n_embd, n_tokens]
inline ggml_tensor * hc_read(ggml_context * ctx, ggml_tensor * streams, ggml_tensor * weights, ggml_tensor * norm, float eps) {
    ggml_tensor * args[] = { streams, weights, norm };
    return hc_param(ggml_custom_4d(ctx, GGML_TYPE_F32, norm->ne[0], streams->ne[1]/norm->ne[0], 1, 1,
            args, 3, nullptr, 1, const_cast<char *>("chonk_hc_read_rms")), eps);
}

// streams = mix @ streams + weights*update, written over streams.
//
// Each column is loaded before its three results are stored, and no thread touches the column of another
// thread, so the kernel itself may run in place. The graph has to order every OTHER reader of the old
// streams before this node. A reader that `update` depends on is ordered already. Any other reader must be
// reachable from `after`: ggml appends sources before the node that uses them, so an edge is enough.
inline ggml_tensor * hc_write(ggml_context * ctx, ggml_tensor * streams, ggml_tensor * mix, ggml_tensor * weights,
                              ggml_tensor * update, ggml_tensor * after) {
    ggml_tensor * args[] = { mix, weights, update, after };
    return ggml_custom_inplace(ctx, streams, args, after ? 4 : 3, nullptr, 1, const_cast<char *>("chonk_hc_write"));
}

// True when no node reads the old contents of `streams` after a write into it. The sweep checks every graph it builds.
inline bool hc_ordered(ggml_cgraph * gf, const ggml_tensor * streams) {
    const ggml_tensor * written = nullptr;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const auto * node = ggml_graph_node(gf, i);
        const bool copy = node->op == GGML_OP_CPY;
        for (int j = 0; written && j < (copy ? 1 : GGML_MAX_SRC); ++j) { // src[1] of a copy is its destination
            const auto * src = node->src[j];
            if (!src || (src != streams && src->view_src != streams)) { continue; }
            while (src && src != written && src->view_src == streams) { src = src->src[0]; }
            if (src != written) { return false; }
        }
        if (node->view_src == streams && (copy || node->op == GGML_OP_CUSTOM)) { written = node; }
    }
    return true;
}

// sqr(relu(limit*tanh(x/limit))), or sqr(relu(x)) without a limit
inline ggml_tensor * relu_sqr(ggml_context * ctx, ggml_tensor * x, float limit) {
    return hc_param(ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
            &x, 1, nullptr, 1, const_cast<char *>("chonk_relu_sqr")), limit);
}

} // namespace chonk_pp

// ---- GDP stream overlap ----

// CHONK_GDP3_STREAM_OVERLAP=1: run the GDP kernel of tile i on a second CUDA stream while stream 0 works on the
// neighboring tiles. All data that crosses the streams lives in two fixed slots, tile i uses slot i%2.
//   A(i) stream 0:  read the streams, projections, convolution. Writes conv, g, beta and gate of the slot.
//   B(i) stream 1:  the GDP kernel. Reads the slot and the recurrent state, writes out and the new state.
//   C(i) stream 0:  post norm, output projection, write into the streams. Reads out and gate of the slot.
namespace chonk_pp {

// The only shape the kernel has: 24 heads, 128 keys, 64 values, 3 updates per token.
constexpr int64_t gdp_out = 24*64;
constexpr int64_t gdp_channels = 24*(128 + 3*(128 + 64));
constexpr int64_t gdp_state = 24*64*128;  // F32 values of one recurrent row
constexpr int64_t gdp_qk = 24*128;            // one key per head, the slabs are q (1), k (3) and v per token
constexpr int64_t gdp_suffix = 3 + 1;     // history rows behind the tokens, one rollback slot
static_assert(gdp_channels == 16896 && gdp_state % gdp_out == 0, "GDP layout");

enum gdp_stage { GDP_STAGE_NONE, GDP_STAGE_PRE, GDP_STAGE_POST };

// ne[2] is the slot. The kernel appends the new state to its output, so out has 128 more rows.
struct gdp_slots {
    ggml_tensor * conv = nullptr;
    ggml_tensor * g    = nullptr;
    ggml_tensor * beta = nullptr;
    ggml_tensor * gate = nullptr;
    ggml_tensor * out  = nullptr;

    static gdp_slots make(ggml_context * ctx, int64_t rows) {
        auto add = [&](int64_t width, int64_t n) { return ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, n, 2); };
        gdp_slots s;
        s.conv = add(gdp_channels, rows + gdp_suffix);
        s.g    = add(24, rows);
        s.beta = add(24*3, rows);
        s.gate = add(gdp_out, rows);
        s.out  = add(gdp_out, rows + gdp_state/gdp_out);
        return s;
    }
    std::array<ggml_tensor *, 5> all() const { return {conv, g, beta, gate, out}; }

    static ggml_tensor * view(ggml_context * ctx, ggml_tensor * t, int64_t rows, int slot) {
        return ggml_view_2d(ctx, t, t->ne[0], rows, t->nb[1], slot*t->nb[2]);
    }
    static float * data(const ggml_tensor * t, int slot) {
        return reinterpret_cast<float *>(static_cast<char *>(t->data) + slot*t->nb[2]);
    }
};

constexpr uint64_t gdp_slot_bytes(uint64_t rows) {
    return 4*(gdp_channels*(rows + gdp_suffix) + (24 + 24*3 + gdp_out + gdp_out)*rows + gdp_state);
}
constexpr uint64_t gdp_overlap_bytes(uint64_t rows) { return 2*gdp_slot_bytes(rows); }
constexpr uint64_t gdp_overlap_slack = 4096; // alignment

// The slots are extra. They must fit beside the planned window and never make it smaller.
inline bool gdp_overlap_fits(uint64_t extra, uint64_t rows, uint64_t cap, uint64_t fixed) {
    return fixed < cap && extra < cap - fixed && gdp_overlap_bytes(rows) + gdp_overlap_slack < cap - fixed - extra;
}

struct gdp_overlap_config {
    bool grouped, compact, fused, v2, tree;
    int64_t d, v, h, r, d_conv;
    uint32_t n_ubatch, n_rs_seq;
    int stride;
};

// Null when the overlap can run, otherwise the reason to keep the serial path.
inline const char * gdp_overlap_declined(const gdp_overlap_config & c) {
    if (!c.grouped) { return "needs the grouped sweep"; }
    if (!c.compact || c.d != 128 || c.v != 64 || c.h != 24 || c.r != 3 || c.d_conv != 4) { return "unsupported GDP shape"; }
    if (c.n_ubatch > 2048) { return "needs n_ubatch <= 2048"; }
    if (!c.fused) { return "needs CHONK_GDP3_FUSE_CONV_COPY=1 or CHONK_GDP3_FUSE_NORM=1"; }
    if (!c.v2) { return "needs CHONK_GDP3_V2=1"; }
    // With several rollback slots per tile the serial path does not take the V2 kernel either.
    if (c.tree || c.n_rs_seq > 3 || (c.n_rs_seq && !c.stride)) { return "needs a single rollback slot"; }
    return nullptr;
}

// Host launch order of one layer. Each call only enqueues. The streams are ordered by
//   ready(s): stream 0 records the end of A into slot s. gdp(i, s) waits for it on stream 1 and records its own end.
//   wait(s):  stream 0 waits for the last gdp of slot s.
// A(i+2) overwrites slot s only after C(i), which stream 0 orders, and B(i), which C(i) waited for. The wait in front
// of A repeats that edge, so that A does not depend on the position of C. The last C waits for the last gdp, so the
// next pass on stream 0 finds the final state.
struct gdp_overlap_ops {
    std::function<bool(uint32_t)> begin, end;
    std::function<bool(uint32_t, int)> pre, gdp, post;
    std::function<bool(int)> ready, wait;
};
inline bool gdp_overlap_run(uint32_t tiles, const gdp_overlap_ops & ops) {
    for (uint32_t i = 0; i < tiles; ++i) {
        const int s = i%2;
        if (!ops.begin(i) || (i >= 2 && !ops.wait(s)) || !ops.pre(i, s) || !ops.ready(s) || !ops.gdp(i, s)) { return false; }
        if (i && (!ops.wait(1-s) || !ops.post(i-1, 1-s))) { return false; }
        if (i+1 == tiles && (!ops.wait(s) || !ops.post(i, s))) { return false; }
        if (!ops.end(i)) { return false; }
    }
    return true;
}

// Let `op` write straight into `view`. src[5] is the destination that the CUDA caches invalidate for custom ops.
inline void gdp_write_to(ggml_tensor * op, ggml_tensor * view) {
    GGML_ASSERT(op->op == GGML_OP_CUSTOM && !op->view_src && !op->data && !op->src[5] && view->view_src);
    GGML_ASSERT(op->type == view->type && ggml_are_same_shape(op, view) && ggml_are_same_stride(op, view));
    op->view_src = view->view_src;
    op->view_offs = view->view_offs;
    op->data = view->data;
    op->src[5] = view;
}

// Moves the slot views of a held graph to the other slot, like sweep_views does for the tiles.
struct gdp_slot_views {
    struct binding { ggml_tensor * t; size_t inner; };
    std::vector<binding> refs;

    bool capture(ggml_cgraph * gf, const gdp_slots & slots, int slot) {
        refs.clear();
        auto add = [&](ggml_tensor * t) {
            if (!t || !t->view_src) { return true; }
            for (auto * base : slots.all()) {
                if (t->view_src != base) { continue; }
                for (auto & ref : refs) { if (ref.t == t) { return true; } }
                const size_t start = slot*base->nb[2];
                if (t->view_offs < start || t->view_offs + ggml_nbytes(t) > start + base->nb[2] ||
                    t->data != static_cast<char *>(base->data) + t->view_offs) { return false; }
                refs.push_back({t, t->view_offs - start});
            }
            return true;
        };
        for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
            auto * node = ggml_graph_node(gf, k);
            if (!add(node)) { return false; }
            for (auto * src : node->src) { if (!add(src)) { return false; } }
        }
        return !refs.empty();
    }

    void bind(int slot) const {
        for (auto & ref : refs) {
            auto * base = ref.t->view_src;
            const size_t off = slot*base->nb[2] + ref.inner;
            ref.t->view_offs = off;
            ref.t->data = static_cast<char *>(base->data) + off;
            if (ref.t->op == GGML_OP_VIEW && ref.t->src[0] == base) {
                std::memcpy(ref.t->op_params, &off, sizeof(off));
            }
        }
    }
};

// A held graph is launched without the scheduler, which only remembers its last graph. That is valid when the
// scheduler changed nothing in it: no input copies and no convert scratch, both of which the next graph frees.
struct gdp_graph_sources {
    std::vector<ggml_tensor *> refs;

    static std::vector<ggml_tensor *> collect(ggml_cgraph * gf) {
        std::vector<ggml_tensor *> out;
        for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
            auto * node = ggml_graph_node(gf, k);
            out.push_back(node);
            out.insert(out.end(), node->src, node->src + GGML_MAX_SRC);
        }
        return out;
    }
    void take(ggml_cgraph * gf) { refs = collect(gf); }
    bool unchanged(ggml_cgraph * gf) const {
        for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) { if (ggml_graph_node(gf, k)->extra) { return false; } }
        return refs == collect(gf);
    }
};

inline bool gdp_view_op(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
           t->op == GGML_OP_TRANSPOSE;
}

// True when a node clears the recurrent row `head` of `states`. The kernel of tile 0 reads it on the other stream.
inline bool gdp_clears_state(ggml_cgraph * gf, const ggml_tensor * states, int64_t head) {
    const auto * base = states->view_src ? states->view_src : states;
    const size_t offs = states->view_offs + head*states->nb[1];
    for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
        const auto * node = ggml_graph_node(gf, k);
        float value = 1.0f;
        std::memcpy(&value, node->op_params, sizeof(value));
        if (node->op == GGML_OP_FILL && value == 0.0f && node->view_src == base && node->view_offs == offs &&
            ggml_nbytes(node) == gdp_state*sizeof(float)) { return true; }
    }
    return false;
}

// Checks what a stage graph writes: A fills its slot and leaves the streams, the state and out alone except for the
// clear, C only writes the streams.
inline bool gdp_stage_ordered(ggml_cgraph * gf, gdp_stage stage, const ggml_tensor * streams, const ggml_tensor * states,
                              const gdp_slots & slots, int slot) {
    const auto * state = states->view_src ? states->view_src : states;
    const auto all = slots.all();
    int written[5] = {}, streams_written = 0;
    for (int k = 0; k < ggml_graph_n_nodes(gf); ++k) {
        const auto * node = ggml_graph_node(gf, k);
        for (const auto * src : node->src) {
            if (src && stage == GDP_STAGE_POST && (src == state || src->view_src == state)) { return false; }
        }
        if (gdp_view_op(node) || !node->view_src) { continue; }
        streams_written += node->view_src == streams;
        if (node->view_src == state && node->op != GGML_OP_FILL) { return false; }
        for (size_t j = 0; j < all.size(); ++j) {
            if (node->view_src != all[j]) { continue; }
            if (node->view_offs != slot*all[j]->nb[2]) { return false; }
            ++written[j];
        }
    }
    const bool pre = stage == GDP_STAGE_PRE;
    for (int j = 0; j < 4; ++j) { if (written[j] != int(pre)) { return false; } }
    return !written[4] && (streams_written > 0) == !pre;
}

} // namespace chonk_pp

// ---- Lightning indexer ----

// Inspect scheduled compute nodes only. Mask inputs and views can live on the host.
template<class OnDevice>
inline bool chonk_attention_on_device(ggml_cgraph * graph, OnDevice on_device) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_LIGHTNING_INDEXER || node->op == GGML_OP_TOP_K_MASK ||
                node->op == GGML_OP_FLASH_ATTN_EXT || node->op == GGML_OP_TOP_K ||
                (node->op == GGML_OP_CONCAT && node->type == GGML_TYPE_I32)) {
            if (!on_device(node)) {
                return false;
            }
        }
    }
    return true;
}

inline bool chonk_attention_on_gpu(ggml_backend_sched_t sched, ggml_cgraph * gf) {
    return chonk_attention_on_device(gf, [&](ggml_tensor * node) {
        auto * backend = ggml_backend_sched_get_tensor_backend(sched, node);
        return backend && ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_GPU;
    });
}

// A single stream shares all KV rows. Tile only queries, with matching
// weight and causal mask rows. Finish top-k before allocating the next score tile.
inline ggml_tensor * chonk_tiled_indexer(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * q,
        ggml_tensor * keys, ggml_tensor * weights, ggml_tensor * mask, int top_k, int64_t width) {
    GGML_ASSERT(width > 0 && q->ne[3] == 1 && q->ne[2] <= 8*width);
    ggml_tensor * tiles[8];
    int count = 0;
    for (int64_t off = 0; off < q->ne[2]; off += width) {
        const int64_t len = std::min(q->ne[2] - off, width);
        auto * qt = ggml_view_3d(ctx, q, q->ne[0], q->ne[1], len, q->nb[1], q->nb[2], off*q->nb[2]);
        auto * wt = ggml_view_2d(ctx, weights, weights->ne[0], len, weights->nb[1], off*weights->nb[1]);
        auto * mt = ggml_view_2d(ctx, mask, mask->ne[0], len, mask->nb[1], off*mask->nb[1]);
        auto * scores = ggml_lightning_indexer(ctx, qt, keys, wt,
                mt->type == GGML_TYPE_F16 ? mt : ggml_cast(ctx, mt, GGML_TYPE_F16));
        auto * tile = ggml_top_k(ctx, scores, top_k);
        ggml_build_forward_expand(graph, tile);
        tiles[count++] = tile;
    }

    // Join the small I32 outputs in a balanced tree, in query order.
    for (int step = 1; step < count; step *= 2) {
        for (int i = 0; i + step < count; i += 2*step) {
            tiles[i] = ggml_concat(ctx, tiles[i], tiles[i + step], 1);
        }
    }
    return tiles[0];
}
