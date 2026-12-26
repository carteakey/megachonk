#include "ggml.h"
#include "ggml-backend.h"
#include "../../ggml/src/ggml-impl.h"
#include "../../ggml/src/ggml-cuda/chonk/graph-cache-validate.h"

#undef NDEBUG // the checks below are asserts, a Release build would skip them
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

static ggml_tensor make_tensor(enum ggml_op op, void * data, ggml_backend_buffer_t buf) {
    ggml_tensor t = {};
    t.op     = op;
    t.type   = GGML_TYPE_F32;
    t.ne[0]  = 16;
    t.ne[1]  = 1;
    t.ne[2]  = 1;
    t.ne[3]  = 1;
    t.data   = data;
    t.buffer = buf;
    return t;
}

static void test_watch_validation() {
    auto * buf_a = reinterpret_cast<ggml_backend_buffer_t>(static_cast<uintptr_t>(0x1000));
    auto * buf_b = reinterpret_cast<ggml_backend_buffer_t>(static_cast<uintptr_t>(0x2000));
    auto * buf_c = reinterpret_cast<ggml_backend_buffer_t>(static_cast<uintptr_t>(0x3000));

    ggml_tensor s_ids   = make_tensor(GGML_OP_NONE, reinterpret_cast<void *>(0x10100), buf_a);
    ggml_tensor s_map   = make_tensor(GGML_OP_NONE, reinterpret_cast<void *>(0x10200), buf_b);
    ggml_tensor s_lru   = make_tensor(GGML_OP_NONE, reinterpret_cast<void *>(0x10300), buf_b);
    ggml_tensor s_bank  = make_tensor(GGML_OP_NONE, reinterpret_cast<void *>(0x10400), buf_b);
    ggml_tensor s_act   = make_tensor(GGML_OP_NONE, reinterpret_cast<void *>(0x10500), buf_a);
    ggml_tensor scratch = make_tensor(GGML_OP_NONE, reinterpret_cast<void *>(0x10600), buf_a);

    ggml_tensor n_first  = make_tensor(GGML_OP_GET_ROWS, reinterpret_cast<void *>(0x20100), buf_a);
    ggml_tensor n_assign = make_tensor(GGML_OP_CUSTOM,   reinterpret_cast<void *>(0x20200), buf_a);
    n_assign.src[0] = &s_ids;
    n_assign.src[1] = &s_map;
    n_assign.src[2] = &s_lru;

    ggml_tensor n_fill = make_tensor(GGML_OP_CUSTOM, reinterpret_cast<void *>(0x20200), buf_a);
    n_fill.src[0] = &n_assign;
    n_fill.src[1] = &s_bank;
    const int64_t host_addr = 0x7ff000001000LL;
    std::memcpy(&n_fill.op_params[4], &host_addr, sizeof(host_addr));

    ggml_tensor n_mmid = make_tensor(GGML_OP_MUL_MAT_ID, reinterpret_cast<void *>(0x20300), buf_a);
    n_mmid.src[0] = &s_bank;
    n_mmid.src[1] = &s_act;
    n_mmid.src[2] = &n_fill;

    ggml_tensor n_mul = make_tensor(GGML_OP_MUL, reinterpret_cast<void *>(0x20400), buf_a);
    n_mul.src[0] = &n_mmid;

    ggml_tensor n_last = make_tensor(GGML_OP_RMS_NORM, reinterpret_cast<void *>(0x20500), buf_a);
    n_last.src[0] = &n_mul;

    ggml_tensor * nodes[] = { &n_first, &n_assign, &n_fill, &n_mmid, &n_mul, &n_last };
    ggml_cgraph cgraph = {};
    cgraph.n_nodes = 6;
    cgraph.nodes   = nodes;
    cgraph.uid     = 42;

    const ggml_tensor * active_scratch = &scratch;
    auto get_scratch = [&](const ggml_tensor * n) -> const ggml_tensor * {
        return n == &n_mul ? active_scratch : nullptr;
    };

    std::vector<ggml_cuda_graph_watch_entry> watches;
    ggml_cuda_graph_watches_collect(&cgraph, watches, get_scratch);
    assert(!watches.empty());
    assert(ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));

    // 1. Detect compute-buffer relayout on boundary compute node (same buffer, changed offset)
    n_first.data = reinterpret_cast<void *>(0x20180);
    assert(!ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));
    n_first.data = reinterpret_cast<void *>(0x20100);
    assert(ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));

    // 2. Detect GGML_OP_CUSTOM dst pointer change
    n_assign.data = reinterpret_cast<void *>(0x20240);
    assert(!ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));
    n_assign.data = reinterpret_cast<void *>(0x20200);
    assert(ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));

    // 3. Detect GGML_OP_CUSTOM src[2] (e.g. MoE cache lru/clock/crf state) change (previously unwatched!)
    s_lru.data = reinterpret_cast<void *>(0x10380);
    assert(!ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));
    s_lru.data = reinterpret_cast<void *>(0x10300);
    assert(ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));

    // 4. Detect GGML_OP_CUSTOM op_params host-pointer mutation (e.g. cache_fill host ptr)
    const int64_t new_host_addr = 0x7ff000009000LL;
    std::memcpy(&n_fill.op_params[4], &new_host_addr, sizeof(new_host_addr));
    assert(!ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));
    std::memcpy(&n_fill.op_params[4], &host_addr, sizeof(host_addr));
    assert(ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));

    // 5. Detect GGML_OP_MUL_MAT_ID src[1] (activation) and dst change (previously unwatched!)
    s_act.data = reinterpret_cast<void *>(0x10540);
    assert(!ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));
    s_act.data = reinterpret_cast<void *>(0x10500);
    n_mmid.buffer = buf_c;
    assert(!ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));
    n_mmid.buffer = buf_a;
    assert(ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));

    // 6. Detect convert_scratch change
    ggml_tensor scratch2 = make_tensor(GGML_OP_NONE, reinterpret_cast<void *>(0x10900), buf_a);
    active_scratch = &scratch2;
    assert(!ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));
    active_scratch = &scratch;
    assert(ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));

    // 7. Detect last compute node offset change
    n_last.data = reinterpret_cast<void *>(0x20580);
    assert(!ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));
    n_last.data = reinterpret_cast<void *>(0x20500);
    assert(ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));

    // 8. Detect shrunk graph (bounds guard)
    cgraph.n_nodes = 3;
    assert(!ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));
    cgraph.n_nodes = 6;
    assert(ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch));
}

struct mock_pool_hooks {
    bool capturing        = false;
    bool pool_invalidated = false;
    int  sync_calls       = 0;
    int  free_calls       = 0;
    int  invalidate_calls = 0;
    bool saw_sync_before_free = true;
    int  last_sync_at_free    = -1;
    std::vector<void *> freed_ptrs;

    void set_device() {}
    void device_sync() { ++sync_calls; }
    void device_free(void * ptr) {
        if (sync_calls <= last_sync_at_free && capturing) {
            saw_sync_before_free = false;
        }
        ++free_calls;
        freed_ptrs.push_back(ptr);
    }
    bool is_capturing() const { return capturing; }
    bool is_pool_invalidated() const { return pool_invalidated; }
    void mark_pool_invalidated() { pool_invalidated = true; }
    void clear_pool_invalidated() { pool_invalidated = false; }
    void log_pool_full() {}
    void invalidate_graphs() {
        assert(!capturing && "invalidate_graphs must never clear cuda_graphs during active capture");
        ++invalidate_calls;
    }
};

static void test_legacy_pool_deferral_and_sync() {
    ggml_cuda_legacy_pool_core<4, mock_pool_hooks> pool;
    mock_pool_hooks hooks;

    // Fill all 4 legacy pool slots
    for (int i = 0; i < 4; ++i) {
        pool.pool_size += 1024;
        pool.free_ptr(reinterpret_cast<void *>(static_cast<uintptr_t>(0x10000 + i * 0x1000)), 1024, hooks);
    }
    assert(hooks.free_calls == 0);
    assert(hooks.sync_calls == 0);
    assert(hooks.invalidate_calls == 0);
    assert(pool.pool_size == 4096);

    // Case 1: Overflow OUTSIDE capture must sync BEFORE cudaFree and invalidate cached graphs
    pool.pool_size += 2048;
    const int sync_before = hooks.sync_calls;
    pool.free_ptr(reinterpret_cast<void *>(0x20000), 2048, hooks);
    assert(hooks.sync_calls == sync_before + 1);
    assert(hooks.free_calls == 1);
    assert(hooks.invalidate_calls == 1);
    assert(pool.pool_size == 4096);

    // Case 2: Overflow DURING capture must defer cudaFree and NEVER call device_sync/invalidate_graphs mid-capture
    hooks.capturing = true;
    pool.pool_size += 4096;
    pool.free_ptr(reinterpret_cast<void *>(0x30000), 4096, hooks);
    pool.pool_size += 8192;
    pool.free_ptr(reinterpret_cast<void *>(0x40000), 8192, hooks);
    assert(hooks.free_calls == 1);        // still deferred!
    assert(hooks.invalidate_calls == 1);  // no mid-capture clear UAF!
    assert(hooks.pool_invalidated);
    assert(pool.deferred_frees.size() == 2);

    // Capture ends -> flush_deferred syncs, frees both deferred buffers, and invalidates captured graphs
    hooks.capturing = false;
    const int sync_before_flush = hooks.sync_calls;
    pool.flush_deferred(hooks);
    assert(hooks.sync_calls == sync_before_flush + 1);
    assert(hooks.free_calls == 3);
    assert(hooks.invalidate_calls == 2);
    assert(!hooks.pool_invalidated);
    assert(pool.deferred_frees.empty());
    assert(pool.pool_size == 4096);

    // Teardown drains remaining pool cleanly to pool_size == 0
    pool.clear_pool(hooks);
    assert(pool.pool_size == 0);
    assert(hooks.free_calls == 7);
}

// A stale address in the middle of a graph: the watches do not cover a plain MUL_MAT, the comparison of all the nodes does.
static void test_props_match() {
    auto * buf = reinterpret_cast<ggml_backend_buffer_t>(static_cast<uintptr_t>(0x1000));

    ggml_tensor s_w   = make_tensor(GGML_OP_NONE,     reinterpret_cast<void *>(0x10100), buf);
    ggml_tensor s_x   = make_tensor(GGML_OP_NONE,     reinterpret_cast<void *>(0x10200), buf);
    ggml_tensor n_in  = make_tensor(GGML_OP_GET_ROWS, reinterpret_cast<void *>(0x20100), buf);
    ggml_tensor n_mm  = make_tensor(GGML_OP_MUL_MAT,  reinterpret_cast<void *>(0x20200), buf);
    ggml_tensor n_out = make_tensor(GGML_OP_RMS_NORM, reinterpret_cast<void *>(0x20300), buf);
    n_in.src[0]  = &s_x;
    n_mm.src[0]  = &s_w;
    n_mm.src[1]  = &n_in;
    n_out.src[0] = &n_mm;

    ggml_tensor * nodes[] = { &n_in, &n_mm, &n_out };
    ggml_cgraph cgraph = {};
    cgraph.n_nodes = 3;
    cgraph.nodes   = nodes;
    cgraph.uid     = 7;

    ggml_tensor scratch = make_tensor(GGML_OP_NONE, reinterpret_cast<void *>(0x30100), buf);
    const ggml_tensor * active_scratch = nullptr;
    auto get_scratch = [&](const ggml_tensor * n) -> const ggml_tensor * { return n == &n_mm ? active_scratch : nullptr; };

    std::vector<ggml_cuda_graph_watch_entry> watches;
    ggml_cuda_graph_watches_collect(&cgraph, watches, get_scratch);
    std::vector<ggml_cuda_graph_node_properties> props;
    for (int i = 0; i < cgraph.n_nodes; ++i) {
        props.push_back(ggml_cuda_graph_node_props(nodes[i], get_scratch(nodes[i])));
    }
    assert(ggml_cuda_graph_props_match(&cgraph, props, get_scratch));

    // the weight of the middle node moves, the uid stays
    s_w.data = reinterpret_cast<void *>(0x10180);
    assert(ggml_cuda_graph_watches_valid(&cgraph, watches, get_scratch)); // the gap that GGML_CUDA_GRAPH_VERIFY covers
    assert(ggml_cuda_graph_props_mismatch(&cgraph, props, get_scratch) == 1);
    assert(!ggml_cuda_graph_props_match(&cgraph, props, get_scratch));
    s_w.data = reinterpret_cast<void *>(0x10100);
    assert(ggml_cuda_graph_props_match(&cgraph, props, get_scratch));

    // so do its shape, its convert scratch and the number of nodes
    s_w.ne[1] = 2;
    assert(ggml_cuda_graph_props_mismatch(&cgraph, props, get_scratch) == 1);
    s_w.ne[1] = 1;
    active_scratch = &scratch;
    assert(ggml_cuda_graph_props_mismatch(&cgraph, props, get_scratch) == 1);
    active_scratch = nullptr;
    cgraph.n_nodes = 2;
    assert(!ggml_cuda_graph_props_match(&cgraph, props, get_scratch));
}

// A buffer freed since the capture rejects the graph although its uid and its size are the same. ggml_cuda_graph_uid_valid
// makes this check before it looks at the shapes, so it holds with and without GGML_CUDA_GRAPH_MULTI_SHAPE.
static void test_uid_epoch() {
    assert( ggml_cuda_graph_uid_match(42, 3, 5, 42, 3, 5));
    assert(!ggml_cuda_graph_uid_match(42, 3, 6, 42, 3, 5)); // a buffer was freed
    assert(!ggml_cuda_graph_uid_match(43, 3, 5, 42, 3, 5));
    assert(!ggml_cuda_graph_uid_match(42, 4, 5, 42, 3, 5));
    assert(!ggml_cuda_graph_uid_match(0,  3, 5, 0,  3, 5)); // no uid: never reused without a comparison
}

} // namespace

int main() {
    test_watch_validation();
    test_props_match();
    test_uid_epoch();
    test_legacy_pool_deferral_and_sync();
    std::printf("TEST_CUDA_GRAPH_CACHE_OK\n");
    return 0;
}
