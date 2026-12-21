// Compare the actual ggml tile graph with the whole-row reference on CPU.
#include "../src/chonk-indexer.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static void check(ggml_type type, int rows, int width, int kv, int picks) {
    auto * ctx = ggml_init({64u << 20, nullptr, false});
    auto * graph = ggml_new_graph(ctx);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 4, rows);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 1, kv);
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, rows);
    auto * m = ggml_new_tensor_2d(ctx, type, kv, rows);
    std::mt19937 rng(1234);
    for (auto * t : {q, k, w}) {
        for (int i = 0; i < ggml_nelements(t); ++i) {
            ggml_set_f32_1d(t, i, float(int(rng() % 101) - 50)/64);
        }
    }
    for (int row = 0; row < rows; ++row) {
        for (int i = 0; i < kv; ++i) {
            ggml_set_f32_1d(m, row*kv + i, i <= row + std::max(0, kv - rows) ? 0 : -std::numeric_limits<float>::infinity());
        }
    }
    auto * scores = ggml_lightning_indexer(ctx, q, k, w, type == GGML_TYPE_F16 ? m : ggml_cast(ctx, m, GGML_TYPE_F16));
    auto * ref = ggml_top_k(ctx, scores, picks);
    auto * expected = ggml_top_k_mask(ctx, m, ref, nullptr, nullptr, nullptr);
    ggml_build_forward_expand(graph, expected);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS);
    ggml_graph_clear(graph);

    auto * tiled = chonk_tiled_indexer(ctx, graph, q, k, w, m, picks, width);
    auto * actual = ggml_top_k_mask(ctx, m, tiled, nullptr, nullptr, nullptr);
    ggml_build_forward_expand(graph, actual);
    int tiles = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_LIGHTNING_INDEXER) {
            GGML_ASSERT(node->ne[1] <= width);
            ++tiles;
        }
    }
    GGML_ASSERT(tiles == (rows + width - 1)/width);
    auto plan = ggml_graph_plan(graph, 2, nullptr);
    std::vector<uint8_t> scratch(plan.work_size);
    plan.work_data = scratch.data();
    int remaining = 3;
    plan.abort_callback = [](void * arg) { return --*static_cast<int *>(arg) == 0; };
    plan.abort_callback_data = &remaining;
    GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_ABORTED);
    ggml_graph_clear(graph);
    ggml_build_forward_expand(graph, actual);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_are_same_shape(tiled, ref) && std::memcmp(ref->data, tiled->data, ggml_nbytes(ref)) == 0);
    GGML_ASSERT(ggml_are_same_shape(actual, expected) && std::memcmp(expected->data, actual->data, ggml_nbytes(expected)) == 0);
    ggml_free(ctx);
}

int main() {
    ggml_cpu_init();
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        check(type, 64, 8, 4096, 2048);
        check(type, 33, 8, 128, 32);
        check(type, 8193, 2048, 64, 16);
    }
    std::puts("6 tiled indexer graphs passed after abort and rebuild");
}
