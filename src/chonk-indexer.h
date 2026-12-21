#pragma once

#include "ggml.h"

#include <algorithm>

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
