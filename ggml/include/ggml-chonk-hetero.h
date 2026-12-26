#pragma once

// Multiplicity-gated split of the cold MoE misses (CHONK_HETERO_MOE=1). moe_cache_lru::plan (host) and the
// cache_assign kernel (device) share these rules. A miss that few rows use is computed on the CPU, a miss that
// many rows use is copied to the cache, where one PCIe copy serves all of them.

#ifdef __CUDACC__
#define CHONK_HETERO_HD __host__ __device__ __forceinline__
#else
#define CHONK_HETERO_HD inline
#endif

namespace chonk_hetero {

// rows: rows of the batch that use the expert. crf: its score, which already has the inc of this batch.
// The gate is on the score without the other rows of this batch, else max_crf would reject every miss with rows > 1.
CHONK_HETERO_HD bool cold(int rows, float crf, int inc, int max_rows, float max_crf) {
    return rows <= max_rows && crf - (float) (inc - 1) <= max_crf;
}

// misses left to the CPU: the eligible ones up to the live cap of the layer
CHONK_HETERO_HD int keep(int n_elig, int max_per_layer, int cap) {
    const int limit = cap < max_per_layer ? cap : max_per_layer;
    return limit <= 0 ? 0 : n_elig < limit ? n_elig : limit;
}

} // namespace chonk_hetero
