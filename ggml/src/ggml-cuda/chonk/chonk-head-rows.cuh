#pragma once

// Identity for stock kernels. The screened specialization maps both the
// weight loads and the stores, so partial tiles never write duplicate rows.
struct ggml_cuda_all_rows {
    __device__ int limit(int v) const { return v; }
    __device__ int operator()(int i) const { return i; }
};

struct ggml_cuda_head_rows {
    const int * count;
    const int * ids;
    int capacity;

    __device__ int limit(int v) const {
        const int n = *count;
        return n > 0 && n <= capacity ? n : v;
    }

    __device__ int operator()(int i) const {
        const int n = *count;
        return n > 0 && n <= capacity ? ids[i] : i;
    }
};
