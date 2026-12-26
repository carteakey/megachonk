#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

struct sparse_down_args {
    const unsigned char * bank;
    const void * x;
    const int * ids;
    void * y;
    int h, f, slots, k, m;
    int id_stride, x1, x2, y1, y2; // strides in elements
    bool bx, by;
};

void sparse_down_launch(sparse_down_args a, cudaStream_t stream);
void sparse_down_pack(const void * src, void * dst, int h, int f, int slots,
                      const int * fills, bool reverse, cudaStream_t stream);
#endif
