#pragma once
#include <algorithm>
#include <cstddef>

namespace llama_fiddler {
// Decimal GB/s. row_gbs is aggregate effective weight throughput for the
// arithmetic part of a warm row, including quantization and activation.
struct cost {
    double mem_gbs, pcie_gbs, row_gbs;
    double l3_fraction = 0, l3_gbs = 300, gpu_gbs = 760;
    double fixed_us = 8, exposure = 0.90;

    double cpu_us(std::size_t bytes, int rows) const {
        const double kb = bytes / 1000.0;
        return fixed_us + kb*((1-l3_fraction)/mem_gbs + l3_fraction/l3_gbs + rows/row_gbs);
    }
    double gpu_us(std::size_t bytes) const {
        return bytes/1000.0 * (1/pcie_gbs + 1/gpu_gbs);
    }
    int choose(std::size_t bytes, int limit) const {
        int r = 0;
        while (r < std::min(limit, 6) && cpu_us(bytes, r+1) < exposure*gpu_us(bytes)) {
            ++r;
        }
        return r;
    }
};
} // namespace llama_fiddler
