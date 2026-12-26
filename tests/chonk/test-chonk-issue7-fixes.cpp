#include "common.h"
#include "chonk/chonk-indexer.h"

#include <cstdlib>
#include <new>

#undef NDEBUG
#include <cassert>

static size_t allocations = 0;

void * operator new(size_t n) {
    ++allocations;
    if (void * p = std::malloc(n ? n : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

LLAMA_ATTRIBUTE_NOINLINE void operator delete(void * p) noexcept { std::free(p); }
LLAMA_ATTRIBUTE_NOINLINE void operator delete(void * p, size_t) noexcept { std::free(p); }

static void test_mmproj() {
    // Opaque handles in registry order. Only the model device list defines target slots.
    uintptr_t handles[4] = {};
    ggml_backend_dev_t registry[4];
    for (int i = 0; i < 4; ++i) {
        registry[i] = reinterpret_cast<ggml_backend_dev_t>(&handles[i]);
    }
    const auto [blas, cpu, cuda0, igpu] = registry;
    const ggml_backend_dev_t model[] = {cuda0, igpu};
    common_mmproj_reserve reserve;
    reserve.add(false, cpu, GGML_BACKEND_DEVICE_TYPE_CPU, 2048);
    reserve.add(false, cuda0, GGML_BACKEND_DEVICE_TYPE_GPU, 128);
    assert(reserve.host == 2048 && reserve.for_device(model[0]) == 0 && reserve.for_device(model[1]) == 0);

    reserve.add(true, blas, GGML_BACKEND_DEVICE_TYPE_ACCEL, 32);
    reserve.add(true, cpu, GGML_BACKEND_DEVICE_TYPE_CPU, 64);
    reserve.add(true, cuda0, GGML_BACKEND_DEVICE_TYPE_GPU, 4096);
    assert(reserve.for_device(blas) == 0 && reserve.for_device(cpu) == 0);
    assert(reserve.for_device(model[0]) == 4096 && reserve.for_device(model[1]) == 0);
    reserve.add(true, igpu, GGML_BACKEND_DEVICE_TYPE_IGPU, 512);
    const ggml_backend_dev_t reversed[] = {igpu, cuda0};
    assert(reserve.for_device(reversed[0]) == 512 && reserve.for_device(reversed[1]) == 4096);
}

static void test_positions() {
    llama_kv_cells cells;
    cells.resize(4);
    auto fill = [&](llama_pos a, llama_pos b, llama_pos c) {
        cells.reset();
        uint32_t idx = 0;
        for (llama_pos p : {a, b, c, c}) {
            cells.pos_set(idx, p);
            cells.ext_set(idx, {p, p});
            cells.seq_add(idx++, 0);
        }
    };
    fill(0, 1, 2);
    const size_t before = allocations;
    assert(!chonk::short_indexer_enabled(81920, 81920, 2048));
    assert(!chonk::short_indexer_enabled(3, 4, 4));
    assert(chonk::short_indexer_enabled(3, 3, 3));
    assert(chonk::strict_1d_cells(cells, 0, 3, 3, true));
    assert(!chonk::strict_1d_cells(cells, 0, 4, 3, true));
    assert(!chonk::strict_1d_cells(cells, 0, 2, 3, true));
    assert(allocations == before);
    cells.ext_set(1, {1, 2});
    assert(!chonk::strict_1d_cells(cells, 0, 3, 3, true));
    fill(0, 0, 1);
    assert(!chonk::strict_1d_cells(cells, 0, 3, 1, true));
    fill(2, 0, 2);
    assert(!chonk::strict_1d_cells(cells, 0, 3, 1, false));
    fill(2, 0, 1);
    assert(chonk::strict_1d_cells(cells, 0, 3, 1, true));
}

int main() {
    test_mmproj();
    test_positions();
}
