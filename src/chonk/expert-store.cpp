#include "expert-store.h"

#include "../llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <functional>

namespace chonk {

void ExpertStore::acquire(ExpertKey key, ExpertDst dst, bool bulk) {
    queue.push_back({ key, dst, bulk });
}

void ExpertStore::flush(ggml_backend_t backend) {
    const auto mid = std::stable_partition(queue.begin(), queue.end(), [=](const request & r) { return r.dst.backend != backend; });
    if (mid == queue.end()) {
        return;
    }
    const std::vector<request> batch(mid, queue.end());
    queue.erase(mid, queue.end());

    for (size_t first = 0, last; first < batch.size(); first = last) {
        const request & r0 = batch[first];
        for (last = first + 1; last < batch.size() && batch[last].key.row == r0.key.row && batch[last].bulk == r0.bulk;) {
            last++;
        }
        for (const auto & s : io.sources(r0.key.row)) {
            const size_t size = s.weight->nb[2];
            for (size_t i = first, n; i < last; i += n) {
                const int32_t e    = batch[i].key.expert;
                const int32_t slot = batch[i].dst.slot;
                for (n = 1; i + n < last && batch[i + n].key.expert == e + (int32_t) n && batch[i + n].dst.slot == slot + (int32_t) n;) {
                    n++;
                }
                io.copy(backend, s.weight, e*size, s.bank, slot*size, n*size, r0.bulk);
                for (const auto & scale : s.scales) {
                    if (scale.bank != nullptr) {
                        const size_t bytes = scale.rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale.bank, scale.data + e*scale.rows, slot*bytes, n*bytes);
                    }
                }
            }
        }
    }
    io.submit(backend);
}

void ExpertStore::prefetch(int32_t row, const int32_t * experts, size_t n) {
    std::vector<ExpertIo::Range> ranges;
    for (const auto & s : io.sources(row)) {
        if (io.pinned(s.weight)) {
            continue;
        }
        for (size_t i = 0; i < n; ++i) {
            ranges.emplace_back((const uint8_t *) s.weight->data + experts[i]*s.weight->nb[2], s.weight->nb[2]);
        }
    }
    if (!ranges.empty()) {
        io.will_need(std::move(ranges));
    }
}

size_t ExpertStore::expert_bytes(int32_t row) const {
    size_t res = 0;
    for (const auto & s : io.sources(row)) {
        res += s.weight->nb[2];
        for (const auto & scale : s.scales) {
            res += scale.bank != nullptr ? scale.rows*sizeof(float) : 0;
        }
    }
    return res;
}

size_t ExpertStore::pin(std::vector<PinItem> items, size_t budget) {
    struct range {
        double score;
        void * ptr;
        size_t size;
    };
    std::vector<range> ranges;
    for (const auto & item : items) {
        for (const auto & s : io.sources(item.row)) {
            if (io.pin_candidate(s.weight)) {
                ranges.push_back({ item.score, s.weight->data, ggml_nbytes(s.weight) });
            }
        }
    }
    std::sort(ranges.begin(), ranges.end(), [](const range & a, const range & b) {
        return a.score != b.score ? a.score > b.score : std::less<void *>{}(a.ptr, b.ptr);
    });
    size_t n = 0;
    for (const auto & r : ranges) {
        if (r.size > budget - n || !io.pin(r.ptr, r.size)) {
            break;
        }
        n += r.size;
    }
    return n;
}

size_t pin_budget(size_t ram_free, size_t ram_total, size_t n_pinned, size_t n_dev, size_t margin) {
    const auto cfg = HostCopyConfig::from_env();
    const auto b = host_budget(cfg, ram_free, ram_total, n_pinned, n_dev, margin);
    if (cfg.invalid_budget || cfg.pin_budget_set) {
        const auto def = host_budget({}, ram_free, ram_total, n_pinned, n_dev, margin);
        const double gib = double(AeonsBudget::GiB);
        if (cfg.invalid_budget) {
            LLAMA_LOG_WARN("%s: CHONK_PIN_BUDGET_GIB=%s is not a number above 0, using the default of %.2f GiB\n",
                __func__, std::getenv("CHONK_PIN_BUDGET_GIB"), def.host_pin_limit_bytes / gib);
        } else {
            LLAMA_LOG_INFO("%s: CHONK_PIN_BUDGET_GIB: pinning up to %.2f GiB of host memory instead of %.2f GiB (shared by %zu device(s))\n",
                __func__, b.host_pin_limit_bytes / gib, def.host_pin_limit_bytes / gib, n_dev);
        }
    }
    return b.host_remain();
}

namespace {

thread_local ggml_backend_buffer_type_t g_host_copy_buft = nullptr;
std::atomic<size_t> g_host_copy_reg_bytes{ 0 };

} // namespace

void bind_host_copy_runtime(const HostCopyPlan * plan, ggml_backend_buffer_type_t buft) {
    bind_host_copy(plan);
    g_host_copy_buft = (plan != nullptr) ? buft : nullptr;
}

ggml_backend_buffer_type_t host_copy_buft() {
    return g_host_copy_buft;
}

void host_copy_reg_add_bytes(size_t n) {
    g_host_copy_reg_bytes.fetch_add(n, std::memory_order_relaxed);
}

void host_copy_reg_sub_bytes(size_t n) {
    size_t cur = g_host_copy_reg_bytes.load(std::memory_order_relaxed);
    while (true) {
        const size_t next = cur > n ? cur - n : 0;
        if (g_host_copy_reg_bytes.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
            break;
        }
    }
}

size_t host_copy_reg_bytes() {
    return g_host_copy_reg_bytes.load(std::memory_order_relaxed);
}

} // namespace chonk
