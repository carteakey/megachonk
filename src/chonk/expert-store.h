#pragma once

// S3 of chonk v3.0: where the bytes of an expert come from on a device miss.
// The store never picks a victim, the LRU of the MoE cache does.

#include "expert-key.h"
#include "host-copy-plan.h"
#include "ggml-backend.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace chonk {

struct ExpertDst {               // one bank slot
    ggml_backend_t backend;
    int32_t        slot;
};

// One expert tensor of a row, with the bank that caches it now.
struct ExpertSource {
    struct Scale {
        const float * data = nullptr; // [n_expert][rows]
        ggml_tensor * bank = nullptr; // nullptr: no per-expert scale
        int64_t       rows = 0;
    };
    const ggml_tensor * weight = nullptr;
    ggml_tensor *       bank   = nullptr;
    std::array<Scale, LLAMA_MOE_CACHE_SCALE_COUNT> scales = {};
};

// What the store needs from its owner. The MoE cache implements it, a test can do so without a device.
struct ExpertIo {
    using Range = std::pair<const void *, size_t>;

    virtual ~ExpertIo() = default;
    virtual std::vector<ExpertSource> sources(int32_t row) const = 0;
    virtual bool pinned(const ggml_tensor * w) const = 0;
    virtual void copy(ggml_backend_t backend, const ggml_tensor * w, size_t w_offs, ggml_tensor * bank, size_t offs, size_t size, bool bulk) = 0;
    virtual void submit(ggml_backend_t backend) = 0;       // the copies that were queued by copy()
    virtual void will_need(std::vector<Range> ranges) = 0; // start reading into the page cache
    virtual bool pin_candidate(const ggml_tensor * w) = 0; // false: pinned already, or cannot be pinned
    virtual bool pin(void * ptr, size_t size) = 0;
};

class ExpertStore {
public:
    explicit ExpertStore(ExpertIo & io) : io(io) {}

    // Queue every tensor of the expert into its slot. flush() submits the copies.
    // Consecutive experts queued for consecutive slots become one copy.
    // bulk: the batch uses most experts of the row, so an unpinned row reads around the page cache.
    void acquire(ExpertKey key, ExpertDst dst, bool bulk);
    void flush(ggml_backend_t backend);

    // A hint. It may do nothing, and it must not change a slot, an LRU field or a result.
    void prefetch(int32_t row, const int32_t * experts, size_t n);

    size_t expert_bytes(int32_t row) const; // copied by one acquire

    struct PinItem {
        int32_t row;
        double  score;
    };
    // Highest score first, and rows of the same score in the order of their addresses, up to the first tensor that
    // does not fit. Returns the bytes pinned.
    size_t pin(std::vector<PinItem> items, size_t budget);

private:
    struct request {
        ExpertKey key;
        ExpertDst dst;
        bool      bulk;
    };
    ExpertIo &           io;
    std::vector<request> queue;
};

// The budget for ExpertStore::pin: half of the RAM minus margin (floor 4 GiB), or CHONK_PIN_BUDGET_GIB, without the n_pinned bytes that are
// pinned already. n_dev: the devices that share the limit because each pinned range is mapped into all of them (Windows).
// At least margin (default 4 GiB) of the free RAM are never pinned, whatever the setting.
size_t pin_budget(size_t ram_free, size_t ram_total, size_t n_pinned, size_t n_dev,
                  size_t margin = kHostCopyDefaultMargin);

// Runtime binding for Wave 0.2 bounded whole-layer CUDA_Host copy during load_tensors.
// Keeps llama-model-loader.h untouched (zero seam ceiling increase).
void                       bind_host_copy_runtime(const HostCopyPlan * plan, ggml_backend_buffer_type_t buft);
ggml_backend_buffer_type_t host_copy_buft();

struct ScopedHostCopyBind {
    ScopedHostCopyBind(const HostCopyPlan * plan, ggml_backend_buffer_type_t buft) {
        bind_host_copy_runtime(plan, buft);
    }
    ~ScopedHostCopyBind() {
        bind_host_copy_runtime(nullptr, nullptr);
    }
    ScopedHostCopyBind(const ScopedHostCopyBind &) = delete;
    ScopedHostCopyBind & operator=(const ScopedHostCopyBind &) = delete;
};

// Process-wide in-place registered (cudaHostRegister / moe_cache_pins) bytes,
// synced by moe_cache_pins so load_tensors can account for Windows WDDM deferred commit.
void   host_copy_reg_add_bytes(size_t n);
void   host_copy_reg_sub_bytes(size_t n);
size_t host_copy_reg_bytes();

} // namespace chonk
