#include "ggml-chonk-cold-tail.h"
#include "ggml-chonk-hetero.h"
#include "ggml-chonk-route-swap.h"
#include "ggml-chonk-coprune.h"
#include "chonk/router-policy.h"
#include "chonk/chonk-prefill.h"
#include "llama-moe-cache.h"

#include "chonk/chonk-ext.h"
#include "chonk/expert-key.h"
#include "chonk/expert-set.h"
#include "chonk/expert-store.h"
#include "chonk/hopt-belady.h"
#include "chonk/host-tier.h"
#include "chonk/hybrid-mult-split.h"
#include "chonk/loop-carry.h"
#include "chonk/moe-cache-lru.h"
#include "chonk/nvme-direct.h"
#include "chonk/ostinato.h"
#include "chonk/reap-trace.h"
#include "chonk/route-trace.h"
#include "chonk/startup-seed.h"
#include "chonk/visit-schedule.h"
#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "chonk/llama-fiddler.h"
#include "chonk/chonk-runtime.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-chonk-sparse-down.h"
#include "ggml-chonk-crans32.h"
#include "ggml-chonk-prefill-batch.h"
#include "ggml-chonk-spmoe-prefetch.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#include "ggml-chonk-cuda.h"
#include "ggml-chonk-sweep.h"
#include <future>
#endif
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <locale>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace {

using chonk::moe_cache_lru;

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down (in CHONK_DUALBANK_STREAM=1 mode, register cold IQ bank for caching)
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(
        const llama_layer & layer,
        const llama_model * model = nullptr,
        const llama_weight_scales * ws = nullptr,
        std::vector<llama_moe_cache_scales> * scales = nullptr) {
    const bool dual_stream = model != nullptr && !model->dual_projections.empty() && chonk_db::stream_enabled();
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            ggml_tensor * target = t;
            if (dual_stream) {
                const auto it = model->dual_projections.find(t);
                if (it != model->dual_projections.end() && it->second.iq != nullptr) {
                    target = it->second.iq;
                }
            }
            res.push_back(target);
            if (scales != nullptr) {
                scales->push_back({ ws->get(target), ws->get_input(target) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

// the CPU extra buffer types hold a repacked layout that cannot be read back
static bool llama_moe_cache_is_cpu_extra_buft(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        return false;
    }
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu_dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * it = get_extra_bufts ? get_extra_bufts(cpu_dev) : nullptr; it && *it; ++it) {
        if (*it == buft) {
            return true;
        }
    }
    return false;
}

// weights in CPU memory: host weights are uploaded from their data, the others are read with ggml_backend_tensor_get
static bool llama_moe_cache_is_cpu_weight(const ggml_tensor * t) {
    if (t->buffer == nullptr || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (ggml_backend_buffer_is_host(t->buffer)) {
        return true;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) && !llama_moe_cache_is_cpu_extra_buft(buft);
}

// adds up the experts by whether their buffer has the pinned host type of a device, each tensor once
// pinned_in_place: the mmap'd data of a tensor is page-locked although its buffer has a pageable type, may be empty
static llama_moe_cache_host_experts llama_moe_cache_count_host_experts(
        const std::vector<ggml_tensor *> & experts,
        const std::vector<ggml_backend_buffer_type_t> & bufts_pinned,
        const std::function<bool(const ggml_tensor *)> & pinned_in_place) {
    llama_moe_cache_host_experts res;
    std::unordered_set<const ggml_tensor *> seen;
    std::unordered_set<ggml_backend_buffer_t> bufs_pinned;
    std::unordered_set<ggml_backend_buffer_t> bufs_pageable;
    for (const ggml_tensor * t : experts) {
        if (!llama_moe_cache_is_cpu_weight(t) || !seen.insert(t).second) {
            continue;
        }
        const bool typed  = std::find(bufts_pinned.begin(), bufts_pinned.end(), ggml_backend_buffer_get_type(t->buffer)) != bufts_pinned.end();
        const bool pinned = typed || (pinned_in_place && pinned_in_place(t));
        (pinned ? res.pinned_bytes : res.pageable_bytes) += ggml_nbytes(t);
        (pinned ? bufs_pinned : bufs_pageable).insert(t->buffer);
    }
    res.n_pinned_bufs   = (int32_t) bufs_pinned.size();
    res.n_pageable_bufs = (int32_t) bufs_pageable.size();
    return res;
}

// the scheduler only reads host weights, so the experts of other CPU buffers can only be read from the cache
static bool llama_moe_cache_needs_cache(const ggml_tensor * t) {
    return t != nullptr && llama_moe_cache_is_cpu_weight(t) && !ggml_backend_buffer_is_host(t->buffer);
}

// copy of the graph of t in ctx: the tensors in map are replaced, the host weights are kept, nullptr if the graph has any other leaf
static ggml_tensor * llama_moe_cache_copy_graph(ggml_context * ctx, ggml_tensor * t, std::unordered_map<const ggml_tensor *, ggml_tensor *> & map) {
    const auto it = map.find(t);
    if (it != map.end()) {
        return it->second;
    }
    if (t->op == GGML_OP_NONE && t->view_src == nullptr) {
        return llama_moe_cache_is_cpu_weight(t) && ggml_backend_buffer_is_host(t->buffer) ? t : nullptr;
    }

    // the sources first: the nodes of the copy are allocated in the order of the context
    ggml_tensor * src[GGML_MAX_SRC] = {};
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (t->src[j] != nullptr && (src[j] = llama_moe_cache_copy_graph(ctx, t->src[j], map)) == nullptr) {
            return nullptr;
        }
    }
    ggml_tensor * view_src = nullptr;
    if (t->view_src != nullptr && (view_src = llama_moe_cache_copy_graph(ctx, t->view_src, map)) == nullptr) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
    memcpy(res->nb, t->nb, sizeof(t->nb));
    memcpy(res->op_params, t->op_params, sizeof(t->op_params));
    res->op        = t->op;
    res->flags     = t->flags;
    res->view_src  = view_src;
    res->view_offs = t->view_offs;
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        res->src[j] = src[j];
    }
    ggml_set_name(res, t->name);
    map[t] = res;
    return res;
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__)
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    const size_t pages = (size_t) vm.free_count + vm.speculative_count + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor       * dst;
        size_t              offs; // in dst
        const uint8_t     * src;  // in a mapping
        size_t              size;
        const ggml_tensor * carry_weight = nullptr; // non-null => capture completed direct-IO slice into LoopCarry
        int32_t             carry_expert = -1;
        chonk::FillSource * sources = nullptr;
        size_t              stride = 0;
    };

    const chonk::NvmeConfig cfg = chonk::NvmeConfig::from_env();
    const size_t  slot_size = cfg.slot_size();
    const int32_t n_slots   = cfg.n_slots();

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        chonk::nvme_file fd; // on Windows opened for overlapped I/O, so that the reads of the threads run concurrently
    };

    // a read into a slot and the uploads from it
    struct piece {
        chonk::NvmePlan::Read read;
        chonk::nvme_file      fd;
        uint8_t             * buf; // the slot, nullptr if the piece is uploaded from the mapping
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
        size_t ioring_buf_base = 0;
    };

    std::vector<file> files;
    std::vector<chonk::nvme_file> fds; // of files
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // uploaded after a direct I/O read
    size_t reads = 0;    // direct I/O reads
    int64_t read_us = 0; // time in upload() with direct I/O, until the last read is done and its upload is queued

    chonk::NvmeIoRing ioring; // if active, pre-registered files/bufs with batched IoRing v3 submits
    chonk::NvmeIocp   iocp;   // if active, the calling thread reads and uploads in the order the reads finish, without workers
    std::vector<chonk::NvmePlan::Range> mapped; // of the ranges of an upload

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    chonk::NvmePlan      plan;
    std::vector<piece>   pieces; // of plan.reads
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__)
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
            fds.push_back(fd);
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__)
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        const char * ioring_fail = nullptr;
        if (cfg.ioring && !stages.empty()) {
            std::vector<chonk::NvmeBufSlice> bufs;
            for (auto & [backend, st] : stages) {
                st.ioring_buf_base = bufs.size();
                for (const slot & s : st.slots) {
                    bufs.push_back({ s.data, (uint32_t) slot_size });
                }
            }
            if (ioring.init(fds, bufs, (uint32_t) cfg.qd, &ioring_fail)) {
                LLAMA_LOG_INFO("[chonk] nvme: backend=ioring_v3 files=%zu bufs=%zu qd=%d slots=%d slot_mib=%zu%s\n",
                    fds.size(), bufs.size(), std::min(cfg.qd, n_slots), n_slots, slot_size/1024/1024,
                    cfg.direct_decode ? " direct_decode=1" : "");
                return;
            }
        } else if (cfg.ioring && stages.empty()) {
            ioring_fail = "no_pinned_stages";
        }
        const bool try_iocp = cfg.iocp || (cfg.ioring && ioring_fail != nullptr);
        if (try_iocp) {
            if (iocp.init(fds)) {
                LLAMA_LOG_INFO("[chonk] nvme: backend=iocp files=%zu qd=%d slots=%d slot_mib=%zu%s%s%s\n",
                    fds.size(), std::min(cfg.qd, n_slots), n_slots, slot_size/1024/1024,
                    cfg.direct_decode ? " direct_decode=1" : "",
                    ioring_fail ? " fallback_from=ioring_v3 reason=" : "",
                    ioring_fail ? ioring_fail : "");
                return;
            }
            LLAMA_LOG_WARN("[chonk] nvme: backend=threads files=%zu threads=%d slots=%d slot_mib=%zu fallback_from=%s reason=%s\n",
                fds.size(), cfg.n_threads, n_slots, slot_size/1024/1024,
                ioring_fail ? "ioring_v3+iocp" : "iocp",
                ioring_fail ? ioring_fail : "iocp_init_failed");
        }
        for (int32_t i = 0; i < cfg.n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        if (!try_iocp) {
            LLAMA_LOG_INFO("[chonk] nvme: backend=threads files=%zu threads=%d slots=%d slot_mib=%zu%s\n",
                fds.size(), cfg.n_threads, n_slots, slot_size/1024/1024,
                cfg.direct_decode ? " direct_decode=1" : "");
        }
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    void worker() {
        chonk::NvmeEvent event; // for all reads of this thread
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = chonk::nvme_read(p.fd, p.buf, p.read.offs, p.read.size, p.read.n_need, p.read.align, event);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges, chonk::HostTier * carry = nullptr) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;

        const int64_t t_start = ggml_time_us();

        struct staged_range {
            int32_t   slot   = -1;
            uint8_t * dst    = nullptr;
            size_t    copied = 0;
            bool      ok     = true;
        };
        std::vector<staged_range> staged;
        if (carry != nullptr) {
            staged.resize(ranges.size());
        }

        // the workers are idle between uploads
        mapped.clear();
        for (size_t ir = 0; ir < ranges.size(); ++ir) {
            const range & r = ranges[ir];
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            if (carry != nullptr && r.carry_weight != nullptr && r.carry_expert >= 0) {
                uint8_t * dst_ptr = nullptr;
                const int32_t sidx = carry->stage(r.carry_weight, r.carry_expert, r.size, dst_ptr);
                if (sidx >= 0 && dst_ptr != nullptr) {
                    staged[ir] = { sidx, dst_ptr, 0, true };
                }
            }
            mapped.push_back({ size_t(f - files.data()), size_t(r.src - f->addr), ir });
        }
        const bool coalesce = cfg.direct_decode || cfg.iocp || cfg.ioring; // sort the ranges and merge the neighbours
        if (coalesce) {
            std::sort(mapped.begin(), mapped.end());
        }
        plan.clear();
        for (const auto & m : mapped) {
            const file & f = files[m.file];
            plan.add(m.index, m.file, f.size, f.align, m.offs, ranges[m.index].size, slot_size, /*merge =*/ coalesce);
        }

        const auto wait_slot = [&](slot & s) { // until the upload from it is done
            if (s.busy) {
                if (s.event) {
                    ggml_backend_event_synchronize(s.event);
                } else {
                    ggml_backend_synchronize(backend);
                }
                s.busy = false;
            }
        };
        const auto upload_read = [&](const chonk::NvmePlan::Read & r, slot * s) { // s: has the data, nullptr if the read failed
            for (size_t is = r.first; is < r.first + r.n; ++is) {
                const auto  & sl = plan.slices[is];
                const range & rg = ranges[sl.range];
                ggml_backend_tensor_set_async(backend, rg.dst, s ? s->data + sl.skew : rg.src + sl.done, rg.offs + sl.done, sl.n);
                bytes += s ? sl.n : 0;
                if (s) {
                    chonk::mark_direct_slices(rg.sources, rg.stride, sl.done, sl.n);
                }
                if (!staged.empty() && staged[sl.range].slot >= 0) {
                    staged_range & sr = staged[sl.range];
                    if (s != nullptr) {
                        std::memcpy(sr.dst + sl.done, s->data + sl.skew, sl.n);
                        sr.copied += sl.n;
                    } else {
                        sr.ok = false;
                    }
                }
            }
            if (s) {
                if (s->event) {
                    ggml_backend_event_record(s->event, backend);
                }
                s->busy = true;
                reads++;
            }
        };
        const auto commit_staged = [&]() {
            if (carry == nullptr || staged.empty()) {
                return;
            }
            for (size_t ir = 0; ir < staged.size(); ++ir) {
                if (staged[ir].slot >= 0) {
                    carry->complete(staged[ir].slot, staged[ir].ok && staged[ir].copied == ranges[ir].size);
                }
            }
        };
        const auto fail = [&] {
            LLAMA_LOG_WARN("upload: direct I/O read failed, reading the experts through mmap from now on\n");
            ok = false;
        };

        if (ioring.active()) {
            const bool res = ioring.run(plan.reads, st.ioring_buf_base, cfg.qd, st.slots.size(), st.next,
                [&](size_t is) { wait_slot(st.slots[is]); return st.slots[is].data; },
                [&](size_t i, size_t is) { upload_read(plan.reads[i], is == chonk::NvmeIoRing::no_slot ? nullptr : &st.slots[is]); });
            if (!res) {
                fail();
            }
            commit_staged();
            read_us += plan.reads.empty() ? 0 : ggml_time_us() - t_start;
            return;
        }

        if (iocp.active()) {
            const bool res = iocp.run(plan.reads, fds, cfg.qd, st.slots.size(), st.next,
                [&](size_t is) { wait_slot(st.slots[is]); return st.slots[is].data; },
                [&](size_t i, size_t is) { upload_read(plan.reads[i], is == chonk::NvmeIocp::no_slot ? nullptr : &st.slots[is]); });
            if (!res) {
                fail();
            }
            commit_staged();
            read_us += plan.reads.empty() ? 0 : ggml_time_us() - t_start;
            return;
        }

        pieces.clear();
        for (const auto & r : plan.reads) {
            pieces.push_back({ r, files[r.file].fd, nullptr });
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                wait_slot(s);
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    fail();
                }
            }
            const bool is_read = p.buf != nullptr && state[i] == 1;
            upload_read(p.read, is_read ? &st.slots[(st.next + i) % st.slots.size()] : nullptr);
        }

        commit_staged();
        st.next = (st.next + n_disp) % st.slots.size();
        read_us += pieces.empty() ? 0 : ggml_time_us() - t_start;
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                chonk::host_copy_reg_sub_bytes(it->second.size);
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // one pass over the weights of the devices of reg, see chonk::ExpertStore::pin. The table stays locked.
    struct session {
        moe_cache_pins & pins;
        ggml_backend_reg_t reg;
        const std::vector<llama_model::mapping> & mappings;
        std::unique_lock<std::mutex> lock = {};
        bool   (*pin_fn)(void *, size_t) = nullptr;
        void (*unpin_fn)(void *)         = nullptr;
        std::unordered_set<const void *> seen = {};
        size_t n_bytes = 0; // of the candidates
        size_t budget  = 0;
        bool   started = false;

        // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
        bool begin(const llama_model & model, size_t carry_reserve) {
            // -lm mmap and --no-host keep the weights pageable
            if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
                return false;
            }
            pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
            unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
            if (pin_fn == nullptr || unpin_fn == nullptr) {
                return false;
            }

            // Wave 0.2: couple post-init in-place mmap pinning with partial CUDA_Host copy policy.
            chonk::HostCopyConfig hc_cfg = chonk::HostCopyConfig::from_env();
            hc_cfg.load_auto     = (model.load_mode() == LLAMA_LOAD_MODE_AUTO);
            hc_cfg.use_mmap      = !mappings.empty();
            hc_cfg.no_host       = model.no_host();
            hc_cfg.no_alloc      = false;
            hc_cfg.has_host_buft = std::any_of(model.devices.begin(), model.devices.end(),
                [](const auto & d) { return ggml_backend_dev_host_buffer_type(d.dev) != nullptr; });
            const bool hc_active = hc_cfg.requested() && hc_cfg.windows_ok() && !hc_cfg.pin_experts &&
                hc_cfg.load_auto && hc_cfg.use_mmap && !hc_cfg.no_host && !hc_cfg.no_alloc && hc_cfg.has_host_buft;
            if (hc_active && hc_cfg.cap_set && hc_cfg.pin_layers > 0) {
                return false;
            }

            lock = std::unique_lock<std::mutex>(table().mutex);

            // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
            // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
            size_t ram_free;
            size_t ram_total;
            ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
            size_t n_dev = 1;
#ifdef _WIN32
            n_dev = std::count_if(model.devices.begin(), model.devices.end(), [&](const auto & d) { return ggml_backend_dev_backend_reg(d.dev) == reg; });
#endif
            const size_t margin = hc_active ? hc_cfg.effective_margin() : chonk::kHostCopyDefaultMargin;
            ram_free = llama_moe_cache_mem_available();
#ifdef _WIN32
            ram_free = chonk::AeonsBudget::subtract(ram_free, chonk::host_copy_reg_bytes());
#endif
            const size_t committed = table().total_bytes + chonk::host_copy_bytes() + chonk::CarryCharge::total.load();
            const size_t remaining = chonk::pin_budget(ram_free, ram_total, committed, n_dev, margin);
            budget = chonk::AeonsBudget::subtract(remaining, carry_reserve);
            return true;
        }

        // reuse a range already pinned by another context, else the weight must be in a file mapping
        bool candidate(const ggml_tensor * t) {
            const size_t size = ggml_nbytes(t);
            if (!t->data || pins.ptrs.count(t->data)) {
                return false;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = table().entries.find(key);
            if (it != table().entries.end()) {
                it->second.refs++;
                pins.handles.push_back(key);
                pins.ptrs.insert(t->data);
                return false;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            const bool mapped = size > 0 && std::any_of(mappings.begin(), mappings.end(), [&](const llama_model::mapping & m) {
                return ptr >= (uintptr_t) m.addr && ptr + size <= (uintptr_t) m.addr + m.size;
            });
            if (!mapped || !seen.insert(t->data).second) {
                return false;
            }
            n_bytes += size;
            return true;
        }

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        bool pin(void * ptr, size_t size) {
            if (!pin_fn(ptr, size)) {
                return false;
            }
            if (!started && seen.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, budget)/1024.0/1024.0);
            }
            started = true;
            const auto key = std::make_pair(reg, ptr);
            table().entries.emplace(key, entry{ size, 1, unpin_fn });
            table().total_bytes += size;
            chonk::host_copy_reg_add_bytes(size);
            pins.handles.push_back(key);
            pins.ptrs.insert(ptr);
            return true;
        }

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        void end(size_t n_pinned) const {
            if (n_pinned > 0 && n_pinned == n_bytes) {
                LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
            } else if (n_pinned > 0) {
                LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
            }
        }
    };
};

}

// ============================================================================
// Hobbit Asymmetric Hot-MXFP4 / Cold-Compact CPU Repacker (Wave-2 #4)
// Shared exact MXFP4 E2M1 palette tables (matched 1:1 with internal-ops.cu and
// sim_soft_topk_and_mxfp3.py). Zero new GGUF download required.
// ============================================================================
enum hobbit_cold_fmt : int32_t {
    HOBBIT_FMT_NONE  = 0,
    HOBBIT_FMT_R7P32 = 1, // 13 B / 32 (3.25 bpw, -23.5% PCIe, 14.30 dB SQNR vs MXFP4)
    HOBBIT_FMT_R6P16 = 2, // 12 B / 32 (3.00 bpw, -29.4% PCIe, 13.31 dB SQNR vs MXFP4)
    HOBBIT_FMT_R5P16 = 3, // 11 B / 32 (2.75 bpw, -35.3% PCIe, 10.85 dB SQNR vs MXFP4)
    HOBBIT_FMT_2BP64 = 4, // 10 B / 32 (2.50 bpw, -41.2% PCIe,  9.84 dB SQNR vs MXFP4)
};

static int32_t hobbit_fmt_block_bytes(int32_t fmt) {
    switch (fmt) {
        case HOBBIT_FMT_R7P32: return 13;
        case HOBBIT_FMT_R6P16: return 12;
        case HOBBIT_FMT_R5P16: return 11;
        case HOBBIT_FMT_2BP64: return 10;
        default:               return 0;
    }
}

static const char * hobbit_fmt_name(int32_t fmt) {
    switch (fmt) {
        case HOBBIT_FMT_R7P32: return "r7p32 (13B/32, 3.25bpw)";
        case HOBBIT_FMT_R6P16: return "r6p16 (12B/32, 3.00bpw)";
        case HOBBIT_FMT_R5P16: return "r5p16 (11B/32, 2.75bpw)";
        case HOBBIT_FMT_2BP64: return "2bp64 (10B/32, 2.50bpw)";
        default:               return "off";
    }
}

static constexpr int8_t k_hobbit_mxfp4_doubled[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

static constexpr uint8_t k_hobbit_r7p32[32][7] = {
    { 15, 13, 11,  0,  3,  5,  7 }, { 14, 11,  9,  0,  1,  3,  6 },
    { 14, 13, 11,  0,  3,  5,  6 }, { 15, 14, 11,  0,  3,  6,  7 },
    { 15, 12,  9,  0,  1,  4,  7 }, { 13, 12,  9,  0,  1,  4,  5 },
    { 14, 10,  9,  0,  1,  2,  6 }, { 15, 10,  9,  0,  1,  2,  7 },
    { 13, 11, 10,  0,  2,  3,  5 }, { 14, 12,  9,  0,  1,  4,  6 },
    { 15, 13, 10,  0,  2,  5,  7 }, { 13, 11,  9,  0,  1,  3,  5 },
    { 15, 11,  9,  0,  1,  3,  7 }, { 14, 12, 10,  0,  2,  4,  6 },
    { 15, 12, 10,  0,  2,  4,  7 }, { 13, 10,  9,  0,  1,  2,  5 },
    { 15, 14, 10,  0,  2,  6,  7 }, { 13, 12, 10,  0,  2,  4,  5 },
    { 15, 13,  9,  0,  1,  5,  7 }, { 14, 11, 10,  0,  2,  3,  6 },
    { 15, 13, 12,  0,  4,  5,  7 }, { 15, 14, 13,  0,  5,  6,  7 },
    { 15, 11, 10,  0,  2,  3,  7 }, { 14, 13, 10,  0,  2,  5,  6 },
    { 15, 14, 12,  0,  4,  6,  7 }, { 13, 12, 11,  0,  3,  4,  5 },
    { 14, 13,  9,  0,  1,  5,  6 }, { 14, 12, 11,  0,  3,  4,  6 },
    { 14, 13, 12,  0,  4,  5,  6 }, { 15, 14,  9,  0,  1,  6,  7 },
    { 15, 12, 11,  0,  3,  4,  7 }, { 11, 10,  9,  0,  1,  2,  3 },
};

static constexpr uint8_t k_hobbit_r6p16[16][6] = {
    { 14, 11,  0,  3,  6,  7 }, { 15, 13, 11,  0,  3,  5 },
    { 15, 13, 10,  2,  5,  7 }, { 13, 11,  0,  3,  5,  7 },
    { 14, 11,  9,  1,  3,  6 }, { 13, 11,  0,  3,  5,  6 },
    { 15, 14, 11,  0,  3,  6 }, { 15, 12,  9,  1,  4,  7 },
    { 14, 12,  9,  0,  1,  4 }, { 12,  9,  0,  1,  4,  6 },
    { 14, 13, 11,  0,  3,  5 }, { 12,  9,  0,  1,  4,  7 },
    { 15, 12,  9,  0,  1,  4 }, { 15, 14, 10,  2,  6,  7 },
    { 15, 13,  9,  1,  5,  7 }, { 13, 12,  9,  1,  4,  5 },
};

static constexpr uint8_t k_hobbit_r5p16[16][5] = {
    { 14, 11,  0,  3,  6 }, { 15, 11,  0,  3,  7 },
    { 15, 13,  0,  5,  7 }, { 13, 11,  0,  3,  5 },
    { 15, 12,  0,  4,  7 }, { 14,  9,  0,  1,  6 },
    { 14, 10,  0,  2,  6 }, { 15,  9,  0,  1,  7 },
    { 13,  9,  0,  1,  5 }, { 13, 10,  0,  2,  5 },
    { 15, 10,  0,  2,  7 }, { 15, 14,  0,  6,  7 },
    { 14, 12,  0,  4,  6 }, { 12,  9,  0,  1,  4 },
    { 13, 12,  0,  4,  5 }, { 14, 13,  0,  5,  6 },
};

static constexpr uint8_t k_hobbit_4p64[64][4] = {
    { 14, 10,  2,  6 }, { 11,  0,  3,  6 }, { 14, 11,  0,  3 }, { 12,  0,  3,  7 },
    { 15, 11,  0,  4 }, { 13,  9,  1,  5 }, { 15, 11,  3,  7 }, { 15, 12,  0,  5 },
    { 13,  0,  4,  7 }, { 15, 11,  0,  3 }, { 11,  0,  3,  7 }, { 14,  0,  5,  7 },
    { 13, 10,  2,  5 }, { 12,  0,  5,  7 }, { 15, 13,  0,  4 }, { 15, 13,  0,  6 },
    { 15, 10,  2,  7 }, { 12,  0,  4,  6 }, { 14, 11,  3,  6 }, { 15, 11,  0,  5 },
    { 14, 12,  0,  4 }, { 13,  0,  5,  7 }, {  9,  0,  1,  6 }, { 12,  0,  4,  7 },
    { 13,  0,  3,  7 }, { 11,  0,  3,  5 }, { 15, 13,  0,  5 }, { 15, 12,  0,  4 },
    { 14,  9,  0,  1 }, { 14,  0,  4,  7 }, { 13, 11,  0,  3 }, { 15,  9,  0,  1 },
    {  9,  0,  1,  7 }, { 15, 12,  0,  6 }, { 14,  9,  1,  6 }, { 11,  0,  5,  7 },
    { 14, 10,  0,  2 }, { 15, 12,  0,  3 }, { 10,  0,  2,  6 }, { 15, 13,  0,  3 },
    { 11,  0,  2,  7 }, { 13, 12,  0,  4 }, { 11,  0,  4,  7 }, { 15, 11,  0,  2 },
    { 15, 11,  0,  6 }, { 15, 12,  4,  7 }, { 14,  0,  3,  7 }, { 13, 11,  3,  5 },
    { 10,  0,  3,  7 }, { 15, 10,  0,  3 }, { 15, 12,  0,  7 }, { 12,  0,  4,  5 },
    { 11,  0,  1,  7 }, { 12,  9,  1,  4 }, { 15,  0,  5,  7 }, { 15, 13,  0,  7 },
    {  9,  0,  3,  7 }, { 15,  9,  0,  3 }, { 15,  9,  1,  7 }, { 15, 11,  0,  1 },
    {  9,  0,  1,  5 }, { 15, 13,  5,  7 }, { 14,  0,  6,  7 }, { 12,  0,  2,  7 },
};

template <int P, int K>
struct hobbit_pal_lut {
    uint8_t  code[P][25];
    uint16_t err2[P][25];

    hobbit_pal_lut(const uint8_t (&pals)[P][K]) {
        for (int p = 0; p < P; ++p) {
            for (int v = -12; v <= 12; ++v) {
                int best_c = 0;
                int best_e = 1 << 30;
                for (int k = 0; k < K; ++k) {
                    const int d = v - (int) k_hobbit_mxfp4_doubled[pals[p][k]];
                    const int e = d * d;
                    if (e < best_e) {
                        best_e = e;
                        best_c = k;
                    }
                }
                code[p][v + 12] = (uint8_t) best_c;
                err2[p][v + 12] = (uint16_t) best_e;
            }
        }
    }
};

static inline void hobbit_write_u32_le(uint8_t * dst, uint32_t v) {
    dst[0] = (uint8_t) (v & 0xffu);
    dst[1] = (uint8_t) ((v >> 8) & 0xffu);
    dst[2] = (uint8_t) ((v >> 16) & 0xffu);
    dst[3] = (uint8_t) ((v >> 24) & 0xffu);
}

static inline void hobbit_write_u64_le(uint8_t * dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst[i] = (uint8_t) ((v >> (8 * i)) & 0xffu);
    }
}

template <int P, int K>
static inline int hobbit_pick_best_pal(const hobbit_pal_lut<P, K> & lut, const int8_t v_idx[32], uint8_t codes[32]) {
    int best_p = 0;
    int best_tot = 1 << 30;
    for (int p = 0; p < P; ++p) {
        int tot = 0;
        const uint16_t * e = lut.err2[p];
        for (int j = 0; j < 32; ++j) {
            tot += e[v_idx[j]];
        }
        if (tot < best_tot) {
            best_tot = tot;
            best_p = p;
        }
    }
    const uint8_t * c = lut.code[best_p];
    for (int j = 0; j < 32; ++j) {
        codes[j] = c[v_idx[j]];
    }
    return best_p;
}

static void hobbit_repack_expert_mxfp4(const uint8_t * src, uint8_t * dst, int64_t n_blocks, int32_t fmt) {
    static const hobbit_pal_lut<32, 7> lut7(k_hobbit_r7p32);
    static const hobbit_pal_lut<16, 6> lut6(k_hobbit_r6p16);
    static const hobbit_pal_lut<16, 5> lut5(k_hobbit_r5p16);
    static const hobbit_pal_lut<64, 4> lut4(k_hobbit_4p64);

    const int32_t bsz = hobbit_fmt_block_bytes(fmt);
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t * sb = src + b * 17;
        uint8_t * db = dst + b * bsz;
        db[0] = sb[0]; // preserve exact E8M0 scale byte

        int8_t v_idx[32];
        for (int j = 0; j < 16; ++j) {
            v_idx[j]      = (int8_t) (k_hobbit_mxfp4_doubled[sb[1 + j] & 0x0fu] + 12);
            v_idx[j + 16] = (int8_t) (k_hobbit_mxfp4_doubled[sb[1 + j] >> 4]    + 12);
        }

        uint8_t codes[32];
        if (fmt == HOBBIT_FMT_R7P32) {
            const uint32_t p = (uint32_t) hobbit_pick_best_pal(lut7, v_idx, codes);
            uint32_t w0 = 0, w1 = 0, w2 = 0;
            for (int j = 10; j >= 0; --j) { w0 = w0 * 7u + codes[j]; }
            for (int j = 21; j >= 11; --j) { w1 = w1 * 7u + codes[j]; }
            for (int j = 31; j >= 22; --j) { w2 = w2 * 7u + codes[j]; }
            w0 |= (p & 1u) << 31;
            w1 |= ((p >> 1) & 1u) << 31;
            w2 |= ((p >> 2) & 7u) << 29;
            hobbit_write_u32_le(db + 1, w0);
            hobbit_write_u32_le(db + 5, w1);
            hobbit_write_u32_le(db + 9, w2);
        } else if (fmt == HOBBIT_FMT_R6P16) {
            const uint64_t p = (uint64_t) hobbit_pick_best_pal(lut6, v_idx, codes);
            uint32_t u0 = 0, u1 = 0, u2 = 0;
            for (int j = 10; j >= 0; --j) { u0 = u0 * 6u + codes[j]; }
            for (int j = 21; j >= 11; --j) { u1 = u1 * 6u + codes[j]; }
            for (int j = 31; j >= 22; --j) { u2 = u2 * 6u + codes[j]; }
            const uint64_t lo = (uint64_t) u0 | ((uint64_t) u1 << 29) | ((uint64_t) u2 << 58);
            const uint32_t hi = (uint32_t) ((u2 >> 6) | (p << 20));
            hobbit_write_u64_le(db + 1, lo);
            db[9]  = (uint8_t) (hi & 0xffu);
            db[10] = (uint8_t) ((hi >> 8) & 0xffu);
            db[11] = (uint8_t) ((hi >> 16) & 0xffu);
        } else if (fmt == HOBBIT_FMT_R5P16) {
            const uint32_t p = (uint32_t) hobbit_pick_best_pal(lut5, v_idx, codes);
            uint32_t u0 = 0, u1 = 0, u2 = 0;
            for (int j = 12; j >= 0; --j) { u0 = u0 * 5u + codes[j]; }
            for (int j = 25; j >= 13; --j) { u1 = u1 * 5u + codes[j]; }
            for (int j = 31; j >= 26; --j) { u2 = u2 * 5u + codes[j]; }
            const uint64_t lo = (uint64_t) u0 | ((uint64_t) u1 << 31) | ((uint64_t) u2 << 62);
            const uint32_t hi = (u2 >> 2) | (p << 12);
            hobbit_write_u64_le(db + 1, lo);
            db[9]  = (uint8_t) (hi & 0xffu);
            db[10] = (uint8_t) ((hi >> 8) & 0xffu);
        } else if (fmt == HOBBIT_FMT_2BP64) {
            const uint8_t p = (uint8_t) hobbit_pick_best_pal(lut4, v_idx, codes);
            db[1] = p;
            for (int j = 0; j < 8; ++j) {
                db[2 + j] = (uint8_t) (
                    codes[4 * j + 0] |
                    (codes[4 * j + 1] << 2) |
                    (codes[4 * j + 2] << 4) |
                    (codes[4 * j + 3] << 6));
            }
        }
    }
}

static int32_t hobbit_parse_cold_fmt() {
    const char * env = getenv("LLAMA_CHONK_COLD_FMT");
    if (env == nullptr || *env == '\0') {
        return HOBBIT_FMT_NONE;
    }
    if (strcmp(env, "0") == 0 || strcmp(env, "off") == 0 || strcmp(env, "none") == 0) {
        return HOBBIT_FMT_NONE;
    }
    if (strcmp(env, "1") == 0 || strcmp(env, "r7p32") == 0) {
        return HOBBIT_FMT_R7P32;
    }
    if (strcmp(env, "2") == 0 || strcmp(env, "r6p16") == 0) {
        return HOBBIT_FMT_R6P16;
    }
    if (strcmp(env, "3") == 0 || strcmp(env, "r5p16") == 0) {
        return HOBBIT_FMT_R5P16;
    }
    if (strcmp(env, "4") == 0 || strcmp(env, "2bp64") == 0) {
        return HOBBIT_FMT_2BP64;
    }
    LLAMA_LOG_WARN("llama_moe_cache: unrecognized LLAMA_CHONK_COLD_FMT='%s', disabling Hobbit cold tier\n", env);
    return HOBBIT_FMT_NONE;
}

static float chonk_soft_topk_tau() {
    static const float tau = []() -> float {
        const char * env = getenv("LLAMA_CHONK_SOFT_TOPK_TAU");
        if (env == nullptr || *env == '\0') {
            return 0.0f;
        }
        char * end = nullptr;
        const float v = std::strtof(env, &end);
        if (end == env || *end != '\0' || !std::isfinite(v) || v <= 0.0f) {
            return 0.0f;
        }
        return std::clamp(v, 0.0f, 0.5f);
    }();
    return tau;
}

static int32_t chonk_soft_topk_min_k(int32_t n_used) {
    static const int32_t raw = []() -> int32_t {
        const char * env = getenv("LLAMA_CHONK_SOFT_TOPK_MIN_K");
        if (env == nullptr || *env == '\0') {
            return 6;
        }
        char * end = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (end == env || *end != '\0' || v <= 0) {
            return 6;
        }
        return (int32_t) std::clamp<long>(v, 1, 64);
    }();
    return std::max<int32_t>(1, std::min<int32_t>(raw, n_used));
}

// Shared two-cache-line doorbell header matching ggml/src/ggml-cuda/internal-ops.cu (W2 #3)
struct moe_cache_cold_ctrl {
    uint32_t count;
    uint32_t il;
    uint32_t n_tokens;
    uint32_t n_used;
    uint32_t req_seq;
    uint32_t lane_ns; // CHONK_HETERO_MOE=1: times of the request time_seq, written by the device
    uint32_t wait_ns;
    uint32_t time_seq;
    uint32_t pad0[8];

    uint32_t done_seq;
    uint32_t abort;
    uint32_t pad1[14];
};
static_assert(sizeof(moe_cache_cold_ctrl) == 128, "moe_cache_cold_ctrl must span two 64-byte cache lines");

static inline uint32_t moe_cold_load_acquire(const uint32_t * p) {
#if defined(_MSC_VER)
    const uint32_t v = *(const volatile uint32_t *) p;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void moe_cold_store_release(uint32_t * p, uint32_t v) {
#if defined(_MSC_VER)
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile uint32_t *) p = v;
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

static inline void moe_cold_cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(_M_ARM64)
    __yield();
#else
    std::this_thread::yield();
#endif
}

// Waiting for the next request: spin while tokens are being written, then back off, so that an idle server does not keep its cold workers at 100% CPU.
// idle_since is 0 at the start of a wait. The first request after a pause starts up to 2 ms later.
static void moe_cold_idle_wait(int64_t & spins, const int64_t spin_iters, int64_t & idle_since) {
    if (++spins < spin_iters) {
        moe_cold_cpu_relax();
        return;
    }
    const int64_t now = ggml_time_us();
    if (idle_since == 0) {
        idle_since = now;
    }
    const int64_t idle_us = now - idle_since;
    if (idle_us < 20*1000) {
        std::this_thread::yield();
    } else {
        std::this_thread::sleep_for(std::chrono::microseconds(idle_us < 1000*1000 ? 200 : 2000));
    }
}

// Enumerate one logical CPU per distinct physical core (avoiding SMT sibling contention), leaving 2 CPUs free.
static std::vector<int> moe_cold_pick_physical_cpus(int max_workers) {
    const int hw = (int) std::thread::hardware_concurrency();
    int avail = hw;
    std::vector<int> cpus;
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool has_aff = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
    if (has_aff) {
        int cnt = CPU_COUNT(&allowed);
        if (cnt > 0) {
            avail = cnt;
        }
    }
    const int limit = std::max(1, std::min(max_workers, avail > 2 ? avail - 2 : 1));
    std::unordered_set<std::string> seen_core;
    for (int cpu = 0; cpu < std::max(hw, CPU_SETSIZE) && cpu < CPU_SETSIZE && (int) cpus.size() < limit; ++cpu) {
        if (has_aff && !CPU_ISSET(cpu, &allowed)) {
            continue;
        }
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
        std::string sib;
        if (f && std::getline(f, sib)) {
            if (seen_core.insert(sib).second) {
                cpus.push_back(cpu);
            }
        } else {
            cpus.push_back(cpu);
        }
    }
    if (cpus.empty() && has_aff) {
        for (int cpu = 0; cpu < CPU_SETSIZE && (int) cpus.size() < limit; ++cpu) {
            if (CPU_ISSET(cpu, &allowed)) {
                cpus.push_back(cpu);
            }
        }
    }
#elif defined(_WIN32)
    const int limit = std::max(1, std::min(max_workers, avail > 2 ? avail - 2 : 1));
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
            size_t off = 0;
            while (off < len && (int) cpus.size() < limit) {
                auto * info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + off);
                if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0) {
                    const KAFFINITY mask = info->Processor.GroupMask[0].Mask;
                    for (int b = 0; b < 64; ++b) {
                        if ((mask >> b) & 1ull) {
                            cpus.push_back(b);
                            break;
                        }
                    }
                }
                off += info->Size;
            }
        }
    }
#else
    const int limit = std::max(1, std::min(max_workers, avail > 2 ? avail - 2 : 1));
#endif
    if (cpus.empty()) {
        for (int i = 0; i < limit; ++i) {
            cpus.push_back(i);
        }
    }
    return cpus;
}

static void moe_cold_pin_thread_to_cpu(int cpu_id) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#elif defined(_WIN32)
    if (cpu_id >= 0 && cpu_id < 64) {
        (void) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1ull << cpu_id);
    }
#else
    GGML_UNUSED(cpu_id);
#endif
}

struct llama_moe_cache::impl {
    const bool allow_unverified_router = chonk::allow_unverified_router();
    std::once_flag router_warning;

    // the group that a device caches in its compute buffer
    struct borrowed {
        int32_t ig = -1; // -1 if none

        // where the banks were when last filled, no buffer if they must be filled again
        ggml_backend_buffer_t buf      = nullptr;
        size_t                buf_size = 0;
        std::vector<const void *> data; // of every bank and scale bank, see borrow_input::device_banks::addresses

        // size of the experts that the banks hold, without allocations: of those that a load would hold (see borrow)
        size_t n_bytes = 0;
    };

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        borrowed borrow;
        int64_t  n_fill = 0; // times the borrowed banks were filled
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
        bool warmed = false; // see warm_up
        bool host = true; // all of its experts are in host memory, else they are read with ggml_backend_tensor_get
        bool pinned_host = false; // all of its experts are in the device's pinned host buffer type (e.g. CUDA_Host)

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log, the misses that found no slot
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2 or 5] layer clocks followed by counts
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            ggml_tensor * carry    = nullptr; // I32 [n_layer] layer::cpu_acc, if the device leaves misses to the host part
                                              // CHONK_HETERO_MOE=1: I32 [2*n_layer] the caps of the layers, then their counts of multi-row misses
            std::vector<int32_t> caps;        // CHONK_HETERO_MOE=1: the caps in carry
            bool    ok         = false; // the device looks up and fills the cache within the graph
            int64_t max_in_graph = 0;   // verified max ubatch tokens looked up within the graph
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int32_t n_no_slot  = 0;     // last download: misses that found no slot since the last upload
            int64_t counts[5]  = {};    // last download: hits, fills, optional CPU misses, early fills and warm hits
            bool sparse_capable = false;
            bool neuron_major = false;
            chonk_sparse_layout sparse_layout; // when to change neuron_major

            // the layout of the ffn_down bank in a graph of n_tokens tokens, the same until the graph is computed
            bool sparse(int64_t n_tokens) const {
                return sparse_capable && sparse_layout.want(n_tokens, neuron_major);
            }
        } dev;

        // --moe-cache-bias only, see route_swap_enable
        ggml_context_ptr route_ctx;
        ggml_backend_buffer_ptr route_buf;
        ggml_tensor * route_state = nullptr; // I32 [chonk_swap::n_state, n_layer]

        // Wave A4a PSR (--chonk-fast / CHONK_FAST_PSR=1) & Wave D2 CoPrune (CHONK_COPRUNE=1)
        // Separate state tensors allow CoPrune + PSR cooperation (CHONK_COPRUNE_PSR_COOP=1) while sharing psr_map.
        ggml_context_ptr        psr_map_ctx;
        ggml_backend_buffer_ptr psr_map_buf;
        ggml_tensor *           psr_map              = nullptr; // I32 [n_expert, n_layer] 3-tier residency sync
        std::vector<int32_t>    psr_map_host;
        ggml_context_ptr        psr_ctx;
        ggml_backend_buffer_ptr psr_buf;
        ggml_tensor *           psr_state            = nullptr; // I32 [4, n_layer] for PSR
        uint64_t                psr_expert_bytes     = 0;
        bool                    psr_enabled          = false;
        ggml_context_ptr        coprune_ctx;
        ggml_backend_buffer_ptr coprune_buf;
        ggml_tensor *           coprune_state        = nullptr; // I32 [4, n_layer] for CoPrune
        uint64_t                coprune_expert_bytes = 0;
        bool                    coprune_enabled      = false;

        // Wave D2 Part B: H-OPT Belady next-use lookahead hints (CHONK_HOPT_BELADY=1, lossless)
        chonk::HoptBeladyHints  hopt_hints;

        // Wave A1 Ostinato per-group state (inactive when CHONK_OSTINATO=0)
        int64_t            ostinato_tokens     = 0;
        int64_t            ostinato_last_tok   = 0;
        uint64_t           ostinato_rebalances = 0;
        uint64_t           ostinato_swaps      = 0;
        std::vector<float> ostinato_prior_crf;
    };
    float route_beta(const llm_graph_context & g, int32_t ig) const;
    bool  psr_eligible(const llm_graph_context & g, int32_t ig) const;
    bool  coprune_eligible(const llm_graph_context & g, int32_t ig) const;
    bool  group_uses_nvme(int32_t ig) const;
    bool  ensure_psr_map(group & grp);
    void  upload_psr_map(group & g, bool async);

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t phys_il = -1;               // weight row: the first layer with the same weights, see row_of
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        bool    direct_cold = false;        // eligible for Fiddler fused MXFP4 up+relu_sqr+down direct CPU execution
        const ggml_tensor * exp_probs_b = nullptr; // optional router bias [n_expert] for startup seeding
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t id;           // device
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    static bool enabled(const char * name) {
        const char * env = getenv(name);
        return env && strcmp(env, "1") == 0;
    }

    static bool enabled_default_true(const char * name) {
        const char * env = getenv(name);
        return !env || *env == '\0' || strcmp(env, "0") != 0;
    }

    static bool prefetch_enabled() {
        if (const char * env = getenv("LLAMA_CHONK_MOE_PREFETCH")) {
            return strcmp(env, "1") == 0;
        }
        return enabled("LLAMA_NEMOCHONK_MOE_PREFETCH");
    }

    static int32_t configured_evict_policy() {
        const char * env = getenv("LLAMA_MOE_CACHE_EVICT_POLICY");
        if (env == nullptr || *env == '\0' || strcmp(env, "class_lru") == 0 || strcmp(env, "default") == 0) {
            return 0;
        }
        if (strcmp(env, "class_lru_mult") == 0) { return 1; }
        if (strcmp(env, "wtinylfu") == 0)       { return 2; }
        if (strcmp(env, "s3fifo") == 0)         { return 3; }
        LLAMA_LOG_WARN("llama_moe_cache: unknown LLAMA_MOE_CACHE_EVICT_POLICY='%s', using class_lru\n", env);
        return 0;
    }

    static int32_t configured_mult_cap(int32_t policy) {
        if (const char * env = getenv("LLAMA_MOE_CACHE_MULT_CAP"); env != nullptr && *env != '\0') {
            char * end = nullptr;
            const long v = std::strtol(env, &end, 10);
            if (end != env && *end == '\0' && v >= 1 && v <= 16) {
                return (int32_t) v;
            }
        }
        return policy == 1 ? 4 : 0; // default cap=4 for class_lru_mult; +1/batch for class_lru/wtinylfu/s3fifo
    }

    static int32_t configured_xlp_pairs() {
        if (const char * env = getenv("LLAMA_MOE_CACHE_XLP_PAIRS"); env != nullptr && *env != '\0') {
            char * end = nullptr;
            const long v = std::strtol(env, &end, 10);
            if (end != env && *end == '\0' && v >= 0 && v <= 64) {
                return (int32_t) v;
            }
        }
        return 0;
    }

    static float configured_xlp_min_prec() {
        if (const char * env = getenv("LLAMA_MOE_CACHE_XLP_MIN_PREC"); env != nullptr && *env != '\0') {
            char * end = nullptr;
            const float v = std::strtof(env, &end);
            if (end != env && *end == '\0' && v >= 0.0f && v <= 1.0f) {
                return v;
            }
        }
        return 0.60f;
    }

    static const char * evict_policy_name(int32_t policy) {
        switch (policy) {
            case 1: return "class_lru_mult";
            case 2: return "wtinylfu";
            case 3: return "s3fifo";
            default: return "class_lru";
        }
    }

    // Bounded cross-layer (L -> L+1) co-occurrence predictor with per-layer precision hysteresis.
    // Never touches CRF, last_use, or demand LRU slots; disabled unless LLAMA_MOE_CACHE_XLP_PAIRS > 0.
    struct xlp_tracker {
        static constexpr int32_t top_k  = 4;
        static constexpr int32_t window = 32;
        static constexpr int32_t probe_interval = 16;

        struct edge {
            int32_t dst = -1;
            uint16_t cnt = 0;
        };
        struct layer_hyst {
            uint32_t ring = 0; // last `window` outcomes (bit = useful)
            int32_t  count = 0;
            int32_t  pos = 0;
            bool     active = true;
            int32_t  probe_cd = 0;
            std::vector<int32_t> pending;
        };

        int32_t max_pairs = 0;
        float   min_prec  = 0.60f;
        int32_t n_expert  = 0;
        int32_t prev_il   = -1;
        std::vector<int32_t> prev_uniq;
        std::vector<std::vector<std::array<edge, top_k>>> trans; // [n_layer-1][n_expert][top_k]
        std::vector<layer_hyst> hyst;

        size_t issued = 0;
        size_t useful = 0;
        size_t false_pos = 0;
        size_t suppressed = 0;
        size_t bytes = 0;

        void init(int32_t n_layer, int32_t n_exp, int32_t pairs, float prec_floor) {
            max_pairs = pairs;
            min_prec  = prec_floor;
            n_expert  = n_exp;
            if (max_pairs <= 0 || n_layer < 2 || n_exp <= 0) {
                return;
            }
            trans.assign(n_layer - 1, std::vector<std::array<edge, top_k>>(n_exp));
            hyst.assign(n_layer, {});
        }

        void reset_pending() {
            prev_il = -1;
            prev_uniq.clear();
            for (auto & h : hyst) {
                h.pending.clear();
            }
        }

        void record_outcome(int32_t il, bool hit_useful) {
            auto & h = hyst[il];
            const uint32_t bit = 1u << h.pos;
            h.ring = hit_useful ? (h.ring | bit) : (h.ring & ~bit);
            h.pos  = (h.pos + 1) % window;
            if (h.count < window) {
                h.count++;
            }
            if (h.count >= window / 2) {
                int ones = 0;
                for (int i = 0; i < h.count; ++i) {
                    ones += (int) ((h.ring >> i) & 1u);
                }
                const float prec = (float) ones / (float) h.count;
                if (h.active && prec < min_prec) {
                    h.active = false;
                    h.probe_cd = probe_interval;
                } else if (!h.active && prec >= min_prec + 0.10f) {
                    h.active = true;
                }
            }
        }

        void observe(int32_t il, const std::vector<int32_t> & uniq, const int32_t * nxt_slot_map, int32_t n_slots,
                     const int32_t * cur_slot_map, size_t pair_bytes) {
            if (max_pairs <= 0 || il < 0 || il >= (int32_t) hyst.size()) {
                return;
            }
            auto & h = hyst[il];
            if (!h.pending.empty()) {
                for (int32_t pe : h.pending) {
                    issued++;
                    bytes += pair_bytes;
                    const bool demanded = std::find(uniq.begin(), uniq.end(), pe) != uniq.end();
                    const bool was_miss = demanded && cur_slot_map != nullptr && cur_slot_map[pe] >= n_slots;
                    if (was_miss) {
                        useful++;
                    } else {
                        false_pos++;
                    }
                    record_outcome(il, was_miss);
                }
                h.pending.clear();
            }
            if (prev_il == il - 1 && !prev_uniq.empty() && prev_il >= 0 && prev_il < (int32_t) trans.size()) {
                auto & tbl = trans[prev_il];
                const size_t src_lim = std::min<size_t>(prev_uniq.size(), 10);
                for (size_t si = 0; si < src_lim; ++si) {
                    auto & row = tbl[prev_uniq[si]];
                    for (int32_t de : uniq) {
                        int slot = -1;
                        int min_idx = 0;
                        for (int k = 0; k < top_k; ++k) {
                            if (row[k].dst == de) { slot = k; break; }
                            if (row[k].dst < 0) { slot = k; break; }
                            if (row[k].cnt < row[min_idx].cnt) { min_idx = k; }
                        }
                        if (slot >= 0) {
                            row[slot].dst = de;
                            if (row[slot].cnt < UINT16_MAX) { row[slot].cnt++; }
                        } else if (row[min_idx].cnt > 0) {
                            row[min_idx].cnt--;
                            if (row[min_idx].cnt == 0) { row[min_idx] = { de, 1 }; }
                        }
                    }
                }
            }
            const int32_t nxt = il + 1;
            if (nxt_slot_map != nullptr && il < (int32_t) trans.size() && nxt < (int32_t) hyst.size()) {
                auto & nh = hyst[nxt];
                bool allow = nh.active;
                if (!allow) {
                    if (--nh.probe_cd <= 0) {
                        allow = true;
                        nh.probe_cd = probe_interval;
                    } else {
                        suppressed++;
                    }
                }
                if (allow) {
                    const int32_t k_lim = std::min<int32_t>(max_pairs, 2);
                    std::array<std::pair<int32_t, int32_t>, 8> cands = {};
                    int n_cand = 0;
                    const auto & tbl = trans[il];
                    const size_t src_lim = std::min<size_t>(uniq.size(), 10);
                    for (size_t si = 0; si < src_lim; ++si) {
                        for (const edge & ed : tbl[uniq[si]]) {
                            if (ed.dst < 0 || ed.cnt < 2 || nxt_slot_map[ed.dst] < n_slots) {
                                continue;
                            }
                            bool found = false;
                            for (int c = 0; c < n_cand; ++c) {
                                if (cands[c].first == ed.dst) {
                                    cands[c].second += ed.cnt;
                                    found = true;
                                    break;
                                }
                            }
                            if (!found && n_cand < (int) cands.size()) {
                                cands[n_cand++] = { ed.dst, ed.cnt };
                            }
                        }
                    }
                    std::sort(cands.begin(), cands.begin() + n_cand,
                        [](const auto & a, const auto & b) { return a.second > b.second; });
                    for (int c = 0; c < std::min(n_cand, k_lim); ++c) {
                        nh.pending.push_back(cands[c].first);
                    }
                }
            }
            prev_il = il;
            prev_uniq = uniq;
        }
    };

    struct prefill_stats {
        size_t batches = 0, staged = 0, h2d = 0, d2d = 0, reused = 0, misses = 0, leased = 0, fallback = 0;
        size_t selected = 0, skipped = 0, prestaged = 0, prestage_hits = 0, chunk_reuse_pairs = 0;
        double ids_ms = 0, stage_ms = 0, drain_ms = 0;
        bool selective = false, lookahead = false, batched = false;
        // LLAMA_MOE_PREFILL_STAGE_OVERLAP only (reported only when overlap ran)
        size_t hot = 0, hot_hits = 0, hot_wasted = 0, delta = 0, hot_fallback = 0, banks = 0;
        double block_ms = 0;
        bool overlap = false;
    } bulk;
    const bool will_need = enabled("LLAMA_MOE_CACHE_WILLNEED");
    int64_t n_no_slot_total = 0; // misses of the lookups within the graph that found no slot to replace
    bool warned_no_slot = false;
    const bool batched_prefill  = std::getenv("LLAMA_CHONK_BATCHED_PREFILL") != nullptr
        ? enabled("LLAMA_CHONK_BATCHED_PREFILL")
        : enabled("LLAMA_MOE_PREFILL_STREAM");
    const bool stream_prefill   = batched_prefill ? enabled_default_true("LLAMA_MOE_PREFILL_STREAM") : enabled("LLAMA_MOE_PREFILL_STREAM");
    const bool stream_selective = stream_prefill && (batched_prefill ? enabled_default_true("LLAMA_MOE_PREFILL_STREAM_SELECTIVE") : enabled("LLAMA_MOE_PREFILL_STREAM_SELECTIVE"));
    const bool stream_lookahead = stream_selective && enabled_default_true("LLAMA_MOE_PREFILL_STREAM_LOOKAHEAD");
    const bool trace_prefill = enabled("LLAMA_MOE_PREFILL_TRACE");
    std::vector<uint32_t> prefill_hits;

    // Cross-ubatch prompt-continuation state for U4 delta reuse across chunks of the same prompt.
    struct prefill_chunk_state {
        int32_t  seq_id    = -1;
        int32_t  next_pos  = -1;
        uint64_t bank_gen  = 0;
        uint64_t saved_gen = 0;
        int32_t  bank_il[2]    = { -1, -1 };
        bool     bank_guard[2] = { false, false };
        std::vector<uint8_t> bank_mask[2];
        std::vector<std::vector<uint8_t>> prev_used; // [n_layer][n_expert]

        void invalidate_banks() {
            ++bank_gen;
            bank_il[0] = bank_il[1] = -1;
            bank_guard[0] = bank_guard[1] = false;
            bank_mask[0].clear();
            bank_mask[1].clear();
        }

        void reset_prompt() {
            seq_id   = -1;
            next_pos = -1;
            prev_used.clear();
            invalidate_banks();
        }
    } prefill_chunks;

    // Strike #2: speculative hot pre-stage of route j+1 during route j's GEMMs,
    // then a delta of the routed experts it missed. Off unless set to 1.
    static double env_num(const char * name, double def, double lo, double hi) {
        const char * env = getenv(name);
        char * end = nullptr;
        const double v = env && *env ? std::strtod(env, &end) : def;
        return env && *env && (*end || !(v >= lo && v <= hi)) ? def : v;
    }
    const bool   stage_overlap   = stream_selective && enabled("LLAMA_MOE_PREFILL_STAGE_OVERLAP");
    const double hot_min_q       = env_num("LLAMA_MOE_PREFILL_STAGE_HOT_MIN_P", 0.5, 0.0, 1.0);
    const double hot_max_k       = env_num("LLAMA_MOE_PREFILL_STAGE_HOT_K", 0.0, 0.0, 1048576.0);
    const bool   hot_up_only     = env_num("LLAMA_MOE_PREFILL_STAGE_HOT_UP_ONLY", 0.0, 0.0, 1.0) != 0.0;
    const double min_head_mib    = env_num("LLAMA_MOE_PREFILL_MIN_HEAD_MIB", 1024.0, 0.0, 1048576.0);
    const double single_head_mib = env_num("LLAMA_MOE_PREFILL_SINGLE_BANK_MIN_HEAD_MIB", 0.0, 0.0, 1048576.0);
    const bool   single_bank     = env_num("LLAMA_MOE_PREFILL_SINGLE_BANK", 1.0, 0.0, 1.0) != 0.0;
    // Per-layer routed-expert selections per token, decayed by half per streamed ubatch.
    std::vector<float> hist;     // [layers.size()*n_expert]
    std::vector<float> hist_tok; // [layers.size()]

#ifdef GGML_USE_CUDA
    chonk_pp::sweep_bank sweep_banks[2];
    bool sweep_failed = false;
    bool stage_sweep(size_t j);

    struct prefill_plan {
        uint32_t sweep_tiles = 0;
        uint64_t sweep_gen[2] = {};
        size_t h2d_start = 0, d2d_start = 0;
        struct route {
            int32_t il;  // the KV slot of the visit: ids, routing history
            int32_t row; // the weights and their state in the cache
            ggml_tensor * weights[2] = {};
            ggml_tensor * ids = nullptr;
            ggml_tensor * router_end = nullptr;
            bool pinned[2] = {};
        };
        ggml_backend_sched_t sched = nullptr;
        ggml_cuda_prefill * cuda = nullptr;
        group * pool = nullptr;
        int32_t head = 0;
        int32_t stride = 0;
        size_t pair_bytes = 0;
        uint32_t ubatch_tokens = 0;
        bool bounce = false;
        bool selective = false;
        bool lookahead = false;
        bool same_prompt = false;
        int32_t seq_id = -1;
        int32_t pos_end = -1;
        std::vector<route> routes;
        std::unordered_map<const ggml_tensor *, int> tags;
        std::unordered_map<const ggml_tensor *, int> node_tags;
        std::vector<int32_t> ids_buf;
        std::vector<uint8_t> prestaged[2];
        int64_t prestaged_ord[2] = { -1, -1 };
        std::future<bool> producer;
        size_t released = 0;
        int phase = 0;
        int32_t touched[2] = {};
        bool guard_zeroed[2] = {};
        // Overlap mode. One bank when two do not fit (small VRAM): no pre-stage.
        int n_banks = 2;
        bool overlap = false;
        std::vector<uint8_t> hot[2]; // experts pre-staged into each bank
        int64_t hot_for[2] = {-1, -1}; // route the hot set of the bank belongs to

        static int tag(const ggml_tensor * node, void * user) {
            auto & p = *static_cast<llama_moe_cache *>(user)->pimpl->plan;
            if (node->op == GGML_OP_MUL_MAT_ID) {
                const auto it = p.tags.find(node->src[0]);
                return it == p.tags.end() ? 0 : it->second;
            }
            if (p.selective) {
                const auto it = p.node_tags.find(node);
                return it == p.node_tags.end() ? 0 : it->second;
            }
            return 0;
        }

        bool join() {
            return !producer.valid() || producer.get();
        }

        static bool fence(ggml_backend_t backend, int tag, void * user) {
            auto & cache = *static_cast<llama_moe_cache *>(user);
            auto & p = *cache.pimpl->plan;
            const int mag = std::abs(tag);
            const size_t j = size_t(mag >> 2) - 1;
            const int kind = mag & 3;
            const int bank = int(j % size_t(p.n_banks));
            if (backend != cache.pimpl->devices[0].backend || j != p.released) {
                return false;
            }
            if (tag < 0 && kind == 2) {
                if (!p.selective || p.phase != 0) {
                    return false;
                }
                p.phase = 1;
                return cache.stage_layer(j);
            }
            if (tag > 0 && kind == 1) {
                const int64_t t_join = p.overlap ? ggml_time_us() : 0;
                if (p.phase != (p.selective ? 1 : 0) || !p.join() || !ggml_cuda_prefill_wait_up(p.cuda, bank)) {
                    return false;
                }
                p.phase = 2;
                if (p.overlap) {
                    // No producer runs here, so the scheduler thread owns the stats.
                    cache.pimpl->bulk.block_ms += (ggml_time_us() - t_join)/1000.0;
                    return j + 1 == p.routes.size() || cache.pimpl->stage_hot(j + 1);
                }
                if (j + 1 == p.routes.size()) {
                    return true;
                }
                if (p.selective) {
                    return !p.lookahead || cache.prestage_layer(j + 1);
                }
                return cache.stage_layer(j + 1);
            }
            if (tag > 0 && kind == 3) {
                if (p.phase != 2 || !ggml_cuda_prefill_wait(p.cuda, bank)) {
                    return false;
                }
                p.phase = 3;
                return true;
            }
            if (tag < 0 && kind == 3) {
                if (p.phase != 3 || !ggml_cuda_prefill_release(p.cuda, bank)) {
                    return false;
                }
                ++p.released;
                p.phase = 0;
                return true;
            }
            return false;
        }
    };
    ggml_cuda_prefill * cuda_prefill = nullptr;
    std::unique_ptr<prefill_plan> plan;
    ggml_cuda_spmoe_stage * cuda_spmoe = nullptr;

    // Strike #2 helpers, all run on the single producer chain (see stage_delta).
    int  prefill_resident(const prefill_plan::route & r, int e) const;
    bool pick_hot(int32_t il, size_t n_k, size_t n_tok, const prefill_plan::route & r, std::vector<uint8_t> & mask) const;
    void learn_hot(int32_t il, const std::vector<int32_t> & ids, size_t n_tok);
    bool stage_runs(size_t ordinal, const uint8_t * want, const uint8_t * skip, const uint8_t * used, bool delta);
    bool stage_hot(size_t ordinal);
    bool stage_delta(size_t ordinal);
#endif

    const chonk_tail::config tail = chonk_tail::from_env();
    const chonk::OstinatoConfig ostinato_cfg = chonk::OstinatoConfig::from_env();
    const chonk::HostTierConfig host_tier_cfg = chonk::HostTierConfig::from_env();
    const chonk::LoopCarryConfig loop_carry_cfg = chonk::LoopCarryConfig::from_env();
    const chonk::HoptBeladyConfig hopt_cfg = chonk::HoptBeladyConfig::from_env();
    const chonk::HybridMultConfig hybrid_mult_cfg = chonk::HybridMultConfig::from_env();
    bool hybrid_mult_active = false;
    const bool loop_vram_protect = enabled("CHONK_LOOP_VRAM_PROTECT");
    std::optional<chonk::ExpertSet> ostinato_trace_set;
    std::optional<chonk::ExpertSet> moe_core_set;
    bool report_tail = false;
    const bool json_stats    = enabled("LLAMA_MOE_CACHE_STATS");
    const bool chonk_profile = enabled("LLAMA_CHONK_PROFILE");
    const bool prefetch      = !tail.threshold && prefetch_enabled();
    int32_t evict_policy  = configured_evict_policy();
    int32_t mult_cap      = configured_mult_cap(evict_policy);
    bool    scan_batch_lru = enabled("CHONK_SCAN_BATCH_LRU");
    int32_t xlp_pairs     = configured_xlp_pairs();
    float   xlp_min_prec  = configured_xlp_min_prec();
    xlp_tracker xlp;
    const bool spmoe_enabled = !tail.threshold && enabled("LLAMA_CHONK_SPMOE_PREFETCH");
    chonk_spmoe_predictor  spmoe_pred;
    chonk_spmoe_staging_sm spmoe_sm;
    uint32_t spmoe_gen    = 1;
    int32_t  spmoe_group  = -1;
    int32_t  spmoe_device = -1;
    size_t tokens = 0;
    // Host-side per-layer profiler counters (populated only when chonk_profile is true):
    // [0] selected, [1] distinct, [2] hits, [3] gpu_misses, [4] cpu_misses, [5] evicted, [6] pref_issued, [7] pref_warm
    std::vector<std::array<int64_t, 8>> prof_host_layer;
    std::vector<uint64_t>               prof_host_layer_bytes;

    struct token_input : public llm_graph_input_i {
        explicit token_input(size_t & total) : total(total) {}
        void set_input(const llama_ubatch * ubatch) override { total += ubatch->n_tokens; }
        bool can_reuse(const llm_graph_params &) override { return true; }
        size_t & total;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
        size_t issued = 0;
        size_t warm   = 0;
        size_t early_bytes = 0;

        void add_device(const int64_t * counts, const int64_t * previous, size_t expert_bytes, size_t n_cpu) {
            const size_t copied = counts[1] - previous[1];
            const size_t early  = counts[3] - previous[3];
            hits        += counts[0] - previous[0];
            misses      += copied + n_cpu;
            cpu         += n_cpu;
            bytes       += copied*expert_bytes;
            issued      += early;
            warm        += counts[4] - previous[4];
            early_bytes += early*expert_bytes;
        }

        std::string json(const stats & large, size_t layers, size_t tokens, const prefill_stats & bulk, const xlp_tracker & xlp,
                size_t cb_early_invoked, size_t cb_between_passes_invoked,
                size_t cb_deferred_skipped_single_pass, size_t cb_post_moe_fallback,
                bool cold_on, int32_t cold_rows, int32_t cold_cap, int32_t cold_workers, size_t cold_calls, size_t cold_experts,
                const std::string & extra) const {
            const size_t hit = hits + large.hits;
            const size_t miss = misses + large.misses;
            const size_t host = cpu + large.cpu;
            const size_t h2d = bytes + large.bytes;
            const size_t n = hit + miss;
            std::ostringstream os;
            os.imbue(std::locale::classic());
            os.precision(15);
            os << "MOE_CACHE_STATS {\"layers\":" << layers << ",\"tokens\":" << tokens
               << ",\"lookups\":" << n << ",\"hits\":" << hit
               << ",\"gpu_misses\":" << miss - host << ",\"cpu_misses\":" << host
               << ",\"hit_rate_pct\":" << (n ? 100.0*hit/n : 0)
               << ",\"h2d_bytes\":" << h2d
               << ",\"h2d_mib_per_tok\":" << (tokens ? double(h2d)/1048576/tokens : 0)
               << ",\"prefetch_issued\":" << issued << ",\"prefetch_hits\":" << warm
               << ",\"prefetch_bytes\":" << early_bytes
               << ",\"cpu_cold_miss\":" << (cold_on ? 1 : 0)
               << ",\"cpu_cold_max_rows\":" << cold_rows
               << ",\"cpu_cold_max_per_layer\":" << cold_cap
               << ",\"cpu_cold_workers\":" << cold_workers
               << ",\"cpu_cold_calls\":" << cold_calls
               << ",\"cpu_cold_experts\":" << cold_experts
               << ",\"xlp_issued\":" << xlp.issued << ",\"xlp_useful\":" << xlp.useful
               << ",\"xlp_false\":" << xlp.false_pos << ",\"xlp_suppressed\":" << xlp.suppressed
               << ",\"xlp_bytes\":" << xlp.bytes
               << ",\"prefill_stream_batches\":" << bulk.batches
               << ",\"prefill_layers_staged\":" << bulk.staged
               << ",\"prefill_h2d_bytes\":" << bulk.h2d
               << ",\"prefill_d2d_bytes\":" << bulk.d2d
               << ",\"prefill_cached_pairs_reused\":" << bulk.reused
               << ",\"prefill_h2d_pairs\":" << bulk.misses
               << ",\"prefill_leased_mib\":" << double(bulk.leased)/1048576
               << ",\"prefill_fallback_count\":" << bulk.fallback
               << ",\"prefill_selective\":" << (bulk.selective ? 1 : 0)
               << ",\"prefill_lookahead\":" << (bulk.lookahead ? 1 : 0)
               << ",\"prefill_selected_pairs\":" << bulk.selected
               << ",\"prefill_skipped_pairs\":" << bulk.skipped
               << ",\"prefill_prestaged_pairs\":" << bulk.prestaged
               << ",\"prefill_prestage_hit_pairs\":" << bulk.prestage_hits
               << ",\"prefill_ids_sync_ms\":" << bulk.ids_ms
               << ",\"prefill_stage_ms\":" << bulk.stage_ms
               << ",\"prefill_drain_ms\":" << bulk.drain_ms
               << ",\"prefill_batched\":" << (bulk.batched ? 1 : 0)
               << ",\"prefill_chunk_reuse_pairs\":" << bulk.chunk_reuse_pairs
               << ",\"cb_early_invoked\":" << cb_early_invoked
               << ",\"cb_between_passes_invoked\":" << cb_between_passes_invoked
               << ",\"cb_deferred_skipped_single_pass\":" << cb_deferred_skipped_single_pass
               << ",\"cb_post_moe_fallback\":" << cb_post_moe_fallback;
            if (bulk.overlap) {
                os << ",\"prefill_overlap\":1"
                   << ",\"prefill_banks\":" << bulk.banks
                   << ",\"prefill_hot_pairs\":" << bulk.hot
                   << ",\"prefill_hot_hits\":" << bulk.hot_hits
                   << ",\"prefill_hot_wasted\":" << bulk.hot_wasted
                   << ",\"prefill_delta_pairs\":" << bulk.delta
                   << ",\"prefill_hot_fallback_layers\":" << bulk.hot_fallback
                   << ",\"prefill_ids_block_ms\":" << bulk.block_ms;
            }
            os << extra << "}";
            return os.str();
        }
    };

    static constexpr int64_t max_batch = 64;

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;
    static int64_t configured_max_in_graph() {
        static const int64_t limit = chonk_configured_graph_rows();
        return limit;
    }

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    mutable std::atomic<size_t> cb_early_invoked { 0 };
    mutable std::atomic<size_t> cb_between_passes_invoked { 0 };
    mutable std::atomic<size_t> cb_deferred_skipped_single_pass { 0 };
    mutable std::atomic<size_t> cb_post_moe_fallback { 0 };

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    // host experts -> cached experts, one binding for each device that caches them
    // the layers that share their experts (e.g. the loop passes of inkling2_loop) can be on different devices with a layer split
    std::unordered_map<const ggml_tensor *, std::vector<binding>> bindings;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    static int32_t env_int_clamped(const char * name, int32_t def, int32_t lo, int32_t hi) {
        const char * env = getenv(name);
        if (env == nullptr || *env == '\0') {
            return def;
        }
        char * end = nullptr;
        const long val = std::strtol(env, &end, 10);
        if (end != env && *end == '\0') {
            return std::clamp<int32_t>((int32_t) val, lo, hi);
        }
        return def;
    }

    static float env_float_pos(const char * name, float def) {
        const char * env = getenv(name);
        if (env == nullptr || *env == '\0') {
            return def;
        }
        char * end = nullptr;
        const float val = std::strtof(env, &end);
        if (end != env && *end == '\0' && std::isfinite(val) && val > 0.0f) {
            return val;
        }
        return def;
    }

    struct cold_config {
        bool    q81           = false;
        float   promote_crf   = 0.f;
        bool    enabled       = false;
        int32_t max_rows      = 1;
        int32_t max_per_layer = 4;
        float   max_crf       = 1.25f;
        int32_t threads       = 0;     // 0 = auto (physical cores - 2, capped at 16)
        bool    pin           = true;
        bool    doorbell      = true;  // false = fallback to cudaLaunchHostFunc
        bool    direct        = true;  // fused direct MXFP4 up + relu_sqr + down
        int32_t spin_us       = 2000;
        int32_t dual_frac_q      = 0;     // 0 = legacy take-all; 1..255 = CHONK_DUAL_PIPE_CPU_FRAC * 256
        int32_t dual_min_cpu     = 2;     // CHONK_DUAL_PIPE_MIN_CPU (minimum CPU misses when dual-pipe engages)
        int32_t dual_burst_min   = 0;     // CHONK_DUAL_PIPE_BURST_MIN (<= burst_min misses stay 100% CPU L3-warm)
        int32_t dual_wide_tokens = 0;     // CHONK_DUAL_PIPE_WIDE_TOKENS (n_tokens >= wide_tokens stay 100% CPU)
    } cold;
    // CHONK_HETERO_MOE=1: cold misses of fewer than m_star rows go to the CPU, up to a cap per layer that follows the times
    // of the doorbell requests. The others are copied to the cache.
    struct hetero_state {
        bool    on       = false;
        int32_t m_star   = 2;
        double  pcie_gbs = 25;
        std::unique_ptr<std::atomic<int32_t>[]> cap; // [n_layer] written by the cold coordinator, read by the graphs
        std::vector<chonk_hetero::cap_control> control; // [n_layer] coordinator only, as the next two
        uint32_t last_seq    = 0; // the last request with a result
        float    last_cpu_us = 0;
        std::atomic<size_t> n_single{0};
        size_t   n_multi     = 0;
        int32_t  n_graph     = 0;

        void init(size_t n_layer, int32_t cap0) {
            cap = std::make_unique<std::atomic<int32_t>[]>(n_layer);
            for (size_t il = 0; il < n_layer; ++il) {
                cap[il].store(cap0);
            }
            control.assign(n_layer, {});
        }
    } hetero;

    std::string hetero_json(size_t n_multi) const {
        if (!hetero.on) {
            return "";
        }
        double sum = 0;
        size_t n = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].ig >= 0) {
                sum += hetero.cap[il].load();
                n++;
            }
        }
        std::ostringstream os;
        os.imbue(std::locale::classic());
        os << ",\"hetero_cpu_singletons\":" << hetero.n_single.load() << ",\"hetero_gpu_multihit\":" << n_multi
           << ",\"hetero_cap_avg\":" << (n ? sum/n : 0);
        return os.str();
    }

    // on the coordinator, before a new request overwrites the job: the times of the last one
    void hetero_observe(const moe_cache_cold_ctrl & ctrl) {
        const uint32_t seq = std::exchange(hetero.last_seq, 0);
        if (seq == 0 || ctrl.time_seq != seq) {
            return;
        }
        const int32_t il = hp.job_il;
        const float lane = ctrl.lane_ns/1000.0f;
        const float wait = ctrl.wait_ns/1000.0f;
        // if the device waited, its clock has the full latency of the result
        const float cpu_us = std::max(hetero.last_cpu_us, wait > 2.0f ? lane + wait : 0.0f);
        size_t bytes = 0;
        for (const ggml_tensor * w : layers[il].experts) {
            bytes += w->nb[2];
        }
        const float fill_us = (float) llama_fiddler::cost{ 60, hetero.pcie_gbs, 120 }.gpu_us(bytes);
        int32_t cap = hetero.cap[il].load(std::memory_order_relaxed);
        const int32_t next = hetero.control[il].observe(cap, cold.max_per_layer, hp.job_n_tasks, cpu_us, lane, fill_us);
        if (next != cap) {
            hetero.cap[il].compare_exchange_strong(cap, next, std::memory_order_relaxed);
        }
    }

    // before a graph that looks up group g on the device: the new caps
    void hetero_push(group & g) {
        const bool probe = ++hetero.n_graph % chonk_hetero::PROBE_GRAPHS == 0;
        bool changed = false;
        for (int32_t il : g.layers) {
            if (probe) {
                int32_t zero = 0;
                hetero.cap[il].compare_exchange_strong(zero, std::min(1, cold.max_per_layer), std::memory_order_relaxed);
            }
            const int32_t cap = hetero.cap[il].load(std::memory_order_relaxed);
            changed |= g.dev.caps[il] != cap;
            g.dev.caps[il] = cap;
        }
        if (changed) {
            // in the order of the graphs, the counts after the caps stay
            ggml_backend_tensor_set_async(devices[g.id].backend, g.dev.carry, g.dev.caps.data(), 0, g.dev.caps.size()*sizeof(int32_t));
        }
    }

    int32_t fate_topk = 0; // CHONK_FATE_PREFETCH=1: experts predicted for the next routed layer

    bool iq_direct = false;
    float cold_relu_clamp = 0.0f;
    bool cold_auto = false;
    // Coordinator writes, teardown reads after joining all workers.
    std::vector<uint64_t> cold_direct_us;

    // Decide before reserving zero slots and before capturing any graphs.
    // Never alter an explicit cap, a fractional share, or a mixed layout.
    void tune_cold_rows(bool in_graph) {
        const char * manual = getenv("LLAMA_CHONK_CPU_COLD_MAX_ROWS");
        if (hetero.on || hybrid_mult_active || !cold.enabled || !cold.direct || !cold.doorbell || cpu_share != 0 || !in_graph ||
                (manual && *manual) || !enabled("LLAMA_CHONK_FIDDLER_AUTO_CROSSOVER") || groups.size() != 1) {
            return;
        }
        const auto & g = groups.front();
        const auto & w = g.ref;
        if (!g.host || w.size() != 2 || g.n_scalar ||
                std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & a) { return a[0] || a[1]; }) ||
                w[0]->type != GGML_TYPE_MXFP4 || w[1]->type != GGML_TYPE_MXFP4 ||
                !ggml_is_contiguous(w[0]) || !ggml_is_contiguous(w[1]) ||
                w[0]->ne[0] % 32 || w[0]->ne[1] % 32 ||
                w[0]->ne[0] != w[1]->ne[1] || w[0]->ne[1] != w[1]->ne[0]) {
            return;
        }
        auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto features = reg ? (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features") : nullptr;
        bool avx2 = false, vnni = false, avx512 = false;
        for (auto f = features ? features(reg) : nullptr; f && f->name; ++f) {
            avx2   |= strcmp(f->name, "AVX2") == 0;
            avx512 |= strcmp(f->name, "AVX512") == 0;
            vnni   |= strcmp(f->name, "AVX512_VNNI") == 0;
        }
        if (!avx2 && !(avx512 && vnni)) {
            return;
        }
        const size_t bytes = w[0]->nb[2] + w[1]->nb[2];
        const size_t workers = moe_cold_pick_physical_cpus(cold.threads ? cold.threads : 16).size();
        if (!workers) {
            return;
        }
        const float rate = (avx512 && vnni ? 120.f : 105.f) * (float) std::min<size_t>(workers, 16) / 16.f;
        llama_fiddler::cost c {
            env_float_pos("LLAMA_CHONK_FIDDLER_MEM_GBPS", 60.f),
            env_float_pos("LLAMA_CHONK_FIDDLER_PCIE_GBPS", 25.f),
            env_float_pos("LLAMA_CHONK_FIDDLER_ROW_GBPS", rate),
        };
        c.l3_fraction = env_int_clamped("LLAMA_CHONK_FIDDLER_L3_PCT", 0, 0, 100) / 100.0;
        c.exposure = env_int_clamped("LLAMA_CHONK_FIDDLER_EXPOSED_PCT", 90, 0, 100) / 100.0;
        cold_auto = true;
        cold.max_rows = c.choose(bytes, (int) configured_max_in_graph());
        cold.enabled = cold.max_rows > 0; // zero means PCIe only, never encode an invalid cap
        LLAMA_LOG_INFO("%s: Fiddler auto rows=%d workers=%zu bytes=%zu mem=%.2f pcie=%.2f row=%.2f GB/s cpu1=%.2f exposed_gpu=%.2f us\n",
                __func__, cold.max_rows, workers, bytes, c.mem_gbs, c.pcie_gbs, c.row_gbs, c.cpu_us(bytes, 1), c.exposure*c.gpu_us(bytes));
    }

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // the CPU share of the lookups within the graph: the device copies the misses that it leaves to the host, the selected experts and
    // the input of the layer to host memory and calls serve() (see ggml_internal_host_call), which computes these misses from the host experts
    // while the device computes the other experts. The device adds the result after both (see ggml_internal_host_add)
    struct host_part {
        // the CPU part of a layer for a number of tokens: the expert chain of the split path, from and to the host memory
        struct part {
            impl * cache = nullptr;
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf; // memory of its nodes, if they do not fit in the scratch memory
            ggml_cgraph * graph = nullptr;
            int64_t n_ids    = 0;
            int64_t n_result = 0;
        };

        bool    ok = false;
        int32_t id = -1; // device

        ggml_backend_buffer_ptr buf;     // host memory of the device: the count, the arguments of the call, the result
        ggml_backend_buffer_ptr buf_cpu; // the same memory, for the tensors of the parts
        uint8_t * base       = nullptr;  // nullptr if the graphs are only measured
        size_t    size       = 0;
        size_t    off_result = 0;

        // Fiddler zero-callback doorbell direct MXFP4 worker pool state (W2 #3)
        bool                    cold_ok      = false;
        int32_t                 cold_max_tok = 0;
        size_t                  cold_off_hids = 0;
        size_t                  cold_off_sel  = 0;
        size_t                  cold_off_inp  = 0;
        int64_t                 cold_n_in     = 0;
        int64_t                 cold_n_out    = 0;
        int64_t                 cold_n_ff     = 0;
        ggml_backend_buffer_ptr dev_seq_buf;
        uint32_t *              dev_seq_ptr   = nullptr;
        const ggml_type_traits_cpu * traits_weight = nullptr;
        const ggml_type_traits_cpu * traits_q8 = nullptr;
        int32_t                 q8_width      = 32;
        size_t                  q8_blk_bytes  = 0;
        size_t                  q_x_stride    = 0;
        size_t                  h_q8_stride   = 0;
        std::vector<std::thread> cold_threads;
        std::atomic<bool>       cold_stop{false};
        std::atomic<uint32_t>   job_epoch{0};
        std::atomic<uint32_t>   phase_down{0};
        std::atomic<uint32_t>   up_next{0};
        std::atomic<uint32_t>   dn_next{0};
        std::atomic<uint32_t>   up_done{0};
        std::atomic<uint32_t>   dn_done{0};
        struct cold_occ {
            int32_t tok;
            int32_t slot_k;
        };
        struct cold_task {
            int32_t expert;
            int32_t occ_begin;
            int32_t occ_count;
            const uint8_t * view = nullptr; // neuron-major ffn_down of a single-row miss
        };
        int32_t                 job_il       = 0;
        int32_t                 job_n_used   = 0;
        int32_t                 job_n_tokens = 0;
        int32_t                 job_n_tasks  = 0;
        uint32_t                job_up_chunks = 0;
        uint32_t                job_dn_chunks = 0;
        uint32_t                job_n_up_blk  = 0;
        int32_t                 job_up_step   = 32;
        uint32_t                job_n_dn_rows = 0;
        std::vector<cold_task>  job_tasks;
        std::vector<cold_occ>   job_occs;
        std::vector<int32_t>    job_exp_map;
        std::vector<uint8_t>    job_tok_seen;
        std::vector<int32_t>    job_tok_list;
        std::vector<uint8_t>    job_qx;     // [max_tok * q_x_stride]
        std::vector<uint8_t>    job_hq8;    // [max_ids * h_q8_stride]
        std::vector<float>      job_hfp32;  // [max_ids * cold_n_ff] when CHONK_A03_AVX512_COLD=1
        bool                    cold_a03_avx512 = false;
        std::unique_ptr<chonk_relu2_views> relu2_views; // CHONK_CPU_SPARSE_DOWN=1
        std::atomic<size_t>     relu2_sparse{0}; // experts computed from their view
        std::atomic<size_t>     relu2_dense{0};  // experts with a view, but too few zeros
        std::atomic<size_t>     cold_calls{0};
        std::atomic<size_t>     cold_experts{0};

        // serve() runs on the thread that computes the graph or waits for it, with a CPU backend of its own
        // (if that thread does not come in time, on a thread of the device backend)
        ggml_backend_ptr  backend;
        ggml_threadpool_t threadpool   = nullptr;
        int32_t           n_threads    = 0; // of the CPU backend
        int32_t           n_threads_tp = 0; // of the threadpool
        std::atomic<int32_t> n_threads_next{1}; // of the context, for the next graph
        decltype(ggml_threadpool_new)             * threadpool_new  = nullptr;
        decltype(ggml_threadpool_free)            * threadpool_free = nullptr;
        decltype(ggml_backend_cpu_set_threadpool) * set_threadpool  = nullptr;
        ggml_backend_set_n_threads_t                set_n_threads   = nullptr;

        std::vector<std::unique_ptr<part>>   parts;   // [n_layer*max_in_graph]
        std::vector<ggml_backend_buffer_ptr> scratch; // [max_in_graph] memory of the nodes of the parts, one part is computed at a time

        std::atomic<size_t> n_cpu{0}; // misses computed since the last download
        std::atomic<bool>   failed{false};
    } hp;

    // Hobbit asymmetric hot-MXFP4 / cold-compact dual-tier host storage (Wave-2 #4)
    struct hobbit_entry {
        uint8_t     * cold_host = nullptr; // mapped pinned host pointer to compact blocks
        int32_t       fmt       = HOBBIT_FMT_NONE;
        int32_t       n_blocks  = 0;       // block_mxfp4 blocks per expert matrix
        ggml_tensor * cold_idx  = nullptr; // optional I32 [n_expert] on device (-1 = hot lossless MXFP4)
    };
    struct hobbit_state {
        int32_t fmt = HOBBIT_FMT_NONE;
        std::vector<ggml_backend_buffer_ptr> host_bufs; // pinned zero-copy UVA host buffers (one per device)
        std::vector<size_t>                  host_sizes;
        std::vector<ggml_context_ptr>        dev_ctxs;  // device contexts for cold_idx tensors
        std::vector<ggml_backend_buffer_ptr> dev_bufs;
        std::unordered_map<const ggml_tensor *, hobbit_entry> entries;
    } hobbit;

    std::unique_ptr<moe_cache_reader> reader;
    chonk::CarryCharge carry_charge;
    std::unique_ptr<chonk::HostTier> host_tier;
    chonk::AeonsBudget host_limit;
    size_t carry_reserve = 0;
    bool host_tier_skip_static_pin = false;
    size_t registered_at_sample = 0;
    size_t deferred_register_bytes = 0;
    size_t carry_at_sample = 0;

    chonk::AeonsBudget host_snapshot() const {
        auto b = host_limit;
        b.host_copy_bytes = chonk::host_copy_bytes();
        b.expert_store_pin_bytes = chonk::host_copy_reg_bytes();
        b.loop_carry_bytes = chonk::CarryCharge::total.load();
        const size_t new_regs = chonk::AeonsBudget::subtract(b.expert_store_pin_bytes, registered_at_sample);
        const size_t new_carry = chonk::AeonsBudget::subtract(b.loop_carry_bytes, carry_at_sample);
        const size_t live = chonk::AeonsBudget::subtract(llama_moe_cache_mem_available(), deferred_register_bytes);
        b.host_ram_free_bytes = std::min(live, chonk::AeonsBudget::subtract(b.host_ram_free_bytes, new_regs + new_carry));
        return b;
    }

    chonk::AeonsAccounting accounting;
    std::vector<chonk::FillSource> fill_sources;
    int32_t  copy_pil           = -1;
    int32_t  copy_cycle         = 0;
    uint64_t copy_epoch         = 0;
    ggml_backend_t last_copy_backend = nullptr;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;
    std::vector<uint8_t> staging; // see read_upload

    // the bytes of the experts, for the copies made by the host
    struct store_io final : public chonk::ExpertIo {
        explicit store_io(impl & c) : c(c) {}

        std::vector<chonk::ExpertSource> sources(int32_t row) const override {
            const layer & l = c.layers[row];
            const group & g = c.groups[l.ig];
            std::vector<chonk::ExpertSource> res(l.experts.size());
            for (size_t ip = 0; ip < res.size(); ++ip) {
                res[ip].weight = l.experts[ip];
                res[ip].bank   = ip < g.banks.size() ? g.banks[ip] : nullptr; // a borrowed group has banks during a graph only
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT && ip < g.scale_banks.size(); ++k) {
                    if (g.scale_banks[ip][k] != nullptr) {
                        res[ip].scales[k] = { l.scales[ip][k].data(), g.scale_banks[ip][k], g.scale_rows[ip][k] };
                    }
                }
            }
            return res;
        }
        bool pinned(const ggml_tensor * w) const override {
            if (c.pins.has(w)) {
                return true;
            }
            if (w != nullptr && w->buffer != nullptr) {
                ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(w->buffer);
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
                if (dev != nullptr && buft == ggml_backend_dev_host_buffer_type(dev)) {
                    return true;
                }
            }
            return false;
        }

        void copy(ggml_backend_t backend, const ggml_tensor * w, size_t w_offs, ggml_tensor * bank, size_t offs, size_t size, bool bulk) override {
            if (!ggml_backend_buffer_is_host(w->buffer)) {
                c.read_upload(w, w_offs, bank, offs, size);
            } else if (c.reads_direct(w, bulk)) {
                auto * sources = !bulk && !c.fill_sources.empty() ? c.fill_sources.data() + w_offs / w->nb[2] : nullptr;
                if (!bulk && c.host_tier && c.host_tier->admits_row(c.copy_pil) &&
                        w->nb[2] > 0 && w_offs % w->nb[2] == 0 && size % w->nb[2] == 0) {
                    const size_t  stride = w->nb[2];
                    const int32_t e0     = int32_t(w_offs / stride);
                    const size_t  n_exp  = size / stride;
                    for (size_t k = 0; k < n_exp; ++k) {
                        const int32_t e = e0 + int32_t(k);
                        if (const uint8_t * ptr = c.host_tier->lookup(w, e, c.copy_cycle)) {
                            if (sources) {
                                sources[k] = chonk::FillSource::Carry;
                                c.accounting.carry_saved_bytes += stride;
                            }
                            ggml_backend_tensor_set_async(backend, bank, ptr, offs + k * stride, stride);
                        } else {
                            c.uploads.push_back({ bank, offs + k * stride, (const uint8_t *) w->data + w_offs + k * stride, stride, w, e, sources ? sources + k : nullptr, stride });
                        }
                    }
                } else {
                    c.uploads.push_back({ bank, offs, (const uint8_t *) w->data + w_offs, size, nullptr, -1, sources, w->nb[2] });
                }
            } else {
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + w_offs, offs, size);
            }
        }
        void submit(ggml_backend_t backend) override {
            if (!c.uploads.empty()) {
                c.reader->upload(backend, c.uploads, c.host_tier.get()); // a failed read is repeated through the file mapping
                c.uploads.clear();
            }
        }
        void will_need(std::vector<Range> ranges) override {
            llama_memory_ranges res;
            for (const auto & [data, size] : ranges) {
                res.push_back({ (const uint8_t *) data, size });
            }
            llama_prefetch(std::move(res));
        }
        bool pin_candidate(const ggml_tensor * w) override { return pinning != nullptr && pinning->candidate(w); }
        bool pin(void * ptr, size_t size)         override { return pinning != nullptr && pinning->pin(ptr, size); }

        impl & c;
        moe_cache_pins::session * pinning = nullptr;
    };
    store_io io{*this};
    chonk::ExpertStore store{io};

    std::optional<chonk::ExpertSet> expert_set;

    // the order in which a graph visits the layers. has_moe: the layer is cached, phys_layer: its weight row
    chonk::VisitSchedule schedule;
    int32_t visit = -1; // the last one looked up on the host

    // the row of the weights of layer il in the state of the cache: il, unless an earlier layer has the same weights
    int32_t row_of(int32_t il) const {
        return layers[il].phys_il >= 0 ? layers[il].phys_il : il;
    }

    // the looped layers use the slots of the layer that owns their weights
    // then visit the layers in the order of their numbers, until the model sets its own schedule
    void share_rows() {
        chonk::VisitSchedule s;
        for (int32_t il = 0; il < (int32_t) layers.size(); ++il) {
            const int32_t row = row_of(il);
            if (row != il && layers[row].ig >= 0) {
                layers[il].ig            = layers[row].ig;
                layers[il].slot_map      = layers[row].slot_map;
                layers[il].slot_map_cpu  = layers[row].slot_map_cpu;
                layers[il].cpu_map       = layers[row].cpu_map;
            }
            s.steps.push_back({ row, il, 0, -1, layers[il].ig >= 0 });
            s.n_phys += row == il;
        }
        schedule = std::move(s);
    }

    // false and no change if s leaves out a cached layer of the main graph, or visits a KV slot twice
    bool set_schedule(chonk::VisitSchedule s) {
        std::vector<bool> seen(layers.size());
        for (auto & step : s.steps) {
            if (step.kv_slot < 0 || (size_t) step.kv_slot >= seen.size() || seen[step.kv_slot]) {
                return false;
            }
            seen[step.kv_slot] = true;
            step.has_moe       = layers[step.kv_slot].ig >= 0;
            step.phys_layer    = step.has_moe ? row_of(step.kv_slot) : step.phys_layer;
        }
        for (int32_t il = 0; il < n_layer_main; ++il) {
            if (layers[il].ig >= 0 && !seen[il]) {
                return false;
            }
        }
        schedule = std::move(s);
        visit    = -1;
        xlp.reset_pending();
        spmoe_pred.last_il = -1;
        begin_route_trace();
        init_host_tier();
        return true;
    }

    void init_host_tier() {
        std::lock_guard<std::mutex> lock(moe_cache_pins::table().mutex);
        auto clear_host_tier = [&]() {
            host_tier.reset();
            carry_charge.reset(0);
        };
        for (auto & g : groups) {
            g.lru.clear_all_cycle_pins();
            g.lru.loop_slot_weight = host_tier_cfg.loop_slot_weight;
            if (g.lru.is_looped_layer.size() != layers.size()) {
                g.lru.is_looped_layer.assign(layers.size(), 0);
            }
            for (size_t pil = 0; pil < layers.size(); ++pil) {
                g.lru.is_looped_layer[pil] = (schedule.is_looped() && schedule.visit_weight(int32_t(pil)) >= 2) ? 1 : 0;
            }
            if (loop_vram_protect && schedule.is_looped()) {
                if (ostinato_cfg.enabled) {
                    const auto budget = chonk::OstinatoPlanner::compute_budget(ostinato_cfg, g.n_slots,
                        g.lru.n_expert, n_expert_used, g.dev.ok ? g.dev.max_in_graph : 1);
                    g.lru.dyn_floor = budget.dyn_floor;
                } else {
                    // Host-path looped decode lifts dyn_floor per batch at plan() time;
                    // keep only one decode step's active experts reserved statically per group.
                    g.lru.dyn_floor = std::min<int32_t>(g.n_slots, std::min<int32_t>(n_expert_used, g.lru.n_expert));
                }
            } else if (!ostinato_cfg.enabled) {
                g.lru.dyn_floor = 0;
            }
        }
        if (loop_vram_protect) {
            if (schedule.is_looped()) {
                LLAMA_LOG_INFO("[chonk] loop_vram_protect: active for looped rows [%d, %d) x%d (0 bytes RAM)\n",
                    schedule.loop_start, schedule.loop_end, schedule.loop_cycles);
            } else {
                LLAMA_LOG_INFO("[chonk] loop_vram_protect: inactive (schedule is not looped)\n");
            }
        }

        const bool use_host_tier  = host_tier_cfg.budget_mib != 0;
        const bool use_loop_carry = !use_host_tier && loop_carry_cfg.budget_mib != 0;
        if (!use_host_tier && !use_loop_carry) {
            clear_host_tier();
            return;
        }
        if (use_loop_carry && !schedule.is_looped()) {
            clear_host_tier();
            LLAMA_LOG_INFO("[chonk] loop_carry: inactive (schedule is not looped)\n");
            return;
        }
        if (!reader || !reader->ok) {
            clear_host_tier();
            LLAMA_LOG_INFO("[chonk] %s: inactive (direct I/O reader is not active)\n",
                use_host_tier ? "host_tier" : "loop_carry");
            return;
        }

        std::vector<chonk::HostTier::RowDesc> unpinned_rows;
        std::vector<chonk::LoopCarry::RowDesc> lc_rows;
        const int32_t max_phys = std::min<int32_t>(schedule.n_phys, (int32_t) layers.size());
        for (int32_t pil = 0; pil < max_phys; ++pil) {
            if (layers[pil].ig < 0) {
                continue;
            }
            if (use_loop_carry && schedule.visit_weight(pil) < 2) {
                continue;
            }
            chonk::HostTier::RowDesc rd;
            rd.phys_layer = pil;
            for (const ggml_tensor * w : layers[pil].experts) {
                if (ggml_backend_buffer_is_host(w->buffer) && !pins.has(w)) {
                    rd.unpinned_expert_bytes += w->nb[2];
                    rd.max_tensor_stride      = std::max(rd.max_tensor_stride, w->nb[2]);
                    rd.n_unpinned_tensors++;
                    rd.tensor_strides.push_back(w->nb[2]);
                    rd.tensors.push_back(w);
                    rd.weights.push_back(w);
                }
            }
            if (rd.n_unpinned_tensors > 0) {
                unpinned_rows.push_back(rd);
                if (use_loop_carry) {
                    lc_rows.push_back({ rd.phys_layer, rd.unpinned_expert_bytes, rd.max_tensor_stride, rd.n_unpinned_tensors });
                }
            }
        }
        if (unpinned_rows.empty()) {
            clear_host_tier();
            LLAMA_LOG_INFO("[chonk] %s: inactive (no unpinned direct-IO rows)\n",
                use_host_tier ? "host_tier" : "loop_carry");
            return;
        }

        chonk::HostTier::Options opts;
        opts.policy            = use_host_tier ? host_tier_cfg.policy : chonk::HostTierPolicy::Lru;
        opts.force_looped_only = use_loop_carry;
        opts.loop_slot_weight  = use_host_tier ? host_tier_cfg.loop_slot_weight : 1.0f;
        opts.os_margin_bytes   = std::max<size_t>(chonk::AeonsBudget::GiB * 4, host_limit.host_margin_bytes);
        const size_t def_reg   = deferred_register_bytes;
        opts.free_ram_fn       = [def_reg]() -> size_t {
            return chonk::AeonsBudget::subtract(llama_moe_cache_mem_available(), def_reg);
        };

        // Fast path: if HostTier is already active and (n_phys, size_classes, admitted rows, admission mode)
        // are unchanged, update visit_weight / loop_slot_weight metadata in-place instead of freeing and
        // re-allocating tens of GiB of pinned host RAM on startup set_schedule().
        if (host_tier && host_tier->active() &&
                host_tier->try_update_schedule(schedule, unpinned_rows, n_expert_used, host_tier->stats().budget_bytes, opts)) {
            if (hopt_cfg.enabled) {
                for (int32_t pil = 0; pil < max_phys; ++pil) {
                    const int32_t ig = layers[pil].ig;
                    if (ig >= 0 && groups[ig].hopt_hints.active) {
                        host_tier->set_hopt_hints(pil, &groups[ig].hopt_hints);
                    }
                }
            }
            const auto st = host_tier->stats();
            LLAMA_LOG_INFO("[chonk] %s: updated schedule in-place (zero realloc), policy=%s, loop_weight=%.2f, %.1f MiB, %zu slots across %zu classes, %zu/%zu rows admitted (%s)\n",
                use_host_tier ? "host_tier" : "loop_carry",
                chonk::host_tier_policy_name(st.policy),
                st.loop_slot_weight,
                st.used_bytes / 1048576.0,
                st.n_slots, st.n_classes,
                st.n_rows_admit, unpinned_rows.size(),
                st.looped_only ? "looped-only" : "all-layers");
            return;
        }

        clear_host_tier();

        const auto b = host_snapshot();
        size_t want = 0;
        if (use_host_tier) {
            want = carry_reserve;
        } else {
            want = loop_carry_cfg.budget_mib > 0 ? carry_reserve :
                chonk::LoopCarry::compute_auto_budget(lc_rows, n_expert_used, host_limit.host_ram_free_bytes);
        }
        const size_t budget_bytes = b.loop_carry_request(std::min(want, carry_reserve));
        if (!budget_bytes) {
            LLAMA_LOG_INFO("[chonk] %s: inactive (no headroom above host reserve)\n",
                use_host_tier ? "host_tier" : "loop_carry");
            return;
        }

        const bool prefer_pinned = use_host_tier ? host_tier_cfg.pinned : loop_carry_cfg.pinned;
        ggml_backend_buffer_type_t pinned_buft = nullptr;
        if (prefer_pinned) {
            for (const device & d : devices) {
                if (d.host_bytes > 0) {
                    pinned_buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend));
                    if (pinned_buft != nullptr) {
                        break;
                    }
                }
            }
        }

        auto ht = std::make_unique<chonk::HostTier>(schedule, unpinned_rows, n_expert_used, budget_bytes, pinned_buft, opts);
        if (ht->active()) {
            const auto st = ht->stats();
            LLAMA_LOG_INFO("[chonk] %s: active, policy=%s, loop_weight=%.2f, %.1f MiB (pinned=%.1f MiB/%zu chunks, pageable=%.1f MiB/%zu chunks), %zu slots across %zu classes (max stride %.2f MiB), %zu/%zu rows admitted (%s)\n",
                use_host_tier ? "host_tier" : "loop_carry",
                chonk::host_tier_policy_name(st.policy),
                st.loop_slot_weight,
                st.used_bytes / 1048576.0,
                st.pinned_bytes / 1048576.0, st.n_pinned_chunks,
                st.pageable_bytes / 1048576.0, st.n_pageable_chunks,
                st.n_slots, st.n_classes, st.max_slot_stride / 1048576.0,
                st.n_rows_admit, unpinned_rows.size(),
                st.looped_only ? "looped-only" : "all-layers");
            carry_charge.reset(st.used_bytes);
            if (hopt_cfg.enabled) {
                for (int32_t pil = 0; pil < max_phys; ++pil) {
                    const int32_t ig = layers[pil].ig;
                    if (ig >= 0 && groups[ig].hopt_hints.active) {
                        ht->set_hopt_hints(pil, &groups[ig].hopt_hints);
                    }
                }
            }
            host_tier = std::move(ht);
            if (use_host_tier && moe_core_set) {
                std::vector<chonk::ExpertSet::Row> core_rows;
                for (const auto & rd : unpinned_rows) {
                    if (host_tier->admits_row(rd.phys_layer) && !layers[rd.phys_layer].experts.empty()) {
                        core_rows.push_back({ rd.phys_layer, ggml_get_name(layers[rd.phys_layer].experts[0]), std::max<int32_t>(1, schedule.visit_weight(rd.phys_layer)) });
                    }
                }
                const auto warm_keys = moe_core_set->warm_order(std::move(core_rows), host_tier->stats().n_slots);
                std::vector<chonk::HostTier::SeedItem> seed_items;
                seed_items.reserve(warm_keys.size() * 2);
                for (const auto & ek : warm_keys) {
                    if (ek.row < 0 || size_t(ek.row) >= layers.size()) {
                        continue;
                    }
                    for (const ggml_tensor * w : layers[ek.row].experts) {
                        if (w != nullptr && w->data != nullptr && ggml_backend_buffer_is_host(w->buffer) && !pins.has(w) &&
                                ek.expert >= 0 && ek.expert < w->ne[2] && w->nb[2] > 0) {
                            seed_items.push_back({ w, ek.row, ek.expert, w->nb[2] });
                        }
                    }
                }
                const size_t n_seeded = host_tier->warm_seed(seed_items,
                    [](const chonk::HostTier::SeedItem & item, uint8_t * dst, size_t sz) -> bool {
                        std::memcpy(dst, (const uint8_t *) item.weight->data + size_t(item.expert) * item.weight->nb[2], sz);
                        return true;
                    });
                LLAMA_LOG_INFO("[chonk] host_tier: MoE-CORE warm-seeded %zu expert slices from %s\n",
                    n_seeded, host_tier_cfg.core_set_path.c_str());
            }
        } else {
            LLAMA_LOG_WARN("[chonk] %s: inactive (budget %.1f MiB too small for any unpinned row)\n",
                use_host_tier ? "host_tier" : "loop_carry", budget_bytes / 1048576.0);
        }
    }

    // The slot map of a looped layer is the one of its row, so the host finds the visit from the last one.
    // Without loops this is the row itself.
    int32_t next_visit(int32_t row) const {
        const int32_t n    = (int32_t) schedule.size();
        const int32_t last = visit < n ? visit : n - 1; // after a layer outside the main graph, a new pass starts
        for (int32_t i = 1; i <= n; ++i) {
            const int32_t v = (last + i) % n;
            if (schedule[v].has_moe && schedule[v].phys_layer == row) {
                return v;
            }
        }
        return row; // a layer outside the main graph
    }

    // the row looked up right after visit v, -1 if none or if layers without cached experts are in between
    int32_t row_after(int32_t v) const {
        return schedule.next_moe(v) == v + 1 ? schedule[v + 1].phys_layer : -1;
    }

    // the layers that the prefill streams, in the order of the graph
    std::vector<int32_t> prefill_layers() const {
        std::vector<int32_t> res;
        for (int32_t v = schedule.next_moe(-1); v >= 0; v = schedule.next_moe(v)) {
            if (schedule[v].kv_slot < n_layer_main) {
                res.push_back(schedule[v].kv_slot);
            }
        }
        return res;
    }

    bool prefill_can_stream(int32_t il) const {
        const layer & l = layers[row_of(il)];
        return groups[l.ig].host && l.experts.size() == 2 &&
            l.experts[0]->type == GGML_TYPE_MXFP4 && l.experts[1]->type == GGML_TYPE_MXFP4 &&
            l.experts[0]->ne[2] == l.experts[1]->ne[2] &&
            ggml_is_contiguous(l.experts[0]) && ggml_is_contiguous(l.experts[1]);
    }

    const chonk::ExpertSet * ostinato_active_set() const {
        if (!ostinato_cfg.enabled) {
            return nullptr;
        }
        if (ostinato_trace_set) {
            return &*ostinato_trace_set;
        }
        return expert_set ? &*expert_set : nullptr;
    }

    bool ostinato_group_eligible(int32_t ig) const {
        const group & g = groups[ig];
        return ostinato_cfg.enabled && g.n_slots > 0 && !is_borrowed(ig) &&
            cpu_share == 0.0f && (!cold.enabled || (cold.q81 && ostinato_cfg.allow_with_q81)) &&
            !hetero.on && chonk::allow_ostinato(chonk::route_mutator(
                g.route_state != nullptr,
                g.psr_enabled || g.psr_state != nullptr || chonk::PsrConfig::from_env().enabled,
                g.coprune_enabled || g.coprune_state != nullptr || chonk::CoPruneConfig::from_env().enabled));
    }

    // LLAMA_CHONK_EXPERT_SET, else <model>.expert_set.gguf, else the keys of the model
    void load_expert_set(const llama_model & model, const std::string & path) {
        const char * env    = std::getenv("LLAMA_CHONK_EXPERT_SET");
        std::string sidecar = env != nullptr ? env : "";
        if (sidecar.empty() && !path.empty() && std::ifstream(path + ".expert_set.gguf").good()) {
            sidecar = path + ".expert_set.gguf";
        }
        gguf_context_ptr ctx; // the model does not keep the arrays
        if (sidecar.empty() && !path.empty() && model.gguf_kv.count("chonk.expert_set.version") > 0) {
            ctx.reset(gguf_init_from_file(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ nullptr }));
        }
        expert_set = chonk::ExpertSet::load(ctx.get(), sidecar);
        if (ostinato_cfg.enabled && !ostinato_cfg.trace_path.empty()) {
            ostinato_trace_set = chonk::ExpertSet::load(nullptr, ostinato_cfg.trace_path);
        }
        if (!host_tier_cfg.core_set_path.empty()) {
            const int32_t n_exp_hint = !groups.empty() ? groups.front().lru.n_expert : int32_t(model.hparams.n_expert);
            moe_core_set = chonk::ExpertSet::load_core_set(host_tier_cfg.core_set_path, n_exp_hint);
            if (moe_core_set) {
                LLAMA_LOG_INFO("[chonk] moe_core_set: loaded %zu rows (n_expert=%d) from %s\n",
                    moe_core_set->order.size(), moe_core_set->n_expert, host_tier_cfg.core_set_path.c_str());
                if (!expert_set) {
                    expert_set = moe_core_set;
                }
            } else {
                LLAMA_LOG_WARN("[chonk] moe_core_set: failed to load %s\n", host_tier_cfg.core_set_path.c_str());
            }
        }
    }

    // Before the first lookup of group ig: copy the first experts of the expert set to its empty slots.
    // The results stay the same, so not if the slots in use decide what the CPU computes or which experts are selected.
    void warm_up(int32_t ig) {
        group & g = groups[ig];
        if (g.warmed || g.dev.dev_newer) {
            return;
        }
        if (ostinato_cfg.enabled) {
            g.warmed = true;
            if (!ostinato_group_eligible(ig) || g.lru.n_filled > 0) {
                return;
            }
            const int64_t max_ig_tok = g.dev.ok ? g.dev.max_in_graph : (int64_t) configured_max_in_graph();
            const auto budget = chonk::OstinatoPlanner::compute_budget(
                ostinato_cfg, g.n_slots, g.lru.n_expert, n_expert_used, max_ig_tok);
            g.lru.dyn_floor = budget.dyn_floor;
            g.lru.pin_budget = budget.pin_budget;

            const chonk::ExpertSet * aset = ostinato_active_set();
            if (aset != nullptr && aset->n_expert == g.lru.n_expert && budget.pin_budget > 0) {
                std::vector<chonk::ExpertSet::Row> rows;
                rows.reserve(g.layers.size());
                for (int32_t il : g.layers) {
                    rows.push_back({ il, ggml_get_name(layers[il].experts[0]), std::max<int32_t>(1, schedule.visit_weight(il)) });
                }
                const auto plan = chonk::OstinatoPlanner::plan_static(
                    ostinato_cfg, *aset, rows, g.n_slots, g.lru.n_expert, n_expert_used, max_ig_tok);
                g.ostinato_prior_crf.assign((size_t) layers.size() * (size_t) g.lru.n_expert, 0.0f);
                ggml_backend_t backend = devices[g.id].backend;
                for (const auto & e : plan.pinned) {
                    if (!g.lru.can_ostinato_pin()) {
                        break;
                    }
                    const int32_t s = g.lru.warm_pin(e.row, e.expert, e.prior_crf);
                    if (s >= 0) {
                        g.ostinato_prior_crf[(size_t) g.lru.make_key(e.row, e.expert)] = e.prior_crf;
                        store.acquire({ e.row, e.expert }, { backend, s }, /*bulk=*/ true);
                    }
                }
                store.flush(backend);
                g.dev.host_newer = true;
                prefill_chunks.invalidate_banks();
                int32_t min_pl = g.n_slots, max_pl = 0;
                for (int32_t c : plan.per_layer_count) {
                    min_pl = std::min(min_pl, c);
                    max_pl = std::max(max_pl, c);
                }
                LLAMA_LOG_INFO("%s: ostinato pinned %d/%d slots (budget=%d dyn_floor=%d layers=%zu per_layer=%d..%d has_mass=%d rebalance_tok=%d)\n",
                    __func__, g.lru.n_pinned, g.n_slots, budget.pin_budget, budget.dyn_floor,
                    g.layers.size(), plan.per_layer_count.empty() ? 0 : min_pl, max_pl,
                    int(aset->has_mass()), ostinato_cfg.rebalance_tokens);
            } else {
                LLAMA_LOG_INFO("%s: ostinato traceless mode active (slots=%d budget=%d dyn_floor=%d rebalance_tok=%d)\n",
                    __func__, g.n_slots, budget.pin_budget, budget.dyn_floor, ostinato_cfg.rebalance_tokens);
            }
            return;
        }
        if (!expert_set) {
            return;
        }
        g.warmed = true;
        if (is_borrowed(ig) || g.lru.n_filled > 0) {
            return;
        }
        if (cpu_share > 0 || cold.enabled || hetero.on || g.route_state != nullptr || expert_set->n_expert != g.lru.n_expert) {
            LLAMA_LOG_WARN("%s: the expert set is not used: it is for %d experts per layer, and needs all misses on the device without --moe-cache-bias\n",
                __func__, expert_set->n_expert);
            return;
        }
        std::vector<chonk::ExpertSet::Row> rows;
        for (int32_t il : g.layers) {
            rows.push_back({ il, ggml_get_name(layers[il].experts[0]), schedule.visit_weight(il) });
        }
        const auto keys = expert_set->warm_order(std::move(rows), g.n_slots);
        ggml_backend_t backend = devices[g.id].backend;
        // the last one is replaced last
        for (auto it = keys.rbegin(); it != keys.rend(); ++it) {
            const int32_t s = g.lru.warm(it->row, it->expert);
            GGML_ASSERT(s >= 0);
            store.acquire(*it, { backend, s }, /*bulk=*/ true);
        }
        store.flush(backend);
        g.dev.host_newer = true;
        prefill_chunks.invalidate_banks();
        LLAMA_LOG_INFO("%s: copied %zu experts of the expert set to %d slots\n", __func__, keys.size(), g.n_slots);
    }

    bool startup_seeded = false;

    static bool read_exp_probs_b(const ggml_tensor * t, int32_t n_expert, std::vector<float> & out) {
        out.clear();
        if (t == nullptr || t->buffer == nullptr || n_expert <= 0 || ggml_nelements(t) < n_expert) {
            return false;
        }
        if (t->type == GGML_TYPE_F32) {
            out.resize((size_t) n_expert);
            ggml_backend_tensor_get(t, out.data(), 0, (size_t) n_expert * sizeof(float));
            return true;
        }
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> raw((size_t) n_expert);
            ggml_backend_tensor_get(t, raw.data(), 0, (size_t) n_expert * sizeof(ggml_fp16_t));
            out.resize((size_t) n_expert);
            for (int32_t i = 0; i < n_expert; ++i) {
                out[(size_t) i] = ggml_fp16_to_fp32(raw[(size_t) i]);
            }
            return true;
        }
        if (t->type == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> raw((size_t) n_expert);
            ggml_backend_tensor_get(t, raw.data(), 0, (size_t) n_expert * sizeof(ggml_bf16_t));
            out.resize((size_t) n_expert);
            for (int32_t i = 0; i < n_expert; ++i) {
                out[(size_t) i] = ggml_bf16_to_fp32(raw[(size_t) i]);
            }
            return true;
        }
        return false;
    }

    // Strict ZERO-NVMe guard: returns true iff every weight tensor of physical layer il is
    // already resident in pinned host RAM (ExpertStore pinned buffer / CUDA_Host).
    bool layer_weights_pinned(int32_t il) const {
        if (il < 0 || (size_t) il >= layers.size()) {
            return false;
        }
        const layer & l = layers[(size_t) il];
        if (l.experts.empty()) {
            return false;
        }
        for (const ggml_tensor * w : l.experts) {
            if (w == nullptr || w->data == nullptr || w->buffer == nullptr) {
                return false;
            }
            if (!ggml_backend_buffer_is_host(w->buffer) || !io.pinned(w)) {
                return false;
            }
            if (reader && !pins.has(w) && reader->find((const uint8_t *) w->data, ggml_nbytes(w)) != nullptr) {
                return false;
            }
        }
        return true;
    }

    // Lossless Startup Expert-Pool Seeding (0.000 KLD): pre-populates VRAM MoE cache slots at context init
    // BEFORE token 1 using batched async H2D from pinned host RAM only (zero NVMe reads).
    size_t startup_seed(bool can_lease = false) {
        if (startup_seeded) {
            return 0;
        }
        const auto cfg = chonk::StartupSeedConfig::from_env();
        if (!cfg.enabled) {
            return 0;
        }
        startup_seeded = true;

        if (cfg.invalid_mode) {
            LLAMA_LOG_WARN("[chonk-seed] unknown CHONK_STARTUP_SEED_MODE, using auto\n");
        }
        if (cfg.invalid_frac) {
            LLAMA_LOG_WARN("[chonk-seed] invalid CHONK_STARTUP_SEED_FRAC, using %.2f\n", cfg.seed_frac);
        }

        chonk::StartupSeedTrace trace_data;
        const chonk::StartupSeedTrace * trace_ptr = nullptr;
        if (!cfg.file_path.empty()) {
            if (trace_data.load(cfg.file_path)) {
                trace_ptr = &trace_data;
            } else {
                LLAMA_LOG_WARN("[chonk-seed] failed to load CHONK_STARTUP_SEED_FILE=%s\n", cfg.file_path.c_str());
            }
        } else if (cfg.mode == chonk::StartupSeedMode::Trace) {
            LLAMA_LOG_WARN("[chonk-seed] CHONK_STARTUP_SEED_MODE=trace requires CHONK_STARTUP_SEED_FILE\n");
            return 0;
        }

        const int64_t t_start_us = ggml_time_us();
        size_t total_seeded = 0;
        size_t total_slots  = 0;
        size_t total_bytes  = 0;
        int32_t total_layers = 0;
        int32_t n_trace_layers  = 0;
        int32_t n_bias_layers   = 0;
        int32_t n_stride_layers = 0;
        int32_t skipped_unpinned_layers = 0;

        std::vector<size_t> seeded_groups;
        std::unordered_set<ggml_backend_t> touched_backends;

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots <= 0 || g.banks.empty() || is_borrowed((int32_t) ig)) {
                continue;
            }
            if (g.warmed || g.dev.dev_newer || g.lru.n_filled > 0) {
                continue;
            }
            if (ostinato_cfg.enabled && ostinato_group_eligible((int32_t) ig)) {
                LLAMA_LOG_INFO("[chonk-seed] skipping group %zu (managed by CHONK_OSTINATO)\n", ig);
                continue;
            }
            if (!g.host) {
                continue;
            }
            if (cpu_share > 0 || cold.enabled || hetero.on || g.route_state) {
                continue;
            }

            total_slots += (size_t) g.n_slots;

            std::vector<chonk::StartupSeedLayerInput> layer_inputs;
            layer_inputs.reserve(g.layers.size());
            const bool need_bias = (cfg.mode == chonk::StartupSeedMode::Bias || cfg.mode == chonk::StartupSeedMode::Auto);
            for (int32_t il : g.layers) {
                chonk::StartupSeedLayerInput li;
                li.row          = il;
                li.n_expert     = g.lru.n_expert;
                li.visit_weight = std::max<int32_t>(1, schedule.visit_weight(il));
                if (!layers[(size_t) il].experts.empty()) {
                    li.tensor_name = ggml_get_name(layers[(size_t) il].experts[0]);
                }
                li.row_pinned = layer_weights_pinned(il);
                if (li.row_pinned && need_bias) {
                    const bool covered_by_trace = (cfg.mode == chonk::StartupSeedMode::Auto &&
                        trace_ptr != nullptr && trace_ptr->find(li.row, li.tensor_name) != nullptr);
                    if (!covered_by_trace && layers[(size_t) il].exp_probs_b != nullptr) {
                        read_exp_probs_b(layers[(size_t) il].exp_probs_b, li.n_expert, li.exp_probs_b);
                    }
                }
                layer_inputs.push_back(std::move(li));
            }

            int32_t reserved = 0;
            if (can_lease && (stream_prefill || chonk_pp::single_sweep()) &&
                    devices.size() == 1 && cpu_share == 0 && !reader && g.banks.size() == 2) {
                const size_t pair_bytes = g.banks[0]->nb[2] + g.banks[1]->nb[2];
                const bool overlap = chonk_pp::single_sweep() || stage_overlap;
                int32_t head = !overlap
                    ? chonk_pp::prefill_head(g.n_slots, g.lru.n_expert, pair_bytes)
                    : chonk_pp::prefill_head_banks(g.n_slots, g.lru.n_expert, pair_bytes, 2, min_head_mib);
                if (overlap && head < 0 && !chonk_pp::single_sweep() && single_bank) {
                    head = chonk_pp::prefill_head_banks(g.n_slots, g.lru.n_expert, pair_bytes, 1, single_head_mib);
                }
                if (head >= 0 && head < g.n_slots) {
                    reserved = g.n_slots - head;
                }
            }
            const auto plan = chonk::StartupSeedPlanner::plan_group(cfg, layer_inputs, g.n_slots, g.lru.n_filled + reserved, trace_ptr);
            skipped_unpinned_layers += plan.skipped_unpinned_layers;
            if (plan.entries.empty()) {
                continue;
            }

            struct CopyItem {
                int32_t row;
                int32_t expert;
                int32_t slot;
            };
            std::vector<CopyItem> copies;
            copies.reserve(plan.entries.size());
            // Warm LRU in reverse priority order so rank-0 hottest experts sit at the MRU tail (evicted last).
            for (auto it = plan.entries.rbegin(); it != plan.entries.rend(); ++it) {
                const int32_t s = g.lru.warm(it->row, it->expert);
                if (s >= 0) {
                    copies.push_back({ it->row, it->expert, s });
                }
            }
            if (copies.empty()) {
                continue;
            }

            // Group copies by (row, expert) so ExpertStore::flush batches per layer and coalesces contiguous runs.
            std::sort(copies.begin(), copies.end(), [](const CopyItem & a, const CopyItem & b) {
                if (a.row != b.row) { return a.row < b.row; }
                return a.expert < b.expert;
            });

            ggml_backend_t backend = devices[g.id].backend;
            for (const auto & cp : copies) {
                store.acquire({ cp.row, cp.expert }, { backend, cp.slot }, /*bulk=*/ true);
            }
            store.flush(backend);
            touched_backends.insert(backend);

            g.warmed = true;
            prefill_chunks.invalidate_banks();
            seeded_groups.push_back(ig);

            size_t slot_bytes = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                slot_bytes += g.ref[ip]->nb[2];
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        slot_bytes += (size_t) g.scale_rows[ip][k] * sizeof(float);
                    }
                }
            }

            total_seeded    += copies.size();
            total_bytes     += copies.size() * slot_bytes;
            total_layers    += plan.seeded_layers;
            n_trace_layers  += plan.n_trace_layers;
            n_bias_layers   += plan.n_bias_layers;
            n_stride_layers += plan.n_stride_layers;
        }

        // One sync per touched backend to complete all batched async H2D weight copies before syncing metadata.
        for (ggml_backend_t backend : touched_backends) {
            ggml_backend_synchronize(backend);
        }

        // Atomically publish host slot_map & eviction queues to device state so token 1 (in_graph=1 or host) is ready.
        for (size_t ig : seeded_groups) {
            group & g = groups[ig];
            if (g.dev.ok) {
                g.dev.host_newer = true;
                upload(g);
                g.dev.dev_newer = false;
            }
            if (g.psr_map != nullptr) {
                upload_psr_map(g, /*async=*/ false);
            }
        }

        const double elapsed_ms = (double) (ggml_time_us() - t_start_us) / 1000.0;
        const std::string mode_label = chonk::StartupSeedPlanner::format_mode_label(
            cfg.mode, n_trace_layers, n_bias_layers, n_stride_layers);
        if (skipped_unpinned_layers > 0) {
            LLAMA_LOG_INFO("[chonk-seed] seeded %zu/%zu slots (%.2f GiB) across %d layers in %.1f ms (mode=%s, skipped_unpinned=%d)\n",
                total_seeded, total_slots,
                (double) total_bytes / (1024.0 * 1024.0 * 1024.0),
                total_layers, elapsed_ms, mode_label.c_str(), skipped_unpinned_layers);
        } else {
            LLAMA_LOG_INFO("[chonk-seed] seeded %zu/%zu slots (%.2f GiB) across %d layers in %.1f ms (mode=%s)\n",
                total_seeded, total_slots,
                (double) total_bytes / (1024.0 * 1024.0 * 1024.0),
                total_layers, elapsed_ms, mode_label.c_str());
        }

        return total_seeded;
    }

    // Periodic metadata-only online session-adaptive pin promotion / swap (outside CUDA Graph capture, 0 B weight copy).
    void maybe_rebalance_ostinato(int32_t ig, bool in_graph_path) {
        if (!ostinato_cfg.enabled || ostinato_cfg.rebalance_tokens <= 0 || evict_policy == 3 || !ostinato_group_eligible(ig)) {
            return;
        }
        group & g = groups[ig];
        if (!g.warmed || g.lru.pin_budget <= 0) {
            return;
        }
        if (g.ostinato_tokens - g.ostinato_last_tok < ostinato_cfg.rebalance_tokens) {
            return;
        }
        if (in_graph_path) {
            if (!g.dev.dev_newer) {
                return;
            }
            download(g, /*plain=*/ false);
        }
        std::vector<int32_t> row_vw(layers.size(), 1);
        for (int32_t il : g.layers) {
            row_vw[(size_t) il] = std::max<int32_t>(1, schedule.visit_weight(il));
        }
        const auto res = chonk::OstinatoPlanner::rebalance(
            ostinato_cfg, g.lru, g.lru.pin_budget, g.ostinato_tokens, row_vw,
            g.ostinato_prior_crf.empty() ? nullptr : &g.ostinato_prior_crf);
        g.ostinato_last_tok = g.ostinato_tokens;
        g.ostinato_rebalances++;
        g.ostinato_swaps += (uint64_t) (res.promoted + res.swaps + res.demoted);
        if (res.changed()) {
            g.dev.host_newer = true;
        }
    }

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // CHONK_ROUTE_TRACE: the same as text, with the visits, hits and misses, see chonk/route-trace.h
    std::unique_ptr<chonk::RouteTrace> route_trace;

    void begin_route_trace() {
        if (!route_trace || route_trace->begun()) {
            return;
        }
        std::vector<chonk::RouteTrace::Row> rows;
        for (int32_t il = 0; il < (int32_t) layers.size(); ++il) {
            if (layers[il].ig >= 0 && row_of(il) == il) {
                rows.push_back({ il, ggml_get_name(layers[il].experts[0]), (int32_t) layers[il].experts[0]->ne[2] });
            }
        }
        route_trace->begin(schedule, rows);
    }

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    // the banks of the borrowed groups in a graph, see build_borrow
    struct borrow_input : public llm_graph_input_i {
        struct device_banks {
            std::vector<ggml_tensor *> banks; // empty if the graph does not keep them
            std::vector<llama_moe_cache_scales> scale_banks;

            bool at(const std::vector<const void *> & data) const {
                size_t n = 0;
                auto same = [&](const ggml_tensor * t) { return n < data.size() && data[n++] == (t ? t->data : nullptr); };
                for (const ggml_tensor * bank : banks) {
                    if (!same(bank)) {
                        return false;
                    }
                }
                for (const auto & scales : scale_banks) {
                    for (const ggml_tensor * scale : scales) {
                        if (!same(scale)) {
                            return false;
                        }
                    }
                }
                return n == data.size();
            }

            std::vector<const void *> addresses() const {
                std::vector<const void *> data;
                for (const ggml_tensor * bank : banks) {
                    data.push_back(bank->data);
                }
                for (const auto & scales : scale_banks) {
                    for (const ggml_tensor * scale : scales) {
                        data.push_back(scale ? scale->data : nullptr);
                    }
                }
                return data;
            }
        };

        borrow_input(impl * cache) : cache(cache), devs(cache->devices.size()) {}

        // before the inputs of the lookups (see input), so that they upload the state of the banks filled again
        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            cache->borrow_prepare(*this);
        }

        // the borrowed groups do not change after the first llama_context::sched_reserve
        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        std::vector<device_banks> devs;
    };

    bool warmup_done = false; // set once, so re-reserves do not refill the cache

    uint32_t borrow_n_tokens = 0; // the graphs of ubatches up to this size keep the banks
    // the banks of the graph being built: build_borrow sets it at the start of each graph, read it only until that graph is reset
    const borrow_input * borrow_build = nullptr;
    bool borrow_warned = false; // the banks moved between small ubatches

    int32_t n_layer_main = 0; // without the nextn layers
    bool    no_host      = false; // the weights were loaded without the pinned host buffers of the devices (--no-host)

#ifdef LLAMA_TEST_MOE_INPUTS
    explicit impl(int32_t n_expert_used = 1) : n_expert_used(n_expert_used) {}
#endif

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)),
            n_layer_main((int32_t) model.hparams.n_layer()), no_host(model.no_host()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // the largest ubatch that no device offloads from the host experts
        borrow_n_tokens = (uint32_t) configured_max_in_graph();
        while (borrow_n_tokens > 0 && offloads(borrow_n_tokens)) {
            borrow_n_tokens--;
        }

        // Deduplicate physical expert weight tensors across looped virtual layers (e.g. inkling2_loop)
        chonk::RowRegistry rows;

        // only cache layers that keep all of their experts in CPU memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model, &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_cpu_weight)) {
                continue;
            }

            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) {
                return ggml_backend_get_device(d.backend) == model.dev_layer(il);
            });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());

            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * scale = scales[ip][k];
                    if (scale != nullptr) {
                        GGML_ASSERT(scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale));
                        if (ggml_nelements(scale) > 1) {
                            GGML_ASSERT((scale->ne[0] == experts[ip]->ne[2] && scale->ne[1] == 1) ||
                                        (scale->ne[0] == experts[ip]->ne[1] && scale->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(scale) / experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }

            chonk::WeightIdentity identity{ id, { experts.begin(), experts.end() }, {} };
            for (const auto & s : scales) {
                auto & to = identity.scales.emplace_back();
                std::copy(s.begin(), s.end(), to.begin());
            }
            layers[il].phys_il = rows.add((int32_t) il, std::move(identity));
            if (layers[il].phys_il != (int32_t) il) {
                continue;
            }

            ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[id].backend));
            const bool pinned_host = buft_host != nullptr && !experts.empty() &&
                std::all_of(experts.begin(), experts.end(), [&](const ggml_tensor * t) {
                    return t->buffer != nullptr && ggml_backend_buffer_get_type(t->buffer) == buft_host;
                });

            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
                return g.id == id && g.pinned_host == pinned_host &&
                    llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows;
            });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
                it->pinned_host = pinned_host;
            }

            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            it->host = it->host && std::all_of(experts.begin(), experts.end(), [](const ggml_tensor * t) { return ggml_backend_buffer_is_host(t->buffer); });
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) +
                    (scale_rows[ip][0] + scale_rows[ip][1]) * experts[ip]->ne[2] * sizeof(float);
                it->host_bytes += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in CPU memory, MoE cache is disabled\n", __func__);
            return;
        }

        // Vulkan at this revision only accepts top_k_rows as a custom op.
        // Keep generic host slot maps and CPU miss routing. Do not tune them
        // with the PCIe doorbell cost model (especially on shared memory).
        const bool vulkan_only = std::all_of(groups.begin(), groups.end(), [&](const group & g) {
            auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
            return reg && strcmp(ggml_backend_reg_name(reg), "Vulkan") == 0;
        });
        if (vulkan_only && (stream_prefill || prefetch || chonk_soft_topk_tau() > 0.0f ||
                enabled("LLAMA_CHONK_FIDDLER_AUTO_CROSSOVER"))) {
            LLAMA_LOG_WARN("%s: Vulkan uses host cache lookup. Streamed prefill, in-graph prefetch, "
                          "soft top-k and Fiddler auto crossover are unavailable.\n", __func__);
        }

        if (enabled("CHONK_FATE_PREFETCH")) {
            // The other prefetches use the real router of the next layer. Pruning drops experts that are not cached, so a prefetch
            // would change the output.
            const char * why = vulkan_only ? "Vulkan" :
                prefetch      ? "MoE prefetch (LLAMA_CHONK_MOE_PREFETCH, LLAMA_NEMOCHONK_MOE_PREFETCH)" :
                spmoe_enabled ? "SP-MoE prefetch (LLAMA_CHONK_SPMOE_PREFETCH)" :
                tail.threshold || chonk_soft_topk_tau() > 0.0f || chonk_cold::routing_config().ppm ? "pruning of cold experts" : nullptr;
            if (why != nullptr) {
                LLAMA_LOG_WARN("%s: CHONK_FATE_PREFETCH=1 has no effect with %s\n", __func__, why);
            } else {
                fate_topk = env_int_clamped("CHONK_FATE_TOPK", 4, 1, 10);
                LLAMA_LOG_INFO("%s: Fate prefetch: %d predicted experts for the next routed layer, off with --moe-cache-bias\n", __func__, fate_topk);
            }
        }

        // Parse Fiddler smart cold-miss CPU routing options (default OFF, zero overhead when unset).
        // Non-GPU-uniform Q8_0 CPU Fiddler can perturb tight-margin greedy argmax vs GPU Q8_1, so
        // Keep all three paths opt-in until end-to-end GPU parity is verified.
        const bool cold_req    = enabled("LLAMA_CHONK_CPU_COLD_MISS");
        cold.q81               = cold_req && enabled("LLAMA_CHONK_CPU_COLD_Q8_1");
        // Keep admission independently gated: stationary and shifting routes respond differently.
        if (cold.q81 && enabled("LLAMA_CHONK_CPU_COLD_PROMOTE") && evict_policy != 2) {
            cold.promote_crf = env_float_pos("LLAMA_CHONK_CPU_COLD_PROMOTE_CRF", 1.f);
        }
        const bool cold_opt_in = cold.q81 || enabled("LLAMA_CHONK_CPU_COLD_ALLOW_APPROX") || enabled("CHONK_A03_AVX512_COLD");
        cold.enabled           = cold_req && cold_opt_in;
        if (cold_req && !cold_opt_in) {
            LLAMA_LOG_INFO("%s: LLAMA_CHONK_CPU_COLD_MISS=1 gated off for GPU-uniform exact parity "
                           "(opt in with LLAMA_CHONK_CPU_COLD_Q8_1=1 for MXFP4)\n", __func__);
        }
        cold.max_rows      = env_int_clamped("LLAMA_CHONK_CPU_COLD_MAX_ROWS", 1, 1, (int32_t) max_batch);
        cold.max_per_layer = env_int_clamped("LLAMA_CHONK_CPU_COLD_MAX_PER_LAYER", 4, 0, 64);
        cold.max_crf       = env_float_pos("LLAMA_CHONK_CPU_COLD_MAX_CRF", 1.25f);
        cold.threads       = env_int_clamped("LLAMA_CHONK_CPU_COLD_THREADS", 0, 0, 128);
        cold.pin           = enabled_default_true("LLAMA_CHONK_CPU_COLD_PIN");
        cold.direct        = enabled_default_true("LLAMA_CHONK_CPU_COLD_DIRECT");
        cold.spin_us       = env_int_clamped("LLAMA_CHONK_CPU_COLD_SPIN_US", 2000, 0, 50000);
        int32_t default_burst_min   = 0;
        int32_t default_wide_tokens = 0;
        if (const char * df = getenv("CHONK_DUAL_PIPE_CPU_FRAC"); df != nullptr && *df != '\0') {
            if (strcmp(df, "auto") == 0 || strcmp(df, "AUTO") == 0) {
                cold.dual_frac_q    = 174; // ~0.68 proven DDR5-cold optimum
                default_burst_min   = 4;   // <=4 misses/layer stay 100% CPU AVX-512 v2
                default_wide_tokens = 16;  // wide W>=16 suffix/edit buckets stay 100% CPU
            } else {
                char * end = nullptr;
                const double v = strtod(df, &end);
                if (end != df && std::isfinite(v) && v > 0.0 && v < 1.0) {
                    cold.dual_frac_q = std::clamp((int32_t) std::lround(v * 256.0), 1, 255);
                }
            }
        }
        cold.dual_min_cpu     = env_int_clamped("CHONK_DUAL_PIPE_MIN_CPU", 2, 0, 64);
        cold.dual_burst_min   = env_int_clamped("CHONK_DUAL_PIPE_BURST_MIN", default_burst_min, 0, 64);
        cold.dual_wide_tokens = env_int_clamped("CHONK_DUAL_PIPE_WIDE_TOKENS", default_wide_tokens, 0, 127);
        if (const char * tr = getenv("LLAMA_CHONK_CPU_COLD_TRANSPORT"); tr != nullptr && strcmp(tr, "host_func") == 0) {
            cold.doorbell = false;
        }
        cold_relu_clamp = model.hparams.relu_clamp;
        iq_direct = model.arch == LLM_ARCH_NEMOCHONK && enabled("LLAMA_CHONK_IQ_DIRECT");
        if (cold.q81 && (!cold.direct || !cold.doorbell || this->cpu_share > 0 || !chonk_a03_avx512_available())) {
            LLAMA_LOG_WARN("%s: Q8_1 requires a direct SIMD doorbell without CPU share, disabling cold misses\n", __func__);
            cold.enabled = false;
        }
        if (enabled("CHONK_HETERO_MOE")) {
            if (cold.enabled && cold.direct && cold.doorbell && this->cpu_share == 0.0f) {
                hetero.on          = true;
                hetero.m_star      = env_int_clamped("CHONK_HETERO_M_STAR", 2, 1, 8);
                hetero.pcie_gbs    = env_float_pos("LLAMA_CHONK_FIDDLER_PCIE_GBPS", 25.f);
                cold.max_rows      = hetero.m_star - 1;
                cold.max_per_layer = env_int_clamped("LLAMA_CHONK_CPU_COLD_MAX_PER_LAYER", chonk_hetero::DEFAULT_MAX, 0, 64);
                cold.max_crf       = env_float_pos("LLAMA_CHONK_CPU_COLD_MAX_CRF", chonk_hetero::MAX_CRF);
                cold.dual_frac_q   = 0; // the cap replaces the static split
            } else {
                LLAMA_LOG_WARN("%s: CHONK_HETERO_MOE=1 has no effect, it needs the CPU cold-miss doorbell "
                        "(LLAMA_CHONK_CPU_COLD_MISS=1 with CHONK_A03_AVX512_COLD=1 or LLAMA_CHONK_CPU_COLD_Q8_1=1, and no CPU share)\n", __func__);
            }
        }
        if (hybrid_mult_cfg.enabled) {
            if (!hetero.on && cold.enabled && cold.direct && cold.doorbell && this->cpu_share == 0.0f) {
                hybrid_mult_active = true;
                cold.max_rows      = hybrid_mult_cfg.max_cpu_rows();
                cold.max_per_layer = hybrid_mult_cfg.cpu_cap;
                if (getenv("LLAMA_CHONK_CPU_COLD_MAX_CRF") == nullptr) {
                    cold.max_crf = 1e9f; // multiplicity-gated split admits all RAM misses with m < min_gpu_mult
                }
                cold.dual_frac_q   = 0;
            } else if (!hetero.on) {
                LLAMA_LOG_WARN("%s: CHONK_HYBRID_MULT_SPLIT=1 has no effect, it needs the CPU cold-miss doorbell "
                        "(LLAMA_CHONK_CPU_COLD_MISS=1 with CHONK_A03_AVX512_COLD=1 or LLAMA_CHONK_CPU_COLD_Q8_1=1, and no CPU share)\n", __func__);
            }
        }
        if (cold.enabled && cold.max_per_layer == 0) {
            cold.enabled = false;
        }

        // the CPU share / Fiddler cold-miss routing reads the data of the host experts, n_zero is the same for all groups
        if (!std::all_of(groups.begin(), groups.end(), [](const group & g) { return g.host; })) {
            if (this->cpu_share > 0.0f || cold.enabled) {
                LLAMA_LOG_WARN("%s: some experts are not in host memory, CPU miss routing is disabled\n", __func__);
            }
            this->cpu_share = 0.0f;
            cold.enabled    = false;
        }
        if (hetero.on && !cold.enabled) {
            hetero.on = false;
        }
        if (hybrid_mult_active && !cold.enabled) {
            hybrid_mult_active = false;
        }
        if (hybrid_mult_active) {
            LLAMA_LOG_INFO("[chonk] hybrid_mult_split: active (min_gpu_mult=%d, cpu_cap=%d, min_tokens=%d)\n",
                hybrid_mult_cfg.min_gpu_mult, hybrid_mult_cfg.cpu_cap, hybrid_mult_cfg.min_tokens);
        }
        if (hetero.on) {
            hetero.init(model.layers.size(), std::min(chonk_hetero::START_CAP, cold.max_per_layer));
            LLAMA_LOG_INFO("%s: HeteroMoE: cold misses of fewer than %d rows go to the CPU, up to %d per layer (max %d)\n",
                __func__, hetero.m_star, hetero.cap[0].load(), cold.max_per_layer);
        }

        if (!no_alloc) {
            route_trace = chonk::RouteTrace::from_env();
        }
        const char * trace_path = getenv("LLAMA_MOE_CACHE_TRACE");
        const char * graph_opt = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        tune_cold_rows(!vulkan_only && (!trace_path || !*trace_path) && !route_trace && model.hdmd.rot.empty() && (!graph_opt || atoi(graph_opt)));

        // s3fifo repurposes last_use[] for its O(1) FIFO ghost timestamps, so require cpu_share == 0 and Fiddler cold-miss off.
        if (evict_policy == 3 && (this->cpu_share > 0.0f || cold.enabled)) {
            LLAMA_LOG_WARN("%s: s3fifo requires cpu_share == 0 and CPU cold-miss routing disabled, falling back to class_lru\n", __func__);
            evict_policy = 0;
            mult_cap = 0;
        }
        if (xlp_pairs > 0) {
            xlp.init((int32_t) model.layers.size(), (int32_t) model.hparams.n_expert, xlp_pairs, xlp_min_prec);
            LLAMA_LOG_INFO("%s: cross-layer predictive prefetch tracker enabled: pairs=%d, min_prec=%.2f (hysteresis +0.10)\n",
                __func__, xlp_pairs, xlp_min_prec);
        }
        if (spmoe_enabled) {
            spmoe_pred.init(n_layer_main, (int32_t) model.hparams.n_expert);
            LLAMA_LOG_INFO("%s: U3 SP-MoE speculative prefetch enabled (8-pair staging, 5%% PCIe misprediction throttle)\n",
                __func__);
        }
        LLAMA_LOG_INFO("%s: eviction policy = %s (mult_cap=%d)\n", __func__, evict_policy_name(evict_policy), mult_cap);

        // Allocate only as many zero slots as needed: K for Fiddler cold-miss mode (4 = 12.75 MiB/group) vs 10 for stock cpu_share.
        // One extra slot at the end, CUDA MMQ can read past the last expert.
        if (this->cpu_share > 0.0f) {
            n_zero = std::min<int32_t>(n_expert_used, 64);
        } else if (hybrid_mult_active) {
            n_zero = std::min<int32_t>(cold.max_per_layer, 64);
        } else if (cold.enabled) {
            n_zero = std::min<int32_t>(cold.max_per_layer, n_expert_used);
        } else {
            n_zero = 0;
        }
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // small ubatches look up and fill the cache within the graph (see build_lookup), but not with Hadamard-folded experts,
        // and the traces need the selected experts on the host
        // LLAMA_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
        const char * env_in_graph = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        bool in_graph = !vulkan_only && trace == nullptr && !route_trace && model.hdmd.rot.empty() && (env_in_graph == nullptr || atoi(env_in_graph) != 0);

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                if (!g.host) {
                    throw std::runtime_error("MoE cache budget is too small for the experts that are not in host memory");
                }
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots, evict_policy, mult_cap);
            g.lru.scan_batch_lru = scan_batch_lru;
            if (hopt_cfg.enabled) {
                g.hopt_hints.init((int32_t) model.layers.size(), n_expert, true, hopt_cfg.horizon);
                g.lru.hopt_hints = &g.hopt_hints;
            }
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }
        if (hopt_cfg.enabled) {
            LLAMA_LOG_INFO("[chonk] hopt_belady: active horizon=%u (100%% lossless)\n",
                (unsigned) hopt_cfg.horizon);
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig          = (int32_t) ig;
                l.exp_probs_b = model.layers[il].ffn_exp_probs_b;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model, &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    set_binding(l.experts[ip], { g.id, il, (int32_t) ip, cached, bound });
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (const group & g : groups) {
                set_unit_input_scales(g);
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // why no group is looked up in the graph, and whether that was asked for or is always so for the device
        const char * no_in_graph          = nullptr;
        bool         no_in_graph_expected = false;
        if (!in_graph) {
            if (vulkan_only) {
                no_in_graph          = "Vulkan uses the lookup of the host";
                no_in_graph_expected = true;
            } else if (trace != nullptr) {
                no_in_graph          = "LLAMA_MOE_CACHE_TRACE needs the selected experts on the host";
                no_in_graph_expected = true;
            } else if (route_trace) {
                no_in_graph          = "CHONK_ROUTE_TRACE needs the selected experts on the host";
                no_in_graph_expected = true;
            } else if (env_in_graph != nullptr && atoi(env_in_graph) == 0) {
                no_in_graph          = "LLAMA_MOE_CACHE_IN_GRAPH=0";
                no_in_graph_expected = true;
            } else {
                no_in_graph = "the experts are Hadamard-folded";
            }
        }

        // with a CPU share, the device leaves misses to the host part
        if (in_graph && n_zero > 0) {
            in_graph = init_host_part(no_alloc);
            if (!in_graph) {
                no_in_graph = "the CPU share of the misses could not be set up for the lookup in the graph";
            }
        }

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            // the fill within the graph reads the data of the host experts
            const bool expert_scales = std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; });
            if (!in_graph || !g.host || g.n_slots == 0 || expert_scales) {
                // a group without slots was reported above
                if (!no_alloc && g.n_slots > 0) {
                    const char * why = !in_graph ? no_in_graph :
                        !g.host ? "its experts are in a CPU buffer that is not host memory" : "its experts have per-expert scales";
                    if (!in_graph && no_in_graph_expected) {
                        LLAMA_LOG_INFO("%s: %zu layers: no lookup of the MoE cache in the graph: %s\n", __func__, g.layers.size(), why);
                    } else {
                        LLAMA_LOG_WARN("%s: %zu layers: no lookup of the MoE cache in the graph: %s; falling back to host scheduler path\n",
                            __func__, g.layers.size(), why);
                    }
                }
                continue;
            }
            init_dev((int32_t) ig, no_alloc);
        }

        if (tail.threshold && !no_alloc) {
            report_tail = true;
            if (std::any_of(groups.begin(), groups.end(), [](const group & g) { return g.dev.ok; })) {
                LLAMA_LOG_INFO("chonk: cold-tail pruning active (thresh=%.7g, min_k=%d, max_m=%d)\n",
                    double(tail.threshold)/chonk_tail::scale, tail.min_k, tail.max_m);
            } else {
                LLAMA_LOG_WARN("chonk: cold-tail pruning unavailable (no in-graph cache)\n");
            }
        }
        if (const float tau = chonk_soft_topk_tau(); !tail.threshold && !vulkan_only && tau > 0.0f) {
            LLAMA_LOG_INFO("%s: AdapMoE Soft Top-K enabled: LLAMA_CHONK_SOFT_TOPK_TAU=%.4f LLAMA_CHONK_SOFT_TOPK_MIN_K=%d (hits never dropped; cold misses < tau pruned + renormalized)\n",
                __func__, tau, chonk_soft_topk_min_k(n_expert_used));
        }
        if (!no_alloc) {
            if (chonk_crans32::enabled(std::getenv("LLAMA_CHONK_CRANS32"))) {
                init_crans32();
            } else if (const int32_t cold_fmt = hobbit_parse_cold_fmt(); cold_fmt != HOBBIT_FMT_NONE) {
                init_hobbit(cold_fmt);
            }
        }

        // Alias virtual loop layers to their canonical physical layer's slot maps
        // (also with no_alloc, so --fit measures looped layers as cached)
        share_rows();

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            if (chonk_cold::routing_config().balanced && d.buf_size < (12ULL << 30)) {
                LLAMA_LOG_INFO("%s: balanced <12 GiB guard active on %s (%.2f MiB < 12288 MiB): clamping route_bias to 0.0, keeping M13 cold-only pruning\n",
                    __func__, ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0);
            }
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    const size_t dev_state_bytes = g.dev.buf ? ggml_backend_buffer_get_size(g.dev.buf.get()) : 0;
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth, dev_state=%.2f MiB, policy=%s)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used), dev_state_bytes/1024.0/1024.0, evict_policy_name(evict_policy));
                }
            }
        }

        if (!no_alloc) {
            const auto mappings = model.get_mappings();

            // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
            // a layer that runs twice reads its experts twice, so it is pinned first
            std::map<ggml_backend_reg_t, std::vector<chonk::ExpertStore::PinItem>> reg_rows;
            for (const group & g : groups) {
                if (g.n_slots == 0 || !g.host) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                for (int32_t il : g.layers) {
                    reg_rows[reg].push_back({ il, (double) schedule.visit_weight(il) });
                }
            }
            const size_t mem_before = llama_moe_cache_mem_available();
            size_t cpu_free = 0, cpu_total = 0;
            ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &cpu_free, &cpu_total);
            const auto cfg = chonk::HostCopyConfig::from_env();
            size_t dev_count = 1;
            size_t available = mem_before;
            registered_at_sample = chonk::host_copy_reg_bytes();
            carry_at_sample = chonk::CarryCharge::total.load();
#ifdef _WIN32
            available = chonk::AeonsBudget::subtract(available, registered_at_sample);
            for (const auto & entry : reg_rows) {
                dev_count = std::max<size_t>(dev_count, std::count_if(model.devices.begin(), model.devices.end(),
                    [&](const auto & d) { return ggml_backend_dev_backend_reg(d.dev) == entry.first; }));
            }
#endif
            host_limit = chonk::host_budget(cfg, available, cpu_total, 0, dev_count,
                cfg.requested() && cfg.windows_ok() ? cfg.effective_margin() : chonk::kHostCopyDefaultMargin);
            size_t total_host_expert_bytes = 0;
            for (const layer & l : layers) {
                if (l.ig < 0) {
                    continue;
                }
                for (const ggml_tensor * t : l.experts) {
                    if (ggml_backend_buffer_is_host(t->buffer)) {
                        total_host_expert_bytes += ggml_nbytes(t);
                    }
                }
            }
            const char * env_direct_io_pre = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
            const bool force_direct_io_pre = env_direct_io_pre != nullptr && *env_direct_io_pre != '\0' && atoi(env_direct_io_pre) != 0;
            if (host_tier_cfg.budget_mib != 0) {
                carry_reserve = host_snapshot().host_tier_reservation(
                    host_tier_cfg.budget_mib, total_host_expert_bytes, schedule.is_looped(),
                    host_tier_cfg.static_pin, force_direct_io_pre, host_tier_skip_static_pin);
            } else {
                host_tier_skip_static_pin = false;
                carry_reserve = host_snapshot().carry_reservation(loop_carry_cfg.budget_mib);
            }
            size_t newly_pinned = 0;
            if (!host_tier_skip_static_pin) {
                for (const auto & [reg, rows] : reg_rows) {
                    moe_cache_pins::session session{ pins, reg, mappings };
                    if (session.begin(model, carry_reserve)) {
                        io.pinning = &session;
                        const size_t n = store.pin(rows, session.budget);
                        io.pinning = nullptr;
                        session.end(n);
                        newly_pinned += n;
                    }
                }
            } else {
                LLAMA_LOG_INFO("[chonk] host_tier: yielding static whole-layer pin budget to dynamic HostTier (reserve=%.1f MiB)\n",
                    carry_reserve / 1048576.0);
            }

#ifdef _WIN32
            // Charge only the part of new registrations not yet reflected in the OS sample.
            deferred_register_bytes = registered_at_sample + chonk::AeonsBudget::deferred_registration(
                mem_before, llama_moe_cache_mem_available(), newly_pinned);
#endif
            load_expert_set(model, mappings.empty() ? "" : mappings[0].path);

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t) || !ggml_backend_buffer_is_host(t->buffer)) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t deferred = chonk::AeonsBudget::deferred_registration(mem_before, mem_after, newly_pinned);
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                bool direct_io = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }
            }
            if (!reader && chonk::NvmeConfig::from_env().direct_decode) {
                LLAMA_LOG_WARN("%s: CHONK_NVME_DIRECT_DECODE=1 has no effect: direct I/O is off. LLAMA_MOE_CACHE_DIRECT_IO=1 turns it on for unpinned mmap'd experts\n", __func__);
            }
            init_host_tier();
        }
#ifdef CHONK_CUDA_SPARSE_DOWN
        if (enabled("CHONK_GPU_SPARSE_DOWN") && !no_alloc) {
            std::string why; // the failed conditions, each once
            auto need = [&why](bool ok, const char * what) {
                if (!ok && why.find(what) == std::string::npos) {
                    why += why.empty() ? "" : "; ";
                    why += what;
                }
                return ok;
            };
            // SP-MoE and Hobbit fill the bank in the plain layout, all other fills follow the layout of the graph (see dev.sparse).
            need(model.arch == LLM_ARCH_NEMOCHONK, "the architecture is not NemoChonk");
            need(!spmoe_enabled,                   "SP-MoE prefetch is on (LLAMA_CHONK_SPMOE_PREFETCH)");
            need(hobbit.entries.empty(),           "Hobbit cold experts are on");
            need(model.dual_projections.empty(),   "the model has dual projections");
            size_t n_sparse = 0;
            if (why.empty()) {
                for (auto & grp : groups) {
                    if (!need(grp.dev.ok, "the cache is not looked up within the graph") ||
                        !need(grp.banks.size() == 2, "the experts do not have exactly 2 weight banks") ||
                        !need(ggml_backend_is_cuda(devices[grp.id].backend), "the cache device is not CUDA")) {
                        continue;
                    }
                    const auto w = grp.banks.back();
                    const bool type  = need(w->type == GGML_TYPE_MXFP4, "the ffn_down bank type is not MXFP4");
                    const bool shape = need(w->ne[0]%32 == 0 && w->ne[1]%4 == 0, "the ffn_down bank shape is not a multiple of 32 x 4");
                    const bool down  = need(std::all_of(grp.layers.begin(), grp.layers.end(), [&](int il) {
                        return layers[il].experts.back() == model.layers[il].ffn_down_exps;
                    }), "the last bank is not ffn_down");
                    grp.dev.sparse_capable = type && shape && down;
                    n_sparse += grp.dev.sparse_capable;
                }
                need(!groups.empty(), "no layers are cached");
            }
            if (n_sparse > 0) {
                LLAMA_LOG_INFO("%s: GPU sparse ffn_down is active for %zu of %zu cache groups\n", __func__, n_sparse, groups.size());
            } else {
                LLAMA_LOG_WARN("%s: CHONK_GPU_SPARSE_DOWN=1 has no effect, staying dense: %s\n", __func__, why.c_str());
            }
        }
#else
        if (enabled("CHONK_GPU_SPARSE_DOWN") && !no_alloc) {
            LLAMA_LOG_WARN("%s: CHONK_GPU_SPARSE_DOWN=1 has no effect, staying dense: this build has no CUDA sparse ffn_down\n", __func__);
        }
#endif
#ifdef GGML_USE_CUDA
        if (spmoe_enabled && !no_alloc && devices.size() == 1 && cpu_share == 0.0f &&
                !cold.enabled && !reader && ggml_backend_is_cuda(devices[0].backend)) {
            int32_t elig_ig = -1;
            int32_t n_elig  = 0;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (!is_borrowed((int32_t) ig) && groups[ig].host && groups[ig].dev.ok && groups[ig].banks.size() == 2) {
                    elig_ig = (int32_t) ig;
                    ++n_elig;
                }
            }
            if (n_elig == 1 && elig_ig >= 0) {
                const auto & g = groups[elig_ig];
                cuda_spmoe = ggml_cuda_spmoe_stage_new(devices[0].backend, g.banks[0]->nb[2], g.banks[1]->nb[2]);
                if (cuda_spmoe) {
                    spmoe_group  = elig_ig;
                    spmoe_device = g.id;
                }
            }
        }
#endif
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
#ifdef GGML_USE_CUDA
        if (cuda_spmoe) {
            ggml_cuda_spmoe_stage_free(cuda_spmoe);
            cuda_spmoe = nullptr;
        }
        if (cuda_prefill) {
            ggml_cuda_prefill_free(cuda_prefill);
            cuda_prefill = nullptr;
        }
#endif
        // the device is done after the downloads, also with the calls of serve()
        // the banks are freed next, so they can stay in the sparse layout
        for (group & g : groups) {
            download(g, false);
        }
        stop_cold_pool();
        hp.backend.reset();
        if (hp.threadpool != nullptr) {
            hp.threadpool_free(hp.threadpool);
        }
        log_stats();
        chonk::reap_trace_flush();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    void init_crans32() {
        using namespace chonk_crans32;
        // Keep original weights for CPU and out-of-graph paths. Bound the extra pinned copy.
        size_t budget = size_t(1)<<30;
        if (const char * cap = std::getenv("LLAMA_CHONK_CRANS32_MIB")) {
            char * end = nullptr;
            const auto mib = std::strtoull(cap, &end, 10);
            if (*end || mib > (SIZE_MAX >> 20)) {
                LLAMA_LOG_WARN("%s: invalid CRANS32 pin budget, using native fills\n", __func__);
                return;
            }
            budget = size_t(mib)<<20;
        }
        size_t pinned = 0, raw = 0;
        for (const group & g : groups) {
            if (!g.dev.ok || !g.host || !g.n_slots) {
                continue;
            }
            auto backend = devices[g.id].backend;
            if (!backend || strncmp(ggml_backend_name(backend), "CUDA", 4) != 0) {
                continue;
            }
            auto buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            if (!buft) {
                continue;
            }
            for (int32_t il : g.layers) {
                for (auto * w : layers[il].experts) {
                    if (!w || !w->data || w->type != GGML_TYPE_MXFP4 || !ggml_is_contiguous(w) ||
                            w->ne[3] != 1 || !eligible(w->nb[2], w->ne[2]) || hobbit.entries.count(w)) {
                        continue;
                    }
                    const size_t n = ggml_nbytes(w);
                    if (n > budget-pinned) {
                        continue;
                    }
                    auto blob = encode(static_cast<const uint8_t *>(w->data), n);
                    if (blob.empty() || blob.size() >= n) {
                        continue;
                    }
                    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, blob.size()));
                    if (!buf || ggml_backend_buffer_get_type(buf.get()) != buft) {
                        LLAMA_LOG_WARN("%s: CRANS32 pin failed, keeping %s native\n", __func__, w->name);
                        continue;
                    }
                    auto * ptr = static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf.get()));
                    if (!ptr || (uintptr_t(ptr) & 15)) {
                        continue;
                    }
                    hobbit.entries.emplace(w, hobbit_entry{ptr, chonk_crans32::format, int32_t(w->nb[2]/17), nullptr});
                    // Validate UVA through the actual backend before publishing this fill.
                    auto ctx = init_ctx(3);
                    auto * list = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, 2);
                    if (!ggml_backend_supports_op(backend, build_fill(ctx.get(), w, find_binding(w, il)->cached, list))) {
                        hobbit.entries.erase(w);
                        continue;
                    }
                    memcpy(ptr, blob.data(), blob.size());
                    pinned += blob.size();
                    raw += n;
                    hobbit.host_sizes.push_back(blob.size());
                    hobbit.host_bufs.emplace_back(std::move(buf));
                }
            }
        }
        LLAMA_LOG_INFO("%s: CRANS32 tensors=%zu native=%zu pinned=%zu budget=%zu bytes\n",
                __func__, hobbit.entries.size(), raw, pinned, budget);
    }

    // Repack cold MXFP4 experts from the existing GGUF into pinned compact host buffers.
    // Hot experts (optional LLAMA_CHONK_HOT_EXPERTS_PATH, lines: "il expert") stay lossless MXFP4 in w->data.
    void init_hobbit(int32_t cold_fmt) {
        const int32_t bsz = hobbit_fmt_block_bytes(cold_fmt);
        if (bsz <= 0 || ggml_type_size(GGML_TYPE_MXFP4) != 17 || ggml_blck_size(GGML_TYPE_MXFP4) != 32) {
            return;
        }

        // Load optional hot-expert mask (il, e) kept lossless MXFP4
        std::vector<std::vector<uint8_t>> hot_mask(layers.size());
        size_t n_hot_listed = 0;
        const char * hot_path = getenv("LLAMA_CHONK_HOT_EXPERTS_PATH");
        const bool has_hot_file = hot_path != nullptr && *hot_path != '\0';
        if (has_hot_file) {
            std::ifstream f(hot_path);
            if (!f) {
                LLAMA_LOG_WARN("%s: failed to open LLAMA_CHONK_HOT_EXPERTS_PATH='%s'; packing all experts as cold shadow\n",
                    __func__, hot_path);
            } else {
                std::string line;
                while (std::getline(f, line)) {
                    const size_t hash = line.find('#');
                    if (hash != std::string::npos) {
                        line.resize(hash);
                    }
                    std::replace(line.begin(), line.end(), ',', ' ');
                    std::istringstream iss(line);
                    int32_t il = -1, e = -1;
                    if (!(iss >> il >> e) || il < 0 || size_t(il) >= layers.size() || e < 0) {
                        continue;
                    }
                    const layer & l = layers[il];
                    if (l.ig < 0) {
                        continue;
                    }
                    const int32_t n_expert = (int32_t) groups[l.ig].ref[0]->ne[2];
                    if (e >= n_expert) {
                        continue;
                    }
                    if (hot_mask[il].empty()) {
                        hot_mask[il].assign(n_expert, 0);
                    }
                    if (!hot_mask[il][e]) {
                        hot_mask[il][e] = 1;
                        n_hot_listed++;
                    }
                }
            }
        }

        struct task {
            int32_t       id;
            int32_t       il;
            ggml_tensor * w;
            int32_t       n_expert;
            int32_t       n_blocks;
            int32_t       n_cold;
            size_t        row_bytes;
            size_t        host_off;
            std::vector<int32_t> idx; // empty if all experts are cold
        };

        std::vector<task> tasks;
        std::vector<size_t> dev_host_bytes(devices.size(), 0);
        std::vector<size_t> dev_idx_tensors(devices.size(), 0);
        std::unordered_set<const ggml_tensor *> seen_w;

        for (size_t il = 0; il < layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.ig < 0) {
                continue;
            }
            const group & g = groups[l.ig];
            if (!g.dev.ok || !g.host || g.n_slots == 0) {
                continue;
            }
            const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
            const bool has_hot = !hot_mask[il].empty();
            std::vector<int32_t> idx;
            int32_t n_cold = n_expert;
            if (has_hot) {
                idx.assign(n_expert, -1);
                n_cold = 0;
                for (int32_t e = 0; e < n_expert; ++e) {
                    if (!hot_mask[il][e]) {
                        idx[e] = n_cold++;
                    }
                }
            }
            if (n_cold == 0) {
                continue;
            }
            for (ggml_tensor * w : l.experts) {
                if (w == nullptr || w->type != GGML_TYPE_MXFP4 || !ggml_is_contiguous(w) || w->data == nullptr) {
                    continue;
                }
                if (!seen_w.insert(w).second) {
                    continue;
                }
                const int64_t total_blocks = ggml_nelements(w) / 32;
                if (n_expert <= 0 || total_blocks % n_expert != 0) {
                    continue;
                }
                const int64_t n_blocks = total_blocks / n_expert;
                if (n_blocks <= 0 || n_blocks > INT32_MAX || (size_t) w->nb[2] != (size_t) n_blocks * 17) {
                    continue;
                }
                const size_t row_bytes = (size_t) n_blocks * (size_t) bsz;
                const size_t off = (dev_host_bytes[g.id] + 255) & ~(size_t) 255;
                dev_host_bytes[g.id] = off + (size_t) n_cold * row_bytes;
                if (has_hot) {
                    dev_idx_tensors[g.id]++;
                }
                tasks.push_back({ g.id, (int32_t) il, w, n_expert, (int32_t) n_blocks, n_cold, row_bytes, off, idx });
            }
        }

        if (tasks.empty()) {
            LLAMA_LOG_WARN("%s: Hobbit cold tier requested (%s) but no eligible in-graph MXFP4 expert tensors found\n",
                __func__, hobbit_fmt_name(cold_fmt));
            return;
        }

        hobbit.host_bufs.resize(devices.size());
        hobbit.host_sizes.assign(devices.size(), 0);
        hobbit.dev_ctxs.resize(devices.size());
        hobbit.dev_bufs.resize(devices.size());

        std::vector<uint8_t *> dev_host_base(devices.size(), nullptr);
        for (size_t id = 0; id < devices.size(); ++id) {
            if (dev_host_bytes[id] == 0) {
                continue;
            }
            ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[id].backend));
            if (buft_host == nullptr) {
                LLAMA_LOG_WARN("%s: device %zu has no pinned host buffer type; disabling Hobbit cold tier\n", __func__, id);
                hobbit = {};
                return;
            }
            hobbit.host_bufs[id].reset(ggml_backend_buft_alloc_buffer(buft_host, dev_host_bytes[id]));
            if (!hobbit.host_bufs[id]) {
                LLAMA_LOG_WARN("%s: failed to allocate %.2f GiB pinned host buffer for Hobbit %s; falling back to lossless MXFP4\n",
                    __func__, dev_host_bytes[id] / (1024.0 * 1024.0 * 1024.0), hobbit_fmt_name(cold_fmt));
                hobbit = {};
                return;
            }
            hobbit.host_sizes[id] = dev_host_bytes[id];
            dev_host_base[id] = (uint8_t *) ggml_backend_buffer_get_base(hobbit.host_bufs[id].get());
            if (dev_idx_tensors[id] > 0) {
                hobbit.dev_ctxs[id] = init_ctx(dev_idx_tensors[id]);
            }
        }

        // Create device-side cold_idx tensors for layers using a hot-expert mask
        std::vector<ggml_tensor *> task_idx_t(tasks.size(), nullptr);
        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            const task & t = tasks[ti];
            if (!t.idx.empty()) {
                ggml_tensor * ci = ggml_new_tensor_1d(hobbit.dev_ctxs[t.id].get(), GGML_TYPE_I32, t.n_expert);
                ggml_format_name(ci, "moe_cache.hobbit_idx.%s", t.w->name);
                task_idx_t[ti] = ci;
            }
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            if (!hobbit.dev_ctxs[id]) {
                continue;
            }
            hobbit.dev_bufs[id] = llama_memory_bufs::alloc_buf(hobbit.dev_ctxs[id].get(), devices[id].buft, false, "Hobbit cold index");
            ggml_backend_buffer_set_usage(hobbit.dev_bufs[id].get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            if (task_idx_t[ti] != nullptr) {
                ggml_backend_tensor_set(task_idx_t[ti], tasks[ti].idx.data(), 0, ggml_nbytes(task_idx_t[ti]));
            }
        }

        // Verify backend supports cache_fill_dequant_cold before repacking
        {
            const task & t0 = tasks.front();
            const binding * bind0 = find_binding(t0.w, t0.il);
            if (bind0 == nullptr || bind0->cached == nullptr) {
                hobbit = {};
                return;
            }
            ggml_context_ptr probe = init_ctx(6);
            ggml_tensor * fills  = ggml_new_tensor_2d(probe.get(), GGML_TYPE_I32, 1, 4);
            ggml_tensor * args[2] = { bind0->cached, task_idx_t[0] };
            ggml_tensor * op = ggml_custom_inplace(probe.get(), fills, args, task_idx_t[0] ? 2 : 1, nullptr, 1,
                const_cast<char *>("ggml_internal_cache_fill"));
            const int64_t addr_hot  = (intptr_t) t0.w->data;
            const int64_t addr_cold = (intptr_t) (dev_host_base[t0.id] + t0.host_off);
            memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS + 0], &addr_hot, sizeof(addr_hot));
            op->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2;
            memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS + 3], &addr_cold, sizeof(addr_cold));
            op->op_params[GGML_INTERNAL_OP_PARAMS + 5] = cold_fmt;
            op->op_params[GGML_INTERNAL_OP_PARAMS + 6] = t0.n_blocks;
            op->op_params[GGML_INTERNAL_OP_PARAMS + 7] = 0;
            if (!ggml_backend_supports_op(devices[t0.id].backend, op)) {
                LLAMA_LOG_WARN("%s: backend does not support Hobbit cache_fill_dequant_cold (%s); falling back to lossless MXFP4\n",
                    __func__, hobbit_fmt_name(cold_fmt));
                hobbit = {};
                return;
            }
        }

        // Parallel CPU repack of cold experts directly from MXFP4 GGUF weights
        const auto t_start = std::chrono::steady_clock::now();
        std::atomic<size_t> next_task{0};
        const size_t n_workers = std::min<size_t>(tasks.size(), std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32));
        std::vector<std::thread> workers;
        workers.reserve(n_workers);
        for (size_t wi = 0; wi < n_workers; ++wi) {
            workers.emplace_back([&]() {
                while (true) {
                    const size_t ti = next_task.fetch_add(1);
                    if (ti >= tasks.size()) {
                        break;
                    }
                    const task & t = tasks[ti];
                    const uint8_t * src_base = (const uint8_t *) t.w->data;
                    uint8_t * dst_base = dev_host_base[t.id] + t.host_off;
                    for (int32_t e = 0; e < t.n_expert; ++e) {
                        const int32_t c_row = t.idx.empty() ? e : t.idx[e];
                        if (c_row < 0) {
                            continue;
                        }
                        hobbit_repack_expert_mxfp4(
                            src_base + (size_t) e * (size_t) t.n_blocks * 17,
                            dst_base + (size_t) c_row * t.row_bytes,
                            t.n_blocks, cold_fmt);
                    }
                }
            });
        }
        for (auto & th : workers) {
            th.join();
        }
        const double repack_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

        size_t total_bytes = 0;
        size_t total_cold = 0;
        size_t total_hot = 0;
        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            const task & t = tasks[ti];
            hobbit.entries.emplace(t.w, hobbit_entry{
                dev_host_base[t.id] + t.host_off, cold_fmt, t.n_blocks, task_idx_t[ti]
            });
            total_cold += (size_t) t.n_cold;
            total_hot  += (size_t) (t.n_expert - t.n_cold);
        }
        for (size_t sz : hobbit.host_sizes) {
            total_bytes += sz;
        }
        hobbit.fmt = cold_fmt;
        LLAMA_LOG_INFO("%s: Hobbit cold tier ready: fmt=%s, tensors=%zu, hot_lossless=%zu, cold_compact=%zu (%.2f GiB pinned, %.2fs repack, %.1f%% PCIe wire cut, hot_listed=%zu)\n",
            __func__, hobbit_fmt_name(cold_fmt), tasks.size(), total_hot, total_cold,
            total_bytes / (1024.0 * 1024.0 * 1024.0), repack_s,
            100.0 * (1.0 - (double) bsz / 17.0), n_hot_listed);
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    // share: once the cache is full, the device leaves the CPU share / Fiddler cold misses to the host as moe_cache_lru::plan does:
    //        they get zero slots, are in neither of the two planes of slots, and one more plane has these experts, -1 for the others
    // Packed optional sources: src[7] = carry (I32) or router_weights (F32); src[8] = router_weights (F32) if both share & soft are active.
    // Disjoint op_params layout:
    //   +5 bits 16..22 = cold_max_rows, 23..29 = cold_max_per_layer, 30 = cold_mode (W2 #3)
    //   +6 = cold_max_crf (IEEE-754 f32, W2 #3)
    //   +7 bits 0..23 = soft_tau_q (Q24 in [0, 2^23]), 24..31 = soft_min_k (W2 #4)
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids, bool share = false,
            ggml_tensor * router_weights = nullptr, float soft_tau = 0.0f, int32_t soft_min_k = 0) const {
        const bool soft = router_weights != nullptr && soft_tau > 0.0f;
        ggml_tensor * args[9] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay, nullptr, nullptr };
        int n_args = 7;
        if (share) {
            args[n_args++] = g.dev.carry;
        }
        if (soft) {
            args[n_args++] = router_weights;
        }
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), share ? 5 : 4, 1, 1, args, n_args, nullptr, 1,
            const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        uint32_t p5 = 0u;
        if (share) {
            if (cold.enabled && cpu_share == 0.0f) {
                const int32_t dual_pack = cold.dual_frac_q > 0
                    ? ((cold.dual_wide_tokens << 24) | (cold.dual_burst_min << 16) | (cold.dual_min_cpu << 8) | cold.dual_frac_q)
                    : 0;
                res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = dual_pack;
                res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = n_zero;
                p5 = (1u << 30) | (((uint32_t) cold.max_rows & 0x7fu) << 16) | (((uint32_t) cold.max_per_layer & 0x7fu) << 23);
                memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS + 6], &cold.max_crf, sizeof(float));
            } else {
                res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) cpu_share_q;
                res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = n_zero;
                res->op_params[GGML_INTERNAL_OP_PARAMS + 6] = 0;
            }
        } else {
            res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = 0;
            res->op_params[GGML_INTERNAL_OP_PARAMS + 6] = 0;
        }
        res->op_params[GGML_INTERNAL_OP_PARAMS + 5] = (int32_t) p5;
        if (soft) {
            const uint32_t tau_q = (uint32_t) std::clamp<int64_t>(std::llround((double) soft_tau * 16777216.0), 0, 1ll << 23);
            const uint32_t p7 = (tau_q & 0x00ffffffu) | (((uint32_t) soft_min_k & 0xffu) << 24);
            res->op_params[GGML_INTERNAL_OP_PARAMS + 7] = (int32_t) p7;
        } else {
            res->op_params[GGML_INTERNAL_OP_PARAMS + 7] = 0;
        }
        return res;
    }

    // Renormalize kept expert router weights after AdapMoE Soft Top-K marks dropped cold misses as -1 in assign plane 0.
    // Depends on assign (not filled), so it runs concurrently with cache_fill H2D transfers.
    ggml_tensor * build_soft_renorm(ggml_context * ctx, ggml_tensor * router_weights, ggml_tensor * assign, ggml_tensor * sparse_ids = nullptr) const {
        ggml_tensor * args[] = { router_weights, assign, sparse_ids };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_F32, router_weights->ne[0], router_weights->ne[1], router_weights->ne[2], router_weights->ne[3],
            args, sparse_ids != nullptr ? 3 : 2, nullptr, 1, const_cast<char *>("ggml_internal_cache_soft_renorm"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) router_weights->ne[1]; // n_used
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) router_weights->ne[2]; // n_tokens
        return res;
    }

    ggml_tensor * build_cold_call(ggml_context * ctx, int32_t pil, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input) const {
        ggml_tensor * args[] = { host_ids, selected, input };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, 2, 1, 1, 1, args, 3, nullptr, 1, const_cast<char *>("ggml_internal_cold_call"));
        const int64_t addr[2] = { (intptr_t) hp.base, (intptr_t) hp.dev_seq_ptr };
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = pil;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 5] = (int32_t) selected->ne[0];
        res->op_params[GGML_INTERNAL_OP_PARAMS + 6] = (int32_t) selected->ne[1];
        res->op_params[GGML_INTERNAL_OP_PARAMS + 7] = hp.cold_max_tok > 0
            ? hp.cold_max_tok
            : (int32_t) std::min<int64_t>(configured_max_in_graph(), 64);
        if (hetero.on) {
            res->op_params[GGML_INTERNAL_OP_PARAMS + 7] |= 1 << 16; // store the time of the request, see build_cold_add
        }
        return res;
    }

    ggml_tensor * build_cold_add(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * ticket, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input) const {
        ggml_tensor * args[] = { ticket, host_ids, selected, input };
        ggml_tensor * res = ggml_custom_inplace(ctx, experts, args, 4, nullptr, 1, const_cast<char *>("ggml_internal_cold_add"));
        const int64_t addr[2] = { (intptr_t) hp.base, hp.base != nullptr ? (intptr_t) (hp.base + hp.off_result) : 0 };
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = env_int_clamped("LLAMA_CHONK_CPU_COLD_TIMEOUT_MS", 1500, 100, 1800); // ms TDR guard timeout
        if (hetero.on && hp.dev_seq_ptr != nullptr) {
            const int64_t t_call = (intptr_t) (hp.dev_seq_ptr + 2); // report the times of the request, see hetero_observe
            memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS + 6], &t_call, sizeof(t_call));
        }
        return res;
    }

    void stop_cold_pool() {
        if (hp.base != nullptr && hp.cold_ok) {
            auto * ctrl = (moe_cache_cold_ctrl *) hp.base;
            moe_cold_store_release(&ctrl->abort, 1u);
        }
        hp.cold_stop.store(true, std::memory_order_release);
        for (auto & t : hp.cold_threads) {
            if (t.joinable()) {
                t.join();
            }
        }
        hp.cold_threads.clear();
        hp.cold_ok = false;
        if (hp.relu2_views) {
            LLAMA_LOG_INFO("%s: sparse ffn_down: %zu of %zu cold experts sparse, %zu too dense, %zu of at most %zu views built\n", __func__,
                hp.relu2_sparse.load(), hp.cold_experts.load(), hp.relu2_dense.load(), hp.relu2_views->size(), hp.relu2_views->capacity());
            hp.relu2_views.reset();
        }
    }

    void run_cold_up_work(uint32_t seq) {
        const uint32_t n_tasks = (uint32_t) hp.job_n_tasks;
        const uint32_t n_blk   = hp.job_n_up_blk;
        const uint32_t total   = hp.job_up_chunks;
        if (total > 0) {
            const layer & l = layers[hp.job_il];
            const ggml_tensor * w_up = l.experts[0];
            const int64_t n_in  = hp.cold_n_in;
            const size_t  nb1   = w_up->nb[1];
            const size_t  nb2   = w_up->nb[2];
            const float   clamp = cold_relu_clamp;
            const float   inv_c = clamp > 0.0f ? 1.0f / clamp : 0.0f;
            float tmp[256];

            for (;;) {
                const uint32_t c = hp.up_next.fetch_add(1u, std::memory_order_relaxed);
                if (c >= total) {
                    break;
                }
                const uint32_t ti = c / n_blk;
                const uint32_t bi = c % n_blk;
                if (ti >= n_tasks) {
                    continue;
                }
                const auto & task = hp.job_tasks[ti];
                const char * w_exp = (const char *) w_up->data + (size_t) task.expert * nb2;
                if (hp.cold_a03_avx512) {
                    const int32_t row0 = (int32_t) bi * hp.job_up_step;
                    const int32_t row1 = std::min<int32_t>(row0 + hp.job_up_step, (int32_t) hp.cold_n_ff);
                    const float * inp_base = (const float *) (hp.base + hp.cold_off_inp);
                    const int32_t n_occ = task.occ_count;
                    const float * x_ptrs[64];
                    float       * h_ptrs[64];
                    int32_t base_oi = 0;
                    while (base_oi < n_occ) {
                        const int32_t cnt = std::min<int32_t>(64, n_occ - base_oi);
                        for (int32_t j = 0; j < cnt; ++j) {
                            const int32_t occ_idx = task.occ_begin + base_oi + j;
                            const auto & occ = hp.job_occs[occ_idx];
                            x_ptrs[j] = inp_base + (size_t) occ.tok * (size_t) n_in;
                            h_ptrs[j] = hp.job_hfp32.data() + (size_t) occ_idx * (size_t) hp.cold_n_ff;
                        }
                        chonk_a03_cold_up_chunk((const uint8_t *) w_exp, nb1, row0, row1,
                            (int32_t) n_in, clamp, cnt, x_ptrs, h_ptrs);
                        base_oi += cnt;
                    }
                    continue;
                }
                const int32_t row0 = (int32_t) bi * hp.q8_width;
                for (int32_t oi = 0; oi < task.occ_count; ++oi) {
                    const int32_t occ_idx = task.occ_begin + oi;
                    const auto & occ = hp.job_occs[occ_idx];
                    const void * qx = hp.job_qx.data() + (size_t) occ.tok * hp.q_x_stride;
                    for (int j = 0; j < hp.q8_width; ++j) {
                        float val = 0.0f;
                        const char * row = w_exp + (size_t) (row0 + j) * nb1;
                        if (cold.q81) {
                            val = chonk_mxfp4_q8_1_dot(row, qx, n_in);
                        } else {
                            hp.traits_weight->vec_dot((int) n_in, &val, 0, row, 0, qx, 0, 1);
                        }
                        if (val <= 0.0f) {
                            tmp[j] = 0.0f;
                        } else {
                            if (clamp > 0.0f) {
                                val = std::tanh(val * inv_c) * clamp;
                            }
                            tmp[j] = val * val;
                        }
                    }
                    uint8_t * h_dst = hp.job_hq8.data() + (size_t) occ_idx * hp.h_q8_stride + (size_t) bi * hp.q8_blk_bytes;
                    if (cold.q81) {
                        chonk_q8_1_quantize_row(tmp, h_dst, hp.q8_width);
                    } else {
                        hp.traits_q8->from_float(tmp, h_dst, hp.q8_width);
                    }
                }
            }
        }

        // Always advance the phase barrier even if total == 0 so workers cannot deadlock in run_cold_dn_work.
        const uint32_t nw = (uint32_t) hp.cold_threads.size();
        if (hp.up_done.fetch_add(1u, std::memory_order_acq_rel) + 1u == nw) {
            hp.phase_down.store(seq, std::memory_order_release);
        }
    }

    void run_cold_dn_work(uint32_t seq) {
        while (hp.phase_down.load(std::memory_order_acquire) != seq) {
            if (hp.cold_stop.load(std::memory_order_relaxed)) {
                return;
            }
            moe_cold_cpu_relax();
        }
        const uint32_t n_tasks = (uint32_t) hp.job_n_tasks;
        const uint32_t n_chunks_per_task = (hp.job_n_dn_rows + 15u) / 16u;
        const uint32_t total = hp.job_dn_chunks;
        if (total > 0 && n_chunks_per_task > 0) {
            const layer & l = layers[hp.job_il];
            const ggml_tensor * w_dn = l.experts[1];
            const int64_t n_ff  = hp.cold_n_ff;
            const int64_t n_out = hp.cold_n_out;
            const size_t  nb1   = w_dn->nb[1];
            const size_t  nb2   = w_dn->nb[2];
            float * res_base = (float *) (hp.base + hp.off_result);
            uint32_t pairs_ti = UINT32_MAX; // the task of pairs
            int32_t  n_pairs  = 0;
            uint16_t pairs[CHONK_RELU2_MAX_FF / 2];

            for (;;) {
                const uint32_t c = hp.dn_next.fetch_add(1u, std::memory_order_relaxed);
                if (c >= total) {
                    break;
                }
                const uint32_t ti = c / n_chunks_per_task;
                const uint32_t ci = c % n_chunks_per_task;
                if (ti >= n_tasks) {
                    continue;
                }
                const auto & task = hp.job_tasks[ti];
                const char * w_exp = (const char *) w_dn->data + (size_t) task.expert * nb2;
                const int32_t row0 = (int32_t) ci * 16;
                const int32_t row1 = std::min<int32_t>(row0 + 16, (int32_t) n_out);
                if (task.view != nullptr) {
                    const float * h = hp.job_hfp32.data() + (size_t) task.occ_begin * (size_t) n_ff;
                    if (pairs_ti != ti) {
                        pairs_ti = ti;
                        n_pairs  = chonk_relu2_scan(h, (int32_t) n_ff, pairs);
                    }
                    const bool sparse = chonk_relu2_sparse_pays(n_pairs, (int32_t) n_ff);
                    if (ci == 0) {
                        (sparse ? hp.relu2_sparse : hp.relu2_dense).fetch_add(1u, std::memory_order_relaxed);
                    }
                    if (sparse) {
                        if (row0 % CHONK_RELU2_ROW_STEP == 0) { // the chunks between have nothing left to do
                            const auto & occ = hp.job_occs[task.occ_begin];
                            chonk_relu2_dn_chunk(task.view, (int32_t) n_out, row0, std::min<int32_t>(row0 + CHONK_RELU2_ROW_STEP, (int32_t) n_out),
                                h, pairs, n_pairs, res_base + ((size_t) occ.tok * (size_t) hp.job_n_used + (size_t) occ.slot_k) * (size_t) n_out);
                        }
                        continue;
                    }
                }
                if (hp.cold_a03_avx512) {
                    const int32_t n_occ = task.occ_count;
                    const float * h_ptrs[64];
                    float       * out_ptrs[64];
                    int32_t base_oi = 0;
                    while (base_oi < n_occ) {
                        const int32_t cnt = std::min<int32_t>(64, n_occ - base_oi);
                        for (int32_t j = 0; j < cnt; ++j) {
                            const int32_t occ_idx = task.occ_begin + base_oi + j;
                            const auto & occ = hp.job_occs[occ_idx];
                            h_ptrs[j]   = hp.job_hfp32.data() + (size_t) occ_idx * (size_t) n_ff;
                            out_ptrs[j] = res_base + ((size_t) occ.tok * (size_t) hp.job_n_used + (size_t) occ.slot_k) * (size_t) n_out;
                        }
                        chonk_a03_cold_dn_chunk((const uint8_t *) w_exp, nb1, row0, row1,
                            (int32_t) n_ff, cnt, h_ptrs, out_ptrs);
                        base_oi += cnt;
                    }
                    continue;
                }
                for (int32_t oi = 0; oi < task.occ_count; ++oi) {
                    const int32_t occ_idx = task.occ_begin + oi;
                    const auto & occ = hp.job_occs[occ_idx];
                    const void * h_q8 = hp.job_hq8.data() + (size_t) occ_idx * hp.h_q8_stride;
                    float * out = res_base + ((size_t) occ.tok * (size_t) hp.job_n_used + (size_t) occ.slot_k) * (size_t) n_out;
                    for (int32_t r = row0; r < row1; ++r) {
                        const char * row = w_exp + (size_t) r * nb1;
                        if (cold.q81) {
                            out[r] = chonk_mxfp4_q8_1_dot(row, h_q8, n_ff);
                        } else {
                            hp.traits_weight->vec_dot((int) n_ff, &out[r], 0, row, 0, h_q8, 0, 1);
                        }
                    }
                }
            }
        }

        hp.dn_done.fetch_add(1u, std::memory_order_acq_rel);
    }

    void cold_worker_loop(int worker_idx, int cpu_id) {
        if (cold.pin && cpu_id >= 0) {
            moe_cold_pin_thread_to_cpu(cpu_id);
        }
        int64_t start_us = 0;
        uint32_t last_seq = 0u;
        const int64_t spin_iters = (int64_t) std::max<int32_t>(1, cold.spin_us) * 20;

        while (!hp.cold_stop.load(std::memory_order_acquire)) {
            uint32_t seq = 0u;
            if (worker_idx == 0) {
                auto * ctrl = (moe_cache_cold_ctrl *) hp.base;
                int64_t spins = 0;
                int64_t idle_since = 0;
                for (;;) {
                    if (hp.cold_stop.load(std::memory_order_relaxed)) {
                        return;
                    }
                    const uint32_t rseq = moe_cold_load_acquire(&ctrl->req_seq);
                    if (rseq != last_seq) {
                        seq = rseq;
                        break;
                    }
                    moe_cold_idle_wait(spins, spin_iters, idle_since);
                }

                if (hetero.on) {
                    hetero_observe(*ctrl);
                }

                // Coordinator: pack distinct cold experts and quantize only active input tokens
                const int32_t il       = (int32_t) ctrl->il;
                const int32_t n_tokens = (int32_t) ctrl->n_tokens;
                const int32_t n_used   = (int32_t) ctrl->n_used;
                if (ctrl->count == 0u || il < 0 || (size_t) il >= layers.size() || !layers[il].direct_cold ||
                        n_tokens < 1 || n_tokens > hp.cold_max_tok || n_used < 1 || n_used > n_expert_used) {
                    last_seq = seq;
                    moe_cold_store_release(&ctrl->done_seq, seq);
                    continue;
                }
                const int32_t * hids   = (const int32_t *) (hp.base + hp.cold_off_hids);
                const float   * inp    = (const float *)   (hp.base + hp.cold_off_inp);

                if (chonk_profile || hetero.on) {
                    start_us = ggml_time_us();
                }
                // Before publishing the epoch, prove even an all-distinct request
                // fits the storage reserved at pool construction. Never drop work.
                const size_t nt = (size_t) n_tokens;
                const size_t ids = nt * (size_t) n_used;
                GGML_ASSERT(ids <= hp.job_tasks.capacity() && ids <= hp.job_occs.capacity() &&
                            nt <= hp.job_tok_list.capacity() && nt <= hp.job_tok_seen.size() &&
                            nt * hp.q_x_stride <= hp.job_qx.size() && ids * hp.h_q8_stride <= hp.job_hq8.size());
                hp.job_tasks.clear();
                hp.job_occs.clear();
                hp.job_tok_list.clear();
                std::fill_n(hp.job_tok_seen.begin(), nt, uint8_t(0));
                const int32_t map_sz = (int32_t) hp.job_exp_map.size();
                for (int32_t t = 0; t < n_tokens; ++t) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        const int32_t e = hids[t * n_used + k];
                        if (e < 0) {
                            continue;
                        }
                        if (!hp.job_tok_seen[t]) {
                            hp.job_tok_seen[t] = 1;
                            hp.job_tok_list.push_back(t);
                        }
                        if (e < map_sz) {
                            int32_t & idx = hp.job_exp_map[e];
                            if (idx < 0) {
                                idx = (int32_t) hp.job_tasks.size();
                                hp.job_tasks.push_back({ e, 0, 1 });
                            } else {
                                hp.job_tasks[idx].occ_count++;
                            }
                        } else {
                            auto it = std::find_if(hp.job_tasks.begin(), hp.job_tasks.end(),
                                [&](const host_part::cold_task & tk) { return tk.expert == e; });
                            if (it == hp.job_tasks.end()) {
                                hp.job_tasks.push_back({ e, 0, 1 });
                            } else {
                                it->occ_count++;
                            }
                        }
                    }
                }
                if (hp.job_tasks.empty()) {
                    last_seq = seq;
                    moe_cold_store_release(&ctrl->done_seq, seq);
                    continue;
                }
                int32_t cursor = 0;
                for (auto & tk : hp.job_tasks) {
                    tk.occ_begin = cursor;
                    cursor += tk.occ_count;
                    tk.occ_count = 0;
                }
                hp.job_occs.resize(cursor);
                for (int32_t t = 0; t < n_tokens; ++t) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        const int32_t e = hids[t * n_used + k];
                        if (e < 0) {
                            continue;
                        }
                        if (e < map_sz) {
                            auto & tk = hp.job_tasks[hp.job_exp_map[e]];
                            hp.job_occs[tk.occ_begin + tk.occ_count++] = { t, k };
                        } else {
                            auto it = std::find_if(hp.job_tasks.begin(), hp.job_tasks.end(),
                                [&](const host_part::cold_task & tk) { return tk.expert == e; });
                            hp.job_occs[it->occ_begin + it->occ_count++] = { t, k };
                        }
                    }
                }
                for (const auto & tk : hp.job_tasks) {
                    if (tk.expert >= 0 && tk.expert < map_sz) {
                        hp.job_exp_map[tk.expert] = -1;
                    }
                }
                if (hp.relu2_views) {
                    const ggml_tensor * w_dn = layers[il].experts[1];
                    for (auto & tk : hp.job_tasks) {
                        if (tk.occ_count == 1) {
                            tk.view = hp.relu2_views->get((size_t) il * (size_t) map_sz + (size_t) tk.expert,
                                (const uint8_t *) w_dn->data + (size_t) tk.expert * w_dn->nb[2]);
                        }
                    }
                }
                if (!hp.cold_a03_avx512) {
                    for (int32_t t : hp.job_tok_list) {
                        const float * x = inp + (size_t) t * hp.cold_n_in;
                        auto * qx = hp.job_qx.data() + (size_t) t * hp.q_x_stride;
                        if (cold.q81) {
                            chonk_q8_1_quantize_row(x, qx, hp.cold_n_in);
                        } else {
                            hp.traits_q8->from_float(x, qx, hp.cold_n_in);
                        }
                    }
                }

                hp.job_il        = il;
                hp.job_n_used    = n_used;
                hp.job_n_tokens  = n_tokens;
                hp.job_n_tasks   = (int32_t) hp.job_tasks.size();
                if (hp.cold_a03_avx512) {
                    hp.job_up_step  = hp.job_n_tasks <= 2 ? 64 : 128;
                    hp.job_n_up_blk = (uint32_t) ((hp.cold_n_ff + hp.job_up_step - 1) / hp.job_up_step);
                } else {
                    hp.job_up_step  = hp.q8_width;
                    hp.job_n_up_blk = (uint32_t) (hp.cold_n_ff / hp.q8_width);
                }
                hp.job_up_chunks = (uint32_t) hp.job_n_tasks * hp.job_n_up_blk;
                hp.job_n_dn_rows = (uint32_t) hp.cold_n_out;
                hp.job_dn_chunks = (uint32_t) hp.job_n_tasks * ((hp.job_n_dn_rows + 15u) / 16u);
                hp.up_next.store(0u, std::memory_order_relaxed);
                hp.dn_next.store(0u, std::memory_order_relaxed);
                hp.up_done.store(0u, std::memory_order_relaxed);
                hp.dn_done.store(0u, std::memory_order_relaxed);
                hp.cold_calls.fetch_add(1u, std::memory_order_relaxed);
                hp.cold_experts.fetch_add((size_t) hp.job_n_tasks, std::memory_order_relaxed);
                hp.n_cpu.fetch_add((size_t) hp.job_n_tasks, std::memory_order_relaxed);
                if (hetero.on) {
                    hetero.n_single.fetch_add((size_t) std::count_if(hp.job_tasks.begin(), hp.job_tasks.end(),
                        [](const host_part::cold_task & tk) { return tk.occ_count == 1; }), std::memory_order_relaxed);
                }
                hp.job_epoch.store(seq, std::memory_order_release);
            } else {
                int64_t spins = 0;
                int64_t idle_since = 0;
                for (;;) {
                    if (hp.cold_stop.load(std::memory_order_relaxed)) {
                        return;
                    }
                    const uint32_t ep = hp.job_epoch.load(std::memory_order_acquire);
                    if (ep != last_seq) {
                        seq = ep;
                        break;
                    }
                    moe_cold_idle_wait(spins, spin_iters, idle_since);
                }
            }

            last_seq = seq;
            run_cold_up_work(seq);
            run_cold_dn_work(seq);
            if (worker_idx == 0) {
                const uint32_t nw = (uint32_t) hp.cold_threads.size();
                while (hp.dn_done.load(std::memory_order_acquire) < nw) {
                    if (hp.cold_stop.load(std::memory_order_relaxed)) {
                        return;
                    }
                    moe_cold_cpu_relax();
                }
                hp.up_done.store(0u, std::memory_order_relaxed);
                hp.dn_done.store(0u, std::memory_order_relaxed);
                if (chonk_profile) {
                    cold_direct_us[hp.job_il] += (uint64_t) (ggml_time_us() - start_us);
                }
                if (hetero.on) {
                    hetero.last_seq    = seq;
                    hetero.last_cpu_us = (float) (ggml_time_us() - start_us);
                }
                auto * ctrl = (moe_cache_cold_ctrl *) hp.base;
                moe_cold_store_release(&ctrl->done_seq, seq);
            }
        }
    }

    // the device copies the misses left to the host, the selected experts and the input of the experts to the host memory, then calls serve() for p
    // the result is the number of experts of host_ids, a node that takes it follows the return of serve()
    ggml_tensor * build_host_call(ggml_context * ctx, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input, const host_part::part * p) const {
        ggml_tensor * args[] = { host_ids, selected, input };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, nullptr, 1, const_cast<char *>("ggml_internal_host_call"));
        const int64_t addr[3] = { (intptr_t) hp.base, hp.base != nullptr ? (intptr_t) &serve_fn : 0, (intptr_t) p };
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], addr, sizeof(addr));
        return res;
    }

    // experts plus the rows of the experts of host_ids that serve() left in the host memory, in place
    // the other arguments of the call are passed along, so that they are not overwritten before serve() has them
    ggml_tensor * build_host_add(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * ticket, ggml_tensor * host_ids, ggml_tensor * selected, ggml_tensor * input) const {
        ggml_tensor * args[] = { ticket, host_ids, selected, input };
        ggml_tensor * res = ggml_custom_inplace(ctx, experts, args, 4, nullptr, 1, const_cast<char *>("ggml_internal_host_add"));
        const int64_t addr = hp.base != nullptr ? (intptr_t) (hp.base + hp.off_result) : 0;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        return res;
    }

    // the host memory and the CPU backend of the host part, if the cached layers are on one device that calls serve(): one call at a time
    bool init_host_part(bool no_alloc) {
        int32_t id = -1;
        for (const group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            if (id >= 0 && g.id != id) {
                return false;
            }
            id = g.id;
        }
        if (id < 0) {
            return false;
        }
        ggml_backend_t backend = devices[id].backend;
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_reg_t cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
        if (buft_host == nullptr || cpu_reg == nullptr) {
            return false;
        }
        hp.threadpool_new  = (decltype(ggml_threadpool_new) *)             ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_new");
        hp.threadpool_free = (decltype(ggml_threadpool_free) *)            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_free");
        hp.set_threadpool  = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_threadpool");
        hp.set_n_threads   = (ggml_backend_set_n_threads_t)                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads");
        if (hp.threadpool_new == nullptr || hp.threadpool_free == nullptr || hp.set_threadpool == nullptr || hp.set_n_threads == nullptr) {
            return false;
        }

        // Check eligibility for Fiddler zero-callback doorbell direct MXFP4 execution
        bool try_cold_doorbell = cold.enabled && cold.doorbell && cold.direct && cpu_share == 0.0f;
        if (try_cold_doorbell) {
            auto * get_traits_fn = (const struct ggml_type_traits_cpu * (*)(enum ggml_type))
                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_get_type_traits_cpu");
            ggml_type wt = GGML_TYPE_MXFP4;
            if (iq_direct && !groups.empty() && !groups.front().ref.empty()) {
                const auto t = groups.front().ref.front()->type;
                if (t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ3_S) wt = t;
            }
            const auto qt = cold.q81 ? GGML_TYPE_Q8_1 : wt == GGML_TYPE_MXFP4 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
            const int width = (int) ggml_blck_size(qt);
            const auto * t_mx = get_traits_fn ? get_traits_fn(wt) : nullptr;
            const auto * t_q8 = (t_mx && t_mx->vec_dot && t_mx->vec_dot_type == qt) ? get_traits_fn(qt) : nullptr;
            int64_t n_in_c = 0, n_ff_c = 0, n_out_c = 0;
            bool all_direct = cold.q81 ? wt == GGML_TYPE_MXFP4 : t_mx && t_q8 && t_q8->from_float;
            for (size_t il = 0; il < layers.size() && all_direct; ++il) {
                layer & l = layers[il];
                if (l.ig < 0) {
                    continue;
                }
                const group & g = groups[l.ig];
                const bool has_scales = std::any_of(g.scale_rows.begin(), g.scale_rows.end(),
                    [](const auto & sr) { return sr[0] > 0 || sr[1] > 0; });
                if (l.experts.size() != 2 || has_scales || (wt != GGML_TYPE_MXFP4 && g.n_scalar) ||
                        l.experts[0]->type != wt || l.experts[1]->type != wt ||
                        !ggml_is_contiguous(l.experts[0]) || !ggml_is_contiguous(l.experts[1]) ||
                        l.experts[0]->ne[0] % width != 0 || l.experts[0]->ne[1] % width != 0 ||
                        l.experts[1]->ne[0] != l.experts[0]->ne[1] || l.experts[1]->ne[1] != l.experts[0]->ne[0]) {
                    all_direct = false;
                    break;
                }
                if (n_in_c != 0 && (l.experts[0]->ne[0] != n_in_c || l.experts[0]->ne[1] != n_ff_c || l.experts[1]->ne[1] != n_out_c)) {
                    all_direct = false;
                    break;
                }
                l.direct_cold = true;
                n_in_c  = l.experts[0]->ne[0];
                n_ff_c  = l.experts[0]->ne[1];
                n_out_c = l.experts[1]->ne[1];
            }
            if (all_direct && n_in_c > 0 && n_ff_c > 0 && n_out_c > 0) {
                const int32_t max_tok = (int32_t) std::min<int64_t>(configured_max_in_graph(), 64);
                const size_t size_ids = GGML_PAD((size_t) n_expert_used * max_tok * sizeof(int32_t), 64);
                const size_t off_hids = sizeof(moe_cache_cold_ctrl);
                const size_t off_sel  = off_hids + size_ids;
                const size_t off_inp  = off_sel  + size_ids;
                const size_t off_res  = off_inp  + GGML_PAD((size_t) n_in_c * max_tok * sizeof(float), 64);
                const size_t total_sz = off_res  + GGML_PAD((size_t) n_out_c * n_expert_used * max_tok * sizeof(float), 64);

                ggml_backend_buffer_ptr cbuf;
                ggml_backend_buffer_ptr sbuf;
                uint8_t  * cbase = nullptr;
                uint32_t * sptr  = nullptr;
                if (!no_alloc) {
                    cbuf.reset(ggml_backend_buft_alloc_buffer(buft_host, total_sz));
                    sbuf.reset(ggml_backend_buft_alloc_buffer(devices[id].buft, 64));
                    if (cbuf && sbuf) {
                        cbase = (uint8_t *) ggml_backend_buffer_get_base(cbuf.get());
                        sptr  = (uint32_t *) ggml_backend_buffer_get_base(sbuf.get());
                        memset(cbase, 0, total_sz);
                        ggml_backend_buffer_clear(sbuf.get(), 0);
                    }
                }
                hp.base         = cbase;
                hp.dev_seq_ptr  = sptr;
                hp.off_result   = off_res;
                hp.cold_max_tok = max_tok;
                ggml_init_params ptest = { 8 * ggml_tensor_overhead(), nullptr, true };
                ggml_context_ptr ctest(ggml_init(ptest));
                ggml_tensor * t_ids = ctest ? ggml_new_tensor_2d(ctest.get(), GGML_TYPE_I32, n_expert_used, 1) : nullptr;
                ggml_tensor * t_inp = ctest ? ggml_new_tensor_3d(ctest.get(), GGML_TYPE_F32, n_in_c, 1, 1) : nullptr;
                ggml_tensor * t_exp = ctest ? ggml_new_tensor_3d(ctest.get(), GGML_TYPE_F32, n_out_c, n_expert_used, 1) : nullptr;
                ggml_tensor * t_cc  = ctest ? build_cold_call(ctest.get(), 0, t_ids, t_ids, t_inp) : nullptr;
                const bool ops_ok = ctest && ggml_backend_supports_op(backend, t_cc) &&
                    ggml_backend_supports_op(backend, build_cold_add(ctest.get(), t_exp, t_cc, t_ids, t_ids, t_inp));
                if (ops_ok && (no_alloc || (cbuf && sbuf))) {
                    hp.buf           = std::move(cbuf);
                    hp.dev_seq_buf   = std::move(sbuf);
                    hp.size          = total_sz;
                    hp.cold_off_hids = off_hids;
                    hp.cold_off_sel  = off_sel;
                    hp.cold_off_inp  = off_inp;
                    hp.cold_max_tok  = max_tok;
                    hp.cold_n_in     = n_in_c;
                    hp.cold_n_ff     = n_ff_c;
                    hp.cold_n_out    = n_out_c;
                    hp.traits_weight     = t_mx;
                    hp.traits_q8     = t_q8;
                    hp.q8_width      = width;
                    hp.q8_blk_bytes  = ggml_row_size(qt, width);
                    hp.q_x_stride    = ggml_row_size(qt, n_in_c);
                    hp.h_q8_stride   = ggml_row_size(qt, n_ff_c);
                    hp.id            = id;
                    hp.ok            = true;
                    hp.cold_ok       = true;
                    if (!no_alloc) {
                        const int32_t max_w = cold.threads > 0 ? cold.threads : 16;
                        const std::vector<int> cpus = moe_cold_pick_physical_cpus(max_w);
                        hp.cold_a03_avx512 = !cold.q81 && enabled("CHONK_A03_AVX512_COLD") && wt == GGML_TYPE_MXFP4 &&
                            (hp.cold_n_in % 32 == 0) && (hp.cold_n_ff % 32 == 0) && chonk_a03_avx512_available();
                        hp.job_qx.resize((size_t) max_tok * hp.q_x_stride);
                        hp.job_hq8.resize((size_t) n_expert_used * max_tok * hp.h_q8_stride);
                        if (hp.cold_a03_avx512) {
                            hp.job_hfp32.resize((size_t) n_expert_used * (size_t) max_tok * (size_t) hp.cold_n_ff);
                        }
                        hp.job_tasks.reserve((size_t) n_expert_used * max_tok);
                        hp.job_occs.reserve((size_t) n_expert_used * max_tok);
                        int64_t max_exp = 512;
                        for (const layer & l : layers) {
                            if (l.direct_cold && !l.experts.empty()) {
                                max_exp = std::max<int64_t>(max_exp, l.experts[0]->ne[2]);
                            }
                        }
                        hp.job_exp_map.assign((size_t) max_exp, -1);
                        if (enabled("CHONK_CPU_SPARSE_DOWN")) {
                            const int64_t view_bytes = (int64_t) chonk_relu2_view_bytes((int32_t) n_ff_c, (int32_t) n_out_c);
                            const int32_t max_mb = env_int_clamped("CHONK_CPU_SPARSE_DOWN_MB", 2048, 1, 1024*1024);
                            if (!hp.cold_a03_avx512 || n_out_c % 16 != 0 || n_ff_c > CHONK_RELU2_MAX_FF) {
                                LLAMA_LOG_WARN("%s: CHONK_CPU_SPARSE_DOWN=1 needs the FP32 cold path (CHONK_A03_AVX512_COLD=1 without LLAMA_CHONK_CPU_COLD_Q8_1=1), staying dense\n", __func__);
                            } else {
                                const layer & l = *std::find_if(layers.begin(), layers.end(), [](const layer & l) { return l.direct_cold; });
                                hp.relu2_views = std::make_unique<chonk_relu2_views>((int32_t) n_ff_c, (int32_t) n_out_c, l.experts[1]->nb[1],
                                    layers.size() * (size_t) max_exp, (size_t) max_mb << 20);
                                LLAMA_LOG_INFO("%s: sparse ffn_down for single-row cold misses: up to %zu views of %.2f MiB, %d MiB of extra host memory\n",
                                    __func__, hp.relu2_views->capacity(), (double) view_bytes / (1 << 20), max_mb);
                            }
                        }
                        hp.job_tok_seen.resize((size_t) max_tok);
                        hp.job_tok_list.reserve((size_t) max_tok);
                        if (chonk_profile) {
                            cold_direct_us.resize(layers.size());
                        }
                        hp.cold_stop.store(false, std::memory_order_relaxed);
                        for (size_t wi = 0; wi < cpus.size(); ++wi) {
                            hp.cold_threads.emplace_back([this, wi, cpu_id = cpus[wi]] { cold_worker_loop((int) wi, cpu_id); });
                        }
                        LLAMA_LOG_INFO("%s: Fiddler cold-miss doorbell active: r<=%d, crf<=%.2f, K<=%d/layer, %zu pinned workers, direct %s%s%s\n",
                            __func__, cold.max_rows, cold.max_crf, cold.max_per_layer, cpus.size(), ggml_type_name(wt),
                            cold.q81 ? " (Q8_1-matched)" : hp.cold_a03_avx512 ? " (A03 FP32 multi-token)" : "",
                            cold.dual_frac_q > 0 ? format(" [dual_pipe frac=%d/256 min=%d burst=%d wide=%d]", cold.dual_frac_q, cold.dual_min_cpu, cold.dual_burst_min, cold.dual_wide_tokens).c_str() : "");
                    }
                    return true;
                }
                hp.base        = nullptr;
                hp.dev_seq_ptr = nullptr;
            }
            if (cold.q81) {
                LLAMA_LOG_WARN("%s: Q8_1 doorbell unavailable, leaving cold misses on device\n", __func__);
                return false;
            }
            LLAMA_LOG_WARN("%s: Fiddler direct cold-miss doorbell unavailable for this model/backend, falling back to host_func\n", __func__);
            for (layer & l : layers) {
                l.direct_cold = false;
            }
            cold.doorbell = false;
        }

        int64_t n_in  = 0;
        int64_t n_out = 0;
        for (const layer & l : layers) {
            if (l.ig >= 0) {
                n_in  = std::max(n_in,  l.experts.front()->ne[0]);
                n_out = std::max(n_out, l.experts.back()->ne[1]);
            }
        }

        // the count, then from byte 64 on the misses left to the host, the selected experts and the input of a layer, then the result
        const size_t size_ids = GGML_PAD(n_expert_used*max_in_graph*sizeof(int32_t), 64);
        hp.off_result = 64 + 2*size_ids + GGML_PAD(n_in*max_in_graph*sizeof(float), 64);
        hp.size       = hp.off_result + GGML_PAD(n_out*n_expert_used*max_in_graph*sizeof(float), 64);

        if (!no_alloc) {
            hp.buf.reset(ggml_backend_buft_alloc_buffer(buft_host, hp.size));
            hp.backend.reset(ggml_backend_dev_init(cpu_dev, nullptr));
            if (!hp.buf || !hp.backend) {
                hp.buf.reset();
                hp.backend.reset();
                return false;
            }
            hp.base = (uint8_t *) ggml_backend_buffer_get_base(hp.buf.get());
            memset(hp.base, 0, hp.size);
            hp.buf_cpu.reset(ggml_backend_cpu_buffer_from_ptr(hp.base, hp.size));
        }

        // the device must run the two ops with this host memory
        ggml_init_params params = {
            /*.mem_size   =*/ 8*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * ids     = ctx ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1) : nullptr;
        ggml_tensor * input   = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_in, 1, 1) : nullptr;
        ggml_tensor * experts = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_out, n_expert_used, 1) : nullptr;
        ggml_tensor * call    = ctx ? build_host_call(ctx.get(), ids, ids, input, nullptr) : nullptr;
        if (!ctx || !ggml_backend_supports_op(backend, call) || !ggml_backend_supports_op(backend, build_host_add(ctx.get(), experts, call, ids, ids, input))) {
            hp.buf_cpu.reset();
            hp.buf.reset();
            hp.backend.reset();
            hp.base = nullptr;
            return false;
        }

        hp.parts.resize(layers.size()*max_in_graph);
        hp.scratch.resize(max_in_graph);
        hp.id = id;
        hp.ok = true;
        return true;
    }

    // the threads of the context for a graph of n_tokens tokens, as llama_context::graph_compute picks them
    static int32_t host_threads(const llama_cparams & cparams, int64_t n_tokens) {
        return std::max(1, n_tokens > 1 ? cparams.n_threads_batch : cparams.n_threads);
    }

    // true if these threads leave CPUs to the device backend, which spins on one of its threads while it waits for serve():
    // with all the CPUs in use by the threads of the context, that thread would slow them down a lot
    static bool host_threads_spare(const llama_cparams & cparams, int64_t n_tokens) {
        return host_threads(cparams, n_tokens) + 2 <= (int32_t) std::thread::hardware_concurrency();
    }

    // the CPU part of layer il for the tokens of selected: the chain that build gives for the experts of the host, copied once
    // its inputs are the arguments of the call in the host memory, and its result is where the device reads it
    // nullptr if the chain reads a tensor that is not in host memory
    const host_part::part * get_host_part(ggml_context * ctx0, int32_t il, ggml_tensor * input, ggml_tensor * selected,
            llama_moe_cache_build_experts_t build, void * user_data) {
        const int64_t n_tokens = selected->ne[1];
        GGML_ASSERT(n_tokens >= 1 && n_tokens <= max_in_graph);
        auto & res = hp.parts[il*max_in_graph + n_tokens - 1];
        if (res) {
            return res->graph != nullptr ? res.get() : nullptr;
        }
        res = std::make_unique<host_part::part>();

        // placeholders for the arguments, in the order of build_host_call
        ggml_tensor * t_ids   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, selected->ne[0], n_tokens);
        ggml_tensor * t_sel   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, selected->ne[0], n_tokens);
        ggml_tensor * t_input = ggml_new_tensor(ctx0, GGML_TYPE_F32, GGML_MAX_DIMS, input->ne);
        ggml_tensor * t_res   = build(t_input, t_sel, t_ids, false, user_data);

        // the nodes of the chain
        std::unordered_set<const ggml_tensor *> seen;
        std::vector<const ggml_tensor *> stack = { t_res };
        while (!stack.empty()) {
            const ggml_tensor * t = stack.back();
            stack.pop_back();
            if (t == nullptr || !seen.insert(t).second) {
                continue;
            }
            stack.push_back(t->view_src);
            stack.insert(stack.end(), std::begin(t->src), std::end(t->src));
        }
        const size_t n_nodes = seen.size() + 4;

        ggml_init_params params = {
            /*.mem_size   =*/ n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_ptr(ggml_init(params));
        ggml_context * ctx = ctx_ptr.get();
        if (ctx == nullptr) {
            return nullptr;
        }

        std::unordered_map<const ggml_tensor *, ggml_tensor *> map;
        size_t offset = 64;
        for (ggml_tensor * t : { t_ids, t_sel, t_input }) {
            ggml_tensor * arg = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
            if (offset + ggml_nbytes(arg) > hp.off_result || ggml_backend_tensor_alloc(hp.buf_cpu.get(), arg, hp.base + offset) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
            offset += GGML_PAD(ggml_nbytes(arg), 64);
            map[t] = arg;
        }

        ggml_tensor * out = llama_moe_cache_copy_graph(ctx, t_res, map);
        if (out == nullptr || out->type != GGML_TYPE_F32 || out->view_src != nullptr || !ggml_is_contiguous(out) || ggml_nrows(out) != ggml_nelements(selected) ||
                hp.off_result + ggml_nbytes(out) > hp.size || ggml_backend_tensor_alloc(hp.buf_cpu.get(), out, hp.base + hp.off_result) != GGML_STATUS_SUCCESS) {
            return nullptr;
        }

        ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
        ggml_build_forward_expand(graph, out);

        // the other nodes share the scratch memory of the parts for this number of tokens
        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        size_t size = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const ggml_tensor * t = ggml_graph_node(graph, i);
            if (t->data == nullptr && t->view_src == nullptr) {
                size += GGML_PAD(ggml_nbytes(t), alignment);
            }
        }
        ggml_backend_buffer_t buf = hp.scratch[n_tokens - 1].get();
        if (size > 0 && (buf == nullptr || ggml_backend_buffer_get_size(buf) < size)) {
            ggml_backend_buffer_ptr & own = buf == nullptr ? hp.scratch[n_tokens - 1] : res->buf;
            own.reset(ggml_backend_buft_alloc_buffer(buft, size));
            buf = own.get();
            if (buf == nullptr) {
                return nullptr;
            }
        }
        size_t used = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_tensor * t = ggml_graph_node(graph, i);
            if (t->data != nullptr) {
                continue;
            }
            if (t->view_src != nullptr) {
                if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                    return nullptr;
                }
            } else {
                if (ggml_backend_tensor_alloc(buf, t, (uint8_t *) ggml_backend_buffer_get_base(buf) + used) != GGML_STATUS_SUCCESS) {
                    return nullptr;
                }
                used += GGML_PAD(ggml_nbytes(t), alignment);
            }
        }

        res->cache    = this;
        res->ctx      = std::move(ctx_ptr);
        res->n_ids    = ggml_nelements(selected);
        res->n_result = ggml_nelements(out);
        res->graph    = graph;
        return res.get();
    }

    // called by the device backend for a build_host_call
    static void serve_fn(void * user) {
        const host_part::part * p = (const host_part::part *) user;
        p->cache->serve(*p);
    }

    void serve(const host_part::part & p) {
        int32_t count;
        memcpy(&count, hp.base, sizeof(count));
        if (count == 0) {
            return;
        }

        // the misses, each counts once across every slot of the merged ubatch
        const int32_t * host_ids = (const int32_t *) (hp.base + 64);
        int32_t n_expert = 0;
        for (const group & g : groups) {
            if (!g.ref.empty() && g.ref[0] != nullptr) {
                n_expert = std::max(n_expert, (int32_t) g.ref[0]->ne[2]);
            }
        }
        n_expert = std::max(n_expert, 1);
        std::vector<int32_t> uniq((size_t) n_expert);
        const size_t n_miss = chonk_expert_union(host_ids, (size_t) p.n_ids, n_expert,
                uniq.data(), uniq.size());
        hp.n_cpu.fetch_add(n_miss);

        const int32_t n_threads = hp.n_threads_next.load();
        if (n_threads != hp.n_threads) {
            if (n_threads > hp.n_threads_tp) {
                ggml_threadpool_t old = hp.threadpool;
                ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
                hp.threadpool   = hp.threadpool_new(&tpp);
                hp.n_threads_tp = n_threads;
                hp.set_threadpool(hp.backend.get(), hp.threadpool);
                if (old != nullptr) {
                    hp.threadpool_free(old);
                }
            }
            hp.set_n_threads(hp.backend.get(), n_threads);
            hp.n_threads = n_threads;
        }

        if (ggml_backend_graph_compute(hp.backend.get(), p.graph) != GGML_STATUS_SUCCESS) {
            // the device adds the result in any case
            if (!hp.failed.exchange(true)) {
                LLAMA_LOG_ERROR("%s: failed to compute the CPU share of the MoE cache, the results are invalid\n", __func__);
            }
            float * result = (float *) (hp.base + hp.off_result);
            std::fill(result, result + p.n_result, NAN);
        }
    }

    // the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
        ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 5] =
            ((evict_policy & 0x7) << 4) | (scan_batch_lru ? (1 << 7) : 0) | ((mult_cap & 0xff) << 8);
        return res;
    }

    bool spmoe_stage_eligible(int32_t ig) const {
        if (!spmoe_enabled || spmoe_sm.is_killed() || devices.size() != 1 ||
                cpu_share != 0.0f || cold.enabled || reader != nullptr) {
            return false;
        }
        if (ig < 0 || (size_t) ig >= groups.size() || is_borrowed(ig)) {
            return false;
        }
        const auto & g = groups[ig];
        if (!g.host || !g.dev.ok || g.banks.size() != 2) {
            return false;
        }
#ifdef GGML_USE_CUDA
        return cuda_spmoe != nullptr && ig == spmoe_group && !plan;
#else
        return false;
#endif
    }

    // the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
    // when Hobbit cold tier is active for w, cold experts stream compact blocks from cold_host and unpack to MXFP4 in registers
    // the result is assign, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign,
            int32_t spmoe_phys_il = -1, int32_t spmoe_grp = -1, int32_t spmoe_bank = -1) const {
        const auto it = hobbit.entries.find(w);
        const bool use_hobbit = it != hobbit.entries.end() && it->second.cold_host != nullptr && it->second.fmt != HOBBIT_FMT_NONE;
        ggml_tensor * args[2] = { cached, use_hobbit ? it->second.cold_idx : nullptr };
        const int n_args = (use_hobbit && it->second.cold_idx != nullptr) ? 2 : 1;
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, args, n_args, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        if (use_hobbit) {
            const int64_t cold_addr = (intptr_t) it->second.cold_host;
            memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS + 3], &cold_addr, sizeof(cold_addr));
            res->op_params[GGML_INTERNAL_OP_PARAMS + 5] = it->second.fmt;
            res->op_params[GGML_INTERNAL_OP_PARAMS + 6] = it->second.n_blocks;
            res->op_params[GGML_INTERNAL_OP_PARAMS + 7] = 0;
        } else if (spmoe_phys_il >= 0 && spmoe_grp >= 0 && (spmoe_bank == 0 || spmoe_bank == 1) &&
                spmoe_stage_eligible(spmoe_grp)) {
#ifdef GGML_USE_CUDA
            // Bind the stable device staging table pointer (updated at epoch seal; never bakes a draft ticket).
            const int64_t tbl_addr = (intptr_t) ggml_cuda_spmoe_stage_dev_table(cuda_spmoe);
            memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS + 3], &tbl_addr, sizeof(tbl_addr));
            res->op_params[GGML_INTERNAL_OP_PARAMS + 5] = 0;
            res->op_params[GGML_INTERNAL_OP_PARAMS + 6] = (int32_t) (
                (uint32_t(spmoe_phys_il) & 0xffffu) |
                ((uint32_t(spmoe_grp)    & 0xffu) << 16) |
                ((uint32_t(spmoe_bank)   & 0xfu)  << 24));
            res->op_params[GGML_INTERNAL_OP_PARAMS + 7] = (int32_t) spmoe_gen;
#endif
        }
        return res;
    }

    static ggml_context_ptr init_ctx(size_t n_tensors) {
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr res(ggml_init(params));
        if (!res) {
            throw std::runtime_error("failed to create the MoE cache context");
        }
        return res;
    }

    // the state of group ig on the device, if the device can look up and fill the group within the graph
    void init_dev(int32_t ig, bool no_alloc) {
        group & g = groups[ig];
        const int64_t n_expert = g.ref[0]->ne[2];
        const int64_t n_layer  = layers.size();
        int64_t cap = ((!hp.ok && cpu_share == 0.0f && !cold.enabled) || (cold.enabled && cold.doorbell && hp.cold_ok)) ? configured_max_in_graph() : max_in_graph;
        if (cold.enabled) {
            cap = std::min<int64_t>(cap, 64);
        }
        if (is_borrowed(ig) && borrow_n_tokens > 0) {
            cap = std::min<int64_t>(cap, borrow_n_tokens);
        }
        if (g.n_slots < n_expert && n_expert_used > 0) {
            cap = std::max<int64_t>(1, std::min<int64_t>(cap, g.n_slots / n_expert_used));
        }
        // Keep M=8/16/32 decode waves on the in-graph path when the slot budget allows.
        // The host part (cpu_share) is sized for max_in_graph tokens, so do not widen cap past it.
        const bool host_part_bound = hp.ok && !hp.cold_ok;
        if (!host_part_bound && chonk_multiuser_coalesce_enabled() && n_expert_used > 0) {
            const int64_t wide = std::min<int64_t>(configured_max_in_graph(), 32);
            if (g.n_slots >= wide * n_expert_used || g.n_slots >= n_expert) {
                cap = std::max(cap, std::min(wide, g.n_slots < n_expert ? g.n_slots / n_expert_used : wide));
            }
        }
        const int64_t n_log    = std::min<int64_t>(cap*n_expert_used, n_expert); // selected experts of a lookup
        ggml_context * ctx = (g.dev.ctx = init_ctx(7)).get();
        g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
        g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log + 1);
        g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
        g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
        // Append two persistent counters after the regular clock and optional per-layer profile.
        const int64_t extra = chonk_profile ? 5 + n_layer*8 : (json_stats || tail.threshold ? 5 : 2);
        g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + extra + (tail.threshold ? 2 : 0));
        g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
        for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
            ggml_format_name(t, "moe_cache.%d.%s", ig, name);
        }
        if (hp.ok) {
            g.dev.carry = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, hetero.on ? 2*n_layer : n_layer);
            ggml_format_name(g.dev.carry, "moe_cache.%d.carry", ig);
        }
        std::string reason;
        const int64_t max_tokens = supports_in_graph(g, cap, &reason);
        if (max_tokens <= 0) {
            if (!no_alloc) {
                LLAMA_LOG_WARN("%s: %zu layers: in-graph MoE cache/prefetch disabled (%s); falling back to host scheduler path\n",
                    __func__, g.layers.size(), reason.empty() ? "unsupported" : reason.c_str());
            }
            g.dev = {};
            return;
        }
        device & d = devices[g.id];
        g.dev.buf          = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
        g.dev.ok           = true;
        g.dev.max_in_graph = max_tokens;
        if (no_alloc) {
            d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
        } else {
            ggml_backend_buffer_clear(g.dev.buf.get(), 0);
            d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
            const std::vector<float> tables = moe_cache_lru::device_tables();
            ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
        }
        ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        // the largest ubatch that lookup_in_graph accepts: a borrowed group needs its banks, and each selected expert needs a slot
        int64_t n_max = is_borrowed(ig) ? std::min<int64_t>(g.dev.max_in_graph, borrow_n_tokens) : g.dev.max_in_graph;
        if (g.n_slots < n_expert) {
            n_max = std::min<int64_t>(n_max, g.n_slots/n_expert_used);
        }
        LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph%s\n", __func__, g.layers.size(), (int) n_max,
            g.dev.carry != nullptr ? ", the CPU computes its share of the misses while the graph runs if the threads leave 2 CPUs free" : "");
    }

    llama_moe_cache_host_experts host_experts() const {
        std::vector<ggml_tensor *> experts;
        for (const group & g : groups) {
            for (int32_t il : g.layers) {
                experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
            }
        }
        std::vector<ggml_backend_buffer_type_t> bufts;
        for (const device & d : devices) {
            if (ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend))) {
                bufts.push_back(buft);
            }
        }
        return llama_moe_cache_count_host_experts(experts, bufts, [this](const ggml_tensor * t) { return pins.has(t); });
    }

    // what to do about experts of group g in a buffer of type buft instead of the pinned host type of the device
    std::string pageable_hint(const group & g, ggml_backend_buffer_type_t buft, ggml_backend_buffer_type_t buft_host) const {
        std::vector<ggml_tensor *> experts;
        for (int32_t il : g.layers) {
            experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
        }
        // the lookup in the graph needs the buffer type, so weights that are page-locked in place count as pageable here
        const auto n = llama_moe_cache_count_host_experts(experts, { buft_host }, {});
        std::string res = format("%.2f MiB in %d pageable buffers, %.2f MiB in %d pinned buffers; ",
            n.pageable_bytes/1024.0/1024.0, n.n_pageable_bufs, n.pinned_bytes/1024.0/1024.0, n.n_pinned_bufs);
        const std::string name = buft ? ggml_backend_buft_name(buft) : "null";
        if (name == "CPU_Mapped") {
            res += "the weights are memory-mapped, load them to pinned memory with -lm none if the available RAM holds them";
        } else if (no_host) {
            res += "--no-host keeps the weights out of pinned memory";
        } else if (name == "CPU") {
            res += "the allocation of pinned memory failed or is disabled: free some RAM, check the limit of the shared GPU memory (Windows) and GGML_CUDA_NO_PINNED";
        } else {
            res += "the device cannot read this buffer type";
        }
        return res;
    }

    // returns the max ubatch tokens (0 if unsupported) for which the device of group g runs in-graph lookup/fill
    int64_t supports_in_graph(const group & g, int64_t max_tokens, std::string * reason = nullptr) const {
        auto reject = [reason](const std::string & msg) -> int64_t {
            if (reason != nullptr) {
                *reason = msg;
            }
            return 0;
        };
        size_t n_tensors = 18;
        for (int32_t il : g.layers) {
            n_tensors += layers[il].experts.size();
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return reject("ggml_init failed");
        }
        ggml_backend_t backend = devices[g.id].backend;

        // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft_host == nullptr) {
            return reject("backend device has no pinned host buffer type (buft_host == nullptr)");
        }

        ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
        ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
        if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
            return reject("backend rejected in-graph assign/book op");
        }
        if (g.dev.carry != nullptr && !ggml_backend_supports_op(backend, build_assign(ctx.get(), g, g.layers.front(), ids, true))) {
            return reject("backend rejected in-graph carry assign op");
        }
        for (int32_t il : g.layers) {
            for (ggml_tensor * w : layers[il].experts) {
                ggml_backend_buffer_type_t w_buft = ggml_backend_buffer_get_type(w->buffer);
                if (w_buft != buft_host) {
                    return reject(std::string("expert tensor '") + w->name + "' buffer type '" +
                        (w_buft ? ggml_backend_buft_name(w_buft) : "null") + "' != host buffer type '" +
                        ggml_backend_buft_name(buft_host) + "': " + pageable_hint(g, w_buft, buft_host));
                }
                if (!ggml_backend_supports_op(backend, build_fill(ctx.get(), w, find_binding(w, il)->cached, assign))) {
                    return reject(std::string("backend rejected in-graph fill op for '") + w->name +
                        "' (host address not device-mapped / ggml_cuda_internal_host_mapped failed; check pinned RAM / WDDM shared GPU memory)");
                }
            }
        }
        int64_t lo = 1, hi = max_tokens;
        while (lo < hi) {
            const int64_t mid = (lo + hi + 1)/2;
            ggml_tensor * ids_m = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, mid);
            if (ggml_backend_supports_op(backend, build_assign(ctx.get(), g, g.layers.front(), ids_m, g.dev.carry != nullptr))) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        return lo;
    }

    // copy the state of the cache of group g from the host to the device, if the host changed it
    void upload(group & g) {
        prefill_chunks.invalidate_banks();
        if (g.dev.host_newer) {
            ggml_backend_synchronize(devices[g.id].backend);

            const moe_cache_lru & lru = g.lru;

            std::vector<int32_t> map(ggml_nelements(g.dev.map), -1);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t s = lru.slot_map[il][e];
                    map[lru.make_key(il, e)] = s < g.n_slots ? s : -1;
                }
            }

            // in the order of the lru tensor, its log is empty
            std::vector<int32_t> lists(ggml_nelements(g.dev.lru), 0);
            int32_t * p = lists.data();
            p = std::copy(lru.key_of.begin(),  lru.key_of.end(),  p);
            p = std::copy(lru.prev.begin(),    lru.prev.end(),    p);
            p = std::copy(lru.next.begin(),    lru.next.end(),    p);
            p = std::copy(lru.list_of.begin(), lru.list_of.end(), p);
            p = std::copy(std::begin(lru.head), std::end(lru.head), p);
            p = std::copy(std::begin(lru.tail), std::end(lru.tail), p);
            *p = lru.n_filled;

            ggml_backend_tensor_set(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
            ggml_backend_tensor_set(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
            g.dev.n_no_slot = 0;
            ggml_backend_tensor_set(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
            ggml_backend_tensor_set(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
            ggml_backend_tensor_set(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
            if (g.dev.carry != nullptr) {
                std::vector<int32_t> carry(ggml_nelements(g.dev.carry), 0);
                g.dev.caps.assign(hetero.on ? layers.size() : 0, 0);
                for (int32_t il : g.layers) {
                    if (hetero.on) {
                        g.dev.caps[il] = hetero.cap[il].load(std::memory_order_relaxed);
                    }
                    carry[il] = hetero.on ? g.dev.caps[il] : (int32_t) layers[il].cpu_acc;
                }
                ggml_backend_tensor_set(g.dev.carry, carry.data(), 0, ggml_nbytes(g.dev.carry));
            }

            g.dev.host_newer = false;
        }
        g.dev.dev_newer = true;
    }

    // Called from graph input setup, including on graph cache hits. Queue
    // transitions on the backend stream, never inside a captured graph.
    void layout(group & g, bool neuron_major) {
#ifdef CHONK_CUDA_SPARSE_DOWN
        if (g.dev.neuron_major != neuron_major) {
            ggml_cuda_sparse_down_flip(devices[g.id].backend, g.banks.back(), !neuron_major);
            g.dev.neuron_major = neuron_major;
            if (!neuron_major) {
                g.dev.sparse_layout.streak = 0;
            }
        }
#else
        GGML_UNUSED(g);
        GGML_UNUSED(neuron_major);
#endif
    }

    // copy the state of the cache of group g from the device to the host, if the device changed it
    // the host fills and reads the banks in the plain layout, plain = false only if nothing uses them again
    void download(group & g, bool plain = true) {
        if (plain) {
            layout(g, false);
        }
        if (!g.dev.dev_newer) {
            return;
        }
        ggml_backend_synchronize(devices[g.id].backend);

        moe_cache_lru & lru = g.lru;

        std::vector<int32_t> map(ggml_nelements(g.dev.map));
        std::vector<int32_t> lists(ggml_nelements(g.dev.lru));
        int64_t counts[5] = {};
        ggml_backend_tensor_get(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
        ggml_backend_tensor_get(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
        ggml_backend_tensor_get(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
        ggml_backend_tensor_get(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
        ggml_backend_tensor_get(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
        const bool have_5 = json_stats || chonk_profile;
        ggml_backend_tensor_get(g.dev.clock,    counts,              lru.clock.size()*sizeof(int64_t), have_5 ? sizeof(counts) : 2*sizeof(int64_t));

        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = map[lru.make_key(il, e)];
                lru.slot_map[il][e] = s >= 0 ? s : lru.empty;
            }
        }
        const int32_t * p = lists.data();
        for (std::vector<int32_t> * v : { &lru.key_of, &lru.prev, &lru.next }) {
            std::copy(p, p + g.n_slots, v->begin());
            p += g.n_slots;
        }
        const int32_t expected_pins = lru.n_pinned;
        lru.n_pinned = 0;
        for (int32_t i = 0; i < g.n_slots; ++i) {
            lru.list_of[i] = (int8_t) *p++;
            if (lru.list_of[i] & moe_cache_lru::SLOT_PINNED) {
                lru.n_pinned++;
            }
        }
        for (int32_t * v : { lru.head, lru.tail }) {
            std::copy(p, p + moe_cache_lru::n_class, v);
            p += moe_cache_lru::n_class;
        }
        lru.n_filled = *p;
        GGML_ASSERT(lru.n_pinned == expected_pins);
        if (lru.evict_policy == 2 || lru.evict_policy == 3) {
            GGML_ASSERT(lru.head[7] == lru.n_pinned);
        }

        // supports_in_graph leaves a slot for every expert of a lookup, so this stays 0 unless the lists or the clocks are wrong
        const int32_t n_no_slot = lists.back();
        if (n_no_slot > g.dev.n_no_slot) {
            n_no_slot_total += n_no_slot - g.dev.n_no_slot;
            if (!warned_no_slot) {
                LLAMA_LOG_WARN("%s: %" PRId64 " experts found no slot in the MoE cache and were left out of the output, please report this\n",
                    __func__, n_no_slot_total);
                warned_no_slot = true;
            }
        }
        g.dev.n_no_slot = n_no_slot;

        if (g.dev.carry != nullptr) {
            std::vector<int32_t> carry(ggml_nelements(g.dev.carry));
            ggml_backend_tensor_get(g.dev.carry, carry.data(), 0, ggml_nbytes(g.dev.carry));
            if (hetero.on) {
                const size_t n = layers.size();
                hetero.n_multi += std::accumulate(carry.begin() + n, carry.end(), size_t(0));
                std::fill(carry.begin() + n, carry.end(), 0);
                ggml_backend_tensor_set(g.dev.carry, carry.data() + n, n*sizeof(int32_t), n*sizeof(int32_t));
            } else {
                for (int32_t il : g.layers) {
                    layers[il].cpu_acc = (uint32_t) carry[il];
                }
            }
        }

        // the lookups within the graph are of small ubatches
        size_t expert_bytes = 0;
        for (const ggml_tensor * t : g.ref) {
            expert_bytes += t->nb[2];
        }
        const size_t served = hp.n_cpu.exchange(0);
        const size_t n_cpu = (json_stats || chonk_profile) ? size_t(counts[2] - g.dev.counts[2]) : served;
        stats_small.add_device(counts, g.dev.counts, expert_bytes, n_cpu);
        std::copy(std::begin(counts), std::end(counts), g.dev.counts);
        g.dev.dev_newer = false;
    }

    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph) {}

        // of a graph of n_tokens tokens, before it is added to res
        void init(const llm_graph_result & res, int64_t n_tokens_) {
            n_tokens = n_tokens_;
            sparse   = in_graph && cache->groups[ig].dev.sparse(n_tokens);
            lead     = std::none_of(res.inputs.begin(), res.inputs.end(), [&](const auto & inp) {
                const auto * other = dynamic_cast<const input *>(inp.get());
                return other != nullptr && other->ig == ig;
            });
        }

        void set_input(const llama_ubatch * ubatch) override {
            if (in_graph) {
                auto & grp = cache->groups[ig];
                cache->warm_up(ig);
                if (lead && cache->ostinato_cfg.enabled) {
                    cache->maybe_rebalance_ostinato(ig, /*in_graph_path=*/ true);
                }
                cache->upload(grp);
                if (grp.dev.sparse_capable) cache->layout(grp, sparse);
                if (lead && cache->hetero.on && grp.dev.carry != nullptr) {
                    cache->hetero_push(grp);
                }
            } else {
                cache->download(cache->groups[ig]);
                cache->warm_up(ig);
                if (lead && cache->ostinato_cfg.enabled) {
                    cache->maybe_rebalance_ostinato(ig, /*in_graph_path=*/ false);
                }
                if (lead && cache->groups[ig].psr_map != nullptr) {
                    cache->upload_psr_map(cache->groups[ig], /*async=*/ false);
                }
            }
            if (lead) {
                if (cache->ostinato_cfg.enabled) {
                    cache->groups[ig].ostinato_tokens += ubatch != nullptr ? (int64_t) ubatch->n_tokens : n_tokens;
                }
                cache->groups[ig].dev.sparse_layout.tick(n_tokens);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            if (in_graph && cache->groups[ig].dev.sparse(params.ubatch.n_tokens) != sparse) {
                return false;
            }
            // the side of a group with a host part depends on the threads of the context (see lookup_in_graph)
            if (cache->groups[ig].dev.carry != nullptr && !(cache->cold.enabled && cache->cold.doorbell && cache->hp.cold_ok)) {
                cache->hp.n_threads_next.store(host_threads(params.cparams, params.ubatch.n_tokens));
                return host_threads_spare(params.cparams, params.ubatch.n_tokens) == spare;
            }
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
        bool sparse = false; // layout of the ffn_down bank that the nodes of the graph expect
        bool spare = false; // host_threads_spare when the graph was built
        bool lead  = false; // the first input of the group in the graph, for what is done once per graph
        int64_t n_tokens = 0;
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    // a borrowed group only in the graphs that keep its banks
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        const bool host_ok = grp.dev.carry == nullptr || (cold.enabled && cold.doorbell && hp.cold_ok) || host_threads_spare(g.cparams, n_tokens);
        const int32_t avail_slots = grp.lru.n_dyn_free();
        return !(loop_vram_protect && schedule.is_looped()) && grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= grp.dev.max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= avail_slots && (!is_borrowed(ig) || build_has_banks(grp.id)) &&
            host_ok;
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // the scheduler only reads host experts, the others always use the cache, even with 0 tokens (no outputs in the last layer)
        const group & grp = groups[l.ig];
        const bool host = grp.host;
        const int32_t avail_slots = grp.lru.n_dyn_free();
        if ((n_tokens == 0 && host) || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > avail_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens, bool bypass_offload = false) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights;
        // Fiddler in-graph doorbell invokes host workers directly and never goes through the scheduler
        if (!bypass_offload && offloads(n_tokens)) {
            return nullptr;
        }
        return layers[il].cpu_map;
    }

    // device dev offloads the MUL_MAT_ID of n_tokens tokens from the host experts
    static bool offloads(ggml_backend_dev_t dev, int64_t n_expert_used, int64_t n_tokens) {
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        return ggml_backend_dev_offload_op(dev, &probe);
    }

    // a device offloads the MUL_MAT_ID of n_tokens tokens from the host experts
    bool offloads(int64_t n_tokens) const {
        return std::any_of(devices.begin(), devices.end(), [&](const device & d) {
            return offloads(ggml_backend_get_device(d.backend), n_expert_used, n_tokens);
        });
    }

    // group ig is cached in the compute buffer of its device
    bool is_borrowed(int32_t ig) const {
        return ig >= 0 && devices[groups[ig].id].borrow.ig == ig;
    }

    // the graph being built keeps the banks of the group borrowed by device id
    bool build_has_banks(int32_t id) const {
        return borrow_build != nullptr && !borrow_build->devs[id].banks.empty();
    }

    void set_binding(const ggml_tensor * w, const binding & b) {
        std::vector<binding> & bs = bindings[w];
        const auto it = std::find_if(bs.begin(), bs.end(), [&](const binding & o) { return o.id == b.id; });
        if (it != bs.end()) {
            *it = b;
        } else {
            bs.push_back(b);
        }
    }

    const binding * find_binding_dev(const ggml_tensor * w, int32_t id) const {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return nullptr;
        }
        const auto ib = std::find_if(it->second.begin(), it->second.end(), [&](const binding & b) { return b.id == id; });
        return ib != it->second.end() ? &*ib : nullptr;
    }

    // the binding of w on the device of layer il
    const binding * find_binding(const ggml_tensor * w, int32_t il) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        return find_binding_dev(w, groups[layers[il].ig].id);
    }

    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il) const {
        const binding * pb = find_binding(w, il);
        return pb != nullptr ? get_experts(*pb) : nullptr;
    }

    ggml_tensor * get_experts(const binding & b) const {
        const int32_t ig = layers[b.il].ig;
        if (is_borrowed(ig)) {
            return build_has_banks(groups[ig].id) ? borrow_build->devs[groups[ig].id].banks[b.ip] : nullptr;
        }
        return b.cached;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
        const binding * pb = find_binding(w, il);
        if (pb == nullptr) {
            return nullptr;
        }
        const binding & b = *pb;
        const int32_t ig = layers[b.il].ig;
        if (is_borrowed(ig) && groups[ig].scale_rows[b.ip][kind] > 0) {
            return build_has_banks(groups[ig].id) ? borrow_build->devs[groups[ig].id].scale_banks[b.ip][kind] : nullptr;
        }
        return b.scales[kind];
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        if (it_dev == devices.end()) {
            return 0;
        }
        const binding * pb = find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
        if (pb == nullptr) {
            return 0;
        }
        const binding & b = *pb;
        const group & g = groups[layers[b.il].ig];
        // the large ubatches overwrite the borrowed banks
        if (is_borrowed(layers[b.il].ig)) {
            return 0;
        }
        // a graph that looks up this group on the device: the host does not know the cache
        if (g.dev.dev_newer) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t pil = row_of(b.il);
        const int32_t * slots = g.lru.slot_map[pil];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    // a bulk batch uses most experts of a layer: direct I/O reads them faster, and they do not push the experts of the last tokens out of the page cache
    bool reads_direct(const ggml_tensor * w, bool bulk) const {
        return reader && !pins.has(w) && (bulk || !will_need || reader->cfg.direct_decode || (host_tier && host_tier->active()));
    }

    // small batches read through the page cache, so it helps to start their reads early
    bool prefetches_pages() const {
        return will_need && !(reader && reader->cfg.direct_decode);
    }

    // for large batches that read through the page cache: start the read of the used pageable host experts
    // the upload that follows does not wait on one page fault at a time
    void will_need_experts(const ggml_tensor * w, const std::vector<bool> & used, bool bulk) const {
        if (!will_need || pins.has(w) || reads_direct(w, bulk)) {
            return;
        }
        llama_memory_ranges ranges;
        for (size_t e = 0; e < used.size(); ++e) {
            if (used[e]) {
                ranges.push_back({ (const uint8_t *) w->data + e*w->nb[2], w->nb[2] });
            }
        }
        llama_prefetch(std::move(ranges));
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const int32_t pil     = row_of(il);
        const bool    has_cpu = it->second.second;
        const int32_t previous_visit = visit;
        visit = next_visit(pil);
        if (loop_vram_protect && schedule.is_looped() && visit <= previous_visit) {
            for (auto & grp : groups) {
                grp.lru.clear_all_cycle_pins();
            }
        }
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);
        GGML_ASSERT(!is_borrowed(l.ig) || devices[g.id].borrow.buf != nullptr);

        // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;
        prefill_chunks.invalidate_banks();

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        copy_pil   = pil;
        copy_cycle = (visit >= 0 && (size_t) visit < schedule.size()) ? schedule[visit].cycle : 0;
        if (host_tier) {
            if (last_copy_backend != nullptr && backend != last_copy_backend) {
                for (const auto & dev : devices) {
                    if (dev.backend != nullptr && dev.backend != backend) {
                        ggml_backend_synchronize(dev.backend);
                    }
                }
            }
            last_copy_backend = backend;
            host_tier->begin_layer(++copy_epoch);
        }
        const bool is_looped_row = schedule.is_looped() && schedule.visit_weight(pil) >= 2;

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (xlp.max_pairs > 0) {
            const int32_t * nxt_map = nullptr;
            const int32_t next = row_after(visit);
            if (next >= 0 && layers[next].ig == l.ig) {
                nxt_map = g.lru.slot_map[next];
            }
            std::vector<int32_t> uniq_copy;
            uniq_copy.reserve(ids.size());
            for (int32_t e : ids) {
                if (std::find(uniq_copy.begin(), uniq_copy.end(), e) == uniq_copy.end()) {
                    uniq_copy.push_back(e);
                }
            }
            size_t pair_bytes = 0;
            for (const ggml_tensor * wt : l.experts) {
                pair_bytes += wt->nb[2];
            }
            xlp.observe(visit, uniq_copy, nxt_map, g.n_slots, g.lru.slot_map[pil], pair_bytes);
            if (nxt_map != nullptr && g.host && prefetches_pages()) {
                const auto & predicted = xlp.hyst[visit + 1].pending;
                store.prefetch(next, predicted.data(), predicted.size());
            }
        }
        if (spmoe_enabled && visit < n_layer_main) {
            std::vector<int32_t> uniq_sp;
            uniq_sp.reserve(ids.size());
            for (int32_t e : ids) {
                if (std::find(uniq_sp.begin(), uniq_sp.end(), e) == uniq_sp.end()) {
                    uniq_sp.push_back(e);
                }
            }
            if (spmoe_pred.last_il == visit - 1 && !spmoe_pred.last_experts.empty()) {
                spmoe_pred.observe_transition(spmoe_pred.last_il,
                    spmoe_pred.last_experts.data(), (int) spmoe_pred.last_experts.size(),
                    uniq_sp.data(), (int) uniq_sp.size());
            }
            spmoe_pred.last_il = visit;
            spmoe_pred.last_experts = std::move(uniq_sp);
        }
        size_t n_distinct = 0;
        size_t n_evict = 0;
        size_t n_single = 0;
        moe_cache_lru::cold_opts copt = { has_cpu && cold.enabled && cpu_share == 0.0f, cold.max_rows, cold.max_per_layer, cold.max_crf, cold.dual_frac_q, cold.dual_min_cpu, cold.dual_burst_min, cold.dual_wide_tokens,
            hetero.on, hetero.on ? hetero.cap[pil].load(std::memory_order_relaxed) : 0, hetero.on ? &n_single : nullptr, &hetero.n_multi };
        if (hopt_cfg.enabled && g.hopt_hints.active) {
            g.hopt_hints.age_layer(pil, 1);
        }
        std::vector<uint8_t> hybrid_ram_mask;
        if (has_cpu && hybrid_mult_active && cpu_share == 0.0f) {
            copt.hybrid_mult         = true;
            copt.hybrid_min_gpu_mult = hybrid_mult_cfg.min_gpu_mult;
            copt.hybrid_cpu_cap      = hybrid_mult_cfg.cpu_cap;
            copt.hybrid_min_tokens   = hybrid_mult_cfg.min_tokens;
            copt.hybrid_cpu_routed   = &accounting.hybrid_cpu_routed;
            copt.hybrid_gpu_routed   = &accounting.hybrid_gpu_routed;
            if (reader && reader->ok) {
                bool any_direct = false;
                for (const ggml_tensor * wt : l.experts) {
                    if (reads_direct(wt, /*bulk=*/ false)) {
                        any_direct = true;
                        break;
                    }
                }
                if (any_direct) {
                    hybrid_ram_mask.assign((size_t) g.lru.n_expert, 0);
                    copt.ram_resident_mask = hybrid_ram_mask.data();
                }
            }
        }
        if (!g.lru.plan(pil, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit,
                chonk_profile ? &n_distinct : nullptr, chonk_profile ? &n_evict : nullptr, copt)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (hopt_cfg.enabled && g.hopt_hints.active) {
            const bool c1_to_c2 = is_looped_row && copy_cycle < schedule.loop_cycles - 1;
            g.hopt_hints.record_verify_window(pil, ids.data(), (int32_t) n_tokens, n_used, c1_to_c2);
        }
        if (loop_vram_protect && is_looped_row && copy_cycle > 0) {
            g.lru.clear_cycle_pin(pil);
        }
        if (loop_vram_protect && is_looped_row && copy_cycle < schedule.loop_cycles - 1) {
            const int32_t floor = g.lru.dyn_floor;
            g.lru.dyn_floor = std::max<int32_t>(floor, std::min<int64_t>(n_tokens * n_expert_used, g.lru.n_expert));
            for (const auto & f : fills) {
                if (!g.lru.is_pinned(f.slot)) {
                    g.lru.set_cycle_pin(f.slot, true);
                }
            }
            g.lru.dyn_floor = floor;
        }
        hetero.n_single.fetch_add(n_single, std::memory_order_relaxed);
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // small ubatches read through the page cache, which keeps the experts of the last tokens in RAM
        // the reads of all the missing pageable experts of the layer start before the first upload faults on them
        if (g.host && prefetches_pages()) {
            std::vector<int32_t> missing;
            for (const auto & f : fills) {
                missing.push_back(f.expert);
            }
            store.prefetch(pil, missing.data(), missing.size());
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        for (const auto & f : fills) {
            store.acquire({ pil, f.expert }, { backend, f.slot }, /*bulk=*/ false);
        }
        const size_t direct_before = reader ? reader->bytes : 0;
        if (reader && !fills.empty()) {
            fill_sources.resize(g.lru.n_expert);
            for (const auto & f : fills) {
                fill_sources[f.expert] = chonk::FillSource::Host;
            }
        }
        store.flush(backend);
        for (const auto & f : fills) {
            accounting.fill(reader ? fill_sources[f.expert] : chonk::FillSource::Host);
        }
        fill_sources.clear();
        accounting.nvme_bytes += reader ? reader->bytes - direct_before : 0;
        const size_t bytes = fills.empty() ? 0 : fills.size()*store.expert_bytes(pil);
        if (route_trace) {
            std::vector<int32_t> missed;
            for (const auto * v : { &fills, &cpu }) {
                for (const auto & f : *v) {
                    missed.push_back(f.expert);
                }
            }
            begin_route_trace();
            route_trace->lookup(visit, pil, ids, n_used, missed, reader ? reader->bytes - direct_before : 0);
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;
        if (chonk_profile) {
            if (prof_host_layer.size() < layers.size()) {
                prof_host_layer.resize(layers.size());
                prof_host_layer_bytes.resize(layers.size(), 0);
            }
            const size_t key_il = (size_t) pil;
            auto & pl = prof_host_layer[key_il];
            pl[0] += (int64_t) ids.size();
            pl[1] += (int64_t) n_distinct;
            pl[2] += (int64_t) n_hit;
            pl[3] += (int64_t) fills.size();
            pl[4] += (int64_t) cpu.size();
            pl[5] += (int64_t) n_evict;
            prof_host_layer_bytes[key_il] += (uint64_t) bytes;
        }

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
        if (g.psr_map != nullptr) {
            upload_psr_map(g, /*async=*/ true);
        }

        return true;
    }

    // experts not in host memory are read into a staging buffer, the upload is synchronous so that the buffer can be reused
    // in chunks, so that the buffer stays small (on wasm32 the heap does not shrink)
    void read_upload(const ggml_tensor * w, size_t w_offs, ggml_tensor * dst, size_t offs, size_t size) {
        static constexpr size_t chunk = 4ull*1024*1024;
        staging.resize(std::min(size, chunk));
        for (size_t done = 0; done < size; done += chunk) {
            const size_t n = std::min(size - done, chunk);
            ggml_backend_tensor_get(w, staging.data(), w_offs + done, n);
            ggml_backend_tensor_set(dst, staging.data(), offs + done, n);
        }
    }

    // the devices that cache host experts, if their compute buffer has no size limit
    // with a limit, all chunks are reallocated when one grows, and some backends give all buffers the same address, so borrow_prepare would not see that the banks are lost
    std::vector<ggml_backend_t> borrow_backends() const {
        std::vector<ggml_backend_t> res;
        for (size_t id = 0; id < devices.size(); ++id) {
            if (std::none_of(groups.begin(), groups.end(), [&](const group & g) { return g.id == (int32_t) id && g.host && g.n_slots > 0; })) {
                continue;
            }
            if (ggml_backend_buft_get_max_size(devices[id].buft) != SIZE_MAX) {
                LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: it has a size limit\n", __func__, ggml_backend_buft_name(devices[id].buft));
                continue;
            }
            res.push_back(devices[id].backend);
        }
        return res;
    }

    // zero and unfilled slots keep a unit input scale: activations are divided by it
    static void set_unit_input_scales(const group & g) {
        for (const auto & banks : g.scale_banks) {
            if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
            }
        }
    }

    // point the slot maps of layers ils to the empty slot of group g, and clear their CPU maps
    void reset_layers(group & g, const std::vector<int32_t> & ils) {
        for (int32_t il : ils) {
            layer & l = layers[il];
            int32_t * slots = (int32_t *) l.slot_map->data;
            std::fill(slots, slots + l.slot_map->ne[1], g.lru.empty);
            g.lru.slot_map[il] = slots;
            if (l.cpu_map != nullptr) {
                int32_t * cpu_map = (int32_t *) l.cpu_map->data;
                for (int32_t e : l.cpu_experts) {
                    cpu_map[e] = -1;
                }
            }
            l.cpu_experts.clear();
            l.cpu_acc = 0;
        }
    }

    // empty the slots of group g
    void reset_group(group & g) {
        g.lru.reset_slots(g.n_slots);
        reset_layers(g, g.layers);
    }

    // move the last layers of the largest group of device id to a new group in size bytes of its compute buffer
    // as many layers move as keep the share of cached experts of both groups about the same
    // plan_only: only the size of the experts that would move is set
    void borrow_create(int32_t id, size_t size, bool plan_only, bool wide) {
        const char * name = ggml_backend_buft_name(devices[id].buft);
        // layers that share their experts (inkling2_loop, metis16) cannot be split
        auto shared = [&](const group & g) {
            return std::any_of(g.layers.begin(), g.layers.end(), [&](int32_t il) {
                return std::any_of(layers[il].experts.begin(), layers[il].experts.end(), [&](const ggml_tensor * w) { return find_binding(w, il)->il != il; });
            });
        };
        // experts outside host memory need the regular cache for every ubatch
        int32_t igs = -1;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.id == id && g.host && g.n_slots > 0 && g.layers.size() > 1 && !shared(g) && (igs < 0 || g.host_bytes > groups[igs].host_bytes)) {
                igs = (int32_t) ig;
            }
        }
        if (igs < 0) {
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: no group of the cache can be split\n", __func__, name);
            return;
        }
        group & gs = groups[igs];

        // the main graph does not use the nextn layers
        const int32_t n_layers = (int32_t) std::count_if(gs.layers.begin(), gs.layers.end(), [&](int32_t il) { return il < n_layer_main; });
        const int32_t n_expert = (int32_t) gs.ref[0]->ne[2];

        // slot_bytes leaves out the alignment and padding of the banks, the sizing margin covers them
        size_t slot_bytes = 0;
        for (size_t ip = 0; ip < gs.ref.size(); ++ip) {
            slot_bytes += gs.ref[ip]->nb[2] + (gs.scale_rows[ip][0] + gs.scale_rows[ip][1])*sizeof(float);
        }
        const int32_t n_keep = (gs.n_slots + n_expert - 1)/n_expert; // enough layers for the slots of the source
        if (n_layers - n_keep < 1) {
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: no layer to move (%d slots for %d layers)\n", __func__, name, gs.n_slots, n_layers);
            return;
        }
        const int32_t n_fit  = (int32_t) std::clamp<int64_t>((int64_t) (size/slot_bytes) - n_zero - 1, 0, (int64_t) n_layers*n_expert);
        const int32_t n_move = std::min<int32_t>(n_layers - n_keep, (int32_t) std::lround((double) n_layers*n_fit/(gs.n_slots + n_fit)));
        // with fewer slots, the small ubatches that the source serves would run the moved layers from the host experts
        const int32_t n_min  = (int32_t) std::max<int64_t>(n_expert_used, std::min<int64_t>({ (int64_t) borrow_n_tokens*n_expert_used, n_expert, gs.n_slots }));
        if (n_fit < n_min || n_move < 1) {
            // n_move >= 1 needs n_fit >= n_slots/(2*n_layers - 1)
            const int64_t n_need = std::max<int64_t>(n_min, ((int64_t) gs.n_slots + 2*n_layers - 2)/(2*n_layers - 1));
            LLAMA_LOG_INFO("%s: %s: the MoE cache does not use the compute buffer: %.2f MiB are free during generation and one layer needs %.2f MiB\n", __func__, name,
                    size/1024.0/1024.0, (n_need + n_zero + 1)*slot_bytes/1024.0/1024.0);
            return;
        }
        const int32_t n_slots = std::min(n_fit, n_move*n_expert);
        devices[id].borrow.n_bytes = n_slots*slot_bytes;
        if (plan_only) {
            return;
        }

        group gb;
        gb.id         = id;
        gb.ref        = gs.ref;
        gb.scale_rows = gs.scale_rows;
        gb.n_slots    = n_slots;
        gb.pinned_host = gs.pinned_host;
        // the large ubatches run the final layer only for their outputs, so the last layers cost them the least
        for (auto it = gs.layers.rbegin(); it != gs.layers.rend() && (int32_t) gb.layers.size() < n_move; ++it) {
            if (*it < n_layer_main) {
                gb.layers.insert(gb.layers.begin(), *it);
            }
        }
        // nothing is cached yet, else an eviction in the source could write the slot map of a moved layer (see plan)
        GGML_ASSERT(gs.lru.n_filled == 0 && !gs.dev.dev_newer);
        gb.lru.init(layers.size(), n_expert, gb.n_slots, evict_policy, mult_cap);
        gb.lru.scan_batch_lru = scan_batch_lru;

        const int32_t ib = (int32_t) groups.size();
        groups.push_back(std::move(gb));
        // Validate device state before moving layers so init_dev failure rolls back cleanly.
        if (wide || groups[igs].dev.ok) {
            const size_t before = devices[id].buf_size;
            devices[id].borrow.ig = ib;
            try {
                init_dev(ib, false);
            } catch (const std::exception & e) {
                LLAMA_LOG_WARN("%s: %s: %s, skipping borrow\n", __func__, name, e.what());
                groups[ib].dev = {};
            }
            if (!groups[ib].dev.ok || (wide && groups[ib].dev.max_in_graph < borrow_n_tokens)) {
                const std::string why = !groups[ib].dev.ok ? "the device cannot look them up in the graph" :
                    format("the device looks up at most %d tokens in the graph and %u are needed", (int) groups[ib].dev.max_in_graph, borrow_n_tokens);
                LLAMA_LOG_WARN("%s: %s: dropped the borrowed group of %zu layers, %.2f MiB of the compute buffer stay unused by the MoE cache: %s\n", __func__,
                    name, groups[ib].layers.size(), devices[id].borrow.n_bytes/1024.0/1024.0, why.c_str());
                devices[id].borrow.ig = -1;
                devices[id].borrow.n_bytes = 0;
                devices[id].buf_size = before;
                groups.pop_back();
                return;
            }
        }
        auto & source = groups[igs].layers;
        const auto & moved = groups[ib].layers;
        source.erase(std::remove_if(source.begin(), source.end(), [&](int32_t il) {
            return std::find(moved.begin(), moved.end(), il) != moved.end();
        }), source.end());
        // the moved layers keep their bindings, get_experts gives them the banks of each graph
        for (int32_t il : groups[ib].layers) {
            layers[il].ig = ib;
        }
        // looped layers follow the layer that owns their experts
        for (size_t il = 0; il < layers.size(); ++il) {
            const int32_t pil = layers[il].phys_il;
            if (pil >= 0 && pil != (int32_t) il && layers[pil].ig == ib) {
                layers[il].ig = ib;
            }
        }
        reset_layers(groups[ib], groups[ib].layers);
        devices[id].borrow.ig = ib;
        LLAMA_LOG_INFO("%s: %s: moved %zu layers (%s) to the compute buffer, %d slots, for ubatches of up to %u tokens\n", __func__,
            name, groups[ib].layers.size(), ggml_type_name(groups[ib].ref.back()->type), groups[ib].n_slots, borrow_n_tokens);
    }

    // once per context, before any graph is computed: the context does not create its scheduler again (see llama_context::sched_new)
    void borrow(ggml_backend_t backend, size_t size, bool plan_only, bool wide) {
        const auto it = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        if (it == devices.end()) {
            return;
        }
        const int32_t id = (int32_t) (it - devices.begin());
        GGML_ASSERT(devices[id].borrow.ig < 0);
        borrow_create(id, size, plan_only, wide);
    }

    size_t borrow_size(ggml_backend_dev_t dev) const {
        size_t res = 0;
        for (const device & d : devices) {
            if (dev == nullptr || ggml_backend_get_device(d.backend) == dev) {
                res += d.borrow.n_bytes;
            }
        }
        return res;
    }

    bool borrow_active() const {
        return std::any_of(devices.begin(), devices.end(), [](const device & d) { return d.borrow.ig >= 0; });
    }

    // the banks are the first leafs of the graphs of small ubatches, so the graph allocator puts them at the start of the compute buffer
    // as outputs they are not overwritten within a graph, so they keep the experts from one small graph to the next
    void build_borrow(const llm_graph_context & g, bool decoder) {
        borrow_build = nullptr;
        if (!borrow_active()) {
            return;
        }
        auto inp = std::make_unique<borrow_input>(this);
        const bool small = decoder && !g.cparams.training && g.ubatch.n_tokens > 0 && g.ubatch.n_tokens <= borrow_n_tokens;
        for (size_t id = 0; id < devices.size() && small; ++id) {
            const int32_t ig = devices[id].borrow.ig;
            if (ig < 0) {
                continue;
            }
            const group & gb = groups[ig];
            ggml_backend_t backend = devices[id].backend;
            auto add = [&](ggml_tensor * t) {
                ggml_set_output(t);
                ggml_backend_sched_set_tensor_backend(g.sched, t, backend);
                ggml_build_forward_expand(g.gf, t);
                return t;
            };
            const int64_t n_total = gb.n_slots + n_zero + 1;
            for (size_t ip = 0; ip < gb.ref.size(); ++ip) {
                const ggml_tensor * t = gb.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(g.ctx0, t->type, t->ne[0], t->ne[1], n_total);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%d.%s", ig, t->name);
                inp->devs[id].banks.push_back(add(bank));
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const int64_t rows = gb.scale_rows[ip][k];
                    if (rows > 0) {
                        scale_banks[k] = rows == 1 ? ggml_new_tensor_1d(g.ctx0, GGML_TYPE_F32, n_total) : ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, rows, n_total);
                        ggml_format_name(scale_banks[k], "moe_cache.%d.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                        add(scale_banks[k]);
                    }
                }
                inp->devs[id].scale_banks.push_back(scale_banks);
            }
        }
        borrow_build = static_cast<const borrow_input *>(g.res->add_input(std::move(inp)));
    }

    // before each compute: a graph without the banks of a device overwrites them, a graph with them may have to fill them again
    void borrow_invalidate() {
        for (auto & d : devices) {
            d.borrow.buf = nullptr;
            if (d.borrow.ig >= 0) {
                // these tensors belong to a graph that can be reset next, borrow_prepare sets those of the next graph
                // only this group: the banks of the others are persistent
                group & g = groups[d.borrow.ig];
                g.banks.clear();
                g.scale_banks.clear();
            }
        }
        xlp.reset_pending();
    }

    void borrow_prepare(const borrow_input & inp) {
        borrow_build = nullptr;
        for (size_t id = 0; id < devices.size(); ++id) {
            borrowed & b = devices[id].borrow;
            if (b.ig < 0) {
                continue;
            }
            const auto & db = inp.devs[id];
            if (db.banks.empty()) {
                b.buf = nullptr;
                continue;
            }
            group & g = groups[b.ig];
            const ggml_tensor * first = db.banks[0];
            GGML_ASSERT(first->buffer != nullptr && first->data != nullptr && first->ne[2] == g.n_slots + n_zero + 1);

            // copy() uploads the misses to the banks of this graph
            g.banks       = db.banks;
            g.scale_banks = db.scale_banks;
            // the first bank alone does not show where the allocator placed the others
            if (first->buffer == b.buf && db.at(b.data) && ggml_backend_buffer_get_size(first->buffer) == b.buf_size) {
                continue;
            }
            // no large graph ran since the last small one, yet the banks moved or the buffer was reallocated
            const bool moved = b.buf != nullptr;

            // the previous graph may still be writing there
            ggml_backend_synchronize(devices[id].backend);

            // the zero slots must read zero, and CUDA MMQ reads past the end of an expert
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                ggml_backend_tensor_memset(g.banks[ip], 0, 0, ggml_nbytes(g.banks[ip]));
                for (ggml_tensor * scale_bank : g.scale_banks[ip]) {
                    if (scale_bank != nullptr) {
                        ggml_backend_tensor_memset(scale_bank, 0, 0, ggml_nbytes(scale_bank));
                    }
                }
            }
            set_unit_input_scales(g);
            // the use statistics of the experts stay (see reset_slots), so get those of the device first
            download(g);
            reset_group(g);
            // the next lookup within the graph uploads the empty slots (see upload)
            g.dev.host_newer = true;

            b.buf      = first->buffer;
            b.data     = db.addresses();
            b.buf_size = ggml_backend_buffer_get_size(first->buffer);
            devices[id].n_fill++;

            const size_t offset = (const char *) first->data - (const char *) ggml_backend_buffer_get_base(first->buffer);
            LLAMA_LOG_DEBUG("%s: %s: filling the banks of %zu layers at offset %zu\n", __func__, ggml_backend_buft_name(devices[id].buft), g.layers.size(), offset);
            if (moved && !borrow_warned) {
                LLAMA_LOG_WARN("%s: %s: the MoE cache banks moved in the compute buffer between small ubatches (now at offset %zu), they may be filled again at every step\n",
                    __func__, ggml_backend_buft_name(devices[id].buft), offset);
                borrow_warned = true;
            }
        }
    }

    // the text of MOE_CACHE_STATS, small and n_multi can be ahead of stats_small and hetero.n_multi (see live_stats)
    std::string stats_json(const stats & small, size_t n_multi) const {
        const size_t n = std::count_if(layers.begin(), layers.end(), [](const layer & l) { return l.ig >= 0; });
        return small.json(stats_large, n, tokens, bulk, xlp,
            cb_early_invoked.load(std::memory_order_relaxed),
            cb_between_passes_invoked.load(std::memory_order_relaxed),
            cb_deferred_skipped_single_pass.load(std::memory_order_relaxed),
            cb_post_moe_fallback.load(std::memory_order_relaxed),
            cold.enabled, cold.max_rows, cold.max_per_layer, (int32_t) hp.cold_threads.size(),
            hp.cold_calls.load(), hp.cold_experts.load(), hetero_json(n_multi));
    }

    // The counts that download() would add now, without taking the state of the cache from the device.
    chonk::AeonsAccounting snapshot(stats & now, size_t * n_multi, bool sync) const {
        auto a = accounting;
        size_t pending_cpu = hp.n_cpu.load();
        for (const group & g : groups) {
            if (g.layers.empty()) {
                continue;
            }
            a.cycle_pin_broken += g.lru.cycle_pin_broken;
            a.dyn_floor_rejects += g.lru.dyn_floor_rejects;
            a.cycle_pin_c2_hits += g.lru.cycle_pin_c2_hits;
            a.ostinato_pin_hits += g.lru.ostinato_pin_hits;
            bool synced = false;
            size_t expert_bytes = 0;
            for (const ggml_tensor * t : g.ref) {
                expert_bytes += t->nb[2];
            }
            if (g.coprune_enabled && g.coprune_state != nullptr && g.coprune_state->data != nullptr) {
                if (sync && !synced) {
                    ggml_backend_synchronize(devices[g.id].backend);
                    synced = true;
                }
                const size_t ne = (size_t) ggml_nelements(g.coprune_state);
                constexpr size_t kStackMax = chonk_coprune::n_state * 256;
                int32_t stack_buf[kStackMax];
                std::vector<int32_t> heap_buf;
                int32_t * pdata = stack_buf;
                if (ne > kStackMax) {
                    heap_buf.resize(ne);
                    pdata = heap_buf.data();
                }
                ggml_backend_tensor_get(g.coprune_state, pdata, 0, ggml_nbytes(g.coprune_state));
                const uint64_t bpe = g.coprune_expert_bytes > 0 ? g.coprune_expert_bytes : (uint64_t) expert_bytes;
                uint64_t g_calls = 0, g_pruned = 0, g_slots = 0, g_nvme = 0;
                for (size_t i = 0; i < ne; i += chonk_coprune::n_state) {
                    g_calls  += (uint32_t) pdata[i + 0];
                    g_pruned += (uint32_t) pdata[i + 1];
                    g_slots  += (uint32_t) pdata[i + 2];
                    g_nvme   += (uint32_t) pdata[i + 3];
                }
                a.coprune_calls           += g_calls;
                a.coprune_pruned          += g_pruned;
                a.coprune_slots_zeroed    += g_slots;
                a.coprune_nvme_pruned     += g_nvme;
                a.coprune_bytes_saved_est += g_pruned * bpe;
            }
            if (g.psr_enabled && g.psr_state != nullptr && g.psr_state->data != nullptr) {
                if (sync && !synced) {
                    ggml_backend_synchronize(devices[g.id].backend);
                    synced = true;
                }
                const size_t ne = (size_t) ggml_nelements(g.psr_state);
                constexpr size_t kStackMax = chonk_psr::n_state * 256;
                int32_t stack_buf[kStackMax];
                std::vector<int32_t> heap_buf;
                int32_t * pdata = stack_buf;
                if (ne > kStackMax) {
                    heap_buf.resize(ne);
                    pdata = heap_buf.data();
                }
                ggml_backend_tensor_get(g.psr_state, pdata, 0, ggml_nbytes(g.psr_state));
                const uint64_t bpe = g.psr_expert_bytes > 0 ? g.psr_expert_bytes : (uint64_t) expert_bytes;
                uint64_t g_calls = 0, g_replaced = 0;
                for (size_t i = 0; i < ne; i += chonk_psr::n_state) {
                    g_calls    += (uint32_t) pdata[i + 0];
                    g_replaced += (uint32_t) pdata[i + 1];
                }
                a.psr_calls           += g_calls;
                a.psr_replaced        += g_replaced;
                a.psr_bytes_saved_est += g_replaced * bpe;
            }
            if (!g.dev.dev_newer || g.dev.clock == nullptr || g.dev.clock->data == nullptr) {
                continue;
            }
            const size_t offset = g.lru.clock.size()*sizeof(int64_t);
            const bool   have_5 = json_stats || chonk_profile;
            int64_t counts[5] = {};
            if (sync && !synced) {
                ggml_backend_synchronize(devices[g.id].backend);
                synced = true;
            }
            ggml_backend_tensor_get(g.dev.clock, counts, offset, have_5 ? sizeof(counts) : 2*sizeof(int64_t));
            const size_t n_cpu = have_5 ? size_t(counts[2] - g.dev.counts[2]) : pending_cpu;
            pending_cpu = 0;
            now.add_device(counts, g.dev.counts, expert_bytes, n_cpu);
            if (n_multi && hetero.on && g.dev.carry != nullptr) {
                // download() adds these to hetero.n_multi and clears them on the device
                std::vector<int32_t> multi(layers.size());
                const size_t size = multi.size()*sizeof(int32_t);
                ggml_backend_tensor_get(g.dev.carry, multi.data(), size, size);
                *n_multi += std::accumulate(multi.begin(), multi.end(), size_t(0));
            }
        }
        a.vram_hits = now.hits + stats_large.hits;
        a.cpu_misses = now.cpu + stats_large.cpu;
        a.h2d_bytes = now.bytes + stats_large.bytes;
        // Device lookups use host weights directly. Only host copy() can issue file reads.
        const uint64_t fills_total = now.misses + stats_large.misses - a.cpu_misses;
        GGML_ASSERT(fills_total >= a.gpu_fills());
        const uint64_t dev_host_fills = fills_total - a.gpu_fills();
        a.vram_miss_h2d_host += dev_host_fills;
        if (hybrid_mult_active) {
            if (a.cpu_misses > a.hybrid_cpu_routed) {
                a.hybrid_cpu_routed = a.cpu_misses;
            }
            a.hybrid_gpu_routed += dev_host_fills;
        }
        a.lookups = a.vram_hits + a.misses();
        return a;
    }

    static void publish_split(llama_chonk_moe_split & out, const chonk::AeonsAccounting & a) {
        out.vram_miss_h2d_host = a.vram_miss_h2d_host;
        out.vram_miss_h2d_carry = a.vram_miss_h2d_carry;
        out.vram_miss_nvme = a.vram_miss_nvme;
        out.nvme_bytes = a.nvme_bytes;
        out.carry_saved_bytes = a.carry_saved_bytes;
        out.psr_calls = a.psr_calls;
        out.psr_replaced = a.psr_replaced;
        out.psr_bytes_saved_est = a.psr_bytes_saved_est;
        out.coprune_calls = a.coprune_calls;
        out.coprune_pruned = a.coprune_pruned;
        out.coprune_bytes_saved_est = a.coprune_bytes_saved_est;
        out.ostinato_pin_hits = a.ostinato_pin_hits;
        out.cycle_pin_c2_hits = a.cycle_pin_c2_hits;
        out.cycle_pin_broken = a.cycle_pin_broken;
        out.dyn_floor_rejects = a.dyn_floor_rejects;
        out.hybrid_cpu_routed = a.hybrid_cpu_routed;
        out.hybrid_gpu_routed = a.hybrid_gpu_routed;
    }

    void live_stats(llama_chonk_live_stats & out) const {
        stats now = stats_small;
        size_t n_multi = hetero.n_multi;
        const auto a = snapshot(now, &n_multi, true);
        publish_split(out, a);
        out.host_remain_bytes = host_snapshot().host_remain();
        for (const auto & g : groups) {
            if (!g.layers.empty()) {
                out.slots += g.n_slots;
                out.layers += g.layers.size();
                out.n_cycle_pinned += g.lru.n_cycle_pinned;
                out.n_dyn_free += g.lru.n_dyn_free();
                out.dyn_floor += g.lru.dyn_floor;
            }
        }
        for (const device & d : devices) {
            out.cache_bytes += d.buf_size;
        }
        out.moe_cache         = true;
        out.borrow_bytes      = borrow_active() ? borrow_size(nullptr) : 0;
        out.hits = a.vram_hits;
        out.misses = a.misses();
        out.cpu_misses = a.cpu_misses;
        out.h2d_bytes = a.h2d_bytes;
        if (reader) {
            out.nvme_direct_bytes = reader->bytes;
            out.nvme_direct_reads = reader->reads;
            out.nvme_direct_us    = reader->read_us;
        }
        out.prefill_batches   = bulk.batches;
        out.prefill_layers    = bulk.staged;
        out.prefill_h2d_bytes = bulk.h2d;
        out.prefill_d2d_bytes = bulk.d2d;
        out.tokens_counted    = json_stats || chonk_profile;
        out.receipt           = stats_json(now, n_multi).substr(strlen("MOE_CACHE_STATS "));
        out.ostinato          = ostinato_cfg.enabled;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            out.ostinato_pinned_slots += g.lru.n_pinned;
            out.ostinato_rebalances   += g.ostinato_rebalances;
            out.ostinato_swaps        += g.ostinato_swaps;
        }
        out.loop_vram_protect = loop_vram_protect && schedule.is_looped();
        if (host_tier && host_tier->active()) {
            const auto ht = host_tier->stats();
            out.loop_carry                = true;
            out.loop_carry_pinned         = ht.is_pinned;
            out.loop_carry_bytes          = ht.used_bytes;
            out.loop_carry_slots          = ht.n_slots;
            out.loop_carry_rows_admit     = ht.n_rows_admit;
            out.loop_carry_lookups        = ht.lookups;
            out.loop_carry_hits           = ht.hits;
            out.loop_carry_c2_hits        = ht.c2_hits;
            out.loop_carry_saved_bytes    = ht.saved_bytes;
            out.loop_carry_c2_saved_bytes = ht.c2_saved_bytes;
            out.loop_carry_evictions      = ht.evictions;

            out.host_tier                 = true;
            out.host_tier_pinned          = ht.is_pinned;
            out.host_tier_looped_only     = ht.looped_only;
            out.host_tier_policy          = chonk::host_tier_policy_name(ht.policy);
            out.host_tier_bytes           = ht.used_bytes;
            out.host_tier_pinned_bytes    = ht.pinned_bytes;
            out.host_tier_pageable_bytes  = ht.pageable_bytes;
            out.host_tier_slots           = ht.n_slots;
            out.host_tier_classes         = ht.n_classes;
            out.host_tier_chunks          = ht.n_chunks;
            out.host_tier_rows_admit      = ht.n_rows_admit;
            out.host_tier_lookups         = ht.lookups;
            out.host_tier_hits            = ht.hits;
            out.host_tier_misses          = ht.misses;
            out.host_tier_c2_hits         = ht.c2_hits;
            out.host_tier_saved_bytes     = ht.saved_bytes;
            out.host_tier_evictions       = ht.evictions;
            out.host_tier_ghost_hits      = ht.ghost_hits;
        }
    }

    // Wave A2: lightweight, allocation-free cumulative counters for per-round speculation control.
    void fast_counters(llama_chonk_moe_counters & out, bool sync = false) const {
        out = {};
        out.valid = true;
        stats now = stats_small;
        const auto a = snapshot(now, nullptr, sync);
        publish_split(out, a);
        for (const auto & g : groups) {
            out.n_layers += (uint32_t) g.layers.size();
        }
        out.hits = a.vram_hits;
        out.misses = a.gpu_fills();
        out.cpu_misses = a.cpu_misses;
        out.h2d_bytes = a.h2d_bytes;
        out.nvme = a.vram_miss_nvme != 0;
    }

    void runtime_status(llama_chonk_runtime_status & out) const {
        out.moe_cache = true;
        out.ostinato  = ostinato_cfg.enabled;
        for (const device & d : devices) {
            out.moe_cache_bytes += d.buf_size;
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.layers.empty()) {
                continue;
            }
            out.n_groups++;
            out.n_groups_in_graph += g.dev.ok ? 1 : 0;
            if (ostinato_cfg.enabled && ostinato_group_eligible((int32_t) ig)) {
                if (g.warmed) {
                    out.ostinato_pinned_slots += g.lru.n_pinned;
                } else if (const chonk::ExpertSet * aset = ostinato_active_set(); aset != nullptr && aset->n_expert == g.lru.n_expert) {
                    const int64_t max_ig_tok = g.dev.ok ? g.dev.max_in_graph : (int64_t) configured_max_in_graph();
                    std::vector<chonk::ExpertSet::Row> rows;
                    rows.reserve(g.layers.size());
                    for (int32_t il : g.layers) {
                        rows.push_back({ il, ggml_get_name(layers[il].experts[0]), std::max<int32_t>(1, schedule.visit_weight(il)) });
                    }
                    const auto plan = chonk::OstinatoPlanner::plan_static(
                        ostinato_cfg, *aset, rows, g.n_slots, g.lru.n_expert, n_expert_used, max_ig_tok);
                    out.ostinato_pinned_slots += (int32_t) plan.pinned.size();
                }
                out.ostinato_rebalances += g.ostinato_rebalances;
                out.ostinato_swaps      += g.ostinato_swaps;
            }
        }
        out.borrow_bytes = borrow_active() ? borrow_size(nullptr) : 0;
        out.evict        = evict_policy_name(evict_policy);
        out.prefetch     = prefetch && out.n_groups_in_graph > 0;
    }

    bool profile_snapshot(llama_chonk_moe_snapshot & out) const {
        out = {};
        if (!chonk_profile) {
            return false;
        }
        out.enabled = true;
        out.tokens  = tokens;
        out.prefill_batches         = bulk.batches;
        out.prefill_layers_staged   = bulk.staged;
        out.prefill_h2d_bytes       = bulk.h2d;
        out.prefill_d2d_bytes       = bulk.d2d;
        out.prefill_selected_pairs  = bulk.selected;
        out.prefill_prestaged_pairs = bulk.prestaged;
        out.prefill_prestage_hits   = bulk.prestage_hits;
        out.prefill_ids_ms          = bulk.ids_ms;
        out.prefill_stage_ms        = bulk.stage_ms;
        out.prefill_drain_ms        = bulk.drain_ms;

        const size_t n_layer = layers.size();
        const int64_t want_clock = (int64_t) (n_layer + 5 + n_layer*8 + (tail.threshold ? 2 : 0));
        std::vector<int64_t> dev_layer_buf;

        out.groups.reserve(groups.size());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            size_t expert_bytes = 0;
            for (const ggml_tensor * t : g.ref) {
                expert_bytes += t->nb[2];
            }
            const bool has_dev_prof = g.dev.ok && g.dev.clock != nullptr && g.dev.clock->data != nullptr && g.dev.clock->ne[0] == want_clock;
            if (has_dev_prof) {
                ggml_backend_synchronize(devices[g.id].backend);
                dev_layer_buf.assign(n_layer*8, 0);
                ggml_backend_tensor_get(g.dev.clock, dev_layer_buf.data(),
                        (n_layer + 5)*sizeof(int64_t), n_layer*8*sizeof(int64_t));
            }
            llama_chonk_moe_group_stats gs;
            gs.ig           = (int32_t) ig;
            gs.n_slots      = g.n_slots;
            gs.borrowed     = is_borrowed((int32_t) ig);
            gs.borrow_fills = (devices[g.id].borrow.ig == (int32_t) ig) ? (uint64_t) devices[g.id].n_fill : 0;
            gs.expert_bytes = (uint64_t) expert_bytes;
            for (int32_t il : g.layers) {
                llama_chonk_moe_layer_stats ls;
                ls.il       = il;
                ls.ig       = (int32_t) ig;
                ls.borrowed = gs.borrowed;
                uint64_t dev_gpu_misses = 0;
                if (has_dev_prof) {
                    const int64_t * pl = dev_layer_buf.data() + (size_t) il*8;
                    ls.selected          += (uint64_t) pl[0];
                    ls.distinct          += (uint64_t) pl[1];
                    ls.hits              += (uint64_t) pl[2];
                    ls.gpu_misses        += (uint64_t) pl[3];
                    ls.cpu_misses        += (uint64_t) pl[4];
                    ls.evicted           += (uint64_t) pl[5];
                    ls.prefetched_issued += (uint64_t) pl[6];
                    ls.prefetched_warm   += (uint64_t) pl[7];
                    dev_gpu_misses        = (uint64_t) pl[3];
                }
                if ((size_t) il < prof_host_layer.size()) {
                    const auto & hl = prof_host_layer[il];
                    ls.selected   += (uint64_t) hl[0];
                    ls.distinct   += (uint64_t) hl[1];
                    ls.hits       += (uint64_t) hl[2];
                    ls.gpu_misses += (uint64_t) hl[3];
                    ls.cpu_misses += (uint64_t) hl[4];
                    ls.evicted    += (uint64_t) hl[5];
                    ls.copied_bytes += prof_host_layer_bytes[il];
                }
                ls.copied_bytes += dev_gpu_misses * (uint64_t) expert_bytes;
                gs.selected          += ls.selected;
                gs.distinct          += ls.distinct;
                gs.hits              += ls.hits;
                gs.gpu_misses        += ls.gpu_misses;
                gs.cpu_misses        += ls.cpu_misses;
                gs.copied_bytes      += ls.copied_bytes;
                gs.evicted           += ls.evicted;
                gs.prefetched_issued += ls.prefetched_issued;
                gs.prefetched_warm   += ls.prefetched_warm;
                out.layers.push_back(ls);
            }
            out.selected          += gs.selected;
            out.distinct          += gs.distinct;
            out.hits              += gs.hits;
            out.gpu_misses        += gs.gpu_misses;
            out.cpu_misses        += gs.cpu_misses;
            out.copied_bytes      += gs.copied_bytes;
            out.evicted           += gs.evicted;
            out.prefetched_issued += gs.prefetched_issued;
            out.prefetched_warm   += gs.prefetched_warm;
            out.borrow_fills      += gs.borrow_fills;
            out.groups.push_back(gs);
        }
        return true;
    }

    // host-side only, with the upload paths of copy(), recording the LRU directly
    size_t warmup_group(int32_t ig) {
        group & g = groups[ig];
        const int32_t id = g.id;
        ggml_backend_t backend = devices[id].backend;
        const int32_t n_expert = g.ref[0]->ne[2];
        size_t group_bytes = 0;
        int32_t slot = 0;
        for (int32_t il : g.layers) {
            if (slot >= g.n_slots) {
                break;
            }
            layer & l = layers[il];
            const int32_t count = std::min<int32_t>(n_expert, g.n_slots - slot);
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                const bool use_reader = reader && !pins.has(w);
                if (!g.host) {
                    read_upload(w, 0, bank, (size_t) slot*expert_size, (size_t) count*expert_size);
                } else if (use_reader) {
                    uploads.push_back({ bank, (size_t) slot*expert_size, (const uint8_t *) w->data, (size_t) count*expert_size });
                    reader->upload(backend, uploads);
                    uploads.clear();
                } else {
                    ggml_backend_tensor_set_async(backend, bank, w->data, (size_t) slot*expert_size, (size_t) count*expert_size);
                }
                group_bytes += (size_t) count*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data(), (size_t) slot*scale_size, (size_t) count*scale_size);
                        group_bytes += (size_t) count*scale_size;
                    }
                }
            }
            // one use per expert: crf = 1, class 0 (or balanced SLRU/S3-FIFO queue), without advancing the clocks
            for (int32_t e = 0; e < count; ++e) {
                const int32_t s = slot + e;
                const int32_t key = g.lru.make_key(il, e);
                g.lru.use(il, key);
                g.lru.key_of[s] = key;
                g.lru.slot_map[il][e] = s;
                if (g.lru.evict_policy == 2) {
                    const int32_t w_cap = std::max<int32_t>(1, (g.lru.n_slots * 2 + 50) / 100);
                    const int32_t q = g.lru.head[3] < w_cap ? 0 : 1;
                    g.lru.move(s, q);
                    g.lru.head[3 + q]++;
                } else if (g.lru.evict_policy == 3) {
                    g.lru.last_use[key] = 0;
                    g.lru.list_of[s] = (int8_t) (g.lru.list_of[s] & 0x7);
                    const int32_t s_cap = std::max<int32_t>(1, (g.lru.n_slots * 10 + 50) / 100);
                    const int q = g.lru.head[3] < s_cap ? 0 : 1;
                    g.lru.move(s, q);
                    g.lru.head[3 + q]++;
                } else {
                    g.lru.move(s, g.lru.class_of(key));
                }
                g.lru.n_filled++;
            }
            slot += count;
        }
        ggml_backend_synchronize(backend);
        g.dev.host_newer = true;
        return group_bytes;
    }

    void warmup() {
        if (warmup_done) {
            return;
        }
        warmup_done = true;
        const char * env_warmup = getenv("LLAMA_MOE_CACHE_WARMUP");
        if (env_warmup != nullptr && *env_warmup != '\0' && atoi(env_warmup) == 0) {
            LLAMA_LOG_INFO("%s: disabled by LLAMA_MOE_CACHE_WARMUP=0\n", __func__);
            return;
        }
        if (groups.empty()) {
            return;
        }
        const int64_t t_all = ggml_time_us();
        size_t total_bytes = 0;
        int32_t n_slots_total = 0;
        int32_t n_slots_populated = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                LLAMA_LOG_INFO("%s: group %zu %s skipped: no slots\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft));
                continue;
            }
            n_slots_total += g.n_slots;
            if (is_borrowed((int32_t) ig)) {
                LLAMA_LOG_INFO("%s: group %zu %s skipped: borrowed, its banks exist only in small-ubatch graphs\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft));
                continue;
            }
            if (g.lru.n_filled > 0) {
                LLAMA_LOG_INFO("%s: group %zu %s skipped: already filled (%d/%d slots)\n", __func__, ig, ggml_backend_buft_name(devices[g.id].buft), g.lru.n_filled, g.n_slots);
                continue;
            }
            total_bytes += warmup_group((int32_t) ig);
            n_slots_populated += g.lru.n_filled;
        }
        if (n_slots_total > 0) {
            LLAMA_LOG_INFO("%s: populated %d/%d MoE cache slots, %.2f GiB in %.2f s\n",
                __func__, n_slots_populated, n_slots_total, total_bytes/1024.0/1024.0/1024.0, (ggml_time_us() - t_all)/1000000.0);
        }
    }

    void log_stats() const {
        const bool any_coprune = std::any_of(groups.begin(), groups.end(), [](const group & g) { return g.coprune_enabled && g.coprune_state != nullptr; });
        const bool any_psr     = std::any_of(groups.begin(), groups.end(), [](const group & g) { return g.psr_enabled && g.psr_state != nullptr; });
        if (any_coprune || any_psr) {
            stats dummy = stats_small;
            const auto a = snapshot(dummy, nullptr, true);
            if (any_coprune) {
                LLAMA_LOG_INFO("[chonk] coprune: summary calls=%" PRIu64 " pruned=%" PRIu64 " slots_zeroed=%" PRIu64 " nvme_pruned=%" PRIu64 " bytes_saved_est=%" PRIu64 "\n",
                    a.coprune_calls, a.coprune_pruned, a.coprune_slots_zeroed, a.coprune_nvme_pruned, a.coprune_bytes_saved_est);
            }
            if (any_psr) {
                LLAMA_LOG_INFO("[chonk] psr: summary calls=%" PRIu64 " replaced=%" PRIu64 " bytes_saved_est=%" PRIu64 "\n",
                    a.psr_calls, a.psr_replaced, a.psr_bytes_saved_est);
            }
        }
        if (hopt_cfg.enabled) {
            uint64_t evicts = 0, updates = 0;
            for (const group & g : groups) {
                evicts  += g.lru.hopt_belady_evicts;
                updates += g.hopt_hints.updates;
            }
            LLAMA_LOG_INFO("[chonk] hopt_belady: summary horizon=%u hint_updates=%" PRIu64 " belady_evicts=%" PRIu64 "\n",
                (unsigned) hopt_cfg.horizon, updates, evicts);
        }
        if (report_tail) {
            int64_t pruned = 0, misses = 0;
            for (const group & g : groups) {
                if (!g.dev.ok || !g.dev.clock->data) { continue; }
                int64_t counts[2];
                ggml_backend_synchronize(devices[g.id].backend);
                ggml_backend_tensor_get(g.dev.clock, counts, ggml_nbytes(g.dev.clock) - sizeof(counts), sizeof(counts));
                pruned += counts[0];
                misses += counts[1];
            }
            const double prune_pct = misses ? 100.0*double(pruned)/double(misses) : 0.0;
            LLAMA_LOG_INFO("chonk: cold_tail_pruned=%" PRId64 " cold_tail_total_misses=%" PRId64 " cold_tail_prune_pct=%.4f\n",
                pruned, misses, prune_pct);
            if (json_stats) {
                fprintf(stderr, "chonk: cold_tail_pruned=%" PRId64 " cold_tail_total_misses=%" PRId64 " cold_tail_prune_pct=%.4f\n",
                    pruned, misses, prune_pct);
            }
        }
        if (json_stats) {
            fprintf(stderr, "%s\n", stats_json(stats_small, hetero.n_multi).c_str());
        }
        if (chonk_profile) {
            llama_chonk_moe_snapshot snap;
            if (profile_snapshot(snap)) {
                if (cold_auto || (cold.enabled && cpu_share == 0)) {
                    for (const auto & l : snap.layers) {
                        fprintf(stderr, "CHONK_PROFILE {\"event\":\"fiddler_layer\",\"il\":%d,\"cap\":%d,"
                                "\"cpu_misses\":%" PRIu64 ",\"gpu_misses\":%" PRIu64 ",\"copied_bytes\":%" PRIu64
                                ",\"direct_us\":%" PRIu64 "}\n",
                                (int) l.il, cold.max_rows, l.cpu_misses, l.gpu_misses, l.copied_bytes,
                                cold_direct_us.empty() ? uint64_t(0) : cold_direct_us[l.il]);
                    }
                }
                fprintf(stderr,
                        "CHONK_PROFILE {\"event\":\"moe_final\",\"tokens\":%zu,\"layers\":%zu"
                        ",\"selected\":%" PRIu64 ",\"distinct\":%" PRIu64 ",\"hits\":%" PRIu64
                        ",\"gpu_misses\":%" PRIu64 ",\"cpu_misses\":%" PRIu64 ",\"copied_bytes\":%" PRIu64
                        ",\"evicted\":%" PRIu64 ",\"prefetched_issued\":%" PRIu64 ",\"prefetched_warm\":%" PRIu64
                        ",\"borrow_fills\":%" PRIu64 ",\"prefill_h2d_bytes\":%" PRIu64
                        ",\"prefill_d2d_bytes\":%" PRIu64 ",\"prefill_selected_pairs\":%" PRIu64
                        ",\"prefill_prestaged_pairs\":%" PRIu64 ",\"prefill_prestage_hits\":%" PRIu64 "}\n",
                        (size_t) snap.tokens, snap.layers.size(),
                        snap.selected, snap.distinct, snap.hits,
                        snap.gpu_misses, snap.cpu_misses, snap.copied_bytes,
                        snap.evicted, snap.prefetched_issued, snap.prefetched_warm,
                        snap.borrow_fills, snap.prefill_h2d_bytes,
                        snap.prefill_d2d_bytes, snap.prefill_selected_pairs,
                        snap.prefill_prestaged_pairs, snap.prefill_prestage_hits);
            }
        }
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB in %zu reads, %.2f GB/s%s\n", reader->bytes/1024.0/1024.0, reader->reads,
                reader->read_us > 0 ? reader->bytes/1000.0/reader->read_us : 0.0, reader->ok ? "" : ", disabled after a failed read");
        }
        if (loop_vram_protect && schedule.is_looped()) {
            LLAMA_LOG_INFO("[chonk] loop_vram_protect: active for looped rows [%d, %d) x%d\n",
                schedule.loop_start, schedule.loop_end, schedule.loop_cycles);
        }
        if (host_tier && host_tier->active()) {
            const auto ht = host_tier->stats();
            LLAMA_LOG_INFO("[chonk] %s: policy=%s lookups=%" PRIu64 " hits=%" PRIu64 " (%.2f%%) c2_hits=%" PRIu64 " saved=%.2f MiB (c2=%.2f MiB) evictions=%" PRIu64 " ghost_hits=%" PRIu64 " aborts=%" PRIu64 " full=%" PRIu64 "\n",
                host_tier_cfg.budget_mib != 0 ? "host_tier" : "loop_carry",
                chonk::host_tier_policy_name(ht.policy),
                ht.lookups, ht.hits, ht.lookups ? 100.0 * double(ht.hits) / double(ht.lookups) : 0.0,
                ht.c2_hits, ht.saved_bytes / 1048576.0, ht.c2_saved_bytes / 1048576.0,
                ht.evictions, ht.ghost_hits, ht.stage_aborts, ht.stage_full);
        }
        for (const device & d : devices) {
            if (d.borrow.ig >= 0) {
                LLAMA_LOG_INFO("llama_moe_cache: %s compute buffer: %zu layers, %d slots, filled %lld times\n", ggml_backend_buft_name(d.buft),
                    groups[d.borrow.ig].layers.size(), groups[d.borrow.ig].n_slots, (long long) d.n_fill);
            }
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

#ifdef LLAMA_TEST_MOE_INPUTS
// Also declared in tests/chonk/test-chonk-core.cpp.
struct llama_test_moe_split {
    std::vector<int32_t> cpu, gpu, cached; // misses left to the CPU, copied misses, cached experts of the layer
    std::vector<float>   crf;
    size_t n_hit = 0, n_single = 0, n_multi = 0;
};
struct llama_test_moe_cold {
    std::vector<float> out;
    int32_t     cap      = 0;
    size_t      n_sparse = 0, n_views = 0;
    std::string json;
};

// Exercise the production input objects without a GPU constructor or kernels.
// All tensors here have CPU storage, including the simulated device tables.
// a copy of this declaration is in tests/chonk/test-chonk-seams-2a.cpp
struct llama_test_moe_rows {
    int32_t n_rows = 0;
    std::vector<ggml_tensor *> banks;
    std::function<int32_t(int32_t)> row_of, visit_weight;
    std::function<int32_t(int32_t, int32_t)> slot_of, edge;
    std::function<bool(const chonk::VisitSchedule &)> set_schedule;
    std::function<int32_t()> next_row;
    std::function<std::array<size_t, 3>()> stats; // hits, misses, bytes
    std::function<std::vector<int32_t>()> prefill;
    std::function<int32_t(const chonk::ExpertSet &)> warm_up;
    std::function<bool(int32_t, std::vector<int32_t>)> lookup;
};

struct llama_test_moe_inputs {
    using cache = llama_moe_cache::impl;
    static std::shared_ptr<cache> make_cache(ggml_backend_t backend) {
        auto c = std::make_shared<cache>();
        auto & d = c->devices.emplace_back();
        d.backend = backend;
        d.buft = ggml_backend_cpu_buffer_type();
        d.borrow.ig = 0;
        c->borrow_n_tokens = 32;
        auto & g = c->groups.emplace_back();
        g.id = 0;
        g.layers = { 0 };
        g.n_slots = 2;
        g.lru.init(1, 2, 2);
        auto * ctx = (c->ctx_host = cache::init_ctx(6)).get();
        c->layers.emplace_back().slot_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 2);
        g.dev.map      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
        g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4);
        g.dev.crf      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
        g.dev.last_use = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 2);
        g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 6);
        c->buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, d.buft));
        ggml_backend_buffer_clear(c->buf_host.get(), 0);
        return c;
    }

    static std::function<bool(llm_graph_result &, ggml_tensor *, ggml_tensor *)> make(ggml_backend_t backend) {
        auto c = make_cache(backend);
        return [c](llm_graph_result & res, ggml_tensor * bank, ggml_tensor * scale) {
            if (bank) {
                auto borrow = std::make_unique<cache::borrow_input>(c.get());
                borrow->devs[0].banks = { bank };
                borrow->devs[0].scale_banks.resize(1);
                borrow->devs[0].scale_banks[0][LLAMA_MOE_CACHE_SCALE_INPUT] = scale;
                auto * b = res.add_input(std::move(borrow));
                auto * lookup = res.add_input(std::make_unique<cache::input>(c.get(), 0, true));
                b->set_input(nullptr);
                lookup->set_input(nullptr);
            }
            const auto & group = c->groups[0];
            const auto & banks = static_cast<cache::borrow_input *>(res.inputs[res.inputs.size()-2].get())->devs[0];
            return group.banks == banks.banks && group.scale_banks == banks.scale_banks &&
                    group.dev.dev_newer && !group.dev.host_newer && *(int32_t *) group.dev.map->data == -1 &&
                    *(float *) group.scale_banks[0][LLAMA_MOE_CACHE_SCALE_INPUT]->data == 1.0f;
        };
    }

    // Two expert tensors, the second one with a scale, in the borrowed group next to a persistent group.
    // Returns the line of the first failed check, 0 if all passed.
    static int borrow(ggml_backend_t backend) {
#define MOE_CHECK(x) do { if (!(x)) return __LINE__; } while (0)
        auto c = make_cache(backend);
        auto & d = c->devices[0];

        ggml_context_ptr arena(ggml_init({ 64*ggml_tensor_overhead(), nullptr, true }));
        ggml_backend_buffer_ptr storage(ggml_backend_alloc_buffer(backend, 4096));
        ggml_backend_buffer_clear(storage.get(), 0);
        auto * base = static_cast<char *>(ggml_backend_buffer_get_base(storage.get()));
        auto bank = [&](size_t offset) {
            auto * t = ggml_new_tensor_3d(arena.get(), GGML_TYPE_F32, 4, 2, 3);
            ggml_backend_tensor_alloc(storage.get(), t, base + offset);
            return t;
        };
        auto scale = [&](size_t offset) {
            auto * t = ggml_new_tensor_1d(arena.get(), GGML_TYPE_F32, 3);
            ggml_backend_tensor_alloc(storage.get(), t, base + offset);
            return t;
        };
        auto graph = [&](size_t bank0, size_t bank1, size_t scale1) {
            auto inp = std::make_unique<cache::borrow_input>(c.get());
            inp->devs[0].banks = { bank(bank0), bank(bank1) };
            inp->devs[0].scale_banks.resize(2);
            inp->devs[0].scale_banks[1][LLAMA_MOE_CACHE_SCALE_INPUT] = scale(scale1);
            return inp;
        };
        auto filled = [](const ggml_tensor * t, char value) {
            const char * data = (const char *) t->data;
            return std::all_of(data, data + ggml_nbytes(t), [&](char x) { return x == value; });
        };

        auto & persistent = c->groups.emplace_back();
        persistent.id = 0;
        persistent.n_slots = 2;
        persistent.banks = { bank(3072) };
        persistent.scale_banks.resize(1);
        persistent.scale_banks[0][LLAMA_MOE_CACHE_SCALE_INPUT] = scale(3584);
        const auto persistent_banks  = persistent.banks;
        const auto persistent_scales = persistent.scale_banks;
        memset(persistent.banks[0]->data, 0x55, ggml_nbytes(persistent.banks[0]));
        auto & g = c->groups[0];
        auto * slots = (int32_t *) c->layers[0].slot_map->data;

        // each graph differs from the previous one in one address, the scale is not zeroed but set to one
        const size_t layouts[][3] = { {0, 256, 512}, {0, 1024, 512}, {0, 1024, 1536}, {2048, 1024, 1536} };
        std::unique_ptr<cache::borrow_input> inp;
        for (const auto & layout : layouts) {
            const int64_t n_fill = d.n_fill;
            inp = graph(layout[0], layout[1], layout[2]);
            auto & db = inp->devs[0];
            for (auto * t : db.banks) {
                memset(t->data, 0x55, ggml_nbytes(t));
            }
            memset(db.scale_banks[1][LLAMA_MOE_CACHE_SCALE_INPUT]->data, 0x55, 3*sizeof(float));
            g.dev.host_newer = false;
            slots[0] = 0;
            inp->set_input(nullptr);
            MOE_CHECK(d.n_fill == n_fill + 1 && g.dev.host_newer);
            MOE_CHECK(slots[0] == g.lru.empty && g.lru.n_filled == 0);
            MOE_CHECK(g.banks == db.banks && g.scale_banks == db.scale_banks);
            MOE_CHECK(filled(g.banks[0], 0) && filled(g.banks[1], 0));
            MOE_CHECK(((float *) g.scale_banks[1][LLAMA_MOE_CACHE_SCALE_INPUT]->data)[2] == 1.0f);

            // other tensors at the same addresses: the banks keep their experts
            inp = graph(layout[0], layout[1], layout[2]);
            memset(inp->devs[0].banks[1]->data, 0x33, ggml_nbytes(inp->devs[0].banks[1]));
            inp->set_input(nullptr);
            MOE_CHECK(d.n_fill == n_fill + 1 && g.banks == inp->devs[0].banks && filled(g.banks[1], 0x33));
        }

        c->borrow_invalidate();
        MOE_CHECK(d.borrow.buf == nullptr && g.banks.empty() && g.scale_banks.empty());
        MOE_CHECK(persistent.banks == persistent_banks && persistent.scale_banks == persistent_scales);
        MOE_CHECK(filled(persistent.banks[0], 0x55));

        // the same graph is filled again
        const int64_t n_fill = d.n_fill;
        inp->set_input(nullptr);
        MOE_CHECK(d.n_fill == n_fill + 1 && filled(g.banks[1], 0));

        // a device without a borrowed group has nothing to clear
        d.borrow.ig = -1;
        c->borrow_invalidate();
        MOE_CHECK(g.banks == inp->devs[0].banks && persistent.banks == persistent_banks);
        return 0;
#undef MOE_CHECK
    }

    // CHONK_HETERO_MOE=1 counts multi-row misses on the device. The live stats show them before download() collects them.
    // Returns the line of the first failed check, 0 if all passed.
    static int live_hetero(ggml_backend_t backend) {
#define MOE_CHECK(x) do { if (!(x)) return __LINE__; } while (0)
        // the cache reads carry again when it is destroyed, so carry must outlive it
        ggml_context_ptr ctx(cache::init_ctx(1));
        ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        auto * carry = (int32_t *) t->data;
        auto c = make_cache(backend);
        auto & g = c->groups[0];
        g.dev.carry = t;
        g.lru.slot_map[0] = (int32_t *) c->layers[0].slot_map->data; // download() writes it
        carry[0] = 4; // the cap
        carry[1] = 5; // the count
        c->hetero.on = true;
        c->hetero.init(1, 4);
        c->hetero.n_multi = 3;
        g.dev.dev_newer = true;

        auto shows = [&](const char * text) {
            llama_chonk_live_stats out;
            c->live_stats(out);
            return out.receipt.find(text) != std::string::npos;
        };
        const char * total = "\"hetero_gpu_multihit\":8,";
        MOE_CHECK(shows(total) && shows(total));
        MOE_CHECK(c->hetero.n_multi == 3 && carry[0] == 4 && carry[1] == 5 && g.dev.dev_newer);
        c->download(g);
        MOE_CHECK(c->hetero.n_multi == 8 && carry[0] == 4 && carry[1] == 0);
        MOE_CHECK(shows(total));
        g.dev.dev_newer = true;
        MOE_CHECK(shows(total));
        c->hetero.on = false;
        MOE_CHECK(!shows("hetero_"));
        return 0;
#undef MOE_CHECK
    }

    // The production planner. It starts with all slots in use, as the CPU part needs.
    static std::function<llama_test_moe_split(int32_t, const std::vector<int32_t> &, int32_t, int32_t, int32_t, int32_t)>
            planner(int32_t n_layer, int32_t n_expert, int32_t n_slots, int32_t n_used) {
        struct state {
            moe_cache_lru lru;
            std::vector<int32_t> slots;
        };
        auto s = std::make_shared<state>();
        s->lru.init(n_layer, n_expert, n_slots);
        s->slots.assign((size_t) n_layer*n_expert, s->lru.empty);
        for (int32_t il = 0; il < n_layer; ++il) {
            s->lru.slot_map[il] = &s->slots[(size_t) il*n_expert];
        }
        // m_star 0: without CHONK_HETERO_MOE
        return [=](int32_t il, const std::vector<int32_t> & ids, int32_t n_tokens, int32_t m_star, int32_t cap, int32_t max_per_layer) {
            llama_test_moe_split res;
            std::vector<moe_cache_lru::fill> fills, cpu;
            moe_cache_lru::cold_opts cold;
            cold.enabled       = max_per_layer > 0;
            cold.max_per_layer = max_per_layer;
            if (m_star > 0) {
                cold.max_rows = m_star - 1;
                cold.max_crf  = chonk_hetero::MAX_CRF;
                cold.hetero   = true;
                cold.cap      = cap;
                cold.n_single = &res.n_single;
                cold.n_multi  = &res.n_multi;
            }
            GGML_ASSERT(s->lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_used, [](size_t) { return size_t(0); },
                    fills, cpu, res.n_hit, nullptr, nullptr, cold));
            for (const auto & f : fills) { res.gpu.push_back(f.expert); }
            for (const auto & f : cpu)   { res.cpu.push_back(f.expert); }
            for (int32_t e = 0; e < n_expert; ++e) {
                if (s->slots[(size_t) il*n_expert + e] < n_slots) { res.cached.push_back(e); }
            }
            res.crf.assign(s->lru.crf.begin() + (size_t) il*n_expert, s->lru.crf.begin() + (size_t) (il + 1)*n_expert);
            return res;
        };
    }

    // The production cold worker pool on host memory. The returned function is the device: it posts a request and reports its times.
    // up and down: MXFP4 experts of one layer. Empty without the AVX-512 kernels.
    static std::function<llama_test_moe_cold(const std::vector<int32_t> &, const std::vector<float> &, uint32_t, uint32_t)>
            pool(int32_t n_embd, int32_t n_ff, int32_t n_used, const std::vector<uint8_t> & up, const std::vector<uint8_t> & down, bool sparse, bool hetero) {
        if (!chonk_a03_avx512_available()) {
            return {};
        }
        const int32_t max_tok = 32, n_threads = 3;
        const int64_t n_expert = (int64_t) (up.size()/(ggml_row_size(GGML_TYPE_MXFP4, n_embd)*n_ff));
        auto c = std::make_shared<cache>(n_used);
        c->groups.emplace_back().layers = { 0 };
        auto * ctx = (c->ctx_host = cache::init_ctx(2)).get();
        auto & l = c->layers.emplace_back();
        l.ig = 0;
        l.direct_cold = true;
        l.experts = { ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, n_embd, n_ff, n_expert), ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, n_ff, n_embd, n_expert) };
        c->buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(up.size() == ggml_nbytes(l.experts[0]) && down.size() == ggml_nbytes(l.experts[1]));
        memcpy(l.experts[0]->data, up.data(),   up.size());
        memcpy(l.experts[1]->data, down.data(), down.size());

        c->cold.enabled       = true;
        c->cold.pin           = false;
        c->cold.max_per_layer = 8;
        c->cold_relu_clamp    = 16.0f;
        if (hetero) {
            c->hetero.on = true;
            c->hetero.init(1, chonk_hetero::START_CAP);
        }
        // as init_host_part
        auto & hp = c->hp;
        const size_t n_ids    = (size_t) max_tok*n_used;
        const size_t size_ids = GGML_PAD(n_ids*sizeof(int32_t), 64);
        hp.cold_off_hids = sizeof(moe_cache_cold_ctrl);
        hp.cold_off_sel  = hp.cold_off_hids + size_ids;
        hp.cold_off_inp  = hp.cold_off_sel  + size_ids;
        hp.off_result    = hp.cold_off_inp  + GGML_PAD((size_t) n_embd*max_tok*sizeof(float), 64);
        hp.size          = hp.off_result    + n_embd*n_ids*sizeof(float);
        hp.buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), hp.size));
        hp.base = (uint8_t *) ggml_backend_buffer_get_base(hp.buf.get());
        memset(hp.base, 0, hp.size);
        hp.cold_max_tok    = max_tok;
        hp.cold_n_in       = n_embd;
        hp.cold_n_out      = n_embd;
        hp.cold_n_ff       = n_ff;
        hp.cold_a03_avx512 = true;
        hp.cold_ok         = true;
        hp.job_hfp32.resize(n_ids*n_ff);
        hp.job_tasks.reserve(n_ids);
        hp.job_occs.reserve(n_ids);
        hp.job_exp_map.assign(n_expert, -1);
        hp.job_tok_seen.resize(max_tok);
        hp.job_tok_list.reserve(max_tok);
        if (sparse) {
            hp.relu2_views = std::make_unique<chonk_relu2_views>(n_ff, n_embd, l.experts[1]->nb[1], n_expert, size_t(64) << 20);
        }
        for (int32_t wi = 0; wi < n_threads; ++wi) {
            hp.cold_threads.emplace_back([p = c.get(), wi] { p->cold_worker_loop(wi, -1); });
        }
        return [c, n_used, n_embd, seq = uint32_t(0)](const std::vector<int32_t> & ids, const std::vector<float> & x, uint32_t lane_ns, uint32_t wait_ns) mutable {
            auto & hp = c->hp;
            auto * ctrl = (moe_cache_cold_ctrl *) hp.base;
            memcpy(hp.base + hp.cold_off_hids, ids.data(), ids.size()*sizeof(int32_t));
            memcpy(hp.base + hp.cold_off_inp,  x.data(),   x.size()*sizeof(float));
            ctrl->count    = 1;
            ctrl->il       = 0;
            ctrl->n_used   = n_used;
            ctrl->n_tokens = (uint32_t) (ids.size()/n_used);
            moe_cold_store_release(&ctrl->req_seq, ++seq);
            while (moe_cold_load_acquire(&ctrl->done_seq) != seq) {
                std::this_thread::yield();
            }
            ctrl->lane_ns = lane_ns;
            ctrl->wait_ns = wait_ns;
            moe_cold_store_release(&ctrl->time_seq, seq);

            llama_test_moe_cold res;
            const float * out = (const float *) (hp.base + hp.off_result);
            res.out.assign(out, out + ids.size()*n_embd);
            res.cap      = c->hetero.on ? c->hetero.cap[0].load() : -1;
            res.n_sparse = hp.relu2_sparse.load();
            res.n_views  = hp.relu2_views ? hp.relu2_views->size() : 0;
            res.json     = c->hetero_json(c->hetero.n_multi);
            return res;
        };
    }

    // A cache of all routed layers of the model, looked up within the graph. For graphs that are built but not computed.
    static std::unique_ptr<llama_moe_cache> graph_cache(const llama_model & model, ggml_backend_t backend, int32_t n_used, int32_t fate_topk, bool sparse) {
        auto p = std::make_unique<cache>(n_used);
        auto & c = *p;
        auto & d = c.devices.emplace_back();
        d.backend = backend;
        d.buft    = ggml_backend_cpu_buffer_type();
        auto & g = c.groups.emplace_back();
        g.id      = 0;
        g.n_slots = 8;
        g.scale_rows.resize(2);
        c.n_layer_main = (int32_t) model.layers.size();
        c.fate_topk    = fate_topk;
        c.layers.resize(model.layers.size());
        auto * ctx = (c.ctx_host = cache::init_ctx(16 + c.layers.size())).get();
        for (size_t il = 0; il < model.layers.size(); ++il) {
            const auto & ml = model.layers[il];
            if (!ml.ffn_up_exps || !ml.ffn_down_exps) {
                continue;
            }
            auto & l = c.layers[il];
            l.ig       = 0;
            l.experts  = { ml.ffn_up_exps, ml.ffn_down_exps };
            l.slot_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, ml.ffn_up_exps->ne[2]);
            for (int32_t ip = 0; ip < 2; ++ip) {
                const ggml_tensor * w = l.experts[ip];
                if (g.banks.size() < 2) {
                    g.banks.push_back(ggml_new_tensor_3d(ctx, w->type, w->ne[0], w->ne[1], g.n_slots));
                }
                c.set_binding(w, { 0, (int32_t) il, ip, g.banks[ip], {} });
            }
            g.layers.push_back((int32_t) il);
        }
        GGML_ASSERT(!g.layers.empty());
        g.ref = c.layers[g.layers[0]].experts;
        const int64_t n_layer = (int64_t) c.layers.size(), n_expert = g.ref[0]->ne[2];
        g.lru.init((int32_t) n_layer, (int32_t) n_expert, g.n_slots);
        g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
        g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4);
        g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
        g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
        g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 5);
        g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) moe_cache_lru::device_tables().size());
        c.buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, d.buft));
        for (int32_t il : g.layers) {
            g.lru.slot_map[il] = (int32_t *) c.layers[il].slot_map->data;
        }
        g.dev.ok             = true;
        g.dev.max_in_graph   = 32;
        g.dev.sparse_capable = sparse;
        g.dev.sparse_layout.streak = chonk_sparse_layout::N_STREAK;
        return std::unique_ptr<llama_moe_cache>(new llama_moe_cache(std::move(p)));
    }

    // A cache in host memory whose layers have these expert tensors, looked up on the host.
    static llama_test_moe_rows rows(ggml_backend_t backend, const std::vector<std::vector<ggml_tensor *>> & experts, int32_t n_slots, int32_t policy) {
        auto c = std::make_shared<cache>();
        const int32_t n_layer  = (int32_t) experts.size();
        const int32_t n_expert = (int32_t) experts[0][0]->ne[2];
        auto & d = c->devices.emplace_back();
        d.backend = backend;
        d.buft    = ggml_backend_cpu_buffer_type();
        c->n_layer_main = n_layer;
        c->evict_policy = policy;
        c->layers.resize(n_layer);
        c->xlp.init(n_layer, n_expert, 2, 0.0f);
        c->ctx_host = cache::init_ctx(experts[0].size() + 2*n_layer + 1);
        auto * ctx  = c->ctx_host.get();
        auto & g = c->groups.emplace_back();
        g.id      = 0;
        g.n_slots = n_slots;
        g.ref     = experts[0];
        g.scale_rows.resize(g.ref.size());
        g.scale_banks.resize(g.ref.size());
        g.lru.init(n_layer, n_expert, n_slots, policy, 0);
        for (const auto * w : g.ref) {
            g.banks.push_back(ggml_new_tensor_3d(ctx, w->type, w->ne[0], w->ne[1], n_slots));
        }
        chonk::RowRegistry reg;
        for (int32_t il = 0; il < n_layer; ++il) {
            auto & l = c->layers[il];
            l.phys_il = reg.add(il, { 0, { experts[il].begin(), experts[il].end() }, {} });
            if (l.phys_il == il) {
                g.layers.push_back(il);
                l.ig       = 0;
                l.experts  = experts[il];
                l.scales.resize(l.experts.size());
                l.slot_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert);
                c->layer_of[l.slot_map] = { il, false };
            }
        }
        auto * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert);
        c->buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, d.buft));
        for (int32_t il : g.layers) {
            g.lru.slot_map[il] = (int32_t *) c->layers[il].slot_map->data;
            std::fill_n(g.lru.slot_map[il], n_expert, g.lru.empty);
        }
        c->share_rows();

        llama_test_moe_rows res;
        res.n_rows       = (int32_t) reg.size();
        res.banks        = g.banks;
        res.row_of       = [c](int32_t il) { return c->row_of(il); };
        res.slot_of      = [c](int32_t il, int32_t e) { return ((const int32_t *) c->layers[il].slot_map->data)[e]; };
        res.visit_weight = [c](int32_t il) { return c->schedule.visit_weight(c->row_of(il)); };
        res.set_schedule = [c](const chonk::VisitSchedule & s) { return c->set_schedule(s); };
        res.next_row     = [c] { return c->row_after(c->visit); };
        res.edge         = [c](int32_t visit, int32_t e) { return c->xlp.trans[visit][e][0].dst; };
        res.stats        = [c] { return std::array<size_t, 3>{ c->stats_small.hits, c->stats_small.misses, c->stats_small.bytes }; };
        res.prefill      = [c] {
            const auto il = c->prefill_layers();
            return std::all_of(il.begin(), il.end(), [&](int32_t i) { return c->prefill_can_stream(i); }) ? il : std::vector<int32_t>();
        };
        res.warm_up      = [c](const chonk::ExpertSet & set) {
            c->expert_set = set;
            c->warm_up(0);
            return c->groups[0].lru.n_filled;
        };
        res.lookup       = [=](int32_t il, std::vector<int32_t> ids) {
            ggml_context_ptr graph_ctx(ggml_init({ 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
            auto * sel = ggml_new_tensor_1d(graph_ctx.get(), GGML_TYPE_I32, (int64_t) ids.size());
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(graph_ctx.get(), backend));
            ggml_backend_tensor_set(sel, ids.data(), 0, ggml_nbytes(sel));
            auto * gf = ggml_new_graph(graph_ctx.get());
            ggml_build_forward_expand(gf, ggml_get_rows(graph_ctx.get(), dst, sel));
            c->layers[c->row_of(il)].n_used = (int32_t) ids.size();
            return c->copy(backend, c->layers[il].slot_map, dst, gf);
        };
        return res;
    }
};

llama_moe_cache::llama_moe_cache(std::unique_ptr<impl> pimpl) : pimpl(std::move(pimpl)) {}

std::function<llama_test_moe_split(int32_t, const std::vector<int32_t> &, int32_t, int32_t, int32_t, int32_t)>
        llama_test_moe_planner(int32_t n_layer, int32_t n_expert, int32_t n_slots, int32_t n_used) {
    return llama_test_moe_inputs::planner(n_layer, n_expert, n_slots, n_used);
}

std::function<llama_test_moe_cold(const std::vector<int32_t> &, const std::vector<float> &, uint32_t, uint32_t)>
        llama_test_moe_pool(int32_t n_embd, int32_t n_ff, int32_t n_used, const std::vector<uint8_t> & up, const std::vector<uint8_t> & down, bool sparse, bool hetero) {
    return llama_test_moe_inputs::pool(n_embd, n_ff, n_used, up, down, sparse, hetero);
}

std::unique_ptr<llama_moe_cache> llama_test_moe_graph_cache(const llama_model & model, ggml_backend_t backend, int32_t n_used, int32_t fate_topk, bool sparse) {
    return llama_test_moe_inputs::graph_cache(model, backend, n_used, fate_topk, sparse);
}

llama_test_moe_rows llama_test_make_moe_rows(ggml_backend_t backend, const std::vector<std::vector<ggml_tensor *>> & experts, int32_t n_slots, int32_t policy) {
    return llama_test_moe_inputs::rows(backend, experts, n_slots, policy);
}

int llama_test_moe_borrow(ggml_backend_t backend) {
    return llama_test_moe_inputs::borrow(backend);
}

int llama_test_moe_live_hetero(ggml_backend_t backend) {
    return llama_test_moe_inputs::live_hetero(backend);
}

std::function<bool(llm_graph_result &, ggml_tensor *, ggml_tensor *)> llama_test_make_moe_inputs(ggml_backend_t backend) {
    return llama_test_moe_inputs::make(backend);
}
#endif

bool llama_moe_cache::set_schedule(const chonk::VisitSchedule & schedule) {
    return pimpl->set_schedule(schedule);
}

int32_t llama_moe_cache::phys_layer_of(int32_t il) const {
    if (il < 0 || size_t(il) >= pimpl->layers.size()) {
        return il;
    }
    return pimpl->row_of(il);
}

int32_t llama_moe_cache::cycle_of(int32_t il) const {
    for (const auto & step : pimpl->schedule.steps) {
        if (step.kv_slot == il) {
            return step.cycle;
        }
    }
    return 0;
}

bool llama_moe_cache::required(const llama_model & model) {
    for (const auto & layer : model.layers) {
        const auto experts = llama_moe_cache_layer_experts(layer, &model);
        if (std::any_of(experts.begin(), experts.end(), llama_moe_cache_needs_cache)) {
            return true;
        }
    }
    return false;
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w, int32_t il) const {
    return pimpl->get_experts(w, il);
}

std::vector<ggml_tensor *> llama_moe_cache::get_experts_all(const ggml_tensor * w) const {
    std::vector<ggml_tensor *> res;
    const auto it = pimpl->bindings.find(w);
    if (it != pimpl->bindings.end()) {
        for (const auto & b : it->second) {
            if (ggml_tensor * cached = pimpl->get_experts(b)) {
                res.push_back(cached);
            }
        }
    }
    return res;
}

void llama_moe_cache::set_matmul_backend(const llm_graph_context & g, ggml_tensor * mm, const ggml_tensor * w, int32_t il) const {
    const auto * b = pimpl->find_binding(w, il);
    if (b && b->ip == 1 && pimpl->groups[pimpl->layers[b->il].ig].dev.sparse(g.ubatch.n_tokens) &&
            pimpl->lookup_in_graph(g, pimpl->layers[b->il].ig)) {
        mm->op_params[15] = CHONK_SPARSE_DOWN_TAG;
        ggml_backend_sched_set_tensor_backend(g.sched, mm, pimpl->backend(b->il));
        return;
    }
    if (b == nullptr || !pimpl->is_borrowed(pimpl->layers[b->il].ig)) {
        return;
    }
    ggml_backend_t backend = pimpl->backend(b->il);
    GGML_ASSERT(ggml_backend_supports_op(backend, mm));
    ggml_backend_sched_set_tensor_backend(g.sched, mm, backend);
}

#ifdef GGML_USE_CUDA
static bool prefill_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

template <class Cache, class Pool, class Layer>
static int prefill_resident(const Cache & c, const Pool & pool, const Layer & l, int32_t row, int32_t head, int e) {
    if (&c.groups[l.ig] != &pool) {
        return -1;
    }
    const int s = pool.lru.slot_map[row][e];
    return s >= 0 && s < head && pool.lru.key_of[s] == pool.lru.make_key(row, e) ? s : -1;
}
#endif

llama_moe_cache::prefill_totals llama_moe_cache::prefill_counts() const {
    const auto & b = pimpl->bulk;
    return {b.staged, b.h2d, b.d2d, b.block_ms, b.ids_ms};
}

bool llama_moe_cache::supports_superbatch() const {
#ifdef GGML_USE_CUDA
    const auto & c = *pimpl;
    return c.devices.size() == 1 && ggml_backend_is_cuda(c.devices[0].backend) &&
        !c.reader && c.cpu_share == 0 && !c.groups.empty() && c.offloads(2048) &&
        std::all_of(c.groups.begin(), c.groups.end(), [](const auto & group) { return group.host; });
#else
    return false;
#endif
}

bool llama_moe_cache::begin_prefill(ggml_backend_sched_t sched, uint32_t tokens, bool eligible,
        int32_t seq_id, int32_t pos_begin, int32_t pos_end, uint32_t sweep_tiles) {
    auto & c = *pimpl;
    if (!sweep_tiles && !c.stream_prefill) {
        return false;
    }
    const char * env = getenv("LLAMA_MOE_PREFILL_STREAM_MIN_TOKENS");
    char * end = nullptr;
    const long threshold = env ? std::strtol(env, &end, 10) : 128;
    // Keep all cache-lookup widths and the 65-row verifier on their normal path.
    if (!sweep_tiles && (tokens <= 65 || tokens < ((env && (*end || threshold <= 0)) ? 128 : threshold))) {
        return false;
    }
    if (!sweep_tiles) { ++c.bulk.fallback; }
#ifdef GGML_USE_CUDA
    GGML_ASSERT(!c.plan);
    if (!eligible || c.devices.size() != 1 || c.cpu_share != 0 || c.reader ||
            ggml_backend_sched_get_n_copies(sched) != 1 || !ggml_backend_is_cuda(c.devices[0].backend)) {
        return false;
    }
    auto p = std::make_unique<impl::prefill_plan>();
    p->sched = sched;
    std::vector<chonk::PrefillPoolGroup> pool_groups;
    pool_groups.reserve(c.groups.size());
    for (size_t ig = 0; ig < c.groups.size(); ++ig) {
        const auto & g = c.groups[ig];
        pool_groups.push_back({
            (int32_t) ig,
            (int64_t) g.n_slots,
            g.banks.size(),
            c.is_borrowed((int32_t) ig),
            false,
        });
    }
    for (int32_t il : c.prefill_layers()) {
        const int32_t row = c.row_of(il);
        const auto & l = c.layers[row];
        if (!c.prefill_can_stream(il)) {
            return false;
        }
        if (l.ig >= 0 && (size_t) l.ig < pool_groups.size()) {
            pool_groups[l.ig].has_layers = true;
        }
        impl::prefill_plan::route route{ il, row };
        for (int ip = 0; ip < 2; ++ip) {
            auto * w = l.experts[ip];
            if (!w->data || !ggml_backend_buffer_is_host(w->buffer)) {
                return false;
            }
            route.pinned[ip] = c.pins.has(w) || ggml_backend_buffer_get_type(w->buffer) == ggml_backend_cuda_host_buffer_type();
            p->bounce |= !route.pinned[ip];
        }
        p->routes.push_back(route);
    }
    const auto pool_sel = chonk::select_prefill_pool_group(pool_groups);
    if (pool_sel.pool_index < 0 || !pool_sel.banks_ok || p->routes.size() < 2) {
        return false;
    }
    p->pool = &c.groups[pool_sel.pool_index];
    auto & pool = *p->pool;
    for (const auto & r : p->routes) {
        if (!llama_moe_cache_same_layout(pool.ref, c.layers[r.row].experts)) {
            return false;
        }
    }
    p->pair_bytes = pool.banks[0]->nb[2] + pool.banks[1]->nb[2];
    p->stride = pool.lru.n_expert + 1;
    if (sweep_tiles && !chonk_pp::sweep_source_ok(!p->bounce, c.will_need)) {
        LLAMA_LOG_WARN("single_sweep declined: %s\n", c.will_need ? "LLAMA_MOE_CACHE_WILLNEED=1 reads the experts through the page cache" :
            "all expert tensors must be pinned for asynchronous staging");
        return false;
    }
    if (sweep_tiles && (c.sweep_failed || c.cold.enabled || p->routes.size() != 28 || !c.schedule.trivial() ||
            p->stride != 513 || p->pair_bytes != 3342336)) {
        return false;
    }
    p->sweep_tiles = sweep_tiles;
    p->h2d_start = c.bulk.h2d;
    p->d2d_start = c.bulk.d2d;
    p->overlap = sweep_tiles || c.stage_overlap;
    if (!p->overlap) {
        p->head = chonk_pp::prefill_head(pool.n_slots, pool.lru.n_expert, p->pair_bytes);
    } else {
        // Two banks if they fit with the retained head, else one selective bank:
        // a 12 GB card holds 1 x (n_expert + 1) pairs but not 2 x plus 1 GiB.
        p->head = chonk_pp::prefill_head_banks(pool.n_slots, pool.lru.n_expert, p->pair_bytes, 2, c.min_head_mib);
        if (p->head < 0 && !sweep_tiles && c.single_bank) {
            p->head = chonk_pp::prefill_head_banks(pool.n_slots, pool.lru.n_expert, p->pair_bytes, 1, c.single_head_mib);
            p->n_banks = 1;
        }
    }
    if (p->head < 0) {
        if (sweep_tiles) {
            LLAMA_LOG_WARN("single_sweep declined: insufficient cache slots for two banks and head\n");
        } else if (pool_sel.multi_non_borrowed) {
            static std::once_flag once_mixed_decline;
            std::call_once(once_mixed_decline, [&] {
                LLAMA_LOG_WARN("%s: mixed-group prefill stream declined: largest pool has %d slots (pinned_host=%d, n_expert=%d)\n",
                    __func__, pool.n_slots, int(pool.pinned_host), pool.lru.n_expert);
            });
        }
        return false;
    }

    ggml_backend_sched_synchronize(sched);
    for (auto & g : c.groups) {
        c.download(g);
    }
    p->selective = !sweep_tiles && c.stream_selective;
    p->lookahead = c.stream_lookahead;
    p->ubatch_tokens = tokens;
    p->seq_id = seq_id;
    p->pos_end = pos_end;
    p->same_prompt = c.batched_prefill && seq_id >= 0 &&
        seq_id == c.prefill_chunks.seq_id &&
        pos_begin == c.prefill_chunks.next_pos &&
        c.prefill_chunks.saved_gen == c.prefill_chunks.bank_gen;
    if (!p->same_prompt) {
        c.prefill_chunks.reset_prompt();
    } else {
        for (int b = 0; b < p->n_banks; ++b) {
            p->guard_zeroed[b] = c.prefill_chunks.bank_guard[b];
        }
    }
    const size_t hit_entries = c.layers.size() * size_t(pool.lru.n_expert);
    if (c.prefill_hits.size() != hit_entries) {
        c.prefill_hits.assign(hit_entries, 0);
    }
    if (!c.cuda_prefill) {
        c.cuda_prefill = ggml_cuda_prefill_new(c.devices[0].backend, p->bounce);
    } else if (!ggml_cuda_prefill_reset(c.cuda_prefill, p->bounce)) {
        ggml_cuda_prefill_free(c.cuda_prefill);
        c.cuda_prefill = ggml_cuda_prefill_new(c.devices[0].backend, p->bounce);
    }
    p->cuda = c.cuda_prefill;
    if (!p->cuda || (sweep_tiles && !ggml_cuda_sweep_profile(p->cuda))) {
        return false;
    }
    // Borrowed slots alias compute scratch. borrow_prepare will rebuild them on decode.
    borrow_invalidate();
    c.xlp.reset_pending();
    c.plan = std::move(p);
    return true;
#else
    GGML_UNUSED(sched);
    GGML_UNUSED(eligible);
    GGML_UNUSED(seq_id);
    GGML_UNUSED(pos_begin);
    GGML_UNUSED(pos_end);
    GGML_UNUSED(sweep_tiles);
    return false;
#endif
}

ggml_tensor * llama_moe_cache::prefill_weight(const llm_graph_context & g, ggml_tensor * w, int32_t il) const {
#ifdef GGML_USE_CUDA
    if (pimpl->plan) {
        auto & p = *pimpl->plan;
        for (size_t j = 0; j < p.routes.size(); ++j) {
            auto & r = p.routes[j];
            if (r.il != il) {
                continue;
            }
            for (int ip = 0; ip < 2; ++ip) {
                if (pimpl->layers[r.row].experts[ip] != w) {
                    continue;
                }
                auto * bank = p.pool->banks[ip];
                const size_t off = (p.head + (j % size_t(p.n_banks))*p.stride)*bank->nb[2];
                auto * view = ggml_view_3d(g.ctx0, bank, w->ne[0], w->ne[1], w->ne[2], w->nb[1], w->nb[2], off);
                ggml_format_name(view, "prefill.%s", w->name);
                if (p.sweep_tiles) {
                    // Do not retain views across tile arena resets.
                    return view;
                }
                r.weights[ip] = view;
                p.tags.emplace(view, int(j + 1)*4 + (ip == 0 ? 1 : 3));
                return view;
            }
        }
    }
#else
    GGML_UNUSED(g);
    GGML_UNUSED(w);
    GGML_UNUSED(il);
#endif
    return nullptr;
}

bool llama_moe_cache::prepare_prefill(ggml_cgraph * graph) {
#ifdef GGML_USE_CUDA
    auto & p = *pimpl->plan;
    // Verify every fence node in topological order before allowing any bank to be written.
    const size_t stride_tags = p.selective ? 3 : 2;
    size_t count = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        const int tag = p.tag(node, this);
        if (!tag) {
            continue;
        }
        const int ord = int(count/stride_tags + 1);
        const size_t step = count % stride_tags;
        const int expected = p.selective
            ? (step == 0 ? -(ord*4 + 2) : (step == 1 ? ord*4 + 1 : ord*4 + 3))
            : (step == 0 ? ord*4 + 1 : ord*4 + 3);
        if (tag != expected || prefill_is_view_op(node->op) || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                !ggml_backend_supports_op(pimpl->devices[0].backend, node)) {
            return false;
        }
        ggml_backend_sched_set_tensor_backend(p.sched, node, pimpl->devices[0].backend);
        ++count;
    }
    if (count != stride_tags*p.routes.size() || p.tags.size() != 2*p.routes.size() ||
            (p.selective && p.node_tags.size() != p.routes.size())) {
        return false;
    }
    if (p.selective) {
        for (const auto & r : p.routes) {
            if (!r.ids || r.ids->type != GGML_TYPE_I32 || r.ids->nb[0] != sizeof(int32_t) || !r.router_end) {
                return false;
            }
        }
    }
    ggml_backend_sched_set_prefill(p.sched, p.tag, p.fence, this);
    return true;
#else
    GGML_UNUSED(graph);
    return false;
#endif
}

#ifdef GGML_USE_CUDA
// ---------------------------------------------------------------------------
// Strike #2 (LLAMA_MOE_PREFILL_STAGE_OVERLAP=1, requires the selective stream).
//
// v1.1 selective prefill blocks the scheduler in cudaEventSynchronize(ids_ev)
// at every router and never stages route j+1 during route j's GEMMs, so PCIe
// and compute run strictly in series. Here, per route j:
//   router end  : the ids D2H is queued behind the router (no host block) and a
//                 producer task waits for it, then stages used \ hot(j) (delta)
//                 and records ready_up/ready, with the v1.1 pads and guard.
//   up GEMM     : the scheduler joins the producer, waits ready_up, then queues
//                 the speculative hot set of route j+1 into the other bank, so
//                 its H2D overlaps route j's GEMMs.
// Every routed expert of a route lands in its bank before its GEMM (delta =
// used \ hot), each with the exact bytes v1.1 copies: 0 KLD. Without a hot set
// (one bank, no history, a cold layer) the delta is the v1.1 selective set.
// One producer chain: each task joins the previous one first, so the transfer
// stream order, the bounce buffers, the stats and hist have a single writer.
// ---------------------------------------------------------------------------
int llama_moe_cache::impl::prefill_resident(const prefill_plan::route & r, int e) const {
    const auto & p = *plan;
    const auto & pool = *p.pool;
    const auto & lru = pool.lru;
    if (&groups[layers[r.row].ig] != &pool) {
        return -1;
    }
    const int s = lru.slot_map[r.row][e];
    return s >= 0 && s < p.head && lru.key_of[s] == lru.make_key(r.row, e) ? s : -1;
}

bool llama_moe_cache::impl::pick_hot(int32_t il, size_t n_k, size_t n_tok, const prefill_plan::route & r,
        std::vector<uint8_t> & mask) const {
    const int32_t n_e = plan->pool->lru.n_expert;
    mask.assign(size_t(n_e), 0);
    std::vector<double> prob(size_t(n_e), 0.0); // expected selections per token
    if (size_t(il) < hist_tok.size() && hist_tok[il] > 0.0f) {
        for (int32_t e = 0; e < n_e; ++e) {
            prob[e] = double(hist[size_t(il)*n_e + e])/hist_tok[il];
        }
    } else {
        // Cold layer: the layer's own decode CRF (including borrowed groups), decayed to its clock.
        const int32_t ig = size_t(r.row) < layers.size() ? layers[r.row].ig : -1;
        const auto & lru = ig >= 0 ? groups[ig].lru : plan->pool->lru;
        if (lru.n_expert != n_e || size_t(r.row) >= lru.clock.size()) {
            return false;
        }
        double sum = 0.0;
        for (int32_t e = 0; e < n_e; ++e) {
            const int32_t key = lru.make_key(r.row, e);
            if (key < 0 || size_t(key) >= lru.last_use.size() || size_t(key) >= lru.crf.size()) {
                continue;
            }
            const double w = lru.last_use[key] < 0 ? 0.0 :
                double(lru.crf[key])*moe_cache_lru::decay(lru.clock[r.row] - lru.last_use[key]);
            prob[e] = w;
            sum += w;
        }
        if (!(sum > 0.0)) {
            return false;
        }
        for (auto & v : prob) {
            v = double(n_k)*v/sum;
        }
    }
    // P(at least one of n_tok tokens routes to e); a resident pair costs a D2D only.
    std::vector<std::pair<double, int32_t>> cand;
    for (int32_t e = 0; e < n_e; ++e) {
        const double pe = std::min(1.0, prob[e]);
        if (!(pe > 0.0)) {
            continue;
        }
        const double q = pe >= 1.0 ? 1.0 : -std::expm1(double(n_tok)*std::log1p(-pe));
        const double thr = prefill_resident(r, e) >= 0 ? 0.25*hot_min_q : hot_min_q;
        if (q >= thr) {
            cand.emplace_back(q, e);
        }
    }
    std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    if (hot_max_k >= 1.0 && cand.size() > size_t(hot_max_k)) {
        cand.resize(size_t(hot_max_k));
    }
    for (const auto & c : cand) {
        mask[c.second] = 1;
    }
    return !cand.empty();
}

void llama_moe_cache::impl::learn_hot(int32_t il, const std::vector<int32_t> & ids, size_t n_tok) {
    const int32_t n_e = plan->pool->lru.n_expert;
    if (hist.size() != layers.size()*size_t(n_e)) {
        hist.assign(layers.size()*size_t(n_e), 0.0f);
        hist_tok.assign(layers.size(), 0.0f);
    }
    float * h = hist.data() + size_t(il)*n_e;
    for (int32_t e = 0; e < n_e; ++e) {
        h[e] *= 0.5f;
    }
    hist_tok[il] = 0.5f*hist_tok[il] + float(n_tok);
    for (int32_t id : ids) {
        h[id] += 1.0f; // ids were range-checked by the caller
    }
}

// Copy the runs of want \ skip of a route into its bank. The hot pass (delta =
// false) records no event and writes no pad. The delta pass (want = used) adds
// the v1.1 pads after every used run whose successor is neither used nor
// staged, then the guard pair and ready_up/ready. With skip = nullptr it issues
// exactly the copies of the v1.1 selective submit.
bool llama_moe_cache::impl::stage_runs(size_t ordinal, const uint8_t * want, const uint8_t * skip,
        const uint8_t * used, bool delta) {
    auto & p = *plan;
    const auto & r = p.routes[ordinal];
    const auto & l = layers[r.row];
    const auto & pool = *p.pool;
    const auto & lru = pool.lru;
    const int bank = int(ordinal % size_t(p.n_banks));
    if (!ggml_cuda_prefill_begin(p.cuda, bank)) {
        return false;
    }
    const int ip_end = (!delta && hot_up_only) ? 1 : 2;
    for (int ip = 0; ip < ip_end; ++ip) {
        auto * weight = l.experts[ip];
        auto * base = p.sweep_tiles ?
            (char *) pool.banks[ip]->data + size_t(p.head + bank*p.stride)*weight->nb[2] :
            (char *) r.weights[ip]->data;
        const uint8_t * skip_ip = (delta && ip == 1 && hot_up_only) ? nullptr : skip;
        auto staged = [&](int e) { return skip_ip && skip_ip[e]; };
        auto need = [&](int e) { return want[e] && !staged(e); };
        for (int first = 0, last; first < lru.n_expert; first = last) {
            if (!need(first)) {
                last = first + 1;
                continue;
            }
            const int s = prefill_resident(r, first);
            last = first + 1;
            while (last < lru.n_expert && need(last) &&
                    prefill_resident(r, last) == (s < 0 ? -1 : s + last - first)) {
                ++last;
            }
            const size_t n = size_t(last - first);
            const bool pad_next = delta && last < lru.n_expert && !used[last] && !staged(last);
            p.touched[bank] = std::max(p.touched[bank], pad_next ? last + 1 : last);
            const auto * src = s < 0 ? l.experts[ip] : pool.banks[ip];
            const size_t bytes = src->nb[2];
            const size_t pad = pad_next ? std::min<size_t>(bytes, 512) : 0;
            auto * dst = base + first*bytes;
            const auto * from = (const char *) src->data + (s < 0 ? first : s)*bytes;
            const size_t copy_bytes = n*bytes + (s < 0 ? pad : 0);
            if (!ggml_cuda_prefill_copy(p.cuda, dst, from, copy_bytes, s >= 0, r.pinned[ip])) {
                return false;
            }
            if (pad && s >= 0 && !ggml_cuda_prefill_copy(p.cuda, dst + n*bytes, nullptr, pad, false, false)) {
                return false;
            }
            (s < 0 ? bulk.h2d : bulk.d2d) += copy_bytes;
            if (!delta && ip == 0) {
                bulk.hot += n;
            }
            if (ip == 1) {
                (s < 0 ? bulk.misses : bulk.reused) += n;
            }
        }
        if (delta && skip_ip) {
            // Used hot runs skipped above still need the pad of an unstaged successor.
            const size_t bytes = r.weights[ip]->nb[2];
            for (int e = 0; e + 1 < lru.n_expert; ++e) {
                if (used[e] && staged(e) && !used[e + 1] && !staged(e + 1)) {
                    p.touched[bank] = std::max(p.touched[bank], e + 2);
                    auto * dst = (char *) r.weights[ip]->data + size_t(e + 1)*bytes;
                    if (!ggml_cuda_prefill_copy(p.cuda, dst, nullptr, std::min<size_t>(bytes, 512), false, false)) {
                        return false;
                    }
                }
            }
        }
        if (!delta) {
            continue;
        }
        if (!p.guard_zeroed[bank]) {
            p.touched[bank] = p.stride;
            if (!ggml_cuda_prefill_copy(p.cuda, base + ggml_nbytes(weight), nullptr, weight->nb[2], false, false)) {
                return false;
            }
        }
        if (ip == 0) {
            if (!ggml_cuda_prefill_ready_up(p.cuda, bank) || (p.sweep_tiles && !sweep_banks[bank].ready_up())) {
                return false;
            }
        } else {
            p.guard_zeroed[bank] = true;
            if (!ggml_cuda_prefill_ready(p.cuda, bank) || (p.sweep_tiles && !sweep_banks[bank].ready_down())) {
                return false;
            }
        }
    }
    return ggml_cuda_prefill_flush(p.cuda);
}

// Scheduler thread, at route ordinal-1's up GEMM, after the join: nothing else
// is queued on the producer chain and route ordinal-1 owns the other bank.
bool llama_moe_cache::impl::stage_hot(size_t ordinal) {
    auto & p = *plan;
    if (p.n_banks < 2) {
        return true; // the only bank is busy until route ordinal-1 releases it
    }
    const int bank = int(ordinal % 2);
    p.hot_for[bank] = -1;
    const auto & r = p.routes[ordinal];
    const size_t n_k = size_t(r.ids->ne[0]);
    const size_t n_tok = size_t(r.ids->ne[1]);
    auto prev = std::make_shared<std::future<bool>>(std::move(p.producer));
    auto task = [this, ordinal, bank, n_k, n_tok, prev]() -> bool {
        try {
            if (prev->valid() && !prev->get()) {
                return false;
            }
            auto & p = *plan;
            const auto & r = p.routes[ordinal];
            if (!pick_hot(r.il, n_k, n_tok, r, p.hot[bank])) {
                return true; // no prediction: route ordinal stages its plain selective set
            }
            if (!stage_runs(ordinal, p.hot[bank].data(), nullptr, nullptr, false)) {
                return false;
            }
            p.hot_for[bank] = int64_t(ordinal);
            return true;
        } catch (const std::exception &) {
            return false;
        }
    };
    try {
        p.producer = std::async(std::launch::async, task);
        return true;
    } catch (const std::exception &) {
        return task();
    }
}

// Scheduler thread, at route ordinal's router end: queue the ids D2H and return.
bool llama_moe_cache::impl::stage_delta(size_t ordinal) {
    auto & p = *plan;
    const auto & r = p.routes[ordinal];
    const int bank = int(ordinal % size_t(p.n_banks));
    const size_t n_k = size_t(r.ids->ne[0]);
    const size_t n_tok = size_t(r.ids->ne[1]);
    // The previous reader of this slot (route ordinal-2) was joined at route ordinal-1's up GEMM.
    if (!ggml_cuda_prefill_ids_async(p.cuda, bank, r.ids->data, n_k*sizeof(int32_t), r.ids->nb[1], n_tok)) {
        return false;
    }
    auto prev = std::make_shared<std::future<bool>>(std::move(p.producer));
    auto task = [this, ordinal, bank, n_k, n_tok, prev]() -> bool {
        try {
            if (prev->valid() && !prev->get()) {
                return false;
            }
            auto & p = *plan;
            const auto & r = p.routes[ordinal];
            const auto & lru = p.pool->lru;
            const int64_t t_ids = ggml_time_us();
            p.ids_buf.resize(n_k*n_tok);
            if (!ggml_cuda_prefill_ids_wait(p.cuda, bank, p.ids_buf.data(), n_k*n_tok*sizeof(int32_t))) {
                return false;
            }
            std::vector<uint8_t> used(size_t(lru.n_expert), 0);
            size_t n_used = 0;
            for (int32_t id : p.ids_buf) {
                if (id < 0 || id >= lru.n_expert) {
                    return false;
                }
                if (!used[id]) {
                    used[id] = 1;
                    ++n_used;
                }
            }
            const double ids_ms = (ggml_time_us() - t_ids)/1000.0;
            bulk.ids_ms += ids_ms;
            bulk.selected += n_used;
            bulk.skipped += size_t(lru.n_expert) - n_used;
            learn_hot(r.il, p.ids_buf, n_tok);
            // The hot task of this route, if any, was joined through prev.
            const uint8_t * skip = p.hot_for[bank] == int64_t(ordinal) ? p.hot[bank].data() : nullptr;
            size_t hits = 0, wasted = 0;
            if (skip) {
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    if (skip[e]) {
                        ++(used[e] ? hits : wasted);
                    }
                }
            } else {
                ++bulk.hot_fallback;
            }
            bulk.hot_hits += hits;
            bulk.hot_wasted += wasted;
            bulk.delta += n_used - hits;
            const int64_t t_st = ggml_time_us();
            const size_t h2d0 = bulk.h2d, d2d0 = bulk.d2d;
            if (!stage_runs(ordinal, used.data(), skip, used.data(), true)) {
                return false;
            }
            p.hot_for[bank] = -1;
            ++bulk.staged;
            const double st_ms = (ggml_time_us() - t_st)/1000.0;
            bulk.stage_ms += st_ms;
            if (trace_prefill) {
                fprintf(stderr, "PREFILL_TRACE mode=overlap ord=%zu il=%d banks=%d used=%zu/%d hot_hits=%zu hot_wasted=%zu "
                        "delta=%zu delta_h2d_mib=%.2f delta_d2d_mib=%.2f ids_ms=%.3f stage_ms=%.3f\n",
                        ordinal, r.il, p.n_banks, n_used, lru.n_expert, hits, wasted, n_used - hits,
                        (bulk.h2d - h2d0)/1048576.0, (bulk.d2d - d2d0)/1048576.0, ids_ms, st_ms);
            }
            return true;
        } catch (const std::exception &) {
            return false;
        }
    };
    try {
        p.producer = std::async(std::launch::async, task);
        return true;
    } catch (const std::exception &) {
        return task();
    }
}
#endif

bool llama_moe_cache::prestage_layer(size_t ordinal) {
#ifdef GGML_USE_CUDA
    auto & c = *pimpl;
    auto & p = *c.plan;
    if (!p.selective || !p.lookahead || ordinal >= p.routes.size()) {
        return true;
    }
    const auto & r = p.routes[ordinal];
    const auto & l = c.layers[r.row];
    const auto & pool = *p.pool;
    const auto & lru = pool.lru;
    const int n_expert = lru.n_expert;
    const int bank = int(ordinal & 1);
    if (n_expert <= 0) {
        p.prestaged_ord[bank] = -1;
        p.prestaged[bank].clear();
        return true;
    }

    auto resident = [&](int e) {
        return prefill_resident(c, pool, l, r.row, p.head, e);
    };

    size_t k_override = 0;
    bool has_override = false;
    if (const char * env = getenv("LLAMA_MOE_PREFILL_LOOKAHEAD_K")) {
        if (*env != '\0') {
            char * end = nullptr;
            const long val = std::strtol(env, &end, 10);
            if (end != env && *end == '\0' && val >= 0) {
                has_override = true;
                k_override = std::min<size_t>(size_t(val), size_t(n_expert));
            }
        }
    }
    if (has_override && k_override == 0) {
        p.prestaged_ord[bank] = -1;
        p.prestaged[bank].clear();
        return true;
    }

    const size_t hit_base = size_t(r.il) * size_t(n_expert);
    const bool have_hits = hit_base + size_t(n_expert) <= c.prefill_hits.size();
    const bool have_prev_chunk = p.same_prompt &&
        size_t(r.il) < c.prefill_chunks.prev_used.size() &&
        c.prefill_chunks.prev_used[r.il].size() == size_t(n_expert);
    auto score_of = [&](int e) -> float {
        const int32_t key = lru.make_key(r.row, e);
        float sc = (key >= 0 && size_t(key) < lru.crf.size()) ? lru.crf[key] : 0.0f;
        if (have_hits) {
            sc += float(c.prefill_hits[hit_base + size_t(e)]);
        }
        if (have_prev_chunk && c.prefill_chunks.prev_used[r.il][e]) {
            sc += 1024.0f;
        }
        return sc;
    };

    // Speculative hot-expert pre-stage:
    // 1) Resident GPU-cache experts (fast D2D copy, zero PCIe H2D cost)
    // 2) Top-K non-resident experts ranked by CRF + historical prefill frequency (or contiguous prefix if cold)
    std::vector<uint8_t> pre(n_expert, 0);
    size_t n_d2d = 0;
    size_t n_credit = 0;
    std::vector<int> non_res;
    non_res.reserve(n_expert);
    bool has_score = false;
    for (int e = 0; e < n_expert; ++e) {
        if (resident(e) >= 0) {
            pre[e] = 1;
            ++n_d2d;
            if (!c.startup_seeded || score_of(e) > 0.0f) {
                ++n_credit;
            }
        } else {
            if (score_of(e) > 0.0f) {
                has_score = true;
            }
            non_res.push_back(e);
        }
    }

    size_t h2d_budget = 0;
    if (has_override) {
        if (n_d2d > k_override) {
            std::vector<int> res_list;
            res_list.reserve(n_d2d);
            for (int e = 0; e < n_expert; ++e) {
                if (pre[e]) {
                    res_list.push_back(e);
                }
            }
            std::partial_sort(res_list.begin(), res_list.begin() + k_override, res_list.end(),
                [&](int a, int b) {
                    const float sa = score_of(a), sb = score_of(b);
                    return sa != sb ? sa > sb : a < b;
                });
            pre.assign(n_expert, 0);
            for (size_t i = 0; i < k_override; ++i) {
                pre[res_list[i]] = 1;
            }
            n_d2d = k_override;
        }
        h2d_budget = k_override > n_d2d ? k_override - n_d2d : 0;
    } else {
        const size_t max_k = std::max<size_t>(1, size_t(n_expert) / 2);
        const size_t min_k = std::min<size_t>(32, max_k);
        const size_t k_tok = std::clamp<size_t>((size_t(p.ubatch_tokens) * size_t(n_expert)) / 8192, min_k, max_k);
        const size_t half_k = std::max<size_t>(min_k / 2, k_tok / 2);
        const size_t reduced = k_tok > n_credit / 2 ? k_tok - n_credit / 2 : 0;
        h2d_budget = std::min<size_t>(k_tok, std::max<size_t>(half_k, reduced));
    }
    h2d_budget = std::min<size_t>(h2d_budget, non_res.size());

    if (h2d_budget > 0) {
        if (has_score && h2d_budget < non_res.size()) {
            std::partial_sort(non_res.begin(), non_res.begin() + h2d_budget, non_res.end(),
                [&](int a, int b) {
                    const float sa = score_of(a), sb = score_of(b);
                    return sa != sb ? sa > sb : a < b;
                });
        }
        for (size_t i = 0; i < h2d_budget; ++i) {
            pre[non_res[i]] = 1;
        }
    }

    const size_t n_pre = n_d2d + h2d_budget;
    if (n_pre == 0) {
        p.prestaged_ord[bank] = -1;
        p.prestaged[bank].clear();
        return true;
    }

    p.prestaged[bank] = pre;
    p.prestaged_ord[bank] = int64_t(ordinal);
    c.prefill_chunks.bank_il[bank] = -1;
    c.prefill_chunks.bank_mask[bank].clear();

    auto submit = [&c, &p, ordinal, pre = std::move(pre), n_pre]() {
        const int64_t t_st = ggml_time_us();
        const auto & r = p.routes[ordinal];
        const auto & l = c.layers[r.row];
        const auto & pool = *p.pool;
        const auto & lru = pool.lru;
        const int bank = int(ordinal & 1);
        if (!ggml_cuda_prefill_begin(p.cuda, bank)) {
            return false;
        }
        auto resident = [&](int e) {
            return prefill_resident(c, pool, l, r.row, p.head, e);
        };
        for (int ip = 0; ip < 2; ++ip) {
            for (int first = 0, last; first < lru.n_expert; first = last) {
                if (!pre[first]) {
                    last = first + 1;
                    continue;
                }
                const int s = resident(first);
                last = first + 1;
                while (last < lru.n_expert && pre[last] &&
                        resident(last) == (s < 0 ? -1 : s + last - first)) {
                    ++last;
                }
                const size_t n = size_t(last - first);
                const bool pad_next = last < lru.n_expert && !pre[last];
                p.touched[bank] = std::max(p.touched[bank], pad_next ? last + 1 : last);
                const auto * src = s < 0 ? l.experts[ip] : pool.banks[ip];
                const size_t bytes = src->nb[2];
                const size_t pad = pad_next ? std::min<size_t>(bytes, 512) : 0;
                auto * dst = (char *) r.weights[ip]->data + first*bytes;
                const auto * from = (const char *) src->data + (s < 0 ? first : s)*bytes;
                const size_t copy_bytes = n*bytes + (s < 0 ? pad : 0);
                if (!ggml_cuda_prefill_copy(p.cuda, dst, from, copy_bytes, s >= 0, r.pinned[ip])) {
                    return false;
                }
                if (pad && s >= 0 && !ggml_cuda_prefill_copy(p.cuda, dst + n*bytes, nullptr, pad, false, false)) {
                    return false;
                }
                (s < 0 ? c.bulk.h2d : c.bulk.d2d) += copy_bytes;
                if (ip == 1) {
                    (s < 0 ? c.bulk.misses : c.bulk.reused) += n;
                }
            }
            if (!p.guard_zeroed[bank]) {
                p.touched[bank] = p.stride;
                auto * w = r.weights[ip];
                if (!ggml_cuda_prefill_copy(p.cuda, (char *) w->data + ggml_nbytes(w), nullptr, w->nb[2], false, false)) {
                    return false;
                }
            }
            if (ip == 1) {
                p.guard_zeroed[bank] = true;
            }
        }
        c.bulk.prestaged += n_pre;
        c.bulk.stage_ms += (ggml_time_us() - t_st)/1000.0;
        return ggml_cuda_prefill_flush(p.cuda);
    };
    if (!p.bounce) {
        return submit();
    }
    try {
        p.producer = std::async(std::launch::async, submit);
        return true;
    } catch (const std::exception &) {
        return false;
    }
#else
    GGML_UNUSED(ordinal);
    return false;
#endif
}

bool llama_moe_cache::stage_layer(size_t ordinal) {
#ifdef GGML_USE_CUDA
    auto & c = *pimpl;
    auto & p = *c.plan;
    if (!ordinal && (!p.selective || p.phase == 0)) {
        --c.bulk.fallback;
        ++c.bulk.batches;
        c.bulk.leased = size_t(p.n_banks)*p.stride*p.pair_bytes;
        c.bulk.selective = p.selective;
        c.bulk.lookahead = p.lookahead;
        c.bulk.batched = c.batched_prefill;
        if (p.overlap) {
            c.bulk.overlap = true;
            c.bulk.banks = size_t(p.n_banks);
        }
        if (p.selective) {
            if (p.overlap) {
                return c.stage_hot(0);
            }
            return !p.lookahead || prestage_layer(0);
        }
    }
    if (p.overlap) {
        return c.stage_delta(ordinal);
    }
    const auto & r = p.routes[ordinal];
    const auto & pool = *p.pool;
    const auto & lru = pool.lru;
    const int bank = int(ordinal & 1);
    std::vector<uint8_t> used;
    std::vector<uint8_t> to_copy;
    size_t n_used = lru.n_expert;
    size_t pre_hits = 0;
    bool has_prestage = false;
    double ids_ms = 0.0;
    if (p.selective) {
        const int64_t t_ids = ggml_time_us();
        const size_t n_k = size_t(r.ids->ne[0]);
        const size_t n_tok = size_t(r.ids->ne[1]);
        p.ids_buf.resize(n_k*n_tok);
        if (!ggml_cuda_prefill_read_ids(p.cuda, r.ids->data, n_k*sizeof(int32_t), r.ids->nb[1], n_tok, p.ids_buf.data())) {
            return false;
        }
        // Ensure any in-flight lookahead bounce producer finishes before accessing shared plan/stats/transfer state.
        if (!p.join()) {
            return false;
        }
        used.assign(lru.n_expert, 0);
        n_used = 0;
        const size_t hit_base = size_t(r.il) * size_t(lru.n_expert);
        const bool have_hits = hit_base + size_t(lru.n_expert) <= c.prefill_hits.size();
        for (int32_t id : p.ids_buf) {
            if (id < 0 || id >= lru.n_expert) {
                return false;
            }
            if (!used[id]) {
                used[id] = 1;
                ++n_used;
                if (have_hits) {
                    ++c.prefill_hits[hit_base + size_t(id)];
                }
            }
        }
        to_copy = used;
        has_prestage = p.prestaged_ord[bank] == int64_t(ordinal) && p.prestaged[bank].size() == size_t(lru.n_expert);
        if (has_prestage) {
            for (int e = 0; e < lru.n_expert; ++e) {
                if (used[e] && p.prestaged[bank][e]) {
                    to_copy[e] = 0;
                    ++pre_hits;
                }
            }
            c.bulk.prestage_hits += pre_hits;
            p.prestaged_ord[bank] = -1;
            p.prestaged[bank].clear();
        } else if (c.batched_prefill && p.same_prompt &&
                c.prefill_chunks.bank_il[bank] == r.il &&
                c.prefill_chunks.bank_mask[bank].size() == size_t(lru.n_expert) &&
                chonk_prefill_copy_plan::route_overlap_ratio(
                    c.prefill_chunks.bank_mask[bank].data(), used.data(), lru.n_expert) >= 0.50) {
            // Same prompt + same layer still resident in this bank with >=50% route overlap:
            // retain resident bank experts and DMA only the delta.
            const auto & prev_bank = c.prefill_chunks.bank_mask[bank];
            size_t bank_hits = 0;
            for (int e = 0; e < lru.n_expert; ++e) {
                if (used[e] && prev_bank[e]) {
                    to_copy[e] = 0;
                    p.touched[bank] = std::max(p.touched[bank], e + 1);
                    ++bank_hits;
                }
            }
            pre_hits += bank_hits;
            c.bulk.prestage_hits += bank_hits;
            c.bulk.chunk_reuse_pairs += bank_hits;
        }
        if (c.batched_prefill) {
            if (c.prefill_chunks.prev_used.size() < c.layers.size()) {
                c.prefill_chunks.prev_used.resize(c.layers.size());
            }
            c.prefill_chunks.prev_used[r.il] = used;
            c.prefill_chunks.bank_il[bank]   = r.il;
            c.prefill_chunks.bank_mask[bank] = used;
        }
        ids_ms = (ggml_time_us() - t_ids)/1000.0;
        c.bulk.ids_ms += ids_ms;
        c.bulk.selected += n_used;
        c.bulk.skipped += size_t(lru.n_expert) - n_used;
    } else {
        c.bulk.selected += size_t(lru.n_expert);
    }
    auto submit = [&c, &p, ordinal, used = std::move(used), to_copy = std::move(to_copy), n_used, pre_hits, has_prestage, ids_ms]() {
        const int64_t t_st = ggml_time_us();
        const auto & r = p.routes[ordinal];
        const auto & l = c.layers[r.row];
        const auto & pool = *p.pool;
        const auto & lru = pool.lru;
        const int bank = int(ordinal & 1);
        if (has_prestage ? !ggml_cuda_prefill_set_device(p.cuda) : !ggml_cuda_prefill_begin(p.cuda, bank)) {
            return false;
        }
        auto resident = [&](int e) {
            return prefill_resident(c, pool, l, r.row, p.head, e);
        };
        size_t layer_h2d = 0, layer_d2d = 0;
        for (int ip = 0; ip < 2; ++ip) {
            for (int first = 0, last; first < lru.n_expert; first = last) {
                if (p.selective && !to_copy[first]) {
                    last = first + 1;
                    continue;
                }
                const int s = resident(first);
                last = first + 1;
                while (last < lru.n_expert && (!p.selective || to_copy[last]) &&
                        resident(last) == (s < 0 ? -1 : s + last - first)) {
                    ++last;
                }
                const size_t n = size_t(last - first);
                // Pad only when expert `last` is truly unused by the router (!used[last]), never clobbering a pre-staged selected expert.
                const bool pad_next = p.selective && last < lru.n_expert && !used[last];
                p.touched[bank] = std::max(p.touched[bank], pad_next ? last + 1 : last);
                const auto * src = s < 0 ? l.experts[ip] : pool.banks[ip];
                const size_t bytes = src->nb[2];
                const size_t pad = pad_next ? std::min<size_t>(bytes, 512) : 0;
                auto * dst = (char *) r.weights[ip]->data + first*bytes;
                const auto * from = (const char *) src->data + (s < 0 ? first : s)*bytes;
                const size_t copy_bytes = n*bytes + (s < 0 ? pad : 0);
                if (!ggml_cuda_prefill_copy(p.cuda, dst, from, copy_bytes, s >= 0, r.pinned[ip])) {
                    return false;
                }
                if (pad && s >= 0 && !ggml_cuda_prefill_copy(p.cuda, dst + n*bytes, nullptr, pad, false, false)) {
                    return false;
                }
                (s < 0 ? c.bulk.h2d : c.bulk.d2d) += copy_bytes;
                (s < 0 ? layer_h2d : layer_d2d) += copy_bytes;
                if (ip == 1) {
                    (s < 0 ? c.bulk.misses : c.bulk.reused) += n;
                }
            }
            if (p.selective) {
                // Used experts skipped via prestage or cross-ubatch bank reuse still need a 512 B zero pad
                // when their immediate successor is unused by this route.
                const size_t bytes = r.weights[ip]->nb[2];
                for (int e = 0; e + 1 < lru.n_expert; ++e) {
                    if (used[e] && !to_copy[e] && !used[e + 1]) {
                        p.touched[bank] = std::max(p.touched[bank], e + 2);
                        auto * dst = (char *) r.weights[ip]->data + size_t(e + 1)*bytes;
                        if (!ggml_cuda_prefill_copy(p.cuda, dst, nullptr, std::min<size_t>(bytes, 512), false, false)) {
                            return false;
                        }
                    }
                }
            }
            if (!p.guard_zeroed[bank]) {
                p.touched[bank] = p.stride;
                auto * w = r.weights[ip];
                if (!ggml_cuda_prefill_copy(p.cuda, (char *) w->data + ggml_nbytes(w), nullptr, w->nb[2], false, false)) {
                    return false;
                }
            }
            if (ip == 0) {
                if (!ggml_cuda_prefill_ready_up(p.cuda, bank)) {
                    return false;
                }
            } else {
                p.guard_zeroed[bank] = true;
                if (!ggml_cuda_prefill_ready(p.cuda, bank)) {
                    return false;
                }
            }
        }
        ++c.bulk.staged;
        const double st_ms = (ggml_time_us() - t_st)/1000.0;
        c.bulk.stage_ms += st_ms;
        if (c.trace_prefill) {
            fprintf(stderr, "PREFILL_TRACE mode=%s ord=%zu il=%d used=%zu/%d pre_hit=%zu h2d_mib=%.2f d2d_mib=%.2f ids_ms=%.3f stage_ms=%.3f\n",
                    p.selective ? (p.lookahead ? "selective_lookahead" : "selective") : "dense", ordinal, r.il, n_used, lru.n_expert,
                    pre_hits, layer_h2d/1048576.0, layer_d2d/1048576.0, ids_ms, st_ms);
        }
        return true;
    };
    if (!p.bounce) {
        return submit();
    }
    try {
        p.producer = std::async(std::launch::async, submit);
        return true;
    } catch (const std::exception &) {
        return false;
    }
#else
    GGML_UNUSED(ordinal);
    return false;
#endif
}

ggml_backend_t llama_moe_cache::sweep_backend() const {
#ifdef GGML_USE_CUDA
    return supports_superbatch() && !pimpl->plan && !pimpl->sweep_failed ? pimpl->devices[0].backend : nullptr;
#else
    return nullptr;
#endif
}

#ifdef GGML_USE_CUDA
bool llama_moe_cache::impl::stage_sweep(size_t j) {
    auto & p = *plan;
    if (j >= p.routes.size()) { return true; }
    auto & b = sweep_banks[j%2];
    if (!b.stage(p.sweep_tiles)) { return false; }
    p.sweep_gen[j%2] = b.generation;
    std::array<uint8_t, 512> all;
    all.fill(1);
    if (!stage_runs(j, all.data(), nullptr, all.data(), true)) { return false; }
    ++bulk.staged;
    return true;
}
#endif

bool llama_moe_cache::begin_single_sweep_prefill(ggml_backend_sched_t sched, uint32_t rows, uint32_t tiles) {
    if (!tiles || !sweep_backend() || !begin_prefill(sched, rows, true, -1, -1, -1, tiles)) {
        return false;
    }
#ifdef GGML_USE_CUDA
    auto & c = *pimpl;
    ++c.bulk.batches;
    c.bulk.banks = 2;
    c.bulk.leased = 2*c.plan->stride*c.plan->pair_bytes;
#endif
    return true;
}

// Prime after the caller owns the lease, so even an exception during staging
// reaches the same drain and invalidation path as a later transfer failure.
bool llama_moe_cache::prime_single_sweep() {
#ifdef GGML_USE_CUDA
    auto & c = *pimpl;
    return c.plan && c.plan->sweep_tiles && c.stage_sweep(0) && c.stage_sweep(1);
#else
    return false;
#endif
}

bool llama_moe_cache::wait_single_sweep(int il) {
#ifdef GGML_USE_CUDA
    auto & c = *pimpl;
    auto & p = *c.plan;
    const size_t j = p.released;
    const int bank = int(j%2);
    if (j >= p.routes.size() || p.routes[j].il != il) {
        return false;
    }
    return c.sweep_banks[bank].wait(p.sweep_gen[bank]) &&
        ggml_cuda_prefill_wait_up(p.cuda, bank) && ggml_cuda_prefill_wait(p.cuda, bank);
#else
    GGML_UNUSED(il);
    return false;
#endif
}

bool llama_moe_cache::consume_single_sweep(int il) {
#ifdef GGML_USE_CUDA
    auto & c = *pimpl;
    auto & p = *c.plan;
    const size_t j = p.released;
    const int bank = int(j%2);
    auto & b = c.sweep_banks[bank];
    if (j >= p.routes.size() || p.routes[j].il != il || !b.consume(p.sweep_gen[bank])) {
        return false;
    }
    if (b.remaining) { return true; }
    if (!ggml_cuda_prefill_release(p.cuda, bank) || !b.release(p.sweep_gen[bank])) {
        return false;
    }
    ++p.released;
    return c.stage_sweep(j+2);
#else
    GGML_UNUSED(il);
    return false;
#endif
}

bool llama_moe_cache::sweep_weights(int il, const void * & up, const void * & down) const {
#ifdef GGML_USE_CUDA
    const auto & p = *pimpl->plan;
    const size_t j = p.released, bank = j%2;
    if (j >= p.routes.size() || p.routes[j].il != il ||
        pimpl->sweep_banks[bank].state != chonk_pp::sweep_bank::reading) { return false; }
    const auto & banks = p.pool->banks;
    const size_t first = p.head + bank*p.stride;
    up   = static_cast<const char *>(banks[0]->data) + first*banks[0]->nb[2];
    down = static_cast<const char *>(banks[1]->data) + first*banks[1]->nb[2];
    return true;
#else
    GGML_UNUSED(il); GGML_UNUSED(up); GGML_UNUSED(down);
    return false;
#endif
}

bool llama_moe_cache::end_single_sweep_prefill(size_t & h2d, size_t & d2d) {
#ifdef GGML_USE_CUDA
    auto & c = *pimpl;
    if (!c.plan || !c.plan->sweep_tiles) { return false; }
    auto & p = *c.plan;
    const auto h = c.bulk.h2d - p.h2d_start, d = c.bulk.d2d - p.d2d_start;
    h2d += h;
    d2d += d;
    const auto released = p.released;
    const bool ok = end_prefill();
    LLAMA_LOG_INFO("single_sweep routed_layers=%zu generations=%" PRIu64 ",%" PRIu64
        " submitted_h2d=%zu submitted_d2d=%zu completed_bytes=%zu drained=%d\n",
        released, c.sweep_banks[0].generation, c.sweep_banks[1].generation,
        h, d, c.sweep_failed ? 0 : h+d, !c.sweep_failed);
    return ok && h+d == 28ull*512*3342336;
#else
    return false;
#endif
}

bool llama_moe_cache::end_prefill() {
#ifdef GGML_USE_CUDA
    auto & c = *pimpl;
    auto & p = *c.plan;
    const bool complete = p.join() && p.phase == 0 && p.released == p.routes.size();
    const int last_bank = p.routes.empty() ? -1 : int((p.routes.size() - 1) % size_t(p.n_banks));
    const int64_t t_dr = ggml_time_us();
    const bool drained = ggml_cuda_prefill_drain(p.cuda, last_bank, !complete || p.sweep_tiles);
    if (p.sweep_tiles) {
        c.sweep_failed = !drained;
        if (drained) {
            for (auto & b : c.sweep_banks) { b.drained(); }
        }
    }
    c.bulk.drain_ms += (ggml_time_us() - t_dr)/1000.0;
    ggml_backend_sched_set_prefill(p.sched, nullptr, nullptr, nullptr);
    auto & g = *p.pool;
    for (int bank = 0; bank < p.n_banks; ++bank) {
        if (p.touched[bank]) {
            const int first = p.head + bank*p.stride;
            g.lru.invalidate_range(first, first + p.touched[bank]);
            g.dev.host_newer = true;
            g.dev.dev_newer = false;
        }
    }
    // A corrupt or stale forward entry was treated as a miss during staging.
    // Do not let such an alias become a decode hit after the lease is returned.
    for (int il : g.layers) {
        for (int e = 0; e < g.lru.n_expert; ++e) {
            int32_t & s = g.lru.slot_map[il][e];
            if (s != g.lru.empty && (s < 0 || s >= g.n_slots || g.lru.key_of[s] != g.lru.make_key(il, e))) {
                s = g.lru.empty;
                g.dev.host_newer = true;
                g.dev.dev_newer = false;
            }
        }
    }
    // Keep the pool's final padding pair zero on a cancelled or failed traversal.
    if (!complete) {
        for (auto * w : g.banks) {
            ggml_backend_tensor_memset(w, 0, g.n_slots*w->nb[2], w->nb[2]);
        }
    }
    for (auto & route : p.routes) {
        for (auto * view : route.weights) {
            if (view) {
                view->buffer = nullptr;
                view->data = nullptr;
                view->view_src = view->src[0] = nullptr;
            }
        }
    }
    if (p.sweep_tiles && drained && g.dev.ok && g.dev.host_newer) {
        const auto restore = ggml_time_us();
        c.upload(g);
        LLAMA_LOG_INFO("single_sweep restore_us=%" PRId64 "\n", ggml_time_us()-restore);
    }
    if (complete && drained && c.batched_prefill && p.seq_id >= 0) {
        c.prefill_chunks.seq_id    = p.seq_id;
        c.prefill_chunks.next_pos  = p.pos_end;
        c.prefill_chunks.saved_gen = c.prefill_chunks.bank_gen;
        for (int b = 0; b < p.n_banks; ++b) {
            c.prefill_chunks.bank_guard[b] = p.guard_zeroed[b];
        }
    } else {
        c.prefill_chunks.reset_prompt();
    }
    c.plan.reset();
    return complete && drained;
#else
    return false;
#endif
}

bool llama_moe_cache::can_prefetch(const llm_graph_context & g, int32_t il) const {
    if (g.cparams.moe_random_routing || il < 0 || size_t(il) >= pimpl->layers.size()) {
        return false;
    }
    const int32_t ig = pimpl->layers[il].ig;
#ifdef GGML_USE_CUDA
    if (pimpl->plan && pimpl->plan->selective) {
        return ig >= 0;
    }
#endif
    return pimpl->prefetch && ig >= 0 && pimpl->lookup_in_graph(g, ig);
}

int32_t llama_moe_cache::fate_prefetch(const llm_graph_context & g, int32_t il) const {
    // Routing must not see the prefetched experts: --moe-cache-bias and PSR prefer cached ones.
    if (pimpl->fate_topk <= 0 || g.cparams.moe_random_routing || g.cparams.route_swap_on || g.cparams.route_swap.beta > 0 ||
            g.cparams.psr_on || g.ubatch.n_tokens > 4 || il < 0 || (size_t) il >= pimpl->layers.size()) {
        return 0;
    }
    const int32_t ig = pimpl->layers[il].ig;
    return ig >= 0 && pimpl->groups[ig].psr_state == nullptr && pimpl->groups[ig].coprune_state == nullptr &&
        !pimpl->is_borrowed(ig) && pimpl->lookup_in_graph(g, ig) ? pimpl->fate_topk : 0;
}

void llama_moe_cache::build_lookahead_prefetch(const llm_graph_context & g, int32_t il,
        ggml_tensor * up_exps, ggml_tensor * down_exps,
        ggml_tensor * selected_experts, int32_t max_prefetch, float promote_crf) const {
    if (max_prefetch <= 0 || selected_experts == nullptr || up_exps == nullptr || down_exps == nullptr) {
        return;
    }
    if (g.cparams.moe_random_routing || il < 0 || (size_t) il >= pimpl->layers.size()) {
        return;
    }
    const int32_t ig = pimpl->layers[il].ig;
    if (ig < 0 || !pimpl->lookup_in_graph(g, ig) || !pimpl->groups[ig].dev.ok || pimpl->is_borrowed(ig)) {
        return;
    }
    if (pimpl->get_experts(up_exps, il) == nullptr || pimpl->get_experts(down_exps, il) == nullptr) {
        return;
    }
    ggml_context * ctx0 = g.ctx0;
    route_swap_begin(g); // the prefetch assigns slots too
    ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
    const int32_t key_il = pimpl->row_of(il);
    ggml_tensor * assign = pimpl->build_assign(ctx0, pimpl->groups[ig], key_il, ids, /*share=*/false);
    assign->op_params[GGML_INTERNAL_OP_PARAMS + 3] = std::clamp<int32_t>(max_prefetch, 1, 64);
    memcpy(&assign->op_params[GGML_INTERNAL_OP_PARAMS + 6], &promote_crf, sizeof(float));
    assign->op_params[GGML_INTERNAL_OP_PARAMS + 5] =
        1 | ((pimpl->evict_policy & 0x7) << 4) | (pimpl->scan_batch_lru ? (1 << 7) : 0) | ((pimpl->mult_cap & 0xff) << 8);
    if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
        return;
    }
    ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
    g.cb(assign, promote_crf > 0.f ? "ffn_moe_promote_slots" : "ffn_moe_lookahead_slots", il);

    ggml_tensor * filled = assign;
    for (ggml_tensor * w : { up_exps, down_exps }) {
        filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w, il), filled);
        // The bank has one layout per graph, so this copy must use the layout of the demand copies.
        if (w == down_exps && pimpl->groups[ig].dev.sparse(g.ubatch.n_tokens)) {
            filled->op_params[15] = CHONK_SPARSE_DOWN_TAG;
        }
        ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
    }
    ggml_build_forward_expand(g.gf, filled);

    if (promote_crf > 0.f) {
        return; // No second clock tick or demand counters.
    }
    ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], key_il, assign);
    ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
    ggml_build_forward_expand(g.gf, book);
}

bool llama_moe_cache::spmoe_can_lookahead(const llm_graph_context & g, int32_t il) const {
    if (!pimpl->spmoe_enabled || pimpl->spmoe_sm.is_killed() || pimpl->spmoe_sm.is_throttled()) {
        return false;
    }
    if (g.cparams.moe_random_routing || g.ubatch.n_seqs_unq > 1 || il < 0 || il >= pimpl->n_layer_main) {
        return false;
    }
    const int32_t ig = pimpl->layers[il].ig;
    return pimpl->spmoe_stage_eligible(ig) && pimpl->lookup_in_graph(g, ig);
}

void llama_moe_cache::spmoe_epoch_open(int32_t seq_id) {
    auto & c = *pimpl;
    if (!c.spmoe_enabled || c.spmoe_group < 0) {
        return;
    }
#ifdef GGML_USE_CUDA
    if (!c.cuda_spmoe) {
        return;
    }
    for (int i = 0; i < CHONK_SPMOE_MAX_SLOTS; ++i) {
        if (c.spmoe_sm.slots[i].state == chonk_spmoe_slot_state::ISSUED ||
                c.spmoe_sm.slots[i].state == chonk_spmoe_slot_state::TOMBSTONED) {
            bool done = false;
            if (ggml_cuda_spmoe_stage_query_slot(c.cuda_spmoe, i, &done)) {
                c.spmoe_sm.poll_event(i, done);
            }
        }
    }
    c.spmoe_sm.open_epoch(seq_id);
#else
    GGML_UNUSED(seq_id);
#endif
}

void llama_moe_cache::spmoe_draft_hint(int32_t seq_id, int32_t depth, int32_t prev_tok, int32_t proposed_tok) {
    auto & c = *pimpl;
    if (!c.spmoe_enabled || !c.spmoe_sm.can_accept() || c.spmoe_group < 0) {
        return;
    }
#ifdef GGML_USE_CUDA
    if (!c.cuda_spmoe || c.plan) {
        return;
    }
    std::array<std::pair<int32_t, int32_t>, CHONK_SPMOE_MAX_PER_DEPTH> preds = {};
    const int32_t n_pred = c.spmoe_pred.predict_for_draft(depth, prev_tok, proposed_tok,
        CHONK_SPMOE_MAX_PER_DEPTH, preds.data());
    if (n_pred <= 0) {
        return;
    }
    const auto & g = c.groups[c.spmoe_group];
    for (int32_t p = 0; p < n_pred; ++p) {
        const int32_t pil = preds[p].first;
        const int32_t eid = preds[p].second;
        if (pil < 0 || pil >= c.n_layer_main || eid < 0 || eid >= g.lru.n_expert) {
            continue;
        }
        const auto & l = c.layers[pil];
        if (l.ig != c.spmoe_group || l.experts.size() != 2 || !l.experts[0]->data || !l.experts[1]->data) {
            continue;
        }
        if (!c.pins.has(l.experts[0]) || !c.pins.has(l.experts[1])) {
            continue;
        }
        const chonk_spmoe_stage_key k_up   = { c.spmoe_gen, c.spmoe_device, c.spmoe_group, pil, 0, (int32_t) g.banks[0]->type, eid };
        const chonk_spmoe_stage_key k_down = { c.spmoe_gen, c.spmoe_device, c.spmoe_group, pil, 1, (int32_t) g.banks[1]->type, eid };
        const int slot = c.spmoe_sm.enqueue(seq_id, depth, k_up, k_down, nullptr, nullptr);
        if (slot < 0) {
            continue;
        }
        c.spmoe_sm.slots[slot].dev_ptr_up   = ggml_cuda_spmoe_stage_slot_ptr(c.cuda_spmoe, slot, 0);
        c.spmoe_sm.slots[slot].dev_ptr_down = ggml_cuda_spmoe_stage_slot_ptr(c.cuda_spmoe, slot, 1);
        const char * up_host   = static_cast<const char *>(l.experts[0]->data) + (size_t) eid * l.experts[0]->nb[2];
        const char * down_host = static_cast<const char *>(l.experts[1]->data) + (size_t) eid * l.experts[1]->nb[2];
        if (!ggml_cuda_spmoe_stage_copy_pair(c.cuda_spmoe, slot, up_host, down_host)) {
            c.spmoe_sm.close_epoch(seq_id, 0, 0, true);
            return;
        }
        c.spmoe_sm.mark_issued(slot);
    }
#else
    GGML_UNUSED(seq_id);
    GGML_UNUSED(depth);
    GGML_UNUSED(prev_tok);
    GGML_UNUSED(proposed_tok);
#endif
}

void llama_moe_cache::spmoe_epoch_seal(int32_t seq_id) {
    auto & c = *pimpl;
    if (!c.spmoe_enabled || c.spmoe_group < 0) {
        return;
    }
#ifdef GGML_USE_CUDA
    if (!c.cuda_spmoe || c.plan) {
        return;
    }
    for (int i = 0; i < CHONK_SPMOE_MAX_SLOTS; ++i) {
        if (c.spmoe_sm.slots[i].state == chonk_spmoe_slot_state::ISSUED ||
                c.spmoe_sm.slots[i].state == chonk_spmoe_slot_state::TOMBSTONED) {
            bool done = false;
            if (ggml_cuda_spmoe_stage_query_slot(c.cuda_spmoe, i, &done)) {
                c.spmoe_sm.poll_event(i, done);
            }
        }
    }
    chonk_spmoe_dev_table tbl = {};
    int ready_slots[CHONK_SPMOE_MAX_SLOTS] = {};
    const int n_ready = c.spmoe_sm.seal_epoch(seq_id, tbl, ready_slots);
    if (!ggml_cuda_spmoe_stage_publish(c.cuda_spmoe, &tbl, n_ready, ready_slots)) {
        c.spmoe_sm.close_epoch(seq_id, 0, 0, true);
    }
#else
    GGML_UNUSED(seq_id);
#endif
}

void llama_moe_cache::spmoe_epoch_close(int32_t seq_id, int32_t kept_depth, bool mismatch) {
    auto & c = *pimpl;
    if (!c.spmoe_enabled || c.spmoe_group < 0) {
        return;
    }
#ifdef GGML_USE_CUDA
    if (!c.cuda_spmoe) {
        return;
    }
    for (int i = 0; i < CHONK_SPMOE_MAX_SLOTS; ++i) {
        if (c.spmoe_sm.slots[i].state == chonk_spmoe_slot_state::ISSUED ||
                c.spmoe_sm.slots[i].state == chonk_spmoe_slot_state::TOMBSTONED) {
            bool done = false;
            if (ggml_cuda_spmoe_stage_query_slot(c.cuda_spmoe, i, &done)) {
                c.spmoe_sm.poll_event(i, done);
            }
        }
    }
    c.spmoe_sm.close_epoch(seq_id, kept_depth, 0, mismatch);
    chonk_spmoe_dev_table empty_tbl = {};
    (void) ggml_cuda_spmoe_stage_publish(c.cuda_spmoe, &empty_tbl, 0, nullptr);
#else
    GGML_UNUSED(seq_id);
    GGML_UNUSED(kept_depth);
    GGML_UNUSED(mismatch);
#endif
}

float llama_moe_cache::route_swap_enable(float beta) {
    float res = 0.0f;
    for (size_t ig = 0; ig < pimpl->groups.size(); ++ig) {
        impl::group & grp = pimpl->groups[ig];
        const float eff = chonk_cold::routing_config().bias_for_cache(std::min(beta, chonk_swap::beta_max), pimpl->devices[grp.id].buf_size);
        if (!grp.dev.ok || grp.dev.map == nullptr || pimpl->is_borrowed(ig) || grp.dev.map->ne[0] > chonk_swap::max_experts || !(eff > 0.0f)) {
            continue;
        }
        ggml_context_ptr ctx = impl::init_ctx(1);
        ggml_tensor * state = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, chonk_swap::n_state, grp.dev.map->ne[1]);
        ggml_format_name(state, "moe_cache.%d.route_state", (int) ig);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), pimpl->devices[grp.id].buft));
        if (!buf) {
            continue;
        }
        ggml_backend_buffer_clear(buf.get(), 0);
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        grp.route_ctx   = std::move(ctx);
        grp.route_buf   = std::move(buf);
        grp.route_state = state;
        res = std::max(res, eff);
    }
    return res;
}

void llama_moe_cache::route_swap_counts(uint64_t & swaps, uint64_t & rows, uint64_t & skipped, float & ewma) const {
    swaps = rows = skipped = 0;
    ewma = 0.0f;
    for (const auto & grp : pimpl->groups) {
        if (grp.route_state == nullptr) {
            continue;
        }
        std::vector<int32_t> data(ggml_nelements(grp.route_state));
        ggml_backend_tensor_get(grp.route_state, data.data(), 0, ggml_nbytes(grp.route_state));
        for (size_t i = 0; i < data.size(); i += chonk_swap::n_state) {
            ewma     = std::max(ewma, chonk_swap::to_float(data[i]));
            swaps   += (uint32_t) data[i + 1];
            rows    += (uint32_t) data[i + 2];
            skipped += (uint32_t) data[i + 3];
        }
    }
}

// 0 if the layers of group ig cannot substitute in the graph g
float llama_moe_cache::impl::route_beta(const llm_graph_context & g, int32_t ig) const {
    // Decode only: every row of a decode is an output. Prefill chunks and their tails are not.
    if (!g.cparams.route_swap_on || g.cparams.moe_random_routing || g.sweep_routes.latent ||
            g.n_outputs != (int64_t) g.ubatch.n_tokens || ig < 0 || (size_t) ig >= groups.size() ||
            groups[ig].route_state == nullptr || is_borrowed(ig) || !lookup_in_graph(g, ig)) {
        return 0.0f;
    }
    const float beta = std::min(g.cparams.route_swap.beta, chonk_swap::beta_max);
    return chonk_cold::routing_config().bias_for_cache(beta, devices[groups[ig].id].buf_size);
}

void llama_moe_cache::impl::upload_psr_map(group & g, bool async) {
    if (g.psr_map == nullptr) {
        return;
    }
    const moe_cache_lru & lru = g.lru;
    const size_t ne = (size_t) ggml_nelements(g.psr_map);
    if (g.psr_map_host.size() != ne) {
        g.psr_map_host.assign(ne, -1);
    } else {
        std::fill(g.psr_map_host.begin(), g.psr_map_host.end(), -1);
    }
    const bool ht_active = host_tier && host_tier->active();
    for (int32_t il : g.layers) {
        const bool row_all_pinned = !layers[il].experts.empty() &&
            std::none_of(layers[il].experts.begin(), layers[il].experts.end(),
                [&](const ggml_tensor * w) { return reads_direct(w, false); });
        for (int32_t e = 0; e < lru.n_expert; ++e) {
            const int32_t s = lru.slot_map[il][e];
            int32_t code = -1;
            if (s < g.n_slots) {
                code = s;
            } else if (row_all_pinned || (ht_active && host_tier->has_full_expert(il, e))) {
                code = -2;
            }
            g.psr_map_host[lru.make_key(il, e)] = code;
        }
    }
    if (async) {
        ggml_backend_tensor_set_async(devices[g.id].backend, g.psr_map, g.psr_map_host.data(), 0, ggml_nbytes(g.psr_map));
    } else {
        ggml_backend_tensor_set(g.psr_map, g.psr_map_host.data(), 0, ggml_nbytes(g.psr_map));
    }
}

bool llama_moe_cache::impl::group_uses_nvme(int32_t ig) const {
    if (!reader || !reader->ok || ig < 0 || (size_t) ig >= groups.size()) {
        return false;
    }
    for (int32_t il : groups[ig].layers) {
        for (const ggml_tensor * w : layers[il].experts) {
            if (reads_direct(w, false)) {
                return true;
            }
        }
    }
    return false;
}

bool llama_moe_cache::impl::ensure_psr_map(group & grp) {
    if (grp.psr_map != nullptr) {
        return true;
    }
    const int64_t n_layer  = (int64_t) layers.size();
    const int64_t n_expert = grp.lru.n_expert;
    ggml_context_ptr ctx = init_ctx(1);
    ggml_tensor * hmap   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert, n_layer);
    ggml_format_name(hmap, "moe_cache.%d.route_tier_map", (int) (&grp - groups.data()));
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), devices[grp.id].buft));
    if (!buf) {
        return false;
    }
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    grp.psr_map_host.assign((size_t) (n_expert * n_layer), -1);
    ggml_backend_tensor_set(hmap, grp.psr_map_host.data(), 0, ggml_nbytes(hmap));
    grp.psr_map_ctx = std::move(ctx);
    grp.psr_map_buf = std::move(buf);
    grp.psr_map     = hmap;
    return true;
}

bool llama_moe_cache::impl::coprune_eligible(const llm_graph_context & g, int32_t ig) const {
    if (!g.cparams.coprune_on || !g.cparams.coprune_cfg.enabled || g.cparams.moe_random_routing || g.sweep_routes.latent ||
            ig < 0 || (size_t) ig >= groups.size() || !groups[ig].coprune_enabled ||
            groups[ig].coprune_state == nullptr || is_borrowed(ig)) {
        return false;
    }
    const int64_t n_tokens = g.ubatch.n_tokens;
    if (n_tokens < 2 || n_tokens > chonk::kCoPruneMaxW || g.n_outputs != n_tokens) {
        return false;
    }
    if (lookup_in_graph(g, ig)) {
        return groups[ig].dev.map != nullptr;
    }
    const group & grp = groups[ig];
    return grp.psr_map != nullptr && n_tokens <= max_batch && n_expert_used <= grp.lru.n_dyn_free();
}

bool llama_moe_cache::impl::psr_eligible(const llm_graph_context & g, int32_t ig) const {
    if (!g.cparams.psr_on || !g.cparams.psr_cfg.enabled || g.cparams.moe_random_routing || g.sweep_routes.latent ||
            ig < 0 || (size_t) ig >= groups.size() || !groups[ig].psr_enabled ||
            (!g.cparams.coprune_psr_coop && groups[ig].coprune_enabled) ||
            groups[ig].psr_state == nullptr || is_borrowed(ig)) {
        return false;
    }
    // Keep prompt-context prefix exact; run PSR on decode and scored KLD ubatches (all tokens outputs).
    if (!g.cparams.psr_calib && g.n_outputs != (int64_t) g.ubatch.n_tokens) {
        return false;
    }
    if (lookup_in_graph(g, ig)) {
        return groups[ig].dev.map != nullptr;
    }
    // Host copy() path (e.g. GLM-5.4 NVMe or looped VRAM-protect): router probs/ids still live on device.
    const group & grp = groups[ig];
    const int64_t n_tokens = g.ubatch.n_tokens;
    const int32_t avail_slots = grp.lru.n_dyn_free();
    return grp.psr_map != nullptr && n_tokens >= 1 && n_tokens <= max_batch &&
        std::min<int64_t>(n_tokens * n_expert_used, grp.lru.n_expert) <= avail_slots;
}

bool llama_moe_cache::fast_router_allowed(llm_arch arch, uint32_t gating, bool biased, uint32_t groups) const {
    const char * reason = chonk::fast_router_block_reason(arch, gating, biased, groups, pimpl->allow_unverified_router);
    if (reason) {
        std::call_once(pimpl->router_warning, [reason] {
            LLAMA_LOG_WARN("[chonk] PSR/CoPrune disabled for KLD-unverified router (%s). Opt in with CHONK_FAST_ALLOW_UNVERIFIED_ROUTER=1\n", reason);
        });
    }
    return !reason;
}

bool llama_moe_cache::psr_enable(const chonk::PsrConfig & cfg) {
    if (!cfg.enabled) {
        return false;
    }
    bool any = false;
    const int64_t n_layer = (int64_t) pimpl->layers.size();
    for (size_t ig = 0; ig < pimpl->groups.size(); ++ig) {
        impl::group & grp = pimpl->groups[ig];
        const int64_t n_expert = grp.lru.n_expert;
        if (grp.layers.empty() || grp.n_slots <= 0 || pimpl->is_borrowed(ig) ||
                grp.route_state != nullptr || grp.psr_state != nullptr ||
                n_expert <= 0 || n_expert > chonk_psr::max_experts) {
            continue;
        }
        // Probe backend support for ggml_internal_moe_psr before allocating state.
        {
            ggml_context_ptr probe_ctx = impl::init_ctx(8);
            const int64_t k_probe = std::max<int64_t>(1, std::min<int64_t>(pimpl->n_expert_used, n_expert));
            ggml_tensor * p_ids   = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_I32, k_probe, 1);
            ggml_tensor * p_probs = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_F32, n_expert, 1);
            ggml_tensor * p_snap  = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_I32, n_expert, n_layer);
            ggml_tensor * p_state = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_I32, chonk_psr::n_state, n_layer);
            ggml_tensor * p_op    = chonk_psr::build(probe_ctx.get(), cfg, 0, p_ids, p_probs, p_snap, p_state);
            if (!chonk_psr::op_valid(p_op) || !ggml_backend_supports_op(pimpl->devices[grp.id].backend, p_op)) {
                continue;
            }
        }
        if (!pimpl->ensure_psr_map(grp)) {
            continue;
        }
        ggml_context_ptr ctx = impl::init_ctx(1);
        ggml_tensor * state = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, chonk_psr::n_state, n_layer);
        ggml_format_name(state, "moe_cache.%d.psr_state", (int) ig);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), pimpl->devices[grp.id].buft));
        if (!buf) {
            continue;
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_memset(state, 0, 0, ggml_nbytes(state));
        grp.psr_ctx          = std::move(ctx);
        grp.psr_buf          = std::move(buf);
        grp.psr_state        = state;
        grp.psr_expert_bytes = cfg.expert_bytes;
        grp.psr_enabled      = true;
        any = true;
    }
    return any;
}

uint32_t llama_moe_cache::psr_max_tokens() const {
    const uint32_t ig_limit = max_in_graph_tokens();
    if (ig_limit > 0) {
        return ig_limit;
    }
    // Host-path PSR fallback (e.g. GLM-5.4 NVMe where max_in_graph_tokens() == 0).
    uint32_t res = 0;
    for (size_t ig = 0; ig < pimpl->groups.size(); ++ig) {
        const impl::group & grp = pimpl->groups[ig];
        if ((grp.psr_state == nullptr && grp.coprune_state == nullptr) || grp.psr_map == nullptr || pimpl->is_borrowed(ig)) {
            continue;
        }
        uint32_t cap = std::min<uint32_t>(32u, (uint32_t) impl::max_batch);
        if (pimpl->n_expert_used > 0 && grp.lru.n_dyn_free() < grp.lru.n_expert) {
            cap = std::min<uint32_t>(cap, std::max<uint32_t>(1u, (uint32_t) (grp.lru.n_dyn_free() / pimpl->n_expert_used)));
        }
        res = res == 0 ? cap : std::min(res, cap);
    }
    return res;
}

void llama_moe_cache::route_swap_begin(const llm_graph_context & g) const {
    if ((!g.cparams.route_swap_on && !g.cparams.psr_on && !g.cparams.coprune_on) || g.route_snapshot_done) {
        return;
    }
    g.route_snapshot_done = true;
    for (size_t ig = 0; ig < pimpl->groups.size(); ++ig) {
        const impl::group & grp = pimpl->groups[ig];
        const bool do_swap    = pimpl->route_beta(g, ig) > 0.0f && std::any_of(grp.layers.begin(), grp.layers.end(),
                [&](int32_t il) { return g.cparams.route_swap.layer(il); });
        const bool do_coprune = !do_swap && pimpl->coprune_eligible(g, ig);
        const bool do_psr     = !do_swap && (!do_coprune || g.cparams.coprune_psr_coop) && pimpl->psr_eligible(g, ig);
        if (!do_swap && !do_coprune && !do_psr) {
            continue;
        }
        if (do_swap || pimpl->lookup_in_graph(g, ig)) {
            // The map changes when a lookup assigns slots, in graph order, never when a copy completes. The copy taken
            // before the first lookup of the graph gives all layers the residency at the token boundary.
            ggml_tensor * snapshot = ggml_cont(g.ctx0, grp.dev.map);
            ggml_format_name(snapshot, "moe_route_snapshot.%d", (int) ig);
            ggml_backend_sched_set_tensor_backend(g.sched, snapshot, pimpl->devices[grp.id].backend);
            ggml_build_forward_expand(g.gf, snapshot);
            g.route_snapshots[ig] = snapshot;
        } else {
            // Host copy() path: bind persistent device map updated before graph execution and after each copy().
            g.route_snapshots[ig] = grp.psr_map;
        }
    }
}

bool llama_moe_cache::coprune_enable(const chonk::CoPruneConfig & cfg) {
    if (!cfg.enabled) {
        return false;
    }
    bool any = false;
    const int64_t n_layer = (int64_t) pimpl->layers.size();
    for (size_t ig = 0; ig < pimpl->groups.size(); ++ig) {
        impl::group & grp = pimpl->groups[ig];
        const int64_t n_expert = grp.lru.n_expert;
        if (grp.layers.empty() || grp.n_slots <= 0 || pimpl->is_borrowed(ig) ||
                grp.route_state != nullptr || grp.coprune_state != nullptr ||
                n_expert <= 0 || n_expert > chonk_coprune::max_experts) {
            continue;
        }
        // Probe backend support for ggml_internal_moe_coprune and ggml_internal_moe_coprune_scale before allocating.
        {
            ggml_context_ptr probe_ctx = impl::init_ctx(12);
            const int64_t k_probe = std::max<int64_t>(2, std::min<int64_t>(pimpl->n_expert_used, n_expert));
            ggml_tensor * p_ids   = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_I32, k_probe, 2);
            ggml_tensor * p_probs = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_F32, n_expert, 2);
            ggml_tensor * p_snap  = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_I32, n_expert, n_layer);
            ggml_tensor * p_state = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_I32, chonk_coprune::n_state, n_layer);
            ggml_tensor * p_op    = chonk_coprune::build(probe_ctx.get(), cfg, 0,
                    cfg.effective_lambda(true), chonk::kCoPruneDefaultCostCold, p_ids, p_probs, p_snap, p_state);
            ggml_tensor * p_w     = ggml_new_tensor_3d(probe_ctx.get(), GGML_TYPE_F32, 1, k_probe, 2);
            ggml_tensor * p_sc    = chonk_coprune::build_scale(probe_ctx.get(), p_w, p_op, false);
            if (!chonk_coprune::op_valid(p_op) || !chonk_coprune::scale_op_valid(p_sc) ||
                    !ggml_backend_supports_op(pimpl->devices[grp.id].backend, p_op) ||
                    !ggml_backend_supports_op(pimpl->devices[grp.id].backend, p_sc)) {
                continue;
            }
        }
        if (!pimpl->ensure_psr_map(grp)) {
            continue;
        }
        ggml_context_ptr ctx = impl::init_ctx(1);
        ggml_tensor * state = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, chonk_coprune::n_state, n_layer);
        ggml_format_name(state, "moe_cache.%d.coprune_state", (int) ig);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), pimpl->devices[grp.id].buft));
        if (!buf) {
            continue;
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_memset(state, 0, 0, ggml_nbytes(state));
        grp.coprune_ctx          = std::move(ctx);
        grp.coprune_buf          = std::move(buf);
        grp.coprune_state        = state;
        grp.coprune_expert_bytes = cfg.expert_bytes;
        grp.coprune_enabled      = true;
        any = true;
    }
    return any;
}

ggml_tensor * llama_moe_cache::build_coprune(const llm_graph_context & g, int32_t il, ggml_tensor * selected_experts,
        ggml_tensor * score, ggml_tensor * probs, ggml_tensor ** coprune_op_out) const {
    if (coprune_op_out != nullptr) {
        *coprune_op_out = nullptr;
    }
    if (!g.cparams.coprune_on || score == nullptr || probs == nullptr || il < 0 || (size_t) il >= pimpl->layers.size()) {
        return selected_experts;
    }
    const int32_t key_il   = pimpl->row_of(il);
    const int32_t max_phys = pimpl->schedule.n_phys > 0
        ? std::min<int32_t>(pimpl->schedule.n_phys, pimpl->n_layer_main)
        : pimpl->n_layer_main;
    if (!g.cparams.coprune_cfg.layer_allowed(key_il, max_phys)) {
        return selected_experts;
    }
    const int32_t ig = pimpl->layers[il].ig;
    if (ig < 0 || !pimpl->coprune_eligible(g, ig)) {
        return selected_experts;
    }
    const auto snapshot = g.route_snapshots.find(ig);
    if (snapshot == g.route_snapshots.end() || snapshot->second == nullptr) {
        return selected_experts;
    }
    const bool  is_nvme = !pimpl->lookup_in_graph(g, ig) && pimpl->group_uses_nvme(ig);
    const float c_cold  = is_nvme ? chonk::kCoPruneDefaultCostCold : g.cparams.coprune_cfg.effective_cost_host();
    const float lambda  = g.cparams.coprune_cfg.effective_lambda(is_nvme);
    ggml_tensor * res = chonk_coprune::build(g.ctx0, g.cparams.coprune_cfg, key_il, lambda, c_cold,
            selected_experts, probs, snapshot->second, pimpl->groups[ig].coprune_state, score);
    if (!chonk_coprune::op_valid(res) || !ggml_backend_supports_op(pimpl->backend(il), res)) {
        return selected_experts;
    }
    ggml_backend_sched_set_tensor_backend(g.sched, res, pimpl->backend(il));
    g.cb(res, "ffn_moe_coprune", il);
    if (coprune_op_out != nullptr) {
        *coprune_op_out = res;
    }
    return chonk_coprune::ids_view(g.ctx0, res);
}

ggml_tensor * llama_moe_cache::build_coprune_scale(const llm_graph_context & g, int32_t il, ggml_tensor * weights,
        ggml_tensor * coprune_op, bool apply_scale) const {
    if (weights == nullptr || coprune_op == nullptr || il < 0 || (size_t) il >= pimpl->layers.size()) {
        return weights;
    }
    ggml_tensor * scaled = chonk_coprune::build_scale(g.ctx0, weights, coprune_op, apply_scale);
    if (!chonk_coprune::scale_op_valid(scaled) || !ggml_backend_supports_op(pimpl->backend(il), scaled)) {
        return weights;
    }
    ggml_backend_sched_set_tensor_backend(g.sched, scaled, pimpl->backend(il));
    g.cb(scaled, "ffn_moe_coprune_scale", il);
    return scaled;
}

ggml_tensor * llama_moe_cache::build_psr(const llm_graph_context & g, int32_t il, ggml_tensor * selected_experts,
        ggml_tensor * score, ggml_tensor * probs, ggml_tensor ** psr_op_out) const {
    if (psr_op_out != nullptr) {
        *psr_op_out = nullptr;
    }
    if (!g.cparams.psr_on || score == nullptr || probs == nullptr || il < 0 || (size_t) il >= pimpl->layers.size() ||
            !g.cparams.psr_cfg.layer_allowed(il)) {
        return selected_experts;
    }
    const int32_t ig = pimpl->layers[il].ig;
    if (ig < 0 || !pimpl->psr_eligible(g, ig)) {
        return selected_experts;
    }
    const auto snapshot = g.route_snapshots.find(ig);
    if (snapshot == g.route_snapshots.end() || snapshot->second == nullptr) {
        return selected_experts;
    }
    const int32_t key_il = pimpl->row_of(il);
    ggml_tensor * res = chonk_psr::build(g.ctx0, g.cparams.psr_cfg, key_il,
            selected_experts, probs, snapshot->second, pimpl->groups[ig].psr_state, score);
    if (!chonk_psr::op_valid(res) || !ggml_backend_supports_op(pimpl->backend(il), res)) {
        return selected_experts;
    }
    ggml_backend_sched_set_tensor_backend(g.sched, res, pimpl->backend(il));
    g.cb(res, "ffn_moe_psr", il);
    if (psr_op_out != nullptr) {
        *psr_op_out = res;
    }
    return chonk_psr::ids_view(g.ctx0, res);
}

ggml_tensor * llama_moe_cache::build_psr_scale(const llm_graph_context & g, int32_t il, ggml_tensor * weights,
        ggml_tensor * psr_op) const {
    if (weights == nullptr || psr_op == nullptr || il < 0 || (size_t) il >= pimpl->layers.size()) {
        return weights;
    }
    ggml_tensor * scaled = chonk_psr::build_scale(g.ctx0, weights, psr_op);
    if (!chonk_psr::scale_op_valid(scaled) || !ggml_backend_supports_op(pimpl->backend(il), scaled)) {
        return weights;
    }
    ggml_backend_sched_set_tensor_backend(g.sched, scaled, pimpl->backend(il));
    g.cb(scaled, "ffn_moe_psr_scale", il);
    return scaled;
}

ggml_tensor * llama_moe_cache::build_route_swap(const llm_graph_context & g, int32_t il, ggml_tensor * selected_experts,
        ggml_tensor * score, ggml_tensor * probs) const {
    if (!g.cparams.route_swap_on || score == nullptr || probs == nullptr || il < 0 || (size_t) il >= pimpl->layers.size() ||
            !g.cparams.route_swap.layer(il)) {
        return selected_experts;
    }
    const int32_t ig = pimpl->layers[il].ig;
    const auto snapshot = g.route_snapshots.find(ig);
    if (snapshot == g.route_snapshots.end()) {
        return selected_experts;
    }
    const int32_t key_il = pimpl->row_of(il);
    ggml_tensor * res = chonk_swap::build(g.ctx0, g.cparams.route_swap, pimpl->route_beta(g, ig), key_il,
            selected_experts, score, probs, snapshot->second, pimpl->groups[ig].route_state);
    if (!chonk_swap::op_valid(res) || !ggml_backend_supports_op(pimpl->backend(il), res)) {
        return selected_experts;
    }
    ggml_backend_sched_set_tensor_backend(g.sched, res, pimpl->backend(il));
    g.cb(res, "ffn_moe_route_swap", il);
    return chonk_swap::ids_view(g.ctx0, res);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts,
        ggml_tensor * router_weights) const {
#ifdef GGML_USE_CUDA
    if (pimpl->plan && pimpl->plan->sweep_tiles) {
        return {};
    }
#endif
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    bool needs_cache = false;
    for (const ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        needs_cache = needs_cache || llama_moe_cache_needs_cache(w);
    }
    auto skip = [&]() -> llama_moe_cache_lookup {
        if (needs_cache) {
            throw std::runtime_error(format("layer %d: experts not in host memory need the MoE cache: a ubatch of at most %d tokens, a cache that holds its experts and a device that runs the lookup",
                il, (int) impl::max_batch));
        }
        if (layer.early && layer.defer_early) {
            pimpl->cb_post_moe_fallback.fetch_add(1, std::memory_order_relaxed);
        }
        return {};
    };

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    // it also runs warm_up, which a group that is only looked up on the host needs as well
    if (ig >= 0 && (pimpl->groups[ig].dev.ok || pimpl->expert_set ||
            pimpl->groups[ig].psr_state != nullptr || pimpl->groups[ig].coprune_state != nullptr)) {
        auto input = std::make_unique<impl::input>(pimpl.get(), ig, in_graph);
        input->init(*g.res, g.ubatch.n_tokens);
        input->spare = impl::host_threads_spare(g.cparams, g.ubatch.n_tokens);
        g.res->add_input(std::move(input));
    }

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    const bool in_graph_cold = in_graph && pimpl->cold.enabled && pimpl->cold.doorbell && pimpl->hp.cold_ok;
    if (pimpl->cold.q81 && pimpl->cpu_share == 0 && !in_graph_cold) {
        cpu_part = false;
    }
    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1], in_graph_cold) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
#ifdef GGML_USE_CUDA
        if (pimpl->plan && pimpl->plan->selective) {
            auto & p = *pimpl->plan;
            for (size_t j = 0; j < p.routes.size(); ++j) {
                if (p.routes[j].il == il) {
                    ggml_tensor * end_node = nullptr;
                    for (int k = ggml_graph_n_nodes(g.gf) - 1; k >= 0; --k) {
                        ggml_tensor * cand = ggml_graph_node(g.gf, k);
                        if (!prefill_is_view_op(cand->op)) {
                            end_node = cand;
                            break;
                        }
                    }
                    if (end_node) {
                        p.routes[j].ids = selected_experts;
                        p.routes[j].router_end = end_node;
                        p.node_tags.emplace(end_node, -(int(j + 1)*4 + 2));
                    }
                    break;
                }
            }
        }
#endif
        return skip();
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w, il);
        if (experts == nullptr) {
            return skip();
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT, il) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT,  il) : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps || layer.weight_before_ffn ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        ggml_tensor * mm  = ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s);
        g.set_prec_mm_id(mm, w);
        if (!ggml_backend_supports_op(pimpl->backend(il), mm)) {
            return skip();
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    // Count an actual input batch once, not graph construction, layer visits or distinct IDs.
    auto count_tokens = [&]() {
        if ((pimpl->json_stats || pimpl->chonk_profile) && !g.moe_tokens_counted) {
            g.res->add_input(std::make_unique<impl::token_input>(pimpl->tokens));
            g.moe_tokens_counted = true;
        }
    };

    if (in_graph) {
        // the layers that can have a CPU part leave the CPU share of their misses to the host, as with a slot map
        const bool share = cpu_map != nullptr && pimpl->groups[ig].dev.carry != nullptr &&
            (!pimpl->hybrid_mult_active || g.ubatch.n_tokens >= (uint32_t) pimpl->hybrid_mult_cfg.min_tokens);
        if (share) {
            pimpl->hp.n_threads_next.store(impl::host_threads(g.cparams, g.ubatch.n_tokens));
        }

        // looped layers share the cache entries of the layer that owns their experts
        const int32_t key_il = pimpl->row_of(il);
        // AdapMoE Soft Top-K: prune low-weight cold PCIe misses only (never drop VRAM hits) and renormalize kept weights.
        // Compatible with both plain cache_assign and Fiddler/cpu_share (src[7]=carry, src[8]=weights).
        const auto & cfg = chonk_cold::routing_config();
        const int k = (int) selected_experts->ne[0];
        const int64_t experts = pimpl->groups[ig].lru.n_expert;
        // Exclude multi-token prefill tails (n_outputs < n_tokens); keep decode, MTP, wide-verify, batched decode, and perplexity active.
        const bool all_outputs = g.n_outputs == (int64_t) g.ubatch.n_tokens;
        const bool eligible = all_outputs && (!cfg.preset || (g.model.arch == LLM_ARCH_NEMOCHONK && (k == 6 || k == 10)));
        const auto & tail = pimpl->tail;
        const bool use_tail = tail.applies(g.ubatch.n_tokens) && k > tail.min_k && k <= 255 &&
            !layer.weight_before_ffn && !layer.biases && g.loras->empty();
        const bool prune = !tail.threshold && eligible && cfg.ppm && (g.model.arch == LLM_ARCH_NEMOCHONK || g.model.arch == LLM_ARCH_QWEN4EXP) &&
            (experts == 128 || experts == 256 || experts == 512) && k >= 6 && k <= 10 && k > cfg.minimum(k) &&
            !layer.weight_before_ffn && !layer.biases && g.loras->empty() && selected_experts->ne[1] <= 64;
        const float soft_tau = tail.threshold ? (use_tail ? float(tail.threshold)/chonk_tail::scale : 0.0f) :
                               eligible && cfg.ppm ? (prune ? cfg.ppm / 1000000.0f : 0.0f) : chonk_soft_topk_tau();
        const int32_t soft_min_k = use_tail ? tail.min_k : prune ? cfg.minimum(k) : chonk_soft_topk_min_k(k);
        ggml_tensor * r_weights = nullptr;
        bool use_soft_topk = !g.cparams.psr_on && !g.cparams.coprune_on && soft_tau > 0.0f && router_weights != nullptr &&
            router_weights->type == GGML_TYPE_F32 && router_weights->ne[0] == 1 &&
            router_weights->ne[1] == selected_experts->ne[0] &&
            router_weights->ne[2] == selected_experts->ne[1] &&
            ggml_nelements(router_weights) == ggml_nelements(ids);
        if (use_soft_topk) {
            r_weights = ggml_is_contiguous(router_weights) ? router_weights : ggml_cont(ctx0, router_weights);
        }
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        ggml_tensor * assign = pimpl->build_assign(ctx0, pimpl->groups[ig], key_il, ids, share, r_weights, use_soft_topk ? soft_tau : 0.0f, soft_min_k);
        if (use_tail && use_soft_topk) {
            assign->op_params[GGML_INTERNAL_OP_PARAMS + 5] |= chonk_tail::flag | chonk_cold::active;
            assign->op_params[GGML_INTERNAL_OP_PARAMS + 7] = tail.threshold | (uint32_t(tail.min_k) << 24);
        }
        if (use_soft_topk && !ggml_backend_supports_op(pimpl->backend(il), assign)) {
            use_soft_topk = false;
            r_weights = nullptr;
            assign = pimpl->build_assign(ctx0, pimpl->groups[ig], key_il, ids, share);
        }
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return skip();
        }
        ggml_tensor * soft_renorm = nullptr;
        if (use_soft_topk) {
            soft_renorm = pimpl->build_soft_renorm(ctx0, r_weights, assign, layer.sparse_ids ? ids : nullptr);
            if (!ggml_backend_supports_op(pimpl->backend(il), soft_renorm)) {
                use_soft_topk = false;
                soft_renorm = nullptr;
                assign = pimpl->build_assign(ctx0, pimpl->groups[ig], key_il, ids, share);
                if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
                    return skip();
                }
            }
        }
        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection,
        // and a LoRA adds its delta for all the selected experts
        const bool two_pass = !layer.biases && g.loras->empty();
        const bool early_active = layer.early && (!layer.defer_early || two_pass);
        if (layer.early && !layer.defer_early) {
            pimpl->cb_early_invoked.fetch_add(1, std::memory_order_relaxed);
        } else if (layer.early && layer.defer_early && !two_pass) {
            pimpl->cb_deferred_skipped_single_pass.fetch_add(1, std::memory_order_relaxed);
        }

        count_tokens();
        // Preserve Fiddler fields and the cold-tail flags validated above.
        assign->op_params[GGML_INTERNAL_OP_PARAMS + 5] |=
            (early_active ? 1 : 0) | ((pimpl->evict_policy & 0x7) << 4) | (pimpl->scan_batch_lru ? (1 << 7) : 0) | ((pimpl->mult_cap & 0xff) << 8);
        if (prune && use_soft_topk) {
            assign->op_params[GGML_INTERNAL_OP_PARAMS + 5] |= chonk_cold::active | (cfg.verbose ? chonk_cold::trace : 0u);
            if (cfg.preset && !cfg.turbo) {
                assign->op_params[GGML_INTERNAL_OP_PARAMS + 5] |= chonk_cold::cold_budget;
            }
            assign->op_params[GGML_INTERNAL_OP_PARAMS + 7] = cfg.pack(k);
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
        g.cb(assign, "ffn_moe_slots", il);

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        const bool spmoe_fill_ok = pimpl->spmoe_stage_eligible(ig) && !share && !prune && !use_soft_topk &&
            !g.cparams.moe_random_routing && g.ubatch.n_seqs_unq == 1 && !pimpl->spmoe_sm.is_throttled() &&
            il >= 0 && il < pimpl->n_layer_main;
        ggml_tensor * filled = assign;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            const int32_t bank_idx = (w == layer.up_exps) ? 0 : (w == layer.down_exps ? 1 : -1);
            filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w, il), filled,
                (spmoe_fill_ok && bank_idx >= 0) ? key_il : -1, ig, bank_idx);
            if (bank_idx == 1 && pimpl->groups[ig].dev.sparse(g.ubatch.n_tokens)) {
                filled->op_params[15] = CHONK_SPARSE_DOWN_TAG;
            }
            ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        ggml_build_forward_expand(g.gf, filled);
        if (soft_renorm != nullptr) {
            // expand after filled so side-stream H2D fills launch before soft_renorm runs on the compute stream
            ggml_backend_sched_set_tensor_backend(g.sched, soft_renorm, pimpl->backend(il));
            g.cb(soft_renorm, "ffn_moe_weights_soft", il);
            ggml_build_forward_expand(g.gf, soft_renorm);
        }

        ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], key_il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        llama_moe_cache_lookup res;
        res.il             = il;
        res.slots          = two_pass ? plane(assign, 2) : plane(filled, 0);
        res.early_deferred = layer.early && layer.defer_early && two_pass;
        if (two_pass) {
            res.slots_miss = plane(filled, 3);
        }
        if (share) {
            res.host_ids = plane(assign, 4);
        }
        if (soft_renorm != nullptr) {
            res.weights = soft_renorm;
        }

        return res;
    }

    if (layer.sparse_ids) {
        // Host slot_map uses ggml_get_rows which requires non-negative indices; fall back to direct MUL_MAT_ID (-1 safe).
        return skip();
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return skip();
    }
    count_tokens();
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // Keep the gate and up matmuls adjacent for fusion. The in-graph fill already visits both weight views.
    if (layer.gate_exps && layer.up_exps) {
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.gate_exps, il));
        ggml_build_forward_order(g.gf, pimpl->get_experts(layer.up_exps,   il));
    }

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    if (layer.early && layer.defer_early) {
        pimpl->cb_post_moe_fallback.fetch_add(1, std::memory_order_relaxed);
    }
    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

bool llama_moe_cache::can_cold_call_early(const llama_moe_cache_lookup & lookup) const {
    if (!pimpl->cold.enabled || !pimpl->cold.doorbell || !pimpl->hp.cold_ok || lookup.host_ids == nullptr) {
        return false;
    }
    if (lookup.il < 0 || (size_t) lookup.il >= pimpl->layers.size()) {
        return false;
    }
    const int32_t pil = pimpl->row_of(lookup.il);
    return pimpl->layers[pil].direct_cold;
}

void llama_moe_cache::build_host_call_early(const llm_graph_context & g, llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts) const {
    if (!can_cold_call_early(lookup) || lookup.cold_ticket != nullptr) {
        return;
    }
    ggml_tensor * input = ggml_is_contiguous(cur) ? cur : ggml_cont(g.ctx0, cur);
    ggml_tensor * sel   = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(g.ctx0, selected_experts);
    const int32_t pil   = pimpl->row_of(lookup.il);
    ggml_tensor * ticket = pimpl->build_cold_call(g.ctx0, pil, lookup.host_ids, sel, input);
    ggml_backend_sched_set_tensor_backend(g.sched, ticket, pimpl->backend(lookup.il));
    g.cb(ticket, "ffn_moe_host_call", lookup.il);
    ggml_build_forward_expand(g.gf, ticket);
    lookup.cold_ticket = ticket;
    lookup.cold_input  = input;
    lookup.cold_sel    = sel;
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data,
        const std::function<void()> & between_passes) const {
    GGML_ASSERT(lookup.slots != nullptr);

    // the misses that a lookup within the graph leaves to the host: the call comes before the experts of the device,
    // so that the host computes its experts while the device computes the others
    ggml_tensor * ticket = nullptr;
    ggml_tensor * cold_ticket = lookup.cold_ticket;
    ggml_tensor * input  = lookup.cold_input;
    ggml_tensor * sel    = lookup.cold_sel;
    if (lookup.host_ids != nullptr && cold_ticket == nullptr) {
        input = ggml_is_contiguous(cur) ? cur : ggml_cont(g.ctx0, cur);
        sel   = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(g.ctx0, selected_experts);

        if (can_cold_call_early(lookup)) {
            const int32_t pil = pimpl->row_of(lookup.il);
            cold_ticket = pimpl->build_cold_call(g.ctx0, pil, lookup.host_ids, sel, input);
            ggml_backend_sched_set_tensor_backend(g.sched, cold_ticket, pimpl->backend(lookup.il));
            g.cb(cold_ticket, "ffn_moe_host_call", lookup.il);
            ggml_build_forward_expand(g.gf, cold_ticket);
        } else {
            // no part for a graph that is only measured
            const auto * part = pimpl->hp.base != nullptr ? pimpl->get_host_part(g.ctx0, lookup.il, input, sel, build, user_data) : nullptr;
            if (part != nullptr || pimpl->hp.base == nullptr) {
                ticket = pimpl->build_host_call(g.ctx0, lookup.host_ids, sel, input, part);
                ggml_backend_sched_set_tensor_backend(g.sched, ticket, pimpl->backend(lookup.il));
                g.cb(ticket, "ffn_moe_host_call", lookup.il);
                ggml_build_forward_expand(g.gf, ticket);
            }
        }
    }

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.slots_miss != nullptr) {
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        if (between_passes) {
            between_passes();
            if (lookup.early_deferred) {
                pimpl->cb_between_passes_invoked.fetch_add(1, std::memory_order_relaxed);
            }
        } else if (lookup.early_deferred) {
            pimpl->cb_post_moe_fallback.fetch_add(1, std::memory_order_relaxed);
        }
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (cold_ticket != nullptr) {
        experts = pimpl->build_cold_add(g.ctx0, experts, cold_ticket, lookup.host_ids, sel, input);
        ggml_backend_sched_set_tensor_backend(g.sched, experts, pimpl->backend(lookup.il));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
        if (pimpl->cold.promote_crf > 0.f) {
            // Finish current readers before reusing victims. Side-stream fills join on the next bank use.
            ggml_build_forward_expand(g.gf, experts);
            const auto & banks = pimpl->layers[lookup.il].experts;
            if (banks.size() == 2) {
                build_lookahead_prefetch(g, lookup.il, banks[0], banks[1], lookup.host_ids,
                                         pimpl->cold.max_per_layer, pimpl->cold.promote_crf);
            }
        }
    } else if (ticket != nullptr) {
        experts = pimpl->build_host_add(g.ctx0, experts, ticket, lookup.host_ids, sel, input);
        ggml_backend_sched_set_tensor_backend(g.sched, experts, pimpl->backend(lookup.il));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    } else if (lookup.host_ids != nullptr) {
        // the experts of the host read a tensor that is not in host memory: they are computed in the graph, as with a slot map
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.host_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
    return pimpl->get_scales(w, kind, il);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size, bool bulk) {
    if (!pimpl->reads_direct(w, bulk)) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

void llama_moe_cache::will_need_experts(const ggml_tensor * w, const std::vector<bool> & used, bool bulk) const {
    pimpl->will_need_experts(w, used, bulk);
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

void llama_moe_cache::warmup() {
    pimpl->warmup();
}

uint32_t llama_moe_cache::borrow_n_tokens() const {
    return pimpl->borrow_n_tokens;
}

uint32_t llama_moe_cache::max_in_graph_tokens() const {
    std::vector<chonk::InGraphGroupInfo> info;
    info.reserve(pimpl->groups.size());
    bool has_group = false;
    for (size_t ig = 0; ig < pimpl->groups.size(); ++ig) {
        const auto & g = pimpl->groups[ig];
        if (!g.layers.empty()) {
            has_group = true;
        }
        info.push_back({
            !g.layers.empty(),
            g.dev.ok,
            g.dev.max_in_graph,
            (int64_t) g.n_slots,
            g.ref.empty() ? 0 : g.ref[0]->ne[2],
            pimpl->is_borrowed((int32_t) ig),
        });
    }
    if (!has_group) {
        return (uint32_t) impl::max_batch;
    }
    return chonk::effective_max_in_graph(info, pimpl->n_expert_used, pimpl->borrow_n_tokens, (uint32_t) impl::max_batch);
}

uint32_t llama_moe_cache::borrow_n_tokens(const llama_model & model, ggml_backend_dev_t dev) {
    if (model.hparams.n_expert == 0 || ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev)) != SIZE_MAX) {
        return 0;
    }
    uint32_t n_tokens = (uint32_t) impl::configured_max_in_graph();
    while (n_tokens > 0 && impl::offloads(dev, model.hparams.n_expert_used_max(), n_tokens)) {
        n_tokens--;
    }
    return n_tokens;
}

std::vector<ggml_backend_t> llama_moe_cache::borrow_backends() const {
    return pimpl->borrow_backends();
}

void llama_moe_cache::borrow(ggml_backend_t backend, size_t size, bool plan_only, uint32_t width) {
    // Size the minimum slot count and build the banks with the same limit as the probe.
    const uint32_t previous = pimpl->borrow_n_tokens;
    pimpl->borrow_n_tokens = std::max(previous, width);
    pimpl->borrow(backend, size, plan_only, width > previous);
    if (plan_only || !borrow_active()) {
        pimpl->borrow_n_tokens = previous;
    }
}

size_t llama_moe_cache::borrow_size(ggml_backend_dev_t dev) const {
    return pimpl->borrow_size(dev);
}

bool llama_moe_cache::borrow_active() const {
    return pimpl->borrow_active();
}

void llama_moe_cache::borrow_invalidate() {
    pimpl->borrow_invalidate();
}

void llama_moe_cache::build_borrow(const llm_graph_context & g, bool decoder) const {
    pimpl->build_borrow(g, decoder);
}

llama_test_moe_cache_borrow_info llama_moe_cache::borrow_info(ggml_backend_dev_t dev) const {
    llama_test_moe_cache_borrow_info res = {};
    res.n_tokens = pimpl->borrow_n_tokens;
    for (const auto & d : pimpl->devices) {
        if (ggml_backend_get_device(d.backend) != dev) {
            continue;
        }
        if (d.borrow.ig >= 0) {
            res.n_layers = (int32_t) pimpl->groups[d.borrow.ig].layers.size();
        }
        res.n_fill = d.n_fill;
    }
    return res;
}

llama_moe_cache_host_experts llama_moe_cache::host_experts() const {
    return pimpl->host_experts();
}

llama_moe_cache_host_experts llama_moe_cache::host_experts(const llama_model & model) {
    std::vector<ggml_tensor *> experts;
    for (const auto & layer : model.layers) {
        const auto cur = llama_moe_cache_layer_experts(layer, &model);
        experts.insert(experts.end(), cur.begin(), cur.end());
    }
    std::vector<ggml_backend_buffer_type_t> bufts;
    for (const auto & d : model.devices) {
        if (ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(d.dev)) {
            bufts.push_back(buft);
        }
    }
    return llama_moe_cache_count_host_experts(experts, bufts, {});
}

void llama_moe_cache::runtime_status(llama_chonk_runtime_status & out) const {
    pimpl->runtime_status(out);
    out.graph_limit = max_in_graph_tokens();
}

void llama_moe_cache::live_stats(llama_chonk_live_stats & out) const {
    pimpl->live_stats(out);
}

void llama_moe_cache::fast_counters(llama_chonk_moe_counters & out, bool sync) const {
    pimpl->fast_counters(out, sync);
}

bool llama_moe_cache::profile_snapshot(llama_chonk_moe_snapshot & out) const {
    return pimpl->profile_snapshot(out);
}

size_t llama_moe_cache::startup_seed(bool can_lease) {
    return pimpl->startup_seed(can_lease);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->hp.buf) {
        res[ggml_backend_buffer_get_type(pimpl->hp.buf.get())] += pimpl->hp.size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    for (size_t id = 0; id < pimpl->hobbit.host_bufs.size(); ++id) {
        if (pimpl->hobbit.host_bufs[id]) {
            res[ggml_backend_buffer_get_type(pimpl->hobbit.host_bufs[id].get())] += pimpl->hobbit.host_sizes[id];
        }
    }
    for (const auto & db : pimpl->hobbit.dev_bufs) {
        if (db) {
            res[ggml_backend_buffer_get_type(db.get())] += ggml_backend_buffer_get_size(db.get());
        }
    }
    return res;
}

size_t llama_get_memory_available() {
    return llama_moe_cache_mem_available();
}

uint32_t llama_model_moe_cache_borrow_n_tokens(const llama_model * model, ggml_backend_dev_t dev) {
    return llama_moe_cache::borrow_n_tokens(*model, dev);
}
