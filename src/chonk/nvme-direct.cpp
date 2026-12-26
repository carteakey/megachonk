#include "nvme-direct.h"

#include "../llama-impl.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#ifdef _WIN32
#if defined(__has_include) && __has_include(<ioringapi.h>)
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#if !defined(NTDDI_VERSION) || NTDDI_VERSION < 0x0A00000C
#undef NTDDI_VERSION
#define NTDDI_VERSION 0x0A00000C // NTDDI_WIN10_NI (Win11 22H2: IORING_VERSION_3)
#endif
#define CHONK_WIN32_HAS_IORING_HDR 1
#endif
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef CHONK_WIN32_HAS_IORING_HDR
#include <ioringapi.h>
#endif
#elif defined(__linux__) || defined(__APPLE__)
#include <unistd.h>
#ifdef CHONK_HAS_IO_URING
#include <liburing.h>
#include <sys/uio.h>
#endif
#endif

namespace chonk {

static int32_t env_clamped(const char * name, int32_t def, int32_t lo, int32_t hi) {
    const char * env = std::getenv(name);
    if (env == nullptr || *env == '\0') {
        return def;
    }
    char * end = nullptr;
    errno = 0;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0') {
        LLAMA_LOG_WARN("%s: %s=%s is not a number, using %d\n", __func__, name, env, def);
        return def;
    }
    const int32_t res = (int32_t) std::clamp<long>(v, lo, hi);
    if (res != v || errno == ERANGE) {
        LLAMA_LOG_WARN("%s: %s=%s is out of range, using %d\n", __func__, name, env, res);
    }
    return res;
}

int32_t NvmeConfig::n_slots() const {
    return std::clamp(std::max(4*n_threads, (iocp || ioring) ? 2*qd : 0), 16, 256/slot_mib);
}

NvmeConfig NvmeConfig::from_env() {
    NvmeConfig res;
    res.n_threads = env_clamped("CHONK_NVME_THREADS",  res.n_threads, 1, 32);
    res.slot_mib  = env_clamped("CHONK_NVME_SLOT_MIB", res.slot_mib,  1, 8);
    const char * env = std::getenv("CHONK_NVME_DIRECT_DECODE");
    res.direct_decode = env != nullptr && std::strcmp(env, "1") == 0;
#ifdef _WIN32
    res.iocp      = env_clamped("CHONK_NVME_IOCP", res.direct_decode, 0, 1) != 0;
#endif
#if defined(_WIN32) || defined(CHONK_HAS_IO_URING)
    res.ioring    = env_clamped("CHONK_NVME_IORING", 0, 0, 1) != 0;
#endif
    res.qd        = env_clamped("CHONK_NVME_QD", res.qd, 1, 64);
    return res;
}

void NvmePlan::add(size_t range, size_t file, size_t file_size, size_t align, size_t offs, size_t size, size_t slot_size, bool merge) {
    const size_t max_gap = 4096; // bytes read for nothing between two merged ranges
    if (merge && size > 0 && !reads.empty() && reads.back().file == file) {
        Read & r = reads.back();
        const Slice & last = slices.back();
        const size_t  end  = r.offs + last.skew + last.n;
        if (offs >= end && offs - end <= max_gap && offs + size - r.offs <= slot_size) {
            slices.push_back({ range, 0, offs - r.offs, size });
            r.size   = GGML_PAD(offs + size - r.offs, align);
            r.n_need = std::min(r.size, file_size - r.offs);
            r.n++;
            return;
        }
    }
    for (size_t done = 0; done < size; ) {
        const size_t skew   = (offs + done) & (align - 1);
        const size_t n      = std::min(size - done, slot_size - skew);
        const size_t n_read = GGML_PAD(skew + n, align);
        const size_t start  = offs + done - skew;
        reads.push_back({ file, start, n_read, std::min(n_read, file_size - start), align, slices.size(), 1 });
        slices.push_back({ range, done, skew, n });
        done += n;
    }
}

void * NvmeEvent::get() {
#ifdef _WIN32
    if (handle == nullptr) {
        handle = CreateEventW(nullptr, /*bManualReset =*/ TRUE, FALSE, nullptr);
    }
#endif
    return handle;
}

NvmeEvent::~NvmeEvent() {
#ifdef _WIN32
    if (handle != nullptr) {
        CloseHandle(handle);
    }
#endif
}

bool nvme_read(nvme_file fd, uint8_t * buf, size_t offs, size_t size, size_t n_need, size_t align, NvmeEvent & event) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
    size_t done = 0;
    while (done < n_need) {
#ifdef _WIN32
        const uint64_t at = offs + done;
        OVERLAPPED ov = {};
        ov.Offset     = (DWORD) at;
        ov.OffsetHigh = (DWORD) (at >> 32);
        ov.hEvent     = event.get(); // ReadFile resets it, and it has one read at a time
        if (ov.hEvent == nullptr) {
            return false;
        }
        ov.hEvent     = (HANDLE) ((uintptr_t) ov.hEvent | 1); // the low bit: if the file is on the port of an NvmeIocp, no packet goes there
        DWORD n = 0;
        const bool res = (ReadFile(fd, buf + done, (DWORD) (size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
            GetOverlappedResult(fd, &ov, &n, TRUE);
        if (!res || n == 0) {
            return false;
        }
#else
        GGML_UNUSED(event);
        const ssize_t n = pread(fd, buf + done, size - done, (off_t) (offs + done));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
#endif
        if (done + (size_t) n >= n_need) {
            break;
        }
        const size_t next = (done + (size_t) n) & ~(align - 1);
        if (next <= done) {
            return false;
        }
        done = next;
    }
    return true;
#else
    GGML_UNUSED(fd); GGML_UNUSED(buf); GGML_UNUSED(offs); GGML_UNUSED(size); GGML_UNUSED(n_need); GGML_UNUSED(align); GGML_UNUSED(event);
    return false;
#endif
}

NvmeIocp::~NvmeIocp() {
#ifdef _WIN32
    if (port != nullptr) {
        CloseHandle(port);
    }
#endif
}

#ifdef _WIN32

bool NvmeIocp::init(const std::vector<nvme_file> & fds) {
    port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
    if (port == nullptr) {
        return false;
    }
    for (nvme_file fd : fds) {
        if (CreateIoCompletionPort(fd, port, 0, 0) == nullptr) {
            CloseHandle(port);
            port = nullptr;
            return false;
        }
    }
    return true;
}

bool NvmeIocp::submit_read(nvme_file fd, uint8_t * buf, size_t offs, size_t size, _OVERLAPPED * ov) {
    *ov = {};
    ov->Offset     = (DWORD) offs;
    ov->OffsetHigh = (DWORD) ((uint64_t) offs >> 32);
    // a read that finishes at once also sends its packet to the port
    return ReadFile(fd, buf, (DWORD) size, nullptr, ov) || GetLastError() == ERROR_IO_PENDING;
}

bool NvmeIocp::wait_one(uint32_t & n_bytes, _OVERLAPPED *& ov, uint32_t timeout_ms) {
    DWORD     n   = 0;
    ULONG_PTR key = 0;
    ov = nullptr;
    const bool res = GetQueuedCompletionStatus(port, &n, &key, &ov, timeout_ms);
    n_bytes = n;
    return res;
}

bool NvmeIocp::run(const std::vector<NvmePlan::Read> & reads, const std::vector<nvme_file> & fds, size_t qd, size_t n_slots, size_t & next,
        const std::function<uint8_t * (size_t slot)> & acquire, const std::function<void(size_t i, size_t slot)> & done) {
    struct slot_read {
        OVERLAPPED ov;
        size_t     i;      // in reads
        size_t     n_done; // aligned
        uint8_t  * buf;
        bool       active; // the kernel writes to ov and buf
    };
    std::vector<slot_read> slots(n_slots, slot_read{});

    const auto submit = [&](slot_read & s) {
        const auto & r = reads[s.i];
        s.active = submit_read(fds[r.file], s.buf + s.n_done, r.offs + s.n_done, r.size - s.n_done, &s.ov);
        return s.active;
    };

    bool   ok       = true;
    size_t n_start  = 0;
    size_t n_active = 0;
    for (;;) {
        while (ok && n_start < reads.size() && n_active < std::min(qd, n_slots)) {
            while (slots[next].active) {
                next = (next + 1) % n_slots;
            }
            slot_read & s = slots[next];
            s.i      = n_start++;
            s.n_done = 0;
            s.buf    = acquire(next);
            next     = (next + 1) % n_slots;
            if (submit(s)) {
                n_active++;
            } else {
                ok = false;
                done(s.i, no_slot);
            }
        }
        if (n_active == 0) {
            break;
        }

        uint32_t     n  = 0;
        OVERLAPPED * ov = nullptr;
        const bool res = wait_one(n, ov);
        if (ov == nullptr) {
            // the port itself failed. The slots cannot be given back before the kernel is done with them.
            ok = false;
            for (slot_read & s : slots) {
                if (s.active) {
                    while (!HasOverlappedIoCompleted(&s.ov)) {
                        Sleep(1);
                    }
                    s.active = false;
                    done(s.i, no_slot);
                }
            }
            break;
        }

        slot_read  & s = *CONTAINING_RECORD(ov, slot_read, ov);
        const auto & r = reads[s.i];
        s.active = false;
        bool read_ok = res && n > 0;
        if (read_ok && s.n_done + n < r.n_need) {
            // a short read continues at an aligned offset
            const size_t at = (s.n_done + n) & ~(r.align - 1);
            read_ok  = at > s.n_done;
            s.n_done = at;
            if (read_ok && submit(s)) {
                continue;
            }
            read_ok = false;
        }
        n_active--;
        ok = ok && read_ok;
        done(s.i, read_ok ? size_t(&s - slots.data()) : no_slot);
    }
    for (; n_start < reads.size(); ++n_start) {
        done(n_start, no_slot);
    }
    return ok;
}

#else

bool NvmeIocp::init(const std::vector<nvme_file> &) {
    return false;
}

bool NvmeIocp::submit_read(nvme_file, uint8_t *, size_t, size_t, _OVERLAPPED *) {
    return false;
}

bool NvmeIocp::wait_one(uint32_t &, _OVERLAPPED *&, uint32_t) {
    return false;
}

bool NvmeIocp::run(const std::vector<NvmePlan::Read> &, const std::vector<nvme_file> &, size_t, size_t, size_t &,
        const std::function<uint8_t * (size_t slot)> &, const std::function<void(size_t i, size_t slot)> &) {
    return false;
}

#endif

#if defined(_WIN32) && defined(CHONK_WIN32_HAS_IORING_HDR) && defined(NTDDI_WIN10_NI) && (NTDDI_VERSION >= NTDDI_WIN10_NI)

struct IoRingApi {
    using fn_QueryCaps     = HRESULT (WINAPI *)(IORING_CAPABILITIES *);
    using fn_Create        = HRESULT (WINAPI *)(IORING_VERSION, IORING_CREATE_FLAGS, UINT32, UINT32, HIORING *);
    using fn_Close         = HRESULT (WINAPI *)(HIORING);
    using fn_RegFiles      = HRESULT (WINAPI *)(HIORING, UINT32, HANDLE const *, UINT_PTR);
    using fn_RegBuffers    = HRESULT (WINAPI *)(HIORING, UINT32, IORING_BUFFER_INFO const *, UINT_PTR);
    using fn_BuildReadFile = HRESULT (WINAPI *)(HIORING, IORING_HANDLE_REF, IORING_BUFFER_REF,
                                                UINT32, UINT64, UINT_PTR, IORING_SQE_FLAGS);
    using fn_Submit        = HRESULT (WINAPI *)(HIORING, UINT32, UINT32, UINT32 *);
    using fn_PopCqe        = HRESULT (WINAPI *)(HIORING, IORING_CQE *);

    fn_QueryCaps     QueryIoRingCapabilities        = nullptr;
    fn_Create        CreateIoRing                   = nullptr;
    fn_Close         CloseIoRing                    = nullptr;
    fn_RegFiles      BuildIoRingRegisterFileHandles = nullptr;
    fn_RegBuffers    BuildIoRingRegisterBuffers     = nullptr;
    fn_BuildReadFile BuildIoRingReadFile            = nullptr;
    fn_Submit        SubmitIoRing                   = nullptr;
    fn_PopCqe        PopIoRingCompletion            = nullptr;
    bool             loaded                         = false;

    static const IoRingApi & get() {
        static const IoRingApi api = []() {
            IoRingApi a;
            HMODULE kb = GetModuleHandleW(L"kernelbase.dll");
            if (!kb) {
                return a;
            }
            auto load = [&](auto & fn, const char * name) -> bool {
                fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(GetProcAddress(kb, name));
                return fn != nullptr;
            };
            a.loaded =
                load(a.QueryIoRingCapabilities,        "QueryIoRingCapabilities")        &&
                load(a.CreateIoRing,                   "CreateIoRing")                   &&
                load(a.CloseIoRing,                    "CloseIoRing")                    &&
                load(a.BuildIoRingRegisterFileHandles, "BuildIoRingRegisterFileHandles") &&
                load(a.BuildIoRingRegisterBuffers,     "BuildIoRingRegisterBuffers")     &&
                load(a.BuildIoRingReadFile,            "BuildIoRingReadFile")            &&
                load(a.SubmitIoRing,                   "SubmitIoRing")                   &&
                load(a.PopIoRingCompletion,            "PopIoRingCompletion");
            return a;
        }();
        return api;
    }
};

static uint32_t next_pow2_u32(uint32_t v) {
    uint32_t p = 1;
    while (p < v && p < (1u << 30)) {
        p <<= 1;
    }
    return p;
}

NvmeIoRingCaps NvmeIoRing::probe() {
    NvmeIoRingCaps out;
    const auto & api = IoRingApi::get();
    if (!api.loaded) {
        return out;
    }
    IORING_CAPABILITIES caps = {};
    if (FAILED(api.QueryIoRingCapabilities(&caps))) {
        return out;
    }
    out.max_version   = (uint32_t) caps.MaxVersion;
    out.feature_flags = (uint32_t) caps.FeatureFlags;
    out.max_sq        = caps.MaxSubmissionQueueSize;
    out.max_cq        = caps.MaxCompletionQueueSize;
    out.emulated      = (caps.FeatureFlags & IORING_FEATURE_UM_EMULATION) != 0;
    out.available     = caps.MaxVersion >= IORING_VERSION_3 && !out.emulated;
    return out;
}

NvmeIoRing::~NvmeIoRing() {
    if (ring != nullptr) {
        const auto & api = IoRingApi::get();
        if (api.loaded) {
            api.CloseIoRing(reinterpret_cast<HIORING>(ring));
        }
        ring = nullptr;
    }
}

bool NvmeIoRing::init(const std::vector<nvme_file> & fds,
                      const std::vector<NvmeBufSlice> & bufs,
                      uint32_t qd,
                      const char ** fail_reason) {
    auto set_reason = [&](const char * why) {
        if (fail_reason != nullptr) {
            *fail_reason = why;
        }
    };
    const auto & api = IoRingApi::get();
    if (!api.loaded) {
        set_reason("api_unavailable");
        return false;
    }
    if (fds.empty() || bufs.empty() || qd == 0 || fds.size() > UINT32_MAX || bufs.size() > UINT32_MAX) {
        set_reason("invalid_args");
        return false;
    }
    IORING_CAPABILITIES caps = {};
    if (FAILED(api.QueryIoRingCapabilities(&caps))) {
        set_reason("caps_query_failed");
        return false;
    }
    if (caps.MaxVersion < IORING_VERSION_3) {
        set_reason("version_lt_v3");
        return false;
    }
    if ((caps.FeatureFlags & IORING_FEATURE_UM_EMULATION) != 0) {
        set_reason("um_emulation");
        return false;
    }
    const uint32_t sq = std::min(next_pow2_u32(std::max<uint32_t>(qd * 2, 64u)), caps.MaxSubmissionQueueSize);
    const uint32_t cq = std::min(next_pow2_u32(std::max<uint32_t>(qd * 2, 128u)), caps.MaxCompletionQueueSize);
    if (sq < 4 || cq < 4) {
        set_reason("queue_too_small");
        return false;
    }
    std::vector<HANDLE> handles;
    handles.reserve(fds.size());
    for (nvme_file fd : fds) {
        handles.push_back(reinterpret_cast<HANDLE>(fd));
    }
    std::vector<IORING_BUFFER_INFO> infos;
    infos.reserve(bufs.size());
    for (const auto & b : bufs) {
        if (b.addr == nullptr || b.size == 0) {
            set_reason("invalid_buf");
            return false;
        }
        infos.push_back({ b.addr, b.size });
    }

    IORING_CREATE_FLAGS flags = {};
    flags.Required = IORING_CREATE_REQUIRED_FLAGS_NONE;
    flags.Advisory = IORING_CREATE_SKIP_BUILDER_PARAM_CHECKS;

    HIORING h = nullptr;
    if (FAILED(api.CreateIoRing(IORING_VERSION_3, flags, sq, cq, &h)) || h == nullptr) {
        set_reason("create_failed");
        return false;
    }

    UINT32 submitted = 0;
    bool reg_ok =
        SUCCEEDED(api.BuildIoRingRegisterFileHandles(h, (UINT32) handles.size(), handles.data(), 1)) &&
        SUCCEEDED(api.BuildIoRingRegisterBuffers(h, (UINT32) infos.size(), infos.data(), 2)) &&
        SUCCEEDED(api.SubmitIoRing(h, 2, INFINITE, &submitted)) &&
        submitted == 2;
    if (reg_ok) {
        for (int k = 0; k < 2; ++k) {
            IORING_CQE cqe = {};
            if (api.PopIoRingCompletion(h, &cqe) != S_OK || FAILED(cqe.ResultCode)) {
                reg_ok = false;
            }
        }
    }
    if (!reg_ok) {
        api.CloseIoRing(h);
        set_reason("register_failed");
        return false;
    }

    ring   = reinterpret_cast<void *>(h);
    sq_cap = sq;
    n_fds  = (uint32_t) handles.size();
    n_bufs = (uint32_t) infos.size();
    return true;
}

bool NvmeIoRing::run(const std::vector<NvmePlan::Read> & reads, size_t buf_base,
                     size_t qd, size_t n_slots, size_t & next,
                     const std::function<uint8_t * (size_t slot)> & acquire,
                     const std::function<void(size_t i, size_t slot)> & done) {
    if (reads.empty()) {
        return true;
    }
    if (ring == nullptr || n_slots == 0 || qd == 0 || buf_base > n_bufs || n_slots > n_bufs - buf_base) {
        for (size_t i = 0; i < reads.size(); ++i) {
            done(i, no_slot);
        }
        return false;
    }
    const auto & api = IoRingApi::get();
    HIORING h = reinterpret_cast<HIORING>(ring);

    struct slot_read {
        size_t i      = 0;
        size_t n_done = 0;
        bool   active = false;
    };
    std::vector<slot_read> slots(n_slots);
    next %= n_slots;

    const size_t max_in_flight = std::min(std::min(qd, n_slots), (size_t) sq_cap);
    uint32_t pending_sqes = 0;

    auto enqueue = [this, &api, h, buf_base, &reads, &slots, &pending_sqes](size_t slot_idx) -> bool {
        slot_read & s = slots[slot_idx];
        const auto & r = reads[s.i];
        if (r.file >= n_fds || r.size < s.n_done || r.size - s.n_done > UINT32_MAX || s.n_done > UINT32_MAX) {
            return false;
        }
        const IORING_HANDLE_REF file_ref = IoRingHandleRefFromIndex((UINT32) r.file);
        const IORING_BUFFER_REF buf_ref  = IoRingBufferRefFromIndexAndOffset((UINT32) (buf_base + slot_idx), (UINT32) s.n_done);
        const HRESULT hr = api.BuildIoRingReadFile(
            h,
            file_ref,
            buf_ref,
            (UINT32) (r.size - s.n_done),
            (UINT64) (r.offs + s.n_done),
            (UINT_PTR) slot_idx,
            IOSQE_FLAGS_NONE);
        if (FAILED(hr)) {
            return false;
        }
        s.active = true;
        pending_sqes++;
        return true;
    };

    bool   ok               = true;
    size_t n_start          = 0;
    size_t n_active         = 0;
    size_t kernel_in_flight = 0;
    for (;;) {
        while (ok && n_start < reads.size() && n_active < max_in_flight && pending_sqes < sq_cap) {
            while (slots[next].active) {
                next = (next + 1) % n_slots;
            }
            const size_t slot_idx = next;
            next = (next + 1) % n_slots;
            slots[slot_idx].i      = n_start++;
            slots[slot_idx].n_done = 0;
            (void) acquire(slot_idx); // waits GPU upload event; address is pre-registered
            if (enqueue(slot_idx)) {
                n_active++;
            } else {
                ok = false;
                done(slots[slot_idx].i, no_slot);
            }
        }
        if (n_active == 0) {
            break;
        }

        UINT32 submitted = 0;
        const HRESULT sub_hr = api.SubmitIoRing(h, 1, INFINITE, &submitted);
        if (FAILED(sub_hr)) {
            ok = false;
            const size_t newly_submitted = std::min<size_t>((size_t) submitted, (size_t) pending_sqes);
            kernel_in_flight += newly_submitted;
            pending_sqes = 0;

            auto drain_ready_cqes = [&]() -> size_t {
                size_t popped = 0;
                IORING_CQE cqe = {};
                while (api.PopIoRingCompletion(h, &cqe) == S_OK) {
                    popped++;
                    if (kernel_in_flight > 0) {
                        kernel_in_flight--;
                    }
                    const size_t slot_idx = (size_t) cqe.UserData;
                    if (slot_idx < n_slots && slots[slot_idx].active) {
                        slots[slot_idx].active = false;
                        if (n_active > 0) {
                            n_active--;
                        }
                        done(slots[slot_idx].i, no_slot);
                    }
                }
                return popped;
            };

            drain_ready_cqes();
            // Wait/drain all previously submitted in-flight CQEs before returning so kernel DMA
            // can never write into a recycled staging slab after run() returns.
            while (kernel_in_flight > 0) {
                UINT32 drain_sub = 0;
                const HRESULT drain_hr = api.SubmitIoRing(h, (UINT32) kernel_in_flight, 30000u, &drain_sub);
                kernel_in_flight += (size_t) drain_sub;
                const size_t popped = drain_ready_cqes();
                if (FAILED(drain_hr) && popped == 0) {
                    UINT32 one_sub = 0;
                    const HRESULT one_hr = api.SubmitIoRing(h, 1u, 5000u, &one_sub);
                    kernel_in_flight += (size_t) one_sub;
                    if (drain_ready_cqes() == 0 && FAILED(one_hr)) {
                        LLAMA_LOG_WARN("%s: NvmeIoRing error-path drain aborted with %zu in-flight ops (hr=0x%08lx)\n",
                            __func__, kernel_in_flight, (unsigned long) one_hr);
                        break;
                    }
                }
            }
            for (size_t si = 0; si < n_slots; ++si) {
                if (slots[si].active) {
                    slots[si].active = false;
                    done(slots[si].i, no_slot);
                }
            }
            break;
        }
        kernel_in_flight += (size_t) pending_sqes;
        pending_sqes = 0;

        IORING_CQE cqe = {};
        while (api.PopIoRingCompletion(h, &cqe) == S_OK) {
            if (kernel_in_flight > 0) {
                kernel_in_flight--;
            }
            const size_t slot_idx = (size_t) cqe.UserData;
            GGML_ASSERT(slot_idx < n_slots && slots[slot_idx].active);
            slot_read & s  = slots[slot_idx];
            const auto & r = reads[s.i];
            s.active = false;
            const size_t n = (size_t) cqe.Information;
            const bool eof_ok = (cqe.ResultCode == HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)) && (s.n_done + n >= r.n_need);
            bool read_ok = (SUCCEEDED(cqe.ResultCode) || eof_ok) && n > 0;
            if (read_ok && s.n_done + n < r.n_need) {
                const size_t at = (s.n_done + n) & ~(r.align - 1);
                read_ok  = at > s.n_done && pending_sqes < sq_cap;
                s.n_done = at;
                if (read_ok && enqueue(slot_idx)) {
                    continue; // stays counted in n_active, submitted on next loop iteration
                }
                read_ok = false;
            }
            n_active--;
            ok = ok && read_ok;
            done(s.i, read_ok ? slot_idx : no_slot);
        }
    }
    for (; n_start < reads.size(); ++n_start) {
        done(n_start, no_slot);
    }
    return ok;
}

#else

NvmeIoRingCaps NvmeIoRing::probe() {
    return {};
}

NvmeIoRing::~NvmeIoRing() = default;

bool NvmeIoRing::init(const std::vector<nvme_file> &, const std::vector<NvmeBufSlice> &, uint32_t, const char ** fail_reason) {
    if (fail_reason != nullptr) {
        *fail_reason = "unsupported_platform";
    }
    return false;
}

bool NvmeIoRing::run(const std::vector<NvmePlan::Read> & reads, size_t, size_t, size_t, size_t &,
                     const std::function<uint8_t * (size_t)> &,
                     const std::function<void(size_t, size_t)> & done) {
    for (size_t i = 0; i < reads.size(); ++i) {
        done(i, no_slot);
    }
    return false;
}

#endif

} // namespace chonk
