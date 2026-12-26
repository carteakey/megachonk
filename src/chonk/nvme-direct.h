#pragma once

// Direct I/O reads of experts from the model files, without the page cache: settings, merging of close ranges, one read.
// The ring of pinned slots and the uploads are in moe_cache_reader.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <tuple>
#include <vector>

struct _OVERLAPPED; // of windows.h

namespace chonk {

struct NvmeConfig {
    int32_t n_threads     = 8;     // CHONK_NVME_THREADS, 1 to 32
    int32_t slot_mib      = 4;     // CHONK_NVME_SLOT_MIB, 1 to 8: the largest read. 4 has room for two experts of GLM-5.4 (1.7 to 1.9 MiB)
    bool    direct_decode = false; // CHONK_NVME_DIRECT_DECODE=1: small batches skip the page cache also with LLAMA_MOE_CACHE_WILLNEED=1
    bool    iocp          = false; // CHONK_NVME_IOCP=0/1, Windows only, default: direct_decode. The calling thread reads through a completion port, there are no reading threads
    bool    ioring        = false; // CHONK_NVME_IORING=1 (default 0): Win11 IoRing v3 / Linux io_uring
    int32_t qd            = 32;    // CHONK_NVME_QD, 1 to 64: reads in flight with iocp/ioring

    size_t  slot_size() const { return size_t(slot_mib)*1024*1024; }
    int32_t n_slots()   const; // per device, so that the reads run ahead of the uploads: with iocp two for each read in flight. At most 256 MiB

    static NvmeConfig from_env(); // values out of range are clamped, text that is not a number is ignored
};

// The reads for a list of ranges in files. A read fills one slot and is uploaded in one or more slices.
struct NvmePlan {
    // Ranges come in the order of the router. Sorted, the neighbours in a file follow each other, so that add() can merge them.
    struct Range {
        size_t file;
        size_t offs;
        size_t index; // given to add()

        bool operator<(const Range & o) const { return std::tie(file, offs, index) < std::tie(o.file, o.offs, o.index); }
    };
    struct Slice {
        size_t range; // index given to add()
        size_t done;  // offset in the range
        size_t skew;  // offset in the slot
        size_t n;
    };
    struct Read {
        size_t file;
        size_t offs;   // aligned
        size_t size;   // aligned
        size_t n_need; // bytes that must be read, less than size at the end of the file
        size_t align;
        size_t first;  // slices[first, first + n)
        size_t n;
    };

    std::vector<Read>  reads;
    std::vector<Slice> slices;

    void clear() {
        reads.clear();
        slices.clear();
    }

    // merge: a range that starts at most 4 KiB after the end of the last one joins its read if the slot has room for all of it
    void add(size_t range, size_t file, size_t file_size, size_t align, size_t offs, size_t size, size_t slot_size, bool merge);
};

#ifdef _WIN32
using nvme_file = void *; // HANDLE, opened with FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED
#else
using nvme_file = int;
#endif

// Each reading thread has its own: on Windows the event of its overlapped reads, made by the first read. Else empty.
struct NvmeEvent {
    NvmeEvent() = default;
    ~NvmeEvent();
    NvmeEvent(const NvmeEvent &) = delete;
    NvmeEvent & operator=(const NvmeEvent &) = delete;

    void * get(); // nullptr if it cannot be made

    void * handle = nullptr;
};

// Reads at least n_need bytes at offs to buf. offs, size and buf are aligned, a short read continues at an aligned offset.
bool nvme_read(nvme_file fd, uint8_t * buf, size_t offs, size_t size, size_t n_need, size_t align, NvmeEvent & event);

// Windows: many reads in flight from one thread, which gets them in the order they finish. On other systems init() fails.
class NvmeIocp {
public:
    NvmeIocp() = default;
    ~NvmeIocp();
    NvmeIocp(const NvmeIocp &) = delete;
    NvmeIocp & operator=(const NvmeIocp &) = delete;

    bool init(const std::vector<nvme_file> & fds); // once. If it fails, nvme_read() still works on the files
    bool active() const { return port != nullptr; }

    // ov must stay valid until wait_one() returns it. false: the read did not start, and wait_one() will not return it
    bool submit_read(nvme_file fd, uint8_t * buf, size_t offs, size_t size, _OVERLAPPED * ov);

    // The next finished read. false: it failed, or ov is nullptr and there is none after timeout_ms
    bool wait_one(uint32_t & n_bytes, _OVERLAPPED *& ov, uint32_t timeout_ms = UINT32_MAX);

    static constexpr size_t no_slot = SIZE_MAX;

    // Does the reads of a plan (Read::file is an index in fds) with up to qd in flight. The slots are used in turn from next on, which is
    // advanced. A slot that waits for a slow read is left out.
    //   acquire(slot): its memory, once it can be overwritten
    //   done(i, slot): reads[i] is in the slot. no_slot: it failed, or did not start because another one failed
    // done is called once for each read. No read is in flight after the return. false if a read failed.
    bool run(const std::vector<NvmePlan::Read> & reads, const std::vector<nvme_file> & fds, size_t qd, size_t n_slots, size_t & next,
            const std::function<uint8_t * (size_t slot)> & acquire, const std::function<void(size_t i, size_t slot)> & done);

private:
    void * port = nullptr;
};

struct NvmeBufSlice {
    void *   addr;
    uint32_t size;
};

struct NvmeIoRingCaps {
    bool     available     = false;
    bool     emulated      = false;
    uint32_t max_version   = 0;
    uint32_t feature_flags = 0;
    uint32_t max_sq        = 0;
    uint32_t max_cq        = 0;
};

// Win11 IoRing v3 (dynamic kernelbase.dll load) or Linux io_uring (CHONK_HAS_IO_URING).
// Pre-registers shard handles + pinned staging slabs, then submits batches in 1 syscall.
class NvmeIoRing {
public:
    NvmeIoRing() = default;
    ~NvmeIoRing();
    NvmeIoRing(const NvmeIoRing &) = delete;
    NvmeIoRing & operator=(const NvmeIoRing &) = delete;

    static NvmeIoRingCaps probe();

    bool init(const std::vector<nvme_file> & fds,
              const std::vector<NvmeBufSlice> & bufs,
              uint32_t qd,
              const char ** fail_reason = nullptr);
    bool active() const { return ring != nullptr; }

    static constexpr size_t no_slot = SIZE_MAX;

    // buf_base: index in bufs[] corresponding to slot 0 of the active device stage.
    bool run(const std::vector<NvmePlan::Read> & reads, size_t buf_base,
             size_t qd, size_t n_slots, size_t & next,
             const std::function<uint8_t * (size_t slot)> & acquire,
             const std::function<void(size_t i, size_t slot)> & done);

private:
    void *   ring   = nullptr; // HIORING on Win32, struct io_uring * on Linux
    uint32_t sq_cap = 0;
    uint32_t n_fds  = 0;
    uint32_t n_bufs = 0;
};

} // namespace chonk
