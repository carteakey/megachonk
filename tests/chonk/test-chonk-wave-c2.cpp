// Self-contained C++17 CPU unit tests for Wave C2:
//   (a) Win11 IoRing v3 capability probe + real temp-file aligned direct-I/O read parity against standard read.
//   (b) CHONK_SCAN_BATCH_LRU host moe_cache_lru invariants: scan batches (n_tokens >= 32) preserve hot decode
//       experts and NEVER bury leading empty slots in class 0 across all eviction policies (0..3).

#include "chonk/moe-cache-lru.h"
#include "chonk/nvme-direct.h"

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#ifdef CHONK_TEST_STANDALONE
#include "llama-impl.h"

void llama_log_internal(ggml_log_level level, const char * format, ...) {
    GGML_UNUSED(level);
    va_list args;
    va_start(args, format);
    std::vfprintf(stderr, format, args);
    va_end(args);
}
#endif

using namespace chonk;

static int n_checks = 0;
static int n_failed = 0;

#define CHECK(x) do { \
    ++n_checks; \
    if (!(x)) { \
        ++n_failed; \
        std::fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #x); \
    } \
} while (0)

namespace {

void set_env_var(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && *value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct ScopedEnv {
    std::string name;
    std::string old_val;
    bool        had_old = false;

    ScopedEnv(const char * key, const char * val) : name(key) {
        const char * prev = std::getenv(key);
        if (prev != nullptr) {
            had_old = true;
            old_val = prev;
        }
        set_env_var(key, val);
    }
    ~ScopedEnv() {
        set_env_var(name.c_str(), had_old ? old_val.c_str() : "");
    }
};

void test_nvme_config_defaults() {
    ScopedEnv e_ring("CHONK_NVME_IORING", "");
    ScopedEnv e_iocp("CHONK_NVME_IOCP", "0");
    ScopedEnv e_dec("CHONK_NVME_DIRECT_DECODE", "0");
    ScopedEnv e_qd("CHONK_NVME_QD", "24");
    ScopedEnv e_thr("CHONK_NVME_THREADS", "4");

    NvmeConfig def = NvmeConfig::from_env();
    CHECK(!def.ioring);
    CHECK(!def.iocp);
    CHECK(def.qd == 24);
    CHECK(def.n_slots() == 16); // max(4*4, 0) = 16

    ScopedEnv e_ring_on("CHONK_NVME_IORING", "1");
    NvmeConfig on = NvmeConfig::from_env();
#if defined(_WIN32) || defined(CHONK_HAS_IO_URING)
    CHECK(on.ioring);
    CHECK(on.n_slots() == 48); // 2 * qd = 48 <= 256/4 = 64
#else
    CHECK(!on.ioring);
#endif
}

void test_ioring_probe_and_direct_io_parity() {
    const NvmeIoRingCaps caps = NvmeIoRing::probe();
    std::printf("[test-wave-c2] ioring_probe: available=%d emulated=%d max_version=%u feature_flags=0x%x max_sq=%u max_cq=%u\n",
        caps.available ? 1 : 0, caps.emulated ? 1 : 0,
        caps.max_version, caps.feature_flags, caps.max_sq, caps.max_cq);

    // Invalid args must fail cleanly with a diagnostic reason.
    {
        NvmeIoRing empty_ring;
        const char * reason = nullptr;
        CHECK(!empty_ring.init({}, {}, 8, &reason));
        CHECK(!empty_ring.active());
        CHECK(reason != nullptr && std::strlen(reason) > 0);
    }

#ifdef _WIN32
    if (!caps.available) {
        std::printf("[test-wave-c2] ioring_v3 unavailable on this OS, skipping live direct-I/O read check\n");
        return;
    }

    CHECK(caps.max_version >= 300u);
    CHECK(!caps.emulated);
    CHECK(caps.max_sq >= 64u);
    CHECK(caps.max_cq >= 128u);

    // Build a deterministic ~2 MiB + 321 B temp file (partial final sector tests EOF handling).
    char tmp_dir[MAX_PATH] = {};
    const DWORD dir_len = GetTempPathA(MAX_PATH, tmp_dir);
    CHECK(dir_len > 0 && dir_len < MAX_PATH);
    const std::string path = std::string(tmp_dir) + "chonk_wave_c2_ioring_" + std::to_string(GetCurrentProcessId()) + ".bin";

    constexpr size_t kAlign    = 4096;
    constexpr size_t kSlotSize = 256 * 1024;
    const size_t file_size = (2u << 20) + 321u;

    std::mt19937 rng(20261224u);
    std::vector<uint8_t> expected(file_size);
    for (uint8_t & b : expected) {
        b = (uint8_t) (rng() & 0xffu);
    }

    {
        FILE * fp = std::fopen(path.c_str(), "wb");
        CHECK(fp != nullptr);
        if (fp != nullptr) {
            const size_t nw = std::fwrite(expected.data(), 1, expected.size(), fp);
            CHECK(nw == expected.size());
            std::fclose(fp);
        }
    }

    // Standard buffered readback sanity check.
    std::vector<uint8_t> std_read(file_size, 0);
    {
        FILE * fp = std::fopen(path.c_str(), "rb");
        CHECK(fp != nullptr);
        if (fp != nullptr) {
            const size_t nr = std::fread(std_read.data(), 1, std_read.size(), fp);
            CHECK(nr == expected.size());
            std::fclose(fp);
        }
    }
    CHECK(std_read == expected);

    // Open with direct I/O + overlapped (identical flags to moe_cache_reader).
    HANDLE hfile = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
        nullptr);
    CHECK(hfile != INVALID_HANDLE_VALUE);

    if (hfile != INVALID_HANDLE_VALUE) {
        // Diverse ranges: aligned, misaligned, coalesced neighbors (<= 4 KiB gap), multi-slot, and EOF tail.
        std::vector<std::pair<size_t, size_t>> ranges;
        for (int i = 0; i < 24; ++i) {
            const size_t sz   = 1 + (rng() % 180000);
            const size_t offs = rng() % (file_size - sz);
            const size_t o    = (i % 4 == 0) ? (offs & ~(kAlign - 1)) : offs;
            const size_t s    = std::min((i % 4 == 0) ? GGML_PAD(sz, kAlign) : sz, file_size - o);
            ranges.push_back({ o, s });
        }
        // Coalesced neighbors with small gap.
        for (size_t i = 0; i < 6; ++i) {
            ranges.push_back({ (512u << 10) + 123u + i * 22000u, 20000u });
        }
        // Multi-slot range (> 2 slots).
        ranges.push_back({ 65537u, 2 * kSlotSize + 1337u });
        // Partial final sector at EOF.
        ranges.push_back({ file_size - 5000u, 5000u });

        std::vector<size_t> order(ranges.size());
        for (size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ranges[a] < ranges[b]; });

        NvmePlan plan;
        for (size_t idx : order) {
            plan.add(idx, 0, file_size, kAlign, ranges[idx].first, ranges[idx].second, kSlotSize, /*merge=*/true);
        }
        CHECK(plan.reads.size() >= 10);
        CHECK(plan.reads.size() < plan.slices.size()); // confirms coalescing happened

        // Allocate 8 aligned staging slots (simulating 2 devices x 4 slots or 1 device x 8 slots).
        constexpr size_t kTotalSlots = 8;
        uint8_t * slab = static_cast<uint8_t *>(::operator new(kTotalSlots * kSlotSize, std::align_val_t(kAlign)));
        std::vector<NvmeBufSlice> bufs;
        bufs.reserve(kTotalSlots);
        for (size_t s = 0; s < kTotalSlots; ++s) {
            bufs.push_back({ slab + s * kSlotSize, (uint32_t) kSlotSize });
        }

        NvmeIoRing ioring;
        const char * fail_reason = nullptr;
        CHECK(ioring.init({ hfile }, bufs, /*qd=*/16, &fail_reason));
        CHECK(ioring.active());
        CHECK(fail_reason == nullptr);

        // Test parity across multiple (buf_base, qd, n_slots) combinations.
        const std::vector<std::tuple<size_t, size_t, size_t>> configs = {
            { 0, 16, 8 },
            { 0,  4, 8 },
            { 0,  1, 4 },
            { 4,  8, 4 }, // non-zero buf_base for multi-device staging
        };
        for (const auto & [buf_base, qd, n_slots] : configs) {
            std::vector<std::vector<uint8_t>> got(ranges.size());
            for (size_t i = 0; i < ranges.size(); ++i) {
                got[i].assign(ranges[i].second, 0);
            }
            std::vector<int> seen(plan.reads.size(), 0);
            size_t next = 0;
            const bool ok = ioring.run(
                plan.reads, buf_base, qd, n_slots, next,
                [&](size_t slot) -> uint8_t * {
                    return slab + (buf_base + slot) * kSlotSize;
                },
                [&](size_t ri, size_t slot) {
                    seen[ri]++;
                    if (slot == NvmeIoRing::no_slot) {
                        return;
                    }
                    const auto & r = plan.reads[ri];
                    const uint8_t * src = slab + (buf_base + slot) * kSlotSize;
                    for (size_t k = r.first; k < r.first + r.n; ++k) {
                        const auto & sl = plan.slices[k];
                        std::memcpy(got[sl.range].data() + sl.done, src + sl.skew, sl.n);
                    }
                });
            CHECK(ok);
            CHECK(next < n_slots);
            for (int c : seen) {
                CHECK(c == 1);
            }
            for (size_t i = 0; i < ranges.size(); ++i) {
                CHECK(std::memcmp(got[i].data(), std_read.data() + ranges[i].first, ranges[i].second) == 0);
            }
        }

        // Error-drain test: corrupt one read past EOF in the middle; every read must still invoke done() exactly once.
        {
            NvmePlan bad = plan;
            const size_t bad_idx = bad.reads.size() / 2;
            bad.reads[bad_idx].offs = GGML_PAD(file_size, kAlign);
            std::vector<int> seen(bad.reads.size(), 0);
            size_t n_failed_reads = 0;
            size_t next = 0;
            const bool ok = ioring.run(
                bad.reads, 0, 8, 8, next,
                [&](size_t slot) -> uint8_t * { return slab + slot * kSlotSize; },
                [&](size_t ri, size_t slot) {
                    seen[ri]++;
                    if (slot == NvmeIoRing::no_slot) {
                        n_failed_reads++;
                    }
                });
            CHECK(!ok);
            CHECK(n_failed_reads >= 1);
            for (int c : seen) {
                CHECK(c == 1);
            }
        }

        ::operator delete(slab, std::align_val_t(kAlign));
        CloseHandle(hfile);
    }

    DeleteFileA(path.c_str());
#endif
}

// Verify that in class 0, EVERY empty slot precedes EVERY filled slot (critical invariant for warm/victim).
void check_empty_slots_first(const moe_cache_lru & lru) {
    bool seen_filled = false;
    int32_t empty_in_list0 = 0;
    int32_t visited = 0;
    for (int32_t s = lru.head[0]; s >= 0; s = lru.next[s]) {
        ++visited;
        CHECK(visited <= lru.n_slots);
        if (lru.key_of[s] < 0) {
            CHECK(!seen_filled);
            ++empty_in_list0;
        } else {
            seen_filled = true;
        }
    }
    const int32_t expected_empty = lru.n_slots - lru.n_filled;
    CHECK(empty_in_list0 == expected_empty);
    if (expected_empty > 0) {
        CHECK(lru.head[0] >= 0 && lru.key_of[lru.head[0]] < 0);
    }
}

void test_scan_batch_lru_invariants() {
    auto no_cpu = [](size_t) -> size_t { return 0; };

    for (int32_t policy = 0; policy <= 3; ++policy) {
        constexpr int32_t kLayers  = 2;
        constexpr int32_t kExperts = 64;
        constexpr int32_t kSlots   = 12;

        moe_cache_lru lru;
        lru.init(kLayers, kExperts, kSlots, policy, policy == 1 ? 4 : 0);
        lru.scan_batch_lru = true;

        std::vector<int32_t> map0(kExperts, lru.empty);
        std::vector<int32_t> map1(kExperts, lru.empty);
        lru.slot_map[0] = map0.data();
        lru.slot_map[1] = map1.data();

        std::vector<moe_cache_lru::fill> fills;
        std::vector<moe_cache_lru::fill> cpu;
        size_t n_hit = 0;

        // 1. Empty-slots-first invariant on partially filled cache during a scan batch (n_tokens = 32).
        std::vector<int32_t> scan_partial;
        for (int t = 0; t < 32; ++t) {
            scan_partial.push_back(40 + (t % 4)); // 4 distinct experts across 32 tokens
        }
        CHECK(lru.plan(0, scan_partial.data(), scan_partial.size(), 32, 1, 0, no_cpu, fills, cpu, n_hit));
        CHECK(fills.size() == 4);
        CHECK(lru.n_filled == 4);
        check_empty_slots_first(lru);
        // warm() and warm_pin() must still find an empty slot at head[0]!
        CHECK(lru.warm(1, 0) >= 0);
        check_empty_slots_first(lru);
        CHECK(lru.warm_pin(1, 1, 8.0f) >= 0);
        check_empty_slots_first(lru);

        // Reset clean for hot-preservation test.
        lru.init(kLayers, kExperts, kSlots, policy, policy == 1 ? 4 : 0);
        lru.scan_batch_lru = true;
        std::fill(map0.begin(), map0.end(), lru.empty);
        std::fill(map1.begin(), map1.end(), lru.empty);
        lru.slot_map[0] = map0.data();
        lru.slot_map[1] = map1.data();

        // 2. Build 6 hot decode experts (0..5) and 6 lukewarm experts (6..11) to fill the 12-slot cache.
        const int32_t warm_ids[6] = { 6, 7, 8, 9, 10, 11 };
        CHECK(lru.plan(0, warm_ids, 6, 1, 6, 0, no_cpu, fills, cpu, n_hit));
        const int32_t hot_ids[6] = { 0, 1, 2, 3, 4, 5 };
        for (int step = 0; step < 12; ++step) {
            CHECK(lru.plan(0, hot_ids, 6, 1, 6, 0, no_cpu, fills, cpu, n_hit));
        }
        CHECK(lru.n_filled == kSlots);
        check_empty_slots_first(lru);

        // Snapshot hot experts' CRF and class before the scan batch.
        std::vector<float> hot_crf_before(6);
        for (int e = 0; e < 6; ++e) {
            CHECK(map0[e] < kSlots);
            hot_crf_before[e] = lru.crf[lru.make_key(0, e)];
        }

        // 3. Run a 32-token scan batch touching 2 hot experts (0, 1) and 4 cold prompt-only experts (20..23).
        std::vector<int32_t> scan_ids;
        scan_ids.reserve(32 * 2);
        for (int t = 0; t < 32; ++t) {
            scan_ids.push_back(t < 16 ? (t % 2) : (20 + (t % 2)));
            scan_ids.push_back(22 + (t % 2));
        }
        CHECK(lru.plan(0, scan_ids.data(), scan_ids.size(), 32, 2, 0, no_cpu, fills, cpu, n_hit));
        CHECK(n_hit == 2);
        CHECK(fills.size() == 4);

        // All 6 hot decode experts MUST still be resident and have untouched CRFs.
        for (int e = 0; e < 6; ++e) {
            CHECK(map0[e] < kSlots);
            CHECK(lru.crf[lru.make_key(0, e)] == hot_crf_before[e]);
        }
        // Scan-loaded cold experts must NOT have accumulated CRF (policies 0..2).
        if (policy != 3) {
            for (int e = 20; e < 24; ++e) {
                CHECK(lru.crf[lru.make_key(0, e)] == 0.0f);
            }
        }
        // The last scan miss filled must sit right at head[0] (evict-first) since cache is full.
        CHECK(lru.head[0] >= 0);
        const int32_t head_expert = lru.key_expert(lru.key_of[lru.head[0]]);
        CHECK(head_expert >= 20 && head_expert < 24);

        // 4. Subsequent 1-token decode miss burst (30..33) must evict the scan-loaded cold experts
        //    WITHOUT evicting any of the 6 hot decode experts (0..5)!
        const int32_t decode_new[4] = { 30, 31, 32, 33 };
        CHECK(lru.plan(0, decode_new, 4, 1, 4, 0, no_cpu, fills, cpu, n_hit));
        for (int e = 0; e < 6; ++e) {
            CHECK(map0[e] < kSlots);
        }
        int32_t scan_evicted = 0;
        for (int e = 20; e < 24; ++e) {
            if (map0[e] == lru.empty) {
                scan_evicted++;
            }
        }
        CHECK(scan_evicted == 4);

        // 5. After invalidate_range creates empty slots again, a scan batch must NOT bury them.
        lru.invalidate_range(0, 4);
        CHECK(lru.n_filled == kSlots - 4);
        check_empty_slots_first(lru);
        std::vector<int32_t> scan_after_inv;
        for (int t = 0; t < 64; ++t) {
            scan_after_inv.push_back(50 + (t % 2));
        }
        CHECK(lru.plan(0, scan_after_inv.data(), scan_after_inv.size(), 64, 1, 0, no_cpu, fills, cpu, n_hit));
        CHECK(lru.n_filled == kSlots - 2);
        check_empty_slots_first(lru);
    }

    // 6. Threshold check: n_tokens = 31 (< 32) still uses normal LRU promotion & CRF updates.
    {
        moe_cache_lru lru;
        lru.init(1, 32, 8, 0, 0);
        lru.scan_batch_lru = true;
        std::vector<int32_t> map0(32, lru.empty);
        lru.slot_map[0] = map0.data();
        std::vector<moe_cache_lru::fill> fills, cpu;
        size_t n_hit = 0;
        std::vector<int32_t> ids(31, 5);
        CHECK(lru.plan(0, ids.data(), ids.size(), 31, 1, 0, no_cpu, fills, cpu, n_hit));
        CHECK(lru.crf[lru.make_key(0, 5)] > 0.0f);
    }
}

} // namespace

int main() {
    test_nvme_config_defaults();
    test_ioring_probe_and_direct_io_parity();
    test_scan_batch_lru_invariants();

    std::printf("[test-wave-c2] checks=%d failed=%d\n", n_checks, n_failed);
    return n_failed == 0 ? 0 : 1;
}
