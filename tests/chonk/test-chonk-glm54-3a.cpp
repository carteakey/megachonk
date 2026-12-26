// Waves 3A and 3C of chonk v3.0: the route trace and its analyzer, direct I/O reads, the pin budget, and GLM-5.4 (glm-loop) with an MTP layer.
// Random weights, no GPU. The MoE cache runs on a device of type GPU that wraps the CPU backend, as in test-chonk-glm-loop-2e.

#include "chonk/chonk-ext.h"
#include "chonk/expert-set.h"
#include "chonk/expert-store.h"
#include "chonk/nvme-direct.h"
#include "chonk/route-trace.h"
#include "chonk/visit-schedule.h"
#include "llama-cpp.h"
#include "llama-ext.h"
#include "llama-model.h"

#include "../../ggml/src/ggml-backend-impl.h"
#include "../../ggml/src/ggml-impl.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#undef NDEBUG
#include <cassert>

using namespace chonk;

static std::string g_log;
static std::string g_tmp; // prefix of the temporary files

static void set_env(const char * name, const char * value) { // nullptr: not set
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    value ? setenv(name, value, 1) : unsetenv(name);
#endif
}

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    assert(f);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

static void write_file(const std::string & path, const std::string & text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
    assert(f.good());
}

// ---- 1: trace -> analyzer -> expert set ----

static std::string analyze(const std::string & args, int expected) {
    const std::string out = g_tmp + "analyzer.txt";
    std::string cmd = "\"" CHONK_PYTHON "\" \"" CHONK_ANALYZER "\" " + args + " > \"" + out + "\" 2>&1";
#ifdef _WIN32
    cmd = "\"" + cmd + "\""; // cmd.exe removes the outer quotes
#endif
    fflush(stdout);
    const int res = std::system(cmd.c_str());
    const auto text = read_file(out);
    if ((res != 0) != (expected != 0)) {
        printf("%s\n-> %d\n%s\n", cmd.c_str(), res, text.c_str());
    }
    assert((res != 0) == (expected != 0));
    return text;
}

static bool has(const std::string & text, const std::string & s) {
    return text.find(s) != std::string::npos;
}

static void test_trace() {
    const auto schedule = VisitSchedule::from_loop(5, 2, 4, 2); // 0 1 2 3 2 3 4
    assert(schedule.size() == 7);
    const std::vector<int32_t> cycles = { 0, 0, 0, 0, 1, 1, 0 };
    std::vector<RouteTrace::Row> rows;
    for (int32_t v = 0; v < 7; ++v) {
        assert(RouteTrace::cycle_of(schedule, v) == cycles[v]);
    }
    // the cycles come from the schedule alone: three of them work the same way
    const auto three = VisitSchedule::from_loop(3, 1, 2, 3); // 0 1 1 1 2
    assert(RouteTrace::cycle_of(three, 3) == 2 && RouteTrace::cycle_of(three, 4) == 0);

    const int32_t n_expert = 80;
    for (int32_t il = 0; il < 5; ++il) {
        rows.push_back({ il, "blk." + std::to_string(il) + ".ffn_gate_exps.weight", n_expert });
    }

    const std::string path = g_tmp + "trace.txt";
    std::vector<std::vector<int32_t>> freq(5, std::vector<int32_t>(n_expert, 0));
    {
        RouteTrace trace(path, 6);
        trace.begin(schedule, rows);
        trace.begin(schedule, rows); // no second header
        trace.lookup(0, 0, std::vector<int32_t>(9*2, 1), 2, {}, 0); // a batch of 9 tokens is not traced
        // Token t takes the experts a = 7 + t%2 and b = 40 + t + row in the first cycle, a and b + 10 in the second:
        // half of the second cycle's experts are the same.
        auto ids_of = [&](int32_t t, int32_t v) {
            const int32_t row = schedule[v].phys_layer;
            return std::vector<int32_t>{ 7 + t%2, 40 + t + row + 10*cycles[v] };
        };
        for (int32_t t = 0; t < 4; ++t) {
            for (int32_t v = 0; v < 7; ++v) {
                const auto ids = ids_of(t, v);
                trace.lookup(v, schedule[v].phys_layer, ids, 2, { ids[1] }, 4096);
                for (int32_t e : ids) {
                    freq[schedule[v].phys_layer][e]++;
                }
            }
        }
        // three tokens in a batch, of which the limit of 6 allows two. Expert 7 is a miss of the first token only.
        for (int32_t v = 0; v < 7; ++v) {
            const int32_t row = schedule[v].phys_layer;
            trace.lookup(v, row, { 7, 50 + 10*cycles[v], 7, 51 + 10*cycles[v], 7, 52 }, 2, { 7 }, 100);
            for (int32_t e : { 7, 50 + 10*cycles[v], 7, 51 + 10*cycles[v] }) {
                freq[row][e]++;
            }
        }
        trace.lookup(0, 0, { 1, 2 }, 2, {}, 0); // past the limit
    }

    const auto text = read_file(path);
    assert(text.compare(0, 2, "# ") == 0 && !has(text, "\r"));
    assert(has(text, "# row 0 blk.0.ffn_gate_exps.weight n_expert=80 visit_weight=1\n"));
    assert(has(text, "# row 3 blk.3.ffn_gate_exps.weight n_expert=80 visit_weight=2\n"));
    assert(has(text, "\ntok=0 visit=0 row=0 cycle=0 hits=1 misses=1 direct_bytes=4096 ids=7,40\n"));
    assert(has(text, "\ntok=3 visit=5 row=3 cycle=1 hits=1 misses=1 direct_bytes=4096 ids=8,56\n"));
    assert(has(text, "\ntok=4 visit=4 row=2 cycle=1 hits=1 misses=1 direct_bytes=100 ids=7,60\n"
                       "tok=5 visit=4 row=2 cycle=1 hits=1 misses=0 direct_bytes=0 ids=7,61\n"));
    assert(std::count(text.begin(), text.end(), '\n') == 5 + 6*7 && !has(text, "tok=6"));

    if (strlen(CHONK_PYTHON) == 0) {
        printf("trace: format OK. SKIPPED the analyzer: cmake found no Python 3\n");
        return;
    }
    const std::string set_path = g_tmp + "experts.txt";
    const auto quoted = "\"" + path + "\"";
    const auto report = analyze(quoted + " --emit-expert-set \"" + set_path + "\"", 0);
    printf("%s", report.c_str());
    assert(has(report, "tokens 6  visits 42  rows 5"));
    assert(has(report, "row   2   50.00%  (6/12, 6 pairs)") && has(report, "row   3   50.00%"));
    assert(has(report, "all       50.00%  (12/24)") && has(report, "VERDICT: PASS: 50.00% >= 25%"));
    assert(has(analyze(quoted + " --threshold 60", 0), "VERDICT: FAIL: 50.00% < 60%"));

    // a killed process leaves a part of a line
    const std::string cut = g_tmp + "cut.txt";
    write_file(cut, text.substr(0, text.size() - 3));
    assert(has(analyze("\"" + cut + "\"", 0), "ignored the unfinished last line"));
    write_file(cut, text + "tok=6 visit=0 row=9 cycle=0 hits=1 misses=0 direct_bytes=0 ids=1\n");
    assert(has(analyze("\"" + cut + "\"", 1), "row 9 has no header line"));

    // the order of the sidecar: by frequency, ties by the number of the expert
    const auto set = ExpertSet::load(nullptr, set_path);
    assert(set && set->n_expert == n_expert && set->order.size() == rows.size());
    std::vector<ExpertSet::Row> warm;
    for (const auto & r : rows) {
        std::vector<int32_t> expected(n_expert);
        for (int32_t e = 0; e < n_expert; ++e) {
            expected[e] = e;
        }
        const auto & f = freq[r.phys_layer];
        std::stable_sort(expected.begin(), expected.end(), [&](int32_t a, int32_t b) { return f[a] > f[b]; });
        assert(set->order_of(r.tensor) == expected && expected[0] == 7 && expected[1] == 8);
        warm.push_back({ r.phys_layer, r.tensor, schedule.visit_weight(r.phys_layer) });
    }
    // the warm-up copies the best expert of the two looped layers first, then of the others, then the second best
    const auto keys = set->warm_order(warm, 7);
    const std::vector<ExpertKey> expected = { { 2, 7 }, { 3, 7 }, { 0, 7 }, { 1, 7 }, { 4, 7 }, { 2, 8 }, { 3, 8 } };
    assert(keys.size() == expected.size() && std::equal(keys.begin(), keys.end(), expected.begin()));
    printf("trace: format, analyzer and expert set OK\n");
}

// ---- 2: direct I/O and the pin budget ----

static void test_pin_budget() {
    const size_t G = 1ull << 30;
    const auto budget = [](const char * gib, size_t ram_free, size_t ram_total, size_t n_pinned, size_t n_dev) {
        g_log.clear();
        set_env("CHONK_PIN_BUDGET_GIB", gib);
        const size_t res = pin_budget(ram_free, ram_total, n_pinned, n_dev);
        set_env("CHONK_PIN_BUDGET_GIB", nullptr);
        return res;
    };
    // half of the RAM minus 4 GiB, divided among the devices
    assert(budget(nullptr, 60*G, 64*G, 0, 1) == 28*G && budget("", 60*G, 64*G, 0, 2) == 14*G && g_log.empty());
    // so is the setting
    assert(budget("36", 60*G, 64*G, 0, 1) == 36*G && budget("36", 60*G, 64*G, 0, 2) == 18*G && budget("36", 60*G, 64*G, 0, 4) == 9*G);
    assert(has(g_log, "up to 9.00 GiB of host memory instead of 7.00 GiB"));
    assert(budget("0.5", 60*G, 64*G, 0, 1) == G/2 && budget("1e30", 100*G, 64*G, 0, 2) == 32*G);
    // what is pinned already counts
    assert(budget("36", 60*G, 64*G, 10*G, 2) == 8*G && budget("36", 60*G, 64*G, 18*G, 2) == 0 && budget("36", 60*G, 64*G, 20*G, 2) == 0);
    // 4 GiB stay free
    assert(budget("36", 24*G, 64*G, 0, 1) == 20*G && budget("36", 4*G, 64*G, 0, 1) == 0 && budget("36", G, 64*G, 0, 2) == 0);
    assert(budget(nullptr, 60*G, 8*G, 0, 1) == 0);
    for (const char * bad : { "36abc", "36 ", "abc", "nan", "inf", "-inf", "1e999", "0", "-1" }) {
        assert(budget(bad, 60*G, 64*G, 0, 2) == 14*G && has(g_log, std::string("CHONK_PIN_BUDGET_GIB=") + bad + " is not a number above 0"));
    }
    printf("pin: the budget OK\n");
}

static void test_nvme_config() {
    const auto config = [](const char * threads, const char * slot, const char * decode) {
        set_env("CHONK_NVME_THREADS", threads);
        set_env("CHONK_NVME_SLOT_MIB", slot);
        set_env("CHONK_NVME_DIRECT_DECODE", decode);
        return NvmeConfig::from_env();
    };
    const auto check = [&](const char * threads, const char * slot, const char * decode, int32_t n_threads, int32_t slot_mib, int32_t n_slots, bool direct) {
        const auto c = config(threads, slot, decode);
        assert(c.n_threads == n_threads && c.slot_mib == slot_mib && c.n_slots() == n_slots && c.direct_decode == direct);
        assert(c.n_slots()*c.slot_size() <= (256u << 20));
    };
    check(nullptr, nullptr, nullptr,  8, 4,  32, false);
    check("0",     "0",     "0",      1, 1,  16, false);
    check("99",    "99",    "1",     32, 8,  32, true);
    check("-5",    "4",     "yes",    1, 4,  16, false);
    check("32",    "2",     "1",     32, 2, 128, true);
    check("abc",   "3x",    "",       8, 4,  32, false);
    check("99999999999999999999", "1", nullptr, 32, 1, 128, false);

    const auto check_iocp = [&](const char * decode, const char * iocp, const char * qd, const char * slot, bool on, int32_t n_qd, int32_t n_slots) {
        set_env("CHONK_NVME_IOCP", iocp);
        set_env("CHONK_NVME_QD", qd);
        const auto c = config(nullptr, slot, decode);
#ifndef _WIN32
        on      = false; // no completion port
        n_slots = NvmeConfig{ 8, c.slot_mib }.n_slots();
#endif
        assert(c.iocp == on && c.qd == n_qd && c.n_slots() == n_slots);
        assert(c.n_slots()*c.slot_size() <= (256u << 20));
    };
    check_iocp(nullptr, nullptr, nullptr, nullptr, false, 32, 32);
    check_iocp("0",     nullptr, nullptr, nullptr, false, 32, 32);
    check_iocp(nullptr, "1",     nullptr, nullptr, true,  32, 64); // 256 MiB
    check_iocp("1",     nullptr, nullptr, "2",     true,  32, 64);
    check_iocp("1",     "0",     nullptr, nullptr, false, 32, 32);
    check_iocp("1",     "",      "0",     nullptr, true,  1,  32);
    check_iocp("1",     "x",     "65",    "1",     true,  64, 128);
    check_iocp("1",     "1",     "-3",    "8",     true,  1,  32);
    check_iocp("1",     "1",     "64",    "8",     true,  64, 32); // fewer slots than reads in flight
    check_iocp("1",     "1",     "48",    "2",     true,  48, 96);
    for (const char * name : { "CHONK_NVME_IOCP", "CHONK_NVME_QD" }) {
        set_env(name, nullptr);
    }
    config(nullptr, nullptr, nullptr);
    printf("nvme: settings OK\n");
}

static void test_nvme_plan() {
    const size_t A = 4096, S = 1 << 20, F = 64 << 20;
    const auto reads = [&](size_t offs, size_t file, bool merge, size_t size = 1000) { // after a range [100, 1100) of file 0
        NvmePlan p;
        p.add(0, 0, F, A, 100, 1000, S, merge);
        p.add(1, file, F, A, offs, size, S, merge);
        return p.reads.size();
    };
    assert(reads(1100, 0, true) == 1 && reads(1100, 0, false) == 2);
    assert(reads(1100 + 4096, 0, true) == 1 && reads(1100 + 4097, 0, true) == 2);
    assert(reads(1100, 1, true) == 2 && reads(1099, 0, true) == 2 && reads(0, 0, true) == 2);
    assert(reads(1100, 0, true, S - 1100) == 1 && reads(1100, 0, true, S - 1099) == 3);
    // two neighbours of the size of a GLM-5.4 expert share a read of the default size, not one of 2 MiB
    const auto pair = [&](int32_t slot_mib) {
        NvmeConfig c;
        c.slot_mib = slot_mib;
        NvmePlan p;
        const size_t E = 1900 << 10;
        p.add(0, 0, F, A, 100,     E, c.slot_size(), true);
        p.add(1, 0, F, A, 100 + E, E, c.slot_size(), true);
        return p.reads.size();
    };
    assert(pair(NvmeConfig().slot_mib) == 1 && pair(2) == 2);
    printf("nvme: merging OK\n");
}

static nvme_file open_direct(const std::string & path) {
#ifdef _WIN32
    const HANDLE fd = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    assert(fd != INVALID_HANDLE_VALUE);
#else
    const int fd = open(path.c_str(), O_RDONLY); // tmpfs has no O_DIRECT
    assert(fd >= 0);
#endif
    return fd;
}

static void close_direct(nvme_file fd) {
#ifdef _WIN32
    CloseHandle(fd);
#else
    close(fd);
#endif
}

static void test_nvme_read() {
    const size_t A = 4096, S = 1 << 20;
    std::mt19937 rng(3);
    std::string data((5 << 20) + 123, '\0'); // the last sector is not full
    for (char & c : data) {
        c = (char) rng();
    }
    const std::string path = g_tmp + "data.bin";
    write_file(path, data);
    const nvme_file fd = open_direct(path);

    // ranges in order with small, large and no gaps, one longer than two slots, the last one ends with the file
    std::vector<std::pair<size_t, size_t>> ranges;
    for (size_t at = 77; at < (2 << 20); ) {
        const size_t size = 1 + rng() % 60000;
        ranges.push_back({ at, size });
        at += size + (rng() % 3 == 0 ? 0 : rng() % 9000);
    }
    ranges.push_back({ (2 << 20) + 200000, 2*S + 4321 });
    ranges.push_back({ data.size() - 5000, 5000 });

    size_t n_reads[2];
    for (const bool merge : { false, true }) {
        NvmePlan plan;
        for (size_t i = 0; i < ranges.size(); ++i) {
            plan.add(i, 0, data.size(), A, ranges[i].first, ranges[i].second, S, merge);
        }
        n_reads[merge] = plan.reads.size();
        std::vector<std::string> res;
        for (const auto & r : ranges) {
            res.emplace_back(r.second, '\0');
        }
        std::vector<std::thread> threads;
        for (size_t it = 0; it < 4; ++it) {
            threads.emplace_back([&, it] {
                NvmeEvent event;
                void * handle = nullptr;
                auto * buf = (uint8_t *) ::operator new(S, std::align_val_t(A));
                for (size_t i = it; i < plan.reads.size(); i += 4) {
                    const auto & r = plan.reads[i];
                    assert(r.offs % A == 0 && r.size % A == 0 && r.size <= S && r.offs + r.n_need <= data.size());
                    memset(buf, 0xAA, S);
                    assert(nvme_read(fd, buf, r.offs, r.size, r.n_need, r.align, event));
#ifdef _WIN32
                    assert(event.handle != nullptr && (handle == nullptr || handle == event.handle)); // one event for all reads
#else
                    assert(event.handle == nullptr);
#endif
                    handle = event.handle;
                    for (size_t is = r.first; is < r.first + r.n; ++is) {
                        const auto & s = plan.slices[is];
                        assert(s.skew + s.n <= r.n_need);
                        memcpy(&res[s.range][s.done], buf + s.skew, s.n);
                    }
                }
                ::operator delete(buf, std::align_val_t(A));
            });
        }
        for (auto & t : threads) {
            t.join();
        }
        for (size_t i = 0; i < ranges.size(); ++i) {
            assert(res[i] == data.substr(ranges[i].first, ranges[i].second));
        }
    }
    assert(n_reads[1] < n_reads[0]);

    // a read past the end of the file fails, it does not return old bytes
    NvmeEvent event;
    auto * buf = (uint8_t *) ::operator new(A, std::align_val_t(A));
    assert(!nvme_read(fd, buf, GGML_PAD(data.size(), A), A, A, A, event));
    ::operator delete(buf, std::align_val_t(A));
    close_direct(fd);
    printf("nvme: %zu ranges are exact with %zu reads, and with %zu merged ones\n", ranges.size(), n_reads[0], n_reads[1]);
}

// The experts of two files as the router asks for them: sorted, the neighbours share a read.
static void test_nvme_sort() {
    const size_t A = 4096, S = 1 << 16, E = 10007; // bytes of an expert
    std::mt19937 rng(4);
    std::string data[2];
    nvme_file   fds[2];
    std::string paths[2];
    for (int f = 0; f < 2; ++f) {
        data[f].resize(13*E);
        for (char & c : data[f]) {
            c = (char) rng();
        }
        paths[f] = g_tmp + "sort" + std::to_string(f) + ".bin";
        write_file(paths[f], data[f]);
        fds[f] = open_direct(paths[f]);
    }
    const std::vector<std::pair<size_t, size_t>> experts = { { 0, 10 }, { 1, 5 }, { 0, 2 }, { 0, 11 }, { 1, 6 }, { 0, 3 } }; // file, expert
    for (const bool sorted : { false, true }) {
        std::vector<NvmePlan::Range> ranges;
        for (size_t i = 0; i < experts.size(); ++i) {
            ranges.push_back({ experts[i].first, experts[i].second*E, i });
        }
        if (sorted) {
            std::sort(ranges.begin(), ranges.end());
        }
        NvmePlan plan;
        for (const auto & r : ranges) {
            plan.add(r.index, r.file, data[r.file].size(), A, r.offs, E, S, true);
        }
        std::vector<std::vector<size_t>> merged;
        std::vector<std::string> res(experts.size(), std::string(E, '\0'));
        NvmeEvent event;
        auto * buf = (uint8_t *) ::operator new(S, std::align_val_t(A));
        for (const auto & r : plan.reads) {
            memset(buf, 0xAA, S);
            assert(nvme_read(fds[r.file], buf, r.offs, r.size, r.n_need, r.align, event));
            merged.emplace_back();
            for (size_t is = r.first; is < r.first + r.n; ++is) {
                const auto & s = plan.slices[is];
                memcpy(&res[s.range][s.done], buf + s.skew, s.n);
                merged.back().push_back(s.range);
            }
        }
        ::operator delete(buf, std::align_val_t(A));
        if (sorted) {
            assert(merged == std::vector<std::vector<size_t>>({ { 2, 5 }, { 0, 3 }, { 1, 4 } })); // the experts (2, 3), (10, 11) and (5, 6)
        } else {
            assert(merged.size() == 6);
        }
        for (size_t i = 0; i < experts.size(); ++i) {
            assert(res[i] == data[experts[i].first].substr(experts[i].second*E, E));
        }
    }
    for (int f = 0; f < 2; ++f) {
        close_direct(fds[f]);
    }
    printf("nvme: 6 unsorted experts of two files are exact with 3 reads\n");
}

#ifdef _WIN32
struct iocp_result {
    bool ok;
    std::vector<std::string> data;  // of each range
    std::vector<size_t>      order; // reads as they finished
    size_t n_failed = 0;
};

// All reads of the plan through the port. on_done(i) is called after the slot of reads[i] is copied.
static iocp_result run_iocp(NvmeIocp & iocp, const NvmePlan & plan, const std::vector<nvme_file> & fds, const std::vector<std::pair<size_t, size_t>> & ranges,
        size_t qd, size_t n_slots, size_t slot_size, size_t & next, const std::function<void(size_t)> & on_done = nullptr) {
    iocp_result res;
    for (const auto & r : ranges) {
        res.data.emplace_back(r.second, '\0');
    }
    auto * ring = (uint8_t *) ::operator new(n_slots*slot_size, std::align_val_t(4096));
    std::vector<bool> used(n_slots, false);
    std::vector<int>  n_done(plan.reads.size(), 0);
    size_t n_active = 0;
    res.ok = iocp.run(plan.reads, fds, qd, n_slots, next,
        [&](size_t is) {
            assert(is < n_slots && !used[is]); // not the slot of a read that is in flight
            assert(++n_active <= qd);
            used[is] = true;
            memset(ring + is*slot_size, 0xAA, slot_size);
            return ring + is*slot_size;
        },
        [&](size_t i, size_t is) {
            n_done[i]++;
            if (is == NvmeIocp::no_slot) {
                res.n_failed++;
                return;
            }
            const auto & r = plan.reads[i];
            for (size_t k = r.first; k < r.first + r.n; ++k) {
                const auto & s = plan.slices[k];
                memcpy(&res.data[s.range][s.done], ring + is*slot_size + s.skew, s.n);
            }
            used[is] = false;
            n_active--;
            res.order.push_back(i);
            if (on_done) {
                on_done(i);
            }
        });
    assert(std::all_of(n_done.begin(), n_done.end(), [](int n) { return n == 1; }));
    // nothing is in flight any more
    uint32_t n = 0;
    _OVERLAPPED * ov = nullptr;
    assert(!iocp.wait_one(n, ov, 0) && ov == nullptr);
    ::operator delete(ring, std::align_val_t(4096));
    return res;
}

static DWORD n_handles() {
    DWORD n = 0;
    assert(GetProcessHandleCount(GetCurrentProcess(), &n));
    return n;
}

static void test_nvme_iocp() {
    const size_t A = 4096, S = 1 << 20;
    std::mt19937 rng(5);
    std::string data((17 << 20) + 321, '\0'); // the last sector is not full
    for (char & c : data) {
        c = (char) rng();
    }
    const std::string path = g_tmp + "iocp.bin";
    write_file(path, data);

    // misaligned and aligned ranges, one longer than two slots, neighbours, the end of the file
    std::vector<std::pair<size_t, size_t>> ranges;
    for (int i = 0; i < 40; ++i) {
        const size_t size = 1 + rng() % 700000;
        const size_t offs = rng() % (data.size() - size);
        ranges.push_back({ i % 4 == 0 ? offs & ~(A - 1) : offs, i % 4 == 0 ? GGML_PAD(size, A) : size });
        ranges.back().second = std::min(ranges.back().second, data.size() - ranges.back().first);
    }
    for (size_t i = 0; i < 8; ++i) {
        ranges.push_back({ (3 << 20) + 555 + i*100001, 100001 });
    }
    ranges.push_back({ 123457, 2*S + 4321 });
    ranges.push_back({ data.size() - 5000, 5000 });
    std::shuffle(ranges.begin(), ranges.end(), rng);

    size_t n_reads = 0;
    const auto test_file = [&] {
        const nvme_file fd = open_direct(path);
        {
            NvmeIocp iocp;
            assert(!iocp.active() && iocp.init({ fd }) && iocp.active());
            std::vector<size_t> sorted(ranges.size());
            for (size_t i = 0; i < sorted.size(); ++i) {
                sorted[i] = i;
            }
            std::sort(sorted.begin(), sorted.end(), [&](size_t a, size_t b) { return ranges[a] < ranges[b]; });
            NvmePlan plan;
            for (size_t i : sorted) {
                plan.add(i, 0, data.size(), A, ranges[i].first, ranges[i].second, S, true);
            }
            n_reads = plan.reads.size();
            assert(n_reads >= 40 && n_reads < plan.slices.size());
            size_t next = 0;
            for (const auto & [qd, n_slots] : std::vector<std::pair<size_t, size_t>>{ { 16, 32 }, { 16, 16 }, { 1, 16 }, { 64, 128 }, { 64, 5 } }) {
                next %= n_slots;
                const auto res = run_iocp(iocp, plan, { fd }, ranges, qd, n_slots, S, next);
                assert(res.ok && res.n_failed == 0 && next < n_slots);
                for (size_t i = 0; i < ranges.size(); ++i) {
                    assert(res.data[i] == data.substr(ranges[i].first, ranges[i].second));
                }
            }

            // a read past the end of the file in the middle: the reads in flight are waited for and exact, the others are reported
            NvmePlan bad = plan;
            bad.reads[20].offs = GGML_PAD(data.size(), A);
            const auto res = run_iocp(iocp, bad, { fd }, ranges, 16, 32, S, next = 0);
            assert(!res.ok && res.n_failed >= 1 && res.order.size() >= 20 && res.order.size() + res.n_failed == n_reads);
            for (size_t i : res.order) {
                for (size_t k = bad.reads[i].first; k < bad.reads[i].first + bad.reads[i].n; ++k) {
                    const auto & s = bad.slices[k];
                    assert(res.data[s.range].compare(s.done, s.n, data, ranges[s.range].first + s.done, s.n) == 0);
                }
            }

            // a thread can read a file that is on a port, no packet of it is left there
            NvmeEvent event;
            auto * buf = (uint8_t *) ::operator new(A, std::align_val_t(A));
            assert(nvme_read(fd, buf, A, A, A, A, event) && memcmp(buf, data.data() + A, A) == 0);
            ::operator delete(buf, std::align_val_t(A));
            uint32_t n = 0;
            _OVERLAPPED * ov = nullptr;
            assert(!iocp.wait_one(n, ov, 0) && ov == nullptr);

            NvmeIocp second; // a file has one port: the reader falls back to threads
            assert(!second.init({ fd }) && !second.active());
        }
        close_direct(fd);
    };
    test_file(); // the first run may load DLLs
    const DWORD handles = n_handles();
    for (int i = 0; i < 5; ++i) {
        test_file();
    }
    assert(n_handles() == handles);

    // The first read is from a pipe and finishes when the test writes to it, after all the others went around the ring.
    // It gets 5000 of 8192 bytes, and continues at the offset 4096.
    {
        const std::string name = "\\\\.\\pipe\\test-chonk-iocp-" + std::to_string(GetCurrentProcessId());
        const HANDLE server = CreateNamedPipeA(name.c_str(), PIPE_ACCESS_OUTBOUND | FILE_FLAG_OVERLAPPED, PIPE_TYPE_BYTE, 1, 65536, 65536, 0, nullptr);
        const HANDLE client = CreateFileA(name.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
        assert(server != INVALID_HANDLE_VALUE && client != INVALID_HANDLE_VALUE);
        const nvme_file fd = open_direct(path);
        NvmeIocp iocp;
        assert(iocp.init({ client, fd }));

        NvmePlan plan;
        std::vector<std::pair<size_t, size_t>> rs = { { 0, 2*A } };
        plan.add(0, 0, 2*A, A, 0, 2*A, 2*A, false);
        for (size_t i = 1; i < 40; ++i) {
            rs.push_back({ i*50000 + 7, 4000 });
            plan.add(i, 1, data.size(), A, rs[i].first, rs[i].second, 2*A, false);
        }
        assert(plan.reads.size() == rs.size());
        const auto write_pipe = [&](size_t offs, size_t size) {
            OVERLAPPED ov = {};
            NvmeEvent event;
            ov.hEvent = event.get();
            DWORD n = 0;
            assert((WriteFile(server, data.data() + offs, (DWORD) size, nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) && GetOverlappedResult(server, &ov, &n, TRUE) && n == size);
        };
        size_t n_done = 0;
        size_t next   = 3;
        const auto res = run_iocp(iocp, plan, { client, fd }, rs, 4, 4, 2*A, next, [&](size_t) {
            if (++n_done == rs.size() - 1) {
                write_pipe(0, 5000);
                write_pipe(A, A);
            }
        });
        assert(res.ok && res.order.size() == rs.size() && res.order.back() == 0);
        for (size_t i = 0; i < rs.size(); ++i) {
            assert(res.data[i] == data.substr(rs[i].first, rs[i].second));
        }
        CloseHandle(client);
        CloseHandle(server);
        close_direct(fd);
    }
    printf("nvme: %zu ranges are exact with %zu reads through a completion port, also with a slow, a short and a failed read\n", ranges.size(), n_reads);
}
#endif

// ---- a device of type GPU that computes on the CPU ----

static ggml_backend_dev_t synth_dev();
static bool   g_can_pin = false; // the device can page-lock host memory
static size_t g_pinned  = 0;     // bytes

static ggml_backend_buffer_type_t synth_buft() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name       = */ [](ggml_backend_buffer_type_t) { return "Synth"; },
            /* .alloc_buffer   = */ [](ggml_backend_buffer_type_t self, size_t size) {
                ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
                if (buf != nullptr) {
                    buf->buft = self;
                }
                return buf;
            },
            /* .alloc_buffer_n = */ nullptr,
            /* .get_alignment  = */ [](ggml_backend_buffer_type_t) { return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()); },
            /* .get_max_size   = */ nullptr,
            /* .get_alloc_size = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host        = */ nullptr, // not host memory
        },
        /* .device  = */ synth_dev(),
        /* .context = */ nullptr,
    };
    return &buft;
}

// page aligned like pinned memory, direct I/O needs it
static ggml_backend_buffer_type_t synth_host_buft() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name       = */ [](ggml_backend_buffer_type_t) { return "Synth_Host"; },
            /* .alloc_buffer   = */ [](ggml_backend_buffer_type_t self, size_t size) {
                void * data = ::operator new(size, std::align_val_t(4096));
                ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(data, size);
                buf->buft = self;
                buf->iface.free_buffer = [](ggml_backend_buffer_t b) { ::operator delete(ggml_backend_buffer_get_base(b), std::align_val_t(4096)); };
                return buf;
            },
            /* .alloc_buffer_n = */ nullptr,
            /* .get_alignment  = */ [](ggml_backend_buffer_type_t) { return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()); },
            /* .get_max_size   = */ nullptr,
            /* .get_alloc_size = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host        = */ [](ggml_backend_buffer_type_t) { return true; },
        },
        /* .device  = */ synth_dev(),
        /* .context = */ nullptr,
    };
    return &buft;
}

static ggml_backend_t synth_init(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x3a, 0x54 };
    ggml_backend_i iface = {};
    iface.get_name      = [](ggml_backend_t) { return "Synth"; };
    iface.free          = [](ggml_backend_t b) { ggml_backend_free((ggml_backend_t) b->context); delete b; };
    iface.graph_compute = [](ggml_backend_t b, ggml_cgraph * gf) { return ggml_backend_graph_compute((ggml_backend_t) b->context, gf); };
    return new ggml_backend { &guid, iface, dev, ggml_backend_cpu_init() };
}

static ggml_backend_dev_t synth_dev() {
    static ggml_backend_device dev = {};
    static ggml_backend_reg    reg = {};
    if (dev.reg == nullptr) {
        reg.api_version            = GGML_BACKEND_API_VERSION;
        reg.iface.get_name         = [](ggml_backend_reg_t) { return "Synth"; };
        reg.iface.get_device_count = [](ggml_backend_reg_t) { return (size_t) 1; };
        reg.iface.get_device       = [](ggml_backend_reg_t, size_t) { return synth_dev(); };
        reg.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
            if (g_can_pin && strcmp(name, "ggml_backend_register_host_buffer") == 0) {
                return (void *) +[](void *, size_t size) { g_pinned += size; return true; };
            }
            if (g_can_pin && strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
                return (void *) +[](void *) {};
            }
            return nullptr;
        };
        dev.reg                    = &reg;
        dev.iface.get_name         = [](ggml_backend_dev_t) { return "Synth0"; };
        dev.iface.get_description  = [](ggml_backend_dev_t) { return "CPU behind a GPU device type"; };
        dev.iface.get_memory       = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = (size_t) 1 << 32; };
        dev.iface.get_type         = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        dev.iface.get_props        = [](ggml_backend_dev_t d, ggml_backend_dev_props * props) {
            *props = {};
            props->name        = "Synth0";
            props->description = "CPU behind a GPU device type";
            props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
            props->caps.mmap_support = true;
            ggml_backend_dev_memory(d, &props->memory_free, &props->memory_total);
        };
        dev.iface.init_backend     = synth_init;
        dev.iface.get_buffer_type  = [](ggml_backend_dev_t) { return synth_buft(); };
        dev.iface.get_host_buffer_type = [](ggml_backend_dev_t) { return synth_host_buft(); };
        dev.iface.supports_op      = [](ggml_backend_dev_t, const ggml_tensor * op) {
            const char * id = ggml_internal_op_id(op);
            return (id != nullptr && strncmp(id, "ggml_internal_cache_", 20) == 0) ||
                ggml_backend_dev_supports_op(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), op);
        };
        dev.iface.supports_buft    = [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return buft == synth_buft(); };
    }
    return &dev;
}

// ---- 3: glm-loop with an MTP layer ----

static const int32_t n_vocab  = 128;
static const int32_t n_embd   = 128;
static const int32_t n_trunk  = 5; // the layers 2 and 3 run twice
static const int32_t n_expert = 8;
static const int32_t n_used   = 2;

static const std::vector<int32_t> visit_phys = { 0, 1, 2, 3, 2, 3, 4 };
static const std::vector<int32_t> visit_slot = { 0, 1, 2, 3, 5, 6, 4 };
static const int32_t mtp_slot = 7;

// The weights only depend on the names, so files of both architectures and with or without the MTP layer share them.
static void set_weights(ggml_tensor * t, void *) {
    std::mt19937 rng(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(t));
    for (float & v : data) {
        v = dist(rng);
    }
    assert(t->type == GGML_TYPE_F32);
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static std::string write_model(llm_arch arch, uint32_t n_nextn) {
    gguf_context_ptr ctx(gguf_init_empty());
    auto key = [&](llm_kv k) { return llama_arch_kv_name(arch, k); };
    auto u32 = [&](llm_kv k, uint32_t v)     { gguf_set_val_u32(ctx.get(), key(k).c_str(), v); };
    auto f32 = [&](llm_kv k, float v)        { gguf_set_val_f32(ctx.get(), key(k).c_str(), v); };
    auto str = [&](llm_kv k, const char * v) { gguf_set_val_str(ctx.get(), key(k).c_str(), v); };

    str(LLM_KV_GENERAL_ARCHITECTURE, llama_arch_name(arch));
    str(LLM_KV_TOKENIZER_MODEL, "no_vocab");
    u32(LLM_KV_VOCAB_SIZE,                 n_vocab);
    u32(LLM_KV_CONTEXT_LENGTH,             512);
    u32(LLM_KV_EMBEDDING_LENGTH,           n_embd);
    u32(LLM_KV_BLOCK_COUNT,                n_trunk + n_nextn);
    if (n_nextn > 0) {
        u32(LLM_KV_NEXTN_PREDICT_LAYERS,   n_nextn);
    }
    u32(LLM_KV_LEADING_DENSE_BLOCK_COUNT,  0);
    u32(LLM_KV_FEED_FORWARD_LENGTH,        64);
    u32(LLM_KV_ATTENTION_HEAD_COUNT,       2);
    u32(LLM_KV_ATTENTION_HEAD_COUNT_KV,    1); // the MLA cache holds one latent head
    u32(LLM_KV_ATTENTION_KEY_LENGTH,       96);
    u32(LLM_KV_ATTENTION_VALUE_LENGTH,     64);
    u32(LLM_KV_ROPE_DIMENSION_COUNT,       32);
    u32(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   64);
    u32(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, 64);
    u32(LLM_KV_ATTENTION_Q_LORA_RANK,      64);
    u32(LLM_KV_ATTENTION_KV_LORA_RANK,     64);
    f32(LLM_KV_ATTENTION_LAYERNORM_EPS,     1e-5f);
    f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    u32(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, 4);
    u32(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, 64);
    u32(LLM_KV_ATTENTION_INDEXER_TOP_K,      8);
    const uint32_t indexer[n_trunk] = { 1, 0, 1, 0, 0 };
    gguf_set_arr_data(ctx.get(), key(LLM_KV_ATTENTION_INDEXER_TYPES).c_str(), GGUF_TYPE_UINT32, indexer, n_trunk);
    if (arch == LLM_ARCH_GLM_LOOP) {
        u32(LLM_KV_ATTENTION_SLIDING_WINDOW, 8);
        u32(LLM_KV_LOOP_START, 2);
        u32(LLM_KV_LOOP_END,   4);
        u32(LLM_KV_LOOP_COUNT, 2);
    }
    u32(LLM_KV_EXPERT_COUNT,               n_expert);
    u32(LLM_KV_EXPERT_USED_COUNT,          n_used);
    u32(LLM_KV_EXPERT_SHARED_COUNT,        1);
    u32(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, 64);

    ggml_backend_dev_t devs[] = { nullptr };
    llama_model_params params = llama_model_default_params();
    params.devices  = devs;
    params.load_mtp = true;
    llama_model_ptr model(llama_model_init_from_user(ctx.get(), set_weights, nullptr, params));
    assert(model);
    for (const auto & t : llama_internal_get_tensor_map(model.get())) {
        assert(gguf_find_tensor(ctx.get(), t.first.c_str()) < 0); // no weight twice
        gguf_add_tensor(ctx.get(), t.second);
    }
    // the file has the numbers of the checkpoint, not those of the KV slots
    assert((gguf_find_tensor(ctx.get(), "blk.5.nextn.eh_proj.weight") >= 0) == (n_nextn > 0));
    assert((gguf_find_tensor(ctx.get(), "blk.5.ffn_up_exps.weight")   >= 0) == (n_nextn > 0));
    assert(gguf_find_tensor(ctx.get(), "blk.6.ffn_up_exps.weight") < 0 && gguf_find_tensor(ctx.get(), "blk.7.ffn_up_exps.weight") < 0);
    const std::string path = g_tmp + llama_arch_name(arch) + std::to_string(n_nextn) + ".gguf";
    assert(gguf_write_to_file(ctx.get(), path.c_str(), false));
    return path;
}

static llama_model_ptr load_model(const std::string & path, bool synth, bool load_mtp) {
    llama_model_params params = llama_model_default_params();
    ggml_backend_dev_t devs[] = { synth ? synth_dev() : nullptr, nullptr };
    const llama_model_tensor_buft_override cmoe[] = { { "\\.ffn_(up|down|gate)_exps", ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    params.devices  = devs;
    params.load_mtp = load_mtp;
    params.tensor_buft_overrides = synth ? cmoe : nullptr;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), params));
    assert(model);
    return model;
}

struct visit_trace {
    int32_t il; // the KV slot
    std::vector<int32_t> experts;
};

struct session {
    std::vector<visit_trace> trace;
    llama_context_ptr ctx;
    llama_batch_ext_ptr batch;

    session(llama_model * model, int32_t n_slots, bool mtp = false, bool swa_full = true, uint32_t n_ubatch = 32) {
        llama_context_params params = llama_context_default_params();
        params.n_ctx           = 512;
        params.n_batch         = 512;
        params.n_ubatch        = n_ubatch;
        params.n_threads       = 4;
        params.n_threads_batch = 4;
        params.swa_full        = swa_full;
        if (mtp) {
            params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        }
        if (n_slots > 0) {
            size_t size = 0;
            for (const auto * w : { model->layers[0].ffn_gate_exps, model->layers[0].ffn_up_exps, model->layers[0].ffn_down_exps }) {
                size += w->nb[2];
            }
            params.moe_cache_size = size*(n_slots + 1) + 1024; // and the spare slot, the rest is alignment
        }
        params.cb_eval_user_data = &trace;
        params.cb_eval = [](ggml_tensor * t, bool ask, void * ud) {
            int il = -1;
            if (sscanf(t->name, "ffn_moe_topk-%d", &il) != 1 || strchr(t->name, ' ') != nullptr) { // not its views
                return !ask; // keeps the lookups on the host
            }
            if (!ask) {
                visit_trace v{ il, {} };
                for (int64_t i = 0; i < t->ne[1]; ++i) {
                    const auto * ids = (const int32_t *) ((const char *) t->data + i*t->nb[1]);
                    v.experts.insert(v.experts.end(), ids, ids + t->ne[0]);
                }
                ((std::vector<visit_trace> *) ud)->push_back(v);
            }
            return true;
        };
        g_log.clear();
        ctx.reset(llama_init_from_model(model, params));
        if (!ctx) {
            fputs(g_log.c_str(), stderr);
        }
        assert(ctx);
        batch.reset(llama_batch_ext_init(ctx.get()));
    }
    session(const session &) = delete;

    // the logits of all the tokens. state: the hidden states of the target for an MTP context
    std::vector<float> decode(const std::vector<llama_token> & tokens, llama_pos pos, const float * state = nullptr) {
        llama_batch_ext_clear(batch.get());
        for (size_t it = 0; it < tokens.size(); ++it) {
            const int32_t i = llama_batch_ext_add_token(batch.get(), 0, tokens[it]);
            assert(i >= 0);
            llama_batch_ext_set_pos(batch.get(), i, &pos);
            pos++;
            if (state != nullptr) {
                assert(llama_batch_ext_set_embd_state(batch.get(), i, { state + it*n_embd, 1, (size_t) n_embd }));
            }
            llama_batch_ext_set_output_logits(batch.get(), i, true);
        }
        assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        std::vector<float> res;
        float largest = 0.0f;
        for (size_t i = 0; i < tokens.size(); ++i) {
            const float * logits = llama_get_logits_ith(ctx.get(), (int32_t) i);
            res.insert(res.end(), logits, logits + n_vocab);
        }
        for (float v : res) {
            assert(std::isfinite(v));
            largest = std::max(largest, std::fabs(v));
        }
        assert(largest > 0.05f);
        return res;
    }
};

static std::vector<llama_token> make_tokens(int32_t n) {
    std::vector<llama_token> res;
    for (int32_t i = 0; i < n; ++i) {
        res.push_back((5 + i*37 + i*i) % n_vocab);
    }
    return res;
}

static const int32_t n_prompt = 12;
static const int32_t n_steps  = 16;

struct result {
    std::vector<float> logits;
    std::vector<visit_trace> trace;
    llama_chonk_live_stats stats;
};

static result generate(llama_model * model, int32_t n_slots, size_t * prompt_direct = nullptr) {
    session s(model, n_slots);
    const auto tokens = make_tokens(n_prompt + n_steps);
    result res;
    res.logits = s.decode({ tokens.begin(), tokens.begin() + n_prompt }, 0);
    if (prompt_direct != nullptr) {
        *prompt_direct = llama_chonk_get_live_stats(s.ctx.get()).nvme_direct_bytes;
    }
    for (int32_t i = n_prompt; i < n_prompt + n_steps; ++i) {
        const auto l = s.decode({ tokens[i] }, i);
        res.logits.insert(res.logits.end(), l.begin(), l.end());
    }
    res.trace = s.trace;
    res.stats = llama_chonk_get_live_stats(s.ctx.get());
    return res;
}

static float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    assert(a.size() == b.size() && !a.empty());
    float res = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        res = std::max(res, std::fabs(a[i] - b[i]));
    }
    return res;
}

static void test_mtp_layout(const llama_model & model) {
    const auto & hp = model.hparams;
    assert(model.layers.size() == 8 && hp.n_layer_all == 8 && hp.n_layer() == 7 && hp.n_layer_nextn == 1);
    assert(model.layer_reuse.size() == 2 && model.layer_reuse[0] == 2 && model.layer_reuse[1] == 3);
    for (int32_t il = 0; il < 8; ++il) {
        assert(hp.is_swa(il) == (il == 5 || il == 6) && (model.layers[il].nextn.eh_proj != nullptr) == (il == mtp_slot));
        const int32_t phys = il == 5 || il == 6 ? il - 3 : il == mtp_slot ? 5 : il; // number in the file
        assert(ggml_get_name(model.layers[il].ffn_up_exps) == "blk." + std::to_string(phys) + ".ffn_up_exps.weight");
    }
    const auto s = VisitSchedule::for_model(model);
    assert(s.validate().empty() && s.is_looped() && s.n_phys == n_trunk && s.size() == visit_phys.size());
    for (size_t v = 0; v < s.size(); ++v) {
        assert(s[v].phys_layer == visit_phys[v] && s[v].kv_slot == visit_slot[v]);
    }
    printf("mtp: slots 0-4 trunk, 5-6 second cycle, 7 MTP. The schedule has the 7 visits of the trunk\n");
}

// the hidden states of the target for its MTP context
static std::vector<float> target_state(llama_model * model, const std::vector<llama_token> & tokens) {
    session s(model, 0);
    llama_set_embeddings_nextn(s.ctx.get(), true, false);
    s.decode(tokens, 0);
    const float * h = llama_get_embeddings_nextn(s.ctx.get());
    assert(h != nullptr);
    return { h, h + tokens.size()*n_embd };
}

// a batch, then single tokens that read the KV cache of the MTP layer
static std::vector<float> run_mtp(llama_model * model, int32_t n_slots, const std::vector<llama_token> & tokens, const std::vector<float> & state) {
    session s(model, n_slots, /*mtp =*/ true);
    const int32_t n = (int32_t) tokens.size();
    auto res = s.decode({ tokens.begin(), tokens.begin() + n - 4 }, 0, state.data());
    for (int32_t i = n - 4; i < n; ++i) {
        const auto l = s.decode({ tokens[i] }, i, state.data() + (size_t) i*n_embd);
        res.insert(res.end(), l.begin(), l.end());
    }
    for (const auto & v : s.trace) {
        assert(v.il == mtp_slot || model->arch != LLM_ARCH_GLM_LOOP);
    }
    assert(!s.trace.empty());
    return res;
}

static void test_mtp() {
    const auto path0 = write_model(LLM_ARCH_GLM_LOOP, 0);
    const auto path1 = write_model(LLM_ARCH_GLM_LOOP, 1);
    const auto path_dsa = write_model(LLM_ARCH_GLM_DSA, 1);
    {
        const auto plain = load_model(path0, false, true);
        const auto cpu   = load_model(path1, false, true);
        const auto synth = load_model(path1, true,  true);
        assert(plain->layers.size() == 7);
        test_mtp_layout(*cpu);
        test_mtp_layout(*synth);

        // the MTP layer in the file changes nothing in the output of the trunk, loaded or not
        const auto ref = generate(plain.get(), 0);
        assert(ref.logits == generate(cpu.get(), 0).logits);
        assert(ref.logits == generate(load_model(path1, false, false).get(), 0).logits);
        const auto cached = generate(synth.get(), 12);
        const float err = max_diff(ref.logits, cached.logits);
        printf("mtp: the trunk has the same logits with and without the MTP layer, with the MoE cache max_abs_err %.3g\n", err);
        assert(err <= 1e-4f && cached.stats.moe_cache && cached.stats.misses > 0);

        // GLM-5.2 runs the same MTP layer without a loop in front of it: the same input must give the same output
        const auto tokens = make_tokens(20);
        const auto state  = target_state(cpu.get(), tokens);
        const auto dsa    = load_model(path_dsa, false, true);
        const auto mtp    = run_mtp(cpu.get(), 0, tokens, state);
        assert(mtp == run_mtp(dsa.get(), 0, tokens, state));
        auto other = state;
        for (float & v : other) {
            v = -v;
        }
        assert(max_diff(mtp, run_mtp(cpu.get(), 0, tokens, other)) > 1e-3f); // the state is used
        const float err_mtp = max_diff(mtp, run_mtp(synth.get(), 12, tokens, state));
        printf("mtp: the MTP graph equals the one of glm-dsa, with the MoE cache max_abs_err %.3g\n", err_mtp);
        assert(err_mtp <= 1e-4f);

        // the draft limit of a window cache without swa_full: the batch is the last token and the draft
        const auto warns = [&](llama_model * model, bool swa_full, uint32_t n_ubatch, int32_t n_draft) {
            session s(model, 0, false, swa_full, n_ubatch);
            g_log.clear();
            const bool res = llama_chonk_warn_swa_rollback(s.ctx.get(), n_draft);
            assert(res == has(g_log, "--swa-full"));
            return res;
        };
        assert(!warns(cpu.get(), false, 4, 3) && warns(cpu.get(), false, 4, 4) && !warns(cpu.get(), true, 4, 100));
        assert(warns(plain.get(), false, 4, 4) && !warns(dsa.get(), false, 4, 100));
        printf("mtp: the warning about long drafts OK\n");
    }
    for (const auto & p : { path1, path_dsa }) {
        std::filesystem::remove(p);
    }

    // the MoE cache of a context with direct I/O in decode and the route trace
    {
        const auto model = load_model(path0, true, false);
        const auto ref   = generate(model.get(), 12);
        assert(ref.stats.nvme_direct_bytes == 0);
        set_env("LLAMA_MOE_CACHE_DIRECT_IO", "1");
        set_env("LLAMA_MOE_CACHE_WILLNEED",  "1");
        set_env("CHONK_NVME_THREADS",  "3");
        set_env("CHONK_NVME_SLOT_MIB", "1");
        size_t prompt_direct = 0;
        const auto paged = generate(model.get(), 12, &prompt_direct);
        assert(max_diff(ref.logits, paged.logits) == 0.0f);
        assert(has(g_log, "backend=threads") && has(g_log, "threads=3 slots=16 slot_mib=1") && !has(g_log, "direct_decode=1"));
        assert(paged.stats.nvme_direct_bytes == prompt_direct); // single tokens read through the page cache

        const std::string path = g_tmp + "route.txt";
        set_env("CHONK_NVME_DIRECT_DECODE", "1");
        set_env("CHONK_NVME_IOCP", "0");
        const auto threads = generate(model.get(), 12);
        assert(max_diff(ref.logits, threads.logits) == 0.0f);
        assert(has(g_log, "backend=threads") && has(g_log, "threads=3 slots=16 slot_mib=1 direct_decode=1"));
#ifdef _WIN32
        // the port without CHONK_NVME_DIRECT_DECODE merges the same reads
        set_env("LLAMA_MOE_CACHE_WILLNEED", nullptr);
        set_env("CHONK_NVME_DIRECT_DECODE", nullptr);
        set_env("CHONK_NVME_IOCP", "1");
        const auto port = generate(model.get(), 12);
        assert(max_diff(ref.logits, port.logits) == 0.0f && has(g_log, "backend=iocp") && !has(g_log, "direct_decode=1"));
        assert(port.stats.nvme_direct_bytes == threads.stats.nvme_direct_bytes && port.stats.nvme_direct_reads == threads.stats.nvme_direct_reads);
        set_env("LLAMA_MOE_CACHE_WILLNEED", "1");
        set_env("CHONK_NVME_DIRECT_DECODE", "1");
#endif
        set_env("CHONK_NVME_IOCP", nullptr);
        set_env("CHONK_ROUTE_TRACE", path.c_str());
        set_env("CHONK_ROUTE_TRACE_MAX_TOKENS", "10");
        const auto direct = generate(model.get(), 12, &prompt_direct);
        for (const char * name : { "LLAMA_MOE_CACHE_DIRECT_IO", "LLAMA_MOE_CACHE_WILLNEED", "CHONK_NVME_THREADS", "CHONK_NVME_SLOT_MIB",
                "CHONK_NVME_DIRECT_DECODE", "CHONK_ROUTE_TRACE", "CHONK_ROUTE_TRACE_MAX_TOKENS" }) {
            set_env(name, nullptr);
        }
        assert(max_diff(ref.logits, direct.logits) == 0.0f);
#ifdef _WIN32
        assert(has(g_log, "backend=iocp") && has(g_log, "qd=32 slots=64 slot_mib=1 direct_decode=1") && !has(g_log, "backend=threads"));
#endif
        assert(direct.stats.nvme_direct_bytes == threads.stats.nvme_direct_bytes && direct.stats.nvme_direct_reads == threads.stats.nvme_direct_reads);
        assert(direct.stats.nvme_direct_bytes > prompt_direct && direct.stats.nvme_direct_bytes == direct.stats.h2d_bytes);
        assert(direct.stats.nvme_direct_reads > 0 && direct.stats.nvme_direct_us > 0);
        assert(direct.stats.hits == ref.stats.hits && direct.stats.misses == ref.stats.misses);
        assert(has(g_log, "direct I/O: ") && has(g_log, " GB/s"));

        // the trace has the experts that the graph selected
        std::ifstream f(path);
        std::string line;
        size_t n = 0;
        size_t direct_bytes = 0;
        while (std::getline(f, line)) {
            int tok, visit, row, cycle, hits, misses, e0, e1;
            unsigned long long bytes;
            if (sscanf(line.c_str(), "tok=%d visit=%d row=%d cycle=%d hits=%d misses=%d direct_bytes=%llu ids=%d,%d",
                    &tok, &visit, &row, &cycle, &hits, &misses, &bytes, &e0, &e1) != 9) {
                assert(line[0] == '#');
                continue;
            }
            assert(tok == (int) n/7 && visit == (int) n%7 && row == visit_phys[visit] && cycle == (visit == 4 || visit == 5));
            const auto & v = direct.trace[7 + n]; // after the prompt
            assert(v.il == visit_slot[visit] && v.experts == std::vector<int32_t>({ e0, e1 }) && hits + misses == n_used);
            assert((bytes > 0) == (misses > 0));
            direct_bytes += bytes;
            n++;
        }
        assert(n == 70 && direct_bytes > 0);
        printf("nvme: decode with direct I/O has the same logits, %zu MiB in %zu reads. The trace has the experts of the graph\n",
            (size_t) direct.stats.nvme_direct_bytes >> 20, (size_t) direct.stats.nvme_direct_reads);
        if (strlen(CHONK_PYTHON) > 0) {
            assert(has(analyze("\"" + path + "\"", 0), "tokens 10  visits 70  rows 5"));
        }

        // the pin budget
        size_t experts = 0;
        for (int32_t il = 0; il < n_trunk; ++il) {
            for (const auto * w : { model->layers[il].ffn_gate_exps, model->layers[il].ffn_up_exps, model->layers[il].ffn_down_exps }) {
                experts += ggml_nbytes(w);
            }
        }
        const auto pinned = [&](const char * gib) {
            set_env("CHONK_PIN_BUDGET_GIB", gib);
            g_can_pin = true;
            g_pinned  = 0;
            session s(model.get(), 12);
            g_can_pin = false;
            set_env("CHONK_PIN_BUDGET_GIB", nullptr);
            return g_pinned;
        };
        size_t ram_free, ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        if (ram_free < (6ull << 30) || ram_total < (12ull << 30)) { // the budget is 0 on a small machine
            printf("pin: SKIPPED the budget, not enough memory\n");
        } else {
            for (const char * gib : { (const char *) nullptr, "", "0", "36abc", "1", "1e30" }) {
                assert(pinned(gib) == experts);
                assert(has(g_log, "CHONK_PIN_BUDGET_GIB: pinning") == (gib != nullptr && gib[0] == '1'));
            }
            const size_t part = pinned("0.001");
            assert(part > 0 && part < experts && part <= (1u << 30)/1000);
            printf("pin: %zu of %zu KiB with a budget of 0.001 GiB\n", part >> 10, experts >> 10);
        }
    }
    std::filesystem::remove(path0);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        g_log += text;
        if (level >= GGML_LOG_LEVEL_ERROR && level != GGML_LOG_LEVEL_CONT) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();

    const auto dir = std::filesystem::temp_directory_path() / ("test-chonk-glm54-3a-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directory(dir);
    g_tmp = (dir / "").string();

    test_trace();
    test_pin_budget();
    test_nvme_config();
    test_nvme_plan();
    test_nvme_read();
    test_nvme_sort();
#ifdef _WIN32
    test_nvme_iocp();
#endif
    test_mtp();

    std::filesystem::remove_all(dir);
    llama_backend_free();
    printf("OK\n");
    return 0;
}
