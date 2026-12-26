#pragma once

// Host-side decode, speculation and serving policy. No CUDA, so the CPU unit tests use the same code.

#include "ggml-chonk-pp.h" // chonk_env_value_on, chonk_env_flag_default_off
#include "ggml-chonk-turbo.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// ---- A03 cold-miss kernels ----

// Opt-in A03 multi-token FP32 AVX-512/AVX2 MXFP4 cold-miss kernels (CHONK_A03_AVX512_COLD=1, default OFF).
// Compiled in its own AVX-512 translation unit with runtime CPUID gating so non-AVX-512 CPUs stay safe.
bool chonk_a03_avx512_available();

void chonk_a03_cold_up_chunk(
    const uint8_t * w_exp, size_t nb1,
    int32_t row0, int32_t row1, int32_t n_in, float clamp,
    int32_t m, const float * const * x_ptrs, float * const * h_ptrs);

void chonk_a03_cold_dn_chunk(
    const uint8_t * w_exp, size_t nb1,
    int32_t row0, int32_t row1, int32_t n_ff,
    int32_t m, const float * const * h_ptrs, float * const * out_ptrs);

// Opt-in exact-zero ReLU^2 ffn_down for single-row cold misses (CHONK_CPU_SPARSE_DOWN=1, default OFF), same results as
// chonk_a03_cold_dn_chunk. The view is a second, neuron-major copy of the MXFP4 matrix with every byte of the original:
// for each group of 32 input neurons, n_out E8M0 exponents, then 16 planes of n_out bytes, plane p the nibbles of
// neurons p and p+16. n_ff is a multiple of 32, at most CHONK_RELU2_MAX_FF, n_out and the row range are multiples of 16.
static constexpr int32_t CHONK_RELU2_MAX_FF = 32768;
static constexpr int32_t CHONK_RELU2_ROW_STEP = 48; // rows of one work item

inline size_t chonk_relu2_view_bytes(int32_t n_ff, int32_t n_out) { return (size_t) n_ff / 32 * 17 * (size_t) n_out; }

void chonk_relu2_view_build(const uint8_t * w_exp, size_t nb1, int32_t n_ff, int32_t n_out, uint8_t * view);

// Writes group*16 + plane of every plane with a nonzero activation, at most n_ff/2, and returns their number.
int32_t chonk_relu2_scan(const float * h, int32_t n_ff, uint16_t * pairs);

void chonk_relu2_dn_chunk(
    const uint8_t * view, int32_t n_out, int32_t row0, int32_t row1,
    const float * h, const uint16_t * pairs, int32_t n_pairs, float * out);

// Reading more than half of the planes is no faster than the dense kernel, whose reads are sequential.
inline bool chonk_relu2_sparse_pays(int32_t n_pairs, int32_t n_ff) { return n_pairs <= n_ff / 4; }

// Views of the experts that miss repeatedly. The second miss of an expert queues its view for a background thread, and
// it stays until the end, up to max_bytes in total. Which kernel runs when does not change a result, so this may race.
class chonk_relu2_views {
public:
    // w_exp of get() has the row stride nb1
    chonk_relu2_views(int32_t n_ff, int32_t n_out, size_t nb1, size_t n_experts, size_t max_bytes) :
        n_ff(n_ff), n_out(n_out), nb1(nb1), max_views(max_bytes / (chonk_relu2_view_bytes(n_ff, n_out) + 64)), slots(n_experts) {
        builder = std::thread([this] { build(); });
    }

    ~chonk_relu2_views() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_one();
        builder.join();
    }

    // The view of expert i with the weights w_exp, or nullptr if there is none yet. Called by one thread, once per miss.
    const uint8_t * get(size_t i, const uint8_t * w_exp) {
        slot & s = slots[i];
        const uint8_t * view = s.view.load(std::memory_order_acquire);
        if (view == nullptr && s.misses < 2 && ++s.misses == 2 && n_queued < max_views) {
            ++n_queued;
            {
                std::lock_guard<std::mutex> lock(mutex);
                queue.push_back({ i, w_exp });
            }
            cv.notify_one();
        }
        return view;
    }

    size_t size() const { return n_built.load(std::memory_order_acquire); }
    size_t capacity() const { return std::min(max_views, slots.size()); }

private:
    struct slot {
        std::atomic<const uint8_t *> view{nullptr};
        uint8_t misses = 0;
    };

    void build() {
        for (;;) {
            std::pair<size_t, const uint8_t *> job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return stop || !queue.empty(); });
                if (stop) { return; }
                job = queue.front();
                queue.pop_front();
            }
            const size_t size = chonk_relu2_view_bytes(n_ff, n_out);
            std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[size + 64]);
            if (!buf) { return; } // out of memory, the rest stays dense
            uint8_t * view = buf.get() + (64 - (uintptr_t) buf.get() % 64); // planes start on cache lines
            chonk_relu2_view_build(job.second, nb1, n_ff, n_out, view);
            memory.push_back(std::move(buf));
            slots[job.first].view.store(view, std::memory_order_release);
            n_built.fetch_add(1, std::memory_order_release);
        }
    }

    const int32_t n_ff, n_out;
    const size_t  nb1, max_views;
    std::vector<slot> slots;
    size_t n_queued = 0;
    std::atomic<size_t> n_built{0};
    std::vector<std::unique_ptr<uint8_t[]>> memory;
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::pair<size_t, const uint8_t *>> queue;
    bool stop = false;
    std::thread builder;
};

// Exact-zero statistics of the routed experts' ReLU^2 activations (CHONK_RELU2_HIST=1, default OFF). For M = 1, 2, 3, 4
// and 8 it takes windows of M rows that one graph routed to the same expert, and counts what is zero in all of them.
struct chonk_relu2_hist {
    static constexpr int N_M = 5;
    static constexpr int M[N_M] = { 1, 2, 3, 4, 8 };

    struct layer {
        uint64_t n_ff = 0;             // sum over rows
        std::array<uint64_t, 101> bins{}; // rows by percentage of zeros, rounded down
        struct window { uint64_t n, zeros, groups, planes; }; // windows, zero neurons, groups and planes with a nonzero
        std::array<window, N_M> win{};
    };
    std::array<std::vector<layer>, 2> layers; // graphs of at most 16 tokens (decode, verify), larger ones (prefill)

    // expected fraction of the view that is read at sparsity s, if the zeros are independent
    static double kept_bytes(double s) { return (1.0 - std::pow(s, 32) + 16.0 * (1.0 - s * s)) / 17.0; }

    // h[n_rows][n_ff] are the activations of one layer in one graph, ids their experts, negative if the row is not valid
    void add(int32_t il, bool prefill, const float * h, int32_t n_ff, const int32_t * ids, int32_t n_rows) {
        if (il < 0 || n_ff <= 0 || n_ff % 32 != 0) { return; }
        auto & ls = layers[prefill];
        if (ls.size() <= (size_t) il) { ls.resize((size_t) il + 1); }
        layer & l = ls[il];
        std::vector<int32_t> order;
        for (int32_t i = 0; i < n_rows; ++i) { if (ids[i] >= 0) { order.push_back(i); } }
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return ids[a] < ids[b]; });
        const size_t ng = (size_t) n_ff / 32;
        std::vector<uint32_t> masks(order.size() * ng), any(ng);
        for (size_t i = 0; i < order.size(); ++i) {
            const float * row = h + (size_t) order[i] * (size_t) n_ff;
            for (size_t j = 0; j < (size_t) n_ff; ++j) { masks[i * ng + j / 32] |= (uint32_t) (row[j] != 0.0f) << (j % 32); }
        }
        for (size_t b = 0, e = 0; b < order.size(); b = e) {
            while (e < order.size() && ids[order[e]] == ids[order[b]]) { ++e; }
            for (int m = 0; m < N_M; ++m) {
                for (size_t i = b; i + M[m] <= e; i += M[m]) {
                    std::fill(any.begin(), any.end(), 0u);
                    for (size_t k = 0; k < M[m] * ng; ++k) { any[k % ng] |= masks[i * ng + k]; }
                    uint64_t nz = 0;
                    for (uint32_t x : any) {
                        nz               += std::bitset<32>(x).count();
                        l.win[m].groups  += x != 0;
                        l.win[m].planes  += std::bitset<16>((x | x >> 16) & 0xffff).count();
                    }
                    l.win[m].n++;
                    l.win[m].zeros += (uint64_t) n_ff - nz;
                    if (m == 0) {
                        l.n_ff += (uint64_t) n_ff;
                        l.bins[((uint64_t) n_ff - nz) * 100 / (uint64_t) n_ff]++;
                    }
                }
            }
        }
    }

    // zero fraction and measured fraction of view bytes read for windows of M[m] rows, NAN without data
    static double zeros(const layer & l, int m) { return l.win[m].n ? (double) l.win[m].zeros / width(l) / (double) l.win[m].n : NAN; }
    static double kept(const layer & l, int m) {
        return l.win[m].n ? (double) (l.win[m].groups + l.win[m].planes) / (width(l) / 32 * 17) / (double) l.win[m].n : NAN;
    }

    std::string report() const {
        std::string res;
        char buf[256];
        for (int p = 0; p < 2; ++p) {
            layer all;
            res += p ? "prefill graphs (more than 16 tokens)\n" : "decode graphs (at most 16 tokens)\n";
            res += "layer     rows     s_l  p10  p50  p90    dead    r(s)  r_meas |  zero in all of M rows: M=2     M=3     M=4     M=8\n";
            const auto line = [&](const char * name, const layer & l) {
                const uint64_t rows = l.win[0].n;
                int pct[3] = {};
                uint64_t sum = 0;
                for (int b = 0, q = 0; b <= 100; ++b) {
                    sum += l.bins[b];
                    for (static constexpr uint64_t Q[] = { 10, 50, 90 }; q < 3 && sum * 100 >= rows * Q[q]; ++q) { pct[q] = b; }
                }
                const double s = zeros(l, 0);
                snprintf(buf, sizeof(buf), "%5s %8llu  %.4f  %3d  %3d  %3d  %.4f  %.4f  %.4f | %27.4f  %.4f  %.4f  %.4f\n",
                    name, (unsigned long long) rows, s, pct[0], pct[1], pct[2], (double) l.bins[100] / (double) rows,
                    kept_bytes(s), kept(l, 0), zeros(l, 1), zeros(l, 2), zeros(l, 3), zeros(l, 4));
                res += buf;
            };
            for (size_t il = 0; il < layers[p].size(); ++il) {
                const layer & l = layers[p][il];
                if (l.win[0].n == 0) { continue; }
                line(std::to_string(il).c_str(), l);
                all.n_ff += l.n_ff;
                for (size_t b = 0; b < l.bins.size(); ++b) { all.bins[b] += l.bins[b]; }
                for (int m = 0; m < N_M; ++m) {
                    all.win[m].n      += l.win[m].n;
                    all.win[m].zeros  += l.win[m].zeros;
                    all.win[m].groups += l.win[m].groups;
                    all.win[m].planes += l.win[m].planes;
                }
            }
            if (all.win[0].n == 0) { res += "  no data\n"; continue; }
            line("all", all);
            for (int m = 0; m < N_M; ++m) {
                snprintf(buf, sizeof(buf), "  M=%d: %llu windows, zero in all %.4f (independent rows would give %.4f), view bytes read %.4f\n",
                    M[m], (unsigned long long) all.win[m].n, zeros(all, m), std::pow(zeros(all, 0), M[m]), kept(all, m));
                res += buf;
            }
        }
        return res;
    }

private:
    static double width(const layer & l) { return (double) l.n_ff / (double) l.win[0].n; }
};

// n is a multiple of 32. Input and output use the GGML block layouts.
void chonk_q8_1_quantize_row(const float * x, void * dst, int64_t n);
float chonk_mxfp4_q8_1_dot(const void * weights, const void * input, int64_t n);

// ---- Adaptive MTP drafts ----

namespace chonk_dmtp {

static constexpr int32_t MAX_ADAPTIVE_N   = 5;
static constexpr int32_t MAX_SUFFIX_DRAFT = 23; // anchor + 23 = 24 <= mmq-few 24-col max

inline int32_t parse_cap(const char * env, int32_t on_default, int32_t min_v, int32_t max_v) {
    if (!env || !*env || std::strcmp(env, "0") == 0) return 0;
    if (std::strcmp(env, "1") == 0) return on_default;
    int32_t v = 0;
    const auto * end = env + std::strlen(env);
    const auto r = std::from_chars(env, end, v);
    return (r.ec == std::errc() && r.ptr == end && v >= min_v) ? std::min(v, max_v) : 0;
}

inline int32_t adaptive_n_max(const char * env) {
    return parse_cap(env, MAX_ADAPTIVE_N, 2, MAX_ADAPTIVE_N);
}

inline int32_t suffix_extend_cap(const char * env) {
    return parse_cap(env, MAX_SUFFIX_DRAFT, 1, MAX_SUFFIX_DRAFT);
}

// What the adaptive MTP tail needs from the model and the request.
struct mtp_tail_caps {
    bool single_nextn     = false; // one MTP layer
    bool can_rollback     = false; // the target can take back a rejected draft
    bool single_seq       = false;
    bool greedy           = false; // no rejection sampling and no synthesized drafts
    bool arch_allowlisted = false;
    bool opt_in           = false; // allowlisted through the environment, not measured yet

    bool enabled() const {
        return single_nextn && greedy && arch_allowlisted && (!opt_in || (single_seq && can_rollback));
    }
};

// nemochonk is always on. qwen35moe (Ornith-1.5) needs one of CHONK_SUFFIX_EXTEND_MTP, CHONK_MTP_ADAPTIVE_N or
// CHONK_SUFFIX_ADAPTIVE_W=1, whose values are passed here.
inline mtp_tail_caps mtp_tail_arch(const char * arch, const char * suffix_extend, const char * adaptive_n, const char * adaptive_w) {
    mtp_tail_caps caps;
    if (!arch) return caps;
    caps.opt_in = std::strcmp(arch, "qwen35moe") == 0;
    caps.arch_allowlisted = std::strcmp(arch, "nemochonk") == 0 || (caps.opt_in &&
            (suffix_extend_cap(suffix_extend) > 0 || adaptive_n_max(adaptive_n) > 0 ||
             (adaptive_w && std::strcmp(adaptive_w, "1") == 0)));
    return caps;
}

inline float adaptive_p_min(const char * env, float fallback = 0.55f) {
    if (!env || !*env) return fallback;
    char * end = nullptr;
    const float v = std::strtof(env, &end);
    return (end != env && *end == '\0' && std::isfinite(v)) ? std::clamp(v, 0.0f, 1.0f) : fallback;
}

inline bool should_chain(int depth, int cap, float p_top1, float cum_p, float p_min, float cum_p_min = 0.20f) {
    return depth < cap && std::isfinite(p_top1) && std::isfinite(cum_p) && p_top1 >= p_min && cum_p >= cum_p_min;
}

inline int32_t resolve_tail_cap(int32_t n_parallel, int32_t cap, int32_t dp_n_max, int32_t rs_seq, int32_t graph_limit,
        int32_t ceiling = MAX_SUFFIX_DRAFT) {
    if (n_parallel != 1 || cap <= 0) return 0;
    int32_t out = std::min(cap, ceiling);
    if (dp_n_max > 0) out = std::min(out, dp_n_max);
    if (rs_seq > 0) out = std::min(out, rs_seq);
    if (graph_limit > 0) out = std::min(out, graph_limit - 1);
    return std::max<int32_t>(0, out);
}

// Newest first. Ignore prefix tokens and refresh duplicates without losing a slot.
template<size_t N>
inline void remember(int32_t (&ids)[N], int32_t id) {
    if (id < 32768) return;
    auto * end = std::find(ids, ids+N, id);
    if (end == ids+N) --end;
    std::move_backward(ids, end, end+1);
    ids[0] = id;
}

template<size_t N>
inline void seed_recent(int32_t (&ids)[N], const std::vector<int32_t> * prompt, int32_t last) {
    std::fill_n(ids, N, -1);
    size_t n = 0;
    if (last >= 32768) ids[n++] = last;
    if (!prompt) return;
    for (auto it = prompt->rbegin(); it != prompt->rend() && n < N; ++it) {
        if (*it >= 32768 && std::find(ids, ids+n, *it) == ids+n) ids[n++] = *it;
    }
}

// Normalized costs: one target decode, marginal verify row, one draft pass.
// Compare expected accepted prefix + bonus per unit time, including sunk work.
inline int best_k(int depth, int cap, float p, float cumulative, float reward, float draft = 0.04f, float verify = 0.12f) {
    int best = depth;
    float survival = cumulative;
    float rate = reward / (1 + depth*(draft + verify));
    for (int k = depth + 1; k <= cap; ++k) {
        survival *= p;
        if (survival < 0.20f) break;
        reward += survival;
        const float next = reward / (1 + k*(draft + verify));
        if (next > rate) {
            best = k;
            rate = next;
        }
    }
    return best;
}

inline bool keep(int depth, int minimum, float p, float threshold) {
    return p >= 0.20f && (depth < minimum || p >= threshold);
}

inline uint32_t hot_count(const char * value, uint32_t total) {
    if (!value || !*value) return 0;
    uint32_t n = 64;
    if (std::strcmp(value, "auto")) {
        const auto end = value + std::strlen(value);
        const auto parsed = std::from_chars(value, end, n);
        if (parsed.ec != std::errc() || parsed.ptr != end || n > total) {
            throw std::invalid_argument("CHONK_PARTIAL_MTP_HOT must be auto or 0..expert_count");
        }
    }
    return n < total ? n : 0;
}

inline std::vector<size_t> rank_hot(const std::vector<float> & scores, size_t n) {
    if (n > scores.size() || !std::all_of(scores.begin(), scores.end(), [](float f) { return std::isfinite(f); })) {
        throw std::invalid_argument("invalid MTP expert scores");
    }
    std::vector<size_t> ids(scores.size());
    std::iota(ids.begin(), ids.end(), size_t(0));
    std::stable_sort(ids.begin(), ids.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
    ids.resize(n);
    return ids;
}

inline size_t saved_bytes(size_t total, size_t hot, size_t up, size_t down) {
    return (total - hot)*(up + down);
}

} // namespace chonk_dmtp

// ---- MTP suffix extension ----

namespace chonk_dmtp {

inline bool cold_enabled(const char * env) {
    return env && std::strcmp(env, "1") == 0;
}

// Prices are relative to one target decode. These are starting assumptions, not GPU measurements.
inline float verify_slope(const char * env) {
    if (!env || !*env) return 0.35f;
    char * end = nullptr;
    const float rho = std::strtof(env, &end);
    return end != env && !*end && rho >= 0 && rho <= 1 ? rho : 0.35f;
}

// Input and output exclude the seed. Never pad a prefix with unverified rows.
inline int cold_bucket(int k) {
    return k >= 7 ? 7 : k >= 5 ? 5 : k >= 3 ? 3 : k >= 2 ? 2 : 0;
}

struct cold_policy {
    float rho = 0.35f;
    float acceptance = 1.0f;
    int pending = 0;

    int limit() const { return rho >= 0.25f ? 3 : 5; }
    float cutoff() const { return rho >= 0.25f ? 0.35f : 0.20f; }

    bool extend(int depth, int cap, float p, float survival, float reward) const {
        if (!std::isfinite(p) || p < cutoff() || p > 1 || depth >= cap) return false;
        // Depth one cannot be verified alone. Compare only reachable verify widths.
        const float next_p = p * (0.5f + 0.5f * acceptance);
        const float price = rho + 0.04f;
        const int stop = cold_bucket(depth);
        const float stop_reward = stop == depth ? reward : reward - survival;
        const float rate = stop_reward / (1 + rho * stop + 0.04f * depth);
        for (int k = depth + 1; k <= cap; ++k) {
            survival *= next_p;
            if (survival < cutoff()) break;
            reward += survival;
            if (cold_bucket(k) == k && reward > rate * (1 + price * k)) return true;
        }
        return false;
    }

    void observe(int kept) {
        if (pending > 0) {
            acceptance += 0.125f * (float(std::clamp(kept, 0, pending)) / pending - acceptance);
            pending = 0;
        }
    }
};

} // namespace chonk_dmtp

// ---- Cold-miss CPU cap ----

namespace chonk_hetero {

static constexpr int32_t START_CAP    = 4;  // the static cap without CHONK_HETERO_MOE
static constexpr int32_t DEFAULT_MAX  = 16; // ceiling, unless LLAMA_CHONK_CPU_COLD_MAX_PER_LAYER is set
static constexpr float   MAX_CRF      = 2.0f; // re-use gate, unless LLAMA_CHONK_CPU_COLD_MAX_CRF is set. The 1.25 of the static split
                                             // copies a singleton that missed once in the last 256 tokens, 2 waits for another miss
static constexpr int32_t PROBE_GRAPHS = 64; // a layer with cap 0 gets no timings, so it tries one expert again

// The live cap of one layer. The CPU computes its misses while the device copies the others and computes the rest of
// the layer, so the layer ends with the slower side. The cap moves one expert to the CPU only if the CPU then still
// ends first, and back only if the device then still ends first. One move cannot trigger the opposite one.
class cap_control {
    static constexpr float alpha  = 0.25f;
    static constexpr float margin = 0.95f;
    static constexpr int   warmup = 4;

    float cpu = 0; // us from the request to the last CPU row
    float gpu = 0; // us from the request until the device needs the CPU rows
    float one = 0; // us of the CPU per expert
    int   n   = 0; // samples since the last change

    static float ewma(float avg, float x, bool first) {
        return first ? x : avg + alpha*(std::min(x, 2*avg + 50) - avg); // one stall does not move the cap
    }

public:
    // n_cpu experts took cpu_us, copying one more takes fill_us. Returns the new cap.
    int32_t observe(int32_t cap, int32_t cap_max, int32_t n_cpu, float cpu_us, float gpu_us, float fill_us) {
        if (n_cpu <= 0 || !(cpu_us > 0) || !(gpu_us >= 0) || !std::isfinite(cpu_us) || !std::isfinite(gpu_us)) {
            return cap;
        }
        const bool first = n == 0;
        cpu = ewma(cpu, cpu_us, first);
        gpu = ewma(gpu, gpu_us, first);
        one = ewma(one, cpu_us/n_cpu, first);
        if (++n < warmup) {
            return cap;
        }
        int32_t next = cap;
        if (cpu + one < margin*gpu) {
            if (n_cpu >= cap) { // else more misses would not get there anyway
                next = std::min(cap + 1, cap_max);
            }
        } else if (gpu + fill_us < margin*cpu) {
            next = std::max(cap - 1, 0);
        }
        if (next != cap) {
            n = 0;
        }
        return next;
    }

    float cpu_us() const { return cpu; }
    float gpu_us() const { return gpu; }
};

} // namespace chonk_hetero

// ---- Layout of the sparse ffn_down bank ----

// A flip rewrites the whole bank (tens of ms), and only ubatches of up to 4 tokens read the neuron-major layout.
struct chonk_sparse_layout {
    static constexpr int64_t MAX_TOKENS = 4;
    // small ubatches in a row before the bank is flipped to neuron-major, more than the one-token graphs of an MTP draft,
    // which come between two larger verify graphs
    static constexpr int32_t N_STREAK   = 16;

    int32_t streak = 0;

    // the layout for the next graph, of n_tokens tokens
    bool want(int64_t n_tokens, bool neuron_major) const {
        return n_tokens <= MAX_TOKENS && (neuron_major || streak + 1 >= N_STREAK);
    }
    // once per computed graph
    void tick(int64_t n_tokens) {
        streak = n_tokens <= MAX_TOKENS ? std::min(streak + 1, N_STREAK) : 0;
    }
};

// ---- Expert-aware speculation ----

namespace chonk_exspec {

constexpr int min_slots = 4;
constexpr int max_slots = 16;
constexpr int max_k = 3;
constexpr int max_rows = 64; // the caller passes the runtime limit (batch, ubatch, in-graph MoE window)
constexpr int snapshots = 32; // extra planes, live state is separate

inline bool requested(const char * flag) {
    return flag && std::strcmp(flag, "1") == 0;
}

inline bool enabled(const char * flag, int slots) {
    return slots >= min_slots && slots <= max_slots && requested(flag);
}

// CHONK_EXSPEC_FIXED_K: a draft length that does not depend on measured times. -1 if unset or invalid.
inline int parse_fixed_k(const char * value) {
    if (!value || !*value) return -1;
    char * end = nullptr;
    const long k = std::strtol(value, &end, 10);
    return *end || k < 0 || k > max_k ? -1 : int(k);
}

// Learn draft + verify latency on complete homogeneous waves, indexed by active slots and k.
struct table_tune {
    float acceptance[max_slots + 1] = {0, .85f, .85f, .85f, .85f, .85f, .85f, .85f, .85f,
                                          .85f, .85f, .85f, .85f, .85f, .85f, .85f, .85f};

    double latency[max_slots + 1][max_k + 1] = {};

    int fixed_k = -1; // >= 0: skip the tuning, only the limits below apply

    void sample(int active, int k, double us) {
        if (active < 1 || active > max_slots || k < 1 || k > max_k || !(us > 0)) return;
        double & mean = latency[active][k];
        mean = mean > 0 ? mean + .125 * (us - mean) : us;
    }

    void observe(int active, int k, int kept) {
        if (active < 1 || active > max_slots || k < 1 || k > max_k || kept < 0 || kept > k) return;
        float & a = acceptance[active];
        a += .125f * (float(kept)/k - a);
    }

    int cap(int active, int rs, int rows, int budget = snapshots) const {
        if (active < 1 || active > max_slots || rs < 1 || rows < active || budget < active) return 0;
        static constexpr float cost[][max_k] = {
            {1.15f, 1.30f, 1.45f}, {1.16f, 1.32f, 1.48f}, {1.18f, 1.36f, 1.54f}, {1.20f, 1.40f, 1.60f},
            {1.23f, 1.46f, 1.90f}, {1.26f, 1.52f, 2.05f}, {1.29f, 1.58f, 2.20f}, {1.32f, 1.64f, 2.35f},
            // not measured: the slope of the rows above
            {1.35f, 1.70f, 2.50f}, {1.38f, 1.76f, 2.65f}, {1.41f, 1.82f, 2.80f}, {1.44f, 1.88f, 2.95f},
            {1.47f, 1.94f, 3.10f}, {1.50f, 2.00f, 3.25f}, {1.53f, 2.06f, 3.40f}, {1.56f, 2.12f, 3.55f},
        };
        static_assert(sizeof(cost)/sizeof(cost[0]) == max_slots, "one row per active slot count");
        const int limit = std::min({max_k, rs, budget/active, std::min(rows, max_rows)/active - 1});
        if (fixed_k >= 0) return std::min(fixed_k, limit);
        // Start with relative priors, then fill missing cells before comparing measured times.
        const auto & times = latency[active];
        if (std::any_of(times + 1, times + limit + 1, [](double t) { return t > 0; })) {
            for (int k = 1; k <= limit; ++k) if (!times[k]) return k;
        }
        int best = 0;
        double rate = 0, reward = 1, survival = 1;
        for (int k = 1; k <= limit; ++k) {
            survival *= acceptance[active];
            reward += survival;
            const double next = reward / (times[k] ? times[k] : cost[active-1][k-1]);
            if (next > rate) {
                rate = next;
                best = k;
            }
        }
        return best;
    }
};

// Indexed by real slot ID. A missing slot (-1) is distinct from a seed-only decode (0).
using lengths = std::array<int, max_slots>;
struct wave {
    int end; // exclusive row offset
    int width; // seed + k
};

struct plan {
    std::array<int, max_slots> ids{};
    std::array<wave, max_slots> waves{};
    int active = 0;
    int count = 0;

    // False if a chunk of room rows at off is narrower than one sequence of its wave.
    bool fits(int off, int room) const {
        for (int i = 0; i < count; ++i) {
            if (waves[i].end > off) return room >= waves[i].width;
        }
        return true;
    }

    // A retry may split a wave between slots, never within one.
    int chunk(int off, int room) const {
        for (int i = 0; i < count; ++i) {
            const auto & w = waves[i];
            if (w.end <= off) continue;
            const int left = w.end - off;
            if (left % w.width || room < w.width) throw std::runtime_error("split speculative sequence");
            return std::min(left, room - room % w.width);
        }
        return room; // prompt rows
    }
};

inline plan schedule(const lengths & drafts, int rs, int rows, bool unified, int budget = snapshots) {
    plan out;
    int used = 0;
    for (int k : drafts) {
        if (k < -1 || k > max_k || k > rs) throw std::invalid_argument("invalid EXSpec rollback width");
    }
    for (int k = 0; k <= max_k; ++k) {
        int previous = -2;
        for (int id = 0; id < max_slots; ++id) {
            if (drafts[id] != k) continue;
            if (previous < 0 || (!unified && id != previous + 1)) ++out.count;
            previous = id;
            out.ids[out.active++] = id;
            used += k;
            out.waves[out.count-1] = {used + out.active, k + 1};
        }
    }
    // All rollback references can remain live until the next round. Charge every wave.
    if (used > budget || used + out.active > std::min(rows, max_rows)) {
        throw std::invalid_argument("EXSpec snapshot or row budget exceeded");
    }
    return out;
}

// A negative index means the entire sequence belongs to a later view.
inline int local_row(int first, int width, int off, int rows) {
    if (first >= off + rows) return -1;
    if (first < off || width <= 0 || width > rows - (first-off)) throw std::runtime_error("partial EXSpec view");
    return first - off;
}

// Rows must be a complete, contiguous prefix of one sequence. The correction is next round's seed.
template<class Rows>
inline int rollback(const Rows & rows, int first, int id, int seed_pos, int k, int kept, int rs) {
    if (first < 0 || k < 0 || k > rs || kept < 0 || kept > k || first >= int(rows.size()) - k) {
        throw std::runtime_error("invalid EXSpec rollback");
    }
    for (int j = 0; j <= k; ++j) {
        if (rows[first+j].seq_id != id || rows[first+j].pos[0] != seed_pos+j) {
            throw std::runtime_error("misaligned EXSpec rows");
        }
    }
    return k - kept;
}

} // namespace chonk_exspec

// ---- Multi-user serving ----

// Shared multi-user / multi-agent serving policy for -np 8/16/32.
// Header-only C++17 so unit tests can check RS sizing, split policy, expert
// union, and MMID dispatch without a GPU or a loaded model.

inline bool chonk_env_flag_default_on(const char * name) {
    const char * env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return !(env[0] == '0' && env[1] == '\0');
}

inline bool chonk_multiuser_coalesce_enabled() {
    return chonk_env_flag_default_on("LLAMA_CHONK_MULTI_SLOT");
}

inline int32_t chonk_env_i32(const char * name, int32_t fallback) {
    const char * env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return fallback;
    }
    char * end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0') {
        return fallback;
    }
    return (int32_t) v;
}

// Dense snapshots avoid synchronous GDP recovery for small drafts.
inline bool chonk_strided_rollback_window(uint32_t n_rs_seq) {
    return n_rs_seq > 4 && n_rs_seq < 64;
}

// Extra recurrent snapshot rows, not counting the live state plane.
inline uint32_t chonk_rs_snapshot_slots(uint32_t n_seq_max, uint32_t n_rs_seq) {
    return n_seq_max * n_rs_seq;
}

inline uint32_t chonk_rs_rows(uint32_t mem_size, uint32_t n_rs_seq, bool rs_replay) {
    return mem_size * (rs_replay ? 1u : 1u + n_rs_seq);
}

// True when seq/idx land inside the dense RS table of `mem_size` cells.
inline bool chonk_rs_index_ok(uint32_t seq, uint32_t idx, uint32_t n_seq_max,
        uint32_t n_rs_seq, uint32_t mem_size) {
    if (n_seq_max == 0 || mem_size == 0 || seq >= n_seq_max || idx > n_rs_seq) {
        return false;
    }
    const uint32_t rows = chonk_rs_rows(mem_size, n_rs_seq, false);
    const uint32_t row  = idx * mem_size + std::min(seq, mem_size - 1);
    return row < rows;
}

// Clamp recurrent rollback snapshots for multi-sequence serving.
// n_seq_max > 1 already caps W at 2. At -np 16/32 that still doubles VRAM
// versus one snapshot, so cap W at 1. Plain serving keeps n_rs_seq == 0.
inline uint32_t chonk_clamp_n_rs_seq(uint32_t n_seq_max, uint32_t n_rs_seq, bool plain_serving) {
    if (n_rs_seq == 0) {
        return 0;
    }
    const int32_t env_max = chonk_env_i32("LLAMA_CHONK_RS_SEQ_MAX", -1);
    if (env_max >= 0) {
        return std::min(n_rs_seq, (uint32_t) env_max);
    }
    if (n_seq_max >= 16 || (plain_serving && n_seq_max > 1)) {
        return std::min(n_rs_seq, 1u);
    }
    if (n_seq_max > 1 && n_rs_seq > 2) {
        return 2;
    }
    return n_rs_seq;
}

// Non-unified KV caches slice contiguous stream ranges [s0..s1] and require
// ascending contiguous slot ids per ubatch (sequential = true). Unified KV
// (-kvu) merges arbitrary non-consecutive slots into one wave safely.
inline bool chonk_multiuser_sequential_split(bool unified, uint32_t n_seq_max) {
    (void) n_seq_max;
    return !unified;
}

// Use the same window before draft model loading and when building the MoE cache.
inline int32_t chonk_configured_graph_rows() {
    const char * env = std::getenv("LLAMA_MOE_CACHE_MAX_IN_GRAPH");
    char * end = nullptr;
    const long rows = env ? std::strtol(env, &end, 10) : 0;
    return rows > 0 && *end == '\0' ? int32_t(std::min(rows, 64L)) : 32;
}

// Keep a merged decode/verify ubatch inside the in-graph MoE cache window.
inline int32_t chonk_multiuser_draft_cap(int32_t n_parallel, int32_t n_draft, int32_t max_in_graph = 32) {
    if (n_draft < 0) {
        n_draft = 0;
    }
    if (!chonk_multiuser_coalesce_enabled() || n_parallel < 8 || max_in_graph <= 0) {
        return n_draft;
    }
    const int32_t per_slot = std::max(1, max_in_graph / n_parallel);
    return std::min(n_draft, std::max(0, per_slot - 1));
}

// Rows that share the batch with a verify wave: pending replays, and the pending prompts while the whole
// batch can still fit in the window. A longer prompt leaves the window at any draft length.
inline int32_t chonk_multiuser_shared_rows(int32_t rows, int32_t active, int32_t replay, int64_t prompt) {
    return active + replay + prompt <= rows ? int32_t(replay + prompt) : replay;
}

// Drafts per active slot that keep a verify wave within rows, the smallest of the batch, the ubatch and
// the in-graph MoE window. n_rs_seq is the number of recurrent snapshots, -1 if rollback does not use them.
// Note: 0 means no draft. The drafters read n_max == 0 as unlimited, so never pass it on.
inline int32_t chonk_multiuser_wave_cap(int32_t rows, int32_t active, int32_t shared, int32_t n_rs_seq) {
    if (active <= 0) {
        return 0;
    }
    const int32_t cap = std::max(0, (rows - shared) / active - 1);
    return n_rs_seq >= 0 ? std::min(cap, n_rs_seq) : cap;
}

// Cut a draft, and its candidates if there are any, to cap tokens.
template<class Draft, class Candidates>
inline void chonk_multiuser_truncate(Draft & draft, Candidates & candidates, size_t cap) {
    if (draft.size() > cap) {
        draft.resize(cap);
    }
    if (candidates.size() > cap) {
        candidates.resize(cap);
    }
}

// Several slots with bounded recurrent rollback (n_rs_seq > 0): a draft beyond the rollback depth needs a full checkpoint
// per slot, so the draft stays within the depth.
inline int32_t chonk_multiuser_rs_draft_cap(int32_t n_parallel, int32_t n_draft, uint32_t n_rs_seq) {
    if (n_parallel <= 1 || n_rs_seq == 0) {
        return n_draft;
    }
    return std::min(n_draft, (int32_t) n_rs_seq);
}

inline uint32_t chonk_multiuser_decode_width(uint32_t n_parallel, uint32_t n_draft) {
    return n_parallel * (1u + n_draft);
}

inline bool chonk_moe_in_graph_ok(int64_t n_tokens, int64_t max_in_graph,
        int64_t n_slots, int64_t n_expert_used, int64_t n_expert) {
    if (n_tokens < 1 || max_in_graph < 1 || n_tokens > max_in_graph) {
        return false;
    }
    if (n_expert_used <= 0) {
        return false;
    }
    const int64_t need = std::min(n_tokens * n_expert_used, n_expert > 0 ? n_expert : n_tokens * n_expert_used);
    return n_slots >= need;
}

// Borrow stays available at -np 8/16/32 when the cache can look up that width.
inline uint32_t chonk_moe_borrow_width(uint32_t limit, uint32_t seqs, uint32_t ubatch, uint32_t supported) {
    if (seqs == 0 || limit == 0) {
        return 0;
    }
    if (seqs > limit) {
        const bool wide_np = seqs == 8 || seqs == 16 || seqs == 32 || seqs == 64;
        if (!(wide_np && supported >= seqs && seqs <= 64)) {
            if (limit != 31 || (seqs != 32 && seqs != 64) || supported < seqs) {
                return 0;
            }
        }
        limit = seqs;
    }
    return ubatch > limit ? limit : 0;
}

// Unique experts across every slot of a merged ubatch. Misses upload once.
inline size_t chonk_expert_union(const int32_t * ids, size_t n_ids, int32_t n_expert,
        int32_t * out, size_t out_cap) {
    if (ids == nullptr || out == nullptr || n_expert <= 0) {
        return 0;
    }
    std::vector<uint8_t> seen((size_t) n_expert, 0);
    size_t n = 0;
    for (size_t i = 0; i < n_ids; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert || seen[(size_t) e]) {
            continue;
        }
        seen[(size_t) e] = 1;
        if (n < out_cap) {
            out[n] = e;
        }
        ++n;
    }
    return n;
}

enum chonk_mmid_kernel {
    CHONK_MMID_NONE = 0,
    CHONK_MMID_MMVQ,
    CHONK_MMID_MMQ_FEW,
    CHONK_MMID_MMQ,
    CHONK_MMID_M131,
};

// Host-side mirror of mm.cu MUL_MAT_ID dispatch at serving widths.
// mmq-few covers 2..24 columns. M=32 uses mmq, or m131 on sm_120a at M>=16.
inline chonk_mmid_kernel chonk_mmid_dispatch(int32_t ncols, int32_t cc, bool sm120a_tc) {
    if (ncols <= 0) {
        return CHONK_MMID_NONE;
    }
    if (sm120a_tc && cc == 1200 && ncols >= 16 && ncols <= 4096) {
        return CHONK_MMID_M131;
    }
    if (ncols <= 2) {
        return CHONK_MMID_MMVQ;
    }
    if (ncols <= 24) {
        return CHONK_MMID_MMQ_FEW;
    }
    return CHONK_MMID_MMQ;
}
