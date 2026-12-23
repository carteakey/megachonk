#pragma once
#include <array>
#include <bitset>
#include <cstdint>
#include <stdexcept>

namespace chonk_bevy {
using Bits = std::uint64_t;
constexpr int max_rows = 64, max_layers = 64;

// Adapter inputs must describe the effective engine settings after overrides.
struct Policy {
    bool target_only, independent_decode, unbiased, no_pruning, stable_math, pins_reserved;
    bool eligible(int rows, int graph_limit) const {
        return target_only && independent_decode && unbiased && no_pruning &&
               stable_math && pins_reserved && rows >= 2 && rows <= max_rows && rows <= graph_limit;
    }
};

// Portable C++17, no ISA requirement.
inline int count(Bits v) {
    return int(std::bitset<64>(v).count());
}

template<int Words> struct ExpertMask {
    static_assert(Words >= 2 && Words <= 8);
    Bits w[Words]{};
    void add(int id) {
        if (unsigned(id) >= Words*64) throw std::out_of_range("expert");
        w[id / 64] |= Bits(1) << (id % 64);
    }
    bool has(int id) const {
        return unsigned(id) < Words*64 && (w[id / 64] & (Bits(1) << (id % 64))) != 0;
    }
    int size() const {
        int n = 0;
        for (auto x : w) n += count(x);
        return n;
    }
    int overlap(const ExpertMask& b) const {
        int n = 0;
        for (int i = 0; i < Words; ++i) n += count(w[i] & b.w[i]);
        return n;
    }
    template<int N> void merge(const ExpertMask<N>& b) {
        static_assert(N <= Words);
        for (int i = 0; i < N; ++i) w[i] |= b.w[i];
    }
    template<int N> void remove(const ExpertMask<N>& b) {
        static_assert(N >= Words);
        for (int i = 0; i < Words; ++i) w[i] &= ~b.w[i];
    }
};

using Mask = ExpertMask<8>;
template<int Words> struct Row { ExpertMask<Words> cold, recent; };
using Demand = Row<8>;
using Routes = std::array<Demand, max_rows>;
// Borrow immutable published rows from a ring instead of copying every mask.
template<int Words> struct View {
    const Row<Words>* slot[max_rows]{};
    const Row<Words>& operator[](int r) const { return *slot[r]; }
};
struct Group {
    int n = 0;
    unsigned char id[max_rows]{};
    void push(int r) { id[n++] = static_cast<unsigned char>(r); }
};
using Pair = std::array<Group, 2>;

// All rows are at one newly gated layer. Historical overlap breaks placement ties
// only when nobody is ready. For equal top-k it orders pairs exactly like Jaccard.
template<class Rows>
inline Pair cluster(const Rows& rows, int n, const Mask* resident = nullptr, bool affinity = true) {
    if (n < 1 || n > max_rows) throw std::invalid_argument("width");
    Pair p{};
    int seed = 0, fewest = 513;
    for (int r = 0; r < n; ++r) {
        auto missing = rows[r].cold;
        if (resident) missing.remove(*resident);
        const int m = missing.size();
        if (m < fewest) { seed = r; fewest = m; }
        p[m != 0].push(r);
    }
    if (!fewest) return p;
    // Counting sort, stable row order within a score. Force seed into A.
    int head[513]{}, next[max_rows]{};
    int high = 0;
    for (int r = n - 1; r >= 0; --r) if (r != seed) {
        const int s = affinity ? rows[seed].recent.overlap(rows[r].recent) : 0;
        if (s > high) high = s;
        next[r] = head[s];
        head[s] = r + 1;
    }
    p[1].n = 0;
    p[0].push(seed);
    for (int s = high; s >= 0; --s)
        for (int i = head[s]; i; i = next[i - 1])
            p[p[0].n >= (n + 1) / 2].push(i - 1);
    return p;
}

enum class Op { copy, compute };
struct Ticket {
    Bits serial = 0;
    int lane = 0, layer = 0;
    Op op = Op::copy;
};
struct Command {
    Ticket ticket;
    Group group;
    Mask fetch;
};

// Single owner. One step at a time. Deliver a ticket only on successful
// completion of its actual event. Routes remain stable until compute completes.
class Scheduler {
    struct Lane {
        Group group;
        int layer = 0;
        Ticket active;
        Mask pending;
        int misses = -1;
    } lane[2]{};
    Mask pinned[max_layers]{};
    int width = 0, depth = 0, limit = 0, joined = -1;
    bool affinity = true;
    Bits serial = 0;

public:
    bool done() const { return lane[0].layer == depth && lane[1].layer == depth; }
    int progress(int k) const { return lane[k].layer; } // k in {0,1}
    void begin(int n, int layers, int max_wait_rounds = 2, bool use_affinity = true) {
        if (!done()) throw std::logic_error("step still live");
        if (n < 1 || n > max_rows || layers < 1 || layers > max_layers || max_wait_rounds < 1)
            throw std::invalid_argument("shape or lead");
        width = n;
        depth = layers;
        limit = max_wait_rounds;
        affinity = use_affinity;
        joined = -1;
        lane[0] = lane[1] = Lane{};
        for (int i = 0; i < depth; ++i) pinned[i] = Mask{};
    }

    // Poll both resources at every completion. False means wait for an event
    // or try the other resource. A copy never publishes on submission.
    template<class Rows>
    bool issue(Op op, const Rows& rows, Command& out) {
        if (done()) return false;
        for (const auto& l : lane) if (l.active.serial && l.active.op == op) return false;
        if (lane[0].layer == lane[1].layer && joined != lane[0].layer &&
            !lane[0].active.serial && !lane[1].active.serial) {
            joined = lane[0].layer;
            const Pair p = cluster(rows, width, &pinned[joined], affinity);
            for (int k = 0; k < 2; ++k) {
                lane[k].group = p[k];
                lane[k].misses = -1;
            }
        }
        int best = -1, cost = 513;
        for (int k = 0; k < 2; ++k) {
            Lane& l = lane[k];
            if (!l.group.n || l.active.serial || l.layer == depth) continue;
            // Bound completed work. A revealed fill at the frontier can still
            // overlap the laggard's compute without advancing a request.
            if (op == Op::compute && lane[1-k].group.n && l.layer - lane[1-k].layer >= limit)
                continue;
            if (l.misses < 0) {
                Mask m;
                for (int i = 0; i < l.group.n; ++i) m.merge(rows[l.group.id[i]].cold);
                m.remove(pinned[l.layer]);
                l.pending = m;
                l.misses = m.size();
            }
            const int c = l.misses;
            if ((op == Op::copy) != (c != 0)) continue;
            if (best < 0 || l.layer < lane[best].layer ||
                (l.layer == lane[best].layer && c < cost)) {
                best = k; cost = c;
            }
        }
        if (best < 0) return false;
        Lane& l = lane[best];
        l.active = Ticket{++serial, best, l.layer, op};
        out = Command{l.active, l.group, l.pending};
        return true;
    }

    bool complete(Ticket t) {
        if (!t.serial || unsigned(t.lane) > 1) return false;
        Lane& l = lane[t.lane];
        if (t.serial != l.active.serial || t.layer != l.layer || t.op != l.active.op)
            return false;
        Lane& sibling = lane[1-t.lane];
        if (t.op == Op::copy) {
            pinned[l.layer].merge(l.pending);
            if (sibling.layer == l.layer && sibling.misses > 0) {
                sibling.pending.remove(l.pending);
                sibling.misses = sibling.pending.size();
            }
            l.pending = Mask{};
            l.misses = 0;
        } else {
            ++l.layer;
            l.misses = -1;
            if (!sibling.group.n) sibling.layer = l.layer;
        }
        l.active = Ticket{};
        return true;
    }
    Scheduler() = default;
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;
};
} // namespace chonk_bevy
