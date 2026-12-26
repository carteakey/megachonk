#pragma once

// Phase-pure waves (CHONK_PHASE_PURE_WAVES=1): a server step decodes either the generating slots (a D wave, at most 64
// rows) or prompt rows (a P wave), never a prompt chunk behind the decode rows. An ubatch of 65 to 127 rows is too wide
// for the expert lookup within the graph and too narrow for the bulk prefill, so no wave emits one.
//
// Only the policy is here, without a model or a clock, see tests/chonk/test-chonk-core.cpp.

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <map>
#include <vector>

namespace server_chonk {

struct wave_limits {
    int     decode_rows  = 64;      // rows of a D wave
    int     reserve_rows = 8;       // of these, kept for short prompts while any wait
    int     short_prompt = 512;     // tokens left
    int     max_skip     = 2;       // consecutive D waves that can leave out a runnable slot
    double  prefill_part = 0.35;    // of the wall time while slots generate
    int64_t ttft_us      = 2000000; // a prompt that waited longer can exceed the prefill budget
    int64_t window_us    = 4000000; // memory of the budget
    int64_t age_tokens   = 4096;    // tokens of priority per second of waiting
    int     prefill_rows = 2048;    // most rows of a P wave, the batch size of the server
};

// one slot with work to do
struct wave_slot {
    int     id        = -1;
    int64_t task      = -1;
    bool    decode    = false;
    int     rows      = 1; // of a D wave: the sampled token and the draft tokens that must be replayed
    int     remaining = 0; // prompt tokens left
};

enum class wave_kind { idle, decode, prefill, mixed };

inline const char * wave_name(wave_kind kind) {
    switch (kind) {
        case wave_kind::decode:  return "decode";
        case wave_kind::prefill: return "prefill";
        case wave_kind::mixed:   return "mixed";
        default:                 return "idle";
    }
}

struct wave_plan {
    wave_kind        kind = wave_kind::idle;
    std::vector<int> decode;      // slots of a D wave
    std::vector<int> prompts;     // P wave: prompts by priority. D wave: short prompts that can add one row each
    int              draft_cap = -1; // D wave: draft tokens per slot that keep it within its rows
    bool             contested = false; // slots generate and prompts wait, so the default scheduler would mix them
    bool             overdue   = false; // P wave beyond the budget, for a prompt that waited too long
};

struct wave_counters {
    uint64_t  decode        = 0;
    uint64_t  prefill       = 0;
    uint64_t  mixed         = 0;
    uint64_t  mixed_avoided = 0;
    uint64_t  overdue       = 0;
    uint64_t  decode_rows   = 0;
    uint64_t  prefill_rows  = 0;
    uint64_t  trickle_rows  = 0;
    int       max_skip      = 0;
    int64_t   decode_us     = 0;
    int64_t   prefill_us    = 0;
    wave_kind last          = wave_kind::idle;
    int       last_rows     = 0;
};

inline bool wave_dead_zone(int rows) {
    return rows > 64 && rows < 128;
}

// The prompt rows to decode now, of n available ones that are cut into ubatches of n_ubatch rows.
// The rows of a last ubatch in the dead zone are left for later, or cut to 64 if there is nothing else.
inline int wave_prompt_rows(int n, int n_ubatch) {
    if (n <= 0 || n_ubatch <= 0) {
        return 0;
    }
    if (n >= n_ubatch && wave_dead_zone(n_ubatch)) {
        return std::min(n, 64);
    }
    const int rest = n % n_ubatch;
    if (!wave_dead_zone(rest)) {
        return n;
    }
    return n > rest ? n - rest : 64;
}

// Another prompt can join a P wave only with as many rows as the others: ubatches have equal rows per sequence.
inline bool wave_can_pack(int n_prompts, int rows, int n_ubatch) {
    const int64_t total = int64_t(n_prompts + 1)*rows;
    return rows > 0 && total <= n_ubatch && !wave_dead_zone((int) total);
}

class wave_policy {
public:
    explicit wave_policy(wave_limits limits = {}) : limits(limits) {}

    // Call once per step with every slot that has work, now_us is monotonic.
    wave_plan plan(const std::vector<wave_slot> & slots, int64_t now_us) {
        track(slots, now_us);

        std::vector<const wave_slot *> decode, prompts;
        for (const auto & s : slots) {
            (s.decode ? decode : prompts).push_back(&s);
        }
        // shortest remaining work first, every second of waiting counts as age_tokens tokens less
        std::stable_sort(prompts.begin(), prompts.end(), [&](const wave_slot * a, const wave_slot * b) {
            return score(*a, now_us) < score(*b, now_us);
        });

        wave_plan res;
        res.contested = !decode.empty() && !prompts.empty();
        if (!prompts.empty() && (decode.empty() || pick_prefill(prompts, now_us, res.overdue))) {
            res.kind = wave_kind::prefill;
            for (const auto * p : prompts) {
                res.prompts.push_back(p->id);
            }
        } else if (!decode.empty()) {
            res.kind = wave_kind::decode;
            pick_decode(decode, prompts, res);
        }
        after_decode = res.kind == wave_kind::decode;
        counters.mixed_avoided += res.contested;
        counters.overdue       += res.overdue;
        return res;
    }

    // Call after each step, also of the default scheduler. The budget only counts the time when slots could generate.
    void record(wave_kind kind, int decode_rows, int prompt_rows, int64_t us, bool contested) {
        counters.last      = kind;
        counters.last_rows = decode_rows + prompt_rows;
        if (kind == wave_kind::idle) {
            return;
        }
        counters.decode_rows  += decode_rows;
        counters.prefill_rows += prompt_rows;
        if (kind == wave_kind::mixed) {
            counters.mixed++;
        } else if (kind == wave_kind::decode) {
            counters.decode++;
            counters.decode_us    += us;
            counters.trickle_rows += prompt_rows;
            window_decode         += us;
        } else {
            counters.prefill++;
            counters.prefill_us += us;
            double & cost = costs[size_class(prompt_rows)];
            cost = cost > 0 ? 0.75*cost + 0.25*us : us;
            if (contested) {
                window_prefill += us;
            }
        }
        const double sum = window_decode + window_prefill;
        if (sum > limits.window_us) {
            window_decode  *= limits.window_us/sum;
            window_prefill *= limits.window_us/sum;
        }
    }

    // part of the recent wall time that prompts took from generating slots
    double prefill_part() const {
        const double sum = window_decode + window_prefill;
        return sum > 0 ? window_prefill/sum : 0;
    }

    const wave_limits & get_limits() const { return limits; }

    wave_counters counters;

private:
    struct state {
        int64_t task   = -1;
        bool    decode = false;
        int64_t since  = 0; // the prompt waits since then
        int     skip   = 0; // consecutive D waves without the slot
        bool    seen   = false;
    };

    wave_limits          limits;
    std::map<int, state> states;
    std::array<double, 32> costs = {}; // wall time of a P wave by the log2 of its rows, 0 if unknown
    double window_decode  = 0;
    double window_prefill = 0;
    bool   after_decode   = true; // the last contested step was not a P wave

    static size_t size_class(int rows) {
        size_t res = 0;
        while (rows >>= 1) {
            res++;
        }
        return res;
    }

    double score(const wave_slot & s, int64_t now_us) const {
        return s.remaining - double(limits.age_tokens)*(now_us - states.at(s.id).since)/1e6;
    }

    void track(const std::vector<wave_slot> & slots, int64_t now_us) {
        for (auto & it : states) {
            it.second.seen = false;
        }
        for (const auto & s : slots) {
            auto & st = states[s.id];
            if (st.task != s.task || st.decode != s.decode) {
                st = {};
                st.task   = s.task;
                st.decode = s.decode;
                st.since  = now_us;
            }
            st.seen = true;
        }
        for (auto it = states.begin(); it != states.end();) {
            it = it->second.seen ? std::next(it) : states.erase(it);
        }
    }

    // prompts is sorted and not empty, slots generate
    bool pick_prefill(std::vector<const wave_slot *> & prompts, int64_t now_us, bool & overdue) const {
        if (!after_decode) {
            return false; // a generating slot waits for at most one P wave
        }
        const double cost = costs[size_class(std::min(prompts[0]->remaining, limits.prefill_rows))];
        const double busy = window_prefill + cost;
        if (busy <= limits.prefill_part*(busy + window_decode)) {
            return true;
        }
        auto late = [&](const wave_slot * s) {
            return now_us - states.at(s->id).since > limits.ttft_us;
        };
        if (std::none_of(prompts.begin(), prompts.end(), late)) {
            return false;
        }
        std::stable_partition(prompts.begin(), prompts.end(), late);
        overdue = true;
        return true;
    }

    void pick_decode(std::vector<const wave_slot *> & decode, const std::vector<const wave_slot *> & prompts, wave_plan & res) {
        for (const auto * p : prompts) {
            if (p->remaining <= limits.short_prompt && (int) res.prompts.size() < limits.reserve_rows) {
                res.prompts.push_back(p->id);
            }
        }
        const int cap = limits.decode_rows - (res.prompts.empty() ? 0 : limits.reserve_rows);

        std::stable_sort(decode.begin(), decode.end(), [&](const wave_slot * a, const wave_slot * b) {
            return states.at(a->id).skip > states.at(b->id).skip;
        });
        int rows = 0, free = 0;
        for (const auto * s : decode) {
            auto & st = states.at(s->id);
            // a slot at the limit always runs, the server then cuts the wave into ubatches of at most decode_rows
            if (rows + s->rows > cap && !res.decode.empty() && st.skip < limits.max_skip) {
                st.skip++;
                counters.max_skip = std::max(counters.max_skip, st.skip);
                continue;
            }
            st.skip = 0;
            rows += s->rows;
            free += s->rows == 1;
            res.decode.push_back(s->id);
        }
        std::sort(res.decode.begin(), res.decode.end());
        res.draft_cap = free > 0 ? std::max(0, cap - rows)/free : 0;
    }
};

} // namespace server_chonk
