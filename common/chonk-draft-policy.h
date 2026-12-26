#pragma once

// S5 of chonk v3.0: one policy picks the draft source and the verify width of a round.
// It never reads a clock: the same request and the same cost table give the same widths.

#include "../src/chonk/aeons-budget.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

struct common_speculative;

namespace chonk {

enum class DraftSource : uint8_t { none, mtp, suffix, pattern };

struct DraftCostTable {              // relative cost of a round by verify rows. Read only while serving
    static constexpr float row_step = 0.12f; // prior cost of a verify row after the first, see chonk_dmtp::best_k

    std::array<float, 33> verify{};  // 1 is a round without a draft. The policy fills entries that are 0 from row_step
    float draft_step = 0.04f;        // of each MTP token, on top of its verify row
    std::string origin = "prior";    // or the calibration file

    // CHONK_DRAFT_COST_ROW and CHONK_DRAFT_COST_STEP: cost of a verify row and of an MTP token, 0 to 4 normal rounds.
    static DraftCostTable from_env() {
        DraftCostTable t;
        const auto read = [&](const char * name, float def) {
            const char * v = std::getenv(name);
            char * end = nullptr;
            const float x = v && *v ? std::strtof(v, &end) : def;
            if (!end || *end || !(x >= 0 && x <= 4)) { return def; }
            t.origin = "env";
            return x;
        };
        t.fill(read("CHONK_DRAFT_COST_ROW", row_step));
        t.draft_step = read("CHONK_DRAFT_COST_STEP", t.draft_step);
        return t;
    }
    void fill(float step) {
        for (size_t rows = 0; rows < verify.size(); ++rows) {
            if (!(verify[rows] > 0) || !std::isfinite(verify[rows])) { verify[rows] = 1 + step*(rows > 1 ? rows - 1 : 0); }
        }
    }
};

struct DraftOffer {                  // a proposer's bid
    DraftSource source;
    int32_t     width;               // tokens available
    int32_t     match;               // matched context length, 0 for MTP
    float       confidence;          // of the first token, 1 if unknown
};

struct DraftDecision {
    DraftSource source = DraftSource::none;
    int32_t     width  = 0;
    int32_t     rows   = 1;          // verify rows, with padding in shape_stable mode
};

// Wave A2: clock-free expert-footprint-aware speculation configuration (opt-in via CHONK_SPEC_FOOTPRINT=1).
struct FootprintConfig {
    bool    enabled        = false; // CHONK_SPEC_FOOTPRINT=1 (default 0 = OFF for 100% baseline parity)
    float   rho_hit        = 0.06f; // marginal verify cost/row when experts stay in VRAM
    float   beta_h2d       = 2.20f; // PCIe H2D miss penalty per extra verify row
    float   beta_nvme      = 6.00f; // NVMe direct-IO miss penalty per extra verify row
    float   union_gamma    = 0.85f; // sublinear unique-expert scaling across W verify rows: (W-1)^gamma
    float   alpha_up       = 0.50f; // fast-attack EWMA when cold misses increase
    float   alpha_down     = 0.15f; // smooth-release EWMA when VRAM hits recover
    float   spike_thresh   = 0.35f; // immediate cold-spike clamp threshold
    float   release_thresh = 0.25f; // hysteresis release threshold (clamped <= spike_thresh)
    int32_t clamp_mtp      = 1;     // max MTP draft width while clamped (2 when shape_stable is active)
    int32_t clamp_wide     = 4;     // max suffix/pattern draft width while clamped

    static FootprintConfig from_env() {
        FootprintConfig cfg;
        const char * en = std::getenv("CHONK_SPEC_FOOTPRINT");
        cfg.enabled = en != nullptr && en[0] == '1' && en[1] == '\0';

        const auto read_f = [](const char * name, float def, float lo, float hi) {
            const char * v = std::getenv(name);
            if (!v || !*v) { return def; }
            char * end = nullptr;
            const float x = std::strtof(v, &end);
            if (end == v || *end != '\0' || !std::isfinite(x) || x < lo || x > hi) { return def; }
            return x;
        };
        cfg.beta_h2d       = read_f("CHONK_SPEC_FOOTPRINT_BETA",      cfg.beta_h2d,       0.0f,  64.0f);
        cfg.beta_nvme      = read_f("CHONK_SPEC_FOOTPRINT_BETA_NVME", cfg.beta_nvme,      0.0f, 128.0f);
        cfg.spike_thresh   = read_f("CHONK_SPEC_SPIKE_THRESH",        cfg.spike_thresh,   1e-4f,  1.0f);
        cfg.release_thresh = read_f("CHONK_SPEC_RELEASE_THRESH",      cfg.release_thresh, 0.0f,   1.0f);
        if (cfg.release_thresh > cfg.spike_thresh) {
            cfg.release_thresh = cfg.spike_thresh;
        }
        return cfg;
    }
};

// Per-round MoE cache footprint observation fed from llama_chonk_get_moe_counters() deltas.
using ExpertFootprint = AeonsDraftObservation;

struct FootprintStats {
    bool     enabled      = false;
    bool     clamped      = false;
    bool     nvme         = false;
    double   miss_ewma    = 0.0;
    double   last_miss    = 0.0;
    uint64_t rounds       = 0;
    uint64_t clamp_rounds = 0;
};

// Opt-in Ampere flash-attention batch-width invariance (no 2-row verify rounds).
inline bool draft_policy_shape_stable_from_env() {
    const char * v = std::getenv("CHONK_SPEC_SHAPE_STABLE");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Who may bid. A copied token is only verified against a greedy target, and a grammar can forbid the copied pattern.
inline bool draft_source_allowed(DraftSource source, bool greedy, bool grammar) {
    return source == DraftSource::mtp || (greedy && (source == DraftSource::suffix || (source == DraftSource::pattern && !grammar)));
}

// The accepted tokens of a drafted round. Without a partial rollback the server restores a checkpoint and verifies the
// accepted tokens and its correction again, then it reports the correction as accepted too. rows: verified since the draft.
inline int32_t draft_accepted(int32_t reported, int32_t drafted, int32_t rows) {
    return rows > drafted + 1 ? std::max(reported - 1, 0) : reported;
}

// Acceptance of each draft position, given that all positions before it were accepted. Positions with few samples follow
// the average of all positions.
class DraftAcceptance {
public:
    static constexpr int MAX_DEPTH = 32;

private:
    static constexpr double decay = 0.94, prior_trials = 4.0;
    double prior;
    std::array<double, MAX_DEPTH> hits{}, trials{};

public:
    explicit DraftAcceptance(double prior = 0.70) : prior(prior) {}

    void reset() { *this = DraftAcceptance(prior); }

    double mean() const {
        double h = prior*prior_trials, n = prior_trials;
        for (int k = 0; k < MAX_DEPTH; ++k) { h += hits[k]; n += trials[k]; }
        return h/n;
    }
    double at(int i, double mean) const {
        i = std::min(i, MAX_DEPTH - 1);
        return (hits[i] + prior_trials*mean)/(trials[i] + prior_trials);
    }
    void observe(int drafted, int accepted) {
        for (int i = 0; i < std::min({ accepted + 1, drafted, MAX_DEPTH }); ++i) {
            hits[i]   = decay*hits[i] + (i < accepted);
            trials[i] = decay*trials[i] + 1;
        }
    }
};

class DraftPolicy {
public:
    struct Limits {
        int32_t mtp_max;
        int32_t wide_max;            // of suffix and pattern drafts
        int32_t rs_seq;              // tokens that the target can roll back, 0 if it restores a checkpoint
        bool    shape_stable;        // no round of 2 rows
        int32_t mtp_min  = 1;        // 0 allows rounds without a draft
        int32_t n_min    = 0;        // a shorter draft would be thrown away
        bool    adaptive = true;     // false: the longest copied draft, else all MTP tokens on offer
    };

private:
    static constexpr int retry = 16; // rounds without a draft before one token is tried again

    Limits         limits;
    DraftCostTable cost;
    FootprintConfig fp_cfg;
    std::array<DraftAcceptance, 4> accept{ DraftAcceptance(), DraftAcceptance(0.70), DraftAcceptance(0.95), DraftAcceptance(0.95) };
    int                  skipped = 0;
    std::vector<uint8_t> trace;

    double   fp_miss_ewma    = 0.0;
    double   fp_last_miss    = 0.0;
    double   fp_nvme_ewma    = 0.0;
    bool     fp_clamped      = false;
    uint64_t fp_rounds       = 0;
    uint64_t fp_clamp_rounds = 0;

    int32_t rows(int32_t width) const { return limits.shape_stable && width == 1 ? 3 : width + 1; }

public:
    DraftPolicy(Limits limits, DraftCostTable cost, FootprintConfig fp_cfg = {})
        : limits(limits), cost(std::move(cost)), fp_cfg(fp_cfg) {
        this->cost.fill(DraftCostTable::row_step);
    }

    // Clears all history
    void begin_request() {
        for (auto & a : accept) { a.reset(); }
        skipped         = 0;
        trace.clear();
        fp_miss_ewma    = 0.0;
        fp_last_miss    = 0.0;
        fp_nvme_ewma    = 0.0;
        fp_clamped      = false;
        fp_rounds       = 0;
        fp_clamp_rounds = 0;
    }

    // Effective verify cost of a round with `width` drafted tokens (W = rows(width) verify rows).
    // Falls back bit-identically to cost.verify when footprint tracking is disabled or unobserved.
    double verify_cost(int32_t width) const {
        const int32_t r   = rows(width);
        const size_t  idx = std::min<size_t>(size_t(std::max<int32_t>(r, 0)), cost.verify.size() - 1);
        if (!fp_cfg.enabled || fp_rounds == 0) {
            return double(cost.verify[idx]);
        }
        const double c_base = cost.origin == "prior"
            ? 1.0 + double(fp_cfg.rho_hit) * double(r > 1 ? r - 1 : 0)
            : double(cost.verify[idx]);
        const double penalty = double(fp_cfg.beta_h2d) * (fp_miss_ewma - fp_nvme_ewma)
                             + double(fp_cfg.beta_nvme) * fp_nvme_ewma;
        const double extra_rows = r > 1 ? std::pow(double(r - 1), double(fp_cfg.union_gamma)) : 0.0;
        return c_base + penalty * extra_rows;
    }

    // Tokens per cost of a round. The first token of an offer is at most as likely as its proposer says.
    double rate(DraftSource source, int32_t width, float confidence = 1) const {
        const auto & a = accept[size_t(source)];
        const double mean = a.mean();
        double sum = 1, reach = 1;
        for (int32_t i = 0; i < width; ++i) {
            const double p = a.at(i, mean);
            reach *= i || !(confidence >= 0) ? p : std::min(p, double(confidence));
            sum   += reach;
        }
        const double verify = verify_cost(width);
        return sum/(verify + (source == DraftSource::mtp ? width*double(cost.draft_step) : 0));
    }

    // Call once per round. remaining: most tokens that this round can use.
    DraftDecision next(const DraftOffer * offers, size_t n, int32_t remaining) {
        DraftDecision best;
        double best_rate = -1;
        bool   skip = false; // no draft at all is a choice
        const bool clamped = fp_cfg.enabled && fp_clamped;
        if (clamped) {
            ++fp_clamp_rounds;
        }
        for (size_t k = 0; k < n; ++k) {
            const auto & o   = offers[k];
            const bool   mtp = o.source == DraftSource::mtp;
            int32_t top = std::min({ o.width, remaining, mtp ? limits.mtp_max : limits.wide_max });
            if (limits.rs_seq > 0) { top = std::min(top, limits.rs_seq); }
            if (clamped) {
                const int32_t cap = mtp
                    ? (limits.shape_stable ? std::max<int32_t>(2, fp_cfg.clamp_mtp) : fp_cfg.clamp_mtp)
                    : fp_cfg.clamp_wide;
                top = std::min(top, cap);
            }
            if (o.source == DraftSource::none || top <= 0) { continue; }
            if (!limits.adaptive) {
                const bool longer = top > best.width || (top == best.width && o.source < best.source);
                if (best.width == 0 || (!mtp && (best.source == DraftSource::mtp || longer))) {
                    best = { o.source, top, rows(top) };
                }
                continue;
            }
            skip = skip || (mtp && limits.mtp_min <= 0);
            for (int32_t w = std::clamp(limits.n_min, 1, top); w <= top; ++w) {
                const double r = rate(o.source, w, o.confidence);
                if (r > best_rate || (r == best_rate && (w < best.width || (w == best.width && o.source < best.source)))) {
                    best_rate = r;
                    best      = { o.source, w, rows(w) };
                }
            }
        }
        if (skip && best_rate <= 1 && ++skipped < retry) {
            best = {};
        } else if (best.width > 0) {
            if (skip && best_rate <= 1) {
                best.width = std::clamp(limits.n_min, 1, best.width);
                best.rows  = rows(best.width);
            }
            skipped = 0;
        }
        trace.push_back(uint8_t(std::min(best.width, 255)));
        return best;
    }

    // No time argument, by design. d.width: the tokens that were verified, which can be fewer than next() chose.
    void observe(const DraftDecision & d, int32_t accepted) {
        if (d.width > 0 && accepted >= 0) { accept[size_t(d.source)].observe(d.width, std::min(accepted, d.width)); }
    }

    // Clock-free asymmetric EWMA footprint update + hysteresis cold-spike clamp.
    void observe_footprint(const ExpertFootprint & fp) {
        if (!fp_cfg.enabled || !fp.valid) {
            return;
        }
        const uint64_t total = fp.delta_vram_hits + fp.gpu_fills_after_psr();
        if (total == 0) {
            return;
        }
        const double miss_rate = double(fp.gpu_fills_after_psr()) / double(total);
        fp_last_miss = miss_rate;
        const double nvme_rate = double(fp.delta_miss_nvme) / double(total);
        if (fp_rounds == 0) {
            fp_miss_ewma = miss_rate;
            fp_nvme_ewma = nvme_rate;
        } else {
            const double alpha = miss_rate > fp_miss_ewma ? double(fp_cfg.alpha_up) : double(fp_cfg.alpha_down);
            fp_nvme_ewma += alpha * (nvme_rate - fp_nvme_ewma);
            fp_miss_ewma += alpha * (miss_rate - fp_miss_ewma);
        }
        ++fp_rounds;

        const double spike   = double(fp_cfg.spike_thresh);
        const double release = std::min(double(fp_cfg.release_thresh), spike);
        if (miss_rate >= spike || fp_miss_ewma >= spike) {
            fp_clamped = true;
        } else if (fp_clamped && fp_miss_ewma <= release && miss_rate <= release) {
            fp_clamped = false;
        }
    }

    // Of the first token
    double acceptance(DraftSource source) const { return accept[size_t(source)].at(0, accept[size_t(source)].mean()); }
    const std::string & cost_origin() const { return cost.origin; }

    bool footprint_enabled() const { return fp_cfg.enabled; }
    bool footprint_clamped() const { return fp_cfg.enabled && fp_clamped; }
    double footprint_miss_ewma() const { return fp_miss_ewma; }
    bool shape_stable() const { return limits.shape_stable; }
    const FootprintConfig & footprint_config() const { return fp_cfg; }
    FootprintStats footprint_stats() const {
        return { fp_cfg.enabled, fp_cfg.enabled && fp_clamped, fp_nvme_ewma > 0,
                 fp_miss_ewma, fp_last_miss, fp_rounds, fp_clamp_rounds };
    }

    // The width of each round of this request, and a hash to compare two requests
    const std::vector<uint8_t> & width_trace() const { return trace; }
    uint32_t trace_hash() const {
        uint32_t h = 2166136261u;
        for (uint8_t w : trace) { h = (h ^ w)*16777619u; }
        return h;
    }
};

// Resets the policies of a slot. Called by the server when the prompt of a request is done and before
// common_speculative_begin, which does the same for the other callers.
void draft_policy_begin_request(common_speculative * spec, int32_t id_slot);

} // namespace chonk
