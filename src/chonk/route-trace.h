#pragma once

// CHONK_ROUTE_TRACE=<file>: the experts that each visit of a layer selects, as text for scripts/analyze_glm54_trace.py.
// CHONK_ROUTE_TRACE_MAX_TOKENS: tokens to trace, default 256.
//
//   # row <phys_layer> <tensor_name> n_expert=<N> visit_weight=<W>
//   tok=<t> visit=<v> row=<phys_layer> cycle=<c> hits=<h> misses=<m> direct_bytes=<b> ids=<e0,e1,...>
//
// A batch of up to 8 tokens has a line per token. An expert that several of them select counts as a hit or a miss for the
// first one, and direct_bytes of the batch are in the line of its first token, so that the sums over the lines are right.

#include "visit-schedule.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace chonk {

struct RouteTrace {
    struct Row {
        int32_t     phys_layer;
        std::string tensor; // name of its first expert tensor, as in ExpertSet
        int32_t     n_expert;
    };

    static constexpr int64_t max_batch = 8;

    // nullptr if CHONK_ROUTE_TRACE is not set or another context has the trace. Throws if the file cannot be written.
    static std::unique_ptr<RouteTrace> from_env();

    RouteTrace(const std::string & path, int64_t max_tokens);
    ~RouteTrace();
    RouteTrace(const RouteTrace &) = delete;
    RouteTrace & operator=(const RouteTrace &) = delete;

    // The rows and the schedule of the lookups that follow, writes the header lines. Only the first call counts.
    void begin(const VisitSchedule & schedule, const std::vector<Row> & rows);
    bool begun() const { return has_header; }

    // A lookup: ids are n_used experts per token, missed are the distinct ones that were not in the cache.
    // visit is an index in the schedule, or more for a layer outside of it.
    void lookup(int32_t visit, int32_t row, const std::vector<int32_t> & ids, int32_t n_used,
            const std::vector<int32_t> & missed, uint64_t direct_bytes);

    // how often the layer of visit v was visited before v in the same pass
    static int32_t cycle_of(const VisitSchedule & schedule, int32_t v);

private:
    FILE * file = nullptr;
    int64_t max_tokens;
    bool    has_header = false;
    bool    from_process_env = false;
    std::vector<int32_t> cycles; // of each visit
    int64_t tok        = 0;  // first token of the current pass
    int64_t n_pass     = 0;  // its tokens, 0: no pass is open
    int32_t last_visit = -1;
};

} // namespace chonk
