#include "route-trace.h"

#include "../llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdlib>
#include <stdexcept>

namespace chonk {

// the draft context has a MoE cache too, it must not truncate the file of the target
static std::atomic<bool> env_trace_open{false};

std::unique_ptr<RouteTrace> RouteTrace::from_env() {
    const char * path = std::getenv("CHONK_ROUTE_TRACE");
    if (path == nullptr || *path == '\0') {
        return nullptr;
    }
    if (env_trace_open.exchange(true)) {
        LLAMA_LOG_WARN("%s: another context writes %s, this one is not traced\n", __func__, path);
        return nullptr;
    }
    const char * env = std::getenv("CHONK_ROUTE_TRACE_MAX_TOKENS");
    const long long n = env != nullptr ? std::atoll(env) : 0;
    try {
        auto res = std::make_unique<RouteTrace>(path, n > 0 ? n : 256);
        res->from_process_env = true;
        LLAMA_LOG_INFO("%s: writing the experts of the first %" PRId64 " decoded tokens to %s\n", __func__, res->max_tokens, path);
        return res;
    } catch (...) {
        env_trace_open = false;
        throw;
    }
}

RouteTrace::RouteTrace(const std::string & path, int64_t max_tokens) : file(ggml_fopen(path.c_str(), "wb")), max_tokens(max_tokens) {
    if (file == nullptr) {
        throw std::runtime_error("failed to open the route trace " + path);
    }
}

RouteTrace::~RouteTrace() {
    fclose(file);
    if (from_process_env) {
        env_trace_open = false;
    }
}

int32_t RouteTrace::cycle_of(const VisitSchedule & schedule, int32_t v) {
    int32_t res = 0;
    for (int32_t i = 0; i < v; ++i) {
        res += schedule[i].phys_layer == schedule[v].phys_layer;
    }
    return res;
}

void RouteTrace::begin(const VisitSchedule & schedule, const std::vector<Row> & rows) {
    if (has_header) {
        return;
    }
    has_header = true;
    for (const Row & r : rows) {
        // a layer outside of the schedule (nextn) runs once in its own graph
        fprintf(file, "# row %d %s n_expert=%d visit_weight=%d\n", r.phys_layer, r.tensor.c_str(), r.n_expert,
            std::max(1, schedule.visit_weight(r.phys_layer)));
    }
    for (int32_t v = 0; v < (int32_t) schedule.size(); ++v) {
        cycles.push_back(cycle_of(schedule, v));
    }
    fflush(file);
}

void RouteTrace::lookup(int32_t visit, int32_t row, const std::vector<int32_t> & ids, int32_t n_used,
        const std::vector<int32_t> & missed, uint64_t direct_bytes) {
    const int64_t n_tokens = (int64_t) ids.size()/n_used;
    if (n_pass > 0 && (visit <= last_visit || n_tokens != n_pass)) {
        tok   += n_pass;
        n_pass = 0;
        fflush(file); // a killed process leaves whole passes
    }
    if (n_tokens < 1 || n_tokens > max_batch || tok >= max_tokens) {
        return;
    }
    n_pass     = n_tokens;
    last_visit = visit;

    std::vector<int32_t> seen;
    std::string line;
    for (int64_t t = 0; t < n_tokens && tok + t < max_tokens; ++t) {
        size_t hits = 0;
        size_t misses = 0;
        std::string list;
        for (int32_t i = 0; i < n_used; ++i) {
            const int32_t e = ids[t*n_used + i];
            list += (i > 0 ? "," : "") + std::to_string(e);
            if (std::find(seen.begin(), seen.end(), e) == seen.end()) {
                seen.push_back(e);
                (std::find(missed.begin(), missed.end(), e) != missed.end() ? misses : hits)++;
            }
        }
        line += format("tok=%" PRId64 " visit=%d row=%d cycle=%d hits=%zu misses=%zu direct_bytes=%" PRIu64 " ids=",
            tok + t, visit, row, visit < (int32_t) cycles.size() ? cycles[visit] : 0, hits, misses, t == 0 ? direct_bytes : 0) + list + "\n";
    }
    fwrite(line.data(), 1, line.size(), file);
}

} // namespace chonk
