#include "expert-set.h"

#ifndef CHONK_TEST_STANDALONE
#include "../llama-impl.h"
#endif
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <utility>

namespace chonk {

static bool is_permutation_of_n(const std::vector<int32_t> & v) {
    std::vector<bool> seen(v.size());
    for (int32_t e : v) {
        if (e < 0 || (size_t) e >= v.size() || seen[e]) {
            return false;
        }
        seen[e] = true;
    }
    return !v.empty();
}

static void normalize_mass(std::vector<float> & m) {
    double sum = 0.0;
    for (float x : m) {
        sum += (double) x;
    }
    if (sum > 0.0) {
        for (float & x : m) {
            x = (float) ((double) x / sum);
        }
    }
}

// These return the reason if the set is malformed, else an empty string.

static std::string add_row(ExpertSet & set, const std::string & name, std::vector<int32_t> order, std::vector<float> mass = {}) {
    if (set.n_expert == 0) {
        set.n_expert = (int32_t) order.size();
    }
    if ((int32_t) order.size() != set.n_expert || !is_permutation_of_n(order)) {
        return "the order of " + name + " is not a permutation of " + std::to_string(set.n_expert) + " experts";
    }
    if (!mass.empty()) {
        if ((int32_t) mass.size() != set.n_expert) {
            return "the mass of " + name + " does not match n_expert";
        }
        for (float x : mass) {
            if (!std::isfinite(x) || x < 0.0f) {
                return "the mass of " + name + " contains a negative or non-finite value";
            }
        }
        normalize_mass(mass);
    }
    if (!set.order.emplace(name, std::move(order)).second) {
        return name + " is listed twice";
    }
    if (!mass.empty()) {
        set.mass.emplace(name, std::move(mass));
    }
    return "";
}

static std::string read_gguf(const gguf_context * ctx, ExpertSet & set) {
    auto scalar = [&](const char * key) -> int64_t {
        const int64_t id = gguf_find_key(ctx, key);
        return id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_UINT32 ? (int64_t) gguf_get_val_u32(ctx, id) : -1;
    };
    // the elements of an array, nullptr if the key is missing or has another type
    auto array = [&](const char * key, gguf_type type, size_t & n) -> const void * {
        const int64_t id = gguf_find_key(ctx, key);
        if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, id) != type) {
            n = 0;
            return nullptr;
        }
        n = gguf_get_arr_n(ctx, id);
        return type == GGUF_TYPE_STRING ? (const void *) ctx : gguf_get_arr_data(ctx, id);
    };
    if (scalar("chonk.expert_set.version") != 1) {
        return "chonk.expert_set.version is not 1";
    }
    const int64_t n_expert = scalar("chonk.expert_set.n_expert");
    size_t n_rows = 0, n_order = 0, n_mass = 0;
    array("chonk.expert_set.rows", GGUF_TYPE_STRING, n_rows);
    const auto * order = (const int32_t *) array("chonk.expert_set.order", GGUF_TYPE_INT32, n_order);
    if (n_expert <= 0 || n_expert > INT32_MAX || n_rows == 0 || n_order % n_expert != 0 || n_order/n_expert != n_rows) {
        return "chonk.expert_set.order does not have n_expert entries for each row";
    }
    const auto * mass = (const float *) array("chonk.expert_set.mass", GGUF_TYPE_FLOAT32, n_mass);
    const bool has_mass = mass != nullptr && n_mass == n_order;
    const int64_t id_rows = gguf_find_key(ctx, "chonk.expert_set.rows");
    set.n_expert = (int32_t) n_expert;
    for (size_t i = 0; i < n_rows; ++i) {
        const std::string name = gguf_get_arr_str(ctx, id_rows, i);
        std::vector<float> row_mass;
        if (has_mass) {
            row_mass.assign(mass + i*n_expert, mass + (i + 1)*n_expert);
        }
        const std::string err = add_row(set, name, { order + i*n_expert, order + (i + 1)*n_expert }, std::move(row_mass));
        if (!err.empty()) {
            return err;
        }
    }
    return "";
}

static bool is_route_trace_header(const std::string & line) {
    return line.rfind("# row ", 0) == 0;
}

// Single-pass reader for CHONK_ROUTE_TRACE files:
//   # row <phys_layer> <tensor> n_expert=<N> visit_weight=<W>
//   tok=<T> visit=<V> row=<R> cycle=<C> hits=<H> misses=<M> direct_bytes=<B> ids=e0,e1,...
static std::string read_route_trace(std::istream & in, ExpertSet & set) {
    struct RowAccum {
        std::string           tensor;
        std::vector<uint64_t> counts;
    };
    std::unordered_map<int32_t, size_t> phys_to_idx;
    std::vector<RowAccum> rows;
    int32_t n_expert = 0;

    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        if (line[0] == '#') {
            if (!is_route_trace_header(line)) {
                continue;
            }
            // "# row <phys> <tensor> n_expert=<N> ..."
            std::istringstream ss(line.substr(6));
            int32_t phys = -1;
            std::string tensor;
            if (!(ss >> phys >> tensor) || phys < 0 || tensor.empty()) {
                return "malformed # row header in route trace";
            }
            int32_t row_n_exp = 0;
            std::string tok;
            while (ss >> tok) {
                if (tok.rfind("n_expert=", 0) == 0) {
                    row_n_exp = std::atoi(tok.c_str() + 9);
                }
            }
            if (row_n_exp <= 0) {
                return "missing n_expert in route trace # row header";
            }
            if (n_expert == 0) {
                n_expert = row_n_exp;
            } else if (n_expert != row_n_exp) {
                return "inconsistent n_expert across rows in route trace";
            }
            if (!phys_to_idx.emplace(phys, rows.size()).second) {
                return "duplicate row id in route trace header";
            }
            rows.push_back({ tensor, std::vector<uint64_t>((size_t) n_expert, 0) });
            continue;
        }

        // Data line: find "row=<R>" and "ids=<e0>,<e1>,..."
        const size_t pos_row = line.find("row=");
        const size_t pos_ids = line.find("ids=");
        if (pos_row == std::string::npos || pos_ids == std::string::npos) {
            continue;
        }
        char * end_row = nullptr;
        const long phys = std::strtol(line.c_str() + pos_row + 4, &end_row, 10);
        if (end_row == line.c_str() + pos_row + 4) {
            continue;
        }
        const auto it = phys_to_idx.find((int32_t) phys);
        if (it == phys_to_idx.end()) {
            continue;
        }
        auto & counts = rows[it->second].counts;
        const char * p = line.c_str() + pos_ids + 4;
        while (*p != '\0' && *p != ' ' && *p != '\t') {
            char * end_e = nullptr;
            const long e = std::strtol(p, &end_e, 10);
            if (end_e == p) {
                break;
            }
            if (e >= 0 && e < n_expert) {
                counts[(size_t) e]++;
            }
            p = end_e;
            if (*p == ',') {
                ++p;
            }
        }
    }

    if (rows.empty() || n_expert <= 0) {
        return "route trace has no # row headers";
    }
    set.n_expert = n_expert;
    for (const auto & r : rows) {
        std::vector<int32_t> ord((size_t) n_expert);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
            if (r.counts[(size_t) a] != r.counts[(size_t) b]) {
                return r.counts[(size_t) a] > r.counts[(size_t) b];
            }
            return a < b;
        });
        std::vector<float> mass((size_t) n_expert, 0.0f);
        for (int32_t rank = 0; rank < n_expert; ++rank) {
            mass[(size_t) rank] = (float) r.counts[(size_t) ord[(size_t) rank]];
        }
        const std::string err = add_row(set, r.tensor, std::move(ord), std::move(mass));
        if (!err.empty()) {
            return err;
        }
    }
    return "";
}

static std::string read_text(std::istream & in, ExpertSet & set) {
    std::string line, name;
    std::vector<int32_t> order;
    std::vector<float>   weights;
    bool row_has_weights = false;

    auto flush_row = [&]() -> std::string {
        if (name.empty()) {
            return "";
        }
        if (row_has_weights) {
            if (weights.size() != order.size()) {
                return "mixed weighted and unweighted entries in " + name;
            }
            // Sort descending by weight, preserving original order on ties.
            std::vector<size_t> idx(order.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
                return weights[a] > weights[b];
            });
            std::vector<int32_t> sorted_order(order.size());
            std::vector<float>   sorted_mass(weights.size());
            for (size_t i = 0; i < idx.size(); ++i) {
                sorted_order[i] = order[idx[i]];
                sorted_mass[i]  = weights[idx[i]];
            }
            return add_row(set, name, std::move(sorted_order), std::move(sorted_mass));
        }
        return add_row(set, name, std::move(order));
    };

    while (std::getline(in, line)) {
        line.resize(std::min(line.size(), line.find('#')));
        std::replace_if(line.begin(), line.end(), [](char c) { return std::string("{}[],:\"").find(c) != std::string::npos; }, ' ');
        std::istringstream words(line);
        for (std::string word; words >> word;) {
            const size_t eq = word.find('=');
            if (eq != std::string::npos) {
                if (name.empty()) {
                    return "an expert comes before the first tensor name";
                }
                const std::string lhs = word.substr(0, eq);
                const std::string rhs = word.substr(eq + 1);
                char * end_e = nullptr;
                char * end_w = nullptr;
                const long   e = std::strtol(lhs.c_str(), &end_e, 10);
                const double w = std::strtod(rhs.c_str(), &end_w);
                if (lhs.empty() || *end_e != '\0' || rhs.empty() || *end_w != '\0' || !std::isfinite(w) || w < 0.0) {
                    return "malformed expert=weight entry in " + name;
                }
                order.push_back(e < 0 || e > INT32_MAX ? -1 : (int32_t) e);
                weights.push_back((float) w);
                row_has_weights = true;
                continue;
            }
            char * end = nullptr;
            const long e = std::strtol(word.c_str(), &end, 10);
            if (*end == '\0') {
                if (name.empty()) {
                    return "an expert comes before the first tensor name";
                }
                order.push_back(e < 0 || e > INT32_MAX ? -1 : (int32_t) e);
                continue;
            }
            const std::string err = flush_row();
            if (!err.empty()) {
                return err;
            }
            name = word;
            order.clear();
            weights.clear();
            row_has_weights = false;
        }
    }
    return name.empty() ? "it has no rows" : flush_row();
}

std::optional<ExpertSet> ExpertSet::load(const gguf_context * model, const std::string & sidecar) {
    auto done = [](const std::string & source, ExpertSet set, const std::string & err) -> std::optional<ExpertSet> {
        if (!err.empty()) {
#ifndef CHONK_TEST_STANDALONE
            LLAMA_LOG_WARN("chonk: the expert set of %s is ignored: %s\n", source.c_str(), err.c_str());
#else
            std::fprintf(stderr, "chonk: the expert set of %s is ignored: %s\n", source.c_str(), err.c_str());
#endif
            return std::nullopt;
        }
        return set;
    };
    ExpertSet set;
    if (!sidecar.empty()) {
        std::ifstream in(sidecar, std::ios::binary);
        char magic[4] = {};
        in.read(magic, 4);
        std::string err;
        if (in && std::equal(magic, magic + 4, GGUF_MAGIC)) {
            gguf_context_ptr ctx(gguf_init_from_file(sidecar.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ nullptr }));
            err = ctx ? read_gguf(ctx.get(), set) : "it is not a valid GGUF file";
        } else {
            in.clear();
            in.seekg(0);
            if (!in) {
                err = "it cannot be read";
            } else {
                std::string first_line;
                bool route_trace = false;
                while (std::getline(in, first_line)) {
                    if (!first_line.empty() && first_line.back() == '\r') {
                        first_line.pop_back();
                    }
                    if (!first_line.empty()) {
                        route_trace = is_route_trace_header(first_line);
                        break;
                    }
                }
                in.clear();
                in.seekg(0);
                err = route_trace ? read_route_trace(in, set) : read_text(in, set);
            }
        }
        return done(sidecar, std::move(set), err);
    }
    if (model == nullptr || gguf_find_key(model, "chonk.expert_set.version") < 0) {
        return std::nullopt;
    }
    const std::string err = read_gguf(model, set);
    return done("the model", std::move(set), err);
}

std::optional<ExpertSet> ExpertSet::load_core_set(const std::string & path, int32_t n_expert_hint) {
    if (path.empty()) {
        return std::nullopt;
    }
    // Check if the file is GGUF or CHONK_ROUTE_TRACE first (delegate directly to ExpertSet::load).
    {
        std::ifstream probe(path, std::ios::binary);
        if (!probe) {
            return std::nullopt;
        }
        char magic[4] = {};
        probe.read(magic, 4);
        if (probe && std::equal(magic, magic + 4, GGUF_MAGIC)) {
            auto full = ExpertSet::load(nullptr, path);
            if (full && (n_expert_hint <= 0 || full->n_expert == n_expert_hint)) {
                return full;
            }
            return std::nullopt;
        }
        probe.clear();
        probe.seekg(0);
        std::string first_line;
        while (std::getline(probe, first_line)) {
            if (!first_line.empty() && first_line.back() == '\r') {
                first_line.pop_back();
            }
            if (!first_line.empty()) {
                if (is_route_trace_header(first_line)) {
                    auto full = ExpertSet::load(nullptr, path);
                    if (full && (n_expert_hint <= 0 || full->n_expert == n_expert_hint)) {
                        return full;
                    }
                    return std::nullopt;
                }
                break;
            }
        }
    }
    if (n_expert_hint <= 0) {
        return ExpertSet::load(nullptr, path);
    }

    // Text/JSON hot-set reader: handles BOTH full permutations AND compact partial top-K hot-sets
    // ("tensor e0 e1 ..." or "tensor e0=w0 e1=w1 ...") without spurious warnings.
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return std::nullopt;
    }
    ExpertSet set;
    set.n_expert = n_expert_hint;
    std::string line, name;
    std::vector<int32_t> partial_order;
    std::vector<float>   partial_weights;
    bool row_has_weights = false;

    auto flush_partial = [&]() -> bool {
        if (name.empty()) {
            return true;
        }
        if (partial_order.empty()) {
            return false;
        }
        if (row_has_weights && partial_weights.size() != partial_order.size()) {
            return false;
        }
        if (row_has_weights) {
            std::vector<size_t> idx(partial_order.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
                return partial_weights[a] > partial_weights[b];
            });
            std::vector<int32_t> so(partial_order.size());
            std::vector<float>   sw(partial_weights.size());
            for (size_t i = 0; i < idx.size(); ++i) {
                so[i] = partial_order[idx[i]];
                sw[i] = partial_weights[idx[i]];
            }
            partial_order   = std::move(so);
            partial_weights = std::move(sw);
        }
        std::vector<bool> seen(size_t(n_expert_hint), false);
        std::vector<int32_t> full_order;
        std::vector<float>   full_mass;
        full_order.reserve(size_t(n_expert_hint));
        if (row_has_weights) {
            full_mass.reserve(size_t(n_expert_hint));
        }
        for (size_t i = 0; i < partial_order.size(); ++i) {
            const int32_t e = partial_order[i];
            if (e < 0 || e >= n_expert_hint) {
                return false;
            }
            if (seen[size_t(e)]) {
                continue;
            }
            seen[size_t(e)] = true;
            full_order.push_back(e);
            if (row_has_weights) {
                full_mass.push_back(partial_weights[i]);
            }
        }
        for (int32_t e = 0; e < n_expert_hint; ++e) {
            if (!seen[size_t(e)]) {
                full_order.push_back(e);
                if (row_has_weights) {
                    full_mass.push_back(0.0f);
                }
            }
        }
        return add_row(set, name, std::move(full_order), std::move(full_mass)).empty();
    };

    while (std::getline(in, line)) {
        line.resize(std::min(line.size(), line.find('#')));
        std::replace_if(line.begin(), line.end(), [](char c) { return std::string("{}[],:\"").find(c) != std::string::npos; }, ' ');
        std::istringstream words(line);
        for (std::string word; words >> word;) {
            const size_t eq = word.find('=');
            if (eq != std::string::npos) {
                if (name.empty()) {
                    return std::nullopt;
                }
                const std::string lhs = word.substr(0, eq);
                const std::string rhs = word.substr(eq + 1);
                char * end_e = nullptr;
                char * end_w = nullptr;
                const long   e = std::strtol(lhs.c_str(), &end_e, 10);
                const double w = std::strtod(rhs.c_str(), &end_w);
                if (lhs.empty() || *end_e != '\0' || rhs.empty() || *end_w != '\0' || !std::isfinite(w) || w < 0.0) {
                    return std::nullopt;
                }
                partial_order.push_back(e < 0 || e > INT32_MAX ? -1 : int32_t(e));
                partial_weights.push_back(float(w));
                row_has_weights = true;
                continue;
            }
            char * end = nullptr;
            const long e = std::strtol(word.c_str(), &end, 10);
            if (*end == '\0') {
                if (name.empty()) {
                    return std::nullopt;
                }
                partial_order.push_back(e < 0 || e > INT32_MAX ? -1 : int32_t(e));
                continue;
            }
            if (!flush_partial()) {
                return std::nullopt;
            }
            name = word;
            partial_order.clear();
            partial_weights.clear();
            row_has_weights = false;
        }
    }
    if (name.empty() || !flush_partial() || set.order.empty()) {
        return std::nullopt;
    }
    return set;
}

std::vector<int32_t> ExpertSet::order_of(const std::string & tensor) const {
    const auto it = order.find(tensor);
    if (it != order.end()) {
        return it->second;
    }
    std::vector<int32_t> res(n_expert);
    std::iota(res.begin(), res.end(), 0);
    return res;
}

const std::vector<float> * ExpertSet::mass_of(const std::string & tensor) const {
    const auto it = mass.find(tensor);
    return it != mass.end() ? &it->second : nullptr;
}

std::vector<ExpertKey> ExpertSet::warm_order(std::vector<Row> rows, size_t n_slots) const {
    std::stable_sort(rows.begin(), rows.end(), [](const Row & a, const Row & b) { return a.visit_weight > b.visit_weight; });
    std::vector<ExpertKey> res;
    for (int32_t rank = 0; rank < n_expert; ++rank) {
        for (const auto & r : rows) {
            const auto it = order.find(r.tensor);
            if (it == order.end()) {
                continue;
            }
            if (res.size() == n_slots) {
                return res;
            }
            res.push_back({ r.row, it->second[rank] });
        }
    }
    return res;
}

} // namespace chonk
