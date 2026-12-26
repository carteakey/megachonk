#pragma once

// Lane 2 Deliverable 3: Lightweight REAP Saliency & </think> Termination Tracer.
// Enabled via --chonk-dump-reap-trace <path> or CHONK_REAP_TRACE_PATH=<path>.
// Default OFF = zero graph nodes, zero host copies, single relaxed atomic bool check.
//
// Accumulates per physical layer (pil) & expert (e):
//   - call_count[pil][e]
//   - gate_sum[pil][e]        (sum of router gate weights g_j)
//   - saliency_sum[pil][e]    (sum of g_j * ||f_j||_2, accumulated across ALL passes of looped layers)
//   - think_end_count[pil][e] (routed counts specifically on tokens matching </think> or
//                              CHONK_REAP_THINK_TOKEN_ID, for RTAQ 2% </think> termination pinning)
//
// Writes a compact JSON (default) or binary (.bin/.reap) trace file (<50 MB; ~1-2 MB typical)
// cleanly on context teardown / flush.

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

struct ggml_tensor;

namespace chonk {

struct ReapTraceTap {
    int32_t       il           = -1; // graph / KV slot index
    int32_t       phys_layer   = -1; // physical weight layer (shared across looped passes)
    int32_t       cycle        = 0;  // 0 = pass 1, 1 = pass 2, ...
    int32_t       n_expert     = 0;
    bool          pre_weighted = false; // true when norms already include |g_j| (weight_before_ffn)
    std::string   tensor_name;
    ggml_tensor * ids          = nullptr; // I32 [n_used, n_tokens]
    ggml_tensor * gates        = nullptr; // F32 [1, n_used, n_tokens]
    ggml_tensor * norms        = nullptr; // F32 [1, n_used, n_tokens] (||f_j||_2)
};

struct ReapLayerStats {
    int32_t               phys_layer  = -1;
    int32_t               n_expert    = 0;
    uint32_t              passes_mask = 0; // bit c set when cycle c was observed (bit 0 = pass 1, bit 1 = pass 2)
    std::string           tensor_name;
    std::vector<uint64_t> call_count;
    std::vector<double>   gate_sum;
    std::vector<double>   saliency_sum;
    std::vector<uint64_t> think_end_count;

    void init(int32_t pil, int32_t n_exp, const std::string & tname = "") {
        phys_layer = pil;
        n_expert   = n_exp;
        if (!tname.empty()) {
            tensor_name = tname;
        }
        const size_t n = size_t(std::max<int32_t>(0, n_exp));
        if (call_count.size() != n) {
            call_count.assign(n, 0);
            gate_sum.assign(n, 0.0);
            saliency_sum.assign(n, 0.0);
            think_end_count.assign(n, 0);
        }
    }
};

class ReapTracer {
public:
    static constexpr uint32_t kBinaryMagic   = 0x50414552u; // "REAP" little-endian
    static constexpr uint32_t kFormatVersion = 1u;

    ReapTracer() = default;

    void configure(const std::string & path, int32_t think_tok_id = -1) {
        std::lock_guard<std::mutex> lock(mu);
        reset_locked();
        out_path       = path;
        think_token_id = think_tok_id;
        vocab_probed   = (think_tok_id >= 0);
        active_flag.store(!out_path.empty(), std::memory_order_release);
    }

    void init_from_env() {
        const char * path = std::getenv("CHONK_REAP_TRACE_PATH");
        if (path == nullptr || path[0] == '\0') {
            std::lock_guard<std::mutex> lock(mu);
            active_flag.store(false, std::memory_order_release);
            return;
        }
        int32_t think_id = -1;
        const char * tid = std::getenv("CHONK_REAP_THINK_TOKEN_ID");
        if (tid != nullptr && tid[0] != '\0') {
            char * end = nullptr;
            const long v = std::strtol(tid, &end, 10);
            if (end != tid && *end == '\0' && v >= 0 && v <= INT32_MAX) {
                think_id = int32_t(v);
            }
        }
        std::lock_guard<std::mutex> lock(mu);
        if (out_path == path && active_flag.load(std::memory_order_relaxed)) {
            if (think_id >= 0) {
                think_token_id = think_id;
                vocab_probed   = true;
            }
            return;
        }
        reset_locked();
        out_path       = path;
        think_token_id = think_id;
        vocab_probed   = (think_id >= 0);
        active_flag.store(true, std::memory_order_release);
    }

    bool enabled() const {
        return active_flag.load(std::memory_order_relaxed);
    }

    void set_think_token_id(int32_t id) {
        std::lock_guard<std::mutex> lock(mu);
        think_token_id = id;
        vocab_probed   = true;
    }

    int32_t get_think_token_id() const {
        std::lock_guard<std::mutex> lock(mu);
        return think_token_id;
    }

    bool is_vocab_probed() const {
        std::lock_guard<std::mutex> lock(mu);
        return vocab_probed;
    }

    void mark_vocab_probed() {
        std::lock_guard<std::mutex> lock(mu);
        vocab_probed = true;
    }

    void note_tokens(const int32_t * tokens, int64_t n_tokens) {
        if (n_tokens <= 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(mu);
        total_tokens += uint64_t(n_tokens);
        if (tokens != nullptr && think_token_id >= 0) {
            for (int64_t t = 0; t < n_tokens; ++t) {
                if (tokens[t] == think_token_id) {
                    ++think_end_tokens;
                }
            }
        }
        dirty = true;
    }

    // Pure host-side accumulation for one layer visit across n_tokens x n_used routed slots.
    // ids:    [n_tokens * n_used] expert indices (< 0 ignored)
    // gates:  [n_tokens * n_used] router weights g_j (optional; 1.0 if null)
    // norms:  [n_tokens * n_used] expert output L2 norms ||f_j||_2 (optional; 0.0 if null)
    // tokens: [n_tokens] token IDs for </think> matching (optional)
    void record_layer_host(
            int32_t             phys_layer,
            int32_t             n_expert,
            int32_t             cycle,
            const std::string & tensor_name,
            int64_t             n_tokens,
            int32_t             n_used,
            const int32_t *     ids,
            const float *       gates,
            const float *       norms,
            const int32_t *     tokens,
            bool                pre_weighted = false) {
        if (phys_layer < 0 || n_expert <= 0 || n_tokens <= 0 || n_used <= 0 || ids == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(mu);
        ReapLayerStats & ls = layers[phys_layer];
        if (ls.n_expert == 0) {
            ls.init(phys_layer, n_expert, tensor_name);
        } else if (ls.tensor_name.empty() && !tensor_name.empty()) {
            ls.tensor_name = tensor_name;
        }
        if (ls.n_expert != n_expert) {
            return;
        }
        if (cycle >= 0 && cycle < 32) {
            ls.passes_mask |= (1u << uint32_t(cycle));
        }

        const int32_t tid = think_token_id;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const bool is_think = (tokens != nullptr && tid >= 0 && tokens[t] == tid);
            const size_t base = size_t(t) * size_t(n_used);
            for (int32_t j = 0; j < n_used; ++j) {
                const int32_t e = ids[base + size_t(j)];
                if (e < 0 || e >= n_expert) {
                    continue;
                }
                const float g = (gates != nullptr && std::isfinite(gates[base + size_t(j)])) ? gates[base + size_t(j)] : 1.0f;
                const float n = (norms != nullptr && std::isfinite(norms[base + size_t(j)])) ? norms[base + size_t(j)] : 0.0f;
                const double sal = pre_weighted ? double(std::fabs(n)) : double(g) * double(n);
                ls.call_count[size_t(e)]   += 1u;
                ls.gate_sum[size_t(e)]     += double(g);
                ls.saliency_sum[size_t(e)] += sal;
                if (is_think) {
                    ls.think_end_count[size_t(e)] += 1u;
                }
            }
        }
        dirty = true;
    }

    uint64_t get_total_tokens() const {
        std::lock_guard<std::mutex> lock(mu);
        return total_tokens;
    }

    uint64_t get_think_end_tokens() const {
        std::lock_guard<std::mutex> lock(mu);
        return think_end_tokens;
    }

    const ReapLayerStats * find_layer(int32_t phys_layer) const {
        const auto it = layers.find(phys_layer);
        return it != layers.end() ? &it->second : nullptr;
    }

    size_t num_layers() const {
        std::lock_guard<std::mutex> lock(mu);
        return layers.size();
    }

    const std::map<int32_t, ReapLayerStats> & all_layers() const {
        return layers;
    }

    static bool is_binary_path(const std::string & path) {
        auto ends_with = [&](const char * suf) {
            const size_t sl = std::strlen(suf);
            return path.size() >= sl && path.compare(path.size() - sl, sl, suf) == 0;
        };
        return ends_with(".bin") || ends_with(".reap");
    }

    bool save_json(const std::string & path) const {
        std::lock_guard<std::mutex> lock(mu);
        return save_json_locked(path);
    }

    bool save_binary(const std::string & path) const {
        std::lock_guard<std::mutex> lock(mu);
        return save_binary_locked(path);
    }

    bool save(const std::string & path) const {
        return is_binary_path(path) ? save_binary(path) : save_json(path);
    }

    bool flush() {
        std::lock_guard<std::mutex> lock(mu);
        if (out_path.empty() || !dirty || layers.empty()) {
            return true;
        }
        const bool ok = is_binary_path(out_path) ? save_binary_locked(out_path) : save_json_locked(out_path);
        if (ok) {
            dirty = false;
        }
        return ok;
    }

    bool load_binary(const std::string & path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            return false;
        }
        auto read_pod = [&](auto & v) -> bool {
            return bool(in.read(reinterpret_cast<char *>(&v), sizeof(v)));
        };
        uint32_t magic = 0, ver = 0, n_layers = 0;
        int32_t  tid = -1;
        uint64_t tot_tok = 0, think_tok = 0;
        if (!read_pod(magic) || magic != kBinaryMagic ||
            !read_pod(ver)   || ver   != kFormatVersion ||
            !read_pod(tid)   || !read_pod(tot_tok) || !read_pod(think_tok) || !read_pod(n_layers)) {
            return false;
        }
        std::map<int32_t, ReapLayerStats> loaded;
        for (uint32_t i = 0; i < n_layers; ++i) {
            int32_t  pil = -1, n_exp = 0;
            uint32_t pmask = 0, tlen = 0;
            if (!read_pod(pil) || !read_pod(n_exp) || !read_pod(pmask) || !read_pod(tlen)) {
                return false;
            }
            if (pil < 0 || n_exp <= 0 || n_exp > (1 << 20) || tlen > 4096u) {
                return false;
            }
            std::string tname(tlen, '\0');
            if (tlen > 0 && !in.read(&tname[0], std::streamsize(tlen))) {
                return false;
            }
            ReapLayerStats ls;
            ls.init(pil, n_exp, tname);
            ls.passes_mask = pmask;
            const size_t ne = size_t(n_exp);
            if (!in.read(reinterpret_cast<char *>(ls.call_count.data()),      std::streamsize(ne * sizeof(uint64_t))) ||
                !in.read(reinterpret_cast<char *>(ls.gate_sum.data()),        std::streamsize(ne * sizeof(double)))   ||
                !in.read(reinterpret_cast<char *>(ls.saliency_sum.data()),    std::streamsize(ne * sizeof(double)))   ||
                !in.read(reinterpret_cast<char *>(ls.think_end_count.data()), std::streamsize(ne * sizeof(uint64_t)))) {
                return false;
            }
            loaded.emplace(pil, std::move(ls));
        }
        std::lock_guard<std::mutex> lock(mu);
        reset_locked();
        think_token_id   = tid;
        vocab_probed     = (tid >= 0);
        total_tokens     = tot_tok;
        think_end_tokens = think_tok;
        layers           = std::move(loaded);
        return true;
    }

    bool load_json(const std::string & path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            return false;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        const std::string text = ss.str();
        if (text.empty()) {
            return false;
        }

        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
                ++pos;
            }
        };
        auto consume = [&](char c) -> bool {
            skip_ws();
            if (pos < text.size() && text[pos] == c) {
                ++pos;
                return true;
            }
            return false;
        };
        auto parse_str = [&](std::string & out) -> bool {
            skip_ws();
            if (pos >= text.size() || text[pos] != '"') {
                return false;
            }
            ++pos;
            out.clear();
            while (pos < text.size()) {
                char c = text[pos++];
                if (c == '"') {
                    return true;
                }
                if (c == '\\' && pos < text.size()) {
                    char esc = text[pos++];
                    if (esc == 'n') { out.push_back('\n'); }
                    else if (esc == 't') { out.push_back('\t'); }
                    else if (esc == 'r') { out.push_back('\r'); }
                    else { out.push_back(esc); }
                } else {
                    out.push_back(c);
                }
            }
            return false;
        };
        auto parse_i64 = [&](int64_t & out) -> bool {
            skip_ws();
            if (pos >= text.size()) {
                return false;
            }
            char * end = nullptr;
            const long long v = std::strtoll(text.c_str() + pos, &end, 10);
            if (end == text.c_str() + pos) {
                return false;
            }
            pos = size_t(end - text.c_str());
            out = int64_t(v);
            return true;
        };
        auto parse_u64 = [&](uint64_t & out) -> bool {
            skip_ws();
            if (pos >= text.size() || text[pos] == '-') {
                return false;
            }
            char * end = nullptr;
            const unsigned long long v = std::strtoull(text.c_str() + pos, &end, 10);
            if (end == text.c_str() + pos) {
                return false;
            }
            pos = size_t(end - text.c_str());
            out = uint64_t(v);
            return true;
        };
        auto parse_f64 = [&](double & out) -> bool {
            skip_ws();
            if (pos >= text.size()) {
                return false;
            }
            char * end = nullptr;
            const double v = std::strtod(text.c_str() + pos, &end);
            if (end == text.c_str() + pos || !std::isfinite(v)) {
                return false;
            }
            pos = size_t(end - text.c_str());
            out = v;
            return true;
        };
        auto parse_u64_array = [&](std::vector<uint64_t> & out) -> bool {
            if (!consume('[')) { return false; }
            out.clear();
            skip_ws();
            if (pos < text.size() && text[pos] == ']') {
                ++pos;
                return true;
            }
            while (true) {
                uint64_t v = 0;
                if (!parse_u64(v)) { return false; }
                out.push_back(v);
                if (consume(',')) { continue; }
                return consume(']');
            }
        };
        auto parse_f64_array = [&](std::vector<double> & out) -> bool {
            if (!consume('[')) { return false; }
            out.clear();
            skip_ws();
            if (pos < text.size() && text[pos] == ']') {
                ++pos;
                return true;
            }
            while (true) {
                double v = 0.0;
                if (!parse_f64(v)) { return false; }
                out.push_back(v);
                if (consume(',')) { continue; }
                return consume(']');
            }
        };

        if (!consume('{')) {
            return false;
        }
        uint64_t ver = 0;
        int32_t  tid = -1;
        uint64_t tot_tok = 0, think_tok = 0;
        std::map<int32_t, ReapLayerStats> loaded;

        skip_ws();
        while (pos < text.size() && text[pos] != '}') {
            std::string key;
            if (!parse_str(key) || !consume(':')) {
                return false;
            }
            if (key == "format") {
                std::string fmt;
                if (!parse_str(fmt) || fmt != "chonk.reap_trace") { return false; }
            } else if (key == "version") {
                if (!parse_u64(ver) || ver != kFormatVersion) { return false; }
            } else if (key == "think_token_id") {
                int64_t v = -1;
                if (!parse_i64(v)) { return false; }
                tid = int32_t(v);
            } else if (key == "total_tokens") {
                if (!parse_u64(tot_tok)) { return false; }
            } else if (key == "think_end_tokens") {
                if (!parse_u64(think_tok)) { return false; }
            } else if (key == "layers") {
                if (!consume('[')) { return false; }
                skip_ws();
                while (pos < text.size() && text[pos] != ']') {
                    if (!consume('{')) { return false; }
                    ReapLayerStats ls;
                    skip_ws();
                    while (pos < text.size() && text[pos] != '}') {
                        std::string lk;
                        if (!parse_str(lk) || !consume(':')) { return false; }
                        if (lk == "phys_layer") {
                            int64_t v = -1;
                            if (!parse_i64(v)) { return false; }
                            ls.phys_layer = int32_t(v);
                        } else if (lk == "n_expert") {
                            int64_t v = 0;
                            if (!parse_i64(v)) { return false; }
                            ls.n_expert = int32_t(v);
                        } else if (lk == "passes_mask") {
                            uint64_t v = 0;
                            if (!parse_u64(v)) { return false; }
                            ls.passes_mask = uint32_t(v);
                        } else if (lk == "tensor") {
                            if (!parse_str(ls.tensor_name)) { return false; }
                        } else if (lk == "call_count") {
                            if (!parse_u64_array(ls.call_count)) { return false; }
                        } else if (lk == "gate_sum") {
                            if (!parse_f64_array(ls.gate_sum)) { return false; }
                        } else if (lk == "saliency_sum") {
                            if (!parse_f64_array(ls.saliency_sum)) { return false; }
                        } else if (lk == "think_end_count") {
                            if (!parse_u64_array(ls.think_end_count)) { return false; }
                        } else {
                            return false;
                        }
                        if (!consume(',')) { break; }
                    }
                    if (!consume('}')) { return false; }
                    const size_t ne = size_t(std::max<int32_t>(0, ls.n_expert));
                    if (ls.phys_layer < 0 || ne == 0 ||
                        ls.call_count.size() != ne || ls.gate_sum.size() != ne ||
                        ls.saliency_sum.size() != ne || ls.think_end_count.size() != ne) {
                        return false;
                    }
                    loaded.emplace(ls.phys_layer, std::move(ls));
                    if (!consume(',')) { break; }
                }
                if (!consume(']')) { return false; }
            } else {
                return false;
            }
            if (!consume(',')) { break; }
        }
        if (!consume('}') || ver != kFormatVersion) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mu);
        reset_locked();
        think_token_id   = tid;
        vocab_probed     = (tid >= 0);
        total_tokens     = tot_tok;
        think_end_tokens = think_tok;
        layers           = std::move(loaded);
        return true;
    }

    bool load(const std::string & path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            return false;
        }
        uint32_t magic = 0;
        in.read(reinterpret_cast<char *>(&magic), sizeof(magic));
        in.close();
        return (magic == kBinaryMagic) ? load_binary(path) : load_json(path);
    }

    static ReapTracer & global() {
        static ReapTracer inst;
        return inst;
    }

private:
    static std::string escape_json(const std::string & s) {
        std::string out;
        out.reserve(s.size());
        for (char c : s) {
            if (c == '"' || c == '\\') {
                out.push_back('\\');
                out.push_back(c);
            } else if (c == '\n') {
                out += "\\n";
            } else if (c == '\r') {
                out += "\\r";
            } else if (c == '\t') {
                out += "\\t";
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

    void reset_locked() {
        layers.clear();
        total_tokens     = 0;
        think_end_tokens = 0;
        dirty            = false;
    }

    bool save_binary_locked(const std::string & path) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            return false;
        }
        auto write_pod = [&](const auto & v) -> bool {
            return bool(out.write(reinterpret_cast<const char *>(&v), sizeof(v)));
        };
        const uint32_t magic    = kBinaryMagic;
        const uint32_t ver      = kFormatVersion;
        const uint32_t n_layers = uint32_t(layers.size());
        if (!write_pod(magic) || !write_pod(ver) || !write_pod(think_token_id) ||
            !write_pod(total_tokens) || !write_pod(think_end_tokens) || !write_pod(n_layers)) {
            return false;
        }
        for (const auto & kv : layers) {
            const ReapLayerStats & ls = kv.second;
            const uint32_t tlen = uint32_t(ls.tensor_name.size());
            if (!write_pod(ls.phys_layer) || !write_pod(ls.n_expert) ||
                !write_pod(ls.passes_mask) || !write_pod(tlen)) {
                return false;
            }
            if (tlen > 0 && !out.write(ls.tensor_name.data(), std::streamsize(tlen))) {
                return false;
            }
            const size_t ne = size_t(ls.n_expert);
            if (!out.write(reinterpret_cast<const char *>(ls.call_count.data()),      std::streamsize(ne * sizeof(uint64_t))) ||
                !out.write(reinterpret_cast<const char *>(ls.gate_sum.data()),        std::streamsize(ne * sizeof(double)))   ||
                !out.write(reinterpret_cast<const char *>(ls.saliency_sum.data()),    std::streamsize(ne * sizeof(double)))   ||
                !out.write(reinterpret_cast<const char *>(ls.think_end_count.data()), std::streamsize(ne * sizeof(uint64_t)))) {
                return false;
            }
        }
        return bool(out.flush());
    }

    bool save_json_locked(const std::string & path) const {
        FILE * f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) {
            return false;
        }
        auto write_u64_arr = [&](const std::vector<uint64_t> & v) {
            std::fputc('[', f);
            for (size_t i = 0; i < v.size(); ++i) {
                if (i > 0) { std::fputc(',', f); }
                std::fprintf(f, "%llu", (unsigned long long) v[i]);
            }
            std::fputc(']', f);
        };
        auto write_f64_arr = [&](const std::vector<double> & v) {
            std::fputc('[', f);
            for (size_t i = 0; i < v.size(); ++i) {
                if (i > 0) { std::fputc(',', f); }
                const double x = std::isfinite(v[i]) ? v[i] : 0.0;
                std::fprintf(f, "%.12g", x);
            }
            std::fputc(']', f);
        };

        std::fprintf(f,
            "{\"format\":\"chonk.reap_trace\",\"version\":%u,\"think_token_id\":%d,"
            "\"total_tokens\":%llu,\"think_end_tokens\":%llu,\"layers\":[",
            kFormatVersion,
            think_token_id,
            (unsigned long long) total_tokens,
            (unsigned long long) think_end_tokens);

        bool first_layer = true;
        for (const auto & kv : layers) {
            const ReapLayerStats & ls = kv.second;
            if (!first_layer) {
                std::fputc(',', f);
            }
            first_layer = false;
            std::fprintf(f,
                "\n{\"phys_layer\":%d,\"n_expert\":%d,\"passes_mask\":%u,\"tensor\":\"%s\",\"call_count\":",
                ls.phys_layer,
                ls.n_expert,
                ls.passes_mask,
                escape_json(ls.tensor_name).c_str());
            write_u64_arr(ls.call_count);
            std::fputs(",\"gate_sum\":", f);
            write_f64_arr(ls.gate_sum);
            std::fputs(",\"saliency_sum\":", f);
            write_f64_arr(ls.saliency_sum);
            std::fputs(",\"think_end_count\":", f);
            write_u64_arr(ls.think_end_count);
            std::fputc('}', f);
        }
        std::fputs("\n]}\n", f);
        const bool ok = std::ferror(f) == 0;
        std::fclose(f);
        return ok;
    }

    mutable std::mutex                mu;
    std::atomic<bool>                 active_flag{false};
    std::string                       out_path;
    int32_t                           think_token_id   = -1;
    bool                              vocab_probed     = false;
    uint64_t                          total_tokens     = 0;
    uint64_t                          think_end_tokens = 0;
    bool                              dirty            = false;
    std::map<int32_t, ReapLayerStats> layers;
};

inline bool reap_trace_enabled() {
    return ReapTracer::global().enabled();
}

inline void reap_trace_init_from_env() {
    ReapTracer::global().init_from_env();
}

inline bool reap_trace_flush() {
    return ReapTracer::global().flush();
}

template <typename VocabT, typename UbatchT, typename TensorGetFn>
inline void reap_trace_record_ubatch(
        const VocabT & vocab,
        const UbatchT & ubatch,
        const std::vector<ReapTraceTap> & taps,
        TensorGetFn && tensor_get) {
    ReapTracer & tracer = ReapTracer::global();
    if (!tracer.enabled() || taps.empty()) {
        return;
    }
    if (!tracer.is_vocab_probed()) {
        const int32_t tid = int32_t(vocab.text_to_token("</think>"));
        if (tid >= 0) {
            tracer.set_think_token_id(tid);
        } else {
            tracer.mark_vocab_probed();
        }
    }
    tracer.note_tokens(ubatch.token, int64_t(ubatch.n_tokens));

    std::vector<int32_t> ids_buf;
    std::vector<float>   gates_buf;
    std::vector<float>   norms_buf;
    for (const ReapTraceTap & tap : taps) {
        if (tap.ids == nullptr || tap.gates == nullptr || tap.norms == nullptr) {
            continue;
        }
        const int32_t n_used   = int32_t(tap.ids->ne[0]);
        const int64_t n_tokens = int64_t(tap.ids->ne[1]);
        if (n_used <= 0 || n_tokens <= 0) {
            continue;
        }
        const size_t total = size_t(n_tokens) * size_t(n_used);
        ids_buf.resize(total);
        gates_buf.resize(total);
        norms_buf.resize(total);
        tensor_get(tap.ids,   ids_buf.data(),   total * sizeof(int32_t));
        tensor_get(tap.gates, gates_buf.data(), total * sizeof(float));
        tensor_get(tap.norms, norms_buf.data(), total * sizeof(float));
        const int32_t * tok_ptr = (ubatch.token != nullptr && int64_t(ubatch.n_tokens) == n_tokens)
            ? reinterpret_cast<const int32_t *>(ubatch.token)
            : nullptr;
        tracer.record_layer_host(
            tap.phys_layer, tap.n_expert, tap.cycle, tap.tensor_name,
            n_tokens, n_used,
            ids_buf.data(), gates_buf.data(), norms_buf.data(),
            tok_ptr, tap.pre_weighted);
    }
}

} // namespace chonk
