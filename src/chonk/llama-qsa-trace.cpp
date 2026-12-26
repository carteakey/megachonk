#include "llama-qsa-trace.h"

#include "../llama-batch.h"
#include "../llama-impl.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

struct trace_file {
    FILE *     file = nullptr;
    std::mutex mutex;

    trace_file() {
        const char * path = std::getenv("CHONK_QSA_TRACE_OUT");
        if (path == nullptr || path[0] == '\0') {
            return;
        }
        file = ggml_fopen(path, "ab");
        if (file == nullptr) {
            LLAMA_LOG_ERROR("%s: cannot open CHONK_QSA_TRACE_OUT=%s, the QSA trace is off\n", __func__, path);
        } else {
            LLAMA_LOG_WARN("%s: writing the QSA trace, with the token ids, to %s\n", __func__, path);
        }
    }

    ~trace_file() {
        if (file) {
            fclose(file);
        }
    }

    void record(uint32_t kind, const std::vector<uint32_t> & payload) {
        const uint32_t head[4] = { 0x54415351u, 1, kind, (uint32_t) (payload.size()*sizeof(uint32_t)) };

        if (fwrite(head, sizeof(head), 1, file) != 1 || fwrite(payload.data(), sizeof(uint32_t), payload.size(), file) != payload.size()) {
            LLAMA_LOG_ERROR("%s: write failed, the QSA trace stops here\n", __func__);
            fclose(file);
            file = nullptr;
        }
    }
};

trace_file & get_trace() {
    static trace_file trace;
    return trace;
}

}

bool llama_qsa_trace_enabled() {
    static const bool enabled = get_trace().file != nullptr;
    return enabled;
}

void llama_qsa_trace_write(const llama_ubatch & ubatch, const std::vector<llama_qsa_trace_layer> & layers) {
    auto & trace = get_trace();

    std::lock_guard<std::mutex> lock(trace.mutex);
    if (trace.file == nullptr) {
        return;
    }

    const uint32_t n_tokens = ubatch.n_tokens;

    std::vector<uint32_t> buf;
    buf.reserve(1 + 3*(size_t) n_tokens);
    buf.push_back(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        buf.push_back((uint32_t) ubatch.pos[i]);
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        buf.push_back((uint32_t) ubatch.seq_id[i][0]);
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        buf.push_back((uint32_t) (ubatch.token ? ubatch.token[i] : -1));
    }
    trace.record(0, buf);

    const uint32_t i_first = n_tokens <= LLAMA_QSA_TRACE_MAX_ROWS ? 0 : n_tokens - 1;
    const uint32_t n_rows  = n_tokens - i_first;

    for (const auto & l : layers) {
        if (trace.file == nullptr) {
            return;
        }

        const uint32_t n_top = (uint32_t) l.top_k->ne[0];
        const size_t   n     = (size_t) n_rows*n_top;

        GGML_ASSERT(l.top_k->ne[1] == n_tokens && ggml_is_contiguous(l.top_k) && l.top_k->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_nelements(l.score) == ggml_nelements(l.top_k) && ggml_is_contiguous(l.score) && l.score->type == GGML_TYPE_F32);

        const size_t offs = (size_t) i_first*n_top*sizeof(uint32_t);

        buf.assign({ (uint32_t) l.il, l.kpool, i_first, n_rows, n_top });
        buf.resize(5 + 2*n);
        ggml_backend_tensor_get(l.top_k, buf.data() + 5,     offs, n*sizeof(uint32_t));
        ggml_backend_tensor_get(l.score, buf.data() + 5 + n, offs, n*sizeof(uint32_t));
        trace.record(1, buf);
    }

    if (trace.file != nullptr) {
        fflush(trace.file);
    }
}
