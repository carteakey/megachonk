#pragma once

#include "ggml-cpp.h"
#include <utility>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace chonk_db {
inline void require(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error("chonk.dualbank.v1: " + message);
}

// GGML_TYPE_COUNT means ordinary loader. Do not interpret vendor metadata unless opted in.
inline bool stream_enabled() {
    const char * turbo = std::getenv("CHONK_TURBO");
    const char * flag = std::getenv("CHONK_DUALBANK_STREAM");
    if (flag && flag[0] != '\0') {
        return !std::strcmp(flag, "1");
    }
    return turbo && !std::strcmp(turbo, "1");
}

// Reference CPU splitter matching ggml_internal_dualbank_split on CUDA:
// code >= 0 -> hot_ids[i] = code, cold_ids[i] = -1
// code <  0 -> hot_ids[i] = -1,   cold_ids[i] = ~code
inline void split_ids_ref(const int32_t * ids, int64_t n_ids, const int32_t * map,
                          int64_t n_expert, int32_t hot, int32_t cold,
                          int32_t * hot_ids, int32_t * cold_ids) {
    for (int64_t i = 0; i < n_ids; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert) {
            hot_ids[i]  = -1;
            cold_ids[i] = -1;
            continue;
        }
        const int32_t code = map[e];
        if (code >= 0) {
            hot_ids[i]  = code < hot ? code : -1;
            cold_ids[i] = -1;
        } else {
            const int32_t c = ~code;
            hot_ids[i]  = -1;
            cold_ids[i] = (c >= 0 && c < cold) ? c : -1;
        }
    }
}

inline ggml_type detect(const gguf_context * g, size_t files) {
    const char * flag = std::getenv("CHONK_DUALBANK_ENABLE");
    if (!flag || std::strcmp(flag, "1") || !g) return GGML_TYPE_COUNT;
    const auto v = gguf_find_key(g, "chonk.dualbank.version");
    const auto h = gguf_find_key(g, "chonk.dualbank.hot_type");
    const auto c = gguf_find_key(g, "chonk.dualbank.cold_type");
    if (v < 0 && h < 0 && c < 0) return GGML_TYPE_COUNT;
    require(files == 1 && gguf_get_version(g) == 3 && gguf_get_alignment(g) == 32,
            "expected one GGUF v3 file with alignment 32");
    require(v >= 0 && gguf_get_kv_type(g,v) == GGUF_TYPE_UINT32 && gguf_get_val_u32(g,v) == 1,
            "bad version");
    require(h >= 0 && gguf_get_kv_type(g,h) == GGUF_TYPE_STRING &&
            !std::strcmp(gguf_get_val_str(g,h), "MXFP4"), "expected MXFP4 hot_type");
    require(c >= 0 && gguf_get_kv_type(g,c) == GGUF_TYPE_STRING, "missing cold_type");
    const std::string type = gguf_get_val_str(g,c);
    if (type == "IQ3_S") return GGML_TYPE_IQ3_S;
    require(type == "IQ3_XXS" || type == "IQ2_S", "unsupported cold_type");
    return type == "IQ2_S" ? GGML_TYPE_IQ2_S : GGML_TYPE_IQ3_XXS;
}

struct layer {
    std::string name;
    int hot = 0, cold = 0;
    ggml_tensor * map = nullptr;
    ggml_tensor * anchor = nullptr;

    void inspect(const gguf_context * g, ggml_type iq, int bid, const std::string & stem,
                 int64_t k, int64_t rows, int64_t experts) {
        const auto key = "blk." + std::to_string(bid) + ".ffn_exp_bank_map";
        const auto m = gguf_find_tensor(g, key.c_str());
        require(m >= 0 && gguf_get_tensor_type(g,m) == GGML_TYPE_I16, key + " missing or not I16");
        const auto dims = gguf_get_tensor_ne(g,m);
        require(experts > 0 && experts <= 32768 && dims[0] == experts &&
                dims[1] == 1 && dims[2] == 1 && dims[3] == 1, key + " expert count mismatch");
        require(gguf_find_tensor(g,(stem+".weight").c_str()) < 0, stem + " also has stock weight");
        auto count = [&](const std::string & suffix, ggml_type type) {
            const auto id = gguf_find_tensor(g,(stem+suffix).c_str());
            if (id < 0) return 0;
            const auto n = gguf_get_tensor_ne(g,id);
            require(gguf_get_tensor_type(g,id) == type && k%256 == 0 && n[0] == k &&
                    n[1] == rows && n[2] > 0 && n[2] <= experts && n[3] == 1,
                    stem + suffix + " wrong shape or type");
            return int(n[2]);
        };
        const int h = count(".hot.weight", GGML_TYPE_MXFP4);
        const int c = count(".cold.weight", iq);
        require(h+c == experts && (name.empty() || (hot == h && cold == c)),
                key + " hot/cold count mismatch for " + stem);
        name = key;
        hot = h;
        cold = c;
    }

    std::vector<int> decode(const void * data, size_t bytes) const {
        static_assert(sizeof(int) == 4, "M102 requires I32");
        const size_t n = size_t(hot + cold);
        require(data && n && bytes == n*2, name + " byte count mismatch");
        std::vector<bool> seen(n);
        std::vector<int> out(n);
        for (size_t e = 0; e < n; ++e) {
            int16_t raw;
            std::memcpy(&raw, static_cast<const char *>(data) + 2*e, 2);
            const int code = raw;
            const auto where = name + " expert " + std::to_string(e) + " code " + std::to_string(code);
            require(code >= -cold && code < hot, where + " slot out of range");
            const size_t index = size_t(code + cold);
            require(!seen[index], where + " duplicate slot");
            seen[index] = true;
            // Homogeneous MUL_MAT_ID wants an unsigned local index even for all-IQ layers.
            out[e] = hot ? code : ~code;
        }
        return out;
    }

    auto upload(ggml_backend_buffer_type_t buft, const std::vector<int> & codes, bool no_alloc) {
        require(codes.size() == size_t(hot+cold), name + " upload count mismatch");
        ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        chonk_db::require(bool(ctx), "map context allocation failed");
        map = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, codes.size());
        ggml_set_name(map, name.c_str());
        std::vector<ggml_backend_buffer_ptr> buffers;
        buffers.emplace_back(no_alloc ? ggml_backend_buft_alloc_buffer(buft, 0) :
                             ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
        chonk_db::require(bool(buffers.front()), "map buffer allocation failed");
        ggml_backend_buffer_set_usage(buffers.front().get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (no_alloc) map->buffer = buffers.front().get();
        else ggml_backend_tensor_set(map, codes.data(), 0, ggml_nbytes(map));
        return std::make_pair(std::move(ctx), std::move(buffers));
    }
};

struct projection {
    layer * slots;
    ggml_tensor * mx;
    ggml_tensor * iq;
};
} // namespace chonk_db
