// Lane 2D of chonk v3.0: tiny DeepSeek-V4.1 models with random weights, with and without the MoE cache. No model file, no GPU.
//
// The MoE cache only runs on a device of type GPU. Here that device is a wrapper around the CPU backend whose memory is not
// host memory, so the scheduler copies as it does for a real GPU. The device claims the ops of the lookup within the graph, as
// the cache only warms up groups on such devices, but an eval callback keeps every lookup on the host (slot maps, uploads by
// the scheduler callback): the kernels of the lookup within the graph need CUDA and are not covered.
//
// DeepSeek-V4.1 has no dense layers and no MTP layers: every layer has experts, so 3 layers are 3 rows of the cache.

#include "chonk/chonk-ext.h"
#include "chonk/expert-key.h"
#include "chonk/expert-set.h"
#include "llama-cpp.h"
#include "llama-ext.h"
#include "llama-model.h"

#include "../../ggml/src/ggml-backend-impl.h"
#include "../../ggml/src/ggml-impl.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>

#undef NDEBUG
#include <cassert>

using namespace chonk;

// a copy of the declaration in src/llama-moe-cache.cpp
struct llama_test_moe_rows {
    int32_t n_rows = 0;
    std::vector<ggml_tensor *> banks;
    std::function<int32_t(int32_t)> row_of, visit_weight;
    std::function<int32_t(int32_t, int32_t)> slot_of, edge;
    std::function<bool(const chonk::VisitSchedule &)> set_schedule;
    std::function<int32_t()> next_row;
    std::function<std::array<size_t, 3>()> stats; // hits, misses, bytes
    std::function<std::vector<int32_t>()> prefill;
    std::function<int32_t(const chonk::ExpertSet &)> warm_up;
    std::function<bool(int32_t, std::vector<int32_t>)> lookup;
};
llama_test_moe_rows llama_test_make_moe_rows(ggml_backend_t backend, const std::vector<std::vector<ggml_tensor *>> & experts, int32_t n_slots, int32_t policy);

static const int32_t n_vocab  = 128;
static const int32_t n_embd   = 128;
static const int32_t n_expert = 16;
static const int32_t n_used   = 4;
static const int32_t n_slots  = 20; // more than one ubatch needs (16), fewer than the experts of 2 layers, so the cache evicts

// ---- a device of type GPU that computes on the CPU ----

static ggml_backend_dev_t cpu_dev() {
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
}

static ggml_backend_dev_t synth_dev();

static ggml_backend_buffer_type_t synth_buft() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name       = */ [](ggml_backend_buffer_type_t) { return "Synth"; },
            /* .alloc_buffer   = */ [](ggml_backend_buffer_type_t self, size_t size) {
                ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
                if (buf != nullptr) {
                    buf->buft = self;
                }
                return buf;
            },
            /* .alloc_buffer_n = */ nullptr,
            /* .get_alignment  = */ [](ggml_backend_buffer_type_t) { return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()); },
            /* .get_max_size   = */ nullptr,
            /* .get_alloc_size = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host        = */ nullptr, // not host memory
        },
        /* .device  = */ synth_dev(),
        /* .context = */ nullptr,
    };
    return &buft;
}

static int g_n_bulk = 0; // matmuls with experts for more tokens than the slot maps take (64)

static ggml_backend_t synth_init(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x2d, 0x41 };
    ggml_backend_i iface = {};
    iface.get_name      = [](ggml_backend_t) { return "Synth"; };
    iface.free          = [](ggml_backend_t b) { ggml_backend_free((ggml_backend_t) b->context); delete b; };
    iface.graph_compute = [](ggml_backend_t b, ggml_cgraph * gf) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            const ggml_tensor * node = ggml_graph_node(gf, i);
            g_n_bulk += node->op == GGML_OP_MUL_MAT_ID && node->src[2]->ne[1] > 64;
        }
        return ggml_backend_graph_compute((ggml_backend_t) b->context, gf);
    };
    return new ggml_backend { &guid, iface, dev, ggml_backend_cpu_init() };
}

static ggml_backend_dev_t synth_dev() {
    static ggml_backend_device dev = {};
    static ggml_backend_reg    reg = {};
    if (dev.reg == nullptr) {
        reg.api_version            = GGML_BACKEND_API_VERSION;
        reg.iface.get_name         = [](ggml_backend_reg_t) { return "Synth"; };
        reg.iface.get_device_count = [](ggml_backend_reg_t) { return (size_t) 1; };
        reg.iface.get_device       = [](ggml_backend_reg_t, size_t) { return synth_dev(); };
        dev.reg                    = &reg;
        dev.iface.get_name         = [](ggml_backend_dev_t) { return "Synth0"; };
        dev.iface.get_description  = [](ggml_backend_dev_t) { return "CPU behind a GPU device type"; };
        dev.iface.get_memory       = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = (size_t) 1 << 32; };
        dev.iface.get_type         = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        dev.iface.get_props        = [](ggml_backend_dev_t d, ggml_backend_dev_props * props) {
            *props = {};
            props->name        = "Synth0";
            props->description = "CPU behind a GPU device type";
            props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
            ggml_backend_dev_memory(d, &props->memory_free, &props->memory_total);
        };
        dev.iface.init_backend     = synth_init;
        dev.iface.get_buffer_type  = [](ggml_backend_dev_t) { return synth_buft(); };
        dev.iface.get_host_buffer_type = [](ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); };
        dev.iface.supports_op      = [](ggml_backend_dev_t, const ggml_tensor * op) {
            const char * id = ggml_internal_op_id(op);
            return (id != nullptr && strncmp(id, "ggml_internal_cache_", 20) == 0) || ggml_backend_dev_supports_op(cpu_dev(), op);
        };
        dev.iface.supports_buft    = [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return buft == synth_buft(); };
        // like CUDA: large ubatches copy the experts they use to the device
        dev.iface.offload_op       = [](ggml_backend_dev_t, const ggml_tensor * op) { return op->op == GGML_OP_MUL_MAT_ID && op->ne[2] >= 32; };
    }
    return &dev;
}

// ---- the models ----

struct fixture {
    const char * name;
    std::vector<uint32_t> ratios; // one per layer: 0 window only, 2 and 1 compressed
    std::vector<uint32_t> kv_src, idx_src, engram;
    int32_t   cand_src;
    ggml_type type;   // of the experts
    bool      scales; // one weight scale per expert

    int32_t n_layer() const { return (int32_t) ratios.size(); }
};

static gguf_context_ptr make_gguf(const fixture & f) {
    gguf_context_ptr ctx(gguf_init_empty());
    auto key = [](llm_kv k) { return llama_arch_kv_name(LLM_ARCH_DEEPSEEK41, k); };
    auto u32 = [&](llm_kv k, uint32_t v)     { gguf_set_val_u32 (ctx.get(), key(k).c_str(), v); };
    auto f32 = [&](llm_kv k, float v)        { gguf_set_val_f32 (ctx.get(), key(k).c_str(), v); };
    auto str = [&](llm_kv k, const char * v) { gguf_set_val_str (ctx.get(), key(k).c_str(), v); };
    auto arr = [&](llm_kv k, gguf_type t, const auto & v) { gguf_set_arr_data(ctx.get(), key(k).c_str(), t, v.data(), v.size()); };

    str(LLM_KV_GENERAL_ARCHITECTURE, llama_arch_name(LLM_ARCH_DEEPSEEK41));
    str(LLM_KV_TOKENIZER_MODEL, "no_vocab");
    u32(LLM_KV_VOCAB_SIZE,                n_vocab);
    u32(LLM_KV_CONTEXT_LENGTH,            256);
    u32(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    u32(LLM_KV_BLOCK_COUNT,               f.n_layer());
    u32(LLM_KV_FEED_FORWARD_LENGTH,       64);
    u32(LLM_KV_ATTENTION_HEAD_COUNT,      2);
    u32(LLM_KV_ATTENTION_HEAD_COUNT_KV,   1);
    u32(LLM_KV_ATTENTION_KEY_LENGTH,      64);
    u32(LLM_KV_ATTENTION_VALUE_LENGTH,    64);
    u32(LLM_KV_ROPE_DIMENSION_COUNT,      32);
    f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    u32(LLM_KV_ATTENTION_Q_LORA_RANK,     32);
    u32(LLM_KV_ATTENTION_SLIDING_WINDOW,  8);
    u32(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT, 2);
    u32(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,   32);
    f32(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE, 160000.0f);
    arr(LLM_KV_ATTENTION_COMPRESS_RATIOS,       GGUF_TYPE_UINT32, f.ratios);
    arr(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,      GGUF_TYPE_UINT32, f.kv_src);
    arr(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS, GGUF_TYPE_UINT32, f.idx_src);
    u32(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, 2);
    u32(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, 64);
    u32(LLM_KV_ATTENTION_INDEXER_TOP_K,      16);
    if (f.cand_src >= 0) {
        gguf_set_val_i32(ctx.get(), key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER).c_str(), f.cand_src);
        u32(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, 6);
        u32(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   4);
    }
    u32(LLM_KV_HYPER_CONNECTION_COUNT,               4);
    u32(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, 2);
    f32(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    u32(LLM_KV_HASH_LAYER_COUNT,           0);
    f32(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
    u32(LLM_KV_EXPERT_COUNT,               n_expert);
    u32(LLM_KV_EXPERT_USED_COUNT,          n_used);
    u32(LLM_KV_EXPERT_SHARED_COUNT,        1);
    u32(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, 64);
    u32(LLM_KV_EXPERT_GATING_FUNC,         LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS);
    f32(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.5f);
    gguf_set_val_bool(ctx.get(), key(LLM_KV_EXPERT_WEIGHTS_NORM).c_str(), true);

    if (const size_t n = f.engram.size()) {
        assert(n <= 2);
        const std::vector<uint64_t> mult    = { 76632096046245ull, 4839876093313ull, 35959672319349ull, 67716810739261ull, 51510806800915ull, 30921347202721ull };
        const std::vector<uint64_t> offsets = { 0, 101, 204, 311, 420, 533, 660, 791 };
        const std::vector<uint64_t> primes  = { 101, 103, 107, 109, 113, 127, 131, 137 };
        std::vector<int32_t> token_map(n_vocab);
        for (int32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = i % 61;
        }
        arr(LLM_KV_PLE_LAYERS, GGUF_TYPE_UINT32, f.engram);
        u32(LLM_KV_PLE_NGRAM_SIZE,             3);
        u32(LLM_KV_PLE_HEADS_PER_NGRAM,        2);
        u32(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, 64);
        arr(LLM_KV_PLE_LAYER_MULTIPLIERS, GGUF_TYPE_UINT64, std::vector<uint64_t>(mult.begin(),    mult.begin()    + 3*n));
        arr(LLM_KV_PLE_HEAD_OFFSETS,      GGUF_TYPE_UINT64, std::vector<uint64_t>(offsets.begin(), offsets.begin() + 4*n));
        arr(LLM_KV_PLE_HEAD_VOCAB_SIZES,  GGUF_TYPE_UINT64, std::vector<uint64_t>(primes.begin(),  primes.begin()  + 4*n));
        u32(LLM_KV_ENGRAM_PAD_TOKEN_ID,        2);
        arr(LLM_KV_ENGRAM_TOKEN_MAP,      GGUF_TYPE_INT32, token_map);
    }

    // tensors that are not listed are F32, the loader knows the shapes of the weights and only takes the type from here
    for (int32_t il = 0; il < f.n_layer(); ++il) {
        for (const char * proj : { "gate", "up", "down" }) {
            const std::string name = "blk." + std::to_string(il) + ".ffn_" + proj + "_exps.";
            auto add = [&](const char * suffix, ggml_type type, int64_t n) {
                ggml_tensor t = {};
                std::fill_n(t.ne, GGML_MAX_DIMS, 1);
                t.ne[0] = n;
                t.type  = type;
                ggml_set_name(&t, (name + suffix).c_str());
                gguf_add_tensor(ctx.get(), &t);
            };
            add("weight", f.type, 32);
            if (f.scales) {
                add("scale", GGML_TYPE_F32, n_expert);
            }
        }
    }
    return ctx;
}

static void set_weights(ggml_tensor * t, void *) {
    std::mt19937 rng(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(t));
    for (float & v : data) {
        v = dist(rng);
    }
    if (std::string(t->name).find("_exps.scale") != std::string::npos) {
        for (float & v : data) {
            v = 1.0f + 5.0f*v; // far enough from 1 that a lost scale shows in the logits
        }
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, data.data(), raw.data(), 0, ggml_nelements(t)/t->ne[0], t->ne[0], nullptr);
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
}

static llama_model_ptr make_model(const fixture & f, bool synth) {
    const auto gguf = make_gguf(f);
    llama_model_params params = llama_model_default_params();
    ggml_backend_dev_t devs[] = { synth ? synth_dev() : nullptr, nullptr };
    const llama_model_tensor_buft_override cmoe[] = { { "\\.ffn_(up|down|gate)_exps", ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    params.devices = devs;
    params.tensor_buft_overrides = synth ? cmoe : nullptr;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_weights, nullptr, params));
    assert(model);
    return model;
}

static std::vector<std::vector<ggml_tensor *>> experts_of(const llama_model & model) {
    std::vector<std::vector<ggml_tensor *>> res;
    for (const auto & l : model.layers) {
        res.push_back({ l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps });
    }
    return res;
}

// ---- the runs ----

static std::string g_log;

using trace = std::vector<std::vector<std::vector<int32_t>>>; // [graph][layer] experts, empty for a layer that did not run

struct result {
    std::vector<llama_token> tokens;
    std::vector<float> logits;
    llama_chonk_live_stats first, before, after; // after the first token, before and after the greedy steps
    llama_chonk_runtime_status status;
    int n_bulk;
};

static const int n_prompt = 112;
static const int n_steps  = 32;

static result run(llama_model * model, size_t cache_bytes, trace * out = nullptr) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx           = 256;
    params.n_batch         = 128;
    params.n_ubatch        = 96;
    params.n_threads       = 4;
    params.n_threads_batch = 4;
    params.moe_cache_size  = cache_bytes;
    params.cb_eval = [](ggml_tensor *, bool ask, void *) { return !ask; }; // keeps the lookups on the host
    if (out != nullptr) {
        params.cb_eval_user_data = out;
        params.cb_eval = [](ggml_tensor * t, bool ask, void * ud) {
            int il = -1;
            if (sscanf(t->name, "ffn_moe_topk-%d", &il) != 1) {
                return !ask;
            }
            if (!ask) {
                auto & tr = *(trace *) ud;
                if (tr.empty() || il == 0) {
                    tr.emplace_back(64);
                }
                for (int64_t i = 0; i < t->ne[1]; ++i) {
                    const auto * ids = (const int32_t *) ((const char *) t->data + i*t->nb[1]);
                    tr.back()[il].insert(tr.back()[il].end(), ids, ids + t->ne[0]);
                }
            }
            return true;
        };
    }
    g_log.clear();
    g_n_bulk = 0;
    llama_context_ptr ctx(llama_init_from_model(model, params));
    if (!ctx) {
        fputs(g_log.c_str(), stderr);
    }
    assert(ctx);
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));

    result res;
    llama_pos pos = 0;
    auto decode = [&](const std::vector<llama_token> & tokens) { // returns the next token
        llama_batch_ext_clear(batch.get());
        for (llama_token t : tokens) {
            const int32_t i = llama_batch_ext_add_token(batch.get(), 0, t);
            assert(i >= 0);
            llama_batch_ext_set_pos(batch.get(), i, &pos);
            pos++;
            llama_batch_ext_set_output_logits(batch.get(), i, (size_t) i + 1 == tokens.size());
        }
        assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        res.logits.insert(res.logits.end(), logits, logits + n_vocab);
        return (llama_token) (std::max_element(logits, logits + n_vocab) - logits);
    };

    decode({ 5 });
    res.first = llama_chonk_get_live_stats(ctx.get());
    // Two ubatches: 96 tokens that copy their experts in bulk (over 64), 15 that use the slot maps. Only the last token has logits,
    // so the layers after the last KV source run on no rows in the first ubatch and on the attention window in the second.
    std::vector<llama_token> prompt;
    for (int i = 1; i < n_prompt; ++i) {
        prompt.push_back((i*37 + i*i) % n_vocab);
    }
    llama_token next = decode(prompt);
    res.before = llama_chonk_get_live_stats(ctx.get());
    for (int i = 0; i < n_steps; ++i) {
        res.tokens.push_back(next);
        next = decode({ next });
    }
    res.after  = llama_chonk_get_live_stats(ctx.get());
    res.status = llama_chonk_get_runtime_status(ctx.get());
    res.n_bulk = g_n_bulk;
    return res;
}

static void check_same(const char * what, const result & ref, const result & cur) {
    assert(ref.logits.size() == cur.logits.size() && ref.logits.size() == (size_t) (n_steps + 2)*n_vocab);
    float err = 0.0f, largest = 0.0f;
    for (size_t i = 0; i < ref.logits.size(); ++i) {
        assert(std::isfinite(ref.logits[i]) && std::isfinite(cur.logits[i]));
        err     = std::max(err, std::fabs(ref.logits[i] - cur.logits[i]));
        largest = std::max(largest, std::fabs(ref.logits[i]));
    }
    printf("  %-34s max_abs_err %.3g (largest logit %.3g), %d greedy tokens %s\n", what, err, largest, n_steps,
        ref.tokens == cur.tokens ? "identical" : "DIFFERENT");
    assert(largest > 0.1f);
    assert(err <= 1e-4f);
    assert(ref.tokens == cur.tokens);
}

static void set_expert_set(const std::string & path) {
#ifdef _WIN32
    _putenv_s("LLAMA_CHONK_EXPERT_SET", path.c_str());
#else
    setenv("LLAMA_CHONK_EXPERT_SET", path.c_str(), 1);
#endif
}

// S1 and S4 on the weights of the model: one row per layer, no expert twice, and the warm-up fills the slots in the order of the set
static void check_rows(const llama_model & model, const ExpertSet & set, const std::vector<ExpertKey> & warm) {
    const auto experts = experts_of(model);
    const int32_t n_layer = (int32_t) experts.size();
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    const auto rows = llama_test_make_moe_rows(backend.get(), experts, n_slots, 0);
    assert(rows.n_rows == n_layer);

    std::set<std::pair<int32_t, int32_t>> keys;
    std::set<const void *> data;
    for (int32_t il = 0; il < n_layer; ++il) {
        assert(rows.row_of(il) == il && rows.visit_weight(il) == 1);
        for (int32_t e = 0; e < n_expert; ++e) {
            assert(keys.insert({ rows.row_of(il), e }).second);
            for (const auto * w : experts[il]) {
                assert(data.insert((const char *) w->data + e*w->nb[2]).second);
            }
        }
    }
    assert(keys.size() == (size_t) n_layer*n_expert && data.size() == 3*keys.size());

    assert(warm.size() == (size_t) n_slots && rows.warm_up(set) == n_slots);
    std::set<int32_t> slots;
    for (const auto & k : warm) {
        const int32_t s = rows.slot_of(k.row, k.expert);
        assert(s >= 0 && s < n_slots && slots.insert(s).second);
        for (size_t ip = 0; ip < rows.banks.size(); ++ip) {
            const auto * w = experts[k.row][ip];
            assert(memcmp((const char *) rows.banks[ip]->data + s*w->nb[2], (const char *) w->data + k.expert*w->nb[2], w->nb[2]) == 0);
        }
    }
    printf("  %d rows, %zu experts, no duplicates, warm-up filled %zu slots in the order of the set\n", rows.n_rows, keys.size(), slots.size());
}

static void test_model(const fixture & f) {
    const int32_t n_layer = f.n_layer();
    printf("%s: %d layers, %s experts%s\n", f.name, n_layer, ggml_type_name(f.type), f.scales ? " with weight scales" : "");
    const auto cpu   = make_model(f, false);
    const auto synth = make_model(f, true);

    trace tr;
    const result ref = run(cpu.get(), 0, &tr);
    assert(!ref.status.moe_cache && ref.after.hits + ref.after.misses == 0);
    check_same("CPU, no trace", ref, run(cpu.get(), 0));
    check_same("experts on the CPU, no cache", ref, run(synth.get(), 0));

    // the size of n_slots slots and the spare one, the rest is alignment
    const auto experts = experts_of(*synth);
    size_t bytes = 1024;
    for (const auto * w : experts[0]) {
        assert(ggml_backend_buffer_is_host(w->buffer) && w->type == f.type);
        bytes += w->nb[2]*(n_slots + 1);
    }
    auto check_stats = [&](const result & r, size_t max_first_hits) {
        // one group, as all the layers have the same shapes, and one row per layer
        // a group with weight scales of the experts has no state on the device
        assert(r.status.moe_cache && r.status.n_groups == 1 && r.status.n_groups_in_graph == (f.scales ? 0 : 1));
        assert(r.after.layers == (size_t) n_layer && r.after.slots == (size_t) n_slots);
        // each layer looks up its experts exactly once per token: nothing goes around the cache, nothing is counted twice
        const uint64_t per_token = n_layer*n_used;
        assert(r.first.hits + r.first.misses == per_token);
        assert(r.first.hits <= max_first_hits && (r.first.hits > 0) == (max_first_hits > 0));
        const uint64_t hits   = r.after.hits   - r.before.hits;
        const uint64_t misses = r.after.misses - r.before.misses;
        printf("  %-34s first token %zu of %zu hits, then %zu hits and %zu misses in %d steps\n", "", (size_t) r.first.hits, (size_t) per_token,
            (size_t) hits, (size_t) misses, n_steps);
        assert(hits + misses == n_steps*per_token);
        assert(hits > 0 && misses > 0 && r.after.cpu_misses == 0);
        // the large ubatch: the device computes all the layers but the last one, which has no rows
        assert(r.n_bulk == 3*(n_layer - 1));
    };

    const result cold = run(synth.get(), bytes);
    check_same("MoE cache, cold start", ref, cold);
    check_stats(cold, 0);
    assert(g_log.find("of the expert set") == std::string::npos);

    // an expert set made as for a real model: the experts of each layer by how often the reference run selected them
    std::vector<ExpertSet::Row> rows;
    const auto path = (std::filesystem::temp_directory_path() / "test-chonk-deepseek41-2d.txt").string();
    {
        std::ofstream file(path);
        for (int32_t il = 0; il < n_layer; ++il) {
            std::vector<int32_t> count(n_expert), order(n_expert);
            for (const auto & graph : tr) {
                for (int32_t e : graph[il]) {
                    count[e]++;
                }
            }
            for (int32_t e = 0; e < n_expert; ++e) {
                order[e] = e;
            }
            std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return count[a] > count[b]; });
            rows.push_back({ il, ggml_get_name(experts[il][0]), 1 });
            file << rows.back().tensor << ":";
            for (int32_t e : order) {
                file << " " << e;
            }
            file << "\n";
        }
    }
    const auto set = ExpertSet::load(nullptr, path);
    assert(set && set->n_expert == n_expert && set->order.size() == (size_t) n_layer);
    const auto keys = set->warm_order(rows, n_slots);
    for (size_t i = 0; i < keys.size(); ++i) { // the best expert of each layer first
        assert(keys[i].row == (int32_t) i % n_layer && keys[i].expert == set->order.at(rows[keys[i].row].tensor)[i/n_layer]);
    }
    check_rows(*synth, *set, keys);

    // the first token can only hit the experts that the set put in the slots, less those that a miss of an earlier layer evicts
    size_t first_hits = 0;
    for (const auto & k : keys) {
        first_hits += std::count(tr[0][k.row].begin(), tr[0][k.row].end(), k.expert);
    }
    assert(first_hits > 0);
    set_expert_set(path);
    const result warm = run(synth.get(), bytes);
    set_expert_set("");
    std::filesystem::remove(path);
    check_same("MoE cache with an expert set", ref, warm);
    // also the group with weight scales, which the cache only looks up on the host
    assert(g_log.find("copied " + std::to_string(n_slots) + " experts of the expert set to " + std::to_string(n_slots) + " slots") != std::string::npos);
    check_stats(warm, first_hits);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        g_log += text;
        if (level >= GGML_LOG_LEVEL_ERROR && level != GGML_LOG_LEVEL_CONT) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();

    // window only, KV and index source, a layer that reuses both and runs on fewer rows
    // MXFP4 is what the conversion of DeepSeek-V4.1 writes, NVFP4 needs a weight scale
    test_model({ "ds41-3", { 0, 2, 2 }, { 1 }, { 1 }, { 1 }, -1, GGML_TYPE_MXFP4, false });
    test_model({ "ds41-3-scaled", { 0, 2, 2 }, { 1 }, { 1 }, { 1 }, -1, GGML_TYPE_NVFP4, true });
    // the layers of test-llama-archs: both ratios, two Engram layers, top-k reuse and a layer that searches the candidates of layer 4
    test_model({ "ds41-6", { 0, 0, 2, 2, 1, 1 }, { 2, 4 }, { 2, 4, 5 }, { 1, 3 }, 4, GGML_TYPE_F32, false });

    llama_backend_free();
    printf("OK\n");
    return 0;
}
