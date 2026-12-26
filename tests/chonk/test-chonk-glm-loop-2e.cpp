// Lane 2E of chonk v3.0: a tiny GLM-5.4 (glm-loop) model with random weights, with and without the MoE cache. No GPU.
//
// 5 physical layers: 0 and 1, the loop 2..3 that runs twice, and 4. That makes 7 visits, and the second cycle has the KV
// slots 5 and 6. Each layer has 8 experts and uses 2. The model is written to a GGUF file and loaded with mmap.
//
// The MoE cache only runs on a device of type GPU. Here that device is a wrapper around the CPU backend whose memory is not
// host memory. An eval callback keeps every lookup on the host: the kernels of the lookup within the graph need CUDA and
// are not covered.

#include "chonk/chonk-ext.h"
#include "chonk/expert-key.h"
#include "chonk/expert-set.h"
#include "chonk/expert-store.h"
#include "chonk/visit-schedule.h"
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
#include <functional>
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
static const int32_t n_phys   = 5;
static const int32_t n_visit  = 7;
static const int32_t n_expert = 8;
static const int32_t n_used   = 2;
static const int32_t n_swa    = 8;

static const std::vector<int32_t> visit_phys = { 0, 1, 2, 3, 2, 3, 4 };
static const std::vector<int32_t> visit_slot = { 0, 1, 2, 3, 5, 6, 4 };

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

static ggml_backend_t synth_init(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x2e, 0x54 };
    ggml_backend_i iface = {};
    iface.get_name      = [](ggml_backend_t) { return "Synth"; };
    iface.free          = [](ggml_backend_t b) { ggml_backend_free((ggml_backend_t) b->context); delete b; };
    iface.graph_compute = [](ggml_backend_t b, ggml_cgraph * gf) { return ggml_backend_graph_compute((ggml_backend_t) b->context, gf); };
    return new ggml_backend { &guid, iface, dev, ggml_backend_cpu_init() };
}

// the weights that the MoE cache pinned, in order. The device refuses to pin more than g_pin_budget bytes.
static std::vector<const void *> g_pins;
static size_t g_pin_budget = 0;
static size_t g_pin_bytes  = 0;

static bool synth_pin(void * ptr, size_t size) {
    if (g_pin_bytes + size > g_pin_budget) {
        return false;
    }
    g_pin_bytes += size;
    g_pins.push_back(ptr);
    return true;
}
static void synth_unpin(void *) {}

static ggml_backend_dev_t synth_dev() {
    static ggml_backend_device dev = {};
    static ggml_backend_reg    reg = {};
    if (dev.reg == nullptr) {
        reg.api_version            = GGML_BACKEND_API_VERSION;
        reg.iface.get_name         = [](ggml_backend_reg_t) { return "Synth"; };
        reg.iface.get_device_count = [](ggml_backend_reg_t) { return (size_t) 1; };
        reg.iface.get_device       = [](ggml_backend_reg_t, size_t) { return synth_dev(); };
        reg.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
            return strcmp(name, "ggml_backend_register_host_buffer")   == 0 ? (void *) synth_pin :
                   strcmp(name, "ggml_backend_unregister_host_buffer") == 0 ? (void *) synth_unpin : nullptr;
        };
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
            props->caps.mmap_support = true;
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
    }
    return &dev;
}

// ---- the model ----

static void set_weights(ggml_tensor * t, void *) {
    std::mt19937 rng(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(t));
    for (float & v : data) {
        v = dist(rng);
    }
    assert(t->type == GGML_TYPE_F32);
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static void write_model(const std::string & path) {
    gguf_context_ptr ctx(gguf_init_empty());
    auto key = [](llm_kv k) { return llama_arch_kv_name(LLM_ARCH_GLM_LOOP, k); };
    auto u32 = [&](llm_kv k, uint32_t v)     { gguf_set_val_u32(ctx.get(), key(k).c_str(), v); };
    auto f32 = [&](llm_kv k, float v)        { gguf_set_val_f32(ctx.get(), key(k).c_str(), v); };
    auto str = [&](llm_kv k, const char * v) { gguf_set_val_str(ctx.get(), key(k).c_str(), v); };

    str(LLM_KV_GENERAL_ARCHITECTURE, llama_arch_name(LLM_ARCH_GLM_LOOP));
    str(LLM_KV_TOKENIZER_MODEL, "no_vocab");
    u32(LLM_KV_VOCAB_SIZE,                 n_vocab);
    u32(LLM_KV_CONTEXT_LENGTH,             512);
    u32(LLM_KV_EMBEDDING_LENGTH,           n_embd);
    u32(LLM_KV_BLOCK_COUNT,                n_phys);
    u32(LLM_KV_LEADING_DENSE_BLOCK_COUNT,  0);
    u32(LLM_KV_FEED_FORWARD_LENGTH,        64);
    u32(LLM_KV_ATTENTION_HEAD_COUNT,       2);
    u32(LLM_KV_ATTENTION_HEAD_COUNT_KV,    1); // the MLA cache holds one latent head
    u32(LLM_KV_ATTENTION_KEY_LENGTH,       96);
    u32(LLM_KV_ATTENTION_VALUE_LENGTH,     64);
    u32(LLM_KV_ROPE_DIMENSION_COUNT,       32);
    u32(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   64);
    u32(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, 64);
    u32(LLM_KV_ATTENTION_Q_LORA_RANK,      64);
    u32(LLM_KV_ATTENTION_KV_LORA_RANK,     64);
    f32(LLM_KV_ATTENTION_LAYERNORM_EPS,     1e-5f);
    f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    u32(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, 4);
    u32(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, 64);
    u32(LLM_KV_ATTENTION_INDEXER_TOP_K,      8); // fewer than the prompt has tokens, so the selection matters
    u32(LLM_KV_ATTENTION_SLIDING_WINDOW,     n_swa);
    u32(LLM_KV_LOOP_START, 2);
    u32(LLM_KV_LOOP_END,   4);
    u32(LLM_KV_LOOP_COUNT, 2);
    const uint32_t indexer[n_phys] = { 1, 0, 1, 0, 0 };
    gguf_set_arr_data(ctx.get(), key(LLM_KV_ATTENTION_INDEXER_TYPES).c_str(), GGUF_TYPE_UINT32, indexer, n_phys);
    u32(LLM_KV_EXPERT_COUNT,               n_expert);
    u32(LLM_KV_EXPERT_USED_COUNT,          n_used);
    u32(LLM_KV_EXPERT_SHARED_COUNT,        1);
    u32(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, 64);

    // the loader makes the tensors, then they go to the file with their data
    ggml_backend_dev_t devs[] = { nullptr };
    llama_model_params params = llama_model_default_params();
    params.devices = devs;
    llama_model_ptr model(llama_model_init_from_user(ctx.get(), set_weights, nullptr, params));
    assert(model);
    for (const auto & t : llama_internal_get_tensor_map(model.get())) {
        assert(gguf_find_tensor(ctx.get(), t.first.c_str()) < 0); // no weight twice
        gguf_add_tensor(ctx.get(), t.second);
    }
    assert(gguf_find_tensor(ctx.get(), "blk.4.ffn_up_exps.weight") >= 0 && gguf_find_tensor(ctx.get(), "blk.5.ffn_up_exps.weight") < 0);
    assert(gguf_write_to_file(ctx.get(), path.c_str(), false));
}

static llama_model_ptr load_model(const std::string & path, bool synth, int32_t window = n_swa) {
    llama_model_params params = llama_model_default_params();
    ggml_backend_dev_t devs[] = { synth ? synth_dev() : nullptr, nullptr };
    const llama_model_tensor_buft_override cmoe[] = { { "\\.ffn_(up|down|gate)_exps", ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    llama_model_kv_override kv[2] = {};
    snprintf(kv[0].key, sizeof(kv[0].key), "%s", llama_arch_kv_name(LLM_ARCH_GLM_LOOP, LLM_KV_ATTENTION_SLIDING_WINDOW).c_str());
    kv[0].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
    kv[0].val_i64 = window;
    params.devices = devs;
    params.kv_overrides = kv;
    params.tensor_buft_overrides = synth ? cmoe : nullptr;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), params));
    assert(model && model->layers.size() == n_visit && model->hparams.n_swa == (uint32_t) window);
    return model;
}

static std::vector<std::vector<ggml_tensor *>> experts_of(const llama_model & model) { // of each KV slot
    std::vector<std::vector<ggml_tensor *>> res;
    for (const auto & l : model.layers) {
        assert(l.ffn_gate_exps && l.ffn_up_exps && l.ffn_down_exps);
        res.push_back({ l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps });
    }
    return res;
}

static size_t expert_bytes(const llama_model & model) {
    const auto experts = experts_of(model);
    size_t res = 0;
    for (const auto * w : experts[0]) {
        res += w->nb[2];
    }
    return res;
}

// ---- the runs ----

static std::string g_log;

struct visit_trace {
    int32_t il; // the KV slot
    std::vector<int32_t> experts;
};

struct session {
    std::vector<visit_trace> trace;
    llama_context_ptr ctx;
    llama_batch_ext_ptr batch;

    // n_slots: experts in the MoE cache, 0 for no cache
    session(llama_model * model, int32_t n_slots, bool swa_full = true, uint32_t n_ubatch = 32) {
        llama_context_params params = llama_context_default_params();
        params.n_ctx           = 512;
        params.n_batch         = 512;
        params.n_ubatch        = n_ubatch;
        params.n_threads       = 4;
        params.n_threads_batch = 4;
        params.swa_full        = swa_full;
        params.moe_cache_size  = n_slots > 0 ? expert_bytes(*model)*(n_slots + 1) + 1024 : 0; // and the spare slot, the rest is alignment
        params.cb_eval_user_data = &trace;
        params.cb_eval = [](ggml_tensor * t, bool ask, void * ud) {
            int il = -1;
            if (sscanf(t->name, "ffn_moe_topk-%d", &il) != 1 || strchr(t->name, ' ') != nullptr) { // not its views
                return !ask; // keeps the lookups on the host
            }
            if (!ask) {
                visit_trace v{ il, {} };
                for (int64_t i = 0; i < t->ne[1]; ++i) {
                    const auto * ids = (const int32_t *) ((const char *) t->data + i*t->nb[1]);
                    v.experts.insert(v.experts.end(), ids, ids + t->ne[0]);
                }
                ((std::vector<visit_trace> *) ud)->push_back(v);
            }
            return true;
        };
        g_log.clear();
        ctx.reset(llama_init_from_model(model, params));
        if (!ctx) {
            fputs(g_log.c_str(), stderr);
        }
        assert(ctx);
        batch.reset(llama_batch_ext_init(ctx.get()));
    }
    session(const session &) = delete;

    // the logits of all the tokens
    std::vector<float> decode(const std::vector<llama_token> & tokens, llama_pos pos) {
        llama_batch_ext_clear(batch.get());
        for (llama_token t : tokens) {
            const int32_t i = llama_batch_ext_add_token(batch.get(), 0, t);
            assert(i >= 0);
            llama_batch_ext_set_pos(batch.get(), i, &pos);
            pos++;
            llama_batch_ext_set_output_logits(batch.get(), i, true);
        }
        assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        std::vector<float> res;
        for (size_t i = 0; i < tokens.size(); ++i) {
            const float * logits = llama_get_logits_ith(ctx.get(), (int32_t) i);
            res.insert(res.end(), logits, logits + n_vocab);
        }
        for (float v : res) {
            assert(std::isfinite(v));
        }
        return res;
    }

    llama_memory_t mem() const { return llama_get_memory(ctx.get()); }
};

static std::vector<llama_token> make_tokens(int32_t n) {
    std::vector<llama_token> res;
    for (int32_t i = 0; i < n; ++i) {
        res.push_back((5 + i*37 + i*i) % n_vocab);
    }
    return res;
}

static double nmse(const std::vector<float> & ref, const std::vector<float> & cur) {
    assert(ref.size() == cur.size() && !ref.empty());
    double err = 0.0, sum = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        err += (double) (ref[i] - cur[i])*(ref[i] - cur[i]);
        sum += (double) ref[i]*ref[i];
    }
    return err/sum;
}

// ---- the gates ----

static VisitSchedule gate_3_schedule(const llama_model & model) {
    const auto s = VisitSchedule::for_model(model);
    assert(s.validate().empty() && s.is_looped() && s.n_phys == n_phys && s.size() == n_visit);
    assert(s.loop_start == 2 && s.loop_end == 4 && s.loop_cycles == 2);
    const std::vector<int32_t> cycle = { 0, 0, 0, 0, 1, 1, 0 }, topk = { 0, 0, 2, 2, 2, 2, 2 };
    for (int32_t v = 0; v < n_visit; ++v) {
        assert(s[v].phys_layer == visit_phys[v] && s[v].kv_slot == visit_slot[v] && s[v].cycle == cycle[v]);
        assert(s[v].topk_source == topk[v] && s[v].has_moe);
    }
    printf("gate 3: phys 0,1,2,3,2,3,4  kv_slot 0,1,2,3,5,6,4  cycle 0,0,0,0,1,1,0\n");
    return s;
}

// what the cache predicts after each visit of a real decode: the layer and the experts of the next visit
static void gate_3_prefetch(const llama_model & model, const VisitSchedule & s, const std::vector<visit_trace> & token) {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    const auto rows = llama_test_make_moe_rows(backend.get(), experts_of(model), 12, 0);
    assert(rows.set_schedule(s) && rows.prefill().empty()); // F32 experts do not stream
    printf("gate 3: prefetch (layer, expert):");
    for (int32_t v = 0; v < n_visit; ++v) {
        assert(token[v].il == visit_slot[v] && rows.lookup(visit_slot[v], token[v].experts));
        assert(rows.next_row() == (v + 1 < n_visit ? visit_phys[v + 1] : -1));
        for (int32_t e : v > 0 ? token[v - 1].experts : std::vector<int32_t>()) {
            const int32_t next = rows.edge(v - 1, e);
            assert(std::count(token[v].experts.begin(), token[v].experts.end(), next) > 0);
            printf(" (%d,%d)", visit_phys[v], next);
        }
    }
    printf("\n");
}

// one row and one slot for the two visits of a layer
static void gate_1_rows(const llama_model & model) {
    const auto experts = experts_of(model);
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    const auto rows = llama_test_make_moe_rows(backend.get(), experts, n_phys*n_expert, 0);
    assert(rows.n_rows == n_phys);
    std::set<std::pair<int32_t, int32_t>> keys;
    for (int32_t v = 0; v < n_visit; ++v) {
        assert(rows.row_of(visit_slot[v]) == visit_phys[v]);
        for (int32_t e = 0; e < n_expert; ++e) {
            keys.insert({ rows.row_of(visit_slot[v]), e });
        }
        assert(experts[visit_slot[v]] == experts[visit_phys[v]]);
        for (int32_t e = 0; e < n_expert; e += n_used) {
            assert(rows.lookup(visit_slot[v], { e, e + 1 }));
        }
    }
    assert(keys.size() == (size_t) n_phys*n_expert);
    for (const auto & [a, b] : std::vector<std::pair<int32_t, int32_t>>{ { 2, 4 }, { 3, 5 } }) { // visits
        for (int32_t e = 0; e < n_expert; ++e) {
            const ExpertKey ka{ rows.row_of(visit_slot[a]), e }, kb{ rows.row_of(visit_slot[b]), e };
            assert(ka == kb && rows.slot_of(visit_slot[a], e) == rows.slot_of(visit_slot[b], e) && rows.slot_of(visit_slot[a], e) >= 0);
        }
    }
    // every expert was copied once, all the lookups of the second cycle hit
    const auto stats = rows.stats();
    assert(stats[1] == keys.size() && stats[0] == size_t(n_visit - n_phys)*n_expert);
    printf("gate 1: %d rows for %d visits, %zu experts copied once, visits 2/4 and 3/5 have the same keys and slots\n", rows.n_rows, n_visit, stats[1]);
}

struct result {
    std::vector<llama_token> tokens;
    std::vector<float> logits;
    std::vector<visit_trace> trace;
    llama_chonk_live_stats stats;
    llama_chonk_runtime_status status;
};

static const int32_t n_prompt = 12;
static const int32_t n_steps  = 16;

static result generate(llama_model * model, int32_t n_slots) {
    session s(model, n_slots);
    assert(g_log.find("keeps its own order of the layers") == std::string::npos);
    result res;
    auto next = [&](const std::vector<llama_token> & tokens, llama_pos pos) {
        const auto logits = s.decode(tokens, pos);
        res.logits.insert(res.logits.end(), logits.begin(), logits.end());
        return (llama_token) (std::max_element(logits.end() - n_vocab, logits.end()) - (logits.end() - n_vocab));
    };
    llama_token t = next(make_tokens(n_prompt), 0);
    for (int32_t i = 0; i < n_steps; ++i) {
        res.tokens.push_back(t);
        t = next({ t }, n_prompt + i);
    }
    res.trace  = s.trace;
    res.stats  = llama_chonk_get_live_stats(s.ctx.get());
    res.status = llama_chonk_get_runtime_status(s.ctx.get());
    return res;
}

static result gate_2_generate(llama_model * cpu, llama_model * synth) {
    const result ref = generate(cpu, 0);
    assert(!ref.status.moe_cache && ref.trace.size() == (size_t) (n_steps + 1)*n_visit);
    std::set<std::pair<int32_t, int32_t>> used; // the distinct experts by weights
    size_t n_lookup = 0;
    for (size_t i = 0; i < ref.trace.size(); ++i) {
        assert(ref.trace[i].il == visit_slot[i % n_visit]); // the graph runs in the order of the schedule
        const std::set<int32_t> ids(ref.trace[i].experts.begin(), ref.trace[i].experts.end());
        n_lookup += ids.size();
        for (int32_t e : ids) {
            used.insert({ visit_phys[i % n_visit], e });
        }
    }
    for (const int32_t n_slots : { 0, 12, n_phys*n_expert }) {
        const result cur = generate(synth, n_slots);
        assert(cur.logits.size() == ref.logits.size() && cur.trace.size() == ref.trace.size());
        float err = 0.0f, largest = 0.0f;
        for (size_t i = 0; i < ref.logits.size(); ++i) {
            err     = std::max(err, std::fabs(ref.logits[i] - cur.logits[i]));
            largest = std::max(largest, std::fabs(ref.logits[i]));
        }
        int n_diff = 0;
        for (int32_t i = 0; i < n_steps; ++i) {
            n_diff += ref.tokens[i] != cur.tokens[i];
        }
        printf("gate 2: %2d slots: max_abs_err %.3g (largest logit %.3g), %d of %d greedy tokens differ, %zu hits, %zu misses\n", n_slots, err, largest,
            n_diff, n_steps, (size_t) cur.stats.hits, (size_t) cur.stats.misses);
        assert(largest > 0.1f && err <= 1e-4f && n_diff == 0);
        for (size_t i = 0; i < ref.trace.size(); ++i) {
            assert(cur.trace[i].il == ref.trace[i].il && cur.trace[i].experts == ref.trace[i].experts);
        }
        if (n_slots == 0) {
            assert(!cur.status.moe_cache);
            continue;
        }
        // gate 1 in the cache of the context: 5 rows, and with a slot for every expert each one is copied once
        assert(cur.status.moe_cache && cur.status.n_groups == 1 && cur.stats.layers == (size_t) n_phys && cur.stats.slots == (size_t) n_slots);
        assert(cur.stats.hits + cur.stats.misses == n_lookup && cur.stats.cpu_misses == 0);
        assert(n_slots < n_phys*n_expert ? cur.stats.misses > used.size() : cur.stats.misses == used.size());
    }
    printf("gate 1: the context has %d rows, and with %d slots it copied each of the %zu experts in use once\n", n_phys, n_phys*n_expert, used.size());
    return ref;
}

// Decode n_past tokens, then a draft of n_draft tokens of which the first is right, reject the others and go on.
// The reference never sees the draft. Returns the NMSE of the logits after the rejection.
static double rollback(llama_model * model, int32_t n_slots, bool swa_full, uint32_t n_ubatch, int32_t n_past, int32_t n_draft, llama_pos * pos_min) {
    const int32_t n_next = 8;
    const auto tokens = make_tokens(n_past + std::max(1 + n_next, n_draft));
    std::vector<float> logits[2];
    for (int spec = 0; spec < 2; ++spec) {
        session s(model, n_slots, spec ? swa_full : true, n_ubatch);
        s.decode({ tokens.begin(), tokens.begin() + n_past }, 0);
        std::vector<llama_token> draft = { tokens[n_past] };
        for (int32_t i = 1; spec && i < n_draft; ++i) {
            draft.push_back((tokens[n_past + i] + 1) % n_vocab);
        }
        const auto first = s.decode(draft, n_past);
        logits[spec].assign(first.begin(), first.begin() + n_vocab);
        if (spec) {
            assert(llama_memory_seq_pos_max(s.mem(), 0) == n_past + n_draft - 1);
            assert(llama_memory_seq_rm(s.mem(), 0, n_past + 1, -1)); // also succeeds if the window is not complete any more
            assert(llama_memory_seq_pos_max(s.mem(), 0) == n_past);
            *pos_min = llama_memory_seq_pos_min(s.mem(), 0);
        }
        for (int32_t i = 0; i < n_next; ++i) {
            const auto l = s.decode({ tokens[n_past + 1 + i] }, n_past + 1 + i);
            logits[spec].insert(logits[spec].end(), l.begin(), l.end());
        }
    }
    return nmse(logits[0], logits[1]);
}

static void gate_4_rollback(const std::string & path, llama_model * cpu, llama_model * synth) {
    llama_pos pos_min = -1;
    for (const bool swa_full : { true, false }) {
        for (const int32_t n_slots : { 0, 12 }) {
            const double e = rollback(n_slots ? synth : cpu, n_slots, swa_full, 32, 12, 4, &pos_min);
            printf("gate 4: 12 tokens, draft 12..15, keep 12: swa_full %d, %2d slots: NMSE %.3g, first position %d\n", swa_full, n_slots, e, pos_min);
            assert(e <= 1e-4);
        }
    }
    // Without swa_full the window cache has n_swa + n_ubatch cells, padded to 256. With a window of 8 the padding hides what
    // happens when cells are reused, so take a window of 252 and ubatches of 4: no cell to spare, and 300 tokens fill it.
    // A draft that fits in one ubatch only reuses cells that are out of the window of its first token.
    // A longer one also loses cells that the tokens after the rejection need, and seq_rm does not report it.
    const int32_t window = 252, n_past = 300;
    const auto wide = load_model(path, false, window);
    const llama_pos need = n_past + 1 - (window - 1); // the first position in the window of the next token
    for (const bool swa_full : { true, false }) {
        for (const int32_t n_draft : { 4, 12 }) {
            const double e = rollback(wide.get(), 0, swa_full, 4, n_past, n_draft, &pos_min);
            const bool complete = pos_min <= need;
            printf("gate 4: window %d, ubatch 4, %d tokens, draft of %2d: swa_full %d: NMSE %.3g, first position %d, needs %d%s\n", window, n_past,
                n_draft, swa_full, e, pos_min, need, complete ? "" : ": INCOMPLETE");
            assert(complete == (swa_full || n_draft <= 4));
            assert(!complete || e <= 1e-4);
        }
    }
}

struct pin_io : ExpertIo {
    std::vector<std::vector<ggml_tensor *>> experts;
    std::vector<const void *> pins;

    std::vector<ExpertSource> sources(int32_t row) const override {
        std::vector<ExpertSource> res;
        for (const auto * w : experts[row]) {
            res.emplace_back().weight = w;
        }
        return res;
    }
    bool pinned(const ggml_tensor * w) const override { return std::count(pins.begin(), pins.end(), w->data) > 0; }
    void copy(ggml_backend_t, const ggml_tensor *, size_t, ggml_tensor *, size_t, size_t, bool) override {}
    void submit(ggml_backend_t) override {}
    void will_need(std::vector<Range>) override {}
    bool pin_candidate(const ggml_tensor * w) override { return !pinned(w); }
    bool pin(void * ptr, size_t) override { pins.push_back(ptr); return true; }
};

static void gate_5_pins(llama_model * model, const VisitSchedule & s) {
    pin_io io;
    io.experts = experts_of(*model);
    const size_t budget = 2*n_expert*expert_bytes(*model); // two layers
    auto layers_of = [&](const std::vector<const void *> & pins) {
        std::set<int32_t> res;
        for (const void * p : pins) {
            for (int32_t il = 0; il < n_phys; ++il) {
                for (const auto * w : io.experts[il]) {
                    if (w->data == p) {
                        res.insert(il);
                    }
                }
            }
        }
        return res;
    };
    const std::set<int32_t> looped = { 2, 3 };

    ExpertStore store(io);
    std::vector<ExpertStore::PinItem> items;
    for (int32_t il = 0; il < n_phys; ++il) {
        assert(s.visit_weight(il) == (looped.count(il) ? 2 : 1));
        items.push_back({ il, (double) s.visit_weight(il) });
    }
    assert(store.pin(items, budget) == budget && io.pins.size() == 6 && layers_of(io.pins) == looped);
    printf("gate 5: the store pins layers 2 and 3 with a budget of 2 layers\n");

    // the cache of a context, on a device that refuses to pin more than that
    size_t ram_free, ram_total;
    ggml_backend_dev_memory(cpu_dev(), &ram_free, &ram_total);
    g_pins.clear();
    g_pin_bytes  = 0;
    g_pin_budget = budget;
    { session with_cache(model, 12); }
    g_pin_budget = 0;
    if (g_pins.empty() && (ram_free < (5ull << 30) || ram_total < (10ull << 30))) {
        printf("gate 5: SKIPPED for the context: the cache leaves 4 GiB of the RAM free, so it pins nothing on this machine\n");
    } else {
        assert(g_pin_bytes == budget && layers_of(g_pins) == looped);
        printf("gate 5: the MoE cache of the context pins the same layers\n");
    }

    // The device slots are filled by rank, the looped layers first: 7 slots take the best expert of each layer and the second
    // best of the looped ones. A layer does not get all of its experts before the others.
    ExpertSet set;
    set.n_expert = n_expert;
    for (int32_t il = 0; il < n_phys; ++il) {
        for (int32_t e = 0; e < n_expert; ++e) {
            set.order[ggml_get_name(io.experts[il][0])].push_back((e + il) % n_expert);
        }
    }
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    for (const int32_t n_slots : { 2, 7 }) {
        const auto rows = llama_test_make_moe_rows(backend.get(), io.experts, n_slots, 0);
        assert(rows.set_schedule(s) && rows.warm_up(set) == n_slots);
        for (int32_t il = 0; il < n_phys; ++il) {
            int32_t n = 0;
            for (int32_t e = 0; e < n_expert; ++e) {
                const int32_t slot = rows.slot_of(il, e);
                n += slot >= 0 && slot < n_slots;
            }
            assert(n == (n_slots == 2 ? 0 : 1) + (int32_t) looped.count(il));
        }
    }
    printf("gate 5: the warm-up of 2 and 7 device slots prefers layers 2 and 3\n");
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

    const auto path = (std::filesystem::temp_directory_path() / ("test-chonk-glm-loop-2e-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    write_model(path);
    {
        const auto cpu   = load_model(path, false);
        const auto synth = load_model(path, true);
        gate_1_rows(*synth);
        const auto schedule = gate_3_schedule(*synth);
        const auto ref = gate_2_generate(cpu.get(), synth.get());
        gate_3_prefetch(*synth, schedule, { ref.trace.end() - n_visit, ref.trace.end() });
        gate_4_rollback(path, cpu.get(), synth.get());
        gate_5_pins(synth.get(), schedule);
    }
    std::filesystem::remove(path);

    llama_backend_free();
    printf("OK\n");
    return 0;
}
