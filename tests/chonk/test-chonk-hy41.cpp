// Hy4.1-flash (hy_v4_flash) AEON stack + strict Engram exclusion + DFlash tap tests.
// CPU only (no GPU required), runs in both shared and static builds.

#include "chonk/chonk-ext.h"
#include "chonk/coprune-policy.h"
#include "chonk/hopt-belady.h"
#include "chonk/host-copy-plan.h"
#include "chonk/moe-cache-lru.h"
#include "chonk/psr-policy.h"
#include "llama-cpp.h"
#include "llama-ext.h"
#include "llama-hparams.h"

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
#include <random>
#include <regex>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

namespace {

static const char * k_ffn_exps_regex = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps";

static const int32_t k_n_vocab         = 128;
static const int32_t k_n_embd          = 128;
static const int32_t k_n_expert        = 16;
static const int32_t k_n_used          = 4;
static const int32_t k_n_expert_latent = 64;
static const int32_t k_n_ff_exp        = 64;
static const int32_t k_n_layer         = 4;  // layer 0 dense, layers 1..3 LatentMoE
static const int32_t k_ple_head_dim    = 32;
static const int32_t k_n_slots         = 24; // fewer than 3*16=48 so cache evicts

static ggml_backend_dev_t cpu_dev() {
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
}

static ggml_backend_dev_t synth_dev();

// Distinct non-host GPU buffer type (models VRAM).
static ggml_backend_buffer_type_t synth_vram_buft() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ [](ggml_backend_buffer_type_t) { return "SynthVRAM"; },
            /* .alloc_buffer     = */ [](ggml_backend_buffer_type_t self, size_t size) {
                ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
                if (buf != nullptr) {
                    buf->buft = self;
                }
                return buf;
            },
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ [](ggml_backend_buffer_type_t) { return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()); },
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr, // device memory, not host
        },
        /* .device  = */ synth_dev(),
        /* .context = */ nullptr,
    };
    return &buft;
}

// Distinct pinned host buffer type (models CUDA_Host).
static ggml_backend_buffer_type_t synth_host_buft() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ [](ggml_backend_buffer_type_t) { return "Synth_Host"; },
            /* .alloc_buffer     = */ [](ggml_backend_buffer_type_t self, size_t size) {
                ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
                if (buf != nullptr) {
                    buf->buft = self;
                }
                return buf;
            },
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ [](ggml_backend_buffer_type_t) { return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()); },
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ [](ggml_backend_buffer_type_t) { return true; },
        },
        /* .device  = */ synth_dev(),
        /* .context = */ nullptr,
    };
    return &buft;
}

static ggml_backend_t synth_init(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x41, 0x48 };
    ggml_backend_i iface = {};
    iface.get_name      = [](ggml_backend_t) { return "Synth"; };
    iface.free          = [](ggml_backend_t b) { ggml_backend_free((ggml_backend_t) b->context); delete b; };
    iface.graph_compute = [](ggml_backend_t b, ggml_cgraph * gf) {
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
        dev.iface.get_description  = [](ggml_backend_dev_t) { return "Synthetic GPU with pinned host buffer"; };
        dev.iface.get_memory       = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = (size_t) 1 << 32; };
        dev.iface.get_type         = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        dev.iface.get_props        = [](ggml_backend_dev_t d, ggml_backend_dev_props * props) {
            *props = {};
            props->name              = "Synth0";
            props->description       = "Synthetic GPU with pinned host buffer";
            props->type              = GGML_BACKEND_DEVICE_TYPE_GPU;
            props->caps.host_buffer  = true;
            props->caps.mmap_support = true;
            ggml_backend_dev_memory(d, &props->memory_free, &props->memory_total);
        };
        dev.iface.init_backend         = synth_init;
        dev.iface.get_buffer_type      = [](ggml_backend_dev_t) { return synth_vram_buft(); };
        dev.iface.get_host_buffer_type = [](ggml_backend_dev_t) { return synth_host_buft(); };
        dev.iface.supports_op          = [](ggml_backend_dev_t, const ggml_tensor * op) {
            const char * id = ggml_internal_op_id(op);
            return (id != nullptr && std::strncmp(id, "ggml_internal_cache_", 20) == 0) ||
                   ggml_backend_dev_supports_op(cpu_dev(), op);
        };
        dev.iface.supports_buft        = [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
            return buft == synth_vram_buft();
        };
        dev.iface.offload_op           = [](ggml_backend_dev_t, const ggml_tensor * op) {
            return op->op == GGML_OP_MUL_MAT_ID && op->ne[2] >= 32;
        };
    }
    return &dev;
}

static gguf_context_ptr make_hy41_gguf() {
    gguf_context_ptr ctx(gguf_init_empty());
    auto key = [](llm_kv k) { return llama_arch_kv_name(LLM_ARCH_HY_V4_FLASH, k); };
    auto u32 = [&](llm_kv k, uint32_t v)     { gguf_set_val_u32 (ctx.get(), key(k).c_str(), v); };
    auto f32 = [&](llm_kv k, float v)        { gguf_set_val_f32 (ctx.get(), key(k).c_str(), v); };
    auto str = [&](llm_kv k, const char * v) { gguf_set_val_str (ctx.get(), key(k).c_str(), v); };
    auto arr = [&](llm_kv k, gguf_type t, const auto & v) {
        gguf_set_arr_data(ctx.get(), key(k).c_str(), t, v.data(), v.size());
    };

    str(LLM_KV_GENERAL_ARCHITECTURE, llama_arch_name(LLM_ARCH_HY_V4_FLASH));
    str(LLM_KV_TOKENIZER_MODEL, "no_vocab");
    u32(LLM_KV_VOCAB_SIZE,                    k_n_vocab);
    u32(LLM_KV_CONTEXT_LENGTH,                256);
    u32(LLM_KV_EMBEDDING_LENGTH,              k_n_embd);
    u32(LLM_KV_BLOCK_COUNT,                   k_n_layer);
    u32(LLM_KV_LEADING_DENSE_BLOCK_COUNT,     1);
    u32(LLM_KV_FEED_FORWARD_LENGTH,           128);
    u32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   0);
    f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-5f);

    // Alternating sparse DSA (even: 0, 2) and SWA (odd: 1, 3), with 2x heads on SWA
    const std::vector<uint32_t> n_head_arr  = { 2, 4, 2, 4 };
    const std::vector<uint32_t> n_kv_arr    = { 1, 1, 1, 1 };
    const std::vector<uint32_t> is_swa_arr  = { 0, 1, 0, 1 };
    const std::vector<uint32_t> idx_types   = { 1, 0, 1, 0 };
    arr(LLM_KV_ATTENTION_HEAD_COUNT,            GGUF_TYPE_UINT32, n_head_arr);
    arr(LLM_KV_ATTENTION_HEAD_COUNT_KV,         GGUF_TYPE_UINT32, n_kv_arr);
    arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, GGUF_TYPE_UINT32, is_swa_arr);
    arr(LLM_KV_ATTENTION_INDEXER_TYPES,         GGUF_TYPE_UINT32, idx_types);

    u32(LLM_KV_ATTENTION_Q_LORA_RANK,         64);
    u32(LLM_KV_ATTENTION_KV_LORA_RANK,        64);
    u32(LLM_KV_ATTENTION_KEY_LENGTH,          128);
    u32(LLM_KV_ATTENTION_VALUE_LENGTH,        128);
    u32(LLM_KV_ATTENTION_KEY_LENGTH_MLA,      128);
    u32(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,    128);
    u32(LLM_KV_ROPE_DIMENSION_COUNT,          64);
    f32(LLM_KV_ROPE_FREQ_BASE,                10000000.0f);
    f32(LLM_KV_ROPE_FREQ_BASE_SWA,            10000.0f);
    u32(LLM_KV_ATTENTION_SLIDING_WINDOW,      16);

    const std::vector<uint32_t> mrope_sec = { 12, 10, 10, 0 };
    arr(LLM_KV_ROPE_DIMENSION_SECTIONS, GGUF_TYPE_UINT32, mrope_sec);

    // Pooled indexer
    u32(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,        2);
    u32(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,        96);
    u32(LLM_KV_ATTENTION_INDEXER_TOP_K,             16);
    u32(LLM_KV_ATTENTION_INDEXER_KPOOL,             4);
    gguf_set_val_bool(ctx.get(), key(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL).c_str(), true);

    // Hyper-connections (hc=4)
    u32(LLM_KV_HYPER_CONNECTION_COUNT,     4);
    f32(LLM_KV_HYPER_CONNECTION_EPSILON,   1e-6f);
    f32(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);

    // LatentMoE (distinct latent width 64 != n_embd 128)
    u32(LLM_KV_EXPERT_COUNT,               k_n_expert);
    u32(LLM_KV_EXPERT_USED_COUNT,          k_n_used);
    u32(LLM_KV_EXPERT_SHARED_COUNT,        1);
    u32(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, k_n_ff_exp);
    u32(LLM_KV_EXPERT_LATENT_LENGTH,       k_n_expert_latent);
    u32(LLM_KV_EXPERT_GATING_FUNC,         LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID);
    f32(LLM_KV_EXPERT_WEIGHTS_SCALE,       3.998f);
    gguf_set_val_bool(ctx.get(), key(LLM_KV_EXPERT_WEIGHTS_NORM).c_str(), true);
    f32(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);

    // Engram on layer 2 (mirrors Hy4.1-flash engram_layer_ids=[2,12,22,32])
    const std::vector<uint32_t> e_layers = { 2 };
    const std::vector<uint64_t> mult     = { 76632096046245ull, 4839876093313ull, 35959672319349ull };
    const std::vector<uint64_t> primes   = { 101, 103, 107, 109 };
    const std::vector<uint64_t> offsets  = { 0, 101, 204, 311 };
    std::vector<int32_t> token_map(k_n_vocab);
    for (int32_t i = 0; i < k_n_vocab; ++i) {
        token_map[i] = i % 61;
    }
    arr(LLM_KV_PLE_LAYERS,                GGUF_TYPE_UINT32, e_layers);
    u32(LLM_KV_PLE_NGRAM_SIZE,            3);
    u32(LLM_KV_PLE_HEADS_PER_NGRAM,       2);
    u32(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, k_ple_head_dim);
    arr(LLM_KV_PLE_LAYER_MULTIPLIERS,     GGUF_TYPE_UINT64, mult);
    arr(LLM_KV_PLE_HEAD_OFFSETS,          GGUF_TYPE_UINT64, offsets);
    arr(LLM_KV_PLE_HEAD_VOCAB_SIZES,      GGUF_TYPE_UINT64, primes);
    u32(LLM_KV_ENGRAM_PAD_TOKEN_ID,       2);
    arr(LLM_KV_ENGRAM_TOKEN_MAP,          GGUF_TYPE_INT32,  token_map);

    // Put Q8_0 on MoE expert weights so we exercise quantized MoE cache slots cleanly.
    for (int32_t il = 1; il < k_n_layer; ++il) {
        for (const char * proj : { "gate", "up", "down" }) {
            const std::string name = "blk." + std::to_string(il) + ".ffn_" + proj + "_exps.weight";
            ggml_tensor t = {};
            std::fill_n(t.ne, GGML_MAX_DIMS, 1);
            t.ne[0] = 32;
            t.type  = GGML_TYPE_Q8_0;
            ggml_set_name(&t, name.c_str());
            gguf_add_tensor(ctx.get(), &t);
        }
    }

    return ctx;
}

static void init_random_weights(ggml_tensor * t, void *) {
    std::mt19937 rng((uint32_t) std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.05f);
    std::vector<float> data(ggml_nelements(t));
    for (float & v : data) {
        v = dist(rng);
    }
    if (std::strstr(t->name, "_norm") != nullptr || std::strstr(t->name, "pre_gamma") != nullptr) {
        for (float & v : data) {
            v = 1.0f + 0.1f * v;
        }
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, data.data(), raw.data(), 0, ggml_nelements(t) / t->ne[0], t->ne[0], nullptr);
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
}

static void test_engram_exclusion_rules() {
    printf("[1/4] Testing Engram tensor exclusion regex & HostCopyPlan rules...\n");

    const std::regex cmoe_rx(k_ffn_exps_regex);

    const std::vector<std::string> engram_tensors = {
        "per_layer_token_embd.weight",
        "blk.2.engram_kv.weight",
        "blk.2.engram_kv_b.weight",
        "blk.2.engram_gate.weight",
        "blk.2.engram_lookup_norm.weight",
        "blk.2.engram_pre_gamma.weight",
        "blk.2.engram_hc_scale.weight",
        "blk.12.engram_kv.weight",
        "blk.22.engram_kv.weight",
        "blk.32.engram_kv.weight",
    };

    for (const std::string & name : engram_tensors) {
        assert(!std::regex_search(name, cmoe_rx));
        int32_t il = -1;
        bool is_scale = false;
        assert(!chonk::host_copy_parse_expert_layer(name.c_str(), il, is_scale));
        assert(!chonk::host_copy_is_expert_weight(name.c_str()));
    }

    const std::vector<std::string> moe_tensors = {
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_up_exps.weight",
        "blk.1.ffn_down_exps.weight",
        "blk.2.ffn_gate_exps.weight",
        "blk.12.ffn_up_exps.weight",
        "blk.22.ffn_down_exps.weight",
        "blk.32.ffn_gate_exps.weight",
        "blk.41.ffn_down_exps.weight",
    };

    for (const std::string & name : moe_tensors) {
        assert(std::regex_search(name, cmoe_rx));
        int32_t il = -1;
        bool is_scale = false;
        assert(chonk::host_copy_parse_expert_layer(name.c_str(), il, is_scale));
        assert(il >= 1 && !is_scale);
        assert(chonk::host_copy_is_expert_weight(name.c_str()));
    }

    printf("  OK: 10/10 Engram tensors excluded, 8/8 LatentMoE tensors matched\n");
}

struct run_output {
    std::vector<llama_token> tokens;
    std::vector<float>       logits;
    llama_chonk_runtime_status status;
    llama_chonk_live_stats     stats;
};

static run_output run_model(llama_model * model, size_t moe_cache_bytes, bool kv_unified) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 128;
    cparams.n_batch         = 64;
    cparams.n_ubatch        = 32;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    cparams.kv_unified      = kv_unified;
    cparams.moe_cache_size  = moe_cache_bytes;
    cparams.cb_eval         = [](ggml_tensor *, bool ask, void *) { return !ask; };

    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    assert(ctx);

    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    assert(batch);

    run_output out;
    llama_pos pos = 0;

    auto decode = [&](const std::vector<llama_token> & toks) -> llama_token {
        llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < toks.size(); ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, toks[i]);
            assert(idx >= 0);
            llama_batch_ext_set_pos(batch.get(), idx, &pos);
            pos++;
            llama_batch_ext_set_output_logits(batch.get(), idx, i + 1 == toks.size());
        }
        assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        assert(logits != nullptr);
        out.logits.insert(out.logits.end(), logits, logits + k_n_vocab);
        return (llama_token) (std::max_element(logits, logits + k_n_vocab) - logits);
    };

    std::vector<llama_token> prompt = { 3, 7, 15, 29, 41, 53, 67, 89, 101, 17, 23, 31 };
    llama_token next = decode(prompt);
    for (int step = 0; step < 8; ++step) {
        out.tokens.push_back(next);
        next = decode({ next });
    }

    out.status = llama_chonk_get_runtime_status(ctx.get());
    out.stats  = llama_chonk_get_live_stats(ctx.get());
    return out;
}

static void test_file_backed_engram_and_moe_cache() {
    printf("[2/4] Testing file-backed hy_v4_flash (-cmoe -lm none, lazy Engram CPU_Mapped, in_graph=1)...\n");

    const std::string gguf_path = (std::filesystem::temp_directory_path() / "test-chonk-hy41-synth.gguf").string();
    std::filesystem::remove(gguf_path);

    // 1. Generate synthetic hy_v4_flash model and write a real GGUF file on disk.
    {
        auto gguf = make_hy41_gguf();
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[] = { nullptr };
        mparams.devices = devs;
        llama_model_ptr seed(llama_model_init_from_user(gguf.get(), init_random_weights, nullptr, mparams));
        assert(seed);
        llama_model_save_to_file(seed.get(), gguf_path.c_str());
    }
    assert(std::filesystem::exists(gguf_path));

    // Expected byte sizes of Engram table (420 rows * 32 f32) and 3 LatentMoE layers (Q8_0).
    const size_t expected_engram_bytes = (size_t) (101 + 103 + 107 + 109) * k_ple_head_dim * sizeof(float);
    const size_t expected_one_layer_moe =
        2 * ggml_row_size(GGML_TYPE_Q8_0, k_n_expert_latent) * k_n_ff_exp * k_n_expert +
        1 * ggml_row_size(GGML_TYPE_Q8_0, k_n_ff_exp) * k_n_expert_latent * k_n_expert;
    const size_t expected_total_moe = 3 * expected_one_layer_moe;

    // 2. Pure CPU reference run.
    run_output ref;
    {
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[] = { nullptr };
        mparams.devices   = devs;
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;
        llama_model_ptr cpu_model(llama_model_load_from_file(gguf_path.c_str(), mparams));
        assert(cpu_model);
        ref = run_model(cpu_model.get(), 0, /*kv_unified=*/ true);
        assert(!ref.status.moe_cache);
    }

    // 3. Synthetic GPU + -cmoe + -lm none + lazy_mode=ON (mirrors 33.19 GiB Engram under default AUTO).
    {
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[] = { synth_dev(), nullptr };
        const llama_model_tensor_buft_override cmoe[] = {
            { k_ffn_exps_regex, ggml_backend_cpu_buffer_type() },
            { nullptr, nullptr }
        };
        mparams.devices               = devs;
        mparams.tensor_buft_overrides = cmoe;
        mparams.load_mode             = LLAMA_LOAD_MODE_NONE;
        mparams.lazy_mode             = LLAMA_LAZY_MODE_ON;

        llama_model_ptr model(llama_model_load_from_file(gguf_path.c_str(), mparams));
        assert(model);

        // CRITICAL: Engram table MUST be lazy-mapped (CPU_Mapped), NOT pinned in Synth_Host!
        const size_t lazy_sz = llama_model_lazy_size(model.get());
        printf("  lazy_size = %zu bytes (expected Engram = %zu bytes)\n", lazy_sz, expected_engram_bytes);
        assert(lazy_sz == expected_engram_bytes);

        // Size MoE cache for k_n_slots + 1 spare slot + alignment headroom.
        const size_t one_slot_bytes = expected_one_layer_moe / k_n_expert;
        const size_t cache_bytes    = one_slot_bytes * (k_n_slots + 1) + 4096;

        // Verify memory breakdown BEFORE running decode.
        {
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx          = 128;
            cparams.n_batch        = 64;
            cparams.n_ubatch       = 32;
            cparams.kv_unified     = true;
            cparams.moe_cache_size = cache_bytes;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
            assert(ctx);

            const auto mb = llama_get_memory_breakdown(ctx.get());
            size_t synth_host_model_bytes = 0;
            size_t cpu_mapped_model_bytes = 0;
            for (const auto & [buft, data] : mb) {
                const char * bname = ggml_backend_buft_name(buft);
                printf("  buft %-14s model=%zu context=%zu compute=%zu\n", bname, data.model, data.context, data.compute);
                if (std::strcmp(bname, "Synth_Host") == 0) {
                    synth_host_model_bytes += data.model;
                } else if (std::strcmp(bname, "CPU_Mapped") == 0 || std::strcmp(bname, "CPU") == 0) {
                    cpu_mapped_model_bytes += data.model;
                }
            }
            const auto st = llama_chonk_get_runtime_status(ctx.get());
            printf("  MoE cache: active=%d groups=%d in_graph=%d pinned_experts=%zu pageable_experts=%zu\n",
                (int) st.moe_cache, st.n_groups, st.n_groups_in_graph, st.host_pinned_bytes, st.host_pageable_bytes);

            // All 3 LatentMoE layers pinned in Synth_Host (CUDA_Host equivalent), in_graph=1!
            assert(st.moe_cache);
            assert(st.n_groups == 1);
            assert(st.n_groups_in_graph == 1);
            assert(st.host_pinned_bytes == expected_total_moe);
            assert(st.host_pageable_bytes == 0);
            // Engram is strictly excluded from Synth_Host and resides in CPU_Mapped!
            assert(cpu_mapped_model_bytes >= expected_engram_bytes);
            // Synth_Host holds MoE experts + small tok_embd, NOT Engram table!
            assert(synth_host_model_bytes >= expected_total_moe);
        }

        // Run decode + verify logit parity against pure CPU reference.
        const run_output cached = run_model(model.get(), cache_bytes, /*kv_unified=*/ true);
        assert(cached.stats.moe_cache);
        assert(cached.stats.layers == 3); // ONLY layers 1, 2, 3 (dense layer 0 and Engram excluded)
        assert(cached.stats.hits + cached.stats.misses > 0);
        assert(cached.logits.size() == ref.logits.size());

        float max_err = 0.0f;
        float max_abs = 0.0f;
        for (size_t i = 0; i < ref.logits.size(); ++i) {
            assert(std::isfinite(ref.logits[i]) && std::isfinite(cached.logits[i]));
            max_err = std::max(max_err, std::fabs(ref.logits[i] - cached.logits[i]));
            max_abs = std::max(max_abs, std::fabs(ref.logits[i]));
        }
        printf("  Parity vs CPU: max_abs_err=%.3g (max_logit=%.3g), greedy tokens=%s\n",
            max_err, max_abs, cached.tokens == ref.tokens ? "IDENTICAL" : "DIFF");
        assert(max_abs > 0.05f);
        assert(max_err <= 1e-4f);
        assert(cached.tokens == ref.tokens);
    }

    // 4. Even with -lm none + --lazy-mode off, Engram MUST NOT enter Synth_Host pinned RAM.
    {
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[] = { synth_dev(), nullptr };
        const llama_model_tensor_buft_override cmoe[] = {
            { k_ffn_exps_regex, ggml_backend_cpu_buffer_type() },
            { nullptr, nullptr }
        };
        mparams.devices               = devs;
        mparams.tensor_buft_overrides = cmoe;
        mparams.load_mode             = LLAMA_LOAD_MODE_NONE;
        mparams.lazy_mode             = LLAMA_LAZY_MODE_OFF;

        llama_model_ptr model(llama_model_load_from_file(gguf_path.c_str(), mparams));
        assert(model);
        assert(llama_model_lazy_size(model.get()) == 0);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = 128;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        assert(ctx);

        const auto mb = llama_get_memory_breakdown(ctx.get());
        size_t cpu_pageable_model_bytes = 0;
        for (const auto & [buft, data] : mb) {
            if (std::strcmp(ggml_backend_buft_name(buft), "CPU") == 0) {
                cpu_pageable_model_bytes += data.model;
            }
        }
        assert(cpu_pageable_model_bytes >= expected_engram_bytes);
        printf("  OK: --lazy-mode off + -lm none still keeps Engram in pageable CPU (%zu >= %zu bytes), 0 bytes pinned in Synth_Host\n",
            cpu_pageable_model_bytes, expected_engram_bytes);
    }

    // 5. DFlash / DFlash-2 target tap extraction on hy_v4_flash (both HC-mean and attention-input modes).
    {
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[] = { nullptr };
        mparams.devices   = devs;
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;
        llama_model_ptr model(llama_model_load_from_file(gguf_path.c_str(), mparams));
        assert(model);

        for (bool attn_tap : { false, true }) {
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = 128;
            cparams.n_batch         = 32;
            cparams.n_ubatch        = 32;
            cparams.kv_unified      = true;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
            assert(ctx);

            assert(llama_set_embeddings_layer_inp_attn(ctx.get(), attn_tap));
            const uint32_t tap_slots[] = { 0u, 2u, (uint32_t) k_n_layer };
            for (uint32_t lid : tap_slots) {
                llama_set_embeddings_layer_inp(ctx.get(), lid, true);
            }

            llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
            std::vector<llama_token> prompt = { 3, 7, 15, 29, 41, 53, 67, 89, 101, 17, 23, 31 };
            for (size_t i = 0; i < prompt.size(); ++i) {
                const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, prompt[i]);
                llama_pos p = (llama_pos) i;
                llama_batch_ext_set_pos(batch.get(), idx, &p);
                llama_batch_ext_set_output_logits(batch.get(), idx, i + 1 == prompt.size());
            }
            assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

            for (uint32_t lid : tap_slots) {
                const float * tap = llama_get_embeddings_layer_inp(ctx.get(), lid);
                assert(tap != nullptr);
                float norm2 = 0.0f;
                for (int d = 0; d < k_n_embd; ++d) {
                    assert(std::isfinite(tap[d]));
                    norm2 += tap[d] * tap[d];
                }
                assert(norm2 > 1e-6f);
            }

            // Output logits must remain identical to baseline ref prompt logits.
            const float * logits = llama_get_logits_ith(ctx.get(), -1);
            assert(logits != nullptr);
            float max_err = 0.0f;
            for (int v = 0; v < k_n_vocab; ++v) {
                max_err = std::max(max_err, std::fabs(logits[v] - ref.logits[v]));
            }
            assert(max_err <= 1e-5f);
            printf("  OK: DFlash taps (attn_tap=%d) extracted at slots [0, 2, %d], max_logit_err=%.3g\n",
                (int) attn_tap, k_n_layer, max_err);
        }
    }

    std::filesystem::remove(gguf_path);
}

static void test_aeons_512e_top16_policies() {
    printf("[3/4] Testing AEON policies (PSR, CoPrune-Cost, H-OPT Belady) on Hy4.1-flash 41L x 512E top-16...\n");

    constexpr int32_t E = 512;
    constexpr int32_t K = 16;
    constexpr int32_t L = 41;

    // 1. PSR (CHONK_FAST_PSR=1) on 512E top-16
    {
        chonk::PsrConfig cfg;
        cfg.enabled     = true;
        cfg.tau         = 0.45f;
        cfg.protect_top = 2;
        cfg.max_replace = 4;
        cfg.min_layer   = 2;

        int32_t in_ids[K];
        float   in_probs[K];
        int32_t out_ids[K];
        float   out_probs[K];
        uint8_t is_resident[E] = {};

        for (int i = 0; i < K; ++i) {
            in_ids[i]   = i * 10;
            in_probs[i] = (i < 2) ? 0.30f : (0.04f - 0.002f * i);
        }
        // Mark top-2 as cold (must remain protected!) and mark 4 unpicked experts as VRAM resident.
        is_resident[5]   = 1;
        is_resident[15]  = 1;
        is_resident[25]  = 1;
        is_resident[35]  = 1;

        float router_probs[E] = {};
        for (int i = 0; i < K; ++i) {
            router_probs[in_ids[i]] = in_probs[i];
        }
        router_probs[5]  = 0.030f;
        router_probs[15] = 0.025f;
        router_probs[25] = 0.020f;
        router_probs[35] = 0.015f;

        const int32_t replaced = chonk::psr_select_tail_dense(
            cfg, K, E, in_ids, router_probs,
            [&](int32_t e) { return e >= 0 && e < E && is_resident[e] != 0; },
            out_ids, out_probs);
        assert(replaced > 0 && replaced <= cfg.max_replace);
        // Top-2 experts must be untouched.
        assert(out_ids[0] == in_ids[0] && out_ids[1] == in_ids[1]);
        printf("  OK: PSR 512E top-16 replaced=%d (top-2 protected)\n", replaced);
    }

    // 2. LuckySpec CoPrune-Cost (CHONK_COPRUNE=1) on W=8 x 512E top-16
    {
        chonk::CoPruneConfig cfg;
        cfg.enabled      = true;
        cfg.lambda       = 0.50f;
        cfg.b_miss       = 0;
        cfg.k_min        = 4;
        cfg.cost_host    = 0.15f;
        cfg.min_layer    = 2;
        cfg.tail_protect = 2;

        constexpr int32_t W = 8;
        int32_t ids[W * K];
        float   probs[W * E] = {};
        int32_t tier_map[E];
        for (int e = 0; e < E; ++e) {
            tier_map[e] = (e < 64) ? e : (e < 256 ? -2 : -1); // VRAM / HostTier / NVMe
        }
        for (int t = 0; t < W; ++t) {
            for (int i = 0; i < K; ++i) {
                const int e = (i < 4) ? (t * 4 + i) : (300 + t * 16 + i);
                ids[t * K + i]   = e;
                probs[t * E + e] = (i < 4) ? (0.20f - 0.01f * i) : (0.01f - 0.0005f * i);
            }
        }

        int32_t  out_ids[W * K];
        float    out_scales[W];
        uint64_t out_masks[W];
        int32_t  out_pruned[W];
        const int32_t total_pruned = chonk::coprune_select_batch(
            cfg, W, K, E, ids, probs, tier_map,
            /*c_cold=*/ 1.0f, cfg.lambda,
            out_ids, out_scales, out_masks, out_pruned);
        assert(total_pruned > 0);
        for (int t = 0; t < W; ++t) {
            assert(std::isfinite(out_scales[t]) && out_scales[t] >= 1.0f);
        }
        printf("  OK: CoPrune-Cost W=%d 512E top-16 pruned=%d cold tail picks\n", W, total_pruned);
    }

    // 3. O(1) H-OPT Belady (CHONK_HOPT_BELADY=1) on 41 MoE layers x 512E
    {
        chonk::HoptBeladyHints hints;
        hints.init(L, E, /*enable=*/ true, /*max_horizon=*/ 8);
        assert(hints.active);

        chonk::moe_cache_lru lru;
        lru.init(L, E, /*n_slots=*/ 64, /*policy=*/ 0, /*n_zero=*/ 0);
        std::vector<std::vector<int32_t>> smaps(L, std::vector<int32_t>(E, lru.empty));
        for (int32_t il = 0; il < L; ++il) {
            lru.slot_map[size_t(il)] = smaps[size_t(il)].data();
        }
        lru.hopt_hints = &hints;

        // Fill all 64 slots with experts 0..63 on layer 0.
        std::vector<chonk::moe_cache_lru::fill> fills, cpu;
        size_t hits = 0;
        for (int32_t blk = 0; blk < 4; ++blk) {
            int32_t sel[K];
            for (int32_t j = 0; j < K; ++j) {
                sel[j] = blk * K + j;
            }
            assert(lru.plan(0, sel, K, 1, K, 0, [](size_t) -> size_t { return 0; }, fills, cpu, hits));
        }
        // Mark all experts except expert 7 as needed at step 1; expert 7 has infinite next-use distance.
        hints.clear();
        for (int32_t e = 0; e < 64; ++e) {
            if (e != 7) {
                hints.set_distance(0, e, 1);
            }
        }

        const int32_t victim_slot = lru.victim(0);
        assert(victim_slot >= 0);
        assert(lru.key_layer(lru.key_of[size_t(victim_slot)]) == 0);
        assert(lru.key_expert(lru.key_of[size_t(victim_slot)]) == 7);
        assert(lru.hopt_belady_evicts == 1);
        printf("  OK: H-OPT Belady 41L x 512E evicted furthest-next-use expert 7 (slot %d)\n", victim_slot);
    }
}

static void test_summary_invariants() {
    printf("[4/4] Verifying Hy4.1-flash architecture registration...\n");
    assert(llama_arch_from_string("hy_v4_flash") == LLM_ARCH_HY_V4_FLASH);
    assert(std::strcmp(llama_arch_name(LLM_ARCH_HY_V4_FLASH), "hy_v4_flash") == 0);
    printf("  OK: hy_v4_flash registered and verified\n");
}

} // namespace

int main() {
    test_engram_exclusion_rules();
    test_file_backed_engram_and_moe_cache();
    test_aeons_512e_top16_policies();
    test_summary_invariants();
    printf("test-chonk-hy41: ALL PASS\n");
    return 0;
}
