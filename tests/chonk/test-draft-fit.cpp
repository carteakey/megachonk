// --fit and --moe-cache-fit with a draft model: a draft that borrows the embeddings and the output matrix of its target is
// measured with a no_alloc target context, and a draft that cannot be measured gets a reservation while the target keeps its fit
// Runs on the CPU with tiny generated models, no device memory is used.

#include "common.h"
#include "chonk-fit.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "log.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static constexpr int64_t N_EMBD  = 64;
static constexpr int64_t N_FF    = 128;
static constexpr int64_t N_VOCAB = 128;
static constexpr int     N_LAYER = 2;

struct model_writer {
    gguf_context_ptr gguf { gguf_init_empty() };
    ggml_context_ptr ctx  { ggml_init({ 4*1024*1024, nullptr, false }) };

    explicit model_writer(const std::string & arch) {
        const auto u32 = [&](const char * key, uint32_t v) { gguf_set_val_u32(gguf.get(), (arch + key).c_str(), v); };
        gguf_set_val_str(gguf.get(), "general.architecture", arch.c_str());
        gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "none");
        u32(".vocab_size",            N_VOCAB);
        u32(".context_length",        256);
        u32(".embedding_length",      N_EMBD);
        u32(".feed_forward_length",   N_FF);
        u32(".block_count",           N_LAYER);
        u32(".attention.head_count",  4);
        gguf_set_val_f32(gguf.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    }

    void add(const std::string & name, int64_t ne0, int64_t ne1 = 1) {
        ggml_tensor * t = ne1 > 1 ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ne1) : ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, ne0);
        memset(t->data, 0, ggml_nbytes(t));
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(gguf.get(), t);
    }

    void add_layers() {
        for (int i = 0; i < N_LAYER; i++) {
            const std::string blk = "blk." + std::to_string(i) + ".";
            add(blk + "attn_norm.weight",   N_EMBD);
            add(blk + "attn_q.weight",      N_EMBD, N_EMBD);
            add(blk + "attn_k.weight",      N_EMBD, N_EMBD);
            add(blk + "attn_v.weight",      N_EMBD, N_EMBD);
            add(blk + "attn_output.weight", N_EMBD, N_EMBD);
            add(blk + "ffn_norm.weight",    N_EMBD);
            add(blk + "ffn_gate.weight",    N_EMBD, N_FF);
            add(blk + "ffn_down.weight",    N_FF, N_EMBD);
            add(blk + "ffn_up.weight",      N_EMBD, N_FF);
        }
        add("output_norm.weight", N_EMBD);
    }

    void write(const std::string & path) {
        assert(gguf_write_to_file(gguf.get(), path.c_str(), false));
    }
};

static void write_target(const std::string & path) {
    model_writer w("llama");
    w.add("token_embd.weight", N_EMBD, N_VOCAB);
    w.add("output.weight",     N_EMBD, N_VOCAB);
    w.add_layers();
    w.write(path);
}

// borrows: without its own embeddings and output matrix, its context cannot be created without the one of the target
static void write_draft(const std::string & path, bool borrows) {
    model_writer w("dflash");
    const int32_t layers[] = { 0, 1 };
    gguf_set_arr_data(w.gguf.get(), "dflash.target_layers", GGUF_TYPE_INT32, layers, 2);
    if (!borrows) {
        w.add("token_embd.weight", N_EMBD, N_VOCAB);
        w.add("output.weight",     N_EMBD, N_VOCAB);
    }
    w.add("fc.weight",              2*N_EMBD, N_EMBD);
    w.add("enc.output_norm.weight", N_EMBD);
    w.add_layers();
    w.write(path);
}

struct fixture {
    fs::path dir;
    std::string target, borrowing, own, corrupt, missing;
    static constexpr size_t n_corrupt = 3*1024*1024 + 5;

    fixture() {
        dir = fs::temp_directory_path() / ("test-draft-fit-" + std::to_string(ggml_time_us()));
        fs::create_directories(dir);
        target    = (dir / "target.gguf").string();
        borrowing = (dir / "draft-borrowing.gguf").string();
        own       = (dir / "draft-own.gguf").string();
        corrupt   = (dir / "draft-corrupt.gguf").string();
        missing   = (dir / "draft-missing.gguf").string();
        write_target(target);
        write_draft(borrowing, true);
        write_draft(own, false);
        std::ofstream(corrupt, std::ios::binary) << std::string(n_corrupt, 'x');
    }
    ~fixture() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

// what the common log prints while fn runs
template <typename F>
static std::string logged(const fixture & fx, F && fn) {
    const std::string path = (fx.dir / "log.txt").string();
    common_log_set_file(common_log_main(), path.c_str());
    fn();
    common_log_flush(common_log_main());
    common_log_set_file(common_log_main(), nullptr);
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static bool contains(const std::string & text, const std::string & part) {
    return text.find(part) != std::string::npos;
}

static void test_draft_helpers(const fixture & fx, ggml_backend_dev_t cpu) {
    // all the splits, a file that does not exist counts as 0
    const size_t n_target = fs::file_size(fx.target);
    assert(common_fit_draft_file_bytes({ fx.corrupt }) == fixture::n_corrupt);
    assert(common_fit_draft_file_bytes({ fx.target, fx.corrupt }) == n_target + fixture::n_corrupt);
    assert(common_fit_draft_file_bytes({ fx.target, fx.missing }) == n_target);
    assert(common_fit_draft_file_bytes({}) == 0);

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t only_cpu[] = { cpu, nullptr };
    ggml_backend_dev_t none[]     = { nullptr };
    ggml_backend_dev_t other      = (ggml_backend_dev_t) &mparams; // only compared

    mparams.n_gpu_layers = -1;
    assert(common_fit_draft_uses_device(mparams, cpu)); // no -devd: all the devices
    mparams.devices = only_cpu;
    assert( common_fit_draft_uses_device(mparams, cpu));
    assert(!common_fit_draft_uses_device(mparams, other));
    mparams.devices = none;
    assert(!common_fit_draft_uses_device(mparams, cpu)); // -devd none
    mparams.devices = only_cpu;
    mparams.n_gpu_layers = 0;
    assert(!common_fit_draft_uses_device(mparams, cpu)); // -ngld 0
    mparams.n_gpu_layers = 99;

    const std::vector<size_t> reserve = common_fit_draft_reserve({ fx.corrupt }, mparams, { other, cpu });
    assert(reserve.size() == 2 && reserve[0] == 0 && reserve[1] == fixture::n_corrupt);
}

static void test_draft_target(const fixture & fx) {
    llama_model_params   mparams = llama_model_default_params();
    llama_context_params cparams = llama_context_default_params();
    ggml_backend_dev_t none[] = { nullptr };
    mparams.devices      = none;
    mparams.n_gpu_layers = 0;
    cparams.n_ctx        = 128;

    const auto measure = [&](const std::string & path, const common_fit_target * target) {
        std::vector<ggml_backend_dev_t> devs;
        uint32_t ngl = 0, skip = 0, n_ctx_train = 0, n_expert = 0;
        const auto mem = common_get_device_memory_data({ path }, &mparams, &cparams, devs, ngl, skip, n_ctx_train, n_expert, GGML_LOG_LEVEL_ERROR, target);
        assert(devs.empty() && mem.size() == 1 && ngl == (uint32_t) N_LAYER);
        return mem.back();
    };
    const auto fails = [&](const std::string & path, const common_fit_target * target) {
        try {
            measure(path, target);
        } catch (const std::exception &) {
            return true;
        }
        return false;
    };

    const std::vector<std::string> paths_tgt = { fx.target };
    const common_fit_target target = { paths_tgt, mparams, cparams };

    // this draft needs the context of its target
    assert(fails(fx.borrowing, nullptr));
    const auto borrowing = measure(fx.borrowing, &target);
    assert(borrowing.model > 0 && borrowing.context > 0 && borrowing.compute > 0);

    // the control does not, and it has two more matrices
    const auto own        = measure(fx.own, nullptr);
    const auto own_target = measure(fx.own, &target);
    assert(own.model == borrowing.model + 2*N_EMBD*N_VOCAB*sizeof(float));
    assert(own.context == borrowing.context);
    assert(own_target.model == own.model && own_target.context == own.context && own_target.compute == own.compute);

    // the weights of the target are not counted for the draft
    assert(borrowing.model < fs::file_size(fx.borrowing) + 4096);

    // a target that cannot be loaded is an error of the measurement, not a crash
    const std::vector<std::string> paths_bad = { fx.corrupt };
    const common_fit_target bad = { paths_bad, mparams, cparams };
    assert(fails(fx.borrowing, &bad));
    assert(fails(fx.corrupt, &target));
    assert(fails(fx.missing, &target));
}

struct fit_result {
    common_params_fit_status status;
    int32_t  n_gpu_layers;
    uint32_t n_ctx;
};

// --fit
static fit_result fit(const fixture & fx, ggml_backend_dev_t dev, const std::string * draft) {
    ggml_backend_dev_t devs[] = { dev, nullptr };
    llama_model_params   mparams = llama_model_default_params(), mparams_dft = mparams;
    llama_context_params cparams = llama_context_default_params(), cparams_dft = cparams;
    mparams.devices = mparams_dft.devices = devs;
    cparams.n_ctx   = 0;

    std::vector<float>  split(llama_max_devices(), 0.0f);
    std::vector<size_t> margins(llama_max_devices(), 0);
    std::vector<llama_model_tensor_buft_override> tbo(llama_max_tensor_buft_overrides(), { nullptr, nullptr });

    common_fit_extra_model extra = { {}, &mparams_dft, &cparams_dft, false, false };
    if (draft) {
        extra.paths_model = { *draft };
    }
    const auto status = common_fit_params({ fx.target }, &mparams, &cparams, split.data(), tbo.data(), margins.data(), 64,
        draft ? &extra : nullptr, GGML_LOG_LEVEL_ERROR);
    return { status, mparams.n_gpu_layers, cparams.n_ctx };
}

static bool same(const fit_result & a, const fit_result & b) {
    return a.status == b.status && a.n_gpu_layers == b.n_gpu_layers && a.n_ctx == b.n_ctx;
}

static const char * const MSG_DRAFT = "failed to measure the memory of the draft";

static void test_fit_fallback(const fixture & fx, ggml_backend_dev_t cpu) {
    const fit_result alone = fit(fx, cpu, nullptr);
    assert(alone.status == COMMON_PARAMS_FIT_STATUS_SUCCESS);

    fit_result res;
    std::string log = logged(fx, [&] { res = fit(fx, cpu, &fx.corrupt); });
    assert(same(res, alone));
    assert(contains(log, MSG_DRAFT) && contains(log, "reserving 3 MiB"));

    log = logged(fx, [&] { res = fit(fx, cpu, &fx.missing); });
    assert(same(res, alone));
    assert(contains(log, MSG_DRAFT) && contains(log, "reserving 0 MiB"));

    // --fit passes its own params as the target of the draft
    log = logged(fx, [&] { res = fit(fx, cpu, &fx.borrowing); });
    assert(same(res, alone));
    assert(!contains(log, MSG_DRAFT));
}

// --moe-cache-fit: the target has no experts, so the fit ends after the measurement that a failing draft used to abort
static void test_moe_fit_fallback(const fixture & fx, ggml_backend_dev_t cpu) {
    const auto run = [&](const std::string & draft) {
        common_params params;
        params.model.path    = fx.target;
        params.devices       = { cpu, nullptr };
        params.moe_cache_fit = true;
        params.n_ctx         = 128;
        params.speculative.types                = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
        params.speculative.draft.mparams.path   = draft;
        params.speculative.draft.devices        = { cpu, nullptr };
        assert(params.speculative.has_dft());
        return logged(fx, [&] { common_moe_cache_fit(params); });
    };
    const char * const MSG_ALL  = "failed to measure the memory use";
    const char * const MSG_DONE = "the model has no experts";

    std::string log = run(fx.corrupt);
    assert(!contains(log, MSG_ALL) && contains(log, MSG_DONE));
    assert(contains(log, MSG_DRAFT) && contains(log, "reserving 3 MiB"));

    log = run(fx.borrowing);
    assert(!contains(log, MSG_ALL) && contains(log, MSG_DONE) && !contains(log, MSG_DRAFT));
}

int main() {
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    assert(cpu != nullptr);
    {
        const fixture fx;
        test_draft_helpers(fx, cpu);
        printf("draft_helpers: OK\n");
        test_draft_target(fx);
        printf("draft_target: OK\n");
        test_fit_fallback(fx, cpu);
        printf("fit_fallback: OK\n");
        test_moe_fit_fallback(fx, cpu);
        printf("moe_fit_fallback: OK\n");
    }
    llama_backend_free();
    printf("TEST_DRAFT_FIT_OK\n");
    return 0;
}
