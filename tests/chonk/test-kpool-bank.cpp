// CPU tests of the qwen4exp QSA index: the type_k_idx rule and the compact layout (CHONK_QSA_COMPACT=1).
// Usage: test-kpool-bank                  the index alone, on synthetic keys
//        test-kpool-bank --model <gguf>   compact against legacy contexts of a qwen4exp model, CPU only

#include "chonk/llama-kpool-bank.h"
#include "llama-io.h"

#include "llama.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned long long checks = 0;
#define CHECK(test) do { ++checks; if (!(test)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #test); std::exit(1); } } while (0)

// the message of the exception that f must throw
template<class F> static std::string error_of(F f) {
    try { f(); } catch (const std::exception & err) { return err.what(); }
    return "";
}

static bool has(const std::string & text, const char * part) {
    return text.find(part) != std::string::npos;
}

//
// selection rules
//

static void test_type_k_idx() {
    const ggml_type AUTO = GGML_TYPE_COUNT;

    for (ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
        CHECK(llama_kpool_type_k_idx(LLM_ARCH_QWEN4EXP, t, AUTO, false) == GGML_TYPE_Q8_0);
        CHECK(llama_kpool_type_k_idx(LLM_ARCH_QWEN4EXP, t, AUTO, true)  == GGML_TYPE_F16);
    }
    for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32 }) {
        CHECK(llama_kpool_type_k_idx(LLM_ARCH_QWEN4EXP, t, AUTO, false) == t);
        CHECK(llama_kpool_type_k_idx(LLM_ARCH_QWEN4EXP, t, AUTO, true)  == GGML_TYPE_F16);
    }
    // an explicit type wins over the rule
    CHECK(llama_kpool_type_k_idx(LLM_ARCH_QWEN4EXP, GGML_TYPE_F16, GGML_TYPE_Q4_0, false) == GGML_TYPE_Q4_0);

    // every other model inherits type_k, whatever is asked for
    for (llm_arch arch : { LLM_ARCH_NEMOCHONK, LLM_ARCH_KIMI_K31, LLM_ARCH_GLM5_NEXT, LLM_ARCH_QWEN35MOE }) {
        for (ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
            for (ggml_type requested : { AUTO, GGML_TYPE_F32 }) {
                CHECK(llama_kpool_type_k_idx(arch, t, requested, false) == t);
                CHECK(llama_kpool_type_k_idx(arch, t, requested, true)  == t);
            }
        }
    }
}

static void test_compact_reject() {
    const llama_kpool_compact_params ok = { LLM_ARCH_QWEN4EXP, 4, 1, GGML_TYPE_COUNT, false };
    CHECK(llama_kpool_compact_reject(ok) == nullptr);

    auto p = ok; p.requested = GGML_TYPE_F16;
    CHECK(llama_kpool_compact_reject(p) == nullptr);
    p = ok; p.requested = GGML_TYPE_Q8_0;
    CHECK(llama_kpool_compact_reject(p) != nullptr);
    p = ok; p.n_seq_max = 2;
    CHECK(llama_kpool_compact_reject(p) != nullptr);
    p = ok; p.image_input = true;
    CHECK(llama_kpool_compact_reject(p) != nullptr);
    p = ok; p.kpool = 0;
    CHECK(llama_kpool_compact_reject(p) != nullptr);
    p = ok; p.arch = LLM_ARCH_GLM5_NEXT;
    CHECK(llama_kpool_compact_reject(p) != nullptr);
}

//
// the index on synthetic keys
//

static constexpr int64_t  N_EMBD   = 16;
static constexpr uint32_t KPOOL    = 4;
static constexpr uint32_t N_CTX    = 2048;
static constexpr uint32_t N_UBATCH = 32;
static constexpr int32_t  LAYERS[] = { 1, 5 };

static ggml_backend_t cpu() {
    static ggml_backend_ptr backend = [] {
        ggml_backend_ptr b(ggml_backend_cpu_init());
        ggml_backend_cpu_set_n_threads(b.get(), 1); // tiny graphs
        return b;
    }();
    return backend.get();
}

// the raw key of a token
static void raw_key(int32_t token, int32_t il, float * out) {
    uint32_t s = (uint32_t) token*2654435761u + (uint32_t) il*40503u + 1u;
    for (int64_t i = 0; i < N_EMBD; ++i) {
        s = s*1664525u + 1013904223u;
        out[i] = (float) (s >> 8)/(float) (1u << 24)*4.0f - 2.0f;
    }
}

static ggml_context_ptr new_ctx() {
    return ggml_context_ptr(ggml_init({ ggml_tensor_overhead()*256 + ggml_graph_overhead(), nullptr, true }));
}

// the pooling of qwen4exp: mean of the members, RMS norm, rotation to the first member
static ggml_tensor * build_pool(ggml_context * ctx, ggml_tensor * rows, ggml_tensor * pos, int64_t n_new) {
    rows = ggml_reshape_3d(ctx, rows, N_EMBD, KPOOL, n_new);
    ggml_tensor * sum = nullptr;
    for (uint32_t k = 0; k < KPOOL; ++k) {
        ggml_tensor * slice = ggml_view_2d(ctx, rows, N_EMBD, n_new, rows->nb[2], k*rows->nb[1]);
        sum = sum ? ggml_add(ctx, sum, slice) : ggml_cont(ctx, slice);
    }
    sum = ggml_rms_norm(ctx, ggml_scale(ctx, sum, 1.0f/KPOOL), 1e-6f);
    sum = ggml_rope(ctx, ggml_reshape_3d(ctx, sum, N_EMBD, 1, n_new), pos, N_EMBD, 0);
    return ggml_reshape_2d(ctx, sum, N_EMBD, n_new);
}

static std::vector<uint8_t> bytes_of(const ggml_tensor * t) {
    std::vector<uint8_t> data(ggml_nbytes(t));
    ggml_backend_tensor_get(t, data.data(), 0, data.size());
    return data;
}

struct inputs {
    ggml_context_ptr        ctx = new_ctx();
    ggml_cgraph *           gf  = ggml_new_graph(ctx.get());
    ggml_backend_buffer_ptr buf;

    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> data;

    template<class T> ggml_tensor * add(ggml_type type, const std::vector<T> & v, int64_t ne0, int64_t ne1 = 1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), type, ne0, ne1);
        const auto * p = reinterpret_cast<const uint8_t *>(v.data());
        data.emplace_back(t, std::vector<uint8_t>(p, p + v.size()*sizeof(T)));
        CHECK(data.back().second.size() == ggml_nbytes(t));
        return t;
    }

    void compute() {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        for (auto & [t, v] : data) {
            ggml_backend_tensor_set(t, v.data(), 0, v.size());
        }
        CHECK(ggml_backend_graph_compute(cpu(), gf) == GGML_STATUS_SUCCESS);
    }
};

static std::vector<float> raw_keys(const std::vector<int32_t> & tokens, size_t first, int32_t il) {
    std::vector<float> keys((tokens.size() - first)*N_EMBD);
    for (size_t i = first; i < tokens.size(); ++i) {
        raw_key(tokens[i], il, keys.data() + (i - first)*N_EMBD);
    }
    return keys;
}

struct index_fixture {
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::unique_ptr<llama_kpool_bank>    bank;
    std::vector<int32_t>                 ils;
    std::vector<int32_t>                 tokens;

    explicit index_fixture(llama_kpool_bank::params p = { (uint32_t) N_EMBD, KPOOL, N_CTX, 1, N_UBATCH, 0 }, size_t n_layer = 2) {
        std::vector<llama_kpool_bank::layer_desc> layers;
        for (size_t i = 0; i < n_layer; ++i) {
            ils.push_back(LAYERS[i]);
            layers.push_back({ LAYERS[i], ggml_backend_cpu_buffer_type() });
        }
        bank = std::make_unique<llama_kpool_bank>(p, layers, [&](ggml_context_ptr ctx, ggml_backend_buffer_type_t buft) {
            bufs.emplace_back(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
            // garbage, so a read of a row that nothing wrote shows up
            ggml_backend_buffer_clear(bufs.back().get(), 0x5a);
            ctxs.push_back(std::move(ctx));
        });
    }

    // one ubatch, returns the pooled view of every layer
    std::vector<std::vector<uint8_t>> append(const std::vector<int32_t> & more) {
        const uint32_t n = (uint32_t) more.size();
        const size_t first_token = tokens.size();
        tokens.insert(tokens.end(), more.begin(), more.end());
        bank->append(n);

        const uint32_t n_new  = n/KPOOL + 1;
        const uint32_t first  = bank->new_pool_first(n);
        const uint32_t n_pool = bank->get_n_pool();

        std::vector<int64_t> k_idxs(n), slots(n_new);
        std::vector<int32_t> members((size_t) n_new*KPOOL), pos(n_new);
        bank->set_input_k_idxs(k_idxs.data(), n);
        bank->set_input_new(members.data(), slots.data(), n_new, n);
        for (uint32_t i = 0; i < n_new; ++i) {
            pos[i] = (int32_t) ((first + i)*KPOOL);
            CHECK(i == 0 || slots[i] == slots[i-1] + 1); // no slot is written twice
            CHECK(slots[i] >= 0 && slots[i] < bank->get_n_slots());
        }

        inputs in;
        ggml_context * ctx = in.ctx.get();
        ggml_tensor * t_k_idxs  = in.add(GGML_TYPE_I64, k_idxs, n);
        ggml_tensor * t_slots   = in.add(GGML_TYPE_I64, slots, n_new);
        ggml_tensor * t_members = in.add(GGML_TYPE_I32, members, (int64_t) members.size());
        ggml_tensor * t_pos     = in.add(GGML_TYPE_I32, pos, n_new);

        std::vector<ggml_tensor *> views;
        for (int32_t il : ils) {
            ggml_tensor * k_raw = in.add(GGML_TYPE_F32, raw_keys(tokens, first_token, il), N_EMBD, n);
            ggml_tensor * ring  = bank->build_store_raw(ctx, il, k_raw, t_k_idxs);
            ggml_tensor * rows  = ggml_get_rows(ctx, ring, t_members);
            ggml_tensor * view  = bank->build_store_pooled(ctx, il, build_pool(ctx, rows, t_pos, n_new), t_slots, std::max(n_pool, 1u));

            // the scorer reads the bank in place: no gather, no copy
            CHECK(view->op == GGML_OP_VIEW && view->view_src == bank->get_pooled(il) && view->view_offs == 0);
            CHECK(ggml_is_contiguous(view) && view->type == GGML_TYPE_F16);
            CHECK(view->ne[0] == N_EMBD && view->ne[1] == 1 && view->ne[2] == std::max(n_pool, 1u));

            ggml_build_forward_expand(in.gf, view);
            views.push_back(view);
        }
        in.compute();

        std::vector<std::vector<uint8_t>> out;
        for (ggml_tensor * view : views) {
            out.push_back(bytes_of(view));
            out.back().resize(n_pool*ggml_row_size(GGML_TYPE_F16, N_EMBD));
        }
        return out;
    }

    void append_all(const std::vector<int32_t> & more, size_t step) {
        for (size_t i = 0; i < more.size(); i += step) {
            append({ more.begin() + i, more.begin() + std::min(i + step, more.size()) });
        }
    }

    void cut(uint32_t n_keep) {
        const uint32_t n = bank->get_n();
        CHECK(bank->can_remove(n_keep, n));
        bank->remove(n_keep, n);
        tokens.resize(n_keep);
        CHECK(bank->get_n() == n_keep);
    }

    // the live pooled rows
    std::vector<std::vector<uint8_t>> pooled() const {
        std::vector<std::vector<uint8_t>> out;
        for (int32_t il : ils) {
            out.push_back(bytes_of(bank->get_pooled(il)));
            out.back().resize(bank->get_n_pool()*ggml_row_size(GGML_TYPE_F16, N_EMBD));
        }
        return out;
    }
};

static std::vector<int32_t> make_tokens(size_t n, int32_t seed) {
    std::vector<int32_t> t(n);
    std::iota(t.begin(), t.end(), seed);
    return t;
}

static std::vector<std::vector<uint8_t>> fresh_pooled(const std::vector<int32_t> & tokens) {
    index_fixture f;
    f.append_all(tokens, N_UBATCH);
    return f.pooled();
}

// The legacy layout: [raw key | pooled key] rows in the cells of the attention cache, which are in no order, and a
// gather of every pooled key by cell.
static std::vector<std::vector<uint8_t>> legacy_pooled(const std::vector<int32_t> & tokens, size_t step) {
    // a permutation of the cells, 1021 is prime
    auto cell = [](size_t rank) { return (int64_t) (rank*389 % 1021); };
    CHECK(tokens.size() <= 1021);

    std::vector<std::vector<uint8_t>> out;
    for (int32_t il : LAYERS) {
        ggml_context_ptr ctx_k = new_ctx();
        ggml_tensor * k = ggml_new_tensor_2d(ctx_k.get(), GGML_TYPE_F16, 2*N_EMBD, 1024);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_k.get(), ggml_backend_cpu_buffer_type()));
        ggml_backend_buffer_clear(buf.get(), 0x5a);

        std::vector<uint8_t> last;
        for (size_t i0 = 0; i0 < tokens.size(); i0 += step) {
            const size_t i1 = std::min(tokens.size(), i0 + step);
            const size_t p0 = i0/KPOOL;
            const size_t p1 = i1/KPOOL;

            std::vector<int64_t> cells;
            for (size_t i = i0; i < i1; ++i) { cells.push_back(cell(i)); }

            inputs in;
            ggml_context * ctx = in.ctx.get();
            const size_t half = ggml_row_size(GGML_TYPE_F16, N_EMBD);
            ggml_tensor * raw = ggml_view_2d(ctx, k, N_EMBD, 1024, k->nb[1], 0);
            ggml_tensor * pkd = ggml_view_2d(ctx, k, N_EMBD, 1024, k->nb[1], half);

            const std::vector<int32_t> seen(tokens.begin(), tokens.begin() + i1);
            ggml_tensor * k_raw = in.add(GGML_TYPE_F32, raw_keys(seen, i0, il), N_EMBD, (int64_t) (i1 - i0));
            ggml_tensor * raw_w = ggml_set_rows(ctx, raw, k_raw, in.add(GGML_TYPE_I64, cells, (int64_t) cells.size()));
            ggml_build_forward_expand(in.gf, raw_w);

            ggml_tensor * gathered = nullptr;
            if (p1 > p0) {
                std::vector<int32_t> members, pos;
                std::vector<int64_t> reps;
                for (size_t p = p0; p < p1; ++p) {
                    for (size_t j = 0; j < KPOOL; ++j) { members.push_back((int32_t) cell(p*KPOOL + j)); }
                    pos.push_back((int32_t) (p*KPOOL));
                    reps.push_back(cell(p*KPOOL));
                }
                const int64_t n_new = (int64_t) (p1 - p0);
                ggml_tensor * rows = ggml_get_rows(ctx, raw_w, in.add(GGML_TYPE_I32, members, (int64_t) members.size()));
                ggml_tensor * vals = build_pool(ctx, rows, in.add(GGML_TYPE_I32, pos, n_new), n_new);
                ggml_tensor * pool_w = ggml_set_rows(ctx, pkd, vals, in.add(GGML_TYPE_I64, reps, n_new));

                std::vector<int32_t> all;
                for (size_t p = 0; p < p1; ++p) { all.push_back((int32_t) cell(p*KPOOL)); }
                gathered = ggml_get_rows(ctx, pool_w, in.add(GGML_TYPE_I32, all, (int64_t) all.size()));
                ggml_build_forward_expand(in.gf, gathered);
            }
            in.compute();
            if (gathered) { last = bytes_of(gathered); } // f32, f16 values are exact in it
        }
        out.push_back(std::move(last));
    }
    return out;
}

static std::vector<float> f16_to_f32(const std::vector<uint8_t> & v) {
    std::vector<float> out(v.size()/sizeof(ggml_fp16_t));
    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(v.data()), out.data(), (int64_t) out.size());
    return out;
}

static void test_equivalence() {
    for (size_t n : { 3u, 4u, 5u, 63u, 64u, 257u, 1019u }) {
        const auto tokens = make_tokens(n, 100);
        for (size_t step : { 1u, 3u, 7u, 32u }) {
            if (step == 1 && n > 300) { continue; }

            index_fixture f;
            std::vector<std::vector<uint8_t>> view;
            for (size_t i = 0; i < n; i += step) {
                view = f.append({ tokens.begin() + i, tokens.begin() + std::min(i + step, n) });
            }
            // what the scorer saw is what the bank holds
            CHECK(view == f.pooled());

            const auto legacy = legacy_pooled(tokens, step);
            CHECK(legacy.size() == view.size());
            for (size_t l = 0; l < view.size(); ++l) {
                const auto a = f16_to_f32(view[l]);
                CHECK(a.size() == n/KPOOL*N_EMBD && legacy[l].size() == a.size()*sizeof(float));
                CHECK(a.empty() || std::memcmp(a.data(), legacy[l].data(), legacy[l].size()) == 0);
                for (float x : a) { CHECK(std::isfinite(x)); }
            }
        }
    }
}

// Brute force over the ring rows: a cut is valid when every raw key of the split group is still there.
static void test_track() {
    for (uint32_t n = 1000; n < 1008; ++n) {
        llama_kpool_track t;
        t.kpool  = KPOOL;
        t.n_ring = 64;

        std::vector<uint32_t> ring(t.n_ring, llama_kpool_track::NONE);
        for (uint32_t i = 0; i < n; ++i) {
            t.append(1);
            ring[i%t.n_ring] = i;
        }
        for (uint32_t keep = 0; keep <= n; ++keep) {
            bool live = true;
            for (uint32_t i = keep - keep%KPOOL; i < keep; ++i) {
                live = live && ring[i%t.n_ring] == i;
            }
            // an aligned cut needs no raw key, but below the ring nothing could follow it, so it is refused as well
            const bool below = keep + t.n_ring < n;
            CHECK(t.can_cut(keep) == (keep == 0 || (live && !below)));
        }
        CHECK(!t.can_cut(n + 1));
    }
}

static void test_rollback() {
    const auto tokens = make_tokens(1500, 7);

    index_fixture probe;
    probe.append_all(tokens, N_UBATCH);
    const uint32_t n      = probe.bank->get_n();
    const uint32_t n_ring = probe.bank->get_n_ring();
    CHECK(n == tokens.size() && n > 2*n_ring);
    CHECK(n_ring >= N_UBATCH + llama_kpool_bank::MIN_ROLLBACK + KPOOL);

    // the ring covers the promised window, and the first group that starts below it is refused
    const uint32_t lo = n - n_ring;
    for (uint32_t keep = 0; keep <= n; ++keep) {
        const bool live = keep == 0 || keep == n || keep - keep%KPOOL >= lo;
        CHECK(probe.bank->can_remove(keep, n) == live);
        CHECK(n - keep > llama_kpool_bank::MIN_ROLLBACK || live);
    }
    CHECK(!probe.bank->can_remove(lo - 1, n));
    CHECK(!probe.bank->can_remove(4, n));

    // only the end can go: no hole and no cut of the front
    CHECK(!probe.bank->can_remove(n - 8, n - 4));
    CHECK(!probe.bank->can_remove(0, n - 1));
    CHECK(probe.bank->can_remove(n - 4, n - 4)); // nothing to remove
    CHECK(probe.pooled() == fresh_pooled(tokens)); // refusals change nothing

    std::vector<uint32_t> keeps;
    for (uint32_t d = 1; d <= 12; ++d) { keeps.push_back(n - d); }
    for (uint32_t d = 0; d < 8; ++d) { keeps.push_back(n - llama_kpool_bank::MIN_ROLLBACK - d); }
    for (uint32_t i = 0; i < 4; ++i) { keeps.push_back(n - 200 - 33*i); }

    unsigned offsets = 0;
    for (uint32_t keep : keeps) {
        offsets |= 1u << keep%KPOOL;

        index_fixture f;
        f.append_all(tokens, N_UBATCH);
        f.cut(keep);

        // other tokens after the cut, first inside the split group and then past the ring's wrap
        const auto other = make_tokens(n_ring/2 + 5, 90000);
        f.append({ other.begin(), other.begin() + 1 });
        f.append({ other.begin() + 1, other.begin() + 6 });
        CHECK(f.pooled() == fresh_pooled(f.tokens));
        f.append_all({ other.begin() + 6, other.end() }, N_UBATCH - 1);
        CHECK(f.pooled() == fresh_pooled(f.tokens));
    }
    CHECK(offsets == 0xf);

    // repeated cuts cannot reach raw keys that the ring already overwrote
    index_fixture f;
    f.append_all(tokens, N_UBATCH);
    f.cut(n - 500);
    CHECK(!f.bank->can_remove(n - 500 - 200, n - 500));
    CHECK(f.bank->can_remove(0, n - 500));
    f.cut(0);
    f.append_all(tokens, N_UBATCH);
    CHECK(f.pooled() == fresh_pooled(tokens));

    // a larger rollback window is kept as well
    index_fixture wide({ (uint32_t) N_EMBD, KPOOL, N_CTX, 1, N_UBATCH, 1000 });
    wide.append_all(tokens, N_UBATCH);
    CHECK(wide.bank->can_remove(n - 1000, n));
}

//
// state
//

struct mem_writer : llama_io_write_i {
    std::vector<uint8_t> data;

    void write(const void * src, size_t size) override {
        const auto * p = static_cast<const uint8_t *>(src);
        data.insert(data.end(), p, p + size);
    }
    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t at = data.size();
        data.resize(at + size);
        ggml_backend_tensor_get(tensor, data.data() + at, offset, size);
    }
    size_t n_bytes() override { return data.size(); }
};

struct mem_reader : llama_io_read_i {
    const std::vector<uint8_t> & data;
    size_t at = 0;

    explicit mem_reader(const std::vector<uint8_t> & data) : data(data) {}

    const uint8_t * take(size_t size) {
        if (size > data.size() - at) { throw std::runtime_error("truncated"); }
        at += size;
        return data.data() + at - size;
    }
    void read(void * dst, size_t size) override { std::memcpy(dst, take(size), size); }
    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        ggml_backend_tensor_set(tensor, take(size), offset, size);
    }
    size_t n_bytes() override { return at; }
};

static void test_state() {
    for (uint32_t n : { 0u, 3u, 40u, 1001u, 1498u }) {
        const auto tokens = make_tokens(n, 11);
        const auto more   = make_tokens(90, 5000);

        index_fixture a;
        a.append_all(tokens, N_UBATCH);
        mem_writer w;
        a.bank->state_write(w, false);

        // into a used index
        index_fixture b;
        b.append_all(make_tokens(700, 1), N_UBATCH);
        mem_reader r(w.data);
        b.bank->state_read(r, n);
        b.tokens = tokens;
        CHECK(r.at == w.data.size());
        CHECK(b.bank->get_n() == n && b.pooled() == a.pooled());

        // the restored index keeps the rollback window
        const uint32_t back = std::min<uint32_t>(n, llama_kpool_bank::MIN_ROLLBACK);
        CHECK(b.bank->can_remove(n - back, n));
        if (n > 9) {
            b.cut(n - 9);
        }
        b.append_all(more, 7);
        CHECK(b.pooled() == fresh_pooled(b.tokens));

        CHECK(has(error_of([&] { mem_reader x(w.data); b.bank->state_read(x, n + 1); }), "attention cache"));
    }

    index_fixture a;
    a.append_all(make_tokens(101, 3), N_UBATCH);
    mem_writer full, tail;
    a.bank->state_write(full, false);
    a.bank->state_write_tail(tail, 100);

    // u32 fields of the header: magic, version, kind, type, n_embd, kpool, n_layer, n, n_raw
    auto refuse = [&](const std::vector<uint8_t> & data) {
        index_fixture b;
        return error_of([&] { mem_reader r(data); b.bank->state_read(r, 101); });
    };
    auto patched = [&](size_t field, uint32_t value) {
        auto data = full.data;
        std::memcpy(data.data() + 4*field, &value, 4);
        return data;
    };
    CHECK(refuse(full.data).empty());
    CHECK(has(refuse(patched(0, 1)), "legacy index layout"));
    CHECK(has(refuse(patched(1, 2)), "version 2, expected 1"));
    CHECK(has(refuse(tail.data), "checkpoint"));
    CHECK(has(refuse(patched(3, GGML_TYPE_Q8_0)), "row type"));
    CHECK(has(refuse(patched(4, 32)), "expected"));
    CHECK(has(refuse(patched(5, 8)), "expected"));
    CHECK(has(refuse(patched(6, 1)), "layers"));
    CHECK(has(refuse(patched(8, 0)), "raw key count"));
    CHECK(has(refuse(patched(8, 102)), "raw key count"));
    CHECK(has(refuse({ full.data.begin(), full.data.end() - 1 }), "truncated"));

    // a state that does not fit
    index_fixture tiny({ (uint32_t) N_EMBD, KPOOL, 64, 1, N_UBATCH, 0 });
    index_fixture big;
    big.append_all(make_tokens(1000, 3), N_UBATCH);
    mem_writer wbig;
    big.bank->state_write(wbig, false);
    CHECK(has(error_of([&] { mem_reader r(wbig.data); tiny.bank->state_read(r, 1000); }), "do not fit"));

    index_fixture one({ (uint32_t) N_EMBD, KPOOL, N_CTX, 1, N_UBATCH, 0 }, 1);
    CHECK(has(error_of([&] { mem_reader r(full.data); one.bank->state_read(r, 101); }), "layers"));
}

static void test_checkpoint() {
    auto pos_at = [](uint32_t r) { return (int32_t) r; };

    // shorter and longer than the ring, every group offset
    for (uint32_t later : { 0u, 5u, 300u, 900u }) {
        for (uint32_t n : { 200u, 201u, 202u, 203u }) {
            const auto tokens = make_tokens(n, 11);

            index_fixture f;
            f.append_all(tokens, N_UBATCH);
            mem_writer w;
            f.bank->state_write_tail(w, (int32_t) n - 1);
            f.append_all(make_tokens(later, 7000), N_UBATCH);

            // a cut to the checkpoint without its tail works only inside the ring
            CHECK(f.bank->can_remove(n, n + later) == (later < 900));

            mem_reader r(w.data);
            f.bank->state_read_tail(r, n + later, pos_at);
            CHECK(r.at == w.data.size());
            CHECK(f.bank->is_broken() == (later == 900));
            if (f.bank->is_broken()) {
                CHECK(!f.bank->can_remove(n + 1, n + later));
                mem_writer x;
                CHECK(has(error_of([&] { f.bank->state_write(x, false); }), "checkpoint"));
            }
            f.cut(n);
            CHECK(!f.bank->is_broken());
            f.append_all(make_tokens(77, 8000), 9);
            CHECK(f.pooled() == fresh_pooled(f.tokens));
        }
    }

    index_fixture f;
    f.append_all(make_tokens(50, 1), N_UBATCH);
    mem_writer w;
    f.bank->state_write_tail(w, 49);
    f.cut(40);
    CHECK(has(error_of([&] { mem_reader r(w.data); f.bank->state_read_tail(r, 40, pos_at); }), "no longer holds"));
    f.append_all(make_tokens(20, 1), N_UBATCH);
    CHECK(has(error_of([&] { mem_reader r(w.data); f.bank->state_read_tail(r, 60, [](uint32_t x) { return (int32_t) x + 1; }); }), "no longer holds"));
}

//
// whole contexts, through the public API
//

struct logger {
    std::string text;

    logger() {
        llama_log_set([](ggml_log_level level, const char * msg, void * user) {
            static_cast<logger *>(user)->text += msg;
            if (level == GGML_LOG_LEVEL_ERROR && std::getenv("TEST_KPOOL_VERBOSE")) { std::fputs(msg, stderr); }
        }, this);
    }
    ~logger() { llama_log_set(nullptr, nullptr); }

    std::string take() { std::string t; t.swap(text); return t; }
};

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) { setenv(name, value, 1); } else { unsetenv(name); }
#endif
}

struct ctx_opts {
    bool      compact    = false;
    uint32_t  n_ctx      = 2048;
    uint32_t  n_seq_max  = 1;
    ggml_type type_k     = GGML_TYPE_F16;
    ggml_type type_k_idx = GGML_TYPE_COUNT;
    bool      image      = false;
};

using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;

static context_ptr make_context(llama_model * model, const ctx_opts & o) {
    set_env("CHONK_QSA_COMPACT", o.compact ? "1" : nullptr);
    llama_context_params p = llama_context_default_params();
    p.n_ctx       = o.n_ctx;
    p.n_batch     = 64;
    p.n_ubatch    = 64;
    p.n_seq_max   = o.n_seq_max;
    p.n_threads   = 2;
    p.type_k      = o.type_k;
    p.type_k_idx  = o.type_k_idx;
    p.image_input = o.image;
    context_ptr ctx(llama_init_from_model(model, p), llama_free);
    set_env("CHONK_QSA_COMPACT", nullptr);
    return ctx;
}

// decodes in steps and returns the logits of the last token of every step
static std::vector<float> decode(llama_context * ctx, const std::vector<llama_token> & tokens, size_t from, size_t step) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    std::vector<float> out;
    for (size_t i = from; i < tokens.size(); i += step) {
        std::vector<llama_token> part(tokens.begin() + i, tokens.begin() + std::min(i + step, tokens.size()));
        CHECK(llama_decode(ctx, llama_batch_get_one(part.data(), (int32_t) part.size())) == 0);
        const float * logits = llama_get_logits_ith(ctx, -1);
        CHECK(logits != nullptr);
        out.insert(out.end(), logits, logits + n_vocab);
    }
    return out;
}

static std::vector<uint8_t> save(llama_context * ctx, llama_state_seq_flags flags) {
    std::vector<uint8_t> data(llama_state_seq_get_size_ext(ctx, 0, flags));
    CHECK(!data.empty() && llama_state_seq_get_data_ext(ctx, data.data(), data.size(), 0, flags) == data.size());
    return data;
}

static int run_model(const char * path) {
    logger log;

    // small enough that most pools lose the selection
    llama_model_kv_override over[2] = {};
    std::snprintf(over[0].key, sizeof(over[0].key), "qwen4exp.attention.indexer.top_k");
    over[0].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
    over[0].val_i64 = 32;

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr };
    mp.devices      = devices; // CPU only
    mp.n_gpu_layers = 0;
    mp.kv_overrides = over;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model_ptr(llama_model_load_from_file(path, mp), llama_model_free);
    if (!model_ptr) {
        std::fprintf(stderr, "%s\ncannot load %s\n", log.text.c_str(), path);
        return 1;
    }
    llama_model * model = model_ptr.get();
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    auto tokens_of = [&](size_t n, uint32_t seed) {
        std::vector<llama_token> t(n);
        for (auto & x : t) {
            seed = seed*1664525u + 1013904223u;
            x = (llama_token) ((seed >> 8)%(uint32_t) n_vocab);
        }
        return t;
    };

    // type and layout, logged once per context
    log.take();
    struct { ctx_opts o; const char * type; bool compact; } layouts[] = {
        { {},                                                  "type_k_idx = f16",  false },
        { { false, 2048, 1, GGML_TYPE_Q4_0 },                  "type_k_idx = q8_0", false },
        { { false, 2048, 1, GGML_TYPE_Q8_0 },                  "type_k_idx = q8_0", false },
        { { false, 2048, 1, GGML_TYPE_F16, GGML_TYPE_Q4_0 },   "type_k_idx = q4_0", false },
        { { true },                                            "type_k_idx = f16",  true  },
        { { true, 2048, 1, GGML_TYPE_Q4_0 },                   "type_k_idx = f16",  true  },
        // fall back
        { { true, 2048, 2 },                                   "type_k_idx = f16",  false },
        { { true, 2048, 1, GGML_TYPE_F16, GGML_TYPE_Q8_0 },    "type_k_idx = q8_0", false },
        { { true, 2048, 1, GGML_TYPE_F16, GGML_TYPE_COUNT, true }, "type_k_idx = f16", false },
    };
    for (const auto & l : layouts) {
        auto ctx = make_context(model, l.o);
        CHECK(ctx != nullptr);
        const std::string text = log.take();
        const size_t at = text.find("type_k_idx = ");
        CHECK(at != std::string::npos && has(text, l.type));
        CHECK(text.find("type_k_idx = ", at + 1) == std::string::npos);
        CHECK(has(text, "compact QSA index,") == l.compact);
        CHECK(has(text, "legacy layout") || l.compact || !l.o.compact);
        decode(ctx.get(), tokens_of(90, 3), 0, 64);
    }

    const auto prompt = tokens_of(1500, 1);
    auto legacy  = make_context(model, {});
    auto compact = make_context(model, { true });

    // the same keys in the same order: the logits are equal bit for bit
    for (size_t step : { 64u, 1u, 5u }) {
        const size_t n = step == 1 ? 300 : prompt.size();
        llama_memory_clear(llama_get_memory(legacy.get()), true);
        llama_memory_clear(llama_get_memory(compact.get()), true);
        const std::vector<llama_token> t(prompt.begin(), prompt.begin() + n);
        const auto a = decode(legacy.get(),  t, 0, step);
        const auto b = decode(compact.get(), t, 0, step);
        CHECK(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0);
    }

    // refused edits leave every cache as it was
    llama_memory_t mem = llama_get_memory(compact.get());
    llama_memory_clear(mem, true);
    llama_memory_clear(llama_get_memory(legacy.get()), true);
    decode(compact.get(), prompt, 0, 64);
    decode(legacy.get(),  prompt, 0, 64);
    const auto before = save(compact.get(), 0);
    const llama_pos n = (llama_pos) prompt.size();
    CHECK(!llama_memory_can_shift(mem));
    CHECK(!llama_memory_seq_rm(mem, 0, 100, 200));
    CHECK(!llama_memory_seq_rm(mem, 0, 0, 10));
    CHECK(!llama_memory_seq_rm(mem, 0, 10, -1));
    log.take();
    llama_memory_seq_add(mem, 0, 100, -1, -50);
    CHECK(has(log.take(), "cannot shift"));
    llama_memory_seq_div(mem, 0, 0, -1, 2);
    CHECK(has(log.take(), "cannot divide"));
    CHECK(llama_memory_seq_pos_max(mem, 0) == n - 1 && save(compact.get(), 0) == before);

    // full state: same layout and type only
    const auto next = tokens_of(20, 9);
    {
        const auto legacy_state = save(legacy.get(), 0);
        auto same = make_context(model, { true });
        CHECK(llama_state_seq_set_data_ext(same.get(), before.data(), before.size(), 0, 0) == before.size());
        auto old = make_context(model, {});
        CHECK(llama_state_seq_set_data_ext(old.get(), legacy_state.data(), legacy_state.size(), 0, 0) == legacy_state.size());
        CHECK(decode(same.get(), next, 0, 3) == decode(old.get(), next, 0, 3));

        log.take();
        auto dst = make_context(model, { true });
        CHECK(llama_state_seq_set_data_ext(dst.get(), legacy_state.data(), legacy_state.size(), 0, 0) == 0);
        CHECK(has(log.take(), "failed to restore the compact QSA index"));
        dst = make_context(model, {});
        CHECK(llama_state_seq_set_data_ext(dst.get(), before.data(), before.size(), 0, 0) == 0);
        CHECK(has(log.take(), "failed to restore the indexer key cache"));
        dst = make_context(model, { false, 2048, 1, GGML_TYPE_F16, GGML_TYPE_Q8_0 });
        CHECK(llama_state_seq_set_data_ext(dst.get(), legacy_state.data(), legacy_state.size(), 0, 0) == 0);
        CHECK(has(log.take(), "failed to restore the indexer key cache"));
        // same layout and rotation, only the row type differs
        auto q4 = make_context(model, { false, 2048, 1, GGML_TYPE_F16, GGML_TYPE_Q4_0 });
        decode(q4.get(), prompt, 0, 64);
        const auto q4_state = save(q4.get(), 0);
        log.take();
        CHECK(llama_state_seq_set_data_ext(dst.get(), q4_state.data(), q4_state.size(), 0, 0) == 0);
        const std::string text = log.take();
        CHECK(has(text, "mismatched key type") && has(text, "failed to restore the indexer key cache (q8_0)"));
        // a failed restore leaves a context that decodes
        CHECK(decode(dst.get(), next, 0, 3).size() > 0);
    }

    // checkpoint, more tokens than the ring holds, back to the checkpoint: what the server does
    for (size_t later : { 7u, 900u }) {
        for (size_t base : { 401u, 402u, 403u, 404u }) {
            auto ctx = make_context(model, { true });
            auto ref = make_context(model, {});
            const std::vector<llama_token> head(prompt.begin(), prompt.begin() + base);
            decode(ctx.get(), head, 0, 64);
            decode(ref.get(), head, 0, 64);
            const auto ckpt = save(ctx.get(), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            decode(ctx.get(), tokens_of(later, 77), 0, 64);
            CHECK(llama_state_seq_set_data_ext(ctx.get(), ckpt.data(), ckpt.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == ckpt.size());
            CHECK(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, (llama_pos) base, -1));
            CHECK(decode(ctx.get(), next, 0, 3) == decode(ref.get(), next, 0, 3));
        }
    }

    std::printf("PASS %llu checks, model %s\n", checks, path);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 3 && !std::strcmp(argv[1], "--model")) {
        return run_model(argv[2]);
    }
    if (argc != 1) {
        std::fprintf(stderr, "usage: %s [--model <qwen4exp gguf>]\n", argv[0]);
        return 2;
    }

    test_type_k_idx();
    test_compact_reject();
    test_equivalence();
    test_track();
    test_rollback();
    test_state();
    test_checkpoint();

    std::printf("PASS %llu checks\n", checks);
    return 0;
}
