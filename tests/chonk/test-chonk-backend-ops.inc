// Included by the copy of test-backend-ops.cpp that tests/chonk/CMakeLists.txt makes.

#include "ggml-chonk.h"

// ggml_gated_delta_product: the NemoChonk layout, q, k and v read through views of one
// conv output with the value view kept strided (separate update and token strides), optionally a square state row
struct test_gated_delta_product : public test_case {
    const ggml_type type_qkv;
    const int64_t   head_count;
    const int64_t   n_seq_tokens;
    const int64_t   n_seqs;
    const bool      square_state;
    const int32_t   n_slots;

    static constexpr int64_t S_k = 128;
    static constexpr int64_t S_v = 64;
    static constexpr int64_t R   = 3;

    std::string vars() override {
        return VARS_TO_STR6(type_qkv, head_count, n_seq_tokens, n_seqs, square_state, n_slots);
    }

    std::string op_desc(ggml_tensor * t) override {
        // the node is a GATED_DELTA_NET
        return ggml_chonk_is_gdp(t) ? "GATED_DELTA_PRODUCT" : ggml_op_desc(t);
    }

    test_gated_delta_product(ggml_type type_qkv = GGML_TYPE_F32, int64_t head_count = 24, int64_t n_seq_tokens = 1,
            int64_t n_seqs = 1, bool square_state = true, int32_t n_slots = 1)
        : type_qkv(type_qkv), head_count(head_count), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          square_state(square_state), n_slots(n_slots) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t H  = head_count;
        const int64_t TB = n_seq_tokens*n_seqs;
        const int64_t channels = H*S_k*(1 + R) + S_v*H*R;

        ggml_tensor * mixed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, TB);
        ggml_set_name(mixed, "mixed");
        auto part = [&](ggml_tensor * src, int64_t offset, int64_t width, int64_t steps) {
            return ggml_view_4d(ctx, src, width, H, steps, TB, width*src->nb[0], width*H*src->nb[0], src->nb[1], offset*src->nb[0]);
        };
        // the L2 norm of the model (build_gdn_l2_norm), on the strided views
        auto l2 = [&](ggml_tensor * x) { return ggml_scale(ctx, ggml_rms_norm(ctx, x, 1e-6f/S_k), 1.0f/sqrtf((float) S_k)); };
        ggml_tensor * q = l2(part(mixed, 0,     S_k, 1));
        ggml_tensor * k = l2(part(mixed, H*S_k, S_k, R));
        ggml_tensor * src_v = mixed;
        if (type_qkv != GGML_TYPE_F32) {
            q     = ggml_cast(ctx, q, type_qkv);
            k     = ggml_cast(ctx, k, type_qkv);
            src_v = ggml_cast(ctx, mixed, type_qkv);
        }
        ggml_tensor * v = part(src_v, H*S_k*(1 + R), S_v, R);

        ggml_tensor * g    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_seq_tokens, n_seqs);
        ggml_tensor * beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, R*n_seq_tokens, n_seqs);
        ggml_set_name(g,    "g");
        ggml_set_name(beta, "beta");

        ggml_tensor * state;
        if (square_state) {
            ggml_tensor * rows = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_k, S_k, H, n_seqs);
            ggml_set_name(rows, "state");
            state = ggml_view_4d(ctx, rows, S_k, S_v, H, n_seqs, rows->nb[1], rows->nb[2], rows->nb[3], 0);
        } else {
            state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_k, S_v, H, n_seqs);
            ggml_set_name(state, "state");
        }

        return ggml_gated_delta_product_ext(ctx,
                ggml_reshape_4d(ctx, q, S_k, H, n_seq_tokens, n_seqs),
                ggml_reshape_4d(ctx, k, S_k, H, R*n_seq_tokens, n_seqs),
                v, g, beta, state, n_slots);
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                // exp(mean(g)) ~ 0.975 per token, so the initial state still weighs ~0.65 at T=17 and ~0.0016 at T=257 in the
                // late outputs and the final state (g in [-5, 0] left ~1e-19 there; only the first outputs saw the state)
                init_tensor_uniform(t, -0.05f, 0.0f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "state") == 0) {
                init_tensor_uniform(t, -0.1f, 0.1f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

static std::vector<std::unique_ptr<test_case>> chonk_test_cases_eval() {
    std::vector<std::unique_ptr<test_case>> test_cases;

    // NemoChonk rectangular delta product: decode, short and odd prefill, two sequences, square or compact state, BF16 q/k/v
    for (ggml_type type_qkv : { GGML_TYPE_F32, GGML_TYPE_BF16 }) {
        for (int64_t n_seq_tokens : { 1, 4, 17 }) {
            for (int64_t n_seqs : { 1, 2 }) {
                test_cases.emplace_back(new test_gated_delta_product(type_qkv, 24, n_seq_tokens, n_seqs, true));
            }
        }
    }
    // compact state: T=1 reads the initial state through the compact stride with nothing else to hide behind (F32 and
    // BF16 q/k/v, one and two sequences), T=17 keeps its weight, T=4096 is the long horizon
    for (ggml_type type_qkv : { GGML_TYPE_F32, GGML_TYPE_BF16 }) {
        for (int64_t n_seqs : { 1, 2 }) {
            test_cases.emplace_back(new test_gated_delta_product(type_qkv, 24, 1, n_seqs, false));
            for (int t : { 2, 3, 4 }) {
                test_cases.emplace_back(new test_gated_delta_product(type_qkv, 24, t, n_seqs, false, t));
            }
            test_cases.emplace_back(new test_gated_delta_product(type_qkv, 4, 17, n_seqs, false, 4));
        }
    }
    test_cases.emplace_back(new test_gated_delta_product(GGML_TYPE_F32, 24, 17, 2, false));
    test_cases.emplace_back(new test_gated_delta_product(GGML_TYPE_F32, 4, 257, 1, true));
    test_cases.emplace_back(new test_gated_delta_product(GGML_TYPE_F32, 4, 4096, 1, false));

    return test_cases;
}

static std::vector<std::unique_ptr<test_case>> chonk_test_cases_perf() {
    std::vector<std::unique_ptr<test_case>> test_cases;

    // GATED_DELTA_PRODUCT: NemoChonk shape (24 heads, S_k=128, S_v=64, R=3), decode and prefill, compact and square state
    for (int64_t n_seq_tokens : { 1, 4, 64, 512, 4096 }) {
        test_cases.emplace_back(new test_gated_delta_product(GGML_TYPE_F32, 24, n_seq_tokens, 1, false));
    }
    for (int64_t n_seq_tokens : { 1, 512 }) {
        test_cases.emplace_back(new test_gated_delta_product(GGML_TYPE_F32, 24, n_seq_tokens, 1, true));
    }
    test_cases.emplace_back(new test_gated_delta_product(GGML_TYPE_BF16, 24, 1, 1, false));
    test_cases.emplace_back(new test_gated_delta_product(GGML_TYPE_BF16, 24, 512, 1, false));

    return test_cases;
}
