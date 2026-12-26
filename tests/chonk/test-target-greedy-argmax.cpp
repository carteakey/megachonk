// v2_c3: LLAMA_TARGET_GREEDY_ARGMAX verifies on a GPU argmax only when common_sampler_is_argmax()
// says the CPU chain can only ever return argmax(logits + bias). This test pins that gate (CPU only):
//  - every config the gate accepts picks first_argmax(logits + bias) on random rows, through the real
//    chain and through the [bias clone, greedy] chain that llama_attach_target_argmax installs
//  - configs whose chain can move the top token (penalties, dry, typical, xtc, dist, grammar) are refused

#include "common.h"
#include "chonk-sampling.h"
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

static llama_token chain_pick(llama_sampler * chain, const std::vector<float> & logits) {
    std::vector<llama_token_data> cur(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        cur[i] = llama_token_data{ (llama_token) i, logits[i], 0.0f };
    }
    llama_token_data_array arr = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(chain, &arr);
    return arr.data[arr.selected].id;
}

static llama_token first_argmax(const std::vector<float> & logits) {
    size_t best = 0;
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return (llama_token) best;
}

struct test_case {
    const char * name;
    std::function<void(common_params_sampling &)> set;
    bool argmax;
};

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vocab.gguf>\n", argv[0]);
        return 1;
    }

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    int32_t n_suppress = 0;
    llama_vocab_get_suppress_tokens(vocab, &n_suppress);
    if (n_suppress != 0) {
        fprintf(stderr, "vocab has suppressed tokens, pick another vocab\n");
        return 1;
    }

    const std::vector<test_case> cases = {
        { "run2 chain: top-k 40, top-p .95, min-p .05, temp 0", [](auto & p) { p.temp = 0.0f; }, true },
        { "top-k 1 last, temp .8", [](auto & p) { p.temp = 0.8f; p.top_k = 1; p.samplers = { COMMON_SAMPLER_TYPE_TOP_K }; }, true },
        { "disabled repeat penalty window", [](auto & p) { p.temp = 0.0f; p.penalty_repeat = 1.3f; p.penalty_last_n = 0; }, true },
        { "xtc above 0.5 threshold is a no-op", [](auto & p) { p.temp = 0.0f; p.xtc_probability = 0.5f; p.xtc_threshold = 0.6f; }, true },
        { "temp .8 -> dist", [](auto & p) { p.temp = 0.8f; }, false },
        { "temp -1 -> dist after temp", [](auto & p) { p.temp = -1.0f; }, false },
        { "n_probs keeps dist", [](auto & p) { p.temp = 0.0f; p.n_probs = 5; }, false },
        { "logit bias +12 / -3", [](auto & p) { p.temp = 0.0f; p.logit_bias = { { 1, 12.0f }, { 2, -3.0f } }; }, true },
        { "ignore_eos: -inf on tokens 1, 2", [](auto & p) { p.temp = 0.0f; p.logit_bias = { { 1, -INFINITY }, { 2, -INFINITY } }; }, true },
        { "repeat penalty", [](auto & p) { p.temp = 0.0f; p.penalty_repeat = 1.1f; }, false },
        { "frequency penalty", [](auto & p) { p.temp = 0.0f; p.penalty_freq = 0.5f; }, false },
        { "dry", [](auto & p) { p.temp = 0.0f; p.dry_multiplier = 0.8f; }, false },
        { "typical .9", [](auto & p) { p.temp = 0.0f; p.typ_p = 0.9f; }, false },
        { "xtc", [](auto & p) { p.temp = 0.0f; p.xtc_probability = 0.5f; p.xtc_threshold = 0.1f; }, false },
        { "mirostat 2", [](auto & p) { p.temp = 0.0f; p.mirostat = 2; }, false },
        { "temperature not last", [](auto & p) { p.temp = 0.0f; p.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE, COMMON_SAMPLER_TYPE_MIN_P }; }, false },
        { "user grammar", [](auto & p) { p.temp = 0.0f; p.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, "root ::= [a-z]+"); }, false },
    };

    std::mt19937 rng(35028);
    std::normal_distribution<float> noise(0.0f, 2.5f);
    std::uniform_int_distribution<int> pick(0, n_vocab - 1);
    std::uniform_real_distribution<float> margin(0.0f, 2.0f);

    int failures = 0;
    for (const auto & tc : cases) {
        common_params_sampling params;
        tc.set(params);
        common_sampler * smpl = common_sampler_init(model, params);
        if (!smpl) {
            fprintf(stderr, "FAIL %-48s: common_sampler_init returned null\n", tc.name);
            ++failures;
            continue;
        }
        const llama_sampler * bias = nullptr;
        const bool got = common_sampler_is_argmax(smpl, &bias);
        // the bias is handed out only to a caller that can replay it; without the out-param it is refused
        bool ok = got == tc.argmax && (bias != nullptr) == (got && !params.logit_bias.empty()) &&
                  common_sampler_is_argmax(smpl) == (got && !bias);
        int mismatches = 0;
        if (got) {
            // the chain llama_attach_target_argmax builds, run on the CPU
            llama_sampler * attached = llama_sampler_chain_init(llama_sampler_chain_default_params());
            if (bias) {
                llama_sampler_chain_add(attached, llama_sampler_clone(bias));
            }
            llama_sampler_chain_add(attached, llama_sampler_init_greedy());
            // near-ties (margin 0..2 over a 2.5-sigma field) are where a reordering filter would show;
            // every other row puts the peak on a biased token
            std::vector<float> logits(n_vocab);
            for (int r = 0; r < 200; ++r) {
                for (auto & l : logits) {
                    l = noise(rng);
                }
                logits[r % 2 && !params.logit_bias.empty() ? params.logit_bias[r / 2 % params.logit_bias.size()].token : pick(rng)] += 10.0f + margin(rng);
                std::vector<float> biased = logits;
                for (const auto & b : params.logit_bias) {
                    biased[b.token] += b.bias;
                }
                const llama_token want = first_argmax(biased);
                mismatches += chain_pick(common_sampler_get(smpl), logits) != want;
                mismatches += chain_pick(attached, logits) != want;
            }
            llama_sampler_free(attached);
            ok = ok && mismatches == 0;
        }
        fprintf(stderr, "%s %-48s: gate=%d expected=%d mismatches=%d\n", ok ? "ok  " : "FAIL", tc.name, got, tc.argmax, mismatches);
        failures += !ok;
        common_sampler_free(smpl);
    }

    llama_model_free(model);
    llama_backend_free();

    fprintf(stderr, failures ? "%d FAILED\n" : "ALL PASSED\n", failures);
    return failures ? 1 : 0;
}
